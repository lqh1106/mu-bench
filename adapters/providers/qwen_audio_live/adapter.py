"""Qwen-Audio-3.1-Live native full-duplex WebSocket protocol over the common logical-media contract.

Follows Alibaba Cloud Model Studio's official Qwen-Audio-Live specification:
- Endpoint: wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen-audio-3.1-live
  (or workspace-specific wss://{WorkspaceId}.{region}.maas.aliyuncs.com/api-ws/v1/live?model=qwen-audio-3.1-live)
- Handshake: Authorization: Bearer <API_KEY> -> server emits session.created
- Session setup: session.update with frontend model (qwen-audio-4.0-realtime-preview),
  turn_detection={"type": "duplex"}, delegation={"type": "client"}, input/output_audio_format="pcm",
  native frontend tools=[{"type": "function", "name", "description", "parameters"}], and shared
  benchmark instructions unchanged -> server emits session.updated
- Wideband native lossless audio: 16 kHz mono PCM16LE input via session.input_audio.append
  (20 ms = 640 B deadline-locked packets), 24 kHz mono PCM16LE continuous duplex output via
  session.output_audio.delta
- Native frontend tool calls: session.event (response.output_item.added / .done with
  item.type="function_call", status="completed") -> session.item.create (function_call_output).
  No external LLM backend is invoked in delegation.type="client" mode; any unsolicited
  session.delegation.created event is audited honestly without fabricating backend output.
- Pause/resume keepalive: session.input_audio.mute after >1s pause, session.input_audio.unmute
  on resume. Pure digital silence chunks emitted on the continuous duplex output stream during
  a frozen simulator pause are audited and dropped so planner latency never adds playback lag.
"""
import asyncio
import audioop
import base64
from copy import deepcopy
from dataclasses import dataclass
import inspect
import json
import time
from urllib.parse import urlsplit
import uuid
import websockets

from adapters.providers.gemini.adapter import GeminiLogicalAdapter
from tau2.data_model.message import ToolCall

DEFAULT_ENDPOINT = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen-audio-3.1-live"
SERVICE_MODEL = "qwen-audio-3.1-live"
DEFAULT_FRONTEND_MODEL = "qwen-audio-4.0-realtime-preview"
DEFAULT_VOICE = "zhixia"
SUPPORTED_VOICES = (
    "zhixia",
    "yunshu",
    "xiaoman",
    "wanfeng",
    "qingyou",
    "poxiao",
    "maiya",
    "wulong",
    "xuesong",
)
# RMS threshold below which a 24 kHz PCM16 continuous-duplex frame is treated as silence.
# Matches MUBench runner speech gate (audioop.rms(pcm, 2) > 80) so low-level codec floor
# never falsely keeps response_in_flight=True during silent intervals.
SILENCE_RMS_THRESHOLD = 80
SILENT_CHUNKS_TO_END_TURN = 3
# Minimum contiguous voiced duration (320 ms @ 24 kHz PCM16LE = 15,360 bytes, i.e. 2x 160 ms
# DashScope duplex deltas) required before opening a new speech turn. Holding a lone first
# 160 ms delta until a second consecutive voiced delta arrives is 100% lossless for real speech
# (both frames are emitted in order) while suppressing isolated <=160 ms codec/breath clicks
# that otherwise falsely trigger assistant_speech_stop -> AudibleASRError crashes.
MIN_ONSET_VOICED_BYTES = 15360


class QwenAudioLiveProtocolError(RuntimeError):
    pass


@dataclass
class QwenAudioLiveEvent:
    type: str
    event_id: str | None = None


class QwenAudioLiveLogicalAdapter(GeminiLogicalAdapter):
    def __init__(
        self,
        *,
        key,
        model=SERVICE_MODEL,
        bridge,
        tick_duration_ms=200,
        proxy=None,
        realtime_url=DEFAULT_ENDPOINT,
        voice=DEFAULT_VOICE,
        frontend_model=DEFAULT_FRONTEND_MODEL,
        audio_format=None,
    ):
        if model != SERVICE_MODEL:
            raise ValueError(f"Qwen-Audio-3.1-Live requires explicit model {SERVICE_MODEL}")
        u = urlsplit(realtime_url)
        if u.scheme != "wss" or not u.netloc or u.username or u.password:
            raise ValueError("Qwen-Audio-3.1-Live requires an explicit secure wss:// endpoint")
        if not key or not voice:
            raise ValueError("Qwen-Audio-3.1-Live credential and voice are required")
        if voice not in SUPPORTED_VOICES:
            raise ValueError(
                f"Unsupported Qwen-Audio-3.1-Live voice {voice!r}; expected one of {SUPPORTED_VOICES}"
            )
        if frontend_model != DEFAULT_FRONTEND_MODEL:
            raise ValueError(
                f"Qwen-Audio-3.1-Live duplex mode requires frontend_model {DEFAULT_FRONTEND_MODEL!r}"
            )
        super().__init__(
            key=key,
            model=model,
            bridge=bridge,
            tick_duration_ms=tick_duration_ms,
            proxy=proxy,
            audio_format=audio_format,
        )
        self.session_id = None
        self._url = realtime_url
        self._voice = voice
        self._frontend_model = frontend_model
        self._nonce = uuid.uuid4().hex
        self._serial = 0
        self._closed_ack = None
        self._muted = False
        self._closing = False
        self._seen_tool_payloads = {}
        self._sent_results = {}
        self._in_flight_calls = set()
        self._wire_sequence = 0
        self._silent_streak = 0
        self._paused_silent_bytes = 0
        self._last_billed_seconds = None
        self._output_turn_item = None
        self._pending_onset_chunk = None

    def connect(self, system_prompt, tools, vad_config=None, modality="audio"):
        if modality != "audio" or vad_config is not None:
            raise ValueError("Qwen-Audio-3.1-Live uses native full-duplex turn detection")
        declarations = [deepcopy(t.openai_schema["function"]) for t in tools]
        session_cfg = {
            "model": self._frontend_model,
            "instructions": system_prompt,
            "modalities": ["text", "audio"],
            "voice": self._voice,
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
            "turn_detection": {"type": "duplex"},
            "delegation": {"type": "client"},
            "tools": [dict(type="function", **f) for f in declarations],
        }
        self._setup = {"type": "session.update", "session": session_cfg}
        self._bg_loop.start()
        try:
            self._bg_loop.run_coroutine(self._connect_transport(), timeout=75)
            self._connected = True
            is_pcm = self.audio_format.encoding.is_linear_pcm
            self.audit(
                "adapter_contract",
                provider="qwen_audio_live",
                model=self.model,
                frontend_model=self._frontend_model,
                voice=self._voice,
                delegation_mode="client",
                external_backend_llm=False,
                turn_detection="duplex",
                input_wire="pcm16_16000",
                output_wire="pcm16_24000",
                benchmark_interface=("pcm16_in16000_out24000" if is_pcm else "ulaw_8000"),
                input_resampling=("none" if is_pcm else "ulaw8k_to_pcm16k"),
                output_resampling=("none" if is_pcm else "pcm24k_to_ulaw8k"),
                input_pacing="deadline_locked_20ms",
                tick_ms=self.tick_duration_ms,
                input_packet_ms=20,
                cloud_pause_supported=False,
                cloud_pause_support_basis="input_mute_keepalive_without_server_clock_freeze",
                native_history_truncation_supported=False,
                tools=[f["name"] for f in declarations],
                native_client_activity_policy="continuous_native_duplex_stream",
                initial_context_and_registration="common_runner_unchanged",
                extra_roster=False,
                hotwords=False,
                web_search=False,
                session_id_origin="provider_session_created",
            )
        except Exception:
            try:
                self._bg_loop.run_coroutine(self._disconnect(), timeout=10)
            finally:
                self._bg_loop.stop()
            raise

    async def _send(self, message):
        message = dict(message)
        self._serial += 1
        message.setdefault("event_id", f"mu_qwen_{self._nonce}_{self._serial}")
        await self._ws.send(json.dumps(message, ensure_ascii=False))
        return message["event_id"]

    async def _connect_transport(self, resume=False):
        if resume:
            raise QwenAudioLiveProtocolError("Automatic session stitching is not enabled")
        sock = None
        try:
            if self.proxy:
                sock = await asyncio.wait_for(
                    asyncio.to_thread(self.bridge.open_http_tunnel, self._url, self.proxy),
                    35,
                )
            options = dict(
                sock=sock,
                open_timeout=30,
                close_timeout=3,
                max_size=16 * 2**20,
                max_queue=128,
            )
            headers = {"Authorization": f"Bearer {self.key}"}
            if "additional_headers" in inspect.signature(websockets.connect).parameters:
                options.update(additional_headers=headers, proxy=None)
            else:
                options["extra_headers"] = headers
            self._ws = await websockets.connect(self._url, **options)

            # 1. Wait for session.created
            created = json.loads(await asyncio.wait_for(self._ws.recv(), 25))
            if created.get("type") != "session.created" or not (created.get("session") or {}).get("id"):
                raise QwenAudioLiveProtocolError(
                    self._safe("Session creation failed: " + json.dumps(created))
                )
            self.session_id = created["session"]["id"]

            # 2. Send session.update and wait for session.updated (draining async usage events)
            await self._send(self._setup)
            deadline = time.monotonic() + 25.0
            updated = None
            while time.monotonic() < deadline:
                raw_msg = await asyncio.wait_for(
                    self._ws.recv(), max(0.5, deadline - time.monotonic())
                )
                msg = json.loads(raw_msg)
                typ = msg.get("type")
                if typ == "session.updated":
                    updated = msg
                    break
                if typ == "error":
                    raise QwenAudioLiveProtocolError(
                        self._safe("Session update failed: " + json.dumps(msg))
                    )
                if typ == "session.usage.updated":
                    secs = (msg.get("usage") or {}).get("seconds")
                    if secs is not None:
                        self._last_billed_seconds = float(secs)
                    continue
            if updated is None:
                raise QwenAudioLiveProtocolError("Timed out waiting for session.updated")

            self._closed_ack = asyncio.Event()
            self._reader = asyncio.create_task(self._receive())
            self.audit(
                "session_setup_complete",
                model=self.model,
                frontend_model=self._frontend_model,
                session_id=self.session_id,
                fresh_session=True,
                sent_input_replay=False,
            )
        except Exception:
            if self._ws is None and sock is not None:
                sock.close()
            raise

    def _safe(self, value):
        return str(value).replace(self.key, "[REDACTED]")[:2000]

    @staticmethod
    def _is_silent_pcm16(raw: bytes) -> bool:
        if not raw:
            return True
        if len(raw) >= 2:
            return audioop.rms(raw, 2) <= SILENCE_RMS_THRESHOLD
        return True

    async def _receive(self):
        try:
            async for raw in self._ws:
                if not isinstance(raw, str):
                    raise QwenAudioLiveProtocolError("Expected a JSON text frame")
                msg = json.loads(raw)
                if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
                    raise QwenAudioLiveProtocolError("Expected a typed event object")
                typ = msg["type"]
                self._wire_sequence += 1
                paused = self._paused is not None
                if typ == "session.closed":
                    secs = (msg.get("usage") or {}).get("seconds")
                    if secs is not None:
                        self._last_billed_seconds = float(secs)
                    self.audit(
                        "wire_event",
                        sequence=self._wire_sequence,
                        type=typ,
                        event_id=msg.get("event_id"),
                        reason=msg.get("reason"),
                        billed_seconds=self._last_billed_seconds,
                        paused=paused,
                    )
                    self._closed_ack.set()
                    if not self._closing:
                        self._transport_error = (
                            f"Qwen-Audio-3.1-Live closed active session (reason={msg.get('reason')})"
                        )
                    continue
                if typ == "session.usage.updated":
                    secs = (msg.get("usage") or {}).get("seconds")
                    if secs is not None:
                        self._last_billed_seconds = float(secs)
                    self.audit(
                        "usage_metadata",
                        billed_seconds=self._last_billed_seconds,
                        context_window=msg.get("context_window"),
                    )
                    continue
                # On the continuous full-duplex stream, pure digital silence frames emitted
                # while the benchmark clock is frozen (paused) must not accumulate into
                # post-resume playback lag. Voiced frames arriving during pause ARE retained.
                if paused and typ == "session.output_audio.delta":
                    pcm = base64.b64decode(msg.get("delta", ""), validate=True)
                    if len(pcm) % 2:
                        raise QwenAudioLiveProtocolError("Odd PCM16 output length")
                    if self._is_silent_pcm16(pcm):
                        self._paused_silent_bytes += len(pcm)
                        continue
                # Audit non-audio wire events (avoid huge audit bloat from 160ms continuous deltas)
                if typ != "session.output_audio.delta":
                    self.audit(
                        "wire_event",
                        sequence=self._wire_sequence,
                        type=typ,
                        event_id=msg.get("event_id"),
                        payload_bytes=len(raw),
                        paused=paused,
                    )
                self._messages.append((time.monotonic(), msg, len(raw)))
                self._queued_bytes += len(raw)
                if self._queued_bytes > 256 * 2**20:
                    raise QwenAudioLiveProtocolError("Unconsumed receive queue exceeded 256 MiB")
            if not self._closing:
                self._transport_error = "Qwen-Audio-3.1-Live WebSocket closed"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._transport_error = self._safe(type(exc).__name__ + ": " + str(exc))

    async def _ensure_transport(self):
        if self._transport_error:
            raise QwenAudioLiveProtocolError(self._transport_error)

    def disconnect(self):
        try:
            if self._bg_loop.is_running:
                self._bg_loop.run_coroutine(self._disconnect(), timeout=15)
        finally:
            if self._bg_loop.is_running:
                self._bg_loop.stop()
            self._connected = False

    async def _disconnect(self):
        await self._end_pause_signal()
        self._closing = True
        try:
            if self._ws is not None and self._closed_ack is not None:
                try:
                    await self._send({"type": "session.close"})
                    await asyncio.wait_for(self._closed_ack.wait(), 3)
                    self.audit(
                        "session_close_ack",
                        received=True,
                        billed_seconds=self._last_billed_seconds,
                    )
                except asyncio.TimeoutError:
                    self.audit(
                        "session_close_ack",
                        received=False,
                        billed_seconds=self._last_billed_seconds,
                    )
                except Exception:
                    pass
        finally:
            if self._reader:
                self._reader.cancel()
                await asyncio.gather(self._reader, return_exceptions=True)
            if self._ws is not None:
                try:
                    await self._ws.close()
                except Exception:
                    pass

    def configure_auto_response(self, enabled):
        self.audit(
            "auto_response_request",
            requested=enabled,
            supported=False,
            provider_action="none",
            enrollment_replies_preserved=True,
        )

    def pause_logical_clock(self, reason, logical_time_ms):
        if self._paused is not None:
            raise RuntimeError("nested logical pause")
        self._paused = (reason, logical_time_ms, time.monotonic())
        self._paused_silent_bytes = 0
        self._bg_loop.run_coroutine(self._begin_pause_signal(), timeout=15)
        self.audit(
            "logical_pause",
            reason=reason,
            logical_time_ms=logical_time_ms,
            provider_action="delayed_input_mute_after_1s",
            cloud_generation_frozen=False,
            response_cancel_sent=False,
        )

    async def _signal_long_audio_gap(self):
        try:
            await asyncio.sleep(1.0)
            if self._paused is not None:
                await self._send({"type": "session.input_audio.mute"})
                self._muted = True
                self.audit(
                    "pause_input_muted",
                    audio_bytes_sent=0,
                    logical_clock_advanced=False,
                    cloud_generation_frozen=False,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._transport_error = self._safe(exc)

    async def _end_pause_signal(self):
        if self._pause_signal_task is not None:
            self._pause_signal_task.cancel()
            await asyncio.gather(self._pause_signal_task, return_exceptions=True)
            self._pause_signal_task = None
        if self._muted and not self._closing:
            await self._send({"type": "session.input_audio.unmute"})
            self._muted = False
            self.audit("pause_input_unmuted", audio_bytes_replayed=0)

    def resume_logical_clock(self, reason, logical_time_ms):
        if self._paused is None or self._paused[:2] != (reason, logical_time_ms):
            raise RuntimeError("logical pause frontier changed")
        elapsed = (time.monotonic() - self._paused[2]) * 1000
        dropped_silent = self._paused_silent_bytes
        self._paused_silent_bytes = 0
        if dropped_silent > 0 and self._pending_onset_chunk is not None:
            held_raw, held_start, held_end = self._pending_onset_chunk
            self._pending_onset_chunk = None
            self.audit(
                "isolated_non_speech_blip_suppressed",
                pcm_bytes=len(held_raw),
                rms=audioop.rms(held_raw, 2) if len(held_raw) >= 2 else 0,
                start_ms=held_start,
                end_ms=held_end,
                reason="followed_by_paused_silence",
            )
        self._bg_loop.run_coroutine(self._end_pause_signal(), timeout=15)
        self._paused = None
        self.audit(
            "logical_resume",
            reason=reason,
            logical_time_ms=logical_time_ms,
            wall_elapsed_ms=elapsed,
            buffered_wire_bytes=self._queued_bytes,
            paused_silent_audio_bytes_dropped=dropped_silent,
            provider_action="unmute_if_previously_muted",
            cloud_generation_frozen=False,
            audio_bytes_replayed=0,
        )

    def is_output_drained(self):
        has_voiced_buf = any(
            not self._is_silent_pcm16(b) for b, _ in list(self._buffered_agent_audio)
        )
        has_pending_tool_msg = any(
            m.get("type") == "session.event" for _, m, _ in list(self._messages)
        )
        return not (
            self._turn_active
            or self._pending_onset_chunk is not None
            or has_voiced_buf
            or self._pending_tool_results
            or self._in_flight_calls
            or has_pending_tool_msg
        )

    def send_tool_result(self, call_id, result, request_response=True, is_error=False):
        if call_id not in self._calls:
            raise QwenAudioLiveProtocolError("Unmatched tool result: " + call_id)
        self._pending_tool_results.append((call_id, result, request_response, is_error))

    async def _flush_pending_tool_results(self):
        pending = list(self._pending_tool_results)
        self._pending_tool_results.clear()
        for cid, value, _request_response, _is_error in pending:
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            if cid in self._sent_results:
                if self._sent_results[cid] != text:
                    raise QwenAudioLiveProtocolError("Conflicting repeated tool result: " + cid)
                continue
            event_id = await self._send(
                {
                    "type": "session.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": cid,
                        "output": text,
                    },
                }
            )
            self._sent_results[cid] = text
            self._in_flight_calls.discard(cid)
            self.audit(
                "tool_results_sent",
                call_ids=[cid],
                event_id=event_id,
                response_create_sent=False,
                continuation="native_live_after_function_call_output",
            )

    async def _execute_tick(self, user_audio, tick_number, result, tick_start):
        if self.audio_format.encoding.is_linear_pcm:
            if len(user_audio) % 2:
                raise QwenAudioLiveProtocolError("Odd PCM16 input length")
            pcm = user_audio
        else:
            pcm = audioop.ulaw2lin(user_audio, 2)
            pcm, self._input_state = audioop.ratecv(pcm, 2, 1, 8000, 16000, self._input_state)

        async def send():
            loop = asyncio.get_running_loop()
            send_start = loop.time()
            sent_bytes = 0
            for offset in range(0, len(pcm), 640):
                packet = pcm[offset : offset + 640]
                await self._send(
                    {
                        "type": "session.input_audio.append",
                        "audio": base64.b64encode(packet).decode(),
                    }
                )
                sent_bytes += len(packet)
                delay = (send_start + sent_bytes / 32000.0) - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)

        async def receive():
            deadline = tick_start + self.tick_duration_ms / 1000.0
            while True:
                while self._messages:
                    arrival, msg, size = self._messages.popleft()
                    self._queued_bytes -= size
                    self._process_message(result, msg, arrival, tick_start)
                await self._ensure_transport()
                left = deadline - asyncio.get_running_loop().time()
                if left <= 0:
                    return
                await asyncio.sleep(min(0.005, left))

        await asyncio.gather(send(), receive())

    def _trim_excess_silent_buffer(self):
        """Prevent continuous duplex pure-silence chunks from building a playback backlog."""
        if not self._buffered_agent_audio:
            return
        if all(self._is_silent_pcm16(b) for b, _ in self._buffered_agent_audio):
            total = sum(len(b) for b, _ in self._buffered_agent_audio)
            if total > self.bytes_per_tick:
                self._buffered_agent_audio.clear()

    def _append_output_pcm(self, result, raw, item_id):
        if self.audio_format.encoding.is_linear_pcm:
            result.agent_audio_chunks.append((raw, item_id))
        else:
            converted, self._output_state = audioop.ratecv(raw, 2, 1, 24000, 8000, self._output_state)
            result.agent_audio_chunks.append((audioop.lin2ulaw(converted, 2), item_id))

    def _process_message(self, result, msg, arrival, tick_start):
        typ = msg["type"]
        result.events.append(QwenAudioLiveEvent(typ, msg.get("event_id")))

        if typ == "error":
            raise QwenAudioLiveProtocolError(self._safe("Qwen-Audio-3.1-Live API: " + json.dumps(msg)))

        if typ == "session.output_audio.delta":
            raw = base64.b64decode(msg.get("delta", ""), validate=True)
            if len(raw) % 2:
                raise QwenAudioLiveProtocolError("Odd PCM16 output length")
            silent = self._is_silent_pcm16(raw)
            if silent:
                if self._pending_onset_chunk is not None:
                    held_raw, held_start, held_end = self._pending_onset_chunk
                    self._pending_onset_chunk = None
                    self.audit(
                        "isolated_non_speech_blip_suppressed",
                        pcm_bytes=len(held_raw),
                        rms=audioop.rms(held_raw, 2) if len(held_raw) >= 2 else 0,
                        start_ms=held_start,
                        end_ms=held_end,
                        reason="followed_by_silence",
                    )
                self._silent_streak += 1
                if self._silent_streak >= SILENT_CHUNKS_TO_END_TURN and not self._in_flight_calls:
                    self._turn_active = False
                    self._output_turn_item = None
                    if all(self._is_silent_pcm16(b) for b, _ in self._buffered_agent_audio):
                        self._buffered_agent_audio.clear()
                # Do not enqueue redundant silence once the turn is inactive and no voiced audio remains.
                if not self._turn_active and not any(not self._is_silent_pcm16(b) for b, _ in self._buffered_agent_audio):
                    if all(self._is_silent_pcm16(b) for b, _ in result.agent_audio_chunks):
                        return
                self._trim_excess_silent_buffer()
                item_id = self._output_turn_item or f"qwen-live-silence-{self._turn}"
                self._append_output_pcm(result, raw, item_id)
                return

            self._silent_streak = 0
            if not self._turn_active or self._output_turn_item is None:
                if self._pending_onset_chunk is None and len(raw) < MIN_ONSET_VOICED_BYTES:
                    self._pending_onset_chunk = (raw, msg.get("start_ms"), msg.get("end_ms"))
                    return
                held = self._pending_onset_chunk
                self._pending_onset_chunk = None
                self._turn += 1
                self._output_turn_item = f"qwen-live-audio-{self._turn}"
                self._output_state = None
                self.audit(
                    "audio_turn_started",
                    item_id=self._output_turn_item,
                    start_ms=(held[1] if held is not None else msg.get("start_ms")),
                    end_ms=(held[2] if held is not None else msg.get("end_ms")),
                )
                self._turn_active = True
                if held is not None:
                    self._append_output_pcm(result, held[0], self._output_turn_item)
            self._turn_active = True
            self._append_output_pcm(result, raw, self._output_turn_item)
            return

        if typ == "session.event":
            ev = msg.get("event") or {}
            ev_type = ev.get("type")
            item = ev.get("item") or {}
            if (
                ev_type in ("response.output_item.added", "response.output_item.done")
                and item.get("type") == "function_call"
            ):
                status = item.get("status")
                if status and status != "completed" and ev_type != "response.output_item.done":
                    return
                cid = item.get("call_id")
                name = item.get("name")
                args = item.get("arguments")
                if not cid or not name:
                    raise QwenAudioLiveProtocolError("Tool call lacks real call_id/name")
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
                if not isinstance(args, dict):
                    raise QwenAudioLiveProtocolError("Tool arguments must be a JSON object")
                signature = json.dumps([name, args], sort_keys=True)
                if cid in self._seen_tool_payloads:
                    if self._seen_tool_payloads[cid] != signature:
                        raise QwenAudioLiveProtocolError("Conflicting duplicate call_id: " + cid)
                    return
                self._seen_tool_payloads[cid] = signature
                self._calls[cid] = (cid, name)
                self._in_flight_calls.add(cid)
                self._turn_active = True
                result.tool_calls.append(ToolCall(id=cid, name=name, arguments=args))
                self.audit("native_tool_call", call_id=cid, name=name, source_event=ev_type)
            return

        if typ == "session.delegation.created":
            # In client mode without an external LLM, record honestly without fabricating a reply.
            self.audit(
                "delegation_created_unhandled",
                delegation_id=msg.get("delegation_id"),
                summary=msg.get("summary"),
                external_backend_llm=False,
            )
            return

        if typ == "session.input_transcript.delta":
            if (msg.get("delta") or "").strip():
                result.vad_events.append("input_transcript")
            return


def make_qwen_audio_live_logical_adapter(**kwargs):
    return QwenAudioLiveLogicalAdapter(**kwargs)
