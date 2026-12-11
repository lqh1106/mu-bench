"""Runner-side logical-time audio adapter for Qwen/StepAudio2Mini-30B-A3B-Instruct
on the `tool_augmented` audio track (200ms quantum, native Thinker/Talker protocol).

100% pure Python stdlib in the runner interpreter; delegates 200ms causal Silero VAD,
400ms acoustic barge-in truncation, and native `Thinker` (`<tool_call>`) + `Talker`
(`Chelsie` 24kHz audio) execution to the pod-local StepAudio2Mini companion server.
"""
from __future__ import annotations

import audioop
import base64
from collections import deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any
import urllib.request
import uuid


class StepAudio2MiniToolProtocolError(RuntimeError):
    """Protocol invariant violation in StepAudio2Mini native tool calling."""


class StepAudio2MiniToolAdapter:
    INPUT_SR = 16000
    OUTPUT_SR = 24000

    def __init__(
        self,
        endpoint_file: str | Path,
        *,
        tick_duration_ms: int = 200,
        seed: int = 0,
        max_media_ms: int = 1800000,
        input_sample_rate: int = 16000,
    ) -> None:
        ep = json.loads(Path(endpoint_file).read_text(encoding="utf-8"))
        self.companion_url = str(
            ep.get("companion_url") or ep.get("base_url") or "http://127.0.0.1:8250"
        ).rstrip("/")
        if int(tick_duration_ms) != 200:
            raise ValueError(f"StepAudio2MiniToolAdapter requires 200ms tick_duration_ms, got {tick_duration_ms}")
        self.tick_ms = int(tick_duration_ms)
        self.seed = int(seed)
        self.max_media_ms = int(max_media_ms)
        self.input_sample_rate = int(input_sample_rate)
        self.output_sample_rate = self.OUTPUT_SR
        self.bytes_per_tick = self.input_sample_rate * 2 * self.tick_ms // 1000
        self.output_bytes_per_tick = self.OUTPUT_SR * 2 * self.tick_ms // 1000  # 9600 bytes

        self._vad_params = {
            "speech_prob_thresh": float(ep.get("speech_prob_thresh", 0.45)),
            "speech_rms_thresh": float(ep.get("speech_rms_thresh", 0.005)),
            "barge_in_prob_thresh": float(ep.get("barge_in_prob_thresh", 0.55)),
            "barge_in_rms_thresh": float(ep.get("barge_in_rms_thresh", 0.010)),
            "barge_in_frames_required": int(ep.get("barge_in_frames_required", 2)),
            "endpoint_silence_frames": int(ep.get("endpoint_silence_frames", 4)),
            "max_utterance_frames": int(ep.get("max_utterance_frames", 120)),
        }
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        self.provider = SimpleNamespace(session_id=None)
        self.is_connected = False
        self.paused = False
        self.logical_ms = 0
        self.audit_records: list[dict[str, Any]] = []
        self.tool_effects: dict[str, str] = {}
        self._in_state = None
        self._remote_in_speech = False
        self._remote_unplayed_bytes = 0

        self._lock = threading.Lock()
        self._registered_tools: set[str] = set()
        self._call_records: dict[str, dict[str, Any]] = {}
        self._tool_results: dict[str, str] = {}
        self._inflight_calls: set[str] = set()
        self._pending_deliveries: deque[dict[str, Any]] = deque()

    def _audit(self, kind: str, **kwargs: Any) -> None:
        with self._lock:
            self.audit_records.append({"type": kind, "kind": kind, **kwargs})

    def _post(self, path: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
        req = urllib.request.Request(
            self.companion_url + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data.get("ok"):
            raise StepAudio2MiniToolProtocolError(f"StepAudio2Mini companion error on {path}: {data.get('error')}")
        return data

    def connect(self, system_prompt: str | None, tools: list[Any] | None, modality: str = "audio") -> None:
        if modality != "audio":
            raise StepAudio2MiniToolProtocolError("StepAudio2MiniToolAdapter supports audio modality only")
        if self.is_connected:
            raise RuntimeError("one persistent session only")

        tool_schemas: list[dict[str, Any]] = []
        seen: set[str] = set()
        for tool in tools or []:
            schema = deepcopy(tool.openai_schema if hasattr(tool, "openai_schema") else tool)
            fn = schema.get("function", schema)
            name = fn["name"]
            if name in seen:
                raise StepAudio2MiniToolProtocolError(f"Duplicate registered function name: {name}")
            seen.add(name)
            tool_schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": fn.get("description") or name,
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
            )
        self._registered_tools = seen
        sid = "stepta_" + uuid.uuid4().hex
        res = self._post(
            "/open_session",
            {
                "session_id": sid,
                "seed": self.seed,
                "mode": "tool_augmented",
                "tools": tool_schemas,
                "system_prompt": system_prompt or "",
            },
            timeout=60.0,
        )
        self.provider.session_id = sid
        self.is_connected = True
        self.logical_ms = 0
        self._audit(
            "session_started",
            session_id=sid,
            provider="step_audio_2_mini",
            delegation_mode="native_thinker_talker_direct_tool_calling_v1",
            backend_model=None,
            tools=sorted(seen),
            custom_prompt=bool(system_prompt and system_prompt.strip()),
            custom_prompt_scope="tool_contract_and_authored_initial_context",
            session_rules_in_system_text=False,
            companion_mode=res.get("mode"),
        )

    def configure_auto_response(self, enabled: bool, **kwargs: Any) -> None:
        del kwargs
        self._audit(
            "step_audio_2_mini_registration_response_policy",
            requested_enabled=bool(enabled),
            provider_action="none",
            actual_policy="native_audio_with_spoken_registration_rules",
            server_auto_response_disabled=False,
        )

    def pause_logical_clock(self, reason: str, logical_time_ms: int) -> None:
        if self.paused or self.logical_ms != logical_time_ms:
            raise RuntimeError(f"pause not at acknowledged boundary: adapter={self.logical_ms} vs {logical_time_ms}")
        self.paused = True
        self._audit(
            "planning_pause",
            logical_ms=logical_time_ms,
            reason=reason,
            barrier="completed_synchronous_advance_rpc",
        )

    def resume_logical_clock(self, reason: str, logical_time_ms: int) -> None:
        del reason
        if not self.paused or self.logical_ms != logical_time_ms:
            raise RuntimeError("resume cannot advance the logical clock")
        self.paused = False

    def send_tool_result(
        self,
        call_id: str,
        result: Any,
        request_response: bool = True,
        is_error: bool = False,
    ) -> None:
        del request_response
        with self._lock:
            rec = self._call_records.get(call_id)
            if rec is None:
                raise StepAudio2MiniToolProtocolError(f"Cannot submit result for unknown call_id: {call_id}")
            result_str = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            old = self._tool_results.get(call_id)
            if old is not None:
                if old != result_str:
                    raise StepAudio2MiniToolProtocolError(f"Conflicting duplicate result for call_id: {call_id}")
                return
            self._tool_results[call_id] = result_str
            self._inflight_calls.discard(call_id)
            self._pending_deliveries.append(
                {
                    "call_id": call_id,
                    "name": rec["name"],
                    "content": result_str,
                    "is_error": bool(is_error),
                }
            )
            self.audit_records.append(
                {
                    "type": "step_audio_2_mini_tool_result_queued",
                    "kind": "step_audio_2_mini_tool_result_queued",
                    "call_id": call_id,
                    "name": rec["name"],
                    "is_error": bool(is_error),
                    "result_chars": len(result_str),
                }
            )

    def run_tick(self, user_audio: bytes, tick_number: int) -> SimpleNamespace:
        if self.paused or not self.is_connected:
            raise RuntimeError("session is paused or disconnected")
        if len(user_audio) != self.bytes_per_tick:
            raise ValueError("wrong logical audio tick size")

        pcm16 = user_audio
        if self.input_sample_rate != self.INPUT_SR:
            pcm16, self._in_state = audioop.ratecv(
                pcm16, 2, 1, self.input_sample_rate, self.INPUT_SR, self._in_state
            )
        expected_in = self.INPUT_SR * self.tick_ms // 1000 * 2
        diff = expected_in - len(pcm16)
        if diff < 0 or diff > math.ceil(self.INPUT_SR / self.input_sample_rate) * 2:
            raise ValueError("unexpected input sample-rate conversion length drift")
        pcm16 = pcm16.ljust(expected_in, b"\x00")[:expected_in]

        to_submit: list[dict[str, Any]] = []
        with self._lock:
            if self._pending_deliveries and not self._inflight_calls:
                while self._pending_deliveries:
                    to_submit.append(self._pending_deliveries.popleft())
            tool_busy = bool(self._inflight_calls or self._pending_deliveries)

        res = self._post(
            "/step_tick",
            {
                "session_id": self.provider.session_id,
                "pcm16_b64": base64.b64encode(pcm16).decode("ascii"),
                "tool_results": to_submit if to_submit else None,
                "tool_busy": tool_busy,
                **self._vad_params,
            },
            timeout=600.0,
        )
        self.logical_ms = (tick_number + 1) * self.tick_ms
        self._remote_in_speech = bool(res.get("in_speech", False))
        self._remote_unplayed_bytes = int(res.get("unplayed_bytes", 0))

        if to_submit:
            self._audit("step_audio_2_mini_tool_results_submitted", logical_ms=self.logical_ms, count=len(to_submit))

        emitted_calls: list[SimpleNamespace] = []
        for tc in res.get("tool_calls") or []:
            cid = str(tc["id"])
            name = str(tc.get("name") or "").strip()
            args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
            err = tc.get("parse_error")
            if err is None and self._registered_tools and name not in self._registered_tools:
                err = f"unknown_tool_name: {name!r} is not registered"
            if err is not None:
                self._audit(
                    "step_audio_2_mini_malformed_tool_call",
                    call_id=cid,
                    raw=str(tc.get("raw") or "")[:300],
                    error=err,
                )
                with self._lock:
                    self._pending_deliveries.append(
                        {
                            "call_id": cid,
                            "name": name or "malformed_tool_call",
                            "content": json.dumps({"error": err}, ensure_ascii=False),
                            "is_error": True,
                        }
                    )
                continue
            digest = hashlib.sha256(
                json.dumps({"name": name, "arguments": args}, sort_keys=True).encode("utf-8")
            ).hexdigest()
            with self._lock:
                self._call_records[cid] = {"sha256": digest, "name": name}
                self._inflight_calls.add(cid)
            emitted_calls.append(SimpleNamespace(id=cid, name=name, arguments=args))
            self._audit(
                "step_audio_2_mini_tool_call_accepted",
                logical_ms=self.logical_ms,
                call_id=cid,
                name=name,
                arguments=args,
            )

        played = base64.b64decode(res["played_pcm16_b64"])
        if len(played) != self.output_bytes_per_tick:
            raise StepAudio2MiniToolProtocolError("Companion returned unexpected output PCM byte length")
        played_rms = audioop.rms(played, 2) if played else 0
        subthreshold_tail_zeroed = False
        if 0 < played_rms <= 80:
            played = b"\x00" * len(played)
            subthreshold_tail_zeroed = True

        events = res.get("events") or []
        if events:
            self._audit(
                "native_advance",
                logical_ms=self.logical_ms,
                subthreshold_tail_zeroed=subthreshold_tail_zeroed,
                events=events,
            )

        return SimpleNamespace(
            events=[SimpleNamespace(type=e.get("type", "native_event")) for e in events if isinstance(e, dict)],
            tool_calls=emitted_calls,
            vad_events=[],
            was_truncated=bool(res.get("was_truncated", False)),
            truncated_audio_bytes=int(res.get("truncated_bytes", 0)),
            proportional_transcript="",
            get_played_agent_audio=lambda: played,
        )

    def is_output_drained(self) -> bool:
        with self._lock:
            if self._inflight_calls or self._pending_deliveries:
                return False
        return (not self._remote_in_speech) and self._remote_unplayed_bytes == 0

    def disconnect(self) -> None:
        if not self.is_connected:
            return
        sid = self.provider.session_id
        self.is_connected = False
        if sid:
            try:
                self._post("/close_session", {"session_id": sid}, timeout=15.0)
                self._audit("session_finished", session_id=sid)
            except Exception as exc:
                self._audit("session_close_error", session_id=sid, error=str(exc))

    def force_abort(self, *, reason: str = "signal_or_supervisor_cleanup") -> dict[str, Any]:
        self._audit("session_force_aborted", reason=reason)
        self.disconnect()
        return {"aborted": True, "reason": reason}
