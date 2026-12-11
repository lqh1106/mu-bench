"""Sage 1B `tool_free` loader: Sage 9B frontend + Stateful Causal-ASR DeepSeek backend.

Isolates the exact effect of stateful multi-turn backend memory + causal room-audio
ASR history on the `tool_free` track (`392` cases), compared against `Sage 1A tool_free`
(`adapters/native/sage/loader.py`, where every `<|delegate|>` call to DeepSeek is stateless
and sees only 9B's compressed `query` string).

Invariants:
- Strictly causal: only input audio committed up to `self.logical_ms` and assistant audio
  already played out up to `self.logical_ms` can be transcribed into backend context.
- Zero private/oracle leakage: no roster, speaker IDs, reference answers, or future turns.
- Aligns sub-threshold codec fade-out tails (`0 < int16_rms <= 80`) to pure silence.
"""
from __future__ import annotations

import asyncio
import audioop
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable
import urllib.request
import uuid

import numpy as np

from adapters.native.sage_tools.asr_history import CausalAudioHistoryTracker
from experiments.mu_bench.logical_time.openweight.session import NativeOutput

REPO_ROOT = Path(__file__).resolve().parents[3]


def official_noise_filter_config(config):
    """Resolve the classifier injected by Sage's official launch.check_environment."""
    config = dict(config)
    if config.get("enable_input_noise_filter"):
        spec = importlib.util.find_spec("silero_vad")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("Sage's default noise filter requires silero_vad")
        model = Path(next(iter(spec.submodule_search_locations))) / "data/silero_vad.onnx"
        if not model.is_file():
            raise FileNotFoundError("Sage's default Silero VAD ONNX model is missing")
        config["input_noise_speech_model"] = str(model)
    return config


def build_stateful_toolfree_user_turn(
    *, task_id: str, query: str, new_transcript_entries: list[dict[str, Any]]
) -> str:
    delegate_json = json.dumps(
        {"type": "delegate", "task_id": task_id, "query": query},
        ensure_ascii=False,
    )
    transcript_block = CausalAudioHistoryTracker.format_entries(new_transcript_entries)
    if not transcript_block:
        return delegate_json
    return (
        "Causal conversation audio transcript heard up to this delegation:\n"
        f"{transcript_block}\n\n"
        f"Incoming delegation:\n{delegate_json}"
    )


def default_stateful_backend_completion(
    *,
    base_url: str,
    api_key: str,
    model_name: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    max_chars: int,
    thinking: bool,
    reasoning_effort: int,
    timeout_seconds: float,
) -> str:
    schema = {
        "type": "object",
        "properties": {"content": {"type": "string", "minLength": 1, "maxLength": max_chars}},
        "required": ["content"],
        "additionalProperties": False,
    }
    payload = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "chat_template_kwargs": {
            "thinking": thinking,
            "reasoning_effort": reasoning_effort,
        },
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "spoken_answer", "schema": schema, "strict": True},
        },
    }
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if any(h in url for h in ("127.0.0.1", "localhost", "//100.", "//10.", "//192.168."))
        else urllib.request.build_opener()
    )
    with opener.open(req, timeout=timeout_seconds) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    choice = result["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError(f"Backend exhausted its {max_tokens}-token budget before completing the answer")
    raw = (choice.get("message") or {}).get("content")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Backend returned no final answer (finish_reason={choice.get('finish_reason')})")
    answer = json.loads(raw)
    if not isinstance(answer, dict) or set(answer) != {"content"}:
        raise ValueError("Backend did not return the spoken answer schema")
    content = answer["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Backend returned empty spoken content")
    content = content.strip()
    if len(content) > max_chars:
        content = content[: max_chars - 1].rstrip() + "."
    return content


class SageStatefulToolFreeNative:
    input_sample_rate = 16000
    output_sample_rate = 24000
    native_quantum_ms = 1000

    def __init__(
        self,
        config: dict[str, Any],
        *,
        asr_client: Callable[[bytes, int], str] | None = None,
        backend_requester: Callable[..., str] | None = None,
        engine_override: Any = None,
        router_override: Any = None,
    ):
        args = config["backend_args"]
        demo = Path(args["repo_path"]) / "demo"
        if str(demo) not in sys.path:
            sys.path.insert(0, str(demo))

        self.cfg = json.loads((demo / "config.example.json").read_text())
        self.cfg.update(
            frontend_model=str(Path(args["model_path"]).resolve()),
            tts_base_model=str(Path(args.get("tts_base", args["model_path"])).resolve()),
            prompt_wav=str(Path(args["ref_audio"]).resolve()),
            frontend_model_name="Sage-Interaction",
        )
        for key in ("backend_prompt", "frontend_prompt_file"):
            self.cfg[key] = str(demo / self.cfg[key])

        self._backend_api_key = os.environ.get("SAGE_BACKEND_API_KEY", "").strip()
        if args.get("backend_config"):
            settings = json.loads(Path(args["backend_config"]).read_text(encoding="utf-8"))
            unknown = set(settings) - {"backend_base_url", "backend_model_name", "api_key_file"}
            if unknown:
                raise ValueError("Unsupported Sage backend settings: " + repr(sorted(unknown)))
            for key in ("backend_base_url", "backend_model_name"):
                if key in settings:
                    self.cfg[key] = settings[key]
            if settings.get("api_key_file"):
                key_path = os.path.expandvars(settings["api_key_file"]).replace("${REPO_ROOT}", str(REPO_ROOT))
                self._backend_api_key = Path(key_path).read_text(encoding="utf-8").strip()
                os.environ["SAGE_BACKEND_API_KEY"] = self._backend_api_key

        self._asr_url = (
            args.get("asr_url")
            or os.environ.get("MUBENCH_SAGE_ASR_URL")
            or "http://127.0.0.1:19991/v1"
        )
        self._asr_key = (
            os.environ.get("MUBENCH_GATEWAY_KEY")
            or self._backend_api_key
        )
        self._asr_client = asr_client
        self._backend_requester = backend_requester or default_stateful_backend_completion

        if engine_override is not None:
            self.engine = engine_override
            self.filter = None
            self.router = router_override
        else:
            from sage_demo.audio_input import MicrophoneNoiseFilter
            from sage_demo.inference import VoiceEngine
            from sage_demo.query_routing import SpokenQueryRouter

            self.cfg = official_noise_filter_config(self.cfg)
            self.engine = VoiceEngine(self.cfg)
            self.filter = MicrophoneNoiseFilter(self.cfg) if self.cfg["enable_input_noise_filter"] else None
            self.router = SpokenQueryRouter()

        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

        self._backend_lock = threading.Lock()
        self._audio_history: CausalAudioHistoryTracker | None = None
        self._session_messages: list[dict[str, Any]] = []
        self._playout_fifo = bytearray()

        self.pending: list[dict[str, Any]] = []
        self.queries: set[str] = set()
        self.logical_ms = 0
        self.awaiting_ack = False
        self.speech_complete = True
        self.native_speaking = False
        self.reset_pending = False
        self.output_until_ms = 0

    def _build_system_prompt(self) -> str:
        limit = int(self.cfg["backend_response_max_chars"])
        base = Path(self.cfg["backend_prompt"]).read_text(encoding="utf-8").replace("{{MAX_CHARS}}", str(limit))
        supplement = (
            "\n\nStateful multi-turn context: You also receive causal transcripts of the room "
            "conversation heard so far and your own prior delegation turns in this session. "
            "Use all heard constraints, corrections, and numbers across turns when solving the query."
        )
        return base.rstrip() + supplement

    def start(self, *, seed, max_media_ms):
        del seed, max_media_ms
        self._audio_history = CausalAudioHistoryTracker(
            input_sample_rate=self.input_sample_rate,
            output_sample_rate=self.output_sample_rate,
            gateway_base_url=self._asr_url,
            gateway_api_key=self._asr_key,
            asr_client=self._asr_client,
        )
        self._session_messages = [{"role": "system", "content": self._build_system_prompt()}]
        self._playout_fifo.clear()
        self.pending.clear()
        self.queries.clear()
        self.logical_ms = 0
        self.awaiting_ack = False
        self.speech_complete = True
        self.native_speaking = False
        self.reset_pending = False
        self.output_until_ms = 0
        self.engine.begin()

    def _run_stateful_delegate_sync(
        self, task_id: str, query: str, causal_bounds: tuple[int, int, int]
    ) -> dict[str, Any]:
        from sage_demo.protocol import tool_event

        u_lim, a_lim, _t_ms = causal_bounds
        limit = int(self.cfg["backend_response_max_chars"])
        with self._backend_lock:
            assert self._audio_history is not None
            new_entries = self._audio_history.transcribe_incremental_up_to(u_lim, a_lim)
            user_content = build_stateful_toolfree_user_turn(
                task_id=task_id, query=query, new_transcript_entries=new_entries
            )
            req_messages = list(self._session_messages) + [{"role": "user", "content": user_content}]
            content = self._backend_requester(
                base_url=self.cfg["backend_base_url"],
                api_key=self._backend_api_key,
                model_name=self.cfg["backend_model_name"],
                messages=req_messages,
                max_tokens=int(self.cfg["backend_max_tokens"]),
                max_chars=limit,
                thinking=bool(self.cfg.get("backend_thinking", True)),
                reasoning_effort=int(self.cfg.get("backend_reasoning_effort", 10)),
                timeout_seconds=float(self.cfg.get("backend_timeout_seconds", 420)),
            )
            self._session_messages.append({"role": "user", "content": user_content})
            self._session_messages.append(
                {"role": "assistant", "content": json.dumps({"content": content}, ensure_ascii=False)}
            )
        payload, envelope = tool_event(task_id, query, content, "ok")
        return {"payload": payload, "event": envelope}

    async def _ask_stateful(
        self, task_id: str, query: str, causal_bounds: tuple[int, int, int]
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._run_stateful_delegate_sync, task_id, query, causal_bounds)

    def _submit(self, query: str, events: list[dict[str, Any]], causal_bounds: tuple[int, int, int]) -> None:
        from sage_demo.protocol import parse_timer_request, timer_event, tool_event

        self._release_completed_queries()
        if query in self.queries:
            events.append({"type": "sage_delegate_duplicate", "query": query})
            return
        task_id = "task_" + uuid.uuid4().hex[:12]
        if len(self.queries) >= self.cfg["max_pending_delegations"]:
            payload, envelope = tool_event(
                task_id, query, "Too many tasks are pending; please wait briefly.", "error"
            )
            self.pending.append({"payload": payload, "event": envelope})
            return
        self.queries.add(query)
        delay = parse_timer_request(query) if self.cfg["enable_scheduled_reminders"] else None
        if delay is not None:
            if delay > self.cfg["max_reminder_seconds"]:
                payload, envelope = tool_event(
                    task_id,
                    query,
                    f"Reminders can be scheduled at most {self.cfg['max_reminder_seconds']} seconds ahead.",
                    "error",
                )
                self.pending.append({"payload": payload, "event": envelope})
            else:
                content = query if query.lstrip().startswith("TimeSpeak task:") else "TimeSpeak task: " + query
                payload, envelope = timer_event(task_id, query, content, "timer_" + task_id)
                self.pending.append(
                    {"payload": payload, "event": envelope, "due_ms": self.logical_ms + int(delay * 1000)}
                )
        else:
            fut = asyncio.run_coroutine_threadsafe(
                self._ask_stateful(task_id, query, causal_bounds), self.loop
            )
            self.pending.append({"future": fut, "task_id": task_id, "query": query})
        events.append({"type": "sage_delegate_request", "task_id": task_id, "query": query, "mode": "1b_stateful"})

    def _release_completed_queries(self) -> None:
        for item in self.pending:
            if item.get("slot_released"):
                continue
            future = item.get("future")
            completed = future.done() if future is not None else (item.get("due_ms", 0) <= self.logical_ms)
            if completed:
                query = item.get("query", item.get("payload", {}).get("query"))
                self.queries.discard(query)
                item["slot_released"] = True

    def _ready(self) -> list[dict[str, Any]]:
        self._release_completed_queries()
        if (
            self.awaiting_ack
            or self.native_speaking
            or not self.speech_complete
            or self.logical_ms < self.output_until_ms
        ):
            return []
        ready, waiting = [], []
        for item in self.pending:
            future = item.get("future")
            if (future is not None and not future.done()) or item.get("due_ms", 0) > self.logical_ms:
                waiting.append(item)
                continue
            if future is not None:
                result = future.result()
                item = {"payload": result["payload"], "event": result["event"]}
            ready.append(item)
        self.pending = waiting
        return ready

    def step(self, pcm16: bytes) -> NativeOutput:
        from sage_demo.protocol import delegate_query

        waveform = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768
        self.logical_ms += self.native_quantum_ms
        processing = None
        if self.filter is not None:
            waveform, processing = self.filter.process(waveform)
        deliveries = self._ready()
        reset = self.reset_pending
        self.reset_pending = False
        if reset and self.router is not None:
            self.router.reset()
        result, audio = self.engine.step(waveform, "", deliveries, interrupt_speech=reset)
        if self.router is not None:
            result, audio = self.router.route(result, audio)
        route = result.get("query_routing", {}).get("state")
        if route in ("rerouted", "rejected"):
            self.reset_pending = True
        self.native_speaking = not result["end_of_turn"] and result["action"] == "speak" or route == "buffering"
        if result["speech_interrupted"] or reset:
            self.awaiting_ack, self.speech_complete = False, True
        action = result["action"]
        if action == "delegate":
            self.awaiting_ack = True
        elif action == "speak":
            self.awaiting_ack = False
            self.speech_complete = result.get("speech_complete", result["end_of_turn"])
        elif self.awaiting_ack:
            self.awaiting_ack = False
        events = [{"type": "sage_delegate_result", **item["payload"]} for item in deliveries]
        tail_interrupt = (
            action == "listen"
            and self.output_until_ms > self.logical_ms
            and result["input_rms"] > self.cfg["playback_interrupt_rms"]
        )
        if result["speech_interrupted"] or tail_interrupt:
            self.output_until_ms = self.logical_ms
            self._playout_fifo.clear()
            events.append({"type": "audio_interrupt", "reason": "sage_native_action"})

        pcm = b""
        if action == "speak" and audio is not None and audio.size:
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            if 0 < audioop.rms(pcm, 2) <= 80:
                pcm = b"\x00" * len(pcm)
            else:
                self.output_until_ms = max(self.output_until_ms, self.logical_ms) + round(len(audio) / 24)
                self._playout_fifo.extend(pcm)

        # Advance strictly causal 1-second playout slice (48,000 bytes @ 24kHz PCM16)
        bytes_per_out_tick = self.output_sample_rate * self.native_quantum_ms // 1000 * 2
        take = min(len(self._playout_fifo), bytes_per_out_tick)
        played_this_tick = bytes(self._playout_fifo[:take]).ljust(bytes_per_out_tick, b"\x00")
        del self._playout_fifo[:take]
        if self._audio_history is not None:
            self._audio_history.record_tick(pcm16, played_this_tick, self.logical_ms)

        if action == "delegate":
            bounds = (
                self._audio_history.snapshot_bounds()
                if self._audio_history is not None
                else (0, 0, self.logical_ms)
            )
            self._submit(delegate_query(result["text"]), events, bounds)

        result.pop("_codec_waveforms", None)
        events.append({"type": "sage_native_state", "input_processing": processing, **result})
        return NativeOutput(pcm16=pcm, diagnostic_text=result.get("text", ""), events=events)

    def finish(self) -> None:
        for item in self.pending:
            if "future" in item:
                item["future"].cancel()

        async def shutdown():
            tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        try:
            asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(timeout=5)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=5)
        self.engine.end()


SageNative = SageStatefulToolFreeNative
