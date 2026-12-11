"""Runner-side tool-augmented adapter for the 10.2B open-weight Cascade system.

Connects ``CascadeNative`` (Silero VAD + Acoustic Barge-In + Whisper-large-v3 ASR
+ CosyVoice3-0.5B TTS, 200ms quantum) with the pod-local ``Qwen/Qwen3-8B`` server
(port 19018) using Qwen3's native function calling and persistent conversation
state (including causal barge-in history truncation). Zero closed-source APIs.
"""
from __future__ import annotations

import audioop
from collections import deque
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Callable
import urllib.parse
import urllib.request
import uuid

from experiments.mu_bench.logical_time.openweight import SessionClient

CASCADE_TOOL_SYSTEM_PREFIX = """You are a real-time voice assistant in a multi-person room, operating via a streaming VAD + ASR + LLM + TTS cascade.
- Follow any spoken instructions given in the conversation. If an utterance requires you to stay silent and only listen (for example, during spoken registration/introductions before you are activated, or when participants are only speaking to each other), output [LISTEN] and do not call tools.
- Otherwise, use the registered external tools strictly according to their schemas and the protocol below. Never invent tool names, arguments, participant codes, resource IDs, or tool results.
- If a tool returns an error or authorization denial, state the denial or missing prerequisite clearly; never claim the action succeeded.
- After any needed tool calls complete, reply in concise plain spoken text (1 to 2 short sentences, at most 200 characters, no Markdown, no JSON, no bullet points)."""


class CascadeProtocolError(RuntimeError):
    """Protocol invariant violation in Cascade tool adapter."""


def _default_qwen3_chat(llm_url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        llm_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class CascadeToolAdapter:
    """Drop-in logical-time audio tool adapter for Cascade (Silero VAD + Whisper + Qwen3-8B + CosyVoice3)."""

    def __init__(
        self,
        endpoint_file,
        *,
        tick_duration_ms: int,
        seed: int,
        max_media_ms: int,
        input_sample_rate: int = 16000,
        chat_client: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        llm_url: str | None = None,
        max_tool_rounds: int = 8,
    ):
        endpoint = json.loads(Path(endpoint_file).read_text(encoding="utf-8"))
        token = Path(endpoint["api_key_file"]).read_text(encoding="utf-8").strip()
        base_url = str(endpoint["base_url"]).rstrip("/")
        self.client = SessionClient(base_url, token, timeout_seconds=endpoint.get("timeout_seconds", 1800))
        host = urllib.parse.urlparse(base_url).hostname or "127.0.0.1"
        self.llm_url = llm_url or endpoint.get("llm_url") or f"http://{host}:19018/v1/chat/completions"
        self._chat_client = chat_client or _default_qwen3_chat
        self.max_tool_rounds = max_tool_rounds

        self.tick_ms = tick_duration_ms
        self.input_sample_rate = input_sample_rate
        self.bytes_per_tick = input_sample_rate * 2 * self.tick_ms // 1000
        self.seed = seed
        self.max_media_ms = max_media_ms
        self.provider = SimpleNamespace(session_id=None)
        self.is_connected = False
        self.paused = False
        self.audit_records: list[dict[str, Any]] = []
        self._in_state = None
        self._status: dict[str, Any] = {}
        self.tool_effects: dict[str, str] = {}

        self._system_prompt = ""
        self._tool_schemas: list[dict[str, Any]] = []
        self._messages: list[dict[str, Any]] = []
        self._msg_lock = threading.RLock()
        self._lock = threading.RLock()
        self._closing = threading.Event()
        self._active_tasks: set[str] = set()
        self._workers: dict[str, threading.Thread] = {}
        self._pending_tool_calls: deque[SimpleNamespace] = deque()
        self._call_records: dict[str, dict[str, Any]] = {}
        self._tool_results: dict[str, str] = {}
        self._batches: dict[str, dict[str, Any]] = {}
        self._call_to_batch: dict[str, str] = {}
        self._completed_deliveries: deque[dict[str, Any]] = deque()
        self._fatal_error: Exception | None = None

    def _audit(self, kind: str, **kwargs: Any) -> None:
        with self._lock:
            self.audit_records.append({"type": kind, "kind": kind, **kwargs})

    def _deliver_rpc(self, *, task_id: str, query: str, content: str, status: str = "ok") -> dict[str, Any]:
        if self.client.session_id is None:
            raise RuntimeError("start required")
        return self.client._post(
            f"/sessions/{self.client.session_id}/deliver_delegate",
            {"task_id": task_id, "query": query, "content": content, "status": status},
        )

    def connect(self, system_prompt, tools, modality="audio"):
        if modality != "audio":
            raise CascadeProtocolError("CascadeToolAdapter supports audio modality only")
        if self.is_connected:
            raise RuntimeError("one persistent session only")
        declarations: list[dict[str, Any]] = []
        for tool in tools or []:
            schema = deepcopy(tool.openai_schema)
            fn = schema.get("function", schema)
            declarations.append(
                {
                    "type": "function",
                    "function": {
                        "name": fn["name"],
                        "description": fn.get("description") or fn["name"],
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
            )
        self._system_prompt = system_prompt or ""
        self._tool_schemas = declarations
        full_sys = (
            CASCADE_TOOL_SYSTEM_PREFIX + "\n\n" + self._system_prompt
            if self._system_prompt
            else CASCADE_TOOL_SYSTEM_PREFIX
        )
        self._messages = [{"role": "system", "content": full_sys}]
        self._status = self.client.start(seed=self.seed, max_media_ms=self.max_media_ms)
        self.provider.session_id = self._status["session_id"]
        self.output_sample_rate = self._status["output_sample_rate"]
        self.is_connected = True
        self._audit(
            "session_started",
            **self._status,
            provider="cascade_qwen3_8b",
            architecture="silero_vad_whisper_v3_qwen3_8b_cosyvoice3_0.5b",
            total_params_b=10.24,
            tools=[d["function"]["name"] for d in declarations],
            session_rules_in_system_text=False,
        )

    def configure_auto_response(self, enabled, **kwargs):
        self._audit(
            "cascade_registration_response_policy",
            requested_enabled=bool(enabled),
            provider_action="none",
            actual_policy="spoken_registration_rules_via_asr_and_qwen3_listen_token",
            server_auto_response_disabled=False,
        )

    def pause_logical_clock(self, reason, logical_time_ms):
        if self.paused or self._status.get("logical_ms", 0) != logical_time_ms:
            raise RuntimeError("pause not at the acknowledged media boundary")
        self.paused = True

    def resume_logical_clock(self, reason, logical_time_ms):
        if not self.paused or self._status.get("logical_ms", 0) != logical_time_ms:
            raise RuntimeError("resume cannot advance the logical clock")
        self.paused = False

    def _enqueue_tool_batch(self, task_id: str, raw_calls: list[dict[str, Any]]):
        batch_id = f"cbatch_{uuid.uuid4().hex[:10]}"
        event = threading.Event()
        expected_ids: list[str] = []
        mapping: list[tuple[str, str, str]] = []
        with self._lock:
            for item in raw_calls:
                fn = item.get("function") or {}
                name = fn.get("name")
                raw_args = fn.get("arguments", "{}")
                call_id = item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(args, dict):
                    args = {}
                digest = hashlib.sha256(json.dumps({"name": name, "arguments": args}, sort_keys=True).encode()).hexdigest()
                self._call_records[call_id] = {"sha256": digest, "name": name, "task_id": task_id}
                self._pending_tool_calls.append(SimpleNamespace(id=call_id, name=name, arguments=args))
                self._call_to_batch[call_id] = batch_id
                expected_ids.append(call_id)
                mapping.append((call_id, name, json.dumps(args, ensure_ascii=False)))
                self._audit("cascade_tool_call_queued", task_id=task_id, call_id=call_id, name=name, arguments=args)
            self._batches[batch_id] = {"expected": set(expected_ids), "received": set(), "event": event}
        return mapping, batch_id

    def _wait_for_batch(self, batch_id: str) -> bool:
        with self._lock:
            event = self._batches[batch_id]["event"]
        while not self._closing.is_set():
            if event.wait(timeout=0.1):
                return True
        return False

    def _run_utterance_worker(self, task_id: str, transcript: str) -> None:
        try:
            if self._closing.is_set():
                return
            with self._msg_lock:
                self._messages.append({"role": "user", "content": transcript})
                snapshot = list(self._messages)

            final_answer = "[LISTEN]"
            for round_idx in range(self.max_tool_rounds):
                if self._closing.is_set():
                    return
                payload: dict[str, Any] = {
                    "model": "Qwen3-8B",
                    "messages": snapshot,
                    "max_tokens": 256,
                    "temperature": 0.2,
                    "enable_thinking": False,
                }
                if self._tool_schemas:
                    payload["tools"] = self._tool_schemas
                resp = self._chat_client(self.llm_url, payload)
                msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
                tool_calls = msg.get("tool_calls") or []
                content = (msg.get("content") or "").strip()
                if not tool_calls:
                    final_answer = content or "[LISTEN]"
                    if final_answer.upper().strip(" .!,;:") not in ("[LISTEN]", "LISTEN"):
                        with self._msg_lock:
                            self._messages.append({"role": "assistant", "content": final_answer})
                    break
                mapping, batch_id = self._enqueue_tool_batch(task_id, tool_calls)
                assistant_tc_msg = {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": [
                        {"id": cid, "type": "function", "function": {"name": nm, "arguments": js}}
                        for cid, nm, js in mapping
                    ],
                }
                if not self._wait_for_batch(batch_id):
                    return
                with self._lock:
                    tool_msgs = [
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": nm,
                            "content": self._tool_results[cid],
                        }
                        for cid, nm, _ in mapping
                    ]
                with self._msg_lock:
                    self._messages.append(assistant_tc_msg)
                    self._messages.extend(tool_msgs)
                    snapshot = list(self._messages)
                self._audit("cascade_tool_round_completed", task_id=task_id, round=round_idx)
            else:
                with self._msg_lock:
                    snapshot = list(self._messages)
                resp = self._chat_client(
                    self.llm_url,
                    {
                        "model": "Qwen3-8B",
                        "messages": snapshot,
                        "max_tokens": 180,
                        "temperature": 0.2,
                        "enable_thinking": False,
                    },
                )
                final_answer = ((((resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip() or "[LISTEN]"
                if final_answer.upper().strip(" .!,;:") not in ("[LISTEN]", "LISTEN"):
                    with self._msg_lock:
                        self._messages.append({"role": "assistant", "content": final_answer})

            with self._lock:
                self._completed_deliveries.append(
                    {"task_id": task_id, "query": transcript, "content": final_answer, "status": "ok"}
                )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._fatal_error is None:
                    self._fatal_error = exc
        finally:
            with self._lock:
                self._active_tasks.discard(task_id)

    def send_tool_result(
        self,
        call_id: str,
        result: str,
        request_response: bool = True,
        is_error: bool = False,
        **kwargs: Any,
    ) -> None:
        del request_response, kwargs
        self._raise_if_failed()
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False)
        with self._lock:
            if call_id not in self._call_records:
                raise CascadeProtocolError(f"Unknown tool call_id: {call_id}")
            if call_id in self._tool_results:
                if self._tool_results[call_id] != result:
                    raise CascadeProtocolError(f"Conflicting duplicate tool result for {call_id}")
                return
            self._tool_results[call_id] = result
            self._audit("cascade_tool_result_received", call_id=call_id, is_error=bool(is_error), chars=len(result))
            bid = self._call_to_batch.get(call_id)
            if bid and bid in self._batches:
                b = self._batches[bid]
                b["received"].add(call_id)
                if b["received"] >= b["expected"]:
                    b["event"].set()

    def _flush_deliveries(self) -> None:
        while True:
            with self._lock:
                if not self._completed_deliveries:
                    break
                item = self._completed_deliveries.popleft()
            self._status = self._deliver_rpc(**item)
            self._audit("cascade_reply_delivered", task_id=item["task_id"], chars=len(item["content"]))

    def _raise_if_failed(self) -> None:
        with self._lock:
            err = self._fatal_error
        if err is not None:
            raise CascadeProtocolError(f"Cascade tool worker failed: {type(err).__name__}: {err}") from err

    def run_tick(self, audio_bytes: bytes, tick_number: int):
        import math

        if self.paused:
            raise RuntimeError("native tick requested during planning pause")
        self._raise_if_failed()
        self._flush_deliveries()

        pcm = audio_bytes
        rate = self._status["input_sample_rate"]
        if rate != self.input_sample_rate:
            pcm, self._in_state = audioop.ratecv(
                pcm, 2, 1, self.input_sample_rate, rate, self._in_state
            )
        expected = rate * self.tick_ms // 1000 * 2
        difference = expected - len(pcm)
        if difference < 0 or difference > math.ceil(rate / self.input_sample_rate) * 2:
            raise ValueError("unexpected sample-rate conversion length drift")
        pcm = pcm.ljust(expected, b"\0")
        self._status = self.client.step_pcm(pcm, tick_number * self.tick_ms)
        played = self._status.pop("assistant_pcm16")
        output_rate = self._status["output_sample_rate"]
        expected_output = output_rate * self.tick_ms // 1000 * 2
        if len(played) != expected_output:
            raise ValueError("Cascade backend returned a different logical output duration")
        raw_events = self._status.get("events", [])
        self._audit(
            "native_advance",
            logical_ms=self._status["logical_ms"],
            processed_end_ms=self._status["processed_end_ms"],
            events=raw_events,
        )

        was_truncated = False
        for ev in raw_events:
            ev_type = ev.get("type", "native") if isinstance(ev, dict) else "native"
            if isinstance(ev, dict) and ev_type == "audio_interrupt":
                was_truncated = True
            if isinstance(ev, dict) and ev_type == "cascade_barge_in_truncation":
                trunc = str(ev.get("truncated_text") or "")
                with self._msg_lock:
                    for idx in range(len(self._messages) - 1, -1, -1):
                        if self._messages[idx].get("role") == "assistant" and not self._messages[idx].get("tool_calls"):
                            self._messages[idx] = {"role": "assistant", "content": trunc}
                            break
                self._audit("cascade_history_truncated_on_barge_in", truncated_text=trunc)
            if isinstance(ev, dict) and ev_type == "sage_delegate_request" and ev.get("external"):
                tid = str(ev["task_id"])
                query = str(ev.get("query", ""))
                with self._lock:
                    if tid not in self._active_tasks and tid not in self._workers:
                        self._active_tasks.add(tid)
                        t = threading.Thread(target=self._run_utterance_worker, args=(tid, query), daemon=True)
                        self._workers[tid] = t
                        t.start()

        self._flush_deliveries()
        self._raise_if_failed()

        tool_calls: list[SimpleNamespace] = []
        with self._lock:
            while self._pending_tool_calls:
                tool_calls.append(self._pending_tool_calls.popleft())

        return SimpleNamespace(
            events=[SimpleNamespace(type=e.get("type", "native_event")) for e in raw_events if isinstance(e, dict)],
            tool_calls=tool_calls,
            vad_events=[],
            was_truncated=was_truncated,
            truncated_audio_bytes=0,
            proportional_transcript="",
            get_played_agent_audio=lambda: played,
        )

    def is_output_drained(self) -> bool:
        with self._lock:
            busy = bool(self._active_tasks or self._pending_tool_calls or self._completed_deliveries)
        return (
            not busy
            and self._status.get("unplayed_bytes", 0) == 0
            and self._status.get("buffered_input_bytes", 0) == 0
        )

    def disconnect(self) -> None:
        if not self.is_connected:
            return
        self._closing.set()
        with self._lock:
            for b in self._batches.values():
                b["event"].set()
            workers = list(self._workers.values())
        for w in workers:
            w.join(timeout=2.0)
        try:
            self._status = self.client.finish()
        finally:
            self.is_connected = False

    def force_abort(self, reason: str = "runner_signal") -> None:
        self._audit("force_abort", reason=reason)
        self.disconnect()
