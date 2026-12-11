"""Runner-side adapter for Sage 0 (Scheme 2 baseline): pure 9B direct tool calling.

NO external text backend (no DeepSeek). Tool schemas and the MuBench tool
protocol supplement are passed directly to Sage 9B's frontend system prompt at
session start. When 9B emits ``<|delegate|>{"name": ..., "arguments": ...}``,
this adapter validates and forwards the call directly to MuBench's tool engine
and returns the raw tool result JSON back to 9B via ``deliver_delegate``.
"""
from __future__ import annotations

import audioop
from collections import deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any
import uuid

from experiments.mu_bench.logical_time.openweight import SessionClient


class SageDirectToolProtocolError(RuntimeError):
    """Protocol invariant violation in Sage 0 direct tool calling."""


def parse_direct_tool_payload(raw_text: str) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Parse ``{"name": "...", "arguments": {...}}`` emitted inside ``<|delegate|>``.

    Also unwraps one level of ``{"query": "{...}"}`` if 9B wrapped the JSON tool
    call inside its pre-trained ``query`` key. Returns ``(name, arguments, error)``.
    """
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, None, f"invalid_json: {exc}"
    if not isinstance(obj, dict):
        return None, None, "payload_must_be_json_object"
    if "name" not in obj and isinstance(obj.get("query"), str):
        inner = obj["query"].strip()
        if inner.startswith("{") and inner.endswith("}"):
            try:
                inner_obj = json.loads(inner)
                if isinstance(inner_obj, dict) and "name" in inner_obj:
                    obj = inner_obj
            except json.JSONDecodeError:
                pass
    name = obj.get("name")
    arguments = obj.get("arguments")
    if not isinstance(name, str) or not name.strip():
        return None, None, 'missing_or_invalid_field: expected {"name": "<tool_name>", "arguments": {...}}'
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            return None, None, f"invalid_arguments_json_string: {exc}"
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return None, None, "invalid_arguments: arguments must be a JSON object"
    return name.strip(), arguments, None


class SageDirectToolAdapter:
    """Drop-in logical-time audio adapter for Sage 0 (pure 9B direct tool calling)."""

    def __init__(
        self,
        endpoint_file,
        *,
        tick_duration_ms: int,
        seed: int,
        max_media_ms: int,
        input_sample_rate: int = 16000,
    ):
        endpoint = json.loads(Path(endpoint_file).read_text(encoding="utf-8"))
        protocol = endpoint.get("protocol")
        if (
            protocol is None
            and endpoint.get("schema_version") == "mu-bench-worker-endpoint-v2"
            and endpoint.get("native_quantum_ms") is not None
            and endpoint.get("api_key_file")
            and endpoint.get("base_url")
        ):
            protocol = "mu-single-session-logical-v14.0"
        if protocol != "mu-single-session-logical-v14.0":
            raise ValueError("refusing a legacy whole-track worker endpoint")
        token = Path(endpoint["api_key_file"]).read_text(encoding="utf-8").strip()
        self.client = SessionClient(
            endpoint["base_url"],
            token,
            timeout_seconds=endpoint.get("timeout_seconds", 1800),
        )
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

        self._lock = threading.Lock()
        self._registered_tools: set[str] = set()
        self._call_records: dict[str, dict[str, Any]] = {}
        self._tool_results: dict[str, str] = {}
        self._inflight_calls: set[str] = set()
        self._completed_deliveries: deque[dict[str, Any]] = deque()

    def _audit(self, kind: str, **kwargs: Any) -> None:
        with self._lock:
            self.audit_records.append({"type": kind, "kind": kind, **kwargs})

    def _start_with_prompt_suffix(self, suffix: str) -> dict[str, Any]:
        if self.client.session_id is not None:
            raise RuntimeError("a client owns exactly one conversation")
        payload = {
            "seed": self.seed,
            "max_media_ms": self.max_media_ms,
            "request_id": uuid.uuid4().hex,
            "frontend_prompt_suffix": suffix,
        }
        result = self.client._post("/sessions", payload)
        self.client.session_id = result["session_id"]
        return result

    def _deliver_delegate_rpc(
        self, *, task_id: str, query: str, content: str, status: str = "ok"
    ) -> dict[str, Any]:
        if self.client.session_id is None:
            raise RuntimeError("start required")
        return self.client._post(
            f"/sessions/{self.client.session_id}/deliver_delegate",
            {"task_id": task_id, "query": query, "content": content, "status": status},
        )

    def connect(self, system_prompt, tools, modality="audio"):
        if modality != "audio":
            raise SageDirectToolProtocolError("SageDirectToolAdapter supports audio modality only")
        if self.is_connected:
            raise RuntimeError("one persistent session only")
        declarations: list[dict[str, Any]] = []
        seen: set[str] = set()
        for tool in tools or []:
            schema = deepcopy(tool.openai_schema)
            function = schema.get("function", schema)
            name = function["name"]
            if name in seen:
                raise SageDirectToolProtocolError(f"Duplicate registered function name: {name}")
            seen.add(name)
            declarations.append(
                {
                    "name": name,
                    "description": function.get("description") or name,
                    "parameters": function.get("parameters", {"type": "object", "properties": {}}),
                }
            )
        self._registered_tools = seen
        parts: list[str] = []
        if declarations:
            parts.append(
                "Registered callable tools (invoke via <|delegate|>{\"name\": \"...\", \"arguments\": {...}}):\n"
                + json.dumps(declarations, ensure_ascii=False, indent=2)
            )
        if system_prompt:
            parts.append(system_prompt.strip())
        suffix = "\n\n".join(parts)

        self._status = self._start_with_prompt_suffix(suffix)
        self.provider.session_id = self._status["session_id"]
        self.output_sample_rate = self._status["output_sample_rate"]
        self.is_connected = True
        self._audit(
            "session_started",
            **self._status,
            provider="sage_0",
            delegation_mode="frontend_direct_tool_calling_v1",
            backend_model=None,
            tools=sorted(seen),
            custom_prompt=bool(suffix),
            custom_prompt_scope="tool_contract_and_authored_initial_context",
            session_rules_in_system_text=False,
        )

    def configure_auto_response(self, enabled, **kwargs):
        self._audit(
            "sage_registration_response_policy",
            requested_enabled=bool(enabled),
            provider_action="none",
            actual_policy="native_audio_with_spoken_registration_rules",
            server_auto_response_disabled=False,
        )

    def pause_logical_clock(self, reason, logical_time_ms):
        if self.paused or self._status.get("logical_ms", 0) != logical_time_ms:
            raise RuntimeError("pause not at the acknowledged media boundary")
        self.paused = True
        self._audit(
            "planning_pause",
            logical_ms=logical_time_ms,
            reason=reason,
            barrier="completed_synchronous_advance_rpc",
        )

    def resume_logical_clock(self, reason, logical_time_ms):
        if not self.paused or self._status.get("logical_ms", 0) != logical_time_ms:
            raise RuntimeError("resume cannot advance the logical clock")
        self.paused = False

    def send_tool_result(self, call_id, result, request_response=True, is_error=False):
        del request_response
        with self._lock:
            rec = self._call_records.get(call_id)
            if rec is None:
                raise SageDirectToolProtocolError(f"Cannot submit a result for unknown call_id: {call_id}")
            result_str = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            old = self._tool_results.get(call_id)
            if old is not None:
                if old != result_str:
                    raise SageDirectToolProtocolError(
                        f"One call_id cannot receive different results: {call_id}"
                    )
                self.audit_records.append(
                    {
                        "type": "sage_duplicate_tool_result_ignored",
                        "kind": "sage_duplicate_tool_result_ignored",
                        "call_id": call_id,
                    }
                )
                return
            self._tool_results[call_id] = result_str
            self._inflight_calls.discard(call_id)
            self._completed_deliveries.append(
                {
                    "task_id": call_id,
                    "query": rec["name"],
                    "content": result_str,
                    "status": "error" if is_error else "ok",
                }
            )
            self.audit_records.append(
                {
                    "type": "sage_direct_tool_result_queued",
                    "kind": "sage_direct_tool_result_queued",
                    "call_id": call_id,
                    "name": rec["name"],
                    "is_error": bool(is_error),
                    "result_chars": len(result_str),
                }
            )

    def run_tick(self, user_audio, tick_number):
        if self.paused or not self.is_connected:
            raise RuntimeError("session is paused or disconnected")
        if len(user_audio) != self.bytes_per_tick:
            raise ValueError("wrong logical audio tick size")

        # 1. Deliver any tool results back to Sage 9B before stepping this tick.
        to_deliver: list[dict[str, Any]] = []
        with self._lock:
            while self._completed_deliveries:
                to_deliver.append(self._completed_deliveries.popleft())
        for item in to_deliver:
            self._status = self._deliver_delegate_rpc(
                task_id=item["task_id"],
                query=item["query"],
                content=item["content"],
                status=item["status"],
            )
            self._audit(
                "sage_direct_tool_result_delivered",
                logical_ms=self._status.get("logical_ms"),
                task_id=item["task_id"],
                status=item["status"],
                content_chars=len(item["content"]),
            )

        # 2. Advance Sage 9B by one logical tick.
        pcm = user_audio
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
        output_pcm = self._status.pop("assistant_pcm16")
        output_rate = self._status["output_sample_rate"]
        played = output_pcm
        expected_output = output_rate * self.tick_ms // 1000 * 2
        if len(played) != expected_output:
            raise ValueError("GPU returned a different logical output duration")
        played_rms = audioop.rms(played, 2) if played else 0
        subthreshold_tail_zeroed = False
        if 0 < played_rms <= 80:
            played = b"\x00" * len(played)
            subthreshold_tail_zeroed = True
        events = self._status.get("events", [])
        self._audit(
            "native_advance",
            logical_ms=self._status["logical_ms"],
            processed_end_ms=self._status["processed_end_ms"],
            input_conversion_padding_bytes=difference,
            subthreshold_tail_zeroed=subthreshold_tail_zeroed,
            subthreshold_rms_int16=played_rms if subthreshold_tail_zeroed else None,
            events=events,
        )

        # 3. Parse any direct 9B <|delegate|> payloads into real MuBench tool calls.
        calls: list[SimpleNamespace] = []
        for ev in events:
            if ev.get("type") != "sage_direct_tool_request" or ev.get("external") is not True:
                continue
            task_id = ev["task_id"]
            raw_text = ev.get("raw_text", "")
            name, arguments, err = parse_direct_tool_payload(raw_text)
            if err is None and self._registered_tools and name not in self._registered_tools:
                err = f"unknown_tool_name: {name!r} is not registered"
            if err is not None:
                self._audit(
                    "sage_direct_malformed_call",
                    task_id=task_id,
                    raw_text=raw_text[:400],
                    error=err,
                )
                with self._lock:
                    self._completed_deliveries.append(
                        {
                            "task_id": task_id,
                            "query": raw_text[:120] or "malformed_tool_call",
                            "content": json.dumps({"error": err}, ensure_ascii=False),
                            "status": "error",
                        }
                    )
                continue
            digest = hashlib.sha256(
                json.dumps({"name": name, "arguments": arguments}, sort_keys=True).encode("utf-8")
            ).hexdigest()
            with self._lock:
                old = self._call_records.get(task_id)
                if old is not None:
                    if old["sha256"] != digest:
                        raise SageDirectToolProtocolError(f"Repeated task_id changed arguments: {task_id}")
                    continue
                self._call_records[task_id] = {"sha256": digest, "name": name}
                self._inflight_calls.add(task_id)
            calls.append(SimpleNamespace(id=task_id, name=name, arguments=arguments))
            self._audit(
                "sage_direct_tool_call_accepted",
                call_id=task_id,
                name=name,
                arguments=arguments,
            )

        return SimpleNamespace(
            events=[SimpleNamespace(type=e.get("type", "native_event")) for e in events],
            tool_calls=calls,
            vad_events=[],
            was_truncated=False,
            truncated_audio_bytes=0,
            proportional_transcript="",
            get_played_agent_audio=lambda: played,
        )

    def is_output_drained(self) -> bool:
        with self._lock:
            if self._inflight_calls or self._completed_deliveries:
                return False
        return (
            self._status.get("pending_output_samples", 0) == 0
            or self._status.get("pending_output_rms_int16", float("inf")) <= 80
        )

    def disconnect(self):
        if self.is_connected:
            try:
                self._audit("session_finished", **self.client.finish())
            except Exception as finish_error:
                try:
                    abort = self.client.abort() if hasattr(self.client, "abort") else None
                    self._audit(
                        "session_aborted_after_finish_error",
                        **(abort or {"aborted": False}),
                    )
                except Exception as abort_error:
                    self._audit(
                        "session_abort_failed",
                        finish_error=type(finish_error).__name__,
                        abort_error=type(abort_error).__name__,
                    )
                raise
            finally:
                self.is_connected = False

    def force_abort(self, *, reason: str = "signal_or_supervisor_cleanup"):
        if not getattr(self, "is_connected", False) and not getattr(self.client, "session_id", None):
            return {"aborted": False, "reason": reason, "already_disconnected": True}
        try:
            if hasattr(self.client, "abort") and self.client.session_id is not None:
                result = self.client.abort()
                self._audit(
                    "session_force_aborted",
                    reason=reason,
                    **(result if isinstance(result, dict) else {}),
                )
                self.is_connected = False
                return {"aborted": True, "reason": reason, "result": result}
            self.disconnect()
            return {"aborted": True, "reason": reason, "via": "disconnect"}
        except Exception as exc:  # noqa: BLE001
            self.is_connected = False
            return {"aborted": False, "reason": reason, "error_type": type(exc).__name__, "error": str(exc)}
