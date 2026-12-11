"""Runner-side Sage-Interaction tool-augmented adapter (Scheme 1A).

Bridges Sage's 1s logical-time native GPU voice frontend (``SageToolNative``)
with Sage's stateless text backend (``deepseek-v4.1-flash``) equipped with
MuBench's real ``tools`` schemas and tool-protocol supplement.

All tool executions happen exclusively inside MuBench's runner/authorization
engine via ``run_tick().tool_calls`` -> ``send_tool_result()``. The backend
never fabricates tool results or bypasses ``caller_id`` / ACL enforcement.
"""
from __future__ import annotations

import audioop
from collections import deque
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import uuid

from experiments.mu_bench.logical_time.openweight import SessionClient

from adapters.native.sage_tools.asr_history import CausalAudioHistoryTracker

ROOT = Path(__file__).resolve().parents[3]

SAGE_TOOL_BACKEND_SYSTEM_PREFIX = """You are the specialist backend behind Sage-Interaction, a real-time voice assistant.
The voice frontend listens to a live multi-user audio conversation, delegates operational or complex requests in {"type":"delegate","task_id":"...","query":"..."}, and speaks your final answer aloud.

You have access to the registered external tools listed below.
- Use the registered tools whenever the delegated request requires looking up, verifying, creating, modifying, canceling, or recording operational state or speaker attribution.
- Follow every tool schema and protocol rule strictly. Never invent tool names, arguments, participant codes, resource IDs, or tool results.
- If a tool returns an error or authorization denial, report the denial or missing prerequisite clearly; never claim the action succeeded and never retry an identical failing call without new information.
- If essential details (such as which participant requested an action or a required identifier) are missing from the query, briefly ask for them instead of guessing.
- When you have the final answer (after any needed tool calls finish), respond with plain spoken text: give the conclusion FIRST in one concise sentence, at most 180 characters, matching the query's language, with no Markdown, no JSON wrapper, and no action tokens."""

SAGE_TOOL_BACKEND_SYSTEM_PREFIX_1B = (
    SAGE_TOOL_BACKEND_SYSTEM_PREFIX
    + """

Stateful causal conversation history (Sage 1B):
- You maintain persistent memory across delegations within this conversation, including prior tool calls, tool results, and incremental ASR transcripts of all user/room and assistant audio heard strictly up to each delegation timestamp.
- Use details from the earlier heard audio transcripts (such as participant introductions, public participant codes like p01/p02, stated booking/order IDs, and prior tool outputs) when filling tool arguments and answering, without inventing unstated facts."""
)


class SageToolProtocolError(RuntimeError):
    """Protocol or transport invariant violation in Sage tool delegation."""


def _is_private_or_loopback(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    return host.startswith(("100.", "10.", "192.168.", "172."))


def _normalize_spoken_answer(raw: str, max_chars: int = 240) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = " ".join(lines).strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("content"), str):
                text = parsed["content"].strip()
        except json.JSONDecodeError:
            pass
    text = " ".join(text.split())
    if len(text) > max_chars:
        cut = text[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
        text = (cut or text[:max_chars]).rstrip() + "."
    return text


def _load_backend_settings(backend_config_path: str | Path | None) -> dict[str, Any]:
    path = Path(
        backend_config_path
        or os.environ.get("MUBENCH_SAGE_BACKEND_CONFIG")
        or (ROOT / "env/private/sage.backend.json")
    )
    settings = json.loads(path.read_text(encoding="utf-8"))
    base_url = str(settings["backend_base_url"]).rstrip("/")
    model_name = str(settings["backend_model_name"])
    key_raw = str(settings.get("api_key_file", ""))
    api_key = ""
    if key_raw:
        key_path = Path(os.path.expandvars(key_raw).replace("${REPO_ROOT}", str(ROOT)))
        api_key = key_path.read_text(encoding="utf-8").strip()
    return {
        "backend_base_url": base_url,
        "backend_model_name": model_name,
        "api_key": api_key,
        "timeout_seconds": float(settings.get("backend_timeout_seconds", 120)),
        "temperature": float(settings.get("backend_temperature", 0.3)),
        "max_tokens": int(settings.get("backend_max_tokens", 4096)),
        "thinking": bool(settings.get("backend_thinking", True)),
        "reasoning_effort": settings.get("backend_reasoning_effort", 10),
        "max_tool_rounds": int(settings.get("max_tool_rounds", 8)),
        "max_spoken_chars": int(settings.get("max_spoken_chars", 240)),
        "config_path": str(path),
    }


def _default_chat_completion(settings: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    url = settings["backend_base_url"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.get("api_key"):
        headers["Authorization"] = "Bearer " + settings["api_key"]
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_private_or_loopback(url)
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=settings["timeout_seconds"]) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read(65536).decode("utf-8", errors="replace")
        raise SageToolProtocolError(f"Sage backend HTTP {exc.code}: {body[:500]}") from exc


class SageToolAdapter:
    """Drop-in logical-time audio adapter for Sage + backend tool calling."""

    def __init__(
        self,
        endpoint_file,
        *,
        tick_duration_ms: int,
        seed: int,
        max_media_ms: int,
        input_sample_rate: int = 16000,
        backend_config: str | Path | None = None,
        chat_client: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
        history_mode: str | None = None,
        asr_client: Callable[[bytes, int], str] | None = None,
        force_listen_registration: bool | None = None,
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

        env_mode = (os.environ.get("MUBENCH_SAGE_DELEGATION_MODE") or "").strip().lower()
        resolved_mode = (history_mode or env_mode or "1a").strip().lower()
        self.ablation_tag: str | None = None
        if resolved_mode in ("1a", "stateless"):
            self.history_mode = "stateless"
            self.force_listen_registration = bool(force_listen_registration) if force_listen_registration is not None else False
            if self.force_listen_registration:
                self.ablation_tag = "1a-force_listen"
        elif resolved_mode in ("1a-force_listen", "1a_force_listen"):
            self.history_mode = "stateless"
            self.force_listen_registration = True if force_listen_registration is None else bool(force_listen_registration)
            self.ablation_tag = "1a-force_listen" if self.force_listen_registration else None
        elif resolved_mode in ("1b", "stateful", "stateful_history"):
            self.history_mode = "stateful"
            self.force_listen_registration = bool(force_listen_registration) if force_listen_registration is not None else False
        else:
            raise ValueError(f"Unsupported Sage delegation history_mode: {resolved_mode!r}")

        self._backend_settings = (
            _load_backend_settings(backend_config)
            if chat_client is None or backend_config is not None
            else {
                "backend_base_url": "stub://backend",
                "backend_model_name": "deepseek-v4.1-flash",
                "api_key": "",
                "timeout_seconds": 60.0,
                "temperature": 0.3,
                "max_tokens": 4096,
                "thinking": True,
                "reasoning_effort": 10,
                "max_tool_rounds": 8,
                "max_spoken_chars": 240,
                "config_path": "injected_test_client",
            }
        )
        self._chat_client = chat_client or _default_chat_completion
        self._asr_client = asr_client
        self._audio_history: CausalAudioHistoryTracker | None = None
        self._session_messages: list[dict[str, Any]] = []
        self._history_lock = threading.Lock()

        self._system_prompt = ""
        self._tool_schemas: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._workers: dict[str, threading.Thread] = {}
        self._active_tasks: set[str] = set()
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

    def _deliver_delegate_rpc(self, *, task_id: str, query: str, content: str, status: str = "ok") -> dict[str, Any]:
        if self.client.session_id is None:
            raise RuntimeError("start required")
        return self.client._post(
            f"/sessions/{self.client.session_id}/deliver_delegate",
            {"task_id": task_id, "query": query, "content": content, "status": status},
        )

    def _set_auto_response_rpc(self, *, enabled: bool) -> dict[str, Any]:
        if self.client.session_id is None:
            raise RuntimeError("start required")
        return self.client._post(
            f"/sessions/{self.client.session_id}/set_auto_response",
            {"enabled": bool(enabled)},
        )

    def connect(self, system_prompt, tools, modality="audio"):
        if modality != "audio":
            raise SageToolProtocolError("SageToolAdapter supports audio modality only")
        if self.is_connected:
            raise RuntimeError("one persistent session only")
        declarations: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for tool in tools or []:
            schema = deepcopy(tool.openai_schema)
            function = schema.get("function", schema)
            name = function["name"]
            if name in seen_names:
                raise SageToolProtocolError(f"Duplicate registered function name: {name}")
            seen_names.add(name)
            declarations.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": function.get("description") or name,
                        "parameters": function.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
            )
        self._system_prompt = system_prompt or ""
        self._tool_schemas = declarations
        self._status = self.client.start(seed=self.seed, max_media_ms=self.max_media_ms)
        self.provider.session_id = self._status["session_id"]
        self.output_sample_rate = self._status["output_sample_rate"]
        if self.history_mode == "stateful":
            asr_url = (os.environ.get("MUBENCH_SAGE_ASR_URL") or "").strip()
            asr_key = (os.environ.get("MUBENCH_GATEWAY_KEY") or "").strip()
            if not asr_url and asr_key and hasattr(self.client, "base_url"):
                import urllib.parse as _up

                parsed_ep = _up.urlparse(str(self.client.base_url))
                if parsed_ep.hostname and parsed_ep.port == 19008:
                    asr_url = f"http://{parsed_ep.hostname}:19991/v1"
            if not asr_url:
                asr_url = self._backend_settings["backend_base_url"]
            if not asr_key:
                asr_key = self._backend_settings["api_key"]
            self._audio_history = CausalAudioHistoryTracker(
                input_sample_rate=self.input_sample_rate,
                output_sample_rate=self.output_sample_rate,
                gateway_base_url=asr_url,
                gateway_api_key=asr_key,
                asr_client=self._asr_client,
            )
            self._session_messages = [{"role": "system", "content": self._backend_system_message()}]
        self.is_connected = True
        self._audit(
            "session_started",
            **self._status,
            provider=(
                "sage_1a_force_listen"
                if self.ablation_tag == "1a-force_listen"
                else ("sage_1b" if self.history_mode == "stateful" else "sage_tools")
            ),
            delegation_mode=(
                "backend_tool_calling_stateless_force_listen_ablation_v1"
                if self.ablation_tag == "1a-force_listen"
                else (
                    "backend_tool_calling_stateful_history_v1"
                    if self.history_mode == "stateful"
                    else "backend_tool_calling_stateless_v1"
                )
            ),
            history_mode=self.history_mode,
            ablation=self.ablation_tag,
            force_listen_registration=self.force_listen_registration,
            backend_model=self._backend_settings["backend_model_name"],
            tools=[d["function"]["name"] for d in declarations],
            custom_prompt=bool(self._system_prompt),
            custom_prompt_scope="tool_contract_and_authored_initial_context",
            session_rules_in_system_text=False,
        )

    def configure_auto_response(self, enabled, **kwargs):
        if self.force_listen_registration:
            ack = self._set_auto_response_rpc(enabled=bool(enabled))
            self._audit(
                "sage_registration_response_policy",
                requested_enabled=bool(enabled),
                provider_action="server_force_listen_toggle",
                actual_policy="ablation_1a_force_listen_registration_lock",
                ablation=self.ablation_tag or "1a-force_listen",
                server_auto_response_disabled=not bool(enabled),
                server_ack=ack.get("auto_response_ack", ack),
            )
            return
        # Sage's 9B frontend decides autonomously per 1s unit; record honestly.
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

    def _backend_system_message(self) -> str:
        prefix = (
            SAGE_TOOL_BACKEND_SYSTEM_PREFIX_1B
            if self.history_mode == "stateful"
            else SAGE_TOOL_BACKEND_SYSTEM_PREFIX
        )
        if self._system_prompt:
            return prefix + "\n\n" + self._system_prompt
        return prefix

    def _enqueue_tool_batch(
        self, task_id: str, raw_calls: list[dict[str, Any]]
    ) -> tuple[list[tuple[str, str | None, str | None]], str | None]:
        """Enqueue valid tool calls for runner execution; return (mapping, batch_id)."""
        batch_id = f"batch_{uuid.uuid4().hex[:10]}"
        batch_event = threading.Event()
        expected_ids: set[str] = set()
        mapping: list[tuple[str, str | None, str | None]] = []
        with self._lock:
            for idx, tc in enumerate(raw_calls):
                raw_id = str(tc.get("id") or f"call_{idx}_{uuid.uuid4().hex[:8]}")
                fn = tc.get("function") or {}
                name = fn.get("name")
                raw_args = fn.get("arguments", "{}")
                if not isinstance(name, str) or not name:
                    mapping.append((raw_id, None, json.dumps({"error": "tool_call_missing_name"})))
                    continue
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError as exc:
                    self.audit_records.append(
                        {
                            "type": "sage_backend_malformed_tool_args",
                            "kind": "sage_backend_malformed_tool_args",
                            "task_id": task_id,
                            "name": name,
                            "error": str(exc),
                        }
                    )
                    mapping.append(
                        (raw_id, None, json.dumps({"error": f"invalid_json_arguments: {exc}"}))
                    )
                    continue
                if not isinstance(parsed, dict):
                    mapping.append(
                        (raw_id, None, json.dumps({"error": "invalid_arguments: must be a JSON object"}))
                    )
                    continue
                call_id = f"{task_id}__{raw_id}"
                digest = hashlib.sha256(
                    json.dumps({"name": name, "arguments": parsed}, sort_keys=True).encode("utf-8")
                ).hexdigest()
                old = self._call_records.get(call_id)
                if old is not None:
                    if old["sha256"] != digest:
                        raise SageToolProtocolError(f"Repeated call_id changed arguments: {call_id}")
                    mapping.append((raw_id, call_id, None))
                    continue
                self._call_records[call_id] = {
                    "sha256": digest,
                    "name": name,
                    "task_id": task_id,
                    "raw_id": raw_id,
                }
                self._call_to_batch[call_id] = batch_id
                expected_ids.add(call_id)
                self._pending_tool_calls.append(SimpleNamespace(id=call_id, name=name, arguments=parsed))
                mapping.append((raw_id, call_id, None))
                self.audit_records.append(
                    {
                        "type": "sage_tool_call_queued",
                        "kind": "sage_tool_call_queued",
                        "task_id": task_id,
                        "call_id": call_id,
                        "name": name,
                        "arguments": parsed,
                    }
                )
            if expected_ids:
                self._batches[batch_id] = {
                    "event": batch_event,
                    "expected": expected_ids,
                    "received": set(),
                }
                return mapping, batch_id
        return mapping, None

    def _run_delegate_worker(
        self,
        task_id: str,
        query: str,
        causal_bounds: tuple[int, int, int] | None = None,
    ) -> None:
        started = time.monotonic()
        settings = self._backend_settings
        if self.history_mode == "stateful":
            # Serialize stateful backend turns so session_messages and ASR cursors stay strictly causal.
            with self._history_lock:
                if self._closing.is_set():
                    with self._lock:
                        self._active_tasks.discard(task_id)
                    return
                self._execute_delegate_loop(task_id, query, causal_bounds, started, settings)
        else:
            self._execute_delegate_loop(task_id, query, causal_bounds, started, settings)

    def _execute_delegate_loop(
        self,
        task_id: str,
        query: str,
        causal_bounds: tuple[int, int, int] | None,
        started: float,
        settings: dict[str, Any],
    ) -> None:
        rounds = 0
        total_tool_calls = 0
        new_transcript_entries: list[dict[str, Any]] = []
        try:
            delegate_payload_str = json.dumps(
                {"type": "delegate", "task_id": task_id, "query": query},
                ensure_ascii=False,
            )
            if self.history_mode == "stateful":
                if self._audio_history is not None and causal_bounds is not None:
                    u_bytes, a_bytes, snap_ms = causal_bounds
                    new_transcript_entries = self._audio_history.transcribe_incremental_up_to(
                        u_bytes, a_bytes
                    )
                    transcript_text = CausalAudioHistoryTracker.format_entries(new_transcript_entries)
                    self._audit(
                        "sage_1b_causal_asr_updated",
                        task_id=task_id,
                        snapshot_logical_ms=snap_ms,
                        new_segments=len(new_transcript_entries),
                        transcript_chars=len(transcript_text),
                    )
                else:
                    transcript_text = ""
                user_turn_content = (
                    f"New causal audio transcript up to this delegation:\n{transcript_text}\n\n"
                    f"Delegation request:\n{delegate_payload_str}"
                    if transcript_text
                    else f"Delegation request:\n{delegate_payload_str}"
                )
                self._session_messages.append({"role": "user", "content": user_turn_content})
                messages = self._session_messages
            else:
                messages = [
                    {"role": "system", "content": self._backend_system_message()},
                    {"role": "user", "content": delegate_payload_str},
                ]

            max_rounds = settings["max_tool_rounds"]
            final_text = ""
            while not self._closing.is_set():
                rounds += 1
                allow_tools = bool(self._tool_schemas) and rounds <= max_rounds
                payload: dict[str, Any] = {
                    "model": settings["backend_model_name"],
                    "messages": messages,
                    "temperature": settings["temperature"],
                    "max_tokens": settings["max_tokens"],
                    "chat_template_kwargs": {
                        "thinking": settings["thinking"],
                        "reasoning_effort": settings["reasoning_effort"],
                    },
                }
                if allow_tools:
                    payload["tools"] = self._tool_schemas
                elif rounds > max_rounds:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Tool round budget reached. Provide one concise spoken final summary (<=180 chars) of what succeeded or failed without calling more tools.",
                        }
                    )
                response = self._chat_client(settings, payload)
                if self._closing.is_set():
                    return
                choice = response["choices"][0]
                message = choice["message"]
                raw_calls = message.get("tool_calls") or []
                if raw_calls and allow_tools:
                    total_tool_calls += len(raw_calls)
                    messages.append(
                        {
                            "role": "assistant",
                            "content": message.get("content") or "",
                            "tool_calls": raw_calls,
                        }
                    )
                    mapping, batch_id = self._enqueue_tool_batch(task_id, raw_calls)
                    if batch_id is not None:
                        batch_event = self._batches[batch_id]["event"]
                        while not batch_event.is_set():
                            if self._closing.is_set():
                                return
                            batch_event.wait(timeout=0.1)
                        with self._lock:
                            self._batches.pop(batch_id, None)
                    for raw_id, call_id, immediate_err in mapping:
                        if immediate_err is not None:
                            out_str = immediate_err
                        else:
                            with self._lock:
                                out_str = self._tool_results[call_id]
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": raw_id,
                                "content": out_str,
                            }
                        )
                    continue

                raw_content = message.get("content") or ""
                final_text = _normalize_spoken_answer(
                    raw_content, max_chars=settings["max_spoken_chars"]
                )
                if not final_text:
                    raise SageToolProtocolError(
                        f"Sage backend returned empty final answer (finish_reason={choice.get('finish_reason')})"
                    )
                if self.history_mode == "stateful":
                    messages.append({"role": "assistant", "content": final_text})
                break

            if self._closing.is_set():
                return
            with self._lock:
                self._completed_deliveries.append(
                    {
                        "task_id": task_id,
                        "query": query,
                        "content": final_text,
                        "status": "ok",
                    }
                )
            self._audit(
                "sage_backend_completed",
                task_id=task_id,
                history_mode=self.history_mode,
                rounds=rounds,
                tool_calls=total_tool_calls,
                session_message_count=len(messages),
                elapsed_seconds=round(time.monotonic() - started, 3),
                content_chars=len(final_text),
            )
        except Exception as exc:  # noqa: BLE001
            if not self._closing.is_set():
                with self._lock:
                    if self._fatal_error is None:
                        self._fatal_error = exc
                self._audit(
                    "sage_backend_error",
                    task_id=task_id,
                    rounds=rounds,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
        finally:
            with self._lock:
                self._active_tasks.discard(task_id)

    def send_tool_result(self, call_id, result, request_response=True, is_error=False):
        del request_response
        with self._lock:
            if call_id not in self._call_records:
                raise SageToolProtocolError(f"Cannot submit a result for unknown call_id: {call_id}")
            result_str = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            old = self._tool_results.get(call_id)
            if old is not None:
                if old != result_str:
                    raise SageToolProtocolError(f"One call_id cannot receive different results: {call_id}")
                self.audit_records.append(
                    {
                        "type": "sage_duplicate_tool_result_ignored",
                        "kind": "sage_duplicate_tool_result_ignored",
                        "call_id": call_id,
                    }
                )
                return
            self._tool_results[call_id] = result_str
            self.audit_records.append(
                {
                    "type": "sage_tool_result_received",
                    "kind": "sage_tool_result_received",
                    "call_id": call_id,
                    "is_error": bool(is_error),
                    "result_chars": len(result_str),
                }
            )
            batch_id = self._call_to_batch.get(call_id)
            if batch_id and batch_id in self._batches:
                batch = self._batches[batch_id]
                batch["received"].add(call_id)
                if batch["received"] >= batch["expected"]:
                    batch["event"].set()

    def _spawn_delegate(
        self, task_id: str, query: str, causal_bounds: tuple[int, int, int] | None = None
    ) -> None:
        with self._lock:
            if task_id in self._workers:
                return
            self._active_tasks.add(task_id)
            worker = threading.Thread(
                target=self._run_delegate_worker,
                args=(task_id, query, causal_bounds),
                daemon=True,
                name=f"sage-tool-backend-{task_id}",
            )
            self._workers[task_id] = worker
        worker.start()

    def run_tick(self, user_audio, tick_number):
        if self.paused or not self.is_connected:
            raise RuntimeError("session is paused or disconnected")
        with self._lock:
            fatal = self._fatal_error
        if fatal is not None:
            raise fatal
        if len(user_audio) != self.bytes_per_tick:
            raise ValueError("wrong logical audio tick size")

        # 1. Deliver any completed backend answers to GPU pod before stepping this tick.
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
                "sage_delegate_delivered_to_frontend",
                logical_ms=self._status.get("logical_ms"),
                task_id=item["task_id"],
                status=item["status"],
                content_chars=len(item["content"]),
            )

        # 2. Advance remote GPU Sage frontend by exactly one logical tick.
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
        if self._audio_history is not None:
            self._audio_history.record_tick(user_audio, played, int(self._status["logical_ms"]))

        # 3. Launch async backend tool worker for any new external delegation.
        for ev in events:
            if ev.get("type") == "sage_delegate_request" and ev.get("external") is True:
                bounds = self._audio_history.snapshot_bounds() if self._audio_history is not None else None
                self._spawn_delegate(ev["task_id"], ev["query"], causal_bounds=bounds)

        # 4. Re-check fatal errors and drain queued tool calls for runner execution.
        with self._lock:
            fatal = self._fatal_error
            calls: list[SimpleNamespace] = []
            while self._pending_tool_calls:
                calls.append(self._pending_tool_calls.popleft())
        if fatal is not None:
            raise fatal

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
            backend_busy = bool(
                self._active_tasks or self._pending_tool_calls or self._completed_deliveries
            )
        if backend_busy:
            return False
        return (
            self._status.get("pending_output_samples", 0) == 0
            or self._status.get("pending_output_rms_int16", float("inf")) <= 80
        )

    def _stop_workers(self) -> None:
        self._closing.set()
        with self._lock:
            for batch in self._batches.values():
                batch["event"].set()
            workers = list(self._workers.values())
        for w in workers:
            w.join(timeout=3.0)

    def disconnect(self):
        self._stop_workers()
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
        self._stop_workers()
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
