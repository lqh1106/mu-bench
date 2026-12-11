#!/usr/bin/env python3
"""Fail-closed Sage Tools native service wrapper adding ``deliver_delegate`` RPC.

Reuses ``hardened_openweight_service.py`` and ``openweight.service`` without
modifying root-owned runtime files in place. Adds strict validation for
``POST /sessions/{sid}/deliver_delegate`` and runs each session in its own
spawned actor process.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import threading
import time
import uuid
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


def _ensure_paths(legacy_src: Path) -> None:
    for p in (
        ROOT / "compat",
        legacy_src.resolve(),
        ROOT / "runtime/core/src",
        ROOT / "runtime/core",
        ROOT / "judges/common/src",
        ROOT,
    ):
        s = str(p)
        if p.is_dir() and s not in sys.path:
            sys.path.insert(0, s)


def _tools_child(connection, legacy_src_str: str, native_config: dict[str, Any], session_config: dict[str, Any]):
    """Spawned per-session actor supporting ``deliver_delegate`` in addition to standard ops."""
    _ensure_paths(Path(legacy_src_str))
    from experiments.mu_bench.logical_time.openweight.session import (
        SessionProtocolError,
        StatefulSession,
    )

    session = None
    try:
        try:
            os.setsid()
        except OSError:
            pass
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if native_config.get("model") == "test_fake":
            from experiments.mu_bench.logical_time.openweight.testing import DeterministicNative

            backend = DeterministicNative(quantum_ms=native_config.get("native_quantum_ms", 80))
        elif native_config.get("model") == "test_sage_tools_fake":
            from adapters.native.sage_tools.testing_stub import FakeSageToolBackend

            backend = FakeSageToolBackend(quantum_ms=native_config.get("native_quantum_ms", 1000))
        elif native_config.get("model") == "test_sage_direct_fake":
            from adapters.native.sage_tools.testing_stub import FakeSageDirectToolBackend

            backend = FakeSageDirectToolBackend(quantum_ms=native_config.get("native_quantum_ms", 1000))
        elif native_config.get("model") == "test_sage_force_listen_fake":
            from adapters.native.sage_tools.testing_stub import FakeSageForceListenBackend

            backend = FakeSageForceListenBackend(quantum_ms=native_config.get("native_quantum_ms", 1000))
        elif native_config.get("model") == "test_cascade_fake":
            from adapters.native.cascade.test_cascade import FakeCascadeBackend

            backend = FakeCascadeBackend(quantum_ms=native_config.get("native_quantum_ms", 200))
        else:
            from experiments.mu_bench.logical_time.openweight.native import build_native_backend

            backend = build_native_backend(native_config)
        frontend_prompt_suffix = session_config.pop("frontend_prompt_suffix", None)
        if frontend_prompt_suffix is not None:
            orig_start = backend.start

            def _bound_start(*, seed, max_media_ms):
                return orig_start(
                    seed=seed,
                    max_media_ms=max_media_ms,
                    frontend_prompt_suffix=frontend_prompt_suffix,
                )

            backend.start = _bound_start
        session = StatefulSession(backend, **session_config)
        connection.send({"ok": True, "result": session.status()})
        while True:
            command = connection.recv()
            try:
                operation = command.pop("operation")
                if operation == "advance":
                    result = session.advance(**command)
                elif operation == "deliver_delegate":
                    with session.lock:
                        if session.closed or session.failed or session.paused:
                            raise SessionProtocolError("session is closed, failed, or paused")
                        deliver = getattr(session.backend, "deliver_delegate", None)
                        if deliver is None:
                            raise SessionProtocolError("backend does not support external delegate delivery")
                        deliver(**command)
                        session._record(
                            "delegate_delivered",
                            task_id=command["task_id"],
                            status=command.get("status", "ok"),
                            content_chars=len(command["content"]),
                        )
                        result = session.status()
                elif operation == "set_auto_response":
                    with session.lock:
                        if session.closed or session.failed or session.paused:
                            raise SessionProtocolError("session is closed, failed, or paused")
                        setter = getattr(session.backend, "set_auto_response", None)
                        if setter is None:
                            raise SessionProtocolError("backend does not support server auto_response lock")
                        ack = setter(enabled=command["enabled"])
                        session._record(
                            "auto_response_configured",
                            enabled=bool(command["enabled"]),
                            ablation="1a-force_listen",
                        )
                        result = dict(session.status(), auto_response_ack=ack)
                elif operation in ("pause", "resume", "status", "finish"):
                    result = getattr(session, operation)()
                else:
                    raise SessionProtocolError("unknown native operation")
                connection.send({"ok": True, "result": result})
                if operation == "finish":
                    return
            except Exception as exc:
                try:
                    connection.send(
                        {
                            "ok": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "terminal_after_error": True,
                        }
                    )
                finally:
                    return
    except Exception as exc:
        try:
            connection.send({"ok": False, "error_type": type(exc).__name__, "error": str(exc)})
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if session is not None and not session.closed:
            try:
                session.finish()
            except Exception as exc:  # pragma: no cover
                print(
                    json.dumps(
                        {
                            "component": "mu-openweight-native-child",
                            "event": "finish_after_error_failed",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "session_id": getattr(session, "session_id", None),
                            "timestamp_unix": time.time(),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        connection.close()


def create_manager_and_server(
    *,
    legacy_src: Path,
    native_config: dict[str, Any],
    allowed_roots: list[str],
    output_root: Path,
    token: str,
    host: str,
    port: int,
    max_sessions: int = 1,
    timeout_seconds: int = 1800,
    allow_test_backend: bool = False,
):
    _ensure_paths(legacy_src)
    import hardened_openweight_service as hardened
    from experiments.mu_bench.logical_time.openweight import service as legacy

    class SageToolsSessionActor(legacy.SessionActor):
        def __init__(self, native_cfg, session_cfg, *, timeout_seconds=1800):
            context = multiprocessing.get_context("spawn")
            self.connection, child_connection = context.Pipe()
            self.process = context.Process(
                target=_tools_child,
                args=(child_connection, str(legacy_src.resolve()), native_cfg, session_cfg),
            )
            self.process.start()
            child_connection.close()
            self.lock = threading.Lock()
            self.timeout_seconds = timeout_seconds
            self.unresolved = False
            self.closed = False
            self.initial_status = None
            self.last_status = None
            self.last_error = None

    class SageToolsHardenedManager(legacy.SessionManager):
        def reap(self) -> list[dict[str, Any]]:
            removed: list[dict[str, Any]] = []
            with self.lock:
                dead = [
                    sid
                    for sid, actor in self.actors.items()
                    if actor.closed or not actor.process.is_alive()
                ]
                for sid in dead:
                    actor = self.actors.pop(sid, None)
                    if actor is not None:
                        hardened.record_manager_actor_exit(self, actor)
                        try:
                            actor.connection.close()
                        except Exception:
                            pass
                        removed.append({"sid": sid, "pid": actor.process.pid})
                    for request_id, (_, reserved_sid) in list(self.starts.items()):
                        if reserved_sid == sid:
                            self.starts.pop(request_id, None)
            return removed

        def _abort_actor(self, sid: str) -> None:
            with self.lock:
                actor = self.actors.get(sid)
                if actor is None:
                    return
                actor.closed = True
                pid = actor.process.pid
                for request_id, (_, reserved_sid) in list(self.starts.items()):
                    if reserved_sid == sid:
                        self.starts.pop(request_id, None)
                self.actors.pop(sid, None)
            hardened._terminate_process_group(pid)

        def start(self, payload):
            self.reap()
            allowed = {"request_id", "seed", "max_media_ms"}
            allow_suffix = bool(self.native_config.get("allow_frontend_prompt_suffix"))
            if allow_suffix:
                allowed = allowed | {"frontend_prompt_suffix"}
            if set(payload) - allowed:
                raise legacy.SessionProtocolError(
                    "start accepts no prompt, roster, future track, or model override"
                )
            request_id = str(payload.get("request_id", ""))
            if not request_id:
                raise legacy.SessionProtocolError("start request_id required")
            if "frontend_prompt_suffix" in payload and not isinstance(payload["frontend_prompt_suffix"], str):
                raise legacy.SessionProtocolError("frontend_prompt_suffix must be a string")
            import hashlib

            fp = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            with self.lock:
                self._prune_locked()
                if request_id in self.starts:
                    previous_fp, sid = self.starts[request_id]
                    if previous_fp != fp:
                        raise legacy.SessionProtocolError("start request_id collision")
                    actor = self.actors.get(sid)
                    if actor is None:
                        raise legacy.SessionProtocolError(
                            "prior start failed; requires a new explicit attempt"
                        )
                    if actor.initial_status is None:
                        raise legacy.SessionProtocolError(
                            "prior start unresolved or failed; no duplicate actor"
                        )
                    return actor.initial_status
                if self._active_count_locked() >= self.max_sessions:
                    raise legacy.SessionProtocolError("maximum live sessions reached")
                sid = uuid.uuid4().hex
                self.starts[request_id] = (fp, sid)
                session_cfg = dict(
                    session_id=sid,
                    seed=int(payload.get("seed", 0)),
                    max_media_ms=int(payload["max_media_ms"]),
                    output_dir=str(self.output_root / sid),
                )
                if allow_suffix and "frontend_prompt_suffix" in payload:
                    session_cfg["frontend_prompt_suffix"] = payload["frontend_prompt_suffix"]
                actor = SageToolsSessionActor(
                    self.native_config,
                    session_cfg,
                    timeout_seconds=self.timeout_seconds,
                )
                self.actors[sid] = actor
                try:
                    return actor.wait_ready()
                except Exception:
                    actor.abort(reason="start_failed")
                    self.actors.pop(sid, None)
                    self.starts.pop(request_id, None)
                    raise

        def call(self, sid, operation, payload):
            self.reap()
            if operation == "deliver_delegate":
                if sid not in self.actors:
                    raise legacy.SessionProtocolError("unknown session")
                allowed = {"task_id", "query", "content", "status"}
                if set(payload) - allowed:
                    raise legacy.SessionProtocolError("unexpected deliver_delegate fields")
                task_id = payload.get("task_id")
                query = payload.get("query")
                content = payload.get("content")
                status = payload.get("status", "ok")
                if not isinstance(task_id, str) or not task_id:
                    raise legacy.SessionProtocolError("deliver_delegate requires task_id")
                if not isinstance(query, str) or not query:
                    raise legacy.SessionProtocolError("deliver_delegate requires query")
                if not isinstance(content, str) or not content.strip():
                    raise legacy.SessionProtocolError("deliver_delegate requires non-empty content")
                if status not in ("ok", "error"):
                    raise legacy.SessionProtocolError("deliver_delegate status must be ok or error")
                try:
                    return self.actors[sid].call(
                        "deliver_delegate",
                        task_id=task_id,
                        query=query,
                        content=content,
                        status=status,
                    )
                except Exception:
                    self._abort_actor(sid)
                    raise
                finally:
                    with self.lock:
                        self._prune_locked()
            if operation == "set_auto_response":
                if not bool(self.native_config.get("allow_server_auto_response_lock")):
                    raise legacy.SessionProtocolError(
                        "server auto_response lock is disabled unless allow_server_auto_response_lock=true (1a-force_listen)"
                    )
                if sid not in self.actors:
                    raise legacy.SessionProtocolError("unknown session")
                if set(payload) != {"enabled"} or not isinstance(payload.get("enabled"), bool):
                    raise legacy.SessionProtocolError("set_auto_response requires boolean field 'enabled'")
                try:
                    return self.actors[sid].call("set_auto_response", enabled=payload["enabled"])
                except Exception:
                    self._abort_actor(sid)
                    raise
                finally:
                    with self.lock:
                        self._prune_locked()
            try:
                result = super().call(sid, operation, payload)
            except Exception:
                self._abort_actor(sid)
                raise
            if operation == "finish":
                self._abort_actor(sid)
            return result

        def shutdown_all(self) -> None:
            with self.lock:
                session_ids = list(self.actors)
            for sid in session_ids:
                self._abort_actor(sid)
            self.reap()

    manager = SageToolsHardenedManager(
        native_config=native_config,
        allowed_roots=allowed_roots,
        output_root=str(output_root),
        max_sessions=max_sessions,
        timeout_seconds=timeout_seconds,
        allow_test_backend=allow_test_backend,
    )
    server = hardened.build_server(legacy, manager, host=host, port=port, token=token)
    return manager, server


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--legacy-src", type=Path, required=True)
    p.add_argument("--native-config", type=Path, required=True)
    p.add_argument("--allowed-root", action="append", required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--api-key-file", type=Path, required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--max-sessions", type=int, default=1)
    p.add_argument("--timeout-seconds", type=int, default=1800)
    p.add_argument("--allow-test-backend", action="store_true")
    args = p.parse_args()

    native_config = json.loads(args.native_config.read_text(encoding="utf-8"))
    token = args.api_key_file.read_text(encoding="utf-8").strip()
    manager, server = create_manager_and_server(
        legacy_src=args.legacy_src,
        native_config=native_config,
        allowed_roots=args.allowed_root,
        output_root=args.output_root,
        token=token,
        host=args.host,
        port=args.port,
        max_sessions=args.max_sessions,
        timeout_seconds=args.timeout_seconds,
        allow_test_backend=args.allow_test_backend,
    )
    print(
        json.dumps(
            {
                "event": "service_ready",
                "protocol": "mu-v14-stateful-logical-v2",
                "model": manager.native_config.get("model"),
                "sage_tools_rpc": True,
                "pid": os.getpid(),
                "port": args.port,
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        manager.shutdown_all()
        server.server_close()


if __name__ == "__main__":
    main()
