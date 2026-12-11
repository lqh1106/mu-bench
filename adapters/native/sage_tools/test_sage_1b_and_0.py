"""Unit and end-to-end HTTP integration tests for Sage 1B (stateful history) and Sage 0 (pure 9B direct tools)."""
from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mubench.config import activate, profile

activate(profile("native", "tool_augmented"))
sys.path.insert(0, str(ROOT / "third_party/models/Sage-Interaction/source/demo"))

from adapters.native.sage_tools.adapter import SageToolAdapter
from adapters.native.sage_tools.asr_history import CausalAudioHistoryTracker
from adapters.native.sage_tools.direct_adapter import (
    SageDirectToolAdapter,
    SageDirectToolProtocolError,
    parse_direct_tool_payload,
)
from adapters.native.sage_tools.direct_tools_loader import SageDirectToolNative
from adapters.native.sage_tools.service_wrapper import create_manager_and_server
from experiments.mu_bench.logical_time.openweight.client import WorkerHTTPError


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _voiced_pcm(seconds: float = 1.0, sr: int = 16000, amp: int = 2000) -> bytes:
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32)
    wave = (np.sin(2.0 * np.pi * 440.0 * t / sr) * amp).astype("<i2")
    return wave.tobytes()


def _make_tool(name: str, parameters: dict):
    return SimpleNamespace(
        openai_schema={
            "type": "function",
            "function": {
                "name": name,
                "description": f"Tool {name}",
                "parameters": parameters,
            },
        }
    )


class Sage1BCausalHistoryTests(unittest.TestCase):
    def test_causal_asr_tracker_is_incremental_and_never_sees_future_audio(self):
        calls = []

        def fake_asr(pcm: bytes, sr: int) -> str:
            calls.append((len(pcm), sr))
            return f"speech_{len(calls)}_sr{sr}"

        tracker = CausalAudioHistoryTracker(
            input_sample_rate=16000,
            output_sample_rate=24000,
            asr_client=fake_asr,
        )
        silent_u = b"\x00" * (16000 * 2)
        silent_a = b"\x00" * (24000 * 2)
        voiced_u = _voiced_pcm(1.0, 16000)
        voiced_a = _voiced_pcm(1.0, 24000)

        tracker.record_tick(voiced_u, silent_a, 1000)
        u_snap, a_snap, ms_snap = tracker.snapshot_bounds()
        self.assertEqual(ms_snap, 1000)

        # Future audio arrives AFTER snapshot_bounds() — must NOT be transcribed in this snapshot!
        tracker.record_tick(voiced_u, voiced_a, 2000)
        entries_1 = tracker.transcribe_incremental_up_to(u_snap, a_snap)
        self.assertEqual(len(entries_1), 1)
        self.assertEqual(entries_1[0]["track"], "user_audio")
        self.assertEqual(entries_1[0]["end_ms"], 1000)
        self.assertEqual(len(calls), 1)

        # Second snapshot covers ONLY [1000ms..2000ms] (no re-transcription of [0..1000ms]!)
        u2, a2, ms2 = tracker.snapshot_bounds()
        self.assertEqual(ms2, 2000)
        entries_2 = tracker.transcribe_incremental_up_to(u2, a2)
        self.assertEqual(len(entries_2), 2)
        self.assertEqual([e["track"] for e in entries_2], ["user_audio", "assistant_audio"])
        self.assertEqual(entries_2[0]["start_ms"], 1000)
        self.assertEqual(entries_2[1]["start_ms"], 1000)

        # Silence-only third tick triggers zero ASR calls
        tracker.record_tick(silent_u, silent_a, 3000)
        u3, a3, _ = tracker.snapshot_bounds()
        prev_calls = len(calls)
        entries_3 = tracker.transcribe_incremental_up_to(u3, a3)
        self.assertEqual(entries_3, [])
        self.assertEqual(len(calls), prev_calls)

    def test_sage_1b_end_to_end_stateful_history_and_causal_asr(self):
        tmpdir = tempfile.TemporaryDirectory()
        root = Path(tmpdir.name)
        token = "sage-1b-test-token-1234567890abcdef"
        token_file = root / "sage.key"
        token_file.write_text(token + "\n", encoding="utf-8")
        out_root = root / "backend_out"
        out_root.mkdir()
        port = _free_port()
        manager, server = create_manager_and_server(
            legacy_src=ROOT / "runtime/core/src",
            native_config={"model": "test_sage_tools_fake", "native_quantum_ms": 1000},
            allowed_roots=[str(out_root)],
            output_root=out_root,
            token=token,
            host="127.0.0.1",
            port=port,
            max_sessions=1,
            timeout_seconds=60,
            allow_test_backend=True,
        )
        t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        ep = root / "ep.json"
        ep.write_text(
            json.dumps(
                {
                    "schema_version": "mu-bench-worker-endpoint-v2",
                    "protocol": "mu-single-session-logical-v14.0",
                    "model": "sage",
                    "native_quantum_ms": 1000,
                    "base_url": f"http://127.0.0.1:{port}",
                    "api_key_file": str(token_file),
                    "timeout_seconds": 60,
                }
            ),
            encoding="utf-8",
        )

        seen_payloads = []
        turn = {"n": 0}

        def fake_asr(pcm: bytes, sr: int) -> str:
            return "Hi I am Avery, code p01, please check reservation R102."

        def fake_chat(settings, payload):
            # Snapshot messages list since stateful mode mutates in place across turns
            seen_payloads.append(json.loads(json.dumps(payload)))
            turn["n"] += 1
            if turn["n"] == 1:
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_reservation",
                                            "arguments": json.dumps({"caller_id": "p01", "reservation_id": "R102"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Reservation R102 is confirmed for Avery on MU204.",
                        },
                    }
                ]
            }

        adapter = SageToolAdapter(
            ep,
            tick_duration_ms=1000,
            seed=11,
            max_media_ms=30000,
            input_sample_rate=16000,
            chat_client=fake_chat,
            history_mode="1b",
            asr_client=fake_asr,
        )
        try:
            tools = [
                _make_tool(
                    "get_reservation",
                    {
                        "type": "object",
                        "properties": {"caller_id": {"type": "string"}, "reservation_id": {"type": "string"}},
                        "required": ["caller_id", "reservation_id"],
                    },
                )
            ]
            adapter.connect("Tool contract", tools, modality="audio")
            voiced_1s = _voiced_pcm(1.0, 16000)
            silent_1s = b"\x00" * (16000 * 2)

            calls = list(adapter.run_tick(voiced_1s, 0).tool_calls)
            tick = 1
            deadline = time.monotonic() + 5.0
            while not calls and time.monotonic() < deadline:
                calls = list(adapter.run_tick(silent_1s, tick).tool_calls)
                tick += 1
                time.sleep(0.05)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].arguments["caller_id"], "p01")

            # Verify causal ASR transcript from tick 0 was included in backend turn 1
            user_msg_1 = seen_payloads[0]["messages"][1]["content"]
            self.assertIn("Hi I am Avery, code p01", user_msg_1)

            adapter.send_tool_result(
                calls[0].id,
                json.dumps({"reservation_id": "R102", "flight": "MU204", "status": "confirmed"}),
            )
            delivered = False
            deadline = time.monotonic() + 5.0
            while not delivered and time.monotonic() < deadline:
                rn = adapter.run_tick(silent_1s, tick)
                tick += 1
                if any(e.type == "sage_delegate_result" for e in rn.events):
                    delivered = True
                    break
                time.sleep(0.05)
            self.assertTrue(delivered)
            # Persistent session messages retained system + user + tool_call + tool_result + assistant final
            self.assertEqual(len(adapter._session_messages), 5)
            self.assertEqual(adapter._session_messages[-1]["role"], "assistant")
            self.assertIn("MU204", adapter._session_messages[-1]["content"])
        finally:
            adapter.disconnect()
            server.shutdown()
            server.server_close()
            manager.shutdown_all()
            tmpdir.cleanup()


class Sage0DirectToolCallingTests(unittest.TestCase):
    def test_parse_direct_tool_payload_variants(self):
        name, args, err = parse_direct_tool_payload('{"name": "get_reservation", "arguments": {"caller_id": "p01"}}')
        self.assertIsNone(err)
        self.assertEqual(name, "get_reservation")
        self.assertEqual(args, {"caller_id": "p01"})

        # Wrapped in Sage's trained "query" key
        wrapped = json.dumps({"query": json.dumps({"name": "rebook", "arguments": {"caller_id": "p02"}})})
        name, args, err = parse_direct_tool_payload(wrapped)
        self.assertIsNone(err)
        self.assertEqual(name, "rebook")
        self.assertEqual(args, {"caller_id": "p02"})

        # Malformed JSON
        _, _, err = parse_direct_tool_payload("not json {")
        self.assertIsNotNone(err)
        self.assertIn("invalid_json", err)

        # Missing name
        _, _, err = parse_direct_tool_payload('{"query": "plain text without tool json"}')
        self.assertIsNotNone(err)

    def test_sage_0_prompt_suffix_rejected_on_non_direct_server(self):
        tmpdir = tempfile.TemporaryDirectory()
        root = Path(tmpdir.name)
        token = "sage-strict-test-token-1234567890abcd"
        token_file = root / "sage.key"
        token_file.write_text(token + "\n", encoding="utf-8")
        out_root = root / "backend_out"
        out_root.mkdir()
        port = _free_port()
        # allow_frontend_prompt_suffix NOT set -> start() must reject suffix!
        manager, server = create_manager_and_server(
            legacy_src=ROOT / "runtime/core/src",
            native_config={"model": "test_sage_tools_fake", "native_quantum_ms": 1000},
            allowed_roots=[str(out_root)],
            output_root=out_root,
            token=token,
            host="127.0.0.1",
            port=port,
            max_sessions=1,
            timeout_seconds=60,
            allow_test_backend=True,
        )
        t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        ep = root / "ep.json"
        ep.write_text(
            json.dumps(
                {
                    "schema_version": "mu-bench-worker-endpoint-v2",
                    "protocol": "mu-single-session-logical-v14.0",
                    "model": "sage",
                    "native_quantum_ms": 1000,
                    "base_url": f"http://127.0.0.1:{port}",
                    "api_key_file": str(token_file),
                    "timeout_seconds": 60,
                }
            ),
            encoding="utf-8",
        )
        adapter = SageDirectToolAdapter(ep, tick_duration_ms=1000, seed=1, max_media_ms=10000)
        try:
            with self.assertRaises(WorkerHTTPError):
                adapter.connect("Tool protocol", [], modality="audio")
        finally:
            server.shutdown()
            server.server_close()
            manager.shutdown_all()
            tmpdir.cleanup()

    def test_sage_0_end_to_end_direct_tool_call_zero_deepseek(self):
        tmpdir = tempfile.TemporaryDirectory()
        root = Path(tmpdir.name)
        token = "sage-0-test-token-1234567890abcdef"
        token_file = root / "sage.key"
        token_file.write_text(token + "\n", encoding="utf-8")
        out_root = root / "backend_out"
        out_root.mkdir()
        port = _free_port()
        manager, server = create_manager_and_server(
            legacy_src=ROOT / "runtime/core/src",
            native_config={
                "model": "test_sage_direct_fake",
                "native_quantum_ms": 1000,
                "allow_frontend_prompt_suffix": True,
            },
            allowed_roots=[str(out_root)],
            output_root=out_root,
            token=token,
            host="127.0.0.1",
            port=port,
            max_sessions=1,
            timeout_seconds=60,
            allow_test_backend=True,
        )
        t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        ep = root / "ep.json"
        ep.write_text(
            json.dumps(
                {
                    "schema_version": "mu-bench-worker-endpoint-v2",
                    "protocol": "mu-single-session-logical-v14.0",
                    "model": "sage_0",
                    "native_quantum_ms": 1000,
                    "base_url": f"http://127.0.0.1:{port}",
                    "api_key_file": str(token_file),
                    "timeout_seconds": 60,
                }
            ),
            encoding="utf-8",
        )
        adapter = SageDirectToolAdapter(ep, tick_duration_ms=1000, seed=3, max_media_ms=30000)
        try:
            tools = [
                _make_tool(
                    "get_reservation",
                    {
                        "type": "object",
                        "properties": {"caller_id": {"type": "string"}, "reservation_id": {"type": "string"}},
                        "required": ["caller_id", "reservation_id"],
                    },
                )
            ]
            adapter.connect("Tool protocol: caller_id required.", tools, modality="audio")
            silent_1s = b"\x00" * (16000 * 2)

            # Tick 0: fake 9B emits malformed JSON -> no tool_calls to runner, error feedback queued
            r0 = adapter.run_tick(silent_1s, 0)
            self.assertEqual(r0.tool_calls, [])
            self.assertFalse(adapter.is_output_drained())

            # Tick 1: error feedback delivered back to 9B via deliver_delegate
            r1 = adapter.run_tick(silent_1s, 1)
            self.assertTrue(any(e.type == "sage_delegate_result" for e in r1.events))

            # Tick 2: fake 9B emits valid direct JSON tool call -> surfaced to runner!
            r2 = adapter.run_tick(silent_1s, 2)
            self.assertEqual(len(r2.tool_calls), 1)
            self.assertEqual(r2.tool_calls[0].name, "get_reservation")
            self.assertEqual(r2.tool_calls[0].arguments, {"caller_id": "p01", "reservation_id": "R102"})
            self.assertFalse(adapter.is_output_drained())

            # Runner executes tool and returns raw JSON directly to 9B (no DeepSeek!)
            adapter.send_tool_result(
                r2.tool_calls[0].id,
                json.dumps({"reservation_id": "R102", "flight": "MU204"}),
            )
            with self.assertRaises(SageDirectToolProtocolError):
                adapter.send_tool_result(r2.tool_calls[0].id, '{"tampered": true}')

            # Tick 3: tool result delivered to 9B; Tick 4: causal audio plays out!
            r3 = adapter.run_tick(silent_1s, 3)
            self.assertTrue(any(e.type == "sage_delegate_result" for e in r3.events))
            r4 = adapter.run_tick(silent_1s, 4)
            self.assertTrue(any(b != 0 for b in r4.get_played_agent_audio()))
            self.assertTrue(adapter.is_output_drained())
        finally:
            adapter.disconnect()
            server.shutdown()
            server.server_close()
            manager.shutdown_all()
            tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
