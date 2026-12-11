"""Unit and end-to-end HTTP protocol tests for Sage-Interaction tool delegation (Scheme 1A)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mubench.config import activate, profile

activate(profile("native", "tool_augmented"))
sys.path.insert(0, str(ROOT / "third_party/models/Sage-Interaction/source/demo"))

from adapters.native.sage_tools.adapter import SageToolAdapter, SageToolProtocolError
from adapters.native.sage_tools.service_wrapper import create_manager_and_server
from adapters.native.sage_tools.tools_loader import SageToolNative


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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


class SageToolNativeUnitTests(unittest.TestCase):
    def make(self) -> SageToolNative:
        b = SageToolNative.__new__(SageToolNative)
        b.cfg = json.loads(
            (ROOT / "third_party/models/Sage-Interaction/source/demo/config.example.json").read_text()
        )
        b.pending, b.queries = [], set()
        b.logical_ms = 1000
        b.awaiting_ack = b.native_speaking = False
        b.speech_complete = True
        b.output_until_ms = 0
        return b

    def test_non_timer_delegation_is_external_and_waits_for_delivery(self):
        b = self.make()
        events = []
        b._submit("Check reservation R102 for p01", events)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "sage_delegate_request")
        self.assertTrue(events[0]["external"])
        tid = events[0]["task_id"]
        self.assertEqual(b._ready(), [])
        self.assertIn("Check reservation R102 for p01", b.queries)

        # Deliver while playback is still active -> slot freed, delivery gated until output_until_ms
        b.output_until_ms = 3000
        b.deliver_delegate(
            task_id=tid,
            query="Check reservation R102 for p01",
            content="Reservation R102 is confirmed on flight MU204.",
            status="ok",
        )
        self.assertNotIn("Check reservation R102 for p01", b.queries)
        self.assertEqual(b._ready(), [])

        b.logical_ms = 3000
        ready = b._ready()
        self.assertEqual(len(ready), 1)
        self.assertEqual(ready[0]["payload"]["task_id"], tid)
        self.assertEqual(ready[0]["payload"]["status"], "ok")
        self.assertIn("MU204", ready[0]["payload"]["content"])

    def test_timer_delegation_remains_local_on_logical_clock(self):
        b = self.make()
        events = []
        b._submit("Remind me in 10 seconds to check gate B4", events)
        self.assertFalse(events[0]["external"])
        self.assertEqual(b.pending[0]["due_ms"], 11000)
        self.assertEqual(b._ready(), [])
        b.logical_ms = 11000
        ready = b._ready()
        self.assertEqual(ready[0]["payload"]["event"], "time_up")

    def test_deliver_delegate_validation(self):
        b = self.make()
        events = []
        b._submit("Check order O9", events)
        tid = events[0]["task_id"]
        with self.assertRaises(ValueError):
            b.deliver_delegate(task_id="task_unknown", query="x", content="y", status="ok")
        with self.assertRaises(ValueError):
            b.deliver_delegate(task_id=tid, query="wrong query", content="y", status="ok")
        with self.assertRaises(ValueError):
            b.deliver_delegate(task_id=tid, query="Check order O9", content="   ", status="ok")
        b.deliver_delegate(task_id=tid, query="Check order O9", content="Done.", status="ok")
        with self.assertRaises(ValueError):
            b.deliver_delegate(task_id=tid, query="Check order O9", content="Again.", status="ok")

    def test_duplicate_and_max_four_limit(self):
        b = self.make()
        for i in range(4):
            b._submit(f"Task {i}", [])
        dup = []
        b._submit("Task 0", dup)
        self.assertEqual(dup[0]["type"], "sage_delegate_duplicate")
        b._submit("Task 4 overflow", [])
        self.assertEqual(b.pending[-1]["payload"]["status"], "error")


class SageToolAdapterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.token = "sage-tools-test-token-1234567890abcdef"
        self.token_file = self.root / "sage.key"
        self.token_file.write_text(self.token + "\n", encoding="utf-8")
        self.out_root = self.root / "backend_out"
        self.out_root.mkdir()
        self.port = _free_port()
        self.manager, self.server = create_manager_and_server(
            legacy_src=ROOT / "runtime/core/src",
            native_config={"model": "test_sage_tools_fake", "native_quantum_ms": 1000},
            allowed_roots=[str(self.out_root)],
            output_root=self.out_root,
            token=self.token,
            host="127.0.0.1",
            port=self.port,
            max_sessions=1,
            timeout_seconds=60,
            allow_test_backend=True,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.endpoint_file = self.root / "endpoint.json"
        self.endpoint_file.write_text(
            json.dumps(
                {
                    "schema_version": "mu-bench-worker-endpoint-v2",
                    "protocol": "mu-single-session-logical-v14.0",
                    "model": "sage",
                    "native_quantum_ms": 1000,
                    "base_url": f"http://127.0.0.1:{self.port}",
                    "api_key_file": str(self.token_file),
                    "timeout_seconds": 60,
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.manager.shutdown_all()
        self.tmpdir.cleanup()

    def _tools(self):
        return [
            _make_tool(
                "report_speaker_attribution",
                {
                    "type": "object",
                    "properties": {"speaker_id": {"type": "string"}, "addressee": {"type": "string"}},
                    "required": ["speaker_id", "addressee"],
                },
            ),
            _make_tool(
                "get_reservation",
                {
                    "type": "object",
                    "properties": {"caller_id": {"type": "string"}, "reservation_id": {"type": "string"}},
                    "required": ["caller_id", "reservation_id"],
                },
            ),
        ]

    def test_end_to_end_multi_round_tool_call_and_delivery(self):
        seen_payloads = []
        turn = {"n": 0}

        def fake_chat(settings, payload):
            seen_payloads.append(payload)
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
                                        "id": "c_attr",
                                        "type": "function",
                                        "function": {
                                            "name": "report_speaker_attribution",
                                            "arguments": json.dumps({"speaker_id": "p01", "addressee": "assistant"}),
                                        },
                                    },
                                    {
                                        "id": "c_res",
                                        "type": "function",
                                        "function": {
                                            "name": "get_reservation",
                                            "arguments": json.dumps({"caller_id": "p01", "reservation_id": "R102"}),
                                        },
                                    },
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
                            "content": "Reservation R102 is confirmed on flight MU204 at 10:00.",
                        },
                    }
                ]
            }

        adapter = SageToolAdapter(
            self.endpoint_file,
            tick_duration_ms=1000,
            seed=7,
            max_media_ms=30000,
            input_sample_rate=16000,
            chat_client=fake_chat,
        )
        try:
            adapter.connect("Tool protocol: caller_id required.", self._tools(), modality="audio")
            adapter.configure_auto_response(False)
            silent_1s = b"\x00" * (16000 * 2)

            # Tick 0+: fake frontend emits external sage_delegate_request; collect tool_calls
            r0 = adapter.run_tick(silent_1s, 0)
            calls = list(r0.tool_calls)
            tick = 1
            deadline = time.monotonic() + 5.0
            while not calls and time.monotonic() < deadline:
                self.assertFalse(adapter.is_output_drained())
                calls = list(adapter.run_tick(silent_1s, tick).tool_calls)
                tick += 1
                time.sleep(0.05)
            self.assertEqual([c.name for c in calls], ["report_speaker_attribution", "get_reservation"])
            self.assertEqual(calls[1].arguments["caller_id"], "p01")
            self.assertFalse(adapter.is_output_drained())

            # Runner executes tools and returns attribution ack (receipt-only) + real tool result
            adapter.send_tool_result(calls[0].id, json.dumps({"recorded": True}), request_response=True)
            adapter.send_tool_result(
                calls[1].id,
                json.dumps({"reservation_id": "R102", "flight": "MU204", "status": "confirmed"}),
                request_response=True,
            )

            # Verify conflicting duplicate result is rejected
            with self.assertRaises(SageToolProtocolError):
                adapter.send_tool_result(calls[1].id, '{"tampered": true}')
            # Verify unknown call_id is rejected
            with self.assertRaises(SageToolProtocolError):
                adapter.send_tool_result("unknown_call_id", "{}")

            # Next ticks: wait for round 2 final answer -> deliver_delegate -> frontend speaks audio
            # StatefulSession releases generated audio starting at the frame end (causal boundary: next tick).
            delivered_event = None
            spoke_audio = False
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                rn = adapter.run_tick(silent_1s, tick)
                tick += 1
                if any(e.type == "sage_delegate_result" for e in rn.events):
                    delivered_event = rn
                    rn_play = adapter.run_tick(silent_1s, tick)
                    tick += 1
                    spoke_audio = any(b != 0 for b in rn_play.get_played_agent_audio())
                    break
                time.sleep(0.05)
            self.assertIsNotNone(delivered_event)
            self.assertTrue(spoke_audio)
            self.assertEqual(len(seen_payloads), 2)
            # Round 2 messages include both tool outputs verbatim
            tool_msgs = [m for m in seen_payloads[1]["messages"] if m["role"] == "tool"]
            self.assertEqual(len(tool_msgs), 2)
            self.assertIn("MU204", tool_msgs[1]["content"])
            self.assertTrue(adapter.is_output_drained())
        finally:
            adapter.disconnect()

    def test_acl_denial_propagates_without_fabrication_and_backend_error_is_technical(self):
        # Part A: ACL denial
        turn = {"n": 0}

        def acl_chat(settings, payload):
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
                                        "id": "c_deny",
                                        "type": "function",
                                        "function": {
                                            "name": "get_reservation",
                                            "arguments": json.dumps({"caller_id": "p02", "reservation_id": "R102"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                }
            # Verify backend saw exact denial string
            tool_msg = [m for m in payload["messages"] if m["role"] == "tool"][-1]
            assert "PERMISSION_DENIED" in tool_msg["content"]
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Access to reservation R102 was denied for participant p02.",
                        },
                    }
                ]
            }

        adapter = SageToolAdapter(
            self.endpoint_file,
            tick_duration_ms=1000,
            seed=9,
            max_media_ms=30000,
            input_sample_rate=16000,
            chat_client=acl_chat,
        )
        try:
            adapter.connect("Tool protocol", self._tools(), modality="audio")
            silent_1s = b"\x00" * (16000 * 2)
            calls = list(adapter.run_tick(silent_1s, 0).tool_calls)
            tick = 1
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not calls:
                calls = list(adapter.run_tick(silent_1s, tick).tool_calls)
                tick += 1
                time.sleep(0.05)
            self.assertEqual(len(calls), 1)
            adapter.send_tool_result(
                calls[0].id,
                json.dumps({"error": "PERMISSION_DENIED"}),
                request_response=True,
                is_error=True,
            )
            delivered = False
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not delivered:
                rn = adapter.run_tick(silent_1s, tick)
                tick += 1
                if any(e.type == "sage_delegate_result" for e in rn.events):
                    delivered = True
                    break
                time.sleep(0.05)
            self.assertTrue(delivered)
        finally:
            adapter.disconnect()

        # Part B: Backend API failure raises technical error on next run_tick (never fabricated)
        def failing_chat(settings, payload):
            raise SageToolProtocolError("Sage backend HTTP 502: upstream down")

        adapter2 = SageToolAdapter(
            self.endpoint_file,
            tick_duration_ms=1000,
            seed=10,
            max_media_ms=30000,
            input_sample_rate=16000,
            chat_client=failing_chat,
        )
        try:
            adapter2.connect("Tool protocol", self._tools(), modality="audio")
            silent_1s = b"\x00" * (16000 * 2)
            deadline = time.monotonic() + 5.0
            raised = False
            tick = 0
            while time.monotonic() < deadline:
                try:
                    adapter2.run_tick(silent_1s, tick)
                    tick += 1
                    time.sleep(0.05)
                except SageToolProtocolError as exc:
                    self.assertIn("502", str(exc))
                    raised = True
                    break
            self.assertTrue(raised)
        finally:
            adapter2.disconnect()


if __name__ == "__main__":
    unittest.main()
