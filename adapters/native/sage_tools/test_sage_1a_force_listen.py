"""Unit and spawned-HTTP integration tests for the isolated 1a-force_listen ablation."""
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

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mubench.config import activate  # noqa: E402

activate(ROOT / "runtime/runners/tool_augmented_audio")

from adapters.native.sage_tools.adapter import SageToolAdapter  # noqa: E402
from adapters.native.sage_tools.force_listen_loader import SageForceListenToolNative  # noqa: E402
from adapters.native.sage_tools.service_wrapper import create_manager_and_server  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dummy_tool(name: str):
    return SimpleNamespace(
        openai_schema={
            "type": "function",
            "function": {
                "name": name,
                "description": f"Tool {name}",
                "parameters": {
                    "type": "object",
                    "properties": {"caller_id": {"type": "string"}, "reservation_id": {"type": "string"}},
                    "required": ["caller_id"],
                },
            },
        }
    )


class Sage1aForceListenTests(unittest.TestCase):
    def _start_server(self, tmp: Path, native_config: dict):
        port = _free_port()
        token = "test-sage-force-listen-token-1234567890"
        out_root = tmp / "svc_out"
        out_root.mkdir(parents=True, exist_ok=True)
        key_file = tmp / "sage.key"
        key_file.write_text(token, encoding="utf-8")
        ep_file = tmp / "endpoint.json"
        ep_file.write_text(
            json.dumps(
                {
                    "schema_version": "mu-bench-worker-endpoint-v2",
                    "protocol": "mu-single-session-logical-v14.0",
                    "model": "sage_1a_force_listen",
                    "native_quantum_ms": 1000,
                    "base_url": f"http://127.0.0.1:{port}",
                    "api_key_file": str(key_file),
                    "timeout_seconds": 60,
                }
            ),
            encoding="utf-8",
        )
        manager, server = create_manager_and_server(
            legacy_src=ROOT / "runtime/core/src",
            native_config=native_config,
            allowed_roots=[str(out_root)],
            output_root=out_root,
            token=token,
            host="127.0.0.1",
            port=port,
            max_sessions=1,
            timeout_seconds=60,
            allow_test_backend=True,
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        return manager, server, thread, ep_file

    def test_baseline_loader_sha256_untouched_and_config_pinned(self):
        if not (ROOT / "env/configs").is_dir(): self.skipTest("local env/configs absent")
        baseline_cfg = json.loads((ROOT / "env/configs/sage_tools.config.json").read_text(encoding="utf-8"))
        baseline_sha = hashlib.sha256((ROOT / "adapters/native/sage_tools/tools_loader.py").read_bytes()).hexdigest()
        self.assertEqual(baseline_cfg["loader_sha256"], baseline_sha)
        self.assertFalse(bool(baseline_cfg.get("allow_server_auto_response_lock")))

        fl_cfg = json.loads((ROOT / "env/configs/sage_1a_force_listen.config.json").read_text(encoding="utf-8"))
        fl_sha = hashlib.sha256((ROOT / "adapters/native/sage_tools/force_listen_loader.py").read_bytes()).hexdigest()
        self.assertEqual(fl_cfg["loader_sha256"], fl_sha)
        self.assertTrue(fl_cfg["allow_server_auto_response_lock"])
        self.assertEqual(fl_cfg["ablation"], "1a-force_listen")
        import adapters.native.sage_tools.force_listen_loader as fl_mod
        self.assertIs(getattr(fl_mod, "SageNative", None), SageForceListenToolNative)

    def test_baseline_service_rejects_force_listen_fail_closed(self):
        """A standard sage_tools server without allow_server_auto_response_lock MUST reject set_auto_response."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manager, server, thread, ep_file = self._start_server(
                tmp,
                {"model": "test_sage_force_listen_fake", "native_quantum_ms": 1000},
            )
            try:
                adapter = SageToolAdapter(
                    ep_file,
                    tick_duration_ms=1000,
                    seed=7,
                    max_media_ms=10000,
                    history_mode="1a-force_listen",
                    chat_client=lambda _s, _p: {"choices": [{"message": {"content": "ok"}}]},
                )
                adapter.connect("Tool protocol", [_dummy_tool("get_reservation")])
                with self.assertRaises(Exception):
                    adapter.configure_auto_response(False)
                adapter.disconnect()
            finally:
                server.shutdown()
                manager.shutdown_all()
                server.server_close()
                thread.join(timeout=5)

    def test_1a_force_listen_end_to_end_locks_registration_then_unlocks(self):
        """Full spawned-HTTP test: lock suppresses speech/delegates during registration, unlock runs tool flow."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manager, server, thread, ep_file = self._start_server(
                tmp,
                {
                    "model": "test_sage_force_listen_fake",
                    "native_quantum_ms": 1000,
                    "allow_server_auto_response_lock": True,
                },
            )
            backend_calls: list[dict] = []

            def fake_chat(_settings, payload):
                backend_calls.append(payload)
                if len(backend_calls) == 1:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_r102",
                                            "type": "function",
                                            "function": {
                                                "name": "get_reservation",
                                                "arguments": json.dumps(
                                                    {"caller_id": "p01", "reservation_id": "R102"}
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Reservation R102 is confirmed for p01.",
                            }
                        }
                    ]
                }

            try:
                adapter = SageToolAdapter(
                    ep_file,
                    tick_duration_ms=1000,
                    seed=42,
                    max_media_ms=20000,
                    history_mode="1a-force_listen",
                    chat_client=fake_chat,
                )
                adapter.connect("Tool protocol", [_dummy_tool("get_reservation")])
                self.assertEqual(adapter.ablation_tag, "1a-force_listen")
                self.assertTrue(adapter.force_listen_registration)

                # Phase 1: registration locked -> 3 ticks must emit ZERO audio and ZERO tool calls
                adapter.configure_auto_response(False)
                silence_1s = b"\x00\x00" * 16000
                tick_no = 0
                for _ in range(3):
                    res = adapter.run_tick(silence_1s, tick_no)
                    tick_no += 1
                    self.assertFalse(any(b != 0 for b in res.get_played_agent_audio()))
                    self.assertEqual(res.tool_calls, [])
                self.assertEqual(len(backend_calls), 0)

                # Phase 2: unlock at task start -> delegate triggers tool call -> spoken answer
                adapter.configure_auto_response(True)
                got_tool_calls = []
                spoke_audio = False
                for _ in range(10):
                    res = adapter.run_tick(silence_1s, tick_no)
                    tick_no += 1
                    if res.tool_calls:
                        got_tool_calls.extend(res.tool_calls)
                        for tc in res.tool_calls:
                            adapter.send_tool_result(tc.id, json.dumps({"status": "confirmed", "id": "R102"}))
                    if any(b != 0 for b in res.get_played_agent_audio()):
                        spoke_audio = True
                        break
                    time.sleep(0.05)

                self.assertEqual(len(got_tool_calls), 1)
                self.assertEqual(got_tool_calls[0].name, "get_reservation")
                self.assertTrue(spoke_audio)
                # Confirm the query saw the 3 locked registration steps
                self.assertIn("after 3 locked steps", json.dumps(backend_calls[0]))

                # Verify audit trail explicitly marks ablation=1a-force_listen
                policies = [r for r in adapter.audit_records if r.get("kind") == "sage_registration_response_policy"]
                self.assertEqual(len(policies), 2)
                self.assertEqual(policies[0]["provider_action"], "server_force_listen_toggle")
                self.assertTrue(policies[0]["server_auto_response_disabled"])
                self.assertEqual(policies[0]["ablation"], "1a-force_listen")
                self.assertFalse(policies[1]["server_auto_response_disabled"])
                adapter.disconnect()
            finally:
                server.shutdown()
                manager.shutdown_all()
                server.server_close()
                thread.join(timeout=5)

    def test_force_listen_loader_drives_duplex_force_listen_count(self):
        """Unit test SageForceListenToolNative against a mock VoiceEngine matching MiniCPM-o/Sage duplex."""
        demo_dir = str(ROOT / "third_party/models/Sage-Interaction/source/demo")
        if demo_dir not in sys.path:
            sys.path.insert(0, demo_dir)
        loader = SageForceListenToolNative.__new__(SageForceListenToolNative)
        loader.cfg = {"playback_interrupt_rms": 0.01, "max_pending_delegations": 4, "enable_scheduled_reminders": False}
        loader.filter = None
        loader.router = SimpleNamespace(reset=lambda: None, route=lambda r, a: (r, a))
        loader.pending = []
        loader.queries = set()
        loader.logical_ms = 0
        loader.awaiting_ack = False
        loader.speech_complete = True
        loader.native_speaking = False
        loader.reset_pending = False
        loader.output_until_ms = 0
        loader.auto_response_enabled = True
        loader._base_force_listen_count = 0

        duplex = SimpleNamespace(force_listen_count=0, _streaming_generate_count=0, current_turn_ended=True)
        prefilled_chunks = []

        class MockEngine:
            def __init__(self):
                self.model = SimpleNamespace(_duplex=duplex)

            def begin(self):
                duplex._streaming_generate_count = 0

            def step(self, waveform, _text, _deliveries, interrupt_speech=False):
                del _text, _deliveries, interrupt_speech
                prefilled_chunks.append(len(waveform))
                forced = duplex._streaming_generate_count < duplex.force_listen_count
                duplex._streaming_generate_count += 1
                if forced:
                    return {
                        "action": "listen",
                        "is_listen": True,
                        "text": "",
                        "end_of_turn": False,
                        "speech_interrupted": False,
                        "input_rms": 0.02,
                    }, None
                return {
                    "action": "speak",
                    "is_listen": False,
                    "text": "Hello!",
                    "end_of_turn": True,
                    "speech_complete": True,
                    "speech_interrupted": False,
                    "input_rms": 0.02,
                }, np.full(24000, 0.1, dtype=np.float32)

        loader.engine = MockEngine()
        loader.start(seed=1, max_media_ms=10000)

        pcm_1s = b"\x00\x00" * 16000
        # Lock registration -> prefill still runs, forced listen emits no audio & sets force_listen_count
        ack_off = loader.set_auto_response(enabled=False)
        self.assertTrue(ack_off["server_auto_response_disabled"])
        out1 = loader.step(pcm_1s)
        out2 = loader.step(pcm_1s)
        self.assertEqual(len(prefilled_chunks), 2)
        self.assertEqual(out1.pcm16, b"")
        self.assertEqual(out2.pcm16, b"")
        self.assertTrue(any(e.get("type") == "sage_force_listen_gate" for e in out1.events))
        self.assertEqual(duplex._streaming_generate_count, 2)

        # Unlock -> restores force_listen_count=0 -> normal speak resumes
        ack_on = loader.set_auto_response(enabled=True)
        self.assertFalse(ack_on["server_auto_response_disabled"])
        self.assertEqual(duplex.force_listen_count, 0)
        out3 = loader.step(pcm_1s)
        self.assertGreater(len(out3.pcm16), 0)
        self.assertEqual(out3.diagnostic_text, "Hello!")


if __name__ == "__main__":
    unittest.main()
