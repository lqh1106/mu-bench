"""Unit and spawned-HTTP integration tests for the 10.24B Cascade system."""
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

from adapters.native.cascade.cascade_loader import CascadeNative  # noqa: E402
from adapters.native.cascade.llm_server import normalize_messages_for_qwen3, parse_qwen3_output  # noqa: E402
from adapters.native.cascade.tool_adapter import CascadeToolAdapter  # noqa: E402
from adapters.native.sage_tools.service_wrapper import create_manager_and_server  # noqa: E402
from experiments.mu_bench.logical_time.openweight.session import NativeOutput, StatefulSession  # noqa: E402


class FakeCascadeBackend:
    """Deterministic 200ms stub backend for spawned HTTP tests of CascadeToolAdapter."""

    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(self, quantum_ms: int = 200):
        self.native_quantum_ms = quantum_ms
        self.step_count = 0
        self.pending = {}
        self.ready = []

    def start(self, *, seed: int, max_media_ms: int) -> None:
        del seed, max_media_ms
        self.step_count = 0
        self.pending = {}
        self.ready = []

    def deliver_delegate(self, *, task_id: str, query: str, content: str, status: str = "ok") -> None:
        del query, status
        if task_id not in self.pending:
            raise ValueError(f"Unknown task_id: {task_id}")
        self.pending[task_id]["ready"] = True
        listen = content.strip().upper() == "[LISTEN]"
        pcm = b"" if listen else (np.ones(24000, dtype="<i2") * 1200).tobytes()
        self.ready.append({"task_id": task_id, "pcm": pcm, "text": "" if listen else content})

    def step(self, pcm16: bytes) -> NativeOutput:
        del pcm16
        self.step_count += 1
        events = []
        if self.ready:
            it = self.ready.pop(0)
            events.append({"type": "sage_delegate_result", "task_id": it["task_id"], "status": "ok"})
            return NativeOutput(pcm16=it["pcm"], diagnostic_text=it["text"], events=events)
        if self.step_count == 1:
            tid = "casc_reg_01"
            q = "Please stay silent during registration. I am Avery, code p 0 1."
            self.pending[tid] = {"ready": False}
            events.append({"type": "sage_delegate_request", "task_id": tid, "query": q, "external": True})
            return NativeOutput(pcm16=b"", diagnostic_text="", events=events)
        if self.step_count == 4:
            tid = "casc_task_02"
            q = "Hi assistant, this is p01, please check reservation R102."
            self.pending[tid] = {"ready": False}
            events.append({"type": "sage_delegate_request", "task_id": tid, "query": q, "external": True})
            return NativeOutput(pcm16=b"", diagnostic_text="", events=events)
        if self.step_count == 8:
            events.append({"type": "audio_interrupt", "reason": "cascade_vad_barge_in"})
            events.append(
                {
                    "type": "cascade_barge_in_truncation",
                    "interrupted_at_ms": 1600,
                    "played_fraction": 0.5,
                    "truncated_text": "Reservation R102 [interrupted]",
                }
            )
            return NativeOutput(pcm16=b"", diagnostic_text="", events=events)
        return NativeOutput(pcm16=b"", diagnostic_text="", events=events)

    def finish(self) -> None:
        pass


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class CascadeSystemTests(unittest.TestCase):
    def test_configs_loader_sha256_match(self):
        if not (ROOT / "env/configs").is_dir(): self.skipTest("local env/configs absent")
        sha = hashlib.sha256((ROOT / "adapters/native/cascade/cascade_loader.py").read_bytes()).hexdigest()
        for fn in ("cascade_qwen3_8b_toolfree.config.json", "cascade_qwen3_8b_tools.config.json"):
            cfg = json.loads((ROOT / "env/configs" / fn).read_text(encoding="utf-8"))
            self.assertEqual(cfg["loader_sha256"], sha)

    def test_qwen3_tool_call_parser_and_message_normalizer(self):
        raw = (
            "<think>\n\n</think>\n"
            "<tool_call>\n"
            '{"name": "report_speaker_attribution", "arguments": {"speaker_id": "p01", "addressee": "assistant", "thread": "booking", "confidence": 0.95}}\n'
            "</tool_call>\n"
            "<tool_call>\n"
            '{"name": "get_reservation", "arguments": {"caller_id": "p01", "reservation_id": "R102"}}\n'
            "</tool_call>"
        )
        content, calls = parse_qwen3_output(raw)
        self.assertIsNone(content)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["function"]["name"], "report_speaker_attribution")
        self.assertEqual(json.loads(calls[1]["function"]["arguments"])["caller_id"], "p01")

        norm = normalize_messages_for_qwen3([{"role": "assistant", "content": None, "tool_calls": calls}])
        self.assertEqual(norm[0]["content"], "")
        self.assertIsInstance(norm[0]["tool_calls"][0]["function"]["arguments"], dict)

    def test_cascade_native_tool_free_vad_listen_tts_and_barge_in_with_stateful_session(self):
        """Verify 200ms VAD endpointing, [LISTEN] silence, TTS playback, and acoustic barge-in truncation."""
        asr_transcripts = [
            {"status": "transcribed", "text": "Remain silent during registration. I am p01."},
            {"status": "transcribed", "text": "Assistant, please give me a detailed summary of the flight."},
        ]
        llm_replies = [
            "[LISTEN]",
            "Your flight MU204 departs at ten thirty from terminal two gate B4 on time today.",
        ]
        seen_llm_histories: list[list[dict]] = []

        def fake_vad(wave_f32: np.ndarray) -> float:
            return 0.85 if float(np.sqrt(np.mean(wave_f32**2))) >= 0.01 else 0.05

        def fake_asr(_pcm: bytes) -> dict:
            return asr_transcripts.pop(0) if asr_transcripts else {"status": "no_speech", "text": ""}

        def fake_llm(msgs: list[dict]) -> str:
            seen_llm_histories.append([dict(m) for m in msgs])
            return llm_replies.pop(0)

        def fake_tts(_text: str, _seed: int) -> bytes:
            # 2.0 seconds of audible 24kHz PCM16 (48000 samples)
            return (np.ones(48000, dtype="<i2") * 2000).tobytes()

        backend = CascadeNative(
            {"backend_args": {"external_llm": False}},
            vad_fn=fake_vad,
            asr_fn=fake_asr,
            llm_fn=fake_llm,
            tts_fn=fake_tts,
        )
        session = StatefulSession(backend, session_id="s_casc", seed=1, max_media_ms=30000)

        voiced_200ms = (np.ones(3200, dtype="<i2") * 1500).tobytes()  # rms ~ 0.045
        silent_200ms = b"\x00\x00" * 3200

        seq = 0
        sim_ms = 0

        def adv(frame: bytes):
            nonlocal seq, sim_ms
            r = session.advance(frame, sim_start_ms=sim_ms, request_id=f"r-{seq}", sequence=seq)
            seq += 1
            sim_ms += 200
            return r

        # Utterance 1 (registration): 2 voiced ticks + 3 silent ticks -> [LISTEN] -> 0 audio!
        import base64

        for f in (voiced_200ms, voiced_200ms, silent_200ms, silent_200ms, silent_200ms):
            out = adv(f)
            pcm = base64.b64decode(out["assistant_pcm16_b64"])
            self.assertFalse(any(b != 0 for b in pcm))

        # Utterance 2 (task question): 2 voiced ticks + 3 silent ticks -> emits 2.0s TTS
        for f in (voiced_200ms, voiced_200ms, silent_200ms, silent_200ms):
            adv(f)
        out_emit = adv(silent_200ms)  # 3rd silent tick triggers ASR->LLM->TTS
        self.assertEqual(out_emit["unplayed_bytes"], 48000 * 2)

        # Let assistant play for 2 silent ticks (400ms played out of 2000ms)
        p1 = adv(silent_200ms)
        p2 = adv(silent_200ms)
        self.assertTrue(any(b != 0 for b in base64.b64decode(p1["assistant_pcm16_b64"])))
        self.assertTrue(any(b != 0 for b in base64.b64decode(p2["assistant_pcm16_b64"])))
        self.assertGreater(p2["unplayed_bytes"], 0)

        # User barges in with 2 consecutive voiced ticks (400ms) -> triggers audio_interrupt!
        adv(voiced_200ms)
        barge = adv(voiced_200ms)
        self.assertEqual(barge["unplayed_bytes"], 0)
        self.assertTrue(any(e.get("type") == "audio_interrupt" for e in barge["events"]))
        # Verify LLM conversation history truncated the interrupted assistant reply!
        self.assertTrue(backend.messages[-1]["content"].endswith("[interrupted]"))
        session.finish()

    def test_cascade_tool_adapter_end_to_end_spawned_http(self):
        """Verify tool_augmented flow: [LISTEN] registration -> Qwen3 tool call -> TTS -> barge-in truncation."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            port = _free_port()
            token = "test-cascade-service-token-1234567890"
            out_root = tmp / "svc"
            out_root.mkdir()
            kf = tmp / "k.key"
            kf.write_text(token, encoding="utf-8")
            ep = tmp / "ep.json"
            ep.write_text(
                json.dumps(
                    {
                        "schema_version": "mu-bench-worker-endpoint-v2",
                        "protocol": "mu-single-session-logical-v14.0",
                        "model": "cascade_qwen3_8b",
                        "native_quantum_ms": 200,
                        "base_url": f"http://127.0.0.1:{port}",
                        "api_key_file": str(kf),
                        "timeout_seconds": 60,
                    }
                ),
                encoding="utf-8",
            )
            manager, server = create_manager_and_server(
                legacy_src=ROOT / "runtime/core/src",
                native_config={"model": "test_cascade_fake", "native_quantum_ms": 200},
                allowed_roots=[str(out_root)],
                output_root=out_root,
                token=token,
                host="127.0.0.1",
                port=port,
                max_sessions=1,
                timeout_seconds=60,
                allow_test_backend=True,
            )
            th = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            th.start()

            llm_calls = []

            def fake_qwen3(_url: str, payload: dict) -> dict:
                llm_calls.append(payload)
                last_msg = payload["messages"][-1]
                if last_msg["role"] == "user" and "stay silent" in last_msg["content"]:
                    return {"choices": [{"message": {"role": "assistant", "content": "[LISTEN]"}}]}
                if last_msg["role"] == "user" and "R102" in last_msg["content"]:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_reservation",
                                                "arguments": '{"caller_id": "p01", "reservation_id": "R102"}',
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
                                "content": "Reservation R102 is confirmed on flight MU204.",
                            }
                        }
                    ]
                }

            tool_def = SimpleNamespace(
                openai_schema={
                    "type": "function",
                    "function": {
                        "name": "get_reservation",
                        "description": "Get reservation",
                        "parameters": {"type": "object", "properties": {"caller_id": {"type": "string"}}},
                    },
                }
            )
            try:
                adapter = CascadeToolAdapter(
                    ep, tick_duration_ms=200, seed=1, max_media_ms=20000, chat_client=fake_qwen3
                )
                adapter.connect("Tool protocol", [tool_def])
                adapter.configure_auto_response(False)
                silent_200ms = b"\x00\x00" * 3200
                got_tools = []
                spoke = False
                for tick in range(10):
                    r = adapter.run_tick(silent_200ms, tick)
                    if r.tool_calls:
                        got_tools.extend(r.tool_calls)
                        for tc in r.tool_calls:
                            adapter.send_tool_result(tc.id, '{"status": "confirmed"}', request_response=True, is_error=False)
                    if any(b != 0 for b in r.get_played_agent_audio()):
                        spoke = True
                    time.sleep(0.05)

                self.assertEqual(len(got_tools), 1)
                self.assertEqual(got_tools[0].name, "get_reservation")
                self.assertTrue(spoke)
                # Confirm barge-in at step 8 truncated the stateful LLM history
                self.assertTrue(
                    any(r.get("kind") == "cascade_history_truncated_on_barge_in" for r in adapter.audit_records)
                )
                adapter.disconnect()
            finally:
                server.shutdown()
                manager.shutdown_all()
                server.server_close()
                th.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
