"""Unit tests for Sage 1B `tool_free` (`SageStatefulToolFreeNative`)."""
from __future__ import annotations

import audioop
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (
    ROOT / "compat",
    ROOT / "adapters/native/sage/src",
    ROOT / "runtime/core/src",
    ROOT / "runtime/core",
    ROOT / "judges/common/src",
    ROOT,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adapters.native.sage_tools import stateful_toolfree_loader as loader_mod


class _FakeVoiceEngine:
    def __init__(self, scripted_steps):
        self.scripted = list(scripted_steps)
        self.idx = 0
        self.received_deliveries = []
        self.begun = False
        self.ended = False

    def begin(self):
        self.begun = True

    def step(self, waveform, text, deliveries, interrupt_speech=False):
        del waveform, text, interrupt_speech
        if deliveries:
            self.received_deliveries.extend(deliveries)
        if self.idx < len(self.scripted):
            res, aud = self.scripted[self.idx]
            self.idx += 1
        else:
            res, aud = (
                {"action": "listen", "text": "", "end_of_turn": False, "speech_interrupted": False, "input_rms": 0.0},
                None,
            )
        return dict(res), aud

    def end(self):
        self.ended = True


def _tone_pcm16(sample_rate: int, amp: int) -> bytes:
    arr = np.full(sample_rate, amp, dtype="<i2")
    return arr.tobytes()


class TestSage1BToolFree(unittest.TestCase):
    def _base_cfg(self) -> dict:
        return {
            "model": "sage",
            "backend_args": {
                "model_path": "/tmp/mubench-sage-s3",
                "repo_path": str(ROOT / "third_party/models/Sage-Interaction/source"),
                "ref_audio": str(ROOT / "env/resources/sage/system_ref_audio.wav"),
            },
        }

    def test_stateful_multi_turn_causal_history_and_no_future_leak(self):
        asr_calls = []

        def fake_asr(pcm: bytes, sr: int) -> str:
            rms = audioop.rms(pcm, 2)
            asr_calls.append((sr, len(pcm), rms))
            if sr == 16000 and rms > 500:
                return f"user_turn_len_{len(pcm) // 32000}s"
            if sr == 24000 and rms > 500:
                return f"asst_turn_len_{len(pcm) // 48000}s"
            return ""

        backend_snapshots = []

        def fake_backend(*, messages, **kwargs):
            del kwargs
            backend_snapshots.append(list(messages))
            return f"Answer #{len(backend_snapshots)}"

        loud_24k = np.full(24000, 3000, dtype=np.float32) / 32768.0
        tiny_tail_24k = np.full(24000, 20, dtype=np.float32) / 32768.0  # int16 rms ~20 <= 80

        scripted = [
            # Tick 1 (1000ms): user speaks loud, assistant listens
            ({"action": "listen", "text": "", "end_of_turn": False, "speech_interrupted": False, "input_rms": 0.1}, None),
            # Tick 2 (2000ms): assistant emits delegate #1
            ({"action": "delegate", "text": '{"query": "Split $90 fairly?"}', "end_of_turn": True, "speech_interrupted": False, "input_rms": 0.0}, None),
            # Tick 3 (3000ms): future loud user speech (must NOT leak into delegate #1!)
            ({"action": "listen", "text": "", "end_of_turn": False, "speech_interrupted": False, "input_rms": 0.1}, None),
            # Tick 4 (4000ms): assistant speaks answer #1 aloud
            ({"action": "speak", "text": "Each pays $30.", "end_of_turn": True, "speech_interrupted": False, "input_rms": 0.0}, loud_24k),
            # Tick 5 (5000ms): assistant emits sub-threshold fade-out tail (rms ~20 <= 80 -> must be zeroed!)
            ({"action": "speak", "text": "", "end_of_turn": True, "speech_interrupted": False, "input_rms": 0.0}, tiny_tail_24k),
            # Tick 6 (6000ms): assistant emits delegate #2 -> must see delegate #1 Q&A + ticks 3..6 incremental audio!
            ({"action": "delegate", "text": '{"query": "Now add $15 parking?"}', "end_of_turn": True, "speech_interrupted": False, "input_rms": 0.0}, None),
            # Tick 7 (7000ms): deliver answer #2
            ({"action": "listen", "text": "", "end_of_turn": False, "speech_interrupted": False, "input_rms": 0.0}, None),
        ]
        eng = _FakeVoiceEngine(scripted)
        native = loader_mod.SageStatefulToolFreeNative(
            self._base_cfg(),
            asr_client=fake_asr,
            backend_requester=fake_backend,
            engine_override=eng,
        )
        try:
            native.start(seed=0, max_media_ms=60000)
            # Tick 1: loud user audio
            native.step(_tone_pcm16(16000, 2000))
            # Tick 2: silent user audio, delegate #1 fires
            native.step(_tone_pcm16(16000, 0))
            # Give background thread 50ms to finish delegate #1 AFTER tick 3 runs? Wait: let tick 3 run first to test causal bound!
            native.step(_tone_pcm16(16000, 2500))  # Tick 3 loud future audio
            time.sleep(0.1)
            # Tick 4: delivers delegate #1 result & speaks loud_24k
            out4 = native.step(_tone_pcm16(16000, 0))
            self.assertGreater(audioop.rms(out4.pcm16, 2), 80)
            # Tick 5: sub-threshold tail -> must be clamped to pure zero!
            out5 = native.step(_tone_pcm16(16000, 0))
            self.assertEqual(audioop.rms(out5.pcm16, 2), 0)
            # Tick 6: delegate #2 fires
            native.step(_tone_pcm16(16000, 0))
            time.sleep(0.1)
            # Tick 7: clears awaiting_ack; Tick 8: delivers delegate #2 result
            native.step(_tone_pcm16(16000, 0))
            native.step(_tone_pcm16(16000, 0))

            self.assertEqual(len(backend_snapshots), 2)
            # Delegate #1: [system, user_1] -> only saw up to 2.0s (NOT tick 3's 2.0-3.0s!)
            m1 = backend_snapshots[0]
            self.assertEqual(len(m1), 2)
            self.assertIn("0.0s-2.0s Heard user/room audio", m1[1]["content"])
            self.assertNotIn("3.0s", m1[1]["content"])

            # Delegate #2: [system, user_1, assistant_1, user_2] -> stateful history + incremental 2.0s-6.0s audio!
            m2 = backend_snapshots[1]
            self.assertEqual(len(m2), 4)
            self.assertIn("Answer #1", m2[2]["content"])
            self.assertIn("2.0s-6.0s Heard user/room audio", m2[3]["content"])
            self.assertIn("Assistant spoken audio", m2[3]["content"])
            self.assertEqual(len(eng.received_deliveries), 2)
        finally:
            native.finish()

    def test_config_sha256_and_symbol_export(self):
        if not (ROOT / "env/configs").is_dir(): self.skipTest("local env/configs absent")
        self.assertIs(loader_mod.SageNative, loader_mod.SageStatefulToolFreeNative)
        cfg_path = ROOT / "env/configs/sage_1b_toolfree.config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            actual_sha = hashlib.sha256(Path(loader_mod.__file__).read_bytes()).hexdigest()
            self.assertEqual(cfg["loader_sha256"], actual_sha)


if __name__ == "__main__":
    unittest.main()
