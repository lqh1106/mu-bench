"""Unit tests for PlayedPrefixObserver model-capability no-speech / unintelligible handling."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mubench.config import activate, profile

activate(profile("native", "tool_augmented"))

from experiments.mu_bench.logical_time import audible_asr_v3  # noqa: E402
from experiments.mu_bench.logical_time.openweight_bridge import PlayedPrefixObserver  # noqa: E402
from adapters.native.sage_tools.prefix_asr_exemption import (  # noqa: E402
    install_played_prefix_unintelligible_exemption,
)


class _FakeObs:
    def __init__(self, prefix: str = "initial") -> None:
        self.assistant_committed_prefix = prefix

    def model_copy(self, update: dict) -> "_FakeObs":
        return _FakeObs(prefix=update.get("assistant_committed_prefix", self.assistant_committed_prefix))


class PrefixASRExemptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        install_played_prefix_unintelligible_exemption()
        install_played_prefix_unintelligible_exemption()

    def test_unintelligible_prefix_is_handled_and_cached(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pcm_state = [b"\x01\x00" * 1600]
            obs_runner = PlayedPrefixObserver(
                artifact_dir=td,
                bridge=None,
                values={},
                snapshot=lambda: (pcm_state[0], 24000, 1000.0, [{"start_ms": 1000.0, "end_ms": 2000.0}]),
            )
            calls = [0]

            def fake_transcribe(*_args, **_kwargs):
                calls[0] += 1
                if calls[0] == 1:
                    raise audible_asr_v3.AudibleASRError("asr_all_segments_unintelligible")
                return {"assistant_text": "Sure, I can check that.", "assistant_fragments": [{"text": "Sure, I can check that."}]}

            with patch.object(audible_asr_v3, "transcribe_response", side_effect=fake_transcribe):
                out1 = obs_runner.observe(_FakeObs("old"))
                self.assertEqual(out1.assistant_committed_prefix, "")
                self.assertEqual(obs_runner.last_result["status"], "model_no_intelligible_speech")
                self.assertEqual(obs_runner.last_result["model_capability_inv_reason"], "asr_all_segments_unintelligible")

                audit_file = Path(td) / "played_prefix_00000.model_no_speech_audit.json"
                self.assertTrue(audit_file.is_file())
                payload = json.loads(audit_file.read_text())
                self.assertEqual(payload["status"], "model_no_intelligible_speech")

                # Same PCM digest should hit cache without calling ASR again.
                out1_cached = obs_runner.observe(_FakeObs("old"))
                self.assertEqual(out1_cached.assistant_committed_prefix, "")
                self.assertEqual(calls[0], 1)

                # Once new speech arrives, normal transcription succeeds.
                pcm_state[0] = b"\x02\x00" * 3200
                out2 = obs_runner.observe(_FakeObs(""))
                self.assertEqual(out2.assistant_committed_prefix, "Sure, I can check that.")
                self.assertEqual(calls[0], 2)

    def test_other_asr_errors_are_still_raised(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            obs_runner = PlayedPrefixObserver(
                artifact_dir=td,
                bridge=None,
                values={},
                snapshot=lambda: (b"\x01\x00" * 1600, 24000, 1000.0, [{"start_ms": 1000.0, "end_ms": 2000.0}]),
            )
            with patch.object(
                audible_asr_v3,
                "transcribe_response",
                side_effect=audible_asr_v3.AudibleASRError("asr_api_failure; see sanitized failure audit"),
            ):
                with self.assertRaises(audible_asr_v3.AudibleASRError):
                    obs_runner.observe(_FakeObs())



    def test_exempted_observe_forwards_is_final(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            obs_runner = PlayedPrefixObserver(
                artifact_dir=td,
                bridge=None,
                values={},
                snapshot=lambda: (b"\x01\x00" * 1600, 24000, 1000.0, [{"start_ms": 1000.0, "end_ms": 2000.0}]),
            )
            with patch.object(
                audible_asr_v3,
                "transcribe_response",
                side_effect=audible_asr_v3.AudibleASRError("asr_all_segments_unintelligible"),
            ):
                res = obs_runner.observe(is_final=True)
            self.assertEqual(res["status"], "model_no_intelligible_speech")
            self.assertEqual(res["model_capability_inv_reason"], "asr_all_segments_unintelligible")
            self.assertTrue(res["is_final_observation"])

if __name__ == "__main__":
    unittest.main()
