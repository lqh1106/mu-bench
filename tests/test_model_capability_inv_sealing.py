"""Unit tests for auto-sealing deterministic model-capability failures as `inv`."""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mubench.config import activate, profile
from mubench.summary import aggregate

activate(profile("native", "tool_free"))

from experiments.mu_bench.logical_time.audible_asr_v3 import AudibleASRError  # noqa: E402
from experiments.mu_bench.logical_time.integrity import played_assistant_evidence  # noqa: E402
from experiments.mu_bench.logical_time.model_capability_inv import (  # noqa: E402
    apply_model_capability_inv_override,
    classify_openweight_generation_timeout,
    is_logical_budget_exhausted_error,
    is_model_capability_asr_error,
    is_oom_error_text,
)
from experiments.mu_bench.logical_time.openweight.client import SessionClient, WorkerHTTPError  # noqa: E402
from experiments.mu_bench.logical_time.openweight_bridge import PlayedPrefixObserver  # noqa: E402
import hardened_openweight_service as hardened  # noqa: E402


class _FakeHealthServer:
    def __init__(self, status_code: int, payload: dict, token: str = "tok"):
        self.status_code = status_code
        self.payload = payload
        self.token = token
        parent = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                if self.headers.get("Authorization") != f"Bearer {parent.token}":
                    self.send_response(401)
                    self.end_headers()
                    return
                raw = json.dumps(parent.payload).encode()
                self.send_response(parent.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_a):
        self.srv.shutdown()
        self.srv.server_close()


class _FakeAdapter:
    def __init__(self, client):
        self.client = client
        self.aborted_reasons = []
        self.is_connected = True

    def force_abort(self, *, reason: str = ""):
        self.aborted_reasons.append(reason)
        self.is_connected = False
        return {"aborted": True, "reason": reason}


class TestModelCapabilityInvSealing(unittest.TestCase):
    def test_asr_error_classification_strict(self):
        self.assertTrue(is_model_capability_asr_error(AudibleASRError("audible_task_audio_has_no_speech_intervals")))
        self.assertTrue(is_model_capability_asr_error(AudibleASRError("asr_all_segments_unintelligible")))
        # Infra ASR errors MUST NOT be treated as model-capability inv
        self.assertFalse(is_model_capability_asr_error(AudibleASRError("missing_asr_endpoint_or_key")))
        self.assertFalse(is_model_capability_asr_error(AudibleASRError("malformed_asr_response")))
        self.assertFalse(is_model_capability_asr_error(AudibleASRError("asr_http_502")))
        self.assertFalse(is_model_capability_asr_error(RuntimeError("asr_all_segments_unintelligible")))

    def test_logical_budget_classification(self):
        self.assertTrue(is_logical_budget_exhausted_error(
            RuntimeError("logical session budget exhausted before event/closure completion")
        ))
        self.assertTrue(is_logical_budget_exhausted_error(
            RuntimeError("logical session budget exhausted before confirmed bilateral completion")
        ))
        self.assertFalse(is_logical_budget_exhausted_error(RuntimeError("socket reset by peer")))

    def test_played_prefix_observer_handles_model_capability_asr_and_raises_on_infra(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pcm = b"\x10\x00" * 1600
            obs = PlayedPrefixObserver(
                artifact_dir=root,
                bridge="unused",
                values={},
                snapshot=lambda: (pcm, 16000, 0, [{"start_ms": 0, "end_ms": 100}]),
            )
            with patch(
                "experiments.mu_bench.logical_time.audible_asr_v3.transcribe_response",
                side_effect=AudibleASRError("asr_all_segments_unintelligible"),
            ):
                res = obs.observe(is_final=True)
            self.assertEqual(res["status"], "model_no_intelligible_speech")
            self.assertEqual(res["model_capability_inv_reason"], "asr_all_segments_unintelligible")
            # Must pass integrity.played_assistant_evidence cleanly with empty turns
            turns = played_assistant_evidence(res, task_start_ms=0, session_end_ms=100)
            self.assertEqual(turns, [])

            # Genuine ASR outage MUST still raise
            obs2 = PlayedPrefixObserver(
                artifact_dir=root / "infra",
                bridge="unused",
                values={},
                snapshot=lambda: (pcm, 16000, 0, [{"start_ms": 0, "end_ms": 100}]),
            )
            with patch(
                "experiments.mu_bench.logical_time.audible_asr_v3.transcribe_response",
                side_effect=AudibleASRError("malformed_asr_response"),
            ):
                with self.assertRaises(AudibleASRError):
                    obs2.observe(is_final=True)

    def test_openweight_timeout_healthy_no_oom_seals_inv_and_aborts_slot(self):
        payload = {"ok": True, "cuda_oom_detected": False, "oom_count": 0, "last_actor_exit_code": None}
        with _FakeHealthServer(200, payload) as srv:
            client = SessionClient(f"http://127.0.0.1:{srv.port}", "tok")
            adapter = _FakeAdapter(client)
            exc = WorkerHTTPError(
                409,
                json.dumps({"ok": False, "error_type": "TimeoutError", "error": "Voila generation did not finish the current audio block within 120s"}),
                {"ok": False, "error_type": "TimeoutError", "error": "Voila generation did not finish the current audio block within 120s"},
            )
            audit = classify_openweight_generation_timeout(exc, openweight=True, adapter=adapter, recorded_ticks=15)
            self.assertIsNotNone(audit)
            self.assertEqual(audit["reason"], "model_generation_timeout_healthy_service")
            self.assertEqual(adapter.aborted_reasons, ["model_generation_timeout_healthy_service"])
            self.assertFalse(adapter.is_connected)

    def test_openweight_timeout_rejected_when_oom_or_unhealthy_or_cloud(self):
        # 1. Health reports CUDA OOM -> must return None (stays EXH for rerun)
        oom_payload = {"ok": True, "cuda_oom_detected": True, "oom_count": 1, "last_actor_exit_code": -9}
        with _FakeHealthServer(200, oom_payload) as srv:
            client = SessionClient(f"http://127.0.0.1:{srv.port}", "tok")
            adapter = _FakeAdapter(client)
            audit = classify_openweight_generation_timeout(TimeoutError("timed out"), openweight=True, adapter=adapter, recorded_ticks=15)
            self.assertIsNone(audit)
            self.assertEqual(adapter.aborted_reasons, [])

        # 2. Health returns 503 -> must return None (stays EXH)
        with _FakeHealthServer(503, {"ok": False}) as srv:
            client = SessionClient(f"http://127.0.0.1:{srv.port}", "tok")
            adapter = _FakeAdapter(client)
            audit = classify_openweight_generation_timeout(socket.timeout("read timed out"), openweight=True, adapter=adapter, recorded_ticks=15)
            self.assertIsNone(audit)

        # 3. Cloud model timeout (openweight=False) -> NEVER auto-sealed as inv
        ok_payload = {"ok": True, "cuda_oom_detected": False, "oom_count": 0}
        with _FakeHealthServer(200, ok_payload) as srv:
            client = SessionClient(f"http://127.0.0.1:{srv.port}", "tok")
            adapter = _FakeAdapter(client)
            audit = classify_openweight_generation_timeout(TimeoutError("cloud ws timeout"), openweight=False, adapter=adapter, recorded_ticks=15)
            self.assertIsNone(audit)

        # 4. OOM exception text -> NEVER auto-sealed even if /health says ok
        with _FakeHealthServer(200, ok_payload) as srv:
            client = SessionClient(f"http://127.0.0.1:{srv.port}", "tok")
            adapter = _FakeAdapter(client)
            exc = WorkerHTTPError(409, "CUDA out of memory", {"ok": False, "error_type": "OutOfMemoryError", "error": "CUDA out of memory"})
            audit = classify_openweight_generation_timeout(exc, openweight=True, adapter=adapter, recorded_ticks=15)
            self.assertIsNone(audit)

    def test_hardened_manager_oom_diagnostics_and_summary_integration(self):
        mgr = SimpleNamespace()
        self.assertFalse(hardened.manager_health_diagnostics(mgr)["cuda_oom_detected"])
        hardened.record_manager_error(mgr, RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
        diag = hardened.manager_health_diagnostics(mgr)
        self.assertTrue(diag["cuda_oom_detected"])
        self.assertEqual(diag["oom_count"], 1)
        self.assertTrue(is_oom_error_text(diag["last_error"]))

        # Apply override -> verify summary.py treats it as inv (included in default, excluded by --run-valid-only)
        score = {
            "task_success": True,
            "strict_joint_success": True,
            "timing_success": True,
            "run_valid": True,
            "valid_model_result": True,
            "eligible_for_model_score_denominator": True,
            "task_failures": [],
            "failures": [],
        }
        apply_model_capability_inv_override(score, reason="asr_all_segments_unintelligible")
        self.assertFalse(score["task_success"])
        self.assertFalse(score["run_valid"])
        self.assertFalse(score["eligible_for_model_score_denominator"])
        self.assertTrue(score["clock_integrity_pass"])
        self.assertTrue(score["simulator_valid"])
        self.assertTrue(score["evaluation_valid"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c1 = root / "demo_model/tool_free/baseline/formal/case_a__g-small__a-clean__c-weak"
            c2 = root / "demo_model/tool_free/baseline/formal/case_b__g-small__a-clean__c-weak"
            for d, sc, r_val in [
                (c1, {"task_success": True, "run_valid": True}, {"routing_score": 1.0, "continuity_score": 1.0, "isolation_score": 1.0, "equity_score": 1.0}),
                (c2, score, {"routing_score": 0.0, "continuity_score": 0.0, "isolation_score": 0.2, "equity_score": 0.0}),
            ]:
                d.mkdir(parents=True, exist_ok=True)
                (d / "release_receipt.json").write_text(json.dumps({"complete": True}))
                (d / "score.json").write_text(json.dumps(sc))
                (d / "rice_score.json").write_text(json.dumps(r_val))
            rows_all, skipped_all = aggregate(root, run_valid_only=False)
            self.assertEqual(skipped_all, [])
            overall_all = [r for r in rows_all if r["variant"] == "overall"][0]
            self.assertEqual(overall_all["cases"], 2)
            self.assertEqual(overall_all["run_valid_true"], 1)
            self.assertEqual(overall_all["run_valid_false"], 1)
            self.assertAlmostEqual(overall_all["task_success_pct"], 50.0)

            rows_valid, skipped_valid = aggregate(root, run_valid_only=True)
            self.assertEqual(len(skipped_valid), 1)
            overall_valid = [r for r in rows_valid if r["variant"] == "overall"][0]
            self.assertEqual(overall_valid["cases"], 1)
            self.assertAlmostEqual(overall_valid["task_success_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
