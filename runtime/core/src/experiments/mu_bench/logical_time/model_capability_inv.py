"""Classify deterministic model-capability aborts that auto-seal as `inv` (0-score).

Only genuine infrastructure failures (ASR/TTS/gateway outages, OOM, dead worker,
cloud transport disconnects, session-slot conflicts) should remain unsealed EXH
for rerun. The four deterministic model-capability failure modes below preserve
played audio evidence, run standard final evaluation (Judge/RICE/ATC), and seal
directly into `formal/` as `inv` (`run_valid=False`, `eligible=False`, `task_success=False`):

1. `audible_task_audio_has_no_speech_intervals` (non-silent non-speech/noise only)
2. `asr_all_segments_unintelligible` (all voiced segments unintelligible across ASR retries)
3. `logical_session_budget_exhausted` (model failed to reach completion within 1800s logical budget)
4. `model_generation_timeout_healthy_service` (local open-weight generation timeout while
   the model server's `/health` returns HTTP 200, `ok=True`, and zero CUDA/OS OOM signals)
"""
from __future__ import annotations

import socket
from typing import Any

MODEL_CAPABILITY_ASR_ERRORS = frozenset({
    "audible_task_audio_has_no_speech_intervals",
    "asr_all_segments_unintelligible",
})

OOM_ERROR_MARKERS = (
    "outofmemoryerror",
    "cuda out of memory",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "hip out of memory",
    "oom-killed",
    "memory allocation failed",
)

TIMEOUT_MESSAGE_MARKERS = (
    "did not finish the current audio block",
    "timed out",
    "read operation timed out",
    "generation timeout",
)


def is_oom_error_text(text: str | None) -> bool:
    if not text:
        return False
    low = str(text).lower()
    return any(marker in low for marker in OOM_ERROR_MARKERS)


def is_model_capability_asr_error(exc: BaseException) -> bool:
    return (
        type(exc).__name__ == "AudibleASRError"
        and str(exc).strip() in MODEL_CAPABILITY_ASR_ERRORS
    )


def is_logical_budget_exhausted_error(exc: BaseException) -> bool:
    return (
        isinstance(exc, RuntimeError)
        and "logical session budget exhausted" in str(exc).lower()
    )


def _is_generation_timeout_exception(exc: BaseException) -> bool:
    # Never classify any OOM-carrying exception as a model-capability timeout.
    payload = getattr(exc, "payload", None)
    combined_parts = [type(exc).__name__, str(exc)]
    if isinstance(payload, dict):
        combined_parts.append(str(payload.get("error_type") or ""))
        combined_parts.append(str(payload.get("error") or ""))
        tb_tail = payload.get("traceback_tail")
        if isinstance(tb_tail, list):
            combined_parts.extend(str(x) for x in tb_tail)
    combined = " ".join(combined_parts)
    if is_oom_error_text(combined):
        return False

    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    # urllib wraps socket.timeout inside URLError(reason=TimeoutError/socket.timeout)
    reason = getattr(exc, "reason", None)
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return True
    # hardened_openweight_service wraps backend TimeoutError as WorkerHTTPError(409)
    if type(exc).__name__ == "WorkerHTTPError" and isinstance(payload, dict):
        et = str(payload.get("error_type") or "")
        err_msg = str(payload.get("error") or "").lower()
        if et in ("TimeoutError", "ReadTimeout", "TimeoutExpired"):
            return True
        if any(m in err_msg for m in TIMEOUT_MESSAGE_MARKERS):
            return True
    return False


def classify_openweight_generation_timeout(
    exc: BaseException,
    *,
    openweight: bool,
    adapter: Any,
    recorded_ticks: int,
    health_timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Verify via `/health` that an open-weight generation timeout is a model hang, not OOM/crash.

    Returns an audit dict (after safely aborting the hung session to free GPU slots) iff:
      - `openweight` is True (never applies to cloud realtime APIs),
      - at least one audio tick has been recorded (so stereo `both.wav` is non-empty),
      - `exc` is a generation timeout without OOM markers, AND
      - `adapter.client.health()` returns HTTP 200, `ok=True`, `cuda_oom_detected` is False,
        `oom_count == 0`, `last_actor_exit_code != -9`, and `last_error` has no OOM markers.
    Otherwise returns None so the caller re-raises as a normal infrastructure failure (EXH).
    """
    if not openweight or recorded_ticks <= 0:
        return None
    if not _is_generation_timeout_exception(exc):
        return None
    client = getattr(adapter, "client", None)
    health_fn = getattr(client, "health", None)
    if not callable(health_fn):
        return None
    try:
        health = health_fn(timeout=health_timeout)
    except Exception:
        return None
    if not isinstance(health, dict):
        return None
    payload = health.get("payload") if isinstance(health.get("payload"), dict) else {}
    http_ok = health.get("http_status") == 200 and health.get("ok") is True and payload.get("ok") is True
    oom_detected = (
        payload.get("cuda_oom_detected") is True
        or int(payload.get("oom_count") or 0) > 0
        or payload.get("last_actor_exit_code") == -9
        or is_oom_error_text(str(payload.get("last_error") or ""))
        or is_oom_error_text(str(payload.get("last_error_type") or ""))
    )
    if not http_ok or oom_detected:
        return None

    abort_result: Any = None
    force_abort = getattr(adapter, "force_abort", None)
    if callable(force_abort):
        try:
            abort_result = force_abort(reason="model_generation_timeout_healthy_service")
        except Exception as abort_exc:
            abort_result = {"aborted": False, "error_type": type(abort_exc).__name__, "error": str(abort_exc)}

    return {
        "reason": "model_generation_timeout_healthy_service",
        "error_type": type(exc).__name__,
        "error": str(exc)[:500],
        "recorded_ticks": int(recorded_ticks),
        "health_probe": health,
        "force_abort": abort_result,
    }


def apply_model_capability_inv_override(
    score_payload: dict[str, Any],
    *,
    reason: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Force a model-capability abort onto standard `inv` semantics (0 task score, valid eval)."""
    score_payload["task_success"] = False
    if "task_success_with_authorization_gate" in score_payload:
        score_payload["task_success_with_authorization_gate"] = False
    if "strict_joint_success" in score_payload:
        score_payload["strict_joint_success"] = False
    if "strict_joint_task_success" in score_payload:
        score_payload["strict_joint_task_success"] = False
    if "timing_success" in score_payload:
        score_payload["timing_success"] = False
    if "timing_pass" in score_payload:
        score_payload["timing_pass"] = False
    if "pure_task_success" in score_payload:
        score_payload["pure_task_success"] = False
    if "strict_pure_task_success" in score_payload:
        score_payload["strict_pure_task_success"] = False

    score_payload["run_valid"] = False
    score_payload["valid_model_result"] = False
    score_payload["eligible_for_model_score_denominator"] = False
    score_payload["clock_integrity_pass"] = True
    score_payload["simulator_valid"] = True
    score_payload["evaluation_valid"] = True

    score_payload["incompleteness_stratum"] = reason
    score_payload["model_capability_inv_auto_sealed"] = True
    score_payload["model_capability_inv_reason"] = reason
    if details is not None:
        score_payload["model_capability_inv_details"] = details

    tag = f"model_capability_inv:{reason}"
    for list_key in ("task_failures", "failures"):
        existing = score_payload.get(list_key)
        if isinstance(existing, list):
            if tag not in existing:
                existing.append(tag)
        else:
            score_payload[list_key] = [tag]
    return score_payload
