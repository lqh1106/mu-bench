"""Exempt mid-conversation PlayedPrefixObserver from asr_all_segments_unintelligible.

When a full-duplex model emits an early quiet breath or murmur at the start of
the task window (before any intelligible words have been spoken), Whisper marks
the single early segment as ``unintelligible``.  ``audible_asr_v3.transcribe_response``
then raises ``AudibleASRError("asr_all_segments_unintelligible")``, which
``PlayedPrefixObserver.observe`` re-raises and aborts the entire episode before
the assistant can even take its real turn.

This helper patches ``PlayedPrefixObserver.observe`` in-process (without
modifying read-only core runtime files) so that ONLY
``asr_all_segments_unintelligible`` during online prefix observation is treated
as an empty committed prefix (``""``), with a full audit JSON written next to
the prefix WAV.  All other ``AudibleASRError`` failures and final post-episode
ASR checks remain strictly enforced.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


EXEMPTED_ERROR = "asr_all_segments_unintelligible"
EXEMPTION_POLICY = "exempt_prefix_all_segments_unintelligible_v1"


def install_played_prefix_unintelligible_exemption() -> None:
    """Idempotently wrap PlayedPrefixObserver.observe to exempt unintelligible prefixes."""
    from experiments.mu_bench.logical_time.audible_asr_v3 import AudibleASRError
    from experiments.mu_bench.logical_time.openweight_bridge import PlayedPrefixObserver

    if getattr(PlayedPrefixObserver.observe, "_sage_unintelligible_exempted", False):
        return

    original_observe = PlayedPrefixObserver.observe

    def _exempted_observe(self: Any, observation: Any = None, *args: Any, **kwargs: Any) -> Any:
        try:
            return original_observe(self, observation, *args, **kwargs)
        except AudibleASRError as exc:
            if str(exc) != EXEMPTED_ERROR:
                raise
            pcm, _rate, _task_start_ms, intervals = self.snapshot()
            digest = hashlib.sha256(pcm).hexdigest()
            self.last_digest = digest
            result = dict(self.last_result or {})
            result.update(
                {
                    "asr_derived": True,
                    "asr_transcript_scope": "task_only_actual_assistant_waveform",
                    "status": "unintelligible_prefix_exempted",
                    "assistant_text": "",
                    "assistant_fragments": [],
                    "assistant_intervals": intervals,
                    "asr_failure": str(exc),
                    "asr_unintelligible_exempted": True,
                    "asr_exemption_policy": EXEMPTION_POLICY,
                }
            )
            self.last_result = result
            root = Path(self.root)
            root.mkdir(parents=True, exist_ok=True)
            audit_path = root / f"played_prefix_{self.index - 1:05d}.asr_unintelligible_exempted.json"
            audit_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            if observation is None:
                return self.last_result
            return observation.model_copy(update={"assistant_committed_prefix": ""})

    _exempted_observe._sage_unintelligible_exempted = True  # type: ignore[attr-defined]
    PlayedPrefixObserver.observe = _exempted_observe  # type: ignore[method-assign]
