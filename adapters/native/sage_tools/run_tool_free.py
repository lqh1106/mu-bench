#!/usr/bin/env python3
"""Isolated runner entrypoint for Sage-Interaction on the tool_free audio track.

Installs the online PlayedPrefixObserver ``asr_all_segments_unintelligible``
exemption before delegating to the standard ``tool_free`` audio runner.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native.sage_tools.prefix_asr_exemption import (  # noqa: E402
    install_played_prefix_unintelligible_exemption,
)


def main() -> None:
    install_played_prefix_unintelligible_exemption()
    runner = ROOT / "runtime/runners/tool_free/run_mu_logical_voice.py"
    spec = importlib.util.spec_from_file_location("mubench_tool_free_audio_runner", runner)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load runner: {runner}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()
