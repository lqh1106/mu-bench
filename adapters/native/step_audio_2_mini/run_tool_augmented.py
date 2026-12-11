#!/usr/bin/env python3
"""Isolated runner entrypoint for `step_audio_2_mini` on the `tool_augmented` audio track."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native.step_audio_2_mini.tool_adapter import StepAudio2MiniToolAdapter  # noqa: E402
from adapters.native.sage_tools.prefix_asr_exemption import (  # noqa: E402
    install_played_prefix_unintelligible_exemption,
)


def main() -> None:
    install_played_prefix_unintelligible_exemption()
    mod_name = "adapters.providers.moss.tools"
    shim = types.ModuleType(mod_name)
    shim.MossToolAdapter = StepAudio2MiniToolAdapter
    shim.StepAudio2MiniToolAdapter = StepAudio2MiniToolAdapter
    sys.modules[mod_name] = shim

    runner = ROOT / "runtime/runners/tool_augmented_audio/run_mu_logical_voice.py"
    spec = importlib.util.spec_from_file_location("mubench_tool_augmented_audio_runner", runner)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load runner: {runner}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()
