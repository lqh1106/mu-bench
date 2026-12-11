#!/usr/bin/env python3
"""Isolated runner entrypoint for Sage-Interaction on the tool_augmented audio track.

Supports all three Sage tool-augmented protocols via ``MUBENCH_SAGE_DELEGATION_MODE``:
- ``1a`` (default, ``sage``): stateless backend tool calling (DeepSeek)
- ``1b`` (``sage_1b``): stateful backend tool calling with causal audio ASR history
- ``0``  (``sage_0``): pure 9B frontend direct tool calling (no DeepSeek)
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native.sage_tools.adapter import SageToolAdapter  # noqa: E402
from adapters.native.sage_tools.direct_adapter import SageDirectToolAdapter  # noqa: E402
from adapters.native.sage_tools.prefix_asr_exemption import (  # noqa: E402
    install_played_prefix_unintelligible_exemption,
)


def _install_sage_tool_adapter_shim() -> None:
    """Bind the selected Sage adapter to the PCM tool adapter import slot for this subprocess."""
    mode = (os.environ.get("MUBENCH_SAGE_DELEGATION_MODE") or "1a").strip().lower()
    adapter_cls = SageDirectToolAdapter if mode in ("0", "sage_0", "direct") else SageToolAdapter
    mod_name = "adapters.providers.moss.tools"
    shim = types.ModuleType(mod_name)
    shim.MossToolAdapter = adapter_cls
    shim.SageToolAdapter = SageToolAdapter
    shim.SageDirectToolAdapter = SageDirectToolAdapter
    sys.modules[mod_name] = shim


def main() -> None:
    _install_sage_tool_adapter_shim()
    install_played_prefix_unintelligible_exemption()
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
