"""Native openweight lifecycle binding for BayLing-Duplex (800ms block quantum)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from .session import NativeOutput, SessionProtocolError


def _module(path: str, expected_sha256: str):
    source = Path(path).resolve()
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha256:
        raise SessionProtocolError("native loader source differs from pinned SHA256")
    manifest = source.parent / "SOURCE_MANIFEST.json"
    if manifest.exists():
        for name, digest in json.loads(manifest.read_text())["files_sha256"].items():
            if Path(name).name != name or hashlib.sha256((source.parent / name).read_bytes()).hexdigest() != digest:
                raise SessionProtocolError(f"native loader dependency differs from pinned SHA256: {name}")
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("mu_v14_native_loader_bayling", source)
    if spec is None or spec.loader is None:
        raise SessionProtocolError("cannot load native source")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _arguments(config: dict[str, Any]) -> argparse.Namespace:
    return argparse.Namespace(**dict(config["backend_args"]))


class BayLingDuplexNative:
    native_quantum_ms = 800
    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(self, module: Any, config: dict[str, Any]) -> None:
        self.owner = module.BayLingDuplexBridgeBackend(_arguments(config))
        if self.owner.CHUNK_SAMPLES * 1000 != self.input_sample_rate * self.native_quantum_ms:
            raise SessionProtocolError("unexpected BayLing-Duplex chunk size")

    def start(self, *, seed: int, max_media_ms: int) -> None:
        self.owner.reset(seed=seed, max_media_ms=max_media_ms)

    def step(self, pcm16: bytes) -> NativeOutput:
        out_pcm, diag_text, events = self.owner.step_pcm(pcm16)
        return NativeOutput(pcm16=out_pcm, diagnostic_text=diag_text, events=events)

    def finish(self) -> None:
        self.owner.close()


def build_native_backend(config: dict[str, Any]):
    if config.get("system_prompt") is not None:
        raise SessionProtocolError("only original official model defaults are allowed")
    if config.get("model") != "bayling_duplex":
        raise SessionProtocolError("unknown native model")
    module = _module(config["loader_module"], config["loader_sha256"])
    return BayLingDuplexNative(module, config)
