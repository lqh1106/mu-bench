"""BayLing-Duplex synchronous logical-time bridge loader for mu-Bench.

Connects StatefulSession child actors synchronously to the dedicated warm
BayLing-Duplex companion GPU worker on the same pod (zero background generation,
strict pause barrier, fresh causal state per session, official defaults only).
"""
from __future__ import annotations

import argparse
import base64
import json
from typing import Any
import urllib.request

OFFICIAL_DEFAULT_PROMPT_SOURCES = {
    "bayling-duplex": "BayLing-Models/BayLing-Duplex official duplex.py default (no system prompt)",
}


def require_model_default_prompt(system_prompt: str | None) -> None:
    if system_prompt is not None:
        raise ValueError("custom system prompts are forbidden; use the model official default")


class BayLingDuplexBridgeBackend:
    INPUT_SR = 16000
    OUTPUT_SR = 24000
    QUANTUM_MS = 800
    CHUNK_SAMPLES = 12800

    def __init__(self, args: argparse.Namespace) -> None:
        require_model_default_prompt(getattr(args, "system_prompt", None))
        self.companion_url = str(getattr(args, "companion_url", "http://127.0.0.1:8240")).rstrip("/")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post(self, path: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
        req = urllib.request.Request(
            self.companion_url + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(f"BayLing companion error on {path}: {data.get('error')}")
        return data

    def reset(self, *, seed: int, max_media_ms: int) -> None:
        self._post("/reset", {"seed": int(seed), "max_media_ms": int(max_media_ms)})

    def step_pcm(self, pcm16: bytes) -> tuple[bytes, str, list[dict[str, Any]]]:
        res = self._post("/step", {"pcm16_b64": base64.b64encode(pcm16).decode("ascii")})
        b64 = res.get("pcm16_b64") or ""
        out_pcm = base64.b64decode(b64) if b64 else b""
        return out_pcm, str(res.get("diagnostic_text") or ""), list(res.get("events") or [])

    def close(self) -> None:
        try:
            self._post("/close", {}, timeout=30.0)
        except Exception:
            pass
