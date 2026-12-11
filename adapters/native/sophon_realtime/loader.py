"""Frame-synchronous full-duplex logical-time speech bridge loader for `sophon_realtime` (200ms quantum)."""
from __future__ import annotations

import argparse
import base64
import json
from typing import Any
import urllib.request
import uuid

OFFICIAL_DEFAULT_PROMPT_SOURCES = {
    "sophon-realtime-4b-e2e": "adventists-ai/sophon-realtime e2e/config/system_prompt.json['en'] & tools.py SYS_TOOL['en']",
}


def require_model_default_prompt(system_prompt: str | None) -> None:
    if system_prompt is not None:
        raise ValueError("custom system prompts are forbidden; use the model official default")


class SophonRealtimeBridgeBackend:
    INPUT_SR = 16000
    OUTPUT_SR = 24000
    QUANTUM_MS = 200
    CHUNK_SAMPLES = 3200

    def __init__(self, args: argparse.Namespace) -> None:
        require_model_default_prompt(getattr(args, "system_prompt", None))
        self.companion_url = str(getattr(args, "companion_url", "http://127.0.0.1:8250")).rstrip("/")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.companion_sid = ""
        self.seed = 0
        self.logical_ms = 0

    def _post(self, path: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
        req = urllib.request.Request(
            self.companion_url + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(f"sophon_realtime companion error on {path}: {data.get('error')}")
        return data

    def reset(self, *, seed: int, max_media_ms: int) -> None:
        del max_media_ms
        if self.companion_sid:
            try:
                self._post("/close_session", {"session_id": self.companion_sid}, timeout=15.0)
            except Exception:
                pass
        self.seed = int(seed)
        self.logical_ms = 0
        self.companion_sid = "soph_" + uuid.uuid4().hex
        self._post("/open_session", {"session_id": self.companion_sid, "seed": self.seed}, timeout=60.0)

    def step_pcm(self, pcm16: bytes) -> tuple[bytes, str, list[dict[str, Any]]]:
        self.logical_ms += self.QUANTUM_MS
        res = self._post(
            "/step_duplex",
            {
                "session_id": self.companion_sid,
                "pcm16_b64": base64.b64encode(pcm16).decode("ascii"),
            },
            timeout=120.0,
        )
        b64 = res.get("pcm16_b64") or ""
        out_pcm = base64.b64decode(b64) if b64 else b""
        text = str(res.get("text") or "")
        return out_pcm, text, []

    def close(self) -> None:
        if self.companion_sid:
            try:
                self._post("/close_session", {"session_id": self.companion_sid}, timeout=15.0)
            except Exception:
                pass
            self.companion_sid = ""
