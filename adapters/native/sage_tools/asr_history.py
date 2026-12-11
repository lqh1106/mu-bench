"""Strictly causal audio-derived conversation history tracker for Sage 1B.

Records ONLY PCM audio that has already crossed the logical-time boundary
(user audio submitted into ``run_tick`` and assistant audio already played out).
Never accesses future turns, oracle speaker mappings, participant roles, or ACLs.
Each audio interval is transcribed at most once using the local ASR gateway.
"""
from __future__ import annotations

from array import array
import base64
import io
import json
import math
import threading
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import wave


def _pcm16_rms(pcm: bytes) -> float:
    if len(pcm) < 2:
        return 0.0
    samples = array("h")
    samples.frombytes(pcm[: (len(pcm) // 2) * 2])
    if not samples:
        return 0.0
    mean_sq = sum(int(s) * int(s) for s in samples) / len(samples)
    return math.sqrt(mean_sq)


def _pcm16_to_wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def _is_private_or_loopback(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    return host.startswith(("100.", "10.", "192.168.", "172."))


def default_gateway_asr(
    *,
    base_url: str,
    api_key: str,
    wav_bytes: bytes,
    model: str = "gpt-audio-1.5",
    timeout_seconds: float = 60.0,
) -> str:
    """Transcribe one WAV clip through MuBench's OpenAI-compatible ASR gateway."""
    url = base_url.rstrip("/") + "/chat/completions"
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe the spoken audio verbatim."},
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_private_or_loopback(url)
        else urllib.request.build_opener()
    )
    with opener.open(req, timeout=timeout_seconds) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = (data["choices"][0]["message"].get("content") or "").strip()
    if raw.startswith("{") and raw.endswith("}"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                status = parsed.get("status")
                if status in ("no_speech", "silence"):
                    return ""
                return str(parsed.get("text") or "").strip()
        except json.JSONDecodeError:
            pass
    return raw


class CausalAudioHistoryTracker:
    """Incrementally transcribes heard user/assistant audio strictly up to a snapshot."""

    def __init__(
        self,
        *,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        gateway_base_url: str = "",
        gateway_api_key: str = "",
        asr_model: str = "gpt-audio-1.5",
        asr_client: Callable[[bytes, int], str] | None = None,
        silence_rms_threshold: float = 120.0,
        max_chunk_seconds: float = 28.0,
    ):
        self.input_sample_rate = input_sample_rate
        self.output_sample_rate = output_sample_rate
        self.gateway_base_url = gateway_base_url
        self.gateway_api_key = gateway_api_key
        self.asr_model = asr_model
        self._asr_client = asr_client
        self.silence_rms_threshold = silence_rms_threshold
        self.max_chunk_seconds = max_chunk_seconds

        self._lock = threading.Lock()
        self._user_pcm = bytearray()
        self._assistant_pcm = bytearray()
        self._logical_ms = 0
        self._user_cursor_bytes = 0
        self._assistant_cursor_bytes = 0
        self.transcript_entries: list[dict[str, Any]] = []

    def record_tick(self, user_pcm: bytes, assistant_pcm: bytes, logical_end_ms: int) -> None:
        with self._lock:
            self._user_pcm.extend(user_pcm)
            self._assistant_pcm.extend(assistant_pcm)
            self._logical_ms = logical_end_ms

    def snapshot_bounds(self) -> tuple[int, int, int]:
        """Freeze causal byte horizons at the exact moment a delegation fires."""
        with self._lock:
            return len(self._user_pcm), len(self._assistant_pcm), self._logical_ms

    def _transcribe_pcm(self, pcm: bytes, sample_rate: int) -> str:
        if len(pcm) < 2 or _pcm16_rms(pcm) < self.silence_rms_threshold:
            return ""
        if self._asr_client is not None:
            return (self._asr_client(pcm, sample_rate) or "").strip()
        wav_bytes = _pcm16_to_wav_bytes(pcm, sample_rate)
        return default_gateway_asr(
            base_url=self.gateway_base_url,
            api_key=self.gateway_api_key,
            wav_bytes=wav_bytes,
            model=self.asr_model,
        )

    def _transcribe_span(self, track: str, pcm: bytes, start_byte: int, sample_rate: int) -> list[dict[str, Any]]:
        if not pcm:
            return []
        bytes_per_sec = sample_rate * 2
        max_bytes = max(bytes_per_sec, int(self.max_chunk_seconds * bytes_per_sec))
        max_bytes -= max_bytes % 2
        entries: list[dict[str, Any]] = []
        offset = 0
        while offset < len(pcm):
            chunk = pcm[offset : offset + max_bytes]
            t0_ms = int((start_byte + offset) * 1000 // bytes_per_sec)
            t1_ms = int((start_byte + offset + len(chunk)) * 1000 // bytes_per_sec)
            offset += len(chunk)
            text = self._transcribe_pcm(chunk, sample_rate)
            if text:
                entries.append(
                    {
                        "track": track,
                        "start_ms": t0_ms,
                        "end_ms": t1_ms,
                        "text": text,
                    }
                )
        return entries

    def transcribe_incremental_up_to(
        self, user_limit_bytes: int, assistant_limit_bytes: int
    ) -> list[dict[str, Any]]:
        """Transcribe only newly heard audio up to the frozen causal bounds.

        Caller holds the backend session serialization lock so cursors advance
        monotonically and never duplicate or reorder transcript segments.
        """
        with self._lock:
            u0 = self._user_cursor_bytes
            a0 = self._assistant_cursor_bytes
            u1 = max(u0, min(user_limit_bytes, len(self._user_pcm)))
            a1 = max(a0, min(assistant_limit_bytes, len(self._assistant_pcm)))
            user_slice = bytes(self._user_pcm[u0:u1])
            asst_slice = bytes(self._assistant_pcm[a0:a1])

        new_entries: list[dict[str, Any]] = []
        new_entries.extend(self._transcribe_span("user_audio", user_slice, u0, self.input_sample_rate))
        new_entries.extend(self._transcribe_span("assistant_audio", asst_slice, a0, self.output_sample_rate))
        new_entries.sort(key=lambda item: (item["start_ms"], 0 if item["track"] == "user_audio" else 1))

        with self._lock:
            self._user_cursor_bytes = max(self._user_cursor_bytes, u1)
            self._assistant_cursor_bytes = max(self._assistant_cursor_bytes, a1)
            self.transcript_entries.extend(new_entries)
        return new_entries

    @staticmethod
    def format_entries(entries: list[dict[str, Any]]) -> str:
        if not entries:
            return ""
        lines = []
        for e in entries:
            label = "Heard user/room audio" if e["track"] == "user_audio" else "Assistant spoken audio"
            lines.append(f"[{e['start_ms']/1000:.1f}s-{e['end_ms']/1000:.1f}s {label}]: {e['text']}")
        return "\n".join(lines)
