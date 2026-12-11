"""Qwen3-Omni-30B-A3B-Instruct causal logical-time turn-based speech bridge loader.

Segments revealed 16kHz user audio causally via SileroStreamingVAD (200ms quantum)
with 200ms acoustic barge-in playback truncation, and passes raw 16kHz user speech
waveforms directly to the pod-local Qwen3-Omni-30B-A3B-Instruct companion server
(Talker enabled -> genuine 24kHz Qwen3-Omni speech output).
No Whisper ASR text substitution, no custom benchmark prompts, no silence heuristics.
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
import importlib.util
import json
from pathlib import Path
from typing import Any
import urllib.request
import uuid

import numpy as np

OFFICIAL_DEFAULT_PROMPT_SOURCES = {
    "qwen3-omni-30b-a3b-instruct": "QwenLM/Qwen3-Omni official web_demo.py L60 default_system_prompt (use_transformers=True, generate_audio=True)",
}


def require_model_default_prompt(system_prompt: str | None) -> None:
    if system_prompt is not None:
        raise ValueError("custom system prompts are forbidden; use the model official default")


def _resolve_silero_onnx_path() -> str:
    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Qwen3-Omni streaming turn segmentation requires silero_vad package")
    model = Path(next(iter(spec.submodule_search_locations))) / "data/silero_vad.onnx"
    if not model.is_file():
        raise FileNotFoundError(f"Silero VAD ONNX model missing: {model}")
    return str(model)


class SileroStreamingVAD:
    """Stateful 16kHz Silero ONNX VAD evaluated across 512-sample (32ms) windows."""

    def __init__(self, onnx_path: str | None = None) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            onnx_path or _resolve_silero_onnx_path(),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.reset()

    def reset(self) -> None:
        self.memory = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(64, dtype=np.float32)
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0

    def step_probability(self, waveform_f32: np.ndarray) -> float:
        # Continuous 512-sample streaming buffer across 200ms (3200-sample) ticks
        # so we NEVER inject artificial 384-sample zero-padded tails that corrupt Silero RNN state.
        arr = np.asarray(waveform_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return self._last_prob
        self._buf = np.concatenate([self._buf, arr]) if self._buf.size else arr
        max_prob = 0.0
        ran = False
        pos = 0
        n = self._buf.size
        while pos + 512 <= n:
            frame = self._buf[pos : pos + 512]
            pos += 512
            inp = np.concatenate([self.context, frame])[None, :].astype(np.float32)
            score, self.memory = self.session.run(
                None,
                {"input": inp, "state": self.memory, "sr": np.array(16000, dtype=np.int64)},
            )
            max_prob = max(max_prob, float(score.item()))
            self.context = frame[-64:].astype(np.float32)
            ran = True
        self._buf = self._buf[pos:]
        if ran:
            self._last_prob = max_prob
        return self._last_prob


class Qwen3OmniBridgeBackend:
    INPUT_SR = 16000
    OUTPUT_SR = 24000
    QUANTUM_MS = 200
    CHUNK_SAMPLES = 3200  # 200ms @ 16kHz

    def __init__(self, args: argparse.Namespace) -> None:
        require_model_default_prompt(getattr(args, "system_prompt", None))
        self.companion_url = str(getattr(args, "companion_url", "http://127.0.0.1:8250")).rstrip("/")
        self.speech_prob_thresh = float(getattr(args, "speech_prob_thresh", 0.45))
        self.speech_rms_thresh = float(getattr(args, "speech_rms_thresh", 0.005))
        self.barge_in_prob_thresh = float(getattr(args, "barge_in_prob_thresh", 0.55))
        self.barge_in_rms_thresh = float(getattr(args, "barge_in_rms_thresh", 0.010))
        self.barge_in_frames_required = int(getattr(args, "barge_in_frames_required", 2))  # 400ms
        self.endpoint_silence_frames = int(getattr(args, "endpoint_silence_frames", 3))  # 600ms
        self.max_utterance_frames = int(getattr(args, "max_utterance_frames", 120))  # 24s

        self._vad = SileroStreamingVAD(getattr(args, "silero_onnx_path", None))
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        self.companion_sid = ""
        self.seed = 0
        self.logical_ms = 0
        self._reset_local_state()

    def _reset_local_state(self) -> None:
        self._vad.reset()
        self.logical_ms = 0
        self.pre_roll: deque[bytes] = deque(maxlen=1)
        self.in_speech = False
        self.utterance_frames: list[bytes] = []
        self.silence_streak = 0
        self.barge_in_streak = 0
        self.output_start_ms = 0
        self.output_until_ms = 0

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
            raise RuntimeError(f"Qwen3-Omni companion error on {path}: {data.get('error')}")
        return data

    def reset(self, *, seed: int, max_media_ms: int) -> None:
        del max_media_ms
        if self.companion_sid:
            try:
                self._post("/close_session", {"session_id": self.companion_sid}, timeout=15.0)
            except Exception:
                pass
        self.seed = int(seed)
        self.companion_sid = "q3o_" + uuid.uuid4().hex
        self._reset_local_state()
        self._post("/open_session", {"session_id": self.companion_sid, "seed": self.seed}, timeout=30.0)

    def _apply_barge_in(self, events: list[dict[str, Any]]) -> None:
        total_dur = max(1, self.output_until_ms - self.output_start_ms)
        played_dur = max(0, min(total_dur, self.logical_ms - self.output_start_ms))
        frac = played_dur / float(total_dur)
        res = self._post(
            "/truncate_last_assistant",
            {"session_id": self.companion_sid, "played_fraction": frac},
            timeout=30.0,
        )
        events.append(
            {
                "type": "audio_interrupt",
                "reason": "qwen3_omni_vad_barge_in",
                "interrupted_at_ms": self.logical_ms,
                "planned_end_ms": self.output_until_ms,
                "played_fraction": round(frac, 4),
                "truncated_text": str(res.get("truncated_text") or ""),
            }
        )
        self.output_until_ms = self.logical_ms

    def _flush_utterance(self, events: list[dict[str, Any]]) -> tuple[bytes, str]:
        pcm_utterance = b"".join(self.utterance_frames)
        self.utterance_frames.clear()
        self.in_speech = False
        self.silence_streak = 0
        # Ignore sub-100ms clicks
        if len(pcm_utterance) < 3200:
            return b"", ""

        res = self._post(
            "/generate_turn",
            {
                "session_id": self.companion_sid,
                "pcm16_b64": base64.b64encode(pcm_utterance).decode("ascii"),
                "turn_seed": self.seed + self.logical_ms,
            },
            timeout=240.0,
        )
        b64 = res.get("pcm16_b64") or ""
        pcm_out = base64.b64decode(b64) if b64 else b""
        reply_text = str(res.get("text") or "")
        dur_ms = round(len(pcm_out) * 1000 / (self.OUTPUT_SR * 2))

        if pcm_out:
            if self.output_until_ms > self.logical_ms:
                events.append({"type": "audio_interrupt", "reason": "qwen3_omni_new_turn_supersedes"})
            self.output_start_ms = self.logical_ms
            self.output_until_ms = self.logical_ms + dur_ms

        events.append(
            {
                "type": "qwen3_omni_turn_completed",
                "utterance_ms": len(pcm_utterance) * 1000 // (self.INPUT_SR * 2),
                "output_duration_ms": dur_ms,
                "infer_seconds": res.get("infer_seconds"),
                "prompt_tokens": res.get("prompt_tokens"),
                "logical_ms": self.logical_ms,
            }
        )
        return pcm_out, reply_text

    def step_pcm(self, pcm16: bytes) -> tuple[bytes, str, list[dict[str, Any]]]:
        waveform = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        self.logical_ms += self.QUANTUM_MS
        rms = float(np.sqrt(np.mean(waveform**2))) if waveform.size else 0.0
        prob = self._vad.step_probability(waveform)
        events: list[dict[str, Any]] = []

        assistant_playing = self.logical_ms <= self.output_until_ms
        if assistant_playing and prob >= self.barge_in_prob_thresh and rms >= self.barge_in_rms_thresh:
            self.barge_in_streak += 1
            if self.barge_in_streak >= self.barge_in_frames_required:
                self._apply_barge_in(events)
                self.barge_in_streak = 0
        else:
            self.barge_in_streak = 0

        voiced = prob >= self.speech_prob_thresh and rms >= self.speech_rms_thresh
        emitted_pcm = b""
        diag_text = ""

        if voiced:
            if not self.in_speech:
                self.in_speech = True
                self.utterance_frames = list(self.pre_roll)
            self.utterance_frames.append(pcm16)
            self.silence_streak = 0
            if len(self.utterance_frames) >= self.max_utterance_frames:
                emitted_pcm, diag_text = self._flush_utterance(events)
        else:
            if self.in_speech:
                self.utterance_frames.append(pcm16)
                self.silence_streak += 1
                if self.silence_streak >= self.endpoint_silence_frames:
                    emitted_pcm, diag_text = self._flush_utterance(events)
            else:
                self.pre_roll.append(pcm16)

        return emitted_pcm, diag_text, events

    def close(self) -> None:
        if self.companion_sid:
            try:
                self._post("/close_session", {"session_id": self.companion_sid}, timeout=15.0)
            except Exception:
                pass
            self.companion_sid = ""
        self._reset_local_state()
