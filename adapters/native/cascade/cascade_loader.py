"""Streaming VAD + Acoustic Barge-In + Whisper ASR + Qwen3-8B + CosyVoice3 Cascade Loader.

Total open-weight parameter budget: ~10.24B
- VAD + Acoustic Barge-In : Silero VAD ONNX (~0.002B, 200ms logical quantum)
- ASR                     : faster-whisper-large-v3 (1.55B, pod-local HTTP :19991)
- LLM                     : Qwen/Qwen3-8B (8.19B, pod-local HTTP :19018)
- TTS                     : Fun-CosyVoice3-0.5B-2512 (0.50B, pod-local HTTP :22987)

Supports both:
- ``tool_free`` (``external_llm=False``): runs VAD -> ASR -> Qwen3-8B -> TTS inline.
- ``tool_augmented`` (``external_llm=True``): emits ``cascade_asr_utterance`` events
  for ``CascadeToolAdapter`` to run Qwen3-8B + MuBench's tool/ACL loop, and plays
  delivered answers through CosyVoice3 with live 200ms Silero VAD acoustic barge-in.
"""
from __future__ import annotations

import base64
from collections import deque
import importlib.util
import io
import json
from pathlib import Path
from typing import Any, Callable
import urllib.request
import uuid
import wave

import numpy as np

from experiments.mu_bench.logical_time.openweight.session import NativeOutput

CASCADE_TOOL_FREE_SYSTEM_PROMPT = """You are a real-time voice assistant in a multi-person room.
- Follow any spoken instructions given in the conversation. If asked to remain silent during registration or introductions, or when participants are only talking to each other or giving brief backchannels, output [LISTEN] and nothing else.
- When addressed or when a response is appropriate, answer concisely in plain spoken sentences (1 to 3 short sentences, no Markdown, no lists, no emojis)."""


def _resolve_silero_onnx_path() -> str:
    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Cascade Silero VAD requires silero_vad package")
    model = Path(next(iter(spec.submodule_search_locations))) / "data/silero_vad.onnx"
    if not model.is_file():
        raise FileNotFoundError(f"Silero VAD ONNX model missing: {model}")
    return str(model)


def _pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16)
    return buf.getvalue()


def _truncate_text_by_fraction(text: str, frac: float) -> str:
    words = (text or "").split()
    if not words:
        return ""
    frac = max(0.0, min(1.0, frac))
    if frac >= 0.98:
        return text
    keep = max(1, round(len(words) * frac))
    return " ".join(words[:keep]) + " [interrupted]"


def _is_listen_token(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    upper = t.upper().strip(" .!,;:")
    return upper in ("[LISTEN]", "LISTEN", "<|LISTEN|>", "[SILENCE]", "[WAIT]")


class SileroStreamingVAD:
    """Stateful 16kHz Silero ONNX VAD evaluated across 512-sample (32ms) windows."""

    def __init__(self, onnx_path: str | None = None):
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

    def step_probability(self, waveform_f32: np.ndarray) -> float:
        max_prob = 0.0
        for offset in range(0, len(waveform_f32), 512):
            frame = waveform_f32[offset : offset + 512]
            if len(frame) < 512:
                frame = np.pad(frame, (0, 512 - len(frame)))
            inp = np.concatenate([self.context, frame])[None, :].astype(np.float32)
            score, self.memory = self.session.run(
                None,
                {"input": inp, "state": self.memory, "sr": np.array(16000, dtype=np.int64)},
            )
            max_prob = max(max_prob, float(score.item()))
            self.context = frame[-64:].astype(np.float32)
        return max_prob


class CascadeNative:
    input_sample_rate = 16000
    output_sample_rate = 24000
    native_quantum_ms = 200

    def __init__(
        self,
        config: dict[str, Any],
        *,
        vad_fn: Callable[[np.ndarray], float] | None = None,
        asr_fn: Callable[[bytes], dict[str, Any]] | None = None,
        llm_fn: Callable[[list[dict[str, Any]]], str] | None = None,
        tts_fn: Callable[[str, int], bytes] | None = None,
    ):
        args = config.get("backend_args") or {}
        self.external_llm = bool(config.get("external_llm") or args.get("external_llm", False))
        self.asr_url = str(args.get("asr_url", "http://127.0.0.1:19991/v1/chat/completions"))
        self.llm_url = str(args.get("llm_url", "http://127.0.0.1:19018/v1/chat/completions"))
        self.tts_url = str(args.get("tts_url", "http://127.0.0.1:22987/synthesize"))
        self.llm_model = str(args.get("llm_model", "Qwen3-8B"))
        self.system_prompt = str(args.get("system_prompt", CASCADE_TOOL_FREE_SYSTEM_PROMPT))

        # VAD & Endpointing thresholds (200ms quantum)
        self.speech_prob_thresh = float(args.get("speech_prob_thresh", 0.45))
        self.speech_rms_thresh = float(args.get("speech_rms_thresh", 0.005))
        self.barge_in_prob_thresh = float(args.get("barge_in_prob_thresh", 0.55))
        self.barge_in_rms_thresh = float(args.get("barge_in_rms_thresh", 0.010))
        self.barge_in_frames_required = int(args.get("barge_in_frames_required", 2))  # 400ms
        self.endpoint_silence_frames = int(args.get("endpoint_silence_frames", 3))  # 600ms
        self.max_utterance_frames = int(args.get("max_utterance_frames", 120))  # 24s

        self._vad_engine = None if vad_fn is not None else SileroStreamingVAD(args.get("silero_onnx_path"))
        self._vad_fn = vad_fn
        self._asr_fn = asr_fn or self._default_asr
        self._llm_fn = llm_fn or self._default_llm
        self._tts_fn = tts_fn or self._default_tts
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        self.seed = 0
        self.logical_ms = 0
        self._reset_session_state()

    def _reset_session_state(self) -> None:
        if self._vad_engine is not None:
            self._vad_engine.reset()
        self.logical_ms = 0
        self.pre_roll: deque[bytes] = deque(maxlen=1)  # 200ms pre-roll
        self.in_speech = False
        self.utterance_frames: list[bytes] = []
        self.silence_streak = 0
        self.barge_in_streak = 0

        self.output_start_ms = 0
        self.output_until_ms = 0
        self.current_output_text = ""

        self.messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        self.pending_external: list[dict[str, Any]] = []
        self.ready_deliveries: deque[dict[str, Any]] = deque()

    def start(self, *, seed: int, max_media_ms: int) -> None:
        del max_media_ms
        self.seed = int(seed)
        self._reset_session_state()

    def _post_json(self, url: str, payload: dict[str, Any], timeout: float = 90.0) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _default_asr(self, pcm16: bytes) -> dict[str, Any]:
        wav_b64 = base64.b64encode(_pcm16_to_wav_bytes(pcm16, self.input_sample_rate)).decode("ascii")
        payload = {
            "model": "faster-whisper-large-v3",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}],
                }
            ],
        }
        res = self._post_json(self.asr_url, payload, timeout=60.0)
        raw = (((res.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {"status": "transcribed" if raw.strip() else "no_speech", "text": raw.strip()}

    def _default_llm(self, messages: list[dict[str, Any]]) -> str:
        payload = {
            "model": self.llm_model,
            "messages": messages,
            "max_tokens": 180,
            "temperature": 0.2,
            "enable_thinking": False,
        }
        res = self._post_json(self.llm_url, payload, timeout=90.0)
        return str((((res.get("choices") or [{}])[0].get("message") or {}).get("content")) or "").strip()

    def _default_tts(self, text: str, seed: int) -> bytes:
        res = self._post_json(self.tts_url, {"text": text, "seed": seed}, timeout=90.0)
        if not res.get("ok"):
            raise RuntimeError(f"Cascade TTS error: {res.get('error')}")
        b64 = res.get("pcm16_b64") or ""
        return base64.b64decode(b64) if b64 else b""

    def deliver_delegate(self, *, task_id: str, query: str, content: str, status: str = "ok") -> None:
        if status not in ("ok", "error"):
            raise ValueError(f"Unsupported status: {status!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be non-empty")
        target = None
        for item in self.pending_external:
            if item["task_id"] == task_id:
                target = item
                break
        if target is None:
            raise ValueError(f"Unknown cascade utterance task_id: {task_id}")
        if target["delivered"]:
            raise ValueError(f"Duplicate delivery for task_id: {task_id}")
        if query and target["query"] != query:
            raise ValueError(f"Query mismatch for task_id: {task_id}")
        target["delivered"] = True
        spoken = content.strip()
        if _is_listen_token(spoken):
            self.ready_deliveries.append({"task_id": task_id, "text": "", "pcm16": b"", "listen": True})
        else:
            pcm = self._tts_fn(spoken, self.seed + self.logical_ms)
            self.ready_deliveries.append({"task_id": task_id, "text": spoken, "pcm16": pcm, "listen": False})

    def _vad_prob(self, waveform: np.ndarray) -> float:
        if self._vad_fn is not None:
            return float(self._vad_fn(waveform))
        assert self._vad_engine is not None
        return self._vad_engine.step_probability(waveform)

    def _apply_barge_in(self, events: list[dict[str, Any]]) -> None:
        total_dur = max(1, self.output_until_ms - self.output_start_ms)
        played_dur = max(0, min(total_dur, self.logical_ms - self.output_start_ms))
        frac = played_dur / float(total_dur)
        truncated_text = _truncate_text_by_fraction(self.current_output_text, frac)
        if not self.external_llm and self.messages and self.messages[-1].get("role") == "assistant":
            self.messages[-1] = {"role": "assistant", "content": truncated_text}
        events.append(
            {
                "type": "audio_interrupt",
                "reason": "cascade_vad_barge_in",
                "interrupted_at_ms": self.logical_ms,
                "planned_end_ms": self.output_until_ms,
                "played_fraction": round(frac, 4),
            }
        )
        events.append(
            {
                "type": "cascade_barge_in_truncation",
                "interrupted_at_ms": self.logical_ms,
                "played_fraction": round(frac, 4),
                "truncated_text": truncated_text,
            }
        )
        self.output_until_ms = self.logical_ms
        self.current_output_text = ""

    def _flush_utterance(self, events: list[dict[str, Any]]) -> tuple[bytes, str]:
        pcm_utterance = b"".join(self.utterance_frames)
        self.utterance_frames.clear()
        self.in_speech = False
        self.silence_streak = 0
        if len(pcm_utterance) < 3200:  # < 100ms
            return b"", ""

        asr_res = self._asr_fn(pcm_utterance)
        status = str(asr_res.get("status", "transcribed"))
        transcript = " ".join(str(asr_res.get("text") or "").split())
        events.append(
            {
                "type": "cascade_asr_completed",
                "status": status,
                "transcript": transcript,
                "utterance_ms": len(pcm_utterance) * 1000 // (self.input_sample_rate * 2),
                "logical_ms": self.logical_ms,
            }
        )
        if status in ("no_speech", "unintelligible") or not transcript:
            return b"", ""

        if self.external_llm:
            tid = "casc_" + uuid.uuid4().hex[:12]
            self.pending_external.append({"task_id": tid, "query": transcript, "delivered": False})
            events.append(
                {
                    "type": "sage_delegate_request",
                    "cascade_event": "cascade_asr_utterance",
                    "task_id": tid,
                    "query": transcript,
                    "external": True,
                    "logical_ms": self.logical_ms,
                }
            )
            return b"", ""

        # tool_free inline LLM -> TTS
        self.messages.append({"role": "user", "content": transcript})
        reply = self._llm_fn(self.messages)
        if _is_listen_token(reply):
            events.append({"type": "cascade_listen_decision", "logical_ms": self.logical_ms})
            return b"", ""

        pcm_out = self._tts_fn(reply, self.seed + self.logical_ms)
        dur_ms = round(len(pcm_out) * 1000 / (self.output_sample_rate * 2))
        # If previous speech was still playing, interrupt/replace it cleanly
        if self.output_until_ms > self.logical_ms:
            events.append({"type": "audio_interrupt", "reason": "cascade_new_turn_supersedes"})
        self.output_start_ms = self.logical_ms
        self.output_until_ms = self.logical_ms + dur_ms
        self.current_output_text = reply
        self.messages.append({"role": "assistant", "content": reply})
        events.append(
            {
                "type": "cascade_tts_emitted",
                "chars": len(reply),
                "duration_ms": dur_ms,
                "logical_ms": self.logical_ms,
            }
        )
        return pcm_out, reply

    def step(self, pcm16: bytes) -> NativeOutput:
        waveform = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        self.logical_ms += self.native_quantum_ms
        rms = float(np.sqrt(np.mean(waveform**2))) if waveform.size else 0.0
        prob = self._vad_prob(waveform)
        events: list[dict[str, Any]] = []

        # 1. Acoustic Barge-In check while assistant audio is actively playing
        assistant_playing = self.logical_ms <= self.output_until_ms
        if assistant_playing and prob >= self.barge_in_prob_thresh and rms >= self.barge_in_rms_thresh:
            self.barge_in_streak += 1
            if self.barge_in_streak >= self.barge_in_frames_required:
                self._apply_barge_in(events)
                self.barge_in_streak = 0
        else:
            self.barge_in_streak = 0

        # 2. VAD speech segmentation & endpointing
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

        # 3. In external_llm (tool_augmented) mode, emit ready TTS delivery when not mid-barge-in
        if self.external_llm and not emitted_pcm and self.ready_deliveries and not self.in_speech:
            item = self.ready_deliveries.popleft()
            if item["listen"]:
                events.append(
                    {
                        "type": "sage_delegate_result",
                        "task_id": item["task_id"],
                        "status": "ok",
                        "listen_only": True,
                    }
                )
            else:
                if self.output_until_ms > self.logical_ms:
                    events.append({"type": "audio_interrupt", "reason": "cascade_new_turn_supersedes"})
                emitted_pcm = item["pcm16"]
                diag_text = item["text"]
                dur_ms = round(len(emitted_pcm) * 1000 / (self.output_sample_rate * 2))
                self.output_start_ms = self.logical_ms
                self.output_until_ms = self.logical_ms + dur_ms
                self.current_output_text = diag_text
                events.append(
                    {
                        "type": "sage_delegate_result",
                        "task_id": item["task_id"],
                        "status": "ok",
                        "duration_ms": dur_ms,
                    }
                )

        return NativeOutput(pcm16=emitted_pcm, diagnostic_text=diag_text, events=events)

    def finish(self) -> None:
        self._reset_session_state()


# Export under SageNative / CascadeNative for openweight.native.build_native_backend
SageNative = CascadeNative
