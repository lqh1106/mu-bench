#!/usr/bin/env python3
"""Dedicated SUT TTS HTTP server for the open-weight cascade system (CosyVoice3-0.5B).

Runs in ``env/python/tts/bin/python`` on a separate port (default 22987) from the
simulator's user-voicebank TTS server (22986), using the assistant reference
voice ``env/resources/sage/system_ref_audio.wav`` so assistant speech never
collides with simulated user voices or cache state.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import sys
import threading
import types
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

DEFAULT_REF_TRANSCRIPT = (
    "You are a helpful assistant.<|endofprompt|>"
    "For a while, we built a Hyperloop test track adjacent to SpaceX, just for a "
    "student competition, to encourage innovative ideas in transport. It actually "
    "ends up being the biggest vacuum chamber in the world after the Large Hadron Collider."
)

_SHORT_PADS: dict[str, str] = {
    "ok": "Okay, sure.",
    "okay": "Okay, sure.",
    "yes": "Yes, okay.",
    "no": "No, okay.",
    "sure": "Sure, got it.",
    "done": "Done, all set.",
    "thanks": "Thanks, got it.",
    "hello": "Hello there.",
    "hi": "Hi there.",
}


def _install_offline_wetext_shim() -> None:
    class _PassthroughNormalizer:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def normalize(self, text: str, *args: Any, **kwargs: Any) -> str:
            del args, kwargs
            return text

    mod = types.ModuleType("wetext")
    mod.Normalizer = _PassthroughNormalizer  # type: ignore[attr-defined]
    sys.modules["wetext"] = mod


def _prepare_synth_text(raw: str) -> str:
    cleaned = " ".join((raw or "").strip().split())
    if not cleaned:
        return ""
    low = cleaned.lower().rstrip(".!,?;:")
    if low in _SHORT_PADS:
        return _SHORT_PADS[low]
    if len(cleaned) < 8 and len(cleaned.split()) <= 1:
        return f"{cleaned.rstrip('.!')}, okay."
    return cleaned


def _trim_edge_silence(pcm: bytes, sample_rate: int) -> bytes:
    frame_bytes = sample_rate * 2 // 50  # 20ms frames
    frames = [pcm[i : i + frame_bytes] for i in range(0, len(pcm), frame_bytes)]
    voiced = [
        i
        for i, frame in enumerate(frames)
        if len(frame) == frame_bytes and np.max(np.abs(np.frombuffer(frame, dtype="<i2"))) >= 120
    ]
    if not voiced:
        return pcm
    first = max(0, voiced[0] - 4)
    last = min(len(frames), voiced[-1] + 5)
    return b"".join(frames[first:last])


def _waveform_to_pcm16_24k(waveform: Any, source_rate: int, target_rate: int = 24000) -> bytes:
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().float().cpu().numpy()
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    if float(np.max(np.abs(arr))) <= 1.5:
        arr = arr * 32767.0
    if source_rate != target_rate:
        target_len = max(1, round(arr.size * target_rate / source_rate))
        arr = np.interp(
            np.linspace(0.0, 1.0, target_len, endpoint=False),
            np.linspace(0.0, 1.0, arr.size, endpoint=False),
            arr,
        ).astype(np.float32)
    pcm = np.clip(arr, -32768, 32767).astype("<i2").tobytes()
    return _trim_edge_silence(pcm, target_rate)


class AssistantCosyVoiceEngine:
    sample_rate = 24000
    spk_id = "cascade_assistant_v1"

    def __init__(self, *, model_dir: Path, ref_audio: Path, prompt_text: str = DEFAULT_REF_TRANSCRIPT):
        self.model_dir = model_dir.resolve()
        self.ref_audio = ref_audio.resolve()
        self.prompt_text = prompt_text
        self._lock = threading.Lock()
        _install_offline_wetext_shim()
        from cosyvoice.cli.cosyvoice import AutoModel
        from cosyvoice.utils.file_utils import load_wav

        def load_wav_compat(path: str, target_rate: int) -> Any:
            try:
                return load_wav(path, target_rate)
            except ImportError as exc:
                if "torchcodec" not in str(exc).lower():
                    raise
                import soundfile as sf
                import torch
                import torchaudio

                samples, sr = sf.read(path, dtype="float32", always_2d=True)
                speech = torch.from_numpy(samples.mean(axis=1)).unsqueeze(0)
                if sr != target_rate:
                    speech = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_rate)(speech)
                return speech

        try:
            import cosyvoice.cli.frontend as cosyvoice_frontend

            cosyvoice_frontend.load_wav = load_wav_compat
        except ImportError:
            pass

        self._load_wav = load_wav_compat
        try:
            self.model = AutoModel(model_dir=str(self.model_dir), load_trt=False, load_vllm=False, fp16=True)
        except TypeError:
            self.model = AutoModel(model_dir=str(self.model_dir))
        if hasattr(self.model, "add_zero_shot_spk"):
            self.model.add_zero_shot_spk(self.prompt_text, str(self.ref_audio), self.spk_id)

    def synthesize(self, text: str, seed: int = 0) -> bytes:
        synth_text = _prepare_synth_text(text)
        if not synth_text:
            return b""
        det_seed = int.from_bytes(hashlib.sha256(f"{seed}:{synth_text}".encode()).digest()[:4], "big")
        import torch

        with self._lock, torch.inference_mode():
            random.seed(det_seed)
            np.random.seed(det_seed)
            torch.manual_seed(det_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(det_seed)
            chunks: list[bytes] = []
            src_sr = int(getattr(self.model, "sample_rate", 24000))
            try:
                gen = self.model.inference_zero_shot(
                    synth_text,
                    self.prompt_text,
                    str(self.ref_audio),
                    zero_shot_spk_id=self.spk_id,
                    stream=False,
                )
            except TypeError:
                prompt_speech = self._load_wav(str(self.ref_audio), self.sample_rate)
                gen = self.model.inference_zero_shot(synth_text, self.prompt_text, prompt_speech)
            for item in gen:
                if "tts_speech" in item:
                    chunks.append(_waveform_to_pcm16_24k(item["tts_speech"], src_sr, self.sample_rate))
            return b"".join(chunks)


def build_server(engine: AssistantCosyVoiceEngine, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._json(200, {"ok": True, "sample_rate": engine.sample_rate, "model": "Fun-CosyVoice3-0.5B-2512"})
            else:
                self._json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/synthesize":
                self._json(404, {"ok": False, "error": "not_found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n))
                text = str(body.get("text", ""))
                seed = int(body.get("seed", 0))
                pcm = engine.synthesize(text, seed=seed)
                self._json(
                    200,
                    {
                        "ok": True,
                        "sample_rate": engine.sample_rate,
                        "pcm16_b64": base64.b64encode(pcm).decode("ascii"),
                        "samples": len(pcm) // 2,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                self._json(500, {"ok": False, "error_type": type(exc).__name__, "error": str(exc)})

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--cosyvoice-repo", type=Path, required=True)
    p.add_argument("--ref-audio", type=Path, default=ROOT / "env/resources/sage/system_ref_audio.wav")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=22987)
    args = p.parse_args()

    repo = args.cosyvoice_repo.resolve()
    for sp in (repo / "third_party/Matcha-TTS", repo):
        s = str(sp)
        if s not in sys.path:
            sys.path.insert(0, s)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    engine = AssistantCosyVoiceEngine(model_dir=args.model_dir, ref_audio=args.ref_audio)
    srv = build_server(engine, args.host, args.port)
    print(json.dumps({"event": "cascade_tts_ready", "port": args.port, "sample_rate": engine.sample_rate}), flush=True)
    srv.serve_forever(poll_interval=0.25)


if __name__ == "__main__":
    main()
