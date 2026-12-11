#!/usr/bin/env python3
"""Persistent GPU companion worker for BayLing-Duplex (BayLing-Models/BayLing-Duplex).

Conforms strictly to:
1. Official BayLingDuplex implementation (bayling_duplex/duplex.py):
   - create_stream_state(), tokenize_audio(), stream_audio_tokens(), stream_tokens_to_audio()
2. Official default configuration:
   - interleave_ratio = "10:5:10" (800ms native block quantum @ 12.5 Hz)
   - temperature = 0.8, top_p = 0.8, silence_penalty = 0.0 (official stream_audio_tokens defaults)
   - system_prompt = None (no system prompt, no external VAD)
3. MuBench Tool-Free Fairness Charter:
   - Fresh causal state per session (/reset), strictly revealed PCM up to current logical horizon
     (<=29.6s block-aligned causal WhisperVQEncoder window, zero future lookahead),
     continuous multi-turn dialogue lifecycle (max_epad_count unbounded so Turn 2+ remain active).
"""
from __future__ import annotations

import argparse
import base64
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
import traceback
from typing import Any
import uuid

import numpy as np
from scipy.signal import resample_poly
import torch

OFFICIAL_DEFAULT_PROMPT_SOURCES = {
    "bayling-duplex": "BayLing-Models/BayLing-Duplex official duplex.py default (no system prompt)",
}


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pcm16_to_f32(pcm16: bytes) -> np.ndarray:
    return np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0


def _f32_to_pcm16(waveform: np.ndarray) -> bytes:
    return (np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _gpu_stats() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    dev = torch.cuda.current_device()
    return {
        "cuda_available": True,
        "cuda_device": int(dev),
        "gpu_memory_allocated_bytes": int(torch.cuda.memory_allocated(dev)),
        "gpu_memory_reserved_bytes": int(torch.cuda.memory_reserved(dev)),
    }


class BayLingCompanionEngine:
    INPUT_SR = 16000
    MODEL_OUT_SR = 22050
    OUTPUT_SR = 24000
    QUANTUM_MS = 800
    BLOCK_SAMPLES_16K = 12800  # 800ms @ 16kHz
    # 37 * 0.8s = 29.6s <= 30.0s WhisperVQEncoder max_source_positions=1500, exact block-multiple
    MAX_CAUSAL_WINDOW_BLOCKS = 37
    MAX_KV_TOKENS = 32700  # ChatGLMConfig.seq_length = 32768

    def __init__(
        self,
        *,
        repo_path: str,
        model_path: str,
        speech_tokenizer_path: str,
        decoder_path: str,
        interleave_ratio: str = "10:5:10",
        temperature: float = 0.8,
        top_p: float = 0.8,
        silence_penalty: float = 0.0,
        device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
    ) -> None:
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        from bayling_duplex import BayLingDuplex

        if interleave_ratio != "10:5:10":
            raise ValueError(f"Expected official default interleave_ratio 10:5:10, got {interleave_ratio}")
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.silence_penalty = float(silence_penalty)
        self.lock = threading.Lock()

        t0 = time.time()
        self.model = BayLingDuplex(
            model_path=model_path,
            speech_tokenizer_path=speech_tokenizer_path,
            decoder_path=decoder_path,
            interleave_ratio=interleave_ratio,
            device=device,
            torch_dtype=torch_dtype,
        )
        self.load_seconds = round(time.time() - t0, 2)

        self.state = None
        self.causal_audio_buf = np.zeros(0, dtype=np.float32)
        self.in_assistant_turn = False
        self.turn_audio_tokens: list[int] = []
        self.stream_id: str | None = None
        self.session_active = False

    def _cleanup_decoder_stream(self) -> None:
        if self.stream_id is not None and self.model.decoder is not None:
            self.model.decoder.hift_cache_dict.pop(self.stream_id, None)
            self.model.decoder.mel_overlap_dict.pop(self.stream_id, None)
        self.stream_id = None
        self.turn_audio_tokens = []
        self.in_assistant_turn = False

    def reset(self, *, seed: int, max_media_ms: int) -> dict[str, Any]:
        del max_media_ms
        with self.lock:
            self._cleanup_decoder_stream()
            self.state = None
            self.causal_audio_buf = np.zeros(0, dtype=np.float32)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _seed_all(int(seed))
            self.state = self.model.create_stream_state()
            self.session_active = True
            return {"ok": True, "interleave_ratio": self.model.interleave_ratio, **_gpu_stats()}

    def close(self) -> dict[str, Any]:
        with self.lock:
            self._cleanup_decoder_stream()
            self.state = None
            self.causal_audio_buf = np.zeros(0, dtype=np.float32)
            self.session_active = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {"ok": True, **_gpu_stats()}

    def step(self, pcm16: bytes) -> dict[str, Any]:
        need_bytes = self.BLOCK_SAMPLES_16K * 2
        if len(pcm16) != need_bytes:
            raise ValueError(f"BayLing-Duplex expects exact {need_bytes} PCM16 bytes (800ms @ 16kHz), got {len(pcm16)}")
        with self.lock:
            if not self.session_active or self.state is None:
                raise RuntimeError("BayLing-Duplex session not initialized; call /reset first")
            if self.state.current_position + self.model.x_ratio + self.model.y_ratio + self.model.z_ratio >= self.MAX_KV_TOKENS:
                raise RuntimeError(f"BayLing-Duplex KV cache reached {self.state.current_position} / {self.MAX_KV_TOKENS}")

            frame_f32 = _pcm16_to_f32(pcm16)
            max_samples = self.MAX_CAUSAL_WINDOW_BLOCKS * self.BLOCK_SAMPLES_16K
            if len(self.causal_audio_buf) >= max_samples:
                keep = (self.MAX_CAUSAL_WINDOW_BLOCKS - 1) * self.BLOCK_SAMPLES_16K
                self.causal_audio_buf = np.concatenate([self.causal_audio_buf[-keep:], frame_f32])
            else:
                self.causal_audio_buf = np.concatenate([self.causal_audio_buf, frame_f32])

            with torch.inference_mode():
                wf_tensor = torch.from_numpy(self.causal_audio_buf).unsqueeze(0)
                all_vq_tokens, _ = self.model.tokenize_audio((wf_tensor, self.INPUT_SR))
                if len(all_vq_tokens) < self.model.x_ratio:
                    raise RuntimeError(f"WhisperVQEncoder returned {len(all_vq_tokens)} tokens < {self.model.x_ratio}")
                block_user_tokens = all_vq_tokens[-self.model.x_ratio :]

                diag_pieces: list[str] = []
                raw_text_tokens: list[str] = []
                block_audio_tokens: list[int] = []
                turn_started = False
                turn_finished = False

                for ev in self.model.stream_audio_tokens(
                    block_user_tokens,
                    state=self.state,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    silence_penalty=self.silence_penalty,
                    max_epad_count=10**9,
                ):
                    if ev.kind == "text":
                        tok_str = self.model.tokenizer.convert_ids_to_tokens(ev.token_id) if ev.token_id is not None else ""
                        raw_text_tokens.append(str(tok_str))
                        if ev.text:
                            diag_pieces.append(ev.text)
                        if ev.assistant_started:
                            if self.in_assistant_turn:
                                self._cleanup_decoder_stream()
                            self.in_assistant_turn = True
                            self.stream_id = str(uuid.uuid4())
                            self.turn_audio_tokens = []
                            turn_started = True
                        if ev.assistant_finished:
                            turn_finished = True
                    elif ev.kind == "audio":
                        block_audio_tokens = list(ev.audio_tokens)

                if self.state.stop_requested:
                    # Keep multi-turn live session open even if <|endoftext|> was sampled
                    self.state.stop_requested = False
                    if self.in_assistant_turn:
                        turn_finished = True

                out_pcm16 = b""
                if self.in_assistant_turn and block_audio_tokens:
                    assert self.stream_id is not None
                    assert self.model.decoder is not None
                    ov = int(self.model.decoder.token_overlap_len)  # 5
                    if len(self.turn_audio_tokens) == 0:
                        in_toks = block_audio_tokens
                    else:
                        in_toks = self.turn_audio_tokens[-ov:] + block_audio_tokens
                    self.turn_audio_tokens.extend(block_audio_tokens)

                    wav22 = self.model.stream_tokens_to_audio(
                        in_toks,
                        stream_id=self.stream_id,
                        finalize=turn_finished,
                    )
                    wav22_np = wav22.squeeze(0).detach().float().cpu().numpy()
                    if wav22_np.size > 0:
                        wav24_np = resample_poly(wav22_np, 160, 147).astype(np.float32, copy=False)
                        out_pcm16 = _f32_to_pcm16(wav24_np)

                if turn_finished:
                    self._cleanup_decoder_stream()

            events = [
                {
                    "type": "native_state",
                    "block_index": int(self.state.completed_blocks),
                    "kv_position": int(self.state.current_position),
                    "in_assistant_turn": bool(self.in_assistant_turn),
                    "assistant_started": turn_started,
                    "assistant_finished": turn_finished,
                    "text_channel_tokens": raw_text_tokens,
                }
            ]
            return {
                "ok": True,
                "pcm16_b64": base64.b64encode(out_pcm16).decode("ascii") if out_pcm16 else "",
                "diagnostic_text": "".join(diag_pieces),
                "events": events,
                **_gpu_stats(),
            }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-path", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--speech-tokenizer-path", required=True)
    p.add_argument("--decoder-path", required=True)
    p.add_argument("--interleave-ratio", default="10:5:10")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--silence-penalty", type=float, default=0.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--torch-dtype", default="bfloat16")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    args = p.parse_args()

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = BayLingCompanionEngine(
        repo_path=args.repo_path,
        model_path=args.model_path,
        speech_tokenizer_path=args.speech_tokenizer_path,
        decoder_path=args.decoder_path,
        interleave_ratio=args.interleave_ratio,
        temperature=args.temperature,
        top_p=args.top_p,
        silence_penalty=args.silence_penalty,
        device=args.device,
        torch_dtype=args.torch_dtype,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _reply(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._reply(
                    200,
                    {
                        "ok": True,
                        "model": "bayling_duplex",
                        "interleave_ratio": engine.model.interleave_ratio,
                        "temperature": engine.temperature,
                        "top_p": engine.top_p,
                        "silence_penalty": engine.silence_penalty,
                        "load_seconds": engine.load_seconds,
                        **_gpu_stats(),
                    },
                )
            else:
                self._reply(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n)) if n > 0 else {}
                if self.path == "/reset":
                    res = engine.reset(seed=int(body.get("seed", 0)), max_media_ms=int(body.get("max_media_ms", 1800000)))
                elif self.path == "/step":
                    pcm = base64.b64decode(body["pcm16_b64"])
                    res = engine.step(pcm)
                elif self.path == "/close":
                    res = engine.close()
                else:
                    self._reply(404, {"ok": False, "error": "not_found"})
                    return
                self._reply(200, res)
            except Exception as exc:
                tb = traceback.format_exc().splitlines()[-8:]
                print(json.dumps({"event": "bayling_companion_error", "error": str(exc), "tb": tb}), flush=True)
                self._reply(500, {"ok": False, "error_type": type(exc).__name__, "error": str(exc)})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(
        json.dumps(
            {
                "event": "bayling_companion_ready",
                "port": args.port,
                "load_seconds": engine.load_seconds,
                **_gpu_stats(),
            }
        ),
        flush=True,
    )
    srv.serve_forever(poll_interval=0.25)


if __name__ == "__main__":
    main()
