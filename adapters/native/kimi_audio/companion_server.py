#!/usr/bin/env python3
"""Companion server for `moonshotai/Kimi-Audio-7B-Instruct` (100% offline local GLM4 speech tokenizer)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native._s3_companion_base import (  # noqa: E402
    BaseCompanionEngine,
    f32_to_pcm16,
    pcm16_to_wav_bytes,
    seed_all,
    serve_companion,
)

KIMI_REPO = Path(os.environ.get("MUBENCH_KIMI_AUDIO_REPO", ""))


class KimiAudioEngine(BaseCompanionEngine):
    MODEL_NAME = "kimi_audio"
    QUANTUM_MS = 200
    DUPLEX_TF = False
    TOOL_AUGMENTED_SUPPORTED = False

    def __init__(self, *, model_path: str, glm4_tokenizer_path: str, repo_path: str) -> None:
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        import kimia_infer.models.tokenizer.glm4_tokenizer as g4_mod
        orig_init = g4_mod.Glm4Tokenizer.__init__

        def _offline_glm4_init(self_tok: Any, tokenizer_path: str, *a: Any, **kw: Any) -> None:
            if tokenizer_path == "THUDM/glm-4-voice-tokenizer":
                tokenizer_path = glm4_tokenizer_path
            orig_init(self_tok, tokenizer_path, *a, **kw)

        g4_mod.Glm4Tokenizer.__init__ = _offline_glm4_init

        from kimia_infer.api.kimia import KimiAudio

        t0 = time.time()
        self.model = KimiAudio(model_path=model_path, load_detokenizer=True)
        # Guard upstream detokenize_audio against 0-token outputs (prevents DiT apply_rotary_emb reshape crash)
        _orig_detok = self.model.detokenize_audio

        def _safe_detokenize_audio(audio_tokens: Any) -> torch.Tensor:
            if (
                audio_tokens is None
                or not hasattr(audio_tokens, "numel")
                or audio_tokens.numel() == 0
                or (audio_tokens.dim() >= 2 and audio_tokens.size(1) == 0)
            ):
                return torch.zeros((1, 0), dtype=torch.float32)
            return _orig_detok(audio_tokens)

        self.model.detokenize_audio = _safe_detokenize_audio
        self.sampling_params = {
            "audio_temperature": 0.8,
            "audio_top_k": 10,
            "text_temperature": 0.0,
            "text_top_k": 5,
            "audio_repetition_penalty": 1.0,
            "audio_repetition_window_size": 64,
            "text_repetition_penalty": 1.0,
            "text_repetition_window_size": 16,
        }
        super().__init__()
        self.load_seconds = round(time.time() - t0, 2)

    def infer_tool_free_turn(self, sess: dict[str, Any], user_pcm16_16k: bytes, turn_seed: int) -> tuple[bytes, str]:
        idx = len(sess["turns"])
        u_wav = sess["sess_dir"] / f"tf_user_{idx:04d}.wav"
        a_wav = sess["sess_dir"] / f"tf_asst_{idx:04d}.wav"
        u_wav.write_bytes(pcm16_to_wav_bytes(user_pcm16_16k, 16000))
        entry: dict[str, Any] = {
            "user_wav": str(u_wav),
            "asst_wav": str(a_wav),
            "dur_s": len(user_pcm16_16k) / 32000.0,
            "asst_dur_s": 0.0,
            "assistant_text": None,
        }
        sess["turns"].append(entry)

        # Respect Kimi-Audio's hardcoded 120s (1500-token @ 12.5Hz) audio context cap in output_type="both":
        # keep newest turns up to 8 turns within <= 85s total audio so max_new_tokens always stays positive.
        budget_s = 85.0
        selected_rev: list[dict[str, Any]] = []
        used_s = 0.0
        for t in reversed(sess["turns"][-8:]):
            t_dur = float(t.get("dur_s") or 0.0) + (
                float(t.get("asst_dur_s") or 0.0) if selected_rev else 0.0
            )
            if selected_rev and (used_s + t_dur > budget_s):
                break
            selected_rev.append(t)
            used_s += t_dur
        selected = list(reversed(selected_rev))
        messages: list[dict[str, Any]] = []
        for i, t in enumerate(selected):
            messages.append({"role": "user", "message_type": "audio", "content": t["user_wav"]})
            if i < len(selected) - 1 and t.get("assistant_text") is not None and Path(t["asst_wav"]).is_file():
                messages.append(
                    {
                        "role": "assistant",
                        "message_type": "audio-text",
                        "content": [t["asst_wav"], str(t["assistant_text"])],
                    }
                )

        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            wav, text = self.model.generate(messages, **self.sampling_params, output_type="both")
            reply_text = str(text or "").strip()
            out_pcm = b""
            if wav is not None:
                wav24 = wav.detach().float().cpu().view(-1).numpy()
                if wav24.size > 0:
                    sf.write(str(a_wav), wav24, 24000)
                    out_pcm = f32_to_pcm16(wav24)
                    entry["asst_dur_s"] = round(float(wav24.size) / 24000.0, 3)

        entry["assistant_text"] = reply_text
        return out_pcm, reply_text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--glm4-tokenizer-path", default="/tmp/s3_models/glm4voice_tokenizer")
    p.add_argument("--repo-path", default=str(KIMI_REPO))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8263)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = KimiAudioEngine(
        model_path=args.model_path,
        glm4_tokenizer_path=args.glm4_tokenizer_path,
        repo_path=args.repo_path,
    )
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
