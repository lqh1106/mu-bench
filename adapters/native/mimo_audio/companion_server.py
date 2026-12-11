#!/usr/bin/env python3
"""Companion server for `XiaomiMiMo/MiMo-Audio-7B-Instruct` + `XiaomiMiMo/MiMo-Audio-Tokenizer`."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native._s3_companion_base import (  # noqa: E402
    BaseCompanionEngine,
    pcm16_to_wav_bytes,
    seed_all,
    serve_companion,
    wav_bytes_to_pcm16_24k,
)

MIMO_REPO = Path(os.environ.get("MUBENCH_MIMO_AUDIO_REPO", ""))


class MiMoAudioEngine(BaseCompanionEngine):
    MODEL_NAME = "mimo_audio"
    QUANTUM_MS = 200
    DUPLEX_TF = False
    TOOL_AUGMENTED_SUPPORTED = False

    def __init__(self, *, model_path: str, tokenizer_path: str, repo_path: str, device: str = "cuda:0") -> None:
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        from src.mimo_audio.mimo_audio import MimoAudio

        repo = Path(repo_path)
        en_w = repo / "examples/prompt_speech_en_w.wav"
        zh_m = repo / "examples/prompt_speech_zh_m.wav"
        self.prompt_speech = str(en_w if en_w.is_file() else (zh_m if zh_m.is_file() else "")) or None

        t0 = time.time()
        self.model = MimoAudio(model_path, tokenizer_path, device=device)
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
            "assistant_text": None,
        }
        sess["turns"].append(entry)

        selected = sess["turns"][-8:]
        message_list: list[dict[str, Any]] = []
        for i, t in enumerate(selected):
            message_list.append({"role": "user", "content": t["user_wav"]})
            if i < len(selected) - 1 and t.get("assistant_text") is not None and Path(t["asst_wav"]).is_file():
                message_list.append(
                    {"role": "assistant", "content": {"text": str(t["assistant_text"]), "audio": t["asst_wav"]}}
                )

        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            raw_txt = self.model.spoken_dialogue_sft_multiturn(
                message_list,
                output_audio_path=str(a_wav),
                system_prompt=None,
                prompt_speech=self.prompt_speech,
            )
            reply_text = str(raw_txt or "").split("<|eot|>")[0].replace(".....", "").strip()
            out_pcm = wav_bytes_to_pcm16_24k(a_wav.read_bytes()) if a_wav.is_file() else b""

        entry["assistant_text"] = reply_text
        return out_pcm, reply_text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--repo-path", default=str(MIMO_REPO))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8260)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = MiMoAudioEngine(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        repo_path=args.repo_path,
        device=args.device,
    )
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
