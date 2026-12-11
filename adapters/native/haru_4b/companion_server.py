#!/usr/bin/env python3
"""Companion server for `higurashi-ai/Haru-4B` (native full-duplex 400ms = 3x 133.33ms frames)."""
from __future__ import annotations

from importlib import resources
import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native._s3_companion_base import (  # noqa: E402
    BaseCompanionEngine,
    f32_to_pcm16,
    pcm16_to_f32,
    resample_f32,
    serve_companion,
)

DEFAULT_REF_WAV = os.environ.get("MUBENCH_HARU_REF_WAV", "")


class Haru4BEngine(BaseCompanionEngine):
    MODEL_NAME = "haru_4b"
    QUANTUM_MS = 400
    DUPLEX_TF = True
    TOOL_AUGMENTED_SUPPORTED = False

    def __init__(self, *, model_path: str, reference_wav: str, device: str = "cuda:0") -> None:
        super().__init__()
        from haru.audio import load_audio, prepare_reference
        from haru.models import load_model
        from haru.prompt import card_templates, render_card
        from haru.session import DuplexConfig, DuplexSession

        self._DuplexConfig = DuplexConfig
        self._DuplexSession = DuplexSession
        t0 = time.time()
        self.model = load_model(model_path, device=device)
        self.frame_samples = int(self.model.config.frame_samples)  # 3200 @ 24kHz
        ref_path = Path(reference_wav)
        self.reference = prepare_reference(load_audio(ref_path)) if ref_path.is_file() else None

        # Official English card format from haru.prompt.render_card + haru/assets/cards/en.json
        tpl_en = card_templates()["templates"]["en"]
        en_cards_path = resources.files("haru") / "assets" / "cards" / "en.json"
        base_card = dict(json.loads(en_cards_path.read_text(encoding="utf-8"))["chat"])
        base_card["gender"] = "female"
        base_card["backchannel"] = "mid"
        base_card["situation"] = (
            "An English voice call where one or more speakers introduce themselves and then discuss questions or tasks. "
            "Haru listens attentively, responds naturally and helpfully in English whenever addressed, "
            "and answers concisely without repeating the speakers' introductions."
        )
        self.system_card = render_card(base_card, tpl_en)
        self.load_seconds = round(time.time() - t0, 2)

    def default_system_prompt(self) -> str:
        return self.system_card

    def init_duplex_state(self, session_id: str, seed: int) -> dict[str, Any]:
        del session_id
        with self.gpu_lock:
            cfg = self._DuplexConfig(
                guidance_scale=1.5,
                temperature=0.7,
                top_k=25,
                eop_bias=0.0,
                speak_first=False,
                max_frames=27000,
                seed=int(seed),
                codec_backend="torch",
            )
            ds = self._DuplexSession(self.model, self.system_card, self.reference, cfg)
            ds.start()
            # Settle past the reference clip's trailing EOP token with 6 silent frames so Haru starts in listening state
            zero_frame = np.zeros(self.frame_samples, dtype=np.float32)
            for _ in range(6):
                ds.step(zero_frame)
        return {"ds": ds, "steps": 0}

    def step_duplex_state(self, sess: dict[str, Any], pcm16_16k: bytes) -> tuple[bytes, str]:
        st = sess["duplex"]
        ds = st["ds"]
        wav16 = pcm16_to_f32(pcm16_16k)
        wav24 = resample_f32(wav16, 16000, 24000)
        want = 3 * self.frame_samples  # 9600 samples = 400ms @ 24kHz
        if len(wav24) < want:
            wav24 = np.pad(wav24, (0, want - len(wav24)))
        else:
            wav24 = wav24[:want]

        audio_chunks = []
        texts = []
        with self.gpu_lock:
            for i in range(3):
                u_slice = wav24[i * self.frame_samples : (i + 1) * self.frame_samples]
                fr = ds.step(u_slice)
                audio_chunks.append(np.asarray(fr.audio, dtype=np.float32).reshape(-1))
                if getattr(fr, "text", ""):
                    texts.append(str(fr.text))
                st["steps"] += 1
        out_f32 = np.concatenate(audio_chunks)
        return f32_to_pcm16(out_f32), "".join(texts).strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--reference-wav", default=DEFAULT_REF_WAV)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8252)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = Haru4BEngine(model_path=args.model_path, reference_wav=args.reference_wav, device=args.device)
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
