#!/usr/bin/env python3
"""Companion server for `naklecha/caramel-1` (native full-duplex 80ms Mimi 12.5Hz)."""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native._s3_companion_base import (  # noqa: E402
    BaseCompanionEngine,
    f32_to_pcm16,
    pcm16_to_f32,
    resample_f32,
    seed_all,
    serve_companion,
)

CARAMEL_REPO = Path(os.environ.get("MUBENCH_CARAMEL_REPO", ""))
DEFAULT_MIMI = os.environ.get("MUBENCH_MIMI_CODEC_PATH", "")


class Caramel1Engine(BaseCompanionEngine):
    MODEL_NAME = "caramel_1"
    QUANTUM_MS = 80
    DUPLEX_TF = True
    TOOL_AUGMENTED_SUPPORTED = False
    FRAME_SAMPLES_24K = 1920  # 80ms @ 24kHz
    MIMI_RING_FRAMES = 6

    def __init__(self, *, model_path: str, mimi_path: str, repo_path: str, device: str = "cuda:0") -> None:
        super().__init__()
        import importlib.util
        from transformers import MimiModel

        saved_kernels = sys.modules.get("kernels")
        try:
            kspec = importlib.util.spec_from_file_location("kernels", str(Path(repo_path) / "kernels.py"))
            kmod = importlib.util.module_from_spec(kspec)
            sys.modules["kernels"] = kmod
            kspec.loader.exec_module(kmod)

            mspec = importlib.util.spec_from_file_location("caramel_upstream_model", str(Path(repo_path) / "model.py"))
            mmod = importlib.util.module_from_spec(mspec)
            sys.modules["caramel_upstream_model"] = mmod
            mspec.loader.exec_module(mmod)
            caramel_load = mmod.load
        finally:
            if saved_kernels is not None:
                sys.modules["kernels"] = saved_kernels
            else:
                sys.modules.pop("kernels", None)

        self.device = torch.device(device)
        t0 = time.time()
        self.model = caramel_load(model_path, device=str(self.device))
        self.mimi = MimiModel.from_pretrained(mimi_path, local_files_only=True).to(self.device).eval()
        self.load_seconds = round(time.time() - t0, 2)

    def init_duplex_state(self, session_id: str, seed: int) -> dict[str, Any]:
        del session_id
        c = self.model.cfg
        with self.gpu_lock:
            seed_all(seed)
            st = self.model.init_state(1, Tmax=c.context)
            start = torch.full((8,), c.card, dtype=torch.long, device=self.device)
            forced = torch.full((1, c.dep_q), -2, dtype=torch.long, device=self.device)
        return {
            "st": st,
            "prev_model_delayed": start.clone(),
            "prev_user_delayed": start.clone(),
            "prev_user_raw": None,
            "forced": forced,
            "user_wav_ring": deque(maxlen=self.MIMI_RING_FRAMES),
            "model_code_ring": deque(maxlen=self.MIMI_RING_FRAMES),
            "step_idx": 0,
        }

    def _shift_kv_if_needed(self, st: dict[str, Any]) -> None:
        c = self.model.cfg
        pos = int(st["pos"].item())
        if pos < c.context - 4:
            return
        keep = c.context // 2
        for i in range(len(self.model.layers)):
            st["kc"][i][:, :, :keep, :] = st["kc"][i][:, :, pos - keep : pos, :].clone()
            st["kc"][i][:, :, keep:, :].zero_()
            st["vc"][i][:, :, :keep, :] = st["vc"][i][:, :, pos - keep : pos, :].clone()
            st["vc"][i][:, :, keep:, :].zero_()
        st["pos"].fill_(keep)

    def step_duplex_state(self, sess: dict[str, Any], pcm16_16k: bytes) -> tuple[bytes, str]:
        d = sess["duplex"]
        c = self.model.cfg
        wav16 = pcm16_to_f32(pcm16_16k)
        wav24 = resample_f32(wav16, 16000, 24000)
        if len(wav24) < self.FRAME_SAMPLES_24K:
            wav24 = np.pad(wav24, (0, self.FRAME_SAMPLES_24K - len(wav24)))
        else:
            wav24 = wav24[: self.FRAME_SAMPLES_24K]
        d["user_wav_ring"].append(wav24)

        with self.gpu_lock, torch.no_grad():
            self._shift_kv_if_needed(d["st"])
            ring_wav = np.concatenate(list(d["user_wav_ring"]))
            x_in = torch.from_numpy(ring_wav)[None, None, :].to(self.device)
            u_codes = self.mimi.encode(x_in, num_quantizers=8).audio_codes[0, :, -1]  # [8]

            # Official Caramel delay: [0, 1, 1, 1, 1, 1, 1, 1]
            u_delayed = torch.empty_like(u_codes)
            u_delayed[0] = u_codes[0]
            if d["prev_user_raw"] is None:
                u_delayed[1:] = c.card
            else:
                u_delayed[1:] = d["prev_user_raw"][1:]
            d["prev_user_raw"] = u_codes

            inp = torch.cat([d["prev_model_delayed"], d["prev_user_delayed"]])[None, :]
            out_delayed = self.model.step(d["st"], inp, d["forced"], temp=1.1, top_k=50)[0]  # [8]

            if d["step_idx"] == 0:
                out_pcm = b"\x00" * (self.FRAME_SAMPLES_24K * 2)
            else:
                ready_codes = torch.cat([d["prev_model_delayed"][:1], out_delayed[1:]]).clamp(0, c.card - 1)
                d["model_code_ring"].append(ready_codes)
                code_seq = torch.stack(list(d["model_code_ring"]), dim=1)[None, :, :]  # [1, 8, T]
                dec_wav = self.mimi.decode(code_seq).audio_values[0, 0, -self.FRAME_SAMPLES_24K :]
                out_pcm = f32_to_pcm16(dec_wav.float().cpu().numpy())

            d["prev_model_delayed"] = out_delayed
            d["prev_user_delayed"] = u_delayed
            d["step_idx"] += 1

        return out_pcm, ""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--mimi-path", default=DEFAULT_MIMI)
    p.add_argument("--repo-path", default=str(CARAMEL_REPO))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8253)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = Caramel1Engine(
        model_path=args.model_path,
        mimi_path=args.mimi_path,
        repo_path=args.repo_path,
        device=args.device,
    )
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
