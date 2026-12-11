#!/usr/bin/env python3
"""Companion server for `JSALT2026-Conv-AI-Simulator/f-actor-mimi-fisher-bc-head`
(native full-duplex 80ms Mimi 12.5Hz + embedded CSM depth decoder + Fisher `bc_head`
`BackchannelLogitsProcessor` + official 2-frame `add_audio_delay` on both audio channels).
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import logging
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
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

FACTOR_REPO = Path(os.environ.get("MUBENCH_FACTOR_REPO", ""))
DEFAULT_MIMI = os.environ.get("MUBENCH_MIMI_CODEC_PATH", "")


class FActorEngine(BaseCompanionEngine):
    MODEL_NAME = "f_actor"
    QUANTUM_MS = 80
    DUPLEX_TF = True
    TOOL_AUGMENTED_SUPPORTED = False
    FRAME_SAMPLES_24K = 1920
    MIMI_RING_FRAMES = 6
    AUDIO_DELAY_FRAMES = 2

    def __init__(self, *, model_path: str, mimi_path: str, repo_path: str, device: str = "cuda:0") -> None:
        super().__init__()
        train_dir = str(Path(repo_path) / "training")
        if train_dir not in sys.path:
            sys.path.insert(0, train_dir)

        import transformers
        from transformers.models.csm.configuration_csm import CsmDepthDecoderConfig
        from transformers.models.csm.modeling_csm import CsmDepthDecoderForCausalLM

        def _offline_csm_stub(*_a: Any, **_kw: Any) -> Any:
            dcfg = CsmDepthDecoderConfig(
                vocab_size=2051,
                num_codebooks=32,
                backbone_hidden_size=2048,
                hidden_size=1024,
                intermediate_size=8192,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=128,
            )
            return SimpleNamespace(depth_decoder=CsmDepthDecoderForCausalLM(dcfg))

        transformers.CsmForConditionalGeneration.from_pretrained = staticmethod(_offline_csm_stub)

        from arguments.arguments import ModelArgs
        from backchannel_decoding import BackchannelLogitsProcessor, load_backchannel_phrases
        from inference_example_mimi import remove_special_tokens
        from model import load_model as load_dsu_model
        from special_tokens import BC_TOKEN, EOU, EPAD, INTER_TOKEN, SILENCE_PAD, WORD_PAD
        from transformers import DynamicCache, MimiModel

        self._DynamicCache = DynamicCache
        self._BackchannelLogitsProcessor = BackchannelLogitsProcessor
        self._remove_special_tokens = remove_special_tokens
        self.device = torch.device(device)

        t0 = time.time()
        margs = ModelArgs(
            model_id=model_path,
            num_dsus=8,
            text_stream=True,
            audio_vocab_size=2049,
            use_speaker_embedding=True,
            use_depth_decoder=True,
            depth_decoder_pretrained_path="sesame/csm-1b",
            depth_decoder_use_speaker_embedding=True,
            calc_loss_on_c1_only=True,
            use_bc_head=True,
        )
        self.model, self.tokenizer = load_dsu_model(
            margs, grad_acc_steps=8, logger=logging.getLogger("f_actor"), inference=True
        )
        self.model = self.model.to(self.device, dtype=torch.bfloat16).eval()
        self.mimi = MimiModel.from_pretrained(mimi_path, local_files_only=True).to(self.device).eval()

        bc_yaml = Path(repo_path) / "configs/backchannels.yaml"
        self.bc_phrases = load_backchannel_phrases(str(bc_yaml))
        self.bc_tok_ids = {
            "bc": self.tokenizer.convert_tokens_to_ids(BC_TOKEN),
            "epad": self.tokenizer.convert_tokens_to_ids(EPAD),
            "eou": self.tokenizer.convert_tokens_to_ids(EOU),
            "word_pad": self.tokenizer.convert_tokens_to_ids(WORD_PAD),
            "inter": self.tokenizer.convert_tokens_to_ids(INTER_TOKEN),
            "silence_pad": self.tokenizer.convert_tokens_to_ids(SILENCE_PAD),
        }

        spk_file = Path(repo_path) / "training/example_speakers/speaker_embeddings.json"
        spk_map = json.loads(spk_file.read_text(encoding="utf-8"))
        self.spk_vec = np.asarray(spk_map["rebeka"], dtype=np.float32)

        prompt_str = (
            "Generate a dialogue between you (Rebeka) and another speaker (Gweneth) based on the given narrative. "
            "Follow the specific behavior instructions for you.\n\n"
            "Narrative:\n- Have a natural, helpful spoken conversation and answer the other speaker clearly.\n\n"
            "Your behaviors:\n- backchannels: 2\n- interruptions: 0\n- starts the dialogue: False\n\n"
            "Ensure that the dialogue reflects the behaviours of you.\n<|SOS|>"
        )
        enc = self.tokenizer([prompt_str], return_tensors="pt", max_length=2048, truncation=True)
        self.prompt_ids = enc.input_ids.to(self.device)
        self.load_seconds = round(time.time() - t0, 2)

    def _make_bc_processor(self) -> Any:
        ids = self.bc_tok_ids
        return self._BackchannelLogitsProcessor(
            self.tokenizer,
            self.bc_phrases,
            threshold=0.5,
            cooldown_steps=15,
            bc_token_id=ids["bc"],
            epad_id=ids["epad"],
            eou_id=ids["eou"],
            word_pad_id=ids["word_pad"],
            inter_token_id=ids["inter"],
            silence_pad_id=ids["silence_pad"],
            max_word_pad_frames=6,
            use_eou=False,
            batch_size=1,
        )

    def _build_prefill_embeds(self) -> tuple[torch.Tensor, Any]:
        embed_layer = self.model.get_input_embeddings()
        p_emb = embed_layer(self.prompt_ids)  # [1, Lp, H]
        spk_t = torch.tensor(self.spk_vec, device=self.device, dtype=self.model.dtype).unsqueeze(0)
        proj_spk = self.model.speaker_embed_proj(spk_t).unsqueeze(1)  # [1, 1, H]
        init_embeds = torch.cat([proj_spk, p_emb], dim=1)  # [1, 1 + Lp, H]
        spk_ctx = self.model.depth_decoder_head.compute_speaker_context(spk_t)
        return init_embeds, spk_ctx

    def init_duplex_state(self, session_id: str, seed: int) -> dict[str, Any]:
        del session_id
        with self.gpu_lock, torch.no_grad():
            seed_all(seed)
            pkv = self._DynamicCache()
            init_embeds, spk_ctx = self._build_prefill_embeds()
            attn = torch.ones((1, init_embeds.shape[1]), dtype=torch.long, device=self.device)
            out = self.model.model(
                inputs_embeds=init_embeds,
                attention_mask=attn,
                past_key_values=pkv,
                use_cache=True,
                return_dict=True,
            )
            last_hid = out.last_hidden_state[:, -1:, :]
            last_logits = self.model.lm_head(last_hid)
            delay_vec = torch.full((8,), self.model.audio_delay_id, dtype=torch.long, device=self.device)
        return {
            "pkv": out.past_key_values,
            "seq_len": int(init_embeds.shape[1]),
            "spk_ctx": spk_ctx,
            "last_hid": last_hid,
            "last_logits": last_logits,
            "bc_proc": self._make_bc_processor(),
            "prev_text_tok": None,
            "step_idx": 0,
            "u_delay_q": deque([delay_vec.clone(), delay_vec.clone()], maxlen=self.AUDIO_DELAY_FRAMES),
            "user_wav_ring": deque(maxlen=self.MIMI_RING_FRAMES),
            "model_code_ring": deque(maxlen=self.MIMI_RING_FRAMES),
        }

    def step_duplex_state(self, sess: dict[str, Any], pcm16_16k: bytes) -> tuple[bytes, str]:
        d = sess["duplex"]
        wav16 = pcm16_to_f32(pcm16_16k)
        wav24 = resample_f32(wav16, 16000, 24000)
        if len(wav24) < self.FRAME_SAMPLES_24K:
            wav24 = np.pad(wav24, (0, self.FRAME_SAMPLES_24K - len(wav24)))
        else:
            wav24 = wav24[: self.FRAME_SAMPLES_24K]
        d["user_wav_ring"].append(wav24)

        with self.gpu_lock, torch.no_grad():
            if d["seq_len"] > 15000:
                fresh = self.init_duplex_state("reset", sess["seed"] + d["step_idx"])
                d.update(fresh)

            ring_wav = np.concatenate(list(d["user_wav_ring"]))
            x_in = torch.from_numpy(ring_wav)[None, None, :].to(self.device)
            u_codes_now = self.mimi.encode(x_in, num_quantizers=8).audio_codes[0, :, -1]  # [8]
            # Official add_audio_delay (n_delay_audio_stream=2) delays BOTH speaker streams by 2 frames
            u_codes = d["u_delay_q"].popleft()
            d["u_delay_q"].append(u_codes_now)

            hid_last = d["last_hid"][:, -1, :]
            fake_outputs = {"audio_hidden_last": hid_last}
            if d["step_idx"] < self.AUDIO_DELAY_FRAMES:
                asst_codes = torch.full((8,), self.model.audio_delay_id, dtype=torch.long, device=self.device)
            else:
                sampled = self.model.sample_dsu_tokens(
                    fake_outputs,
                    do_sample=True,
                    temperature=0.8,
                    top_k=40,
                    top_p=1.0,
                    speaker_context=d["spk_ctx"],
                )[0]  # [8]
                asst_codes = torch.where(
                    sampled >= self.model.audio_eos_id,
                    torch.zeros_like(sampled),
                    sampled,
                )

            bc_probs = (
                torch.softmax(self.model.bc_head(hid_last), dim=-1)[:, 1]
                if getattr(self.model, "use_bc_head", False) and self.model.bc_head is not None and d["step_idx"] >= self.AUDIO_DELAY_FRAMES
                else None
            )
            ts_logits = d["last_logits"][:, -1, :].unsqueeze(1).clone()  # [1, 1, V]
            ts_logits = d["bc_proc"].process(ts_logits, bc_probs, prev_tokens=d["prev_text_tok"])
            text_tok = self.model.get_next_tokens(1, ts_logits, True, 0.8, 40, 1.0)  # [1, 1]
            d["prev_text_tok"] = text_tok[:, 0]

            full_16 = torch.cat([asst_codes, u_codes], dim=0)  # [16]
            aud_emb = torch.stack(
                [self.model.audio_embeds[h](full_16[h]) for h in range(16)],
                dim=0,
            ).sum(dim=0)  # [H]
            txt_emb = self.model.get_input_embeddings()(text_tok[0, 0])  # [H]
            step_emb = (aud_emb + txt_emb).view(1, 1, -1)

            d["seq_len"] += 1
            attn = torch.ones((1, d["seq_len"]), dtype=torch.long, device=self.device)
            out = self.model.model(
                inputs_embeds=step_emb,
                attention_mask=attn,
                past_key_values=d["pkv"],
                use_cache=True,
                return_dict=True,
            )
            d["pkv"] = out.past_key_values
            d["last_hid"] = out.last_hidden_state[:, -1:, :]
            d["last_logits"] = self.model.lm_head(d["last_hid"])

            if d["step_idx"] < self.AUDIO_DELAY_FRAMES:
                out_pcm = b"\x00" * (self.FRAME_SAMPLES_24K * 2)
                diag_txt = ""
            else:
                mimi_codes = asst_codes.clamp(0, 2047)
                d["model_code_ring"].append(mimi_codes)
                code_seq = torch.stack(list(d["model_code_ring"]), dim=1)[None, :, :]
                dec_wav = self.mimi.decode(code_seq).audio_values[0, 0, -self.FRAME_SAMPLES_24K :]
                out_pcm = f32_to_pcm16(dec_wav.float().cpu().numpy())
                diag_txt = self._remove_special_tokens(
                    self.tokenizer.decode(text_tok[0], skip_special_tokens=False)
                )

            d["step_idx"] += 1

        return out_pcm, diag_txt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--mimi-path", default=DEFAULT_MIMI)
    p.add_argument("--repo-path", default=str(FACTOR_REPO))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8254)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = FActorEngine(
        model_path=args.model_path,
        mimi_path=args.mimi_path,
        repo_path=args.repo_path,
        device=args.device,
    )
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
