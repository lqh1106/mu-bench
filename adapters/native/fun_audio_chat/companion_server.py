#!/usr/bin/env python3
"""Companion server for `FunAudioLLM/Fun-Audio-Chat-8B` + `Fun-CosyVoice3-0.5B-2512`.
Supports BOTH `tool_free` (`SPOKEN_S2M_PROMPT`) and `tool_augmented` (`<tool_call>`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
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
    extract_unified_tool_calls,
    f32_to_pcm16,
    pcm16_to_f32,
    resample_f32,
    seed_all,
    serve_companion,
)

FUN_REPO = Path(os.environ.get("MUBENCH_FUN_AUDIO_CHAT_REPO", ""))


class FunAudioChatEngine(BaseCompanionEngine):
    MODEL_NAME = "fun_audio_chat"
    QUANTUM_MS = 200
    DUPLEX_TF = False
    TOOL_AUGMENTED_SUPPORTED = True

    def __init__(self, *, model_path: str, cosyvoice_path: str, repo_path: str, device: str = "cuda:0") -> None:
        repo = Path(repo_path)
        for p in [
            repo,
            repo / "third_party/CosyVoice",
            repo / "third_party/CosyVoice/third_party/Matcha-TTS",
            ROOT / "third_party/models/CosyVoice/source",
            ROOT / "third_party/models/CosyVoice/source/third_party/Matcha-TTS",
        ]:
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        import types as _types
        sys.modules.setdefault("modelscope", _types.SimpleNamespace(snapshot_download=lambda *a, **k: ""))
        from cosyvoice.cli.cosyvoice import CosyVoice3
        from funaudiochat.register import register_funaudiochat
        from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoProcessor
        from utils.constant import (
            AUDIO_TEMPLATE,
            DEFAULT_S2M_GEN_KWARGS,
            DEFAULT_S2M_PROMPT,
            DEFAULT_SP_GEN_KWARGS,
            FUNCTION_CALLING_PROMPT,
            SPOKEN_S2M_PROMPT,
        )
        from utils.cosyvoice_detokenizer import token2wav

        register_funaudiochat()
        self.AUDIO_TEMPLATE = AUDIO_TEMPLATE
        self.DEFAULT_S2M_GEN_KWARGS = DEFAULT_S2M_GEN_KWARGS
        self.DEFAULT_S2M_PROMPT = DEFAULT_S2M_PROMPT
        self.DEFAULT_SP_GEN_KWARGS = DEFAULT_SP_GEN_KWARGS
        self.FUNCTION_CALLING_PROMPT = FUNCTION_CALLING_PROMPT
        self.SPOKEN_S2M_PROMPT = SPOKEN_S2M_PROMPT
        self._token2wav = token2wav
        self.device = device

        t0 = time.time()
        cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path, config=cfg, torch_dtype=torch.bfloat16, device_map=device, local_files_only=True
        ).eval()

        token_hop_len = 25 * 30
        self.cosyvoice = CosyVoice3(cosyvoice_path, load_trt=False, load_vllm=False, fp16=False)
        self.cosyvoice.model.flow.decoder.estimator.static_chunk_size = 2 * token_hop_len
        self.spk_emb = torch.load(str(repo / "utils/new_spk2info.pt"), map_location="cpu")["中文女"]["embedding"]
        super().__init__()
        self.load_seconds = round(time.time() - t0, 2)

    def default_system_prompt(self) -> str:
        return self.SPOKEN_S2M_PROMPT

    def _decode_speech_tokens(self, audio_ids_1d: list[int], fallback_text: str = "") -> bytes:
        toks = [int(x) for x in audio_ids_1d if 0 <= int(x) < 6561]
        if len(toks) >= 5:
            speech = self._token2wav(
                self.cosyvoice,
                toks,
                embedding=self.spk_emb,
                token_hop_len=25 * 30,
                pre_lookahead_len=3,
            )
            wav = speech.reshape(-1).float().cpu().numpy()
            wav24 = resample_f32(wav, int(self.cosyvoice.sample_rate), 24000)
            return f32_to_pcm16(wav24)
        # Fallback if text-only mode triggered after tool-result turn
        clean = (fallback_text or "").strip()
        if clean:
            ref_wav = os.environ.get("MUBENCH_FUN_AUDIO_REF_WAV", "")
            chunks = []
            try:
                if hasattr(self.cosyvoice, "inference_cross_lingual"):
                    for out in self.cosyvoice.inference_cross_lingual(f"<|en|>{clean}", ref_wav, stream=False):
                        chunks.append(out["tts_speech"].reshape(-1).float().cpu().numpy())
            except Exception:
                pass
            if chunks:
                wav24 = resample_f32(np.concatenate(chunks), int(self.cosyvoice.sample_rate), 24000)
                return f32_to_pcm16(wav24)
        return b""

    def infer_tool_free_turn(self, sess: dict[str, Any], user_pcm16_16k: bytes, turn_seed: int) -> tuple[bytes, str]:
        wav16 = pcm16_to_f32(user_pcm16_16k)
        entry: dict[str, Any] = {"audio": wav16, "dur_s": len(wav16) / 16000.0, "assistant_text": None}
        sess["turns"].append(entry)

        selected = sess["turns"][-8:]
        conv: list[dict[str, Any]] = [{"role": "system", "content": self.SPOKEN_S2M_PROMPT}]
        audios: list[np.ndarray] = []
        for t in selected:
            audios.append(t["audio"])
            conv.append({"role": "user", "content": self.AUDIO_TEMPLATE})
            if t.get("assistant_text") is not None:
                conv.append({"role": "assistant", "content": str(t["assistant_text"])})

        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            sp_kw = self.DEFAULT_SP_GEN_KWARGS.copy()
            sp_kw["text_greedy"] = True
            sp_kw["disable_speech"] = False
            self.model.sp_gen_kwargs.update(sp_kw)
            gen_kw = self.DEFAULT_S2M_GEN_KWARGS.copy()
            gen_kw["max_new_tokens"] = 2048

            text_prompt = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            inputs = self.processor(
                text=text_prompt, audio=audios, return_tensors="pt", return_token_type_ids=False
            ).to(self.model.device)
            gen_ids, audio_ids = self.model.generate(**inputs, **gen_kw)
            gen_ids = gen_ids[:, inputs.input_ids.size(1) :]
            reply_text = self.processor.decode(gen_ids[0], skip_special_tokens=True).strip()
            out_pcm = self._decode_speech_tokens(audio_ids[0].tolist(), fallback_text=reply_text)

        entry["assistant_text"] = reply_text
        return out_pcm, reply_text

    def infer_tool_augmented_turn(
        self, sess: dict[str, Any], turn_seed: int
    ) -> tuple[list[dict[str, Any]], bytes, str]:
        selected = sess["groups"][-4:]
        tools_def = "\n".join(json.dumps(t, ensure_ascii=False) for t in sess["tools"])
        fc_block = self.FUNCTION_CALLING_PROMPT.replace("{tools_definition}", tools_def)
        # Replace S2T header with S2M header so spoken turns also emit native speech tokens!
        fc_s2m = fc_block.replace("You are asked to generate text tokens.", self.DEFAULT_S2M_PROMPT)
        extra_sys = sess["system_text"].replace(self.SPOKEN_S2M_PROMPT, "").strip()
        if sess["tools"] and extra_sys:
            # Strip duplicated Tool protocol JSON array (already injected into <tools> above)
            m_tp = re.search(r"(Tool protocol:\s*\n[^\n]*\n)\[\s*\n\s*\{.*?\n\]", extra_sys, flags=re.DOTALL)
            if m_tp:
                extra_sys = (
                    extra_sys[: m_tp.start()]
                    + m_tp.group(1)
                    + "(Refer to the registered <tools> definitions above.)"
                    + extra_sys[m_tp.end() :]
                )
        if extra_sys:
            fc_s2m = fc_s2m + "\n\n" + extra_sys

        conv: list[dict[str, Any]] = [{"role": "system", "content": fc_s2m}]
        audios: list[np.ndarray] = []
        for g in selected:
            audios.append(g["user_audio"])
            conv.append({"role": "user", "content": self.AUDIO_TEMPLATE})
            for st in g["steps"]:
                kind = st["kind"]
                if kind == "assistant_tool_calls":
                    calls_xml = "\n".join(
                        f"<tool_call>\n{json.dumps({'name': c['function']['name'], 'arguments': c['function']['arguments']}, ensure_ascii=False)}\n</tool_call>"
                        for c in st["tool_calls"]
                    )
                    conv.append({"role": "assistant", "content": calls_xml})
                elif kind == "tool_results":
                    res_xml = "\n".join(f"<tool_response>\n{tr['content']}\n</tool_response>" for tr in st["results"])
                    conv.append({"role": "user", "content": res_xml})
                elif kind == "assistant_spoken":
                    conv.append({"role": "assistant", "content": str(st["text"])})

        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            sp_kw = self.DEFAULT_SP_GEN_KWARGS.copy()
            sp_kw["text_greedy"] = True
            sp_kw["disable_speech"] = False
            self.model.sp_gen_kwargs.update(sp_kw)
            gen_kw = self.DEFAULT_S2M_GEN_KWARGS.copy()
            # Keep official DEFAULT_S2M_GEN_KWARGS max_new_tokens=512 & repetition_penalty=1.2
            gen_kw["max_new_tokens"] = 512

            text_prompt = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            inputs = self.processor(
                text=text_prompt, audio=audios, return_tensors="pt", return_token_type_ids=False
            ).to(self.model.device)
            gen_ids, audio_ids = self.model.generate(**inputs, **gen_kw)
            gen_ids = gen_ids[:, inputs.input_ids.size(1) :]
            raw_text = self.processor.decode(gen_ids[0], skip_special_tokens=True).strip()
            parsed_calls, clean_spoken = extract_unified_tool_calls(raw_text)
            if parsed_calls:
                return parsed_calls, b"", ""
            out_pcm = self._decode_speech_tokens(audio_ids[0].tolist(), fallback_text=clean_spoken)
            return [], out_pcm, clean_spoken


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--cosyvoice-path", default="/tmp/s3_models/Fun-CosyVoice3-0.5B-2512")
    p.add_argument("--repo-path", default=str(FUN_REPO))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8257)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = FunAudioChatEngine(
        model_path=args.model_path,
        cosyvoice_path=args.cosyvoice_path,
        repo_path=args.repo_path,
        device=args.device,
    )
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
