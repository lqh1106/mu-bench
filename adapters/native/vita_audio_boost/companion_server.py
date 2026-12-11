#!/usr/bin/env python3
"""Companion server for `VITA-MLLM/VITA-Audio-Boost` (`audio_tokenizer_type='glm4voice'`)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native._s3_companion_base import (  # noqa: E402
    BaseCompanionEngine,
    f32_to_pcm16,
    pcm16_to_wav_bytes,
    resample_f32,
    seed_all,
    serve_companion,
)

VITA_REPO = Path(os.environ.get("MUBENCH_VITA_AUDIO_REPO", ""))
_AUDIO_BLOCK_RE = re.compile(r"<\|begin_of_audio\|>.*?<\|end_of_audio\|>", flags=re.DOTALL)
_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+\|>")


class VITAAudioBoostEngine(BaseCompanionEngine):
    MODEL_NAME = "vita_audio_boost"
    QUANTUM_MS = 200
    DUPLEX_TF = False
    TOOL_AUGMENTED_SUPPORTED = False

    def __init__(
        self,
        *,
        model_path: str,
        glm4_tokenizer_path: str,
        glm4_flow_path: str,
        repo_path: str,
        device: str = "cuda:0",
    ) -> None:
        os.chdir(repo_path)
        repo = Path(repo_path)
        for p in [
            repo,
            repo / "third_party/GLM-4-Voice",
            repo / "third_party/GLM-4-Voice/cosyvoice",
            repo / "third_party/GLM-4-Voice/third_party/Matcha-TTS",
            ROOT / "third_party/models/CosyVoice/source/third_party/Matcha-TTS",
        ]:
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        from evaluation.get_chat_template import qwen2_chat_template
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        import types as _types
        if "vita_audio" not in sys.modules:
            _va_pkg = _types.ModuleType("vita_audio")
            _va_pkg.__path__ = [str(repo / "vita_audio")]
            sys.modules["vita_audio"] = _va_pkg
        sys.modules.setdefault("modelscope", _types.SimpleNamespace(snapshot_download=lambda *a, **k: ""))
        from vita_audio.tokenizer import get_audio_tokenizer

        self.device = device
        t0 = time.time()
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, chat_template=qwen2_chat_template, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=cfg,
            trust_remote_code=True,
            device_map=device,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            local_files_only=True,
        ).eval()
        self.model.generation_config = GenerationConfig.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        self.model.generation_config.max_new_tokens = 2048
        self.model.generation_config.use_cache = True
        self.model.generation_config.do_sample = False
        self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id

        self.audio_tokenizer = get_audio_tokenizer(
            glm4_tokenizer_path, "glm4voice", flow_path=glm4_flow_path, rank=0
        )
        self.audio_offset = int(self.tokenizer.convert_tokens_to_ids("<|audio_0|>"))
        self.luke_system_message = [
            {
                "role": "system",
                "content": "Your Name: Luke\nYour Gender: male\n\nRespond in a text-audio interleaved manner.",
            }
        ]
        super().__init__()
        self.load_seconds = round(time.time() - t0, 2)

    def infer_tool_free_turn(self, sess: dict[str, Any], user_pcm16_16k: bytes, turn_seed: int) -> tuple[bytes, str]:
        idx = len(sess["turns"])
        u_wav = sess["sess_dir"] / f"tf_user_{idx:04d}.wav"
        u_wav.write_bytes(pcm16_to_wav_bytes(user_pcm16_16k, 16000))

        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            u_toks = self.audio_tokenizer.encode(str(u_wav))
            u_tok_str = "".join(f"<|audio_{i}|>" for i in u_toks)
            entry: dict[str, Any] = {
                "user_content": f"\n<|begin_of_audio|>{u_tok_str}<|end_of_audio|>",
                "dur_s": len(user_pcm16_16k) / 32000.0,
                "assistant_text": None,
            }
            sess["turns"].append(entry)

            selected = sess["turns"][-8:]
            messages = list(self.luke_system_message)
            for t in selected:
                messages.append({"role": "user", "content": t["user_content"]})
                if t.get("assistant_text") is not None:
                    messages.append({"role": "assistant", "content": str(t["assistant_text"])})

            in_ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            input_tensor = torch.tensor([in_ids], dtype=torch.long, device=self.device)
            outputs = self.model.generate(input_tensor)
            new_ids = outputs[0, input_tensor.shape[1] :]
            raw_decoded = self.tokenizer.decode(new_ids, skip_special_tokens=False)

            audio_tokens = [int(tid) - self.audio_offset for tid in new_ids.tolist() if int(tid) >= self.audio_offset]
            out_pcm = b""
            if audio_tokens:
                tts_speech = self.audio_tokenizer.decode(audio_tokens)
                wav22 = tts_speech.reshape(-1).float().cpu().numpy()
                wav24 = resample_f32(wav22, 22050, 24000)
                out_pcm = f32_to_pcm16(wav24)

            clean_txt = _AUDIO_BLOCK_RE.sub(" ", raw_decoded)
            clean_txt = _SPECIAL_TAG_RE.sub(" ", clean_txt)
            clean_txt = re.sub(r"\s+", " ", clean_txt).strip()

        entry["assistant_text"] = clean_txt
        return out_pcm, clean_txt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--glm4-tokenizer-path", default="/tmp/s3_models/glm4voice_tokenizer")
    p.add_argument("--glm4-flow-path", default="/tmp/s3_models/glm4voice_decoder")
    p.add_argument("--repo-path", default=str(VITA_REPO))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8261)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = VITAAudioBoostEngine(
        model_path=args.model_path,
        glm4_tokenizer_path=args.glm4_tokenizer_path,
        glm4_flow_path=args.glm4_flow_path,
        repo_path=args.repo_path,
        device=args.device,
    )
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
