#!/usr/bin/env python3
"""Companion server for `LiquidAI/LFM3-Omni-2B` (`tool_free` interleaved voice chat
+ `tool_augmented` native XML tool calling & native LiquidCodec 24kHz TTS).
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
    extract_unified_tool_calls,
    f32_to_pcm16,
    pcm16_to_wav_bytes,
    seed_all,
    serve_companion,
)

LFM3_OFFICIAL_VOICE_PROMPT = "Respond with interleaved text and audio."
LFM3_OFFICIAL_TTS_PROMPT = "Perform TTS in American English using a female voice."


class LFM3OmniEngine(BaseCompanionEngine):
    MODEL_NAME = "lfm3_omni"
    QUANTUM_MS = 200
    DUPLEX_TF = False
    TOOL_AUGMENTED_SUPPORTED = True

    def __init__(self, *, model_path: str, device: str = "cuda:0") -> None:
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.device = torch.device(device)
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        os.environ["USE_HUB_KERNELS"] = "0"
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
            local_files_only=True,
            use_kernels=False,
        ).eval()
        self.codec = self.processor.audio_tokenizer.to(device=self.device).eval()
        super().__init__()
        self.load_seconds = round(time.time() - t0, 2)

    def default_system_prompt(self) -> str:
        return ""

    def _synthesize_lfm3_tts_locked(self, spoken_text: str) -> bytes:
        if not spoken_text.strip():
            return b""
        conv = [
            {"role": "system", "content": LFM3_OFFICIAL_TTS_PROMPT},
            {"role": "user", "content": spoken_text.strip()},
        ]
        inputs = self.processor.apply_chat_template(
            conv,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        tts_budget = min(384, max(48, int(len(spoken_text.split()) * 12 + 48)))
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=tts_budget,
            generation_mode="audio",
            audio_temperature=0.4,
            audio_repetition_penalty=1.2,
        )
        alen = int(outputs.audio_lengths[0]) if hasattr(outputs, "audio_lengths") else outputs.audio_codes.shape[-1]
        if alen <= 0:
            return b""
        wav24 = self.codec.decode(outputs.audio_codes[:1, :, :alen]).audio_values[0]
        return f32_to_pcm16(wav24.squeeze().float().cpu().numpy())

    def infer_tool_free_turn(self, sess: dict[str, Any], user_pcm16_16k: bytes, turn_seed: int) -> tuple[bytes, str]:
        idx = len(sess["turns"])
        wav_path = sess["sess_dir"] / f"tf_user_{idx:04d}.wav"
        wav_path.write_bytes(pcm16_to_wav_bytes(user_pcm16_16k, 16000))
        dur_s = len(user_pcm16_16k) / 32000.0
        turn_entry: dict[str, Any] = {"user_wav": str(wav_path), "dur_s": dur_s, "assistant_text": None}
        sess["turns"].append(turn_entry)

        selected = sess["turns"]
        if sum(t["dur_s"] for t in selected) > self.MAX_RETENTION_AUDIO_SECONDS and len(selected) > 8:
            selected = selected[:4] + selected[-6:]

        conv: list[dict[str, Any]] = [{"role": "system", "content": LFM3_OFFICIAL_VOICE_PROMPT}]
        for t in selected:
            conv.append({"role": "user", "content": [{"type": "audio", "audio": t["user_wav"]}]})
            if t.get("assistant_text") is not None:
                conv.append({"role": "assistant", "content": str(t["assistant_text"])})

        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            inputs = self.processor.apply_chat_template(
                conv,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                generation_mode="interleaved",
                audio_temperature=0.4,
                audio_repetition_penalty=1.2,
            )
            seq_end = int(outputs.sequence_lengths[0]) if hasattr(outputs, "sequence_lengths") else outputs.sequences.shape[1]
            reply_text = self.processor.decode(
                outputs.sequences[0, inputs["input_ids"].shape[1] : seq_end],
                skip_special_tokens=True,
            ).strip()
            alen = int(outputs.audio_lengths[0]) if hasattr(outputs, "audio_lengths") else 0
            if alen > 0:
                wav24 = self.codec.decode(outputs.audio_codes[:1, :, :alen]).audio_values[0]
                out_pcm = f32_to_pcm16(wav24.squeeze().float().cpu().numpy())
            elif reply_text:
                out_pcm = self._synthesize_lfm3_tts_locked(reply_text)
            else:
                out_pcm = b""

        turn_entry["assistant_text"] = reply_text
        return out_pcm, reply_text

    def infer_tool_augmented_turn(
        self, sess: dict[str, Any], turn_seed: int
    ) -> tuple[list[dict[str, Any]], bytes, str]:
        groups = sess["groups"]
        # Keep the 4 most recent user/tool turns so the 2B hybrid model does not lock
        # into repetitive multi-turn enrollment imitation while preserving active task context.
        selected = groups[-4:] if len(groups) > 4 else groups

        sys_text = sess["system_text"] or ""
        if sess["tools"] and sys_text:
            # Strip the duplicated JSON tool array from Tool protocol when tools are passed natively via apply_chat_template(tools=...)
            m_tp = re.search(r"(Tool protocol:\s*\n[^\n]*\n)\[\s*\n\s*\{.*?\n\]", sys_text, flags=re.DOTALL)
            if m_tp:
                sys_text = (
                    sys_text[: m_tp.start()]
                    + m_tp.group(1)
                    + "(Refer to the registered <tools> definitions below.)"
                    + sys_text[m_tp.end() :]
                )
        ta_sys_suffix = "\n\nRespond in text."
        sys_content = (sys_text.rstrip() + ta_sys_suffix) if sys_text else ta_sys_suffix.strip()
        conv: list[dict[str, Any]] = [{"role": "system", "content": sys_content}]
        for g in selected:
            conv.append({"role": "user", "content": [{"type": "audio", "audio": g["user_wav_path"]}]})
            for st in g["steps"]:
                kind = st["kind"]
                if kind == "assistant_tool_calls":
                    conv.append({"role": "assistant", "tool_calls": st["tool_calls"]})
                elif kind == "tool_results":
                    for tr in st["results"]:
                        conv.append({"role": "tool", "content": str(tr["content"])})
                elif kind == "assistant_spoken":
                    conv.append({"role": "assistant", "content": str(st["text"])})

        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            inputs = self.processor.apply_chat_template(
                conv,
                tools=sess["tools"] if sess["tools"] else None,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=384,
                generation_mode="text",
                suppress_mixed=True,
                suppress_audio_out=True,
                do_sample=True,
                temperature=0.2,
                top_k=20,
                repetition_penalty=1.1,
                text_repetition_window=64,
            )
            seq_end = int(outputs.sequence_lengths[0]) if hasattr(outputs, "sequence_lengths") else outputs.sequences.shape[1]
            raw_text = self.processor.decode(
                outputs.sequences[0, inputs["input_ids"].shape[1] : seq_end],
                skip_special_tokens=True,
            ).strip()
            parsed_calls, clean_spoken = extract_unified_tool_calls(raw_text)
            if parsed_calls:
                return parsed_calls, b"", ""
            # Strip stray XML / markdown formatting before native TTS synthesis
            clean_spoken = re.sub(r"</?(?:tool_call|function|parameter|think)[^>]*>", "", clean_spoken).strip()
            clean_spoken = re.sub(r"[\*`#]+", "", clean_spoken)
            clean_spoken = re.sub(r"\s+", " ", clean_spoken).strip()
            out_pcm = self._synthesize_lfm3_tts_locked(clean_spoken) if clean_spoken else b""
            return [], out_pcm, clean_spoken


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8255)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = LFM3OmniEngine(model_path=args.model_path, device=args.device)
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
