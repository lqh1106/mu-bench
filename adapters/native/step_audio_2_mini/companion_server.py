#!/usr/bin/env python3
"""Companion server for `stepfun-ai/Step-Audio-2-mini`.
Supports BOTH `tool_free` (`multi_turn_aqaa_test`) and `tool_augmented` (`tool_call_test`).
Enables FlashAttention-2 + DynamicCache KV-cache + last-token lm_head projection on
`StepAudio2ForCausalLM` and official `Token2wav.stream` chunked 24kHz decoding.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native._s3_companion_base import (  # noqa: E402
    BaseCompanionEngine,
    extract_unified_tool_calls,
    pcm16_to_wav_bytes,
    seed_all,
    serve_companion,
    wav_bytes_to_pcm16_24k,
)

STEP_REPO = Path(os.environ.get("MUBENCH_STEP_AUDIO2_REPO", ""))
STEP_OFFICIAL_TF_SYS = "You are a helpful assistant."
STEP_OFFICIAL_TA_SYS = (
    "You are a voice assistant trained by StepFun with tool-calling capability.\n"
    "Autonomously decide whether to call the provided tools based on user needs and context, "
    "and speak naturally and concisely (under 40 words) to the user."
)


def _past_kv_len(past_key_values: Any) -> int:
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    if isinstance(past_key_values, (tuple, list)) and past_key_values and past_key_values[0] is not None:
        return int(past_key_values[0][0].shape[-2])
    return 0


def _enable_step_audio2_kv_cache(llm: Any) -> None:
    llm.__class__._supports_cache_class = True
    llm.config.use_cache = True
    if hasattr(llm, "model") and hasattr(llm.model, "config"):
        llm.model.config.use_cache = True

    def _kv_forward(
        self: Any,
        input_ids: Any = None,
        wavs: Any = None,
        wav_lens: Any = None,
        attention_mask: Any = None,
        past_key_values: Any = None,
        use_cache: Any = True,
        cache_position: Any = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        plen = _past_kv_len(past_key_values)
        use_c = True if use_cache is None else bool(use_cache)
        if wavs is not None and plen == 0:
            hidden_states = self.model.embed_tokens(input_ids)
            if self.bf16:
                wavs = wavs.bfloat16()
            out, feat_lens = self.encoder(wavs, wav_lens)
            out = self.adapter(out)
            feat_lens = (feat_lens - 1) // 2 + 1
            insert_location = torch.nonzero(input_ids == 151688)
            insert_location[:, 1] += 1
            for idx in range(len(insert_location)):
                i, s = insert_location[idx]
                hidden_states[i][s : s + feat_lens[idx]] = out[idx][: feat_lens[idx]]
            outputs = self.model(
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_c,
                cache_position=cache_position,
                return_dict=True,
            )
        else:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_c,
                cache_position=cache_position,
                return_dict=True,
            )
        # Only project final token hidden state during generation to save >5 GiB VRAM per step
        logits = self.lm_head(outputs[0][:, -1:, :])
        return CausalLMOutputWithPast(
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=None,
            attentions=None,
        )

    def _kv_prepare_inputs_for_generation(
        self: Any,
        input_ids: Any,
        attention_mask: Any = None,
        past_key_values: Any = None,
        cache_position: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if _past_kv_len(past_key_values) > 0:
            return {
                "input_ids": input_ids[:, -1:],
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "cache_position": cache_position,
                "use_cache": True,
            }
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "wavs": kwargs.get("wavs", None),
            "wav_lens": kwargs.get("wav_lens", None),
            "past_key_values": past_key_values,
            "cache_position": cache_position,
            "use_cache": True,
        }

    llm.forward = types.MethodType(_kv_forward, llm)
    llm.prepare_inputs_for_generation = types.MethodType(_kv_prepare_inputs_for_generation, llm)


class StepAudio2MiniEngine(BaseCompanionEngine):
    MODEL_NAME = "step_audio_2_mini"
    QUANTUM_MS = 200
    DUPLEX_TF = False
    TOOL_AUGMENTED_SUPPORTED = True

    def __init__(self, *, model_path: str, repo_path: str) -> None:
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        from stepaudio2 import StepAudio2
        from token2wav import Token2wav

        self.prompt_wav = str(Path(repo_path) / "assets/default_female.wav")
        t0 = time.time()

        # Instantiate StepAudio2 with FlashAttention-2 enabled on inner Qwen2 text_config
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        cfg.torch_dtype = torch.bfloat16
        if hasattr(cfg, "text_config") and cfg.text_config is not None:
            cfg.text_config._attn_implementation = "flash_attention_2"
            cfg.text_config.sliding_window = None
            cfg.text_config.use_sliding_window = False

        inst = StepAudio2.__new__(StepAudio2)
        inst.llm_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, padding_side="right")
        inst.llm = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=cfg,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).cuda().eval()
        inst.llm_tokenizer.eos_token = "<|EOT|>"
        eot_id = inst.llm_tokenizer.convert_tokens_to_ids("<|EOT|>")
        inst.llm.config.eos_token_id = eot_id
        inst.eos_token_id = eot_id

        _enable_step_audio2_kv_cache(inst.llm)
        self.model = inst
        self.token2wav = Token2wav(f"{model_path}/token2wav", float16=False)
        super().__init__()
        self.load_seconds = round(time.time() - t0, 2)

    def default_system_prompt(self) -> str:
        return STEP_OFFICIAL_TF_SYS

    def _tokens_to_pcm24(self, audio_tokens: list[int]) -> bytes:
        clean_toks = [int(x) for x in audio_tokens if 0 <= int(x) < 6561]
        if not clean_toks:
            return b""
        chunk_size = 25
        lookahead = int(getattr(self.token2wav.flow, "pre_lookahead_len", 3))
        if len(clean_toks) <= chunk_size + lookahead:
            wav_bytes = self.token2wav(clean_toks, prompt_wav=self.prompt_wav)
            return wav_bytes_to_pcm16_24k(wav_bytes)
        self.token2wav.set_stream_cache(self.prompt_wav)
        buf = list(clean_toks)
        parts: list[bytes] = []
        while len(buf) >= chunk_size + lookahead:
            parts.append(
                self.token2wav.stream(
                    buf[: chunk_size + lookahead], prompt_wav=self.prompt_wav, last_chunk=False
                )
            )
            buf = buf[chunk_size:]
        if buf:
            parts.append(self.token2wav.stream(buf, prompt_wav=self.prompt_wav, last_chunk=True))
        return b"".join(parts)

    def infer_tool_free_turn(self, sess: dict[str, Any], user_pcm16_16k: bytes, turn_seed: int) -> tuple[bytes, str]:
        idx = len(sess["turns"])
        wav_path = sess["sess_dir"] / f"tf_user_{idx:04d}.wav"
        wav_path.write_bytes(pcm16_to_wav_bytes(user_pcm16_16k, 16000))
        entry: dict[str, Any] = {
            "user_wav": str(wav_path),
            "dur_s": len(user_pcm16_16k) / 32000.0,
            "assistant_tokens": None,
            "assistant_text": None,
        }
        sess["turns"].append(entry)

        turns = sess["turns"]
        selected = (turns[:4] + turns[-5:]) if len(turns) > 9 else turns
        history: list[dict[str, Any]] = [{"role": "system", "content": STEP_OFFICIAL_TF_SYS}]
        for t in selected:
            history.append({"role": "human", "content": [{"type": "audio", "audio": t["user_wav"]}]})
            if t.get("assistant_tokens") is not None:
                history.append(
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "<tts_start>"},
                            {"type": "token", "token": t["assistant_tokens"]},
                        ],
                    }
                )
        history.append({"role": "assistant", "content": "<tts_start>", "eot": False})

        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            tokens, text, audio = self.model(
                history,
                max_new_tokens=2048,
                temperature=0.7,
                repetition_penalty=1.05,
                top_p=0.9,
                do_sample=True,
            )
            out_pcm = self._tokens_to_pcm24(audio)

        reply_text = (text or "").strip()
        entry["assistant_tokens"] = tokens
        entry["assistant_text"] = reply_text
        return out_pcm, reply_text

    def infer_tool_augmented_turn(
        self, sess: dict[str, Any], turn_seed: int
    ) -> tuple[list[dict[str, Any]], bytes, str]:
        groups = sess["groups"]
        selected = (groups[:4] + groups[-5:]) if len(groups) > 9 else groups
        sys_txt = STEP_OFFICIAL_TA_SYS
        extra = sess["system_text"].replace(STEP_OFFICIAL_TF_SYS, "").strip()
        if extra:
            sys_txt = sys_txt + "\n\n" + extra

        history: list[dict[str, Any]] = [{"role": "system", "content": sys_txt}]
        if sess["tools"]:
            history.append({"role": "tool_json_schemas", "content": json.dumps(sess["tools"], ensure_ascii=False)})

        for g in selected:
            history.append({"role": "human", "content": [{"type": "audio", "audio": g["user_wav_path"]}]})
            for st in g["steps"]:
                kind = st["kind"]
                if kind == "assistant_tool_calls":
                    raw_toks = st.get("step_tokens")
                    if raw_toks:
                        history.append(
                            {
                                "role": "assistant",
                                "content": [{"type": "text", "text": "<tts_start>"}, {"type": "token", "token": raw_toks}],
                            }
                        )
                    else:
                        calls_str = "\n".join(
                            f"<|CALL_START|>function\n{c['function']['name']}\n{json.dumps(c['function']['arguments'], ensure_ascii=False)}<|CALL_END|>"
                            for c in st["tool_calls"]
                        )
                        history.append({"role": "assistant", "content": calls_str})
                elif kind == "tool_results":
                    joined = "\n".join(str(tr["content"]) for tr in st["results"])
                    history.append(
                        {
                            "role": "input",
                            "content": [
                                {"type": "text", "text": joined},
                                {
                                    "type": "text",
                                    "text": "\n\n\nIf another tool call is needed to complete the user's request, call it now; otherwise answer the user in concise, natural spoken language.",
                                },
                            ],
                        }
                    )
                elif kind == "assistant_spoken":
                    history.append({"role": "assistant", "content": str(st["text"])})

        history.append({"role": "assistant", "content": "<tts_start>", "eot": False})
        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            tokens, text, audio = self.model(
                history,
                max_new_tokens=2048,
                repetition_penalty=1.05,
                top_p=0.9,
                temperature=0.7,
                do_sample=True,
            )
            full_text_with_specials = self.model.llm_tokenizer.decode(
                [i for i in tokens if i < 151688], skip_special_tokens=False
            )
            parsed_calls, _ = extract_unified_tool_calls(full_text_with_specials)
            if not parsed_calls:
                parsed_calls, _ = extract_unified_tool_calls(text or "")

            if parsed_calls:
                parsed_calls[0]["step_tokens"] = tokens
                return parsed_calls, b"", ""
            clean_spoken = (text or "").strip()
            out_pcm = self._tokens_to_pcm24(audio)
            return [], out_pcm, clean_spoken


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--repo-path", default=str(STEP_REPO))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8258)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = StepAudio2MiniEngine(model_path=args.model_path, repo_path=args.repo_path)
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
