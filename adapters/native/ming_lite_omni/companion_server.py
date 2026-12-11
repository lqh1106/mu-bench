#!/usr/bin/env python3
"""Companion server for `inclusionAI--Ming-Lite-Omni-1.5` (`repos/Ming-v1.5`)."""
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

MING_REPO = Path(os.environ.get("MUBENCH_MING_OMNI_REPO", ""))


class MingLiteOmniEngine(BaseCompanionEngine):
    MODEL_NAME = "ming_lite_omni"
    QUANTUM_MS = 200
    DUPLEX_TF = False
    TOOL_AUGMENTED_SUPPORTED = False

    def __init__(self, *, model_path: str, repo_path: str, device: str = "cuda:0") -> None:
        os.chdir(repo_path)
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        import importlib.machinery as _imach
        import adapters.native._s3_companion_base as _s3b

        class _VllmStubFinder:
            def find_spec(self, fullname, path, target=None):
                if fullname in ("vllm", "talker.sync_vllm_infer", "talker.talker_vllm_client") or fullname.startswith("vllm."):
                    return _imach.ModuleSpec(fullname, self, is_package=True)
                return None
            def create_module(self, spec):
                return _s3b._make_stub_mod(spec.name, __path=[])
            def exec_module(self, module):
                pass

        for _k in [k for k in list(sys.modules) if k == "vllm" or k.startswith("vllm.")]:
            sys.modules.pop(_k, None)
        sys.meta_path.insert(0, _VllmStubFinder())

        import transformers.generation
        import transformers.generation.utils
        if not hasattr(transformers.generation, "GenerationMixin"):
            transformers.generation.GenerationMixin = transformers.generation.utils.GenerationMixin

        from modeling_bailing_talker import AudioDetokenizer
        from modeling_bailingmm import BailingMMNativeForConditionalGeneration
        from transformers import AutoProcessor, GenerationConfig

        self._GenerationConfig = GenerationConfig
        self.device = device
        t0 = time.time()
        self.spk_info = {
            "luna": torch.load(f"{repo_path}/data/spks/luna_v2.pt", map_location="cpu"),
            "eng": torch.load(f"{repo_path}/data/spks/eng_v2.pt", map_location="cpu"),
        }
        self.processor = AutoProcessor.from_pretrained(repo_path, trust_remote_code=True)
        self.model = (
            BailingMMNativeForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                load_image_gen=False,
            )
            .eval()
            .to(device)
        )
        if self.model.talker is not None:
            self.model.talker.use_vllm = False
        self.audio_detokenizer = AudioDetokenizer(
            f"{model_path}/talker/audio_detokenizer_stream.yaml",
            flow_model_path=f"{model_path}/talker/flow_stream.pt",
            hifigan_model_path=f"{model_path}/talker/hift_v2.pt",
            spk_info=self.spk_info,
        )
        super().__init__()
        self.load_seconds = round(time.time() - t0, 2)

    def infer_tool_free_turn(self, sess: dict[str, Any], user_pcm16_16k: bytes, turn_seed: int) -> tuple[bytes, str]:
        idx = len(sess["turns"])
        wav_path = sess["sess_dir"] / f"tf_user_{idx:04d}.wav"
        wav_path.write_bytes(pcm16_to_wav_bytes(user_pcm16_16k, 16000))
        entry: dict[str, Any] = {"user_wav": str(wav_path), "dur_s": len(user_pcm16_16k) / 32000.0, "assistant_text": None}
        sess["turns"].append(entry)

        selected = sess["turns"][-8:]
        messages: list[dict[str, Any]] = []
        for t in selected:
            messages.append({"role": "HUMAN", "content": [{"type": "audio", "audio": t["user_wav"]}]})
            if t.get("assistant_text") is not None:
                messages.append({"role": "ASSISTANT", "content": [{"type": "text", "text": str(t["assistant_text"])}]})

        with self.gpu_lock, torch.no_grad():
            seed_all(turn_seed)
            text_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, use_system=True
            )
            image_inputs, video_inputs, audio_inputs = self.processor.process_vision_info(messages)
            # Ming-v1.5 BailingMMProcessor.__call__ assumes 1 audio per prompt (zip(text, lengths) + .index() once).
            # Wrap all N multi-turn clips into BailingMMNativeForConditionalGeneration's native [B=1, sum(L), 128]
            # wrapped format (modeling_utils.py:unwrap_feats / patch_continuous_features) with [1, N, 2] loc_lens.
            if audio_inputs and len(audio_inputs) > 1:
                from audio_processing_bailingmm import (
                    DEFAULT_AU_END_TOKEN,
                    DEFAULT_AU_START_TOKEN,
                    DEFAULT_AUDIO_PATCH_TOKEN,
                )

                ap = self.processor.audio_processor
                feat_list = [
                    ap._preprocess_audio(wf, sr, use_whisper_encoder=True)
                    for wf, sr in audio_inputs
                ]
                raw_lens = [int(f.shape[0]) for f in feat_list]
                ds_k = int(getattr(self.model.config.audio_config, "ds_kernel_size", 3))
                ds_s = int(getattr(self.model.config.audio_config, "ds_stride", 2))
                enc_lens = [
                    (((L - 3 + 2) // 2 + 1) - ds_k + 2 * (ds_k // 2)) // ds_s + 1
                    for L in raw_lens
                ]

                expanded_text = text_prompt
                for el in enc_lens:
                    au_txt = DEFAULT_AU_START_TOKEN + (el * DEFAULT_AUDIO_PATCH_TOKEN) + DEFAULT_AU_END_TOKEN
                    if "<AUDIO>" in expanded_text:
                        expanded_text = expanded_text.replace("<AUDIO>", au_txt, 1)
                    else:
                        expanded_text = expanded_text + au_txt + "\n"

                tok_inputs = self.processor.tokenizer([expanded_text], padding=False, return_tensors="pt")
                au_start_id = self.processor.tokenizer.convert_tokens_to_ids(DEFAULT_AU_START_TOKEN)
                id_list = tok_inputs["input_ids"][0].tolist()
                start_positions = [pos for pos, tid in enumerate(id_list) if tid == au_start_id]
                if len(start_positions) != len(enc_lens):
                    raise RuntimeError(
                        f"Ming multi-turn audio start mismatch: {len(start_positions)} vs {len(enc_lens)}"
                    )
                loc_lens = torch.tensor(
                    [[(pos + 1, el) for pos, el in zip(start_positions, enc_lens)]],
                    dtype=torch.long,
                )
                audio_feats = torch.cat(feat_list, dim=0).unsqueeze(0).to(dtype=torch.bfloat16)
                audio_feats_lengths = torch.tensor([raw_lens], dtype=torch.long)
                inputs = {
                    "input_ids": tok_inputs["input_ids"].to(self.device),
                    "attention_mask": tok_inputs["attention_mask"].to(self.device),
                    "audio_feats": audio_feats.to(self.device),
                    "audio_feats_lengths": audio_feats_lengths.to(self.device),
                    "audio_placeholder_loc_lens": loc_lens.to(self.device),
                }
            else:
                inputs = self.processor(
                    text=[text_prompt],
                    images=image_inputs,
                    videos=video_inputs,
                    audios=audio_inputs,
                    return_tensors="pt",
                    audio_kwargs={"use_whisper_encoder": True},
                ).to(self.device)
                for k in list(inputs.keys()):
                    if k in ("pixel_values", "pixel_values_videos", "audio_feats") and inputs[k] is not None:
                        inputs[k] = inputs[k].to(dtype=torch.bfloat16)

            gen_cfg = self._GenerationConfig.from_dict(
                {"output_hidden_states": True, "return_dict_in_generate": True, "no_repeat_ngram_size": 10}
            )
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                eos_token_id=self.processor.gen_terminator,
                generation_config=gen_cfg,
                use_whisper_encoder=True,
            )
            trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], outputs.sequences)]
            raw_text = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()

            is_zh = bool(re.search(r"[\u4e00-\u9fff]", raw_text))
            clean_for_tts = raw_text.replace("-", "")
            tts_arg: Any = clean_for_tts if is_zh else clean_for_tts.split()

            out_pcm = b""
            if self.model.talker is not None and tts_arg:
                thinker_reply_part = outputs.hidden_states[0][0] + outputs.hidden_states[0][-1]
                speaker = "luna" if is_zh else "eng"
                spk_input = self.spk_info[speaker]
                all_wavs = []
                for tts_speech, _ in self.model.talker.omni_audio_generation(
                    tts_arg,
                    audio_detokenizer=self.audio_detokenizer,
                    thinker_reply_part=thinker_reply_part,
                    speaker=speaker,
                    stream=False,
                    **spk_input,
                ):
                    all_wavs.append(tts_speech)
                if all_wavs:
                    wf = torch.cat(all_wavs, dim=-1).reshape(-1).float().cpu().numpy()
                    wf24 = resample_f32(wf, int(self.audio_detokenizer.sr), 24000)
                    out_pcm = f32_to_pcm16(wf24)

        entry["assistant_text"] = raw_text
        return out_pcm, raw_text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--repo-path", default=str(MING_REPO))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8259)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = MingLiteOmniEngine(model_path=args.model_path, repo_path=args.repo_path, device=args.device)
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
