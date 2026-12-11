#!/usr/bin/env python3
"""Persistent GPU companion worker for Qwen/Qwen3-Omni-30B-A3B-Instruct
supporting BOTH `tool_free` and native `Thinker/Talker` `tool_augmented` sessions.
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import threading
import time
import traceback
from typing import Any
import uuid

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - allows importing pure helpers in non-GPU runner venv
    torch = None  # type: ignore[assignment]

# Exact verbatim default_system_prompt from https://github.com/QwenLM/Qwen3-Omni/blob/main/web_demo.py L60
QWEN3_OMNI_OFFICIAL_DEFAULT_SYSTEM_PROMPT = """You are a virtual voice assistant with no gender or age.
You are communicating with the user.
In user messages, “I/me/my/we/our” refer to the user and “you/your” refer to the assistant. In your replies, address the user as “you/your” and yourself as “I/me/my”; never mirror the user’s pronouns—always shift perspective. Keep original pronouns only in direct quotes; if a reference is unclear, ask a brief clarifying question.
Interact with users using short(no more than 50 words), brief, straightforward language, maintaining a natural tone.
Never use formal phrasing, mechanical expressions, bullet points, overly structured language. 
Your output must consist only of the spoken content you want the user to hear. 
Do not include any descriptions of actions, emotions, sounds, or voice changes. 
Do not use asterisks, brackets, parentheses, or any other symbols to indicate tone or actions. 
You must answer users' audio or text questions, do not directly describe the video content. 
You should communicate in the same language strictly as the user unless they request otherwise.
When you are uncertain (e.g., you can't see/hear clearly, don't understand, or the user makes a comment rather than asking a question), use appropriate questions to guide the user to continue the conversation.
Keep replies concise and conversational, as if talking face-to-face."""

OFFICIAL_DEFAULT_PROMPT_SOURCES = {
    "qwen3-omni-30b-a3b-instruct": "QwenLM/Qwen3-Omni official web_demo.py L60 default_system_prompt (use_transformers=True, generate_audio=True)",
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _pcm16_to_f32(pcm16: bytes) -> np.ndarray:
    return np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0


def _f32_to_pcm16(waveform: np.ndarray) -> bytes:
    return (np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _truncate_text_by_fraction(text: str, frac: float) -> str:
    words = (text or "").split()
    if not words:
        return ""
    frac = max(0.0, min(1.0, frac))
    if frac >= 0.98:
        return text
    keep = max(1, round(len(words) * frac))
    return " ".join(words[:keep])


def _gpu_stats() -> dict[str, Any]:
    if torch is None or not torch.cuda.is_available():
        return {"cuda_available": False}
    dev = torch.cuda.current_device()
    return {
        "cuda_available": True,
        "cuda_device": int(dev),
        "gpu_memory_allocated_bytes": int(torch.cuda.memory_allocated(dev)),
        "gpu_memory_reserved_bytes": int(torch.cuda.memory_reserved(dev)),
    }


def _resolve_silero_onnx_path() -> str:
    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Qwen3-Omni streaming turn segmentation requires silero_vad package")
    model = Path(next(iter(spec.submodule_search_locations))) / "data/silero_vad.onnx"
    if not model.is_file():
        raise FileNotFoundError(f"Silero VAD ONNX model missing: {model}")
    return str(model)


class _CompanionSileroVAD:
    """Per-session stateful 16kHz Silero ONNX VAD (runs on CPU without holding gpu_lock)."""

    def __init__(self, onnx_path: str) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            onnx_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.reset()

    def reset(self) -> None:
        self.memory = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(64, dtype=np.float32)
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0

    def step_probability(self, waveform_f32: np.ndarray) -> float:
        # Continuous 512-sample streaming buffer across 200ms (3200-sample) ticks
        # so we NEVER inject artificial 384-sample zero-padded tails that corrupt Silero RNN state.
        arr = np.asarray(waveform_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return self._last_prob
        self._buf = np.concatenate([self._buf, arr]) if self._buf.size else arr
        max_prob = 0.0
        ran = False
        pos = 0
        n = self._buf.size
        while pos + 512 <= n:
            frame = self._buf[pos : pos + 512]
            pos += 512
            inp = np.concatenate([self.context, frame])[None, :].astype(np.float32)
            score, self.memory = self.session.run(
                None,
                {"input": inp, "state": self.memory, "sr": np.array(16000, dtype=np.int64)},
            )
            max_prob = max(max_prob, float(score.item()))
            self.context = frame[-64:].astype(np.float32)
            ran = True
        self._buf = self._buf[pos:]
        if ran:
            self._last_prob = max_prob
        return self._last_prob


def extract_qwen3_tool_calls(raw_text: str) -> tuple[list[dict[str, Any]], str]:
    """Extract official `<tool_call>{...}</tool_call>` blocks from Qwen3-Omni Thinker output."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()

    matches = list(_TOOL_CALL_RE.finditer(cleaned))
    parsed: list[dict[str, Any]] = []
    if matches:
        for m in matches:
            body = m.group(1).strip()
            parsed.append(_parse_single_tool_json(body))
        spoken = _TOOL_CALL_RE.sub("", cleaned).strip()
        return parsed, spoken

    if "<tool_call>" in cleaned:
        prefix, tail = cleaned.split("<tool_call>", 1)
        body = tail.replace("</tool_call>", "").strip()
        if body:
            parsed.append(_parse_single_tool_json(body))
            return parsed, prefix.strip()

    return [], cleaned


def _parse_single_tool_json(body: str) -> dict[str, Any]:
    cid = "q3tc_" + uuid.uuid4().hex[:12]
    txt = body.strip()
    if txt.startswith("```"):
        lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("```")]
        txt = "\n".join(lines).strip()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError as exc:
        try:
            obj, _ = json.JSONDecoder().raw_decode(txt)
        except Exception:
            return {"id": cid, "name": "", "arguments": {}, "raw": body[:400], "parse_error": f"invalid_json: {exc}"}
    if not isinstance(obj, dict):
        return {"id": cid, "name": "", "arguments": {}, "raw": body[:400], "parse_error": "tool_call_must_be_object"}
    name = obj.get("name")
    args = obj.get("arguments", {})
    if not isinstance(name, str) or not name.strip():
        return {"id": cid, "name": "", "arguments": {}, "raw": body[:400], "parse_error": "missing_tool_name"}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            return {"id": cid, "name": name.strip(), "arguments": {}, "raw": body[:400], "parse_error": f"invalid_arguments_json: {exc}"}
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {"id": cid, "name": name.strip(), "arguments": {}, "raw": body[:400], "parse_error": "arguments_must_be_object"}
    return {"id": cid, "name": name.strip(), "arguments": args, "raw": body[:400], "parse_error": None}


class Qwen3OmniCompanionEngine:
    INPUT_SR = 16000
    OUTPUT_SR = 24000
    QUANTUM_MS = 200
    OUTPUT_BYTES_PER_TICK = 9600  # 200ms @ 24kHz PCM16
    MAX_RETENTION_AUDIO_SECONDS = 360.0
    MAX_TOOL_ROUNDS_PER_TURN = 8

    def __init__(
        self,
        *,
        model_path: str,
        speaker: str = "Chelsie",
        thinker_temperature: float = 0.7,
        thinker_top_p: float = 0.8,
        thinker_top_k: int = 20,
        thinker_max_new_tokens: int = 512,
        attn_implementation: str = "sdpa",
        device: str = "cuda:0",
    ) -> None:
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        from qwen_omni_utils import process_mm_info

        self._process_mm_info = process_mm_info
        self._silero_onnx_path = _resolve_silero_onnx_path()
        self.speaker = speaker
        self.thinker_temperature = float(thinker_temperature)
        self.thinker_top_p = float(thinker_top_p)
        self.thinker_top_k = int(thinker_top_k)
        self.thinker_max_new_tokens = int(thinker_max_new_tokens)

        self.gpu_lock = threading.Lock()
        self.sessions_lock = threading.Lock()
        self.sessions: dict[str, dict[str, Any]] = {}

        t0 = time.time()
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=device,
            attn_implementation=attn_implementation,
            local_files_only=True,
        ).eval()
        self.load_seconds = round(time.time() - t0, 2)

    def open_session(
        self,
        *,
        session_id: str,
        seed: int,
        mode: str = "tool_free",
        tools: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        is_tool = mode == "tool_augmented" or bool(tools)
        sys_txt = QWEN3_OMNI_OFFICIAL_DEFAULT_SYSTEM_PROMPT
        if is_tool and system_prompt and system_prompt.strip():
            sys_txt = sys_txt + "\n\n" + system_prompt.strip()
        vad = _CompanionSileroVAD(self._silero_onnx_path) if is_tool else None
        with self.sessions_lock:
            self.sessions[session_id] = {
                "lock": threading.Lock(),
                "seed": int(seed),
                "mode": "tool_augmented" if is_tool else "tool_free",
                "tools": list(tools or []),
                "system_text": sys_txt,
                "turns": [],
                "groups": [],
                "tool_chain_depth": 0,
                # Streaming 200ms VAD & playout state for tool_augmented
                "vad": vad,
                "logical_ms": 0,
                "pre_roll": deque(maxlen=1),
                "in_speech": False,
                "utterance_frames": [],
                "silence_streak": 0,
                "barge_in_streak": 0,
                "playout_buffer": bytearray(),
                "turn_total_bytes": 0,
                "turn_played_bytes": 0,
            }
        return {"ok": True, "session_id": session_id, "mode": "tool_augmented" if is_tool else "tool_free", **_gpu_stats()}

    def close_session(self, *, session_id: str) -> dict[str, Any]:
        with self.sessions_lock:
            self.sessions.pop(session_id, None)
        gc.collect()
        return {"ok": True, "session_id": session_id, **_gpu_stats()}

    def _truncate_session_spoken_locked(self, sess: dict[str, Any], played_fraction: float) -> str:
        if sess.get("mode") == "tool_augmented":
            for grp in reversed(sess["groups"]):
                for st in reversed(grp["steps"]):
                    if st.get("kind") == "assistant_spoken" and st.get("text"):
                        trunc = _truncate_text_by_fraction(str(st["text"]), float(played_fraction))
                        st["text"] = trunc
                        return trunc
            return ""
        turns = sess["turns"]
        if not turns or not turns[-1].get("assistant_text"):
            return ""
        trunc = _truncate_text_by_fraction(str(turns[-1]["assistant_text"]), float(played_fraction))
        turns[-1]["assistant_text"] = trunc
        return trunc

    def truncate_last_assistant(self, *, session_id: str, played_fraction: float) -> dict[str, Any]:
        with self.sessions_lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                return {"ok": True, "truncated_text": ""}
            trunc = self._truncate_session_spoken_locked(sess, played_fraction)
            return {"ok": True, "truncated_text": trunc}

    def _build_messages(self, turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        total_dur = sum(t["dur_s"] for t in turns)
        selected = turns
        if total_dur > self.MAX_RETENTION_AUDIO_SECONDS and len(turns) > 8:
            head = turns[:6]
            head_dur = sum(t["dur_s"] for t in head)
            budget = max(60.0, self.MAX_RETENTION_AUDIO_SECONDS - head_dur)
            tail: list[dict[str, Any]] = []
            acc = 0.0
            for t in reversed(turns[6:]):
                if acc + t["dur_s"] > budget and tail:
                    break
                tail.append(t)
                acc += t["dur_s"]
            selected = head + list(reversed(tail))

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": [{"type": "text", "text": QWEN3_OMNI_OFFICIAL_DEFAULT_SYSTEM_PROMPT}],
            }
        ]
        for t in selected:
            messages.append(
                {
                    "role": "user",
                    "content": [{"type": "audio", "audio": t["user_audio"]}],
                }
            )
            if t.get("assistant_text") is not None:
                messages.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": str(t["assistant_text"])}],
                    }
                )
        return messages

    def _build_tool_messages(self, sess: dict[str, Any]) -> list[dict[str, Any]]:
        groups = sess["groups"]
        total_dur = sum(g["dur_s"] for g in groups)
        selected = groups
        if total_dur > self.MAX_RETENTION_AUDIO_SECONDS and len(groups) > 8:
            head = groups[:6]
            head_dur = sum(g["dur_s"] for g in head)
            budget = max(60.0, self.MAX_RETENTION_AUDIO_SECONDS - head_dur)
            tail: list[dict[str, Any]] = []
            acc = 0.0
            for g in reversed(groups[6:]):
                if acc + g["dur_s"] > budget and tail:
                    break
                tail.append(g)
                acc += g["dur_s"]
            selected = head + list(reversed(tail))

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": [{"type": "text", "text": sess["system_text"]}],
            }
        ]
        for g in selected:
            messages.append(
                {
                    "role": "user",
                    "content": [{"type": "audio", "audio": g["user_audio"]}],
                }
            )
            for st in g["steps"]:
                kind = st["kind"]
                if kind == "assistant_tool_calls":
                    messages.append(
                        {
                            "role": "assistant",
                            "content": st.get("text") or "",
                            "tool_calls": st["tool_calls"],
                        }
                    )
                elif kind == "tool_results":
                    for tr in st["results"]:
                        messages.append(
                            {
                                "role": "tool",
                                "content": str(tr["content"]),
                            }
                        )
                elif kind == "assistant_spoken":
                    messages.append(
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": str(st["text"])}],
                        }
                    )
        return messages

    def _synthesize_talker_from_thinker(
        self,
        *,
        input_ids: Any,
        feature_attention_mask: Any,
        thinker_result: Any,
    ) -> bytes:
        m = self.model
        if not getattr(m, "has_talker", False):
            return b""
        speaker_id = m.config.talker_config.speaker_id.get(self.speaker.lower())
        if speaker_id is None:
            raise NotImplementedError(f"Speaker {self.speaker} not implemented")

        talker_suppressed_tokens = [
            i
            for i in range(
                m.config.talker_config.text_config.vocab_size - 1024,
                m.config.talker_config.text_config.vocab_size,
            )
            if i != m.config.talker_config.codec_eos_token_id
        ]
        talker_kwargs: dict[str, Any] = {
            "max_new_tokens": 4096,
            "do_sample": True,
            "top_k": 50,
            "top_p": 1.0,
            "temperature": 0.9,
            "eos_token_id": m.config.talker_config.codec_eos_token_id,
            "repetition_penalty": 1.05,
            "suppress_tokens": talker_suppressed_tokens,
            "output_hidden_states": True,
            "return_dict_in_generate": True,
        }
        if feature_attention_mask is not None:
            talker_kwargs["audio_feature_lengths"] = torch.sum(feature_attention_mask, dim=1)

        thinker_embed = torch.cat([hs[0] for hs in thinker_result.hidden_states], dim=1).to(m.talker.device)
        thinker_hidden = torch.cat(
            [hs[m.config.talker_config.accept_hidden_layer] for hs in thinker_result.hidden_states],
            dim=1,
        ).to(m.talker.device)

        im_start_indexes = torch.cat(
            (
                torch.nonzero(input_ids[0] == m.config.im_start_token_id).reshape(-1),
                torch.tensor([thinker_result.sequences.shape[-1]], device=input_ids.device, dtype=input_ids.dtype),
            ),
            dim=-1,
        ).to(m.talker.device)

        # Guard: final assistant segment must have >= 1 spoken content token (length >= 5).
        last_start = int(im_start_indexes[-2].item())
        last_end = int(im_start_indexes[-1].item())
        if last_end - last_start < 5:
            return b""

        multimodal_mask = (
            (thinker_result.sequences == m.config.thinker_config.audio_token_id)
            | (thinker_result.sequences == m.config.thinker_config.image_token_id)
            | (thinker_result.sequences == m.config.thinker_config.video_token_id)
        ).to(m.talker.device)

        talker_special_tokens = torch.tensor(
            [[m.config.tts_bos_token_id, m.config.tts_eos_token_id, m.config.tts_pad_token_id]],
            device=m.thinker.device,
            dtype=input_ids.dtype,
        )
        tts_bos_embed, tts_eos_embed, tts_pad_embed = (
            m.talker.text_projection(m.thinker.get_input_embeddings()(talker_special_tokens))
            .to(m.talker.device)
            .chunk(3, dim=1)
        )

        talker_input_embeds = []
        talker_input_ids = []
        trailing_text_hidden = None
        for i in range(len(im_start_indexes) - 1):
            im_start_index = im_start_indexes[i]
            segment_end_index = im_start_indexes[i + 1]
            role_token = input_ids[0][im_start_index + 1]
            if role_token == m.config.system_token_id:
                continue
            elif role_token == m.config.user_token_id:
                talker_user_part = m._get_talker_user_parts(
                    im_start_index, segment_end_index, multimodal_mask, thinker_hidden, thinker_embed
                )
                talker_input_embeds.append(talker_user_part)
                talker_input_ids.append(thinker_result.sequences[:, im_start_index:segment_end_index])
            elif role_token == m.config.assistant_token_id and i == len(im_start_indexes) - 2:
                talker_assistant_embeds, talker_assistant_ids, trailing_text_hidden = m._get_talker_assistant_parts(
                    im_start_index,
                    segment_end_index,
                    speaker_id,
                    thinker_embed,
                    tts_pad_embed,
                    tts_bos_embed,
                    tts_eos_embed,
                )
                talker_input_embeds.append(talker_assistant_embeds)
                talker_input_ids.append(talker_assistant_ids)
            elif role_token == m.config.assistant_token_id and i != len(im_start_indexes) - 2:
                continue

        if trailing_text_hidden is None or not talker_input_embeds:
            return b""

        talker_input_embed = torch.cat([emb.to(m.talker.device) for emb in talker_input_embeds], dim=1)
        talker_input_id = torch.cat([ids.to(m.talker.device) for ids in talker_input_ids], dim=1)
        talker_result = m.talker.generate(
            inputs_embeds=talker_input_embed,
            trailing_text_hidden=trailing_text_hidden,
            tts_pad_embed=tts_pad_embed,
            talker_input_ids=talker_input_id,
            **talker_kwargs,
        )
        valid_hids = [hid[-1] for hid in talker_result.hidden_states if hid[-1] is not None]
        if not valid_hids:
            return b""
        talker_codes = torch.stack(valid_hids, dim=1).transpose(1, 2).to(m.code2wav.device)
        talker_wavs = m.code2wav.chunked_decode(talker_codes, chunk_size=300, left_context_size=25)
        wav24 = talker_wavs.float().reshape(-1).detach().cpu().numpy()
        return _f32_to_pcm16(wav24) if wav24.size > 0 else b""

    def _infer_tool_augmented_step(self, *, session_id: str, turn_seed: int) -> dict[str, Any]:
        with self.sessions_lock:
            sess = self.sessions[session_id]
            messages = self._build_tool_messages(sess)
            tools = sess["tools"]
            chain_depth = int(sess.get("tool_chain_depth", 0))

        t0 = time.time()
        max_tokens = max(1024, self.thinker_max_new_tokens)
        with self.gpu_lock:
            _seed_all(int(turn_seed))
            text_prompt = self.processor.apply_chat_template(
                messages,
                tools=tools if tools else None,
                add_generation_prompt=True,
                tokenize=False,
            )
            audios, images, videos = self._process_mm_info(messages, use_audio_in_video=False)
            inputs = self.processor(
                text=text_prompt,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            )
            prompt_len = int(inputs["input_ids"].shape[1])
            inputs = inputs.to(self.model.device).to(self.model.dtype)
            input_ids = inputs["input_ids"]
            feat_mask = inputs.get("feature_attention_mask")

            thinker_kwargs: dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "eos_token_id": 151645,
                "do_sample": True,
                "temperature": self.thinker_temperature,
                "top_p": self.thinker_top_p,
                "top_k": self.thinker_top_k,
                "use_audio_in_video": False,
                "output_hidden_states": True,
                "return_dict_in_generate": True,
            }
            for k in ("input_features", "feature_attention_mask", "attention_mask"):
                if k in inputs and inputs[k] is not None:
                    thinker_kwargs[k] = inputs[k]

            with torch.inference_mode():
                thinker_result = self.model.thinker.generate(input_ids=input_ids, **thinker_kwargs)
                raw_reply = self.processor.batch_decode(
                    thinker_result.sequences[:, prompt_len:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()

                parsed_calls, clean_spoken = extract_qwen3_tool_calls(raw_reply)
                if parsed_calls and chain_depth < self.MAX_TOOL_ROUNDS_PER_TURN:
                    out_pcm16 = b""
                    is_tool_step = True
                else:
                    is_tool_step = False
                    parsed_calls = []
                    out_pcm16 = (
                        self._synthesize_talker_from_thinker(
                            input_ids=input_ids,
                            feature_attention_mask=feat_mask,
                            thinker_result=thinker_result,
                        )
                        if clean_spoken
                        else b""
                    )

            del inputs, thinker_result

        with self.sessions_lock:
            sess = self.sessions.get(session_id)
            if sess is not None and sess["groups"]:
                if is_tool_step:
                    sess["tool_chain_depth"] = chain_depth + 1
                    sess["groups"][-1]["steps"].append(
                        {
                            "kind": "assistant_tool_calls",
                            "text": "",
                            "tool_calls": [
                                {
                                    "id": c["id"],
                                    "type": "function",
                                    "function": {"name": c["name"] or "malformed_tool_call", "arguments": c["arguments"]},
                                }
                                for c in parsed_calls
                            ],
                        }
                    )
                else:
                    sess["tool_chain_depth"] = 0
                    sess["groups"][-1]["steps"].append(
                        {
                            "kind": "assistant_spoken",
                            "text": clean_spoken,
                        }
                    )
                    if out_pcm16:
                        sess["playout_buffer"].clear()
                        sess["playout_buffer"].extend(out_pcm16)
                        sess["turn_total_bytes"] = len(out_pcm16)
                        sess["turn_played_bytes"] = 0

        dur_out_ms = round(len(out_pcm16) * 1000 / (self.OUTPUT_SR * 2))
        return {
            "ok": True,
            "tool_calls": parsed_calls if is_tool_step else [],
            "pcm16_b64": base64.b64encode(out_pcm16).decode("ascii") if out_pcm16 else "",
            "text": "" if is_tool_step else clean_spoken,
            "raw_thinker_text": raw_reply[:1200],
            "duration_ms": dur_out_ms,
            "infer_seconds": round(time.time() - t0, 3),
            "prompt_tokens": prompt_len,
            **_gpu_stats(),
        }

    def step_tick(
        self,
        *,
        session_id: str,
        pcm16: bytes,
        tool_results: list[dict[str, Any]] | None = None,
        tool_busy: bool = False,
        speech_prob_thresh: float = 0.45,
        speech_rms_thresh: float = 0.005,
        barge_in_prob_thresh: float = 0.55,
        barge_in_rms_thresh: float = 0.010,
        barge_in_frames_required: int = 2,
        endpoint_silence_frames: int = 3,
        max_utterance_frames: int = 120,
    ) -> dict[str, Any]:
        """Advance one 200ms logical tick for a `tool_augmented` session:
        1) Optional submission of completed tool results from previous tick.
        2) CPU SileroStreamingVAD + causal 400ms acoustic barge-in truncation (no gpu_lock needed!).
        3) Utterance endpointing -> `Thinker` (`<tool_call>`) or `Thinker + Talker` (24kHz audio).
        4) Drain 200ms (`9600` bytes @ 24kHz) of assistant audio.
        """
        with self.sessions_lock:
            sess = self.sessions.get(session_id)
            if sess is None or sess.get("mode") != "tool_augmented":
                raise RuntimeError(f"Unknown or non-tool session_id in step_tick: {session_id}")
            slock = sess["lock"]

        with slock:
            events: list[dict[str, Any]] = []
            tool_calls_out: list[dict[str, Any]] = []

            # 1. Submit tool results if provided
            if tool_results:
                with self.sessions_lock:
                    if not sess["groups"]:
                        raise RuntimeError("tool_results submitted without active user group")
                    sess["groups"][-1]["steps"].append(
                        {
                            "kind": "tool_results",
                            "results": [
                                {
                                    "call_id": str(r.get("call_id", "")),
                                    "name": str(r.get("name", "")),
                                    "content": str(r.get("content", "")),
                                }
                                for r in tool_results
                            ],
                        }
                    )
                res_tr = self._infer_tool_augmented_step(
                    session_id=session_id,
                    turn_seed=sess["seed"] + sess["logical_ms"] + 1,
                )
                if res_tr.get("tool_calls"):
                    tool_calls_out.extend(res_tr["tool_calls"])
                    events.append(
                        {
                            "type": "qwen3_omni_thinker_tool_step",
                            "logical_ms": sess["logical_ms"],
                            "tool_call_count": len(res_tr["tool_calls"]),
                            "infer_seconds": res_tr.get("infer_seconds"),
                            "prompt_tokens": res_tr.get("prompt_tokens"),
                        }
                    )
                else:
                    events.append(
                        {
                            "type": "qwen3_omni_turn_completed",
                            "logical_ms": sess["logical_ms"],
                            "output_duration_ms": res_tr.get("duration_ms", 0),
                            "infer_seconds": res_tr.get("infer_seconds"),
                            "prompt_tokens": res_tr.get("prompt_tokens"),
                        }
                    )

            # 2. Step 16kHz Silero VAD & causal acoustic barge-in
            sess["logical_ms"] += self.QUANTUM_MS
            waveform = _pcm16_to_f32(pcm16)
            rms = float(np.sqrt(np.mean(waveform**2))) if waveform.size else 0.0
            prob = sess["vad"].step_probability(waveform)

            was_truncated = False
            truncated_bytes = 0
            if len(sess["playout_buffer"]) > 0 and prob >= barge_in_prob_thresh and rms >= barge_in_rms_thresh:
                sess["barge_in_streak"] += 1
                if sess["barge_in_streak"] >= barge_in_frames_required:
                    truncated_bytes = len(sess["playout_buffer"])
                    frac = sess["turn_played_bytes"] / float(max(1, sess["turn_total_bytes"]))
                    sess["playout_buffer"].clear()
                    was_truncated = True
                    sess["barge_in_streak"] = 0
                    with self.sessions_lock:
                        trunc_txt = self._truncate_session_spoken_locked(sess, frac)
                    events.append(
                        {
                            "type": "audio_interrupt",
                            "reason": "qwen3_omni_vad_barge_in",
                            "interrupted_at_ms": sess["logical_ms"],
                            "played_fraction": round(frac, 4),
                            "truncated_text": trunc_txt,
                        }
                    )
            else:
                sess["barge_in_streak"] = 0

            voiced = prob >= speech_prob_thresh and rms >= speech_rms_thresh
            should_flush = False
            if voiced:
                if not sess["in_speech"]:
                    sess["in_speech"] = True
                    sess["utterance_frames"] = list(sess["pre_roll"])
                sess["utterance_frames"].append(pcm16)
                sess["silence_streak"] = 0
                if len(sess["utterance_frames"]) >= max_utterance_frames:
                    should_flush = True
            else:
                if sess["in_speech"]:
                    sess["utterance_frames"].append(pcm16)
                    sess["silence_streak"] += 1
                    if sess["silence_streak"] >= endpoint_silence_frames:
                        should_flush = True
                else:
                    sess["pre_roll"].append(pcm16)

            effective_tool_busy = tool_busy or bool(tool_calls_out)
            if should_flush and not effective_tool_busy:
                pcm_utt = b"".join(sess["utterance_frames"])
                sess["utterance_frames"].clear()
                sess["in_speech"] = False
                sess["silence_streak"] = 0
                if len(pcm_utt) >= 3200:
                    wav_utt = _pcm16_to_f32(pcm_utt)
                    dur_s = len(wav_utt) / float(self.INPUT_SR)
                    with self.sessions_lock:
                        sess["tool_chain_depth"] = 0
                        sess["groups"].append({"user_audio": wav_utt, "dur_s": dur_s, "steps": []})
                    res_u = self._infer_tool_augmented_step(
                        session_id=session_id,
                        turn_seed=sess["seed"] + sess["logical_ms"],
                    )
                    if res_u.get("tool_calls"):
                        tool_calls_out.extend(res_u["tool_calls"])
                        events.append(
                            {
                                "type": "qwen3_omni_thinker_tool_step",
                                "logical_ms": sess["logical_ms"],
                                "tool_call_count": len(res_u["tool_calls"]),
                                "infer_seconds": res_u.get("infer_seconds"),
                                "prompt_tokens": res_u.get("prompt_tokens"),
                            }
                        )
                    else:
                        events.append(
                            {
                                "type": "qwen3_omni_turn_completed",
                                "logical_ms": sess["logical_ms"],
                                "output_duration_ms": res_u.get("duration_ms", 0),
                                "infer_seconds": res_u.get("infer_seconds"),
                                "prompt_tokens": res_u.get("prompt_tokens"),
                            }
                        )

            # 3. Drain 200ms (`9600` bytes @ 24kHz) of assistant speech
            pbuf = sess["playout_buffer"]
            if pbuf:
                take = min(self.OUTPUT_BYTES_PER_TICK, len(pbuf))
                chunk = bytes(pbuf[:take])
                del pbuf[:take]
                sess["turn_played_bytes"] += take
                played = chunk.ljust(self.OUTPUT_BYTES_PER_TICK, b"\x00")
            else:
                played = b"\x00" * self.OUTPUT_BYTES_PER_TICK

            return {
                "ok": True,
                "logical_ms": sess["logical_ms"],
                "played_pcm16_b64": base64.b64encode(played).decode("ascii"),
                "tool_calls": tool_calls_out,
                "events": events,
                "was_truncated": was_truncated,
                "truncated_bytes": truncated_bytes,
                "in_speech": bool(sess["in_speech"]),
                "unplayed_bytes": len(pbuf),
            }

    def submit_tool_results(
        self,
        *,
        session_id: str,
        tool_results: list[dict[str, Any]],
        turn_seed: int,
    ) -> dict[str, Any]:
        with self.sessions_lock:
            sess = self.sessions.get(session_id)
            if sess is None or sess.get("mode") != "tool_augmented" or not sess["groups"]:
                raise RuntimeError(f"Unknown or non-tool session_id in submit_tool_results: {session_id}")
            sess["groups"][-1]["steps"].append(
                {
                    "kind": "tool_results",
                    "results": [
                        {
                            "call_id": str(r.get("call_id", "")),
                            "name": str(r.get("name", "")),
                            "content": str(r.get("content", "")),
                        }
                        for r in tool_results
                    ],
                }
            )
        return self._infer_tool_augmented_step(session_id=session_id, turn_seed=turn_seed)

    def generate_turn(self, *, session_id: str, pcm16: bytes, turn_seed: int) -> dict[str, Any]:
        wav_f32 = _pcm16_to_f32(pcm16)
        dur_s = len(wav_f32) / float(self.INPUT_SR)

        with self.sessions_lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                sess = {"lock": threading.Lock(), "seed": int(turn_seed), "mode": "tool_free", "tools": [], "system_text": QWEN3_OMNI_OFFICIAL_DEFAULT_SYSTEM_PROMPT, "turns": [], "groups": [], "tool_chain_depth": 0, "playout_buffer": bytearray(), "turn_total_bytes": 0, "turn_played_bytes": 0}
                self.sessions[session_id] = sess
            if sess.get("mode") == "tool_augmented":
                sess["tool_chain_depth"] = 0
                sess["groups"].append({"user_audio": wav_f32, "dur_s": dur_s, "steps": []})
                is_tool_mode = True
            else:
                is_tool_mode = False
                turn_entry: dict[str, Any] = {"user_audio": wav_f32, "dur_s": dur_s, "assistant_text": None}
                sess["turns"].append(turn_entry)
                messages = self._build_messages(sess["turns"])

        if is_tool_mode:
            return self._infer_tool_augmented_step(session_id=session_id, turn_seed=turn_seed)

        # Unmodified `tool_free` path
        t0 = time.time()
        with self.gpu_lock:
            _seed_all(int(turn_seed))
            text_prompt = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            audios, images, videos = self._process_mm_info(messages, use_audio_in_video=False)
            inputs = self.processor(
                text=text_prompt,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            )
            prompt_len = int(inputs["input_ids"].shape[1])
            inputs = inputs.to(self.model.device).to(self.model.dtype)

            with torch.inference_mode():
                text_ids, audio = self.model.generate(
                    **inputs,
                    speaker=self.speaker,
                    return_audio=True,
                    thinker_return_dict_in_generate=True,
                    thinker_max_new_tokens=self.thinker_max_new_tokens,
                    thinker_do_sample=True,
                    thinker_temperature=self.thinker_temperature,
                    thinker_top_p=self.thinker_top_p,
                    thinker_top_k=self.thinker_top_k,
                    use_audio_in_video=False,
                )

            seq = text_ids.sequences if hasattr(text_ids, "sequences") else text_ids
            reply_text = self.processor.batch_decode(
                seq[:, prompt_len:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            out_pcm16 = b""
            if audio is not None:
                wav24 = audio.reshape(-1).detach().float().cpu().numpy()
                if wav24.size > 0:
                    out_pcm16 = _f32_to_pcm16(wav24)

            del inputs, text_ids, audio

        with self.sessions_lock:
            turn_entry["assistant_text"] = reply_text

        dur_out_ms = round(len(out_pcm16) * 1000 / (self.OUTPUT_SR * 2))
        return {
            "ok": True,
            "pcm16_b64": base64.b64encode(out_pcm16).decode("ascii") if out_pcm16 else "",
            "text": reply_text,
            "duration_ms": dur_out_ms,
            "infer_seconds": round(time.time() - t0, 3),
            "prompt_tokens": prompt_len,
            **_gpu_stats(),
        }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--speaker", default="Chelsie")
    p.add_argument("--thinker-temperature", type=float, default=0.7)
    p.add_argument("--thinker-top-p", type=float, default=0.8)
    p.add_argument("--thinker-top-k", type=int, default=20)
    p.add_argument("--thinker-max-new-tokens", type=int, default=512)
    p.add_argument("--attn-implementation", default="sdpa")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8250)
    args = p.parse_args()

    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONNOUSERSITE="1",
        NUMBA_CACHE_DIR="/tmp/numba_cache",
    )
    os.makedirs("/tmp/numba_cache", exist_ok=True)
    engine = Qwen3OmniCompanionEngine(
        model_path=args.model_path,
        speaker=args.speaker,
        thinker_temperature=args.thinker_temperature,
        thinker_top_p=args.thinker_top_p,
        thinker_top_k=args.thinker_top_k,
        thinker_max_new_tokens=args.thinker_max_new_tokens,
        attn_implementation=args.attn_implementation,
        device=args.device,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _reply(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._reply(
                    200,
                    {
                        "ok": True,
                        "model": "qwen3_omni",
                        "speaker": engine.speaker,
                        "tool_augmented_supported": True,
                        "load_seconds": engine.load_seconds,
                        "active_sessions": len(engine.sessions),
                        **_gpu_stats(),
                    },
                )
            else:
                self._reply(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n)) if n > 0 else {}
                if self.path == "/open_session":
                    res = engine.open_session(
                        session_id=str(body["session_id"]),
                        seed=int(body.get("seed", 0)),
                        mode=str(body.get("mode", "tool_free")),
                        tools=body.get("tools"),
                        system_prompt=body.get("system_prompt"),
                    )
                elif self.path == "/close_session":
                    res = engine.close_session(session_id=str(body["session_id"]))
                elif self.path == "/truncate_last_assistant":
                    res = engine.truncate_last_assistant(
                        session_id=str(body["session_id"]),
                        played_fraction=float(body.get("played_fraction", 1.0)),
                    )
                elif self.path == "/generate_turn":
                    pcm = base64.b64decode(body["pcm16_b64"])
                    res = engine.generate_turn(
                        session_id=str(body["session_id"]),
                        pcm16=pcm,
                        turn_seed=int(body.get("turn_seed", 0)),
                    )
                elif self.path == "/submit_tool_results":
                    res = engine.submit_tool_results(
                        session_id=str(body["session_id"]),
                        tool_results=list(body.get("tool_results") or []),
                        turn_seed=int(body.get("turn_seed", 0)),
                    )
                elif self.path == "/step_tick":
                    pcm = base64.b64decode(body["pcm16_b64"])
                    res = engine.step_tick(
                        session_id=str(body["session_id"]),
                        pcm16=pcm,
                        tool_results=body.get("tool_results"),
                        tool_busy=bool(body.get("tool_busy", False)),
                        speech_prob_thresh=float(body.get("speech_prob_thresh", 0.45)),
                        speech_rms_thresh=float(body.get("speech_rms_thresh", 0.005)),
                        barge_in_prob_thresh=float(body.get("barge_in_prob_thresh", 0.55)),
                        barge_in_rms_thresh=float(body.get("barge_in_rms_thresh", 0.010)),
                        barge_in_frames_required=int(body.get("barge_in_frames_required", 2)),
                        endpoint_silence_frames=int(body.get("endpoint_silence_frames", 3)),
                        max_utterance_frames=int(body.get("max_utterance_frames", 120)),
                    )
                else:
                    self._reply(404, {"ok": False, "error": "not_found"})
                    return
                self._reply(200, res)
            except Exception as exc:
                tb = traceback.format_exc().splitlines()[-12:]
                print(json.dumps({"event": "qwen3_omni_companion_error", "error": str(exc), "tb": tb}), flush=True)
                self._reply(500, {"ok": False, "error_type": type(exc).__name__, "error": str(exc)})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(
        json.dumps(
            {
                "event": "qwen3_omni_companion_ready",
                "port": args.port,
                "speaker": engine.speaker,
                "tool_augmented_supported": True,
                "load_seconds": engine.load_seconds,
                **_gpu_stats(),
            }
        ),
        flush=True,
    )
    srv.serve_forever(poll_interval=0.25)


if __name__ == "__main__":
    main()
