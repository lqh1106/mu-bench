#!/usr/bin/env python3
"""Companion server for `salesforce-sovereign-intelligence/SOV-Omni-1-Mini`
paired with `mistralai/Voxtral-4B-TTS-2603` (24kHz open-weight TTS).

Supports BOTH `tool_free` and `tool_augmented` with direct 16kHz audio input
(zero ASR substitution) and official greedy (`temperature=0.0`) Gemma4 tool calling.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native._s3_companion_base import (  # noqa: E402
    BaseCompanionEngine,
    extract_unified_tool_calls,
    pcm16_to_wav_bytes,
    serve_companion,
    wav_bytes_to_pcm16_24k,
)

# Official voice-call framing from SOV-Omni-1-Mini/cookbook/prompt.txt
SOV_OFFICIAL_VOICE_PROMPT = (
    "You are a friendly, helpful voice assistant speaking with a user on a voice call.\n"
    "- Keep replies short and conversational: one or two sentences, no lists or markdown, since they will be spoken aloud."
)


class SOVOmniEngine(BaseCompanionEngine):
    MODEL_NAME = "sov_omni"
    QUANTUM_MS = 200
    DUPLEX_TF = False
    TOOL_AUGMENTED_SUPPORTED = True

    def __init__(self, *, sov_url: str, tts_url: str, voice: str = "casual_female") -> None:
        super().__init__()
        self.sov_url = sov_url.rstrip("/")
        self.tts_url = tts_url.rstrip("/")
        self.voice = voice
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        t0 = time.time()
        with self._opener.open(self.sov_url + "/models", timeout=30.0) as r:
            self.sov_model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
        with self._opener.open(self.tts_url + "/models", timeout=30.0) as r:
            self.tts_model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
        self.load_seconds = round(time.time() - t0, 2)

    def default_system_prompt(self) -> str:
        return SOV_OFFICIAL_VOICE_PROMPT

    def _synthesize_voxtral(self, text: str) -> bytes:
        clean = (text or "").strip()
        if not clean:
            return b""
        payload = {
            "input": clean,
            "model": self.tts_model_id,
            "response_format": "wav",
            "voice": self.voice,
        }
        req = urllib.request.Request(
            self.tts_url + "/audio/speech",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=120.0) as resp:
            wav_bytes = resp.read()
        return wav_bytes_to_pcm16_24k(wav_bytes)

    def _chat_completion(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.sov_model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 1024,
        }
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            self.sov_url + "/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=240.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def infer_tool_free_turn(self, sess: dict[str, Any], user_pcm16_16k: bytes, turn_seed: int) -> tuple[bytes, str]:
        del turn_seed
        b64_wav = base64.b64encode(pcm16_to_wav_bytes(user_pcm16_16k, 16000)).decode("ascii")
        dur_s = len(user_pcm16_16k) / 32000.0
        entry: dict[str, Any] = {"b64_wav": b64_wav, "dur_s": dur_s, "assistant_text": None}
        sess["turns"].append(entry)

        selected = sess["turns"]
        if sum(t["dur_s"] for t in selected) > self.MAX_RETENTION_AUDIO_SECONDS and len(selected) > 8:
            selected = selected[:4] + selected[-6:]

        msgs: list[dict[str, Any]] = [{"role": "system", "content": SOV_OFFICIAL_VOICE_PROMPT}]
        for t in selected:
            msgs.append(
                {
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": t["b64_wav"], "format": "wav"}}],
                }
            )
            if t.get("assistant_text") is not None:
                msgs.append({"role": "assistant", "content": str(t["assistant_text"])})

        res = self._chat_completion(msgs, tools=None)
        msg = res["choices"][0]["message"]
        reply_text = str(msg.get("content") or "").strip()
        entry["assistant_text"] = reply_text
        out_pcm = self._synthesize_voxtral(reply_text)
        return out_pcm, reply_text

    def infer_tool_augmented_turn(
        self, sess: dict[str, Any], turn_seed: int
    ) -> tuple[list[dict[str, Any]], bytes, str]:
        del turn_seed
        groups = sess["groups"]
        selected = groups
        if sum(g["dur_s"] for g in selected) > self.MAX_RETENTION_AUDIO_SECONDS and len(selected) > 8:
            selected = selected[:4] + selected[-6:]

        sys_text = sess["system_text"] or ""
        if SOV_OFFICIAL_VOICE_PROMPT not in sys_text:
            sys_text = (SOV_OFFICIAL_VOICE_PROMPT + "\n\n" + sys_text).strip()
        if sess["tools"] and sys_text:
            # Strip duplicated JSON tool schema array from Tool protocol when tools are passed natively via vLLM tools=...
            m_tp = re.search(r"(Tool protocol:\s*\n[^\n]*\n)\[\s*\n\s*\{.*?\n\]", sys_text, flags=re.DOTALL)
            if m_tp:
                sys_text = (
                    sys_text[: m_tp.start()]
                    + m_tp.group(1)
                    + "(Refer to the registered tool definitions.)"
                    + sys_text[m_tp.end() :]
                )
        msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]
        for g in selected:
            b64_wav = base64.b64encode(pcm16_to_wav_bytes(g["user_pcm16"], 16000)).decode("ascii")
            msgs.append(
                {
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": b64_wav, "format": "wav"}}],
                }
            )
            for st in g["steps"]:
                kind = st["kind"]
                if kind == "assistant_tool_calls":
                    tc_oai = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {
                                "name": c["function"]["name"],
                                "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)
                                if isinstance(c["function"]["arguments"], dict)
                                else str(c["function"]["arguments"]),
                            },
                        }
                        for c in st["tool_calls"]
                    ]
                    msgs.append({"role": "assistant", "content": st.get("text") or "", "tool_calls": tc_oai})
                elif kind == "tool_results":
                    for tr in st["results"]:
                        msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(tr["call_id"]),
                                "name": str(tr["name"]),
                                "content": str(tr["content"]),
                            }
                        )
                elif kind == "assistant_spoken":
                    msgs.append({"role": "assistant", "content": str(st["text"])})

        res = self._chat_completion(msgs, tools=sess["tools"] if sess["tools"] else None)
        msg = res["choices"][0]["message"]
        oai_calls = msg.get("tool_calls") or []
        parsed_calls: list[dict[str, Any]] = []
        for tc in oai_calls:
            fn = tc.get("function") or {}
            fname = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments", {})
            parse_err = None
            if isinstance(raw_args, str):
                try:
                    args_dict = json.loads(raw_args) if raw_args.strip() else {}
                except Exception as exc:
                    args_dict = {}
                    parse_err = f"invalid_arguments_json: {exc}"
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}
                parse_err = "arguments_must_be_object"
            if not isinstance(args_dict, dict):
                args_dict = {}
                parse_err = "arguments_must_be_object"
            parsed_calls.append(
                {
                    "id": str(tc.get("id") or ("tc_" + uuid.uuid4().hex[:12])),
                    "name": fname,
                    "arguments": args_dict,
                    "raw": json.dumps(tc, ensure_ascii=False)[:400],
                    "parse_error": parse_err if fname else "missing_tool_name",
                }
            )

        content_txt = str(msg.get("content") or "").strip()
        if not parsed_calls and content_txt:
            parsed_calls, content_txt = extract_unified_tool_calls(content_txt)

        if parsed_calls:
            return parsed_calls, b"", ""
        out_pcm = self._synthesize_voxtral(content_txt) if content_txt else b""
        return [], out_pcm, content_txt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sov-url", default="http://127.0.0.1:8101/v1")
    p.add_argument("--tts-url", default="http://127.0.0.1:8102/v1")
    p.add_argument("--voice", default="casual_female")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8256)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = SOVOmniEngine(sov_url=args.sov_url, tts_url=args.tts_url, voice=args.voice)
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
