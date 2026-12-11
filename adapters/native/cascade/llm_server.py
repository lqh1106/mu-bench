#!/usr/bin/env python3
"""OpenAI-compatible local inference server for Qwen/Qwen3-8B (8.19B).

Supports both standard spoken-text chat (``tool_free``) and native Qwen3
Hermes/XML function calling (``tool_augmented`` via ``tools`` parameter ->
``<tool_call>{...}</tool_call>`` parsed into OpenAI ``tool_calls``).
Uses ``enable_thinking=False`` by default for low-latency real-time dialogue.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def normalize_messages_for_qwen3(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure assistant tool_calls[*].function.arguments are dicts so Qwen3's Jinja template serializes valid JSON."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        m = dict(msg)
        role = m.get("role", "user")
        if m.get("content") is None:
            m["content"] = ""
        if role == "assistant" and m.get("tool_calls"):
            norm_calls = []
            for tc in m["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                tc_copy["function"] = fn
                norm_calls.append(tc_copy)
            m["tool_calls"] = norm_calls
        cleaned.append(m)
    return cleaned


def parse_qwen3_output(raw_text: str) -> tuple[str | None, list[dict[str, Any]]]:
    """Parse Qwen3 raw completion into (spoken_content, openai_tool_calls)."""
    text = THINK_RE.sub("", raw_text or "").strip()
    tool_calls: list[dict[str, Any]] = []
    for match in TOOL_CALL_RE.finditer(text):
        inner = match.group(1).strip()
        try:
            obj = json.loads(inner)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            continue
        args = obj.get("arguments", {})
        if not isinstance(args, str):
            args = json.dumps(args if isinstance(args, dict) else {}, ensure_ascii=False)
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": obj["name"], "arguments": args},
            }
        )
    remaining = TOOL_CALL_RE.sub("", text).strip()
    if tool_calls:
        return (remaining or None), tool_calls
    return remaining, []


class Qwen3LocalEngine:
    def __init__(self, model_path: Path, model_name: str = "Qwen3-8B"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path.resolve()
        self.model_name = model_name
        self._lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), trust_remote_code=True)
        attn_impl = "sdpa"
        try:
            import flash_attn  # noqa: F401

            attn_impl = "flash_attention_2"
        except ImportError:
            pass
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )
        self.model.eval()

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        import torch

        messages = normalize_messages_for_qwen3(payload.get("messages") or [])
        tools = payload.get("tools") or None
        max_tokens = min(int(payload.get("max_tokens", 256)), 1024)
        temperature = float(payload.get("temperature", 0.2))
        enable_thinking = bool(payload.get("enable_thinking", False))

        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        with self._lock, torch.inference_mode():
            inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
            input_len = int(inputs["input_ids"].shape[-1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if temperature <= 1e-4:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
            out_ids = self.model.generate(**inputs, **gen_kwargs)
            new_ids = out_ids[0, input_len:]
            raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

        content, tool_calls = parse_qwen3_output(raw_text)
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        finish_reason = "stop"
        if tool_calls:
            msg["tool_calls"] = tool_calls
            finish_reason = "tool_calls"
        return {
            "id": f"chatcmpl_{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": input_len,
                "completion_tokens": int(len(new_ids)),
                "total_tokens": input_len + int(len(new_ids)),
            },
        }


def build_server(engine: Qwen3LocalEngine, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/v1/models"):
                self._json(200, {"ok": True, "model": engine.model_name})
            else:
                self._json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self._json(404, {"ok": False, "error": "not_found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n))
                res = engine.chat_completion(payload)
                self._json(200, res)
            except Exception as exc:  # noqa: BLE001
                self._json(500, {"ok": False, "error_type": type(exc).__name__, "error": str(exc)})

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--model-name", default="Qwen3-8B")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=19018)
    args = p.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    engine = Qwen3LocalEngine(args.model_path, args.model_name)
    srv = build_server(engine, args.host, args.port)
    print(json.dumps({"event": "cascade_llm_ready", "model": args.model_name, "port": args.port}), flush=True)
    srv.serve_forever(poll_interval=0.25)


if __name__ == "__main__":
    main()
