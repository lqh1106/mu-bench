#!/usr/bin/env python3
"""Companion server for `adventists-ai/Sophon-Realtime-4B-E2E` (vLLM-Omni E2E).

- `tool_free`: Native full-duplex 200ms frame-synchronous streaming over `/v1/realtime` WebSocket,
  with logical-clock synchronization on `response.created` / `response.output_audio.delta` / `response.done`
  so faster-than-realtime logical ticks never truncate or zero-stutter active assistant speech.
- `tool_augmented`: Native Qwen/Hermes `<tool_call>` over `/v1/chat/completions` (`sophon_realtime.tools`).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.native._s3_companion_base import (  # noqa: E402
    BaseCompanionEngine,
    extract_unified_tool_calls,
    pcm16_to_f32,
    pcm16_to_wav_bytes,
    serve_companion,
    wav_bytes_to_pcm16_24k,
)

SOPHON_REPO = Path(os.environ.get("MUBENCH_SOPHON_REPO", ""))


class SophonRealtimeEngine(BaseCompanionEngine):
    MODEL_NAME = "sophon_realtime"
    QUANTUM_MS = 200
    DUPLEX_TF = True
    TOOL_AUGMENTED_SUPPORTED = True

    def __init__(self, *, vllm_url: str, repo_path: str) -> None:
        super().__init__()
        self.http_url = vllm_url.rstrip("/")
        self.ws_url = self.http_url.replace("http://", "ws://").replace("https://", "wss://") + "/v1/realtime"
        self.repo = Path(repo_path)
        sys_json = json.loads((self.repo / "e2e/config/system_prompt.json").read_text(encoding="utf-8"))
        self.sys_en = str(sys_json["en"])
        if str(self.repo / "e2e/plugin") not in sys.path:
            sys.path.insert(0, str(self.repo / "e2e/plugin"))
        from sophon_realtime import tools as sophon_tools
        self.sophon_tools = sophon_tools
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        t0 = time.time()
        with self._opener.open(self.http_url + "/v1/models", timeout=30.0) as r:
            self.vllm_model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
        self.load_seconds = round(time.time() - t0, 2)

    def default_system_prompt(self) -> str:
        return self.sys_en

    def init_duplex_state(self, session_id: str, seed: int) -> dict[str, Any]:
        del seed
        import websocket

        ws = websocket.create_connection(self.ws_url, timeout=30)
        ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "modalities": ["audio", "text"],
                        "input_audio_format": "pcm_f32le",
                        "output_audio_format": "pcm16",
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "silence_duration_ms": 500,
                            "min_speech_duration_ms": 250,
                            "prefix_padding_ms": 300,
                        },
                        "extra_body": {"auto_response": True, "language": "en"},
                        "instructions": self.sys_en,
                    },
                }
            )
        )
        lock = threading.Lock()
        cond = threading.Condition(lock)
        state: dict[str, Any] = {
            "ws": ws,
            "lock": lock,
            "cond": cond,
            "out_buf": bytearray(),
            "text_buf": [],
            "response_active": False,
            "had_speech": False,
            "post_speech_silence_ticks": 0,
            "closed": False,
        }

        def _reader() -> None:
            while not state["closed"]:
                try:
                    raw = ws.recv()
                    if not raw:
                        break
                    ev = json.loads(raw)
                    et = ev.get("type", "")
                    if et == "response.created":
                        with cond:
                            state["response_active"] = True
                            state["had_speech"] = False
                            state["post_speech_silence_ticks"] = 0
                            cond.notify_all()
                    elif et == "response.output_audio.delta":
                        delta = base64.b64decode(ev.get("delta") or "")
                        if delta:
                            with cond:
                                state["response_active"] = True
                                state["had_speech"] = False
                                state["out_buf"].extend(delta)
                                cond.notify_all()
                    elif et in ("response.done", "response.cancelled", "error"):
                        with cond:
                            state["response_active"] = False
                            cond.notify_all()
                    elif et.endswith(".delta") and ("transcript" in et or "text" in et):
                        dtxt = ev.get("delta") or ""
                        if dtxt:
                            with cond:
                                state["text_buf"].append(dtxt)
                    elif et == "input_audio_buffer.speech_started":
                        with cond:
                            state["out_buf"].clear()
                            state["response_active"] = False
                            cond.notify_all()
                except Exception:
                    break
            with cond:
                state["closed"] = True
                state["response_active"] = False
                cond.notify_all()

        t = threading.Thread(target=_reader, daemon=True, name=f"sophon_ws_{session_id[:8]}")
        t.start()
        state["reader"] = t
        return state

    def step_duplex_state(self, sess: dict[str, Any], pcm16_16k: bytes) -> tuple[bytes, str]:
        st = sess["duplex"]
        ws = st["ws"]
        cond: threading.Condition = st["cond"]
        wav_f32 = pcm16_to_f32(pcm16_16k)
        in_rms = float(np.sqrt(np.mean(wav_f32 * wav_f32))) if wav_f32.size else 0.0

        for off in range(0, len(wav_f32), 1600):
            seg = np.ascontiguousarray(wav_f32[off : off + 1600]).astype("<f4")
            ws.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(seg.tobytes()).decode("ascii"),
                        "format": "pcm_f32le",
                        "sample_rate_hz": 16000,
                    }
                )
            )

        with cond:
            if in_rms >= 0.012:
                st["had_speech"] = True
                st["post_speech_silence_ticks"] = 0
            elif st["had_speech"] and not st["response_active"]:
                st["post_speech_silence_ticks"] += 1

            # Synchronize logical clock with active synthesis or post-speech turn endpointing
            if in_rms < 0.015 and not st["closed"]:
                if st["response_active"] and len(st["out_buf"]) < 9600:
                    cond.wait_for(
                        lambda: len(st["out_buf"]) >= 9600 or not st["response_active"] or st["closed"],
                        timeout=12.0,
                    )
                elif st["had_speech"] and 1 <= st["post_speech_silence_ticks"] <= 11 and len(st["out_buf"]) == 0:
                    cond.wait_for(
                        lambda: st["response_active"] or len(st["out_buf"]) > 0 or st["closed"],
                        timeout=0.18,
                    )
                    if st["post_speech_silence_ticks"] >= 11 and not st["response_active"]:
                        st["had_speech"] = False
                        st["post_speech_silence_ticks"] = 0
                else:
                    cond.wait(timeout=0.002)

            n_take = min(9600, len(st["out_buf"]))
            if n_take > 0:
                out = bytes(st["out_buf"][:n_take])
                del st["out_buf"][:n_take]
            else:
                out = b""
            txt = "".join(st["text_buf"]).strip()
            st["text_buf"].clear()

        if len(out) < 9600:
            out = out + b"\x00" * (9600 - len(out))
        return out, txt

    def cleanup_duplex_state(self, sess: dict[str, Any]) -> None:
        st = sess.get("duplex")
        if not st:
            return
        with st["cond"]:
            st["closed"] = True
            st["cond"].notify_all()
        try:
            st["ws"].close()
        except Exception:
            pass

    def infer_tool_augmented_turn(
        self, sess: dict[str, Any], turn_seed: int
    ) -> tuple[list[dict[str, Any]], bytes, str]:
        del turn_seed
        groups = sess["groups"]
        total_dur = sum(g["dur_s"] for g in groups)
        selected = groups
        if total_dur > self.MAX_RETENTION_AUDIO_SECONDS and len(groups) > 8:
            selected = groups[:4] + groups[-6:]

        sys_content = self.sys_en + "\n\n" + self.sophon_tools.SYS_TOOL["en"]
        if sess["system_text"] and sess["system_text"] != self.sys_en:
            extra_sys = sess["system_text"].replace(self.sys_en, "").strip()
            if extra_sys:
                sys_content = sys_content + "\n\n" + extra_sys

        raw_msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_content}]
        for g in selected:
            b64_wav = base64.b64encode(pcm16_to_wav_bytes(g["user_pcm16"], 16000)).decode("ascii")
            raw_msgs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "<|audio|>"},
                        {"type": "input_audio", "input_audio": {"data": b64_wav, "format": "wav"}},
                    ],
                }
            )
            for st in g["steps"]:
                kind = st["kind"]
                if kind == "assistant_tool_calls":
                    raw_msgs.append({"role": "assistant", "content": st.get("text") or "", "tool_calls": st["tool_calls"]})
                elif kind == "tool_results":
                    for tr in st["results"]:
                        raw_msgs.append({"role": "tool", "content": str(tr["content"])})
                elif kind == "assistant_spoken":
                    raw_msgs.append({"role": "assistant", "content": str(st["text"])})

        norm_tools = self.sophon_tools.normalize_tools(sess["tools"])
        flat_msgs = self.sophon_tools.flatten(raw_msgs, norm_tools) if norm_tools else raw_msgs
        body = {
            "model": self.vllm_model_id,
            "stream": True,
            "modalities": ["text", "audio"],
            "language": "en",
            "max_tokens": 768,
            "temperature": 0.7,
            "top_p": 0.9,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": flat_msgs,
        }
        req = urllib.request.Request(
            self.http_url + "/v1/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        full_text = ""
        pcm_parts: list[bytes] = []
        with self._opener.open(req, timeout=240.0) as r:
            for raw_line in r:
                s = raw_line.decode("utf-8", errors="replace").strip()
                if not s.startswith("data:") or s[5:].strip() == "[DONE]":
                    continue
                d = json.loads(s[5:])
                for ch in d.get("choices", []):
                    c = (ch.get("delta") or {}).get("content")
                    if not c:
                        continue
                    if d.get("modality") == "audio":
                        pcm_parts.append(wav_bytes_to_pcm16_24k(base64.b64decode(c)))
                    else:
                        full_text += c

        parsed_calls, clean_spoken = extract_unified_tool_calls(full_text)
        clean_spoken = self.sophon_tools.cut_tool(clean_spoken, final=True).strip()
        if parsed_calls:
            return parsed_calls, b"", ""
        return [], b"".join(pcm_parts), clean_spoken


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vllm-url", default="http://127.0.0.1:8100")
    p.add_argument("--repo-path", default=str(SOPHON_REPO))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8251)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    engine = SophonRealtimeEngine(vllm_url=args.vllm_url, repo_path=args.repo_path)
    serve_companion(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
