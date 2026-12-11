#!/usr/bin/env python3
"""Shared HTTP & logical-time companion base for S3 public open-weight models.

Provides:
- Thread-safe HTTP server (`/health`, `/open_session`, `/close_session`,
  `/truncate_last_assistant`, `/generate_turn`, `/step_duplex`, `/step_tick`)
- CPU Silero ONNX streaming VAD (`_CompanionSileroVAD`)
- Causal 200ms `step_tick` playout queue + 400ms acoustic barge-in truncation
  for `tool_augmented` tracks
- Unified parser for official `<tool_call>{...}</tool_call>`, LFM3 XML
  `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`,
  and Step-Audio-2 `<|CALL_START|>...<|CALL_END|>` function calls
- Zero-GPFS audio utilities (PCM16 <-> float32, WAV bytes in RAM, resampling)
"""
from __future__ import annotations

import base64
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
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
import wave

import numpy as np

import abc as _abc
import sys as _sys, types as _types

import importlib.machinery as _imach

class _DummyMeta(_abc.ABCMeta):
    def __getattr__(cls, item: str):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        return cls

class _DummyType(metaclass=_DummyMeta):
    def __init__(self, *a, **k):
        pass
    def __class_getitem__(cls, item):
        return cls
    def __call__(self, *a, **k):
        if len(a) == 1 and not k and callable(a[0]):
            return a[0]
        return self
    def __getattr__(self, item: str):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        return _DummyType

class _AnyAttrStubModule(_types.ModuleType):
    def __getattr__(self, item: str):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        cls_name = item if item.isidentifier() else "_StubAttr"
        sub = _DummyMeta(cls_name, (_DummyType,), {})
        setattr(self, item, sub)
        return sub

def _make_stub_mod(name: str, **attrs):
    m = _AnyAttrStubModule(name)
    m.__spec__ = _imach.ModuleSpec(name, None)
    m.__version__ = "15.0.0"
    m.__all__ = []
    for k, v in attrs.items():
        setattr(m, k, v)
    return m

class _FallbackStubFinderLoader:
    def find_spec(self, fullname, path, target=None):
        if any(fullname == p or fullname.startswith(p + ".") for p in ("matplotlib", "pyarrow", "pyworld", "datasets", "tensorboard", "whisper", "gradio")):
            return _imach.ModuleSpec(fullname, self, is_package=True)
        return None
    def create_module(self, spec):
        m = _make_stub_mod(spec.name)
        m.__path__ = []
        return m
    def exec_module(self, module):
        pass

_sys.meta_path.append(_FallbackStubFinderLoader())

for _mod in ("modelscope", "gdown", "wget"):
    if _mod not in _sys.modules:
        _sys.modules[_mod] = _make_stub_mod(
            _mod, snapshot_download=lambda *a, **k: "", download=lambda *a, **k: ""
        )


try:
    import ruamel.yaml as _ryaml
    for _cls_name in ("Loader", "SafeLoader", "RoundTripLoader", "BaseLoader"):
        _c = getattr(_ryaml, _cls_name, None)
        if _c is not None and not hasattr(_c, "max_depth"):
            _c.max_depth = None
    import hyperpyyaml.core as _hpy
    for _attr in dir(_hpy):
        _obj = getattr(_hpy, _attr, None)
        if isinstance(_obj, type) and not hasattr(_obj, "max_depth"):
            _obj.max_depth = None
except Exception:
    pass


try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

_THINK_BLOCK_RE = re.compile(r"(?:<think>.*?</think>|<\|THINK_START\|>.*?<\|THINK_END\|>)", flags=re.DOTALL)
_JSON_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)
_STEP_CALL_RE = re.compile(r"<\|CALL_START\|>\s*(.*?)\s*<\|CALL_END\|>", flags=re.DOTALL)
_LFM3_FUNC_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", flags=re.DOTALL)
_LFM3_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", flags=re.DOTALL)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def pcm16_to_f32(pcm16: bytes) -> np.ndarray:
    if not pcm16:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0


def f32_to_pcm16(waveform: np.ndarray) -> bytes:
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def resample_f32(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size == 0 or orig_sr == target_sr:
        return arr
    try:
        from scipy.signal import resample_poly
        import math
        g = math.gcd(int(orig_sr), int(target_sr))
        out = resample_poly(arr, int(target_sr) // g, int(orig_sr) // g)
        return np.asarray(out, dtype=np.float32)
    except Exception:
        n_out = max(1, round(arr.size * float(target_sr) / float(orig_sr)))
        x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def pcm16_to_wav_bytes(pcm16: bytes, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16)
    return buf.getvalue()


def wav_bytes_to_pcm16_24k(wav_bytes: bytes) -> bytes:
    if not wav_bytes:
        return b""
    import soundfile as sf
    arr, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    mono = arr.mean(axis=1)
    mono24 = resample_f32(mono, int(sr), 24000)
    return f32_to_pcm16(mono24)


def truncate_text_by_fraction(text: str, frac: float) -> str:
    words = (text or "").split()
    if not words:
        return ""
    frac = max(0.0, min(1.0, frac))
    if frac >= 0.98:
        return text
    keep = max(1, round(len(words) * frac))
    return " ".join(words[:keep])


def gpu_stats() -> dict[str, Any]:
    if torch is None or not torch.cuda.is_available():
        return {"cuda_available": False}
    dev = torch.cuda.current_device()
    return {
        "cuda_available": True,
        "cuda_device": int(dev),
        "gpu_memory_allocated_bytes": int(torch.cuda.memory_allocated(dev)),
        "gpu_memory_reserved_bytes": int(torch.cuda.memory_reserved(dev)),
    }


def resolve_silero_onnx_path() -> str:
    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Streaming turn segmentation requires silero_vad package")
    model = Path(next(iter(spec.submodule_search_locations))) / "data/silero_vad.onnx"
    if not model.is_file():
        raise FileNotFoundError(f"Silero VAD ONNX model missing: {model}")
    return str(model)


class CompanionSileroVAD:
    """Per-session stateful 16kHz Silero ONNX VAD on CPU."""

    def __init__(self, onnx_path: str | None = None) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            onnx_path or resolve_silero_onnx_path(),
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
        # Maintain a continuous 512-sample streaming buffer across 200ms (3200-sample) ticks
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


def _parse_json_tool_body(body: str) -> dict[str, Any]:
    cid = "tc_" + uuid.uuid4().hex[:12]
    txt = body.strip()
    if txt.startswith("```"):
        txt = "\n".join(ln for ln in txt.splitlines() if not ln.strip().startswith("```")).strip()
    # Handle Step-Audio-2 3-line body (`function\n<tool_name>\n<args_json>`) inside either `<|CALL_START|>` or `<tool_call>`
    if txt.startswith("function") and "{" in txt:
        prefix = txt[len("function") : txt.find("{")].strip()
        json_part = txt[txt.find("{") :].strip()
        if prefix and all(ch.isalnum() or ch in "_-." for ch in prefix):
            args_obj = None
            try:
                args_obj = json.loads(json_part)
            except Exception:
                i0, j0 = json_part.find("{"), json_part.rfind("}")
                if i0 >= 0 and j0 > i0:
                    try:
                        args_obj = json.loads(json_part[i0 : j0 + 1])
                    except Exception:
                        args_obj = None
            if isinstance(args_obj, dict) and not ("name" in args_obj and ("arguments" in args_obj or "parameters" in args_obj)):
                return {"id": cid, "name": prefix, "arguments": args_obj, "raw": body[:400], "parse_error": None}
        txt = json_part
    obj = None
    try:
        obj = json.loads(txt)
    except Exception:
        i, j = txt.find("{"), txt.rfind("}")
        if i >= 0 and j > i:
            try:
                obj = json.loads(txt[i : j + 1])
            except Exception as exc:
                return {"id": cid, "name": "", "arguments": {}, "raw": body[:400], "parse_error": f"invalid_json: {exc}"}
        else:
            return {"id": cid, "name": "", "arguments": {}, "raw": body[:400], "parse_error": "invalid_json"}
    if not isinstance(obj, dict):
        return {"id": cid, "name": "", "arguments": {}, "raw": body[:400], "parse_error": "tool_call_must_be_object"}
    fn_obj = obj.get("function") if isinstance(obj.get("function"), dict) else obj
    name = fn_obj.get("name")
    args = fn_obj.get("arguments", fn_obj.get("parameters", {}))
    if not isinstance(name, str) or not name.strip():
        return {"id": cid, "name": "", "arguments": {}, "raw": body[:400], "parse_error": "missing_tool_name"}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception as exc:
            return {"id": cid, "name": name.strip(), "arguments": {}, "raw": body[:400], "parse_error": f"invalid_arguments_json: {exc}"}
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {"id": cid, "name": name.strip(), "arguments": {}, "raw": body[:400], "parse_error": "arguments_must_be_object"}
    return {"id": cid, "name": name.strip(), "arguments": args, "raw": body[:400], "parse_error": None}


def extract_unified_tool_calls(raw_text: str) -> tuple[list[dict[str, Any]], str]:
    """Extract tool calls across Qwen/Hermes `<tool_call>{...}</tool_call>`,
    LFM3 `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`,
    and Step-Audio-2 `<|CALL_START|>...<|CALL_END|>`.
    """
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    for end_tag in ("</think>", "<|THINK_END|>"):
        if end_tag in cleaned:
            cleaned = cleaned.split(end_tag)[-1].strip()

    # 1. LFM3 XML `<function=...>` format
    lfm_matches = list(_LFM3_FUNC_RE.finditer(cleaned))
    if lfm_matches:
        parsed: list[dict[str, Any]] = []
        for m in lfm_matches:
            fname = m.group(1).strip()
            fbody = m.group(2)
            args: dict[str, Any] = {}
            for pkey, pval in _LFM3_PARAM_RE.findall(fbody):
                k = pkey.strip()
                v = pval.strip()
                try:
                    args[k] = json.loads(v)
                except Exception:
                    args[k] = v
            parsed.append({"id": "tc_" + uuid.uuid4().hex[:12], "name": fname, "arguments": args, "raw": m.group(0)[:400], "parse_error": None})
        spoken = _LFM3_FUNC_RE.sub("", cleaned).strip()
        return parsed, spoken

    # 2. Step-Audio-2 `<|CALL_START|>...<|CALL_END|>`
    # Supports BOTH official 3-line format `function\n<tool_name>\n<args_json>` and `function\n{"name": ..., "arguments": ...}`
    step_matches = list(_STEP_CALL_RE.finditer(cleaned))
    if step_matches:
        parsed = []
        for m in step_matches:
            body = m.group(1).strip()
            if body.startswith("function") and "{" in body:
                prefix = body[len("function") : body.find("{")].strip()
                json_part = body[body.find("{") :].strip()
                if prefix and all(ch.isalnum() or ch in "_-." for ch in prefix):
                    args_obj = None
                    try:
                        args_obj = json.loads(json_part)
                    except Exception:
                        i, j = json_part.find("{"), json_part.rfind("}")
                        if i >= 0 and j > i:
                            try:
                                args_obj = json.loads(json_part[i : j + 1])
                            except Exception:
                                args_obj = None
                    if isinstance(args_obj, dict) and not ("name" in args_obj and ("arguments" in args_obj or "parameters" in args_obj)):
                        parsed.append(
                            {
                                "id": "tc_" + uuid.uuid4().hex[:12],
                                "name": prefix,
                                "arguments": args_obj,
                                "raw": m.group(0)[:400],
                                "parse_error": None,
                            }
                        )
                        continue
                body = json_part
            parsed.append(_parse_json_tool_body(body))
        spoken = _STEP_CALL_RE.sub("", cleaned).strip()
        return parsed, spoken

    # 3. Qwen / Hermes / Fun-Audio-Chat `<tool_call>{...}</tool_call>`
    json_matches = list(_JSON_TOOL_CALL_RE.finditer(cleaned))
    if json_matches:
        parsed = [_parse_json_tool_body(m.group(1)) for m in json_matches]
        spoken = _JSON_TOOL_CALL_RE.sub("", cleaned).strip()
        return parsed, spoken

    if "<tool_call>" in cleaned:
        prefix, tail = cleaned.split("<tool_call>", 1)
        body = tail.replace("</tool_call>", "").strip()
        if body:
            return [_parse_json_tool_body(body)], prefix.strip()

    return [], cleaned


class BaseCompanionEngine:
    MODEL_NAME = "unknown"
    INPUT_SR = 16000
    OUTPUT_SR = 24000
    QUANTUM_MS = 200
    OUTPUT_BYTES_PER_TICK = 9600  # 200ms @ 24kHz PCM16
    MAX_RETENTION_AUDIO_SECONDS = 360.0
    MAX_TOOL_ROUNDS_PER_TURN = 8
    TOOL_AUGMENTED_SUPPORTED = False
    DUPLEX_TF = False

    def __init__(self) -> None:
        self.gpu_lock = threading.Lock()
        self.sessions_lock = threading.Lock()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.load_seconds = 0.0
        self._silero_onnx_path: str | None = None
        if self.TOOL_AUGMENTED_SUPPORTED:
            self._silero_onnx_path = resolve_silero_onnx_path()

    def default_system_prompt(self) -> str:
        return ""

    # --- Hooks for Full-Duplex subclasses (`DUPLEX_TF = True`) ---
    def init_duplex_state(self, session_id: str, seed: int) -> dict[str, Any]:
        raise NotImplementedError

    def step_duplex_state(self, sess: dict[str, Any], pcm16_16k: bytes) -> tuple[bytes, str]:
        raise NotImplementedError

    def cleanup_duplex_state(self, sess: dict[str, Any]) -> None:
        pass

    # --- Hooks for Turn-Based subclasses ---
    def infer_tool_free_turn(self, sess: dict[str, Any], user_pcm16_16k: bytes, turn_seed: int) -> tuple[bytes, str]:
        """Given session & new 16kHz PCM16 user utterance, return (pcm16_24k, assistant_text)."""
        raise NotImplementedError

    def infer_tool_augmented_turn(
        self, sess: dict[str, Any], turn_seed: int
    ) -> tuple[list[dict[str, Any]], bytes, str]:
        """Given session['groups'], session['tools'], session['system_text'],
        return (parsed_tool_calls, pcm16_24k_if_spoken, spoken_text).
        """
        raise NotImplementedError

    # --- Session lifecycle ---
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
        if is_tool and not self.TOOL_AUGMENTED_SUPPORTED:
            raise RuntimeError(f"{self.MODEL_NAME} does not support tool_augmented mode")

        base_sys = self.default_system_prompt()
        sys_txt = base_sys
        if is_tool and system_prompt and system_prompt.strip():
            sys_txt = (base_sys + "\n\n" + system_prompt.strip()).strip() if base_sys else system_prompt.strip()

        vad = CompanionSileroVAD(self._silero_onnx_path) if is_tool else None
        sess_dir = Path(f"/tmp/companion_sessions/{self.MODEL_NAME}/{session_id}")
        sess_dir.mkdir(parents=True, exist_ok=True)

        sess: dict[str, Any] = {
            "session_id": session_id,
            "lock": threading.Lock(),
            "seed": int(seed),
            "mode": "tool_augmented" if is_tool else "tool_free",
            "tools": list(tools or []),
            "system_text": sys_txt,
            "sess_dir": sess_dir,
            "turns": [],
            "groups": [],
            "vad": vad,
            "logical_ms": 0,
            "pre_roll": deque(maxlen=1),
            "in_speech": False,
            "utterance_frames": [],
            "silence_streak": 0,
            "barge_in_streak": 0,
            "user_barge_streak": 0,
            "last_tick_played_audio": False,
            "playout_buffer": bytearray(),
            "turn_total_bytes": 0,
            "turn_played_bytes": 0,
            "tool_chain_depth": 0,
            "extra": {},
        }
        if not is_tool and self.DUPLEX_TF:
            sess["duplex"] = self.init_duplex_state(session_id, int(seed))

        with self.sessions_lock:
            old = self.sessions.pop(session_id, None)
            self.sessions[session_id] = sess
        if old is not None:
            self._cleanup_sess(old)

        return {"ok": True, "session_id": session_id, "mode": sess["mode"], **gpu_stats()}

    def _cleanup_sess(self, sess: dict[str, Any]) -> None:
        if "duplex" in sess:
            try:
                self.cleanup_duplex_state(sess)
            except Exception:
                pass
        sdir = sess.get("sess_dir")
        if isinstance(sdir, Path) and sdir.exists():
            import shutil
            shutil.rmtree(sdir, ignore_errors=True)

    def close_session(self, *, session_id: str) -> dict[str, Any]:
        with self.sessions_lock:
            sess = self.sessions.pop(session_id, None)
        if sess is not None:
            self._cleanup_sess(sess)
        return {"ok": True, "session_id": session_id, **gpu_stats()}

    def _truncate_session_spoken_locked(self, sess: dict[str, Any], played_fraction: float) -> str:
        if sess.get("mode") == "tool_augmented":
            for grp in reversed(sess["groups"]):
                for st in reversed(grp["steps"]):
                    if st.get("kind") == "assistant_spoken" and st.get("text"):
                        trunc = truncate_text_by_fraction(str(st["text"]), float(played_fraction))
                        st["text"] = trunc
                        return trunc
            return ""
        turns = sess["turns"]
        if not turns or not turns[-1].get("assistant_text"):
            return ""
        trunc = truncate_text_by_fraction(str(turns[-1]["assistant_text"]), float(played_fraction))
        turns[-1]["assistant_text"] = trunc
        return trunc

    def truncate_last_assistant(self, *, session_id: str, played_fraction: float) -> dict[str, Any]:
        with self.sessions_lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                return {"ok": True, "truncated_text": ""}
            slock = sess["lock"]
        with slock:
            trunc = self._truncate_session_spoken_locked(sess, played_fraction)
            return {"ok": True, "truncated_text": trunc}

    def step_duplex(self, *, session_id: str, pcm16: bytes) -> dict[str, Any]:
        with self.sessions_lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                raise RuntimeError(f"Unknown session_id in step_duplex: {session_id}")
            slock = sess["lock"]
        with slock:
            out_pcm16, text = self.step_duplex_state(sess, pcm16)
            return {
                "ok": True,
                "pcm16_b64": base64.b64encode(out_pcm16).decode("ascii") if out_pcm16 else "",
                "text": text,
            }

    def generate_turn(self, *, session_id: str, pcm16: bytes, turn_seed: int) -> dict[str, Any]:
        with self.sessions_lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                raise RuntimeError(f"Unknown session_id in generate_turn: {session_id}")
            slock = sess["lock"]
        t0 = time.time()
        with slock:
            out_pcm16, reply_text = self.infer_tool_free_turn(sess, pcm16, int(turn_seed))
        dur_out_ms = round(len(out_pcm16) * 1000 / (self.OUTPUT_SR * 2))
        return {
            "ok": True,
            "pcm16_b64": base64.b64encode(out_pcm16).decode("ascii") if out_pcm16 else "",
            "text": reply_text,
            "duration_ms": dur_out_ms,
            "infer_seconds": round(time.time() - t0, 3),
            **gpu_stats(),
        }

    def _run_ta_step_locked(self, sess: dict[str, Any], turn_seed: int) -> dict[str, Any]:
        t0 = time.time()
        chain_depth = int(sess.get("tool_chain_depth", 0))
        parsed_calls, out_pcm16, clean_spoken = self.infer_tool_augmented_turn(sess, int(turn_seed))
        if parsed_calls and chain_depth < self.MAX_TOOL_ROUNDS_PER_TURN:
            is_tool_step = True
            out_pcm16 = b""
        else:
            is_tool_step = False
            parsed_calls = []

        superseded = False
        if sess["groups"]:
            if is_tool_step:
                sess["tool_chain_depth"] = chain_depth + 1
                step_entry: dict[str, Any] = {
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
                if parsed_calls and parsed_calls[0].get("step_tokens"):
                    step_entry["step_tokens"] = parsed_calls[0]["step_tokens"]
                sess["groups"][-1]["steps"].append(step_entry)
            else:
                sess["tool_chain_depth"] = 0
                sess["groups"][-1]["steps"].append({"kind": "assistant_spoken", "text": clean_spoken})
                if out_pcm16:
                    superseded = len(sess["playout_buffer"]) > 0
                    need_gap = superseded or bool(sess.get("last_tick_played_audio", False))
                    sess["playout_buffer"].clear()
                    if need_gap:
                        # Insert 1 silent tick (200ms @ 24kHz PCM16, rms=0 <= 80) so the runner
                        # closes any active prior assistant_turn cleanly before starting this turn.
                        sess["playout_buffer"].extend(b"\x00" * self.OUTPUT_BYTES_PER_TICK)
                    sess["playout_buffer"].extend(out_pcm16)
                    sess["turn_total_bytes"] = len(out_pcm16)
                    sess["turn_played_bytes"] = -self.OUTPUT_BYTES_PER_TICK if need_gap else 0

        return {
            "tool_calls": parsed_calls if is_tool_step else [],
            "duration_ms": round(len(out_pcm16) * 1000 / (self.OUTPUT_SR * 2)),
            "infer_seconds": round(time.time() - t0, 3),
            "superseded": superseded,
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
        with self.sessions_lock:
            sess = self.sessions.get(session_id)
            if sess is None or sess.get("mode") != "tool_augmented":
                raise RuntimeError(f"Unknown or non-tool session_id in step_tick: {session_id}")
            slock = sess["lock"]

        with slock:
            events: list[dict[str, Any]] = []
            tool_calls_out: list[dict[str, Any]] = []
            was_truncated = False
            truncated_bytes = 0

            # 1. Submit completed tool results
            if tool_results:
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
                res_tr = self._run_ta_step_locked(sess, sess["seed"] + sess["logical_ms"] + 1)
                if res_tr.get("superseded"):
                    events.append(
                        {
                            "type": "audio_interrupt",
                            "reason": f"{self.MODEL_NAME}_new_turn_supersedes",
                            "logical_ms": sess["logical_ms"],
                        }
                    )
                if res_tr.get("tool_calls"):
                    tool_calls_out.extend(res_tr["tool_calls"])
                    events.append({"type": f"{self.MODEL_NAME}_tool_step", "logical_ms": sess["logical_ms"]})
                else:
                    events.append({"type": f"{self.MODEL_NAME}_turn_completed", "logical_ms": sess["logical_ms"]})

            # 2. Causal 200ms Silero VAD + 400ms acoustic barge-in
            waveform = pcm16_to_f32(pcm16)
            sess["logical_ms"] += 200
            rms = float(np.sqrt(np.mean(waveform**2))) if waveform.size else 0.0
            prob = sess["vad"].step_probability(waveform)

            user_barge_voiced = prob >= barge_in_prob_thresh and rms >= barge_in_rms_thresh
            if user_barge_voiced:
                sess["user_barge_streak"] = int(sess.get("user_barge_streak", 0)) + 1
            else:
                sess["user_barge_streak"] = 0

            if len(sess["playout_buffer"]) > 0 and user_barge_voiced:
                sess["barge_in_streak"] = max(int(sess.get("barge_in_streak", 0)) + 1, int(sess["user_barge_streak"]))
                if sess["barge_in_streak"] >= barge_in_frames_required:
                    truncated_bytes = len(sess["playout_buffer"])
                    total_b = max(1, int(sess.get("turn_total_bytes", truncated_bytes)))
                    played_b = max(0, min(total_b, int(sess.get("turn_played_bytes", 0))))
                    frac = played_b / float(total_b)
                    sess["playout_buffer"].clear()
                    was_truncated = True
                    trunc_txt = self._truncate_session_spoken_locked(sess, frac)
                    events.append(
                        {
                            "type": "audio_interrupt",
                            "reason": f"{self.MODEL_NAME}_vad_barge_in",
                            "logical_ms": sess["logical_ms"],
                            "played_fraction": round(frac, 4),
                            "truncated_text": trunc_txt,
                        }
                    )
                    sess["barge_in_streak"] = 0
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
                if len(sess["utterance_frames"]) >= max_utterance_frames and not tool_busy and not tool_calls_out:
                    should_flush = True
            else:
                if sess["in_speech"]:
                    sess["utterance_frames"].append(pcm16)
                    sess["silence_streak"] += 1
                    if sess["silence_streak"] >= endpoint_silence_frames and not tool_busy and not tool_calls_out:
                        should_flush = True
                else:
                    sess["pre_roll"].append(pcm16)

            if should_flush:
                utt_pcm = b"".join(sess["utterance_frames"])
                sess["utterance_frames"].clear()
                sess["in_speech"] = False
                sess["silence_streak"] = 0
                if len(utt_pcm) >= 3200:
                    wav_arr = pcm16_to_f32(utt_pcm)
                    utt_idx = len(sess["groups"])
                    wav_path = sess["sess_dir"] / f"ta_user_{utt_idx:04d}.wav"
                    wav_path.write_bytes(pcm16_to_wav_bytes(utt_pcm, 16000))
                    sess["groups"].append(
                        {
                            "user_pcm16": utt_pcm,
                            "user_audio": wav_arr,
                            "user_wav_path": str(wav_path),
                            "dur_s": len(wav_arr) / 16000.0,
                            "steps": [],
                        }
                    )
                    sess["tool_chain_depth"] = 0
                    res_u = self._run_ta_step_locked(sess, sess["seed"] + sess["logical_ms"])
                    if res_u.get("superseded"):
                        events.append(
                            {
                                "type": "audio_interrupt",
                                "reason": f"{self.MODEL_NAME}_new_turn_supersedes",
                                "logical_ms": sess["logical_ms"],
                            }
                        )
                    if res_u.get("tool_calls"):
                        tool_calls_out.extend(res_u["tool_calls"])
                        events.append({"type": f"{self.MODEL_NAME}_tool_step", "logical_ms": sess["logical_ms"]})
                    else:
                        events.append({"type": f"{self.MODEL_NAME}_turn_completed", "logical_ms": sess["logical_ms"]})

            # 3. Drain 200ms (9600 bytes @ 24kHz PCM16)
            buf = sess["playout_buffer"]
            n_take = min(self.OUTPUT_BYTES_PER_TICK, len(buf))
            if n_take > 0:
                chunk = bytes(buf[:n_take])
                del buf[:n_take]
                sess["turn_played_bytes"] = int(sess.get("turn_played_bytes", 0)) + n_take
            else:
                chunk = b""
            if len(chunk) < self.OUTPUT_BYTES_PER_TICK:
                chunk = chunk + b"\x00" * (self.OUTPUT_BYTES_PER_TICK - len(chunk))

            chunk_arr = np.frombuffer(chunk, dtype=np.int16)
            chunk_rms = float(np.sqrt(np.mean(chunk_arr.astype(np.float64) ** 2))) if chunk_arr.size else 0.0
            sess["last_tick_played_audio"] = chunk_rms > 80.0

            return {
                "ok": True,
                "played_pcm16_b64": base64.b64encode(chunk).decode("ascii"),
                "tool_calls": tool_calls_out,
                "events": events,
                "in_speech": bool(sess["in_speech"]),
                "unplayed_bytes": len(sess["playout_buffer"]),
                "was_truncated": was_truncated,
                "truncated_bytes": truncated_bytes,
            }


def serve_companion(engine: BaseCompanionEngine, host: str = "127.0.0.1", port: int = 8250) -> None:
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
                        "model": engine.MODEL_NAME,
                        "duplex_tf": engine.DUPLEX_TF,
                        "tool_augmented_supported": engine.TOOL_AUGMENTED_SUPPORTED,
                        "load_seconds": engine.load_seconds,
                        "active_sessions": len(engine.sessions),
                        "cuda_oom_detected": bool(getattr(engine, "_cuda_oom_detected", False)),
                        "oom_count": int(getattr(engine, "_oom_count", 0)),
                        "last_error_type": getattr(engine, "_last_error_type", None),
                        "last_error": getattr(engine, "_last_error", None),
                        "last_actor_exit_code": None,
                        **gpu_stats(),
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
                elif self.path == "/step_duplex":
                    pcm = base64.b64decode(body["pcm16_b64"])
                    res = engine.step_duplex(session_id=str(body["session_id"]), pcm16=pcm)
                elif self.path == "/generate_turn":
                    pcm = base64.b64decode(body["pcm16_b64"])
                    res = engine.generate_turn(
                        session_id=str(body["session_id"]),
                        pcm16=pcm,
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
                tb = traceback.format_exc().splitlines()[-15:]
                err_low = f"{type(exc).__name__} {exc} {' '.join(tb)}".lower()
                engine._last_error_type = type(exc).__name__
                engine._last_error = str(exc)[:500]
                if any(m in err_low for m in ("outofmemoryerror", "cuda out of memory", "cudaerrormemoryallocation", "cublas_status_alloc_failed")):
                    engine._cuda_oom_detected = True
                    engine._oom_count = int(getattr(engine, "_oom_count", 0)) + 1
                print(json.dumps({"event": f"{engine.MODEL_NAME}_companion_error", "error": str(exc), "tb": tb}), flush=True)
                self._reply(500, {"ok": False, "error_type": type(exc).__name__, "error": str(exc)})

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    print(
        json.dumps(
            {
                "event": f"{engine.MODEL_NAME}_companion_ready",
                "port": port,
                "duplex_tf": engine.DUPLEX_TF,
                "tool_augmented_supported": engine.TOOL_AUGMENTED_SUPPORTED,
                "load_seconds": engine.load_seconds,
                **gpu_stats(),
            }
        ),
        flush=True,
    )
    srv.serve_forever(poll_interval=0.25)
