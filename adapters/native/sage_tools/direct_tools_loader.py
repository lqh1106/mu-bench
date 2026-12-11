"""Sage 0 (Scheme 2 baseline): pure 9B frontend direct tool calling (no DeepSeek backend).

Injects the case's MuBench tool schemas and tool-protocol supplement directly
into Sage 9B's frontend system prompt at ``start()``. When Sage 9B emits
``<|delegate|>``, its raw JSON payload (expected ``{"name": "...", "arguments": {...}}``)
is forwarded verbatim to ``SageDirectToolAdapter``, which executes it through
MuBench's real tool/ACL engine and delivers the raw tool result JSON back into
Sage 9B via ``deliver_delegate``.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import uuid

import numpy as np

from experiments.mu_bench.logical_time.openweight.session import NativeOutput


def official_noise_filter_config(config):
    """Resolve the classifier injected by Sage's official launch.check_environment."""
    config = dict(config)
    if config.get("enable_input_noise_filter"):
        spec = importlib.util.find_spec("silero_vad")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("Sage's default noise filter requires silero_vad")
        model = Path(next(iter(spec.submodule_search_locations))) / "data/silero_vad.onnx"
        if not model.is_file():
            raise FileNotFoundError("Sage's default Silero VAD ONNX model is missing")
        config["input_noise_speech_model"] = str(model)
    return config


class SageDirectToolNative:
    input_sample_rate = 16000
    output_sample_rate = 24000
    native_quantum_ms = 1000

    def __init__(self, config):
        args = config["backend_args"]
        demo = Path(args["repo_path"]) / "demo"
        if str(demo) not in sys.path:
            sys.path.insert(0, str(demo))
        from sage_demo.inference import VoiceEngine
        from sage_demo.audio_input import MicrophoneNoiseFilter
        from sage_demo.query_routing import SpokenQueryRouter

        self.cfg = json.loads((demo / "config.example.json").read_text())
        self.cfg.update(
            frontend_model=str(Path(args["model_path"]).resolve()),
            tts_base_model=str(Path(args.get("tts_base", args["model_path"])).resolve()),
            prompt_wav=str(Path(args["ref_audio"]).resolve()),
            frontend_model_name="Sage-Interaction",
        )
        self.cfg["backend_prompt"] = str(demo / self.cfg["backend_prompt"])
        default_frontend = Path(__file__).resolve().parent / "frontend_direct_tools.txt"
        frontend_prompt = args.get("frontend_prompt_file")
        if frontend_prompt:
            self.cfg["frontend_prompt_file"] = str(Path(frontend_prompt).resolve())
        else:
            self.cfg["frontend_prompt_file"] = str(default_frontend)

        self.cfg = official_noise_filter_config(self.cfg)
        self.engine = VoiceEngine(self.cfg)
        self._base_prompt = self.engine.prompt
        self.filter = MicrophoneNoiseFilter(self.cfg) if self.cfg["enable_input_noise_filter"] else None
        self.router = SpokenQueryRouter()
        self.pending = []
        self.active_raw = set()
        self.logical_ms = 0
        self.awaiting_ack = False
        self.speech_complete = True
        self.native_speaking = False
        self.reset_pending = False
        self.output_until_ms = 0

    def start(self, *, seed, max_media_ms, frontend_prompt_suffix: str = ""):
        del seed, max_media_ms
        if frontend_prompt_suffix:
            self.engine.prompt = self._base_prompt.rstrip() + "\n\n" + frontend_prompt_suffix.strip()
        else:
            self.engine.prompt = self._base_prompt
        self.engine.begin()

    def _submit_direct(self, raw_text: str, events: list[dict]):
        from sage_demo.protocol import tool_event

        self._release_completed()
        normalized = (raw_text or "").strip()
        if normalized in self.active_raw:
            events.append({"type": "sage_direct_tool_duplicate", "raw_text": normalized})
            return
        task_id = "dcall_" + uuid.uuid4().hex[:12]
        if len(self.active_raw) >= self.cfg["max_pending_delegations"]:
            payload, envelope = tool_event(
                task_id, normalized, json.dumps({"error": "too_many_pending_tool_calls"}), "error"
            )
            self.pending.append(
                {
                    "task_id": task_id,
                    "raw_text": normalized,
                    "payload": payload,
                    "event": envelope,
                    "external": False,
                    "ready": True,
                    "slot_released": True,
                }
            )
            return
        self.active_raw.add(normalized)
        self.pending.append(
            {
                "task_id": task_id,
                "raw_text": normalized,
                "external": True,
                "ready": False,
                "slot_released": False,
            }
        )
        events.append(
            {
                "type": "sage_direct_tool_request",
                "task_id": task_id,
                "raw_text": normalized,
                "external": True,
            }
        )

    def deliver_delegate(self, *, task_id: str, query: str, content: str, status: str = "ok"):
        from sage_demo.protocol import tool_event

        if status not in ("ok", "error"):
            raise ValueError(f"Unsupported delegate status: {status!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Tool result content must be a non-empty string")
        target = None
        for item in self.pending:
            if item.get("external") and item.get("task_id") == task_id:
                target = item
                break
        if target is None:
            raise ValueError(f"Unknown external direct tool task_id: {task_id}")
        if target.get("ready"):
            raise ValueError(f"Duplicate delivery for direct tool task_id: {task_id}")
        label = query or target["raw_text"]
        payload, envelope = tool_event(task_id, label, content.strip(), status)
        target["payload"] = payload
        target["event"] = envelope
        target["ready"] = True
        if not target.get("slot_released"):
            self.active_raw.discard(target["raw_text"])
            target["slot_released"] = True

    def _release_completed(self):
        for item in self.pending:
            if item.get("slot_released"):
                continue
            if item.get("ready"):
                self.active_raw.discard(item.get("raw_text", ""))
                item["slot_released"] = True

    def _ready(self):
        self._release_completed()
        if (
            self.awaiting_ack
            or self.native_speaking
            or not self.speech_complete
            or self.logical_ms < self.output_until_ms
        ):
            return []
        ready, waiting = [], []
        for item in self.pending:
            if not item.get("ready"):
                waiting.append(item)
                continue
            ready.append({"payload": item["payload"], "event": item["event"]})
        self.pending = waiting
        return ready

    def step(self, pcm16):
        waveform = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768
        self.logical_ms += self.native_quantum_ms
        processing = None
        if self.filter is not None:
            waveform, processing = self.filter.process(waveform)
        deliveries = self._ready()
        reset = self.reset_pending
        self.reset_pending = False
        if reset:
            self.router.reset()
        result, audio = self.engine.step(waveform, "", deliveries, interrupt_speech=reset)
        result, audio = self.router.route(result, audio)
        route = result.get("query_routing", {}).get("state")
        if route in ("rerouted", "rejected"):
            self.reset_pending = True
        self.native_speaking = not result["end_of_turn"] and result["action"] == "speak" or route == "buffering"
        if result["speech_interrupted"] or reset:
            self.awaiting_ack, self.speech_complete = False, True
        action = result["action"]
        if action == "delegate":
            self.awaiting_ack = True
        elif action == "speak":
            self.awaiting_ack = False
            self.speech_complete = result.get("speech_complete", result["end_of_turn"])
        elif self.awaiting_ack:
            self.awaiting_ack = False
        events = [
            {
                "type": "sage_delegate_result",
                "delegate_event_type": item["payload"].get("type"),
                **{k: v for k, v in item["payload"].items() if k != "type"},
            }
            for item in deliveries
        ]
        tail_interrupt = (
            action == "listen"
            and self.output_until_ms > self.logical_ms
            and result["input_rms"] > self.cfg["playback_interrupt_rms"]
        )
        if result["speech_interrupted"] or tail_interrupt:
            self.output_until_ms = self.logical_ms
            events.append({"type": "audio_interrupt", "reason": "sage_native_action"})
        if action == "delegate":
            self._submit_direct(result.get("text", ""), events)
        pcm = b""
        if action == "speak" and audio is not None and audio.size:
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            self.output_until_ms = max(self.output_until_ms, self.logical_ms) + round(len(audio) / 24)
        result.pop("_codec_waveforms", None)
        events.append({"type": "sage_native_state", "input_processing": processing, **result})
        return NativeOutput(pcm16=pcm, diagnostic_text=result.get("text", ""), events=events)

    def finish(self):
        self.engine.end()


SageNative = SageDirectToolNative
