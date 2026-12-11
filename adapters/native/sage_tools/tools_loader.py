"""Sage's official voice engine with external runner-side tool delegation.

Preserves Sage's 1s logical-time PCM lifecycle, Silero VAD noise filter, spoken
query router, playback gate, and logical-clock reminders identically to
``adapters/native/sage/loader.py``. Non-timer ``<|delegate|>`` requests are
emitted as ``sage_delegate_request`` events with ``external=True`` so the
runner-side ``SageToolAdapter`` can run Sage's backend model against MuBench's
real tool/authorization engine and deliver the final spoken answer back through
``deliver_delegate``.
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


class SageToolNative:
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
        default_frontend = Path(__file__).resolve().parent / "frontend_tools.txt"
        frontend_prompt = args.get("frontend_prompt_file")
        if frontend_prompt:
            self.cfg["frontend_prompt_file"] = str(Path(frontend_prompt).resolve())
        elif default_frontend.is_file():
            self.cfg["frontend_prompt_file"] = str(default_frontend)
        else:
            self.cfg["frontend_prompt_file"] = str(demo / self.cfg["frontend_prompt_file"])

        self.cfg = official_noise_filter_config(self.cfg)
        self.engine = VoiceEngine(self.cfg)
        self.filter = MicrophoneNoiseFilter(self.cfg) if self.cfg["enable_input_noise_filter"] else None
        self.router = SpokenQueryRouter()
        self.pending = []
        self.queries = set()
        self.logical_ms = 0
        self.awaiting_ack = False
        self.speech_complete = True
        self.native_speaking = False
        self.reset_pending = False
        self.output_until_ms = 0

    def start(self, *, seed, max_media_ms):
        self.engine.begin()

    def _submit(self, query, events):
        from sage_demo.protocol import parse_timer_request, timer_event, tool_event

        self._release_completed_queries()
        if query in self.queries:
            events.append({"type": "sage_delegate_duplicate", "query": query})
            return
        task_id = "task_" + uuid.uuid4().hex[:12]
        if len(self.queries) >= self.cfg["max_pending_delegations"]:
            payload, envelope = tool_event(
                task_id, query, "Too many tasks are pending; please wait briefly.", "error"
            )
            self.pending.append(
                {
                    "task_id": task_id,
                    "query": query,
                    "payload": payload,
                    "event": envelope,
                    "external": False,
                    "ready": True,
                    "slot_released": True,
                }
            )
            return
        self.queries.add(query)
        delay = parse_timer_request(query) if self.cfg["enable_scheduled_reminders"] else None
        if delay is not None:
            if delay > self.cfg["max_reminder_seconds"]:
                payload, envelope = tool_event(
                    task_id,
                    query,
                    f"Reminders can be scheduled at most {self.cfg['max_reminder_seconds']} seconds ahead.",
                    "error",
                )
                self.pending.append(
                    {
                        "task_id": task_id,
                        "query": query,
                        "payload": payload,
                        "event": envelope,
                        "external": False,
                        "ready": True,
                        "slot_released": False,
                    }
                )
            else:
                content = query if query.lstrip().startswith("TimeSpeak task:") else "TimeSpeak task: " + query
                payload, envelope = timer_event(task_id, query, content, "timer_" + task_id)
                self.pending.append(
                    {
                        "task_id": task_id,
                        "query": query,
                        "payload": payload,
                        "event": envelope,
                        "due_ms": self.logical_ms + int(delay * 1000),
                        "external": False,
                        "ready": False,
                        "slot_released": False,
                    }
                )
            events.append(
                {"type": "sage_delegate_request", "task_id": task_id, "query": query, "external": False}
            )
        else:
            self.pending.append(
                {
                    "task_id": task_id,
                    "query": query,
                    "external": True,
                    "ready": False,
                    "slot_released": False,
                }
            )
            events.append(
                {"type": "sage_delegate_request", "task_id": task_id, "query": query, "external": True}
            )

    def deliver_delegate(self, *, task_id: str, query: str, content: str, status: str = "ok"):
        from sage_demo.protocol import tool_event

        if status not in ("ok", "error"):
            raise ValueError(f"Unsupported delegate status: {status!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Delegate result content must be a non-empty string")
        target = None
        for item in self.pending:
            if item.get("external") and item.get("task_id") == task_id:
                target = item
                break
        if target is None:
            raise ValueError(f"Unknown external delegate task_id: {task_id}")
        if target.get("ready"):
            raise ValueError(f"Duplicate delivery for external delegate task_id: {task_id}")
        if query and target.get("query") != query:
            raise ValueError(f"Delegate query mismatch for task_id: {task_id}")
        resolved_query = target["query"]
        payload, envelope = tool_event(task_id, resolved_query, content.strip(), status)
        target["payload"] = payload
        target["event"] = envelope
        target["ready"] = True
        if not target.get("slot_released"):
            self.queries.discard(resolved_query)
            target["slot_released"] = True

    def _release_completed_queries(self):
        for item in self.pending:
            if item.get("slot_released"):
                continue
            if item.get("external"):
                completed = bool(item.get("ready"))
            else:
                completed = bool(item.get("ready")) or item.get("due_ms", 0) <= self.logical_ms
            if completed:
                query = item.get("query", item.get("payload", {}).get("query"))
                self.queries.discard(query)
                item["slot_released"] = True

    def _ready(self):
        self._release_completed_queries()
        if (
            self.awaiting_ack
            or self.native_speaking
            or not self.speech_complete
            or self.logical_ms < self.output_until_ms
        ):
            return []
        ready, waiting = [], []
        for item in self.pending:
            if item.get("external"):
                if not item.get("ready"):
                    waiting.append(item)
                    continue
            elif not item.get("ready") and item.get("due_ms", 0) > self.logical_ms:
                waiting.append(item)
                continue
            ready.append({"payload": item["payload"], "event": item["event"]})
        self.pending = waiting
        return ready

    def step(self, pcm16):
        from sage_demo.protocol import delegate_query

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
            self._submit(delegate_query(result["text"]), events)
        pcm = b""
        if action == "speak" and audio is not None and audio.size:
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            self.output_until_ms = max(self.output_until_ms, self.logical_ms) + round(len(audio) / 24)
        result.pop("_codec_waveforms", None)
        events.append({"type": "sage_native_state", "input_processing": processing, **result})
        return NativeOutput(pcm16=pcm, diagnostic_text=result.get("text", ""), events=events)

    def finish(self):
        self.engine.end()


# Export under SageNative so openweight.native.build_native_backend dispatches cleanly.
SageNative = SageToolNative
