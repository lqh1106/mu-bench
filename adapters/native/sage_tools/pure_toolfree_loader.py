"""Sage 0 `tool_free` loader: pure 9B Sage-Interaction frontend (NO DeepSeek backend).

Runs Sage-Interaction's official 9B streaming frontend + Silero noise filter +
SpokenQueryRouter + local benchmark media-clock timers, with ZERO external LLM calls.
If 9B emits a non-timer `<|delegate|>` out of pre-training habit, returns an immediate
local notice instructing 9B to answer directly from the conversation stream via `<|speak|>`.
Also clamps sub-threshold codec fade-out tails (`0 < int16_rms <= 80`) to pure silence
to match MuBench's `run_mu_logical_voice.py` speech-interval threshold (`rms > 80`).
"""
from __future__ import annotations

import audioop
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


class SagePureToolFreeNative:
    input_sample_rate = 16000
    output_sample_rate = 24000
    native_quantum_ms = 1000

    def __init__(self, config):
        args = config["backend_args"]
        demo = Path(args["repo_path"]) / "demo"
        if str(demo) not in sys.path:
            sys.path.insert(0, str(demo))
        from sage_demo.audio_input import MicrophoneNoiseFilter
        from sage_demo.inference import VoiceEngine
        from sage_demo.query_routing import SpokenQueryRouter

        self.cfg = json.loads((demo / "config.example.json").read_text())
        self.cfg.update(
            frontend_model=str(Path(args["model_path"]).resolve()),
            tts_base_model=str(Path(args.get("tts_base", args["model_path"])).resolve()),
            prompt_wav=str(Path(args["ref_audio"]).resolve()),
            frontend_model_name="Sage-Interaction",
        )
        self.cfg["backend_prompt"] = str(demo / self.cfg["backend_prompt"])
        default_frontend = Path(__file__).resolve().parent / "frontend_pure_toolfree.txt"
        frontend_prompt = args.get("frontend_prompt_file")
        self.cfg["frontend_prompt_file"] = str(
            Path(frontend_prompt).resolve() if frontend_prompt else default_frontend
        )
        # Ensure zero external backend credentials or URLs are ever invoked
        self.cfg["backend_base_url"] = ""
        self.cfg["backend_model_name"] = "disabled_pure_9b_sage_0"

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
        del seed, max_media_ms
        self.engine.begin()

    def _submit_local_only(self, query: str, events: list[dict]) -> None:
        from sage_demo.protocol import parse_timer_request, timer_event, tool_event

        self._release_completed_queries()
        if query in self.queries:
            events.append({"type": "sage_delegate_duplicate", "query": query})
            return
        task_id = "task_" + uuid.uuid4().hex[:12]
        delay = parse_timer_request(query) if self.cfg.get("enable_scheduled_reminders") else None
        if delay is not None:
            if delay > self.cfg["max_reminder_seconds"]:
                payload, envelope = tool_event(
                    task_id,
                    query,
                    f"Reminders can be scheduled at most {self.cfg['max_reminder_seconds']} seconds ahead.",
                    "error",
                )
                self.pending.append({"payload": payload, "event": envelope})
            else:
                self.queries.add(query)
                content = query if query.lstrip().startswith("TimeSpeak task:") else "TimeSpeak task: " + query
                payload, envelope = timer_event(task_id, query, content, "timer_" + task_id)
                self.pending.append(
                    {"payload": payload, "event": envelope, "due_ms": self.logical_ms + int(delay * 1000)}
                )
            events.append({"type": "sage_local_timer_request", "task_id": task_id, "query": query})
            return

        # Pure 9B mode: no external DeepSeek backend! Return immediate local fallback so 9B speaks directly.
        payload, envelope = tool_event(
            task_id,
            query,
            "External text backend is disabled in standalone 9B mode. Answer directly using <|speak|> based on the conversation.",
            "error",
        )
        self.pending.append({"payload": payload, "event": envelope})
        events.append({"type": "sage_pure_9b_delegate_blocked", "task_id": task_id, "query": query})

    def _release_completed_queries(self):
        for item in self.pending:
            if item.get("slot_released"):
                continue
            if item.get("due_ms", 0) <= self.logical_ms:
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
            if item.get("due_ms", 0) > self.logical_ms:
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
            try:
                q = delegate_query(result.get("text", ""))
            except Exception:
                q = str(result.get("text") or "")
            self._submit_local_only(q, events)
        pcm = b""
        if action == "speak" and audio is not None and audio.size:
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            if 0 < audioop.rms(pcm, 2) <= 80:
                pcm = b"\x00" * len(pcm)
            else:
                self.output_until_ms = max(self.output_until_ms, self.logical_ms) + round(len(audio) / 24)
        result.pop("_codec_waveforms", None)
        events.append({"type": "sage_native_state", "input_processing": processing, **result})
        return NativeOutput(pcm16=pcm, diagnostic_text=result.get("text", ""), events=events)

    def finish(self):
        self.engine.end()


SageNative = SagePureToolFreeNative
