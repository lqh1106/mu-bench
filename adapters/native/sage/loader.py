"""Sage's official voice engine behind the shared logical-time PCM lifecycle.

Only committed audio enters the frontend. Generated text is diagnostic; the
simulator and judges continue to transcribe played audio with the shared ASR.
No participant roster, reference answer or case state is passed to Sage.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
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


class SageNative:
    input_sample_rate = 16000
    output_sample_rate = 24000
    native_quantum_ms = 1000

    def __init__(self, config):
        args = config["backend_args"]
        demo = Path(args["repo_path"]) / "demo"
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
        for key in ("backend_prompt", "frontend_prompt_file"):
            self.cfg[key] = str(demo / self.cfg[key])
        if args.get("backend_config"):
            settings = json.loads(Path(args["backend_config"]).read_text())
            unknown = set(settings) - {"backend_base_url", "backend_model_name", "api_key_file"}
            if unknown:
                raise ValueError("Unsupported Sage backend settings: " + repr(sorted(unknown)))
            for key in ("backend_base_url", "backend_model_name"):
                if key in settings:
                    self.cfg[key] = settings[key]
            if settings.get("api_key_file"):
                key_path = os.path.expandvars(settings["api_key_file"]).replace("${REPO_ROOT}", str(Path(__file__).resolve().parents[3]))
                os.environ["SAGE_BACKEND_API_KEY"] = Path(key_path).read_text().strip()
        self.cfg = official_noise_filter_config(self.cfg)
        self.engine = VoiceEngine(self.cfg)
        self.filter = MicrophoneNoiseFilter(self.cfg) if self.cfg["enable_input_noise_filter"] else None
        self.router = SpokenQueryRouter()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.pending = []
        self.queries = set()
        self.logical_ms = 0
        self.awaiting_ack = False
        self.speech_complete = True
        self.native_speaking = False
        self.reset_pending = False
        self.output_until_ms = 0

    def start(self, *, seed, max_media_ms):
        # The official engine applies its published frontend/TTS seeds itself.
        # max_media_ms is enforced by the same session used for every native SUT.
        self.engine.begin()

    async def _ask(self, task_id, query):
        import httpx
        from sage_demo.protocol import ask_backend

        async with httpx.AsyncClient(timeout=self.cfg["backend_timeout_seconds"], trust_env=True) as client:
            # Relative timers are handled on the benchmark media clock below.
            return await ask_backend(client, dict(self.cfg, enable_scheduled_reminders=False), task_id, query)

    def _submit(self, query, events):
        from sage_demo.protocol import parse_timer_request, timer_event, tool_event
        self._release_completed_queries()
        if query in self.queries:
            events.append({"type": "sage_delegate_duplicate", "query": query})
            return
        task_id = "task_" + uuid.uuid4().hex[:12]
        if len(self.queries) >= self.cfg["max_pending_delegations"]:
            payload, envelope = tool_event(task_id, query, "Too many tasks are pending; please wait briefly.", "error")
            self.pending.append({"payload": payload, "event": envelope})
            return
        self.queries.add(query)
        delay = parse_timer_request(query) if self.cfg["enable_scheduled_reminders"] else None
        if delay is not None:
            if delay > self.cfg["max_reminder_seconds"]:
                payload, envelope = tool_event(task_id, query, f"Reminders can be scheduled at most {self.cfg['max_reminder_seconds']} seconds ahead.", "error")
                self.pending.append({"payload": payload, "event": envelope})
            else:
                content = query if query.lstrip().startswith("TimeSpeak task:") else "TimeSpeak task: " + query
                payload, envelope = timer_event(task_id, query, content, "timer_" + task_id)
                self.pending.append({"payload": payload, "event": envelope, "due_ms": self.logical_ms + int(delay * 1000)})
        else:
            self.pending.append({"future": asyncio.run_coroutine_threadsafe(self._ask(task_id, query), self.loop), "task_id": task_id, "query": query})
        events.append({"type": "sage_delegate_request", "task_id": task_id, "query": query})

    def _release_completed_queries(self):
        # The official worker releases the slot when execution completes, even
        # if speech/playback means its result cannot be delivered just yet.
        for item in self.pending:
            if item.get("slot_released"):
                continue
            future = item.get("future")
            if future is not None:
                completed = future.done()
            else:
                completed = item.get("due_ms", 0) <= self.logical_ms
            if completed:
                query = item.get("query", item.get("payload", {}).get("query"))
                self.queries.discard(query)
                item["slot_released"] = True

    def _ready(self):
        from sage_demo.protocol import tool_event
        self._release_completed_queries()
        if self.awaiting_ack or self.native_speaking or not self.speech_complete or self.logical_ms < self.output_until_ms:
            return []
        ready, waiting = [], []
        for item in self.pending:
            future = item.get("future")
            if future is not None and not future.done() or item.get("due_ms", 0) > self.logical_ms:
                waiting.append(item)
                continue
            if future is not None:
                # API faults are technical errors, never fabricated backend answers.
                result = future.result()
                item = {"payload": result["payload"], "event": result["event"]}
            ready.append(item)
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
        events = [{"type": "sage_delegate_result", **item["payload"]} for item in deliveries]
        tail_interrupt = action == "listen" and self.output_until_ms > self.logical_ms and result["input_rms"] > self.cfg["playback_interrupt_rms"]
        if result["speech_interrupted"] or tail_interrupt:
            self.output_until_ms = self.logical_ms
            events.append({"type": "audio_interrupt", "reason": "sage_native_action"})
        if action == "delegate":
            self._submit(delegate_query(result["text"]), events)
        pcm = b""
        if action == "speak" and audio is not None and audio.size:
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            self.output_until_ms = max(self.output_until_ms, self.logical_ms) + round(len(audio) / 24)
        # Large waveform diagnostics remain in the engine, not the JSON audit.
        result.pop("_codec_waveforms", None)
        events.append({"type": "sage_native_state", "input_processing": processing, **result})
        return NativeOutput(pcm16=pcm, diagnostic_text=result.get("text", ""), events=events)

    def finish(self):
        for item in self.pending:
            if "future" in item:
                item["future"].cancel()
        async def shutdown():
            tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(timeout=5)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=5)
        self.engine.end()
