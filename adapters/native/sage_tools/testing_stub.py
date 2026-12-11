"""Deterministic CPU-only stub backend for testing Sage tools RPC without GPU weights."""
from __future__ import annotations

import numpy as np

from experiments.mu_bench.logical_time.openweight.session import NativeOutput


class FakeSageToolBackend:
    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(self, quantum_ms: int = 1000):
        self.native_quantum_ms = quantum_ms
        self.step_count = 0
        self.pending = {}
        self.ready = []

    def start(self, *, seed: int, max_media_ms: int) -> None:
        self.step_count = 0
        self.pending = {}
        self.ready = []

    def deliver_delegate(self, *, task_id: str, query: str, content: str, status: str = "ok") -> None:
        if task_id not in self.pending:
            raise ValueError(f"Unknown task_id: {task_id}")
        if self.pending[task_id]["ready"]:
            raise ValueError(f"Duplicate delivery: {task_id}")
        self.pending[task_id]["ready"] = True
        self.ready.append({"task_id": task_id, "query": query, "content": content, "status": status})

    def step(self, pcm16: bytes) -> NativeOutput:
        self.step_count += 1
        events = []
        if self.ready:
            for item in self.ready:
                events.append({"type": "sage_delegate_result", **item})
            self.ready.clear()
            pcm = (np.ones(self.output_sample_rate * self.native_quantum_ms // 1000, dtype="<i2") * 1000).tobytes()
            return NativeOutput(pcm16=pcm, diagnostic_text="Spoke delivered answer.", events=events)
        if self.step_count == 1:
            tid = "task_fake_001"
            q = "Participant p01 asks to check reservation R102."
            self.pending[tid] = {"query": q, "ready": False}
            events.append({"type": "sage_delegate_request", "task_id": tid, "query": q, "external": True})
            return NativeOutput(pcm16=b"", diagnostic_text=q, events=events)
        return NativeOutput(pcm16=b"", diagnostic_text="", events=events)

    def finish(self) -> None:
        pass


class FakeSageDirectToolBackend:
    """Stub backend for Sage 0 (direct 9B tool calling, no DeepSeek)."""

    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(self, quantum_ms: int = 1000):
        self.native_quantum_ms = quantum_ms
        self.step_count = 0
        self.pending = {}
        self.ready = []
        self.received_prompt_suffix = ""

    def start(self, *, seed: int, max_media_ms: int, frontend_prompt_suffix: str = "") -> None:
        del seed, max_media_ms
        self.step_count = 0
        self.pending = {}
        self.ready = []
        self.received_prompt_suffix = frontend_prompt_suffix

    def deliver_delegate(self, *, task_id: str, query: str, content: str, status: str = "ok") -> None:
        if task_id not in self.pending:
            raise ValueError(f"Unknown task_id: {task_id}")
        if self.pending[task_id]["ready"]:
            raise ValueError(f"Duplicate delivery: {task_id}")
        self.pending[task_id]["ready"] = True
        self.ready.append({"task_id": task_id, "query": query, "content": content, "status": status})

    def step(self, pcm16: bytes) -> NativeOutput:
        self.step_count += 1
        events = []
        if self.ready:
            for item in self.ready:
                events.append({"type": "sage_delegate_result", **item})
            self.ready.clear()
            pcm = (np.ones(self.output_sample_rate * self.native_quantum_ms // 1000, dtype="<i2") * 900).tobytes()
            return NativeOutput(pcm16=pcm, diagnostic_text="Direct tool reply spoken.", events=events)
        if self.step_count == 1:
            # First emit a malformed JSON to test self-recovery / non-crash error feedback
            tid = "dcall_bad_001"
            raw = "not valid json {"
            self.pending[tid] = {"ready": False}
            events.append({"type": "sage_direct_tool_request", "task_id": tid, "raw_text": raw, "external": True})
            return NativeOutput(pcm16=b"", diagnostic_text=raw, events=events)
        if self.step_count == 3:
            # Then emit a valid direct tool call JSON
            tid = "dcall_ok_002"
            raw = '{"name": "get_reservation", "arguments": {"caller_id": "p01", "reservation_id": "R102"}}'
            self.pending[tid] = {"ready": False}
            events.append({"type": "sage_direct_tool_request", "task_id": tid, "raw_text": raw, "external": True})
            return NativeOutput(pcm16=b"", diagnostic_text=raw, events=events)
        return NativeOutput(pcm16=b"", diagnostic_text="", events=events)

    def finish(self) -> None:
        pass


class FakeSageForceListenBackend(FakeSageToolBackend):
    """Stub backend exercising server-side registration force-listen lock (1a-force_listen)."""

    def __init__(self, quantum_ms: int = 1000):
        super().__init__(quantum_ms=quantum_ms)
        self.auto_response_enabled = True
        self.heard_steps_while_locked = 0

    def start(self, *, seed: int, max_media_ms: int) -> None:
        super().start(seed=seed, max_media_ms=max_media_ms)
        self.auto_response_enabled = True
        self.heard_steps_while_locked = 0

    def set_auto_response(self, *, enabled: bool) -> dict:
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be bool")
        self.auto_response_enabled = enabled
        return {
            "ablation": "1a-force_listen",
            "auto_response_enabled": self.auto_response_enabled,
            "server_auto_response_disabled": not self.auto_response_enabled,
            "heard_steps_while_locked": self.heard_steps_while_locked,
        }

    def step(self, pcm16: bytes) -> NativeOutput:
        self.step_count += 1
        events = []
        if not self.auto_response_enabled:
            self.heard_steps_while_locked += 1
            events.append(
                {
                    "type": "sage_force_listen_gate",
                    "ablation": "1a-force_listen",
                    "auto_response_enabled": False,
                    "forced_listen": True,
                    "step": self.step_count,
                }
            )
            return NativeOutput(pcm16=b"", diagnostic_text="", events=events)
        if self.ready:
            for item in self.ready:
                events.append({"type": "sage_delegate_result", **item})
            self.ready.clear()
            pcm = (np.ones(self.output_sample_rate * self.native_quantum_ms // 1000, dtype="<i2") * 1000).tobytes()
            return NativeOutput(pcm16=pcm, diagnostic_text="Spoke delivered answer.", events=events)
        if not self.pending:
            tid = "task_fl_001"
            q = f"Participant p01 asks to check reservation R102 (after {self.heard_steps_while_locked} locked steps)."
            self.pending[tid] = {"query": q, "ready": False}
            events.append({"type": "sage_delegate_request", "task_id": tid, "query": q, "external": True})
            return NativeOutput(pcm16=b"", diagnostic_text=q, events=events)
        return NativeOutput(pcm16=b"", diagnostic_text="", events=events)

