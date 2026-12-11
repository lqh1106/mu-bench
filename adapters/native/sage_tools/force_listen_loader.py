"""Isolated Sage-Interaction tool loader with server-side registration mute lock (ablation: 1a-force_listen).

This module is strictly isolated from ``adapters/native/sage_tools/tools_loader.py`` (leaving
the baseline 1A/1B loader SHA256 untouched). It adds an explicit, opt-in
``set_auto_response(enabled: bool)`` control backed by MiniCPM-o 4.5 / Sage's
native ``duplex.force_listen_count`` mechanism:

- When ``enabled=False`` (registration phase): each 1s audio chunk still runs
  through Sage's normal ``streaming_prefill`` (preserving all spoken rules and
  participant voiceprints in KV cache), while forcing ``<|listen|>`` +
  ``</unit>`` so the frontend emits neither speech nor ``<|delegate|>`` calls.
- When ``enabled=True`` (task phase): restores the base ``force_listen_count``
  so Sage resumes normal autonomous ``<|listen|>`` / ``<|speak|>`` /
  ``<|delegate|>`` decoding.
"""
from __future__ import annotations

from typing import Any

from adapters.native.sage_tools.tools_loader import SageToolNative


class SageForceListenToolNative(SageToolNative):
    """SageToolNative with explicit server-side registration force-listen lock (1a-force_listen)."""

    def __init__(self, config):
        super().__init__(config)
        self.auto_response_enabled: bool = True
        self._base_force_listen_count: int = 0

    def _duplex(self):
        model = getattr(self.engine, "model", None)
        return getattr(model, "_duplex", None)

    def start(self, *, seed, max_media_ms):
        super().start(seed=seed, max_media_ms=max_media_ms)
        self.auto_response_enabled = True
        duplex = self._duplex()
        self._base_force_listen_count = int(getattr(duplex, "force_listen_count", 0)) if duplex is not None else 0

    def set_auto_response(self, *, enabled: bool) -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise ValueError("set_auto_response requires a boolean 'enabled' flag")
        self.auto_response_enabled = enabled
        duplex = self._duplex()
        if duplex is not None:
            if enabled:
                duplex.force_listen_count = self._base_force_listen_count
            else:
                if self.native_speaking or not bool(getattr(duplex, "current_turn_ended", True)):
                    self.reset_pending = True
        return {
            "ablation": "1a-force_listen",
            "auto_response_enabled": self.auto_response_enabled,
            "server_auto_response_disabled": not self.auto_response_enabled,
            "logical_ms": self.logical_ms,
        }

    def _ready(self):
        if not self.auto_response_enabled:
            self._release_completed_queries()
            return []
        return super()._ready()

    def step(self, pcm16):
        duplex = self._duplex()
        forced = not self.auto_response_enabled
        if duplex is not None:
            if forced:
                current_count = int(getattr(duplex, "_streaming_generate_count", 0))
                duplex.force_listen_count = current_count + 1
            else:
                duplex.force_listen_count = self._base_force_listen_count
        output = super().step(pcm16)
        if forced:
            if output.pcm16:
                raise RuntimeError(
                    "1a-force_listen invariant violated: non-empty PCM emitted while auto_response=False"
                )
            for ev in output.events or ():
                if isinstance(ev, dict) and ev.get("type") == "sage_delegate_request":
                    raise RuntimeError(
                        "1a-force_listen invariant violated: delegate emitted while auto_response=False"
                    )
            output.events.append(
                {
                    "type": "sage_force_listen_gate",
                    "ablation": "1a-force_listen",
                    "auto_response_enabled": False,
                    "forced_listen": True,
                    "logical_ms": self.logical_ms,
                }
            )
        return output


def create_backend(config):
    return SageForceListenToolNative(config)


# Export under SageNative so openweight.native.build_native_backend dispatches cleanly.
SageNative = SageForceListenToolNative
