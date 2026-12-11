"""Alibaba Cloud Model Studio Qwen-Audio-3.1-Live native WebSocket adapter."""
from .adapter import (
    DEFAULT_ENDPOINT,
    DEFAULT_FRONTEND_MODEL,
    DEFAULT_VOICE,
    SERVICE_MODEL,
    SUPPORTED_VOICES,
    QwenAudioLiveEvent,
    QwenAudioLiveLogicalAdapter,
    QwenAudioLiveProtocolError,
    make_qwen_audio_live_logical_adapter,
)

__all__ = [
    "DEFAULT_ENDPOINT",
    "DEFAULT_FRONTEND_MODEL",
    "DEFAULT_VOICE",
    "SERVICE_MODEL",
    "SUPPORTED_VOICES",
    "QwenAudioLiveEvent",
    "QwenAudioLiveLogicalAdapter",
    "QwenAudioLiveProtocolError",
    "make_qwen_audio_live_logical_adapter",
]
