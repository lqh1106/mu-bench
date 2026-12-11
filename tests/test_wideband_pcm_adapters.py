"""Unit & DSP regressions for native wideband PCM16 across Seeduplex, Gemini, Grok, and OpenAI."""
from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mubench.config import activate

activate(ROOT / "runtime/runners/tool_free")

from adapters.providers.gemini.adapter import GeminiLogicalAdapter
from adapters.providers.grok.adapter import GrokLogicalProvider, make_grok_logical_adapter
from adapters.providers.seeduplex.adapter import SeeduplexLogicalAdapter
from tau2.data_model.audio import AudioEncoding, AudioFormat, TELEPHONY_AUDIO_FORMAT
from tau2.voice.audio_native.tick_result import TickResult
from tau2.voice.utils.openai_utils import audio_format_to_openai

WIDEBAND_24K = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=24000)


class WidebandSeeduplexTests(unittest.IsolatedAsyncioTestCase):
    def _adapter(self, **kwargs):
        a = SeeduplexLogicalAdapter(
            key="test-secret", model="1.2.6.1", bridge=SimpleNamespace(), proxy=None, **kwargs
        )
        a.sent = []

        async def send(msg):
            a.sent.append(msg)
            return "evt-1"

        a._send = send
        return a

    def test_defaults_to_native_wideband_16k_in_24k_out(self):
        a = self._adapter()
        self.assertEqual(a.audio_format, WIDEBAND_24K)
        self.assertEqual(a.input_sample_rate, 16000)
        self.assertEqual(a.output_sample_rate, 24000)
        self.assertEqual(a.input_bytes_per_second, 32000)
        self.assertEqual(a.bytes_per_tick, 9600)

    async def test_zero_resampling_exact_640b_packets_and_24k_output(self):
        a = self._adapter()
        # 200ms @ 16kHz PCM16 = 6400 bytes -> exact 10 packets of 640 bytes, bit-identical!
        in_pcm = b"".join(struct.pack("<h", (i * 37) % 20000 - 10000) for i in range(3200))
        # 400ms @ 24kHz PCM16 = 19200 bytes -> first 9600 played, next 9600 buffered, bit-identical!
        out_pcm = b"".join(struct.pack("<h", (i * 53) % 20000 - 10000) for i in range(9600))
        msg = {
            "type": "response.output_audio.delta",
            "response_id": "resp-wb",
            "delta": base64.b64encode(out_pcm).decode(),
        }
        a._messages.append((time.monotonic(), msg, len(msg["delta"])))
        a._queued_bytes = len(msg["delta"])

        t0 = time.monotonic()
        r = await a._async_run_tick(in_pcm, 0)
        elapsed = time.monotonic() - t0

        self.assertEqual(r.audio_sent_duration_ms, 200.0)
        self.assertEqual(r.silence_byte, b"\x00")
        self.assertEqual(r.bytes_per_tick, 9600)
        self.assertEqual(r.bytes_per_second, 48000)
        self.assertEqual(len(a.sent), 10)
        sent_bytes = [base64.b64decode(m["audio"]) for m in a.sent]
        self.assertTrue(all(len(b) == 640 for b in sent_bytes))
        self.assertEqual(b"".join(sent_bytes), in_pcm)
        # Deadline-locked 1.0x pacing: ~200ms without cumulative drift
        self.assertGreaterEqual(elapsed, 0.18)
        self.assertLess(elapsed, 0.30)
        # Bit-identical 24kHz output without 24k->8k decimation
        self.assertEqual(r.get_played_agent_audio(), out_pcm[:9600])
        self.assertEqual(b"".join(b for b, _ in a._buffered_agent_audio), out_pcm[9600:])

    async def test_silent_tick_uses_zero_pcm16_not_ulaw_ff(self):
        a = self._adapter()
        in_pcm = b"\x00" * 6400
        r = await a._async_run_tick(in_pcm, 0)
        played = r.get_played_agent_audio()
        self.assertEqual(len(played), 9600)
        self.assertEqual(played, b"\x00" * 9600)

    def test_interruption_frontier_is_2byte_pcm16_aligned(self):
        a = self._adapter()
        r = TickResult(
            tick_number=1,
            audio_sent_bytes=6400,
            audio_sent_duration_ms=200.0,
            bytes_per_tick=9600,
            bytes_per_second=48000,
            silence_byte=b"\x00",
        )
        r.agent_audio_chunks = [(b"\x01\x02" * 4800, "resp-1")]
        # Odd byte count if unaligned: 0.03127 * 48000 = 1500.96 -> 1500 (even); test 0.0104375 -> 501 -> must clamp to 500
        a._process_message(
            r,
            {"type": "conversation.item.input_audio_transcription.started"},
            arrival=1.0104375,
            tick_start=1.0,
        )
        self.assertEqual(len(r.agent_audio_data) % 2, 0)
        self.assertEqual(len(r.agent_audio_data), 500)
        self.assertEqual(len(r.get_played_agent_audio()), 9600)

    async def test_tool_result_items_include_official_type_message(self):
        a = self._adapter()
        r = TickResult(
            tick_number=1,
            audio_sent_bytes=6400,
            audio_sent_duration_ms=200.0,
            bytes_per_tick=9600,
            bytes_per_second=48000,
            silence_byte=b"\x00",
        )
        a._process_message(
            r,
            {
                "type": "response.function_call_arguments.done",
                "items": [{"call_id": "c1", "name": "lookup", "arguments": "{}"}],
            },
            arrival=1.0,
            tick_start=1.0,
        )
        a.send_tool_result("c1", '{"ok":true}')
        await a._flush_pending_tool_results()
        self.assertEqual(len(a.sent), 1)
        item = a.sent[0]["items"][0]
        self.assertEqual(item["type"], "message")
        self.assertEqual(item["role"], "tool")
        self.assertEqual(item["call_id"], "c1")


class WidebandGeminiGrokOpenAITests(unittest.IsolatedAsyncioTestCase):
    async def test_gemini_wideband_zero_resampling_and_2byte_interrupt(self):
        g = GeminiLogicalAdapter(
            key="test-key", model="gemini-3.8-live", bridge=None, proxy=None
        )
        self.assertEqual(g.audio_format, WIDEBAND_24K)
        self.assertEqual(g.input_sample_rate, 16000)
        self.assertEqual(g.output_sample_rate, 24000)
        self.assertEqual(g.bytes_per_tick, 9600)
        sent = []

        class FakeWS:
            async def send(self, s):
                sent.append(json.loads(s))

        g._ws = FakeWS()
        in_pcm = b"".join(struct.pack("<h", (i * 19) % 16000 - 8000) for i in range(3200))
        out_pcm = b"".join(struct.pack("<h", (i * 29) % 16000 - 8000) for i in range(4800))
        msg = {
            "serverContent": {
                "modelTurn": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "audio/pcm;rate=24000",
                                "data": base64.b64encode(out_pcm).decode(),
                            }
                        }
                    ]
                }
            }
        }
        g._messages.append((time.monotonic(), msg, len(json.dumps(msg))))
        g._queued_bytes = len(json.dumps(msg))
        r = await g._async_run_tick(in_pcm, 0)
        self.assertEqual(r.silence_byte, b"\x00")
        self.assertEqual(r.audio_sent_duration_ms, 200.0)
        self.assertEqual(len(sent), 10)
        sent_pcm = b"".join(base64.b64decode(m["realtimeInput"]["audio"]["data"]) for m in sent)
        self.assertEqual(sent_pcm, in_pcm)
        self.assertEqual(r.get_played_agent_audio(), out_pcm)

    def test_grok_and_openai_wideband_24k_formats(self):
        # OpenAI format converter
        self.assertEqual(audio_format_to_openai(WIDEBAND_24K), {"type": "audio/pcm", "rate": 24000})
        # Grok wideband factory + legacy telephony factory both accepted
        a_wb = make_grok_logical_adapter(
            realtime_url="wss://api.x.ai/v1/realtime",
            realtime_key="offline-secret",
            model="grok-voice-3.0",
            tick_duration_ms=200,
            audio_format=WIDEBAND_24K,
            bridge=None,
        )
        self.assertEqual(a_wb.audio_format, WIDEBAND_24K)
        self.assertEqual(a_wb.input_sample_rate, 24000)
        self.assertEqual(a_wb.output_sample_rate, 24000)
        self.assertEqual(a_wb.bytes_per_tick, 9600)
        self.assertEqual(a_wb.provider._build_audio_config(), {
            "input": {"format": {"type": "audio/pcm", "rate": 24000}},
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        })
        a_tel = make_grok_logical_adapter(
            realtime_url="wss://api.x.ai/v1/realtime",
            realtime_key="offline-secret",
            model="grok-voice-3.0",
            tick_duration_ms=200,
            audio_format=TELEPHONY_AUDIO_FORMAT,
            bridge=None,
        )
        self.assertEqual(a_tel.bytes_per_tick, 1600)

    def test_polyphase_resampler_dsp_quality_16k_to_24k(self):
        import numpy as np
        from scipy.signal import resample_poly

        # Replicate runner WidebandPCMResampler 16k -> 24k across 10 continuous ticks
        sr_in, sr_out = 16000, 24000
        n_ticks = 10
        n_per_tick = 3200
        t = np.arange(n_ticks * n_per_tick) / sr_in
        sig = (10000.0 * np.sin(2 * np.pi * 1000 * t) + 10000.0 * np.sin(2 * np.pi * 5500 * t))
        sig_i16 = np.clip(np.rint(sig), -32768, 32767).astype("<i2")

        tail = None
        out_chunks = []
        for k in range(n_ticks):
            cur = sig_i16[k * n_per_tick : (k + 1) * n_per_tick].astype(np.float64)
            prev = np.zeros(32, dtype=np.float64) if tail is None else tail
            tail = cur[-32:].copy()
            buf = np.concatenate([prev, cur])
            out = resample_poly(buf, 3, 2, padtype="line")[48 : 48 + 4800]
            chunk = np.clip(np.rint(out), -32768, 32767).astype("<i2").tobytes()
            self.assertEqual(len(chunk), 9600)
            out_chunks.append(chunk)

        full = np.frombuffer(b"".join(out_chunks), dtype="<i2").astype(np.float64)
        # Skip first tick transient and check FFT amplitudes at 1kHz, 5.5kHz, and false alias 2.5kHz
        seg = full[4800:]
        win = np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(seg * win)) * 2.0 / np.sum(win)
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr_out)

        def peak_near(f):
            idx = np.argmin(np.abs(freqs - f))
            return float(np.max(spec[max(0, idx - 2) : idx + 3]))

        a_1k = peak_near(1000)
        a_55k = peak_near(5500)
        a_alias_25k = peak_near(2500)
        a_image_105k = peak_near(10500)
        # Preserves BOTH 1kHz AND 5.5kHz (>98%) with <0.5% alias/image!
        self.assertGreater(a_1k, 9800.0)
        self.assertGreater(a_55k, 9800.0)
        self.assertLess(a_alias_25k, 50.0)
        self.assertLess(a_image_105k, 50.0)


if __name__ == "__main__":
    unittest.main()
