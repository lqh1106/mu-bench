"""Native Qwen-Audio-3.1-Live wire semantics & fairness tests (offline, zero network calls)."""
from pathlib import Path
import asyncio, base64, json, struct, sys, time, unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mubench.config import activate

activate(ROOT / "runtime/runners/tool_free")
from adapters.providers.qwen_audio_live.adapter import (
    DEFAULT_ENDPOINT,
    DEFAULT_FRONTEND_MODEL,
    DEFAULT_VOICE,
    SERVICE_MODEL,
    QwenAudioLiveLogicalAdapter,
    QwenAudioLiveProtocolError,
)
from tau2.voice.audio_native.tick_result import TickResult


def make_adapter(voice=DEFAULT_VOICE):
    a = QwenAudioLiveLogicalAdapter(
        key="sk-ws-test-secret",
        model=SERVICE_MODEL,
        bridge=SimpleNamespace(),
        proxy=None,
        realtime_url=DEFAULT_ENDPOINT,
        voice=voice,
    )
    a.sent = []

    async def send(msg):
        a.sent.append(msg)
        return "event-test"

    a._send = send
    return a


def make_result():
    return TickResult(
        tick_number=1,
        audio_sent_bytes=6400,
        audio_sent_duration_ms=200,
        bytes_per_tick=9600,
        bytes_per_second=48000,
        silence_byte=b"\x00",
    )


def voiced_pcm(n_bytes=7680):
    samples = [2500 if i % 2 == 0 else -2500 for i in range(n_bytes // 2)]
    return struct.pack(f"<{len(samples)}h", *samples)


def deliver(a, r, msg, arrival=1.0):
    a._process_message(r, msg, arrival, 1.0)


class ValidationAndFairnessTests(unittest.TestCase):
    def test_strict_model_url_and_voice_validation(self):
        with self.assertRaises(ValueError):
            QwenAudioLiveLogicalAdapter(key="x", model="other", bridge=None, proxy=None)
        with self.assertRaises(ValueError):
            QwenAudioLiveLogicalAdapter(
                key="x", model=SERVICE_MODEL, bridge=None, realtime_url="ws://insecure", proxy=None
            )
        with self.assertRaises(ValueError):
            QwenAudioLiveLogicalAdapter(
                key="x", model=SERVICE_MODEL, bridge=None, voice="Abby_v3.1", proxy=None
            )
        with self.assertRaises(ValueError):
            QwenAudioLiveLogicalAdapter(
                key="x",
                model=SERVICE_MODEL,
                bridge=None,
                frontend_model="qwen-audio-3.1-realtime-flash",
                proxy=None,
            )

    def test_wideband_pcm16_defaults(self):
        a = make_adapter()
        self.assertEqual(a.input_sample_rate, 16000)
        self.assertEqual(a.output_sample_rate, 24000)
        self.assertTrue(a.audio_format.encoding.is_linear_pcm)

    def test_auto_response_is_honestly_audited_unsupported(self):
        a = make_adapter()
        a.configure_auto_response(False)
        self.assertEqual(a.sent, [])
        self.assertFalse(a.audit_records[-1]["supported"])

    def test_errors_redact_credentials(self):
        a = make_adapter()
        with self.assertRaisesRegex(QwenAudioLiveProtocolError, "REDACTED"):
            deliver(a, make_result(), {"type": "error", "error": {"message": "bad key sk-ws-test-secret"}})

    def test_frontend_tool_dedup_across_added_and_done_and_conflict_error(self):
        a = make_adapter()
        r = make_result()
        item = {
            "id": "f0:item_1",
            "type": "function_call",
            "status": "completed",
            "call_id": "f0:call_1",
            "name": "lookup_record",
            "arguments": '{"caller_id": "p01", "record_id": "EMG-001"}',
        }
        deliver(a, r, {"type": "session.event", "event": {"type": "response.output_item.added", "item": item}})
        deliver(a, r, {"type": "session.event", "event": {"type": "response.output_item.done", "item": item}})
        self.assertEqual(len(r.tool_calls), 1)
        self.assertEqual(r.tool_calls[0].id, "f0:call_1")
        self.assertEqual(r.tool_calls[0].arguments, {"caller_id": "p01", "record_id": "EMG-001"})
        self.assertFalse(a.is_output_drained())

        bad_item = dict(item, arguments='{"caller_id": "p02", "record_id": "EMG-001"}')
        with self.assertRaises(QwenAudioLiveProtocolError):
            deliver(a, r, {"type": "session.event", "event": {"type": "response.output_item.done", "item": bad_item}})

    def test_delegation_created_audited_without_fabricating_reply(self):
        a = make_adapter()
        r = make_result()
        deliver(
            a,
            r,
            {"type": "session.delegation.created", "delegation_id": "del_1", "summary": "Check time"},
        )
        self.assertEqual(a.sent, [])
        self.assertEqual(a.audit_records[-1]["kind"], "delegation_created_unhandled")
        self.assertFalse(a.audit_records[-1]["external_backend_llm"])

    def test_continuous_duplex_silence_does_not_keep_turn_active(self):
        a = make_adapter()
        r = make_result()
        sil_b64 = base64.b64encode(b"\x00" * 7680).decode()
        # Idle silence produces no queued chunks and stays drained
        deliver(a, r, {"type": "session.output_audio.delta", "delta": sil_b64, "start_ms": 0, "end_ms": 160})
        self.assertEqual(len(r.agent_audio_chunks), 0)
        self.assertTrue(a.is_output_drained())

        # An isolated single 160 ms voiced click followed immediately by silence is suppressed
        voi_b64 = base64.b64encode(voiced_pcm(7680)).decode()
        deliver(a, r, {"type": "session.output_audio.delta", "delta": voi_b64, "start_ms": 160, "end_ms": 320})
        self.assertEqual(len(r.agent_audio_chunks), 0)
        self.assertFalse(a.is_output_drained())  # onset frame held pending confirmation
        deliver(a, r, {"type": "session.output_audio.delta", "delta": sil_b64, "start_ms": 320, "end_ms": 480})
        self.assertEqual(len(r.agent_audio_chunks), 0)
        self.assertTrue(a.is_output_drained())
        self.assertEqual(a.audit_records[-1]["kind"], "isolated_non_speech_blip_suppressed")

        # Two consecutive voiced 160 ms deltas (>=320 ms) start a turn and flush BOTH frames losslessly
        deliver(a, r, {"type": "session.output_audio.delta", "delta": voi_b64, "start_ms": 480, "end_ms": 640})
        deliver(a, r, {"type": "session.output_audio.delta", "delta": voi_b64, "start_ms": 640, "end_ms": 800})
        self.assertEqual(len(r.agent_audio_chunks), 2)
        self.assertEqual(sum(len(b) for b, _ in r.agent_audio_chunks), 15360)
        self.assertFalse(a.is_output_drained())

        # 3 consecutive silent chunks (including low-level codec noise rms<=80) end the turn cleanly
        for i in range(3):
            deliver(a, r, {"type": "session.output_audio.delta", "delta": sil_b64, "start_ms": 800 + i * 160})
        self.assertFalse(a._turn_active)
        self.assertTrue(a.is_output_drained())

    def test_isolated_blip_before_tool_call_suppressed_while_post_tool_speech_preserved(self):
        a = make_adapter()
        r = make_result()
        sil_b64 = base64.b64encode(b"\x00" * 7680).decode()
        voi_b64 = base64.b64encode(voiced_pcm(7680)).decode()
        # Isolated 160ms blip before tool call -> suppressed when silence follows
        deliver(a, r, {"type": "session.output_audio.delta", "delta": voi_b64, "start_ms": 1000, "end_ms": 1160})
        deliver(a, r, {"type": "session.output_audio.delta", "delta": sil_b64, "start_ms": 1160, "end_ms": 1320})
        item = {
            "id": "f0:item_2", "type": "function_call", "status": "completed",
            "call_id": "f0:call_2", "name": "report_speaker_attribution", "arguments": "{}",
        }
        deliver(a, r, {"type": "session.event", "event": {"type": "response.output_item.added", "item": item}})
        self.assertEqual(len(r.agent_audio_chunks), 0)
        self.assertEqual(len(r.tool_calls), 1)
        # Real speech after tool call (>=2 voiced chunks) is preserved byte-for-byte
        deliver(a, r, {"type": "session.output_audio.delta", "delta": voi_b64, "start_ms": 2000, "end_ms": 2160})
        deliver(a, r, {"type": "session.output_audio.delta", "delta": voi_b64, "start_ms": 2160, "end_ms": 2320})
        self.assertEqual(len(r.agent_audio_chunks), 2)
        self.assertEqual(sum(len(b) for b, _ in r.agent_audio_chunks), 15360)


class AsyncWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_result_sent_via_session_item_create_once(self):
        a = make_adapter()
        r = make_result()
        item = {
            "type": "function_call",
            "status": "completed",
            "call_id": "f0:call_9",
            "name": "lookup",
            "arguments": "{}",
        }
        deliver(a, r, {"type": "session.event", "event": {"type": "response.output_item.added", "item": item}})
        a.send_tool_result("f0:call_9", {"ok": True})
        await a._flush_pending_tool_results()
        self.assertEqual(len(a.sent), 1)
        self.assertEqual(a.sent[0]["type"], "session.item.create")
        self.assertEqual(a.sent[0]["item"]["type"], "function_call_output")
        self.assertEqual(a.sent[0]["item"]["call_id"], "f0:call_9")
        self.assertEqual(json.loads(a.sent[0]["item"]["output"]), {"ok": True})
        self.assertEqual(a._in_flight_calls, set())

        # Identical repeat is no-op; conflicting repeat errors
        a.send_tool_result("f0:call_9", {"ok": True})
        await a._flush_pending_tool_results()
        self.assertEqual(len(a.sent), 1)
        a.send_tool_result("f0:call_9", {"ok": False})
        with self.assertRaises(QwenAudioLiveProtocolError):
            await a._flush_pending_tool_results()

    async def test_pause_mutes_after_1s_and_short_pause_sends_nothing(self):
        a = make_adapter()
        a._paused = ("planning", 200, time.monotonic())
        await a._begin_pause_signal()
        await a._end_pause_signal()
        self.assertEqual(a.sent, [])

        a._paused = ("planning", 400, time.monotonic())
        await a._begin_pause_signal()
        await asyncio.sleep(1.05)
        self.assertEqual([m["type"] for m in a.sent], ["session.input_audio.mute"])
        await a._end_pause_signal()
        self.assertEqual(
            [m["type"] for m in a.sent],
            ["session.input_audio.mute", "session.input_audio.unmute"],
        )

    async def test_paused_silent_duplex_deltas_dropped_while_voiced_retained(self):
        a = make_adapter()
        a._paused = ("planning", 200, time.monotonic())
        a._closed_ack = asyncio.Event()
        frames = [
            json.dumps({"type": "session.output_audio.delta", "delta": base64.b64encode(b"\x00" * 7680).decode()}),
            json.dumps({"type": "session.output_audio.delta", "delta": base64.b64encode(voiced_pcm(7680)).decode()}),
            json.dumps({"type": "session.usage.updated", "usage": {"seconds": 12.5}}),
            json.dumps({"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 13.0}}),
        ]

        class FakeWS:
            def __init__(self, items):
                self._it = iter(items)
            def __aiter__(self):
                return self
            async def __anext__(self):
                try:
                    return next(self._it)
                except StopIteration:
                    raise StopAsyncIteration

        a._closing = True
        a._ws = FakeWS(frames)
        await a._receive()
        self.assertEqual(a._paused_silent_bytes, 7680)
        self.assertEqual(len(a._messages), 1)  # only the voiced frame queued!
        self.assertEqual(a._last_billed_seconds, 13.0)
        self.assertTrue(a._closed_ack.is_set())

    async def test_input_paced_20ms_640b_and_output_capped(self):
        a = make_adapter()
        payload = base64.b64encode(voiced_pcm(19200)).decode()
        msg = {"type": "session.output_audio.delta", "delta": payload, "start_ms": 0, "end_ms": 400}
        a._messages.append((time.monotonic(), msg, len(payload)))
        a._queued_bytes = len(payload)
        t0 = time.monotonic()
        r = await a._async_run_tick(b"\x00" * 6400, 1)
        elapsed = time.monotonic() - t0
        self.assertLessEqual(r.agent_audio_bytes, 9600)
        self.assertTrue(a._buffered_agent_audio)
        self.assertGreaterEqual(elapsed, 0.18)
        self.assertEqual(len(a.sent), 10)
        self.assertTrue(all(m["type"] == "session.input_audio.append" for m in a.sent))
        self.assertTrue(all(len(base64.b64decode(m["audio"])) == 640 for m in a.sent))


if __name__ == "__main__":
    unittest.main()
