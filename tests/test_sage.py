"""Check source routing and logical timers without loading model weights."""
import importlib.util
import json
from pathlib import Path
import sys
from concurrent.futures import Future
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mubench.config import activate, profile
activate(profile("native", "tool_free"))
sys.path.insert(0, str(ROOT / "third_party/models/Sage-Interaction/source/demo"))


class SageBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("sage_bridge", ROOT / "adapters/native/sage/loader.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.backend_class = module.SageNative
        cls.noise_config = staticmethod(module.official_noise_filter_config)

    def make(self):
        backend = self.backend_class.__new__(self.backend_class)
        backend.cfg = json.loads((ROOT / "third_party/models/Sage-Interaction/source/demo/config.example.json").read_text())
        backend.pending, backend.queries = [], set()
        backend.logical_ms = 1000
        backend.awaiting_ack = backend.native_speaking = False
        backend.speech_complete = True
        backend.output_until_ms = 0
        return backend

    def test_timer_uses_media_time(self):
        backend = self.make()
        events = []
        backend._submit("Remind me in 10 seconds to check the oven", events)
        self.assertEqual(backend.pending[0]["due_ms"], 11000)
        self.assertEqual(backend._ready(), [])
        backend.logical_ms = 11000
        self.assertEqual(backend._ready()[0]["payload"]["event"], "time_up")

    def test_backend_error_is_technical(self):
        backend = self.make()
        future = Future()
        future.set_exception(TimeoutError("backend timeout"))
        backend.pending = [{"future": future}]
        with self.assertRaises(TimeoutError):
            backend._ready()

    def test_result_waits_for_committed_playback(self):
        backend = self.make()
        backend.pending = [{"payload": {"content": "answer"}, "event": "envelope"}]
        backend.output_until_ms = 2000
        self.assertEqual(backend._ready(), [])
        backend.logical_ms = 2000
        self.assertEqual(backend._ready()[0]["event"], "envelope")

    def test_duplicate_delegation_not_reexecuted(self):
        backend = self.make()
        backend.queries.add("pending question")
        events = []
        backend._submit("pending question", events)
        self.assertEqual(events[0]["type"], "sage_delegate_duplicate")
        self.assertEqual(backend.pending, [])

    def test_completed_timers_do_not_exhaust_concurrent_slots(self):
        backend = self.make()
        for index in range(6):
            events = []
            backend._submit(f"Remind me in 1 second about item {index}", events)
            backend.logical_ms += 1000
            self.assertEqual(backend._ready()[0]["payload"]["status"], "ok")
            self.assertEqual(backend.queries, set())

    def test_completed_query_can_be_submitted_again(self):
        backend = self.make()
        query = "Remind me in 1 second to check the oven"
        backend._submit(query, [])
        backend.logical_ms += 1000
        backend._ready()
        events = []
        backend._submit(query, events)
        self.assertEqual(events[0]["type"], "sage_delegate_request")

    def test_backend_completion_frees_slot_before_playback_finishes(self):
        backend = self.make()
        for index in range(4):
            future = Future()
            future.set_result({"payload": {"content": "answer"}, "event": "envelope"})
            query = f"query {index}"
            backend.queries.add(query)
            backend.pending.append({"future": future, "query": query})
        backend.output_until_ms = 10000
        self.assertEqual(backend._ready(), [])
        events = []
        backend._submit("Remind me in 1 second to check the oven", events)
        self.assertEqual(events[0]["type"], "sage_delegate_request")
        self.assertEqual(len(backend.pending), 5)

    def test_four_still_pending_queries_keep_the_official_limit(self):
        backend = self.make()
        for index in range(4):
            backend._submit(f"Remind me in 10 seconds about item {index}", [])
        backend._submit("Remind me in 10 seconds about the extra item", [])
        self.assertEqual(backend.pending[-1]["payload"]["status"], "error")

    def test_old_undelivered_result_does_not_release_a_repeated_active_query(self):
        backend = self.make()
        query = "Remind me in 1 second to check the oven"
        backend._submit(query, [])
        backend.logical_ms += 1000
        backend.output_until_ms = 10000
        self.assertEqual(backend._ready(), [])
        backend._submit(query, [])
        backend._release_completed_queries()
        self.assertIn(query, backend.queries)
        events = []
        backend._submit(query, events)
        self.assertEqual(events[0]["type"], "sage_delegate_duplicate")

    def test_noise_model_is_required_instead_of_silent_webrtc_fallback(self):
        from types import SimpleNamespace
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = SimpleNamespace(submodule_search_locations=[str(root)])
            with patch("importlib.util.find_spec", return_value=spec):
                with self.assertRaises(FileNotFoundError):
                    self.noise_config({"enable_input_noise_filter": True})
                model = root / "data/silero_vad.onnx"
                model.parent.mkdir()
                model.write_bytes(b"fixture")
                config = self.noise_config({"enable_input_noise_filter": True})
                self.assertEqual(config["input_noise_speech_model"], str(model))


if __name__ == "__main__":
    unittest.main()
