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


if __name__ == "__main__":
    unittest.main()
