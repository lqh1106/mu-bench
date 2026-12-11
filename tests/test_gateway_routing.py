"""Internal ASR bypasses external proxies while text keeps proxy routing."""
import importlib.util
import json
import os
from pathlib import Path
import threading
import time
import unittest
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class GatewayRoutingTests(unittest.TestCase):
    def test_upstream_disconnect_returns_http_error_instead_of_empty_connection(self):
        env = dict(MUBENCH_GATEWAY_KEY="fixture-client", TEXT_API_KEY="fixture-upstream",
                   TEXT_BASE_URL="http://upstream.invalid/v1", ASR_BASE_URL="http://asr.invalid")
        with patch.dict(os.environ, env):
            spec = importlib.util.spec_from_file_location("gateway_reset_fixture", ROOT / "services/gateway.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        server = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            for error, expected in [(ConnectionResetError("reset"), 502),
                                    (BrokenPipeError("upstream write failed"), 502),
                                    (TimeoutError("upstream timeout"), 504)]:
                request = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    data=json.dumps({"model": "gpt-6-luna-azure", "messages": []}).encode(),
                    headers={"Authorization": "Bearer fixture-client", "Content-Type": "application/json"})
                with patch.object(module.urllib.request, "urlopen", side_effect=error), patch("builtins.print") as log:
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        client.open(request, timeout=5)
                    self.assertEqual(caught.exception.code, expected)
                    body = json.loads(caught.exception.read())
                    self.assertEqual(body["exception_type"], type(error).__name__)
                    self.assertEqual(caught.exception.headers["X-MuBench-Request-ID"], body["request_id"])
                    recorded = json.loads(log.call_args.args[0])
                    self.assertEqual(recorded["request_id"], body["request_id"])
                    self.assertNotIn("fixture-upstream", json.dumps(recorded))
            deadline = time.monotonic() + 2.0
            while module.STATE["text"]["active"] and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(module.STATE["text"]["active"], 0)
            self.assertEqual(module.STATE["text"]["errors"], 3)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_internal_asr_is_direct_under_external_proxy_environment(self):
        hits = []
        payloads = []

        def handler(label):
            class Endpoint(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_POST(self):
                    payloads.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0")))))
                    hits.append(label)
                    body = json.dumps({"route": label}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
            return Endpoint

        backend = ThreadingHTTPServer(("127.0.0.1", 0), handler("asr"))
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), handler("proxy"))
        servers = [backend, proxy]
        threads = []
        for server in servers:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            threads.append(thread)
        try:
            # Empty bypass list deliberately reproduces urllib's proxy route.
            env = dict(MUBENCH_GATEWAY_KEY="fixture", TEXT_API_KEY="fixture-text",
                       TEXT_BASE_URL="http://text-provider.invalid/v1",
                       ASR_BASE_URL=f"http://127.0.0.1:{backend.server_port}",
                       TEXT_REASONING_EFFORTS='{"gpt-6-luna-azure":"none"}',
                       HTTP_PROXY=f"http://127.0.0.1:{proxy.server_port}", NO_PROXY="")
            with patch.dict(os.environ, env, clear=True):
                spec = importlib.util.spec_from_file_location("gateway_fixture", ROOT / "services/gateway.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                gateway = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
                servers.append(gateway)
                thread = threading.Thread(target=gateway.serve_forever, daemon=True)
                thread.start()
                threads.append(thread)
                client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                # Ensure the text path constructs an opener with this test's proxy env.
                with patch.object(urllib.request, "_opener", None):
                    for payload, expected in [
                        ({"model": "gpt-audio-1.5", "messages": []}, "asr"),
                        ({"model": "gpt-6-luna", "messages": []}, "proxy"),
                        ({"model": "gpt-6-luna-azure", "temperature": 0.2, "messages": []}, "proxy"),
                        ({"model": "deepseek-v4.1-flash", "temperature": 0.3, "messages": []}, "proxy"),
                        ({"model": "gpt-6-luna-azure", "reasoning_effort": "low", "messages": []}, "proxy"),
                    ]:
                        request = urllib.request.Request(
                            f"http://127.0.0.1:{gateway.server_port}/v1/chat/completions",
                            data=json.dumps(payload).encode(),
                            headers={"Authorization": "Bearer fixture", "Content-Type": "application/json"})
                        with client.open(request, timeout=5) as response:
                            self.assertEqual(json.load(response)["route"], expected)
                self.assertEqual(hits, ["asr", "proxy", "proxy", "proxy", "proxy"])
                self.assertEqual(payloads[2]["temperature"], 0.2)
                self.assertEqual(payloads[2]["reasoning_effort"], "none")
                self.assertEqual(payloads[3]["temperature"], 0.3)
                self.assertNotIn("reasoning_effort", payloads[3])
                self.assertEqual(payloads[4]["reasoning_effort"], "low")
        finally:
            for server in reversed(servers):
                server.shutdown()
                server.server_close()
            for thread in threads:
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
