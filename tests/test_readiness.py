"""Exercise publication tooling without model/API calls or shared-weight writes."""
from pathlib import Path
import argparse
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mubench.config import load
from mubench.evidence import validate_judge_input
from mubench.summary import aggregate


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReadinessTests(unittest.TestCase):
    def test_text_template_uses_exported_endpoint(self):
        with patch.dict(os.environ, TEXT_BASE_URL='http://text.test/v1', TEXT_API_KEY='test-secret'):
            d = load(ROOT / 'configs/run.text.example.json')
        self.assertEqual(d['text']['base_url'], 'http://text.test/v1')

    def test_unfinished_text_is_rejected_before_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            (r / 'phase.json').write_text('{"phase":"interaction"}')
            with self.assertRaisesRegex(ValueError, 'handoff'):
                validate_judge_input(r, 'text')
            self.assertEqual(list(r.glob('judge_resume_*')), [])

    def test_text_handoff_and_completed_rejudging(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            files = ['reviewed_case.json', 'final_trace.before_judge.json',
                     'assistant_turns.before_judge.json', 'tool_log.before_judge.json',
                     'registration_text.json', 'text_transport_marker.json', 'history.json']
            for name in files:
                (r / name).write_text('{}')
            (r / 'phase.json').write_text('{"phase":"judge"}')
            validate_judge_input(r, 'text')
            (r / 'phase.json').write_text('{"phase":"complete"}')
            (r / 'score.json').write_text('{"task_success":false}')
            validate_judge_input(r, 'text')
            (r / 'score.json').write_text('{}')
            with self.assertRaises(ValueError):
                validate_judge_input(r, 'text')

    def test_summary_per_case_coordination_and_explicit_validity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, valid, iso, equity, success in [(0, False, 1, None, False), (1, True, 0, 0, True)]:
                d = root / 'model/tool_free/baseline/formal' / ('case' + str(index) + '__g-small__a-clean__c-strong')
                d.mkdir(parents=True)
                (d / 'release_receipt.json').write_text('{"complete":true}')
                (d / 'score.json').write_text(json.dumps({'task_success': success, 'run_valid': valid}))
                (d / 'rice_score.json').write_text(json.dumps({'routing_score': .5, 'continuity_score': .25, 'isolation_score': iso, 'equity_score': equity}))
            rows, skipped = aggregate(root)
            row = next(r for r in rows if r['variant'] == 'overall')
            self.assertEqual(row['cases'], 2)
            self.assertEqual(row['coordination_pct'], 50)
            self.assertEqual(row['run_valid_false'], 1)
            self.assertEqual(row['task_success_pct'], 50)
            rows, skipped = aggregate(root, True)
            row = next(r for r in rows if r['variant'] == 'overall')
            self.assertEqual(row['cases'], 1)
            self.assertEqual(row['task_success_pct'], 100)
            self.assertEqual(len(skipped), 1)

    def test_view_preserves_shared_source_and_patches_private_code(self):
        view = script('build_model_view')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'shared'; source.mkdir(); overlay = root / 'overlay'; overlay.mkdir()
            (source / 'weights.safetensors').write_bytes(b'original weights')
            (source / 'model.py').write_text('original code')
            (overlay / 'model.py').write_text('compatible code')
            destination = root / 'view'
            view.build(source, destination, overlay)
            self.assertTrue((destination / 'weights.safetensors').is_symlink())
            self.assertFalse((destination / 'model.py').is_symlink())
            self.assertEqual((destination / 'model.py').read_text(), 'compatible code')
            self.assertEqual((source / 'model.py').read_text(), 'original code')
            self.assertEqual((source / 'weights.safetensors').read_bytes(), b'original weights')
            with self.assertRaises(FileExistsError):
                view.build(source, destination, overlay)
            with self.assertRaises(ValueError):
                view.build(source, source / 'nested')

    def test_preflight_health_and_json_probe_do_not_leak_secrets(self):
        preflight = script('preflight_check')
        hits = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                hits.append(self.path)
                n = int(self.headers['Content-Length']); body = json.loads(self.rfile.read(n))
                self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers()
                self.wfile.write(json.dumps({'choices': [{'message': {'content': '{"ok":true}'}}]}).encode())
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                config = Path(tmp) / 'run.json'
                config.write_text(json.dumps({'text': {'base_url': 'http://127.0.0.1:' + str(server.server_port) + '/v1', 'api_key': 'do-not-print-this-secret'}, 'sut': {'transport': 'text', 'provider': 'chat'}}))
                args = argparse.Namespace(config=str(config), offline=False, probe_text=False, probe_speech=False, timeout=2)
                checks = preflight.run(args)
                self.assertFalse(hits)
                args.probe_text = True
                checks = preflight.run(args)
                self.assertEqual(hits, ['/v1/chat/completions'])
                self.assertNotIn('do-not-print-this-secret', json.dumps(checks))
                self.assertTrue(all(row['passed'] for row in checks))
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_speech_probe_uses_gateway_and_releases_registration(self):
        import hashlib
        preflight = script('preflight_check')
        calls = []
        pcm = b'\x01\x00' * 16000
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append((self.path, body))
                self.send_response(200)
                if self.path.endswith('/synthesize'):
                    self.send_header('X-Sample-Rate', '16000')
                    self.send_header('X-PCM-SHA256', hashlib.sha256(pcm).hexdigest())
                    self.end_headers(); self.wfile.write(pcm); return
                self.send_header('Content-Type', 'application/json'); self.end_headers()
                if self.path.endswith('/register'):
                    out = {'registration_id': 'probe-registration'}
                elif self.path.endswith('/chat/completions'):
                    out = {'choices': [{'message': {'content': json.dumps({'text': 'This is a speech service check.'})}}]}
                else:
                    out = {'released': True}
                self.wfile.write(json.dumps(out).encode())
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            base = 'http://127.0.0.1:' + str(server.server_port)
            result = preflight.speech_probe({'base_url': base}, 'test-key',
                     {'base_url': base + '/v1', 'api_key': 'gateway-key'},
                     'tool_free', 'airline_04_gate_announcement_collision__g-small__a-clean__c-strong', 2)
            self.assertTrue(result['asr_phrase_matched'])
            self.assertEqual([p for p, body in calls], ['/mu/v1/tts/cases/register', '/mu/v1/tts/synthesize', '/v1/chat/completions', '/mu/v1/tts/cases/release'])
            self.assertIn('input_audio', calls[2][1]['messages'][0]['content'][0])
            self.assertTrue(calls[0][1]['run_namespace'].startswith('preflight-'))
        finally:
            server.shutdown(); server.server_close(); thread.join()

    @unittest.skipUnless(Path('/proc').exists(), 'Linux process-group lifecycle')
    def test_service_launcher_stops_only_its_own_children(self):
        import shutil
        import signal
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'scripts').mkdir(); (root / 'services').mkdir()
            (root / 'env/python/runner/bin').mkdir(parents=True)
            (root / 'env/python/runner/bin/python').symlink_to(sys.executable)
            shutil.copyfile(ROOT / 'scripts/start_services.sh', root / 'scripts/start_services.sh')
            (root / '.env').write_text('TEXT_API_KEY=dummy\nTEXT_BASE_URL=http://127.0.0.1:9/v1\nMUBENCH_GATEWAY_KEY=dummy\n')
            (root / 'env/services.env').write_text('')
            for name in ('asr', 'tts'):
                (root / 'scripts' / ('run_' + name + '.sh')).write_text('exec sleep 60\n')
            (root / 'services/gateway.py').write_text('import time; time.sleep(60)\n')
            proc = subprocess.Popen(['bash', str(root / 'scripts/start_services.sh')],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            children = []
            try:
                self.assertIn('Services starting', proc.stdout.readline())
                children = [int(v) for v in subprocess.check_output(['ps', '-o', 'pid=', '--ppid', str(proc.pid)]).split()]
                self.assertGreaterEqual(len(children), 3)
                proc.terminate(); proc.wait(timeout=12)
                self.assertEqual(proc.returncode, 143)
                for pid in children:
                    stat = Path('/proc') / str(pid) / 'stat'
                    self.assertFalse(stat.exists() and stat.read_text().rsplit(') ', 1)[1].split()[0] != 'Z')
            finally:
                if proc.poll() is None:
                    proc.kill(); proc.wait()
                proc.stdout.close(); proc.stderr.close()


if __name__ == '__main__':
    unittest.main()
