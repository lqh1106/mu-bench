#!/usr/bin/env python3
"""Read-only local/health checks; optional probes generate text/audio, not benchmark results."""
from pathlib import Path
import argparse
import base64
import importlib.util
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mubench.config import load


def api_url(base):
    base = base.rstrip('/')
    return base + ('/chat/completions' if base.endswith('/v1') else '/v1/chat/completions')


def request(url, key='', payload=None, timeout=15, binary=False):
    headers = {'Authorization': 'Bearer ' + key} if key else {}
    data = None if payload is None else json.dumps(payload).encode()
    if data is not None:
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError('Probe response exceeds 8 MiB')
        return (raw, dict(r.headers)) if binary else json.loads(raw)


def discovery(path):
    d = load(path)
    key = Path(d['api_key_file']).read_text().strip() if d.get('api_key_file') else ''
    return d, key


def speech_probe(endpoint, key, text_cfg, subset, case_id, timeout):
    case = json.loads((ROOT / 'cases' / subset / (case_id + '.json')).read_text())
    bindings = json.loads((ROOT / 'assets/voices/bindings.json').read_text())
    namespace = 'preflight-' + uuid.uuid4().hex
    base = endpoint['base_url'].rstrip('/')
    profiles = [dict(user_id=u['user_id'], voice_id=u['voice']['voice_id'],
                     accent_label=u['voice'].get('accent_label'),
                     speaking_style=u['voice'].get('speaking_style')) for u in case['users']]
    registration = request(base + '/mu/v1/tts/cases/register', key,
                           dict(run_namespace=namespace, case_id=case_id,
                                assignment_seed=bindings['assignment_seed'], profiles=profiles), timeout)
    identity = dict(run_namespace=namespace, case_id=case_id,
                    registration_id=registration['registration_id'])
    try:
        pcm, headers = request(base + '/mu/v1/tts/synthesize', key,
                               dict(identity, voice_id=profiles[0]['voice_id'],
                                    text='This is a speech service check.'), timeout, binary=True)
        sr = int(next(v for k, v in headers.items() if k.lower() == 'x-sample-rate'))
        digest = next((v for k, v in headers.items() if k.lower() == 'x-pcm-sha256'), '')
        if hashlib.sha256(pcm).hexdigest() != digest:
            raise ValueError('TTS PCM hash mismatch')
        if sr != 16000 or not pcm or len(pcm) % 2:
            raise ValueError('TTS probe did not return 16 kHz PCM16')
        wav = io.BytesIO()
        with wave.open(wav, 'wb') as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr); f.writeframes(pcm)
        # Route through the same gateway as online simulator/final ASR, not the text-only override.
        result = request(api_url(text_cfg['base_url']), text_cfg['api_key'],
                         {'model': 'gpt-audio-1.5', 'messages': [{'role': 'user', 'content': [
                             {'type': 'input_audio', 'input_audio': {
                                 'data': base64.b64encode(wav.getvalue()).decode(), 'format': 'wav'}}]}]}, timeout)
        content = result['choices'][0]['message']['content']
        data = json.loads(content) if isinstance(content, str) else content
        transcript = data.get('text', '')
        words = set(''.join(c.lower() if c.isalpha() else ' ' for c in transcript).split())
        if not {'speech', 'service', 'check'} <= words:
            raise ValueError('ASR did not recover the known English probe phrase')
        return {'tts_pcm_bytes': len(pcm), 'sample_rate': sr, 'asr_phrase_matched': True}
    finally:
        request(base + '/mu/v1/tts/cases/release', key, identity, timeout)


def run(args):
    checks = []
    def check(name, fn):
        try:
            value = fn()
            checks.append({'check': name, 'passed': True, 'detail': value})
            return value
        except Exception as exc:
            # Avoid printing provider bodies, signed URLs, or resolved API key values.
            detail = 'HTTP ' + str(exc.code) if isinstance(exc, urllib.error.HTTPError) else type(exc).__name__
            if isinstance(exc, ValueError) and str(exc).startswith('Missing environment variable:'):
                detail = str(exc)
            checks.append({'check': name, 'passed': False, 'error': detail})
            return None
    cfg = check('configuration_and_environment', lambda: load(args.config))
    # Resolved config may contain keys: never put it into the report.
    if cfg is not None:
        checks[-1]['detail'] = 'resolved; secret values omitted'
    for name in ('pydantic', 'numpy', 'httpx', 'websockets'):
        def available(name=name):
            if importlib.util.find_spec(name) is None:
                raise ImportError(name)
            return 'available'
        check('runner_dependency_' + name, available)
    if cfg is None:
        return checks
    audio = cfg['sut'].get('transport', 'audio') == 'audio'
    if audio:
        check('ffmpeg', lambda: shutil.which('ffmpeg') or (_ for _ in ()).throw(FileNotFoundError()))
    if not audio and args.probe_speech:
        checks.append({'check': 'speech_probe', 'passed': False, 'error': 'Speech probes require an audio configuration'})
        return checks
    if args.offline:
        paths = []
        if audio:
            paths.append(('tts_discovery', cfg['speech']['tts_endpoint']))
            if cfg['sut']['provider'] in ('native', 'moss'):
                paths += [('sut_discovery_' + str(i), path) for i, path in enumerate(cfg['sut'].get('endpoints') or [cfg['sut'].get('endpoint_file')])]
        for name, path in paths:
            found = check(name, lambda path=path: discovery(path))
            if found is not None:
                checks[-1]['detail'] = 'endpoint and key file readable'
        return checks
    text = cfg['text']
    # Gateway health applies to audio only. A generic text provider need not implement /health.
    if audio:
        parsed = urllib.parse.urlsplit(text['base_url'])
        gateway = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, '/health', '', ''))
        health = check('gateway_health', lambda: request(gateway, text['api_key'], timeout=args.timeout))
        if health is not None:
            checks[-1]['detail'] = {'ok': health.get('ok')}
            checks[-1]['passed'] = health.get('ok') is True
        asr_base = args.asr_url or os.environ.get('ASR_BASE_URL')
        if asr_base:
            health = check('asr_health', lambda: request(asr_base.rstrip('/') + '/health', timeout=args.timeout))
            if health is not None:
                language = health.get('gate_config', {}).get('language')
                checks[-1]['detail'] = {'ok': health.get('ok'), 'language': language, 'backend': health.get('asr_backend')}
                checks[-1]['passed'] = health.get('ok') is True and language == 'en'
        else:
            checks.append({'check': 'asr_health', 'passed': False, 'error': 'Set ASR_BASE_URL or --asr-url'})
        found = check('tts_discovery', lambda: discovery(cfg['speech']['tts_endpoint']))
        if found is not None:
            endpoint, key = found
            checks[-1]['detail'] = 'endpoint and key file readable'
            health = check('tts_ready', lambda: request(endpoint['base_url'].rstrip('/') + '/health/ready', key, timeout=args.timeout))
            if health is not None:
                checks[-1]['detail'] = {'ready': health.get('ready')}
                checks[-1]['passed'] = health.get('ready') is True
            if args.probe_speech:
                check('tts_asr_round_trip', lambda: speech_probe(endpoint, key, text, args.subset, args.case, args.timeout))
        if cfg['sut']['provider'] in ('native', 'moss'):
            for index, path in enumerate(cfg['sut'].get('endpoints') or [cfg['sut'].get('endpoint_file')]):
                found = check('sut_discovery_' + str(index), lambda path=path: discovery(path))
                if found is not None:
                    endpoint, key = found
                    checks[-1]['detail'] = 'endpoint and key file readable'
                    health = check('sut_health_' + str(index), lambda: request(endpoint['base_url'].rstrip('/') + '/health', key, timeout=args.timeout))
                    if health is not None:
                        checks[-1]['detail'] = {'ok': health.get('ok'), 'model_step_performed': health.get('model_step_performed')}
                        checks[-1]['passed'] = health.get('ok') is True
    if args.probe_text:
        def probe():
            payload = {'model': text.get('model', 'gpt-6-luna'), 'messages': [
                {'role': 'user', 'content': 'Return a JSON object with ok set to true.'}],
                'response_format': {'type': 'json_object'}}
            d = request(api_url(text.get('direct_base_url') or text['base_url']), text['api_key'], payload, args.timeout)
            if json.loads(d['choices'][0]['message']['content']).get('ok') is not True:
                raise ValueError('JSON probe failed')
            return 'valid JSON response'
        check('text_json_probe', probe)
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--offline', action='store_true', help='No network requests')
    p.add_argument('--probe-text', action='store_true', help='One text API request; may incur usage')
    p.add_argument('--probe-speech', action='store_true', help='Generate one phrase and transcribe it; uses speech compute/cache')
    p.add_argument('--asr-url')
    p.add_argument('--timeout', type=float, default=30)
    p.add_argument('--subset', choices=('tool_free', 'tool_augmented'), default='tool_free')
    p.add_argument('--case', default='airline_04_gate_announcement_collision__g-small__a-clean__c-strong')
    args = p.parse_args()
    if args.timeout <= 0:
        p.error('--timeout must be positive')
    if args.offline and (args.probe_text or args.probe_speech):
        p.error('Active probes cannot be combined with --offline')
    checks = run(args)
    passed = all(row['passed'] for row in checks)
    print(json.dumps({'passed': passed, 'checks': checks, 'benchmark_results_written': False}, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
