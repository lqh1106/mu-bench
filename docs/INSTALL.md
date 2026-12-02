# Installation and deployment

All commands below are reproduction commands. Set `MUBENCH_REPO` to your checkout. Linux, Python 3.10–3.12, Git, `ffmpeg`, `libsndfile1` and backend-specific CUDA/build dependencies are required. Use separate runner, ASR, TTS and model environments under the ignored `env/python/<component>` directory. Weights, keys, endpoint discovery, logs and results stay outside Git.

## Runner and configuration first

For a new checkout:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
bash scripts/bootstrap.sh
env/python/runner/bin/python -m mubench validate --assets
mkdir -p env outputs/services
cp .env.example .env
cp configs/services.env.example env/services.env
cp configs/run.native.example.json local.native.json
cp configs/run.text.example.json local.text.json
```

**Edit `.env` and `env/services.env` before starting any service.** `.env` contains the text API URL/key, local gateway key and any tested-provider credentials. `env/services.env` supplies Python/model paths, devices, ports and addresses; the template has no credentials. `TEXT_BASE_URL` must expose OpenAI-compatible chat completions for the configured simulator/judge model, including JSON output; the text SUT also needs streaming tool calls. The text-track template resolves `TEXT_BASE_URL` directly. Audio templates use the local ASR/text gateway URL and its local key.

Every service and runner terminal must export these settings separately. A gateway reads them **at startup**; editing the file later does not update a running process. In each terminal, after editing the files:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
set -a
source .env
source env/services.env
set +a
```

Create local service tokens without replacing existing ones:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
env/python/runner/bin/python - <<'PY'
from pathlib import Path
import secrets
for name in ('tts', 'minicpm', 'sage'):
    p = Path('outputs/services') / (name + '.key')
    if not p.exists():
        with p.open('x') as f:
            f.write(secrets.token_urlsafe(32))
    p.chmod(0o600)
PY
```

The local gateway key is distinct from the upstream API key. Keep the same gateway key in its server environment and the runner configuration. Real values never belong in templates or Git.

## ASR

Faster-Whisper large-v3 transcribes **played assistant audio**. The included service fixes English, retains VAD/confidence diagnostics and implements the same short-segment policy used by the benchmark. A health response alone does not validate transcription quality; use the known-phrase round trip below when adding a speech server.

In an ASR terminal with the environment block above loaded:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
python3 -m venv env/python/asr
env/python/asr/bin/python -m pip install faster-whisper==1.2.1 ctranslate2==4.8.2 numpy
env/python/asr/bin/python scripts/download_weights.py --model asr --destination "$MUBENCH_REPO/external/weights/asr"
bash scripts/run_asr.sh
```

GPU ASR also requires the CUDA/cuDNN libraries supported by the installed CTranslate2 build. For CPU set `FW_DEVICE=cpu` and `FW_COMPUTE_TYPE=int8` in `env/services.env`.

## TTS

CosyVoice3 uses the bundled voice catalog, 3,200 recordings and frozen case/participant bindings. Its source and available submodule snapshot are under `third_party/models/CosyVoice/source`. Install the upstream dependencies in a separate Python 3.10 environment; the observed compatible stack is listed below.

In a TTS terminal with the environment block loaded:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
python3.10 -m venv env/python/tts
env/python/tts/bin/python -m pip install --upgrade pip
env/python/tts/bin/python -m pip install -r third_party/models/CosyVoice/requirements.txt
env/python/tts/bin/python -m pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 'pydantic>=2.10,<3' soundfile
env/python/tts/bin/python scripts/download_weights.py --model tts --destination "$MUBENCH_REPO/external/weights/tts"
bash scripts/run_tts.sh
```

`TTS_DEVICE` selects `cuda:0`, another visible CUDA device, or `cpu`. The service writes `outputs/services/tts.json`; authenticated readiness is `/health/ready`. Cross-node deployment requires a reachable `TTS_ADVERTISE_HOST`, appropriate `TTS_BIND_HOST`, and shared readable endpoint/token paths. Set `ASR_BASE_URL` to the actual ASR service and the audio run config's gateway URL to the actual gateway. Add private service addresses to `NO_PROXY`; another node's localhost is not a shared endpoint.

## ASR/text gateway

In a gateway terminal with the environment block loaded:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
env/python/runner/bin/python services/gateway.py --host "${GATEWAY_BIND_HOST:-127.0.0.1}" --port "${GATEWAY_PORT:-18992}"
```

The router sends audio to `ASR_BASE_URL` and text to `TEXT_BASE_URL`, with separate queue limits. `text.direct_base_url`, when configured, bypasses the gateway only for text requests; ASR still uses the audio gateway. Configure a key accepted by the selected endpoint.

## Native models and shared checkpoints

[MODELS.md](MODELS.md) lists each model's recipe and additional assets. Example, in a MiniCPM service terminal with the environment block loaded:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
bash scripts/setup_model.sh minicpm
env/python/runner/bin/python scripts/download_weights.py --model minicpm --destination "$MUBENCH_REPO/external/weights/minicpm"
cp configs/models/minicpm.paths.example.json local.minicpm.paths.json
env/python/runner/bin/python -m mubench model-config --model minicpm --paths local.minicpm.paths.json --output outputs/services/minicpm.config.json
CUDA_VISIBLE_DEVICES=0 env/python/minicpm/bin/python services/native/server.py --model minicpm --config "$MUBENCH_REPO/outputs/services/minicpm.config.json" --output-root "$MUBENCH_REPO/outputs/backends/minicpm" --token-file "$MUBENCH_REPO/outputs/services/minicpm.key" --endpoint-file "$MUBENCH_REPO/outputs/services/minicpm.json" --host 127.0.0.1 --advertise-host 127.0.0.1 --port 19000 --max-sessions 1
```

For existing shared checkpoints, use a private model view instead of downloading or patching the shared directory. This example prompts for the actual source; use an unused destination:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
read -r -p 'Existing shared MiniCPM checkpoint directory: ' MUBENCH_SHARED_CHECKPOINT
env/python/runner/bin/python scripts/build_model_view.py --model minicpm --source "$MUBENCH_SHARED_CHECKPOINT" --destination "$MUBENCH_REPO/env/model_views/minicpm"
```

Point the local paths config at the new view. Model weights/data are symlinked; mutable metadata and Python compatibility files are private copies. The builder never writes the source and refuses an existing destination. **Symlinks alone do not enforce read-only target permissions**: use a read-only volume or S3/FUSE mount if kernel-enforced protection is required. Do not point the download helper at a shared checkpoint or the view. Freeze-Omni starts its companion service first; Lychee uses its bundled vLLM 0.6.5 Python additions and spawn/V0 mode. [Sage's separate Python 3.12 stack](SAGE.md) is provided with its current validation status.

## Preflight and service bundle

In the runner terminal with the environment block loaded, check configuration and local dependencies without any network requests:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
env/python/runner/bin/python scripts/preflight_check.py --config local.native.json --offline
```

For a configured GPU node, the optional foreground launcher starts existing ASR/TTS/gateway environments and, if `NATIVE_MODEL` is set in `env/services.env`, its native model service. It performs no installation, downloads or case runs. Keep this terminal open; Ctrl-C stops its own process groups. Logs remain under `outputs/services/logs/`.

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
bash scripts/start_services.sh
```

Once weights have loaded, default preflight performs authenticated service health checks without generation. Explicit probes use text API quota and/or generate a temporary TTS phrase and send it through the actual ASR gateway, releasing the probe registration afterward; they do not write benchmark results. Run from a separate configured terminal:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
set -a
source .env
source env/services.env
set +a
env/python/runner/bin/python scripts/preflight_check.py --config local.native.json
env/python/runner/bin/python scripts/preflight_check.py --config local.native.json --probe-text --probe-speech --timeout 120
```

A native `/health` response checks the service only, not GPU weight loading or decoding. A real one-case smoke is still needed. For text-only runs use `local.text.json`: no ASR/TTS/GPU service is required; `--probe-text` checks JSON support. Tested-provider credentials and realtime streaming support are validated by the corresponding one-case audio smoke.

## Observed compatible environments

The following stacks completed the same Tool-Free smoke case in isolated environments on Linux/H200. These are deployment compatibility observations, not performance results or a claim that every installed package is used by each decoder. Keep per-model environments; mixing these versions into one environment is unsupported.

| Component | Python | Torch | Transformers | vLLM installed |
|---|---|---|---|---|
| MiniCPM-o | 3.10.18 | 2.5.1 | 4.51.3 | 0.6.5 |
| Raon | 3.10.18 | 2.5.1 | 4.57.6 | 0.6.5 |
| PersonaPlex | 3.10.18 | 2.5.1 | 4.57.6 | 0.6.5 |
| Lychee | 3.10.18 | 2.5.1 | 4.57.6 | 0.6.5 + bundled additions |
| Moshi | 3.10.12 | 2.6.0 | 4.52.4 | 0.8.2 |
| Freeze-Omni | 3.10.18 | 2.5.1 | 4.45.2 | 0.6.5 |
| Voila | 3.10.12 | 2.6.0 | 4.49.0 | 0.8.2 |
| FLM-Audio | 3.10.12 | 2.14.1 | 4.51.3 | — |
| CosyVoice3 TTS | 3.10.12 | 2.6.0 | 4.51.3 | 0.8.2 |
| Faster-Whisper ASR | 3.10.12 | 2.9.0+cu128 | 4.57.6 | — |

ASR uses `faster-whisper==1.2.1` / `ctranslate2==4.8.2`; TTS uses `Fun-CosyVoice3-0.5B-2512` with matching Torch/Torchaudio 2.6.0 in the observed environment. The ASR path is CTranslate2, not Transformers inference. Sage is excluded from this completed-smoke matrix until its GPU audio episode is validated.

## Running, ablations and recovery

Cloud-provider credentials and model IDs are set in the corresponding `configs/run.*.example.json`; MOSS requires one fixed-key endpoint per lane. Start with a single named case and `--workers 1` as shown in README. Text runs use [TEXT_TRACK.md](TEXT_TRACK.md). Recompile ablations after changing shared case/scoring code, before testing:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
env/python/runner/bin/python scripts/compile_ablations.py
```

Offline recovery never replays the tested model. Supply a complete evidence directory and the matching transport/profile. Text input must have reached `phase.json: judge`; an already completed scored text episode is also eligible. Interaction-time snapshots without this handoff are rejected. New results stay in `judge_resume_*` until explicitly adopted; original evidence is preserved.

For CSV summaries, supply the experiment output root (containing model/subset/group/formal). The default includes complete published results, with counts of run_valid=true/false/unknown; this flag also measures event realization and is not an infrastructure-success flag. `--run-valid-only` is an explicit alternative population. ATC is averaged per case; inapplicable Equity stays absent. Reproduction commands:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
env/python/runner/bin/python -m mubench.summary --root outputs --output outputs/summary.csv
env/python/runner/bin/python -m mubench.summary --root outputs --output outputs/summary_run_valid.csv --run-valid-only
```

The release checks can use a separate writable artifact directory via `MUBENCH_TEST_OUTPUT`. Reproduction command:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
export MUBENCH_TEST_OUTPUT="$MUBENCH_REPO/outputs/release_tests_local"
bash scripts/check_release.sh
```
