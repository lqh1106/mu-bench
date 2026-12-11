# Sage-Interaction

Sage is an audio-native 9B frontend with an optional asynchronous reasoning backend.
This repository supports both **Tool-Free** (`configs/models/sage.json`) and
**Tool-Augmented** (`configs/models/sage_tools.json` + `adapters/native/sage_tools/`)
evaluation using the same case catalog, participant simulator, speech services,
logical-time limits, closure controller, final audio transcription, and judge as
other native agents:

- **`Sage-Interaction` (`sage`, frontend-only, `MUBENCH_SAGE_DELEGATION_MODE=0`)**: pure 9B frontend speech & direct tool calling (no external LLM backbone).
- **`Sage-Interaction (DeepSeek-V4.1-Flash)` (`sage_tools`, `MUBENCH_SAGE_DELEGATION_MODE=1a`)**: 9B frontend emitting `<|delegate|>` requests executed by the runner-side `SageToolAdapter` against μ-Bench's real virtual-tool and authorization engine, with spoken answers delivered back via `deliver_delegate`.

Auxiliary-input ablations (`serial`, `serial_identity`, `serial_identity_semantics`) are not implemented for Sage.

**Validation status:** End-to-end GPU audio episodes on both Tool-Free and Tool-Augmented tracks (including isolated `sage_tools` service wrapper & release call-chain verification) have been validated.

## Official implementation and defaults

The vendor code is copied unmodified from
[InternLM/Sage-Interaction](https://github.com/InternLM/Sage-Interaction), pinned
by `third_party/models/Sage-Interaction/UPSTREAM.json`. Its license is retained.
The released checkpoint is [internlm/Sage-Interaction](https://huggingface.co/internlm/Sage-Interaction).
The bridge imports the official `VoiceEngine`, action decoder, spoken-query
router, noise classifier, and backend request/response envelopes.

The published defaults include BF16 with SDPA; 16 kHz mono input in one-second
units; 24 kHz native speech output; greedy text decoding with temperature 0,
top-p 1, top-k 100 and 20 speech text tokens per unit; native speech interruption;
frontend and speech seed 20261028; and the shipped frontend prompt. Backend
defaults are `deepseek-v4.1-flash`, temperature 0.3, thinking enabled, reasoning
effort 10, and a 420-second timeout. Backend API credentials are supplied locally,
separately from the simulator/judge credentials. Record the actual backend model
and checkpoint revision when publishing scores: these are system-level results,
not a frontend-only 9B result.

The bridge makes transport changes required by the existing benchmark: no live
microphone or browser queue drops; model state advances only for submitted PCM;
planning/TTS pauses retain the same frontend/codec objects; output from a completed
unit is buffered on the shared media clock. The native input noise classifier
is preserved. Acoustic playback echo suppression has no source signal in the
benchmark's isolated user-only input stream. Subunit browser dispatch is replaced
by the same one-second output boundary used for MiniCPM. Relative reminders are
scheduled on **logical time**, so simulator/TTS wall-clock pauses do not make a
timer expire early. The shared episode limit is 1800 logical seconds and the
bilateral silence cap is 600 seconds, rather than the browser demo's 900-second
wall-clock session limit. Native interruption cancels only unplayed audio.

Only the frontend's own delegate query is sent to its backend; no case design,
participant table, goals, private facts, future events, ASR transcript, or judge
answer is added. Generated text remains diagnostic. All scoring and simulator
observations use the shared ASR over committed audio. API faults produce technical
errors with retained evidence rather than fabricated backend answers.

## Installation

Requires Linux, a BF16-capable NVIDIA GPU, Python 3.12 and CUDA 12.8 (including
the toolkit if building flash-attention). Use an isolated environment.

**Reproduction commands; not automatic installation instructions:**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
export MODEL_PYTHON=python3.12
export PYTHONDONTWRITEBYTECODE=1
cd "$MUBENCH_REPO"
bash scripts/setup_model.sh sage
env/python/runner/bin/python scripts/download_weights.py \
  --model sage --destination "$MUBENCH_REPO/external/weights/sage"
```

The H-cluster S3/Run:ai guide documents loading **vLLM-supported** architectures;
it does not provide Sage's audio frontend, action decoder or speech codec.
Do not substitute a text-only `vllm serve` endpoint for Sage duplex inference.
An available S3 checkpoint can instead be exposed as a read-only POSIX mount;
all shards, model code and speech assets must be present. The official loader
then opens this mount with `local_files_only`, without changing its model loading
or inference implementation. `scripts/mount_sage_s3.sh` uses rclone and FUSE,
with disk caching disabled. Use a mountpoint on the GPU node's temporary/local
filesystem, not GPFS. Normal kernel/read buffers reside in memory. Credentials
use the existing AWS environment chain; use anonymous mode only for a bucket
that has been verified to allow anonymous reads. There are no S3 write/delete
operations in this integration.

**Reproduction commands, on the allocated GPU node with rclone/FUSE installed:**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
read -r -p 'Sage checkpoint S3 URI: ' SAGE_S3_URI
read -r -p 'S3 endpoint URL: ' SAGE_S3_ENDPOINT
export SAGE_S3_URI SAGE_S3_ENDPOINT
export SAGE_MODEL_DIR=/tmp/mubench-sage-s3
export SAGE_S3_ANONYMOUS=1
bash scripts/mount_sage_s3.sh
```

For a private bucket, set `SAGE_S3_ANONYMOUS=0` and configure the authorized AWS
credential chain before mounting. Set `model_path` in the local Sage paths
configuration to the actual `SAGE_MODEL_DIR`; do not point it at a deleted local
download or pass an S3 URI to a filesystem-only loader. Unmount with the system
FUSE unmount command before releasing the node.

Set `ref_audio` to a real voice-reference WAV using the official reference-voice
option. Check that the chosen checkpoint includes its documented default
`system_ref_audio.wav`; if absent, provide an explicit reference and record it.
It is an assistant voice sample, never a benchmark participant identity sample.

## Configuration and serving

Copy `configs/sage.backend.example.json` to `outputs/services/sage.backend.json`.
Set its actual API base, model, and `api_key_file`; the referenced key file must
be readable only by the service owner. Do not write keys into tracked configs.
Copy `configs/models/sage.paths.example.json` to
`outputs/services/sage.paths.json` and set the checkpoint, vendored repository,
reference WAV and local backend config paths. Model-config expands repository
variables in the paths file. Backend key-file paths also support `${REPO_ROOT}`.

**Reproduction commands, after configuring those local files:**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0
cd "$MUBENCH_REPO"
env/python/runner/bin/python -m mubench model-config --model sage \
  --paths "$MUBENCH_REPO/outputs/services/sage.paths.json" \
  --output "$MUBENCH_REPO/outputs/services/sage.config.json"
env/python/sage/bin/python services/native/server.py --model sage \
  --config "$MUBENCH_REPO/outputs/services/sage.config.json" \
  --output-root "$MUBENCH_REPO/outputs/backends/sage" \
  --token-file "$MUBENCH_REPO/outputs/services/sage.key" \
  --endpoint-file "$MUBENCH_REPO/outputs/services/sage.json" \
  --host 127.0.0.1 --advertise-host 127.0.0.1 --port 19008 --max-sessions 1
```

Create a random `sage.key` local service token before starting, as for the other
native services. Deploy ASR/TTS/gateway using `docs/INSTALL.md`. Copy
`configs/run.sage.example.json` to `outputs/services/sage.run.json`, resolve the
speech and text endpoints, and use a new output root. A gateway health response
alone does not test the model; first-session creation loads the checkpoint.

**Reproduction command, one smoke case with no automatic continuation:**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
export PYTHONDONTWRITEBYTECODE=1
cd "$MUBENCH_REPO"
env/python/runner/bin/python -m mubench run \
  --config "$MUBENCH_REPO/outputs/services/sage.run.json" \
  --subset tool_free \
  --case airline_04_gate_announcement_collision__g-small__a-clean__c-strong \
  --workers 1
```

Verify final stereo audio, registration and formal event delivery, assistant ASR,
the `sage_native_state`/delegation events, and both semantic reviews before
interpreting a failure as model performance. Complete results follow the usual
`<output_root>/sage/tool_free/baseline/formal/<case>/` layout.

## Tool-Augmented serving (`sage_tools` / DeepSeek backbone)

To evaluate `Sage-Interaction (DeepSeek-V4.1-Flash)` on the Tool-Augmented audio
track (408 cases), copy `configs/models/sage_tools.paths.example.json` to
`outputs/services/sage_tools.paths.json` (supplying your local checkpoint,
vendored repository, and external `system_ref_audio.wav`), expand the config
with `mubench model-config`, and start `adapters/native/sage_tools/service_wrapper.py`:

```bash
export MUBENCH_REPO="$HOME/mu-bench"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0
cd "$MUBENCH_REPO"
env/python/runner/bin/python -m mubench model-config --model sage_tools \
  --paths "$MUBENCH_REPO/outputs/services/sage_tools.paths.json" \
  --output "$MUBENCH_REPO/outputs/services/sage_tools.config.json"
env/python/sage/bin/python adapters/native/sage_tools/service_wrapper.py \
  --legacy-src "$MUBENCH_REPO/adapters/native/sage_tools" \
  --native-config "$MUBENCH_REPO/outputs/services/sage_tools.config.json" \
  --allowed-root "$MUBENCH_REPO/outputs/backends/sage_tools" \
  --output-root "$MUBENCH_REPO/outputs/backends/sage_tools" \
  --api-key-file "$MUBENCH_REPO/outputs/services/sage.key" \
  --host 127.0.0.1 --port 19009 --max-sessions 1
```

Then run a Tool-Augmented smoke episode through the isolated entrypoint
`adapters/native/sage_tools/run_tool_augmented.py` (with
`MUBENCH_SAGE_DELEGATION_MODE=1a` for DeepSeek backend delegation, or `0` for
9B frontend-direct `sage` TA).
