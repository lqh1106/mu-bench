# Model integrations

The runner and GPU model processes have separate Python environments. A model service holds causal state for a session and receives only revealed PCM. Every case starts a fresh session. Models retain their native default prompt on the tool-free track; no hidden oracle transcript or goals are sent to improve their answers.

| Public configuration name | Checkpoint / API | Service-specific integration |
|---|---|---|
| `sage` (`Sage-Interaction`) | `internlm/Sage-Interaction` (9B frontend direct) | Official native action/speech engine, 1s PCM lifecycle; Tool-Free (`configs/models/sage.json`) & direct Tool-Augmented (`MUBENCH_SAGE_DELEGATION_MODE=0`); [deployment notes](SAGE.md) |
| `sage_tools` (`Sage-Interaction (DeepSeek-V4.1-Flash)`) | `internlm/Sage-Interaction` + DeepSeek-V4.1-Flash backend | Official 9B frontend with runner-side tool delegation (`adapters/native/sage_tools/`, `configs/models/sage_tools.json`, `MUBENCH_SAGE_DELEGATION_MODE=1a`); Tool-Free & Tool-Augmented; [deployment notes](SAGE.md) |
| `minicpm` | `OpenBMB/MiniCPM-o-4_5` | Streaming prefill/generation; reference voice; mixed audio/text prefill for supported ablations |
| `personaplex` | `nv-community/personaplex-7b-v1` | Stateful Moshi-family codec/LM; NATF0 voice prompt |
| `raon` | `KRAFTON/Raon-SpeechChat-9B` | Stateful duplex decoding; explicit cache-length planning; Python compatibility source overlay |
| `lychee` | `HIT-TMG/Lychee-FD` | Owned HF realtime runtime, Step-Audio token2wav; source overlay |
| `moshi` | `kyutai/moshika-pytorch-bf16` | Stateful Mimi and LM streaming; pinned checkpoint revision in download helper |
| `freeze_omni` | `VITA-MLLM/Freeze-Omni` + `Qwen/Qwen2-7B-Instruct` | SocketIO companion plus PCM logical-service bridge |
| `flm_audio` | `CofeAI/FLM-Audio` | Stateful Mimi / FLM generation; real codec required |
| `voila` | `maitrix-org/Voila-autonomous-preview` + `maitrix-org/Voila-Tokenizer` | Official Homer Simpson reference; past-only codec context, 1-second input blocks; per-session debug state |
| `openai` | OpenAI Realtime | Played-frontier cancel/truncate handling, persistent send/receive state |
| `xai` | Grok voice | Native WebSocket audio and function-call outputs |
| `gemini` | Gemini Live | Native bidirectional audio, tool responses and session resumption |
| `moss` | MOSS-Live-1.1 | Session-scoped native audio, played-audio receipts, bounded same-session duration reconnection |
| `seeduplex` | Doubao Seeduplex 3.0 (`1.2.6.1`) | Native bidirectional WebSocket PCM16 (16k/24k) and tool calls; [Seeduplex notes](SEEDUPLEX.md) |
| `qwen_audio_live` | Qwen-Audio-3.1-Live | Native realtime audio WebSocket and tool calls; [Qwen-Audio-Live notes](QWEN_AUDIO_LIVE.md) |
| `chat` | Qwen3.8-Flash by default | Streaming text tools, speaker-name headers, logical-time interruption |

The eight previously smoke-tested native open-model integrations support the tool-free audio track. Their lack of native business function calling is not emulated by a hidden text planner. OpenAI/Grok/Gemini and MOSS have tool-capable adapters. MOSS uses native custom functions, not an external reasoning agent; it retains its session-scoped PCM/playback/reconnection behavior. Function results are acknowledged before continuation. Long wall-clock planner pauses use asynchronous function declarations. See `configs/run.moss.tools.example.json`. Serial audio ablation transports are implemented for MiniCPM and MOSS; another backend needs an actual auxiliary-context transport before running the identity/semantics conditions.

`environments/<model>/requirements.lock` records the model-side package stack, separate from the runner. Upstream license and requirements files are retained under `third_party/models`. CUDA/PyTorch wheels must match the target hardware. Freeze-Omni requires the companion process in `scripts/run_freeze_companion.sh`; the others run through `services/native/server.py`.

## Configuration

`configs/models/<model>.json` describes the loader and backend arguments using path placeholders. Copy `<model>.paths.example.json` to an ignored local file and fill the checkpoint/source/auxiliary paths (for `sage` and `sage_tools`, supply your local `system_ref_audio.wav` via `ref_audio` in `sage.paths.example.json` or `sage_tools.paths.example.json`). `mubench model-config` expands those paths and pins the copied loader SHA256. Loader helper hashes are checked through `SOURCE_MANIFEST.json`.

Weights are external to Git. The download helper applies the included checkpoint Python compatibility overlay after fetching weights. Its default branch is recorded; for a new benchmark release, pin `--revision` and retain the download receipt. Model license/access acceptance is handled by the user's Hugging Face account.

Lychee requires the Step-Audio-2-mini `token2wav` assets. PersonaPlex requires the NATF0 voice prompt distributed with its upstream voice pack. Paths for these are explicit in the model path template. Voila requires its separate audio tokenizer; Freeze-Omni requires its separate LLM. Its `model_path` must name the checkpoint directory containing `server.json` (the upstream download uses a `checkpoints` subdirectory). The companion keeps generated TLS files under the ignored `env/runtime/freeze_omni` directory.

## Concurrency

Start a new environment with one session per GPU, verify the model's own speech, then raise `--max-sessions` and runner `--workers` as VRAM and throughput allow. Sessions use separate state and output directories. Increase service and runner admission together. MOSS needs a distinct key endpoint per concurrent lane and retains that key for the complete session.

Independent runner processes must share the same output root to share case claims. Do not launch two experiments with separate claim roots and expect duplicate suppression. A case with a complete release receipt is skipped. Technical failures remain resumable evidence, rather than a false task-success denominator entry.

Provider transports are located in `adapters/providers/{openai,grok,gemini,moss,chat}`. Runtime profiles select task and evidence protocol, independently of model selection. All three ablation case catalogs are common across models; only auxiliary-input transport and its verified delivery differ. Runtime fingerprints are under `runtime/fingerprints/`, never inside a model-specific case copy.

## Seeduplex 3.0

Use [the Seeduplex configuration](../configs/run.seeduplex.example.json) and set `MUBENCH_SEEDUPLEX_KEY` to a Doubao Speech API Key. The explicitly pinned native model ID is `1.2.6.1`; the default output directory is therefore `outputs/1.2.6.1/<subset>/baseline/`. Both audio subsets use the same runner, simulator, case inputs and judge contracts as the other closed providers. No additional LLM decides its tools. See [Seeduplex protocol and qualification](SEEDUPLEX.md).

The Lychee native service defaults to vLLM V0 for its registered custom architecture and uses the spawn multiprocessing method after CUDA audio initialization.

Lychee-FD also needs its bundled upstream multi-head vLLM Python additions. `scripts/setup_model.sh lychee` applies `scripts/install_lychee_vllm.py` to the isolated vLLM 0.6.5 environment and records the installed file hashes under that environment.


## Additional Open-Weight Model Integrations

The release also includes self-contained native companion adapters under `adapters/native/<model>/` (built on `adapters/native/_s3_companion_base.py`) covering the full 24 open-weight models on the leaderboard. All external checkpoints, upstream model repositories, auxiliary codecs, and reference voices are passed explicitly via CLI arguments or environment variables—never hardcoded to cluster paths:

| Model ID | Tracks | Quantum | External asset parameters (CLI / env) |
|---|---|---:|---|
| `sov_omni` | TF + TA | 200ms | `--model-path` |
| `fun_audio_chat` | TF + TA | 200ms | `--model-path`, `MUBENCH_FUN_AUDIO_CHAT_REPO`, `MUBENCH_FUN_AUDIO_REF_WAV` |
| `qwen3_omni` | TF + TA | 200ms | `--model-path` |
| `lfm3_omni` | TF + TA | 200ms | `--model-path` |
| `step_audio_2_mini` | TF + TA | 200ms | `--model-path`, `MUBENCH_STEP_AUDIO2_REPO` |
| `sophon_realtime` | TF (+ TA adapter) | 200ms | `--model-path`, `MUBENCH_SOPHON_REPO` |
| `mimo_audio` | TF | 200ms | `--model-path`, `MUBENCH_MIMO_AUDIO_REPO` |
| `ming_lite_omni` | TF | 200ms | `--model-path`, `MUBENCH_MING_OMNI_REPO` |
| `kimi_audio` | TF | 200ms | `--model-path`, `MUBENCH_KIMI_AUDIO_REPO` |
| `vita_audio_boost` | TF | 200ms | `--model-path`, `MUBENCH_VITA_AUDIO_REPO` |
| `haru_4b` | TF | 400ms | `--model-path`, `MUBENCH_HARU_REF_WAV` |
| `bayling_duplex` | TF | 800ms | `--model-path` |
| `f_actor` | TF | 80ms | `--model-path`, `MUBENCH_FACTOR_REPO`, `MUBENCH_MIMI_CODEC_PATH` |
| `caramel_1` | TF | 80ms | `--model-path`, `MUBENCH_CARAMEL_REPO`, `MUBENCH_MIMI_CODEC_PATH` |
