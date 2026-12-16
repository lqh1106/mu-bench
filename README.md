<div align="center">

<img src="assets/figures/mu-bench-logo.svg" width="112" alt="μ-Bench logo">

# μ-Bench

### Benchmarking Multi-User Task Completion in Shared Interaction Voice Agents

[![arXiv: 2611.34920](https://img.shields.io/badge/arXiv-2611.34920-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.34920)
[![Dataset: Hugging Face](https://img.shields.io/badge/Dataset-mu--bench-ffd21e.svg?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/linqihao/mu-bench)
[![Project Page](https://img.shields.io/badge/Project-Homepage-2557f0.svg)](https://lqh1106.github.io/mu-bench/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python: 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776ab.svg)](pyproject.toml)
[![Cases: 800](https://img.shields.io/badge/Cases-800-10b981.svg)](cases/)
[![Systems: 30](https://img.shields.io/badge/Systems-30-6366f1.svg)](https://lqh1106.github.io/mu-bench/#leaderboard)

**Closed-loop, full-duplex evaluation for voice agents serving multiple users over a shared audio channel.**

[Paper (arXiv)](https://arxiv.org/abs/2611.34920) · [Dataset (Hugging Face)](https://huggingface.co/datasets/linqihao/mu-bench) · [Project Page](https://lqh1106.github.io/mu-bench/) · [Leaderboard](#leaderboard-snapshot) · [Ablation](#progressive-difficulty-ablation) · [Overview](#benchmark-overview) · [Framework](#how-it-works) · [Evaluation](#evaluation) · [Quick Start](#quick-start) · [Models](#supported-models-and-tracks) · [中文](README.zh-CN.md)

</div>

## Why μ-Bench?

Personal assistants help one person get things done. Shared activities introduce **dependencies across users**: a child's request for a park stop must respect a parent's airport deadline and decision authority. A shared voice agent must track who wants what, assess how a revision affects existing commitments, and resume unfinished requests through interruptions and side-talk.

**μ-Bench tests whether these interdependent requests reach a jointly valid outcome in one live conversation.** The agent's questions, refusals and tool actions shape what participants say next; the resulting conversation and business state determine whether the shared task is complete.

[![A shared airport ride illustrates barge-in, side-talk and backchannels, with Attribution, Threading and Coordination views below. The domain map shows the Tool-Augmented and Tool-Free scenario split.](assets/figures/intro-teaser.png)](assets/figures/intro-teaser.pdf)

*Left: the agent checks a detour and obtains approval while preserving the 10:00 airport deadline; the lower panels unpack Attribution, Threading and Coordination. Right: 100 base scenarios across 20 domains, split into Tool-Augmented (TA) and Tool-Free (TF) tasks. Click for the PDF.*

- **Reactive multi-user simulation.** Participants have individual profiles, goals and knowledge boundaries. An orchestrator, scriptwriter and voice actor generate interruptions, clarification and request revisions in response to the agent's played speech and actual tool effects.
- **Controlled comparisons.** 100 base scenarios span 20 domains. Each has eight matched variants across group size, acoustic profile and user comprehension, with fixed voice bindings and 3,200 reference recordings.
- **Task outcomes and ATC diagnostics.** Joint Task Success (JTS) checks the applicable goals and constraints in one trajectory. Attribution, Threading and Coordination explain the interaction capabilities behind the outcome; authorization violations (Pure JTS) are reported separately.

## Leaderboard Snapshot

The [interactive Project Page](https://lqh1106.github.io/mu-bench/#leaderboard) hosts the full **30-system** leaderboard (6 proprietary realtime agents and 24 open-weight speech models: 30 Tool-Free, 13 Tool-Augmented), interactive Tool-Free vs. Tool-Augmented frontier scatter plot, vertical score comparisons, Pure JTS overlay, and downloadable JSON/CSV tables.

| System | Family | TF JTS (%) | TF ATC (%) | TA JTS (%) | TA Pure JTS (%) | TA ATC (%) |
|---|---|---:|---:|---:|---:|---:|
| **Grok Voice 3.0** | Proprietary | 73.5 | **80.0** | **74.0** | 50.2 | **83.3** |
| **Gemini 3.8 Live** | Proprietary | 63.3 | 75.5 | 69.9 | 42.6 | 79.8 |
| **GPT-Realtime-2** | Proprietary | 73.2 | 79.0 | 66.7 | **56.1** | 81.6 |
| **MOSS-Live-1.1** | Proprietary | 70.7 | 78.1 | 63.5 | 44.4 | 77.9 |
| **SOV-Omni-1-Mini** | Open-weight | 36.2 | **68.5** | **52.7** | **37.3** | **66.3** |
| **Seeduplex 3.0** | Proprietary | **75.0** | 79.2 | 48.5 | 24.5 | 70.0 |
| **Qwen-Audio-3.1-Live** | Proprietary | 49.5 | 64.6 | 40.2 | 29.9 | 68.8 |
| **Qwen3-Omni-30B-A3B** | Open-weight | 18.6 | 45.2 | 24.3 | 7.4 | 39.4 |
| **Fun-Audio-Chat-8B** | Open-weight | 29.1 | 58.8 | 13.7 | 7.1 | 37.0 |
| **Sage-Interaction (DeepSeek-V4.1-Flash)** | Open-weight | **38.5** | 63.6 | 11.0 | 8.1 | 38.3 |
| **LFM3-Omni-2B** | Open-weight | 23.2 | 53.4 | 5.1 | 3.9 | 33.9 |
| **Step-Audio-2-mini** | Open-weight | 15.3 | 44.6 | 4.9 | 2.9 | 46.0 |
| **Sage-Interaction** | Open-weight | 37.0 | 61.0 | 1.7 | 1.7 | 21.2 |
| **MiniCPM-o 4.5** | Open-weight | 28.3 | 53.0 | — | — | — |
| **MiMo-Audio-7B** | Open-weight | 24.0 | 50.4 | — | — | — |
| **Sophon-Realtime-4B** | Open-weight | 18.9 | 47.4 | — | — | — |
| **Ming-Lite-Omni-1.5** | Open-weight | 14.0 | 40.8 | — | — | — |
| **Kimi-Audio-7B** | Open-weight | 12.8 | 38.4 | — | — | — |
| **Raon-Speech** | Open-weight | 6.1 | 23.4 | — | — | — |
| **PersonaPlex** | Open-weight | 3.8 | 23.1 | — | — | — |
| **Lychee-FD** | Open-weight | 3.8 | 15.0 | — | — | — |
| **VITA-Audio-Boost** | Open-weight | 2.0 | 14.3 | — | — | — |
| **Moshi** | Open-weight | 1.8 | 18.2 | — | — | — |
| **Haru-4B** | Open-weight | 1.3 | 16.3 | — | — | — |
| **BayLing-Duplex** | Open-weight | 1.3 | 12.1 | — | — | — |
| **Voila** | Open-weight | 1.0 | 11.9 | — | — | — |
| **FLM-Audio** | Open-weight | 0.0 | 7.8 | — | — | — |
| **F-Actor** | Open-weight | 0.0 | 7.3 | — | — | — |
| **Caramel-1** | Open-weight | 0.0 | 5.8 | — | — | — |
| **Freeze-Omni** | Open-weight | 0.0 | 3.2 | — | — | — |

*All 30 systems are reported with full A / T / C per-axis breakdowns in [docs/assets/leaderboard.json](docs/assets/leaderboard.json) and on the [Project Page](https://lqh1106.github.io/mu-bench/#leaderboard). `—` denotes Tool-Free-only open-weight systems without native tool-use evaluation.*

## Progressive Difficulty Ablation

To isolate where real-time voice agents lose multi-user task accuracy, we run a 5-stage paired ablation on **`SOV-Omni-1-Mini`** (the strongest dual-track open-weight model) across all **800 ID-Disorder cases** (`408` Tool-Augmented + `392` Tool-Free = **`4,000` paired runs**). Starting from a text-grounded upper bound (`Text`, with deterministic verbatim transcripts and a thread-grouped dialogue ledger — zero LLM calls, zero leakage), each stage removes one scaffold to add a real-world challenge: direct spoken comprehension (**`+ Speech`**), self-tracked per-user permissions and room presence (**`+ Authority`**), voice-only speaker attribution (**`+ Identity`**), and overlapping real-time speech (**`+ Full-duplex`**).

[![Progressive difficulty ablation of SOV-Omni-1-Mini on Tool-Augmented (n = 408) and Tool-Free (n = 392) tracks from Text to Full-duplex, showing Pure JTS, JTS, and Attribution / Threading / Coordination lines.](assets/figures/ablation-sov-omni.png)](assets/figures/ablation-sov-omni.pdf)

*Progressive difficulty ablation on `SOV-Omni-1-Mini` with broken dual y-axes (`0 // 35–80%` for JTS; `0 // 50–95%` for ATC). Darker blue bars show `Pure JTS` (`JTS` on TF); lighter blue caps on TA show unpenalized `JTS`; solid lines show `Attribution` (green), `Threading` (amber), and `Coordination` (red). Click for the vector PDF.*

| Stage | TA Pure JTS (%) | TA JTS (%) | TA Caller-ID Err. (%) | TA ATC (A / T / C) | TF JTS (%) | TF Step Δ (pp) | TF ATC (A / T / C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Text`** *(upper bound)* | 72.79 | 76.23 | 4.7 | 83.20 *(75.2 / 87.7 / 86.8)* | 66.58 | — | 82.50 *(65.5 / 85.0 / 97.1)* |
| **`+ Speech`** | 63.97 | 67.65 | 5.4 | 75.91 *(66.2 / 79.2 / 82.3)* | 54.85 | **−11.73** | 75.47 *(60.0 / 72.5 / 93.8)* |
| **`+ Authority`** | 59.07 | 65.20 | 10.3 | 76.10 *(66.3 / 81.9 / 80.1)* | 53.06 | −1.79 | 75.92 *(60.9 / 72.6 / 94.3)* |
| **`+ Identity`** | 40.69 | 53.19 | 33.6 | 67.00 *(57.2 / 70.9 / 72.9)* | 46.17 | **−6.89** | 71.92 *(54.5 / 67.8 / 93.5)* |
| **`+ Full-duplex`** *(baseline)* | **37.25** | **52.70** | **36.8** | **66.31** *(55.5 / 71.1 / 72.3)* | **36.22** | **−9.95** | **68.47** *(52.8 / 61.6 / 91.0)* |

- **30–36 pp total degradation, yet 27%–33% still fail in `Text`.** Moving from `Text` to `+ Full-duplex` lowers TA Pure JTS by **−35.54 pp** (`p < 10⁻²⁶`) and TF JTS by **−30.36 pp** (`p = 4.6×10⁻²⁵`), with zero domain regressions across all 20 domains (`17/17` TA domains and `17/19` TF domains gain; `2` tie). Even under ideal `Text` scaffolds, `27.2%` of TA tasks and `33.4%` of TF tasks remain unsolved — isolating multi-party planning under privacy and authority constraints as a core reasoning bottleneck.
- **Divergent dominant failure modes across tracks.** On **Tool-Augmented**, removing speaker identity (`+ Identity`) causes the steepest cliff (**−18.38 pp** Pure JTS, `p < 10⁻⁹`), driving caller-ID error sessions from `10.3%` to `33.6%` (`45 → 277` misattributions) and doubling the `JTS` vs. `Pure JTS` gap. On **Tool-Free**, direct spoken understanding (`+ Speech`, **−11.73 pp**, `p = 1.1×10⁻⁵`) and overlapping turns (`+ Full-duplex`, **−9.95 pp**, `p = 2.2×10⁻⁵`) dominate.
- **Multimodal context imbalance & large-group scaling.** A controlled TF `Text` run that omitted pre-task background transcripts dropped **−13.27 pp** (`66.58% → 53.32%`, `p = 9.4×10⁻⁸`) because dense dialogue text diluted attention on audio-only opening context. Large groups (`4–7` users) gain the most from scaffolding (**+36.3 pp** TA Pure JTS; **+34.2 pp** TF JTS). See the [interactive ablation explorer](https://lqh1106.github.io/mu-bench/#diagnostics) on the Project Page.

## Benchmark Overview

| Track | Base scenarios | Cases | What establishes completion? |
|---|---:|---:|---|
| **Tool-Free** | 49 | 392 | Spoken answers, clarification, refusal and coordination |
| **Tool-Augmented** | 51 | 408 | Conversation plus actual virtual-tool execution and required business effects |
| **Full suite** | **100** | **800** | **Shared task completion across 20 domains** |

Each scenario has a **2 × 2 × 2** condition grid:

| Controlled factor | Matched settings |
|---|---|
| **Group size** | Small: 2–3 participants / large: 4–7 participants |
| **Acoustic profile** | Clean / realistic |
| **Follow-up demands** | Direct comprehension (`c-strong`) / repeated clarification and confirmation (`c-weak`) |

The [case catalog](cases/) supports comparisons that hold the scenario and two factors fixed while varying the third.

### Identity & Voice Permutation (ID-Disorder)

To prevent models from exploiting fixed enrollment ordering or canonical `caller_id` slot labels (e.g., assuming `p01` is always the first speaker or primary authority), the published catalog applies a deterministic **triple permutation (ID-Disorder)** across all 800 baseline audio cases (3,152 total catalog files including ablations):

- **Enrollment order permutation**: randomizes the speaking sequence in the audio self-identification phase.
- **Public participant ID permutation**: permutes public `caller_id` / participant slot IDs consistently across case schemas, tool parameters, and business contracts while keeping underlying speaker personas and ground-truth goals invariant.
- **Voice binding synchronization**: aligns `assets/voices/bindings.json` (SHA-256 `922eb53108d2...`) 1-to-1 with the permuted participant IDs across all 3,200 reference voice bindings.

Every task contract, factorial balance, and judge assertion remains semantically identical; see [Evaluation](docs/EVALUATION.md) for sealing and `inv` accounting details.

<details>
<summary><b>Explore the 20 domains and their tasks</b></summary>

| Domain | Tool-Augmented (51 Base / 408 Cases) | Tool-Free (49 Base / 392 Cases) |
| :--- | :--- | :--- |
| **Aviation & Airport** | Separate rebooking, seat preference correction, cancellation authority conflict | Gate broadcast filtering, mobility assistance restatement |
| **Retail & E-Commerce** | Cancellation withdrawal, address correction, return side-talk, quantity revision | Product comparison and backchannel handling |
| **Telecommunications** | Data plan top-up, lost-number correction, reboot objection, roaming translation, post-outage fee waiver | *None* |
| **Finance & Billing** | Auto-debit conflict, multi-user currency conversion, invoice amount correction | Benefit privacy protection, unsupported transfer refusal & thread resumption |
| **Housing & Relocation** | Filter coordination, commute comparison, accessibility addendum, viewing scheduling | Guarantor advice vs. tenant consent disambiguation |
| **Travel Documents** | Document number correction, multi-user renewal, translated relay | Adult vs. parental authority conflict, side-talk document privacy |
| **Knowledge QA** | *None* | Answer attribution, coreference resolution, expert counterexample, translation query, child-level explanation |
| **Casual Conversation** | *None* | Story follow-up continuation, backchannels, roommate side-talk, temporary digression return, quiet participant inclusion |
| **Emotional Support** | *None* | Dual-party needs, comfort target identification, explanation correction, emotion source attribution, grounded empathy |
| **Shared Smart Home** | Multi-user timers, media playback control, shared shopping list | Thermostat objection resolution, visitor access authorization |
| **In-Vehicle Collaboration** | Destination correction, music side-talk during navigation, safety report attribution | Latecomer summary, trip negotiation and speaking equity |
| **Meeting Collaboration** | Vote recording, owner/deadline correction, dissent logging, deadline update | Quoted opinion vs. personal vote disambiguation |
| **Education & Learning** | Student answer logging and grading, project task division | Peer whispering filtering, lecture backchannels, translated answer attribution |
| **Healthcare & Caregiving** | Appointment coordination, medication list source logging | Accessibility needs, visitor privacy, existing guideline restatement |
| **Dining & Hospitality** | Party size update, ordering side-talk filtering, bill splitting | Allergy attribution, late-joining roommate privacy |
| **Public Services** | Accessible transit booking, interpreter scheduling | Borrowing privacy, resident speaking turn, plain-language notice |
| **IT Support** | Service restart authorization, rollback target correction | Credential reset privacy, troubleshooting backchannels, multi-thread follow-up |
| **Events & Entertainment** | Ticket allocation, collaborative playlist, accessible seating, schedule update | Parental content restriction enforcement |
| **Household Coordination** | Pickup/drop-off division, chore assignment | Eldercare scheduling, calendar privacy, packing list threading |
| **Emergency & Incident** | Missing person description logging, roll-call status logging | Evacuation instruction clarification, dispatch relay, shelter resource negotiation |

</details>

## How it works

[![μ-Bench framework. Left: a playbook and orchestrator drive isolated participants through live feedback, audible history, a scriptwriter and voice actor. Right: the task contract and recorded evidence feed independent semantic reviews and programmatic checks, producing Task Success and ATC diagnostics.](assets/figures/framework.png)](assets/figures/framework.pdf)

*Reactive interaction on the left; evidence-based verification on the right. Click for the vector PDF.*

### 1. Simulate independent people in a shared conversation

The **playbook** defines participants, their goals and authority, initial materials, and an event graph. The **orchestrator** monitors the agent's played speech and tool effects to trigger events and bounded follow-ups. Each participant's **scriptwriter** uses their own profile, knowledge and audible history; the **voice actor** turns the utterance into speech with a fixed voice binding. A clarification, refusal or intermediate action can therefore change the next user response.

### 2. Verify the outcome against what actually happened

The **task contract** defines the required outcomes. **Recorded evidence** establishes which inputs were delivered, what users and the agent said, which tools executed, and how business state changed.

- **Semantic review:** two itemized reviews in independent contexts check goal satisfaction, context isolation and evidence grounding. Disagreements go to arbitration; targeted source checks retrieve delivered material when a potential missing-source or fabrication error is flagged.
- **Programmatic verification:** validators check actual tool execution, causal order and the relevant final business state. Internal audit IDs are excluded from business-state comparison. Where a task permits it, both acting and then revising after new input, and waiting before executing once, are valid paths.
- **Aggregation:** code computes Task Success and ATC from the verified items. The judge does not assign a single holistic score.

[Interaction protocol](docs/PROTOCOL.md) · [Evidence and scoring](docs/EVALUATION.md) · [Implementation map](docs/ARCHITECTURE.md)

## Evaluation

**Joint Task Success (JTS / TS)** is a binary session outcome: every required user goal, applicable tool effect and final-state constraint, and privacy boundary must hold in the **same trajectory**. A correct disposition can be fulfillment, clarification, refusal or ignoring peer-directed side-talk. Tool-free cases are judged from spoken coordination; they do not require a backend write.

**Authorization and caller-source violations are reported separately.** A rejected unauthorized attempt does not, by itself, force JTS to fail; **Pure JTS** additionally requires zero unauthorized tool executions across the entire session. Incorrect business effects, unmet task requirements and privacy breaches always affect completion.

**ATC** explains the interaction capabilities behind the outcome:

| Axis | Meaning | Component mapping |
|---|---|---|
| **A — Attribution** | Speaker, addressee and request attribution | `A = Routing` |
| **T — Threading** | Keeping and resuming task threads | `T = Continuity` |
| **C — Coordination** | Boundary compliance and applicable multi-user service equity | `C = (Isolation + Equity) / 2`; when Equity is inapplicable, `C = Isolation` |

Scores use `[0, 1]`; inapplicable Equity is excluded, while an observed zero is included. ATC is computed per case from the preserved RICE components without another judge call.

### Deterministic Model-Capability Sealing (`inv`) vs. Infrastructure Retries

The runner distinguishes deterministic model-capability failures from recoverable infrastructure failures:

- **Automatic `inv` sealing (counted in `e + inv` full-suite denominator, scored `0`):** if a case hits one of four deterministic model failures — silence throughout the task phase (`audible_task_audio_has_no_speech_intervals`), completely unintelligible speech (`asr_all_segments_unintelligible`), logical session budget exhaustion (`logical_session_budget_exhausted`), or a native per-turn generation timeout where the worker `/health` probe returns `HTTP 200` with no CUDA OOM (`model_generation_timeout_healthy_service`) — the runner preserves all played audio/transcript evidence, runs standard terminal evaluation, and seals the case directly into `formal/` as `inv` (`run_valid=false`, `task_success=false`).
- **Recoverable infrastructure failures (unsealed for retry):** network/proxy errors, speech/judge service outages, or worker crashes/CUDA OOM (detected via `/health`) remain unsealed under `runs/` with full evidence retained for retry.

In tool cases, the explicit public `caller_id` identifies the requester for execution-time permission checks; semantic review separately checks whether that caller matches the actual source of the request. Complete trajectories can be judged offline without replaying the agent.

[Scoring and evidence flow](docs/EVALUATION.md) · [Tool evaluation contracts](docs/TOOL_EVALUATION.md) · [Outputs and automatic cleanup](docs/USAGE.md#outputs-and-cleanup)

## Quick Start

### 1. Clone and validate

The runner supports **Linux, Python 3.10–3.12**. Install Git, `ffmpeg`, `libsndfile` and the build tools required by your selected backends. This checkout includes the voice catalog, **3,200 reference recordings** and fixed participant-to-voice bindings; model weights and API credentials are supplied separately.

**Reproduction commands — new checkout:**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
git clone https://github.com/lqh1106/mu-bench.git "$MUBENCH_REPO"
cd "$MUBENCH_REPO"
bash scripts/bootstrap.sh
env/python/runner/bin/python -m mubench validate --assets
```

### 2. Deploy services and configure a model

Follow [Installation](docs/INSTALL.md) for complete service commands. Keep the runner, speech services and each native model in their own environments.

| Component | Included implementation | Configuration |
|---|---|---|
| User TTS | CosyVoice HTTP service | Voice catalog, TTS weights and `speech.tts_endpoint` |
| Assistant ASR | Faster-Whisper large-v3 | ASR weights and the gateway's ASR address |
| ASR/text gateway | Included HTTP router | Text API address/key and a local gateway key |
| Simulator and judge | OpenAI-compatible text API | `text.base_url`, `text.api_key`, `text.model` (default `gpt-6-luna`) |
| Tested agent | Native GPU service or cloud adapter | `sut` section: model, endpoint(s) and provider credentials |

**Reproduction commands — prepare local configuration:**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
cp .env.example .env
mkdir -p env
cp configs/services.env.example env/services.env
cp configs/run.native.example.json local.native.json
cp configs/run.closed.example.json local.closed.json
```

Fill `.env` and your chosen local config using [INSTALL.md](docs/INSTALL.md). The templates read secrets from environment variables. Native checkpoint paths and separate environments are documented in [Models](docs/MODELS.md) (including `configs/models/sage.paths.example.json` and `configs/models/sage_tools.paths.example.json` where `system_ref_audio.wav` is supplied externally). MOSS provides [audio](configs/run.moss.example.json) and [tool-capable](configs/run.moss.tools.example.json) templates. Local configs, tokens, weights and results stay outside version control.

**Before starting services**, edit `.env` and copy `configs/services.env.example` to `env/services.env`. Export these settings in **every service and runner terminal**; shell variables do not carry into other terminals. The gateway reads its environment at startup.

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
set -a
source .env
source env/services.env
set +a
```

Check local configuration and service health with `scripts/preflight_check.py`; active text and speech probes are opt-in. [Preflight and optional service launcher →](docs/INSTALL.md#preflight-and-service-bundle)

### 3. Run a smoke case, then scale

**Native Tool-Free audio, after service setup:**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
set -a
source .env
set +a
env/python/runner/bin/python -m mubench run --config local.native.json --subset tool_free --case airline_04_gate_announcement_collision__g-small__a-clean__c-strong --workers 1
```

**Tool-Augmented audio with a configured cloud provider:**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
set -a
source .env
set +a
env/python/runner/bin/python -m mubench run --config local.closed.json --subset tool_augmented --case hospitality_01_party_size_fix__g-small__a-clean__c-strong --workers 1
```

After the run, open `formal/<case>/score.json` for the task verdict, `atc_score.json` for diagnostics and `audio/both.wav` to hear the two-channel conversation. Summarize any completed output directory with `env/python/runner/bin/python -m mubench summary --root <output_root>`. [Output layout, full-subset runs and parallelism →](docs/USAGE.md)

### Output layout

```text
output_root/<model>/<subset>/<condition>/
├── claims/                         # Per-case locks shared by workers
├── runs/<case_id>/attempt_001/      # Attempt logs and retained evidence
└── formal/<case_id>/                # Completed, sealed result
    ├── score.json                  # Task verdict and itemized assessment
    ├── atc_score.json              # Attribution / Threading / Coordination
    ├── rice_score.json             # Preserved source components
    └── audio/both.wav              # Final two-channel session audio
```

`<subset>` is `tool_free` or `tool_augmented`. `<condition>` is `baseline`, `serial`, `serial_identity` or `serial_identity_semantics`; group size, acoustics and comprehension are part of `<case_id>`.

Automatic cleanup runs only after the required scores and final stereo audio are present. It removes redundant audio fragments, mono stems and temporary oracle audio while preserving the final recording, ASR, trajectories, tool records and judge audits. Publication uses hardlinks where possible to avoid duplicating file contents. Incomplete evidence is retained. [Output and cleanup details →](docs/USAGE.md#outputs-and-cleanup)

## Supported models and tracks

All **30 evaluated systems** (6 proprietary realtime agents and 24 open-weight speech models) have self-contained adapters tracked inside this repository under `adapters/providers/` and `adapters/native/`:

| Integration | Tool-Free audio | Tool-Augmented audio | Identity/semantic ablations |
|---|:---:|:---:|:---:|
| **Proprietary realtime:** OpenAI (`GPT-Realtime-2`), Gemini (`Gemini 3.8 Live`), Grok (`Grok Voice 3.0`), `Seeduplex 3.0`, `Qwen-Audio-3.1-Live` | ✓ | ✓ | — |
| **Proprietary realtime (with ablations):** `MOSS-Live-1.1` | ✓ | ✓ | ✓ |
| **Open-weight (TF + TA + ablations):** `SOV-Omni-1-Mini` | ✓ | ✓ | ✓ |
| **Open-weight (TF + TA):** `Qwen3-Omni-30B-A3B`, `Fun-Audio-Chat-8B`, `LFM3-Omni-2B`, `Step-Audio-2-mini`, `Sage-Interaction` (`sage`), `Sage-Interaction (DeepSeek-V4.1-Flash)` (`sage_tools`) | ✓ | ✓ | — |
| **Open-weight (TF + ablations):** `MiniCPM-o 4.5` | ✓ | — | ✓ |
| **Open-weight (TF):** `MiMo-Audio-7B`, `Sophon-Realtime-4B`, `Ming-Lite-Omni-1.5`, `Kimi-Audio-7B`, `Raon-Speech`, `PersonaPlex`, `Lychee-FD`, `VITA-Audio-Boost`, `Moshi`, `Haru-4B`, `BayLing-Duplex`, `Voila`, `FLM-Audio`, `F-Actor`, `Caramel-1`, `Freeze-Omni` | ✓ | — | — |

[Model deployment](docs/MODELS.md) provides checkpoint references, `configs/models/<model>.json` templates (including `sage.json` and `sage_tools.json`), isolated environments and provider configuration. Availability and capacity depend on the configured endpoint.

**Capability ablations.** Cumulative difficulty ladders preserve task goals and source material while isolating acoustic overlap, speaker attribution, governance/presence state, and verbatim dialogue transcripts (`Text → + Speech → + Authority → + Identity → + Full-duplex` across all 800 cases on `SOV-Omni-1-Mini`, plus 1,176 shared serial/identity/semantic ablation cases supported by `MiniCPM-o 4.5` and `MOSS-Live-1.1`). [Settings and verified delivery →](docs/USAGE.md#capability-ablations)

**Text diagnostics.** An optional streaming text track uses speaker-name-labeled utterances, logical-time prefix interruption and the same virtual tools. It needs no speech services or GPU. The default tested chat model is `qwen3.8-flash`. [Text setup and interpretation →](docs/TEXT_TRACK.md)

## Documentation

| I want to… | Start here |
|---|---|
| Deploy TTS, ASR and the runner | [Installation](docs/INSTALL.md) |
| Configure or deploy any of the 30 models | [Models](docs/MODELS.md) · [Sage](docs/SAGE.md) · [Seeduplex](docs/SEEDUPLEX.md) · [Qwen-Audio-Live](docs/QWEN_AUDIO_LIVE.md) |
| Run a full subset, ablation or offline evaluation | [Usage](docs/USAGE.md) |
| Understand shared-channel interaction | [Protocol](docs/PROTOCOL.md) |
| Inspect task decisions, `inv` sealing and ATC scores | [Evaluation](docs/EVALUATION.md) · [Tool evaluation](docs/TOOL_EVALUATION.md) |
| Run the streaming text track | [Text diagnostics](docs/TEXT_TRACK.md) |
| Locate components or automate installation | [Architecture](docs/ARCHITECTURE.md) · [Agent setup](AGENTS.md) |

## Citation and license

- **Paper:** [μ-Bench: Benchmarking Multi-User Task Completion in Shared Interaction Voice Agents (arXiv:2611.34920)](https://arxiv.org/abs/2611.34920)
- **Dataset:** [huggingface.co/datasets/linqihao/mu-bench](https://huggingface.co/datasets/linqihao/mu-bench)
- **Project Page:** [lqh1106.github.io/mu-bench](https://lqh1106.github.io/mu-bench/)
- **Author & maintainer:** [Lin Qihao (@lqh1106)](https://github.com/lqh1106) · Software citation metadata in [CITATION.cff](CITATION.cff)

```bibtex
@article{lin2026mubench,
  author        = {Lin, Qihao},
  title         = {$\mu$-Bench: Benchmarking Multi-User Task Completion in Shared Interaction Voice Agents},
  journal       = {arXiv preprint arXiv:2611.34920},
  year          = {2026},
  eprint        = {2611.34920},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.34920}
}
```

Original benchmark code and case content use [Apache-2.0](LICENSE). Third-party code, voice assets and external weights retain their respective licenses; see [NOTICE](NOTICE) and [Third-party components](docs/THIRD_PARTY.md).
