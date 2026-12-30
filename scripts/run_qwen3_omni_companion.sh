#!/usr/bin/env bash
set -euo pipefail
MUBENCH_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$MUBENCH_REPO"
# Optional local service/resource paths remain private under the ignored env directory.
if [[ -f "$MUBENCH_REPO/env/services.env" ]]; then source "$MUBENCH_REPO/env/services.env"; fi
: "${QWEN3_OMNI_MODEL_PATH:?Set the absolute Qwen/Qwen3-Omni-30B-A3B-Instruct checkpoint path}"
QWEN3_OMNI_PYTHON="${QWEN3_OMNI_PYTHON:-$MUBENCH_REPO/env/python/qwen3_omni/bin/python}"
QWEN3_OMNI_HOST="${QWEN3_OMNI_HOST:-127.0.0.1}"
QWEN3_OMNI_PORT="${QWEN3_OMNI_PORT:-8250}"
QWEN3_OMNI_SPEAKER="${QWEN3_OMNI_SPEAKER:-Chelsie}"
QWEN3_OMNI_DEVICE="${QWEN3_OMNI_DEVICE:-cuda:0}"
QWEN3_OMNI_ATTN="${QWEN3_OMNI_ATTN:-sdpa}"
QWEN3_OMNI_TA_ENDPOINT="${QWEN3_OMNI_TA_ENDPOINT:-$MUBENCH_REPO/outputs/services/qwen3_omni_ta.json}"

# Write the Tool-Augmented companion endpoint descriptor (matches adapters/native/qwen3_omni/tool_adapter.py defaults).
mkdir -p "$(dirname "$QWEN3_OMNI_TA_ENDPOINT")"
cat > "$QWEN3_OMNI_TA_ENDPOINT" <<EOF
{
  "model": "qwen3_omni",
  "companion_url": "http://${QWEN3_OMNI_HOST}:${QWEN3_OMNI_PORT}",
  "speech_prob_thresh": 0.45,
  "speech_rms_thresh": 0.005,
  "barge_in_prob_thresh": 0.55,
  "barge_in_rms_thresh": 0.01,
  "barge_in_frames_required": 2,
  "endpoint_silence_frames": 4,
  "max_utterance_frames": 120
}
EOF

# Keep local companion traffic off external proxies and enforce offline HF loading.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

exec "$QWEN3_OMNI_PYTHON" "$MUBENCH_REPO/adapters/native/qwen3_omni/companion_server.py" \
  --model-path "$QWEN3_OMNI_MODEL_PATH" \
  --speaker "$QWEN3_OMNI_SPEAKER" \
  --thinker-temperature "${QWEN3_OMNI_THINKER_TEMP:-0.7}" \
  --thinker-top-p "${QWEN3_OMNI_THINKER_TOP_P:-0.8}" \
  --thinker-top-k "${QWEN3_OMNI_THINKER_TOP_K:-20}" \
  --thinker-max-new-tokens "${QWEN3_OMNI_THINKER_MAX_NEW_TOKENS:-512}" \
  --attn-implementation "$QWEN3_OMNI_ATTN" \
  --device "$QWEN3_OMNI_DEVICE" \
  --host "$QWEN3_OMNI_HOST" \
  --port "$QWEN3_OMNI_PORT"
