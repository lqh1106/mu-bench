#!/usr/bin/env bash
set -euo pipefail
MUBENCH_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$MUBENCH_REPO"
# Optional local service/resource paths remain private under the ignored env directory.
if [[ -f "$MUBENCH_REPO/env/services.env" ]]; then source "$MUBENCH_REPO/env/services.env"; fi
: "${FREEZE_MODEL_PATH:?Set the absolute Freeze-Omni checkpoint path}"
: "${FREEZE_LLM_PATH:?Set the absolute Qwen2-7B-Instruct checkpoint path}"
export PYTHONPATH="$MUBENCH_REPO/third_party/models/Freeze-Omni/source${PYTHONPATH:+:$PYTHONPATH}"
# The upstream server creates local TLS files relative to its working directory.
# Keep those runtime files under the ignored environment tree.
FREEZE_WORK_DIR="${FREEZE_WORK_DIR:-$MUBENCH_REPO/env/runtime/freeze_omni}"
mkdir -p "$FREEZE_WORK_DIR/web/resources"
cd "$FREEZE_WORK_DIR"
exec "$MUBENCH_REPO/env/python/freeze_omni/bin/python" "$MUBENCH_REPO/third_party/models/Freeze-Omni/source/bin/server.py" --model_path "$FREEZE_MODEL_PATH" --llm_path "$FREEZE_LLM_PATH" --ip 127.0.0.1 --port "${FREEZE_PORT:-8226}" --max_users "${FREEZE_MAX_USERS:-2}" --llm_exec_nums "${FREEZE_MAX_USERS:-2}" --timeout 6000
