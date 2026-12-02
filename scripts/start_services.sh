#!/usr/bin/env bash
# Start configured existing services in the foreground; no installation or downloads.
set -euo pipefail
MUBENCH_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MUBENCH_REPO
cd "$MUBENCH_REPO"
set -a
source "${MUBENCH_ENV_FILE:-$MUBENCH_REPO/.env}"
source "${MUBENCH_SERVICES_ENV:-$MUBENCH_REPO/env/services.env}"
set +a
: "${TEXT_API_KEY:?Set TEXT_API_KEY}"
: "${TEXT_BASE_URL:?Set TEXT_BASE_URL}"
: "${MUBENCH_GATEWAY_KEY:?Set MUBENCH_GATEWAY_KEY}"
PY="$MUBENCH_REPO/env/python/runner/bin/python"
LOG_DIR="$MUBENCH_REPO/outputs/services/logs/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$LOG_DIR"
pids=()
cleanup() {
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then kill -TERM -- "-$pid" 2>/dev/null || true; fi
  done
  # Allow bounded shutdown, then stop only surviving groups owned by this launcher.
  for _ in 1 2 3 4 5; do
    alive=0
    for pid in "${pids[@]}"; do if kill -0 "$pid" 2>/dev/null; then alive=1; fi; done
    if [[ "$alive" == 0 ]]; then break; fi
    sleep 1
  done
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then kill -KILL -- "-$pid" 2>/dev/null || true; fi
  done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
setsid bash scripts/run_asr.sh >"$LOG_DIR/asr.log" 2>&1 & pids+=("$!")
setsid bash scripts/run_tts.sh >"$LOG_DIR/tts.log" 2>&1 & pids+=("$!")
setsid "$PY" services/gateway.py --host "${GATEWAY_BIND_HOST:-127.0.0.1}" --port "${GATEWAY_PORT:-18992}" >"$LOG_DIR/gateway.log" 2>&1 & pids+=("$!")
if [[ -n "${NATIVE_MODEL:-}" ]]; then
  : "${NATIVE_CONFIG:?Set NATIVE_CONFIG}"
  : "${NATIVE_TOKEN_FILE:?Set NATIVE_TOKEN_FILE}"
  CUDA_VISIBLE_DEVICES="${NATIVE_GPU:-0}" setsid "$MUBENCH_REPO/env/python/$NATIVE_MODEL/bin/python" services/native/server.py \
    --model "$NATIVE_MODEL" --config "$NATIVE_CONFIG" \
    --output-root "$MUBENCH_REPO/outputs/backends/$NATIVE_MODEL" \
    --token-file "$NATIVE_TOKEN_FILE" --endpoint-file "$MUBENCH_REPO/outputs/services/$NATIVE_MODEL.json" \
    --host "${NATIVE_BIND_HOST:-127.0.0.1}" --advertise-host "${NATIVE_ADVERTISE_HOST:-127.0.0.1}" \
    --port "${NATIVE_PORT:-19000}" --max-sessions "${NATIVE_MAX_SESSIONS:-1}" >"$LOG_DIR/native.log" 2>&1 & pids+=("$!")
fi
printf 'Services starting; logs: %s\nRun preflight after weights finish loading. Ctrl-C stops only this launcher’s services.\n' "$LOG_DIR"
while true; do
  for pid in "${pids[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      printf 'A service exited; inspect %s\n' "$LOG_DIR" >&2
      exit 1
    fi
  done
  sleep 1
done
