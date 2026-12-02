#!/usr/bin/env bash
set -euo pipefail
MUBENCH_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$MUBENCH_REPO"
PYTHON_BIN="${MODEL_PYTHON:-python3.12}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3,12), "Sage requires its tested Python 3.12 stack"'
"$PYTHON_BIN" -m venv env/python/sage
PY="$MUBENCH_REPO/env/python/sage/bin/python"
"$PY" -m pip install --upgrade pip setuptools wheel packaging ninja
"$PY" -m pip install -r environments/sage/requirements.lock
"$PY" -m pip install flash-attn==2.8.3 --no-build-isolation
"$PY" third_party/models/Sage-Interaction/source/demo/scripts/prepare_environment.py
"$PY" -m pip install -r environments/sage/requirements.extra.txt
printf 'Created isolated Sage environment: %s\n' "$MUBENCH_REPO/env/python/sage"
