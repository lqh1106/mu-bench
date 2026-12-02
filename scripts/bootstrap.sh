#!/usr/bin/env bash
set -euo pipefail
MUBENCH_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$MUBENCH_REPO"
python3 -m venv env/python/runner
env/python/runner/bin/python -m pip install --upgrade pip
env/python/runner/bin/python -m pip install -e '.[dev]'
env/python/runner/bin/python -m mubench validate
env/python/runner/bin/python scripts/check_entrypoints.py
env/python/runner/bin/python -m unittest discover -s tests -v
