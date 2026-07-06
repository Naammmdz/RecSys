#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/Users/naammm/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3}"

cd "$ROOT"
PYTHONPATH=".tools/py312:src" "$PYTHON" scripts/download_movielens.py
PYTHONPATH=".tools/py312:src" "$PYTHON" scripts/run_experiment.py \
  --config configs/default.json \
  --output experiments/latest
