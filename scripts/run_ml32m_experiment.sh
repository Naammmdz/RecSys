#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/Users/naammm/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3}"

cd "$ROOT"
PYTHONPATH=".tools/py312:src" "$PYTHON" scripts/download_movielens.py --dataset ml-32m
PYTHONPATH=".tools/py312:src" "$PYTHON" scripts/run_experiment.py \
  --config configs/default.json \
  --output experiments/latest_ml32m
PYTHONPATH=".tools/py312:src" "$PYTHON" scripts/continue_lightgcn_ml32m.py \
  --config configs/default.json \
  --checkpoint experiments/latest_ml32m/model_artifacts/model.pt \
  --output experiments/lightgcn_ml32m_earlystop \
  --start-epoch 50 \
  --max-epochs 200 \
  --eval-every 5 \
  --patience 10 \
  --sampled-pairs 524288 \
  --try-sampled-pairs 524288 1048576
