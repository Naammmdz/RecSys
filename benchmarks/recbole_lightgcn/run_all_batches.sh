#!/usr/bin/env bash
# Overnight / multi-batch RecBole zoo + hybrid rerank runner.
# Resume-safe: re-run anytime; completed model×dataset×seed pairs are skipped.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PWD}/.venv/bin/python"

# Prevent OpenMP thread storms that segfault RecBole data preparation on macOS CPU.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

echo "[1/5] Prepare datasets"
"$PY" prepare_datasets.py
if [[ ! -f data/recbole/ml-100k-positive/ml-100k-positive.inter ]]; then
  "$PY" convert_ml100k_to_recbole.py
fi

echo "[2/5] ml-100k × 7 models × 3 seeds"
"$PY" run_model_zoo_benchmark.py \
  --datasets ml-100k-positive \
  --models Pop BPR ItemKNN LightGCN NGCF SGL NCL \
  --seeds 42 43 44 \
  --epochs 50 \
  --stopping-step 10

echo "[3/5] ml-1m + amazon-beauty × 7 models (seed 42)"
"$PY" run_model_zoo_benchmark.py \
  --datasets ml-1m amazon-beauty \
  --models Pop BPR ItemKNN LightGCN NGCF SGL NCL \
  --seeds 42 \
  --epochs 50 \
  --stopping-step 10

echo "[4/5] Gowalla × 7 models (seed 42) — longest batch"
"$PY" run_model_zoo_benchmark.py \
  --datasets gowalla \
  --models Pop BPR ItemKNN LightGCN NGCF SGL NCL \
  --seeds 42 \
  --epochs 40 \
  --stopping-step 8

echo "[5/5] Hybrid metadata-graph rerank on MovieLens"
"$PY" run_hybrid_rerank.py --dataset ml-100k-positive --seed 42 --tune --epochs 50
"$PY" run_hybrid_rerank.py --dataset ml-1m --seed 42 --tune --epochs 40

echo "Aggregate figures + summary"
"$PY" plot_model_zoo_figures.py
"$PY" fill_experimental_log.py
echo "Done. See results/model_zoo_benchmark_results.{json,md} and results/model_zoo_summary.md"
