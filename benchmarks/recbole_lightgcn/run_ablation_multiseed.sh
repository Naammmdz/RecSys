#!/usr/bin/env bash
# Run focused LightGCN hybrid ablation across datasets × seeds.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE

DATASETS=(ml-100k-positive ml-1m amazon-beauty amazon-digital-music)
SEEDS=(42 43 44)

for ds in "${DATASETS[@]}"; do
  echo "===== ablation dataset=${ds} seeds=${SEEDS[*]} ====="
  python run_hybrid_rerank.py --dataset "$ds" --seeds "${SEEDS[@]}" --ablation \
    2>&1 | tee "results/ablation_${ds}_multiseed.log"
done

python plot_lightgcn_hybrid_ablation.py
echo ABLATION_ALL_DONE
