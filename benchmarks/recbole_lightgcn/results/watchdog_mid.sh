#!/bin/bash
cd /Users/naammm/Workspace/MSS-Project/hybrid-movie-recommendation-research/benchmarks/recbole_lightgcn
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LOG=results/zoo_mid_datasets.log
while true; do
  NEED=$(.venv/bin/python - <<'PY'
import json
from pathlib import Path
d=json.loads(Path('results/model_zoo_benchmark_results.json').read_text())
models=['Pop','BPR','ItemKNN','LightGCN','NGCF','SGL','NCL']
need=0
for ds in ['ml-1m','amazon-beauty']:
  for m in models:
    for s in [42,43,44]:
      v=d['runs'].get(f'{m}::{ds}::seed{s}')
      if not (v and 'result' in v and 'error' not in v):
        need+=1
print(need)
PY
)
  echo "$(date -Iseconds) need=$NEED" >> results/watchdog_mid.status
  if [ "$NEED" = "0" ]; then
    echo "$(date -Iseconds) ALL_MID_DONE" >> results/watchdog_mid.status
    break
  fi
  echo "$(date -Iseconds) starting zoo mid (need=$NEED)" >> "$LOG"
  .venv/bin/python -u run_model_zoo_benchmark.py \
    --datasets ml-1m amazon-beauty \
    --models Pop BPR ItemKNN LightGCN NGCF SGL NCL \
    --seeds 42 43 44 \
    --epochs 50 \
    --stopping-step 10 \
    >> "$LOG" 2>&1
  ec=$?
  echo "$(date -Iseconds) python_exit=$ec" >> results/watchdog_mid.status
  sleep 2
done
