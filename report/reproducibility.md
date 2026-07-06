# Reproducibility

Run from the repository root:

```bash
PYTHON=/Users/naammm/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
$PYTHON -m pip install --target .tools/py312 torch pytest matplotlib --index-url https://download.pytorch.org/whl/cpu
$PYTHON -m pip install --target .tools/py312 pytest matplotlib PyMuPDF mlx
PYTHONPATH=.tools/py312:src $PYTHON scripts/download_movielens.py --dataset ml-32m
PYTHONPATH=.tools/py312:src $PYTHON scripts/run_experiment.py --config configs/default.json --output experiments/latest_ml32m
PYTHONPATH=.tools/py312:src $PYTHON scripts/continue_lightgcn_ml32m.py \
  --config configs/default.json \
  --checkpoint experiments/latest_ml32m/model_artifacts/model.pt \
  --output experiments/lightgcn_ml32m_earlystop \
  --start-epoch 50 \
  --max-epochs 200 \
  --eval-every 5 \
  --patience 10 \
  --sampled-pairs 524288 \
  --try-sampled-pairs 524288 1048576
cd reports/paper
/Users/naammm/Library/TinyTeX/bin/universal-darwin/latexmk -pdf main.tex
```

Generated trace files:

- `outputs/ml32m_dataset_stats.json`
- `outputs/metrics/*.json`
- `outputs/training_curve.json`
- `outputs/tuning_summary.json`
- `outputs/early_stopping_summary.json`
- `outputs/hardware_acceleration.json`
- `experiments/latest_ml32m/metrics.json`
- `experiments/latest_ml32m/model_artifacts/model.pt`
- `experiments/latest_ml32m/model_artifacts/user_embeddings.npy`
- `experiments/latest_ml32m/model_artifacts/movie_embeddings.npy`
- `experiments/lightgcn_ml32m_earlystop/checkpoints/epoch_050.pt`
- `experiments/lightgcn_ml32m_earlystop/checkpoints/best_model.pt`
- `reports/paper/main.pdf`

The current completed run uses MovieLens 32M. It saves the epoch-50 checkpoint,
validates immediately, then continues LightGCN training with `max_epochs=200`,
`eval_every=5`, `early_stopping_patience=10`, and validation `NDCG@10` as the
model-selection metric. The sampled-pair benchmark accepted both 524288 and
1048576 pairs per epoch; the final continuation uses 1048576. The best
validation checkpoint is epoch 70, early stopping triggers at epoch 120, and
all final LightGCN and reranking metrics are computed from the best checkpoint
rather than the last epoch.

MLX is installed and probed first, but the Codex session does not expose a
Metal device. PyTorch MPS is also unavailable, so the completed sparse LightGCN
run uses PyTorch CPU fallback. Multi-seed grid tuning remains `TODO_EXPERIMENT`.
