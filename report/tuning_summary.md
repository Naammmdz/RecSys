# Tuning Summary

Dataset: MovieLens 32M.

LightGCN configuration used for the completed run:

| Parameter | Value |
|---|---:|
| embedding_dim | 64 |
| num_layers | 2 |
| max_epochs | 200 |
| best_epoch | 70 |
| stopped_epoch | 120 |
| eval_every | 5 |
| sampled BPR pairs per epoch | 1048576 |
| learning_rate | 0.001 |
| L2 regularization | 0.0001 |
| batch_size field | 8192 |
| early_stopping_patience | 10 |
| evaluation users | 1000 fixed users |

Model selection used validation NDCG@10. Validation was run immediately at the
epoch-50 checkpoint, then every five epochs during continuation. The sampled
pair benchmark tried 524288 and 1048576 pairs per epoch; 1048576 was retained
because it was feasible on the MacBook M4 CPU fallback runtime.

The run did not execute a full grid over dimensions 32/64/128 or layers 1/2/3
because the main MovieLens 32M run already required full sparse graph
propagation over 15.5M train interactions. Those sweeps are recorded as
`TODO_EXPERIMENT` rather than claimed.

Best test HR@10 model: `lightgcn_tag_evidence`.

Best test NDCG@10 model: `lightgcn_tag_evidence`.

Apple Silicon acceleration:

- MLX was installed and probed.
- MLX dense operations could not run in this Codex session because no Metal
  device was accessible in the headless environment.
- PyTorch was built with MPS support, but `torch.backends.mps.is_available()`
  returned false.
- The completed sparse LightGCN run therefore used PyTorch CPU fallback.

Trace files:

- `outputs/tuning_summary.json`
- `outputs/training_curve.json`
- `outputs/hardware_acceleration.json`
