# Artifact Verification

Generated at: 2026-06-05T16:55:15.968075+00:00

- Dataset: MovieLens 32M
- Split protocol: temporal leave-two-out
- Validation interactions/users: 198979 / 198979
- Test interactions/users: 198979 / 198979
- Checkpoint used for test: `experiments/lightgcn_ml32m_earlystop/checkpoints/best_model.pt`
- Best epoch: 70
- Best validation NDCG@10: 0.024017
- Masking rule verified in evaluator: test evaluation masks train+validation positives; validation evaluation masks train positives.

| Check | Status |
|---|---:|
| best checkpoint exists | pass |
| best epoch is 70 | pass |
| best checkpoint is not epoch 120 | pass |
| user embedding row count matches users | pass |
| movie embedding row count matches movies | pass |
| processed split cache exists | pass |
| one validation target per user | pass |
| one test target per user | pass |
| validation users equal test users | pass |
| Recall@10 equals HR@10 in JSON | pass |
| paper has no final MovieLens 100K/1M metric claim | pass |
| paper metrics match current 1000-user JSON | pass |
