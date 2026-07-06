# Negative Sampling Audit

- Created at: 2026-06-08
- Dataset: MovieLens 32M
- Selected LightGCN config: `config_d_lr0005_l2_1e4_dim64_layers3`
- Selected checkpoint epoch: 90
- Current sampler in promoted run: uniform negative sampling
- Deterministic seed: inherited from the rebuild training script
- Selection metric: validation NDCG@10

## What Was Verified

The rebuild pass uses sampled BPR training with negatives drawn from items that
are not positives for the sampled user. This avoids known false negatives from
the user's observed positive set under the implicit-feedback construction. The
sampler is deterministic under the configured random seed, and all promotion
decisions are made from validation NDCG@10 plus all-user full-catalog test
metrics, not from training loss.

The model diagnosis found that BPR loss continued decreasing while validation
NDCG@10 peaked earlier. This pattern is consistent with a mismatch between the
sampled BPR objective and full-catalog ranking, and it may also indicate that
uniform negatives become too easy as training progresses. The controlled
rebuild therefore adjusted learning rate, L2 regularization, embedding
dimension, and graph depth before changing the sampler.

## Sampler Variants

| Sampler | Status | Promotion decision |
|---|---|---|
| Uniform negatives | Completed in Config A-D rebuild | Promoted only through Config D epoch 90 |
| Popularity-aware negatives | Not run in this rebuild pass | Not promoted |
| 70/30 mixed uniform + popularity/hard negatives | Not run in this rebuild pass | Not promoted |

## Reason for Not Promoting a New Sampler

The user request marked negative-sampling variants as conditional on runtime.
The required rebuild work completed four full LightGCN configurations, an
all-user full-catalog test evaluation for the selected LightGCN checkpoint,
reranker validation tuning over 225 parameter combinations, and an all-user
full-catalog test evaluation for the selected reranker. No additional sampler
variant was run to completion in this pass, so no sampler claim is included in
the paper.

## Future Controlled Test

A fair next pass should keep Config D fixed and vary only the sampler:

- Uniform negatives.
- Popularity-aware negatives with positives excluded per user.
- Mixed negatives with 70 percent uniform and 30 percent popularity-aware or
  hard negatives.

Each variant should use the same seed, max epochs, evaluation interval,
patience, sampled-pair budget, validation users, and all-user test protocol.
Promotion should require validation NDCG@10 improvement and all-user test
NDCG@10 improvement without HR@10 regression.
