# Model Rebuild Diagnosis

## Baseline

- Dataset: MovieLens 32M.
- Split: temporal leave-two-out.
- Current verified LightGCN checkpoint: epoch 70.
- Current final model: epoch-70 LightGCN embeddings plus tuned metadata graph reranking.
- Current reranker all-user test NDCG@10: 0.028351.
- Current reranker all-user test HR@10: 0.055428.

## Training Curve Interpretation

The continued LightGCN run shows a generalization gap. Sampled BPR loss keeps
falling after epoch 70: it decreases from 0.5140 at epoch 51 to 0.1821 at epoch
120. Validation NDCG@10, however, peaks at epoch 70 with 0.024017 and then
stays lower through the early-stopping window. This means the model continues
to optimize the sampled pairwise objective while no longer improving the
held-out temporal ranking objective.

This is evidence of overfitting to the sampled BPR training distribution, or at
least objective mismatch between sampled BPR loss and full-catalog validation
NDCG@10. The epoch-70 checkpoint should therefore remain the baseline until a
new checkpoint beats it on validation NDCG@10 and then passes all-user test
evaluation.

## BPR Sampling

The current sampler is uniform over unobserved items after excluding each
user's positives. With a catalog of 87585 movies, many sampled negatives are
likely easy negatives. Easy negatives can keep reducing BPR loss without
materially improving top-10 ranking among hard full-catalog competitors. A
popularity-aware or mixed sampler may provide harder negatives, but it must be
validated because overly popularity-biased negatives can also distort ranking
toward popular items.

## Regularization

The baseline uses L2 regularization 1e-4. Because validation peaks while
training loss continues to fall, stronger regularization is plausible. Config B
therefore tests 5e-4 with the same embedding dimension and graph depth.

## Learning Rate

The baseline continuation used learning rate 0.001. A lower learning rate may
reduce overshooting after useful validation improvements and may interact
better with early stopping. Config A and Config B use 0.0005.

## Embedding Dimension

The baseline embedding dimension is 64. This dimension may be either
underpowered for MovieLens 32M or already sufficient given the low validation
NDCG. Config C tests dimension 128 to evaluate whether additional capacity
helps. The promotion rule prevents promoting a larger model if it only lowers
training loss or overfits.

## Graph Layers

The baseline uses two LightGCN propagation layers. Three layers may capture
wider collaborative neighborhoods, but deeper propagation can oversmooth
embeddings on user-item graphs. Config D tests three layers with the lower
learning rate.

## Validation Sample Size

The baseline model selection used a fixed 1000-user validation sample. This is
tractable but noisy relative to 198979 eligible users. Rebuild configs are
first selected by the same validation protocol for comparability. A candidate
checkpoint is not promoted unless it also improves all-user full-catalog test
metrics.

## Reranking Compensation

The tuned metadata graph reranker improves the final all-user result more than
LightGCN alone. This suggests metadata evidence, especially tags, compensates
for limitations in the collaborative ranking. A rebuilt LightGCN checkpoint
must therefore be evaluated both as a backbone and after reranker tuning.
