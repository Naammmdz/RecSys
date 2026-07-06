# Rebuild Config D Ablation Consistency Check

## Backbone Verification

- Promoted LightGCN backbone: `config_d_lr0005_l2_1e4_dim64_layers3`
- Checkpoint: `experiments/model_rebuild/config_d_lr0005_l2_1e4_dim64_layers3/checkpoints/best_model.pt`
- Best checkpoint epoch: 90
- Embedding dimension: 64
- LightGCN layers: 3
- Learning rate: 0.0005
- L2: 0.0001
- Sampled pairs per epoch: 1,048,576
- Selected by validation ndcg@10=0.024105
- Evaluation: MovieLens 32M temporal leave-two-out, all 198,979 eligible test users, full-catalog batched ranking.
- Masking: train and validation positives are masked during test ranking, with the held-out target score restored.

## Metric Files Used By Main Table III

| Row | Metric file | Checkpoint epoch |
|---|---|---:|
| Rebuilt LightGCN Config D | `outputs/metrics/ml32m_rebuild_config_d_lightgcn.json` | 90 |
| Rebuilt LightGCN+genre | `outputs/metrics/ml32m_rebuild_config_d_genre_rerank.json` | 90 |
| Rebuilt LightGCN+tag | `outputs/metrics/ml32m_rebuild_config_d_tag_rerank.json` | 90 |
| Rebuilt LightGCN+weighted metadata graph | `outputs/metrics/ml32m_rebuild_config_d_weighted_graph.json` | 90 |
| Rebuilt LightGCN+graph+diversity | `outputs/metrics/ml32m_rebuild_config_d_graph_diversity.json` | 90 |
| Rebuilt tuned metadata graph | `outputs/metrics/ml32m_rebuild_config_d_tuned_reranker.json` | 90 |

## Consistency Assertions

- No epoch-70 LightGCN-family metric is used in the main final ablation table.
- Every LightGCN-family row in Table III uses Config D epoch-90 embeddings.
- Popularity and genre content are model-independent baselines.
- The epoch-70 tuned reranker is preserved only for the secondary Backbone Rebuild Comparison.
- Final promoted metric file: `outputs/metrics/ml32m_rebuild_config_d_tuned_reranker.json`.

## Preserved Epoch-70 Baseline

- Preserved file: `outputs/metrics/ml32m_best_reranker.json`.
- Epoch-70 tuned HR@10=0.05543, NDCG@10=0.02835, MAP@10=0.0201, Coverage@10=0.005526, ILD@10=0.8066, Novelty@10=0.3443.
- Config D tuned HR@10=0.05871, NDCG@10=0.03041, MAP@10=0.0219, Coverage@10=0.010276, ILD@10=0.7888, Novelty@10=0.3934.
- The rebuild improves accuracy, MAP, coverage, and novelty, while ILD decreases.
