# LightGCN Model Rebuild Summary

- Created at: 2026-06-08T09:43:09.211914+00:00
- Baseline checkpoint epoch: 70
- Baseline validation NDCG@10: 0.024017
- Selection metric: validation ndcg@10
- Completed configs: 4
- Best rebuild config: `config_d_lr0005_l2_1e4_dim64_layers3`
- Best rebuild validation NDCG@10: 0.024105

| Config | Best epoch | Validation HR@10 | Validation NDCG@10 | Checkpoint |
|---|---:|---:|---:|---|
| `config_a_lr0005_l2_1e4_dim64_layers2` | 110 | 0.0480 | 0.023740 | `/Users/naammm/Workspace/MSS-Project/hybrid-movie-recommendation-research/experiments/model_rebuild/config_a_lr0005_l2_1e4_dim64_layers2/checkpoints/best_model.pt` |
| `config_b_lr0005_l2_5e4_dim64_layers2` | 95 | 0.0480 | 0.023711 | `/Users/naammm/Workspace/MSS-Project/hybrid-movie-recommendation-research/experiments/model_rebuild/config_b_lr0005_l2_5e4_dim64_layers2/checkpoints/best_model.pt` |
| `config_c_lr001_l2_1e4_dim128_layers2` | 80 | 0.0480 | 0.023843 | `/Users/naammm/Workspace/MSS-Project/hybrid-movie-recommendation-research/experiments/model_rebuild/config_c_lr001_l2_1e4_dim128_layers2/checkpoints/best_model.pt` |
| `config_d_lr0005_l2_1e4_dim64_layers3` | 90 | 0.0490 | 0.024105 | `/Users/naammm/Workspace/MSS-Project/hybrid-movie-recommendation-research/experiments/model_rebuild/config_d_lr0005_l2_1e4_dim64_layers3/checkpoints/best_model.pt` |

## Promotion Status

A rebuild checkpoint is eligible for all-user test evaluation only if validation NDCG@10 improves over the epoch-70 baseline. It is not promoted by training loss.

`config_d_lr0005_l2_1e4_dim64_layers3` is the only rebuild checkpoint that
improves validation NDCG@10 over the epoch-70 baseline. It was therefore
evaluated on the all-user full-catalog test split. The checkpoint is promoted as
the rebuilt LightGCN backbone because:

- Validation NDCG@10 improves from 0.024017 to 0.024105.
- All-user test NDCG@10 improves from the epoch-70 LightGCN value 0.022488 to
  0.022527.
- All-user test HR@10 improves from the epoch-70 LightGCN value 0.044588 to
  0.044758.
- The improvement is small, so the paper should describe it as a controlled
  backbone improvement, not as a major standalone LightGCN breakthrough.

## Promoted Rebuild LightGCN Test Metrics

- Output JSON: `outputs/metrics/ml32m_rebuild_config_d_lightgcn.json`
- Legacy alias retained: `outputs/metrics/ml32m_rebuild_best_lightgcn.json`
- Experiment directory: `experiments/model_rebuild/config_d_lr0005_l2_1e4_dim64_layers3`
- Checkpoint: `experiments/model_rebuild/config_d_lr0005_l2_1e4_dim64_layers3/checkpoints/best_model.pt`
- Best epoch: 90
- Test users: 198979
- Evaluation: all-user full-catalog batched ranking

| Metric | Value |
|---|---:|
| HR@10 | 0.044758 |
| NDCG@10 | 0.022527 |
| Precision@10 | 0.004476 |
| Recall@10 | 0.044758 |
| MAP@10 | 0.015845 |
| Coverage@10 | 0.003117 |
| ILD@10 | 0.784788 |
| Novelty@10 | 0.316711 |
| Unique recommended | 273 |

## Rebuilt Metadata Reranker Promotion

The promoted rebuilt LightGCN checkpoint was then used for metadata graph
reranker tuning. The selected reranker is promoted as the final paper model
because it improves the verified epoch-70 tuned reranker on the primary
accuracy metrics and on catalog coverage:

- Old tuned reranker NDCG@10: 0.028351
- Rebuilt tuned reranker NDCG@10: 0.030410
- Old tuned reranker HR@10: 0.055428
- Rebuilt tuned reranker HR@10: 0.058715
- Old tuned reranker Coverage@10: 0.005526
- Rebuilt tuned reranker Coverage@10: 0.010276

The rebuilt reranker does not dominate every metric. ILD@10 decreases from
0.806628 to 0.788757, so the paper must report this as an accuracy, novelty,
and coverage improvement with a diversity trade-off.

## Promoted Rebuilt Reranker Test Metrics

- Output JSON: `outputs/metrics/ml32m_rebuild_config_d_tuned_reranker.json`
- Legacy alias retained: `outputs/metrics/ml32m_rebuild_best_reranker.json`
- Tuning summary: `outputs/model_rebuild/rerank_rebuild_tuning_summary.json`
- Validation selection metric: NDCG@10
- Reranker parameters: `alpha=0.5`, `beta_tag=0.4`, `beta_genre=0.05`,
  `beta_year=0.05`, `gamma_diversity=0.0`, `candidate_pool=5000`

| Metric | Value |
|---|---:|
| HR@10 | 0.058715 |
| NDCG@10 | 0.030410 |
| Precision@10 | 0.005871 |
| Recall@10 | 0.058715 |
| MAP@10 | 0.021851 |
| Coverage@10 | 0.010276 |
| ILD@10 | 0.788757 |
| Novelty@10 | 0.393389 |
| Unique recommended | 900 |

## Final Decision

The final paper should use `config_d_lr0005_l2_1e4_dim64_layers3` epoch 90 as
the LightGCN backbone and the rebuilt tuned metadata graph reranker as the main
result. The epoch-70 checkpoint and its tuned reranker remain preserved as the
verified baseline and should be reported as the previous strongest result.

After promoting Config D, the final LightGCN-family ablation set was recomputed
from the epoch-90 user and movie embeddings. The main final table uses:

- `outputs/metrics/ml32m_rebuild_config_d_lightgcn.json`
- `outputs/metrics/ml32m_rebuild_config_d_genre_rerank.json`
- `outputs/metrics/ml32m_rebuild_config_d_tag_rerank.json`
- `outputs/metrics/ml32m_rebuild_config_d_weighted_graph.json`
- `outputs/metrics/ml32m_rebuild_config_d_graph_diversity.json`
- `outputs/metrics/ml32m_rebuild_config_d_tuned_reranker.json`

The consistency report is
`report/rebuild_config_d_ablation_consistency_check.md`; it records that no
epoch-70 LightGCN-family metric is used in the main final ablation table.
