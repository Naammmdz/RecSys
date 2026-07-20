# LightGCN Baseline vs Validation-Tuned LightGCN

Generated: 2026-07-15T01:09:40

Selection rule: choose the LightGCN-family variant with the best validation NDCG@20 per dataset, then report its test metrics.

| Dataset | Baseline Recall@20 | Tuned Recall@20 | Δ Recall@20 | Baseline NDCG@20 | Tuned NDCG@20 | Δ NDCG@20 | Promoted variant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ml-100k-positive | 0.129726 | 0.196106 | +0.066380 | 0.073415 | 0.109997 | +0.036582 | LightGCN-tuned-lr002 |
| ml-1m | 0.124425 | 0.128270 | +0.003845 | 0.077843 | 0.078956 | +0.001113 | LightGCN-tuned-lr002 |
| amazon-beauty | 0.093856 | 0.097334 | +0.003478 | 0.038475 | 0.040247 | +0.001772 | LightGCN-tuned-emb128 |

Notes:
- The model architecture remains LightGCN; the improvement is validation-guided configuration tuning.
- The baseline row is loaded from lightgcn_applied_benchmark_results.json.
- No test metric is used for model selection.
