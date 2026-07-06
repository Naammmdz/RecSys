# Metrics Summary

Generated at: 2026-06-12T16:21:08.561088+00:00

## Config D Epoch-90 Test Metrics

| Model | hr@10 | ndcg@10 | precision@10 | recall@10 | map@10 | coverage@10 | intra_list_diversity@10 | novelty@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.044206 | 0.022233 | 0.004421 | 0.044206 | 0.015620 | 0.001838 | 0.794492 | 0.313431 |
| Genre content | 0.000734 | 0.000285 | 0.000073 | 0.000734 | 0.000153 | 0.037895 | 0.386703 | 0.995768 |
| Rebuilt LightGCN Config D | 0.044758 | 0.022527 | 0.004476 | 0.044758 | 0.015845 | 0.003117 | 0.784788 | 0.316711 |
| Rebuilt LightGCN+genre | 0.044723 | 0.022448 | 0.004472 | 0.044723 | 0.015752 | 0.003094 | 0.766614 | 0.323809 |
| Rebuilt LightGCN+tag | 0.046889 | 0.023703 | 0.004689 | 0.046889 | 0.016733 | 0.003106 | 0.802728 | 0.320770 |
| Rebuilt LightGCN+weighted metadata graph | 0.044919 | 0.022609 | 0.004492 | 0.044919 | 0.015900 | 0.003083 | 0.784594 | 0.317478 |
| Rebuilt LightGCN+graph+diversity | 0.045090 | 0.022725 | 0.004509 | 0.045090 | 0.015999 | 0.003071 | 0.799930 | 0.317519 |
| Rebuilt tuned metadata graph | 0.058715 | 0.030410 | 0.005871 | 0.058715 | 0.021851 | 0.010276 | 0.788757 | 0.393389 |

## Traceability

- Dataset stats: outputs/ml32m_dataset_stats.json
- Config D ablation metrics: outputs/metrics/ml32m_rebuild_config_d_*.json
- Final promoted metric file: outputs/metrics/ml32m_rebuild_config_d_tuned_reranker.json
- Ablation consistency report: report/rebuild_config_d_ablation_consistency_check.md
- LightGCN checkpoint selection: outputs/model_rebuild/config_d_lr0005_l2_1e4_dim64_layers3.json
- Epoch-70 metrics are preserved only as previous baseline artifacts.
- TODO_EXPERIMENT: ItemKNN skipped because 87585 items exceeds dense similarity max_items=20000.
