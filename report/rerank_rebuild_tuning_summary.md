# Reranker Candidate Pool Audit

- Created at: 2026-06-08T09:49:28.930558+00:00
- Checkpoint: `experiments/model_rebuild/config_d_lr0005_l2_1e4_dim64_layers3/checkpoints/best_model.pt`
- Checkpoint epoch: 90
- Validation users: 1000
- Selection metric: ndcg@10
- Current best validation NDCG@10: 0.031807
- Validation improved over current: True
- Grid size: 225
- Runtime seconds: 79.3

## Incumbent Weight Pool Sweep

| Candidate pool | HR@10 | NDCG@10 | Coverage@10 | ILD@10 | Novelty@10 |
|---:|---:|---:|---:|---:|---:|
| 1000 | 0.0640 | 0.031199 | 0.000879 | 0.8085 | 0.3423 |
| 2000 | 0.0660 | 0.032148 | 0.000868 | 0.8095 | 0.3458 |
| 5000 | 0.0670 | 0.032149 | 0.000913 | 0.8104 | 0.3491 |

## Best Validation Config

| Parameter | Value |
|---|---:|
| alpha | 0.5 |
| beta_tag | 0.4 |
| beta_genre | 0.05 |
| beta_year | 0.05 |
| gamma_diversity | 0.0 |
| candidate_pool | 5000 |

## Best Validation Metrics

| Metric | Value |
|---|---:|
| hr@10 | 0.071000 |
| ndcg@10 | 0.033577 |
| precision@10 | 0.007100 |
| recall@10 | 0.071000 |
| map@10 | 0.022509 |
| coverage@10 | 0.001884 |
| intra_list_diversity@10 | 0.789101 |
| novelty@10 | 0.392108 |
| unique_recommended | 165 |

## Top Validation Configs

| Rank | NDCG@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Params |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.033577 | 0.0710 | 0.001884 | 0.7891 | 0.3921 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.0, 'candidate_pool': 5000}` |
| 2 | 0.033427 | 0.0680 | 0.001861 | 0.7777 | 0.3941 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.1, 'beta_year': 0.0, 'gamma_diversity': 0.0, 'candidate_pool': 5000}` |
| 3 | 0.033402 | 0.0710 | 0.001827 | 0.8001 | 0.3915 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.05, 'candidate_pool': 5000}` |
| 4 | 0.033382 | 0.0700 | 0.001747 | 0.8051 | 0.3895 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.0, 'beta_year': 0.05, 'gamma_diversity': 0.05, 'candidate_pool': 5000}` |
| 5 | 0.033246 | 0.0680 | 0.001895 | 0.7833 | 0.3948 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.1, 'beta_year': 0.05, 'gamma_diversity': 0.0, 'candidate_pool': 5000}` |
| 6 | 0.033237 | 0.0700 | 0.001758 | 0.8144 | 0.3896 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.0, 'beta_year': 0.05, 'gamma_diversity': 0.1, 'candidate_pool': 5000}` |
| 7 | 0.033216 | 0.0700 | 0.001701 | 0.7891 | 0.3851 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.0, 'candidate_pool': 2000}` |
| 8 | 0.033207 | 0.0700 | 0.001781 | 0.8092 | 0.3914 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.1, 'candidate_pool': 5000}` |
| 9 | 0.033199 | 0.0690 | 0.001016 | 0.8095 | 0.3592 | `{'alpha': 0.7, 'beta_tag': 0.4, 'beta_genre': 0.1, 'beta_year': 0.05, 'gamma_diversity': 0.15, 'candidate_pool': 5000}` |
| 10 | 0.033152 | 0.0700 | 0.001621 | 0.8157 | 0.3850 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.15, 'candidate_pool': 2000}` |

## Notes

- This audit does not retrain LightGCN and does not overwrite the verified main result.
- Candidate-pool expansion and reranker weights are selected by validation NDCG@10.
- Diversity weights are evaluated only on the top validation configurations to keep the pass tractable.
- A configuration is not promoted unless validation and all-user test promotion rules are satisfied.
