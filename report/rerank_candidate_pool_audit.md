# Reranker Candidate Pool Audit

- Created at: 2026-06-08T08:16:24.789879+00:00
- Checkpoint: `experiments/lightgcn_ml32m_earlystop/checkpoints/best_model.pt`
- Checkpoint epoch: 70
- Validation users: 1000
- Selection metric: ndcg@10
- Current best validation NDCG@10: 0.031807
- Validation improved over current: True
- Grid size: 225
- Runtime seconds: 76.5

## Incumbent Weight Pool Sweep

| Candidate pool | HR@10 | NDCG@10 | Coverage@10 | ILD@10 | Novelty@10 |
|---:|---:|---:|---:|---:|---:|
| 1000 | 0.0660 | 0.031807 | 0.000879 | 0.8066 | 0.3414 |
| 2000 | 0.0670 | 0.032183 | 0.000891 | 0.8072 | 0.3447 |
| 5000 | 0.0670 | 0.032198 | 0.000902 | 0.8086 | 0.3472 |

## Best Validation Config

| Parameter | Value |
|---|---:|
| alpha | 0.5 |
| beta_tag | 0.4 |
| beta_genre | 0.1 |
| beta_year | 0.05 |
| gamma_diversity | 0.0 |
| candidate_pool | 5000 |

## Best Validation Metrics

| Metric | Value |
|---|---:|
| hr@10 | 0.068000 |
| ndcg@10 | 0.033793 |
| precision@10 | 0.006800 |
| recall@10 | 0.068000 |
| map@10 | 0.023540 |
| coverage@10 | 0.001884 |
| intra_list_diversity@10 | 0.782935 |
| novelty@10 | 0.391666 |
| unique_recommended | 165 |

## Top Validation Configs

| Rank | NDCG@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Params |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.033793 | 0.0680 | 0.001884 | 0.7829 | 0.3917 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.1, 'beta_year': 0.05, 'gamma_diversity': 0.0, 'candidate_pool': 5000}` |
| 2 | 0.033759 | 0.0720 | 0.001770 | 0.8083 | 0.3876 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.1, 'candidate_pool': 5000}` |
| 3 | 0.033625 | 0.0680 | 0.001918 | 0.7771 | 0.3906 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.1, 'beta_year': 0.0, 'gamma_diversity': 0.0, 'candidate_pool': 5000}` |
| 4 | 0.033594 | 0.0680 | 0.001850 | 0.7926 | 0.3913 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.1, 'beta_year': 0.05, 'gamma_diversity': 0.05, 'candidate_pool': 5000}` |
| 5 | 0.033484 | 0.0680 | 0.001884 | 0.7870 | 0.3902 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.1, 'beta_year': 0.0, 'gamma_diversity': 0.05, 'candidate_pool': 5000}` |
| 6 | 0.033450 | 0.0700 | 0.001861 | 0.7994 | 0.3883 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.05, 'candidate_pool': 5000}` |
| 7 | 0.033426 | 0.0710 | 0.001050 | 0.8011 | 0.3606 | `{'alpha': 0.5, 'beta_tag': 0.3, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.05, 'candidate_pool': 5000}` |
| 8 | 0.033254 | 0.0700 | 0.001781 | 0.8138 | 0.3858 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.0, 'beta_year': 0.05, 'gamma_diversity': 0.1, 'candidate_pool': 5000}` |
| 9 | 0.033210 | 0.0680 | 0.001713 | 0.7955 | 0.3843 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.1, 'beta_year': 0.0, 'gamma_diversity': 0.1, 'candidate_pool': 2000}` |
| 10 | 0.033208 | 0.0700 | 0.001770 | 0.8156 | 0.3882 | `{'alpha': 0.5, 'beta_tag': 0.4, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.15, 'candidate_pool': 5000}` |

## Notes

- This audit does not retrain LightGCN and does not overwrite the verified main result.
- Candidate-pool expansion and reranker weights are selected by validation NDCG@10.
- Diversity weights are evaluated only on the top validation configurations to keep the pass tractable.
- A configuration is not promoted unless validation and all-user test promotion rules are satisfied.
