# Reranker Tuning Summary

- Checkpoint: `experiments/lightgcn_ml32m_earlystop/checkpoints/best_model.pt`
- Checkpoint epoch: 70
- Validation users: 1000
- Test users: 198979
- Grid size: 298
- Selection metric: ndcg@10

## Best Validation Config

| Parameter | Value |
|---|---:|
| alpha | 0.6 |
| beta_tag | 0.3 |
| beta_genre | 0.05 |
| beta_year | 0.05 |
| gamma_diversity | 0.1 |
| candidate_pool | 1000 |

## Best Validation Metrics

| Metric | Value |
|---|---:|
| hr@10 | 0.066000 |
| ndcg@10 | 0.031807 |
| precision@10 | 0.006600 |
| recall@10 | 0.066000 |
| map@10 | 0.021650 |
| coverage@10 | 0.000879 |
| intra_list_diversity@10 | 0.806609 |
| novelty@10 | 0.341406 |
| unique_recommended | 77 |

## Test Metrics From Best Config

| Metric | Value |
|---|---:|
| hr@10 | 0.055428 |
| ndcg@10 | 0.028351 |
| precision@10 | 0.005543 |
| recall@10 | 0.055428 |
| map@10 | 0.020135 |
| coverage@10 | 0.005526 |
| intra_list_diversity@10 | 0.806628 |
| novelty@10 | 0.344297 |
| unique_recommended | 484 |

## Top Validation Configs

| Rank | NDCG@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Params |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.0318 | 0.0660 | 0.000879 | 0.8066 | 0.3414 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.1, 'candidate_pool': 1000}` |
| 2 | 0.0318 | 0.0650 | 0.000856 | 0.8120 | 0.3399 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.0, 'beta_year': 0.05, 'gamma_diversity': 0.1, 'candidate_pool': 1000}` |
| 3 | 0.0315 | 0.0660 | 0.000868 | 0.7984 | 0.3399 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.0, 'beta_year': 0.05, 'gamma_diversity': 0.0, 'candidate_pool': 1000}` |
| 4 | 0.0313 | 0.0650 | 0.000845 | 0.8057 | 0.3399 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.0, 'beta_year': 0.05, 'gamma_diversity': 0.05, 'candidate_pool': 1000}` |
| 5 | 0.0312 | 0.0640 | 0.000811 | 0.8117 | 0.3365 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.0, 'beta_year': 0.05, 'gamma_diversity': 0.1, 'candidate_pool': 500}` |
| 6 | 0.0311 | 0.0650 | 0.000891 | 0.8003 | 0.3436 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.1, 'beta_year': 0.05, 'gamma_diversity': 0.1, 'candidate_pool': 1000}` |
| 7 | 0.0309 | 0.0640 | 0.000811 | 0.7983 | 0.3368 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.0, 'beta_year': 0.05, 'gamma_diversity': 0.0, 'candidate_pool': 500}` |
| 8 | 0.0309 | 0.0640 | 0.000856 | 0.7997 | 0.3384 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.05, 'beta_year': 0.05, 'gamma_diversity': 0.05, 'candidate_pool': 500}` |
| 9 | 0.0308 | 0.0640 | 0.000811 | 0.8054 | 0.3366 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.0, 'beta_year': 0.05, 'gamma_diversity': 0.05, 'candidate_pool': 500}` |
| 10 | 0.0307 | 0.0650 | 0.000891 | 0.7931 | 0.3436 | `{'alpha': 0.6, 'beta_tag': 0.3, 'beta_genre': 0.1, 'beta_year': 0.05, 'gamma_diversity': 0.05, 'candidate_pool': 1000}` |

## Notes

- Reranker tuning uses epoch-70 LightGCN embeddings and does not retrain LightGCN.
- Metadata component scores are min-max normalized overlap counts within each candidate pool.
- The base alpha/beta/candidate_pool grid is evaluated with gamma=0.0; gamma=0.05 and gamma=0.1 are then evaluated on the strongest validation configurations for tractability.
- The validation-user sample is fixed with seed 42.
