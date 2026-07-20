# Multi-Model RecBole Zoo Benchmark

Generated: 2026-07-19T03:16:39

Protocol: RS 80/10/10, group_by=user, order=TO, mode=full, emb≈64, early-stop on NDCG@20.

## Dataset statistics

| Dataset | Domain | Users | Items | Interactions | Sparsity |
| --- | --- | ---: | ---: | ---: | ---: |
| ml-1m | movie | 6039 | 3534 | 575281 | 0.973044 |

## Primary results (test)

| Model | Dataset | Seed | Recall@20 | NDCG@20 | Recall@10 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LightGCN | ml-1m | 43 | 0.119996 | 0.077361 | 0.069223 | 0.062201 |
| LightGCN | ml-1m | 44 | 0.119411 | 0.077807 | 0.069925 | 0.062649 |

## Mean ± std (multi-seed)

| Model | Dataset | n | Recall@20 | NDCG@20 |
| --- | --- | ---: | ---: | ---: |
| LightGCN | ml-1m | 2 | 0.119704±0.000293 | 0.077584±0.000223 |

