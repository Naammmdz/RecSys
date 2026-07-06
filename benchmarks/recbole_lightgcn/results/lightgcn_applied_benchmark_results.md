# RecBole LightGCN Applied Benchmark

Generated: 2026-06-29T23:35:54

Protocol: LightGCN, implicit positive interactions, full-ranking evaluation, RS 80/10/10 split grouped by user, temporal ordering when timestamps are available, seed 42.

Primary metrics: Recall@20 and NDCG@20.

| Dataset | Domain | Users | Items | Interactions | Sparsity | Recall@20 | NDCG@20 | Recall@10 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ml-100k-positive | movie | 943 | 1448 | 55375 | 0.959446 | 0.129726 | 0.073415 | 0.079187 | 0.057662 |
| ml-1m | movie | 6039 | 3534 | 575281 | 0.973044 | 0.124425 | 0.077843 | 0.071856 | 0.062221 |
| amazon-beauty | e-commerce | 10554 | 6087 | 94148 | 0.998534 | 0.093856 | 0.038475 | 0.061921 | 0.030308 |

Notes:
- This is an applied benchmark protocol aligned with the LightGCN evaluation style; it is not an exact reproduction of the original SIGIR 2020 benchmark.
- Explicit-rating datasets are converted to implicit feedback with rating >= 4.0.
