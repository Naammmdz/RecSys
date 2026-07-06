# Evaluation Scale Summary

## 1000 users

- LightGCN+tag vs popularity HR@10: 0.0400 vs 0.0360.
- LightGCN+tag vs popularity NDCG@10: 0.0181 vs 0.0165.
- LightGCN+tag vs LightGCN HR@10: 0.0400 vs 0.0360.
- LightGCN+tag vs LightGCN NDCG@10: 0.0181 vs 0.0164.
- Coverage@10 remains low for LightGCN+tag: 0.000685 (60 unique movies).
- ILD@10 / Novelty@10 for LightGCN+tag: 0.7978 / 0.3196.

## 10000 users

- LightGCN+tag vs popularity HR@10: 0.0455 vs 0.0442.
- LightGCN+tag vs popularity NDCG@10: 0.0234 vs 0.0225.
- LightGCN+tag vs LightGCN HR@10: 0.0455 vs 0.0443.
- LightGCN+tag vs LightGCN NDCG@10: 0.0234 vs 0.0226.
- Coverage@10 remains low for LightGCN+tag: 0.000891 (78 unique movies).
- ILD@10 / Novelty@10 for LightGCN+tag: 0.7985 / 0.3222.

## 50000 users

- LightGCN+tag vs popularity HR@10: 0.0471 vs 0.0450.
- LightGCN+tag vs popularity NDCG@10: 0.0238 vs 0.0226.
- LightGCN+tag vs LightGCN HR@10: 0.0471 vs 0.0450.
- LightGCN+tag vs LightGCN NDCG@10: 0.0238 vs 0.0227.
- Coverage@10 remains low for LightGCN+tag: 0.001930 (169 unique movies).
- ILD@10 / Novelty@10 for LightGCN+tag: 0.7987 / 0.3230.

## all users

- LightGCN+tag vs popularity HR@10: 0.0469 vs 0.0442.
- LightGCN+tag vs popularity NDCG@10: 0.0237 vs 0.0222.
- LightGCN+tag vs LightGCN HR@10: 0.0469 vs 0.0446.
- LightGCN+tag vs LightGCN NDCG@10: 0.0237 vs 0.0225.
- Coverage@10 remains low for LightGCN+tag: 0.005035 (441 unique movies).
- ILD@10 / Novelty@10 for LightGCN+tag: 0.7986 / 0.3232.

## Stability Conclusion

- Largest completed sample: all users.
- LightGCN+tag beats popularity on NDCG@10.
- LightGCN+tag beats LightGCN alone on NDCG@10.
- Tuned metadata reranking on all users improves further to HR@10 0.0554 and NDCG@10 0.0284.
- Coverage remains extremely low for popularity and LightGCN-family models.
- Tuned metadata reranking improves coverage to 0.005526 with 484 unique recommended movies, but this remains low relative to the 87585-movie catalog.
- Diversity and novelty move only slightly as sample size increases; content-based ranking remains much broader but inaccurate.
