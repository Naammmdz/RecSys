# Qualitative observations (for paper)

## Gowalla sanity check vs published LightGCN

| Source | Recall@20 | NDCG@20 |
| --- | ---: | ---: |
| LightGCN paper (original split) | 0.1830 | 0.1554 |
| This study LightGCN (RS re-split) | 0.1370 | 0.0874 |
| This study SGL (RS re-split) | 0.1841 | 0.1146 |

SGL Recall@20 under our RS protocol is close to the original LightGCN published
Recall@20 scale, but NDCG@20 remains lower and the split is different, so this
is a contextual sanity check rather than exact reproduction.

## Key comparative findings

1. ItemKNN dominates dense ML-100K under the shared protocol.
2. LightGCN ≈ BPR ≈ ItemKNN on ML-1M.
3. LightGCN is best RecBole zoo model on Amazon Beauty.
4. SGL is best on Gowalla (+31% NDCG@20 vs LightGCN).
5. Default RecBole NCL collapses on all four datasets in this setup.
6. Hybrid metadata rerank helps modestly on ML-100K; neutral on ML-1M.
