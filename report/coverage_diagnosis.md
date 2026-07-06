# Coverage Diagnosis

Evaluation users: 198979

| Model | Coverage@10 | Unique recommended movies | Most repeated movie | Repeats |
|---|---:|---:|---|---:|
| popularity | 0.001838 | 161 | Usual Suspects, The (1995) (`49`) | 144295 |
| content_based_genre | 0.037895 | 3319 | Once Upon a Time (2008) (`34202`) | 161293 |
| lightgcn_service_aligned | 0.005001 | 438 | Usual Suspects, The (1995) (`49`) | 143264 |
| lightgcn_genre_evidence | 0.005012 | 439 | Fight Club (1999) (`2867`) | 137889 |
| lightgcn_tag_evidence | 0.005035 | 441 | Star Wars: Episode IV - A New Hope (1977) (`257`) | 133826 |
| lightgcn_weighted_graph_evidence | 0.005047 | 442 | Usual Suspects, The (1995) (`49`) | 137908 |
| lightgcn_metadata_graph_evidence_diversity | 0.004989 | 437 | Usual Suspects, The (1995) (`49`) | 138095 |
| tuned metadata reranker | 0.005526 | 484 | Forrest Gump (1994) (`351`) | 126791 |

## Diagnosis

- The evaluator masks each user's training positives before ranking and restores the held-out target score, so the low coverage is not caused by recommending already-seen training items.
- The default LightGCN-family rerankers start from a small LightGCN top candidate pool of 100 candidates, so reranking can reshuffle candidates but cannot introduce long-tail movies that are absent from that pool.
- The tuned reranker increases the candidate pool to 1000 and raises unique recommended movies from 441 to 484 on the all-user evaluation, but the catalog is still concentrated in a few hundred titles.
- Popularity and LightGCN scores are highly concentrated, so many users receive overlapping top-10 lists.
- Metadata evidence is strong enough to improve ranking metrics after tuning, but score normalization is still applied only inside the LightGCN candidate pool; it does not solve candidate-generation concentration by itself.
- No evidence was found that top-k selection reuses a single global top list: per-user masking and per-user LightGCN scores are applied batch by batch.

## Suggested Mitigation

- Increase reranking candidate pools and tune metadata/diversity weights on validation.
- Add a candidate-generation stage that intentionally includes personalized long-tail candidates.
- Add coverage-aware constraints only after preserving validation NDCG@10.
- Implement approximate ItemKNN or ANN-based retrieval as an additional baseline/candidate source.
