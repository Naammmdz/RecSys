# Experimental Log — Multi-seed LightGCN Hybrid Ablation

## Setup

- Backbone: RecBole LightGCN (unchanged embeddings / BPR / top-500 pool).
- Datasets: ML-100K, ML-1M, Amazon Beauty, Amazon Digital Music.
- Seeds: 42, 43, 44 (mean ± std).
- Metrics: Recall@20, NDCG@20, ILD@20, Coverage@20.
- Conditions: original, pure MMR, evidence, diversity, full hybrid.
- Raw: `benchmarks/recbole_lightgcn/results/lightgcn_hybrid_ablation.json`.

## Aggregate ΔNDCG@20 and ΔILD@20 (vs original)

| Dataset | Best relevance | ΔNDCG | Best ILD lift | Notes |
| --- | --- | ---: | --- | --- |
| ML-100K | Diversity / MMR | ~+0.6–0.7% (± large) | MMR +4.0% ILD | NDCG within seed noise |
| ML-1M | Diversity | +0.34±0.38% | Diversity +4.1% ILD | Evidence hurts NDCG |
| Beauty | Full hybrid | +1.56±1.11% | MMR +4.9% ILD | MMR hurts NDCG |
| Dig. Music | Evidence | +5.93±1.67% | MMR +4.7% ILD | Strongest relevance signal |

## Main takeaways

1. Multi-seed revises the single-seed MovieLens story: relevance gains are not robust.
2. Diversity claims are now measurable: diversity/MMR raise ILD; evidence lowers ILD.
3. Pure MMR is a diversity baseline, not a relevance winner.
4. History-aware category evidence is the key relevance lever on Digital Music.
