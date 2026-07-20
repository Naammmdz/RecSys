## §1 · Core Claim and Narrative
_Written by: outline-agent, Step 1_

**Core claim:** Under one RecBole protocol across movie, e-commerce, and check-in datasets, LightGCN remains a strong simple graph CF baseline, while SGL/NCL and a training-free metadata-graph reranker can improve ranking quality in a dataset-dependent way.

**Narrative tension:** Applied studies often report a single LightGCN run, leaving unclear how vanilla LightGCN compares with classical baselines, graph SSL descendants, and lightweight metadata reranking under a shared protocol.

**Key novelty framing:** Not a new end-to-end architecture; a reproducible comparative benchmark plus a practical hybrid post-processing contribution (LightGCN top-500 + metadata-graph evidence/diversity).

**Outline decisions:**
- Plotting plan: 4 figures (model-zoo bars, relative gains, graph statistics, pipeline diagram)
- Related Work clusters: Classical CF/implicit ranking; Graph CF + SSL; Benchmark frameworks/datasets
- Section structure: Introduction, Related Work, Methodology, Experimental Setup, Results, Threats, Conclusion

**Potential weaknesses flagged at outline stage:**
- Single seed on large datasets (CPU-only)
- Gowalla RS re-split prevents exact published-number reproduction
- Hybrid metadata unavailable for Amazon Beauty and Gowalla in this pipeline
- Shared / lightly overridden hyperparameters rather than exhaustive per-model tuning
