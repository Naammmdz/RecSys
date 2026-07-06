# Original Project Audit

Implemented for real in `MSS301-MovieRecomendSystem/recommendation_backend`:

- Event logging converts user actions into weighted implicit feedback.
- Dataset building aggregates events and creates temporal train/validation/test
  splits.
- LightGCN is implemented in PyTorch with trainable user/item embeddings,
  normalized bipartite sparse adjacency, multi-layer propagation, layer
  aggregation, BPR loss, negative sampling, and artifact export.
- Model serving loads exported embeddings and scores candidate movies by dot
  product.
- Evaluation masks training positives and reports top-k ranking metrics.
- Recommendation service includes candidate generation, production filters,
  fallback logic, caching, and online trace fields.
- Graph evidence reranking retrieves shared metadata attributes between
  candidate movies and user history, applies attribute weights, normalizes graph
  score, and combines LightGCN, graph evidence, and diversity terms.

Simplified or missing in the old research repo:

- The old MovieLens 100K experiment used a numpy LightGCN approximation that
  trained raw embeddings and propagated only after training.
- It did not use MovieLens 1M, validation split, checkpoint export, ItemKNN
  baseline, coverage/diversity/novelty metrics, or service-aligned graph
  evidence scoring.
- It overused GraphRAG terminology even though MovieLens metadata only supports
  genres and title years.

Ported into the current experiment:

- MovieLens 1M loader with contiguous ID remapping.
- Temporal leave-two-out split.
- PyTorch LightGCN aligned with the backend propagation and BPR mechanics.
- Metadata graph evidence reranker with genre/year evidence and diversity.
- Popularity, genre content, ItemKNN, LightGCN, and reranking ablations.
- Traceable JSON/Markdown outputs and model artifacts.

Remaining work:

- Run longer LightGCN training schedules and multi-seed sweeps.
- Vectorize full-user evaluation.
- Add richer movie metadata before claiming full GraphRAG.
- Validate on production event logs and online metrics.
