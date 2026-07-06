# Research Plan

## Title

A Hybrid Personalized Movie Recommendation System Using LightGCN and Metadata
Graph Reranking on MovieLens 32M

## Research Questions

1. Does LightGCN improve top-k movie recommendation over non-personalized
   popularity and genre-profile baselines?
2. Does metadata graph reranking improve or preserve ranking quality while
   adding evidence and diversity?
3. How do accuracy, diversity, coverage, and novelty change when metadata
   graph evidence is added to LightGCN?

## Method

The proposed method has four stages:

1. Convert user-movie positive interactions into a bipartite user-item graph.
2. Train LightGCN embeddings with BPR-style pairwise optimization.
3. Rank candidate movies using LightGCN user-item scores.
4. Rerank the top candidates with metadata graph evidence from movie metadata
   and a diversity penalty.

## Baselines

- Popularity ranking.
- Content-based ranking from user genre profiles.
- ItemKNN collaborative filtering if a scalable sparse implementation is used.
- LightGCN without metadata graph reranking.

## Dataset

The default reproducible dataset is MovieLens 32M. Ratings greater than or equal
to four are converted into positive implicit feedback. In the system report,
this can be connected back to the MSS301 platform events such as view, play,
favorite, like, dislike, and watch completion.

## Evaluation

Use temporal leave-two-out evaluation. For each eligible user, the latest
positive interaction is held out for test and the second-latest positive
interaction is held out for validation. Metrics:

- HR@10
- NDCG@10
- Precision@10
- Recall@10
- MAP@10
- Coverage@10
- Intra-list diversity@10
- Novelty@10

## Expected Contributions

1. A reproducible hybrid recommendation experiment for movie recommendation.
2. A LightGCN-based collaborative filtering component suitable for implicit
   feedback.
3. A metadata graph reranking step that adds evidence and diversity.
4. A reproducibility package with cached data artifacts, metrics, and PDF build
   steps.
