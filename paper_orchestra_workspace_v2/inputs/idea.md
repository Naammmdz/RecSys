# Idea Summary

## Working Title

Improving Original LightGCN with Metadata-Graph Evidence and Diversity Reranking

## Problem Statement

Original LightGCN uses only collaborative interactions. It cannot explicitly
represent whether a candidate matches genres in a user's history or whether a
top-$K$ list repeatedly covers the same genre. The question is whether a
training-free metadata-graph reranker can improve the original LightGCN output
without replacing its embeddings, loss, or candidate generator.

## Research Goal

This paper is a focused LightGCN ablation study. Starting from an unchanged
LightGCN checkpoint, it compares: (1) original LightGCN, (2) LightGCN + genre
evidence, (3) LightGCN + genre diversity, and (4) LightGCN + both evidence and
diversity. The comparison uses MovieLens 100K, MovieLens 1M, Amazon Beauty, and
Amazon Digital Music, where genre/category metadata is available.

## Core Hypothesis

Genre evidence can correct the ordering of candidates already retrieved by
LightGCN; diversity can reduce redundant genre coverage but may trade off
relevance. Validation-tuned evidence plus diversity should expose whether the
two signals are complementary.

## Core Claim

The contribution is not a replacement recommender. It is a controlled extension
of original LightGCN: retain graph propagation and BPR training, retrieve the
top-500 candidates, and greedily rerank the top 20 using normalized LightGCN
score, user-history genre evidence, and genre-set diversity. Ablation identifies
which added signal changes Recall@20 and NDCG@20.

## Scope

Variants:
- Original LightGCN (unchanged candidate order)
- LightGCN + genre evidence only
- LightGCN + genre diversity only
- LightGCN + genre evidence + diversity (full hybrid)

Datasets:
- ML-100K-positive (movie genres; seed 42)
- ML-1M (movie genres; seed 42)
- Amazon Beauty (product categories; seed 42)
- Amazon Digital Music (product categories; seed 42)

## Method Summary

Ratings $\geq4$ are converted to implicit positives. Original LightGCN is
trained with BPR in RecBole. Every variant receives exactly the same top-500
LightGCN pool. Genre evidence measures overlap between candidate genres and the
union of genres in the user's training history. Diversity is the mean Jaccard
distance from already selected genre sets. Weights are tuned separately for
each ablation on validation NDCG@20, then frozen for test evaluation.

## Expected Paper Framing

- Explain precisely what remains unchanged from original LightGCN.
- Present the metadata-graph reranker as a post-processing extension.
- Report a four-way ablation so any gain can be attributed to genre evidence,
  diversity, or their combination.
- Avoid claims about unrelated model families.

## Known Limitations

- The focused ablation uses seed 42 and four metadata-backed datasets.
- Metadata is limited to genres; no text, cast, director, or temporal features.
- Reranking cannot recover relevant items absent from the LightGCN top-500 pool.
- NDCG/Recall do not directly quantify catalog or intra-list diversity.
