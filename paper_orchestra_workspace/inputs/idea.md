# Idea Summary

## Working Title

An Applied Benchmark Study of LightGCN for Recommendation Across Movie and E-commerce Datasets

## Research Goal

This paper is an applied benchmark study, not a new model paper. The goal is to evaluate whether LightGCN can be applied consistently across multiple recommendation datasets under one reproducible RecBole protocol.

## Core Claim

LightGCN remains a practical graph collaborative filtering baseline across movie and e-commerce recommendation datasets when explicit ratings are converted into implicit positive interactions and evaluated with full-ranking metrics. The same protocol shows similar ranking quality on MovieLens 100K and MovieLens 1M, while Amazon Beauty is harder because the processed interaction graph is much sparser.

## Scope

The paper evaluates LightGCN on:

- ML-100K-positive, a positive-feedback version of MovieLens 100K.
- ML-1M, a larger movie recommendation dataset.
- Amazon Beauty, an e-commerce product recommendation dataset.

The paper does not claim exact reproduction of the original LightGCN SIGIR 2020 experiments because it does not use the same Gowalla, Yelp2018, and Amazon-Book benchmark suite. The original paper's reported values are used only as contextual scale references.

## Method Summary

Ratings greater than or equal to 4 are treated as positive interactions. Each dataset is represented as a user-item bipartite graph. LightGCN learns user and item embeddings through linear graph propagation over the normalized user-item adjacency matrix. The final embedding is the average of layer embeddings. User-item scores are dot products, and optimization uses BPR with uniform negative sampling.

## Expected Paper Framing

- Position LightGCN as a simplified graph collaborative filtering model.
- Use RecBole as the reproducible benchmark framework.
- Report dataset statistics, protocol, full-ranking metrics, and validation-based checkpoint selection.
- Use Recall@20 and NDCG@20 as primary metrics.
- Use Recall@10, NDCG@10, Hit@10/20, Precision@10/20, and MRR@10/20 as secondary metrics.
- Include figures for primary ranking metrics and graph sparsity/scale.

## Known Limitations

- Single shared hyperparameter configuration.
- Single seed.
- CPU execution.
- No epoch-level training curves persisted for all three datasets.
- No BPR-MF, popularity, NGCF, or contrastive graph baseline in the current experiment.
