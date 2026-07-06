# Experimental Log

## 1. Experimental Setup

Model: LightGCN.

Framework: RecBole 1.2.0.

Reference model: He et al., "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation", SIGIR 2020, arXiv:2002.02126.

Feedback conversion: ratings greater than or equal to 4 are treated as positive interactions.

Training objective: BPR.

Negative sampling: uniform negative sampling, one negative item per positive interaction.

Evaluation mode: full ranking.

Split: RecBole random split with ratio 80/10/10, grouped by user.

Ordering: temporal ordering when timestamps are available.

Seed: 42.

Maximum epochs: 100.

Early stopping patience: 10.

Validation monitor: NDCG@20.

Model hyperparameters: embedding size 64, two graph propagation layers, Adam optimizer, learning rate 0.001, train batch size 2048, evaluation batch size 4096, L2 regularization 0.0001.

Execution device: CPU. Apple Silicon acceleration was considered, but the RecBole LightGCN implementation in this benchmark depends on PyTorch sparse operations.

## 2. Raw Numeric Data

### Table 1: Processed dataset statistics

| Dataset | Domain | Users | Items | Interactions | Sparsity | Positive rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ML-100K-positive | Movie | 943 | 1448 | 55375 | 0.959446 | rating >= 4 |
| ML-1M | Movie | 6039 | 3534 | 575281 | 0.973044 | rating >= 4 |
| Amazon Beauty | E-commerce | 10554 | 6087 | 94148 | 0.998534 | rating >= 4, 5-core |

### Table 2: Validation metrics from the best validation checkpoint

| Dataset | Recall@20 | NDCG@20 | Recall@10 | NDCG@10 | Hit@10 | Hit@20 | Precision@10 | Precision@20 | MRR@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ML-100K-positive | 0.118526 | 0.068783 | 0.073825 | 0.053999 | 0.225053 | 0.334395 | 0.029512 | 0.025372 | 0.082170 | 0.089693 |
| ML-1M | 0.147155 | 0.089486 | 0.082453 | 0.068897 | 0.314499 | 0.476553 | 0.044756 | 0.041052 | 0.114681 | 0.125858 |
| Amazon Beauty | 0.131987 | 0.057317 | 0.089902 | 0.046512 | 0.095613 | 0.138349 | 0.009969 | 0.007339 | 0.034337 | 0.037232 |

### Table 3: Final test metrics from the best validation checkpoint

| Dataset | Recall@20 | NDCG@20 | Recall@10 | NDCG@10 | Hit@10 | Hit@20 | Precision@10 | Precision@20 | MRR@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ML-100K-positive | 0.129726 | 0.073415 | 0.079187 | 0.057662 | 0.243100 | 0.361996 | 0.033121 | 0.027707 | 0.091310 | 0.099418 |
| ML-1M | 0.124425 | 0.077843 | 0.071856 | 0.062221 | 0.281431 | 0.413285 | 0.039887 | 0.034819 | 0.105490 | 0.114569 |
| Amazon Beauty | 0.093856 | 0.038475 | 0.061921 | 0.030308 | 0.065574 | 0.098361 | 0.006775 | 0.005155 | 0.021404 | 0.023611 |

### Table 4: Contextual values from the original LightGCN paper

| Dataset | Source | Recall@20 | NDCG@20 |
| --- | --- | ---: | ---: |
| Gowalla | Original LightGCN paper | 0.1830 | 0.1554 |
| Yelp2018 | Original LightGCN paper | 0.0649 | 0.0530 |
| Amazon-Book | Original LightGCN paper | 0.0411 | 0.0315 |

## 3. Qualitative Observations

MovieLens 100K and MovieLens 1M have similar final Recall@20. MovieLens 1M has higher final NDCG@20, suggesting stronger top-ranked ordering under this protocol.

Amazon Beauty has lower final NDCG@20, Hit@10, and Precision@10 than both movie datasets. Its sparsity is 0.998534, higher than the two MovieLens datasets, which supports the interpretation that the e-commerce graph is harder under the shared configuration.

The reported final test metrics come from the checkpoint selected by validation NDCG@20. They are not copied from the last epoch blindly.

The current artifacts do not include epoch-level training and validation traces for all three datasets. Training curves should be added in a future benchmark run by persisting per-epoch loss and validation metrics.

## 4. Artifact Paths

- Benchmark root: benchmarks/recbole_lightgcn.
- Result JSON: benchmarks/recbole_lightgcn/results/lightgcn_applied_benchmark_results.json.
- Dataset statistics JSON: benchmarks/recbole_lightgcn/results/lightgcn_applied_benchmark_stats.json.
- Figure generation script: benchmarks/recbole_lightgcn/plot_benchmark_figures.py.
