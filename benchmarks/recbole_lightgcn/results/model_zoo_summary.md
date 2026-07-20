# Model zoo summary

Generated from `model_zoo_benchmark_results.json`.

## Mean ± std primary metrics

| Model | Dataset | n | Recall@20 | NDCG@20 |
| --- | --- | ---: | ---: | ---: |
| BPR | Amazon Beauty | 1 | 0.0803±0.0000 | 0.0323±0.0000 |
| BPR | Gowalla | 1 | 0.1341±0.0000 | 0.0845±0.0000 |
| BPR | ML-100K | 3 | 0.0815±0.0070 | 0.0506±0.0015 |
| BPR | ML-1M | 3 | 0.1232±0.0004 | 0.0778±0.0002 |
| ItemKNN | Amazon Beauty | 1 | 0.0767±0.0000 | 0.0352±0.0000 |
| ItemKNN | Gowalla | 1 | 0.1292±0.0000 | 0.0692±0.0000 |
| ItemKNN | ML-100K | 3 | 0.2104±0.0000 | 0.1232±0.0000 |
| ItemKNN | ML-1M | 3 | 0.1221±0.0000 | 0.0768±0.0000 |
| LightGCN | Amazon Beauty | 1 | 0.0939±0.0000 | 0.0385±0.0000 |
| LightGCN | Gowalla | 1 | 0.1370±0.0000 | 0.0874±0.0000 |
| LightGCN | ML-100K | 3 | 0.1254±0.0056 | 0.0720±0.0019 |
| LightGCN | ML-1M | 1 | 0.1244±0.0000 | 0.0778±0.0000 |
| NCL | Amazon Beauty | 1 | 0.0050±0.0000 | 0.0022±0.0000 |
| NCL | Gowalla | 1 | 0.0018±0.0000 | 0.0009±0.0000 |
| NCL | ML-100K | 3 | 0.0153±0.0003 | 0.0086±0.0003 |
| NCL | ML-1M | 1 | 0.0075±0.0000 | 0.0058±0.0000 |
| NGCF | Amazon Beauty | 1 | 0.0491±0.0000 | 0.0189±0.0000 |
| NGCF | Gowalla | 1 | 0.0299±0.0000 | 0.0141±0.0000 |
| NGCF | ML-100K | 3 | 0.1096±0.0083 | 0.0588±0.0029 |
| NGCF | ML-1M | 1 | 0.0371±0.0000 | 0.0263±0.0000 |
| Pop | Amazon Beauty | 1 | 0.0201±0.0000 | 0.0082±0.0000 |
| Pop | Gowalla | 1 | 0.0425±0.0000 | 0.0234±0.0000 |
| Pop | ML-100K | 3 | 0.0971±0.0027 | 0.0514±0.0012 |
| Pop | ML-1M | 3 | 0.0793±0.0008 | 0.0535±0.0004 |
| SGL | Amazon Beauty | 1 | 0.0229±0.0000 | 0.0098±0.0000 |
| SGL | Gowalla | 1 | 0.1841±0.0000 | 0.1146±0.0000 |
| SGL | ML-100K | 3 | 0.0464±0.0045 | 0.0264±0.0020 |
| SGL | ML-1M | 1 | 0.0220±0.0000 | 0.0133±0.0000 |

## Relative improvement vs LightGCN (NDCG@20)

| Model | Dataset | LightGCN | Model | Δ% |
| --- | --- | ---: | ---: | ---: |
| Pop | Amazon Beauty | 0.0385 | 0.0082 | -78.7% |
| BPR | Amazon Beauty | 0.0385 | 0.0323 | -16.0% |
| ItemKNN | Amazon Beauty | 0.0385 | 0.0352 | -8.4% |
| NGCF | Amazon Beauty | 0.0385 | 0.0189 | -50.8% |
| SGL | Amazon Beauty | 0.0385 | 0.0098 | -74.4% |
| NCL | Amazon Beauty | 0.0385 | 0.0022 | -94.3% |
| Pop | Gowalla | 0.0874 | 0.0234 | -73.2% |
| BPR | Gowalla | 0.0874 | 0.0845 | -3.3% |
| ItemKNN | Gowalla | 0.0874 | 0.0692 | -20.8% |
| NGCF | Gowalla | 0.0874 | 0.0141 | -83.9% |
| SGL | Gowalla | 0.0874 | 0.1146 | +31.1% |
| NCL | Gowalla | 0.0874 | 0.0009 | -98.9% |
| Pop | ML-100K | 0.0720 | 0.0514 | -28.6% |
| BPR | ML-100K | 0.0720 | 0.0506 | -29.7% |
| ItemKNN | ML-100K | 0.0720 | 0.1232 | +71.3% |
| NGCF | ML-100K | 0.0720 | 0.0588 | -18.3% |
| SGL | ML-100K | 0.0720 | 0.0264 | -63.3% |
| NCL | ML-100K | 0.0720 | 0.0086 | -88.1% |
| Pop | ML-1M | 0.0778 | 0.0535 | -31.3% |
| BPR | ML-1M | 0.0778 | 0.0778 | -0.1% |
| ItemKNN | ML-1M | 0.0778 | 0.0768 | -1.4% |
| NGCF | ML-1M | 0.0778 | 0.0263 | -66.2% |
| SGL | ML-1M | 0.0778 | 0.0133 | -82.9% |
| NCL | ML-1M | 0.0778 | 0.0058 | -92.5% |

## Hybrid LightGCN + metadata-graph rerank

| Dataset | Seed | LightGCN NDCG@20 | Hybrid NDCG@20 | Δ% |
| --- | ---: | ---: | ---: | ---: |
| ML-100K | 42 | 0.0711 | 0.0722 | +1.5% |
| ML-100K | 42 | 0.0694 | 0.0699 | +0.6% |
| ML-1M | 42 | 0.0702 | 0.0700 | -0.3% |

## Dataset statistics

| Dataset | Users | Items | Interactions | Sparsity |
| --- | ---: | ---: | ---: | ---: |
| ML-100K | 943 | 1448 | 55375 | 0.959446 |
| ML-1M | 6039 | 3534 | 575281 | 0.973044 |
| Amazon Beauty | 10554 | 6087 | 94148 | 0.998534 |
| Gowalla | 29858 | 40981 | 1027370 | 0.999160 |

