# RecBole LightGCN Applied Benchmark

This benchmark evaluates RecBole's LightGCN implementation under a shared
applied protocol across movie and e-commerce datasets.

The protocol follows the core LightGCN evaluation style: implicit feedback,
user-item graph learning with BPR, full-ranking evaluation, and Recall/NDCG as
the primary ranking metrics. It is not an exact reproduction of the SIGIR 2020
LightGCN benchmark, which used Gowalla, Yelp2018, and Amazon-Book.

## Datasets

- `ml-100k-positive`: local MovieLens 100K conversion, pre-filtered to
  `rating >= 4.0`.
- `ml-1m`: MovieLens 1M from GroupLens, converted to RecBole atomic format and
  pre-filtered to `rating >= 4.0`.
- `amazon-beauty`: Amazon Beauty ratings from SNAP, converted to RecBole atomic
  format, pre-filtered to `rating >= 4.0`, and filtered in RecBole to users and
  items with at least 5 interactions. Category metadata comes from
  `meta_Beauty.json.gz`.
- `amazon-digital-music`: Amazon Digital Music ratings + McAuley categories,
  same positive/5-core protocol as Beauty.

## Commands

```bash
benchmarks/recbole_lightgcn/.venv/bin/python \
  benchmarks/recbole_lightgcn/prepare_datasets.py
```

```bash
benchmarks/recbole_lightgcn/.venv/bin/python \
  benchmarks/recbole_lightgcn/run_lightgcn_benchmark.py --stats-only
```

```bash
benchmarks/recbole_lightgcn/.venv/bin/python \
  benchmarks/recbole_lightgcn/run_lightgcn_benchmark.py
```

Use `--datasets ml-100k-positive ml-1m` to run a subset, or `--epochs N` and
`--stopping-step N` for controlled runtime experiments.

Outputs are written to `benchmarks/recbole_lightgcn/results/`.

## Current Run

The current full benchmark was run with:

- model: `LightGCN`
- framework: RecBole 1.2.0
- max epochs: `100`
- early stopping patience: `10`
- model selection: validation `NDCG@20`
- split: RecBole `RS [0.8, 0.1, 0.1]`, grouped by user, temporal ordering
- evaluation: full ranking
- seed: `42`
- device: CPU

Final test metrics from the best validation checkpoint:

| Dataset | Domain | Users | Items | Interactions | Sparsity | Recall@20 | NDCG@20 | Recall@10 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ml-100k-positive` | movie | 943 | 1,448 | 55,375 | 0.959446 | 0.129726 | 0.073415 | 0.079187 | 0.057662 |
| `ml-1m` | movie | 6,039 | 3,534 | 575,281 | 0.973044 | 0.124425 | 0.077843 | 0.071856 | 0.062221 |
| `amazon-beauty` | e-commerce | 10,554 | 6,087 | 94,148 | 0.998534 | 0.093856 | 0.038475 | 0.061921 | 0.030308 |
| `amazon-digital-music` | music | 3,766 | 2,664 | 43,190 | — | 0.110573 | 0.045862 | 0.069058 | 0.035166 |

Focused LightGCN hybrid ablation (original / evidence / diversity / full) is in
`results/lightgcn_hybrid_ablation.{json,md}` and covers ML-100K, ML-1M, Beauty,
and Digital Music.

Full metric output is in:

- `results/lightgcn_applied_benchmark_results.json`
- `results/lightgcn_applied_benchmark_results.md`
