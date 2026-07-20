# RecSys Research Workspace

This repository contains the recommendation-system research workspace for the
MSS project.

## Current research direction

**Focused LightGCN extension**: keep original LightGCN training and top-500
retrieval unchanged, then compare genre evidence, genre diversity, and their
combination as metadata-graph reranking signals on MovieLens 100K and 1M.

The previous single-model paper remains in `paper_orchestra_workspace/`.
The focused ablation paper uses `paper_orchestra_workspace_v2/` and is
promoted to `reports/paper/`.

## Reproduce the focused ablation

```bash
cd benchmarks/recbole_lightgcn
source .venv/bin/activate   # or: python3.12 -m venv .venv && pip install recbole torch pandas numpy matplotlib

# Prepare MovieLens data
python prepare_datasets.py
python convert_ml100k_to_recbole.py

# Train or load LightGCN, then tune/evaluate all derived variants
python run_hybrid_rerank.py --dataset ml-100k-positive --seed 42 --ablation \
  --checkpoint saved/LightGCN_ml-100k-positive_seed42/<checkpoint>.pth
python run_hybrid_rerank.py --dataset ml-1m --seed 42 --ablation \
  --checkpoint saved/LightGCN_ml-1m_seed42/<checkpoint>.pth
python plot_lightgcn_hybrid_ablation.py
```

Results:

```text
benchmarks/recbole_lightgcn/results/lightgcn_hybrid_ablation.json
benchmarks/recbole_lightgcn/results/lightgcn_hybrid_ablation.md
reports/paper/figures/fig_lightgcn_hybrid_ablation.png
```

## PaperOrchestra (v2)

```text
paper_orchestra_workspace_v2/inputs/idea.md
paper_orchestra_workspace_v2/inputs/experimental_log.md
paper_orchestra_workspace_v2/inputs/template.tex
paper_orchestra_workspace_v2/inputs/conference_guidelines.md
```

Build and promote the current paper with:

```bash
bash paper_orchestra_workspace_v2/build_and_promote.sh
```

## Repository layout

```text
benchmarks/recbole_lightgcn/   RecBole LightGCN + focused hybrid ablation
configs/                       Historical hybrid ML-32M config
data/                          Local raw/processed datasets (gitignored bulk)
docs/                          Research notes and workflow
paper_orchestra_workspace/     v1 LightGCN-only paper trail
paper_orchestra_workspace_v2/  focused LightGCN hybrid paper inputs
report/                        Historical ML-32M hybrid reports
reports/paper/                 Promoted manuscript mirror
scripts/                       Dataset download / experiment helpers
src/hybrid_movie_rec/          In-repo LightGCN + MetadataGraphReranker
tests/                         Lightweight correctness tests
```

## Setup

Use Python 3.10–3.12 (3.12 used for RecBole).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

RecBole benchmark venv:

```bash
cd benchmarks/recbole_lightgcn
python3.12 -m venv .venv
source .venv/bin/activate
pip install recbole torch pandas numpy matplotlib pytest
```

## Legacy single-model LightGCN benchmark

```bash
python benchmarks/recbole_lightgcn/run_lightgcn_benchmark.py
python benchmarks/recbole_lightgcn/plot_benchmark_figures.py
```
