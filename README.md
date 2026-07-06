# RecSys Research Workspace

This repository contains the recommendation-system research workspace for the
MSS project. The current main research artifact is an applied benchmark paper
for LightGCN using RecBole across MovieLens 100K, MovieLens 1M, and Amazon
Beauty.

The older hybrid movie recommendation code and reports are kept as supporting
project history, but generated datasets, checkpoints, embeddings, local virtual
environments, and runtime logs are intentionally ignored by Git.

## Current Paper

Main manuscript:

```text
reports/paper/main.tex
reports/paper/main.pdf
reports/paper/refs.bib
```

PaperOrchestra workspace and audit trail:

```text
paper_orchestra_workspace/
paper_orchestra_workspace/final/paper.tex
paper_orchestra_workspace/final/paper.pdf
paper_orchestra_workspace/provenance.json
paper_orchestra_workspace/refinement/worklog.json
```

Final promoted benchmark metrics:

```text
benchmarks/recbole_lightgcn/results/lightgcn_applied_benchmark_results.json
benchmarks/recbole_lightgcn/results/lightgcn_applied_benchmark_results.md
```

## Repository Layout

```text
benchmarks/recbole_lightgcn/   RecBole LightGCN benchmark scripts, config, and result summaries.
configs/                      General experiment configuration.
data/                         Local raw/processed datasets. Ignored except .gitkeep files.
docs/                         Research notes, audit docs, and workflow notes.
paper_orchestra_workspace/    Clean PaperOrchestra run used to generate the final paper.
report/                       Historical experiment summaries and reproducibility notes.
reports/                      Final report assets and paper mirror.
scripts/                      Dataset download and experiment entrypoints.
src/                          Recommendation system source code.
tests/                        Lightweight correctness tests.
```

## Git Hygiene

The repository is configured to keep source, configs, small JSON/Markdown
results, paper sources, and final PDFs under version control.

Ignored local artifacts include:

- raw and processed datasets;
- benchmark converted data;
- model checkpoints and embedding arrays;
- virtual environments and external cloned tools;
- experiment output folders, logs, TensorBoard logs, and caches;
- LaTeX intermediate build files.

## Setup

Use Python 3.10-3.12. Python 3.12 was used for the RecBole benchmark workspace.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For the RecBole benchmark, use the local benchmark environment or create a fresh
one from the benchmark dependencies:

```bash
cd benchmarks/recbole_lightgcn
python3.12 -m venv .venv
source .venv/bin/activate
pip install recbole torch pandas numpy matplotlib
```

## Reproduce Benchmark Summary

```bash
python benchmarks/recbole_lightgcn/prepare_datasets.py
python benchmarks/recbole_lightgcn/run_lightgcn_benchmark.py
python benchmarks/recbole_lightgcn/plot_benchmark_figures.py
```

The benchmark intentionally does not commit raw datasets or generated
checkpoints. Regenerate them locally when needed.

## Push To GitHub

After reviewing `git status`, initialize the remote and push:

```bash
git remote add origin https://github.com/Naammmdz/RecSys.git
git branch -M main
git push -u origin main
```
