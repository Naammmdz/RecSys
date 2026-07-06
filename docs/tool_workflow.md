# Tool Workflow

This repository is prepared for a combined Agent Laboratory, LitLLM, and
PaperOrchestra workflow.

## 1. Agent Laboratory

Use Agent Laboratory for the full research loop:

```text
literature review -> experimentation -> report writing
```

Suggested input:

```text
Research topic: A Hybrid Personalized Movie Recommendation System Using
LightGCN and Metadata Graph Reranking.

Goal: Produce a scientific research project with code, experiments, metrics, and
a report. Compare popularity, content-based filtering, ItemKNN, LightGCN, and
LightGCN plus metadata graph reranking on MovieLens 32M using HR@10, NDCG@10,
Precision@10, Recall@10, MAP@10, coverage, diversity, and novelty.
```

Use this repo as the code workspace. Agent Laboratory can refine the experiment
script, run additional ablations, and help generate the report material.

Reference: https://github.com/SamuelSchmidgall/AgentLaboratory

## 2. LitLLM

Use LitLLM for the related work section. The query should emphasize:

```text
collaborative filtering, matrix factorization, neural collaborative filtering,
graph convolutional recommendation, LightGCN, knowledge graph enhanced
recommendation, movie recommendation, reranking, explainable recommendation
```

Expected LitLLM output:

- A reranked list of papers with abstracts and URLs.
- A related work draft grouped by topic.
- BibTeX entries for the selected sources.

Seed papers are listed in `docs/seed_papers.md`.

Reference: https://github.com/LitLLM/LitLLM

## 3. PaperOrchestra

Use PaperOrchestra after the first experiment run has produced:

```text
experiments/latest_ml32m/metrics.json
experiments/latest_ml32m/metrics_table.md
experiments/latest_ml32m/experimental_log.md
docs/research_plan.md
docs/seed_papers.md
reports/paper/main.tex
reports/paper/references.bib
```

Suggested PaperOrchestra task:

```text
Transform the research plan, related work notes, experiment metrics, and LaTeX
draft into a complete scientific paper. Preserve the title, method, metric table,
citations, and experiment description. Strengthen the abstract, introduction,
related work, methodology, results, limitations, and conclusion.
```

Reference: https://github.com/Ar9av/PaperOrchestra

## Practical Note

The three tools are external GitHub projects, not installed as callable tools in
this Codex thread. This repo therefore stores the exact input files and workflow
boundaries needed to run them locally or in a separate environment.
