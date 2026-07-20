# Research plan — focused LightGCN hybrid ablation (2026-07)

## Goal

Produce a focused paper explaining exactly how original LightGCN is extended
with metadata-graph reranking and which added signal improves ranking:

**Original LightGCN vs +genre evidence vs +genre diversity vs full hybrid**
on **ML-100K and ML-1M**, written with PaperOrchestra v2.

## Experiment matrix

| LightGCN-derived condition | ML-100K | ML-1M |
| --- | --- | --- |
| Original LightGCN | yes | yes |
| + Genre evidence | yes | yes |
| + Genre diversity | yes | yes |
| + Evidence + diversity | yes | yes |

## Implementation status (code)

- [x] `prepare_gowalla()` in `benchmarks/recbole_lightgcn/prepare_datasets.py`
- [x] `run_model_zoo_benchmark.py` (multi-model, multi-seed, resume)
- [x] `run_hybrid_rerank.py` + `tests/test_hybrid_rerank.py`
- [x] `plot_model_zoo_figures.py`, `run_all_batches.sh`
- [x] `paper_orchestra_workspace_v2/inputs/*` scaffold
- [x] Historical model-zoo runs retained as supporting artifacts
- [x] Focused LightGCN four-way ablation on ML-100K / ML-1M
- [x] `lightgcn_hybrid_ablation.{json,md}` + focused figure
- [x] PaperOrchestra v2 draft → tectonic PDF → `reports/paper/main.pdf`

## Key headline results

- ML-100K: evidence + diversity is best, +1.49% NDCG@20 and higher Recall@20
  versus original LightGCN.
- ML-1M: diversity-only is best for NDCG@20 (+0.56%); full hybrid is best for
  Recall@20 (+0.61% relative).
- Genre evidence alone is not robust: +0.20% NDCG@20 on ML-100K, -0.33% on
  ML-1M.
- The LightGCN checkpoint, graph propagation, BPR training, and top-500 pool
  are identical across all conditions.

## Refresh artifacts after new runs

```bash
cd benchmarks/recbole_lightgcn
.venv/bin/python run_hybrid_rerank.py --dataset ml-100k-positive --seed 42 \
  --checkpoint saved/LightGCN_ml-100k-positive_seed42/<checkpoint>.pth --ablation
.venv/bin/python run_hybrid_rerank.py --dataset ml-1m --seed 42 \
  --checkpoint saved/LightGCN_ml-1m_seed42/<checkpoint>.pth --ablation
.venv/bin/python plot_lightgcn_hybrid_ablation.py
bash ../../paper_orchestra_workspace_v2/build_and_promote.sh
```

## PaperOrchestra

Workspace: `paper_orchestra_workspace_v2/`
Skill: `external/PaperOrchestra/skills/paper-orchestra/SKILL.md`
