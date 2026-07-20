"""Refresh paper_orchestra_workspace_v2/inputs/experimental_log.md from zoo results."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ZOO = ROOT / "results" / "model_zoo_benchmark_results.json"
HYBRID = ROOT / "results" / "hybrid_rerank_results.json"
SUMMARY = ROOT / "results" / "model_zoo_summary.md"
LOG = ROOT.parents[1] / "paper_orchestra_workspace_v2" / "inputs" / "experimental_log.md"


def aggregate(runs: dict, model: str, dataset: str) -> dict | None:
    matching = [
        e
        for e in runs.values()
        if e.get("model") == model and e.get("dataset") == dataset and "result" in e
    ]
    if not matching:
        return None
    out = {"n": len(matching)}
    for metric in ("recall@20", "ndcg@20"):
        values = [float(e["result"]["test_result"][metric]) for e in matching]
        mean = sum(values) / len(values)
        std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
        out[metric] = (mean, std)
    return out


def main() -> None:
    if not ZOO.exists():
        raise SystemExit(f"missing {ZOO}")
    summary = json.loads(ZOO.read_text(encoding="utf-8"))
    runs = summary.get("runs", {})
    lines = [
        "# Experimental Log",
        "",
        "_Auto-refreshed by `fill_experimental_log.py`._",
        "",
        "## 1. Experimental Setup",
        "",
        "### Protocol",
        "",
        "- Framework: RecBole 1.2.0, full ranking, RS 80/10/10, group_by=user, order=TO",
        "- Primary metrics: Recall@20, NDCG@20",
        "- Seeds: ML-100K uses {42,43,44}; larger datasets use seed 42",
        "- Entrypoints: `run_model_zoo_benchmark.py`, `run_hybrid_rerank.py`",
        "",
        "### Dataset statistics",
        "",
        "| Dataset | Domain | Users | Items | Interactions | Sparsity |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in summary.get("dataset_stats", {}).items():
        lines.append(
            f"| {name} | {stats.get('domain','')} | {stats.get('users','')} | "
            f"{stats.get('items','')} | {stats.get('interactions','')} | "
            f"{stats.get('sparsity',0):.6f} |"
        )

    lines.extend(
        [
            "",
            "## Model zoo (mean ± std)",
            "",
            "| Model | Dataset | n | Recall@20 | NDCG@20 |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    models = sorted({e["model"] for e in runs.values()})
    datasets = sorted({e["dataset"] for e in runs.values()})
    for model in models:
        for dataset in datasets:
            agg = aggregate(runs, model, dataset)
            if not agg:
                continue
            r_mean, r_std = agg["recall@20"]
            n_mean, n_std = agg["ndcg@20"]
            lines.append(
                f"| {model} | {dataset} | {agg['n']} | "
                f"{r_mean:.6f}±{r_std:.6f} | {n_mean:.6f}±{n_std:.6f} |"
            )

    lines.extend(["", "## Hybrid rerank", ""])
    if HYBRID.exists():
        hybrid = json.loads(HYBRID.read_text(encoding="utf-8"))
        lines.extend(
            [
                "| Dataset | Seed | LightGCN NDCG@20 | Hybrid NDCG@20 | Δ% | alpha | beta | div |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for run in hybrid.get("runs", []):
            base = run["lightgcn_test"]["ndcg@20"]
            hyb = run["hybrid_test"]["ndcg@20"]
            delta = 100.0 * (hyb - base) / base if base else 0.0
            lines.append(
                f"| {run['dataset']} | {run['seed']} | {base:.6f} | {hyb:.6f} | "
                f"{delta:+.2f}% | {run['alpha']} | {run['beta']} | {run['diversity']} |"
            )
    else:
        lines.append("_No hybrid results yet._")

    if SUMMARY.exists():
        lines.extend(["", "## Attached summary", "", SUMMARY.read_text(encoding="utf-8")])

    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {LOG}")


if __name__ == "__main__":
    main()
