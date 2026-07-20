"""Plot comparative figures from model_zoo_benchmark_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results" / "model_zoo_benchmark_results.json"
HYBRID_PATH = ROOT / "results" / "hybrid_rerank_results.json"
FIGURE_DIR = ROOT.parents[1] / "reports" / "paper" / "figures"
SUMMARY_MD = ROOT / "results" / "model_zoo_summary.md"


def load_zoo() -> dict:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(RESULTS_PATH)
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def aggregate(runs: dict, model: str, dataset: str) -> dict | None:
    matching = [
        entry
        for entry in runs.values()
        if entry.get("model") == model
        and entry.get("dataset") == dataset
        and "result" in entry
    ]
    if not matching:
        return None
    metrics = {}
    for metric in ("recall@20", "ndcg@20", "recall@10", "ndcg@10"):
        values = [
            float(entry["result"]["test_result"][metric])
            for entry in matching
            if entry["result"]["test_result"].get(metric) is not None
        ]
        if not values:
            continue
        mean = sum(values) / len(values)
        std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
        metrics[metric] = {"mean": mean, "std": std, "n": len(values)}
    return metrics


def dataset_label(name: str) -> str:
    return {
        "ml-100k-positive": "ML-100K",
        "ml-1m": "ML-1M",
        "amazon-beauty": "Amazon Beauty",
        "gowalla": "Gowalla",
    }.get(name, name)


def plot_grouped_bars(summary: dict) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    runs = summary.get("runs", {})
    datasets = sorted({e["dataset"] for e in runs.values() if "result" in e})
    models = ["Pop", "BPR", "ItemKNN", "LightGCN", "NGCF", "SGL", "NCL"]
    models = [m for m in models if any(aggregate(runs, m, d) for d in datasets)]

    for metric, filename in [("recall@20", "model_zoo_recall20"), ("ndcg@20", "model_zoo_ndcg20")]:
        fig, axes = plt.subplots(1, len(datasets), figsize=(3.2 * max(len(datasets), 1), 3.4), sharey=True)
        if len(datasets) == 1:
            axes = [axes]
        colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
        for ax, dataset in zip(axes, datasets, strict=False):
            means = []
            stds = []
            labels = []
            for model in models:
                agg = aggregate(runs, model, dataset)
                if not agg or metric not in agg:
                    continue
                means.append(agg[metric]["mean"])
                stds.append(agg[metric]["std"])
                labels.append(model)
            x = np.arange(len(labels))
            ax.bar(x, means, yerr=stds, color=colors[: len(labels)], capsize=3)
            ax.set_xticks(x, labels, rotation=35, ha="right")
            ax.set_title(dataset_label(dataset))
            ax.grid(axis="y", alpha=0.3)
            ax.set_axisbelow(True)
        axes[0].set_ylabel(metric)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"{filename}.pdf")
        fig.savefig(FIGURE_DIR / f"{filename}.png", dpi=220)
        if metric == "ndcg@20":
            for src, dst in [
                (f"{filename}.png", "fig_model_zoo_ranking.png"),
                (f"{filename}.pdf", "fig_model_zoo_ranking.pdf"),
            ]:
                data = (FIGURE_DIR / src).read_bytes()
                (FIGURE_DIR / dst).write_bytes(data)
        plt.close(fig)

    # Relative NDCG@20 gain vs LightGCN
    datasets = [d for d in datasets if aggregate(runs, "LightGCN", d)]
    if datasets:
        fig, axes = plt.subplots(1, len(datasets), figsize=(3.2 * max(len(datasets), 1), 3.4), sharey=True)
        if len(datasets) == 1:
            axes = [axes]
        cmp_models = [m for m in models if m != "LightGCN"]
        for ax, dataset in zip(axes, datasets, strict=False):
            base = aggregate(runs, "LightGCN", dataset)
            if not base or "ndcg@20" not in base or base["ndcg@20"]["mean"] == 0:
                continue
            base_v = base["ndcg@20"]["mean"]
            deltas, labels = [], []
            for model in cmp_models:
                agg = aggregate(runs, model, dataset)
                if not agg or "ndcg@20" not in agg:
                    continue
                deltas.append(100.0 * (agg["ndcg@20"]["mean"] - base_v) / base_v)
                labels.append(model)
            colors = ["#2ca02c" if v >= 0 else "#d62728" for v in deltas]
            ax.bar(np.arange(len(labels)), deltas, color=colors)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
            ax.set_title(dataset_label(dataset))
            ax.grid(axis="y", alpha=0.3)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Δ NDCG@20 vs LightGCN (%)")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "fig_gain_vs_lightgcn.pdf")
        fig.savefig(FIGURE_DIR / "fig_gain_vs_lightgcn.png", dpi=220)
        plt.close(fig)

    # Graph statistics
    stats = summary.get("dataset_stats", {})
    if stats:
        names = list(stats.keys())
        interactions = [stats[n]["interactions"] for n in names]
        sparsity = [100.0 * float(stats[n]["sparsity"]) for n in names]
        labels = [dataset_label(n) for n in names]
        x = np.arange(len(names))
        fig, ax1 = plt.subplots(figsize=(7.2, 3.6))
        ax1.bar(x - 0.2, interactions, width=0.4, color="#4C78A8", label="Interactions")
        ax1.set_yscale("log")
        ax1.set_ylabel("Interactions (log)")
        ax2 = ax1.twinx()
        ax2.plot(x + 0.2, sparsity, color="#F58518", marker="o", label="Sparsity %")
        ax2.set_ylabel("Sparsity (%)")
        ax1.set_xticks(x, labels, rotation=20, ha="right")
        ax1.set_title("Processed graph size and sparsity")
        ax1.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "fig_graph_statistics.pdf")
        fig.savefig(FIGURE_DIR / "fig_graph_statistics.png", dpi=220)
        plt.close(fig)


def improvement_vs_lightgcn(summary: dict) -> list[str]:
    runs = summary.get("runs", {})
    datasets = sorted({e["dataset"] for e in runs.values() if "result" in e})
    models = ["Pop", "BPR", "ItemKNN", "NGCF", "SGL", "NCL"]
    lines = [
        "## Relative improvement vs LightGCN (NDCG@20)",
        "",
        "| Model | Dataset | LightGCN | Model | Δ% |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for dataset in datasets:
        base = aggregate(runs, "LightGCN", dataset)
        if not base or "ndcg@20" not in base:
            continue
        base_v = base["ndcg@20"]["mean"]
        for model in models:
            agg = aggregate(runs, model, dataset)
            if not agg or "ndcg@20" not in agg or base_v == 0:
                continue
            value = agg["ndcg@20"]["mean"]
            delta = 100.0 * (value - base_v) / base_v
            lines.append(
                f"| {model} | {dataset_label(dataset)} | {base_v:.4f} | {value:.4f} | {delta:+.1f}% |"
            )
    return lines


def hybrid_section() -> list[str]:
    if not HYBRID_PATH.exists():
        return ["## Hybrid LightGCN + metadata-graph rerank", "", "_No hybrid results yet._", ""]
    data = json.loads(HYBRID_PATH.read_text(encoding="utf-8"))
    lines = [
        "## Hybrid LightGCN + metadata-graph rerank",
        "",
        "| Dataset | Seed | LightGCN NDCG@20 | Hybrid NDCG@20 | Δ% |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for run in data.get("runs", []):
        base = run["lightgcn_test"]["ndcg@20"]
        hybrid = run["hybrid_test"]["ndcg@20"]
        delta = 100.0 * (hybrid - base) / base if base else 0.0
        lines.append(
            f"| {dataset_label(run['dataset'])} | {run['seed']} | {base:.4f} | {hybrid:.4f} | {delta:+.1f}% |"
        )
    lines.append("")
    return lines


def write_summary_md(summary: dict) -> None:
    runs = summary.get("runs", {})
    lines = [
        "# Model zoo summary",
        "",
        f"Generated from `{RESULTS_PATH.name}`.",
        "",
        "## Mean ± std primary metrics",
        "",
        "| Model | Dataset | n | Recall@20 | NDCG@20 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    models = sorted({e["model"] for e in runs.values()})
    datasets = sorted({e["dataset"] for e in runs.values()})
    for model in models:
        for dataset in datasets:
            agg = aggregate(runs, model, dataset)
            if not agg or "recall@20" not in agg:
                continue
            r = agg["recall@20"]
            n = agg["ndcg@20"]
            lines.append(
                f"| {model} | {dataset_label(dataset)} | {r['n']} | "
                f"{r['mean']:.4f}±{r['std']:.4f} | {n['mean']:.4f}±{n['std']:.4f} |"
            )
    lines.append("")
    lines.extend(improvement_vs_lightgcn(summary))
    lines.append("")
    lines.extend(hybrid_section())

    stats = summary.get("dataset_stats", {})
    if stats:
        lines.extend(
            [
                "## Dataset statistics",
                "",
                "| Dataset | Users | Items | Interactions | Sparsity |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, row in stats.items():
            lines.append(
                f"| {dataset_label(name)} | {row['users']} | {row['items']} | "
                f"{row['interactions']} | {row['sparsity']:.6f} |"
            )
        lines.append("")

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SUMMARY_MD}")


def main() -> None:
    summary = load_zoo()
    plot_grouped_bars(summary)
    write_summary_md(summary)
    print(f"figures written under {FIGURE_DIR}")


if __name__ == "__main__":
    main()
