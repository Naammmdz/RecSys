from __future__ import annotations

import argparse
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from recbole.quick_start import run_recbole

from run_lightgcn_benchmark import (
    COMMON_CONFIG,
    DATASETS,
    OUTPUT_DIR,
    build_config_dict,
    dataset_stats,
    ensure_dataset,
    normalize_result,
)


BASELINE_RESULTS = OUTPUT_DIR / "lightgcn_applied_benchmark_results.json"


VARIANTS: dict[str, dict[str, Any]] = {
    "LightGCN-base": {},
    "LightGCN-tuned-l3": {
        "n_layers": 3,
        "reg_weight": 0.0001,
    },
    "LightGCN-tuned-lowreg": {
        "n_layers": 2,
        "reg_weight": 0.00001,
    },
    "LightGCN-tuned-l3-lowreg": {
        "n_layers": 3,
        "reg_weight": 0.00001,
    },
    "LightGCN-tuned-l1": {
        "n_layers": 1,
        "reg_weight": 0.0001,
    },
    "LightGCN-tuned-lr0005": {
        "learning_rate": 0.0005,
        "n_layers": 2,
        "reg_weight": 0.0001,
    },
    "LightGCN-tuned-lr002": {
        "learning_rate": 0.002,
        "n_layers": 2,
        "reg_weight": 0.0001,
    },
    "LightGCN-tuned-emb128": {
        "embedding_size": 128,
        "n_layers": 2,
        "reg_weight": 0.0001,
    },
    "LightGCN-tuned-emb128-lowreg": {
        "embedding_size": 128,
        "n_layers": 2,
        "reg_weight": 0.00001,
    },
}


METRIC_KEYS = [
    "recall@20",
    "ndcg@20",
    "recall@10",
    "ndcg@10",
    "hit@10",
    "hit@20",
    "precision@10",
    "precision@20",
    "mrr@10",
    "mrr@20",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline LightGCN with validation-tuned LightGCN variants "
            "under the same RecBole protocol."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS),
        choices=sorted(DATASETS),
        help="Datasets to benchmark.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[name for name in VARIANTS if name != "LightGCN-base"],
        choices=sorted(VARIANTS),
        help="Variant names to run. Baseline is loaded from existing results.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument(
        "--stopping-step",
        type=int,
        default=None,
        help="Override validation early-stopping patience.",
    )
    parser.add_argument(
        "--rerun-base",
        action="store_true",
        help="Train the base LightGCN configuration in this run instead of loading previous baseline results.",
    )
    return parser.parse_args()


def load_baseline() -> dict[str, Any]:
    if not BASELINE_RESULTS.exists():
        raise FileNotFoundError(
            f"{BASELINE_RESULTS} does not exist. Run run_lightgcn_benchmark.py first."
        )
    return json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))


def run_variant(
    dataset_name: str,
    variant_name: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    ensure_dataset(dataset_name)
    config_dict = build_config_dict(dataset_name, args)
    config_dict.update(VARIANTS[variant_name])
    result = run_recbole(
        model="LightGCN",
        dataset=dataset_name,
        config_file_list=[str(COMMON_CONFIG)],
        config_dict=config_dict,
    )
    normalized = normalize_result(result)
    normalized["config_overrides"] = deepcopy(VARIANTS[variant_name])
    return normalized


def select_promoted_variant(entry: dict[str, Any]) -> dict[str, Any]:
    variants = entry["variants"]
    candidates = [
        (name, data)
        for name, data in variants.items()
        if data.get("result", {}).get("best_valid_score") is not None
    ]
    if not candidates:
        return {"name": None, "reason": "no validation result"}
    name, data = max(candidates, key=lambda item: item[1]["result"]["best_valid_score"])
    return {
        "name": name,
        "validation_metric": "NDCG@20",
        "best_valid_score": data["result"]["best_valid_score"],
        "test_result": data["result"].get("test_result", {}),
        "config_overrides": data["result"].get("config_overrides", {}),
    }


def metric_delta(
    base: dict[str, float],
    improved: dict[str, float],
    key: str,
) -> dict[str, float | None]:
    b = base.get(key)
    t = improved.get(key)
    if b is None or t is None:
        return {"absolute": None, "relative_percent": None}
    absolute = t - b
    relative_percent = (absolute / b * 100.0) if b else None
    return {
        "absolute": round(absolute, 6),
        "relative_percent": round(relative_percent, 3)
        if relative_percent is not None
        else None,
    }


def build_comparison(summary: dict[str, Any]) -> None:
    for dataset_name, entry in summary["datasets"].items():
        promoted = select_promoted_variant(entry)
        entry["promoted"] = promoted
        base_test = entry["variants"]["LightGCN-base"]["result"]["test_result"]
        tuned_test = promoted.get("test_result", {})
        entry["delta_vs_base"] = {
            key: metric_delta(base_test, tuned_test, key) for key in METRIC_KEYS
        }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# LightGCN Baseline vs Validation-Tuned LightGCN",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "Selection rule: choose the LightGCN-family variant with the best validation NDCG@20 per dataset, then report its test metrics.",
        "",
        "| Dataset | Baseline Recall@20 | Tuned Recall@20 | Δ Recall@20 | Baseline NDCG@20 | Tuned NDCG@20 | Δ NDCG@20 | Promoted variant |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for dataset_name, entry in summary["datasets"].items():
        base = entry["variants"]["LightGCN-base"]["result"]["test_result"]
        promoted = entry["promoted"]
        tuned = promoted.get("test_result", {})
        delta = entry["delta_vs_base"]
        lines.append(
            "| {dataset} | {br:.6f} | {tr:.6f} | {dr:+.6f} | {bn:.6f} | {tn:.6f} | {dn:+.6f} | {variant} |".format(
                dataset=dataset_name,
                br=base["recall@20"],
                tr=tuned.get("recall@20", float("nan")),
                dr=delta["recall@20"]["absolute"],
                bn=base["ndcg@20"],
                tn=tuned.get("ndcg@20", float("nan")),
                dn=delta["ndcg@20"]["absolute"],
                variant=promoted.get("name"),
            )
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- The model architecture remains LightGCN; the improvement is validation-guided configuration tuning.",
            "- The baseline row is loaded from lightgcn_applied_benchmark_results.json.",
            "- No test metric is used for model selection.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args = parse_args()
    baseline = None if args.rerun_base else load_baseline()

    summary: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_family": "LightGCN",
        "selection_rule": "best validation NDCG@20 per dataset",
        "base_results_file": str(BASELINE_RESULTS),
        "config_file": str(COMMON_CONFIG),
        "variants": VARIANTS,
        "datasets": {},
    }

    for dataset_name in args.datasets:
        print(f"=== {dataset_name}: setup ===")
        ensure_dataset(dataset_name)
        config_dict = build_config_dict(dataset_name, args)
        stats = dataset_stats(dataset_name, config_dict)
        if args.rerun_base:
            print(f"=== {dataset_name}: training LightGCN-base ===")
            base_result = run_variant(dataset_name, "LightGCN-base", args)
            base_source = "run_recbole"
        else:
            base_result = baseline["datasets"][dataset_name]["result"]
            base_source = str(BASELINE_RESULTS)
        entry: dict[str, Any] = {
            "stats": stats,
            "variants": {
                "LightGCN-base": {
                    "source": base_source,
                    "result": base_result,
                }
            },
        }
        for variant_name in args.variants:
            if variant_name == "LightGCN-base":
                continue
            print(f"=== {dataset_name}: training {variant_name} ===")
            entry["variants"][variant_name] = {
                "source": "run_recbole",
                "result": run_variant(dataset_name, variant_name, args),
            }
        summary["datasets"][dataset_name] = entry

    build_comparison(summary)
    json_path = OUTPUT_DIR / "lightgcn_tuned_comparison_results.json"
    md_path = OUTPUT_DIR / "lightgcn_tuned_comparison_results.md"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_markdown(summary, md_path)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
