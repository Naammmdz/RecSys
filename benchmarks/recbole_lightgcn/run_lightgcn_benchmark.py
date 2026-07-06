from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from recbole.config import Config
from recbole.data import create_dataset
from recbole.quick_start import run_recbole

from prepare_datasets import prepare_amazon_beauty, prepare_ml1m


ROOT = Path(__file__).resolve().parent
COMMON_CONFIG = ROOT / "lightgcn_common.yaml"
DATA_PATH = ROOT / "data" / "recbole"
OUTPUT_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "saved"


DATASETS: dict[str, dict[str, Any]] = {
    "ml-100k-positive": {
        "domain": "movie",
        "positive_threshold": "rating >= 4.0, pre-filtered by convert_ml100k_to_recbole.py",
        "config": {
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "TIME_FIELD": "timestamp",
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
        },
    },
    "ml-1m": {
        "domain": "movie",
        "positive_threshold": "rating >= 4.0, pre-filtered by prepare_datasets.py",
        "config": {
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "TIME_FIELD": "timestamp",
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
        },
    },
    "amazon-beauty": {
        "domain": "e-commerce",
        "positive_threshold": "rating >= 4.0, pre-filtered by prepare_datasets.py; users/items filtered to >= 5 interactions by RecBole",
        "config": {
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "TIME_FIELD": "timestamp",
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
            "user_inter_num_interval": "[5,inf)",
            "item_inter_num_interval": "[5,inf)",
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a RecBole LightGCN benchmark across applied datasets."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS),
        choices=sorted(DATASETS),
        help="Datasets to benchmark.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument(
        "--stopping-step",
        type=int,
        default=None,
        help="Override validation early-stopping patience.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Load/download datasets and write statistics without training.",
    )
    return parser.parse_args()


def build_config_dict(dataset_name: str, args: argparse.Namespace) -> dict[str, Any]:
    config_dict: dict[str, Any] = {
        "data_path": str(DATA_PATH),
        "checkpoint_dir": str(CHECKPOINT_DIR),
    }
    config_dict.update(DATASETS[dataset_name]["config"])
    if args.epochs is not None:
        config_dict["epochs"] = args.epochs
    if args.stopping_step is not None:
        config_dict["stopping_step"] = args.stopping_step
    return config_dict


def ensure_dataset(dataset_name: str) -> None:
    if dataset_name == "ml-1m":
        prepare_ml1m()
    elif dataset_name == "amazon-beauty":
        prepare_amazon_beauty()


def dataset_stats(dataset_name: str, config_dict: dict[str, Any]) -> dict[str, Any]:
    config = Config(
        model="LightGCN",
        dataset=dataset_name,
        config_file_list=[str(COMMON_CONFIG)],
        config_dict=config_dict,
    )
    dataset = create_dataset(config)
    user_num = int(dataset.user_num)
    item_num = int(dataset.item_num)
    interactions = int(len(dataset.inter_feat))
    sparsity = 1.0 - interactions / (user_num * item_num)
    return {
        "dataset": dataset_name,
        "domain": DATASETS[dataset_name]["domain"],
        "users": user_num,
        "items": item_num,
        "interactions": interactions,
        "sparsity": round(sparsity, 8),
        "sparsity_percent": round(sparsity * 100.0, 6),
        "positive_threshold": DATASETS[dataset_name]["positive_threshold"],
    }


def normalize_result(result: dict[str, Any]) -> dict[str, Any]:
    test_result = result.get("test_result", {})
    return {
        "best_valid_score": result.get("best_valid_score"),
        "best_valid_result": result.get("best_valid_result"),
        "test_result": test_result,
        "primary": {
            "recall@20": test_result.get("recall@20"),
            "ndcg@20": test_result.get("ndcg@20"),
        },
        "secondary": {
            "recall@10": test_result.get("recall@10"),
            "ndcg@10": test_result.get("ndcg@10"),
            "hit@10": test_result.get("hit@10"),
            "hit@20": test_result.get("hit@20"),
            "precision@10": test_result.get("precision@10"),
            "precision@20": test_result.get("precision@20"),
            "mrr@10": test_result.get("mrr@10"),
            "mrr@20": test_result.get("mrr@20"),
        },
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    rows = []
    for dataset_name, entry in summary["datasets"].items():
        stats = entry["stats"]
        result = entry.get("result", {})
        test = result.get("test_result", {})
        rows.append(
            "| {dataset} | {domain} | {users} | {items} | {interactions} | "
            "{sparsity:.6f} | {recall20} | {ndcg20} | {recall10} | {ndcg10} |".format(
                dataset=dataset_name,
                domain=stats["domain"],
                users=stats["users"],
                items=stats["items"],
                interactions=stats["interactions"],
                sparsity=stats["sparsity"],
                recall20=test.get("recall@20", ""),
                ndcg20=test.get("ndcg@20", ""),
                recall10=test.get("recall@10", ""),
                ndcg10=test.get("ndcg@10", ""),
            )
        )

    content = [
        "# RecBole LightGCN Applied Benchmark",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "Protocol: LightGCN, implicit positive interactions, full-ranking evaluation, "
        "RS 80/10/10 split grouped by user, temporal ordering when timestamps are available, seed 42.",
        "",
        "Primary metrics: Recall@20 and NDCG@20.",
        "",
        "| Dataset | Domain | Users | Items | Interactions | Sparsity | Recall@20 | NDCG@20 | Recall@10 | NDCG@10 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *rows,
        "",
        "Notes:",
        "- This is an applied benchmark protocol aligned with the LightGCN evaluation style; it is not an exact reproduction of the original SIGIR 2020 benchmark.",
        "- Explicit-rating datasets are converted to implicit feedback with rating >= 4.0.",
    ]
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    args = parse_args()
    summary: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "LightGCN",
        "reference": "He et al., LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation, SIGIR 2020, arXiv:2002.02126",
        "config_file": str(COMMON_CONFIG),
        "datasets": {},
    }

    for dataset_name in args.datasets:
        print(f"=== {dataset_name}: loading dataset stats ===")
        ensure_dataset(dataset_name)
        config_dict = build_config_dict(dataset_name, args)
        stats = dataset_stats(dataset_name, config_dict)
        entry: dict[str, Any] = {"stats": stats}

        if not args.stats_only:
            print(f"=== {dataset_name}: training LightGCN ===")
            result = run_recbole(
                model="LightGCN",
                dataset=dataset_name,
                config_file_list=[str(COMMON_CONFIG)],
                config_dict=config_dict,
            )
            entry["result"] = normalize_result(result)

        summary["datasets"][dataset_name] = entry

    suffix = "stats" if args.stats_only else "results"
    json_path = OUTPUT_DIR / f"lightgcn_applied_benchmark_{suffix}.json"
    md_path = OUTPUT_DIR / f"lightgcn_applied_benchmark_{suffix}.md"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_markdown(summary, md_path)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
