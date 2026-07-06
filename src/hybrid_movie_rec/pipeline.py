from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid_movie_rec.data import Dataset, build_seen_items, load_dataset, sample_eval_candidates
from hybrid_movie_rec.kg_rerank import GraphRerankConfig, MetadataGraphReranker, genre_sets_by_item
from hybrid_movie_rec.metrics import evaluate_rankings
from hybrid_movie_rec.models import (
    ContentBasedRecommender,
    ItemKNNConfig,
    ItemKNNRecommender,
    LightGCNConfig,
    LightGCNRecommender,
    PopularityRecommender,
)


def run_experiment(config_path: Path, output_dir: Path) -> dict:
    config = json.loads(config_path.read_text())
    dataset = load_dataset(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir.parents[1]
    outputs_dir = root / "outputs"
    report_dir = root / "report"
    metrics_dir = outputs_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for stale_metric in metrics_dir.glob("*.json"):
        stale_metric.unlink()
    report_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = config["dataset"].get("name", "ml-1m")
    stats_filename = "ml32m_dataset_stats.json" if dataset_name == "ml-32m" else "ml1m_dataset_stats.json"
    (outputs_dir / stats_filename).write_text(json.dumps(dataset.raw_stats, indent=2))
    (report_dir / "dataset_summary.md").write_text(dataset_summary_markdown(dataset.raw_stats))

    eval_config = config["evaluation"]
    k = int(eval_config["k"])
    rng = np.random.default_rng(int(eval_config["seed"]))
    popularity_by_item = dataset.train.groupby("item_id").size().astype(float).to_dict()
    genre_by_item = genre_sets_by_item(dataset.item_features)

    notes: list[str] = []
    models = [PopularityRecommender(), ContentBasedRecommender()]
    itemknn_config = config.get("itemknn", {})
    if itemknn_config.get("enabled", True):
        max_items = int(itemknn_config.get("max_items", 20_000))
        if len(dataset.item_ids) <= max_items:
            models.append(ItemKNNRecommender(ItemKNNConfig(**{k: v for k, v in itemknn_config.items() if k in {"top_neighbors", "shrinkage"}})))
        else:
            notes.append(f"TODO_EXPERIMENT: ItemKNN skipped because {len(dataset.item_ids)} items exceeds dense similarity max_items={max_items}.")
    models.append(LightGCNRecommender(LightGCNConfig(**config["lightgcn"])))
    results: dict[str, dict[str, dict[str, float]]] = {}
    ranking_rows_by_model: dict[str, dict[str, list[tuple[list[int], int]]]] = {}

    for model in models:
        model.fit(dataset.train, dataset.item_features, dataset.user_ids, dataset.item_ids)
        split_rows = evaluate_model_splits(model, dataset, eval_config, rng)
        ranking_rows_by_model[model.name] = split_rows
        results[model.name] = {
            split: evaluate_rankings(
                rows,
                k,
                catalog_size=len(dataset.item_ids),
                popularity_by_item=popularity_by_item,
                genre_by_item=genre_by_item,
            )
            for split, rows in split_rows.items()
        }
        (metrics_dir / f"{model.name}.json").write_text(json.dumps(results[model.name], indent=2))

    lightgcn = models[-1]
    rerank_configs = [
        GraphRerankConfig(**{**config["graph_rerank"], "mode": "genre_evidence"}),
        GraphRerankConfig(**{**config["graph_rerank"], "mode": "tag_evidence"}),
        GraphRerankConfig(**{**config["graph_rerank"], "mode": "weighted_evidence"}),
        GraphRerankConfig(**{**config["graph_rerank"], "mode": "weighted_evidence_diversity"}),
    ]
    for rerank_config in rerank_configs:
        reranker = MetadataGraphReranker(lightgcn, rerank_config)
        reranker.fit(dataset.train, dataset.item_features)
        split_rows = evaluate_model_splits(reranker, dataset, eval_config, rng)
        ranking_rows_by_model[reranker.name] = split_rows
        results[reranker.name] = {
            split: evaluate_rankings(
                rows,
                k,
                catalog_size=len(dataset.item_ids),
                popularity_by_item=popularity_by_item,
                genre_by_item=genre_by_item,
            )
            for split, rows in split_rows.items()
        }
        (metrics_dir / f"{reranker.name}.json").write_text(json.dumps(results[reranker.name], indent=2))

    payload = {
        "title": title_for_dataset(dataset_name),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "dataset": dataset.raw_stats,
        "metrics": results,
        "traceability": {
            "dataset_stats": str(outputs_dir / stats_filename),
            "per_model_metrics_dir": str(metrics_dir),
        },
        "notes": notes,
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    (output_dir / "metrics_table.md").write_text(metrics_table(results, split="test"))
    (output_dir / "experimental_log.md").write_text(experimental_log(payload))
    (report_dir / "metrics_summary.md").write_text(metrics_summary_markdown(payload))
    (report_dir / "experiment_table.md").write_text(metrics_table(results, split="test"))
    (report_dir / "ablation_table.md").write_text(ablation_table(results, split="test"))
    save_lightgcn_artifacts(lightgcn, output_dir)
    return payload


def evaluate_model_splits(model, dataset: Dataset, eval_config: dict, rng: np.random.Generator) -> dict:
    max_users = int(eval_config.get("max_users", 0))
    negative_sample_size = int(eval_config.get("negative_sample_size", 0))
    use_full_catalog = bool(eval_config.get("full_catalog", True))
    return {
        "val": evaluate_model(
            model,
            dataset.val,
            dataset.item_ids,
            build_seen_items(dataset.train),
            max_users,
            negative_sample_size if not use_full_catalog else 0,
            rng,
            int(eval_config["k"]),
        ),
        "test": evaluate_model(
            model,
            dataset.test,
            dataset.item_ids,
            build_seen_items(pd.concat([dataset.train, dataset.val], ignore_index=True)),
            max_users,
            negative_sample_size if not use_full_catalog else 0,
            rng,
            int(eval_config["k"]),
        ),
    }


def evaluate_model(
    model,
    eval_rows: pd.DataFrame,
    item_ids: list[int],
    seen_items: dict[int, set[int]],
    max_users: int,
    negative_sample_size: int,
    rng: np.random.Generator,
    k: int,
) -> list[tuple[list[int], int]]:
    rows = eval_rows
    if max_users > 0 and len(rows) > max_users:
        rows = rows.sample(n=max_users, random_state=42)
    ranking_rows = []
    for row in rows.itertuples(index=False):
        user_id = int(row.user_id)
        target_item = int(row.item_id)
        if negative_sample_size > 0:
            candidates = sample_eval_candidates(user_id, target_item, item_ids, seen_items, negative_sample_size, rng)
        else:
            blocked = set(seen_items.get(user_id, set()))
            candidates = [item_id for item_id in item_ids if item_id not in blocked or item_id == target_item]
        ranked = model.rank(user_id, candidates)[:k]
        ranking_rows.append((ranked, target_item))
    return ranking_rows


def save_lightgcn_artifacts(model: LightGCNRecommender, output_dir: Path) -> None:
    artifacts_dir = output_dir / "model_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.save(artifacts_dir / "user_embeddings.npy", model.final_user_embedding)
    np.save(artifacts_dir / "movie_embeddings.npy", model.final_item_embedding)
    try:
        import torch

        torch.save(model.model.state_dict(), artifacts_dir / "model.pt")
    except Exception:
        pass


def metrics_table(results: dict[str, dict[str, dict[str, float]]], split: str) -> str:
    metric_names = [
        "hr@10",
        "ndcg@10",
        "precision@10",
        "recall@10",
        "map@10",
        "coverage@10",
        "intra_list_diversity@10",
        "novelty@10",
    ]
    lines = ["| Model | " + " | ".join(metric_names) + " |"]
    lines.append("|---|" + "|".join(["---:"] * len(metric_names)) + "|")
    for model_name, splits in results.items():
        metrics = splits[split]
        values = " | ".join(f"{metrics.get(name, 0.0):.4f}" for name in metric_names)
        lines.append(f"| {model_name} | {values} |")
    return "\n".join(lines) + "\n"


def ablation_table(results: dict[str, dict[str, dict[str, float]]], split: str) -> str:
    names = [
        "lightgcn_service_aligned",
        "lightgcn_genre_evidence",
        "lightgcn_tag_evidence",
        "lightgcn_weighted_graph_evidence",
        "lightgcn_metadata_graph_evidence_diversity",
    ]
    return metrics_table({name: results[name] for name in names if name in results}, split)


def dataset_summary_markdown(stats: dict[str, int | float]) -> str:
    heading = "MovieLens 32M Dataset Summary" if stats.get("dataset_name") == "ml-32m" else "MovieLens 1M Dataset Summary"
    lines = [f"# {heading}", "", "| Statistic | Value |", "|---|---:|"]
    for key, value in stats.items():
        if isinstance(value, float):
            rendered = f"{value:.6f}"
        else:
            rendered = str(value)
        lines.append(f"| {key} | {rendered} |")
    return "\n".join(lines) + "\n"


def metrics_summary_markdown(payload: dict) -> str:
    return "\n".join(
        [
            "# Metrics Summary",
            "",
            f"Generated at: {payload['created_at']}",
            "",
            "## Test Metrics",
            "",
            metrics_table(payload["metrics"], split="test"),
            "",
            "## Traceability",
            "",
            f"- Dataset stats: {payload['traceability']['dataset_stats']}",
            f"- Per-model metrics: {payload['traceability']['per_model_metrics_dir']}",
            *[f"- {note}" for note in payload.get("notes", [])],
            "",
        ]
    )


def experimental_log(payload: dict) -> str:
    return "\n".join(
        [
            "# Experimental Log",
            "",
            f"Title: {payload['title']}",
            f"Created at: {payload['created_at']}",
            "",
            "## Dataset",
            "",
            json.dumps(payload["dataset"], indent=2),
            "",
            "## Test Metrics",
            "",
            metrics_table(payload["metrics"], split="test"),
            "",
            "## Notes",
            "",
            "- LightGCN follows the production service implementation: normalized bipartite adjacency, sparse graph propagation, layer aggregation, BPR loss, and negative sampling.",
            "- Metadata graph reranking uses retrievable evidence from MovieLens genres, tags, and title year metadata. It is not described as full GraphRAG.",
            *[f"- {note}" for note in payload.get("notes", [])],
            "",
        ]
    )


def title_for_dataset(dataset_name: str) -> str:
    if dataset_name == "ml-32m":
        return "A Hybrid Personalized Movie Recommendation System Using LightGCN and Metadata Graph Reranking on MovieLens 32M"
    return "A Hybrid Personalized Movie Recommendation System Using LightGCN and Metadata Graph Reranking"
