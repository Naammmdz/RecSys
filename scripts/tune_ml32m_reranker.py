from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_ml32m_scale import (  # noqa: E402
    AttributeCache,
    MetricAccumulator,
    add_batch,
    apply_seen_mask,
    build_attribute_cache,
    diversity_rerank,
    evidence_components,
    normalize_rows,
    topn,
)
from hybrid_movie_rec.data import build_seen_items, load_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--tune-users", type=int, default=1000)
    parser.add_argument("--test-users", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-candidate-pool", type=int, default=1000)
    parser.add_argument("--diversity-refine-top", type=int, default=40)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    dataset = load_dataset(config)
    k = int(config["evaluation"]["k"])
    seed = int(config["evaluation"].get("seed", 42))
    user_embeddings = np.load(ROOT / "experiments" / "lightgcn_ml32m_earlystop" / "best_user_embeddings.npy").astype(np.float32)
    item_embeddings = np.load(ROOT / "experiments" / "lightgcn_ml32m_earlystop" / "best_movie_embeddings.npy").astype(np.float32)
    popularity = popularity_scores(dataset.train, len(dataset.item_ids))
    attributes = build_attribute_cache(dataset.train, dataset.item_features, len(dataset.user_ids), len(dataset.item_ids))

    validation_rows = fixed_sample(dataset.val, args.tune_users, seed)
    validation_seen = build_seen_items(dataset.train)
    print(f"precomputing validation candidates for {len(validation_rows)} users", flush=True)
    val_candidates, val_base_scores, val_targets, val_users = precompute_candidates(
        validation_rows,
        validation_seen,
        user_embeddings,
        item_embeddings,
        args.max_candidate_pool,
        args.batch_size,
    )
    val_genre, val_tag, val_year = evidence_components(val_candidates, val_users, attributes)

    base_configs = []
    for alpha in [0.6, 0.7, 0.8, 0.9]:
        for beta_tag in [0.05, 0.1, 0.2, 0.3]:
            for beta_genre in [0.0, 0.05, 0.1]:
                for beta_year in [0.0, 0.05]:
                    for candidate_pool in [200, 500, 1000]:
                        base_configs.append(
                            {
                                "alpha": alpha,
                                "beta_tag": beta_tag,
                                "beta_genre": beta_genre,
                                "beta_year": beta_year,
                                "gamma_diversity": 0.0,
                                "candidate_pool": candidate_pool,
                            }
                        )

    start = time.perf_counter()
    results = []
    best = None
    for index, params in enumerate(base_configs, start=1):
        metrics = evaluate_config(
            val_candidates,
            val_base_scores,
            val_genre,
            val_tag,
            val_year,
            val_targets,
            params,
            attributes,
            popularity,
            k,
        )
        row = {"params": params, "metrics": metrics}
        results.append(row)
        if best is None or better(metrics, best["metrics"], k):
            best = row
        if index % 50 == 0 or index == len(base_configs):
            print(
                f"base tuned {index}/{len(base_configs)} best_ndcg={best['metrics'][f'ndcg@{k}']:.6f} params={best['params']}",
                flush=True,
            )

    refine_sources = sorted(results, key=lambda row: (row["metrics"][f"ndcg@{k}"], row["metrics"][f"hr@{k}"]), reverse=True)[
        : args.diversity_refine_top
    ]
    diversity_configs = []
    for row in refine_sources:
        for gamma_diversity in [0.05, 0.1]:
            params = {**row["params"], "gamma_diversity": gamma_diversity}
            diversity_configs.append(params)

    for index, params in enumerate(diversity_configs, start=1):
        metrics = evaluate_config(
            val_candidates,
            val_base_scores,
            val_genre,
            val_tag,
            val_year,
            val_targets,
            params,
            attributes,
            popularity,
            k,
        )
        row = {"params": params, "metrics": metrics}
        results.append(row)
        if best is None or better(metrics, best["metrics"], k):
            best = row
        if index % 10 == 0 or index == len(diversity_configs):
            print(
                f"diversity tuned {index}/{len(diversity_configs)} best_ndcg={best['metrics'][f'ndcg@{k}']:.6f} params={best['params']}",
                flush=True,
            )

    assert best is not None
    test_seen = build_seen_items(pd.concat([dataset.train, dataset.val], ignore_index=True))
    test_rows = fixed_sample(dataset.test, args.test_users, seed)
    print(f"evaluating best config on {len(test_rows)} test users", flush=True)
    test_metrics = evaluate_best_on_rows(
        test_rows,
        test_seen,
        user_embeddings,
        item_embeddings,
        attributes,
        popularity,
        best["params"],
        k,
        args.batch_size,
    )

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": "experiments/lightgcn_ml32m_earlystop/checkpoints/best_model.pt",
        "checkpoint_epoch": 70,
        "validation_metric": "ndcg@10",
        "validation_users": int(len(validation_rows)),
        "test_users": int(len(test_rows)),
        "grid_size": len(results),
        "base_grid_size": len(base_configs),
        "diversity_refinement_size": len(diversity_configs),
        "diversity_refine_top": args.diversity_refine_top,
        "seconds": time.perf_counter() - start,
        "best": best,
        "top_20": sorted(results, key=lambda row: (row["metrics"][f"ndcg@{k}"], row["metrics"][f"hr@{k}"]), reverse=True)[:20],
        "test_metrics_from_best_config": test_metrics,
        "notes": [
            "Reranker tuning uses epoch-70 LightGCN embeddings and does not retrain LightGCN.",
            "Metadata component scores are min-max normalized overlap counts within each candidate pool.",
            "The base alpha/beta/candidate_pool grid is evaluated with gamma=0.0; gamma=0.05 and gamma=0.1 are then evaluated on the strongest validation configurations for tractability.",
            "The validation-user sample is fixed with seed 42.",
        ],
    }
    outputs = ROOT / "outputs"
    reports = ROOT / "report"
    (outputs / "rerank_tuning_summary.json").write_text(json.dumps(payload, indent=2))
    (outputs / "metrics" / "ml32m_best_reranker.json").write_text(
        json.dumps(
            {
                "model": "lightgcn_tuned_metadata_reranker",
                "checkpoint_epoch": 70,
                "num_users": int(len(test_rows)),
                "params": best["params"],
                "metrics": test_metrics,
            },
            indent=2,
        )
    )
    (reports / "rerank_tuning_summary.md").write_text(render_report(payload, k))
    print(json.dumps({"best": best, "test_metrics": test_metrics}, indent=2), flush=True)


def fixed_sample(rows, size: int, seed: int):
    if size > 0 and len(rows) > size:
        return rows.sample(n=size, random_state=seed).reset_index(drop=True)
    return rows.reset_index(drop=True)


def popularity_scores(train, num_items: int) -> np.ndarray:
    scores = np.zeros(num_items, dtype=np.float32)
    counts = train.groupby("item_id").size()
    for item_id, count in counts.items():
        scores[int(item_id)] = float(count)
    return scores


def precompute_candidates(
    rows,
    seen_items: dict[int, set[int]],
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    candidate_pool: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    users = rows["user_id"].to_numpy(dtype=np.int64)
    targets = rows["item_id"].to_numpy(dtype=np.int64)
    all_candidates = []
    all_scores = []
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        batch_users = users[start:stop]
        batch_targets = targets[start:stop]
        scores = user_embeddings[batch_users] @ item_embeddings.T
        apply_seen_mask(scores, batch_users, batch_targets, seen_items)
        candidates = topn(scores, candidate_pool)
        candidate_scores = np.take_along_axis(scores, candidates, axis=1)
        all_candidates.append(candidates)
        all_scores.append(candidate_scores)
        print(f"  precomputed candidates {stop}/{len(rows)}", flush=True)
    return np.vstack(all_candidates), np.vstack(all_scores), targets, users


def evaluate_config(
    candidates: np.ndarray,
    base_scores: np.ndarray,
    genre_counts: np.ndarray,
    tag_counts: np.ndarray,
    year_counts: np.ndarray,
    targets: np.ndarray,
    params: dict,
    attributes: AttributeCache,
    popularity: np.ndarray,
    k: int,
) -> dict:
    pool = int(params["candidate_pool"])
    candidate_subset = candidates[:, :pool]
    base = normalize_rows(base_scores[:, :pool])
    genre = normalize_rows(genre_counts[:, :pool])
    tag = normalize_rows(tag_counts[:, :pool])
    year = normalize_rows(year_counts[:, :pool])
    evidence = (
        float(params["beta_tag"]) * tag
        + float(params["beta_genre"]) * genre
        + float(params["beta_year"]) * year
    )
    ranked = diversity_rerank(
        candidate_subset,
        base,
        evidence,
        attributes,
        k,
        alpha=float(params["alpha"]),
        beta=1.0,
        gamma=float(params["gamma_diversity"]),
    )
    acc = MetricAccumulator(k, len(popularity), popularity, attributes.item_genres)
    add_batch(acc, ranked, targets)
    return acc.result()


def evaluate_best_on_rows(
    rows,
    seen_items: dict[int, set[int]],
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    attributes: AttributeCache,
    popularity: np.ndarray,
    params: dict,
    k: int,
    batch_size: int,
) -> dict:
    users = rows["user_id"].to_numpy(dtype=np.int64)
    targets = rows["item_id"].to_numpy(dtype=np.int64)
    acc = MetricAccumulator(k, len(popularity), popularity, attributes.item_genres)
    pool = int(params["candidate_pool"])
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        batch_users = users[start:stop]
        batch_targets = targets[start:stop]
        scores = user_embeddings[batch_users] @ item_embeddings.T
        apply_seen_mask(scores, batch_users, batch_targets, seen_items)
        candidates = topn(scores, pool)
        base_scores = np.take_along_axis(scores, candidates, axis=1)
        genre, tag, year = evidence_components(candidates, batch_users, attributes)
        ranked = rank_from_components(candidates, base_scores, genre, tag, year, params, attributes, k)
        add_batch(acc, ranked, batch_targets)
        print(f"  evaluated tuned reranker {stop}/{len(rows)}", flush=True)
    return acc.result()


def rank_from_components(
    candidates: np.ndarray,
    base_scores: np.ndarray,
    genre_counts: np.ndarray,
    tag_counts: np.ndarray,
    year_counts: np.ndarray,
    params: dict,
    attributes: AttributeCache,
    k: int,
) -> np.ndarray:
    base = normalize_rows(base_scores)
    evidence = (
        float(params["beta_tag"]) * normalize_rows(tag_counts)
        + float(params["beta_genre"]) * normalize_rows(genre_counts)
        + float(params["beta_year"]) * normalize_rows(year_counts)
    )
    return diversity_rerank(
        candidates,
        base,
        evidence,
        attributes,
        k,
        alpha=float(params["alpha"]),
        beta=1.0,
        gamma=float(params["gamma_diversity"]),
    )


def better(metrics: dict, incumbent_metrics: dict, k: int) -> bool:
    key = f"ndcg@{k}"
    if metrics[key] != incumbent_metrics[key]:
        return metrics[key] > incumbent_metrics[key]
    return metrics[f"hr@{k}"] > incumbent_metrics[f"hr@{k}"]


def render_report(payload: dict, k: int) -> str:
    best = payload["best"]
    test = payload["test_metrics_from_best_config"]
    lines = [
        "# Reranker Tuning Summary",
        "",
        f"- Checkpoint: `{payload['checkpoint']}`",
        f"- Checkpoint epoch: {payload['checkpoint_epoch']}",
        f"- Validation users: {payload['validation_users']}",
        f"- Test users: {payload['test_users']}",
        f"- Grid size: {payload['grid_size']}",
        f"- Selection metric: {payload['validation_metric']}",
        "",
        "## Best Validation Config",
        "",
        "| Parameter | Value |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {value} |" for name, value in best["params"].items())
    lines.extend(
        [
            "",
            "## Best Validation Metrics",
            "",
            metric_table(best["metrics"], k),
            "",
            "## Test Metrics From Best Config",
            "",
            metric_table(test, k),
            "",
            "## Top Validation Configs",
            "",
            "| Rank | NDCG@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Params |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for index, row in enumerate(payload["top_20"][:10], start=1):
        metrics = row["metrics"]
        lines.append(
            f"| {index} | {metrics[f'ndcg@{k}']:.4f} | {metrics[f'hr@{k}']:.4f} | "
            f"{metrics[f'coverage@{k}']:.6f} | {metrics[f'intra_list_diversity@{k}']:.4f} | "
            f"{metrics[f'novelty@{k}']:.4f} | `{row['params']}` |"
        )
    lines.extend(["", "## Notes", ""])
    lines.extend(f"- {note}" for note in payload["notes"])
    return "\n".join(lines) + "\n"


def metric_table(metrics: dict, k: int) -> str:
    names = [
        f"hr@{k}",
        f"ndcg@{k}",
        f"precision@{k}",
        f"recall@{k}",
        f"map@{k}",
        f"coverage@{k}",
        f"intra_list_diversity@{k}",
        f"novelty@{k}",
        "unique_recommended",
    ]
    lines = ["| Metric | Value |", "|---|---:|"]
    for name in names:
        value = metrics[name]
        rendered = str(value) if isinstance(value, int) else f"{value:.6f}"
        lines.append(f"| {name} | {rendered} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
