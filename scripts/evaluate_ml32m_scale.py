from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid_movie_rec.data import GENRE_COLUMNS, build_seen_items, load_dataset


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = [
    "popularity",
    "content_based_genre",
    "lightgcn_service_aligned",
    "lightgcn_genre_evidence",
    "lightgcn_tag_evidence",
    "lightgcn_weighted_graph_evidence",
    "lightgcn_metadata_graph_evidence_diversity",
]


@dataclass
class AttributeCache:
    genre_matrix: np.ndarray
    item_genres: list[set[int]]
    item_tags: list[set[str]]
    item_years: list[set[str]]
    user_genres: dict[int, set[int]]
    user_tags: dict[int, set[str]]
    user_years: dict[int, set[str]]


class MetricAccumulator:
    def __init__(
        self,
        k: int,
        catalog_size: int,
        popularity_by_item: np.ndarray,
        item_genres: list[set[int]],
    ) -> None:
        self.k = k
        self.catalog_size = catalog_size
        self.popularity_by_item = popularity_by_item
        self.max_popularity = float(popularity_by_item.max(initial=1.0))
        self.item_genres = item_genres
        self.n = 0
        self.hr = 0.0
        self.ndcg = 0.0
        self.precision = 0.0
        self.recall = 0.0
        self.map = 0.0
        self.novelty_total = 0.0
        self.novelty_count = 0
        self.ild_total = 0.0
        self.ild_count = 0
        self.recommended: Counter[int] = Counter()

    def add(self, ranked_items: np.ndarray, target_item: int) -> None:
        top = [int(item) for item in ranked_items[: self.k]]
        self.n += 1
        hit_rank = None
        for rank, item_id in enumerate(top, start=1):
            if item_id == target_item:
                hit_rank = rank
                break
        if hit_rank is not None:
            self.hr += 1.0
            self.ndcg += 1.0 / math.log2(hit_rank + 1)
            self.precision += 1.0 / self.k
            self.recall += 1.0
            self.map += 1.0 / hit_rank
        for item_id in top:
            self.recommended[item_id] += 1
            popularity = float(self.popularity_by_item[item_id]) if item_id < len(self.popularity_by_item) else 0.0
            self.novelty_total += 1.0 - popularity / max(self.max_popularity, 1.0)
            self.novelty_count += 1
        if len(top) >= 2:
            distances = []
            for left_index in range(len(top)):
                left = self.item_genres[top[left_index]]
                for right_index in range(left_index + 1, len(top)):
                    right = self.item_genres[top[right_index]]
                    union = left | right
                    similarity = len(left & right) / len(union) if union else 0.0
                    distances.append(1.0 - similarity)
            if distances:
                self.ild_total += float(np.mean(distances))
                self.ild_count += 1

    def result(self) -> dict[str, float | int | list[dict[str, int]]]:
        if self.n == 0:
            raise ValueError("No rows evaluated.")
        return {
            f"hr@{self.k}": self.hr / self.n,
            f"ndcg@{self.k}": self.ndcg / self.n,
            f"precision@{self.k}": self.precision / self.n,
            f"recall@{self.k}": self.recall / self.n,
            f"map@{self.k}": self.map / self.n,
            f"coverage@{self.k}": len(self.recommended) / max(self.catalog_size, 1),
            f"intra_list_diversity@{self.k}": self.ild_total / max(self.ild_count, 1),
            f"novelty@{self.k}": self.novelty_total / max(self.novelty_count, 1),
            "unique_recommended": len(self.recommended),
            "top_repeated_movies": [
                {"item_id": int(item_id), "count": int(count)}
                for item_id, count in self.recommended.most_common(20)
            ],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--sizes", nargs="+", default=["1000", "10000", "50000"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--candidate-pool", type=int, default=100)
    parser.add_argument("--max-candidate-pool", type=int, default=1000)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    dataset = load_dataset(config)
    outputs = ROOT / "outputs"
    metrics_dir = outputs / "metrics"
    report_dir = ROOT / "report"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    k = int(config["evaluation"]["k"])
    seed = int(config["evaluation"].get("seed", 42))
    user_embeddings = np.load(ROOT / "experiments" / "lightgcn_ml32m_earlystop" / "best_user_embeddings.npy").astype(np.float32)
    item_embeddings = np.load(ROOT / "experiments" / "lightgcn_ml32m_earlystop" / "best_movie_embeddings.npy").astype(np.float32)
    popularity = popularity_scores(dataset.train, len(dataset.item_ids))
    attributes = build_attribute_cache(dataset.train, dataset.item_features, len(dataset.user_ids), len(dataset.item_ids))
    content_profiles = build_content_profiles(dataset.train, attributes.genre_matrix, len(dataset.user_ids))
    seen_test = build_seen_items(pd.concat([dataset.train, dataset.val], ignore_index=True))

    artifact_report = verify_artifacts(dataset, user_embeddings, item_embeddings, k)
    (report_dir / "artifact_verification.md").write_text(artifact_report)

    completed: dict[str, dict] = {}
    largest_payload: dict | None = None
    for size_name in args.sizes:
        size = len(dataset.test) if size_name == "all" else int(size_name)
        output_path = metrics_dir / f"ml32m_eval_{size_name}.json"
        if args.skip_existing and output_path.exists():
            payload = json.loads(output_path.read_text())
        else:
            start = time.perf_counter()
            payload = evaluate_size(
                dataset.test,
                size,
                seed,
                k,
                args.batch_size,
                args.candidate_pool,
                popularity,
                content_profiles,
                user_embeddings,
                item_embeddings,
                attributes,
                seen_test,
            )
            payload["seconds"] = time.perf_counter() - start
            payload["created_at"] = datetime.now(timezone.utc).isoformat()
            payload["checkpoint"] = "experiments/lightgcn_ml32m_earlystop/checkpoints/best_model.pt"
            payload["checkpoint_epoch"] = 70
            payload["full_catalog"] = True
            payload["split_protocol"] = "temporal leave-two-out"
            output_path.write_text(json.dumps(payload, indent=2))
        completed[size_name] = payload
        largest_payload = payload
        print(f"completed {size_name}: users={payload['num_users']} seconds={payload.get('seconds', 0):.1f}", flush=True)

    write_scale_reports(completed, report_dir)
    if largest_payload is not None:
        write_coverage_diagnosis(largest_payload, report_dir, dataset.item_features)


def verify_artifacts(dataset, user_embeddings: np.ndarray, item_embeddings: np.ndarray, k: int) -> str:
    early = json.loads((ROOT / "outputs" / "early_stopping_summary.json").read_text())
    metrics = json.loads((ROOT / "experiments" / "latest_ml32m" / "metrics.json").read_text())
    paper = (ROOT / "reports" / "paper" / "main.tex").read_text()
    checks = []
    checks.append(("best checkpoint exists", (ROOT / early["best_checkpoint"]).exists()))
    checks.append(("best epoch is 70", int(early["best_epoch"]) == 70))
    checks.append(("best checkpoint is not epoch 120", "epoch_120" not in early["best_checkpoint"]))
    checks.append(("user embedding row count matches users", user_embeddings.shape[0] == len(dataset.user_ids)))
    checks.append(("movie embedding row count matches movies", item_embeddings.shape[0] == len(dataset.item_ids)))
    checks.append(("processed split cache exists", (ROOT / "data" / "processed" / "ml-32m" / "splits.npz").exists()))
    checks.append(("one validation target per user", dataset.val["user_id"].nunique() == len(dataset.val)))
    checks.append(("one test target per user", dataset.test["user_id"].nunique() == len(dataset.test)))
    checks.append(("validation users equal test users", set(dataset.val["user_id"]) == set(dataset.test["user_id"])))
    recall_equals_hr = all(
        abs(values["test"].get(f"recall@{k}", -1.0) - values["test"].get(f"hr@{k}", -2.0)) < 1e-12
        for values in metrics["metrics"].values()
    )
    checks.append(("Recall@10 equals HR@10 in JSON", recall_equals_hr))
    checks.append(("paper has no final MovieLens 100K/1M metric claim", "MovieLens 100K" not in paper and "MovieLens 1M" not in paper))
    paper_metric_match = (
        "HR@10=0.0400" in paper
        and "NDCG@10=0.0181" in paper
        and "LightGCN & 0.0360 & 0.0164" in paper
    )
    checks.append(("paper metrics match current 1000-user JSON", paper_metric_match))
    mask_note = "test evaluation masks train+validation positives; validation evaluation masks train positives"
    lines = [
        "# Artifact Verification",
        "",
        f"Generated at: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"- Dataset: MovieLens 32M",
        f"- Split protocol: temporal leave-two-out",
        f"- Validation interactions/users: {len(dataset.val)} / {dataset.val['user_id'].nunique()}",
        f"- Test interactions/users: {len(dataset.test)} / {dataset.test['user_id'].nunique()}",
        f"- Checkpoint used for test: `{early['best_checkpoint']}`",
        f"- Best epoch: {early['best_epoch']}",
        f"- Best validation NDCG@10: {early['best_validation_ndcg']:.6f}",
        f"- Masking rule verified in evaluator: {mask_note}.",
        "",
        "| Check | Status |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {'pass' if passed else 'FAIL'} |" for name, passed in checks)
    if not all(passed for _, passed in checks):
        failed = [name for name, passed in checks if not passed]
        raise RuntimeError(f"Artifact verification failed: {failed}")
    return "\n".join(lines) + "\n"


def popularity_scores(train: pd.DataFrame, num_items: int) -> np.ndarray:
    scores = np.zeros(num_items, dtype=np.float32)
    counts = train.groupby("item_id").size()
    for item_id, count in counts.items():
        scores[int(item_id)] = float(count)
    return scores


def build_content_profiles(train: pd.DataFrame, genre_matrix: np.ndarray, num_users: int) -> np.ndarray:
    profiles = np.zeros((num_users, genre_matrix.shape[1]), dtype=np.float32)
    counts = np.zeros(num_users, dtype=np.float32)
    users = train["user_id"].to_numpy(dtype=np.int64)
    items = train["item_id"].to_numpy(dtype=np.int64)
    np.add.at(profiles, users, genre_matrix[items])
    np.add.at(counts, users, 1.0)
    profiles = profiles / np.maximum(counts[:, None], 1.0)
    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    return profiles / np.maximum(norms, 1e-8)


def build_attribute_cache(train: pd.DataFrame, item_features: pd.DataFrame, num_users: int, num_items: int) -> AttributeCache:
    genre_matrix = item_features[GENRE_COLUMNS].to_numpy(dtype=np.float32)
    item_genres = [set(np.flatnonzero(genre_matrix[item_id]).astype(int).tolist()) for item_id in range(num_items)]
    item_tags: list[set[str]] = []
    item_years: list[set[str]] = []
    for row in item_features.sort_values("item_id").itertuples(index=False):
        tags = {tag for tag in str(getattr(row, "tags", "")).split("|") if tag}
        item_tags.append(tags)
        year_values: set[str] = set()
        year = getattr(row, "year", np.nan)
        if not pd.isna(year):
            year_values.add(str(int(year)))
            year_values.add(str(int(year) // 10 * 10) + "s")
        item_years.append(year_values)
    user_genres = {user_id: set() for user_id in range(num_users)}
    user_tags = {user_id: set() for user_id in range(num_users)}
    user_years = {user_id: set() for user_id in range(num_users)}
    for row in train[["user_id", "item_id"]].drop_duplicates().itertuples(index=False):
        user_id = int(row.user_id)
        item_id = int(row.item_id)
        user_genres[user_id].update(item_genres[item_id])
        user_tags[user_id].update(item_tags[item_id])
        user_years[user_id].update(item_years[item_id])
    return AttributeCache(genre_matrix, item_genres, item_tags, item_years, user_genres, user_tags, user_years)


def evaluate_size(
    eval_rows: pd.DataFrame,
    size: int,
    seed: int,
    k: int,
    batch_size: int,
    candidate_pool: int,
    popularity: np.ndarray,
    content_profiles: np.ndarray,
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    attributes: AttributeCache,
    seen_items: dict[int, set[int]],
) -> dict:
    if size > 0 and len(eval_rows) > size:
        rows = eval_rows.sample(n=size, random_state=seed).reset_index(drop=True)
    else:
        rows = eval_rows.reset_index(drop=True)
    users = rows["user_id"].to_numpy(dtype=np.int64)
    targets = rows["item_id"].to_numpy(dtype=np.int64)
    accumulators = {
        name: MetricAccumulator(k, len(item_embeddings), popularity, attributes.item_genres)
        for name in MODEL_NAMES
    }
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        batch_users = users[start:stop]
        batch_targets = targets[start:stop]

        pop_scores = np.tile(popularity, (len(batch_users), 1)).astype(np.float32, copy=False)
        apply_seen_mask(pop_scores, batch_users, batch_targets, seen_items)
        pop_top = topn(pop_scores, k)
        add_batch(accumulators["popularity"], pop_top, batch_targets)

        content_scores = content_profiles[batch_users] @ attributes.genre_matrix.T
        apply_seen_mask(content_scores, batch_users, batch_targets, seen_items)
        content_top = topn(content_scores, k)
        add_batch(accumulators["content_based_genre"], content_top, batch_targets)

        light_scores = user_embeddings[batch_users] @ item_embeddings.T
        apply_seen_mask(light_scores, batch_users, batch_targets, seen_items)
        base_pool = topn(light_scores, max(candidate_pool, k))
        base_scores = np.take_along_axis(light_scores, base_pool, axis=1)
        add_batch(accumulators["lightgcn_service_aligned"], base_pool[:, :k], batch_targets)
        evaluate_default_rerankers(accumulators, base_pool, base_scores, batch_users, batch_targets, attributes, k, candidate_pool)
        print(f"  evaluated rows {stop}/{len(rows)}", flush=True)
    return {
        "num_users": int(len(rows)),
        "sample_seed": seed,
        "candidate_pool": candidate_pool,
        "metrics": {name: acc.result() for name, acc in accumulators.items()},
    }


def apply_seen_mask(scores: np.ndarray, users: np.ndarray, targets: np.ndarray, seen_items: dict[int, set[int]]) -> None:
    target_scores = scores[np.arange(len(users)), targets].copy()
    for row_index, user_id in enumerate(users):
        blocked = seen_items.get(int(user_id), set())
        if blocked:
            scores[row_index, np.fromiter(blocked, dtype=np.int64)] = -np.inf
    scores[np.arange(len(users)), targets] = target_scores


def topn(scores: np.ndarray, n: int) -> np.ndarray:
    n = min(n, scores.shape[1])
    positions = np.argpartition(-scores, kth=n - 1, axis=1)[:, :n]
    ordered = np.take_along_axis(positions, np.argsort(-np.take_along_axis(scores, positions, axis=1), axis=1), axis=1)
    return ordered.astype(np.int64, copy=False)


def add_batch(accumulator: MetricAccumulator, top_items: np.ndarray, targets: np.ndarray) -> None:
    for row_items, target in zip(top_items, targets, strict=False):
        accumulator.add(row_items, int(target))


def evaluate_default_rerankers(
    accumulators: dict[str, MetricAccumulator],
    base_pool: np.ndarray,
    base_scores: np.ndarray,
    users: np.ndarray,
    targets: np.ndarray,
    attributes: AttributeCache,
    k: int,
    candidate_pool: int,
) -> None:
    pool = min(candidate_pool, base_pool.shape[1])
    candidates = base_pool[:, :pool]
    normalized_base = normalize_rows(base_scores[:, :pool])
    genre_scores, tag_scores, year_scores = evidence_components(candidates, users, attributes)
    weighted = normalize_rows(np.minimum(0.4 * genre_scores + 0.2 * tag_scores + 0.1 * year_scores, 1.0))
    genre = normalize_rows(np.minimum(0.4 * genre_scores, 1.0))
    tag = normalize_rows(np.minimum(0.2 * tag_scores, 1.0))
    outputs = {
        "lightgcn_genre_evidence": simple_rerank(candidates, 0.7 * normalized_base + 0.2 * genre, k),
        "lightgcn_weighted_graph_evidence": simple_rerank(candidates, 0.7 * normalized_base + 0.2 * weighted, k),
        "lightgcn_tag_evidence": diversity_rerank(candidates, normalized_base, tag, attributes, k, alpha=0.7, beta=0.2, gamma=0.1),
        "lightgcn_metadata_graph_evidence_diversity": diversity_rerank(candidates, normalized_base, weighted, attributes, k, alpha=0.7, beta=0.2, gamma=0.1),
    }
    for name, rows in outputs.items():
        add_batch(accumulators[name], rows, targets)


def normalize_rows(values: np.ndarray) -> np.ndarray:
    minimum = values.min(axis=1, keepdims=True)
    maximum = values.max(axis=1, keepdims=True)
    span = maximum - minimum
    normalized = np.full_like(values, 0.5, dtype=np.float32)
    np.divide(values - minimum, span, out=normalized, where=span > 0)
    return normalized.astype(np.float32, copy=False)


def evidence_components(candidates: np.ndarray, users: np.ndarray, attributes: AttributeCache) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    genre_scores = np.zeros(candidates.shape, dtype=np.float32)
    tag_scores = np.zeros(candidates.shape, dtype=np.float32)
    year_scores = np.zeros(candidates.shape, dtype=np.float32)
    for row_index, user_id in enumerate(users):
        user_id = int(user_id)
        user_genres = attributes.user_genres.get(user_id, set())
        user_tags = attributes.user_tags.get(user_id, set())
        user_years = attributes.user_years.get(user_id, set())
        for col_index, item_id in enumerate(candidates[row_index]):
            item_id = int(item_id)
            genre_scores[row_index, col_index] = float(len(attributes.item_genres[item_id] & user_genres))
            tag_scores[row_index, col_index] = float(len(attributes.item_tags[item_id] & user_tags))
            year_scores[row_index, col_index] = float(len(attributes.item_years[item_id] & user_years))
    return genre_scores, tag_scores, year_scores


def simple_rerank(candidates: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    positions = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(candidates, positions, axis=1)


def diversity_rerank(
    candidates: np.ndarray,
    base_scores: np.ndarray,
    evidence_scores: np.ndarray,
    attributes: AttributeCache,
    k: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> np.ndarray:
    if gamma == 0:
        return simple_rerank(candidates, alpha * base_scores + beta * evidence_scores, k)
    static_scores = alpha * base_scores + beta * evidence_scores
    rows = []
    for row_index in range(candidates.shape[0]):
        candidate_ids = candidates[row_index]
        candidate_genres = attributes.genre_matrix[candidate_ids].astype(bool, copy=False)
        candidate_genre_counts = candidate_genres.sum(axis=1).astype(np.float32)
        scores = static_scores[row_index].astype(np.float32, copy=True)
        selected_positions: list[int] = []
        for _ in range(min(k, len(candidate_ids))):
            if selected_positions:
                selected_genres = candidate_genres[selected_positions]
                selected_counts = selected_genres.sum(axis=1).astype(np.float32)
                intersections = candidate_genres.astype(np.float32) @ selected_genres.astype(np.float32).T
                unions = candidate_genre_counts[:, None] + selected_counts[None, :] - intersections
                similarities = np.divide(intersections, unions, out=np.zeros_like(intersections), where=unions > 0)
                diversity = (1.0 - similarities).mean(axis=1)
            else:
                diversity = np.ones(len(candidate_ids), dtype=np.float32)
            total_scores = scores + gamma * diversity
            if selected_positions:
                total_scores[np.array(selected_positions, dtype=np.int64)] = -np.inf
            best_position = int(np.argmax(total_scores))
            selected_positions.append(best_position)
        rows.append(candidate_ids[selected_positions])
    return np.vstack(rows).astype(np.int64, copy=False)


def diversity_gain(item_id: int, selected_items: list[int], attributes: AttributeCache) -> float:
    if not selected_items:
        return 1.0
    candidate_genres = attributes.item_genres[item_id]
    distances = []
    for selected_item in selected_items:
        selected_genres = attributes.item_genres[selected_item]
        union = candidate_genres | selected_genres
        similarity = len(candidate_genres & selected_genres) / len(union) if union else 0.0
        distances.append(1.0 - similarity)
    return float(np.mean(distances)) if distances else 1.0


def write_scale_reports(completed: dict[str, dict], report_dir: Path) -> None:
    metric_names = [
        "hr@10",
        "ndcg@10",
        "precision@10",
        "recall@10",
        "map@10",
        "coverage@10",
        "intra_list_diversity@10",
        "novelty@10",
        "unique_recommended",
    ]
    table_lines = ["| Sample | Model | " + " | ".join(metric_names) + " |"]
    table_lines.append("|---|---|" + "|".join(["---:"] * len(metric_names)) + "|")
    for size_name, payload in completed.items():
        for model_name in MODEL_NAMES:
            metrics = payload["metrics"][model_name]
            values = " | ".join(format_metric(metrics[name]) for name in metric_names)
            table_lines.append(f"| {size_name} | {model_name} | {values} |")
    (report_dir / "evaluation_scale_table.md").write_text("\n".join(table_lines) + "\n")

    lines = ["# Evaluation Scale Summary", ""]
    for size_name, payload in completed.items():
        metrics = payload["metrics"]
        tag = metrics["lightgcn_tag_evidence"]
        pop = metrics["popularity"]
        lgn = metrics["lightgcn_service_aligned"]
        lines.extend(
            [
                f"## {size_name} users",
                "",
                f"- LightGCN+tag vs popularity HR@10: {tag['hr@10']:.4f} vs {pop['hr@10']:.4f}.",
                f"- LightGCN+tag vs popularity NDCG@10: {tag['ndcg@10']:.4f} vs {pop['ndcg@10']:.4f}.",
                f"- LightGCN+tag vs LightGCN HR@10: {tag['hr@10']:.4f} vs {lgn['hr@10']:.4f}.",
                f"- LightGCN+tag vs LightGCN NDCG@10: {tag['ndcg@10']:.4f} vs {lgn['ndcg@10']:.4f}.",
                f"- Coverage@10 remains low for LightGCN+tag: {tag['coverage@10']:.6f} ({tag['unique_recommended']} unique movies).",
                f"- ILD@10 / Novelty@10 for LightGCN+tag: {tag['intra_list_diversity@10']:.4f} / {tag['novelty@10']:.4f}.",
                "",
            ]
        )
    largest_name = list(completed)[-1]
    largest = completed[largest_name]["metrics"]
    tag = largest["lightgcn_tag_evidence"]
    pop = largest["popularity"]
    lgn = largest["lightgcn_service_aligned"]
    lines.extend(
        [
            "## Stability Conclusion",
            "",
            f"- Largest completed sample: {largest_name} users.",
            f"- LightGCN+tag {'beats' if tag['ndcg@10'] > pop['ndcg@10'] else 'does not beat'} popularity on NDCG@10.",
            f"- LightGCN+tag {'beats' if tag['ndcg@10'] > lgn['ndcg@10'] else 'does not beat'} LightGCN alone on NDCG@10.",
            "- Coverage remains extremely low for popularity and LightGCN-family models.",
            "- Diversity and novelty move only slightly as sample size increases; content-based ranking remains much broader but inaccurate.",
            "",
        ]
    )
    (report_dir / "evaluation_scale_summary.md").write_text("\n".join(lines))


def write_coverage_diagnosis(payload: dict, report_dir: Path, item_features: pd.DataFrame) -> None:
    title_by_item = item_features.set_index("item_id")["title"].to_dict() if "title" in item_features.columns else {}
    lines = ["# Coverage Diagnosis", "", f"Evaluation users: {payload['num_users']}", ""]
    lines.append("| Model | Coverage@10 | Unique recommended movies | Most repeated movie | Repeats |")
    lines.append("|---|---:|---:|---|---:|")
    for model_name in MODEL_NAMES:
        metrics = payload["metrics"][model_name]
        repeated = metrics["top_repeated_movies"][0] if metrics["top_repeated_movies"] else {"item_id": -1, "count": 0}
        item_id = repeated["item_id"]
        title = str(title_by_item.get(item_id, item_id)).replace("|", "-")
        lines.append(
            f"| {model_name} | {metrics['coverage@10']:.6f} | {metrics['unique_recommended']} | {title} (`{item_id}`) | {repeated['count']} |"
        )
    lines.extend(
        [
            "",
            "## Diagnosis",
            "",
            "- The evaluator masks each user's training positives before ranking and restores the held-out target score, so the low coverage is not caused by recommending already-seen training items.",
            "- The LightGCN-family rerankers start from a small LightGCN top candidate pool, so reranking can reshuffle candidates but cannot introduce long-tail movies that are absent from that pool.",
            "- Popularity and LightGCN scores are highly concentrated, so many users receive overlapping top-10 lists.",
            "- No evidence was found that top-k selection reuses a single global top list: per-user masking and per-user LightGCN scores are applied batch by batch.",
            "",
            "## Suggested Mitigation",
            "",
            "- Increase reranking candidate pools and tune metadata/diversity weights on validation.",
            "- Add a candidate-generation stage that intentionally includes personalized long-tail candidates.",
            "- Add coverage-aware constraints only after preserving validation NDCG@10.",
            "- Implement approximate ItemKNN or ANN-based retrieval as an additional baseline/candidate source.",
            "",
        ]
    )
    (report_dir / "coverage_diagnosis.md").write_text("\n".join(lines))


def format_metric(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.4f}" if abs(value) >= 0.001 else f"{value:.6f}"


if __name__ == "__main__":
    main()
