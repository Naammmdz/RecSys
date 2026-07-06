from __future__ import annotations

import math


def hit_rate_at_k(ranked_items: list[int], target_item: int, k: int) -> float:
    return float(target_item in ranked_items[:k])


def ndcg_at_k(ranked_items: list[int], target_item: int, k: int) -> float:
    for rank, item_id in enumerate(ranked_items[:k], start=1):
        if item_id == target_item:
            return 1.0 / math.log2(rank + 1)
    return 0.0


def precision_at_k(ranked_items: list[int], target_item: int, k: int) -> float:
    return hit_rate_at_k(ranked_items, target_item, k) / k


def recall_at_k(ranked_items: list[int], target_item: int, k: int) -> float:
    return hit_rate_at_k(ranked_items, target_item, k)


def map_at_k(ranked_items: list[int], target_item: int, k: int) -> float:
    for rank, item_id in enumerate(ranked_items[:k], start=1):
        if item_id == target_item:
            return 1.0 / rank
    return 0.0


def coverage_at_k(rows: list[tuple[list[int], int]], k: int, catalog_size: int) -> float:
    recommended = set()
    for ranked_items, _ in rows:
        recommended.update(ranked_items[:k])
    return float(len(recommended) / max(catalog_size, 1))


def novelty_at_k(
    rows: list[tuple[list[int], int]],
    popularity_by_item: dict[int, float],
    k: int,
) -> float:
    total = 0.0
    count = 0
    max_popularity = max(popularity_by_item.values(), default=1.0)
    for ranked_items, _ in rows:
        for item_id in ranked_items[:k]:
            popularity = popularity_by_item.get(item_id, 0.0)
            total += 1.0 - (popularity / max(max_popularity, 1.0))
            count += 1
    return float(total / max(count, 1))


def intra_list_diversity_at_k(
    rows: list[tuple[list[int], int]],
    genre_by_item: dict[int, set[str]],
    k: int,
) -> float:
    values = []
    for ranked_items, _ in rows:
        items = ranked_items[:k]
        if len(items) < 2:
            continue
        distances = []
        for left_index in range(len(items)):
            for right_index in range(left_index + 1, len(items)):
                left = genre_by_item.get(items[left_index], set())
                right = genre_by_item.get(items[right_index], set())
                union = left | right
                similarity = len(left & right) / len(union) if union else 0.0
                distances.append(1.0 - similarity)
        if distances:
            values.append(sum(distances) / len(distances))
    return float(sum(values) / len(values)) if values else 0.0


def evaluate_rankings(
    rows: list[tuple[list[int], int]],
    k: int,
    catalog_size: int | None = None,
    popularity_by_item: dict[int, float] | None = None,
    genre_by_item: dict[int, set[str]] | None = None,
) -> dict[str, float]:
    if not rows:
        raise ValueError("No ranking rows were provided.")
    metrics = {
        f"hr@{k}": 0.0,
        f"ndcg@{k}": 0.0,
        f"precision@{k}": 0.0,
        f"recall@{k}": 0.0,
        f"map@{k}": 0.0,
    }
    for ranked_items, target_item in rows:
        metrics[f"hr@{k}"] += hit_rate_at_k(ranked_items, target_item, k)
        metrics[f"ndcg@{k}"] += ndcg_at_k(ranked_items, target_item, k)
        metrics[f"precision@{k}"] += precision_at_k(ranked_items, target_item, k)
        metrics[f"recall@{k}"] += recall_at_k(ranked_items, target_item, k)
        metrics[f"map@{k}"] += map_at_k(ranked_items, target_item, k)
    result = {name: value / len(rows) for name, value in metrics.items()}
    if catalog_size is not None:
        result[f"coverage@{k}"] = coverage_at_k(rows, k, catalog_size)
    if popularity_by_item is not None:
        result[f"novelty@{k}"] = novelty_at_k(rows, popularity_by_item, k)
    if genre_by_item is not None:
        result[f"intra_list_diversity@{k}"] = intra_list_diversity_at_k(rows, genre_by_item, k)
    return result
