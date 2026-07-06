from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hybrid_movie_rec.data import GENRE_COLUMNS, build_seen_items
from hybrid_movie_rec.models import Recommender


ATTRIBUTE_WEIGHTS = {
    "genre": 0.4,
    "tag": 0.2,
    "year": 0.1,
}


@dataclass(frozen=True, init=False)
class GraphRerankConfig:
    lightgcn_weight: float
    graph_weight: float
    diversity_weight: float
    candidate_multiplier: int
    mode: str = "weighted_evidence_diversity"

    def __init__(
        self,
        lightgcn_weight: float | None = None,
        graph_weight: float | None = None,
        diversity_weight: float = 0.1,
        candidate_multiplier: int = 10,
        mode: str = "weighted_evidence_diversity",
        alpha: float | None = None,
        beta: float | None = None,
    ) -> None:
        object.__setattr__(self, "lightgcn_weight", float(lightgcn_weight if lightgcn_weight is not None else alpha))
        object.__setattr__(self, "graph_weight", float(graph_weight if graph_weight is not None else beta))
        object.__setattr__(self, "diversity_weight", float(diversity_weight))
        object.__setattr__(self, "candidate_multiplier", int(candidate_multiplier))
        object.__setattr__(self, "mode", mode)


class MetadataGraphReranker:
    name = "lightgcn_metadata_graph_evidence_diversity"

    def __init__(self, base_model: Recommender, config: GraphRerankConfig) -> None:
        self.base_model = base_model
        self.config = config
        if self.config.mode == "genre_evidence":
            self.name = "lightgcn_genre_evidence"
        elif self.config.mode == "tag_evidence":
            self.name = "lightgcn_tag_evidence"
        elif self.config.mode == "weighted_evidence":
            self.name = "lightgcn_weighted_graph_evidence"

    def fit(self, train: pd.DataFrame, item_features: pd.DataFrame) -> None:
        self.train = train
        self.seen_items = build_seen_items(train)
        self.item_attributes = build_item_attributes(item_features)
        self.user_attributes: dict[int, dict[str, set[str]]] = {}
        for user_id, item_ids in self.seen_items.items():
            merged: dict[str, set[str]] = {"genre": set(), "tag": set(), "year": set()}
            for item_id in item_ids:
                for attr_type, values in self.item_attributes.get(item_id, {}).items():
                    merged.setdefault(attr_type, set()).update(values)
            self.user_attributes[user_id] = merged

    def rank(self, user_id: int, candidate_item_ids: list[int]) -> list[int]:
        candidate_limit = min(len(candidate_item_ids), self.config.candidate_multiplier * 10)
        base_ranked = self.base_model.rank(user_id, candidate_item_ids)[:candidate_limit]
        base_scores = normalize(self.base_model.score(user_id, base_ranked))
        user_attributes = self.user_attributes.get(user_id, {})
        evidence_scores = np.array(
            [self.graph_evidence_score(item_id, user_attributes) for item_id in base_ranked],
            dtype=np.float32,
        )
        evidence_scores = normalize(evidence_scores)

        if self.config.mode in {"genre_evidence", "weighted_evidence"}:
            final = (
                self.config.lightgcn_weight * base_scores
                + self.config.graph_weight * evidence_scores
            )
            return [base_ranked[index] for index in np.argsort(-final, kind="stable")]

        return self.diversity_aware_rank(base_ranked, base_scores, evidence_scores)

    def graph_evidence_score(self, candidate_item_id: int, user_attributes: dict[str, set[str]]) -> float:
        candidate_attrs = self.item_attributes.get(candidate_item_id, {})
        raw_score = 0.0
        for attr_type, values in candidate_attrs.items():
            if self.config.mode == "genre_evidence" and attr_type != "genre":
                continue
            if self.config.mode == "tag_evidence" and attr_type != "tag":
                continue
            for value in values:
                if value in user_attributes.get(attr_type, set()):
                    raw_score += ATTRIBUTE_WEIGHTS.get(attr_type, 0.0)
        return float(max(0.0, min(raw_score, 1.0)))

    def diversity_aware_rank(
        self,
        candidate_ids: list[int],
        base_scores: np.ndarray,
        evidence_scores: np.ndarray,
    ) -> list[int]:
        remaining = list(range(len(candidate_ids)))
        selected_positions: list[int] = []
        while remaining:
            best_position = remaining[0]
            best_score = -1e9
            for position in remaining:
                diversity_score = self.diversity_gain(candidate_ids[position], selected_positions, candidate_ids)
                score = (
                    self.config.lightgcn_weight * base_scores[position]
                    + self.config.graph_weight * evidence_scores[position]
                    + self.config.diversity_weight * diversity_score
                )
                if score > best_score:
                    best_score = score
                    best_position = position
            selected_positions.append(best_position)
            remaining.remove(best_position)
        return [candidate_ids[position] for position in selected_positions]

    def diversity_gain(self, item_id: int, selected_positions: list[int], candidate_ids: list[int]) -> float:
        if not selected_positions:
            return 1.0
        selected_items = [candidate_ids[position] for position in selected_positions]
        candidate_genres = self.item_attributes.get(item_id, {}).get("genre", set())
        distances = []
        for selected_item in selected_items:
            selected_genres = self.item_attributes.get(selected_item, {}).get("genre", set())
            union = candidate_genres | selected_genres
            similarity = len(candidate_genres & selected_genres) / len(union) if union else 0.0
            distances.append(1.0 - similarity)
        return float(np.mean(distances)) if distances else 1.0


def build_item_attributes(item_features: pd.DataFrame) -> dict[int, dict[str, set[str]]]:
    attributes: dict[int, dict[str, set[str]]] = {}
    for row in item_features.itertuples(index=False):
        item_id = int(row.item_id)
        genres = {
            genre
            for genre in GENRE_COLUMNS
            if int(getattr(row, genre)) == 1
        }
        year_values: set[str] = set()
        year = getattr(row, "year", np.nan)
        if not pd.isna(year):
            year_values.add(str(int(year)))
            year_values.add(str(int(year) // 10 * 10) + "s")
        tags = set()
        if hasattr(row, "tags"):
            tags = {tag for tag in str(getattr(row, "tags")).split("|") if tag}
        attributes[item_id] = {"genre": genres, "tag": tags, "year": year_values}
    return attributes


def genre_sets_by_item(item_features: pd.DataFrame) -> dict[int, set[str]]:
    return {
        item_id: attrs.get("genre", set())
        for item_id, attrs in build_item_attributes(item_features).items()
    }


def normalize(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values
    minimum = float(values.min())
    maximum = float(values.max())
    if maximum == minimum:
        return np.full_like(values, 0.5, dtype=np.float32)
    return (values - minimum) / (maximum - minimum)


KGRerankConfig = GraphRerankConfig
KnowledgeGraphReranker = MetadataGraphReranker
