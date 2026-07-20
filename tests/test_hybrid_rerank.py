"""Unit tests for hybrid metadata-graph rerank helpers (no RecBole train)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "recbole_lightgcn"))

from run_hybrid_rerank import (  # noqa: E402
    diversity_gain,
    genre_evidence,
    ndcg_at_k,
    normalize,
    recall_at_k,
    rerank_candidates,
)


def test_normalize_scales_to_unit_interval() -> None:
    values = np.array([1.0, 3.0, 5.0])
    scaled = normalize(values)
    assert scaled[0] == 0.0
    assert scaled[-1] == 1.0


def test_genre_evidence_rewards_overlap() -> None:
    user = {"action", "comedy", "drama"}
    item = {"action", "comedy"}
    assert genre_evidence(user, item) > 0
    assert genre_evidence(user, set()) == 0.0


def test_diversity_gain_prefers_new_genres() -> None:
    selected = [{"action"}]
    assert diversity_gain({"comedy"}, selected) > diversity_gain({"action"}, selected)


def test_rerank_candidates_promotes_genre_match() -> None:
    candidates = ["a", "b", "c", "d"]
    # LightGCN slightly prefers a, but b matches user genres strongly.
    scores = np.array([0.55, 0.50, 0.15, 0.10])
    genres = {
        "a": {"horror"},
        "b": {"action", "comedy"},
        "c": {"documentary"},
        "d": {"western"},
    }
    ranked = rerank_candidates(
        candidates,
        scores,
        user_genres={"action", "comedy"},
        genres_by_item=genres,
        alpha=0.3,
        beta=0.6,
        diversity=0.1,
        top_k=3,
    )
    assert ranked[0] == "b"
    assert set(ranked) <= set(candidates)


def test_ranking_metrics() -> None:
    ranked = ["x", "y", "z"]
    relevant = {"y"}
    assert recall_at_k(ranked, relevant, 3) == 1.0
    assert ndcg_at_k(ranked, relevant, 3) == 1.0 / math.log2(3)
    assert recall_at_k(ranked, set(), 3) == 0.0
