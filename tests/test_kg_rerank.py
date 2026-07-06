import numpy as np
import pandas as pd

from hybrid_movie_rec.kg_rerank import KGRerankConfig, KnowledgeGraphReranker


class DummyModel:
    name = "dummy"

    def rank(self, user_id, candidate_item_ids):
        return list(candidate_item_ids)

    def score(self, user_id, candidate_item_ids):
        return np.array([1.0, 0.9, 0.8][: len(candidate_item_ids)], dtype=np.float32)


def test_kg_reranker_preserves_candidates() -> None:
    item_features = pd.DataFrame(
        {
            "item_id": [1, 2, 3],
            "title": ["a", "b", "c"],
            "unknown": [0, 0, 0],
            "action": [1, 1, 0],
            "adventure": [0, 0, 0],
            "animation": [0, 0, 0],
            "children": [0, 0, 0],
            "comedy": [0, 0, 1],
            "crime": [0, 0, 0],
            "documentary": [0, 0, 0],
            "drama": [0, 0, 0],
            "fantasy": [0, 0, 0],
            "film_noir": [0, 0, 0],
            "horror": [0, 0, 0],
            "musical": [0, 0, 0],
            "mystery": [0, 0, 0],
            "romance": [0, 0, 0],
            "sci_fi": [0, 0, 0],
            "thriller": [0, 0, 0],
            "war": [0, 0, 0],
            "western": [0, 0, 0],
        }
    )
    train = pd.DataFrame({"user_id": [10], "item_id": [1]})
    reranker = KnowledgeGraphReranker(
        DummyModel(),
        KGRerankConfig(alpha=0.7, beta=0.2, diversity_weight=0.1, candidate_multiplier=2),
    )
    reranker.fit(train, item_features)
    ranked = reranker.rank(10, [1, 2, 3])
    assert set(ranked) == {1, 2, 3}
