from hybrid_movie_rec.metrics import evaluate_rankings, ndcg_at_k


def test_ndcg_at_k_uses_rank_position() -> None:
    assert ndcg_at_k([5, 7, 9], target_item=5, k=3) == 1.0
    assert round(ndcg_at_k([5, 7, 9], target_item=7, k=3), 4) == 0.6309
    assert ndcg_at_k([5, 7, 9], target_item=11, k=3) == 0.0


def test_evaluate_rankings_averages_rows() -> None:
    metrics = evaluate_rankings([([1, 2, 3], 1), ([1, 2, 3], 4)], k=3)
    assert metrics["hr@3"] == 0.5
    assert metrics["recall@3"] == 0.5
    assert round(metrics["precision@3"], 4) == 0.1667
