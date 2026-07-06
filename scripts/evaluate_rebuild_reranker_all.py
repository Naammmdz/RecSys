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
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
for path in (SCRIPTS, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_ml32m_scale import MetricAccumulator, add_batch, apply_seen_mask, build_attribute_cache, evidence_components, topn  # noqa: E402
from hybrid_movie_rec.data import build_seen_items, load_dataset  # noqa: E402
from tune_ml32m_reranker import popularity_scores, rank_from_components  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--tuning-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "metrics" / "ml32m_rebuild_best_reranker.json")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--model-name", default="lightgcn_rebuild_tuned_metadata_reranker")
    args = parser.parse_args()

    project_config = json.loads(args.config.read_text())
    dataset = load_dataset(project_config)
    k = int(project_config["evaluation"]["k"])
    tuning = json.loads(args.tuning_json.read_text())
    params = tuning["best"]["params"]
    summary_path = args.experiment_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    user_embeddings = np.load(args.experiment_dir / "best_user_embeddings.npy").astype(np.float32)
    item_embeddings = np.load(args.experiment_dir / "best_movie_embeddings.npy").astype(np.float32)
    attributes = build_attribute_cache(dataset.train, dataset.item_features, len(dataset.user_ids), len(dataset.item_ids))
    popularity = popularity_scores(dataset.train, len(dataset.item_ids))
    seen_test = build_seen_items(pd.concat([dataset.train, dataset.val], ignore_index=True))

    rows = dataset.test.reset_index(drop=True)
    users = rows["user_id"].to_numpy(dtype=np.int64)
    targets = rows["item_id"].to_numpy(dtype=np.int64)
    accumulator = MetricAccumulator(k, len(dataset.item_ids), popularity, attributes.item_genres)
    pool = int(params["candidate_pool"])
    start_time = time.perf_counter()
    for start in range(0, len(rows), args.batch_size):
        stop = min(start + args.batch_size, len(rows))
        batch_users = users[start:stop]
        batch_targets = targets[start:stop]
        scores = user_embeddings[batch_users] @ item_embeddings.T
        apply_seen_mask(scores, batch_users, batch_targets, seen_test)
        candidates = topn(scores, pool)
        base_scores = np.take_along_axis(scores, candidates, axis=1)
        genre, tag, year = evidence_components(candidates, batch_users, attributes)
        ranked = rank_from_components(candidates, base_scores, genre, tag, year, params, attributes, k)
        add_batch(accumulator, ranked, batch_targets)
        if stop == len(rows) or stop % 5120 == 0:
            print(f"evaluated rebuild reranker {stop}/{len(rows)}", flush=True)

    payload = {
        "model": args.model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": str(args.experiment_dir),
        "checkpoint": str(args.experiment_dir / "checkpoints" / "best_model.pt"),
        "checkpoint_epoch": summary.get("best_epoch"),
        "lightgcn_validation_ndcg@10": summary.get("best_validation_ndcg"),
        "reranker_validation_metrics": tuning["best"]["metrics"],
        "num_users": int(len(rows)),
        "full_catalog": True,
        "split_protocol": "temporal leave-two-out",
        "params": params,
        "metrics": accumulator.result(),
        "seconds": time.perf_counter() - start_time,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
