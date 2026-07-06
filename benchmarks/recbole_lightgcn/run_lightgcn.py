from __future__ import annotations

import json
from pathlib import Path

from recbole.quick_start import run_recbole


ROOT = Path(__file__).resolve().parent


def main() -> None:
    result = run_recbole(
        model="LightGCN",
        dataset="ml-100k-positive",
        config_file_list=[str(ROOT / "lightgcn_common.yaml")],
        config_dict={
            "data_path": str(ROOT / "data" / "recbole"),
            "checkpoint_dir": str(ROOT / "saved"),
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "TIME_FIELD": "timestamp",
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
        },
    )
    output = ROOT / "recbole_lightgcn_ml100k_result.json"
    output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"wrote {output}")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
