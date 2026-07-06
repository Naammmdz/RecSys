from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / ".tools" / "py312"
if TOOLS.exists() and str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hybrid_movie_rec.pipeline import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "latest")
    args = parser.parse_args()
    payload = run_experiment(args.config, args.output)
    print(f"Wrote metrics for {len(payload['metrics'])} models to {args.output}")


if __name__ == "__main__":
    main()
