"""Patch TBD Gowalla cells in drafts/paper.tex from zoo JSON, then copy artifacts."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ZOO = ROOT / "results" / "model_zoo_benchmark_results.json"
DRAFT = REPO / "paper_orchestra_workspace_v2" / "drafts" / "paper.tex"
FIG_SRC = REPO / "reports" / "paper" / "figures"
FIG_DST = REPO / "paper_orchestra_workspace_v2" / "figures"


def metric(runs: dict, model: str, dataset: str, key: str) -> float | None:
    entry = runs.get(f"{model}::{dataset}::seed42")
    if not entry or "result" not in entry:
        return None
    return float(entry["result"]["test_result"][key])


def main() -> None:
    runs = json.loads(ZOO.read_text(encoding="utf-8"))["runs"]
    models = ["Pop", "BPR", "ItemKNN", "LightGCN", "NGCF", "SGL", "NCL"]
    cells = []
    for model in models:
        row = [model]
        for ds in ["ml-1m", "amazon-beauty", "gowalla"]:
            r = metric(runs, model, ds, "recall@20")
            n = metric(runs, model, ds, "ndcg@20")
            if r is None or n is None:
                row.extend(["TBD", "TBD"])
            else:
                row.extend([f"{r:.4f}", f"{n:.4f}"])
        cells.append(row)

    # Rebuild Gowalla columns in tab:cross by rewriting the whole table body.
    tex = DRAFT.read_text(encoding="utf-8")
    body_lines = []
    for row in cells:
        # Normal string: " \\\\" -> two backslash chars in the .tex file (LaTeX \\).
        body_lines.append(" & ".join(row) + " \\\\")
    new_body = "\n".join(body_lines)
    pattern = (
        r"(Amazon Beauty\} & \\multicolumn\{2\}\{c\}\{Gowalla\} \\\\\n"
        r"\\cmidrule\(lr\)\{2-3\}\\cmidrule\(lr\)\{4-5\}\\cmidrule\(lr\)\{6-7\}\n"
        r"Model & R@20 & N@20 & R@20 & N@20 & R@20 & N@20 \\\\\n"
        r"\\midrule\n)(.*?)(\\bottomrule)"
    )
    replacement = r"\1" + new_body + "\n" + r"\3"
    updated, n = re.subn(pattern, replacement, tex, count=1, flags=re.S)
    if n != 1:
        raise SystemExit("failed to patch tab:cross body")
    DRAFT.write_text(updated, encoding="utf-8")
    print(f"patched {DRAFT}")

    FIG_DST.mkdir(parents=True, exist_ok=True)
    if FIG_SRC.exists():
        for path in FIG_SRC.glob("*"):
            shutil.copy2(path, FIG_DST / path.name)
        print(f"copied figures to {FIG_DST}")


if __name__ == "__main__":
    main()
