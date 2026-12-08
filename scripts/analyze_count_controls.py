"""Summarize the retained-word-count controls (trial-EEG endpoint)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_master_controls import stats, strict  # noqa: E402

TAGS = {
    "A0N_GLOBAL": "global shuffle, donor count",
    "A0X_GLOBAL": "global shuffle, crossed count",
    "A0R_DUR": "reading-time shuffle, independently shuffled count",
}


def main() -> None:
    rows = []
    for tag, label in TAGS.items():
        s = stats(tag)
        row = {"tag": tag, "control": label,
               "gap": round(s["gap"], 3), "auc": round(s["auc"], 3),
               "readers": s["n"], "n_readers": s["readers"],
               "strict_gap": "", "strict_auc": "", "strict_readers": ""}
        st = strict(tag) if tag.endswith("_DUR") else None
        if st:
            row.update({"strict_gap": round(st["gap"], 3),
                        "strict_auc": round(st["auc"], 3),
                        "strict_readers": st["n"]})
        rows.append(row)
        print(row)
    out = ROOT / "results/final_tables/T40_count_controls.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
