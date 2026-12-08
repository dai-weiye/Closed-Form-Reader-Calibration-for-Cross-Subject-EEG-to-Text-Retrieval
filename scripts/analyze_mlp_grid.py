"""Summarize the validation MLP grid and evaluate a chosen config on test."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refresh_fullbank_tables import load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GRID = ROOT / "results" / "modelclass_grid"


def tags(split: str) -> list[str]:
    return sorted(p.stem for p in (GRID / split / "fold0").glob("*.json"))


def rows(split: str) -> list[dict]:
    out = []
    for tag in tags(split):
        try:
            m = load(GRID / split, tag)
        except FileNotFoundError:
            continue
        out.append({
            "tag": tag,
            "B1": m["B1"], "R1": m["R1"], "AUC": m["AUC"], "W4": m["W4"],
            "nwin": m["nwin"], "gap": m["R1"] - m["shR1"],
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", default="", help="tag to evaluate on test")
    args = parser.parse_args()
    val = rows("val")
    if not val:
        raise SystemExit("no validation dumps")
    for key in ("AUC", "R1"):
        best = max(val, key=lambda r: r[key])
        print(f"best val {key}: {best['tag']} R1={best['R1']:.2f} "
              f"AUC={best['AUC']:.3f} W4={best['W4']:.1f} B1={best['B1']:.2f}")
    print("\nall validation configs (sorted by AUC):")
    for r in sorted(val, key=lambda r: -r["AUC"]):
        print(f"{r['tag']:28s} B1={r['B1']:6.2f} R1={r['R1']:6.2f} "
              f"gap={r['gap']:+5.2f} AUC={r['AUC']:.3f} W4={r['W4']:4.1f} "
              f"n={r['nwin']}")
    if args.test:
        m = load(GRID / "test", args.test)
        print(f"\ntest {args.test}: B1={m['B1']:.2f} R1={m['R1']:.2f} "
              f"gap={m['R1'] - m['shR1']:+.2f} AUC={m['AUC']:.3f} "
              f"W4={m['W4']:.1f} n={m['nwin']}/12")


if __name__ == "__main__":
    main()
