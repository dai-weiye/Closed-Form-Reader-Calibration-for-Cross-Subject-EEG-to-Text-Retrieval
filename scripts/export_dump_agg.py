"""Aggregate full-precision metrics from decode dumps for named suffixes."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

METRICS = ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge1_f", "rouge1_f_nostem", "wer"]


def collect(root: str, split: str, suffix: str) -> dict:
    files = sorted(glob.glob(str(Path(root) / f"fold*/calib_decode_{split}{suffix}.json")))
    if not files:
        return {}
    real, shuf = [], []
    for path in files:
        d = json.load(open(path))
        key = next(k for k in d if k.endswith("_real") and "preds" in d[k])
        real.append(d[key])
        shuf.append(d[key.replace("_real", "_shuf")])
    out = {"folds": len(files), "mean": {}, "std": {}, "mean_shuf": {}, "std_shuf": {}}
    for m in METRICS:
        vals = np.array([100.0 * r[m] for r in real])
        sh = np.array([100.0 * r[m] for r in shuf])
        out["mean"][m] = float(vals.mean())
        out["std"][m] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out["mean_shuf"][m] = float(sh.mean())
        out["std_shuf"][m] = float(sh.std(ddof=1)) if len(sh) > 1 else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/anchor_recipe")
    ap.add_argument("--split", default="test")
    ap.add_argument("--suffixes", required=True, help="comma-separated suffix list")
    ap.add_argument("--out", default="outputs/dump_agg.json")
    args = ap.parse_args()
    result = {}
    for suffix in args.suffixes.split(","):
        suffix = suffix.strip()
        agg = collect(args.root, args.split, suffix)
        if agg:
            result[suffix] = agg
            print(f"{suffix}: folds={agg['folds']} B1={agg['mean']['bleu_1']:.2f} "
                  f"R1F={agg['mean']['rouge1_f']:.2f} shuf={agg['mean_shuf']['rouge1_f']:.2f}")
        else:
            print(f"{suffix}: MISSING")
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"[dump] {args.out}")


if __name__ == "__main__":
    main()
