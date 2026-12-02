#!/usr/bin/env python3
"""Paired AUC / N-way diagnostics from calib_decode JSON dumps.

Each dump contains a ``*_real`` panel and a ``*_shuf`` panel with per-row
semantic cosines and subject IDs. The script computes, per reader, the
probability that a true pairing outscores a donor pairing (AUC) and forced-
choice accuracy against N-1 donors (default 4-way, chance 25%), then reports
subject-bootstrap intervals and sign counts.

Usage:
  python scripts/pairing_eval.py \
    --glob "outputs/anchor_recipe/fold*/calib_decode_test_*_final.json" \
    --out results/json/pairing_final.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np


def fold_key(path: str) -> int:
    m = re.search(r"fold(\d+)", path)
    return int(m.group(1)) if m else 0


def load_rows(pattern: str) -> dict[str, list[tuple[float, float]]]:
    rows: dict[str, list[tuple[float, float]]] = {}
    for path in sorted(glob.glob(pattern), key=fold_key):
        data = json.load(open(path))
        keys = [k[:-5] for k in data if k.endswith("_real")]
        if not keys:
            continue
        key = keys[0]
        real, shuf = data[key + "_real"], data[key + "_shuf"]
        subjects = real.get("row_subjects") or [str(Path(path).parent.name)] * len(
            real["sem_cos_rows"]
        )
        for x, y, subject in zip(real["sem_cos_rows"], shuf["sem_cos_rows"], subjects):
            rows.setdefault(str(subject), []).append((float(x), float(y)))
    return rows


def auc(real: np.ndarray, shuf: np.ndarray) -> float:
    return float((real[:, None] > shuf[None, :]).mean())


def nway(real: np.ndarray, shuf: np.ndarray, n: int = 4, draws: int = 200,
         seed: int = 0) -> float | None:
    if len(real) <= n:
        return None
    rng = np.random.RandomState(seed)
    acc = []
    for _ in range(draws):
        perm = rng.permutation(len(real))
        hits = []
        for i in range(len(real)):
            donors = [perm[(i + k) % len(real)] for k in range(1, n)]
            hits.append(real[i] > shuf[donors].max())
        acc.append(np.mean(hits))
    return 100.0 * float(np.mean(acc))


def bootstrap(values: np.ndarray, draws: int = 10000, seed: int = 0) -> dict:
    rng = np.random.RandomState(seed)
    means = [values[rng.randint(0, len(values), len(values))].mean()
             for _ in range(draws)]
    return {
        "mean": round(float(values.mean()), 4),
        "ci": [round(float(np.percentile(means, 2.5)), 4),
               round(float(np.percentile(means, 97.5)), 4)],
    }


def summarize(rows: dict[str, list[tuple[float, float]]], n: int, draws: int,
              boot_draws: int, seed: int) -> dict:
    per = {}
    for subject, pairs in sorted(rows.items()):
        real = np.array([x for x, _ in pairs], dtype=float)
        shuf = np.array([y for _, y in pairs], dtype=float)
        nw = nway(real, shuf, n, draws, seed)
        per[subject] = {
            "n": len(pairs),
            "auc": round(auc(real, shuf), 4),
            "nway": round(nw, 2) if nw is not None else None,
        }
    aucs = np.array([v["auc"] for v in per.values()])
    nways = np.array([v["nway"] for v in per.values() if v["nway"] is not None])
    return {
        "n_subjects": len(per),
        "auc": bootstrap(aucs, boot_draws, seed),
        "nway": bootstrap(nways, boot_draws, seed) if len(nways) else None,
        "chance_nway": round(100.0 / n, 2),
        "readers_auc_above_chance": int((aucs > 0.5).sum()),
        "readers_nway_above_chance": int((nways > 100.0 / n).sum()),
        "per_subject": per,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--glob", required=True)
    parser.add_argument("--baseline-glob", default=None)
    parser.add_argument("--nway", type=int, default=4)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rows = load_rows(args.glob)
    result = {"config": summarize(rows, args.nway, args.draws, args.bootstrap, args.seed)}
    if args.baseline_glob:
        base_rows = load_rows(args.baseline_glob)
        base = summarize(base_rows, args.nway, args.draws, args.bootstrap, args.seed)
        shared = sorted(set(result["config"]["per_subject"]) & set(base["per_subject"]))
        d_auc = np.array([result["config"]["per_subject"][s]["auc"]
                          - base["per_subject"][s]["auc"] for s in shared])
        d_nway = np.array([result["config"]["per_subject"][s]["nway"]
                           - base["per_subject"][s]["nway"] for s in shared])
        result["baseline"] = base
        result["delta"] = {
            "subjects": shared,
            "auc": bootstrap(d_auc, args.bootstrap, args.seed),
            "nway": bootstrap(d_nway, args.bootstrap, args.seed),
            "auc_positive": int((d_auc > 0).sum()),
            "nway_positive": int((d_nway > 0).sum()),
        }

    text = json.dumps(result, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"[dump] {out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
