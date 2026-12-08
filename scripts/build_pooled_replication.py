"""Pooled fold-level inference across the three six-fold manifests."""
from __future__ import annotations

import csv
import glob
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "final_tables"


def gaps(paths: list[str]) -> np.ndarray:
    out = []
    for path in paths:
        d = json.load(open(path))
        key = [k for k in d if k.endswith("_real")][0][:-5]
        r, s = d[key + "_real"], d[key + "_shuf"]
        out.append(100.0 * (r["rouge1_f"] - s["rouge1_f"]))
    return np.asarray(out, float)


def exact_p(g: np.ndarray) -> float:
    n = len(g)
    m = g.mean()
    c = sum(1 for s in product([1, -1], repeat=n)
            if abs(np.dot(s, g) / n) >= abs(m) - 1e-12)
    return c / 2 ** n


def summary(g: np.ndarray) -> dict:
    return {"folds": len(g), "mean_gap": round(float(g.mean()), 3),
            "positive": int((g > 0).sum()), "exact_p": exact_p(g)}


z1_len = sorted(glob.glob(str(ROOT / "results/final_fullbank/zuco1/fold*/PLEN.json")))
rep_len = []
for name in ("split777", "split2027"):
    rep_len += sorted(glob.glob(
        str(ROOT / f"results/final_fullbank/{name}/fold*/PSPL.json")))
z1_dur = sorted(glob.glob(str(ROOT / "results/final_fullbank/zuco1/fold*/A0DUR.json")))
rep_dur = []
for name in ("split777", "split2027"):
    rep_dur += sorted(glob.glob(
        str(ROOT / f"results/artifact_controls/replica_dur/{name}/fold*.json")))

rows = []
for contrast, main, rep in (
        ("fusion, length-matched", z1_len, rep_len),
        ("trial-EEG, reading-time-matched", z1_dur, rep_dur)):
    g_main, g_rep = gaps(main), gaps(rep)
    allg = np.concatenate([g_main, g_rep])
    s, sr = summary(allg), summary(g_rep)
    rows.append(dict(contrast=contrast, folds=s["folds"],
                     mean_gap=s["mean_gap"], positive=s["positive"],
                     exact_p=f"{s['exact_p']:.2e}",
                     rep_folds=sr["folds"], rep_mean_gap=sr["mean_gap"],
                     rep_positive=sr["positive"],
                     rep_exact_p=f"{sr['exact_p']:.2e}"))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "T43_pooled_replication.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for row in rows:
    print(row)
