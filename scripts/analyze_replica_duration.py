"""Pool the reading-time-matched trial-EEG control across manifests."""
from __future__ import annotations

import glob
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def fold_gap(path: str) -> tuple[float, float]:
    d = json.load(open(path))
    key = [k for k in d if k.endswith("_real")][0][:-5]
    r, s = d[key + "_real"], d[key + "_shuf"]
    gap = 100.0 * (r["rouge1_f"] - s["rouge1_f"])
    a = np.asarray(r["sem_cos_rows"], float)
    b = np.asarray(s["sem_cos_rows"], float)
    conc = float(((a - b > 0).sum() + 0.5 * ((a - b) == 0).sum()) / len(a))
    return gap, conc


def exact_p(g: np.ndarray) -> float:
    n = len(g)
    m = g.mean()
    c = sum(1 for s in product([1, -1], repeat=n)
            if abs(np.dot(s, g) / n) >= abs(m) - 1e-12)
    return c / 2 ** n


groups = {
    "312": sorted(glob.glob(str(ROOT / "results/final_fullbank/zuco1/fold*/A0DUR.json"))),
    "777": sorted(glob.glob(str(ROOT / "results/artifact_controls/replica_dur/split777/fold*.json"))),
    "2027": sorted(glob.glob(str(ROOT / "results/artifact_controls/replica_dur/split2027/fold*.json"))),
}
all_gaps = []
for name, files in groups.items():
    gaps, concs = zip(*(fold_gap(f) for f in files)) if files else ((), ())
    print(name, len(files), "gaps", [round(x, 2) for x in gaps],
          "mean", round(float(np.mean(gaps)), 2) if gaps else None,
          "pos", int((np.array(gaps) > 0).sum()) if gaps else 0,
          "conc", round(float(np.mean(concs)), 3) if concs else None)
    all_gaps.extend(gaps)

two = []
for name in ("777", "2027"):
    two.extend(fold_gap(f)[0] for f in groups[name])
if two:
    a = np.array(two)
    print("two-manifest", len(a), "mean", round(float(a.mean()), 2),
          "pos", int((a > 0).sum()), "p", exact_p(a))
if all_gaps:
    a = np.array(all_gaps)
    print("pooled", len(a), "mean", round(float(a.mean()), 2),
          "pos", int((a > 0).sum()), "p", exact_p(a))
