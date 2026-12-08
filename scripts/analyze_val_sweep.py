"""Summarize validation-time weight sweep: R-1F versus concordance."""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SWEEP = ROOT / "results" / "val_sweep"
OUT = ROOT / "results" / "final_tables"


def score(files: list[str]) -> dict:
    r1, conc, gaps = [], [], []
    for path in files:
        d = json.load(open(path))
        key = [k for k in d if k.endswith("_real")][0][:-5]
        r, s = d[key + "_real"], d[key + "_shuf"]
        r1.append(100.0 * r["rouge1_f"])
        a = np.asarray(r["sem_cos_rows"], float)
        b = np.asarray(s["sem_cos_rows"], float)
        conc.append(float(((a - b > 0).sum() + 0.5 * ((a - b) == 0).sum())
                          / len(a)))
        gaps.append(100.0 * (r["rouge1_f"] - s["rouge1_f"]))
    return {"R1": float(np.mean(r1)), "conc": float(np.mean(conc)),
            "gap": float(np.mean(gaps)), "pos": int((np.array(gaps) > 0).sum())}


SETTINGS = {
    "WVDEF": "default", "WVBETA07": "beta=.70", "WVBETA095": "beta=.95",
    "WVOMEGA00": "order=0", "WVOMEGA06": "order=.6",
    "WVLAM045": "lambda=.45", "WVLAM09": "lambda=.9",
    "WVALPHA00": "alpha=0", "WVALPHA025": "alpha=.25",
    "WVALPHA075": "alpha=.75",
}

rows = []
for tag in sorted(p.name for p in SWEEP.iterdir() if p.is_dir()):
    files = sorted(glob.glob(str(SWEEP / tag / "fold*.json")))
    if len(files) != 6:
        print(f"{tag}: only {len(files)} folds")
        continue
    m = score(files)
    rows.append(dict(tag=tag, setting=SETTINGS.get(tag, tag),
                     R1F=round(m["R1"], 3),
                     concordance=round(m["conc"], 4),
                     gap=round(m["gap"], 3), positive=m["pos"], folds=6))

print(f"{'tag':12s} {'R1F':>6s} {'conc':>6s} {'gap':>6s} pos")
for r in rows:
    print(f"{r['tag']:12s} {r['R1F']:6.2f} {r['concordance']:6.3f} "
          f"{r['gap']:+6.2f} {r['positive']}/6")

if rows:
    best_r1 = max(rows, key=lambda x: x["R1F"])
    best_c = max(rows, key=lambda x: x["concordance"])
    print("best validation R-1F:", best_r1["tag"])
    print("best validation concordance:", best_c["tag"])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "T44_validation_selection.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
