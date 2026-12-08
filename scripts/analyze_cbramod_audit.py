"""Paired-donor audit of the frozen CBraMod word map (and the ridge control)."""
from __future__ import annotations

import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "cbramod_audit"
OUT = ROOT / "results" / "final_tables"

TAGS = {
    "CBR_GLOBAL": "CBraMod/global",
    "CBR_LEN": "CBraMod/length",
    "CBR_DUR": "CBraMod/reading-time",
    "RIDGE_GLOBAL": "ridge/global",
    "RIDGE_LEN": "ridge/length",
    "RIDGE_DUR": "ridge/reading-time",
}


def summarize(files):
    r1, conc, wins, r1p = [], [], [], 0
    per_reader = defaultdict(list)
    for path in files:
        d = json.load(open(path))
        key = [k for k in d if k.endswith("_real")][0][:-5]
        real, shuf = d[key + "_real"], d[key + "_shuf"]
        r1.append(100.0 * (real["rouge1_f"] - shuf["rouge1_f"]))
        r1p += int(real["rouge1_f"] > shuf["rouge1_f"])
        a = np.asarray(real["sem_cos_rows"], float)
        b = np.asarray(shuf["sem_cos_rows"], float)
        conc.append(float(((a - b > 0).sum() + 0.5 * ((a - b) == 0).sum())
                          / len(a)))
        for subj, va, vb in zip(real["row_subjects"], a, b):
            per_reader[subj].append(va - vb)
    readers = sum(1 for v in per_reader.values() if np.mean(v) > 0)
    return dict(gap=round(float(np.mean(r1)), 3),
                sd=round(float(np.std(r1, ddof=1)), 3),
                folds_pos=r1p, folds=len(files),
                conc=round(float(np.mean(conc)), 4),
                readers=f"{readers}/{len(per_reader)}")


def main() -> None:
    rows = []
    for tag in TAGS:
        files = sorted(glob.glob(str(BASE / tag / "fold*.json")))
        if not files:
            continue
        m = summarize(files)
        rows.append(dict(tag=TAGS[tag], **m))
    print(f"{'setting':22s} {'gap':>7s} {'foldSD':>7s} {'pos':>6s} "
          f"{'conc':>6s} {'readers':>9s}")
    for r in rows:
        print(f"{r['tag']:22s} {r['gap']:+7.3f} {r['sd']:7.3f} "
              f"{r['folds_pos']}/{r['folds']} {r['conc']:6.3f} "
              f"{r['readers']:>9s}")
    if rows:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "T45_cbramod_audit.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
