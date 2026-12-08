"""Aggregate ChineseEEG audits into T48 and print LaTeX table rows."""
from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DONOR_ORDER = ("global", "len", "chars")
DONOR_NAME = {"len": "len", "chars": "chars", "global": "global"}


def summarize(d):
    out = {}
    for mode in DONOR_ORDER:
        files = sorted(glob.glob(f"{d}/{mode}_rows_f*.npz"))
        if not files:
            continue
        R = np.concatenate([np.load(f)["real_r1"] for f in files])
        S = np.concatenate([np.load(f)["shuf_r1"] for f in files])
        RS = np.concatenate([np.load(f)["real_sem"] for f in files])
        SS = np.concatenate([np.load(f)["shuf_sem"] for f in files])
        U = np.concatenate([np.load(f)["uid"].astype(str) for f in files])
        dd = R - S
        ds = RS - SS
        rows = list(csv.DictReader(open(f"{d}/{mode}.csv")))
        byu = defaultdict(list)
        for u, v in zip(U, dd):
            byu[u].append(v)
        pos = sum(1 for v in byu.values() if np.mean(v) > 0)
        out[mode] = dict(
            trials=len(dd), gap=float(dd.mean()), sd=float(dd.std(ddof=1)),
            folds_pos=sum(1 for r in rows if float(r["gap"]) > 0),
            folds=len(rows), conc=float((ds > 0).mean() + 0.5 * (ds == 0).mean()),
            subjects=pos, nsub=len(byu),
            p=float(stats.ttest_1samp(dd, 0).pvalue),
            p_sub=float(stats.binomtest(pos, len(byu), 0.5).pvalue),
            r1=float(np.mean([float(r["real_r1"]) for r in rows])),
            sem=float(np.mean([float(r["real_sem"]) for r in rows])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True,
                    help="label=dir, e.g. cbr=results/chineseeeg_audit_cbr")
    ap.add_argument("--out", default="results/final_tables/T48_chineseeeg_audit.csv")
    args = ap.parse_args()
    rows = []
    printed = []
    for spec in args.sets:
        label, d = spec.split("=", 1)
        m = summarize(d)
        if not m:
            continue
        r1 = np.mean([v["r1"] for v in m.values()])
        sem = np.mean([v["sem"] for v in m.values()])
        for mode in DONOR_ORDER:
            if mode not in m:
                continue
            v = m[mode]
            rows.append(dict(feature=label, donor=mode, gap=f"{v['gap']:+.3f}",
                             folds_pos=f"{v['folds_pos']}/{v['folds']}",
                             conc=round(v["conc"], 3), subjects=f"{v['subjects']}/{v['nsub']}",
                             p_trial=f"{v['p']:.1e}", real_r1=round(r1, 2),
                             real_sem=round(sem, 4)))
        cells = []
        for mode in ("global", "len", "chars"):
            if mode in m:
                cells.append(f"${m[mode]['gap']:+.2f}$({m[mode]['folds_pos']}/{m[mode]['folds']})")
        concs = [f"{m[mode]['conc']:.3f}" for mode in ("global", "len", "chars")] if m else []
        printed.append(f"{label:18s} & {r1:4.2f} & " + " & ".join(cells) + " & " + " & ".join(concs) + r" \\")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(open(out).read())
    print("\n% LaTeX rows")
    print("\n".join(printed))


if __name__ == "__main__":
    main()
