"""Summarize the reader-MLP duration control (six test folds)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    d = json.load(open(path))
    key = [x for x in d if x.endswith("_real")][0][:-5]
    return d[key + "_real"], d[key + "_shuf"]


def summarize(paths):
    gaps, cos_r, cos_s, subs = [], [], [], []
    for path in paths:
        real, shuf = load(path)
        gaps.append(100.0 * (real["rouge1_f"] - shuf["rouge1_f"]))
        cos_r.append(np.asarray(real["sem_cos_rows"], float))
        cos_s.append(np.asarray(shuf["sem_cos_rows"], float))
        subs.append(np.asarray(real["row_subjects"]))
    a = np.concatenate(cos_r)
    b = np.concatenate(cos_s)
    auc = float((a > b).sum() + 0.5 * (a == b).sum()) / len(a)
    subject = np.concatenate(subs)
    per = []
    for s in np.unique(subject):
        m = subject == s
        per.append(float((a[m] > b[m]).sum()
                         + 0.5 * (a[m] == b[m]).sum()) / m.sum())
    return {
        "gap": float(np.mean(gaps)),
        "fold_gaps": [round(g, 2) for g in gaps],
        "auc": auc,
        "n": int(sum(x > 0.5 for x in per)),
        "readers": len(per),
        "per_reader": [round(x, 3) for x in per],
    }


def main() -> None:
    dur = sorted((ROOT / "results/modelclass_grid/test_duration").glob(
        "fold*/MLPDUR_512e40.json"))
    glob = sorted((ROOT / "results/modelclass_grid/test").glob(
        "fold*/MLPG_h512e40.json"))
    print("duration", len(dur), summarize(dur))
    if glob:
        print("global", len(glob), summarize(glob))


if __name__ == "__main__":
    main()
