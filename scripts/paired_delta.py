"""Paired row-level real-minus-shuffled analysis for one decode dump suffix.

Reads calib_decode_{split}*{suffix}.json for all folds, scores each row with
unstemmed ROUGE-1 F in the real and shuffled conditions, and reports the mean
difference with row- and subject-bootstrap intervals plus a subject Wilcoxon
test. Writes per-subject deltas so two conditions can be compared later.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer
from scipy.stats import wilcoxon

SCORER = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)


def row_r1f(preds, refs):
    return np.array([SCORER.score(r, p)["rouge1"].fmeasure for p, r in zip(preds, refs)])


def collect(root, split, suffix):
    real_scores, shuf_scores, subjects = [], [], []
    for path in sorted(glob.glob(str(Path(root) / f"fold*/calib_decode_{split}{suffix}.json"))):
        d = json.load(open(path))
        key = next(k for k in d if k.endswith("_real") and "preds" in d[k])
        real, shuf = d[key], d[key.replace("_real", "_shuf")]
        assert real["refs"] == shuf["refs"], path
        real_scores.append(row_r1f(real["preds"], real["refs"]))
        shuf_scores.append(row_r1f(shuf["preds"], shuf["refs"]))
        subjects.extend(real["row_subjects"])
    return np.concatenate(real_scores), np.concatenate(shuf_scores), np.array(subjects)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/anchor_recipe")
    ap.add_argument("--split", default="test")
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--interact-with", default=None,
                    help="sig JSON of the comparison condition; report the paired difference of deltas")
    args = ap.parse_args()

    real, shuf, subjects = collect(args.root, args.split, args.suffix)
    delta = real - shuf
    uniq = sorted(set(subjects))
    subj_delta = np.array([delta[subjects == s].mean() for s in uniq])
    rng = np.random.default_rng(0)
    row_boot = np.array([delta[rng.integers(0, len(delta), len(delta))].mean()
                         for _ in range(args.boot)])
    subj_boot = np.array([subj_delta[rng.integers(0, len(uniq), len(uniq))].mean()
                          for _ in range(args.boot)])
    p = float(wilcoxon(subj_delta).pvalue) if np.any(subj_delta) else 1.0
    out = {
        "suffix": args.suffix, "folds": len(glob.glob(str(Path(args.root) /
            f"fold*/calib_decode_{args.split}{args.suffix}.json"))),
        "n_rows": int(len(delta)), "n_subjects": len(uniq),
        "mean_real": float(100 * real.mean()), "mean_shuf": float(100 * shuf.mean()),
        "delta_pp": float(100 * delta.mean()),
        "row_ci": [float(100 * np.percentile(row_boot, 2.5)),
                   float(100 * np.percentile(row_boot, 97.5))],
        "subj_ci": [float(100 * np.percentile(subj_boot, 2.5)),
                    float(100 * np.percentile(subj_boot, 97.5))],
        "p": p, "pos_subjects": int((subj_delta > 0).sum()),
        "subject_delta": {s: float(100 * d) for s, d in zip(uniq, subj_delta)},
    }
    if args.interact_with:
        other = json.load(open(args.interact_with))["subject_delta"]
        common = sorted(set(out["subject_delta"]) & set(other))
        diff = np.array([out["subject_delta"][s] - other[s] for s in common])
        boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean()
                         for _ in range(args.boot)])
        out["interaction"] = {
            "with": args.interact_with, "n_subjects": len(common),
            "delta_pp": float(diff.mean()),
            "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p": float(wilcoxon(diff).pvalue),
        }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "subject_delta"}, indent=2))


if __name__ == "__main__":
    main()
