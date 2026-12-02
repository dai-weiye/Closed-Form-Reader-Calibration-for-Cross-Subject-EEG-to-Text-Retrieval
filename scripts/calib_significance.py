"""Significance tests for calibrated decoding: real EEG vs shuffled control.

Reads calib_decode_{split}.json for all folds, extracts one hyperparameter
setting, and reports

  * per-fold metrics (B-1, ROUGE-1 F with/without stemming, semantic cosine),
  * paired row-level deltas (real - shuffle) with cluster bootstrap over
    subjects and over rows,
  * a subject-level Wilcoxon signed-rank test.

Usage: python scripts/calib_significance.py --split test --a 2 --b 0.5 --g 0
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.metrics import compute_metrics  # noqa: E402

KEY = lambda a, b, g: f"a{a}_b{b}_g{g}"


def row_rouge(preds, refs):
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)
    return np.array([scorer.score(r, p)["rouge1"].fmeasure for p, r in zip(preds, refs)])


def row_bleu1(preds, refs):
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    smooth = SmoothingFunction().method1
    out = []
    for p, r in zip(preds, refs):
        out.append(sentence_bleu([r.split()], p.split(), weights=(1.0,), smoothing_function=smooth))
    return np.array(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--a", type=float, default=2.0)
    parser.add_argument("--b", type=float, default=0.5)
    parser.add_argument("--g", type=float, default=0.0)
    parser.add_argument("--glob", default="outputs/anchor_recipe/fold*/calib_decode_{split}{suffix}.json")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    files = sorted(glob.glob(args.glob.format(split=args.split, suffix=args.suffix)))
    if not files:
        raise SystemExit(f"no files match {args.glob.format(split=args.split)}")
    key = KEY(args.a, args.b, args.g)
    rng = np.random.RandomState(args.seed)

    per_fold, rows = [], []
    for path in files:
        data = json.load(open(path))
        real, shuf = data[key + "_real"], data[key + "_shuf"]
        folds = int(Path(path).parent.name.replace("fold", ""))
        rf_r = row_rouge(real["preds"], real["refs"])
        rf_s = row_rouge(shuf["preds"], shuf["refs"])
        b1_r = row_bleu1(real["preds"], real["refs"])
        b1_s = row_bleu1(shuf["preds"], shuf["refs"])
        sem_r = np.array(real["sem_cos_rows"])
        sem_s = np.array(shuf["sem_cos_rows"])
        m_real = compute_metrics(real["preds"], real["refs"])
        m_shuf = compute_metrics(shuf["preds"], shuf["refs"])
        per_fold.append({
            "fold": folds,
            "real": {k: round(float(v), 5) for k, v in m_real.items()},
            "shuf": {k: round(float(v), 5) for k, v in m_shuf.items()},
            "d_rf": round(float(rf_r.mean() - rf_s.mean()), 5),
            "d_b1": round(float(b1_r.mean() - b1_s.mean()), 5),
            "d_sem": round(float(sem_r.mean() - sem_s.mean()), 5),
            "subjects": sorted({s for s in json.load(open(path))[key + "_real"].get("subjects", [])}),
        })
        # Subject labels are recovered per row from the reference ordering.
        n = len(real["preds"])
        subjects = data[key + "_real"].get("row_subjects") or [f"f{folds}"] * n
        for i in range(n):
            rows.append({
                "fold": folds,
                "subject": subjects[i],
                "rf_r": rf_r[i],
                "rf_s": rf_s[i],
                "b1_r": b1_r[i],
                "b1_s": b1_s[i],
                "sem_r": sem_r[i],
                "sem_s": sem_s[i],
            })

    print(f"{'fold':>4} {'B1 real':>8} {'B1 shuf':>8} {'RF real':>8} {'RF shuf':>8} {'dB1':>7} {'dRF':>7} {'dSem':>7}")
    for item in per_fold:
        print(f"{item['fold']:>4} {100*item['real']['bleu_1']:8.2f} {100*item['shuf']['bleu_1']:8.2f} "
              f"{100*item['real']['rouge1_f_nostem']:8.2f} {100*item['shuf']['rouge1_f_nostem']:8.2f} "
              f"{100*item['d_b1']:+7.2f} {100*item['d_rf']:+7.2f} {item['d_sem']:+7.3f}")

    d_rf = np.array([r["rf_r"] - r["rf_s"] for r in rows])
    d_b1 = np.array([r["b1_r"] - r["b1_s"] for r in rows])
    d_sem = np.array([r["sem_r"] - r["sem_s"] for r in rows])
    subjects = np.array([r["subject"] for r in rows])

    def cluster_boot(values, clusters, n_boot=10000):
        uniq = np.unique(clusters)
        clusters_vals = [values[clusters == c] for c in uniq]
        out = []
        for _ in range(n_boot):
            pick = rng.randint(0, len(uniq), len(uniq))
            out.append(np.concatenate([clusters_vals[i] for i in pick]).mean())
        return np.percentile(out, [2.5, 97.5])

    def report(name, values):
        lo, hi = cluster_boot(values, subjects)
        row_lo, row_hi = np.percentile(
            [rng.choice(values, len(values), replace=True).mean() for _ in range(2000)], [2.5, 97.5]
        )
        pos = float((values > 0).mean())
        print(f"{name:12s} mean={values.mean():+.4f} rowCI=[{row_lo:+.4f},{row_hi:+.4f}] "
              f"subjCI=[{lo:+.4f},{hi:+.4f}] frac>0={pos:.3f}")

    print(f"\nrows={len(rows)} subjects={len(np.unique(subjects))} folds={len(files)}")
    report("d_rouge1_f", d_rf)
    report("d_bleu_1", d_b1)
    report("d_sem_cos", d_sem)

    try:
        from scipy.stats import wilcoxon

        uniq = np.unique(subjects)
        subj_rf = {s: d_rf[subjects == s].mean() for s in uniq}
        stat_rf, p_rf = wilcoxon(list(subj_rf.values()))
        print(f"subject-level Wilcoxon (RF delta): W={stat_rf:.3f} p={p_rf:.4g} n={len(subj_rf)}")
        subj_b1 = {s: d_b1[subjects == s].mean() for s in uniq}
        stat_b1, p_b1 = wilcoxon(list(subj_b1.values()))
        print(f"subject-level Wilcoxon (B1 delta): W={stat_b1:.3f} p={p_b1:.4g}")
        subj_sem = {s: d_sem[subjects == s].mean() for s in uniq}
        stat, p_sem = wilcoxon(list(subj_sem.values()))
        print(f"subject-level Wilcoxon (sem delta): W={stat:.3f} p={p_sem:.4g}")
        # Holm over the two co-primary endpoints (B-1, R-F)
        ps = sorted([("B1", p_b1), ("RF", p_rf)], key=lambda kv: kv[1])
        print("Holm-corrected co-primary p-values: "
              + ", ".join(f"{k}={min(1.0, (2 - i) * v):.4g}" for i, (k, v) in enumerate(ps)))

        def wild_cluster(values, n_boot=5000):
            smap = {s: i for i, s in enumerate(uniq)}
            idx = np.array([smap[s] for s in subjects])
            means = []
            for _ in range(n_boot):
                w = rng.choice([-1.0, 1.0], len(uniq))
                means.append(float(np.mean(values * w[idx])))
            return np.percentile(means, [2.5, 97.5])

        rf_lo, rf_hi = wild_cluster(d_rf)
        b1_lo, b1_hi = wild_cluster(d_b1)
        print(f"sign-flip null 95% band: dRF=[{rf_lo:+.4f},{rf_hi:+.4f}] "
              f"dB1=[{b1_lo:+.4f},{b1_hi:+.4f}] (observed means "
              f"{d_rf.mean():+.4f}/{d_b1.mean():+.4f})")
    except ImportError:
        print("scipy not installed; skipped Wilcoxon")

    mean_real = {
        k: float(np.mean([f["real"][k] for f in per_fold]))
        for k in per_fold[0]["real"]
    }
    mean_shuf = {
        k: float(np.mean([f["shuf"][k] for f in per_fold]))
        for k in per_fold[0]["shuf"]
    }
    print("\naggregate real: " + " ".join(
        f"{k}={100*v:.2f}" if k.startswith("bleu") or k.startswith("rouge") else f"{k}={v:.3f}"
        for k, v in mean_real.items()
    ))
    print("aggregate shuf: " + " ".join(
        f"{k}={100*v:.2f}" if k.startswith("bleu") or k.startswith("rouge") else f"{k}={v:.3f}"
        for k, v in mean_shuf.items()
    ))

    if args.out:
        Path(args.out).write_text(json.dumps({
            "per_fold": per_fold, "mean_real": mean_real, "mean_shuf": mean_shuf
        }, indent=2))
        print(f"[dump] {args.out}")


if __name__ == "__main__":
    main()
