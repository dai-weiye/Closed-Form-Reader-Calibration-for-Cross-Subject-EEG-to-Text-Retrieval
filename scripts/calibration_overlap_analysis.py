"""Calibration-bank identity analysis on the frozen headline dumps.

For each test row, measures how much of its reference sentence is already
covered by the calibration inventory (= the training bank), then asks whether
the real-minus-shuffled paired gain survives for rows with low lexical overlap.

Outputs per-fold and pooled quartile/bin statistics plus subject-level paired
tests. No model is refit; this reads the final real/length-shuffled dumps.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from rouge_score import rouge_scorer
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.split import load_folds  # noqa: E402
from src.data.zuco import load_datasets  # noqa: E402

WORD = __import__("re").compile(r"[a-z0-9']+")


def toks(text):
    return WORD.findall(str(text).lower())


def paired_stats(by_subject):
    subs = sorted(by_subject)
    vals = np.array([np.mean(by_subject[s]) for s in subs], dtype=float)
    rs = np.random.RandomState(0)
    boot = np.array([rs.choice(vals, len(vals), replace=True).mean()
                     for _ in range(10000)])
    p = float(wilcoxon(vals, alternative="two-sided").pvalue) if len(vals) > 5 else float("nan")
    return {
        "mean": float(vals.mean()),
        "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "p": p,
        "positive": f"{int((vals > 0).sum())}/{len(vals)}",
        "subjects": {s: float(v) for s, v in zip(subs, vals)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/anchor_recipe.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--dump-glob", default="",
                    help="optional glob for released per-fold dumps; overrides "
                         "output_dir/split/suffix")
    ap.add_argument("--key", default="a0.5_b0.5_g0.0")
    ap.add_argument("--out", default="outputs/calibration_overlap.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    folds = {f.fold: f for f in load_folds(cfg["fold_manifest"])}
    scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)

    per_fold = {}
    rows_all = []
    pattern = (args.dump_glob if args.dump_glob else
               str(Path(cfg["output_dir"]) /
                   f"fold*/calib_decode_{args.split}{args.suffix}.json"))
    for path in sorted(glob.glob(pattern)):
        match = __import__("re").search(r"fold(\d+)", str(path))
        if match is None:
            raise SystemExit(f"cannot infer fold id from {path}")
        fold_id = int(match.group(1))
        fold = folds[fold_id]
        data = json.load(open(path))
        real, shuf = data[args.key + "_real"], data[args.key + "_shuf"]
        refs = real["refs"]
        subjects = real["row_subjects"]
        bank = sorted({str(dataset[s][i]["content"]) for s, i in fold.train
                       if dataset[s][i]})
        bank_tokens = [set(toks(t)) for t in bank]
        bank_vocab = set().union(*bank_tokens)
        counts = Counter(w for t in bank for w in toks(t))
        top_vocab = {w for w, _ in counts.most_common(2000)}

        r_real = [100 * scorer.score(r, p)["rouge1"].fmeasure
                  for p, r in zip(real["preds"], refs)]
        r_shuf = [100 * scorer.score(r, p)["rouge1"].fmeasure
                  for p, r in zip(shuf["preds"], refs)]

        rows = []
        for i, ref in enumerate(refs):
            rt = toks(ref)
            rt_set = set(rt)
            coverage = (sum(w in bank_vocab for w in rt) / max(1, len(rt)))
            max_jacc = max((len(rt_set & bt) / max(1, len(rt_set | bt))
                            for bt in bank_tokens), default=0.0)
            rare = sum(w not in top_vocab for w in rt) / max(1, len(rt))
            rows.append({
                "fold": fold_id,
                "subject": subjects[i],
                "ref": ref,
                "coverage": float(coverage),
                "oov_frac": float(1.0 - coverage),
                "max_jaccard": float(max_jacc),
                "rare_frac": float(rare),
                "real": float(r_real[i]),
                "shuf": float(r_shuf[i]),
                "delta": float(r_real[i] - r_shuf[i]),
            })
        rows_all.extend(rows)
        per_fold[str(fold_id)] = {
            "n": len(rows),
            "bank": len(bank),
            "bank_vocab": len(bank_vocab),
            "coverage_mean": float(np.mean([r["coverage"] for r in rows])),
            "max_jaccard_mean": float(np.mean([r["max_jaccard"] for r in rows])),
            "oov_row_frac": float(np.mean([r["oov_frac"] > 0 for r in rows])),
            "overall_delta": float(np.mean([r["delta"] for r in rows])),
        }

    # Global quartile bins for each covariate.
    def summarize(rows, mask, label):
        sel = [r for r, m in zip(rows, mask) if m]
        by_subj = {}
        for r in sel:
            by_subj.setdefault(r["subject"], []).append(r["delta"])
        return {
            "label": label,
            "n": len(sel),
            "subjects": len(by_subj),
            "coverage": float(np.mean([r["coverage"] for r in sel])) if sel else None,
            "oov_frac": float(np.mean([r["oov_frac"] for r in sel])) if sel else None,
            "max_jaccard": float(np.mean([r["max_jaccard"] for r in sel])) if sel else None,
            "real": float(np.mean([r["real"] for r in sel])) if sel else None,
            "shuf": float(np.mean([r["shuf"] for r in sel])) if sel else None,
            "delta": float(np.mean([r["delta"] for r in sel])) if sel else None,
            "paired": paired_stats(by_subj) if len(by_subj) > 5 else None,
        }

    out = {"per_fold": per_fold, "bins": {}}
    for cov in ("coverage", "max_jaccard", "oov_frac", "rare_frac"):
        values = np.array([r[cov] for r in rows_all], dtype=float)
        qs = np.quantile(values, [0.25, 0.5, 0.75])
        bins = []
        for j, (name, mask) in enumerate([
            ("Q1_low", values <= qs[0]),
            ("Q2", (values > qs[0]) & (values <= qs[1])),
            ("Q3", (values > qs[1]) & (values <= qs[2])),
            ("Q4_high", values > qs[2]),
        ]):
            bins.append(summarize(rows_all, mask, name))
        out["bins"][cov] = {"cutpoints": [float(v) for v in qs], "bins": bins}

    # Binary OOV and low-overlap contrasts.
    cov = np.array([r["coverage"] for r in rows_all])
    jac = np.array([r["max_jaccard"] for r in rows_all])
    out["contrasts"] = {
        "no_oov": summarize(rows_all, cov >= 1.0 - 1e-12, "all_ref_words_in_bank_vocab"),
        "some_oov": summarize(rows_all, cov < 1.0 - 1e-12, "some_ref_word_unseen_in_bank"),
        "low_overlap": summarize(rows_all, jac <= np.median(jac), "max_jaccard_below_median"),
        "high_overlap": summarize(rows_all, jac > np.median(jac), "max_jaccard_above_median"),
    }
    out["n_rows"] = len(rows_all)
    out["n_subjects"] = len({r["subject"] for r in rows_all})
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_fold"}, indent=2))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
