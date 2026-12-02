"""Per-row qualitative and error analysis for wbag_decode dumps.

Answers two reviewer questions: (i) what do successful vs failed retrievals
look like, and (ii) when the decoder is wrong, is the chosen sentence
semantically close to the reference or merely the right length?

Usage: python scripts/qualitative_report.py --tag _shufglobal --split test
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

STEM = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
PLAIN = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_shufglobal")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="outputs/qualitative.json")
    args = ap.parse_args()

    files = sorted(glob.glob(
        f"outputs/anchor_recipe/fold*/calib_decode_{args.split}_*{args.tag}.json"
    ))
    if not files:
        raise SystemExit(f"no dumps match tag {args.tag}")

    rows = []
    for path in files:
        fold = int(Path(path).parent.name.replace("fold", ""))
        d = json.load(open(path))
        key = next(k for k in d if k.endswith("_real") and "preds" in d[k])
        r = d[key]
        for subj, pred, ref, sem in zip(
            r["row_subjects"], r["preds"], r["refs"], r["sem_cos_rows"]
        ):
            stem = STEM.score(ref, pred)["rouge1"].fmeasure
            plain = PLAIN.score(ref, pred)["rouge1"].fmeasure
            rows.append({
                "fold": fold,
                "subject": subj,
                "pred": pred,
                "ref": ref,
                "sem": float(sem),
                "r1": float(stem),
                "r1_plain": float(plain),
                "len_diff": abs(len(pred.split()) - len(ref.split())),
            })

    r1 = np.array([r["r1"] for r in rows])
    sem = np.array([r["sem"] for r in rows])
    ld = np.array([r["len_diff"] for r in rows])
    ok = r1 >= 0.5
    bad = r1 <= 0.1

    corr_sem = float(np.corrcoef(sem, r1)[0, 1])
    corr_len = float(np.corrcoef(-ld.astype(float), r1)[0, 1])

    # Among failures, does semantic similarity separate right-length guesses
    # from genuinely related retrievals?
    summary = {
        "tag": args.tag,
        "split": args.split,
        "rows": len(rows),
        "mean_r1": float(r1.mean()),
        "mean_sem": float(sem.mean()),
        "corr_sem_r1": corr_sem,
        "corr_neglen_r1": corr_len,
        "n_r1_ge_0.5": int(ok.sum()),
        "n_r1_le_0.1": int(bad.sum()),
        "mean_sem_ok": float(sem[ok].mean()) if ok.any() else None,
        "mean_sem_bad": float(sem[bad].mean()) if bad.any() else None,
        "mean_lendiff_ok": float(ld[ok].mean()) if ok.any() else None,
        "mean_lendiff_bad": float(ld[bad].mean()) if bad.any() else None,
    }

    def pick(key, reverse=True, n=4):
        order = sorted(rows, key=key, reverse=reverse)[:n]
        return [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in order
        ]

    report = {
        "summary": summary,
        "best": pick(lambda r: r["r1"], True),
        "worst": pick(lambda r: r["r1"], False),
        "semantic_failures": pick(
            lambda r: (r["r1"] <= 0.1, r["sem"]), True
        ),
        "length_only_failures": pick(
            lambda r: (r["r1"] <= 0.1, -r["len_diff"]), True
        ),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))

    print(json.dumps(summary, indent=2))
    for name in ("best", "worst", "semantic_failures", "length_only_failures"):
        print(f"\n== {name} ==")
        for r in report[name][:3]:
            print(f"[{r['subject']} f{r['fold']}] r1={r['r1']:.2f} "
                  f"sem={r['sem']:.2f} dlen={r['len_diff']}")
            print(f"  ref : {r['ref']}")
            print(f"  pred: {r['pred']}")


if __name__ == "__main__":
    main()
