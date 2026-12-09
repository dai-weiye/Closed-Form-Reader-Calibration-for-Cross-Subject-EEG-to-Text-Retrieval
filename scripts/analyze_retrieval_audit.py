"""Aggregate a neural-encoder audit into a final table."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from rouge_score import rouge_scorer
from scipy import stats

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils.text_embeddings import TextEmbedder  # noqa: E402

TAB = ROOT / "results" / "final_tables"
SCORER = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/sent_retrieval")
    ap.add_argument("--out", default="results/final_tables/T51_retrieval_audit.csv")
    ap.add_argument("--folds", type=int, default=6)
    args = ap.parse_args()
    out_dir = ROOT / args.dir
    out_path = ROOT / args.out
    cfg = yaml.safe_load(open(ROOT / "configs" / "anchor_recipe.yaml"))
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))
    rows = []
    for mode in ("global", "length", "duration"):
        d_r, d_s, s_r, s_s, subs, folds = [], [], [], [], [], []
        for fold in range(args.folds):
            payload = json.loads((out_dir / f"fold{fold}_{mode}.json").read_text())
            real, shuf = payload["retr_real"], payload["retr_shuf"]
            texts = sorted(set(real["preds"]) | set(real["refs"])
                           | set(shuf["preds"]) | set(shuf["refs"]))
            emb = embedder.encode(texts)
            idx = {t: i for i, t in enumerate(texts)}

            def r1(pred, ref):
                return SCORER.score(ref, pred)["rouge1"].fmeasure

            rr = np.array([r1(p, q) for p, q in zip(real["preds"],
                                                    real["refs"])]) * 100
            ss = np.array([r1(p, q) for p, q in zip(shuf["preds"],
                                                    shuf["refs"])]) * 100
            sem_r = np.array([emb[idx[p]] @ emb[idx[q]]
                              for p, q in zip(real["preds"], real["refs"])])
            sem_s = np.array([emb[idx[p]] @ emb[idx[q]]
                              for p, q in zip(shuf["preds"], shuf["refs"])])
            d_r.append(rr)
            d_s.append(ss)
            s_r.append(sem_r)
            s_s.append(sem_s)
            subs.append(np.asarray(real["row_subjects"]))
            folds.append(float((rr - ss).mean()))
        R = np.concatenate(d_r)
        S = np.concatenate(d_s)
        SR = np.concatenate(s_r)
        SS = np.concatenate(s_s)
        U = np.concatenate(subs)
        delta = R - S
        by = defaultdict(list)
        by_conc = defaultdict(list)
        for u, v, sv in zip(U, delta, SR - SS):
            by[u].append(v)
            by_conc[u].append(sv)
        m = np.array([np.mean(v) for v in by.values()])
        conc = float(((SR - SS) > 0).mean() + 0.5 * ((SR - SS) == 0).mean())
        pos_conc = sum(1 for v in by_conc.values() if np.mean(v) > 0)
        folds = np.asarray(folds)
        rows.append(dict(
            donor=mode, real=round(float(R.mean()), 2),
            shuf=round(float(S.mean()), 2),
            gap=round(float(delta.mean()), 2), conc=round(conc, 3),
            subjects=f"{pos_conc}/{len(m)}",
            folds_pos=f"{int((folds > 0).sum())}/{args.folds}",
            p_trial=f"{stats.ttest_1samp(delta, 0).pvalue:.1e}",
            p_sub=f"{stats.ttest_1samp(m, 0).pvalue:.1e}",
        ))
        print(rows[-1], flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
