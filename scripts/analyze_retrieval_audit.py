"""Aggregate the retrieval-trained encoder audit into T51."""
from __future__ import annotations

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

OUT = ROOT / "outputs" / "sent_retrieval"
TAB = ROOT / "results" / "final_tables"
SCORER = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "anchor_recipe.yaml"))
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))
    rows = []
    for mode in ("global", "length", "duration"):
        d_r, d_s, s_r, s_s, subs, folds = [], [], [], [], [], []
        for fold in range(6):
            payload = json.loads((OUT / f"fold{fold}_{mode}.json").read_text())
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
        for u, v in zip(U, delta):
            by[u].append(v)
        m = np.array([np.mean(v) for v in by.values()])
        conc = float(((SR - SS) > 0).mean() + 0.5 * ((SR - SS) == 0).mean())
        folds = np.asarray(folds)
        rows.append(dict(
            donor=mode, real=round(float(R.mean()), 2),
            shuf=round(float(S.mean()), 2),
            gap=round(float(delta.mean()), 2), conc=round(conc, 3),
            subjects=f"{int((m > 0).sum())}/{len(m)}",
            folds_pos=f"{int((folds > 0).sum())}/6",
            p_trial=f"{stats.ttest_1samp(delta, 0).pvalue:.1e}",
            p_sub=f"{stats.ttest_1samp(m, 0).pvalue:.1e}",
        ))
        print(rows[-1], flush=True)
    with open(TAB / "T51_retrieval_audit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("WROTE", TAB / "T51_retrieval_audit.csv")


if __name__ == "__main__":
    main()
