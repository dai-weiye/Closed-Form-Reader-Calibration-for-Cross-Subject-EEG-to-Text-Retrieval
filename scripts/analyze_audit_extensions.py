"""Aggregate the calibration-budget curve and reader-MLP audit dumps.

Reads the per-fold JSONs written by `run_audit_extensions.py`, recomputes
per-trial stemmed R-1F from preds/refs, embeds predictions/references with
the frozen MiniLM encoder, and writes T49 (ridge trial-EEG endpoint,
reading-time donors, K ramp) and T50 (reader-MLP under three donors).
"""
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

TAB = ROOT / "results" / "final_tables"
BASE = ROOT / "outputs" / "anchor_recipe"
SCORER = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)


def fold_texts(f: int, tags):
    """Unique texts and the per-tag trial lists for one fold."""
    seen, arms = [], {}
    for tag in tags:
        files = sorted((BASE / f"fold{f}").glob(f"*_{tag}.json"))
        if not files:
            arms[tag] = None
            continue
        d = json.load(open(files[0]))
        rk = [k for k in d if k.endswith("_real")][0]
        sk = rk[:-5] + "_shuf"
        r, s = d[rk], d[sk]
        arms[tag] = (r["preds"], r["refs"], s["preds"], s["refs"],
                     list(r["row_subjects"]))
        seen += r["preds"] + s["preds"] + r["refs"]
    return list(dict.fromkeys(seen)), arms


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "configs" / "anchor_recipe.yaml"))
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))

    tags = [f"kv{k}" for k in ("0", "5", "10", "20", "50", "100", "full")]
    tags += [f"mlp_{m}" for m in ("global", "length", "duration")]
    acc = {t: [] for t in tags}

    for f in range(6):
        texts, arms = fold_texts(f, tags)
        E = embedder.encode(texts)
        idx = {t: i for i, t in enumerate(texts)}

        def r1(pred, ref):
            return SCORER.score(ref, pred)["rouge1"].fmeasure

        def cos(a, b):
            return float(E[idx[a]] @ E[idx[b]])

        for tag, arm in arms.items():
            if arm is None:
                continue
            pr, rf, ps, rfs, subs = arm
            d_r = np.array([r1(p, q) for p, q in zip(pr, rf)]) * 100
            d_s = np.array([r1(p, q) for p, q in zip(ps, rfs)]) * 100
            sem_r = np.array([cos(p, q) for p, q in zip(pr, rf)])
            sem_s = np.array([cos(p, q) for p, q in zip(ps, rfs)])
            acc[tag].append((d_r, d_s, sem_r, sem_s, np.asarray(subs)))

    def summarize(tag):
        R = np.concatenate([x[0] for x in acc[tag]])
        S = np.concatenate([x[1] for x in acc[tag]])
        SR = np.concatenate([x[2] for x in acc[tag]])
        SS = np.concatenate([x[3] for x in acc[tag]])
        U = np.concatenate([x[4] for x in acc[tag]])
        delta = R - S
        by = defaultdict(list)
        by_conc = defaultdict(list)
        for u, v, sv in zip(U, delta, SR - SS):
            by[u].append(v)
            by_conc[u].append(sv)
        m = np.array([np.mean(v) for v in by.values()])
        conc = float(((SR - SS) > 0).mean() + 0.5 * ((SR - SS) == 0).mean())
        pos_conc = sum(1 for v in by_conc.values() if np.mean(v) > 0)
        return dict(real=R.mean(), shuf=S.mean(), gap=delta.mean(),
                    conc=conc, pos=pos_conc, nsub=len(m),
                    p_trial=stats.ttest_1samp(delta, 0).pvalue,
                    p_sub=stats.ttest_1samp(m, 0).pvalue)

    rows = []
    for k in ("0", "5", "10", "20", "50", "100", "full"):
        s = summarize(f"kv{k}")
        rows.append(dict(K=k, real=round(s["real"], 2), shuf=round(s["shuf"], 2),
                         gap=round(s["gap"], 2), conc=round(s["conc"], 3),
                         subjects=f"{s['pos']}/{s['nsub']}",
                         p_trial=f"{s['p_trial']:.1e}",
                         p_sub=f"{s['p_sub']:.1e}"))
        print("K", k, rows[-1], flush=True)
    with open(TAB / "T49_calibration_budget.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    rows = []
    for mode in ("global", "length", "duration"):
        s = summarize(f"mlp_{mode}")
        rows.append(dict(donor=mode, real=round(s["real"], 2), gap=round(s["gap"], 2),
                         conc=round(s["conc"], 3), subjects=f"{s['pos']}/{s['nsub']}",
                         p_trial=f"{s['p_trial']:.1e}", p_sub=f"{s['p_sub']:.1e}"))
        print("mlp", mode, rows[-1], flush=True)
    with open(TAB / "T50_neural_baseline_audit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("WROTE")


if __name__ == "__main__":
    main()
