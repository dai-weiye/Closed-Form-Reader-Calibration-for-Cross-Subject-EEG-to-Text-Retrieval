"""Strict reading-time-matched subset across the three six-fold manifests.

Recomputes the donor matching from the same trials and keeps only trials
whose 200-ms reading-time stratum contains a donor.  Uses the frozen A0DUR
(trial-EEG) and PDUR (fusion) dumps already on disk.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import yaml
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.split import load_folds  # noqa: E402
from src.data.zuco import is_usable, load_datasets  # noqa: E402

WORD = re.compile(r"[a-z0-9']+")
SCORER = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
CONFIGS = [
    ("zuco1", "configs/anchor_recipe.yaml"),
    ("split777", "configs/split777.yaml"),
    ("split2027", "configs/split2027.yaml"),
]


def toks(text):
    return WORD.findall(str(text).lower())


def rows_for(cfg, dataset, fold, rt, bin_ms=200):
    rows = []
    for subject in fold.test_subjects:
        for pair in fold.test:
            if pair[0] != subject:
                continue
            smp = dataset[subject][pair[1]]
            if not is_usable(smp, cfg["eeg_type"], cfg["bands"]):
                continue
            n = sum(1 for w in smp["word"]
                    if w.get("content") and toks(w["content"]))
            fx = smp.get("word_tokens_has_fixation")
            if fx is None or isinstance(fx, float):
                fixn = -1
            else:
                fx = np.asarray(fx, dtype=bool)
                fixn = int(fx.sum()) if fx.size else -1
            text = str(smp.get("content", "")).strip()
            dur = float(rt.get(subject, {}).get(text, -1.0))
            if not np.isfinite(dur):
                dur = -1.0
            rows.append({"subject": subject, "len": n, "fixn": fixn,
                         "dur": dur, "text": text})
    return rows


def strict_mask(rows, seed, fold, bin_ms=200):
    by = defaultdict(list)
    for i, row in enumerate(rows):
        by[row["subject"]].append(i)
    rng = np.random.RandomState(seed + fold)
    mask = np.zeros(len(rows), dtype=bool)
    for idx in by.values():
        strata = defaultdict(list)
        for i in idx:
            b = int(np.floor(rows[i]["dur"] / bin_ms)) if rows[i]["dur"] >= 0 else -1
            strata[(rows[i]["len"], rows[i]["fixn"], b)].append(i)
        for key, group in strata.items():
            if len(group) < 2 or key[2] < 0:
                continue
            for a in group:
                mask[a] = True
    return mask


def dump_for(manifest, tag, fold):
    if manifest == "zuco1":
        for p in (ROOT / f"results/artifact_controls/{tag}/fold{fold}.json",
                  ROOT / f"results/final_fullbank/zuco1/fold{fold}/{tag}.json"):
            if p.exists():
                return p
        raise FileNotFoundError(tag)
    paths = sorted((ROOT / f"outputs/{manifest}/fold{fold}").glob(f"*_{tag}.json"))
    if not paths:
        raise FileNotFoundError((manifest, tag, fold))
    return paths[0]


def block(mask, real_r1, shuf_r1, cos_r, cos_s, subjects):
    n = int(mask.sum())
    if n == 0:
        return None
    gap = 100.0 * float(np.mean(real_r1[mask] - shuf_r1[mask]))
    auc = float((np.sum(cos_r[mask] > cos_s[mask])
                 + 0.5 * np.sum(cos_r[mask] == cos_s[mask])) / n)
    readers = {}
    for s in np.unique(subjects[mask]):
        m = mask & (subjects == s)
        readers[str(s)] = [float(np.mean(cos_r[m] > cos_s[m])
                                 + 0.5 * np.mean(cos_r[m] == cos_s[m])),
                           int(m.sum())]
    return {"n": n, "gap": gap, "auc": auc,
            "readers": int(sum(v[0] > 0.5 for v in readers.values())),
            "nreaders": len(readers), "reader_auc": readers}


def main():
    all_folds = []
    by_reader = defaultdict(list)
    by_manifest = defaultdict(list)
    for name, cfg_path in CONFIGS:
        cfg = yaml.safe_load(open(ROOT / cfg_path))
        dataset = load_datasets(cfg["dataset_pickles"])
        rt = pickle.load(open(ROOT / "data/reading_times.pkl", "rb"))
        folds = load_folds(cfg["fold_manifest"])
        for fold in folds:
            rows = rows_for(cfg, dataset, fold, rt)
            tag = "A0DUR"
            dump = json.load(open(dump_for(name, tag, fold.fold)))
            real = [v for k, v in dump.items() if k.endswith("_real")][0]
            shuf = [v for k, v in dump.items() if k.endswith("_shuf")][0]
            if len(rows) != len(real["refs"]):
                print("ROW MISMATCH", name, fold.fold, len(rows), len(real["refs"]))
                continue
            mask = strict_mask(rows, cfg["seed"], fold.fold)
            real_r1 = np.array([SCORER.score(ref, pred)["rouge1"].fmeasure
                                for pred, ref in zip(real["preds"], real["refs"])])
            shuf_r1 = np.array([SCORER.score(ref, pred)["rouge1"].fmeasure
                                for pred, ref in zip(shuf["preds"], shuf["refs"])])
            cos_r = np.asarray(real["sem_cos_rows"], float)
            cos_s = np.asarray(shuf["sem_cos_rows"], float)
            subjects = np.asarray(real["row_subjects"])
            rec = block(mask, real_r1, shuf_r1, cos_r, cos_s, subjects)
            rec.update({"manifest": name, "fold": fold.fold,
                        "full_gap": 100.0 * float(np.mean(real_r1 - shuf_r1)),
                        "full_auc": float(np.mean(cos_r > cos_s)
                                          + 0.5 * np.mean(cos_r == cos_s))})
            all_folds.append(rec)
            by_manifest[name].append(rec)
            for s, (auc, n) in rec["reader_auc"].items():
                m = mask & (subjects == s)
                by_reader[s].append((np.mean(cos_r[m] > cos_s[m])
                                     + 0.5 * np.mean(cos_r[m] == cos_s[m]), int(m.sum())))
            print(f"{name} fold{fold.fold}: strict n={rec['n']} "
                  f"gap={rec['gap']:+.2f} conc={rec['auc']:.3f} "
                  f"readers={rec['readers']}/{rec['nreaders']}", flush=True)

    gaps = np.array([r["gap"] for r in all_folds])
    # exact two-sided sign-flip over fold gaps
    m = gaps.mean()
    c = sum(1 for s in product([1, -1], repeat=len(gaps))
            if abs(np.dot(s, gaps) / len(gaps)) >= abs(m) - 1e-12)
    p_fold = c / 2 ** len(gaps)
    rmean = np.array([np.mean([x[0] for x in v]) for v in by_reader.values()])
    from scipy import stats
    p_reader = float(stats.ttest_1samp(rmean, 0.5).pvalue)
    rng = np.random.RandomState(0)
    fb = rng.choice(gaps, size=(10000, len(gaps)), replace=True).mean(1)
    fold_ci = (float(np.percentile(fb, 2.5)), float(np.percentile(fb, 97.5)))
    rb = rng.choice(rmean, size=(10000, len(rmean)), replace=True).mean(1)
    reader_ci = (float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5)))
    print("\nALL", len(all_folds), "folds, strict n", sum(r["n"] for r in all_folds),
          f"mean gap {m:+.2f} [{fold_ci[0]:+.2f},{fold_ci[1]:+.2f}], "
          f"positive {int((gaps > 0).sum())}/{len(gaps)}, "
          f"fold sign-flip p={p_fold:.2e}")
    print("readers>0.5", int((rmean > 0.5).sum()), "/", len(rmean),
          f"reader t p={p_reader:.2e}, reader mean CI [{reader_ci[0]:.3f},{reader_ci[1]:.3f}]")
    for name, recs in by_manifest.items():
        g = np.array([r["gap"] for r in recs])
        print(name, f"mean {g.mean():+.2f}, positive {(g > 0).sum()}/6")
    out = ROOT / "results/final_tables/T54_strict_replication.csv"
    with open(out, "w") as fh:
        fh.write("scope,folds,strict_n,mean_gap,ci_lo,ci_hi,positive_folds,readers_pos,p,reader_ci_lo,reader_ci_hi\n")
        fh.write(f"pooled,{len(all_folds)},{sum(r['n'] for r in all_folds)},"
                 f"{m:.3f},{fold_ci[0]:.3f},{fold_ci[1]:.3f},{int((gaps > 0).sum())},"
                 f"{int((rmean > 0.5).sum())},{p_fold:.2e},{reader_ci[0]:.3f},{reader_ci[1]:.3f}\n")
        for name, recs in by_manifest.items():
            g = np.array([r["gap"] for r in recs])
            fh.write(f"{name},{len(recs)},{sum(r['n'] for r in recs)},"
                     f"{g.mean():.3f},,,{int((g > 0).sum())},,,\n")
    print("WROTE", out)


if __name__ == "__main__":
    main()
