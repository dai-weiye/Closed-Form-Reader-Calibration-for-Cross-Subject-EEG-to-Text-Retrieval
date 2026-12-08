"""Restrict the reading-time-matched contrast to strictly matched trials."""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.split import load_folds  # noqa: E402
from src.data.zuco import is_usable, load_datasets  # noqa: E402

WORD = re.compile(r"[a-z0-9']+")
TAGS = ["PDUR", "A0DUR", "SEM_DUR", "A0C_DUR", "A0R_DUR"]


def dump_path(tag, fold_id):
    artifact = ROOT / f"results/artifact_controls/{tag}/fold{fold_id}.json"
    if artifact.exists():
        return artifact
    return ROOT / f"results/final_fullbank/zuco1/fold{fold_id}/{tag}.json"


def toks(text):
    return WORD.findall(str(text).lower())


def reconstruct(cfg, dataset, fold, rt, bin_ms):
    rows = []
    for subject in fold.test_subjects:
        for pair in fold.test:
            if pair[0] != subject:
                continue
            smp = dataset[subject][pair[1]]
            if not is_usable(smp, cfg["eeg_type"], cfg["bands"]):
                continue
            n = 0
            for word in smp["word"]:
                raw = word.get("content")
                if not raw or not toks(raw):
                    continue
                n += 1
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


def perm_for(rows, seed, fold, bin_ms):
    by_subj = {}
    for i, row in enumerate(rows):
        by_subj.setdefault(row["subject"], []).append(i)
    perm = np.arange(len(rows))
    rs = np.random.RandomState(seed + fold)
    strict = np.zeros(len(rows), dtype=bool)
    for idx in by_subj.values():
        strata = {}
        for i in idx:
            dur = rows[i]["dur"]
            b = int(np.floor(dur / bin_ms)) if dur >= 0 else -1
            key = (rows[i]["len"], rows[i]["fixn"], b)
            strata.setdefault(key, []).append(i)
        singles = []
        for key, group in strata.items():
            if len(group) < 2 or key[2] < 0:
                singles.extend(group)
            else:
                group = np.array(group)
                perm[group] = group[rs.permutation(len(group))]
                strict[group] = True
        if singles:
            sub = {}
            for i in singles:
                sub.setdefault((rows[i]["len"], rows[i]["fixn"]), []).append(i)
            still = []
            for group in sub.values():
                if len(group) < 2:
                    still.extend(group)
                    continue
                group = np.array(group)
                perm[group] = group[rs.permutation(len(group))]
            if still:
                sub2 = {}
                for i in still:
                    sub2.setdefault(rows[i]["len"], []).append(i)
                for group in sub2.values():
                    group = np.array(group)
                    perm[group] = group[rs.permutation(len(group))]
    return perm, strict


def main() -> None:
    cfg = yaml.safe_load(open(ROOT / "configs/anchor_recipe.yaml"))
    dataset = load_datasets([ROOT / p for p in cfg["dataset_pickles"]])
    folds = {f.fold: f for f in load_folds(ROOT / cfg["fold_manifest"])}
    rt = pickle.load(open(ROOT / "data/reading_times.pkl", "rb"))
    scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    bin_ms = 200.0
    out = {}
    for tag in TAGS:
        per_fold = []
        pooled = []
        for fold_id in sorted(folds):
            fold = folds[fold_id]
            rows = reconstruct(cfg, dataset, fold, rt, bin_ms)
            dump = json.load(open(dump_path(tag, fold_id)))
            real = [v for k, v in dump.items() if k.endswith("_real")][0]
            shuf = [v for k, v in dump.items() if k.endswith("_shuf")][0]
            if len(rows) != len(real["refs"]):
                print(tag, fold_id, "ROW MISMATCH", len(rows), len(real["refs"]))
                return
            if any(r["text"] != t for r, t in zip(rows, real["refs"])):
                print(tag, fold_id, "REF MISMATCH")
                return
            perm, strict = perm_for(rows, cfg["seed"], fold_id, bin_ms)
            nonself = strict & (perm != np.arange(len(perm)))
            real_r1 = np.array([scorer.score(ref, pred)["rouge1"].fmeasure
                                for pred, ref in zip(real["preds"], real["refs"])])
            shuf_r1 = np.array([scorer.score(ref, pred)["rouge1"].fmeasure
                                for pred, ref in zip(shuf["preds"], shuf["refs"])])
            cos_r = np.asarray(real["sem_cos_rows"], dtype=float)
            cos_s = np.asarray(shuf["sem_cos_rows"], dtype=float)
            subjects = np.asarray([r["subject"] for r in rows])

            def block(mask):
                n = int(mask.sum())
                if n == 0:
                    return None
                gap = 100.0 * float(np.mean(real_r1[mask] - shuf_r1[mask]))
                win = (cos_r[mask] > cos_s[mask]).astype(float)
                tie = (cos_r[mask] == cos_s[mask]).astype(float)
                auc = float((win.sum() + 0.5 * tie.sum()) / n)
                readers = {}
                for s in np.unique(subjects[mask]):
                    m = mask & (subjects == s)
                    w = float(np.mean(cos_r[m] > cos_s[m])
                              + 0.5 * np.mean(cos_r[m] == cos_s[m]))
                    readers[str(s)] = [round(w, 4), int(m.sum())]
                return {"n": n, "gap": gap, "auc": auc,
                        "readers": int(sum(v[0] > 0.5 for v in readers.values())),
                        "nreaders": len(readers), "reader_auc": readers}

            rec = {"fold": fold_id, "n": len(rows),
                   "finite_pct": 100.0 * float(np.mean(
                       [r["dur"] >= 0 for r in rows])),
                   "strict_all": block(strict),
                   "strict_nonself": block(nonself),
                   "fallback": block(~strict),
                   "full_gap": 100.0 * float(np.mean(real_r1 - shuf_r1)),
                   "full_auc": float(np.mean(cos_r > cos_s)
                                     + 0.5 * np.mean(cos_r == cos_s))}
            per_fold.append(rec)
            for key in ("strict_all", "strict_nonself"):
                if rec[key]:
                    for s in np.unique(subjects[strict if key == "strict_all"
                                                else nonself]):
                        m = (strict if key == "strict_all" else nonself) & \
                            (subjects == s)
                        pooled.append({"tag": tag, "fold": fold_id, "subject": s,
                                       "n": int(m.sum()),
                                       "gap": 100.0 * float(np.mean(
                                           real_r1[m] - shuf_r1[m]))})
        out[tag] = {"folds": per_fold, "pooled": pooled}
        print(tag)
        for rec in per_fold:
            sa = rec["strict_all"]
            sn = rec["strict_nonself"]
            print(f"  fold{rec['fold']} n={rec['n']} fin={rec['finite_pct']:.1f}% "
                  f"full gap={rec['full_gap']:+.2f} auc={rec['full_auc']:.3f} | "
                  f"strict n={sa['n']} gap={sa['gap']:+.2f} auc={sa['auc']:.3f} "
                  f"readers={sa['readers']}/{sa['nreaders']} | "
                  f"nonself n={sn['n'] if sn else 0} "
                  f"gap={sn['gap']:+.2f} auc={sn['auc']:.3f} "
                  f"readers={sn['readers'] if sn else 0}/"
                  f"{sn['nreaders'] if sn else 0}")
        sa = [r["strict_all"] for r in per_fold if r["strict_all"]]
        print(f"  MEAN strict_all gap={np.mean([x['gap'] for x in sa]):+.2f} "
              f"auc={np.mean([x['auc'] for x in sa]):.3f} "
              f"n={sum(x['n'] for x in sa)}")
        sn = [r["strict_nonself"] for r in per_fold if r["strict_nonself"]]
        if sn:
            print(f"  MEAN strict_nonself gap={np.mean([x['gap'] for x in sn]):+.2f} "
                  f"auc={np.mean([x['auc'] for x in sn]):.3f} "
                  f"n={sum(x['n'] for x in sn)}")
        from math import comb
        ra = {}
        for rec in per_fold:
            ra.update(rec["strict_all"]["reader_auc"])
        wins = sum(1 for v in ra.values() if v[0] > 0.5)
        sign_p = sum(comb(len(ra), k) for k in range(wins, len(ra) + 1)) / 2 ** len(ra)
        print(f"  strict reader AUCs: {sorted(ra.items())}")
        print(f"  strict readers>0.5: {wins}/{len(ra)} one-sided p={sign_p:.2g}")
        gaps = [r["strict_all"]["gap"] for r in per_fold]
        print(f"  strict fold gaps positive {sum(g > 0 for g in gaps)}/6")
        fb = [r["fallback"] for r in per_fold if r["fallback"]]
        if fb:
            print(f"  MEAN fallback gap={np.mean([x['gap'] for x in fb]):+.2f} "
                  f"auc={np.mean([x['auc'] for x in fb]):.3f} "
                  f"n={sum(x['n'] for x in fb)}")
    json.dump(out, open(ROOT / "results/strict_duration.json", "w"), indent=1)


if __name__ == "__main__":
    main()
