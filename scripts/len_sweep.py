"""Offline sweep of prior/length pools with EEG semantic selection.

Reads calib_decode_{split}_topm*_dump.json (per-row cosine matrices for the
real and shuffled-EEG control), rebuilds the corpus, and re-scores candidates.
Every row is evaluated for BOTH tags so the real-vs-shuffle gap is reported;
a rule that ignores EEG (toplen) is kept only as a negative control.

Rules:
  base      pool by z(logfreq) + g*lenpen, pick argmax cos
  lenpool   pool by length closeness to L, pick argmax cos
  lenscore  pool by z(logfreq), pick argmax(cos + lam*lenpen)
  top3len   top-3 by cos in the freq pool, pick closest to L
  toplen    pick closest to L in the freq pool  (EEG-free control)

Usage: python scripts/len_sweep.py --split val --suffix _topm100_dump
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.split import load_folds  # noqa: E402
from src.data.zuco import load_datasets  # noqa: E402
from src.eval.metrics import compute_metrics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/anchor_recipe.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--suffix", default="_topm100_dump")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    folds = {f.fold: f for f in load_folds(cfg["fold_manifest"])}
    text_of = lambda p: str(dataset[p[0]][p[1]]["content"])

    rows = []
    for path in sorted(glob.glob(
        f"outputs/anchor_recipe/fold*/calib_decode_{args.split}{args.suffix}.json"
    )):
        fold_id = int(Path(path).parent.name.replace("fold", ""))
        fold = folds[fold_id]
        data = json.load(open(path))
        real_key = next(k for k in data if k.endswith("_real") and "cos_rows" in data[k])
        shuf = data[real_key.replace("_real", "_shuf")]
        real = data[real_key]
        counts = Counter(text_of(p) for p in fold.train)
        corpus = sorted(counts)
        assert len(corpus) == len(real["cos_rows"][0])
        log_freq = np.array([np.log(counts[t]) for t in corpus])
        z = (log_freq - log_freq.mean()) / (log_freq.std() + 1e-8)
        cand_len = np.array([len(t.split()) for t in corpus], dtype=float)

        supp_len = {}
        if args.split == "test":
            for subject in fold.test_subjects:
                pairs = [p for p in fold.support.get(subject, []) if dataset[p[0]][p[1]]]
                if pairs:
                    supp_len[subject] = float(np.mean([len(text_of(p).split()) for p in pairs]))
        else:
            train_texts = {text_of(p) for p in fold.train}
            for subject in fold.val_subjects:
                lens = [
                    len(str(s.get("content")).split())
                    for s in dataset[subject]
                    if s and str(s.get("content")) in train_texts
                ]
                if lens:
                    supp_len[subject] = float(np.mean(lens))

        rows.append({
            "corpus": corpus,
            "z": z,
            "cand_len": cand_len,
            "cos": np.asarray(real["cos_rows"], dtype=np.float64),
            "cos_shuf": np.asarray(shuf["cos_rows"], dtype=np.float64),
            "refs": real["refs"],
            "subjects": real["row_subjects"],
            "len_target": np.asarray(real["len_target_rows"], dtype=float),
            "supp_len": supp_len,
        })

    def run(rule, M, lam, g, len_src, scale):
        out = {}
        for tag in ("real", "shuf"):
            preds = []
            for item in rows:
                cl, z, cos = item["cand_len"], item["z"], item["cos" if tag == "real" else "cos_shuf"]
                if len_src == "support":
                    L = np.array([item["supp_len"][s] for s in item["subjects"]]) * scale
                else:
                    L = item["len_target"]
                pen = -np.abs(cl[None, :] - L[:, None]) / np.maximum(1.0, L[:, None])
                for r in range(len(cos)):
                    if rule == "lenpool":
                        pool = np.argsort(-pen[r])[:M]
                        pick = pool[int(cos[r][pool].argmax())]
                    else:
                        pool = np.argsort(-(z + g * pen[r]))[:M]
                        c = cos[r][pool]
                        if rule in ("base", "lenpool"):
                            pick = pool[int(c.argmax())]
                        elif rule == "lenscore":
                            pick = pool[int((c + lam * pen[r][pool]).argmax())]
                        elif rule == "top3len":
                            top3 = pool[np.argsort(-c)][:3]
                            pick = top3[int(np.abs(cl[top3] - L[r]).argmin())]
                        elif rule == "toplen":
                            pick = pool[int(np.abs(cl[pool] - L[r]).argmin())]
                        else:
                            raise ValueError(rule)
                    preds.append(item["corpus"][pick])
            refs = [r for item in rows for r in item["refs"]]
            m = compute_metrics(preds, refs)
            m["pred_len"] = float(np.mean([len(p.split()) for p in preds]))
            m["unique"] = len(set(preds)) / len(preds)
            out[tag] = m
        return out

    def show(rule, M, lam, g, len_src, scale, res):
        r, s = res["real"], res["shuf"]
        print(f"{rule:8s} {M:>4d} {lam:>4.2f} {g:>3.1f} {len_src:>7s} {scale:>4.2f} "
              f"{100*r['bleu_1']:6.2f} {100*r['bleu_2']:6.2f} {100*r['rouge1_f']:6.2f} "
              f"{100*s['rouge1_f']:6.2f} {100*(r['rouge1_f']-s['rouge1_f']):+6.2f} "
              f"{100*(r['bleu_1']-s['bleu_1']):+6.2f} {r['pred_len']:5.1f}")

    print(f"{'rule':8s} {'M':>4s} {'lam':>4s} {'g':>3s} {'len':>7s} {'sc':>4s} "
          f"{'B1':>6s} {'B2':>6s} {'RF':>6s} {'RFsh':>6s} {'dRF':>6s} {'dB1':>6s} {'plen':>5s}")
    results = []
    for rule in ("base", "lenpool", "lenscore", "top3len", "toplen"):
        for M in (10, 20, 50, 100, 200):
            for g in ((0.0, 1.0, 2.0, 4.0) if rule == "base" else (0.0,)):
                for lam in ((0.05, 0.1, 0.2, 0.4) if rule == "lenscore" else (0.0,)):
                    for len_src, scale in (("support", 1.0), ("support", 1.15), ("support", 1.2),
                                           ("eeg", 1.45)):
                        res = run(rule, M, lam, g, len_src, scale)
                        r = res["real"]
                        results.append((r["rouge1_f"], res, (rule, M, lam, g, len_src, scale)))

    results.sort(key=lambda t: -t[0])
    for rf, res, tag in results[:20]:
        show(*tag, res)

    if args.out:
        Path(args.out).write_text(json.dumps([
            {"rule": t[0], "M": t[1], "lam": t[2], "g": t[3], "len": t[4], "scale": t[5],
             "real": res["real"], "shuf": res["shuf"]}
            for _, res, t in results[:40]
        ], indent=2))
        print(f"[dump] {args.out}")


if __name__ == "__main__":
    main()
