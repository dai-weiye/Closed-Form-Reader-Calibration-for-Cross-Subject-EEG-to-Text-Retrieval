"""Reviewer-facing analyses on the frozen headline dumps.

Computes, per fold:
  * hit@1 / hit@5 agreement with the reference-nearest bank sentence
    ("oracle") for the decoder, shuffled control, and trivial baselines;
  * realized R-1F stratified by how far the reference length is from the
    reader's support-mean length;
  * per-row error correlates (reference length, length deviation, rare-word
    fraction);
  * per-fold published-baseline margins.

Usage:
  python scripts/review_analyses.py --config configs/anchor_recipe.yaml \
      --suffix _wbag50union1b1g0.3_support --out outputs/review_analyses.json
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.split import load_folds  # noqa: E402
from src.data.zuco import load_datasets  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

from src.utils.text_embeddings import TextEmbedder  # noqa: E402


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/anchor_recipe.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--suffix", default="_wbag50union1b1g0.3_support")
    ap.add_argument("--key", default="a0.5_b0.5_g0.0")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/review_analyses.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    folds = {f.fold: f for f in load_folds(cfg["fold_manifest"])}
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))
    rng = random.Random(args.seed)

    per_fold = {}
    all_rows = []
    strata_subj = {}
    overall_subj = {}
    vs_len = {}
    vs_mode = {}
    for path in sorted(glob.glob(
        str(Path(cfg["output_dir"]) / f"fold*/calib_decode_{args.split}{args.suffix}.json")
    )):
        fold_id = int(Path(path).parent.name.replace("fold", ""))
        fold = folds[fold_id]
        data = json.load(open(path))
        real, shuf = data[args.key + "_real"], data[args.key + "_shuf"]
        preds, refs = real["preds"], real["refs"]
        pred_idx = real["pred_idx"]
        shuf_idx = shuf["pred_idx"]
        subjects = real["row_subjects"]

        train_texts = [str(dataset[s][i]["content"]) for s, i in fold.train
                       if dataset[s][i]]
        counts = Counter(train_texts)
        corpus = sorted(counts)
        mode_idx = corpus.index(counts.most_common(1)[0][0])
        corpus_emb = embedder.encode(corpus)
        corpus_emb = corpus_emb / (np.linalg.norm(corpus_emb, axis=1, keepdims=True) + 1e-8)
        ref_emb = embedder.encode(refs)
        ref_emb = ref_emb / (np.linalg.norm(ref_emb, axis=1, keepdims=True) + 1e-8)
        oracle_nn = (ref_emb @ corpus_emb.T).argmax(1)

        cand_len = np.array([len(t.split()) for t in corpus], dtype=float)
        supp_len = {}
        for subject in sorted(set(subjects)):
            pairs = [p for p in fold.support.get(subject, []) if dataset[p[0]][p[1]]]
            if pairs:
                supp_len[subject] = float(np.mean(
                    [len(str(dataset[p[0]][p[1]]["content"]).split()) for p in pairs]))

        # frequency vocabulary for the rare-word analysis
        vocab = Counter(w for t in train_texts for w in t.lower().split())
        top_vocab = {w for w, _ in vocab.most_common(2000)}

        def hit_at(idx, k):
            return float(np.mean([o in row[:k] for o, row in
                                  zip(oracle_nn, np.asarray(idx).reshape(len(idx), -1))]))

        # baselines: mode, nearest support length (per subject), random draws
        len_idx = [int(np.argmin(np.abs(cand_len - supp_len[s]))) for s in subjects]
        rand_h1 = []
        for _ in range(args.draws):
            draw = [rng.randrange(len(corpus)) for _ in range(len(refs))]
            rand_h1.append(hit_at(np.array(draw).reshape(-1, 1), 1))
        rand_h1 = float(np.mean(rand_h1))

        scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)
        r_real = [100 * scorer.score(r, p)["rouge1"].fmeasure
                  for p, r in zip(preds, refs)]
        r_shuf = [100 * scorer.score(r, p)["rouge1"].fmeasure
                  for p, r in zip(shuf["preds"], refs)]
        r_len = [100 * scorer.score(r, corpus[k])["rouge1"].fmeasure
                 for k, r in zip(len_idx, refs)]
        r_mode = [100 * scorer.score(r, corpus[mode_idx])["rouge1"].fmeasure
                  for r in refs]
        ref_len = np.array([len(r.split()) for r in refs], dtype=float)
        pred_len = np.array([len(p.split()) for p in preds], dtype=float)
        dev = np.array([abs(ref_len[i] - supp_len[subjects[i]]) for i in range(len(refs))])
        rare = np.array([np.mean([w.lower() not in top_vocab for w in r.split()])
                         for r in refs])

        # length strata: rows where the reference length is close to the
        # support mean (length prior informative) vs far from it.
        med = float(np.median(dev))
        near = dev <= med
        far = ~near
        strata = {
            "near": {
                "n": int(near.sum()),
                "real": float(np.mean(np.array(r_real)[near])),
                "shuf": float(np.mean(np.array(r_shuf)[near])),
                "delta": float(np.mean(np.array(r_real)[near] - np.array(r_shuf)[near])),
            },
            "far": {
                "n": int(far.sum()),
                "real": float(np.mean(np.array(r_real)[far])),
                "shuf": float(np.mean(np.array(r_shuf)[far])),
                "delta": float(np.mean(np.array(r_real)[far] - np.array(r_shuf)[far])),
            },
        }

        mode_idx_all = np.full(len(refs), mode_idx, dtype=int)
        rows = {
            "fold": fold_id,
            "n": len(refs),
            "hit1": {"ours": hit_at(pred_idx, 1), "shuf": hit_at(shuf_idx, 1),
                     "mode": hit_at(mode_idx_all, 1), "length": hit_at(len_idx, 1),
                     "random": rand_h1,
                     "oracle_by_definition": 1.0},
            "corr": {
                "r1f_vs_ref_len": pearson(r_real, ref_len),
                "r1f_vs_len_dev": pearson(r_real, dev),
                "r1f_vs_len_agree": pearson(r_real, np.abs(ref_len - pred_len)),
                "r1f_vs_rare": pearson(r_real, rare),
            },
            "strata": strata,
            "real_metrics": {m: 100 * real[m] for m in
                             ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge1_f"]},
            "shuf_metrics": {m: 100 * shuf[m] for m in
                             ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge1_f"]},
        }
        per_fold[str(fold_id)] = rows
        all_rows.extend(zip(r_real, r_shuf))
        delta = np.array(r_real) - np.array(r_shuf)
        for part, mask in (("near", near), ("far", far)):
            for subj in set(subjects):
                m = mask & (np.array(subjects) == subj)
                if m.any():
                    strata_subj.setdefault(part, {}).setdefault(subj, []).append(
                        float(np.mean(delta[m])))
        for subj in set(subjects):
            m = np.array(subjects) == subj
            overall_subj.setdefault(subj, []).append(float(np.mean(delta[m])))
            subj_arrays = np.array(subjects)
            vs_len.setdefault(subj, []).append(
                float(np.mean((np.array(r_real) - np.array(r_len))[m])))
            vs_mode.setdefault(subj, []).append(
                float(np.mean((np.array(r_real) - np.array(r_mode))[m])))

    def paired_stats(by_subject):
        subs = sorted(by_subject)
        vals = np.array([np.mean(by_subject[s]) for s in subs])
        rs = np.random.RandomState(0)
        boot = np.array([rs.choice(vals, len(vals), replace=True).mean()
                         for _ in range(10000)])
        p = float(wilcoxon(vals, alternative="two-sided").pvalue) if len(vals) > 5 else float("nan")
        return {"mean": float(vals.mean()), "ci": [float(np.percentile(boot, 2.5)),
                float(np.percentile(boot, 97.5))], "p": p,
                "positive": f"{int((vals > 0).sum())}/{len(vals)}",
                "subjects": {s: float(v) for s, v in zip(subs, vals)}}

    b1 = [per_fold[str(f)]["real_metrics"]["bleu_1"] for f in range(len(per_fold))]
    r1 = [per_fold[str(f)]["real_metrics"]["rouge1_f"] for f in range(len(per_fold))]
    summary = {
        "per_fold": per_fold,
        "mean_hit1": {k: float(np.mean([per_fold[f]["hit1"][k] for f in per_fold]))
                      for k in per_fold[next(iter(per_fold))]["hit1"]},
        "mean_corr": {k: float(np.mean([per_fold[f]["corr"][k] for f in per_fold]))
                      for k in per_fold[next(iter(per_fold))]["corr"]},
        "strata_pooled": {
            part: {
                "n": int(sum(per_fold[f]["strata"][part]["n"] for f in per_fold)),
                "real": float(np.mean([per_fold[f]["strata"][part]["real"] for f in per_fold])),
                "shuf": float(np.mean([per_fold[f]["strata"][part]["shuf"] for f in per_fold])),
                "delta": float(np.mean([per_fold[f]["strata"][part]["delta"] for f in per_fold])),
            } for part in ("near", "far")},
        "paired": {
            "overall": paired_stats(overall_subj),
            "near": paired_stats(strata_subj["near"]),
            "far": paired_stats(strata_subj["far"]),
            "vs_length_only": paired_stats(vs_len),
            "vs_mode": paired_stats(vs_mode),
        },
        "fold_min": {"bleu_1": float(min(b1)), "rouge1_f": float(min(r1))},
        "fold_max": {"bleu_1": float(max(b1)), "rouge1_f": float(max(r1))},
        "margin_vs_published": {
            "min_fold_bleu1_vs_14.02_pct": 100 * (min(b1) / 14.02 - 1),
            "min_fold_r1f_vs_11.95_pct": 100 * (min(r1) / 11.95 - 1),
            "min_fold_bleu1_vs_13.52_pct": 100 * (min(b1) / 13.52 - 1),
            "min_fold_r1f_vs_11.20_pct": 100 * (min(r1) / 11.20 - 1),
        },
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k != "per_fold"}, indent=2))
    for f, row in per_fold.items():
        print(f"fold{f}: hit1 ours={row['hit1']['ours']:.3f} shuf={row['hit1']['shuf']:.3f} "
              f"mode={row['hit1']['mode']:.3f} len={row['hit1']['length']:.3f} "
              f"rand={row['hit1']['random']:.4f} | far - near delta "
              f"{row['strata']['far']['delta']:+.2f}/{row['strata']['near']['delta']:+.2f}")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
