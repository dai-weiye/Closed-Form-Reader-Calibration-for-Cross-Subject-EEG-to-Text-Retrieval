"""Calibrated semantic decoding across folds: candidate scoring with
semantic calibration, corpus frequency prior and EEG-length prior.

score(c) = a * cos(pred_emb, emb_c) + b * z(log freq_c) + g * len_score(c)

pred_emb comes from a shared EEG->MiniLM ridge map (all training subjects, PCA)
adapted with K support sentences of the held-out subject (subject-standardised
ridge, ensembled over K in {10,20,50,100} and two normalisations). The shuffled
control applies the same pipeline to permuted predictions.

Usage:
  python scripts/calib_decode.py --fold 0 --split val --grid
  python scripts/calib_decode.py --fold 0 --split test --a 0.5 --b 1 --g 1
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.split import load_folds  # noqa: E402
from src.data.zuco import is_usable, load_datasets, normalize_1d  # noqa: E402
from src.eval.metrics import compute_metrics  # noqa: E402
from src.utils.text_embeddings import TextEmbedder  # noqa: E402


def unit(M):
    return M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-8)


def ridge_fit(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/anchor_recipe.yaml")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--single-k", type=int, default=None,
                        help="0 = zero-shot shared map; >0 = that K only; omit for the ensemble")
    parser.add_argument("--channels", type=int, default=105)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--support-shift", action="store_true",
                        help="calibrate with another split subject's support (negative control)")
    parser.add_argument("--pca", type=int, default=200)
    parser.add_argument("--lam", type=float, default=100.0)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--pred-adapt", action="store_true",
                        help="support-conditioned low-rank retargeting of predicted embeddings")
    parser.add_argument("--adapt-rank", type=int, default=32)
    parser.add_argument("--adapt-lam", type=float, default=0.1)
    parser.add_argument("--pick", choices=["cos", "toplen", "lenscore", "top3len"], default="cos")
    parser.add_argument("--len-src", choices=["eeg", "support"], default="eeg")
    parser.add_argument("--pick-scale", type=float, default=1.15)
    parser.add_argument("--pick-lam", type=float, default=0.4)
    parser.add_argument("--topm", type=int, default=0,
                        help=">0: restrict to the top-M prior candidates, then pick by semantics")
    parser.add_argument("--a", type=float, default=0.5)
    parser.add_argument("--b", type=float, default=1.0)
    parser.add_argument("--g", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    fold = {f.fold: f for f in load_folds(cfg["fold_manifest"])}[args.fold]
    eeg_type, bands = cfg["eeg_type"], cfg["bands"]
    rng = np.random.RandomState(args.seed + 17 * args.fold)
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))

    cache: dict[tuple[str, int], np.ndarray | None] = {}
    n_ch = 105
    keep_ch = np.arange(n_ch) if args.channels >= n_ch else np.linspace(0, n_ch - 1, args.channels).round().astype(int)
    offsets = np.concatenate([keep_ch + band * n_ch for band in range(len(bands))])

    def feat(pair):
        if pair not in cache:
            subject, index = pair
            sample = dataset[subject][index]
            if not is_usable(sample, eeg_type, bands):
                cache[pair] = None
            else:
                vecs = []
                for word in sample["word"]:
                    vec = np.concatenate([
                        np.asarray(word["word_level_EEG"][eeg_type][eeg_type + band], dtype=np.float32)
                        for band in bands
                    ])
                    vecs.append(normalize_1d(torch.from_numpy(vec)).numpy()[offsets])
                cache[pair] = np.mean(vecs, 0)
        return cache[pair]

    text_of = lambda p: str(dataset[p[0]][p[1]]["content"])

    train_pairs = [p for p in fold.train if feat(p) is not None]
    Xo = np.stack([feat(p) for p in train_pairs])
    co = [text_of(p) for p in train_pairs]
    counts = Counter(co)
    corpus = sorted(counts)
    corpus_emb = unit(embedder.encode(corpus).astype(np.float64))
    log_freq = np.array([np.log(counts[t]) for t in corpus])
    log_freq = (log_freq - log_freq.mean()) / (log_freq.std() + 1e-8)
    corpus_len = np.array([len(t.split()) for t in corpus], dtype=float)

    mu, sd = Xo.mean(0), Xo.std(0) + 1e-6
    _, _, Vt = np.linalg.svd((Xo - mu) / sd, full_matrices=False)
    V = Vt[: args.pca].T
    W = ridge_fit(((Xo - mu) / sd) @ V, unit(embedder.encode(co).astype(np.float64)), args.lam)

    split_pairs = fold.val if args.split == "val" else fold.test
    split_subjects = fold.val_subjects if args.split == "val" else fold.test_subjects
    train_texts = {text_of(p) for p in fold.train}
    print(f"[fold {fold.fold}] split={args.split} train_rows={len(train_pairs)} corpus={len(corpus)}")

    rows = []
    def supp_pairs(subject):
        if args.split == "test":
            pairs = [p for p in fold.support[subject] if feat(p) is not None]
        else:
            pairs = [
                (subject, idx)
                for idx, sample in enumerate(dataset[subject])
                if sample and str(sample.get("content")) in train_texts
            ]
            pairs = [p for p in pairs if feat(p) is not None]
        return pairs

    for subject in split_subjects:
        supp = supp_pairs(subject)
        if args.support_shift:
            others = [s for s in split_subjects if s != subject]
            if others:
                supp = supp_pairs(others[0])
        test = [p for p in split_pairs if p[0] == subject and feat(p) is not None]
        if not supp or not test:
            continue
        Xs = np.stack([feat(p) for p in supp])
        cs = [text_of(p) for p in supp]
        Xte = np.stack([feat(p) for p in test])
        cte = [text_of(p) for p in test]
        lengths = np.array(
            [min(56, len(dataset[p[0]][p[1]]["word"])) for p in test], dtype=float
        ) * args.length_scale

        def fit_map(fit_idx):
            Xf = np.stack([feat(supp[j]) for j in fit_idx])
            cf = [text_of(supp[j]) for j in fit_idx]
            mu_f, sd_f = Xf.mean(0), Xf.std(0) + 1e-6
            Wf = ridge_fit(
                ((Xf - mu_f) / sd_f) @ V, unit(embedder.encode(cf).astype(np.float64)), args.lam
            )
            return mu_f, sd_f, Wf

        def predict(Xin, mu_f, sd_f, Wf):
            return unit(np.mean([
                unit((Xin - mu_f) @ V @ Wf),
                unit(((Xin - mu_f) / sd_f) @ V @ Wf),
            ], axis=0))

        if args.single_k is not None:
            if args.single_k == 0:
                P = unit(((Xte - mu) / sd) @ V @ W)
                P_supp = unit(((Xs - mu) / sd) @ V @ W)
            else:
                pick = rng.choice(len(supp), size=min(args.single_k, len(supp)), replace=False)
                mu_f, sd_f, Wf = fit_map(pick)
                P = predict(Xte, mu_f, sd_f, Wf)
                P_supp = predict(Xs, mu_f, sd_f, Wf)
        else:
            maps = [
                fit_map(rng.choice(len(supp), size=min(kk, len(supp)), replace=False))
                for kk in (10, 20, 50, 100)
            ]
            P = unit(np.mean([predict(Xte, *mm) for mm in maps], axis=0))
            P_supp = unit(np.mean([predict(Xs, *mm) for mm in maps], axis=0))
        if args.pred_adapt and len(supp) >= 20:
            # retarget predictions with a support-conditioned low-rank map; the
            # map fitting and the calibration pairs use disjoint support halves.
            order = rng.permutation(len(supp))
            half = len(order) // 2
            splits = (order[:half], order[half:])
            preds_b, ys_b = [], []
            for fit_idx, hold_idx in (splits, splits[::-1]):
                mu_f, sd_f, Wf = fit_map(fit_idx)
                preds_b.append(predict(Xs[hold_idx], mu_f, sd_f, Wf))
                ys_b.append(unit(embedder.encode([cs[i] for i in hold_idx]).astype(np.float64)))
            Ps = np.concatenate(preds_b, axis=0)
            Ys = np.concatenate(ys_b, axis=0)
            rk = min(args.adapt_rank, Ps.shape[0], Ps.shape[1])
            basis = np.linalg.svd(Ps, full_matrices=False)[2][:rk].T
            coords = Ps @ basis
            Wr = np.linalg.solve(
                coords.T @ coords + args.adapt_lam * np.eye(rk), coords.T @ Ys
            )
            P = unit((P @ basis) @ Wr)
        if args.noise > 0:
            P = unit(P + args.noise * rng.randn(*P.shape) / np.sqrt(P.shape[1]))
        P_shuf = P[rng.permutation(len(P))]
        cos = P @ corpus_emb.T
        cos_shuf = P_shuf @ corpus_emb.T
        len_score = -np.abs(corpus_len[None, :] - lengths[:, None]) / np.maximum(1.0, lengths[:, None])
        print(f"  [subject {subject}] support={len(supp)} test={len(Xte)}")

        ref_emb = unit(embedder.encode(cte).astype(np.float64))
        oracle_nn = (ref_emb @ corpus_emb.T).argmax(1)
        for row in range(len(cte)):
            item = {
                "subject": subject,
                "ref": cte[row],
                "ref_emb": ref_emb[row],
                "oracle_nn": int(oracle_nn[row]),
                "len_target": float(lengths[row]),
                "len_supp": float(np.mean([len(t.split()) for t in cs])) if cs else float(lengths[row]),
                "cos": cos[row],
                "cos_shuf": cos_shuf[row],
                "len_score": len_score[row],
            }
            rows.append(item)

    combos = []
    if args.grid:
        combos = [(a, b, g) for a in (0.0, 0.25, 0.5, 1.0, 2.0)
                  for b in (0.0, 0.5, 1.0) for g in (0.0, 1.0, 2.0)]
    else:
        combos = [(args.a, args.b, args.g)]

    results = {}
    for (a, b, g) in combos:
        for tag in ("real", "shuf"):
            preds, refs = [], []
            idx_all, sem = [], []
            hit1 = hit5 = 0
            for item in rows:
                cos = item["cos" if tag == "real" else "cos_shuf"]
                base = b * log_freq + g * item["len_score"]
                if args.pick != "cos" and args.topm:
                    pool = np.argsort(-base)[: args.topm]
                    L = (item["len_supp"] * args.pick_scale
                         if args.len_src == "support" else item["len_target"])
                    pool_len = corpus_len[pool]
                    if args.pick == "toplen":
                        top = int(pool[int(np.abs(pool_len - L).argmin())])
                    elif args.pick == "lenscore":
                        pen = -np.abs(pool_len - L) / max(1.0, L)
                        top = int(pool[int((cos[pool] + args.pick_lam * pen).argmax())])
                    else:  # top3len
                        top3 = pool[np.argsort(-cos[pool])][:3]
                        top = int(top3[int(np.abs(corpus_len[top3] - L).argmin())])
                    order = np.concatenate([[top], pool])[:5]
                elif args.topm:
                    pool = np.argsort(-base)[: args.topm]
                    top = int(pool[int(cos[pool].argmax())])
                    order = np.concatenate([[top], pool])
                    order = order[:5] if len(order) >= 5 else order
                else:
                    score = a * cos + base
                    order = np.argsort(-score)[:5]
                    top = int(order[0])
                preds.append(corpus[top])
                refs.append(item["ref"])
                idx_all.append(top)
                sem.append(float(corpus_emb[top] @ item["ref_emb"]))
                hit1 += int(top == item["oracle_nn"])
                hit5 += int(item["oracle_nn"] in order)
            m = compute_metrics(preds, refs)
            m["unique_ratio"] = round(len(set(preds)) / len(preds), 4)
            m["pred_len"] = round(sum(len(p.split()) for p in preds) / len(preds), 2)
            m["sem_cos"] = round(float(np.mean(sem)), 6)
            m["hit1_oracle"] = round(hit1 / len(rows), 4)
            m["hit5_oracle"] = round(hit5 / len(rows), 4)
            results[f"a{a}_b{b}_g{g}_{tag}"] = {
                **{k: round(float(v), 6) for k, v in m.items()},
                "preds": preds,
                "refs": refs,
                "pred_idx": idx_all,
                "sem_cos_rows": [round(v, 6) for v in sem],
                "row_subjects": [r["subject"] for r in rows],
                "cos_rows": [
                    [round(float(v), 5) for v in (r["cos"] if tag == "real" else r["cos_shuf"])]
                    for r in rows
                ],
                "len_target_rows": [float(r["len_target"]) for r in rows],
                "ref_len_rows": [len(r["ref"].split()) for r in rows],
            }
        key_r = f"a{a}_b{b}_g{g}_real"
        key_s = f"a{a}_b{b}_g{g}_shuf"
        mr, ms = results[key_r], results[key_s]
        print(f"  a={a:<4} b={b:<4} g={g:<4} | real B1={100*mr['bleu_1']:5.2f} RF={100*mr['rouge1_f']:5.2f} "
              f"RFns={100*mr['rouge1_f_nostem']:5.2f} sem={mr['sem_cos']:+.3f} h5={mr['hit5_oracle']:.3f}"
              f" | shuf B1={100*ms['bleu_1']:5.2f} RFns={100*ms['rouge1_f_nostem']:5.2f}"
              f" sem={ms['sem_cos']:+.3f} h5={ms['hit5_oracle']:.3f}"
              f" | dSem={mr['sem_cos']-ms['sem_cos']:+.3f} dRF={100*(mr['rouge1_f_nostem']-ms['rouge1_f_nostem']):+5.2f}",
              flush=True)

    suffix = f"_topm{args.topm}" if args.topm else ""
    if args.pick != "cos":
        suffix += f"_{args.pick}_{args.len_src}{args.pick_scale:g}"
    if args.pred_adapt:
        suffix += f"_adapt{args.adapt_rank}"
    if args.single_k is not None:
        suffix += f"_k{args.single_k}"
    if args.channels != 105:
        suffix += f"_ch{args.channels}"
    if args.noise:
        suffix += f"_noise{args.noise}"
    if args.support_shift:
        suffix += "_supershift"
    out = Path(args.out) if args.out else Path(cfg["output_dir"]) / f"fold{fold.fold}" / f"calib_decode_{args.split}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[dump] {out}")


if __name__ == "__main__":
    main()
