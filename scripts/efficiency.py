"""Measure the closed-form WLE-CRD pipeline: calibration fit and inference cost.

Reports trainable parameters (no gradient training), the wall-clock of the shared
word map fit, the per-subject calibration fit from 100 support sentences, and
per-sentence inference (word prediction + candidate scoring), mirrored on the
actual fold-0 data.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.split import load_folds  # noqa: E402
from src.data.zuco import is_usable, load_datasets, normalize_1d  # noqa: E402
from src.utils.text_embeddings import TextEmbedder  # noqa: E402

WORD = re.compile(r"[a-z0-9']+")
toks = lambda t: WORD.findall(str(t).lower())
unit = lambda M: M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-8)


def ridge_fit(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/anchor_recipe.yaml")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--pca", type=int, default=200)
    ap.add_argument("--lam", type=float, default=100.0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    fold = {f.fold: f for f in load_folds(cfg["fold_manifest"])}[args.fold]
    eeg_type, bands = cfg["eeg_type"], cfg["bands"]
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))
    text_of = lambda p: str(dataset[p[0]][p[1]]["content"])

    def word_feats(pair):
        sample = dataset[pair[0]][pair[1]]
        if not is_usable(sample, eeg_type, bands):
            return None
        vecs, tokn = [], []
        for word in sample["word"]:
            raw = word.get("content")
            tok = toks(raw)[0] if raw and toks(raw) else None
            if tok is None:
                continue
            vec = np.concatenate([
                np.asarray(word["word_level_EEG"][eeg_type][eeg_type + band],
                           dtype=np.float32) for band in bands
            ])
            if vec.size != 105 * len(bands) or not np.isfinite(vec).all():
                continue
            vecs.append(normalize_1d(torch.from_numpy(vec)).numpy())
            tokn.append(tok)
        return (np.stack(vecs), tokn) if vecs else None

    t0 = time.perf_counter()
    Xw, tok_w = [], []
    for p in fold.train:
        r = word_feats(p)
        if r is not None:
            Xw.extend(r[0]); tok_w.extend(r[1])
    Xw = np.stack(Xw)
    t_feat = time.perf_counter() - t0

    t0 = time.perf_counter()
    mu, sd = Xw.mean(0), Xw.std(0) + 1e-6
    Z = (Xw - mu) / sd
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    V = Vt[: args.pca].T
    Zw = Z @ V
    Yw = unit(embedder.encode([str(t) for t in tok_w]).astype(np.float64))
    Wmap = ridge_fit(Zw, Yw, args.lam)
    t_shared = time.perf_counter() - t0

    subject = fold.test_subjects[0]
    supp = fold.support[subject]
    Xs, ts = [], []
    for p in supp:
        r = word_feats(p)
        if r is not None:
            Xs.extend(r[0]); ts.extend(r[1])
    Xs = np.stack(Xs)
    t0 = time.perf_counter()
    Ys = unit(embedder.encode(ts).astype(np.float64))
    Zs = ((Xs - mu) / sd) @ V
    Ws = ridge_fit(Zs, Ys, args.lam)
    t_calib = time.perf_counter() - t0

    corpus = sorted(set(Counter(text_of(p) for p in fold.train)))
    corpus_words = sorted({w for t in corpus for w in toks(t)})
    word_emb = unit(embedder.encode(corpus_words).astype(np.float64))
    widx = {w: i for i, w in enumerate(corpus_words)}
    cand_ids = [[widx[w] for w in toks(t) if w in widx] for t in corpus]

    test_pair = fold.test[0]
    vecs, _ = word_feats(test_pair)
    t0 = time.perf_counter()
    P = unit(((vecs - mu) / sd) @ V @ Ws)
    bag = np.array([np.max(P @ word_emb[ids].T, axis=1).mean() for ids in cand_ids])
    t_infer = time.perf_counter() - t0

    n_params = args.pca * 384 * 2 + Xw.shape[1] * args.pca
    print(f"train word tokens: {len(tok_w)}  vocab: {len(set(tok_w))}")
    print(f"feature extraction (preprocessing): {t_feat:.1f} s")
    print(f"shared map fit (SVD+ridge): {t_shared:.2f} s")
    print(f"per-subject calibration fit (100 support sentences, {len(ts)} words): "
          f"{t_calib*1000:.1f} ms")
    print(f"per-sentence inference ({len(vecs)} words, {len(corpus)} candidates): "
          f"{t_infer*1000:.2f} ms")
    print(f"trainable parameters: {n_params} "
          f"(shared {args.pca*384}, subject {args.pca*384}, PCA {Xw.shape[1]*args.pca})")


if __name__ == "__main__":
    main()
