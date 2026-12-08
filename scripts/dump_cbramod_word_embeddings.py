"""Fit the closed-form reader map on frozen CBraMod features.

For each fold, a per-reader ridge maps the reader's support-word CBraMod
features to frozen MiniLM word vectors; the map is then applied to the reader's
test sentences and dumped as a `wbag_decode --word-emb-cache` npz.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import yaml

WORD = re.compile(r"[a-z0-9']+")


def has_token(w):
    return bool(WORD.findall(str(w).lower()))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.split import load_folds  # noqa: E402
from src.data.zuco import load_datasets  # noqa: E402
from src.utils.text_embeddings import TextEmbedder  # noqa: E402


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def ridge_fit(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/anchor_recipe.yaml")
    ap.add_argument("--features", default="data/cache_local/cbramod_words.npz")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="test")
    ap.add_argument("--lams", default="1,10,100")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    fold = next(f for f in load_folds(cfg["fold_manifest"])
                if f.fold == args.fold)
    with np.load(args.features) as z:
        feat = {k: z[k] for k in z.files}
    dataset = load_datasets(cfg["dataset_pickles"])
    train_texts = {str(dataset[s][i]["content"]) for s, i in fold.train}
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))
    rng = np.random.RandomState(args.seed * 7919 + args.fold)
    lams = [float(v) for v in args.lams.split(",")]

    def rows(subject, idx):
        mask = feat[f"{subject}_sent_idx"] == idx
        x = feat[f"{subject}_x"][mask].astype(np.float64)
        w = [str(v) for v in feat[f"{subject}_words"][mask]]
        keep = [i for i, v in enumerate(w) if has_token(v)]
        return x[keep], [w[i] for i in keep]

    out = {}
    for subject in fold.test_subjects:
        # Match the decoder's `--test-support all`: every sentence this reader
        # read whose text is in the training bank is available for calibration.
        sup = [(subject, idx) for idx, sample in enumerate(dataset[subject])
               if sample and str(sample.get("content")) in train_texts]
        if len(sup) < 20:
            continue
        parts, at = [], []
        pos = 0
        for pair in sup:
            f, w = rows(*pair)
            if len(f) == 0:
                continue
            parts.append((f, w))
            at.append((pos, pos + len(w)))
            pos += len(w)
        Fs = np.concatenate([p[0] for p in parts])
        ws = [w for p in parts for w in p[1]]
        # The decoder fits its map against lowercase word tokens, not the
        # punctuated surface forms, so the ridge targets must be tokens.
        tokn = [WORD.findall(w.lower())[0] for w in ws]
        Ys = unit(embedder.encode(tokn).astype(np.float64))

        vocab = sorted(set(tokn))
        vid = {w: i for i, w in enumerate(vocab)}
        V = unit(embedder.encode(vocab).astype(np.float64))

        order = rng.permutation(len(parts))
        chunks = np.array_split(order, args.cv_folds)
        best = (10.0, -1.0)
        for lam in lams:
            hits, rrs = [], []
            for k in range(args.cv_folds):
                ho = set(chunks[k].tolist())
                fit_idx, ho_idx = [], []
                for ci in range(len(parts)):
                    a, b = at[ci]
                    (ho_idx if ci in ho else fit_idx).extend(range(a, b))
                mu = Fs[fit_idx].mean(0)
                sd = Fs[fit_idx].std(0) + 1e-3
                W = ridge_fit((Fs[fit_idx] - mu) / sd, Ys[fit_idx], lam)
                P = unit(((Fs[ho_idx] - mu) / sd) @ W)
                sim = P @ V.T
                true = np.array([vid[tokn[i]] for i in ho_idx])
                pred = sim.argmax(1)
                hits.append(float((pred == true).mean()))
                rank = np.array([np.where(np.argsort(-sim[r]) == t)[0][0]
                                 for r, t in enumerate(true)])
                rrs.extend((1.0 / (rank + 1.0)).tolist())
            w1 = float(np.mean(hits))
            mrr = float(np.mean(rrs))
            print(f"[{subject}] lam={lam:g} cv-W@1={w1:.4f} mrr={mrr:.4f}",
                  flush=True)
            if w1 > best[1]:
                best = (lam, w1)
        lam = best[0]
        mu = Fs.mean(0)
        sd = Fs.std(0) + 1e-3
        W = ridge_fit((Fs - mu) / sd, Ys, lam)
        print(f"[{subject}] support={len(ws)} vocab={len(vocab)} "
              f"chosen lam={lam:g}", flush=True)

        for split in args.splits.split(","):
            pairs = (list(fold.support.get(subject, [])) if split == "support"
                     else list(getattr(fold, split)))
            pairs = [(s, i) for s, i in pairs if s == subject]
            for pair in sorted(set(pairs)):
                f, w = rows(*pair)
                if len(f) == 0:
                    continue
                emb = unit(((f - mu) / sd) @ W)
                out[f"{subject}|{pair[1]}"] = (np.array(w, dtype=object),
                                               emb.astype(np.float32))

    arrays = {}
    for key, (w, e) in out.items():
        arrays[f"{key}__words"] = w
        arrays[f"{key}__emb"] = e
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(f"wrote {args.out} pairs={len(out)}", flush=True)


if __name__ == "__main__":
    main()
