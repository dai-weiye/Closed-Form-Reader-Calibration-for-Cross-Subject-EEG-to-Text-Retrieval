"""Word-identification CV (top-1) for ChineseEEG feature variants."""
from __future__ import annotations

import argparse
import glob

import numpy as np
from sentence_transformers import SentenceTransformer


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="data/chineseeeg/features/feat_sub-*.npz")
    ap.add_argument("--model", default="data/models/bge-small-zh")
    ap.add_argument("--lams", default="100,1000")
    args = ap.parse_args()
    enc = SentenceTransformer(args.model)
    Xs, Xb, sub, run, word = [], [], [], [], []
    for p in sorted(glob.glob(args.glob)):
        z = np.load(p, allow_pickle=True)
        Xs.append(z["X"].astype(np.float64))
        Xb.append(z["XB"].astype(np.float64) if "XB" in z.files else None)
        sub.append(z["subject"].astype(str))
        run.append(z["run"].astype(int))
        word.append(z["word"].astype(str))
    Xs = np.concatenate(Xs)
    Xb = np.concatenate(Xb) if all(v is not None for v in Xb) else None
    sub = np.concatenate(sub)
    run = np.concatenate(run)
    word = np.concatenate(word)
    vocab = sorted(set(word))
    V = unit(enc.encode(vocab).astype(np.float64))
    vid = {w: i for i, w in enumerate(vocab)}
    print(f"rows {Xs.shape} vocab {len(vocab)} chance {1/len(vocab):.5f}")
    lams = [float(v) for v in args.lams.split(",")]
    variants = {"x": Xs}
    if Xb is not None:
        variants["b"] = Xb
        variants["diff"] = Xs - Xb
    for name, X in variants.items():
        out = {}
        for lam in lams:
            hits = []
            for r in (1, 2, 3):
                tr, te = run != r, run == r
                for s in sorted(set(sub)):
                    a = tr & (sub == s)
                    b = te & (sub == s)
                    if a.sum() < 200 or b.sum() < 50:
                        continue
                    F = X[a]
                    Y = V[[vid[w] for w in word[a]]]
                    mu, sd = F.mean(0), F.std(0) + 1e-3
                    yb = Y.mean(0)
                    Z = (F - mu) / sd
                    with np.errstate(divide="ignore", over="ignore",
                                     invalid="ignore"):
                        W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]),
                                            Z.T @ (Y - yb))
                    P = ((X[b] - mu) / sd) @ W + yb
                    T = np.array([vid[w] for w in word[b]])
                    hits.append(((unit(P) @ V.T).argmax(1) == T).mean())
            out[lam] = float(np.mean(hits))
        print(name, {k: round(v, 5) for k, v in out.items()})


if __name__ == "__main__":
    main()
