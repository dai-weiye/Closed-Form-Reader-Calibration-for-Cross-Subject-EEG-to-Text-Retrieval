"""Eye-movement-only paired baseline: per-word fixation counts, no EEG.

For each ZuCo trial, observed per-word nFixations are compared with the
fixation-count profile predicted for each candidate sentence from word
length and corpus frequency. The paired real-versus-donor contrast then asks
whether eye movements alone can select the seen sentence.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.split import load_folds  # noqa: E402

WORD = re.compile(r"[a-z0-9']+")
BANDS = None
DATASETS = ["data/zuco/task2-NR/task2-NR-dataset.pickle",
            "data/zuco/task3-TSR/task3-TSR-dataset.pickle"]


def toks(text):
    return WORD.findall(str(text).lower())


def load_data():
    merged = {}
    for rel in DATASETS:
        with open(ROOT / rel, "rb") as f:
            d = pickle.load(f)
        for s, rows in d.items():
            merged.setdefault(s, []).extend(rows)
    return merged


def word_features(token, freq, pos, n):
    return [len(token), np.log(freq.get(token, 0) + 1),
            pos / max(1, n - 1)]


def observed_nfix(sample):
    entries = []
    for w in sample.get("word") or []:
        if not isinstance(w, dict):
            continue
        t = toks(w.get("content", ""))
        entries.append((t[0] if t else "",
                        int(w.get("nFixations", 0) or 0)))
    tokens = toks(sample["content"])
    vals, j = [], 0
    for t in tokens:
        if j < len(entries) and entries[j][0] == t:
            vals.append(entries[j][1])
            j += 1
        else:
            vals.append(np.nan)
    return np.asarray(vals, float)


def fit_predict(train_pairs, dataset, corpus_freq):
    X, y = [], []
    for pair in train_pairs:
        s = dataset[pair[0]][pair[1]]
        vals = observed_nfix(s)
        tokens = toks(s["content"])
        n = len(tokens)
        for i, (t, v) in enumerate(zip(tokens, vals)):
            if np.isfinite(v):
                X.append(word_features(t, corpus_freq, i, n))
                y.append(v)
    X = np.asarray(X)
    y = np.asarray(y)
    A = np.hstack([X, np.ones((len(X), 1))])
    w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ y)
    return w


def predict_tokens(tokens, w, freq):
    n = len(tokens)
    X = np.asarray([word_features(t, freq, i, n)
                    for i, t in enumerate(tokens)])
    A = np.hstack([X, np.ones((len(X), 1))])
    return A @ w


def resample(vals, n):
    v = vals[np.isfinite(vals)]
    if v.size < 2 or n < 2:
        return None
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(v)), v)


def corr(a, b):
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    cfg = json.load(open(ROOT / "data/manifests/zuco-nr-tsr-folds.json"))
    folds = {f.fold: f for f in load_folds(
        ROOT / "data/manifests/zuco-nr-tsr-folds.json")}
    dataset = load_data()
    out = {}
    for fold_id in sorted(folds):
        fold = folds[fold_id]
        train_texts = [str(dataset[s][i]["content"]) for s, i in fold.train]
        freq = Counter(t for text in train_texts for t in toks(text))
        w = fit_predict(fold.train, dataset, freq)
        corpus = sorted(set(train_texts))
        pred = {t: predict_tokens(toks(t), w, freq) for t in corpus}
        rows = []
        for subject in fold.test_subjects:
            for pair in fold.test:
                if pair[0] != subject:
                    continue
                s = dataset[pair[0]][pair[1]]
                vals = observed_nfix(s)
                rows.append((subject, np.asarray(fold.train, object),
                             vals, len(vals)))
        by_subj = {}
        for i, (sub, _, _, _) in enumerate(rows):
            by_subj.setdefault(sub, []).append(i)
        rs = np.random.RandomState(312 + fold_id)

        def score(obs, cand):
            r = resample(obs, len(cand))
            if r is None:
                return -1e9
            return corr(r, cand)

        for mode in ("global", "length"):
            perm = np.arange(len(rows))
            for idx in by_subj.values():
                if mode == "global":
                    perm[idx] = np.array(idx)[rs.permutation(len(idx))]
                else:
                    strata = {}
                    for i in idx:
                        strata.setdefault(rows[i][3], []).append(i)
                    for grp in strata.values():
                        grp = np.array(grp)
                        perm[grp] = grp[rs.permutation(len(grp))]
            aucs, gaps = [], []
            per_reader = {}
            for i, (sub, _, obs, _) in enumerate(rows):
                preds_r, preds_s = [], []
                donor = perm[i]
                for cand in corpus:
                    c = pred[cand]
                    preds_r.append(score(obs, c))
                    preds_s.append(score(rows[donor][2], c))
                preds_r = np.asarray(preds_r)
                preds_s = np.asarray(preds_s)
                aucs.append((preds_r > preds_s).mean()
                            + 0.5 * (preds_r == preds_s).mean())
                gaps.append(preds_r.max() - preds_s.max())
                per_reader.setdefault(sub, []).append(aucs[-1])
            per = {s: float(np.mean(v)) for s, v in per_reader.items()}
            key = f"fold{fold_id}_{mode}"
            out[key] = {"auc": float(np.mean(aucs)),
                        "gap": float(np.mean(gaps)),
                        "readers": sum(v > 0.5 for v in per.values()),
                        "n_readers": len(per), "per_reader": per}
            print(key, round(out[key]["auc"], 4),
                  round(out[key]["gap"], 4), out[key]["readers"],
                  "/", out[key]["n_readers"])
    json.dump(out, open(ROOT / "results/fixation_only.json", "w"), indent=1)


if __name__ == "__main__":
    main()
