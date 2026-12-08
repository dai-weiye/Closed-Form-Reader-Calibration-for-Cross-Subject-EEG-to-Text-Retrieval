"""Sentence-level semantic variant of the ChineseEEG paired audit.

A per-subject affine ridge maps the mean word feature of a sentence to its
BGE sentence embedding; test sentences are retrieved from a bank of
training-run sentences by cosine plus a length prior, and re-scored with a
same-subject donor sentence's predicted embedding. The subject-mean predicted
vector is removed, as in the word-bag variant.
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decode_chineseeeg import rouge1_f, toks, unit  # noqa: E402
from prepare_chineseeeg_text import build_words, read_lines  # noqa: E402

MODEL = "data/models/bge-small-zh"
PUNCT = set("，。！？；：、“”‘’《》（）…—·,.!?;:\"'()<>- \n")


def fit_map(F, Y, lam):
    mu, sd = F.mean(0), F.std(0) + 1e-3
    yb = Y.mean(0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        W = np.linalg.solve(
            ((F - mu) / sd).T @ ((F - mu) / sd) + lam * np.eye(F.shape[1]),
            ((F - mu) / sd).T @ (Y - yb))
    return mu, sd, W, yb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", nargs="+", required=True)
    ap.add_argument("--dir", default="data/chineseeeg")
    ap.add_argument("--feature-source", default="x", choices=["x", "b", "diff"])
    ap.add_argument("--lams", default="100,1000")
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--donor", default="len,chars,global")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/chineseeeg_sem")
    args = ap.parse_args()
    modes = [m.strip() for m in args.donor.split(",") if m.strip()]

    X, sub, run, word, sent = [], [], [], [], []
    for p in args.feats:
        z = np.load(p, allow_pickle=True)
        F = z["X"].astype(np.float64)
        if args.feature_source != "x" and "XB" in z.files:
            B = z["XB"].astype(np.float64)
            F = B if args.feature_source == "b" else F - B
        X.append(F)
        sub.append(z["subject"].astype(str))
        run.append(z["run"].astype(int))
        word.append(z["word"].astype(str))
        sent.append(z["sentence"].astype(int))
    X = np.concatenate(X)
    sub = np.concatenate(sub)
    run = np.concatenate(run)
    sent = np.concatenate(sent)
    print(f"rows {X.shape} subjects={len(set(sub))}", flush=True)

    sent_words, run_texts = {}, {}
    for r in sorted(set(run.tolist())):
        lines = read_lines(Path(args.dir) / "stimuli" /
                           f"segmented_Chinense_novel_run_{r}.xlsx")
        wl, _ = build_words(lines)
        run_texts[r] = "".join(lines[1:])
        for w in wl:
            sent_words.setdefault(r * 100000 + w["sentence"], []).append(
                (w["a"], w["b"]))
    texts = {k: run_texts[k // 100000][min(a for a, _ in v):max(b for _, b in v)]
             for k, v in sent_words.items()}
    keys = sorted(texts)

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(MODEL)
    E = unit(enc.encode([texts[k] for k in keys]).astype(np.float64))
    S = dict(zip(keys, E))
    nwords = {k: len(toks(texts[k])) for k in keys}
    nchars = {k: sum(1 for c in texts[k] if c not in PUNCT) for k in keys}

    grp = defaultdict(list)
    for i, (s, k) in enumerate(zip(sub, sent)):
        grp[(s, k)].append(i)

    lams = [float(v) for v in args.lams.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    rows_out = {m: [] for m in modes}
    reader_delta = {m: defaultdict(list) for m in modes}

    for fi, test_run in enumerate(sorted(set(run.tolist()))):
        test_keys = [k for k in keys if k // 100000 == test_run]
        train_keys = [k for k in keys if k // 100000 != test_run]
        B = np.stack([S[k] for k in train_keys])
        BL = np.array([nwords[k] for k in train_keys], float)
        BC = np.array([nchars[k] for k in train_keys], float)
        BT = [texts[k] for k in train_keys]

        # per-subject sentence features
        feats = {}
        for s in sorted(set(sub)):
            for k in keys:
                idx = grp.get((s, k), [])
                if len(idx) >= args.min_words:
                    feats[(s, k)] = X[idx].mean(0)

        maps = {}
        for s in sorted(set(sub)):
            tr = [k for k in train_keys if (s, k) in feats]
            if len(tr) < 25:
                continue
            F = np.stack([feats[(s, k)] for k in tr])
            Y = np.stack([S[k] for k in tr])
            best = (None, -2.0)
            for lam in lams:
                ks = np.array(tr)
                perm = np.random.RandomState(args.seed + 53).permutation(len(ks))
                chunks = [set(ks[perm[c::5]]) for c in range(5)]
                cs = []
                for ch in chunks:
                    ho = np.array([t in ch for t in tr])
                    fit = ~ho
                    if fit.sum() < 10 or ho.sum() == 0:
                        continue
                    mu, sd, W, yb = fit_map(F[fit], Y[fit], lam)
                    P = unit(((F[ho] - mu) / sd) @ W + yb)
                    cs.append(float((P * Y[ho]).sum(1).mean()))
                if cs and np.mean(cs) > best[1]:
                    best = (lam, float(np.mean(cs)))
            lam = best[0] if best[0] is not None else 100.0
            mu, sd, W, yb = fit_map(F, Y, lam)
            Pm = unit(((F - mu) / sd) @ W + yb).mean(0)
            maps[s] = (mu, sd, W, yb, Pm)

        scache = {}

        def svec(text):
            v = scache.get(text)
            if v is None:
                v = unit(enc.encode([text])[0])
                scache[text] = v
            return v

        trials = []
        for s in sorted(set(sub)):
            if s not in maps:
                continue
            mu, sd, W, yb, Pm = maps[s]
            for k in test_keys:
                if (s, k) not in feats:
                    continue
                q = unit(((feats[(s, k)] - mu) / sd) @ W + yb - Pm)
                trials.append(dict(uid=s, key=k, q=q, ref=texts[k],
                                   n=nwords[k], C=nchars[k]))
        print(f"fold{fi}: test={len(test_keys)} trials={len(trials)}", flush=True)
        if not trials:
            continue

        def predict(q, t, mode):
            pen = (-np.abs(BC - t["C"]) / max(1.0, t["C"]) if mode == "chars"
                   else -np.abs(BL - t["n"]) / max(1.0, t["n"]))
            return BT[int(np.argmax(B @ q + args.gamma * pen))]

        for t in trials:
            t["pred"] = predict(t["q"], t, "len")

        by_s = defaultdict(list)
        for t in trials:
            by_s[t["uid"]].append(t)

        for mode in modes:
            donors = {}
            for s, ts in by_s.items():
                for t in ts:
                    pool = [u for u in ts if u is not t and u["key"] != t["key"]]
                    if not pool:
                        donors[id(t)] = None
                        continue
                    if mode == "len":
                        cand = [u for u in pool if abs(u["n"] - t["n"]) <= 2] or pool
                        donors[id(t)] = min(cand, key=lambda u: abs(u["n"] - t["n"]))
                    elif mode == "chars":
                        cand = [u for u in pool if abs(u["C"] - t["C"]) <= 4] or pool
                        donors[id(t)] = min(cand, key=lambda u: abs(u["C"] - t["C"]))
                    else:
                        donors[id(t)] = pool[rng.randint(len(pool))]

            re_r1, sh_r1, re_sm, sh_sm, rr = [], [], [], [], defaultdict(list)
            row_keys, row_uids = [], []
            for t in trials:
                d = donors[id(t)]
                if d is None:
                    continue
                pred_d = predict(d["q"], t, "chars" if mode == "chars" else "len")
                a = float(S[t["key"]] @ svec(t["pred"]))
                b = float(S[t["key"]] @ svec(pred_d))
                re_r1.append(100 * rouge1_f(t["pred"], t["ref"]))
                sh_r1.append(100 * rouge1_f(pred_d, t["ref"]))
                re_sm.append(a)
                sh_sm.append(b)
                rr[t["uid"]].append(a - b)
                reader_delta[mode][t["uid"]].append(a - b)
                row_keys.append(t["key"])
                row_uids.append(t["uid"])
            re_r1, sh_r1 = np.array(re_r1), np.array(sh_r1)
            re_sm, sh_sm = np.array(re_sm), np.array(sh_sm)
            pen = re_sm - sh_sm
            conc = float((pen > 0).mean() + 0.5 * (pen == 0).mean())
            readers = sum(1 for v in rr.values() if np.mean(v) > 0)
            np.savez(out_dir / f"{mode}_rows_f{fi}.npz",
                     real_r1=np.array(re_r1), shuf_r1=np.array(sh_r1),
                     real_sem=np.array(re_sm), shuf_sem=np.array(sh_sm),
                     key=np.array(row_keys), uid=np.array(row_uids))
            rows_out[mode].append(dict(
                fold=fi, donor=mode, trials=len(re_r1),
                real_r1=round(float(re_r1.mean()), 3),
                shuf_r1=round(float(sh_r1.mean()), 3),
                gap=round(float(re_r1.mean() - sh_r1.mean()), 3),
                real_sem=round(float(re_sm.mean()), 4),
                shuf_sem=round(float(sh_sm.mean()), 4),
                conc=round(conc, 4), readers=f"{readers}/{len(rr)}"))
            print(rows_out[mode][-1], flush=True)

    for mode in modes:
        rows = rows_out[mode]
        if not rows:
            continue
        with open(out_dir / f"{mode}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        pos = sum(1 for v in reader_delta[mode].values() if np.mean(v) > 0)
        print(f"[{mode}] gap {np.mean([r['gap'] for r in rows]):+.3f} "
              f"folds pos {sum(1 for r in rows if r['gap'] > 0)}/{len(rows)} "
              f"subjects {pos}/{len(reader_delta[mode])}")


if __name__ == "__main__":
    main()
