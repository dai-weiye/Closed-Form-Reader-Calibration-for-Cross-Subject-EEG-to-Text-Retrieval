"""Paired-donor sentence audit for ChineseEEG word features.

Per-subject affine ridge maps word band-power features to BGE-small-zh word
vectors (lambda selected by sentence-grouped CV top-1). Test sentences from
held-out runs are decoded over a bank of training-run sentences by word-bag
MaxSim plus a length prior, and re-scored with same-subject donor sentences
matched on word count, character count, or the global pool.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jieba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_chineseeeg_text import PUNCT, read_lines  # noqa: E402

MODEL = "data/models/bge-small-zh"


def toks(text):
    return [w for w in jieba.lcut(str(text)) if w and w not in PUNCT
            and not all(c in PUNCT for c in w)]


def rouge1_f(pred, ref):
    p, r = toks(pred), toks(ref)
    if not p or not r:
        return 0.0
    pc, rc = Counter(p), Counter(r)
    ov = sum(min(pc[w], rc[w]) for w in pc)
    prec, rec = ov / len(p), ov / len(r)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def ridge(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def fit_map(F, Y, lam):
    mu, sd = F.mean(0), F.std(0) + 1e-3
    yb = Y.mean(0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        W = ridge((F - mu) / sd, Y - yb, lam)
    return mu, sd, W, yb


class Bank:
    def __init__(self, texts, word_embs, emb, gamma):
        self.text = []
        flat, starts, lens = [], [], []
        cpos = []
        for txt, E, C in zip(texts, word_embs, [len(t) for t in texts]):
            if not E:
                continue
            starts.append(len(flat))
            lens.append(len(E))
            cpos.append(C)
            flat.extend(E)
            self.text.append(txt)
        self.flat = np.asarray(flat, dtype=np.float64)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.lens = np.asarray(lens, dtype=float)
        self.cpos = np.asarray(cpos, dtype=float)
        self.emb = unit(emb)
        self.gamma = gamma

    def predict(self, P, L, C, mode="len"):
        if len(P) == 0:
            return self.text[0]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            S = P @ self.flat.T
        mx = np.maximum.reduceat(S, self.starts, axis=1)
        sim = mx.mean(axis=0)[: len(self.text)]
        if mode == "chars":
            pen = -np.abs(self.cpos - C) / max(1.0, C)
        else:
            pen = -np.abs(self.lens - L) / max(1.0, L)
        return self.text[int(np.argmax(sim + self.gamma * pen))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", nargs="+", required=True,
                    help="one npz per subject from build_chineseeeg.py")
    ap.add_argument("--dir", default="data/chineseeeg")
    ap.add_argument("--feature-source", default="x",
                    choices=["x", "b", "diff"],
                    help="x=word window, b=pre-onset baseline, diff=x-b")
    ap.add_argument("--center-pred", action="store_true",
                    help="remove the subject's mean predicted vector")
    ap.add_argument("--center-mode", default="all",
                    choices=["all", "first", "last", "odd", "even"],
                    help="training runs used to estimate the centering mean")
    ap.add_argument("--split", choices=["run", "sentence"], default="run")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--lams", default="1,10,100,1000")
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--donor", default="len,chars,global")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/chineseeeg_audit")
    args = ap.parse_args()
    modes = [m.strip() for m in args.donor.split(",") if m.strip()]

    X, subj, run, word, sent = [], [], [], [], []
    for path in args.feats:
        z = np.load(path, allow_pickle=True)
        F = z["X"].astype(np.float64)
        if args.feature_source != "x" and "XB" in z.files:
            B = z["XB"].astype(np.float64)
            F = B if args.feature_source == "b" else F - B
        X.append(F)
        subj.append(z["subject"].astype(str))
        run.append(z["run"].astype(int))
        word.append(z["word"].astype(str))
        sent.append(z["sentence"].astype(int))
    X = np.concatenate(X)
    subj = np.concatenate(subj)
    run = np.concatenate(run)
    word = np.concatenate(word)
    sent = np.concatenate(sent)
    print(f"rows {X.shape} subjects={len(set(subj))} runs={sorted(set(run))}",
          flush=True)

    # sentence texts from the stimulus templates (exact reading order)
    from prepare_chineseeeg_text import build_words
    sent_words = {}
    run_texts = {}
    for r in sorted(set(run.tolist())):
        lines = read_lines(Path(args.dir) / "stimuli" /
                           f"segmented_Chinense_novel_run_{r}.xlsx")
        words_lines, _ = build_words(lines)
        run_texts[r] = "".join(lines[1:])
        for w in words_lines:
            key = r * 100000 + w["sentence"]
            sent_words.setdefault(key, []).append((w["a"], w["b"], w["word"]))
    texts = {}
    for k, v in sent_words.items():
        a = min(x[0] for x in v)
        b = max(x[1] for x in v)
        texts[k] = run_texts[k // 100000][a:b]
    sent_keys = sorted(texts)
    print(f"sentences {len(sent_keys)}", flush=True)

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(MODEL)
    vocab = sorted(set(word))
    Vw = unit(enc.encode(vocab).astype(np.float64))
    wvec = dict(zip(vocab, Vw))
    vid = {w: i for i, w in enumerate(vocab)}
    svec = dict(zip(sent_keys, unit(enc.encode(
        [texts[k] for k in sent_keys]).astype(np.float64))))
    print(f"vocab {len(vocab)}", flush=True)

    # (subject, sentence) -> row indices
    grp = defaultdict(list)
    for i, (s, k) in enumerate(zip(subj, sent)):
        grp[(s, k)].append(i)

    # folds over sentences or runs
    rng = np.random.RandomState(args.seed)
    if args.split == "run":
        runs = sorted(set(run.tolist()))
        folds = [{k for k in sent_keys if k // 100000 == r} for r in runs]
    else:
        perm = rng.permutation(len(sent_keys))
        folds = [{sent_keys[i] for i in perm[k::args.folds]}
                 for k in range(args.folds)]

    lams = [float(v) for v in args.lams.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_out = {m: [] for m in modes}
    reader_delta = {m: defaultdict(list) for m in modes}

    for fi, test_keys in enumerate(folds):
        train_keys = set(sent_keys) - test_keys
        bank_keys = sorted(train_keys)
        B = Bank([texts[k] for k in bank_keys],
                 [[wvec[w] for w in toks(texts[k])] for k in bank_keys],
                 [svec[k] for k in bank_keys], args.gamma)

        maps = {}
        for s in sorted(set(subj)):
            sup = np.array([i for (ss, k), idx in grp.items()
                            if ss == s and k in train_keys for i in idx])
            if len(sup) < 100:
                continue
            F = X[sup]
            Y = np.stack([wvec[word[i]] for i in sup])
            best = (None, -1.0)
            for lam in lams:
                # cheap sentence-grouped CV: 5 chunks of support sentences
                ks = sorted({int(sent[i]) for i in sup})
                perm = np.random.RandomState(args.seed + 31).permutation(len(ks))
                chunks = [set(np.array(ks)[perm[c::5]]) for c in range(5)]
                hits = []
                for ch in chunks:
                    ho = np.array([int(sent[i]) in ch for i in sup])
                    tr = ~ho
                    if tr.sum() < 50 or ho.sum() == 0:
                        continue
                    mu, sd, W, yb = fit_map(F[tr], Y[tr], lam)
                    P = ((F[ho] - mu) / sd) @ W + yb
                    if args.center_pred:
                        P = P - ((F[tr] - mu) / sd @ W + yb).mean(0)
                    P = unit(P)
                    true = np.array([vid[word[i]] for i in sup[ho]])
                    hits.append(float(((P @ Vw.T).argmax(1) == true).mean()))
                if hits and np.mean(hits) > best[1]:
                    best = (lam, float(np.mean(hits)))
            lam = best[0] if best[0] is not None else 100.0
            maps[s] = (lam, fit_map(F, Y, lam))

        trials = []
        for s in sorted(set(subj)):
            if s not in maps:
                continue
            for k in sorted(test_keys):
                idx = grp.get((s, k), [])
                if len(idx) < args.min_words:
                    continue
                mu, sd, W, yb = maps[s][1]
                P = ((X[idx] - mu) / sd) @ W + yb
                if args.center_pred:
                    tr_idx = np.array([i for (ss, k), ii in grp.items()
                                       if ss == s and k in train_keys
                                       for i in ii])
                    runs_present = sorted(set(run[tr_idx].tolist()))
                    if args.center_mode == "first":
                        use_runs = runs_present[:1]
                    elif args.center_mode == "last":
                        use_runs = runs_present[-1:]
                    elif args.center_mode == "odd":
                        use_runs = runs_present[::2]
                    elif args.center_mode == "even":
                        use_runs = runs_present[1::2]
                    else:
                        use_runs = runs_present
                    use_idx = tr_idx[np.isin(run[tr_idx], use_runs)]
                    Pm = (((X[use_idx] - mu) / sd) @ W + yb).mean(0)
                    P = P - Pm
                P = unit(P)
                ref = texts[k]
                n = len(toks(ref))
                C = sum(1 for c in ref if c not in PUNCT)
                trials.append(dict(uid=s, key=k, P=P, ref=ref, n=n, C=C))
        print(f"fold{fi}: test sentences={len(test_keys)} trials={len(trials)}",
              flush=True)
        if not trials:
            continue

        scache = {}

        def svec_of(text):
            v = scache.get(text)
            if v is None:
                v = unit(enc.encode([text], normalize_embeddings=True)[0]
                         .astype(np.float64))
                scache[text] = v
            return v

        def predict(P, t, mode="len"):
            return B.predict(P, float(t["n"]), float(t["C"]), mode)

        for t in trials:
            t["pred"] = predict(t["P"], t, "len")

        by_subj = defaultdict(list)
        for t in trials:
            by_subj[t["uid"]].append(t)

        for mode in modes:
            mode_bank = "chars" if mode == "chars" else "len"
            donors = {}
            for s, ts in by_subj.items():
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
                pred_d = predict(d["P"], t, mode_bank)
                a = float(svec[t["key"]] @ svec_of(t["pred"]))
                b = float(svec[t["key"]] @ svec_of(pred_d))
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
        print(f"[{mode}] mean gap {np.mean([r['gap'] for r in rows]):+.3f} "
              f"folds pos {sum(1 for r in rows if r['gap'] > 0)}/{len(rows)} "
              f"subjects {pos}/{len(reader_delta[mode])}")
        with open(out_dir / f"{mode}_readers.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["subject", "n", "mean_sem_delta"])
            for r_, v in sorted(reader_delta[mode].items()):
                w.writerow([r_, len(v), round(float(np.mean(v)), 5)])


if __name__ == "__main__":
    main()
