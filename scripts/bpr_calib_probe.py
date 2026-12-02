"""BPR-style dual-encoder retrieval baseline with reader calibration.

Trains a sentence-level MLP from mean word band power to frozen MiniLM
sentence embeddings with multi-positive InfoNCE and one hard negative per
anchor. At test time, compares a shared encoder with a per-reader embedding
ridge fitted on support sentences, and reports the same paired AUC / 4-way
diagnostic used in the paper.

Usage: python scripts/bpr_calib_probe.py --config configs/anchor_recipe.yaml --fold 0
"""
from __future__ import annotations

import argparse
import json
import sys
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temp", type=float, default=0.07)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--calib-k", type=int, default=50)
    parser.add_argument("--calib-lam", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    fold = {f.fold: f for f in load_folds(cfg["fold_manifest"])}[args.fold]
    eeg_type, bands = cfg["eeg_type"], cfg["bands"]
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))

    cache = {}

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
                        np.asarray(word["word_level_EEG"][eeg_type][eeg_type + b],
                                   dtype=np.float32)
                        for b in bands
                    ])
                    vecs.append(normalize_1d(torch.from_numpy(vec)).numpy())
                cache[pair] = np.mean(vecs, 0)
        return cache[pair]

    text_of = lambda p: str(dataset[p[0]][p[1]]["content"])

    train_pairs = [p for p in fold.train if feat(p) is not None]
    Xo = np.stack([feat(p) for p in train_pairs])
    co = [text_of(p) for p in train_pairs]
    corpus = sorted(set(co))
    corpus_emb = unit(embedder.encode(corpus).astype(np.float64))
    tid = {t: i for i, t in enumerate(corpus)}
    labels = np.array([tid[t] for t in co])

    mu, sd = Xo.mean(0), Xo.std(0) + 1e-6
    X = torch.tensor((Xo - mu) / sd, dtype=torch.float32)
    Y = torch.tensor(unit(embedder.encode(co).astype(np.float64)), dtype=torch.float32)
    Yc = torch.tensor(corpus_emb, dtype=torch.float32)
    labels_t = torch.tensor(labels)

    model = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], args.hidden),
        torch.nn.GELU(),
        torch.nn.LayerNorm(args.hidden),
        torch.nn.Linear(args.hidden, Y.shape[1]),
    )

    def encode(t):
        return torch.nn.functional.normalize(model(t), dim=-1)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n = X.shape[0]
    for epoch in range(args.epochs):
        order = torch.randperm(n)
        total, count = 0.0, 0
        for start in range(0, n, args.batch):
            idx = order[start:start + args.batch]
            z = encode(X[idx])
            y = Y[idx]
            lab = labels_t[idx]
            sim = z @ y.T / args.temp
            pos = (lab[:, None] == lab[None, :]).float()
            # one hard negative: closest corpus sentence with a different label
            cs = z @ Yc.T
            same = (lab[:, None] == torch.arange(len(corpus))[None, :])
            cs = cs.masked_fill(same, -1e9)
            hard = Yc[cs.argmax(1)]
            sim_h = (z * hard).sum(1, keepdim=True) / args.temp
            logits = torch.cat([sim, sim_h], dim=1)
            pos = torch.cat([pos, torch.zeros(pos.shape[0], 1)], dim=1)
            logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            loss = -(logp * pos).sum(1) / pos.sum(1).clamp_min(1)
            loss = loss.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            count += 1
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{args.epochs} loss={total/max(1,count):.4f}", flush=True)

    results = {}
    all_true, all_shuf, all_sub = [], [], []

    def nway4(pt, yt, ys, seed=0, draws=200):
        r = np.random.RandomState(seed)
        ar = np.sum(pt * yt, axis=1)
        br = np.sum(pt * ys, axis=1)
        n = len(ar)
        if n <= 4:
            return None
        acc = []
        for _ in range(draws):
            perm = r.permutation(n)
            hits = []
            for i in range(n):
                idx = [perm[(i + 1) % n], perm[(i + 2) % n], perm[(i + 3) % n]]
                hits.append(ar[i] > br[idx].max())
            acc.append(np.mean(hits))
        return 100 * float(np.mean(acc))

    for subject in sorted(fold.test_subjects):
        supp = [p for p in fold.support.get(subject, []) if feat(p) is not None]
        test = [p for p in fold.test if p[0] == subject and feat(p) is not None]
        if not supp or not test:
            continue
        Xs = np.stack([feat(p) for p in supp])
        Xt = np.stack([feat(p) for p in test])
        mu_s = Xs.mean(0)
        Xs = (Xs - mu_s - mu) / sd
        Xt = (Xt - mu_s - mu) / sd
        with torch.no_grad():
            Ps = encode(torch.tensor(Xs, dtype=torch.float32)).numpy()
            Pt = encode(torch.tensor(Xt, dtype=torch.float32)).numpy()
        Ys = unit(embedder.encode([text_of(p) for p in supp]).astype(np.float64))
        Yt = unit(embedder.encode([text_of(p) for p in test]).astype(np.float64))

        k = min(args.calib_k, len(Ps))
        Xc, Yc_s = Ps[:k], Ys[:k]
        R = np.linalg.solve(Xc.T @ Xc + args.calib_lam * np.eye(Xc.shape[1]), Xc.T @ Yc_s)
        for name, P in (("shared", Pt), ("calibrated", unit(Pt @ R))):
            perm = rng.permutation(len(Yt))
            ys = Yt[perm]
            c_true = np.sum(P * Yt, axis=1)
            c_shuf = np.sum(P * ys, axis=1)
            auc = float(np.mean(c_true[:, None] > c_shuf[None, :]))
            acc4 = nway4(P, Yt, ys, seed=args.seed)
            preds = [corpus[i] for i in (P @ corpus_emb.T).argmax(1)]
            m = compute_metrics(preds, [text_of(p) for p in test])
            key = f"{subject}|{name}"
            results[key] = {
                "n": len(test), "auc": round(auc, 4), "nway4": round(acc4, 2) if acc4 else None,
                "bleu_1": round(100 * float(m["bleu_1"]), 2),
                "rouge1_f": round(100 * float(m["rouge1_f"]), 2),
            }
            if name == "shared":
                all_true.extend(c_true.tolist()); all_shuf.extend(c_shuf.tolist())
                all_sub.extend([subject] * len(c_true))
            print(f"[{subject}] {name:10s} AUC={auc:.3f} 4way={acc4:.1f} "
                  f"B1={100*m['bleu_1']:.2f} RF={100*m['rouge1_f']:.2f}", flush=True)

    # aggregate reader means (not pooled rows)
    for name in ("shared", "calibrated"):
        vals = [v for k, v in results.items() if k.endswith("|" + name)]
        if not vals:
            continue
        print(f"MEAN {name:10s} AUC={np.mean([v['auc'] for v in vals]):.3f} "
              f"4way={np.mean([v['nway4'] for v in vals]):.1f} "
              f"B1={np.mean([v['bleu_1'] for v in vals]):.2f} "
              f"RF={np.mean([v['rouge1_f'] for v in vals]):.2f} readers={len(vals)}")

    out = Path(args.out) if args.out else Path(cfg["output_dir"]) / f"fold{args.fold}" / "bpr_calib_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[dump] {out}")


if __name__ == "__main__":
    main()
