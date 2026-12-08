"""Train a neural sentence-retrieval encoder and audit it with donor EEG.

The encoder is a small Transformer over frozen CBraMod word features, trained
end-to-end with an InfoNCE objective over the training-sentence bank under the
same reader- and text-disjoint folds as the closed-form decoder.  At test time
each reader's features are standardized on their support sentences, then the
real recording and a matched donor recording are retrieved independently.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.split import load_folds  # noqa: E402
from src.data.zuco import load_datasets  # noqa: E402
from src.utils.text_embeddings import TextEmbedder  # noqa: E402

WORD = re.compile(r"[a-z0-9']+")
SCORER = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)


def toks(text):
    return WORD.findall(str(text).lower())


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def text_of(dataset, subj, idx):
    return str(dataset[subj][idx].get("content", "")).strip()


class SeqRetriever(nn.Module):
    def __init__(self, in_dim: int, dim: int, layers: int, heads: int,
                 out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout, batch_first=True, norm_first=True,
            activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.word_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, out_dim))

    def forward(self, x, mask):
        h = self.proj(x)
        h = self.encoder(h, src_key_padding_mask=~mask)
        words = F.normalize(self.word_head(h), dim=-1)
        m = mask.float().unsqueeze(-1)
        pooled = (words * m).sum(1) / m.sum(1).clamp(min=1.0)
        return F.normalize(pooled, dim=-1), words


def load_cache(path):
    z = np.load(path)
    subjects = sorted({k.rsplit("_", 2)[0] for k in z.files
                       if k.endswith("_x")})
    data = {}
    for s in subjects:
        x, words, idx = z[f"{s}_x"], z[f"{s}_words"], z[f"{s}_sent_idx"]
        order = np.argsort(idx, kind="stable")
        groups = {}
        for i in order:
            groups.setdefault(int(idx[i]), []).append(i)
        data[s] = {
            j: (x[np.asarray(rows)].astype(np.float32),
                [str(words[r]) for r in rows])
            for j, rows in groups.items()
        }
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/anchor_recipe.yaml")
    ap.add_argument("--features", default="data/cache_local/cbramod_words.npz")
    ap.add_argument("--reading-times", default="data/reading_times.pkl")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--word-weight", type=float, default=0.5)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--pseudo-val-subjects", type=int, default=2)
    ap.add_argument("--calib-epochs", type=int, default=5)
    ap.add_argument("--calib-batch", type=int, default=16)
    ap.add_argument("--calib-lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default="outputs/sent_retrieval")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    fold = next(f for f in load_folds(cfg["fold_manifest"])
                if f.fold == args.fold)
    cache = load_cache(args.features)
    times = pickle.load(open(args.reading_times, "rb"))
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))

    bank_texts = sorted({text_of(dataset, s, i) for s, i in fold.train})
    bank_index = {t: k for k, t in enumerate(bank_texts)}
    bank_bags = np.stack([
        unit(unit(embedder.encode(toks(t)).astype(np.float64)).mean(0))
        for t in bank_texts
    ])
    bank_t = torch.from_numpy(bank_bags.astype(np.float32))

    def trials(pairs):
        rows = []
        for s, i in pairs:
            if i not in cache.get(s, {}):
                continue
            text = text_of(dataset, s, i)
            if not text:
                continue
            rows.append({"subject": s, "idx": i, "text": text,
                         "x": cache[s][i][0], "words": cache[s][i][1]})
        return rows

    train_rows = trials(fold.train)
    test_rows = trials(fold.test)
    train_sub = list(fold.train_subjects)
    holdout = (set(train_sub[-args.pseudo_val_subjects:])
               if args.pseudo_val_subjects else set())
    fit_rows = [r for r in train_rows if r["subject"] not in holdout]
    val_rows = [r for r in train_rows if r["subject"] in holdout]

    bank_sets = defaultdict(set)
    for s in cache:
        for i in cache[s]:
            text = text_of(dataset, s, i)
            if text in bank_index:
                bank_sets[s].add(i)

    test_idx = defaultdict(set)
    for row in test_rows:
        test_idx[row["subject"]].add(row["idx"])
    support_rows = defaultdict(list)
    for subject, ids in bank_sets.items():
        for i in ids:
            if i in test_idx[subject] or i not in cache[subject]:
                continue
            text = text_of(dataset, subject, i)
            support_rows[subject].append(
                {"subject": subject, "idx": i, "text": text,
                 "x": cache[subject][i][0], "words": cache[subject][i][1]})

    def stats(subject):
        idx = [i for i in bank_sets.get(subject, ()) if i in cache[subject]]
        if not idx:
            idx = list(cache[subject])
        x = np.concatenate([cache[subject][i][0] for i in idx])
        return x.mean(0), x.std(0) + 1e-6

    subject_stats = {s: stats(s) for s in cache}

    def normalize(row):
        mu, sd = subject_stats[row["subject"]]
        return (row["x"] - mu) / sd

    def batch_tensor(rows):
        lens = [len(r["x"]) for r in rows]
        L = max(lens)
        x = np.zeros((len(rows), L, rows[0]["x"].shape[1]), np.float32)
        m = np.zeros((len(rows), L), bool)
        for k, row in enumerate(rows):
            z = normalize(row)
            x[k, :len(z)] = z
            m[k, :len(z)] = True
        return torch.from_numpy(x), torch.from_numpy(m)

    support_flat = [r for rows in support_rows.values() for r in rows]
    vocab = sorted({w for r in fit_rows + val_rows + support_flat
                    for w in r["words"]})
    word_emb = dict(zip(vocab, unit(
        embedder.encode(vocab).astype(np.float64))))

    dev = torch.device(args.device)
    model = SeqRetriever(train_rows[0]["x"].shape[1], args.dim,
                         args.layers, args.heads, bank_bags.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bank_t = bank_t.to(dev)

    def embed_rows(rows, net=None):
        net = net or model
        net.eval()
        out = []
        with torch.no_grad():
            for st in range(0, len(rows), args.batch):
                x, m = batch_tensor(rows[st:st + args.batch])
                bags, _ = net(x.to(dev), m.to(dev))
                out.append(bags.cpu())
        return torch.cat(out)

    def step_loss(net, chunk):
        x, m = batch_tensor(chunk)
        bags, words = net(x.to(dev), m.to(dev))
        logits = bags @ bank_t.T / args.tau
        tgt = torch.tensor([bank_index[r["text"]] for r in chunk], device=dev)
        sent_loss = F.cross_entropy(logits, tgt)
        maxlen = words.shape[1]
        y = np.zeros((len(chunk), maxlen, words.shape[-1]), np.float32)
        for k, row in enumerate(chunk):
            y[k, :len(row["words"])] = np.stack(
                [word_emb[w] for w in row["words"]])
        y = torch.from_numpy(y).to(dev)
        cos = (words * y).sum(-1)
        word_loss = ((1.0 - cos) * m.to(dev)).sum() / \
            m.to(dev).sum().clamp(min=1)
        return sent_loss + args.word_weight * word_loss

    def fine_tune(state, rows):
        net = SeqRetriever(train_rows[0]["x"].shape[1], args.dim,
                           args.layers, args.heads, bank_bags.shape[1]).to(dev)
        net.load_state_dict(state)
        opt = torch.optim.AdamW(net.parameters(), lr=args.calib_lr,
                                weight_decay=1e-4)
        for _ in range(args.calib_epochs):
            net.train()
            order = np.random.permutation(len(rows))
            for st in range(0, len(order), args.calib_batch):
                chunk = [rows[k] for k in order[st:st + args.calib_batch]]
                loss = step_loss(net, chunk)
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        return net

    def mrr(rows):
        if not rows:
            return 0.0
        bags = embed_rows(rows)
        logits = bags @ bank_t.cpu().T
        tgt = torch.tensor([bank_index[r["text"]] for r in rows])
        labels = logits.gather(1, tgt[:, None])
        rank = (logits > labels).sum(1).float()
        return float((1.0 / (rank + 1)).mean())

    best = (-1.0, None)
    for ep in range(args.epochs):
        model.train()
        order = np.random.permutation(len(fit_rows))
        total = 0.0
        for st in range(0, len(order), args.batch):
            chunk = [fit_rows[k] for k in order[st:st + args.batch]]
            loss = step_loss(model, chunk)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(chunk)
        if (ep + 1) % 5 == 0:
            score = mrr(val_rows) if val_rows else 0.0
            print(f"[fold{args.fold}] epoch {ep + 1} loss "
                  f"{total / len(fit_rows):.4f} val MRR {score:.4f}", flush=True)
            if score > best[0]:
                best = (score, {k: v.clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
        print(f"[fold{args.fold}] best val MRR {best[0]:.4f}", flush=True)

    def donor_map(rows, mode, seed):
        rng = np.random.RandomState(seed + args.fold)
        by = defaultdict(list)
        for k, row in enumerate(rows):
            by[row["subject"]].append(k)
        out = {}
        for subj, idx in by.items():
            idx = np.asarray(idx)
            if mode == "global":
                for k in idx:
                    pool = idx[idx != k]
                    out[k] = int(rng.choice(pool)) if len(pool) else int(k)
                continue
            strata = {}
            for k in idx:
                row = rows[k]
                if mode == "length":
                    key = row["len"]
                else:
                    dur = row["dur"]
                    b = int(np.floor(dur / 200.0)) if dur >= 0 else -1
                    key = (row["len"], row["fixn"], b)
                strata.setdefault(key, []).append(k)
            singles = []
            for key, group in strata.items():
                group = np.asarray(group)
                if len(group) < 2 or (mode == "duration" and key[2] < 0):
                    singles.extend(group.tolist())
                    continue
                order = rng.permutation(len(group))
                for a, b in zip(group, group[order]):
                    out[int(a)] = int(b)
            if singles:
                sub = {}
                for k in singles:
                    row = rows[k]
                    sub.setdefault((row["len"], row["fixn"]), []).append(k)
                still = []
                for group in sub.values():
                    group = np.asarray(group)
                    if len(group) < 2:
                        still.extend(group.tolist())
                        continue
                    order = rng.permutation(len(group))
                    for a, b in zip(group, group[order]):
                        out[int(a)] = int(b)
                if still:
                    sub2 = {}
                    for k in still:
                        sub2.setdefault(rows[k]["len"], []).append(k)
                    for group in sub2.values():
                        group = np.asarray(group)
                        if len(group) < 2:
                            out[int(group[0])] = int(group[0])
                            continue
                        order = rng.permutation(len(group))
                        for a, b in zip(group, group[order]):
                            out[int(a)] = int(b)
        return np.asarray([out.get(k, k) for k in range(len(rows))])

    for row in test_rows:
        text = row["text"]
        fx = dataset[row["subject"]][row["idx"]].get(
            "word_tokens_has_fixation")
        if fx is None or isinstance(fx, float):
            row["fixn"] = -1
        else:
            arr = np.asarray(fx, dtype=bool)
            row["fixn"] = int(arr.sum()) if arr.size else -1
        row["len"] = len(row["x"])
        row["dur"] = float(times.get(row["subject"], {}).get(text, -1.0))

    subjects = sorted({r["subject"] for r in test_rows})
    fine = {}
    state = best[1] if best[1] is not None else model.state_dict()
    for s in subjects:
        rows = support_rows.get(s, [])
        fine[s] = fine_tune(state, rows) if rows else model
        print(f"[fold{args.fold}] calibrated {s} on {len(rows)} support "
              "trials", flush=True)

    texts = sorted({r["text"] for r in test_rows}
                   | {t for t in bank_texts})
    emb = embedder.encode(texts)
    emb_idx = {t: n for n, t in enumerate(texts)}

    ordered = [r for s in subjects for r in test_rows if r["subject"] == s]
    refs = [r["text"] for r in ordered]
    row_subjects = [r["subject"] for r in ordered]
    ref_emb = unit(emb[[emb_idx[t] for t in refs]])
    real_bags = {
        s: embed_rows([r for r in ordered if r["subject"] == s],
                      fine[s]).numpy().astype(np.float64)
        for s in subjects
    }
    bags = np.concatenate([real_bags[s] for s in subjects])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("global", "length", "duration"):
        shuf_bags = {}
        for s in subjects:
            rows = [r for r in ordered if r["subject"] == s]
            dmap = donor_map(rows, mode, args.seed)
            donor_rows = [{"subject": s, "x": rows[int(j)]["x"]}
                          for j in dmap]
            shuf_bags[s] = embed_rows(
                donor_rows, fine[s]).numpy().astype(np.float64)
        dbags = np.concatenate([shuf_bags[s] for s in subjects])
        payload = {}
        for key, b in (("real", bags), ("shuf", dbags)):
            pred_idx = np.argmax(b @ bank_bags.T, axis=1)
            preds = [bank_texts[k] for k in pred_idx]
            p_emb = unit(emb[[emb_idx[p] for p in preds]])
            sem = (p_emb * ref_emb).sum(1)
            r1 = np.array([SCORER.score(q, p)["rouge1"].fmeasure
                           for p, q in zip(preds, refs)]) * 100
            payload[f"retr_{key}"] = {
                "preds": preds, "refs": refs,
                "row_subjects": row_subjects,
                "rouge1_f": float(r1.mean()),
                "sem_cos": float(sem.mean()),
            }
        (out_dir / f"fold{args.fold}_{mode}.json").write_text(
            json.dumps(payload))
        print(f"[fold{args.fold}] {mode}: real R-1F "
              f"{payload['retr_real']['rouge1_f']:.2f} shuf "
              f"{payload['retr_shuf']['rouge1_f']:.2f}", flush=True)


if __name__ == "__main__":
    main()
