"""Prior-only baselines on one fold's test split (no EEG at all).

Defines the floor any decoder must beat: a model that ignores its input can still
score well by emitting a plausible training sentence.

  mode        : single most frequent training sentence
  random      : uniformly random training sentence per test sample (mean of draws)
  freq_sample : training sentence sampled in proportion to corpus frequency
  text_nn     : training sentence with the closest MiniLM text embedding to the
                reference (upper bound for text-retrieval decoding)

Usage: python scripts/prior_bar.py --config configs/bp_nrtsr_base_v2.yaml --fold 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.split import load_folds, subject_texts  # noqa: E402
from src.data.zuco import load_datasets  # noqa: E402
from src.eval.metrics import compute_metrics, official_bleu  # noqa: E402


def make_full_metrics(tokenizer):
    special = set(tokenizer.all_special_ids)

    def to_bpe(texts):
        ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
        return [tokenizer.convert_ids_to_tokens([t for t in row if t not in special]) for row in ids]

    def full(preds, refs):
        metrics = compute_metrics(list(preds), list(refs))
        metrics.update(official_bleu(to_bpe(preds), to_bpe(refs)))
        return metrics

    return full


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    fold = {f.fold: f for f in load_folds(cfg["fold_manifest"])}[args.fold]
    texts = subject_texts(dataset)

    train_texts = sorted({texts[s][i] for s, i in fold.train if texts[s][i] is not None})
    refs = [texts[s][i] for s, i in fold.test if texts[s][i] is not None]
    print(f"test rows={len(refs)} unique_refs={len(set(refs))} train_texts={len(train_texts)}")
    print("ref_len=%.1f" % np.mean([len(r.split()) for r in refs]))

    counts = Counter(texts[s][i] for s, i in fold.train if texts[s][i] is not None)
    results: dict[str, dict] = {}

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.get("tokenizer", "facebook/bart-large"))
    full = make_full_metrics(tokenizer)

    def add(name: str, m: dict, preds: list[str]) -> None:
        results[name] = {
            **m,
            "unique_ratio": len(set(preds)) / max(1, len(preds)),
            "pred_len": round(sum(len(p.split()) for p in preds) / max(1, len(preds)), 2),
        }
        print("%-12s B1=%5.2f B2=%5.2f B3=%5.2f B4=%5.2f RF=%5.2f RFns=%5.2f bpeB1=%5.2f bpeB2=%5.2f uq=%.3f len=%4.1f"
              % (name, 100 * m["bleu_1"], 100 * m["bleu_2"], 100 * m["bleu_3"],
                 100 * m["bleu_4"], 100 * m["rouge1_f"], 100 * m["rouge1_f_nostem"],
                 m["bpe_bleu_1"], m["bpe_bleu_2"],
                 results[name]["unique_ratio"], results[name]["pred_len"]))

    mode_preds = [counts.most_common(1)[0][0]] * len(refs)
    add("mode", full(mode_preds, refs), mode_preds)

    rng = random.Random(args.seed)
    draws = [full([rng.choice(train_texts) for _ in refs], refs)
             for _ in range(args.draws)]
    mean = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
    std = {k: float(np.std([d[k] for d in draws])) for k in draws[0]}
    results["random"] = mean
    results["random_std"] = std
    print("%-12s B1=%5.2f±%.2f B2=%5.2f±%.2f B4=%5.2f±%.2f RF=%5.2f±%.2f RFns=%5.2f bpeB1=%5.2f±%.2f"
          % ("random", 100 * mean["bleu_1"], 100 * std["bleu_1"],
             100 * mean["bleu_2"], 100 * std["bleu_2"],
             100 * mean["bleu_4"], 100 * std["bleu_4"],
             100 * mean["rouge1_f"], 100 * std["rouge1_f"],
             100 * mean["rouge1_f_nostem"],
             mean["bpe_bleu_1"], std["bpe_bleu_1"]))

    population, weights = zip(*[(t, counts[t]) for t in train_texts])
    preds = rng.choices(population, weights=weights, k=len(refs))
    add("freq_sample", full(preds, refs), preds)

    try:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(cfg.get("text_model", "sentence-transformers/all-MiniLM-L6-v2"))
        train_emb = encoder.encode(train_texts, normalize_embeddings=True, batch_size=64)
        ref_emb = encoder.encode(refs, normalize_embeddings=True, batch_size=64)
    except ModuleNotFoundError:
        import pickle

        cache = pickle.load(open(cfg["text_cache"], "rb"))
        train_emb = np.stack([cache[t] for t in train_texts]).astype(np.float32)
        ref_emb = np.stack([cache[t] for t in refs]).astype(np.float32)
        train_emb /= np.linalg.norm(train_emb, axis=1, keepdims=True)
        ref_emb /= np.linalg.norm(ref_emb, axis=1, keepdims=True)
    nn = (ref_emb @ train_emb.T).argmax(1)
    nn_preds = [train_texts[i] for i in nn]
    add("text_nn", full(nn_preds, refs), nn_preds)

    out = Path(args.out) if args.out else Path(cfg["output_dir"]) / f"fold{fold.fold}" / "prior_bar.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[dump] {out}")


if __name__ == "__main__":
    main()
