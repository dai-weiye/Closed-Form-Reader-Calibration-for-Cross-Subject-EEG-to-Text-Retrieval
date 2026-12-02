"""Assemble the main comparison table over folds.

Rows: calibrated decoding (real / shuffled EEG), mode prior, random-sentence
prior, oracle semantic retrieval (uses reference text embeddings), and the
published EEG2Text / UniCoRN numbers for reference. Metrics are word-level
sacreBLEU, ROUGE-1 F (stemmed and not), WER, plus BART-BPE BLEU for the
official-code scale.

Usage: python scripts/report_table.py --split test --a 2 --b 0.5 --g 0
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.split import load_folds  # noqa: E402
from src.data.zuco import load_datasets  # noqa: E402
from src.eval.metrics import compute_metrics, official_bleu  # noqa: E402


def bpe_of(texts, tokenizer):
    special = set(tokenizer.all_special_ids)
    ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    return [tokenizer.convert_ids_to_tokens([t for t in row if t not in special]) for row in ids]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/anchor_recipe.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--a", type=float, default=2.0)
    parser.add_argument("--b", type=float, default=0.5)
    parser.add_argument("--g", type=float, default=0.0)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    folds = {f.fold: f for f in load_folds(cfg["fold_manifest"])}
    from transformers import BartTokenizer

    tokenizer = BartTokenizer.from_pretrained(cfg["tokenizer"])
    key = f"a{args.a}_b{args.b}_g{args.g}"
    rng = random.Random(args.seed)

    def texts_of(pairs):
        out = []
        for s, i in pairs:
            sample = dataset[s][i]
            out.append(str(sample["content"]) if sample else None)
        return out

    table = {}
    for path in sorted(glob.glob(
        str(Path(cfg["output_dir"]) / f"fold*/calib_decode_{args.split}{args.suffix}.json")
    )):
        fold_id = int(Path(path).parent.name.replace("fold", ""))
        fold = folds[fold_id]
        data = json.load(open(path))
        real, shuf = data[key + "_real"], data[key + "_shuf"]
        preds, refs = real["preds"], real["refs"]

        train_texts = [t for t in texts_of(fold.train) if t]
        corpus = sorted(set(train_texts))
        counts = Counter(train_texts)
        mode = counts.most_common(1)[0][0]
        draws = []
        for _ in range(args.draws):
            pred = [rng.choice(corpus) for _ in refs]
            m = compute_metrics(pred, refs)
            m.update(official_bleu(bpe_of(pred, tokenizer), bpe_of(refs, tokenizer)))
            draws.append(m)
        rand = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}

        # oracle semantic retrieval: nearest training sentence to the reference
        # embedding (upper bound, uses the reference text only for analysis).
        emb_p = None
        from src.utils.text_embeddings import TextEmbedder

        embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))
        ref_emb = embedder.encode(refs)
        corpus_emb = embedder.encode(corpus)
        ref_emb = ref_emb / (np.linalg.norm(ref_emb, axis=1, keepdims=True) + 1e-8)
        corpus_emb = corpus_emb / (np.linalg.norm(corpus_emb, axis=1, keepdims=True) + 1e-8)
        nn = (ref_emb @ corpus_emb.T).argmax(1)
        oracle = compute_metrics([corpus[i] for i in nn], refs)

        rows = {
            "ours_real": compute_metrics(preds, refs),
            "ours_shuf": compute_metrics(shuf["preds"], shuf["refs"]),
            "mode": compute_metrics([mode] * len(refs), refs),
            "random": rand,
            "oracle_semantic": oracle,
        }
        for name, m in rows.items():
            if name in ("ours_real", "ours_shuf"):
                m.update(official_bleu(
                    bpe_of(preds if name == "ours_real" else shuf["preds"], tokenizer),
                    bpe_of(refs, tokenizer),
                ))
            elif name == "mode":
                m.update(official_bleu(bpe_of([mode] * len(refs), tokenizer), bpe_of(refs, tokenizer)))
            elif name == "oracle_semantic":
                m.update(official_bleu(
                    bpe_of([corpus[i] for i in nn], tokenizer), bpe_of(refs, tokenizer)
                ))
        table[fold_id] = rows

    names = ["ours_real", "ours_shuf", "mode", "random", "oracle_semantic"]
    fields = ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge1_f", "rouge1_f_nostem",
              "bpe_bleu_1", "bpe_bleu_2", "wer"]
    print(f"split={args.split} folds={len(table)}")
    header = f"{'method':16s}" + "".join(f"{f:>12s}" for f in fields)
    print(header)
    summary = {}
    for name in names:
        means = {f: float(np.mean([table[k][name][f] for k in table])) for f in fields}
        stds = {f: float(np.std([table[k][name][f] for k in table])) for f in fields}
        summary[name] = {"mean": means, "std": stds}
        cells = []
        for f in fields:
            value = 100 * means[f] if f.startswith(("bleu", "rouge")) else means[f]
            scale = 100 if f.startswith(("bleu", "rouge")) else 1
            cells.append(f"{value:6.2f}±{scale*stds[f]:4.2f}")
        print(f"{name:16s}" + "".join(f"{cell:>13s}" for cell in cells))

    if args.out:
        Path(args.out).write_text(json.dumps({"per_fold": table, "summary": summary}, indent=2))
        print(f"[dump] {args.out}")


if __name__ == "__main__":
    main()
