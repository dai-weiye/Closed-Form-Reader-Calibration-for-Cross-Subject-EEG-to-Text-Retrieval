"""Aggregate split-replication decoder dumps into per-split results."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def paired_auc(real, shuf):
    d = np.asarray(real, dtype=np.float64) - np.asarray(shuf, dtype=np.float64)
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / len(d))


def load_pair(path):
    data = json.load(open(path))
    real = next(v for k, v in data.items() if k.endswith("_real"))
    shuf = next(v for k, v in data.items() if k.endswith("_shuf"))
    return real, shuf


def summarize(root):
    folds = {}
    for fold_dir in sorted(glob.glob(str(Path(root) / "fold*"))):
        fold = int(Path(fold_dir).name.replace("fold", ""))
        entry = {}
        for tag, pattern in (("main", "*_union.json"),
                             ("lenshuf", "*_lenshuf.json"),
                             ("prior", "*_prior.json")):
            hits = glob.glob(str(Path(fold_dir) / pattern))
            if tag == "prior":
                canon = [h for h in hits if "b1g1_ponly_prior" in h]
                hits = canon or [h for h in hits if "_b1g1_" not in h]
            if not hits:
                continue
            real, shuf = load_pair(hits[0])
            entry[tag] = {
                "bleu_1": float(real["bleu_1"]),
                "bleu_2": float(real["bleu_2"]),
                "bleu_3": float(real["bleu_3"]),
                "bleu_4": float(real["bleu_4"]),
                "rouge1_f": float(real["rouge1_f"]),
                "unstemmed": float(real.get("rouge1_f_nostem", real["rouge1_f"])),
                "auc": paired_auc(real["sem_cos_rows"], shuf["sem_cos_rows"]),
                "bleu_1_shuf": float(shuf["bleu_1"]),
                "rouge1_f_shuf": float(shuf["rouge1_f"]),
                "n": len(real["sem_cos_rows"]),
            }
        if "main" in entry and "lenshuf" in entry:
            ls_real, ls_shuf = load_pair(glob.glob(
                str(Path(fold_dir) / "*_lenshuf.json"))[0])
            entry["main"]["bleu_1_lenshuf"] = float(ls_real["bleu_1"])
            entry["main"]["rouge1_f_lenshuf"] = float(ls_real["rouge1_f"])
            entry["main"]["bleu_1_lenshuf_shuf"] = float(ls_shuf["bleu_1"])
            entry["main"]["rouge1_f_lenshuf_shuf"] = float(ls_shuf["rouge1_f"])
        folds[fold] = entry
    return folds


def means(folds, tag, key):
    vals = [f[tag][key] for f in folds.values() if tag in f]
    return (float(np.mean(vals)), float(np.std(vals)), len(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = {}
    for root in args.roots:
        folds = summarize(root)
        out[root] = {
            "folds": folds,
            "main_r1f": means(folds, "main", "rouge1_f"),
            "main_auc": means(folds, "main", "auc"),
            "main_b1": means(folds, "main", "bleu_1"),
            "prior_r1f": means(folds, "prior", "rouge1_f"),
            "prior_auc": means(folds, "prior", "auc"),
            "lenshuf_r1f": means(folds, "lenshuf", "rouge1_f"),
            "lenshuf_auc": means(folds, "lenshuf", "auc"),
        }
        deltas = []
        for f, e in folds.items():
            if "main" in e and "prior" in e:
                deltas.append(e["main"]["rouge1_f"] - e["prior"]["rouge1_f"])
        out[root]["r1f_minus_prior"] = (
            float(np.mean(deltas)), float(np.std(deltas)), len(deltas))
        gaps = []
        for f, e in folds.items():
            if "main" in e and "lenshuf" in e:
                gaps.append(e["main"]["rouge1_f_lenshuf"]
                            - e["main"]["rouge1_f_lenshuf_shuf"])
        out[root]["lenshuf_gap"] = (
            float(np.mean(gaps)), float(np.std(gaps)), len(gaps))
        b1g = []
        for f, e in folds.items():
            if "main" in e and "lenshuf" in e:
                b1g.append(e["main"]["bleu_1_lenshuf"]
                           - e["main"]["bleu_1_lenshuf_shuf"])
        out[root]["lenshuf_gap_b1"] = (
            float(np.mean(b1g)), float(np.std(b1g)), len(b1g))
        gg = [(e["main"]["rouge1_f"] - e["main"]["rouge1_f_shuf"])
              for e in folds.values() if "main" in e]
        gb = [(e["main"]["bleu_1"] - e["main"]["bleu_1_shuf"])
              for e in folds.values() if "main" in e]
        out[root]["global_gap_r1f"] = (
            float(np.mean(gg)), float(np.std(gg)), len(gg))
        out[root]["global_gap_b1"] = (
            float(np.mean(gb)), float(np.std(gb)), len(gb))
        arod = [(e["main"]["auc"] - e["prior"]["auc"])
                for e in folds.values() if "main" in e and "prior" in e]
        out[root]["auc_minus_prior"] = (
            float(np.mean(arod)), float(np.std(arod)), len(arod))
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "folds"}
                      for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
