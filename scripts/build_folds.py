"""Build the subject- and text-disjoint fold manifests used in the paper."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.split import make_folds, save_folds  # noqa: E402
from src.data.zuco import load_datasets  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/anchor_recipe.yaml")
    ap.add_argument("--out", default="data/manifests/zuco-nr-tsr-folds.json")
    ap.add_argument("--n-test", type=int, default=2)
    ap.add_argument("--n-val", type=int, default=2)
    ap.add_argument("--max-support", type=int, default=100)
    ap.add_argument("--seed", type=int, default=312)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    folds = make_folds(
        dataset,
        n_test_per_fold=args.n_test,
        n_val_per_fold=args.n_val,
        max_support=args.max_support,
        seed=args.seed,
    )
    out = Path(args.out)
    save_folds(folds, out, dataset)
    print(f"[out] {out} ({len(folds)} folds)")


if __name__ == "__main__":
    main()
