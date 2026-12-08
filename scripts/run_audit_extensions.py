"""Run the calibration-budget curve (ridge, trial-EEG endpoint, reading-time
donors) and the reader-MLP audit (global/len/duration donors) on six folds.

Each wbag_decode call writes one JSON per fold with per-trial preds, refs,
sem_cos and row_subjects; `scripts/analyze_audit_extensions.py` turns those
into the appendix numbers.
"""
from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

BASE = [
    "--config", "configs/anchor_recipe.yaml", "--split", "test", "--pool", "all",
    "--topm", "100", "--word-map", "support", "--test-support", "all",
    "--subj-norm", "--len-source", "eeg", "--len-scale", "1.0",
    "--order-window", "1", "--decode", "f1", "--f1-tau", "0.05",
    "--beta", "0.85", "--gamma", "0.2", "--order-weight", "0.3",
    "--f1-lambda", "0.6",
]
DUR = ["--shuffle-mode", "duration", "--duration-bin", "200",
       "--reading-time-file", "data/reading_times.pkl"]
MLP = ["--support-features", "mlp", "--head", "mlp", "--hidden", "512",
       "--epochs", "40"]

env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def one(tag: str, fold: int, extra: list[str]) -> None:
    cmd = [PY, "scripts/wbag_decode.py", *BASE, "--folds", str(fold),
           *extra, "--out-tag", f"_{tag}"]
    log = ROOT / "results" / "audit_extensions" / "logs" / f"{tag}_fold{fold}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh,
                       stderr=subprocess.STDOUT, check=False)
    print(f"done {tag} fold{fold}", flush=True)


def jobs():
    for k in ("0", "5", "10", "20", "50", "100", "full"):
        extra = ([] if k == "full" else
                 ["--support-k", k, "--support-sample", "rand"])
        for f in range(6):
            yield f"kv{k}", f, extra + DUR
    for mode in ("global", "length", "duration"):
        extra = MLP + ([] if mode == "global" else ["--shuffle-mode", mode])
        if mode == "duration":
            extra += ["--duration-bin", "200", "--reading-time-file",
                      "data/reading_times.pkl"]
        for f in range(6):
            yield f"mlp_{mode}", f, extra


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(one, t, f, e) for t, f, e in jobs()]
        for fu in futures:
            fu.result()
    print("AUDIT_EXTENSIONS_DONE", flush=True)
