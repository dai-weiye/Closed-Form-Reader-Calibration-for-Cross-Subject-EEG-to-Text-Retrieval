from __future__ import annotations

import argparse
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "third_party" / "EEG-To-Text"
RAW = ROOT / "data" / "raw" / "ZuCo"
OUT = ROOT / "data" / "zuco"

V1_TASKS = {"task1-SR", "task2-NR", "task3-TSR"}
V2_TASKS = {"task2-NR-2.0", "task3-TSR-2.0"}


def link_dataset() -> None:
    dataset = BASELINE / "dataset" / "ZuCo"
    dataset.parent.mkdir(parents=True, exist_ok=True)
    if dataset.is_symlink():
        return
    if dataset.exists():
        raise RuntimeError(f"{dataset} exists and is not a symlink")
    dataset.symlink_to(RAW)


def convert(task: str) -> Path:
    if task in V1_TASKS:
        command = [sys.executable, "util/construct_dataset_mat_to_pickle_v1.py", "-t", task]
    elif task in V2_TASKS:
        command = [sys.executable, "util/construct_dataset_mat_to_pickle_v2.py"]
    else:
        raise ValueError(f"unknown task {task}")

    subprocess.run(command, cwd=BASELINE, check=True)
    source = RAW / task / "pickle" / f"{task}-dataset.pickle"
    if not source.exists():
        raise FileNotFoundError(source)

    destination = OUT / task / f"{task}-dataset.pickle"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def describe(path: Path) -> None:
    with open(path, "rb") as handle:
        dataset = pickle.load(handle)
    subjects = sorted(dataset)
    counts = {subject: len(dataset[subject]) for subject in subjects}
    print(f"{path}: {len(subjects)} subjects, {sum(counts.values())} sentence rows")
    print(f"  subjects: {', '.join(subjects)}")
    print(f"  rows per subject: min={min(counts.values())} max={max(counts.values())}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sorted(V1_TASKS | V2_TASKS))
    parser.add_argument("--no-link", action="store_true")
    args = parser.parse_args()

    if not args.no_link:
        link_dataset()
    path = convert(args.task)
    describe(path)


if __name__ == "__main__":
    main()
