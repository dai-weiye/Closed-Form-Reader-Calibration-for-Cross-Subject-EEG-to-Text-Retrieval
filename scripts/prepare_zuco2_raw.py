"""Extract compact per-word raw EEG cache from a ZuCo 2.0 Matlab file.

Input : results<SUBJ>_<TASK>.mat (MATLAB v7.3 / HDF5, ~1-2.4 GB)
Output: <SUBJ>_<TASK>_raw.pkl with
        [{'subject', 'content', 'words', 'raw': [float16 [T, 105], ...]}]

Each word stores the concatenation of its fixation EEG segments, linearly
resampled to a fixed number of time steps so the cache stays small.
"""
from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import h5py
import numpy as np


def matlab_string(f: h5py.File, ref) -> str:
    data = np.array(f[ref]).ravel()
    return "".join(chr(int(c)) for c in data if int(c) > 0)


def deref_array(f: h5py.File, ref) -> np.ndarray:
    node = f[ref]
    if isinstance(node, h5py.Dataset):
        return np.array(node)
    refs = np.array(node).ravel()
    parts = [np.array(f[r]) for r in refs]
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 105))


def resample(array: np.ndarray, length: int) -> np.ndarray:
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 105:
        return np.zeros((0, 105), dtype=np.float16)
    if array.shape[0] == length:
        return array.astype(np.float16)
    positions = np.linspace(0, array.shape[0] - 1, length)
    lo = np.floor(positions).astype(int)
    hi = np.minimum(lo + 1, array.shape[0] - 1)
    weight = (positions - lo)[:, None]
    out = array[lo] * (1 - weight) + array[hi] * weight
    return out.astype(np.float16)


def word_raw(f: h5py.File, ref) -> np.ndarray:
    node = f[ref]
    if not h5py.check_ref_dtype(node.dtype):
        arr = np.array(node)
        return arr if arr.ndim == 2 and arr.shape[1] == 105 else np.zeros((0, 105), dtype=np.float32)
    refs = np.array(node).ravel()
    trials = []
    for r in refs:
        # skipped words carry null (uint64-zero) references — deref raises
        try:
            trial = np.array(f[r])
        except (KeyError, TypeError, ValueError):
            continue
        if trial.ndim == 2 and trial.shape[0] > 0 and trial.shape[1] == 105:
            trials.append(trial)
    if not trials:
        return np.zeros((0, 105), dtype=np.float32)
    return np.concatenate(trials, axis=0)


def extract(mat_path: Path, out_path: Path, time_steps: int) -> None:
    subject = re.search(r"results(\w+?)_", mat_path.name).group(1)
    task = re.search(r"_(\w+)\.mat$", mat_path.name).group(1)
    sentences = []
    with h5py.File(mat_path, "r") as f:
        data = f["sentenceData"]
        contents = data["content"]
        words = data["word"]
        for idx in range(len(contents)):
            content = matlab_string(f, contents[idx][0])
            word_container = f[words[idx][0]]
            if not isinstance(word_container, h5py.Group):
                continue
            if "content" not in word_container or "rawEEG" not in word_container:
                continue
            content_refs = word_container["content"]
            raw_refs = word_container["rawEEG"]
            count = min(content_refs.shape[0], raw_refs.shape[0])
            texts, raws = [], []
            for key in range(count):
                text = matlab_string(f, content_refs[key][0])
                if not re.search(r"[a-zA-Z0-9]", text):
                    continue
                try:
                    raw = word_raw(f, raw_refs[key][0])
                except (KeyError, ValueError):
                    continue
                if raw.shape[0] == 0 or not np.isfinite(raw).all():
                    continue
                texts.append(text)
                raws.append(resample(raw, time_steps))
            if texts:
                sentences.append(
                    {
                        "subject": subject,
                        "content": content,
                        "words": texts,
                        "raw": raws,
                    }
                )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as handle:
        pickle.dump(sentences, handle, protocol=4)
    print(f"{mat_path.name}: {len(sentences)} sentences -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--time-steps", type=int, default=64)
    args = parser.parse_args()
    extract(Path(args.mat), Path(args.out), args.time_steps)


if __name__ == "__main__":
    main()
