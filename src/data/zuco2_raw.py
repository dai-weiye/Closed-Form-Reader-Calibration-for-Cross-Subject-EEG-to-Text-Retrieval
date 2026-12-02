"""Dataset utilities for the compact ZuCo 2.0 raw-EEG cache."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


def load_raw_caches(paths: Sequence[str | Path]) -> dict[str, list[dict]]:
    merged: dict[str, list[dict]] = {}
    for path in paths:
        with open(path, "rb") as handle:
            rows = pickle.load(handle)
        for row in rows:
            merged.setdefault(row["subject"], []).append(row)
    return merged


def is_usable(sentence: dict | None) -> bool:
    if not sentence or not sentence.get("words") or not sentence.get("raw"):
        return False
    return len(sentence["words"]) == len(sentence["raw"]) and len(sentence["words"]) > 0


def raw_extract_sample(
    sentence: dict,
    tokenizer,
    max_words: int = 56,
    max_len: int = 56,
) -> dict | None:
    if not is_usable(sentence):
        return None
    raws = sentence["raw"]
    keep = min(len(raws), max_words)
    time_steps, channels = raws[0].shape
    padded = np.zeros((max_words, time_steps, channels), dtype=np.float32)
    for index in range(keep):
        array = raws[index]
        if array.shape != (time_steps, channels) or not np.isfinite(array).all():
            return None
        padded[index] = array
    mask = np.zeros(max_words, dtype=np.float32)
    mask[:keep] = 1.0
    target = tokenizer(
        sentence["content"],
        padding="max_length",
        max_length=max_len,
        truncation=True,
        return_tensors="pt",
        return_attention_mask=True,
    )
    return {
        "input_embeddings": torch.from_numpy(padded),
        "input_attn_mask": torch.from_numpy(mask),
        "input_mask_invert": torch.from_numpy(1.0 - mask),
        "target_ids": target["input_ids"][0],
        "target_mask": target["attention_mask"][0],
        "seq_len": keep,
        "content": str(sentence["content"]),
    }


class RawKeyDataset(Dataset):
    def __init__(
        self,
        dataset: Mapping[str, Sequence[dict]],
        pairs: Sequence[tuple[str, int]],
        tokenizer,
        max_words: int = 56,
        max_len: int = 56,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_words = max_words
        self.max_len = max_len
        self.pairs = [
            (subject, index) for subject, index in pairs if is_usable(dataset[subject][index])
        ]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, item: int) -> dict:
        subject, index = self.pairs[item]
        sample = raw_extract_sample(
            self.dataset[subject][index], self.tokenizer, self.max_words, self.max_len
        )
        if sample is None:
            raise RuntimeError(f"unexpected unusable raw sample {subject}/{index}")
        sample["subject"] = subject
        sample["index"] = index
        return sample
