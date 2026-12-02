from __future__ import annotations

import pickle
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

BANDS = ["_t1", "_t2", "_a1", "_a2", "_b1", "_b2", "_g1", "_g2"]


def load_dataset(path: str | Path) -> dict[str, list[dict]]:
    with open(path, "rb") as handle:
        dataset = pickle.load(handle)
    if not isinstance(dataset, dict):
        raise TypeError("expected a {subject: [sentence, ...]} pickle")
    return dataset


def load_datasets(paths: Sequence[str | Path]) -> dict[str, list[dict]]:
    merged: dict[str, list[dict]] = {}
    for path in paths:
        for subject, rows in load_dataset(path).items():
            merged.setdefault(subject, []).extend(rows)
    return merged


def normalize_1d(tensor: torch.Tensor) -> torch.Tensor:
    std = torch.std(tensor)
    if not torch.isfinite(std) or std == 0:
        return tensor - torch.mean(tensor)
    return (tensor - torch.mean(tensor)) / std


def is_usable(sentence: dict | None, eeg_type: str = "GD", bands: Sequence[str] = BANDS) -> bool:
    if not sentence or "content" not in sentence or "word" not in sentence:
        return False
    words = sentence["word"]
    if words is None or isinstance(words, float) or len(words) == 0:
        return False
    for word in words:
        try:
            features = word["word_level_EEG"][eeg_type]
        except (KeyError, TypeError):
            return False
        for band in bands:
            value = features.get(eeg_type + band)
            if value is None:
                return False
            array = np.asarray(value)
            if array.shape != (105,) or not np.isfinite(array).all():
                return False
    return True


def build_subject_stats(
    dataset: Mapping[str, Sequence[dict]],
    pairs_by_subject: Mapping[str, Sequence[tuple[str, int]]],
    k: int = 10,
    seed: int = 0,
    eeg_type: str = "GD",
    bands: Sequence[str] = BANDS,
    shrink: float = 500.0,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Per-subject feature whitening estimated from K calibration trials only.

    Word vectors are normalized exactly as `extract_sample` does, then summed
    per subject. The standard deviation is shrunk toward 1 because a handful of
    support sentences gives noisy per-dimension variance estimates.
    """
    import random

    rng = random.Random(seed)
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for subject in sorted(pairs_by_subject):
        pairs = list(pairs_by_subject[subject])
        if len(pairs) > k:
            pairs = rng.sample(pairs, k)
        total = None
        square = None
        count = 0
        for pair_subject, index in pairs:
            sentence = dataset[pair_subject][index]
            if not is_usable(sentence, eeg_type, bands):
                continue
            for word in sentence["word"]:
                vector = np.concatenate(
                    [np.asarray(word["word_level_EEG"][eeg_type][eeg_type + band]) for band in bands]
                )
                vector = normalize_1d(torch.from_numpy(vector).float()).numpy().astype(np.float64)
                if total is None:
                    total = np.zeros_like(vector)
                    square = np.zeros_like(vector)
                total += vector
                square += vector * vector
                count += 1
        if count == 0:
            continue
        mean = total / count
        variance = np.maximum(square / count - mean * mean, 1e-8)
        std = np.sqrt(variance)
        std = (count * std + shrink) / (count + shrink)
        stats[subject] = (
            torch.tensor(mean, dtype=torch.float32),
            torch.tensor(std, dtype=torch.float32),
        )
    return stats


def clean_token(text) -> str:
    import re

    return re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", str(text).lower())


def extract_sample(
    sentence: dict,
    tokenizer,
    eeg_type: str = "GD",
    bands: Sequence[str] = BANDS,
    max_len: int = 56,
    lex_vocab: Mapping[str, int] | None = None,
) -> dict | None:
    """Mirror of the EEG-To-Text preprocessing so features stay comparable."""
    features = []
    for word in sentence["word"]:
        band_features = []
        try:
            for band in bands:
                band_features.append(np.asarray(word["word_level_EEG"][eeg_type][eeg_type + band]))
        except (KeyError, TypeError):
            return None
        vector = np.concatenate(band_features)
        if vector.shape[0] != 105 * len(bands):
            return None
        tensor = normalize_1d(torch.from_numpy(vector).float())
        if not torch.isfinite(tensor).all():
            return None
        features.append(tensor)
    if not features:
        return None

    target = tokenizer(
        sentence["content"],
        padding="max_length",
        max_length=max_len,
        truncation=True,
        return_tensors="pt",
        return_attention_mask=True,
    )

    length = min(len(features), max_len)
    padded = torch.zeros(max_len, 105 * len(bands))
    padded[:length] = torch.stack(features[:length])

    attn_mask = torch.zeros(max_len)
    attn_mask[:length] = 1.0

    sample = {
        "input_embeddings": padded,
        "input_attn_mask": attn_mask,
        "input_mask_invert": 1.0 - attn_mask,
        "target_ids": target["input_ids"][0],
        "target_mask": target["attention_mask"][0],
        "seq_len": length,
        "content": str(sentence["content"]),
    }
    if lex_vocab is not None:
        lex_ids = [-100] * max_len
        for position, word in enumerate(sentence["word"][:length]):
            token = clean_token(word.get("content", ""))
            if token in lex_vocab:
                lex_ids[position] = int(lex_vocab[token])
        sample["lex_ids"] = torch.tensor(lex_ids, dtype=torch.long)
    return sample


class ZuCoManifestDataset(Dataset):
    def __init__(
        self,
        dataset: Mapping[str, Sequence[dict]],
        pairs: Sequence[tuple[str, int]],
        tokenizer,
        eeg_type: str = "GD",
        bands: Sequence[str] = BANDS,
        max_len: int = 56,
        subject_stats: Mapping[str, tuple] | None = None,
        lex_vocab: Mapping[str, int] | None = None,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.eeg_type = eeg_type
        self.bands = list(bands)
        self.max_len = max_len
        self.subject_stats = subject_stats
        self.lex_vocab = lex_vocab
        self.pairs = [
            (subject, index)
            for subject, index in pairs
            if is_usable(dataset[subject][index], eeg_type, self.bands)
        ]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, item: int) -> dict:
        subject, index = self.pairs[item]
        sample = extract_sample(
            self.dataset[subject][index],
            self.tokenizer,
            eeg_type=self.eeg_type,
            bands=self.bands,
            max_len=self.max_len,
            lex_vocab=self.lex_vocab,
        )
        if sample is None:
            raise RuntimeError(f"unexpected unusable sample {subject}/{index}")
        if self.subject_stats is not None and subject in self.subject_stats:
            mean, std = self.subject_stats[subject]
            mask = sample["input_attn_mask"].unsqueeze(-1)
            sample["input_embeddings"] = (
                (sample["input_embeddings"] - mean) / std
            ) * mask
        sample["subject"] = subject
        sample["index"] = index
        return sample
