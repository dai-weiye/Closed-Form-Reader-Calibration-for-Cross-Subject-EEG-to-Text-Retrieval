from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

Pair = tuple[str, int]


@dataclass(frozen=True)
class Fold:
    fold: int
    test_subjects: tuple[str, ...]
    val_subjects: tuple[str, ...]
    train_subjects: tuple[str, ...]
    train: tuple[Pair, ...]
    val: tuple[Pair, ...]
    test: tuple[Pair, ...]
    support: dict[str, tuple[Pair, ...]]

    def to_dict(self) -> dict:
        return {
            "fold": self.fold,
            "test_subjects": list(self.test_subjects),
            "val_subjects": list(self.val_subjects),
            "train_subjects": list(self.train_subjects),
            "train": [list(p) for p in self.train],
            "val": [list(p) for p in self.val],
            "test": [list(p) for p in self.test],
            "support": {s: [list(p) for p in ps] for s, ps in self.support.items()},
        }


def subject_texts(dataset: Mapping[str, Sequence[dict | None]]) -> dict[str, list[str | None]]:
    out: dict[str, list[str | None]] = {}
    for subject, sentences in dataset.items():
        out[subject] = [
            str(sent["content"]) if sent is not None and "content" in sent else None
            for sent in sentences
        ]
    return out


def _split_text_sets(
    texts: list[str],
    subject_split: Mapping[str, str],
    rng: random.Random,
) -> dict[str, set[str]]:
    subjects = sorted(subject_split)
    rng.shuffle(subjects)
    owner = {t: subjects[i % len(subjects)] for i, t in enumerate(texts)}
    splits: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for text, subject in owner.items():
        splits[subject_split[subject]].add(text)
    return splits


def make_folds(
    dataset: Mapping[str, Sequence[dict]],
    n_test_per_fold: int = 2,
    n_val_per_fold: int = 2,
    max_support: int = 100,
    seed: int = 312,
) -> list[Fold]:
    """Text-and-subject-disjoint folds following the leak-free protocol.

    Every unique sentence is assigned to exactly one subject and therefore to
    exactly one split. A split is then expanded with all recordings whose
    subject and sentence both belong to it, so BSLR and TSLR are zero.
    """
    subjects = sorted(dataset)
    if len(subjects) < n_test_per_fold + n_val_per_fold + 1:
        raise ValueError("not enough subjects for the requested fold sizes")
    texts_by_subject = subject_texts(dataset)
    unique_texts = sorted({t for ts in texts_by_subject.values() for t in ts if t is not None})

    order = subjects[:]
    random.Random(seed).shuffle(order)
    n_folds = math.ceil(len(order) / n_test_per_fold)
    test_chunks = [order[i * n_test_per_fold : (i + 1) * n_test_per_fold] for i in range(n_folds)]

    folds: list[Fold] = []
    for fold_idx, test_subjects in enumerate(test_chunks):
        test_set = set(test_subjects)
        rest = [s for s in subjects if s not in test_set]
        rng = random.Random(seed * 1000 + fold_idx)
        rng.shuffle(rest)
        val_subjects = tuple(sorted(rest[:n_val_per_fold]))
        train_subjects = tuple(sorted(rest[n_val_per_fold:]))
        if not train_subjects:
            raise ValueError("empty training subject set")

        subject_split = {s: "train" for s in train_subjects}
        subject_split.update({s: "val" for s in val_subjects})
        subject_split.update({s: "test" for s in test_subjects})

        shuffled_texts = unique_texts[:]
        rng.shuffle(shuffled_texts)
        text_sets = _split_text_sets(shuffled_texts, subject_split, rng)

        train: list[Pair] = []
        val: list[Pair] = []
        test: list[Pair] = []
        for subject in subjects:
            split = subject_split[subject]
            target = {"train": train, "val": val, "test": test}[split]
            for idx, text in enumerate(texts_by_subject[subject]):
                if text is not None and text in text_sets[split]:
                    target.append((subject, idx))

        support: dict[str, tuple[Pair, ...]] = {}
        for subject in test_subjects:
            candidates = [
                (subject, idx)
                for idx, text in enumerate(texts_by_subject[subject])
                if text is not None and text in text_sets["train"]
            ]
            rng.shuffle(candidates)
            support[subject] = tuple(candidates[:max_support])

        fold = Fold(
            fold=fold_idx,
            test_subjects=tuple(sorted(test_subjects)),
            val_subjects=val_subjects,
            train_subjects=train_subjects,
            train=tuple(train),
            val=tuple(val),
            test=tuple(test),
            support=support,
        )
        _assert_leak_free(fold, texts_by_subject)
        folds.append(fold)

    return folds


def _assert_leak_free(fold: Fold, texts_by_subject: Mapping[str, list[str]]) -> None:
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        sa, sb = set(getattr(fold, a)), set(getattr(fold, b))
        if sa & sb:
            raise AssertionError(f"{a}/{b} share (subject, sentence) pairs")
        ta = {texts_by_subject[s][i] for s, i in sa if texts_by_subject[s][i] is not None}
        tb = {texts_by_subject[s][i] for s, i in sb if texts_by_subject[s][i] is not None}
        if ta & tb:
            raise AssertionError(f"{a}/{b} share sentences")
    test_texts = {texts_by_subject[s][i] for s, i in fold.test if texts_by_subject[s][i] is not None}
    for subject, pairs in fold.support.items():
        if subject not in fold.test_subjects:
            raise AssertionError("support subject must be a test subject")
        for s, i in pairs:
            if s != subject:
                raise AssertionError("support pair belongs to another subject")
            if texts_by_subject[s][i] is not None and texts_by_subject[s][i] in test_texts:
                raise AssertionError("support sentence overlaps the test set")


def split_train_calibration(
    fold: Fold,
    dataset: Mapping[str, Sequence[dict | None]],
    fraction: float = 0.1,
    seed: int = 312,
) -> tuple[tuple[Pair, ...], tuple[Pair, ...]]:
    """Hold out a text-disjoint calibration pool per training subject."""
    if fraction <= 0:
        return fold.train, ()
    texts = subject_texts(dataset)
    rng = random.Random(seed)
    fit: list[Pair] = []
    calib: list[Pair] = []
    for subject in fold.train_subjects:
        pairs = [pair for pair in fold.train if pair[0] == subject]
        by_text: dict[str, list[Pair]] = {}
        for _, index in pairs:
            by_text.setdefault(texts[subject][index] or "", []).append((subject, index))
        keys = list(by_text)
        rng.shuffle(keys)
        target = max(1, int(len(pairs) * fraction))
        held = 0
        held_texts: set[str] = set()
        for key in keys:
            if held >= target:
                break
            held_texts.add(key)
            held += len(by_text[key])
        for key, group in by_text.items():
            (calib if key in held_texts else fit).extend(group)
    return tuple(fit), tuple(calib)


def brain_leakage_rate(train: Sequence[Pair], test: Sequence[Pair]) -> float:
    known = set(train)
    return sum(pair in known for pair in test) / max(1, len(test))


def text_leakage_rate(train: Sequence[Pair], test: Sequence[Pair], texts_by_subject: Mapping[str, list[str]]) -> float:
    train_texts = {texts_by_subject[s][i] for s, i in train}
    return sum(texts_by_subject[s][i] in train_texts for s, i in test) / max(1, len(test))


def fold_stats(fold: Fold, dataset: Mapping[str, Sequence[dict]]) -> dict:
    texts = subject_texts(dataset)
    return {
        "fold": fold.fold,
        "n_train": len(fold.train),
        "n_val": len(fold.val),
        "n_test": len(fold.test),
        "n_test_subjects": len(fold.test_subjects),
        "bslr": brain_leakage_rate(fold.train, fold.test),
        "tslr": text_leakage_rate(fold.train, fold.test, texts),
        "support_sizes": {s: len(p) for s, p in fold.support.items()},
    }


def save_folds(folds: Sequence[Fold], path: str | Path, dataset: Mapping[str, Sequence[dict]] | None = None) -> None:
    payload = {"folds": [f.to_dict() for f in folds]}
    if dataset is not None:
        payload["stats"] = [fold_stats(f, dataset) for f in folds]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2))


def load_folds(path: str | Path) -> list[Fold]:
    payload = json.loads(Path(path).read_text())
    folds = []
    for item in payload["folds"]:
        folds.append(
            Fold(
                fold=item["fold"],
                test_subjects=tuple(item["test_subjects"]),
                val_subjects=tuple(item["val_subjects"]),
                train_subjects=tuple(item["train_subjects"]),
                train=tuple((s, i) for s, i in item["train"]),
                val=tuple((s, i) for s, i in item["val"]),
                test=tuple((s, i) for s, i in item["test"]),
                support={s: tuple((a, b) for a, b in ps) for s, ps in item["support"].items()},
            )
        )
    return folds
