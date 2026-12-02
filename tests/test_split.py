import random

import pytest

from src.data.split import (
    brain_leakage_rate,
    fold_stats,
    load_folds,
    make_folds,
    save_folds,
    split_train_calibration,
    subject_texts,
    text_leakage_rate,
)


def synthetic_dataset(n_subjects=12, n_texts=60, coverage=0.9, seed=0):
    rng = random.Random(seed)
    subjects = [f"S{i:02d}" for i in range(n_subjects)]
    texts = [f"sent-{j:03d}" for j in range(n_texts)]
    dataset = {}
    for subject in subjects:
        kept = [t for t in texts if rng.random() < coverage]
        dataset[subject] = [{"content": t} for t in kept]
    return dataset


def test_folds_are_subject_and_text_disjoint():
    dataset = synthetic_dataset()
    folds = make_folds(dataset, n_test_per_fold=2, n_val_per_fold=2, seed=7)
    texts = subject_texts(dataset)

    assert len(folds) == 6
    seen_test = set()
    for fold in folds:
        assert not (set(fold.train) & set(fold.val))
        assert not (set(fold.train) & set(fold.test))
        assert not (set(fold.val) & set(fold.test))
        assert brain_leakage_rate(fold.train, fold.test) == 0.0
        assert text_leakage_rate(fold.train, fold.test, texts) == 0.0
        assert fold.test and fold.val and fold.train
        seen_test.update(fold.test_subjects)
        for subject, pairs in fold.support.items():
            assert subject in fold.test_subjects
            assert pairs
            assert all(s == subject for s, _ in pairs)
            test_texts = {texts[s][i] for s, i in fold.test}
            assert not any(texts[s][i] in test_texts for s, i in pairs)
    assert seen_test == set(dataset)


def test_support_is_capped_and_seed_is_deterministic():
    dataset = synthetic_dataset()
    a = make_folds(dataset, max_support=5, seed=11)
    b = make_folds(dataset, max_support=5, seed=11)
    c = make_folds(dataset, max_support=5, seed=12)

    assert [f.to_dict() for f in a] == [f.to_dict() for f in b]
    assert [f.to_dict() for f in a] != [f.to_dict() for f in c]
    assert all(len(p) <= 5 for f in a for p in f.support.values())


def test_stats_and_roundtrip(tmp_path):
    dataset = synthetic_dataset(n_subjects=6, n_texts=24)
    folds = make_folds(dataset, n_test_per_fold=2, n_val_per_fold=1, seed=3)
    stats = fold_stats(folds[0], dataset)

    assert stats["bslr"] == 0.0
    assert stats["tslr"] == 0.0
    assert stats["n_test"] > 0

    path = tmp_path / "folds.json"
    save_folds(folds, path, dataset)
    loaded = load_folds(path)
    assert [f.to_dict() for f in loaded] == [f.to_dict() for f in folds]


def test_calibration_pool_is_disjoint_from_fit():
    dataset = synthetic_dataset()
    fold = make_folds(dataset, n_test_per_fold=2, n_val_per_fold=2, seed=9)[0]
    fit, calib = split_train_calibration(fold, dataset, fraction=0.1, seed=9)

    assert set(fit).isdisjoint(calib)
    assert set(fit) | set(calib) == set(fold.train)
    assert calib
    texts = subject_texts(dataset)
    for subject in fold.train_subjects:
        fit_texts = {texts[s][i] for s, i in fit if s == subject}
        calib_texts = {texts[s][i] for s, i in calib if s == subject}
        assert fit_texts.isdisjoint(calib_texts)


def test_none_sentences_are_skipped():
    dataset = synthetic_dataset()
    dataset["S00"][5] = None
    dataset["S01"][7] = None
    folds = make_folds(dataset, n_test_per_fold=2, n_val_per_fold=2, seed=5)

    for fold in folds:
        for pair in fold.train + fold.val + fold.test:
            assert dataset[pair[0]][pair[1]] is not None
        for pairs in fold.support.values():
            for pair in pairs:
                assert dataset[pair[0]][pair[1]] is not None
        assert brain_leakage_rate(fold.train, fold.test) == 0.0
        assert text_leakage_rate(fold.train, fold.test, subject_texts(dataset)) == 0.0


def test_rejects_too_few_subjects():
    dataset = synthetic_dataset(n_subjects=3, n_texts=10)
    with pytest.raises(ValueError):
        make_folds(dataset, n_test_per_fold=2, n_val_per_fold=2)
