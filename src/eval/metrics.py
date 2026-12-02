from __future__ import annotations

from typing import Sequence

import torch


def _edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    previous = list(range(len(hyp) + 1))
    for i, ref_token in enumerate(ref, start=1):
        current = [i]
        for j, hyp_token in enumerate(hyp, start=1):
            cost = 0 if ref_token == hyp_token else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def wer(predictions: Sequence[str], references: Sequence[str]) -> float:
    edits = 0
    words = 0
    for pred, ref in zip(predictions, references):
        ref_tokens = ref.split()
        edits += _edit_distance(ref_tokens, pred.split())
        words += len(ref_tokens)
    return edits / max(1, words)


def bleu_scores(predictions: Sequence[str], references: Sequence[str]) -> dict[str, float]:
    import sacrebleu

    scores = {}
    for order in range(1, 5):
        metric = sacrebleu.BLEU(max_ngram_order=order, smooth_method="exp")
        result = metric.corpus_score(predictions, [references])
        scores[f"bleu_{order}"] = result.score / 100.0
    return scores


def rouge_scores(predictions: Sequence[str], references: Sequence[str]) -> dict[str, float]:
    from rouge_score import rouge_scorer

    stemmed = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    plain = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)
    totals = {
        "rouge1_precision": 0.0,
        "rouge1_recall": 0.0,
        "rouge1_f": 0.0,
        "rouge1_f_nostem": 0.0,
    }
    for pred, ref in zip(predictions, references):
        score = stemmed.score(ref, pred)["rouge1"]
        totals["rouge1_precision"] += score.precision
        totals["rouge1_recall"] += score.recall
        totals["rouge1_f"] += score.fmeasure
        totals["rouge1_f_nostem"] += plain.score(ref, pred)["rouge1"].fmeasure
    n = max(1, len(predictions))
    return {key: value / n for key, value in totals.items()}


def official_bleu(
    pred_tokens: Sequence[Sequence[str]],
    ref_tokens: Sequence[Sequence[str]],
) -> dict[str, float]:
    """BLEU exactly as the official EEG-To-Text eval code computes it: nltk
    corpus_bleu over BART subword tokens, no smoothing, no sentence averaging."""
    from nltk.translate.bleu_score import corpus_bleu

    references = [[tokens] for tokens in ref_tokens]
    weights_list = [(1.0,), (0.5, 0.5), (1 / 3,) * 3, (0.25,) * 4]
    scores = {}
    for weights in weights_list:
        scores[f"bpe_bleu_{len(weights)}"] = 100.0 * corpus_bleu(
            references, list(pred_tokens), weights=weights
        )
    return scores


def token_accuracy(
    predicted_ids: torch.Tensor,
    target_ids: torch.Tensor,
    ignore_index: int = -100,
) -> float:
    mask = target_ids != ignore_index
    if not mask.any():
        return 0.0
    return float((predicted_ids[mask] == target_ids[mask]).float().mean())


def compute_metrics(predictions: Sequence[str], references: Sequence[str]) -> dict[str, float]:
    metrics = {}
    metrics.update(bleu_scores(predictions, references))
    metrics.update(rouge_scores(predictions, references))
    metrics["wer"] = wer(predictions, references)
    return metrics
