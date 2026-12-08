"""Six-fold calibrated decoding with word-level EEG evidence fusion (WLE-CRD).

Combines the sentence-level EEG->MiniLM cosine (dumped by calib_decode) with a
word-level evidence score: per-word EEG vectors are mapped by a shared ridge to
frozen MiniLM word embeddings, and a candidate sentence is scored by the mean
over predicted words of the best cosine to any of its words (bag-of-words
evidence). Scores are z-normalised inside a candidate pool and fused as
(1-beta)*cos + beta*bag. Controls: sentence cos from the shuffled-EEG dump and
word bags permuted across sentences within subject.

Writes calib_decode-compatible JSON so calib_significance.py and
report_table.py can consume it.

Usage: python scripts/wbag_decode.py --split val --pool freq --topm 100 --beta 0.5
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import math
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.split import load_folds  # noqa: E402
from src.data.zuco import (  # noqa: E402
    build_subject_stats, is_usable, load_datasets, normalize_1d,
)
from src.eval.metrics import compute_metrics  # noqa: E402
from src.utils.text_embeddings import ContextualWordEmbedder, TextEmbedder  # noqa: E402

WORD = re.compile(r"[a-z0-9']+")


def toks(text):
    return WORD.findall(str(text).lower())


def unit(M):
    return M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-8)


def zscore(v):
    return (v - v.mean()) / (v.std() + 1e-8)


def low_rank(M, rank):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    r = min(rank, S.size)
    return (U[:, :r] * S[:r]) @ Vt[:r]


def token_f1(pred_tokens, ref_counter):
    """Unstemmed token F1 between a candidate and a reference."""
    if not pred_tokens:
        return 0.0
    pc = Counter(pred_tokens)
    overlap = sum(min(pc[w], ref_counter[w]) for w in pc)
    if overlap == 0:
        return 0.0
    p = overlap / len(pred_tokens)
    r = overlap / max(1, sum(ref_counter.values()))
    return 2.0 * p * r / (p + r)


def align_word_pairs(tokn, text):
    """Monotone alignment of EEG word tokens to sentence word tokens."""
    words = toks(text)
    sm = difflib.SequenceMatcher(a=list(tokn), b=words, autojunk=False)
    pairs = []
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            pairs.append((a + k, words[b + k]))
    return pairs, words


def ridge_fit(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def order_score(P, cand_embs, window=1):
    """Order-sensitive variant of the word-bag score.

    Each predicted word may match only candidate words within a positional
    window around its proportional position, so the score falls when the
    predicted sequence is permuted.
    """
    n = P.shape[0]
    scores = np.empty(len(cand_embs), dtype=np.float64)
    for ci, E in enumerate(cand_embs):
        if E.shape[0] == 0:
            scores[ci] = -1.0
            continue
        C = P @ E.T
        m = E.shape[0]
        if n == 1 or m == 1:
            scores[ci] = float(C.max())
            continue
        pos = np.linspace(0.0, m - 1.0, n)[:, None]
        jj = np.arange(m)[None, :]
        lo = np.maximum(0.0, pos - window)
        hi = np.minimum(m - 1.0, pos + window)
        mask = (jj >= lo) & (jj <= hi)
        scores[ci] = float(np.where(mask, C, -2.0).max(axis=1).mean())
    return scores


class SeqWordEncoder(nn.Module):
    """Contextual word encoder: maps an EEG word sequence to word embeddings."""

    def __init__(self, in_dim, dim, out_dim, layers, heads, dropout, max_len=256):
        super().__init__()
        self.inp = nn.Linear(in_dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(dim, out_dim)

    def forward(self, x, mask):
        h = self.inp(x) + self.pos[:, : x.size(1)]
        h = self.enc(h, src_key_padding_mask=~mask)
        return F.normalize(self.out(h), dim=-1)


def ot_cost(P, E, eps=0.05, iters=30):
    """Entropic optimal-transport cost between predicted and candidate words."""
    n, m = P.shape[0], E.shape[0]
    if n == 0 or m == 0:
        return 2.0
    C = 1.0 - P @ E.T
    K = np.exp(-(C - C.min()) / eps)
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    v = np.ones(m)
    for _ in range(iters):
        u = a / (K @ v + 1e-12)
        v = b / (K.T @ u + 1e-12)
    return float((u[:, None] * K * v[None, :] * C).sum())


def psd_power(C, power, shrink=1e-3):
    """Symmetric matrix power with eigenvalue clipping and ridge shrinkage."""
    d = C.shape[0]
    C = 0.5 * (C + C.T)
    C = C + shrink * (np.trace(C) / d + 1e-8) * np.eye(d)
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-8, None) ** power
    return (V * w) @ V.T


def fit_reader_map(Z, Y, W, lam, prior=0.0, rank=0):
    """Reader map with an optional shared-map prior and low-rank correction.

    prior > 0 adds lam * ||Ws - W||^2 to the ridge objective. rank > 0 keeps
    only the leading singular values of the correction Ws - W. With
    prior=0 and rank=0 this is the plain support ridge.
    """
    if prior > 0:
        if W is None:
            raise ValueError("calib prior needs the shared ridge map")
        Ws = np.linalg.solve(
            Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ Y + prior * W
        )
    else:
        Ws = ridge_fit(Z, Y, lam)
    if rank > 0:
        if W is None:
            raise ValueError("low-rank correction needs the shared ridge map")
        D = Ws - W
        U, S, Vt = np.linalg.svd(D, full_matrices=False)
        r = min(rank, S.size)
        Ws = W + (U[:, :r] * S[:r]) @ Vt[:r]
    return Ws


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/anchor_recipe.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--folds", default="0,1,2,3,4,5")
    parser.add_argument("--pool", choices=["freq", "len", "union", "all"], default="freq")
    parser.add_argument("--gallery", choices=["train", "split", "all"],
                        default="train",
                        help="'split' uses the unique sentences of the evaluated "
                             "split, 'all' every unique sentence in the dataset; "
                             "both contain the reference so Recall@k/MRR are "
                             "well defined")
    parser.add_argument("--topm", type=int, default=100)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.0,
                        help="weight of the length-proximity term inside the score")
    parser.add_argument("--prior-only", action="store_true",
                        help="analysis control: score candidates with length and "
                             "frequency priors only, ignoring EEG evidence")
    parser.add_argument("--len-scale", type=float, default=1.0)
    parser.add_argument("--len-source", choices=["support", "eeg", "blend"],
                        default="support",
                        help="target length for the proximity prior: the subject's "
                             "mean support length, the trial's own EEG word count, "
                             "or their average")
    parser.add_argument("--dump-suffix", default="_topm100_dump",
                        help="suffix of the calib_decode dump holding cosine rows")
    parser.add_argument("--allow-missing-cosine", action="store_true",
                        help="continue without the sentence-cosine dump when it "
                             "is not needed (no neighbour prior or sent ridge)")
    parser.add_argument("--out-tag", default="",
                        help="extra tag appended to the output filename")
    parser.add_argument("--pca", type=int, default=200)
    parser.add_argument("--lam", type=float, default=100.0)
    parser.add_argument("--reader-lams", default="",
                        help="comma-separated ridge penalties; the reader word "
                             "map is the average prediction of one map per value")
    parser.add_argument("--word-map", choices=["shared", "support", "blend"], default="shared")
    parser.add_argument("--word-emb-cache", default="",
                        help="npz of raw-EEG encoder word embeddings keyed "
                             "by '<subject>|<sentence index>'")
    parser.add_argument("--word-emb-mix", type=float, default=1.0,
                        help="weight of the cached encoder embeddings when "
                             "blending with the ridge word map (1 = replace)")
    parser.add_argument("--support-k", type=int, default=-1,
                        help="limit support pairs used to fit the per-subject word map "
                             "(>=0 caps the count; 0 disables the subject map)")
    parser.add_argument("--len-k", type=int, default=0,
                        help="limit support pairs used to fit the length law "
                             "(0 uses the full support pool)")
    parser.add_argument("--support-text-k", type=int, default=0,
                        help="limit support sentences used for the shortlist prior "
                             "(0 uses the full support pool)")
    parser.add_argument("--support-sample",
                        choices=["head", "rand", "kcenter", "vocab", "dopt"],
                        default="head",
                        help="how to pick K support pairs; support lists are sorted by "
                             "text, so 'head' is a length-biased subset; 'kcenter' "
                             "and 'vocab' select diverse or vocabulary-covering "
                             "calibration sentences")
    parser.add_argument("--support-source", choices=["self", "rotate"], default="self",
                        help="rotate fits the subject word map on another subject's support "
                             "(wrong-subject calibration control)")
    parser.add_argument("--state-source", choices=["self", "rotate"], default="self",
                        help="rotate the test reader's normalization and length law to "
                             "another subject (reader-state control)")
    parser.add_argument("--test-support", choices=["all", "list"], default="all",
                        help="test-split calibration: 'all' uses every training-text "
                             "trial recorded by the test subject; 'list' uses the "
                             "100-sentence support list from the fold manifest")
    parser.add_argument("--map-prior", action="store_true",
                        help="shrink the subject map toward the shared map (MAP ridge)")
    parser.add_argument("--blend-k", type=float, default=0.0,
                        help="K0 of the K-adaptive blend toward the shared map: "
                             "alpha=K0/(K0+K) on the shared prediction")
    parser.add_argument("--prior-kref", type=float, default=0.0,
                        help="with --map-prior, scale the prior precision as "
                             "lam*(kref/K), i.e. 1/K regularization")
    parser.add_argument("--eb-prior", type=float, default=0.0,
                        help="Empirical-Bayes diagonal prior on the reader map: "
                             "scale multiplying the per-dimension prior "
                             "precision learned from training readers (0 = off)")
    parser.add_argument("--eb-shrink", type=float, default=0.5,
                        help="shrink the learned per-dimension variance toward "
                             "its mean (0 = raw, 1 = scalar prior)")
    parser.add_argument("--calib-prior", type=float, default=0.0,
                        help="prior precision pulling the reader map toward the "
                             "shared map (0 keeps the plain support ridge)")
    parser.add_argument("--calib-rank", type=int, default=0,
                        help="rank of the reader correction Ws-W (0 keeps all "
                             "singular values)")
    parser.add_argument("--shuffle-mode",
                        choices=["global", "length", "fix", "fixsum", "duration"],
                        default="global",
                        help="random donor permutation; 'length' draws donors "
                             "from trials with the same retained word count; "
                             "'fix' also matches the number of fixated words; "
                             "'fixsum' also matches the total fixation count; "
                             "'duration' additionally matches total reading "
                             "time (requires --reading-time-file)")
    parser.add_argument("--shuffle-bin", type=int, default=1,
                        help="with --shuffle-mode length, bin word counts by "
                             "this width (1 = exact match)")
    parser.add_argument("--len-match-ref", type=int, default=None,
                        help="analysis-only: restrict candidates to bank sentences "
                             "whose length differs from the reference by at most "
                             "this many words (uses reference length)")
    parser.add_argument("--align", choices=["none", "ea", "coral"], default="none",
                        help="zero-label alignment of word vectors: 'ea' whitens "
                             "with the support covariance, 'coral' maps the support "
                             "mean/covariance onto the training set")
    parser.add_argument("--word-drop", type=float, default=0.0,
                        help="simulate segmentation errors by dropping each word "
                             "recording with this probability")
    parser.add_argument("--extra-bank-file", default="",
                        help="text file of external candidate sentences; test "
                             "references are removed before scoring")
    parser.add_argument("--bank-limit", type=int, default=0,
                        help="keep only the N most frequent bank sentences "
                             "(0 keeps the full fold bank)")
    parser.add_argument("--bank-exclude-support", action="store_true",
                        help="remove the test readers' support sentences from "
                             "the bank")
    parser.add_argument("--subj-norm", action="store_true",
                        help="per-subject whitening from calibration pairs")
    parser.add_argument("--subj-norm-k", type=int, default=50)
    parser.add_argument("--subj-norm-shrink", type=float, default=500.0)
    parser.add_argument("--channels", type=int, default=105)
    parser.add_argument("--channel-keep", default="",
                        help="comma-separated 0-based electrode indices to keep "
                             "(overrides --channels; for electrode ablations)")
    parser.add_argument("--noise", type=float, default=0.0,
                        help="gaussian noise on the predicted word embeddings")
    parser.add_argument("--lm-weight", type=float, default=0.0,
                        help="weight on a bigram bank-fluency prior")
    parser.add_argument("--prior-w", type=float, default=0.0,
                        help="weight of the sentence-frequency prior (MAP term)")
    parser.add_argument("--idf", type=float, default=0.0,
                        help="exponent of corpus IDF weighting on predicted-word evidence")
    parser.add_argument("--order-weight", type=float, default=0.0,
                        help="blend weight of the order-aware alignment score "
                             "against the word-bag score")
    parser.add_argument("--order-window", type=int, default=1,
                        help="half-width in candidate words of the positional "
                             "window used by the order-aware score")
    parser.add_argument("--shuffle-order", action="store_true",
                        help="control: permute predicted word order before "
                             "computing the order-aware score")
    parser.add_argument("--order-rerank", type=int, default=0,
                        help="rerank the top-N candidates of the base score by "
                             "the order-aware score (0 disables)")
    parser.add_argument("--contextual", action="store_true",
                        help="use per-occurrence contextual word vectors from "
                             "the sentence encoder as targets and candidates")
    parser.add_argument("--context-cache",
                        default="data/cache/minilm_context.pkl")
    parser.add_argument("--context-mix", type=float, default=1.0,
                        help="0 uses context-free targets, 1 uses contextual "
                             "targets, intermediate values interpolate")
    parser.add_argument("--rerank-head", action="store_true",
                        help="fit a per-reader linear retrieval head on support "
                             "queries with the reference removed from the bank")
    parser.add_argument("--rerank-exact", action="store_true",
                        help="fit a per-reader linear ranker on support queries "
                             "whose reference sentence is present in the bank")
    parser.add_argument("--rerank-l2", type=float, default=1.0,
                        help="ridge penalty for the retrieval head")
    parser.add_argument("--rerank-f1-weight", type=float, default=0.5,
                        help="F1 share of the mix target for the rerank head")
    parser.add_argument("--rerank-target", choices=["sem", "f1", "mix"],
                        default="sem",
                        help="support target for the retrieval head")
    parser.add_argument("--map-rank", type=int, default=0,
                        help="truncate the shared and reader maps to this rank "
                             "(0 keeps the full ridge solution)")
    parser.add_argument("--sem-weight", type=float, default=0.0,
                        help="weight of the predicted sentence-embedding cosine "
                             "in the retrieval score")
    parser.add_argument("--decode", choices=["score", "f1"], default="score",
                        help="'f1' scores candidates by expected token-F1 under "
                             "a support-calibrated word posterior")
    parser.add_argument("--f1-tau", type=float, default=0.05,
                        help="temperature of the cosine word posterior")
    parser.add_argument("--f1-lambda", type=float, default=1.0,
                        help="blend of expected-F1 score against bag evidence "
                             "(1 = pure F1, 0 = pure bag)")
    parser.add_argument("--f1-dup", action="store_true",
                        help="count repeated candidate words separately in the "
                             "expected-F1 coverage (default: unique words)")
    parser.add_argument("--f1-lenref", type=float, default=0.0,
                        help="expected reference length in the F1 denominator; "
                             "0 uses the reader's support mean length")
    parser.add_argument("--count-source",
                        choices=["self", "donor", "cross", "support", "random"],
                        default="self",
                        help="retained word count for the F1 denominator and "
                             "the EEG length prior: the trial's own count, the "
                             "donor trial's count, the crossed assignment "
                             "(real EEG with donor count, donor EEG with real "
                             "count), the reader's support mean, or an "
                             "independently shuffled count held fixed across "
                             "the real and donor conditions")
    parser.add_argument("--word-prior-alpha", type=float, default=0.0,
                        help="mix the EEG word posterior with the reader's "
                             "support unigram distribution (0 = EEG only, "
                             "1 = support prior only)")
    parser.add_argument("--word-prior-smooth", type=float, default=1.0,
                        help="additive smoothing for the support unigram prior")
    parser.add_argument("--neighbor-prior-k", type=int, default=0,
                        help="build a trial-specific unigram prior from the "
                             "EEG sentence cosine's top-k neighbours (0 disables)")
    parser.add_argument("--neighbor-prior-alpha", type=float, default=0.0,
                        help="mix the neighbour prior into the word posterior")
    parser.add_argument("--neighbor-prior-tau", type=float, default=0.05,
                        help="softmax temperature over neighbour cosines")
    parser.add_argument("--text-f1-prior", type=float, default=0.0,
                        help="add a text-only expected-F1 score computed from "
                             "the reader's support unigrams")
    parser.add_argument("--text-ngram-prior", type=float, default=0.0,
                        help="weight of a support-fitted bigram log-likelihood "
                             "prior over candidate sentences")
    parser.add_argument("--pool-sem", type=int, default=0,
                        help="add the top-k sentence-cosine candidates to the "
                             "union pool")
    parser.add_argument("--pool-f1", type=int, default=0,
                        help="add the top-k expected-F1 candidates to the pool")
    parser.add_argument("--pool-order", type=int, default=0,
                        help="add the top-k order-score candidates to the pool")
    parser.add_argument("--sem-shortlist", type=int, default=0,
                        help="restrict selection to the top-k sentence-cosine "
                             "candidates, then apply the fused score")
    parser.add_argument("--sem-rerank", type=int, default=0,
                        help="rerank the top-k fused candidates by the EEG "
                             "sentence cosine (0 disables)")
    parser.add_argument("--sem-rerank-lambda", type=float, default=1.0,
                        help="weight of the sentence cosine in the top-k rerank")
    parser.add_argument("--f1-rerank", type=int, default=0,
                        help="rerank the top-k semantic candidates by the "
                             "expected-F1 score (0 disables)")
    parser.add_argument("--f1-rerank-prior", type=float, default=0.0,
                        help="weight of the support-unigram F1 prior in the "
                             "top-k rerank")
    parser.add_argument("--f1-gate", type=float, default=0.0,
                        help="if >0, fuse the F1/prior score only when the "
                             "semantic top-1 margin is below this value")
    parser.add_argument("--f1-gate-lambda", type=float, default=1.0,
                        help="weight of the F1/prior score in the gated fusion")
    parser.add_argument("--gate-prior-alpha", type=float, default=0.3,
                        help="support-unigram mix used by the gated F1 score")
    parser.add_argument("--reader-alpha", default="",
                        help="comma-separated SUBJ=alpha overrides for the "
                             "support prior")
    parser.add_argument("--reader-sem", default="",
                        help="comma-separated SUBJ=weight overrides for the "
                             "predicted sentence cosine")
    parser.add_argument("--reader-f1lam", default="",
                        help="comma-separated SUBJ=lambda overrides for the "
                             "expected-F1 blend")
    parser.add_argument("--reader-beta", default="",
                        help="comma-separated SUBJ=beta overrides for the "
                             "bag-versus-cosine blend")
    parser.add_argument("--lex-head", choices=["none", "ridge"], default="none",
                        help="fit a closed-form EEG-to-word classifier for the "
                             "expected-F1 word posterior")
    parser.add_argument("--lex-lam", type=float, default=100.0,
                        help="ridge penalty for the lexical word classifier")
    parser.add_argument("--lex-tau", type=float, default=0.05,
                        help="temperature of the lexical word posterior")
    parser.add_argument("--lex-mix", type=float, default=0.5,
                        help="mix of the lexical-head posterior against the "
                             "embedding-similarity posterior")
    parser.add_argument("--lex-scope", choices=["shared", "support"],
                        default="shared",
                        help="fit the lexical head on all training readers or "
                             "per reader on the support pool")
    parser.add_argument("--lex-idf", action="store_true",
                        help="weight lexical-head training words by inverse "
                             "document frequency")
    parser.add_argument("--infonce-head", choices=["none", "linear"],
                        default="none",
                        help="train a discriminative EEG-to-word projection "
                             "with InfoNCE and mix its posterior")
    parser.add_argument("--infonce-tau", type=float, default=0.05)
    parser.add_argument("--infonce-l2", type=float, default=1e-4)
    parser.add_argument("--infonce-epochs", type=int, default=30)
    parser.add_argument("--infonce-batch", type=int, default=512)
    parser.add_argument("--infonce-lr", type=float, default=1e-3)
    parser.add_argument("--infonce-mix", type=float, default=0.5)
    parser.add_argument("--infonce-cw", choices=["none", "sqrt", "inv"],
                        default="sqrt")
    parser.add_argument("--sent-ridge", action="store_true",
                        help="fit an auxiliary sentence-level ridge on the mean "
                             "word representation and use its cosine as the "
                             "semantic stream (needed when the gallery is not "
                             "the training bank)")
    parser.add_argument("--ot-weight", type=float, default=0.0,
                        help="blend weight of the entropic word-transport score "
                             "against the bag score")
    parser.add_argument("--ot-eps", type=float, default=0.05)
    parser.add_argument("--ot-iters", type=int, default=30)
    parser.add_argument("--word-metrics", action="store_true",
                        help="also report word-level Recall@k/MRR of the true "
                             "text word among the corpus vocabulary")
    parser.add_argument("--word-vocab-size", type=int, default=0,
                        help="restrict word retrieval to the N most frequent "
                             "corpus words (0 keeps the full vocabulary)")
    parser.add_argument("--head", choices=["ridge", "mlp", "seq"], default="ridge",
                        help="shared word-map learner: closed-form ridge, MLP, "
                             "or contextual sequence encoder")
    parser.add_argument("--reader-head", choices=["ridge", "mlp"], default="ridge",
                        help="reader-specific map learner; 'mlp' fine-tunes the "
                             "shared MLP on the reader's support words")
    parser.add_argument("--support-features", choices=["pca", "mlp"], default="pca",
                        help="features for the support ridge: PCA inputs or the "
                             "shared MLP hidden layer")
    parser.add_argument("--reader-epochs", type=int, default=20)
    parser.add_argument("--reader-lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seq-dim", type=int, default=256)
    parser.add_argument("--seq-layers", type=int, default=2)
    parser.add_argument("--seq-heads", type=int, default=4)
    parser.add_argument("--seq-dropout", type=float, default=0.1)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reading-time-file", default="",
                        help="pickle of {reader: {sentence_text: total TRT ms}} "
                             "from scripts/build_reading_times.py; enables "
                             "--shuffle-mode duration")
    parser.add_argument("--duration-bin", type=float, default=200.0,
                        help="width in ms of the reading-time matching bin")
    args = parser.parse_args()
    args.reading_times = None
    if args.reading_time_file:
        import pickle as _pickle
        with open(args.reading_time_file, "rb") as _h:
            args.reading_times = _pickle.load(_h)
        print(f"[reading-times] {len(args.reading_times)} readers", flush=True)

    emb_cache = None
    if args.word_emb_cache:
        zc = np.load(args.word_emb_cache, allow_pickle=True)
        emb_cache = {}
        for name in zc.files:
            if name.endswith("__emb"):
                base = name[:-len("__emb")]
                emb_cache[base] = (zc[base + "__words"],
                                   zc[name].astype(np.float64))
        print(f"[emb-cache] {len(emb_cache)} sentences", flush=True)
    emb_stats = {"used": 0, "fallback": 0}

    def parse_map(spec):
        out = {}
        for part in spec.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                out[k.strip()] = float(v)
        return out

    reader_alpha = parse_map(args.reader_alpha)
    reader_sem = parse_map(args.reader_sem)
    reader_f1lam = parse_map(args.reader_f1lam)
    reader_beta = parse_map(args.reader_beta)

    cfg = yaml.safe_load(open(args.config))
    dataset = load_datasets(cfg["dataset_pickles"])
    folds = {f.fold: f for f in load_folds(cfg["fold_manifest"])}
    eeg_type, bands = cfg["eeg_type"], cfg["bands"]
    embedder = TextEmbedder(cfg["text_model"], cache_path=cfg.get("text_cache"))
    ctx_embedder = (ContextualWordEmbedder(
        cfg["text_model"], cache_path=args.context_cache)
        if args.contextual else None)
    text_of = lambda p: str(dataset[p[0]][p[1]]["content"])

    def contextual_targets(text, tokn):
        """Align EEG word occurrences to sentence words, then take the
        contextual vector of each matched occurrence."""
        tv = ctx_embedder.encode([text])[0]
        words = toks(text)
        out = np.zeros((len(tokn), ctx_embedder.dim), dtype=np.float64)
        assigned = np.zeros(len(tokn), dtype=bool)
        sm = difflib.SequenceMatcher(a=list(tokn), b=words, autojunk=False)
        for block in sm.get_matching_blocks():
            for k in range(block.size):
                i, j = block.a + k, block.b + k
                if i < len(tokn) and j < len(tv):
                    out[i] = tv[j]
                    assigned[i] = True
        if not assigned.all():
            have = np.where(assigned)[0]
            for i in np.where(~assigned)[0]:
                if have.size:
                    j = int(have[np.argmin(np.abs(have - i))])
                    out[i] = out[j]
                elif len(tv):
                    out[i] = tv[min(i, len(tv) - 1)]
        out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
        if args.context_mix < 1.0 and len(tokn):
            cf = unit(embedder.encode(
                [str(t) for t in tokn]).astype(np.float64))
            out = unit(args.context_mix * out + (1.0 - args.context_mix) * cf)
        return out
    suffix = f"_wbag{args.topm}{args.pool}{args.len_scale:g}b{args.beta:g}"
    if args.gamma:
        suffix += f"g{args.gamma:g}"
        if args.len_source != "support":
            suffix += f"_ls{args.len_source}"
    if args.prior_only:
        suffix += "_ponly"
    if args.word_map != "shared":
        suffix += f"_{args.word_map}"
    if args.reader_lams:
        suffix += "_rl" + args.reader_lams.replace(",", "-")
    if args.support_k >= 0:
        suffix += f"_sk{args.support_k}"
        if args.support_sample != "head":
            suffix += f"_{args.support_sample}"
    if args.len_k:
        suffix += f"_lk{args.len_k}"
    if args.support_text_k:
        suffix += f"_tk{args.support_text_k}"
    if args.support_source != "self":
        suffix += f"_src{args.support_source}"
    if args.state_source != "self":
        suffix += f"_state{args.state_source}"
    if args.reader_head != "ridge":
        suffix += "_rhmlp"
    if args.split == "test" and args.test_support == "list":
        suffix += "_suplist"
    if args.map_prior:
        suffix += "_prior"
    if args.blend_k:
        suffix += f"_bk{args.blend_k:g}"
    if args.prior_kref:
        suffix += f"_pk{args.prior_kref:g}"
    if args.eb_prior:
        suffix += f"_eb{args.eb_prior:g}s{args.eb_shrink:g}"
    if args.calib_prior:
        suffix += f"_cp{args.calib_prior:g}"
    if args.calib_rank:
        suffix += f"_cr{args.calib_rank}"
    if args.shuffle_mode != "global":
        suffix += f"_sm{args.shuffle_mode}{args.shuffle_bin:g}"
        if args.shuffle_mode == "duration":
            suffix += f"d{args.duration_bin:g}"
    if args.len_match_ref is not None:
        suffix += f"_lmref{args.len_match_ref}"
    if args.subj_norm:
        suffix += f"_wn{args.subj_norm_k}"
        if args.subj_norm_shrink != 500.0:
            suffix += f"s{args.subj_norm_shrink:g}"
    if args.align != "none":
        suffix += f"_align{args.align}"
    if args.word_drop:
        suffix += f"_wd{args.word_drop:g}"
    if args.bank_limit:
        suffix += f"_bk{args.bank_limit}"
    if args.extra_bank_file:
        suffix += "_xb"
    if args.channels != 105:
        suffix += f"_ch{args.channels}"
    if args.noise:
        suffix += f"_noise{args.noise}"
    if args.prior_w:
        suffix += f"_pw{args.prior_w:g}"
    if args.lm_weight:
        suffix += f"_lm{args.lm_weight:g}"
    if args.idf:
        suffix += f"_idf{args.idf:g}"
    if args.infonce_head != "none":
        suffix += f"_ince{args.infonce_tau:g}m{args.infonce_mix:g}"
    if args.order_weight:
        suffix += f"_ordw{args.order_weight:g}win{args.order_window}"
    if args.shuffle_order:
        suffix += "_ordshuf"
    if args.order_rerank:
        suffix += f"_rr{args.order_rerank}"
    if args.head == "seq":
        suffix += (f"_seq{args.epochs}d{args.seq_dim}L{args.seq_layers}"
                   f"H{args.seq_heads}")
    elif args.head == "mlp":
        suffix += f"_mlp{args.epochs}h{args.hidden}"
    if args.contextual:
        suffix += "_ctx"
        if args.context_mix != 1.0:
            suffix += f"mix{args.context_mix:g}"
    if args.rerank_head:
        suffix += f"_rh{args.rerank_target}{args.rerank_l2:g}"
    if args.rerank_exact:
        suffix += f"_rex{args.rerank_l2:g}"
    if args.map_rank:
        suffix += f"_mr{args.map_rank}"
    if args.sem_weight:
        suffix += f"_sw{args.sem_weight:g}"
    if args.decode == "f1":
        suffix += f"_f1t{args.f1_tau:g}l{args.f1_lambda:g}"
        if args.f1_dup:
            suffix += "dup"
        if args.f1_lenref > 0:
            suffix += f"lr{args.f1_lenref:g}"
    if args.gallery != "train":
        suffix += f"_gal{args.gallery}"
    if args.sent_ridge:
        suffix += "_sr"
    if args.ot_weight:
        suffix += f"_ot{args.ot_weight:g}e{args.ot_eps:g}"
    if args.word_metrics:
        suffix += "_wm"
        if args.word_vocab_size:
            suffix += f"v{args.word_vocab_size}"
    suffix += args.out_tag

    n_ch = 105
    if args.channel_keep:
        keep_ch = np.unique(np.array(
            [int(v) for v in args.channel_keep.split(",") if v.strip() != ""],
            dtype=int))
        if keep_ch.size == 0 or keep_ch.min() < 0 or keep_ch.max() >= n_ch:
            raise SystemExit("--channel-keep indices must lie in [0, 105)")
    elif args.channels >= n_ch:
        keep_ch = np.arange(n_ch)
    else:
        keep_ch = np.linspace(0, n_ch - 1, args.channels).round().astype(int)

    for fold_id in [int(f) for f in args.folds.split(",")]:
        fold = folds[fold_id]
        cache = {}
        subjects = fold.val_subjects if args.split == "val" else fold.test_subjects
        train_texts = [text_of(p) for p in fold.train]
        train_text_set = set(train_texts)
        subj_stats = None
        if args.subj_norm:
            pairs_by_subject = {
                s: (list(fold.support.get(s, [])) if args.split == "test" else
                    [(s, i) for i, smp in enumerate(dataset[s])
                     if smp and str(smp.get("content")) in train_text_set])
                for s in subjects
            }
            for s in {p[0] for p in fold.train}:
                pairs_by_subject[s] = [p for p in fold.train if p[0] == s]
            subj_stats = build_subject_stats(
                dataset, pairs_by_subject, k=args.subj_norm_k,
                seed=args.seed + fold_id, eeg_type=eeg_type, bands=bands,
                shrink=args.subj_norm_shrink,
            )
            if len(keep_ch) < n_ch:
                idx = np.concatenate(
                    [keep_ch + b * n_ch for b in range(len(bands))])
                subj_stats = {
                    s: (m[idx], sd[idx]) for s, (m, sd) in subj_stats.items()
                }
            print(f"[fold{fold_id}] subj-norm k={args.subj_norm_k} "
                  f"subjects={len(subj_stats)}", flush=True)

        align_maps = {}
        if args.align != "none":
            train_texts_set = set(train_texts)

            def align_pairs(subject):
                if args.split == "test":
                    return list(fold.support.get(subject, []))
                return [(subject, i) for i, s in enumerate(dataset[subject])
                        if s and str(s.get("content")) in train_texts_set]

            def align_words(pairs):
                out = []
                for subj, idx in pairs:
                    sample = dataset[subj][idx]
                    if not is_usable(sample, eeg_type, bands):
                        continue
                    for word in sample["word"]:
                        raw = word.get("content")
                        if not raw or not toks(raw):
                            continue
                        vec = np.concatenate([
                            np.asarray(word["word_level_EEG"][eeg_type][eeg_type + b],
                                       dtype=np.float32)[keep_ch]
                            for b in bands
                        ])
                        if vec.size != len(keep_ch) * len(bands):
                            continue
                        out.append(normalize_1d(torch.from_numpy(vec)).numpy())
                return np.stack(out) if out else None

            global_vecs = align_words(fold.train) if args.align == "coral" else None
            if global_vecs is not None:
                mu_g = global_vecs.mean(0)
                C_g = np.cov(global_vecs, rowvar=False)
                C_g_half = psd_power(C_g, 0.5)
            for subject in subjects:
                vecs = align_words(align_pairs(subject))
                if vecs is None or len(vecs) < 20:
                    continue
                mu_s = vecs.mean(0)
                C_s = np.cov(vecs, rowvar=False)
                if args.align == "ea":
                    align_maps[subject] = (psd_power(C_s, -0.5), np.zeros_like(mu_s))
                else:
                    A = C_g_half @ psd_power(C_s, -0.5)
                    align_maps[subject] = (A, mu_g - A @ mu_s)
            print(f"[fold{fold_id}] align={args.align} subjects={len(align_maps)}",
                  flush=True)

        drop_pairs = (set(fold.val if args.split == "val" else fold.test)
                      if args.word_drop > 0 else set())
        state_norm = {}

        def word_vecs(pair):
            if pair not in cache:
                subject, index = pair
                sample = dataset[subject][index]
                if not is_usable(sample, eeg_type, bands):
                    cache[pair] = None
                else:
                    vecs, tokn = [], []
                    for word in sample["word"]:
                        raw = word.get("content")
                        tok = toks(raw)[0] if raw and toks(raw) else None
                        if tok is None:
                            continue
                        vec = np.concatenate([
                            np.asarray(word["word_level_EEG"][eeg_type][eeg_type + band],
                                       dtype=np.float32)[keep_ch]
                            for band in bands
                        ])
                        if vec.size != len(keep_ch) * len(bands) or not np.isfinite(vec).all():
                            continue
                        vec = normalize_1d(torch.from_numpy(vec)).numpy()
                        norm_subject = state_norm.get(subject, subject)
                        if subj_stats is not None and norm_subject in subj_stats:
                            m_s, sd_s = subj_stats[norm_subject]
                            vec = (vec - m_s.numpy()) / (sd_s.numpy() + 1e-8)
                            vec = normalize_1d(
                                torch.from_numpy(vec.astype(np.float32))
                            ).numpy()
                        if subject in align_maps:
                            A, b = align_maps[subject]
                            vec = normalize_1d(torch.from_numpy(
                                (A @ vec + b).astype(np.float32)
                            )).numpy()
                        vecs.append(vec)
                        tokn.append(tok)
                    if args.word_drop > 0 and vecs and pair in drop_pairs:
                        seed = (args.seed * 10007 + fold_id * 101
                                + int(pair[1]) + (zlib.crc32(str(subject).encode()) % 9973))
                        rs_d = np.random.RandomState(seed)
                        keep = [i for i in range(len(vecs))
                                if rs_d.rand() >= args.word_drop]
                        if not keep:
                            keep = [int(rs_d.randint(0, len(vecs)))]
                        vecs = [vecs[i] for i in keep]
                        tokn = [tokn[i] for i in keep]
                    cache[pair] = (np.stack(vecs), tokn) if vecs else None
            return cache[pair]

        train_pairs = [p for p in fold.train if word_vecs(p) is not None]
        Xw_parts, Yw_parts, tok_w = [], [], []
        for pair in train_pairs:
            vecs, tokn = word_vecs(pair)
            Xw_parts.append(vecs)
            tok_w.extend(tokn)
            if args.contextual:
                Yw_parts.append(contextual_targets(text_of(pair), tokn))
        Xw = np.concatenate(Xw_parts)
        counts = Counter(tok_w)
        mu, sd = Xw.mean(0), Xw.std(0) + 1e-6
        _, _, Vt = np.linalg.svd((Xw - mu) / sd, full_matrices=False)
        V = Vt[: args.pca].T
        Yw = (np.concatenate(Yw_parts) if args.contextual else
              unit(embedder.encode([str(t) for t in tok_w]).astype(np.float64)))
        Zw = ((Xw - mu) / sd) @ V
        if args.head == "seq":
            if args.map_prior:
                raise SystemExit("--map-prior needs the ridge head")
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch.manual_seed(args.seed * 1009 + fold_id)
            Zseq, Yseq = [], []
            for pair in train_pairs:
                vecs, tokn = word_vecs(pair)
                Zseq.append((((vecs - mu) / sd) @ V).astype(np.float32))
                Yseq.append(unit(embedder.encode(
                    [str(t) for t in tokn]).astype(np.float64)).astype(np.float32))
            net = SeqWordEncoder(
                Zseq[0].shape[1], args.seq_dim, Yseq[0].shape[1],
                args.seq_layers, args.seq_heads, args.seq_dropout,
            ).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
            nseq = len(Zseq)
            seq_batch = min(args.batch, 64)
            for ep in range(args.epochs):
                order = torch.randperm(nseq).tolist()
                tot, cnt = 0.0, 0
                for start in range(0, nseq, seq_batch):
                    idxs = order[start:start + seq_batch]
                    maxlen = max(len(Zseq[i]) for i in idxs)
                    x = np.zeros((len(idxs), maxlen, Zseq[0].shape[1]), np.float32)
                    y = np.zeros((len(idxs), maxlen, Yseq[0].shape[1]), np.float32)
                    m = np.zeros((len(idxs), maxlen), bool)
                    for r, i in enumerate(idxs):
                        n = len(Zseq[i])
                        x[r, :n] = Zseq[i]
                        y[r, :n] = Yseq[i]
                        m[r, :n] = True
                    xt = torch.from_numpy(x).to(dev)
                    yt = torch.from_numpy(y).to(dev)
                    mt = torch.from_numpy(m).to(dev)
                    pred = net(xt, mt)
                    loss = ((1.0 - (pred * yt).sum(-1))[mt]).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += float(loss) * len(idxs)
                    cnt += len(idxs)
                if (ep + 1) % 20 == 0:
                    print(f"[fold{fold_id}] seq epoch {ep + 1}/{args.epochs} "
                          f"loss={tot / max(1, cnt):.4f}", flush=True)
            net.eval()
            Wmap = None

            def seq_pred(vecs):
                z = (((vecs - mu) / sd) @ V).astype(np.float32)
                with torch.no_grad():
                    out = net(
                        torch.from_numpy(z[None]).to(dev),
                        torch.ones(1, len(z), dtype=torch.bool, device=dev),
                    )[0]
                return out.cpu().numpy().astype(np.float64)

            def shared_pred(Zp):
                with torch.no_grad():
                    out = net(
                        torch.from_numpy(Zp[None].astype(np.float32)).to(dev),
                        torch.ones(1, Zp.shape[0], dtype=torch.bool, device=dev),
                    )[0]
                return out.cpu().numpy().astype(np.float64)

            def seq_pred(vecs):
                z = (((vecs - mu) / sd) @ V).astype(np.float32)
                with torch.no_grad():
                    out = net(
                        torch.from_numpy(z[None]).to(dev),
                        torch.ones(1, len(z), dtype=torch.bool, device=dev),
                    )[0]
                return out.cpu().numpy().astype(np.float64)
        elif args.head == "mlp":
            if args.map_prior:
                raise SystemExit("--map-prior needs the ridge head")
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch.manual_seed(args.seed * 1009 + fold_id)
            Zt = torch.from_numpy(Zw.astype(np.float32)).to(dev)
            Yt = torch.from_numpy(Yw.astype(np.float32)).to(dev)
            net = nn.Sequential(
                nn.Linear(Zt.shape[1], args.hidden), nn.GELU(),
                nn.Linear(args.hidden, Yt.shape[1]),
            ).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
            nw = Zt.shape[0]
            for ep in range(args.epochs):
                perm = torch.randperm(nw, device=dev)
                tot = 0.0
                for i in range(0, nw, args.batch):
                    idx = perm[i:i + args.batch]
                    pred = F.normalize(net(Zt[idx]), dim=-1)
                    loss = (1.0 - (pred * Yt[idx]).sum(-1)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += float(loss) * len(idx)
                if (ep + 1) % 20 == 0:
                    print(f"[fold{fold_id}] mlp epoch {ep + 1}/{args.epochs} "
                          f"loss={tot / nw:.4f}", flush=True)
            net.eval()
            Wmap = None

            def shared_pred(Zp):
                with torch.no_grad():
                    out = F.normalize(
                        net(torch.from_numpy(Zp.astype(np.float32)).to(dev)), dim=-1
                    )
                return out.cpu().numpy().astype(np.float64)
        else:
            Wmap = ridge_fit(Zw, Yw, args.lam)
            if args.map_rank:
                Wmap = low_rank(Wmap, args.map_rank)

            def shared_pred(Zp):
                return unit(Zp @ Wmap)

        Wsent = None
        if args.sent_ridge:
            SZ, SY = [], []
            for pair in train_pairs:
                vecs, _ = word_vecs(pair)
                SZ.append((((vecs - mu) / sd) @ V).mean(0))
                SY.append(embedder.encode([text_of(pair)])[0])
            Wsent = ridge_fit(np.stack(SZ), unit(np.stack(SY)), args.lam)

        tc = Counter(train_texts)
        if args.bank_exclude_support:
            _supp = set()
            for _s in subjects:
                for _ss, _i in fold.support.get(_s, []):
                    _smp = dataset[_ss][_i]
                    if _smp and _smp.get("content"):
                        _supp.add(str(_smp["content"]))
            train_texts = [t for t in train_texts if t not in _supp]
            tc = Counter(train_texts)
        if args.gallery == "all":
            corpus = sorted({
                str(sample.get("content"))
                for samples in dataset.values() for sample in samples
                if sample and sample.get("content")
            })
        elif args.gallery == "split":
            gallery_pairs = fold.val if args.split == "val" else fold.test
            corpus = sorted({text_of(p) for p in gallery_pairs})
        else:
            corpus = sorted(tc)
            if args.extra_bank_file:
                skip = {text_of(p) for p in (fold.val if args.split == "val"
                                             else fold.test)}
                extra = [line.strip() for line in open(
                    args.extra_bank_file, encoding="utf-8") if line.strip()]
                corpus = sorted(set(corpus) | {t for t in extra if t not in skip})
        print(f"[fold{fold_id}] bank={len(corpus)}", flush=True)
        if args.bank_limit and len(corpus) > args.bank_limit:
            corpus = sorted(corpus, key=lambda t: (-tc[t], t))[: args.bank_limit]
        corpus_index = {t: i for i, t in enumerate(corpus)}
        corpus_emb = unit(embedder.encode(corpus).astype(np.float64))
        corpus_words = sorted({w for t in corpus for w in toks(t)})
        word_index = {w: i for i, w in enumerate(corpus_words)}
        word_emb = unit(embedder.encode(corpus_words).astype(np.float64))
        word_vocab_ids = None
        if args.word_vocab_size > 0:
            freq = Counter(w for t in train_texts for w in toks(t))
            ranked = sorted(corpus_words,
                            key=lambda w: (-freq.get(w, 0), w))[: args.word_vocab_size]
            word_vocab_ids = np.array([word_index[w] for w in ranked])
        cand_word_ids = [[word_index[w] for w in toks(t) if w in word_index]
                         for t in corpus]
        cand_unique_ids = [np.unique(ids) if ids else np.zeros(0, dtype=int)
                           for ids in cand_word_ids]
        if args.contextual:
            ctx_list = ctx_embedder.encode(corpus)
            cand_embs = []
            for ids, cv in zip(cand_word_ids, ctx_list):
                if args.context_mix >= 1.0 or len(ids) != len(cv):
                    cand_embs.append(cv.astype(np.float64))
                else:
                    cand_embs.append(unit(
                        args.context_mix * cv
                        + (1.0 - args.context_mix) * word_emb[ids]))
        else:
            cand_embs = [word_emb[ids] for ids in cand_word_ids]
        cand_len = np.array([len(t.split()) for t in corpus], dtype=float)
        word_df = Counter(w for t in corpus for w in set(toks(t)))
        word_idf = np.array([np.log((len(corpus) + 1) / (1 + word_df[w])) for w in corpus_words])
        log_freq = np.array([np.log(tc.get(t, 0) + 1) for t in corpus])
        zfreq = (log_freq - log_freq.mean()) / (log_freq.std() + 1e-8)
        if args.lm_weight > 0:
            uni_lm, bi_lm = Counter(), Counter()
            tok_corpus = [toks(t) for t in corpus]
            for ws in tok_corpus:
                uni_lm.update(ws)
                bi_lm.update(zip(ws, ws[1:]))
            vocab_lm = len(uni_lm) + 1
            alpha_lm = 0.1
            lm = np.zeros(len(corpus))
            for j, ws in enumerate(tok_corpus):
                if len(ws) < 2:
                    continue
                s = 0.0
                for a, b in zip(ws, ws[1:]):
                    s += math.log((bi_lm[(a, b)] + alpha_lm)
                                  / (uni_lm[a] + alpha_lm * vocab_lm))
                lm[j] = s / (len(ws) - 1)
            zlm = (lm - lm.mean()) / (lm.std() + 1e-8)
        else:
            zlm = np.zeros(len(corpus))

        split_pairs = fold.val if args.split == "val" else fold.test

        train_texts_set = set(train_texts)
        if args.split == "test":
            supp_len = {}
            for subject in subjects:
                if args.test_support == "all":
                    pairs = [
                        (subject, idx) for idx, sample in enumerate(dataset[subject])
                        if sample and str(sample.get("content")) in train_texts_set
                    ]
                else:
                    pairs = [p for p in fold.support.get(subject, [])
                             if dataset[p[0]][p[1]]]
                if args.support_text_k:
                    pairs = pairs[: args.support_text_k]
                if pairs:
                    supp_len[subject] = float(np.mean(
                        [len(text_of(p).split()) for p in pairs]))
        else:
            supp_len = {}
            for subject in subjects:
                lens = [
                    len(str(s.get("content")).split())
                    for s in dataset[subject]
                    if s and str(s.get("content")) in train_texts_set
                ]
                if args.support_text_k:
                    lens = lens[: args.support_text_k]
                if lens:
                    supp_len[subject] = float(np.mean(lens))

        dump_path = (Path(cfg["output_dir"]) / f"fold{fold_id}"
                     / f"calib_decode_{args.split}{args.dump_suffix}.json")
        cos_real = None
        if Path(dump_path).exists():
            d = json.load(open(dump_path))
            rk = next(k for k in d if k.endswith("_real") and "cos_rows" in d[k])
            cos_real = np.asarray(d[rk]["cos_rows"], dtype=np.float64)
        elif args.beta != 1 and not args.allow_missing_cosine:
            raise SystemExit(
                f"fold{fold_id}: missing {dump_path}; use --beta 1 to run "
                "without the sentence-cosine dump")

        def support_pairs_for(subject):
            if args.split == "test" and args.test_support == "list":
                return [p for p in fold.support.get(subject, [])
                        if word_vecs(p) is not None]
            return [
                (subject, idx)
                for idx, sample in enumerate(dataset[subject])
                if sample and str(sample.get("content")) in set(train_texts)
                and word_vecs((subject, idx)) is not None
            ]

        len_coef = {}
        for subject in subjects:
            sp_len = support_pairs_for(subject)
            if args.len_k:
                sp_len = sp_len[: args.len_k]
            xs, ys = [], []
            for pair in sp_len:
                _, tokn_l = word_vecs(pair)
                xs.append(len(tokn_l))
                ys.append(len(text_of(pair).split()))
            if len(xs) >= 5 and np.std(xs) > 1e-6:
                a, b = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)
                len_coef[subject] = (float(a), float(b))
            else:
                len_coef[subject] = (1.0, 0.0)

        supp_prior = {}
        supp_counts = {}
        if (args.word_prior_alpha > 0 or args.text_f1_prior > 0
                or args.f1_rerank_prior > 0 or reader_alpha or args.rerank_head
                or (args.f1_gate > 0 and args.gate_prior_alpha > 0)):
            for subject in subjects:
                counts = Counter()
                for pair in support_pairs_for(subject):
                    counts.update(toks(text_of(pair)))
                supp_counts[subject] = counts
                v = np.array([counts.get(w, 0.0) for w in corpus_words],
                             dtype=np.float64)
                v = (v + args.word_prior_smooth) / (
                    v.sum() + args.word_prior_smooth * len(v))
                supp_prior[subject] = v
        ngram_prior = {}
        if args.text_ngram_prior > 0:
            uni_s, bi_s = {}, {}
            for subject in subjects:
                uni = Counter()
                bi = Counter()
                for pair in support_pairs_for(subject):
                    ws = toks(text_of(pair))
                    uni.update(ws)
                    bi.update(zip(ws, ws[1:]))
                uni_s[subject] = uni
                bi_s[subject] = bi
            n_vocab = len(corpus_words) + 1
            for subject in subjects:
                uni, bi = uni_s[subject], bi_s[subject]
                scores = np.zeros(len(corpus), dtype=np.float64)
                for j, t in enumerate(corpus):
                    ws = toks(t)
                    if len(ws) < 2:
                        continue
                    val = 0.0
                    for a, b in zip(ws, ws[1:]):
                        val += math.log(
                            (bi[(a, b)] + 0.1) / (uni[a] + 0.1 * n_vocab))
                    scores[j] = val / (len(ws) - 1)
                ngram_prior[subject] = scores
        tf1_prior = {}
        if (args.text_f1_prior > 0 or args.f1_rerank_prior > 0
                or args.rerank_head):
            for subject in subjects:
                q = supp_prior[subject]
                cov = np.array([q[ids].sum() for ids in cand_unique_ids])
                denom = supp_len.get(subject, 20.0)
                tf1_prior[subject] = 2.0 * cov / (cand_len + denom)

        lex_maps = {}
        if args.lex_head == "ridge":
            d_pca = V.shape[1]
            v_size = len(corpus_words)

            def fit_lex(pairs):
                XtX = np.zeros((d_pca, d_pca))
                XtY = np.zeros((d_pca, v_size))
                n = 0
                for pair in pairs:
                    wv = word_vecs(pair)
                    if wv is None:
                        continue
                    vecs, tokn = wv
                    aligned, _ = align_word_pairs(tokn, text_of(pair))
                    if not aligned:
                        continue
                    Z = ((vecs - mu) / sd) @ V
                    for ei, w in aligned:
                        vid = word_index.get(w)
                        if vid is None or ei >= Z.shape[0]:
                            continue
                        z = Z[ei]
                        wgt = (float(word_idf[vid])
                               if args.lex_idf else 1.0)
                        XtX += wgt * np.outer(z, z)
                        XtY[:, vid] += wgt * z
                        n += 1
                if n == 0:
                    return None, 0
                W = np.linalg.solve(
                    XtX + args.lex_lam * np.eye(d_pca), XtY)
                return W, n

            if args.lex_scope == "shared":
                Wl, nl = fit_lex(train_pairs)
                if Wl is not None:
                    print(f"[fold{fold_id}] lex shared n={nl}", flush=True)
                    lex_maps["*"] = Wl
            else:
                for subject in subjects:
                    Wl, nl = fit_lex(support_pairs_for(subject))
                    if Wl is not None:
                        lex_maps[subject] = Wl
                print(f"[fold{fold_id}] lex support "
                      f"{len(lex_maps)} readers", flush=True)

        def fit_plain_ws(sp):
            """Plain support ridge, used for cross-fitted head features."""
            Xp, Yp, ts = [], [], []
            for pair in sp:
                vecs, tokn = word_vecs(pair)
                Xp.append(vecs)
                ts.extend(tokn)
                if args.contextual:
                    Yp.append(contextual_targets(text_of(pair), tokn))
            X = np.concatenate(Xp)
            Y = (np.concatenate(Yp) if args.contextual else
                 unit(embedder.encode(ts).astype(np.float64)))
            Z = ((X - mu) / sd) @ V
            return ridge_fit(Z, Y, args.lam)

        eb_tau2 = None
        if args.eb_prior > 0:
            if Wmap is None:
                raise SystemExit("--eb-prior needs the ridge head")
            train_subjects = sorted({p[0] for p in fold.train})
            devs = []
            for u in train_subjects:
                sp_u = support_pairs_for(u)
                Xp, tp = [], []
                for pair in sp_u:
                    vv = word_vecs(pair)
                    if vv is None:
                        continue
                    vecs_u, tokn_u = vv
                    Xp.append(vecs_u)
                    tp.extend(tokn_u)
                if not Xp:
                    continue
                Zu = ((np.concatenate(Xp) - mu) / sd) @ V
                Yu = unit(embedder.encode(tp).astype(np.float64))
                devs.append(ridge_fit(Zu, Yu, args.lam) - Wmap)
            if len(devs) >= 3:
                D = np.stack(devs)
                tau2 = (D ** 2).mean(axis=(0, 2))
                tau2 = ((1.0 - args.eb_shrink) * tau2
                        + args.eb_shrink * tau2.mean())
                tau2 = np.maximum(tau2, 1e-12)
                eb_tau2 = tau2
                print(f"[fold{fold_id}] eb readers={len(devs)} "
                      f"tau2 mean={tau2.mean():.3e} "
                      f"max/min={tau2.max() / tau2.min():.2f}", flush=True)
            else:
                print(f"[fold{fold_id}] eb prior needs >=3 readers, "
                      f"got {len(devs)}", flush=True)

        # optional per-subject word map fitted on support (train-owned) words
        subj_maps, subj_k, subj_nets = {}, {}, {}
        if args.word_map in ("support", "blend"):
            for si, subject in enumerate(subjects):
                src = (subject if args.support_source == "self"
                       else subjects[(si + 1) % len(subjects)])
                sp = support_pairs_for(src)
                if args.support_k >= 0 and len(sp) > args.support_k:
                    if args.support_sample == "rand":
                        rs_s = np.random.RandomState(
                            args.seed * 7919 + fold_id * 131 + si
                        )
                        sp = [sp[i] for i in
                              rs_s.choice(len(sp), args.support_k, replace=False)]
                    elif args.support_sample == "kcenter":
                        Fc = unit(np.stack([
                            (((word_vecs(p)[0] - mu) / sd) @ V).mean(0)
                            for p in sp
                        ]))
                        sel = [int(np.argmin(np.linalg.norm(
                            Fc - Fc.mean(0, keepdims=True), axis=1)))]
                        while len(sel) < args.support_k:
                            d = np.min(((Fc[:, None, :] - Fc[None, sel, :]) ** 2)
                                       .sum(-1), axis=1)
                            d[sel] = -1.0
                            sel.append(int(d.argmax()))
                        sp = [sp[i] for i in sel]
                    elif args.support_sample == "vocab":
                        freq = Counter(w for t in train_texts for w in toks(t))
                        wsets = [set(word_vecs(p)[1]) for p in sp]
                        covered, sel = set(), []
                        while len(sel) < args.support_k:
                            gains = [
                                sum(np.log1p(freq.get(w, 0)) for w in ws - covered)
                                for ws in wsets
                            ]
                            for i in sel:
                                gains[i] = -1.0
                            i = int(np.argmax(gains))
                            sel.append(i)
                            covered |= wsets[i]
                        sp = [sp[i] for i in sel]
                    elif args.support_sample == "dopt":
                        feats = [((word_vecs(p)[0] - mu) / sd) @ V for p in sp]
                        d_pca = V.shape[1]
                        A = np.eye(d_pca) * 1e-3
                        sel, remaining = [], set(range(len(sp)))
                        target = min(args.support_k, len(sp))
                        while len(sel) < target:
                            L = np.linalg.cholesky(A)
                            best_i, best_gain = -1, -np.inf
                            for i in remaining:
                                S = np.linalg.solve(L, feats[i].T)
                                gain = np.linalg.slogdet(
                                    np.eye(S.shape[1]) + S.T @ S)[1]
                                if gain > best_gain:
                                    best_i, best_gain = i, gain
                            A = A + feats[best_i].T @ feats[best_i]
                            sel.append(best_i)
                            remaining.discard(best_i)
                        sp = [sp[i] for i in sel]
                    else:
                        sp = sp[: args.support_k]
                if len(sp) < (1 if args.support_k >= 0 else 20):
                    continue
                Xs_parts, Ys_parts, ts_w = [], [], []
                for pair in sp:
                    vecs, tokn = word_vecs(pair)
                    Xs_parts.append(vecs)
                    ts_w.extend(tokn)
                    if args.contextual:
                        Ys_parts.append(contextual_targets(text_of(pair), tokn))
                Xs_w = np.concatenate(Xs_parts)
                Ys_w = (np.concatenate(Ys_parts) if args.contextual else
                        unit(embedder.encode(ts_w).astype(np.float64)))
                Zs = ((Xs_w - mu) / sd) @ V
                Zs_fit = Zs
                if args.support_features == "mlp":
                    if args.head != "mlp":
                        raise SystemExit("--support-features mlp needs --head mlp")
                    if args.map_prior or args.calib_prior or args.calib_rank:
                        raise SystemExit("MLP support features need a plain ridge")
                    with torch.no_grad():
                        Zs_fit = F.gelu(net[0](
                            torch.from_numpy(Zs.astype(np.float32)).to(dev)
                        )).cpu().numpy().astype(np.float64)
                if args.reader_head == "mlp":
                    if args.head != "mlp":
                        raise SystemExit("--reader-head mlp needs --head mlp")
                    torch.manual_seed(args.seed * 1009 + fold_id * 101 + si)
                    rnet = copy.deepcopy(net)
                    rnet.train()
                    Zs_t = torch.from_numpy(Zs.astype(np.float32)).to(dev)
                    Ys_t = torch.from_numpy(Ys_w.astype(np.float32)).to(dev)
                    opt_r = torch.optim.AdamW(
                        rnet.parameters(), lr=args.reader_lr, weight_decay=1e-4)
                    for _ in range(args.reader_epochs):
                        perm_s = torch.randperm(len(Zs_t), device=dev)
                        for i in range(0, len(Zs_t), args.batch):
                            idx_s = perm_s[i:i + args.batch]
                            pred_s = F.normalize(rnet(Zs_t[idx_s]), dim=-1)
                            loss_s = (1.0 - (pred_s * Ys_t[idx_s]).sum(-1)).mean()
                            opt_r.zero_grad()
                            loss_s.backward()
                            opt_r.step()
                    rnet.eval()
                    subj_nets[subject] = rnet
                    subj_k[subject] = len(sp)
                    continue
                lams = ([float(x) for x in args.reader_lams.split(",")]
                        if args.reader_lams else [args.lam])
                if len(lams) > 1 and (args.map_prior or args.calib_prior
                                      or args.calib_rank):
                    raise SystemExit("reader-lams cannot be combined with map priors")
                if args.eb_prior > 0 and (args.map_prior or args.calib_prior
                                          or args.calib_rank):
                    raise SystemExit("--eb-prior cannot be combined with "
                                     "map/calib priors")
                Ws_list = []
                for lam_r in lams:
                    if args.eb_prior > 0 and eb_tau2 is not None:
                        if args.head != "ridge" or args.support_features != "pca":
                            raise SystemExit("--eb-prior needs the ridge head "
                                             "and pca support features")
                        a = args.eb_prior * lam_r * (eb_tau2.mean() / eb_tau2)
                        Ws = np.linalg.solve(
                            Zs.T @ Zs + np.diag(a),
                            Zs.T @ Ys_w + a[:, None] * Wmap,
                        )
                    elif args.map_prior:
                        lam_s = lam_r
                        if args.prior_kref > 0:
                            lam_s = lam_r * (args.prior_kref / max(1, len(sp)))
                        Ws = np.linalg.solve(
                            Zs.T @ Zs + lam_s * np.eye(Zs.shape[1]),
                            Zs.T @ Ys_w + lam_s * Wmap,
                        )
                    else:
                        Ws = ridge_fit(Zs_fit, Ys_w, lam_r)
                    if args.calib_prior or args.calib_rank:
                        if Wmap is None:
                            raise SystemExit("low-rank calibration needs the ridge head")
                        Ws = fit_reader_map(
                            Zs, Ys_w, Wmap, lam_r,
                            prior=args.calib_prior, rank=args.calib_rank,
                        )
                    if args.map_rank:
                        Ws = low_rank(Ws, args.map_rank)
                    Ws_list.append(Ws)
                subj_maps[subject] = Ws_list if len(Ws_list) > 1 else Ws_list[0]
                subj_k[subject] = len(sp)

        if args.state_source == "rotate":
            for si, subject in enumerate(subjects):
                donor = subjects[(si + 1) % len(subjects)]
                if donor in subj_stats and subject in subj_stats:
                    state_norm[subject] = donor
                if donor in len_coef:
                    len_coef[subject] = len_coef[donor]
                if donor in supp_len:
                    supp_len[subject] = supp_len[donor]
            cache.clear()
            print(f"[fold{fold_id}] state rotate {state_norm}", flush=True)

        infonce = None
        if args.infonce_head == "linear" and args.decode == "f1":
            idev = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
            Xs_i, ys_i = [], []
            for pair in train_pairs:
                wv = word_vecs(pair)
                if wv is None:
                    continue
                vecs_i, tokn_i = wv
                aligned_i, _ = align_word_pairs(tokn_i, text_of(pair))
                if not aligned_i:
                    continue
                Zi = ((vecs_i - mu) / sd) @ V
                for ei, w in aligned_i:
                    vid = word_index.get(w)
                    if vid is not None and ei < Zi.shape[0]:
                        Xs_i.append(Zi[ei])
                        ys_i.append(vid)
            if len(Xs_i) >= 50:
                Xt = torch.tensor(
                    np.stack(Xs_i), dtype=torch.float32, device=idev)
                yt = torch.tensor(
                    np.asarray(ys_i), dtype=torch.long, device=idev)
                Et = torch.nn.functional.normalize(
                    torch.tensor(word_emb, dtype=torch.float32, device=idev),
                    dim=-1)
                torch.manual_seed(args.seed * 1009 + fold_id + 7)
                model_i = torch.nn.Linear(
                    Xt.shape[1], Et.shape[1], bias=False).to(idev)
                opt_i = torch.optim.AdamW(
                    model_i.parameters(), lr=args.infonce_lr,
                    weight_decay=args.infonce_l2)
                counts_i = np.bincount(
                    np.asarray(ys_i), minlength=len(corpus_words)
                ).astype(np.float64)
                if args.infonce_cw == "sqrt":
                    cw = (counts_i + 1e-3) ** -0.5
                elif args.infonce_cw == "inv":
                    cw = 1.0 / (counts_i + 1e-3)
                else:
                    cw = np.ones_like(counts_i)
                cw = cw / cw.mean()
                cwt = torch.tensor(cw, dtype=torch.float32, device=idev)
                n_i = Xt.shape[0]
                for _ep in range(args.infonce_epochs):
                    perm_i = torch.randperm(n_i, device=idev)
                    for st in range(0, n_i, args.infonce_batch):
                        idx_i = perm_i[st:st + args.infonce_batch]
                        z_i = torch.nn.functional.normalize(
                            model_i(Xt[idx_i]), dim=-1)
                        logits_i = z_i @ Et.T / args.infonce_tau
                        loss_i = torch.nn.functional.cross_entropy(
                            logits_i, yt[idx_i], weight=cwt)
                        opt_i.zero_grad()
                        loss_i.backward()
                        opt_i.step()
                model_i.eval()

                def infonce_post(Zq, _m=model_i, _E=Et,
                                 _t=args.infonce_tau):
                    with torch.no_grad():
                        zq = torch.tensor(
                            Zq, dtype=torch.float32, device=idev)
                        lg = (torch.nn.functional.normalize(_m(zq), dim=-1)
                              @ _E.T / _t)
                        return torch.softmax(lg, dim=-1).mean(0).cpu().numpy()

                infonce = infonce_post
                print(f"[fold{fold_id}] infonce n={n_i} "
                      f"classes={int((counts_i > 0).sum())}", flush=True)

        def subject_word_pred(pair, subject):
            emb_c = None
            if emb_cache is not None:
                got = emb_cache.get(f"{subject}|{int(pair[1])}")
                if got is not None:
                    words_c, cand = got
                    tokn_c = word_vecs(pair)[1]
                    toks_c = [toks(w)[0] if w and toks(w) else None
                              for w in words_c]
                    if len(cand) == len(tokn_c) and toks_c == tokn_c:
                        emb_stats["used"] += 1
                        if args.word_emb_mix >= 1.0:
                            return cand
                        emb_c = cand
                    else:
                        emb_stats["fallback"] += 1
            vecs, _ = word_vecs(pair)
            Xp = ((vecs - mu) / sd) @ V
            P_shared = shared_pred(Xp)
            Ws = subj_maps.get(subject)
            P_supp = None
            if args.reader_head == "mlp" and subject in subj_nets:
                with torch.no_grad():
                    P_supp = F.normalize(
                        subj_nets[subject](
                            torch.from_numpy(Xp.astype(np.float32)).to(dev)),
                        dim=-1,
                    ).cpu().numpy().astype(np.float64)
            elif Ws is not None:
                if args.support_features == "mlp":
                    with torch.no_grad():
                        Xp_map = F.gelu(net[0](
                            torch.from_numpy(Xp.astype(np.float32)).to(dev)
                        )).cpu().numpy().astype(np.float64)
                else:
                    Xp_map = Xp
                if isinstance(Ws, list):
                    P_supp = unit(np.mean(
                        [unit(Xp_map @ W_i) for W_i in Ws], axis=0))
                else:
                    P_supp = unit(Xp_map @ Ws)
            if args.word_map == "shared" or P_supp is None:
                P = P_shared
            elif args.blend_k > 0:
                a = args.blend_k / (args.blend_k + max(1, subj_k.get(subject, 0)))
                P = unit(a * P_shared + (1.0 - a) * P_supp)
            elif args.word_map == "support" or args.reader_head == "mlp":
                P = P_supp
            else:
                P = unit(P_shared + P_supp)
            if args.noise > 0:
                rs = np.random.RandomState(args.seed * 100003 + fold_id * 1009 + int(pair[1]))
                P = unit(P + args.noise * rs.randn(*P.shape) / np.sqrt(P.shape[1]))
            if emb_c is not None:
                P = unit((1.0 - args.word_emb_mix) * P
                         + args.word_emb_mix * emb_c)
            return P

        subj_heads = {}
        if args.rerank_exact:
            for subject in subjects:
                sp_ex = support_pairs_for(subject)
                if len(sp_ex) < 10:
                    continue
                Xs, ys = [], []
                for pair in sp_ex:
                    vecs_x, tokn_x = word_vecs(pair)
                    P_x = subject_word_pred(pair, subject)
                    bag_x = np.array([
                        np.max(P_x @ E.T, axis=1).mean() if E.shape[0] else -1.0
                        for E in cand_embs
                    ])
                    a_l, b_l = len_coef.get(subject, (1.0, 0.0))
                    if args.len_source == "eeg":
                        L_x = float(np.clip(
                            a_l * len(tokn_x) + b_l, 5.0, 60.0))
                    elif args.len_source == "blend":
                        L_x = 0.5 * (a_l * len(tokn_x) + b_l
                                     + supp_len[subject])
                    else:
                        L_x = supp_len[subject]
                    pen_x = -np.abs(cand_len - L_x) / max(1.0, L_x)
                    psem_x = corpus_emb @ unit(P_x.mean(0, keepdims=True)).ravel()
                    pool_x = np.union1d(
                        np.argsort(-zfreq)[: args.topm],
                        np.argsort(-pen_x)[: args.topm],
                    )
                    ridx = corpus_index.get(text_of(pair))
                    if ridx is None:
                        continue
                    if ridx not in pool_x:
                        pool_x = np.append(pool_x, ridx)
                    feats = np.stack([
                        zscore(bag_x[pool_x]), zscore(pen_x[pool_x]),
                        zscore(zfreq[pool_x]), zscore(psem_x[pool_x]),
                    ], axis=1)
                    y = np.full(len(pool_x), -1.0)
                    y[int(np.where(pool_x == ridx)[0][0])] = 1.0
                    Xs.append(feats)
                    ys.append(y)
                if not Xs:
                    continue
                A_h = np.vstack(Xs)
                y_h = np.concatenate(ys)
                w_h = np.linalg.solve(
                    A_h.T @ A_h + args.rerank_l2 * np.eye(A_h.shape[1]),
                    A_h.T @ y_h,
                )
                subj_heads[subject] = w_h
                print(f"[fold{fold_id}] exact head {subject} n={len(A_h)} "
                      f"w={np.round(w_h, 3).tolist()}", flush=True)
        if args.rerank_head:
            ref_index = {t: i for i, t in enumerate(corpus)}
            for subject in subjects:
                Xs, ys = [], []
                sp = support_pairs_for(subject)
                if len(sp) < 20:
                    continue
                cross = []
                for half in (0, 1):
                    fit_pairs = sp[1 - half::2]
                    query_pairs = sp[half::2]
                    if len(fit_pairs) < 10:
                        continue
                    Ws_half = fit_plain_ws(fit_pairs)
                    for pair in query_pairs:
                        vecs, _ = word_vecs(pair)
                        Xp = ((vecs - mu) / sd) @ V
                        cross.append((pair, unit(Xp @ Ws_half)))
                for pair, P in cross:
                    ref_text = text_of(pair)
                    ridx = ref_index.get(ref_text)
                    if ridx is None:
                        continue
                    psem = (corpus_emb @ unit(P.mean(0, keepdims=True)).ravel())
                    bag = np.array([
                        np.max(P @ E.T, axis=1).mean() if E.shape[0] else -1.0
                        for E in cand_embs
                    ])
                    L = supp_len[subject] * args.len_scale
                    pen = -np.abs(cand_len - L) / max(1.0, L)
                    pool = np.union1d(np.argsort(-zfreq)[:args.topm],
                                      np.argsort(-pen)[:args.topm])
                    pool = pool[pool != ridx]
                    if len(pool) == 0:
                        continue
                    n_w = P.shape[0]
                    logits = (P @ word_emb.T) / args.f1_tau
                    logits -= logits.max(axis=1, keepdims=True)
                    post = np.exp(logits)
                    post /= post.sum(axis=1, keepdims=True)
                    pbar = post.mean(0)
                    ids_l = cand_word_ids if args.f1_dup else cand_unique_ids
                    cov0 = np.array([pbar[ids].sum() for ids in ids_l])
                    a_l, b_l = len_coef.get(subject, (1.0, 0.0))
                    L_e = float(np.clip(a_l * n_w + b_l, 5.0, 60.0))
                    f1e = 2.0 * cov0 / (cand_len + L_e)
                    cnt = supp_counts.get(subject)
                    if cnt is not None:
                        cnt_loo = cnt - Counter(toks(ref_text))
                        vq = np.array(
                            [max(0.0, cnt_loo.get(w, 0.0))
                             for w in corpus_words], dtype=np.float64)
                        vq = (vq + args.word_prior_smooth) / (
                            vq.sum() + args.word_prior_smooth * len(vq))
                        covq = np.array([vq[ids].sum() for ids in ids_l])
                        f1q = 2.0 * covq / (cand_len + L_e)
                    else:
                        f1q = np.zeros(len(cand_len))
                    feats = np.stack([
                        zscore(bag[pool]), zscore(pen[pool]),
                        zscore(zfreq[pool]), zscore(psem[pool]),
                        zscore(f1e[pool]), zscore(f1q[pool]),
                    ], axis=1)
                    if args.rerank_target == "f1":
                        ref_counter = Counter(toks(ref_text))
                        target = np.array([
                            token_f1(toks(corpus[c]), ref_counter) for c in pool])
                    else:
                        ref_vec = unit(embedder.encode(
                            [ref_text]).astype(np.float64)).ravel()
                        sem = corpus_emb[pool] @ ref_vec
                        if args.rerank_target == "mix":
                            ref_counter = Counter(toks(ref_text))
                            f1 = np.array([
                                token_f1(toks(corpus[c]), ref_counter)
                                for c in pool])
                            rw = args.rerank_f1_weight
                            target = rw * zscore(f1) + (1.0 - rw) * zscore(sem)
                        else:
                            target = sem
                    Xs.append(feats)
                    ys.append(target)
                if not Xs:
                    continue
                X = np.vstack(Xs)
                y = np.concatenate(ys)
                A = np.hstack([X, np.ones((len(X), 1))])
                w = np.linalg.solve(
                    A.T @ A + args.rerank_l2 * np.eye(A.shape[1]), A.T @ y)
                subj_heads[subject] = w
                print(f"[fold{fold_id}] head {subject} n={len(X)} "
                      f"w={np.round(w, 3).tolist()}", flush=True)

        rows, refs = [], []
        for subject in subjects:
            for pair in split_pairs:
                if pair[0] != subject or word_vecs(pair) is None:
                    continue
                vecs_q, tokn = word_vecs(pair)
                P = subject_word_pred(pair, subject)
                P_ord = P
                if args.shuffle_order and len(P) > 1:
                    rs_o = np.random.RandomState(
                        args.seed * 99991 + fold_id * 1009 + int(pair[1])
                        + zlib.crc32(str(subject).encode()) % 9973
                    )
                    P_ord = P[rs_o.permutation(len(P))]
                if args.idf:
                    wts = np.array([
                        word_idf[word_index[w]] if w in word_index else 0.0 for w in tokn
                    ], dtype=np.float64)
                    wts = wts ** args.idf
                    if wts.sum() <= 1e-8:
                        wts = np.ones(len(tokn))
                else:
                    wts = np.ones(len(tokn))
                bag = np.array([
                    (wts @ np.max(P @ E.T, axis=1)) / wts.sum()
                    if E.shape[0] else -1.0 for E in cand_embs
                ])
                f1v = None
                f1g = None
                covv = None
                if args.decode == "f1" or args.rerank_head:
                    logits = (P @ word_emb.T) / args.f1_tau
                    logits -= logits.max(axis=1, keepdims=True)
                    post = np.exp(logits)
                    post /= post.sum(axis=1, keepdims=True)
                    pbar = post.mean(0)
                    if infonce is not None and args.infonce_mix > 0:
                        Zq_i = ((vecs_q - mu) / sd) @ V
                        pbar = ((1.0 - args.infonce_mix) * pbar
                                + args.infonce_mix * infonce(Zq_i))
                    if args.lex_head == "ridge" and lex_maps:
                        Wl = lex_maps.get(subject, lex_maps.get("*"))
                        if Wl is not None:
                            Zq = ((vecs_q - mu) / sd) @ V
                            S = Zq @ Wl
                            S -= S.max(axis=1, keepdims=True)
                            post_l = np.exp(S / args.lex_tau)
                            post_l /= post_l.sum(axis=1, keepdims=True)
                            pbar = ((1.0 - args.lex_mix) * pbar
                                    + args.lex_mix * post_l.mean(0))
                    alpha_s = reader_alpha.get(subject, args.word_prior_alpha)
                    if alpha_s > 0 and subject in supp_prior:
                        pbar = ((1.0 - alpha_s) * pbar
                                + alpha_s * supp_prior[subject])
                    ri = len(rows)
                    if (args.neighbor_prior_alpha > 0 and args.neighbor_prior_k > 0
                            and cos_real is not None and ri < len(cos_real)):
                        cvec = cos_real[ri]
                        kk = min(args.neighbor_prior_k, len(cvec))
                        topn = np.argsort(-cvec)[:kk]
                        logw = ((cvec[topn] - cvec[topn].max())
                                / max(args.neighbor_prior_tau, 1e-6))
                        wts = np.exp(logw)
                        wts /= wts.sum() + 1e-12
                        qn = np.zeros(len(corpus_words), dtype=np.float64)
                        for c, w in zip(topn, wts):
                            for wid in cand_word_ids[int(c)]:
                                qn[wid] += w
                        if qn.sum() > 1e-12:
                            qn /= qn.sum()
                            na = args.neighbor_prior_alpha
                            pbar = (1.0 - na) * pbar + na * qn
                    ids_list = cand_word_ids if args.f1_dup else cand_unique_ids
                    cov = np.array([pbar[ids].sum() for ids in ids_list])
                    covv = cov
                    # Sum_w pbar_w = 1, so the expected-F1 surrogate reduces
                    # to 2*coverage/(len + expected reference length).
                    if args.f1_lenref > 0:
                        denom = args.f1_lenref
                    else:
                        a_l, b_l = len_coef.get(subject, (1.0, 0.0))
                        denom = float(np.clip(
                            a_l * len(tokn) + b_l, 5.0, 60.0))
                    f1v = 2.0 * cov / (cand_len + denom)
                    f1g = f1v
                    if (args.f1_gate > 0 and args.gate_prior_alpha > 0
                            and subject in supp_prior):
                        pbarg = ((1.0 - args.gate_prior_alpha) * pbar
                                 + args.gate_prior_alpha * supp_prior[subject])
                        covg = np.array([pbarg[ids].sum() for ids in ids_list])
                        f1g = 2.0 * covg / (cand_len + denom)
                otv = (np.array([
                    -ot_cost(P, E, args.ot_eps, args.ot_iters)
                    if E.shape[0] else -2.0 for E in cand_embs
                ]) if args.ot_weight > 0 else None)
                ordv = (order_score(P_ord, cand_embs, args.order_window)
                        if (args.order_weight > 0 or args.order_rerank > 0)
                        else None)
                psem = (corpus_emb @ unit(
                    P.mean(0, keepdims=True)).ravel()
                    if (args.rerank_head or args.rerank_exact
                        or args.sem_weight > 0 or reader_sem) else None)
                cos_sent = None
                if Wsent is not None:
                    zq = (((vecs_q - mu) / sd) @ V).mean(0)
                    cos_sent = corpus_emb @ unit(zq @ Wsent)
                wpairs = []
                if args.word_metrics:
                    aligned, _ = align_word_pairs(tokn, text_of(pair))
                    wpairs = [(i, word_index[w]) for i, w in aligned
                              if w in word_index]
                smp = dataset[pair[0]][pair[1]]
                fx = (smp.get("word_tokens_has_fixation")
                      if isinstance(smp, dict) else None)
                if fx is None or isinstance(fx, float):
                    fixn = -1
                else:
                    fx = np.asarray(fx, dtype=bool)
                    fixn = int(fx.sum()) if fx.size else -1
                fixsum = -1
                word_objs = smp.get("word") if isinstance(smp, dict) else None
                if isinstance(word_objs, list) and word_objs:
                    try:
                        fixsum = int(sum(
                            int(w.get("nFixations", 0)) for w in word_objs
                            if isinstance(w, dict)))
                    except (TypeError, ValueError):
                        fixsum = -1
                dur = -1.0
                if args.reading_times is not None:
                    text = str(smp.get("content", "")).strip()
                    dur = float(args.reading_times.get(subject, {}).get(text, -1.0))
                    if not np.isfinite(dur):
                        dur = -1.0
                rows.append({"subject": subject, "bag": bag, "ord": ordv,
                             "ot": otv, "f1": f1v, "f1p": f1g, "psem": psem,
                             "cos_sent": cos_sent,
                             "P": P if args.word_metrics else None,
                             "wpairs": wpairs,
                             "ref": text_of(pair),
                             "ref_idx": corpus_index.get(text_of(pair)),
                             "cov": covv,
                             "len": len(tokn), "fixn": fixn,
                             "fixsum": fixsum, "dur": dur})
                refs.append(text_of(pair))
        if cos_real is not None and len(rows) != len(cos_real):
            if args.word_drop > 0:
                cos_real = np.zeros(len(rows))
            else:
                raise SystemExit(f"fold{fold_id}: row mismatch {len(rows)} vs {len(cos_real)}")

        by_subj = {}
        for i, row in enumerate(rows):
            by_subj.setdefault(row["subject"], []).append(i)
        perm_map = np.arange(len(rows))
        rs = np.random.RandomState(args.seed + fold_id)
        for idx in by_subj.values():
            if args.shuffle_mode == "length":
                strata = {}
                for i in idx:
                    width = max(1, args.shuffle_bin)
                    key = rows[i]["len"] if width == 1 else round(rows[i]["len"] / width)
                    strata.setdefault(key, []).append(i)
                for group in strata.values():
                    group = np.array(group)
                    perm_map[group] = group[rs.permutation(len(group))]
            elif args.shuffle_mode == "fix":
                strata = {}
                for i in idx:
                    key = (rows[i]["len"], rows[i]["fixn"])
                    strata.setdefault(key, []).append(i)
                singles = []
                for key, group in strata.items():
                    if len(group) < 2 or key[1] < 0:
                        singles.extend(group)
                    else:
                        group = np.array(group)
                        perm_map[group] = group[rs.permutation(len(group))]
                if singles:
                    # unmatched fixation counts fall back to word-count strata
                    sub = {}
                    for i in singles:
                        sub.setdefault(rows[i]["len"], []).append(i)
                    for group in sub.values():
                        group = np.array(group)
                        perm_map[group] = group[rs.permutation(len(group))]
            elif args.shuffle_mode == "fixsum":
                strata = {}
                for i in idx:
                    key = (rows[i]["len"], rows[i]["fixn"], rows[i]["fixsum"])
                    strata.setdefault(key, []).append(i)
                singles = []
                for key, group in strata.items():
                    if len(group) < 2 or key[1] < 0 or key[2] < 0:
                        singles.extend(group)
                    else:
                        group = np.array(group)
                        perm_map[group] = group[rs.permutation(len(group))]
                if singles:
                    # fall back to (length, fixated words), then length
                    sub = {}
                    for i in singles:
                        sub.setdefault((rows[i]["len"], rows[i]["fixn"]),
                                       []).append(i)
                    still = []
                    for group in sub.values():
                        if len(group) < 2:
                            still.extend(group)
                            continue
                        group = np.array(group)
                        perm_map[group] = group[rs.permutation(len(group))]
                    if still:
                        sub2 = {}
                        for i in still:
                            sub2.setdefault(rows[i]["len"], []).append(i)
                        for group in sub2.values():
                            group = np.array(group)
                            perm_map[group] = group[rs.permutation(len(group))]
            elif args.shuffle_mode == "duration":
                if args.reading_times is None:
                    raise SystemExit("--shuffle-mode duration needs "
                                     "--reading-time-file")
                strata = {}
                for i in idx:
                    dur = rows[i]["dur"]
                    b = (int(np.floor(dur / args.duration_bin))
                         if dur >= 0 else -1)
                    key = (rows[i]["len"], rows[i]["fixn"], b)
                    strata.setdefault(key, []).append(i)
                singles = []
                for key, group in strata.items():
                    if len(group) < 2 or key[2] < 0:
                        singles.extend(group)
                    else:
                        group = np.array(group)
                        perm_map[group] = group[rs.permutation(len(group))]
                if singles:
                    # fall back to (length, fixation count), then length
                    sub = {}
                    for i in singles:
                        sub.setdefault((rows[i]["len"], rows[i]["fixn"]),
                                       []).append(i)
                    still = []
                    for group in sub.values():
                        if len(group) < 2:
                            still.extend(group)
                            continue
                        group = np.array(group)
                        perm_map[group] = group[rs.permutation(len(group))]
                    if still:
                        sub2 = {}
                        for i in still:
                            sub2.setdefault(rows[i]["len"], []).append(i)
                        for group in sub2.values():
                            group = np.array(group)
                            perm_map[group] = group[rs.permutation(len(group))]
            else:
                perm_map[idx] = np.array(idx)[rs.permutation(len(idx))]

        count_map = np.arange(len(rows))
        if args.count_source == "random":
            rs_c = np.random.RandomState(args.seed + fold_id + 5000)
            for idx in by_subj.values():
                idx_arr = np.asarray(idx)
                count_map[idx_arr] = idx_arr[rs_c.permutation(len(idx_arr))]

        ref_emb = unit(embedder.encode(refs).astype(np.float64))
        results = {}
        for tag in ("real", "shuf"):
            preds, idx_all, sem, ranks, word_ranks = [], [], [], [], []
            for i, row in enumerate(rows):
                donor = perm_map[i] if tag == "shuf" else i
                if args.count_source == "donor":
                    count_len = float(rows[perm_map[i]]["len"])
                elif args.count_source == "cross":
                    count_idx = perm_map[i] if tag == "real" else i
                    count_len = float(rows[count_idx]["len"])
                elif args.count_source == "random":
                    count_len = float(rows[count_map[i]]["len"])
                elif args.count_source == "support":
                    count_len = float(supp_len[row["subject"]])
                else:
                    count_len = float(rows[donor]["len"])
                bag = rows[donor]["bag"]
                ordv = rows[donor]["ord"]
                otv = rows[donor]["ot"]
                psem = rows[donor]["psem"]
                # One permutation moves both evidence streams, so a shuffled
                # row is scored against a single donor trial. The dumped
                # sentence cosine only covers the training bank, so it is
                # unavailable for an all-sentence gallery.
                cos = (rows[donor]["cos_sent"] if args.sent_ridge else
                       (np.zeros(len(corpus))
                        if (cos_real is None or args.gallery != "train"
                            or args.extra_bank_file)
                        else cos_real[donor]))
                if args.len_source == "eeg":
                    a_l, b_l = len_coef.get(row["subject"], (1.0, 0.0))
                    L = a_l * count_len + b_l
                    L = float(np.clip(L, 5.0, 60.0)) * args.len_scale
                elif args.len_source == "blend":
                    a_l, b_l = len_coef.get(row["subject"], (1.0, 0.0))
                    L = 0.5 * (a_l * count_len + b_l
                               + supp_len[row["subject"]]) * args.len_scale
                else:
                    L = supp_len[row["subject"]] * args.len_scale
                pen = -np.abs(cand_len - L) / max(1.0, L)
                if args.pool == "all":
                    pool = np.arange(len(corpus))
                elif args.pool == "len":
                    pool = np.argsort(-pen)[: args.topm]
                elif args.pool == "union":
                    pool = np.union1d(
                        np.argsort(-zfreq)[: args.topm], np.argsort(-pen)[: args.topm]
                    )
                    if args.pool_sem > 0:
                        pool = np.union1d(
                            pool, np.argsort(-cos)[: args.pool_sem])
                    if (args.pool_f1 > 0
                            and rows[donor]["f1"] is not None):
                        pool = np.union1d(
                            pool, np.argsort(-rows[donor]["f1"])[: args.pool_f1])
                    if args.pool_order > 0 and ordv is not None:
                        pool = np.union1d(
                            pool, np.argsort(-ordv)[: args.pool_order])
                else:
                    pool = np.argsort(-zfreq)[: args.topm]
                if args.len_match_ref is not None:
                    ref_len = len(row["ref"].split())
                    keep = np.where(np.abs(cand_len - ref_len) <= args.len_match_ref)[0]
                    pool = keep if len(keep) else np.array(
                        [int(np.argmin(np.abs(cand_len - ref_len)))])
                zc = (cos[pool] - cos[pool].mean()) / (cos[pool].std() + 1e-8)
                zb = (bag[pool] - bag[pool].mean()) / (bag[pool].std() + 1e-8)
                if args.order_weight > 0:
                    zo = ((ordv[pool] - ordv[pool].mean())
                          / (ordv[pool].std() + 1e-8))
                    zb = (1.0 - args.order_weight) * zb + args.order_weight * zo
                if args.ot_weight > 0:
                    zot = zscore(otv[pool])
                    zb = (1.0 - args.ot_weight) * zb + args.ot_weight * zot
                zp = (pen[pool] - pen[pool].mean()) / (pen[pool].std() + 1e-8)
                zf = (zfreq[pool] - zfreq[pool].mean()) / (zfreq[pool].std() + 1e-8)
                if args.decode == "f1":
                    if args.count_source == "self" or args.f1_lenref > 0:
                        f1_arr = rows[donor]["f1"]
                    else:
                        a_l, b_l = len_coef.get(row["subject"], (1.0, 0.0))
                        denom = float(np.clip(
                            a_l * count_len + b_l, 5.0, 60.0))
                        cov_used = rows[i if tag == "real" else donor]["cov"]
                        f1_arr = 2.0 * cov_used / (cand_len + denom)
                    z1 = zscore(f1_arr[pool])
                    lam_r = reader_f1lam.get(row["subject"], args.f1_lambda)
                    zb = (1.0 - lam_r) * zb + lam_r * z1
                if args.prior_only:
                    base_score = (args.gamma * zp + args.prior_w * zf
                                  + args.lm_weight * zscore(zlm[pool]))
                else:
                    beta_r = reader_beta.get(row["subject"], args.beta)
                    base_score = ((1 - beta_r) * zc + beta_r * zb
                                  + args.gamma * zp + args.prior_w * zf
                                  + args.lm_weight * zscore(zlm[pool]))
                sw = reader_sem.get(row["subject"], args.sem_weight)
                if sw > 0 and psem is not None:
                    base_score = base_score + sw * zscore(psem[pool])
                if args.text_f1_prior > 0 and row["subject"] in tf1_prior:
                    base_score = base_score + args.text_f1_prior * zscore(
                        tf1_prior[row["subject"]][pool])
                if (args.text_ngram_prior > 0
                        and row["subject"] in ngram_prior):
                    base_score = base_score + args.text_ngram_prior * zscore(
                        ngram_prior[row["subject"]][pool])
                if args.f1_gate > 0 and rows[donor]["f1p"] is not None:
                    margin = float(np.sort(base_score)[-1]
                                   - np.sort(base_score)[-2])
                    if margin < args.f1_gate:
                        base_score = base_score + args.f1_gate_lambda * zscore(
                            rows[donor]["f1p"][pool])
                head_score = None
                if args.rerank_exact and row["subject"] in subj_heads:
                    zs = zscore(psem[pool])
                    feats = np.stack([zb, zp, zf, zs], axis=1)
                    head_score = feats @ subj_heads[row["subject"]]
                final_score = head_score if head_score is not None else base_score
                if row["ref_idx"] is not None:
                    loc = np.where(pool == row["ref_idx"])[0]
                    if loc.size:
                        ranks.append(
                            1 + int((final_score > final_score[loc[0]]).sum()))
                if args.word_metrics and rows[i]["wpairs"]:
                    Pd = rows[donor]["P"]
                    if word_vocab_ids is None:
                        S = Pd @ word_emb.T
                        for ei, tid in rows[i]["wpairs"]:
                            if ei < S.shape[0]:
                                word_ranks.append(
                                    1 + int((S[ei] > S[ei, tid]).sum()))
                    else:
                        S = Pd @ word_emb[word_vocab_ids].T
                        pos = {int(t): j for j, t in enumerate(word_vocab_ids)}
                        for ei, tid in rows[i]["wpairs"]:
                            j = pos.get(int(tid))
                            if j is not None and ei < S.shape[0]:
                                word_ranks.append(
                                    1 + int((S[ei] > S[ei, j]).sum()))
                if head_score is not None:
                    pick = pool[int(head_score.argmax())]
                elif args.rerank_head and row["subject"] in subj_heads:
                    zs = zscore(psem[pool])
                    zf1 = zscore(rows[donor]["f1"][pool])
                    zpr = (zscore(tf1_prior[row["subject"]][pool])
                           if row["subject"] in tf1_prior
                           else np.zeros(len(pool)))
                    feats = np.stack([zb, zp, zf, zs, zf1, zpr], axis=1)
                    w = subj_heads[row["subject"]]
                    head_score = feats @ w[:-1] + w[-1]
                    pick = pool[int(head_score.argmax())]
                elif args.sem_shortlist > 0:
                    k = min(args.sem_shortlist, len(pool))
                    top = np.argsort(-zc)[:k]
                    pick = pool[top[int(base_score[top].argmax())]]
                elif args.sem_rerank > 0:
                    k = min(args.sem_rerank, len(pool))
                    top = np.argsort(-base_score)[:k]
                    rer = (args.sem_rerank_lambda * zc[top]
                           + (1.0 - args.sem_rerank_lambda)
                           * zscore(base_score[top]))
                    pick = pool[top[int(rer.argmax())]]
                elif args.order_rerank > 0:
                    k = min(args.order_rerank, len(pool))
                    top = np.argsort(-base_score)[:k]
                    zot = ordv[pool][top]
                    zot = (zot - zot.mean()) / (zot.std() + 1e-8)
                    pick = pool[top[int((zot + args.gamma * zp[top]).argmax())]]
                elif args.f1_rerank > 0 and args.decode == "f1":
                    k = min(args.f1_rerank, len(pool))
                    top = np.argsort(-base_score)[:k]
                    rer = z1[top].copy()
                    if (args.f1_rerank_prior > 0
                            and row["subject"] in tf1_prior):
                        zt = zscore(tf1_prior[row["subject"]][pool])
                        rer = rer + args.f1_rerank_prior * zt[top]
                    pick = pool[top[int(rer.argmax())]]
                else:
                    pick = pool[int(base_score.argmax())]
                preds.append(corpus[pick])
                idx_all.append(int(pick))
                sem.append(float(corpus_emb[pick] @ ref_emb[i]))
            m = compute_metrics(preds, refs)
            m["unique_ratio"] = round(len(set(preds)) / len(preds), 4)
            m["pred_len"] = round(sum(len(p.split()) for p in preds) / len(preds), 2)
            m["sem_cos"] = round(float(np.mean(sem)), 6)
            if ranks:
                r = np.asarray(ranks, dtype=np.float64)
                m["recall@1"] = float((r <= 1).mean())
                m["recall@5"] = float((r <= 5).mean())
                m["recall@10"] = float((r <= 10).mean())
                m["mrr"] = float((1.0 / r).mean())
                m["median_rank"] = float(np.median(r))
                m["gallery"] = float(len(corpus))
            if word_ranks:
                rw = np.asarray(word_ranks, dtype=np.float64)
                m["word_recall@1"] = float((rw <= 1).mean())
                m["word_recall@5"] = float((rw <= 5).mean())
                m["word_recall@10"] = float((rw <= 10).mean())
                m["word_mrr"] = float((1.0 / rw).mean())
                m["word_median_rank"] = float(np.median(rw))
                m["word_n"] = float(rw.size)
                m["word_vocab"] = float(
                    len(word_vocab_ids) if word_vocab_ids is not None
                    else len(corpus_words))
            results[f"a0.5_b0.5_g0.0_{tag}"] = {
                **{k: round(float(v), 6) for k, v in m.items()},
                "preds": preds,
                "refs": refs,
                "pred_idx": idx_all,
                "sem_cos_rows": [round(v, 6) for v in sem],
                "row_subjects": [r["subject"] for r in rows],
            }
            rr = (f" R@1={100*m['recall@1']:5.2f} R@5={100*m['recall@5']:5.2f}"
                  f" R@10={100*m['recall@10']:5.2f} MRR={m['mrr']:.3f}"
                  if "recall@1" in m else "")
            if "word_recall@1" in m:
                rr += (f" | W@1={100*m['word_recall@1']:5.2f}"
                       f" W@5={100*m['word_recall@5']:5.2f}"
                       f" W@10={100*m['word_recall@10']:5.2f}"
                       f" WMRR={m['word_mrr']:.3f}")
            print(f"[fold{fold_id}] {tag:4s} B1={100*m['bleu_1']:5.2f} B2={100*m['bleu_2']:5.2f} "
                  f"RF={100*m['rouge1_f']:5.2f} RFns={100*m['rouge1_f_nostem']:5.2f} "
                  f"len={m['pred_len']:5.1f} uniq={m['unique_ratio']:.2f}{rr}", flush=True)

        out = Path(cfg["output_dir"]) / f"fold{fold_id}" / f"calib_decode_{args.split}{suffix}.json"
        out.write_text(json.dumps(results, indent=2))
        print(f"[dump] {out}", flush=True)
        if emb_cache is not None:
            print(f"[emb-cache] fold{fold_id} used={emb_stats['used']} "
                  f"fallback={emb_stats['fallback']}", flush=True)
            emb_stats = {"used": 0, "fallback": 0}


if __name__ == "__main__":
    main()
