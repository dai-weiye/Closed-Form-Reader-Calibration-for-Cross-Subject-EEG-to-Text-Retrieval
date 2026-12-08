"""Text side of the ChineseEEG word-level pipeline.

Lines come from the authors' segmented table (one highlighted line per row);
the display table is only used for a cross-check. Characters are highlighted
at 0.35 s, punctuation is skipped (play_novel.py), and each highlighted line is
bracketed by ROWS/ROWE markers in every subject's events.tsv. Words come from
jieba over the concatenated run text so that line wraps do not split words.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jieba
import numpy as np
import pandas as pd

PUNCT = set("，。！？；：、“”‘’《》（）…—·,.!?;:\"'()<>- \n")
END = set("。！？…")
SHIFT = 0.35
LINE_OVERHEAD = 0.6


def read_lines(seg_path: Path):
    d = pd.read_excel(seg_path)
    return [str(x) for x in d.iloc[:, 0]]


def np_chars(line: str):
    """Non-punctuation characters with their column positions."""
    return [(c, i) for i, c in enumerate(line) if c not in PUNCT]


def read_vmrk_markers(path: Path, sfreq: float = 256.0):
    """(time, code) pairs from the BrainVision marker file."""
    marks = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("Mk"):
            continue
        parts = line.split("=", 1)[1].split(",")
        m = __import__("re").search(r"\d+", parts[1])
        if not m:
            continue
        marks.append((int(parts[2]) / sfreq, int(m.group(0))))
    return marks


def _infer_row_codes(marks):
    """The two dominant codes are ROWS/ROWE; the one followed by the other
    after ~0.02-0.1 s is ROWE (line end), the other is ROWS (line start)."""
    from collections import Counter
    c = Counter(v for _, v in marks)
    top = [v for v, _ in c.most_common(6) if v not in (1, 2)]
    if len(top) < 2:
        return None, None
    A, B = top[0], top[1]
    seq = [(t, v) for t, v in marks if v in (A, B)]
    gaps = {A: [], B: []}
    for (t0, v0), (t1, v1) in zip(seq, seq[1:]):
        if v0 != v1:
            gaps[v0].append(t1 - t0)
    medA = np.median(gaps[A]) if gaps[A] else 9.9
    medB = np.median(gaps[B]) if gaps[B] else 9.9
    # the code whose next other-code gap is short is ROWE
    rowe = A if medA < medB else B
    rows = B if rowe == A else A
    return rows, rowe


def align_rows(events: Path, lines, sfreq: float = 256.0, raw_events=None):
    """Line onsets from the derivative .vmrk with per-run code inference.

    Trigger bytes differ per run (e.g. run1 6/5, run2 8/7, run3 7/6), so the
    ROWS/ROWE codes are inferred from inter-marker gaps. Lines are then
    aligned to ROWS/ROWE pairs by dynamic programming on the expected
    duration 0.35*(n_nonpunct+1); ends are anchored so runs with a few lost
    triggers still align. Unpaired lines are interpolated between neighbours.
    """
    n = np.array([len(np_chars(x)) for x in lines], dtype=float)
    marks = read_vmrk_markers(events, sfreq)
    rows_code, rowe_code = _infer_row_codes(marks)
    if rows_code is None:
        return None, 0.0
    pairs = []  # (onset, duration) per ROWS->next ROWE
    j = 0
    for t, v in marks:
        if v == rows_code:
            k = j
            while k < len(marks) and not (marks[k][1] == rowe_code and marks[k][0] >= t):
                k += 1
            if k < len(marks):
                pairs.append((t, marks[k][0] - t))
                j = k + 1
    if not pairs:
        return None, 0.0
    N, M = len(n), len(pairs)
    exp = SHIFT * (n + 1.0)
    inf = 1e18
    D = [[inf] * (M + 1) for _ in range(N + 1)]
    P = [[None] * (M + 1) for _ in range(N + 1)]
    D[0][0] = 0.0
    skip_mark, skip_line = 1.0, 3.0
    for i in range(N + 1):
        for jj in range(M + 1):
            if D[i][jj] >= inf:
                continue
            if i < N and jj < M:
                c = D[i][jj] + abs(pairs[jj][1] - exp[i])
                if c < D[i + 1][jj + 1]:
                    D[i + 1][jj + 1] = c
                    P[i + 1][jj + 1] = (i, jj, 1)
            if jj < M and D[i][jj] + skip_mark < D[i][jj + 1]:
                D[i][jj + 1] = D[i][jj] + skip_mark
                P[i][jj + 1] = (i, jj, 2)
            if i < N and D[i][jj] + skip_line < D[i + 1][jj]:
                D[i + 1][jj] = D[i][jj] + skip_line
                P[i + 1][jj] = (i, jj, 3)
    i, jj = N, M
    onsets = [None] * N
    res = []
    while i > 0 or jj > 0:
        pi, pj, act = P[i][jj]
        if act == 1:
            onsets[pi] = float(pairs[pj][0])
            res.append(abs(pairs[pj][1] - exp[pi]))
        i, jj = pi, pj
    # interpolate unpaired lines between matched neighbours
    matched = [k for k in range(N) if onsets[k] is not None]
    if not matched:
        return None, 0.0
    for k in range(N):
        if onsets[k] is not None:
            continue
        prev = max((m for m in matched if m < k), default=None)
        nxt = min((m for m in matched if m > k), default=None)
        if prev is not None and nxt is not None:
            frac = (k - prev) / (nxt - prev)
            onsets[k] = onsets[prev] + frac * (onsets[nxt] - onsets[prev])
        elif prev is not None:
            onsets[k] = onsets[prev] + SHIFT * float(np.sum(n[prev:k] + 1.0))
        elif nxt is not None:
            onsets[k] = onsets[nxt] - SHIFT * float(np.sum(n[k:nxt] + 1.0))
    good = [r for r in res if np.isfinite(r)]
    return onsets, float(np.median(good)) if good else 0.0


def build_words(lines):
    # line 0 is the page number and only exists for marker alignment
    text = ""
    coords = []
    for li, line in enumerate(lines[1:], start=1):
        k = 0
        for c in line:
            if c in PUNCT:
                coords.append((li, None))
            else:
                coords.append((li, k))
                k += 1
        text += line
    spans = []
    pos = 0
    for tok in jieba.cut(text):
        if not tok or all(c in PUNCT for c in tok):
            continue
        idx = text.find(tok, pos)
        if idx < 0:
            raise SystemExit(f"token {tok!r} not found after {pos}")
        spans.append((tok, idx, idx + len(tok)))
        pos = idx + len(tok)
    sid = 0
    prev_end = 0
    words = []
    for tok, a, b in spans:
        if any(c in END for c in text[prev_end:a]):
            sid += 1
        li0, k0 = coords[a]
        li1, k1 = coords[b - 1]
        words.append(dict(word=tok, sentence=sid, line0=li0, step0=k0,
                          line1=li1, step1=k1, a=a, b=b))
        prev_end = b
    return words, sid + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--stim", default="data/chineseeeg/stimuli")
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seg = Path(args.stim) / f"segmented_Chinense_novel_run_{args.run}.xlsx"
    lines = read_lines(seg)
    onsets, resid = align_rows(Path(args.events), lines)
    if onsets is None or any(o is None for o in onsets):
        raise SystemExit("ROWS alignment incomplete")
    words, nsent = build_words(lines)
    for w in words:
        w["t0"] = round(onsets[w["line0"]] + SHIFT * w["step0"], 4)
        w["t1"] = round(onsets[w["line1"]] + SHIFT * (w["step1"] + 1), 4)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        dict(run=args.run, shift=SHIFT, lines=lines,
             rows_onsets=[round(o, 4) for o in onsets], words=words),
        ensure_ascii=False))
    import numpy as np
    print(f"run {args.run}: lines={len(lines)} words={len(words)} "
          f"sentences={nsent} ROWS resid median={resid:.2f}s "
          f"span={onsets[-1]+SHIFT*len(np_chars(lines[-1]))-onsets[0]:.0f}s")


if __name__ == "__main__":
    main()
