"""Word-level band-power features for one subject of ChineseEEG.

Each word's EEG window is [ROWS(line_first) + 0.35*step_first,
ROWS(line_last) + 0.35*(step_last+1)] from the stimulus timing, using the
0.35 s character highlighting and the subject's per-run ROWS markers. Features
are log band power on all 128 channels in six bands (0.5-30 Hz derivative).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_chineseeeg_text import (SHIFT, align_rows, build_words,  # noqa: E402
                                     np_chars, read_lines)

BANDS = [(1, 4), (4, 8), (8, 10), (10, 13), (13, 18), (18, 30)]


def band_features(seg: np.ndarray, sfreq: float) -> np.ndarray:
    seg = seg - seg.mean(axis=1, keepdims=True)
    n = seg.shape[1]
    win = np.hanning(n)[None, :]
    spec = np.abs(np.fft.rfft(seg * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / sfreq)
    out = []
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        out.append(spec[:, m].mean(axis=1) if m.any()
                   else np.zeros(seg.shape[0]))
    return np.log10(np.stack(out, axis=1) + 1e-12).reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/chineseeeg")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--runs", default="1,2,3")
    ap.add_argument("--eeg-root", default="",
                    help="root of the filtered derivative tree; default "
                         "<dir>/ds004952/ds004952/derivatives/filtered_0.5_30")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.dir)
    sub = args.subject
    eeg_root = (Path(args.eeg_root) if args.eeg_root else
                root / "ds004952" / "ds004952" / "derivatives" /
                "filtered_0.5_30")

    import mne
    mne.set_log_level("ERROR")

    X, XB, meta = [], [], []
    for run in [int(v) for v in args.runs.split(",")]:
        vhdr = (eeg_root / sub / "ses-LittlePrince" / "eeg" /
                f"{sub}_ses-LittlePrince_task-reading_run-{run:02d}_eeg.vhdr")
        vmrk = Path(str(vhdr)[:-5] + ".vmrk")
        seg_xlsx = (root / "stimuli" /
                    f"segmented_Chinense_novel_run_{run}.xlsx")
        if not (vhdr.exists() and vmrk.exists()):
            print(f"skip run {run}: missing {vhdr.name} or vmrk", flush=True)
            continue
        raw_ev = (root / "events" /
                  f"{sub}_ses-LittlePrince_task-reading_run-{run:02d}_events.tsv")
        lines = read_lines(seg_xlsx)
        onsets, resid = align_rows(vmrk, lines, raw_events=raw_ev)
        if onsets is None or any(o is None for o in onsets):
            print(f"run {run}: ROWS alignment incomplete", flush=True)
            continue
        words, nsent = build_words(lines)
        raw = mne.io.read_raw_brainvision(str(vhdr), preload=True, verbose=False)
        sf = float(raw.info["sfreq"])
        data = raw.get_data().astype(np.float32)
        kept = oor = short = 0
        for w in words:
            t0 = onsets[w["line0"]] + SHIFT * w["step0"]
            t1 = onsets[w["line1"]] + SHIFT * (w["step1"] + 1)
            a, b = int(round(t0 * sf)), int(round(t1 * sf))
            if b > data.shape[1]:
                oor += 1
                continue
            if b - a < 0.28 * sf:
                short += 1
                continue
            ab, bb = int(round((t0 - 0.7) * sf)), a
            if ab < 0:
                ab = 0
            if bb - ab >= 0.28 * sf:
                base = band_features(data[:, ab:bb], sf)
            else:
                base = np.zeros(data.shape[0] * len(BANDS))
            X.append(band_features(data[:, a:b], sf))
            XB.append(base)
            kept += 1
            meta.append((sub, run, w["word"], run * 100000 + w["sentence"],
                         w["line0"], round(t0, 4), round(t1, 4)))
        print(f"{sub} run {run}: lines={len(lines)} words={len(words)} "
              f"kept={kept} oor={oor} short={short} data={data.shape[1]/sf:.0f}s "
              f"resid={resid:.2f}s sfreq={sf:g}", flush=True)

    X = np.stack(X)
    XB = np.stack(XB)
    keys = ["subject", "run", "word", "sentence", "line0", "t0", "t1"]
    arrays = {k: np.array([m[i] for m in meta]) for i, k in enumerate(keys)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, XB=XB, **arrays)
    print(f"wrote {args.out} X={X.shape}", flush=True)


if __name__ == "__main__":
    main()
