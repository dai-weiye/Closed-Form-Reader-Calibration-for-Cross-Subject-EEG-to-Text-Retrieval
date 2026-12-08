"""Frozen CBraMod word features for ChineseEEG.

Word windows come from the same ROWS-based timing as build_chineseeeg.py, are
resampled to 200 Hz keeping their duration, z-scored per channel, zero-padded
or cropped to 200 samples (one CBraMod patch), and mean-pooled over channels
and patches to a 200-d vector.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_chineseeeg_text import (SHIFT, align_rows, build_words,  # noqa: E402
                                     read_lines)

WIN = 200
OUT_SF = 200.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/chineseeeg")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--runs", default="1,2,3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    root = Path(args.dir)
    sub = args.subject
    eeg_root = (root / "ds004952" / "ds004952" / "derivatives" /
                "filtered_0.5_30")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    from braindecode.models import CBraMod
    model = CBraMod.from_pretrained(
        "braindecode/cbramod-pretrained", n_chans=128, n_times=WIN,
        sfreq=OUT_SF, n_outputs=200).to(dev).eval()

    import mne
    mne.set_log_level("ERROR")

    X, meta = [], []
    for run in [int(v) for v in args.runs.split(",")]:
        vhdr = (eeg_root / sub / "ses-LittlePrince" / "eeg" /
                f"{sub}_ses-LittlePrince_task-reading_run-{run:02d}_eeg.vhdr")
        vmrk = Path(str(vhdr)[:-5] + ".vmrk")
        seg_xlsx = (root / "stimuli" /
                    f"segmented_Chinense_novel_run_{run}.xlsx")
        if not (vhdr.exists() and vmrk.exists()):
            print(f"skip run {run}: missing files", flush=True)
            continue
        lines = read_lines(seg_xlsx)
        onsets, resid = align_rows(vmrk, lines)
        if onsets is None or any(o is None for o in onsets):
            print(f"run {run}: alignment incomplete", flush=True)
            continue
        words, _ = build_words(lines)
        raw = mne.io.read_raw_brainvision(str(vhdr), preload=True,
                                          verbose=False)
        sf = float(raw.info["sfreq"])
        data = raw.get_data().astype(np.float32)

        keys, wins, metas = [], [], []
        kept = 0
        for w in words:
            t0 = onsets[w["line0"]] + SHIFT * w["step0"]
            t1 = onsets[w["line1"]] + SHIFT * (w["step1"] + 1)
            a, b = int(round(t0 * sf)), int(round(t1 * sf))
            if b > data.shape[1] or b - a < 8:
                continue
            seg = data[:, a:b]
            n_out = max(8, int(round((b - a) / sf * OUT_SF)))
            seg = resample(seg, n_out, axis=1)
            mu = seg.mean(axis=1, keepdims=True)
            sd = seg.std(axis=1, keepdims=True) + 1e-6
            seg = (seg - mu) / sd
            if n_out >= WIN:
                seg = seg[:, :WIN]
            else:
                seg = np.pad(seg, ((0, 0), (0, WIN - n_out)))
            keys.append(seg)
            metas.append((sub, run, w["word"], run * 100000 + w["sentence"],
                          w["line0"], round(t0, 4), round(t1, 4)))
            kept += 1
        feats = []
        with torch.no_grad():
            for i in range(0, len(keys), args.batch):
                xb = torch.from_numpy(
                    np.stack(keys[i:i + args.batch])).to(dev)
                out = model(xb, return_features=True)["features"]
                feats.append(out.float().mean(dim=(1, 2)).cpu().numpy())
        if feats:
            X.append(np.concatenate(feats))
            meta.extend(metas)
        print(f"{sub} run {run}: kept={kept} resid={resid:.2f}s", flush=True)

    X = np.concatenate(X)
    keys = ["subject", "run", "word", "sentence", "line0", "t0", "t1"]
    arrays = {k: np.array([m[i] for m in meta]) for i, k in enumerate(keys)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, **arrays)
    print(f"wrote {args.out} X={X.shape}", flush=True)


if __name__ == "__main__":
    main()
