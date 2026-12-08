"""Cache frozen CBraMod word features for the ZuCo raw word windows.

CBraMod is an externally pretrained EEG foundation model (TUEG, 19-channel
clinical montage; ICLR 2025). We only read its encoder: word windows are
per-window z-scored (the official preprocessing), passed through the frozen
network, and mean-pooled over channels and patches to a 200-d vector per word.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def load_npz(paths, offsets):
    data = {}
    for i, path in enumerate(paths):
        z = np.load(path)
        offset = offsets[i] if i < len(offsets) else 0
        subjects = sorted({k.rsplit("_", 2)[0] for k in z.files
                           if k.endswith("_words")})
        for subj in subjects:
            item = {f: z[f"{subj}_{f}"] for f in ("x", "words", "sent_idx")}
            item["sent_idx"] = item["sent_idx"] + offset
            data.setdefault(subj, []).append(item)
    for subj, items in data.items():
        data[subj] = {
            f: np.concatenate([it[f] for it in items])
            for f in ("x", "words", "sent_idx")
        }
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--npz-offsets", default="0,300")
    ap.add_argument("--out", default="data/cache_local/cbramod_words.npz")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                    else "cpu")
    args = ap.parse_args()

    from braindecode.models import CBraMod

    offsets = [int(v) for v in args.npz_offsets.split(",") if v]
    data = load_npz(args.npz, offsets)
    model = CBraMod.from_pretrained(
        "braindecode/cbramod-pretrained", n_chans=105, n_times=128,
        sfreq=200, n_outputs=200).to(args.device).eval()

    arrays = {}
    for subj in sorted(data):
        x = data[subj]["x"].astype(np.float32)
        words = data[subj]["words"]
        sent = data[subj]["sent_idx"]
        # CBraMod's released preprocessing: per-window, per-channel z-score.
        mu = x.mean(axis=2, keepdims=True)
        sd = x.std(axis=2, keepdims=True) + 1e-6
        feats = np.zeros((len(x), 200), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(x), args.batch):
                xb = (x[i:i + args.batch] - mu[i:i + args.batch]) / sd[i:i + args.batch]
                t = torch.from_numpy(xb).to(args.device)
                out = model(t, return_features=True)["features"]
                # (B, n_chans, n_patch, d_model) -> mean over space and patches
                feats[i:i + len(xb)] = out.float().mean(dim=(1, 2)).cpu().numpy()
        arrays[f"{subj}_x"] = feats
        arrays[f"{subj}_words"] = words
        arrays[f"{subj}_sent_idx"] = sent
        print(f"{subj}: {len(x)} words", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
