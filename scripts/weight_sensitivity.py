"""One-at-a-time stream-weight sensitivity for the fusion (six test folds)."""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = Path(__file__).resolve().parent

for path in (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
):
    font_manager.fontManager.addfont(path)
mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 8.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.55,
    "axes.edgecolor": "#A4AAAA",
    "pdf.fonttype": 42,
})

BLUE = "#436EAB"
ORANGE = "#CD752F"


def metrics(paths):
    rr, ss = [], []
    for p in paths:
        d = json.load(open(p))
        key = [x for x in d if x.endswith("_real")][0][:-5]
        rr.append(100.0 * d[key + "_real"]["rouge1_f"])
        ss.append(100.0 * d[key + "_shuf"]["rouge1_f"])
    return float(np.mean(rr)), float(np.mean(rr) - np.mean(ss))


def sweep(tag, value):
    base = ROOT / "results" / "weight_sweep" / tag
    paths = sorted(glob.glob(str(base / "fold*.json")))
    return value, metrics(paths)


def baseline():
    paths = sorted(glob.glob(str(
        ROOT / "results" / "final_fullbank" / "zuco1" / "fold*" / "PALL.json")))
    return metrics(paths)


def main():
    op_r1, op_gap = baseline()
    specs = [
        (r"$\beta$", "word-bag weight", 0.85,
         [("WSBETA05", 0.50), ("WSBETA07", 0.70), ("WSBETA095", 0.95)]),
        (r"$\omega$", "order weight", 0.30,
         [("WSORDER00", 0.00), ("WSORDER045", 0.45), ("WSORDER06", 0.60)]),
        (r"$\lambda$", "soft-F1 weight", 0.60,
         [("WSLAM03", 0.30), ("WSLAM045", 0.45), ("WSLAM09", 0.90)]),
        (r"$\gamma$", "length weight", 0.20,
         [("WSGAMMA00", 0.00), ("WSGAMMA01", 0.10), ("WSGAMMA04", 0.40)]),
        (r"$\alpha$", "support-prior weight", 0.50,
         [("WSALPHA025", 0.25), ("WSALPHA075", 0.75),
          ("WSALPHA00", 0.00)]),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(7.1, 2.55), sharey="row")
    for col, (sym, name, op, variants) in enumerate(specs):
        pts = [(op, (op_r1, op_gap))] + [
            (v, sweep(tag, v)[1]) for tag, v in variants]
        pts.sort(key=lambda x: x[0])
        xs = [p[0] for p in pts]
        r1 = [p[1][0] for p in pts]
        gap = [p[1][1] for p in pts]
        print(f"{sym}: R-1F " + " ".join(f"{v:.2f}" for v in r1)
              + " | gap " + " ".join(f"{v:+.2f}" for v in gap))
        for row, ys in ((0, r1), (1, gap)):
            ax = axes[row, col]
            ax.plot(xs, ys, "-", color=BLUE if row == 0 else ORANGE, lw=1.1)
            ax.scatter(xs, ys, s=12, color=BLUE if row == 0 else ORANGE,
                       zorder=3, edgecolors="none")
            oi = xs.index(op)
            ax.scatter([op], [ys[oi]], s=26, facecolors="none",
                       edgecolors="black", linewidths=0.6, zorder=4)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{x:g}" for x in xs])
        axes[0, col].set_title(f"{sym}: {name}", fontsize=7.5)
        axes[1, col].set_xlabel(sym)
    axes[0, 0].set_ylabel("Stemmed R-1F")
    axes[1, 0].set_ylabel("Shuffle gap")
    axes[1, 0].set_ylim(0, 3.4)
    fig.tight_layout(pad=0.25, w_pad=0.7, h_pad=0.6)
    fig.savefig(OUT / "weight_sensitivity.pdf")
    plt.close(fig)
    print("wrote weight_sensitivity.pdf")


if __name__ == "__main__":
    main()
