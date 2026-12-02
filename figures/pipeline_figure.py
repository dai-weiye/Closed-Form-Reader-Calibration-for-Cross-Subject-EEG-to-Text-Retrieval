"""Draw the WLE-CRD pipeline as a modular, layered figure.

Comic Sans MS throughout, 16/12/10/8 pt hierarchy, soft bubble regions,
glowing connectors, translucent feature blocks. Renders pipeline.pdf and a
300 dpi pipeline.png for the paper's Figure 1.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

HERE = Path(__file__).resolve().parent
FONT = "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf"
font_manager.fontManager.addfont(FONT)
FAMILY = font_manager.FontProperties(fname=FONT).get_name()

INK = "#2B2B33"
SUBTLE = "#6F6F7A"
BLUE_INK = "#2E4F7A"
BLUE = "#5B84C4"
ICE = "#ECF4FF"
BLUE_EDGE = "#C3D7F0"
GREEN_INK = "#3C6339"
GREEN = "#79AC72"
MINT = "#EDF8EA"
GREEN_EDGE = "#C9E2C4"
ORANGE_INK = "#8A4A16"
ORANGE = "#E2803A"
PEACH = "#FFF1E5"
ORANGE_EDGE = "#F1CFB4"
LILAC_INK = "#4F427E"
LILAC = "#8B7BC4"
LAVENDER = "#F3EFFC"
LILAC_EDGE = "#D9D0F0"
YELLOW = "#F6C85F"
CREAM = "#FBF7F1"
WHITE = "#FFFFFF"


def setup():
    mpl.rcParams.update({
        "font.family": FAMILY,
        "font.size": 8,
        "text.color": INK,
        "pdf.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": FAMILY,
        "mathtext.it": FAMILY,
        "mathtext.bf": FAMILY + ":bold",
        "mathtext.fallback": "stix",
        "savefig.facecolor": CREAM,
    })


def txt(ax, x, y, s, size=8, weight="normal", color=INK, ha="left", va="center",
        z=8, style="normal", rot=0, bbox=None):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
            zorder=z, fontstyle=style, rotation=rot, bbox=bbox)


def soft_shadow(ax, x, y, w, h, rad=0.10, color="#A99278", z=1):
    for grow, alpha in ((0.045, 0.040), (0.030, 0.060), (0.015, 0.080)):
        ax.add_patch(FancyBboxPatch(
            (x - grow, y - grow - 0.018), w + 2 * grow, h + 2 * grow,
            boxstyle=f"round,pad=0,rounding_size={rad + grow}",
            facecolor=color, edgecolor="none", alpha=alpha, zorder=z))


def panel(ax, x, y, w, h, fill, edge, rad=0.10, z=2, lw=1.0):
    soft_shadow(ax, x, y, w, h, rad, z=z - 1)
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z))
    # Inner light rim: a second, slightly inset layer for depth.
    ax.add_patch(FancyBboxPatch(
        (x + 0.035, y + 0.035), w - 0.07, h - 0.07,
        boxstyle=f"round,pad=0,rounding_size={max(rad - 0.025, 0.02)}",
        facecolor="none", edgecolor=WHITE, linewidth=1.1, alpha=0.55, zorder=z))


def card(ax, x, y, w, h, fill=WHITE, edge="#DDD6CB", rad=0.055, z=4, lw=0.7):
    soft_shadow(ax, x, y, w, h, rad=0.05, color="#A99278", z=z - 1)
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z))


def chip(ax, x, y, w, h, s, fill=WHITE, edge="#DDD6CB", color=INK, size=8,
         weight="normal", z=6, lw=0.7):
    soft_shadow(ax, x, y, w, h, rad=0.045, color="#A99278", z=z - 1)
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.045",
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z))
    txt(ax, x + w / 2, y + h / 2 - 0.005, s, size, weight, color, "center", z=z + 1)


def header(ax, x, y, number, label, color, z=7):
    ax.add_patch(Circle((x + 0.13, y), 0.093, facecolor=color, edgecolor=WHITE,
                        linewidth=1.0, zorder=z))
    txt(ax, x + 0.13, y - 0.002, str(number), 9, "bold", WHITE, "center", z=z + 1)
    txt(ax, x + 0.31, y, label, 12, "bold", color, z=z)


def glow_arrow(ax, p0, p1, color=BLUE_INK, rad=0.0, ms=9, lw=1.25, z=4):
    for width, alpha in ((6.0, 0.05), (4.0, 0.09), (2.4, 0.15)):
        ax.add_patch(FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=ms + 1,
            connectionstyle=f"arc3,rad={rad}", color=color, linewidth=width,
            alpha=alpha, zorder=z, capstyle="round", joinstyle="round"))
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms,
        connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw,
        zorder=z + 1, capstyle="round", joinstyle="round"))


def glow_cell(ax, x, y, s, fill, edge, z=7, alpha=0.92):
    for grow, a in ((0.030, 0.10), (0.017, 0.18)):
        ax.add_patch(FancyBboxPatch(
            (x - grow, y - grow), s + 2 * grow, s + 2 * grow,
            boxstyle="round,pad=0,rounding_size=0.018",
            facecolor=fill, edgecolor="none", alpha=a, zorder=z))
    ax.add_patch(FancyBboxPatch(
        (x, y), s, s, boxstyle="round,pad=0,rounding_size=0.012",
        facecolor=fill, edgecolor=edge, linewidth=0.55, alpha=alpha, zorder=z + 1))


def bullets(ax, x, ys, rows, color):
    for y, s in zip(ys, rows):
        ax.add_patch(Circle((x, y), 0.018, facecolor=color, edgecolor="none", zorder=8))
        txt(ax, x + 0.06, y, s, 8, color=INK)


def head_icon(ax, cx, cy):
    ax.add_patch(Ellipse((cx, cy), 0.54, 0.60, facecolor="#FFE2CC",
                         edgecolor="#C88962", linewidth=1.1, zorder=6))
    for ex in (cx - 0.27, cx + 0.27):
        ax.add_patch(Circle((ex, cy), 0.070, facecolor="#FFD7BC",
                            edgecolor="#C88962", linewidth=0.9, zorder=6))
    # Eyes and a small smile keep the icon legible at column width.
    for ex in (cx - 0.09, cx + 0.09):
        ax.add_patch(Circle((ex, cy + 0.07), 0.020, facecolor=INK,
                            edgecolor="none", zorder=8))
    ax.add_patch(FancyArrowPatch(
        (cx - 0.055, cy - 0.045), (cx + 0.055, cy - 0.045),
        arrowstyle="-", connectionstyle="arc3,rad=0.55", color=INK,
        linewidth=0.8, zorder=8))
    # Electrodes and an EEG trace.
    for ex, ey in ((cx - 0.12, cy + 0.20), (cx, cy + 0.24), (cx + 0.12, cy + 0.20)):
        ax.add_patch(Circle((ex, ey), 0.022, facecolor=BLUE, edgecolor=WHITE,
                            linewidth=0.6, zorder=9))
    verts = [(cx - 0.18, cy + 0.02), (cx - 0.10, cy + 0.02), (cx - 0.07, cy + 0.10),
             (cx - 0.02, cy - 0.06), (cx + 0.03, cy + 0.10), (cx + 0.08, cy - 0.02),
             (cx + 0.18, cy - 0.02)]
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(verts) - 1)
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor="none",
                           edgecolor=BLUE_INK, linewidth=1.0, zorder=9))


def tensor_icon(ax, cx, cy):
    for dx, dy, alpha in ((0.06, 0.06, 0.35), (0.03, 0.03, 0.60), (0.0, 0.0, 1.0)):
        ax.add_patch(FancyBboxPatch(
            (cx - 0.17 + dx, cy - 0.17 + dy), 0.34, 0.34,
            boxstyle="round,pad=0,rounding_size=0.035",
            facecolor=WHITE, edgecolor=BLUE_EDGE, linewidth=0.7, alpha=alpha, zorder=6))
    s, gap = 0.070, 0.016
    for r in range(3):
        for c in range(3):
            x = cx - 0.17 + 0.035 + c * (s + gap)
            y = cy - 0.17 + 0.035 + r * (s + gap)
            hot = (r, c) in {(0, 2), (1, 1), (2, 0)}
            glow_cell(ax, x, y, s, ORANGE if hot else "#CFE0F6",
                      ORANGE_INK if hot else BLUE_INK, z=7, alpha=0.85)
    txt(ax, cx, cy - 0.265, r"$840\rightarrow200$", 8, "bold", BLUE_INK, "center")


def sentence_stack(ax, x, y, color, accent):
    for i, (dx, dy) in enumerate(((0.055, 0.075), (0.028, 0.038), (0.0, 0.0))):
        cx, cy = x + dx, y + dy
        card(ax, cx, cy, 1.02, 0.25, fill=WHITE, edge="#DDD6CB", z=4 + i)
        widths = (0.62, 0.78, 0.44)
        for j, wfrac in enumerate(widths):
            yy = cy + 0.185 - j * 0.062
            ax.add_patch(FancyBboxPatch(
                (cx + 0.09, yy), 0.74 * wfrac, 0.024,
                boxstyle="round,pad=0,rounding_size=0.012",
                facecolor=color if j == 0 else "#D9D9D9", edgecolor="none",
                alpha=0.85, zorder=6 + i))
        ax.add_patch(Polygon(
            [(cx + 0.92, cy + 0.25), (cx + 1.02, cy + 0.25), (cx + 1.02, cy + 0.15)],
            closed=True, facecolor=accent, edgecolor="none", alpha=0.25,
            zorder=5 + i))


def heatmap(ax, x, y, cell):
    values = [
        [0.18, 0.32, 0.10, 0.22, 0.12, 0.28, 0.16, 0.20],
        [0.24, 0.14, 0.36, 0.18, 0.30, 0.12, 0.22, 0.15],
        [0.12, 0.20, 0.16, 0.34, 0.14, 0.26, 0.18, 0.24],
        [0.20, 0.26, 0.14, 0.30, 0.38, 0.18, 0.32, 0.22],
        [0.16, 0.12, 0.24, 0.18, 0.20, 0.14, 0.26, 0.30],
    ]
    # Highlight the third EEG word row.
    ax.add_patch(FancyBboxPatch(
        (x - 0.035, y + 2 * cell - 0.035), 8 * cell + 0.07, cell + 0.07,
        boxstyle="round,pad=0,rounding_size=0.025", facecolor=BLUE,
        edgecolor="none", alpha=0.10, zorder=4))
    for r, row in enumerate(values):
        for c, v in enumerate(row):
            xx, yy = x + c * cell, y + (4 - r) * cell
            if (r, c) == (3, 4):
                glow_cell(ax, xx + 0.006, yy + 0.006, cell - 0.012, "#F7B267",
                          ORANGE_INK, z=7)
            elif (r, c) == (2, 3):
                glow_cell(ax, xx + 0.006, yy + 0.006, cell - 0.012, "#F9D29A",
                          ORANGE_INK, z=6, alpha=0.85)
            else:
                ax.add_patch(FancyBboxPatch(
                    (xx + 0.006, yy + 0.006), cell - 0.012, cell - 0.012,
                    boxstyle="round,pad=0,rounding_size=0.010",
                    facecolor=BLUE, edgecolor="none", alpha=0.15 + 0.55 * v,
                    zorder=5))
    # Maxima per row.
    for r in range(5):
        c = max(range(8), key=lambda k: values[r][k])
        xx = x + c * cell + cell / 2
        yy = y + (4 - r) * cell + cell / 2
        ax.add_patch(Circle((xx, yy), 0.014, facecolor=ORANGE_INK,
                            edgecolor=WHITE, linewidth=0.5, zorder=9))
    txt(ax, x + 4 * cell, y + 5 * cell + 0.070, "word matches", 8,
        "bold", BLUE_INK, "center")


def mini_bars(ax, x, y, w, h):
    heights = [0.32, 0.55, 0.85, 0.62, 0.44]
    bw = w / 6.2
    for i, frac in enumerate(heights):
        ax.add_patch(FancyBboxPatch(
            (x + i * (bw + 0.018), y), bw, h * frac,
            boxstyle="round,pad=0,rounding_size=0.012",
            facecolor=BLUE if i != 2 else ORANGE,
            edgecolor="none", alpha=0.75 if i != 2 else 0.9, zorder=6))
    ax.plot([x, x + w], [y, y], color="#D5CCBF", linewidth=0.6, zorder=5)


def mini_curve(ax, x, y, w, h):
    pts = [(x, y + 0.10 * h), (x + 0.22 * w, y + 0.55 * h),
           (x + 0.45 * w, y + h), (x + 0.68 * w, y + 0.55 * h),
           (x + w, y + 0.10 * h)]
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=ORANGE, linewidth=1.4, zorder=6, solid_capstyle="round")
    ax.plot([x + 0.45 * w], [y + h], marker="o", markersize=4.2,
            color=ORANGE_INK, markeredgecolor=WHITE, markeredgewidth=0.6, zorder=7)


def star(ax, x, y, r, color=YELLOW):
    pts = []
    import math
    for k in range(8):
        ang = math.pi / 2 + k * math.pi / 4
        rr = r if k % 2 == 0 else r * 0.38
        pts.append((x + rr * math.cos(ang), y + rr * math.sin(ang)))
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none",
                         alpha=0.95, zorder=9))


def draw():
    setup()
    fig = plt.figure(figsize=(7.0, 3.667), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 7.0)
    ax.set_ylim(0, 3.667)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(CREAM)

    # Layer 1: an inset paper panel; layer 2: the four stage bubbles.
    ax.add_patch(FancyBboxPatch(
        (0.035, 0.025), 6.93, 3.60, boxstyle="round,pad=0,rounding_size=0.10",
        facecolor="#FFFDF9", edgecolor="#EFE5D7", linewidth=0.9, zorder=0))

    txt(ax, 3.5, 3.560, "WLE-CRD: calibration unlocks cross-subject EEG-to-text",
        16, "bold", INK, "center")
    ax.plot([2.25, 4.75], [3.475, 3.475], color=ORANGE, linewidth=1.1,
            alpha=0.55, zorder=3)
    txt(ax, 3.5, 3.405,
        "closed-form reader state · one calibration pool · leak-free six-fold ZuCo 1.0",
        8, color=SUBTLE, ha="center")

    top_y, top_h = 1.78, 1.48
    bot_y, bot_h = 0.08, 1.52
    lx, rw = 0.06, 3.30
    rx = 3.64

    # Stage 1: word-level EEG.
    panel(ax, lx, top_y, rw, top_h, ICE, BLUE_EDGE)
    header(ax, lx + 0.03, 3.08, 1, "Word-level EEG", BLUE_INK)
    head_icon(ax, 0.62, 2.48)
    tensor_icon(ax, 1.53, 2.48)
    glow_arrow(ax, (0.98, 2.48), (1.22, 2.48), color=BLUE_INK, ms=8)
    bullets(ax, 2.02, [2.87, 2.66, 2.45, 2.24],
            ["105 electrodes × 8 bands", "per-word z-score",
             "train scaling + PCA", "Z: 200 dimensions"], BLUE_INK)
    chip(ax, 2.00, 1.92, 1.26, 0.18, "fixed for all readers",
         fill="#F7FBFF", edge=BLUE_EDGE, color=BLUE_INK, size=8)

    # Stage 2: calibration.
    panel(ax, rx, top_y, rw, top_h, MINT, GREEN_EDGE)
    header(ax, rx + 0.03, 3.08, 2, "Reader calibration", GREEN_INK)
    chip(ax, rx + 1.98, 2.70, 1.19, 0.29, "frozen MiniLM\n384-d targets",
         fill=WHITE, edge=GREEN_EDGE, color=GREEN_INK, size=8)
    chip(ax, rx + 0.16, 2.70, 1.67, 0.29,
         r"$W=(Z^{\top}Z+100I)^{-1}Z^{\top}Y$",
         fill=WHITE, edge=GREEN_EDGE, color=INK, size=8)
    card(ax, rx + 0.16, 2.11, 1.15, 0.49, fill="#FBFFFA", edge=GREEN_EDGE, z=4)
    txt(ax, rx + 0.735, 2.47, "all readers", 8, "bold", GREEN_INK, "center")
    txt(ax, rx + 0.735, 2.33, r"$W=R(Z,Y)$", 9, color=INK, ha="center")
    txt(ax, rx + 0.735, 2.185, "lower variance", 8, color=SUBTLE, ha="center")
    card(ax, rx + 1.44, 2.11, 1.15, 0.49, fill="#FBFFFA", edge=GREEN_EDGE, z=4)
    txt(ax, rx + 2.015, 2.47, "new reader", 8, "bold", GREEN_INK, "center")
    txt(ax, rx + 2.015, 2.33, r"$W_s=R(Z_s,Y_s)$", 9, color=INK, ha="center")
    txt(ax, rx + 2.015, 2.185, "K paired sentences", 8, color=SUBTLE, ha="center")
    glow_arrow(ax, (rx + 1.00, 2.70), (rx + 0.74, 2.61), color=GREEN_INK, ms=7)
    glow_arrow(ax, (rx + 1.00, 2.70), (rx + 2.02, 2.61), color=GREEN_INK, ms=7,
               rad=-0.08)
    chip(ax, rx + 0.16, 1.92, 3.00, 0.16,
         r"$W^*=W$ if $K=0$, else $W_s$", fill="#FFF8E8", edge=ORANGE_EDGE,
         color=ORANGE_INK, size=8.5)

    # Stage 3: bank.
    panel(ax, lx, bot_y, rw, bot_h, PEACH, ORANGE_EDGE)
    header(ax, lx + 0.03, 1.38, 3, "Candidate bank", ORANGE_INK)
    sentence_stack(ax, 0.28, 0.50, BLUE, ORANGE)
    txt(ax, 1.58, 1.18, "training sentences only", 8.5, "bold", ORANGE_INK)
    txt(ax, 1.58, 0.99, "425–427 candidates", 8.5)
    txt(ax, 1.58, 0.80, "test references excluded", 8, color=SUBTLE)
    chip(ax, 0.28, 0.21, 0.92, 0.17, "top-50 frequent", fill=WHITE,
         edge=ORANGE_EDGE, color=ORANGE_INK, size=8)
    chip(ax, 1.26, 0.21, 0.92, 0.17, "top-50 by length", fill=WHITE,
         edge=ORANGE_EDGE, color=ORANGE_INK, size=8)
    txt(ax, 2.25, 0.285, "union", 8.5, "bold", ORANGE_INK)
    chip(ax, 2.26, 0.45, 1.00, 0.17, "shortlist ≤ 100", fill=WHITE,
         edge=ORANGE_EDGE, color=ORANGE_INK, size=8)

    # Stage 4: evidence and selection.
    panel(ax, rx, bot_y, rw, bot_h, LAVENDER, LILAC_EDGE)
    header(ax, rx + 0.03, 1.38, 4, "Word evidence to sentence", LILAC_INK)
    heatmap(ax, rx + 0.17, 0.60, 0.073)
    glow_arrow(ax, (rx + 0.83, 0.82), (rx + 0.93, 0.86), color=LILAC_INK, ms=7)
    card(ax, rx + 0.94, 0.74, 0.98, 0.30, fill="#FBF8FF", edge=LILAC_EDGE, z=4)
    txt(ax, rx + 0.99, 0.995, r"$b(c)$", 9.5, "bold", LILAC_INK)
    txt(ax, rx + 0.99, 0.905, "mean maxima", 8, color=SUBTLE)
    mini_bars(ax, rx + 0.99, 0.775, 0.55, 0.085)
    card(ax, rx + 0.94, 0.36, 0.98, 0.30, fill="#FBF8FF", edge=LILAC_EDGE, z=4)
    txt(ax, rx + 0.99, 0.615, r"$\pi(c)$", 9.5, "bold", ORANGE_INK)
    txt(ax, rx + 0.99, 0.525, "length proximity", 8, color=SUBTLE)
    mini_curve(ax, rx + 0.99, 0.39, 0.55, 0.085)
    chip(ax, rx + 2.02, 0.88, 1.18, 0.19,
         r"$z_b(c)+0.2\,z_\pi(c)$", fill="#FBF8FF", edge=LILAC_EDGE,
         color=LILAC_INK, size=9.5)
    txt(ax, rx + 2.28, 0.795, r"$\beta=1,\ \gamma=0.2$", 8, color=SUBTLE,
        ha="center")
    glow_arrow(ax, (rx + 1.92, 0.96), (rx + 2.00, 0.97), color=LILAC_INK, ms=7)
    card(ax, rx + 2.02, 0.28, 1.18, 0.40, fill="#FFF8E8", edge=ORANGE_EDGE, z=5)
    txt(ax, rx + 2.61, 0.60, "argmax on shortlist", 8, color=SUBTLE,
        ha="center")
    txt(ax, rx + 2.61, 0.445, "top-1 sentence", 9, "bold",
        ORANGE_INK, "center")
    glow_arrow(ax, (rx + 2.61, 0.88), (rx + 2.61, 0.70), color=ORANGE_INK, ms=8)

    # Cross-stage connectors.
    glow_arrow(ax, (lx + rw + 0.005, 2.50), (rx - 0.005, 2.50), color=BLUE_INK, ms=9)
    glow_arrow(ax, (rx + 1.66, top_y - 0.005), (rx + 1.66, bot_y + bot_h + 0.005),
               color=BLUE_INK, ms=9)
    txt(ax, rx + 1.77, 1.69, "word vectors", 8, color=BLUE_INK)
    glow_arrow(ax, (lx + rw + 0.005, 0.82), (rx - 0.005, 0.82), color=GREEN_INK, ms=9)

    fig.savefig(HERE / "pipeline.pdf", metadata={"CreationDate": None,
                                                 "Creator": "Matplotlib"})
    fig.savefig(HERE / "pipeline.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    draw()
