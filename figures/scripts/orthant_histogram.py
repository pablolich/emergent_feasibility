"""Pooled orthant-occupancy histogram -- deliverable P1, assumption A.

A (uniformity) says E[N_o] = E[N_R] / 2^n for every one of the 2^n sign
orthants. It is exact under the reflection symmetry of the KSS ensemble and
has no reason to hold once the coefficients are sign-restricted, so the figure
is read as: flat = A holds, structured = A is gone.

One panel per (n, d); within a panel the 2^n orthants run along x, ORDERED BY
THE NUMBER OF POSITIVE COORDINATES k = 0..n, with the blocks separated. That
ordering is the whole point -- a competitive ensemble does not deviate from
flat at random orthants, it depletes the extremes (the all-negative orthant R^-
at the far left and the all-positive, feasible one R^+ at the far right -- both
shaded and ticked), and an orthant-index ordering scatters exactly that
structure.

y is f_o / 2^-n, so the null is the line at 1 in every panel regardless of n,
and the band is +/- one bootstrap SE.

Flatness here says NOTHING about assumption B: independent, clustered and
repelled occupancies all pool to the same flat histogram. That is what
orthant_independence.py is for.

CSV in, PDF out: reads output/orthant_hist.csv (scripts/merge_orthant_stats.jl).
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "output" / "orthant_hist.csv"
PDF = REPO / "figures" / "pdfs" / "orthant_histogram.pdf"
PNG = REPO / "figures" / "pdfs" / "orthant_histogram.png"

WIDTH_IN = 7.5
HEIGHT_IN = 7.4
LABEL_FS = 8
TICK_FS = 6
TITLE_FS = 8
LEGEND_FS = 7

# Okabe-Ito blue / vermillion, and a marker per arm, so the two ensembles are
# never told apart by colour alone.
STYLE = {
    "kss": dict(color="#0173B2", label=r"KSS"),
    "competitive": dict(color="#D55E00", label=r"competitive"),
}
YLIM = (0.0, 2.15)

if not CSV.exists():
    raise SystemExit(
        f"missing {CSV} -- run: julia --project=. scripts/merge_orthant_stats.jl")
hist = pd.read_csv(CSV)

# 2^n f_o: the null is 1 in every panel, whatever n.
hist["ratio"] = hist["frac"] / hist["frac_pred"]
hist["ratio_se"] = hist["frac_se"] / hist["frac_pred"]

ns = sorted(hist["n"].unique())
ds = sorted(hist["d"].unique())

fig, axes = plt.subplots(
    len(ns), len(ds), figsize=(WIDTH_IN, HEIGHT_IN), sharex="row", sharey=True
)

for i, n in enumerate(ns):
    for j, d in enumerate(ds):
        ax = axes[i, j]
        ax.axhline(1.0, ls="--", lw=0.7, color="0.35", zorder=2)

        cell = hist[(hist["n"] == n) & (hist["d"] == d)]
        for ens, st in STYLE.items():
            sub = cell[cell["ensemble"] == ens]
            if sub.empty:
                continue
            # Rank by (k, orthant): blocks of equal positive-coordinate count,
            # k = 0 leftmost, the feasible orthant alone at the right edge.
            sub = sub.sort_values(["n_pos", "orthant"]).reset_index(drop=True)
            x = np.arange(len(sub))
            ax.fill_between(x, sub["ratio"] - sub["ratio_se"],
                            sub["ratio"] + sub["ratio_se"],
                            step="mid", color=st["color"], alpha=0.25, lw=0,
                            zorder=3)
            ax.plot(x, sub["ratio"], drawstyle="steps-mid", lw=1.0,
                    color=st["color"], zorder=4)
            # One marker per orthant. A bare step line reads as a
            # continuous axis, and then x looks like the positive-
            # coordinate count k (n + 1 values) rather than the 2^n
            # orthants sorted by it -- the misreading a referee made.
            ax.plot(x, sub["ratio"], ls="none", marker="o", ms=1.6,
                    mfc=st["color"], mec="none", zorder=5)

            # Block boundaries + the two extreme orthants, from the same
            # ordering: R^- (all-negative) at the left edge, R^+ (feasible)
            # at the right. Both are single orthants, so their depletion in a
            # sign-restricted ensemble is easy to miss without the shading.
            if ens == "kss":
                k = sub["n_pos"].to_numpy()
                for b in np.flatnonzero(np.diff(k)) + 0.5:
                    ax.axvline(b, lw=0.5, color="0.62", zorder=1)
                # At n = 1 every orthant is an extreme one, so shading both
                # greys the whole panel and says nothing; the ticks carry it.
                if len(sub) > 2:
                    ax.axvspan(-0.5, 0.5, color="0.88", lw=0, zorder=0)
                    ax.axvspan(len(sub) - 1.5, len(sub) - 0.5, color="0.88",
                               lw=0, zorder=0)
                ax.set_xlim(-0.5, len(sub) - 0.5)
                ax.set_xticks([0, len(sub) - 1])
                ax.set_xticklabels([r"$R^-$", r"$R^+$"], fontsize=TICK_FS)

        ax.tick_params(labelsize=TICK_FS, length=2)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_ylim(*YLIM)
        ax.grid(axis="y", alpha=0.18, lw=0.4)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

for j, d in enumerate(ds):
    axes[0, j].set_title(fr"$d = {d}$", fontsize=TITLE_FS, pad=4)
for i, n in enumerate(ns):
    # Row labels on the right, where the column carries no tick labels: on the
    # left they sit between the y axis title and the tick numbers and all three
    # compete for the same strip.
    ax = axes[i, -1]
    ax.yaxis.set_label_position("right")
    ax.set_ylabel(fr"$n = {n}$", fontsize=LABEL_FS, fontweight="bold",
                  rotation=270, labelpad=10)

ylab = fig.supylabel(
    r"share of real roots in orthant $o$, relative to uniform: "
    r"$f_o \,/\, 2^{-n}$",
    fontsize=LABEL_FS,
)
xlab = fig.supxlabel(
    r"one position per sign orthant ($2^n$ of them), ordered by number of "
    r"positive coordinates; $R^+$ ($R^-$) the feasible (all-negative) "
    r"orthant",
    fontsize=LABEL_FS,
)

handles = [Line2D([0], [0], lw=1.4, color=st["color"], label=st["label"])
           for st in STYLE.values()]
handles += [
    Line2D([0], [0], ls="--", lw=0.9, color="0.35",
           label=r"uniform prediction $f_o = 2^{-n}$"),
]
fig.tight_layout(rect=(0.048, 0.068, 1.0, 1.0))

# Park the two super-labels a fixed PAD off the panel block itself, measured
# after layout: a hand-set y/x drifts every time the tick labels or the row
# labels change width, and then reads as a stray caption rather than an axis
# title.
PAD = 0.006     # x title: gap below the panel block
PAD_Y = 0.013   # y title: gap left of it
fig.canvas.draw()
rend = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
boxes = [ax.get_tightbbox(rend).transformed(inv) for ax in axes.ravel()]

# Two different references, deliberately. The offset AWAY from the panels
# clears the tick and row labels, so it comes off the tight bboxes; the
# centring runs along the panel frames, since the left margin (y label, row
# labels, tick numbers) puts the frames well right of the figure midline and
# a label centred on the figure reads as misaligned.
frames = [ax.get_position() for ax in axes.ravel()]
cx = (min(f.x0 for f in frames) + max(f.x1 for f in frames)) / 2
cy = (min(f.y0 for f in frames) + max(f.y1 for f in frames)) / 2
xlab.set_verticalalignment("top")
xlab.set_x(cx)
xlab.set_y(min(b.y0 for b in boxes) - PAD)
ylab.set_rotation_mode("anchor")
ylab.set_horizontalalignment("center")
ylab.set_y(cy)
# Anchored-and-centred, set_x places the label's CENTRE LINE, so half its cap
# height still sticks out toward the panels; measure the drawn box and shift so
# it is the right EDGE that sits PAD_Y off them.
left = min(b.x0 for b in boxes) - PAD_Y
ylab.set_x(left)
fig.canvas.draw()
ybb = ylab.get_window_extent(fig.canvas.get_renderer()).transformed(inv)
ylab.set_x(ylab.get_position()[0] - (ybb.x1 - left))

# The legend rides under the x title rather than under the figure: once the
# titles are pulled in, a fixed anchor below the axes leaves an inch of white
# between title and key.
fig.canvas.draw()
xbb = xlab.get_window_extent(fig.canvas.get_renderer()).transformed(inv)
fig.legend(handles=handles, fontsize=LEGEND_FS, ncol=3, loc="upper center",
           frameon=False, bbox_to_anchor=(cx, xbb.y0 - 0.014))

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
fig.savefig(PNG, dpi=200, bbox_inches="tight")
print(f"wrote {PDF}")
print(f"wrote {PNG}")
for ens in STYLE:
    sub = hist[hist["ensemble"] == ens]
    dev = (sub["ratio"] - 1.0).abs()
    print(f"  {ens}: {sub.groupby(['n', 'd']).ngroups} cells, "
          f"max |f_o/2^-n - 1| = {dev.max():.3f}")
