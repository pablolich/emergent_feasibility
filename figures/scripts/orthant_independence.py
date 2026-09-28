"""Independence diagnostic S -- deliverable P2, assumption B.

B says that given N_R = j the occupancies are Multinomial(j, uniform). It is
the approximation behind P_f ~ 1 - (1 - 2^-n)^E[N_R], and unlike A it is
INVISIBLE in a pooled histogram, so it is measured here per trial and
normalised by its independence expectation:

    S = sum_o binom(N_o, 2)  co-located pairs. Null E[S] = binom(j,2) 2^-n is
                             exact by linearity, never saturates, and is the
                             leading order at which independence can fail.
                             CLUSTERING PUSHES THE RATIO ABOVE 1.

The ratio is a ratio of sums over trials (never a mean of per-trial ratios),
with trial-level bootstrap SEs, straight out of orthant_stats.csv.

d = 1 is dropped: a linear system has exactly one real root per trial, so S is
0/0 -- degenerate by construction, and a flat line at 1 would read as a
measurement confirming independence.

KSS only: the sign-restricted arm is a test of A, not of B, and P1 carries it.

The left column is a schematic, not data: the same six roots dealt into the
four quadrants of n = 2 two ways, with one chord per co-located pair, so the
reader can count S off the picture before reading it off the axis. Both
arrangements have the same N_R and therefore the SAME null -- which is the
point, since S measures the arrangement and not the count. Clumped sits on top
and spread below, matching the direction of the y axis beside them. Its numbers
are computed from the drawn points, so the labels cannot drift from the
drawing.

CSV in, PDF out: reads output/orthant_stats.csv (scripts/merge_orthant_stats.jl).
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "output" / "orthant_stats.csv"
PDF = REPO / "figures" / "pdfs" / "orthant_independence.pdf"
PNG = REPO / "figures" / "pdfs" / "orthant_independence.png"

WIDTH_IN = 6.0
HEIGHT_IN = 3.5
LABEL_FS = 8
TICK_FS = 7
TITLE_FS = 8
LEGEND_FS = 6.5

ENSEMBLES = [("kss", "KSS")]
SKETCH_INK = "#4C4C4C"
# Two arrangements of the SAME six roots in the plane, hand-placed. Order is
# top-to-bottom to match the y axis beside them: clumped above the null, spread
# below. Nothing here is measured -- it is the definition of S, drawn.
SKETCH = [
    ("clumped", [(0.30, 0.62), (0.62, 0.34), (0.44, 0.28), (0.72, 0.66),
                 (-0.55, -0.40), (-0.30, -0.68)]),
    ("spread", [(0.38, 0.55), (0.66, 0.30), (-0.52, -0.35), (-0.28, -0.66),
                (-0.45, 0.52), (0.55, -0.55)]),
]
STATS = [
    ("S_ratio", "S_ratio_se",
     "co-located pairs, normalized\n"
     r"($S \,/\, \mathbb{E}_{\mathrm{indep}}[S]$)",
     "", r"clustering $\uparrow$"),
]

if not CSV.exists():
    raise SystemExit(
        f"missing {CSV} -- run: julia --project=. scripts/merge_orthant_stats.jl")
stats = pd.read_csv(CSV)

# d = 1: one root per trial, S is degenerate (see docstring).
stats = stats[stats["d"] > 1]

ns = sorted(stats["n"].unique())
ds = sorted(stats["d"].unique())
cmap = plt.get_cmap("viridis")
colors = {d: cmap((i + 0.5) / len(ds)) for i, d in enumerate(ds)}

fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
gs = fig.add_gridspec(len(SKETCH), 2, width_ratios=[0.36, 1.0], wspace=0.34,
                      hspace=0.50, left=0.02, right=0.985, top=0.90,
                      bottom=0.185)
axes = np.array([[fig.add_subplot(gs[:, 1])]])


def quadrant(p):
    """Orthant index of a point, the n = 2 case of `orthant_index`."""
    return (1 if p[0] > 0 else 0) + 2 * (1 if p[1] > 0 else 0)


sketch_axes = []
for k, (name, pts) in enumerate(SKETCH):
    axk = fig.add_subplot(gs[k, 0])
    sketch_axes.append(axk)
    groups = {}
    for pt in pts:
        groups.setdefault(quadrant(pt), []).append(pt)
    # S and its null from the drawn points, so the caption cannot disagree
    # with the picture.
    S = sum(len(g) * (len(g) - 1) // 2 for g in groups.values())
    null = len(pts) * (len(pts) - 1) / 2 * 0.25

    axk.axhline(0.0, lw=0.6, color="0.30", zorder=1)
    axk.axvline(0.0, lw=0.6, color="0.30", zorder=1)
    for g in groups.values():
        for a, b in ((g[i], g[j]) for i in range(len(g)) for j in range(i + 1, len(g))):
            axk.plot([a[0], b[0]], [a[1], b[1]], lw=0.9, color=SKETCH_INK,
                     alpha=0.55, zorder=2)
    axk.plot([p[0] for p in pts], [p[1] for p in pts], ls="none", marker="o",
             markersize=3.6, color=SKETCH_INK, markeredgecolor="white",
             markeredgewidth=0.4, zorder=3)

    axk.set_xlim(-1, 1)
    axk.set_ylim(-1, 1)
    axk.set_aspect("equal")
    axk.set_xticks([])
    axk.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        axk.spines[side].set_color("0.80")
        axk.spines[side].set_linewidth(0.5)
    axk.annotate(name, xy=(0.5, 1.02), xycoords="axes fraction", ha="center",
                 va="bottom", fontsize=TICK_FS, color="0.30")
    axk.annotate(fr"$S = {S}$,   $S/\mathbb{{E}}[S] = {S / null:.1f}$",
                 xy=(0.5, -0.06), xycoords="axes fraction", ha="center",
                 va="top", fontsize=TICK_FS, color=SKETCH_INK)

# Header and footer centred on the sketch column itself, so they follow it if
# the width ratio changes.
cx = 0.5 * (sketch_axes[0].get_position().x0 + sketch_axes[0].get_position().x1)
fig.text(cx, 0.955, r"$S$ counts pairs sharing an orthant", ha="center",
         va="center", fontsize=LABEL_FS, color="0.20")
fig.text(cx, 0.052,
         fr"same {len(SKETCH[0][1])} roots $\Rightarrow$ same null, "
         fr"$\binom{{6}}{{2}} 2^{{-n}} = {null:.2f}$",
         ha="center", va="center", fontsize=TICK_FS, color="0.40")

for i, (col, se_col, ylab, what, arrow) in enumerate(STATS):
    for j, (ens, ens_label) in enumerate(ENSEMBLES):
        ax = axes[i, j]
        ax.axhline(1.0, ls="--", lw=0.8, color="0.35", zorder=2)

        sub_ens = stats[(stats["ensemble"] == ens) & stats[col].notna()]
        for d in ds:
            s = sub_ens[sub_ens["d"] == d].sort_values("n")
            if s.empty:
                continue
            ax.errorbar(s["n"], s[col], yerr=s[se_col],
                        fmt="-", lw=1.0, color=colors[d],
                        ecolor=colors[d], elinewidth=0.7, capsize=1.4,
                        zorder=3)
            ax.plot(s["n"], s[col], ls="none", marker="o",
                    markersize=3.4, color=colors[d], markeredgecolor="black",
                    markeredgewidth=0.25, zorder=4)

        ax.set_xticks(ns)
        ax.set_xlim(min(ns) - 0.3, max(ns) + 0.3)
        ax.tick_params(labelsize=TICK_FS)
        ax.grid(alpha=0.22, lw=0.4)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if i == 0:
            ax.set_title(ens_label, fontsize=TITLE_FS, pad=5)
        if j == 0:
            ax.set_ylabel(ylab, fontsize=LABEL_FS)
            ax.annotate(f"{what}   {arrow}".strip(), xy=(0.03, 0.93),
                        xycoords="axes fraction", ha="left", va="top",
                        fontsize=TICK_FS, color="0.30")
        if i == len(STATS) - 1:
            ax.set_xlabel(r"$n$", fontsize=LABEL_FS)

handles = [Line2D([0], [0], marker="o", color=colors[d], lw=1.0,
                  markersize=3.4, markeredgecolor="black",
                  markeredgewidth=0.25, label=fr"$d = {d}$") for d in ds]
handles += [
    Line2D([0], [0], ls="--", lw=0.9, color="0.35", label="independence"),
]
fig.legend(handles=handles, fontsize=LEGEND_FS, ncol=len(handles),
           loc="lower center", frameon=False, bbox_to_anchor=(0.74, -0.02))

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
fig.savefig(PNG, dpi=200, bbox_inches="tight")
print(f"wrote {PDF}")
print(f"wrote {PNG}")
for ens, _ in ENSEMBLES:
    s = stats[(stats["ensemble"] == ens) & stats["S_ratio"].notna()]
    print(f"  {ens}: S_ratio in [{s['S_ratio'].min():.2f}, "
          f"{s['S_ratio'].max():.2f}] over {len(s)} cells")
