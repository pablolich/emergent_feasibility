"""Observed vs predicted P_f scatter for the Taylor, sparse and uniform ensembles.

Reads output/prob_feasibility.csv (produced by
scripts/merge_prob_feasibility.jl) and writes
figures/pdfs/obs_vs_pred_bw.pdf.

Predicted P_f is the Jensen first-order approximation derived in the
supplement (near \\label{fig:goodness_approximation}):

    P_f ≈ 1 - (1 - 2^{-n}) ** (d ** (n/2))

Encoding: fill color = species count n (cividis, colorblind-safe
and perceptually uniform, dark = low n, bright = high n). Shape =
ensemble (× Taylor, ▲ sparse, ★ uniform), with marker border color
drawn from the Set1 qualitative palette to reinforce the shape key
(no separate colorbar — the legend swatches carry it). Lightness
modulates only sparse markers, by retention probability p (high p
reads as the saturated n-color, low p fades toward white).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, to_rgb
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "output" / "prob_feasibility.csv"
PDF = REPO / "figures" / "pdfs" / "obs_vs_pred_bw.pdf"

df = pd.read_csv(CSV)
df["predicted"] = 1.0 - (1.0 - 1.0 / 2.0**df["n"]) ** (df["d"] ** (df["n"] / 2.0))

taylor = df[df["ensemble"] == "taylor"].copy()
sparse = df[(df["ensemble"] == "sparse") & df["p"].isin([0.1, 0.8])].copy()
uniform = df[df["ensemble"] == "uniform"].copy()

ns = sorted(set(taylor["n"]) | set(sparse["n"]) | set(uniform["n"]))
n_min, n_max = int(min(ns)), int(max(ns))
p_vals = sorted(sparse["p"].unique())

CMAP = plt.get_cmap("cividis")
n_norm = Normalize(vmin=n_min, vmax=n_max)


def n_color(n):
    return CMAP(n_norm(n))


def fade_to_white(rgba, weight):
    """Mix `rgba` toward white. weight=1 -> pure color, weight=0 -> white."""
    r, g, b = to_rgb(rgba)
    return (1 - weight) + weight * np.array([r, g, b])


# Set1 qualitative palette (first three: red, blue, green). One color
# per ensemble, applied to the marker border so the shape key is
# reinforced without a second colorbar.
ENSEMBLE_EDGE = {
    "taylor":  "#E41A1C",  # red
    "sparse":  "#4DAF4A",  # green
    "uniform": "#377EB8",  # blue
}
EDGE_LW = 0.3

# Sparse retention range [0.1, 0.8] is mapped to lightness weight
# [0.35, 1.0] so that even the sparsest p=0.1 markers retain enough
# tint to be identifiable as their n-color, while p=0.8 is fully
# saturated.
P_W_LO, P_W_HI = 0.35, 1.0
p_norm = Normalize(vmin=min(p_vals), vmax=max(p_vals))


def sparse_color(n, p):
    weight = P_W_LO + (P_W_HI - P_W_LO) * p_norm(p)
    return (*fade_to_white(n_color(n), weight), 1.0)


plt.rcParams["font.family"] = "DejaVu Sans"

# revtex4-2 prx,reprint: \columnwidth = 246 pt = 3.404 in, body text = 10 pt.
COLUMN_WIDTH_IN = 3.404
LABEL_FS = 10 / 1.5 * 1.2
TICK_FS = 8 / 1.5 * 1.2
LEGEND_FS = LABEL_FS
MARKER_S = 20 * 1.1**2

fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, COLUMN_WIDTH_IN),
                      constrained_layout=True)

ax.plot([0, 1], [0, 1], color="black", lw=1.0, ls="--", zorder=1)

ax.scatter(
    taylor["probability"],
    taylor["predicted"],
    marker="X",
    s=MARKER_S,
    c=[n_color(n) for n in taylor["n"]],
    edgecolors=ENSEMBLE_EDGE["taylor"],
    linewidths=EDGE_LW,
    zorder=3,
)

ax.scatter(
    sparse["probability"],
    sparse["predicted"],
    marker="^",
    s=MARKER_S,
    c=[sparse_color(n, p) for n, p in zip(sparse["n"], sparse["p"])],
    edgecolors=ENSEMBLE_EDGE["sparse"],
    linewidths=EDGE_LW,
    zorder=2,
)

ax.scatter(
    uniform["probability"],
    uniform["predicted"],
    marker="*",
    s=MARKER_S * 1.6,
    c=[n_color(n) for n in uniform["n"]],
    edgecolors=ENSEMBLE_EDGE["uniform"],
    linewidths=EDGE_LW,
    zorder=4,
)

ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 1.0)
ax.set_xticks([0.0, 0.5, 1.0])
ax.set_yticks([0.0, 0.5, 1.0])
ax.set_xlabel(r"Observed $P_f$", fontsize=LABEL_FS)
ax.set_ylabel(r"Predicted $P_f$", fontsize=LABEL_FS)
ax.tick_params(labelsize=TICK_FS)
ax.set_box_aspect(1.0)

n_levels = list(range(n_min, n_max + 1))
discrete_cmap = ListedColormap([n_color(n) for n in n_levels])
bounds = [n - 0.5 for n in n_levels] + [n_levels[-1] + 0.5]
discrete_norm = BoundaryNorm(bounds, discrete_cmap.N)
sm = ScalarMappable(norm=discrete_norm, cmap=discrete_cmap)
sm.set_array([])
cb = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.02, location="right",
                  aspect=18, spacing="uniform")
cb.ax.set_title(r"$n$", fontsize=LABEL_FS, pad=2)
cb.ax.yaxis.set_major_locator(FixedLocator(n_levels))
cb.ax.yaxis.set_minor_locator(NullLocator())
cb.ax.set_yticklabels([str(n) for n in n_levels])
cb.ax.tick_params(labelsize=TICK_FS)
cb.outline.set_linewidth(0.4)

# Legend block: shape key + the discrete p shading using a single
# reference n-color so the lightness ramp reads cleanly.
ref_n = ns[len(ns) // 2]
ref_color = n_color(ref_n)

LEG_MS = 5 * 1.1

shape_handles = [
    Line2D([0], [0], marker="X", color="none",
           markerfacecolor=ref_color,
           markeredgecolor=ENSEMBLE_EDGE["taylor"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS, label="Taylor"),
    Line2D([0], [0], marker="^", color="none",
           markerfacecolor=ref_color,
           markeredgecolor=ENSEMBLE_EDGE["sparse"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS, label="sparse"),
    Line2D([0], [0], marker="*", color="none",
           markerfacecolor=ref_color,
           markeredgecolor=ENSEMBLE_EDGE["uniform"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS * 1.3, label="uniform"),
]
p_handles = [
    Line2D([0], [0], marker="^", color="none",
           markerfacecolor=(*fade_to_white(ref_color,
                            P_W_LO + (P_W_HI - P_W_LO) * p_norm(p)), 1.0),
           markeredgecolor=ENSEMBLE_EDGE["sparse"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS,
           label=fr"$s={p:g}$")
    for p in p_vals
]

leg1 = ax.legend(handles=shape_handles, frameon=False, fontsize=LEGEND_FS,
                 loc="upper left", handlelength=1.6, title=None)
ax.add_artist(leg1)
ax.legend(handles=p_handles, frameon=False, fontsize=LEGEND_FS,
          loc="lower right", handlelength=1.2, title="sparsity",
          title_fontsize=LEGEND_FS)

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
print(f"wrote {PDF}  (taylor: {len(taylor)}, sparse: {len(sparse)}, uniform: {len(uniform)})")
