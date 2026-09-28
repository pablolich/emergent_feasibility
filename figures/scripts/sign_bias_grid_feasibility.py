"""P(feasibility) across the (b_growth, b_inter) corner grid of the R2.4
sign-bias experiment -- Experiment A.

Panel layout: b_growth increases left to right and b_inter increases TOP TO
BOTTOM, so the unrestricted KSS cell is the top-left panel and the fully
competitive one the bottom-right -- the reading order of the figure follows
the argument, from the original model to the ensemble that loses the
transition. Note this is the vertical mirror of sign_bias_grid_densities.py,
which puts (0, 0) at the bottom left; the two no longer stack cell for cell.
The four corners are shaded and named. Within a panel, P_f is
plotted against n with colour encoding d, and the (0, 0) KSS cell is
overlaid in every panel as a faint dashed reference -- the P_f analogue of
the density figure's common N(0, sigma^2) curve, and legitimate as a common
reference for the same reason: every cell of the grid holds E[a^2] = sigma^2,
so the panels differ in sign structure alone.

The sweep signs b_inter (competition is NEGATIVE); the density figure carries
the magnitude with the direction in `sgn`. Rows are keyed on |b_inter| so the
two figures agree on which cell sits where.

Each panel carries an inset of the coefficient density that generated it,
drawn from the same CSV the standalone density figure uses -- so the inset
is literally that figure's panel, miniaturised. Insets share one x- and
y-scale across the grid, without which a narrower, taller density would
read as identical to a wider one.

CSV in, PDF out: reads the per-cell rows written by
scripts/prob_feasibility_cell.jl (via scripts/sign_bias_block.jl), and the
densities written by scripts/sign_bias_grid_densities.jl.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CELLS_DIR = REPO / "output" / "prob_feasibility"
DENS_CSV = REPO / "output" / "sign_bias_grid_densities.csv"
PDF = REPO / "figures" / "pdfs" / "sign_bias_grid_feasibility.pdf"
PNG = REPO / "figures" / "pdfs" / "sign_bias_grid_feasibility.png"

WIDTH_IN = 7.0
HEIGHT_IN = 7.6
LABEL_FS = 11.5
TICK_FS = 9.5
TITLE_FS = 10.5
CORNER_FS = 10
LEGEND_FS = 10

DENS_COLORS = {"growth": "#c0392b", "interaction": "#2471a3"}

CORNERS = {
    (0.0, 0.0): "KSS",
    (1.0, 0.0): "growth only",
    (0.0, 1.0): "interactions only",
    (1.0, 1.0): "sign-restricted",
}

files = sorted(CELLS_DIR.glob("signed_*.csv"))
if not files:
    raise SystemExit(f"no signed_*.csv cells in {CELLS_DIR}")
long = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

# Experiment A cells only. The R3.3 cells (Experiment B) share this
# directory and two of them share A's (b_growth, b_inter) -- they are
# separated by the mean and scale knobs, so without this filter C3 and C4
# would pool into the bg = 0 column and quietly corrupt two panels.
# The scale columns predate Experiment B in A's rows; missing is the
# identity, 1.0.
long["s_inter"] = long.get("s_inter", pd.Series(1.0, index=long.index)).fillna(1.0)
long["mu_inter"] = long["mu_inter"].fillna(0.0)
long = long[(long["mu_inter"] == 0.0) & (long["s_inter"] == 1.0)]

# Pool chunks per cell, then recompute the Wald SE on the pooled K.
agg = (long.groupby(["b_growth", "b_inter", "n", "d"])
           .agg(K=("K", "sum"), n_feasible=("n_feasible", "sum"))
           .reset_index())
agg["probability"] = agg["n_feasible"] / agg["K"]
agg["se"] = np.sqrt(agg["probability"] * (1 - agg["probability"]) / agg["K"])
agg["bi_mag"] = agg["b_inter"].abs()

if not DENS_CSV.exists():
    raise SystemExit(
        f"missing {DENS_CSV} -- run: julia --project=. "
        "scripts/sign_bias_grid_densities.jl")
dens = pd.read_csv(DENS_CSV)
dens_sigma = float(dens["sigma"].iloc[0])
# One y-scale for every inset, so a taller/narrower density is visibly that.
dens_ymax = float(dens["pdf"].max()) * 1.10

bg_values = sorted(agg["b_growth"].unique())                 # left to right
bi_values = sorted(agg["bi_mag"].unique())                   # top to bottom
ns_all = sorted(agg["n"].unique())
ds_all = sorted(agg["d"].unique())

cmap = plt.get_cmap("viridis")
colors = {d: cmap((i + 0.5) / len(ds_all)) for i, d in enumerate(ds_all)}

baseline = agg[(agg["b_growth"] == 0.0) & (agg["bi_mag"] == 0.0)]

xs_ref = np.linspace(-4 * dens_sigma, 4 * dens_sigma, 401)
pdf_ref = np.exp(-(xs_ref**2) / (2 * dens_sigma**2)) / (
    dens_sigma * np.sqrt(2 * np.pi))


def density_inset(ax, cell_dens):
    """Miniature of the cell's coefficient density: shape only, no axes."""
    ins = ax.inset_axes([0.60, 0.79, 0.385, 0.20])
    ins.patch.set_alpha(0.0)
    ins.plot(xs_ref, pdf_ref, ls="--", lw=0.5, color="0.62", zorder=1)
    # Growth sits under interaction with a wider stroke, as in the density
    # figure, so the two stay separable where b_g = b_i makes them coincide.
    for term in ("growth", "interaction"):
        sub = cell_dens[cell_dens["term"] == term].sort_values("x")
        if sub.empty:
            continue
        wide = term == "growth"
        ins.fill_between(sub["x"], sub["pdf"], color=DENS_COLORS[term],
                         alpha=0.22, lw=0, zorder=2)
        ins.plot(sub["x"], sub["pdf"], lw=1.3 if wide else 0.8,
                 color=DENS_COLORS[term], zorder=2.5 if wide else 3)
    ins.set_xlim(xs_ref[0], xs_ref[-1])
    ins.set_ylim(0.0, dens_ymax)
    ins.set_xticks([])
    ins.set_yticks([])
    for side in ("top", "right", "left"):
        ins.spines[side].set_visible(False)
    ins.spines["bottom"].set_linewidth(0.5)
    ins.spines["bottom"].set_color("0.6")
    return ins

fig, axes = plt.subplots(
    len(bi_values), len(bg_values),
    figsize=(WIDTH_IN, HEIGHT_IN), sharex=True, sharey=True,
)

for i, bi in enumerate(bi_values):
    for j, bg in enumerate(bg_values):
        ax = axes[i, j]
        cell = agg[(agg["b_growth"] == bg) & (agg["bi_mag"] == bi)]

        for d in ds_all:
            ref = baseline[baseline["d"] == d].sort_values("n")
            if not ref.empty:
                ax.plot(ref["n"], ref["probability"], ls="--", lw=0.8,
                        color=colors[d], alpha=0.45, zorder=1)

        for d in ds_all:
            sub = cell[cell["d"] == d].sort_values("n")
            if sub.empty:
                continue
            ax.errorbar(sub["n"], sub["probability"], yerr=sub["se"],
                        fmt="o-", lw=0.9, color=colors[d], markersize=2.6,
                        markeredgecolor="black", markeredgewidth=0.25,
                        ecolor=colors[d], elinewidth=0.7, capsize=1.2,
                        zorder=3)

        label = CORNERS.get((bg, bi), "")
        if label:
            ax.set_facecolor("#f4f1ea")
            # Left of the reserved band; the inset takes its right half.
            ax.annotate(
                label, xy=(0.03, 0.985), xycoords="axes fraction",
                ha="left", va="top", fontsize=CORNER_FS, fontweight="bold",
            )

        density_inset(ax, dens[(dens["b_growth"] == bg)
                               & (dens["b_inter"] == bi)])

        # `-0.0` formats as "-0" under %g, so re-sign only a nonzero row.
        bi_signed = -bi if bi else 0.0
        ax.set_title(
            rf"$b_g = {bg:g}$,  $b_i = {bi_signed:g}$", fontsize=TITLE_FS, pad=3
        )
        ax.tick_params(labelsize=TICK_FS)
        ax.set_xticks(ns_all)
        ax.set_xlim(min(ns_all) - 0.3, max(ns_all) + 0.3)
        # Headroom above P_f = 1 reserved for the density inset and the
        # corner label, so neither ever sits on top of the data.
        ax.set_ylim(-0.03, 1.32)
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
        ax.grid(alpha=0.22, lw=0.4)
        ax.set_box_aspect(1.0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

for j in range(len(bg_values)):
    axes[-1, j].set_xlabel(r"$n$", fontsize=LABEL_FS)
for i in range(len(bi_values)):
    axes[i, 0].set_ylabel(r"$P_f = \Pr(N_{R^+} \geq 1)$", fontsize=LABEL_FS)

fig.tight_layout(rect=(0.055, 0.125, 1.0, 1.0))

fig.text(
    0.53, 0.093, r"growth rates increasingly positive  $\longrightarrow$",
    ha="center", va="center", fontsize=LABEL_FS, fontweight="bold",
)
fig.text(
    # At rotation 90 the string runs bottom to top, so the arrow is put
    # FIRST to sit at the bottom of the label; a left-arrow rotated with it
    # points down, which is the direction competition increases.
    0.013, 0.57, r"$\longleftarrow$  community increasingly competitive",
    ha="center", va="center", rotation=90, fontsize=LABEL_FS,
    fontweight="bold",
)

handles = [Line2D([0], [0], marker="o", color=colors[d], lw=0.9,
                  markersize=2.6, markeredgecolor="black",
                  markeredgewidth=0.25, label=fr"$d = {d}$")
           for d in ds_all]
handles.append(Line2D([0], [0], ls="--", lw=0.8, color="0.45",
                      label="KSS baseline"))
# Key for the insets, so the figure stands alone without the density one.
handles += [
    Line2D([0], [0], lw=1.6, color=DENS_COLORS["growth"],
           label="inset: growth"),
    Line2D([0], [0], lw=1.0, color=DENS_COLORS["interaction"],
           label="inset: interaction"),
]
# Eight entries do not fit one 7-inch row at this label size, so they go in
# two rows of four; savefig here is not bbox_inches="tight" (the geometry is
# kept identical to the density figure's), so an overflowing row is clipped
# rather than grown into.
# fig.legend fills column-major, so interleave to make the d-series read
# left to right along the top row rather than down the columns.
NCOL = 4
handles = [handles[i] for c in range(NCOL) for i in (c, c + NCOL)]
fig.legend(
    handles=handles, fontsize=LEGEND_FS, ncol=NCOL,
    loc="lower center", frameon=False, bbox_to_anchor=(0.53, -0.004),
    columnspacing=0.9, handlelength=1.4, handletextpad=0.5,
)

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF)
fig.savefig(PNG, dpi=200)
print(f"wrote {PDF}")
print(f"wrote {PNG}")
print(f"  {len(agg)} cells, K_total = {int(agg['K'].sum())}, "
      f"{len(bg_values)}x{len(bi_values)} panels")
