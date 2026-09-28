"""P(feasibility) for the four (mean x shape) cells of the R3.3
sign-structure design -- Experiment B.

Panel layout mirrors sign_structure_densities.py exactly, so the two figures
stack cell for cell:

                   symmetric shape          asymmetric shape
    E[a] = 0       C1  KSS baseline        C4  recentred sign bias
    E[a] != 0      C3  translated Gaussian  C2  sign bias (= `truncated`)

Within a panel, P_f is plotted against n with colour encoding d, and C1 is
overlaid in every panel as a faint dashed reference -- the P_f analogue of
the density figure's common N(0, sigma^2) curve, and legitimate for the same
reason: all four cells hold E[a^2] = sigma^2, so the panels differ in the
mean and the shape alone.

Cells are picked out by their knobs, not their filenames: the shape axis is
whether the interaction coefficients are folded (b_inter != 0) and the mean
axis is whether a mean survives (mu_inter != 0 exactly when the fold is
recentred or a translation is applied). Reading the 2x2 is then reading
whether P_f follows the rows or the columns.

Each panel carries an inset of the coefficient density that generated it,
drawn from the same CSV the standalone density figure uses -- so the inset
is literally that figure's panel, miniaturised, at the saturated bias the
sweep ran. Insets share one x- and y-scale across the 2x2: C3 is narrower
and taller than C1 by exactly the factor that keeps E[a^2] fixed, and on
per-panel scaling that difference would vanish.

CSV in, PDF out: reads the per-cell rows written by
scripts/prob_feasibility_cell.jl (via scripts/moment_matched_block.jl), and
the densities written by scripts/sign_structure_densities.jl.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CELLS_DIR = REPO / "output" / "prob_feasibility"
DENS_CSV = REPO / "output" / "sign_structure_densities.csv"
PDF = REPO / "figures" / "pdfs" / "sign_structure_feasibility.pdf"
PNG = REPO / "figures" / "pdfs" / "sign_structure_feasibility.png"

WIDTH_IN = 7.0
HEIGHT_IN = 7.2
LABEL_FS = 11.5
TICK_FS = 10
TITLE_FS = 11.5
LEGEND_FS = 9.5

DENS_COLOR = "#3a3a3a"

# (row, col) -> cell id, as in the density figure.
GRID = [["C1", "C4"], ["C3", "C2"]]
# Cell ids are the internal keys (and the density CSV's); DISPLAY is what the
# reader sees, so the panels can be renumbered without touching any join.
DISPLAY = {"C1": "1", "C2": "2", "C3": "3", "C4": "4"}
ROW_LABELS = ["zero mean", "negative mean"]
COL_LABELS = ["symmetric shape", "asymmetric shape"]
ENSEMBLE = {
    "C1": "KSS baseline",
    "C2": "sign bias",
    "C3": "translated Gaussian",
    "C4": "recentred sign bias",
}

files = sorted(CELLS_DIR.glob("signed_*.csv"))
if not files:
    raise SystemExit(f"no signed_*.csv cells in {CELLS_DIR}")
long = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

# Experiment A's rows predate the scale slot; missing is the identity.
long["s_inter"] = long.get("s_inter", pd.Series(1.0, index=long.index)).fillna(1.0)
long["mu_inter"] = long["mu_inter"].fillna(0.0)

# Experiment B varies the interaction slot alone, so the growth bias is 0 in
# all four cells; Experiment A's bg > 0 cells share this directory.
long = long[long["b_growth"] == 0.0]

# ... and so do A's PARTIAL biases. `b_inter = -0.5` folds without recentring,
# which is the C2 signature, so without this it pools into C2 at double K and
# reports a blend of two ensembles under one label. The quartet is built at
# one saturated bias; keep that one and the unbiased cell.
B_INTER = -1.0
long = long[long["b_inter"].isin([0.0, B_INTER])]

folded = long["b_inter"] != 0.0
shifted = long["mu_inter"] != 0.0
# C4 is the fold with its induced mean removed, C3 the translation without a
# fold -- so "has a mean" is fold XOR recentring, not `shifted` alone.
has_mean = folded ^ shifted
long = long.assign(cell=np.select(
    [~folded & ~has_mean, folded & has_mean, ~folded & has_mean, folded & ~has_mean],
    ["C1", "C2", "C3", "C4"], default=""))
long = long[long["cell"] != ""]

agg = (long.groupby(["cell", "n", "d"])
           .agg(K=("K", "sum"), n_feasible=("n_feasible", "sum"))
           .reset_index())
agg["probability"] = agg["n_feasible"] / agg["K"]
agg["se"] = np.sqrt(agg["probability"] * (1 - agg["probability"]) / agg["K"])

if not DENS_CSV.exists():
    raise SystemExit(
        f"missing {DENS_CSV} -- run: julia --project=. "
        "scripts/sign_structure_densities.jl")
dens = pd.read_csv(DENS_CSV)
dens_sigma = float(dens["sigma"].iloc[0])
# The sweep ran the saturated fold; the density CSV also carries partial b.
dens = dens[dens["b"] == dens["b"].max()]
dens_ymax = float(dens["pdf"].max()) * 1.10

ns_all = sorted(agg["n"].unique())
ds_all = sorted(agg["d"].unique())
cmap = plt.get_cmap("viridis")
colors = {d: cmap((i + 0.5) / len(ds_all)) for i, d in enumerate(ds_all)}

baseline = agg[agg["cell"] == "C1"]

xs_ref = np.linspace(-4 * dens_sigma, 4 * dens_sigma, 401)
pdf_ref = np.exp(-(xs_ref**2) / (2 * dens_sigma**2)) / (
    dens_sigma * np.sqrt(2 * np.pi))


def density_inset(ax, cell_dens):
    """Miniature of the cell's coefficient density: shape only, no axes."""
    ins = ax.inset_axes([0.63, 0.79, 0.34, 0.20])
    ins.patch.set_alpha(0.0)
    ins.plot(xs_ref, pdf_ref, ls="--", lw=0.5, color="0.62", zorder=1)
    sub = cell_dens.sort_values("x")
    ins.fill_between(sub["x"], sub["pdf"], color=DENS_COLOR, alpha=0.22,
                     lw=0, zorder=2)
    ins.plot(sub["x"], sub["pdf"], lw=1.1, color=DENS_COLOR, zorder=3)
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
    2, 2, figsize=(WIDTH_IN, HEIGHT_IN), sharex=True, sharey=True
)

for i, row in enumerate(GRID):
    for j, cell in enumerate(row):
        ax = axes[i, j]
        sub_cell = agg[agg["cell"] == cell]

        for d in ds_all:
            ref = baseline[baseline["d"] == d].sort_values("n")
            if not ref.empty:
                ax.plot(ref["n"], ref["probability"], ls="--", lw=0.8,
                        color=colors[d], alpha=0.45, zorder=1)

        for d in ds_all:
            s = sub_cell[sub_cell["d"] == d].sort_values("n")
            if s.empty:
                continue
            ax.errorbar(s["n"], s["probability"], yerr=s["se"],
                        fmt="o-", lw=1.0, color=colors[d], markersize=3.0,
                        markeredgecolor="black", markeredgewidth=0.25,
                        ecolor=colors[d], elinewidth=0.7, capsize=1.4,
                        zorder=3)

        density_inset(ax, dens[dens["cell"] == cell])

        ax.set_title(f"{DISPLAY[cell]}: {ENSEMBLE[cell]}", fontsize=TITLE_FS,
                     pad=4)
        ax.tick_params(labelsize=TICK_FS)
        ax.set_xticks(ns_all)
        ax.set_xlim(min(ns_all) - 0.3, max(ns_all) + 0.3)
        # Headroom above P_f = 1 reserved for the density inset, so it never
        # sits on top of the data.
        ax.set_ylim(-0.03, 1.32)
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
        ax.grid(alpha=0.22, lw=0.4)
        ax.set_box_aspect(1.0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

for j, lab in enumerate(COL_LABELS):
    axes[0, j].annotate(
        lab, xy=(0.5, 1.11), xycoords="axes fraction",
        ha="center", va="bottom", fontsize=LABEL_FS, fontweight="bold",
    )
for i, lab in enumerate(ROW_LABELS):
    axes[i, 0].annotate(
        lab, xy=(-0.33, 0.5), xycoords="axes fraction",
        ha="center", va="center", rotation=90, fontsize=LABEL_FS,
        fontweight="bold",
    )

for j in (0, 1):
    axes[1, j].set_xlabel(r"$n$", fontsize=LABEL_FS)
for i in (0, 1):
    axes[i, 0].set_ylabel(r"$P_f = \Pr(N_{R^+} \geq 1)$", fontsize=LABEL_FS)

handles = [Line2D([0], [0], marker="o", color=colors[d], lw=1.0,
                  markersize=3.0, markeredgecolor="black",
                  markeredgewidth=0.25, label=fr"$d = {d}$")
           for d in ds_all]
handles.append(Line2D([0], [0], ls="--", lw=0.8, color="0.45",
                      label="cell 1 baseline"))
handles.append(Line2D([0], [0], lw=1.4, color=DENS_COLOR,
                      label="inset: coefficient density"))
fig.legend(
    handles=handles, fontsize=LEGEND_FS, ncol=len(handles),
    loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.004),
)

fig.tight_layout(rect=(0.02, 0.025, 1.0, 0.965))
PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
fig.savefig(PNG, dpi=200, bbox_inches="tight")
print(f"wrote {PDF}")
print(f"wrote {PNG}")
for c in ("C1", "C2", "C3", "C4"):
    sub = agg[agg["cell"] == c]
    print(f"  {c}: {len(sub)} (n,d) cells, K_total = {int(sub['K'].sum())}")
