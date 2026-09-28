"""Two-panel companion to the emergent-feasibility figure.

(a) Observed vs predicted P_f scatter for the five relaxations that keep the
    transition: Taylor, sparse, uniform, positive growth rates with symmetric
    interactions (r_i > 0), and interactions folded onto one sign but
    recentred at zero (skewed). "Predicted" is the KSS independence
    approximation P_f ≈ 1 - (1 - 1/2^n)^(d^(n/2)); "observed" is the
    homotopy-continuation Monte Carlo estimate from
    output/prob_feasibility.csv. Fill color encodes n; marker shape encodes
    ensemble; sparse markers fade toward white as p decreases.

(b) Monte Carlo P_f vs n for the truncated (sign-restricted) ensemble,
    with the dense KSS approximation overlaid as dashed reference per d.
    The markers sit well below the dashed curves: emergent feasibility
    fails once sign symmetry is broken.

Sized to revtex4-2 columnwidth using the same conventions as
scripts/make_emergent_feasibility_figure.py (the figure-1 source).
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable

REPO = Path(__file__).resolve().parents[2]
CSV_MERGED = REPO / "output" / "prob_feasibility.csv"
CELLS_DIR = REPO / "output" / "prob_feasibility"
PDF = REPO / "figures" / "pdfs" / "obs_vs_pred_and_truncated.pdf"
PNG = REPO / "figures" / "pdfs" / "obs_vs_pred_and_truncated.png"

# revtex4-2 prx,reprint: \columnwidth = 246 pt = 3.404 in, body text = 10 pt.
COLUMN_WIDTH_IN = 3.404
LABEL_FS = 10 / 1.5 * 1.2
TICK_FS = 8 / 1.5 * 1.2
SUBFIG_FS = 11 / 1.5 * 1.2
LEGEND_FS = TICK_FS

# --- Panel A data ---------------------------------------------------------
df = pd.read_csv(CSV_MERGED)
df["predicted"] = 1.0 - (1.0 - 1.0 / 2.0 ** df["n"]) ** (df["d"] ** (df["n"] / 2.0))

taylor = df[df["ensemble"] == "taylor"].copy()
sparse = df[(df["ensemble"] == "sparse") & df["p"].isin([0.1, 0.8])].copy()
uniform = df[df["ensemble"] == "uniform"].copy()

# Sign-structure relaxations that KEEP the transition (R2.4 / R3.3). Both live
# in the shared `signed` ensemble, so each is selected on its knob columns:
#   growth : positive growth rates, symmetric interactions   (bg=1, bi=0)
#   skew   : interactions folded onto one sign but recentred at zero and
#            rescaled back onto E[a^2] = sigma^2               (quartet cell C4)
signed = df[df["ensemble"] == "signed"].copy()
signed["mu_inter"] = signed["mu_inter"].fillna(0.0)
growth = signed[(signed["b_growth"] == 1.0) & (signed["b_inter"] == 0.0) &
                (signed["mu_inter"] == 0.0)].copy()
skew = signed[(signed["b_inter"] == -1.0) & (signed["mu_inter"] > 0.5)].copy()

ns = sorted(set(taylor["n"]) | set(sparse["n"]) | set(uniform["n"])
            | set(growth["n"]) | set(skew["n"]))
n_min, n_max = int(min(ns)), int(max(ns))
p_vals = sorted(sparse["p"].unique())

CMAP_N = plt.get_cmap("cividis")
n_norm = Normalize(vmin=n_min, vmax=n_max)


def n_color(n):
    return CMAP_N(n_norm(n))


def fade_to_white(rgba, weight):
    r, g, b = to_rgb(rgba)
    return (1 - weight) + weight * np.array([r, g, b])


ENSEMBLE_EDGE = {
    "taylor":  "#E41A1C",
    "sparse":  "#4DAF4A",
    "uniform": "#377EB8",
    "growth":  "#FF7F00",
    "skew":    "#984EA3",
}
EDGE_LW = 0.3

P_W_LO, P_W_HI = 0.35, 1.0
p_norm = Normalize(vmin=min(p_vals), vmax=max(p_vals))


def sparse_color(n, p):
    weight = P_W_LO + (P_W_HI - P_W_LO) * p_norm(p)
    return (*fade_to_white(n_color(n), weight), 1.0)


# --- Panel B data ---------------------------------------------------------
CELL_RE = re.compile(r"^truncated_n(\d+)_d(\d+)_p[0-9.]+(?:_chunk\d+)?\.csv$")
rows = [pd.read_csv(f) for f in CELLS_DIR.glob("truncated_*.csv")
        if CELL_RE.match(f.name)]
if not rows:
    raise SystemExit(f"no truncated_*.csv files matched in {CELLS_DIR}")
trunc = pd.concat(rows, ignore_index=True)
trunc_agg = (trunc.groupby(["n", "d"])
                  .agg(K=("K", "sum"), n_feasible=("n_feasible", "sum"))
                  .reset_index())
trunc_agg["probability"] = trunc_agg["n_feasible"] / trunc_agg["K"]
trunc_agg["se"] = np.sqrt(trunc_agg["probability"] *
                          (1 - trunc_agg["probability"]) / trunc_agg["K"])

D_VALUES = sorted(int(d) for d in trunc_agg["d"].unique())
NS_TRUNC = sorted(int(n) for n in trunc_agg["n"].unique())
N_MIN_T, N_MAX_T = float(min(NS_TRUNC)), float(max(NS_TRUNC))

CURVE_CMAP = plt.get_cmap("Greys_r")
D_COLORS = {d: CURVE_CMAP(0.15 + 0.60 * i / max(len(D_VALUES) - 1, 1))
            for i, d in enumerate(D_VALUES)}


def pfeas_kss(n, d):
    return 1.0 - (1.0 - 1.0 / 2.0 ** n) ** (d ** (n / 2.0))


# --- Figure layout (mirrors make_emergent_feasibility_figure.py) ----------
plt.rcParams["font.family"] = "DejaVu Sans"
fig_h = COLUMN_WIDTH_IN * 8.1 / 14.4
fig, (axA, axB) = plt.subplots(
    1, 2, figsize=(COLUMN_WIDTH_IN, fig_h), constrained_layout=True,
    gridspec_kw={"wspace": 0.04},
)
fig.set_constrained_layout_pads(w_pad=0.0, h_pad=0.0, wspace=0.0, hspace=0.0)
caxA = make_axes_locatable(axA).append_axes("right", size="4%", pad=0.05)
caxB = make_axes_locatable(axB).append_axes("right", size="4%", pad=0.05)


# --- Panel A draw ---------------------------------------------------------
MARKER_S = 9.0 * 1.3**2

axA.plot([0, 1], [0, 1], color="black", lw=0.7, ls="--", zorder=100)

# Draw lowest n first, highest n on top: zorder rises with n across all
# ensembles, so the high-n markers (brightest cividis) sit in front.
Z_BASE = 10
for n_val in ns:
    z = Z_BASE + int(n_val)
    sub_t = taylor[taylor["n"] == n_val]
    if not sub_t.empty:
        axA.scatter(sub_t["probability"], sub_t["predicted"],
                    marker="X", s=MARKER_S,
                    c=[n_color(n_val)] * len(sub_t),
                    edgecolors=ENSEMBLE_EDGE["taylor"], linewidths=EDGE_LW,
                    zorder=z)
    sub_s = sparse[sparse["n"] == n_val]
    if not sub_s.empty:
        axA.scatter(sub_s["probability"], sub_s["predicted"],
                    marker="^", s=MARKER_S,
                    c=[sparse_color(n_val, p) for p in sub_s["p"]],
                    edgecolors=ENSEMBLE_EDGE["sparse"], linewidths=EDGE_LW,
                    zorder=z)
    sub_u = uniform[uniform["n"] == n_val]
    if not sub_u.empty:
        axA.scatter(sub_u["probability"], sub_u["predicted"],
                    marker="*", s=MARKER_S * 1.6,
                    c=[n_color(n_val)] * len(sub_u),
                    edgecolors=ENSEMBLE_EDGE["uniform"], linewidths=EDGE_LW,
                    zorder=z)
    sub_g = growth[growth["n"] == n_val]
    if not sub_g.empty:
        axA.scatter(sub_g["probability"], sub_g["predicted"],
                    marker="s", s=MARKER_S * 0.8,
                    c=[n_color(n_val)] * len(sub_g),
                    edgecolors=ENSEMBLE_EDGE["growth"], linewidths=EDGE_LW,
                    zorder=z)
    sub_k = skew[skew["n"] == n_val]
    if not sub_k.empty:
        axA.scatter(sub_k["probability"], sub_k["predicted"],
                    marker="o", s=MARKER_S * 0.85,
                    c=[n_color(n_val)] * len(sub_k),
                    edgecolors=ENSEMBLE_EDGE["skew"], linewidths=EDGE_LW,
                    zorder=z)

axA.set_xlim(0.0, 1.0)
axA.set_ylim(0.0, 1.0)
axA.set_xticks([0.0, 0.5, 1.0])
axA.set_yticks([0.0, 0.5, 1.0])
axA.set_xlabel(r"Observed $P_f$", fontsize=LABEL_FS, labelpad=1)
axA.set_ylabel(r"Predicted $P_f$", fontsize=LABEL_FS, labelpad=1)
axA.tick_params(labelsize=TICK_FS, pad=1)
axA.set_box_aspect(1.0)
axA.text(0.0, 1.0, "a", transform=axA.transAxes,
         fontsize=SUBFIG_FS, fontweight="bold", va="bottom", ha="left")

n_levels = list(range(n_min, n_max + 1))
discrete_cmap_n = ListedColormap([n_color(n) for n in n_levels])
boundsA = [n - 0.5 for n in n_levels] + [n_levels[-1] + 0.5]
discrete_norm_n = BoundaryNorm(boundsA, discrete_cmap_n.N)
smA = ScalarMappable(norm=discrete_norm_n, cmap=discrete_cmap_n)
smA.set_array([])
cbA = fig.colorbar(smA, cax=caxA, ticks=[n_min, n_max],
                   boundaries=boundsA, spacing="uniform")
caxA.set_title(r"$n$", fontsize=LABEL_FS, pad=2)
cbA.ax.tick_params(labelsize=TICK_FS, pad=1)

ref_color = n_color(ns[len(ns) // 2])
# scatter s is area (pt^2); Line2D markersize is linear (pt). Match via sqrt.
LEG_MS = np.sqrt(MARKER_S)
LEG_MS_STAR = np.sqrt(MARKER_S * 1.6)
shape_handles = [
    Line2D([0], [0], marker="X", color="none",
           markerfacecolor=ref_color, markeredgecolor=ENSEMBLE_EDGE["taylor"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS, label="Taylor"),
    Line2D([0], [0], marker="^", color="none",
           markerfacecolor=ref_color, markeredgecolor=ENSEMBLE_EDGE["sparse"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS, label="sparse"),
    Line2D([0], [0], marker="*", color="none",
           markerfacecolor=ref_color, markeredgecolor=ENSEMBLE_EDGE["uniform"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS_STAR, label="uniform"),
    Line2D([0], [0], marker="s", color="none",
           markerfacecolor=ref_color, markeredgecolor=ENSEMBLE_EDGE["growth"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS * 0.9,
           label=r"$r_i > 0$"),
    Line2D([0], [0], marker="o", color="none",
           markerfacecolor=ref_color, markeredgecolor=ENSEMBLE_EDGE["skew"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS * 0.92,
           label="skewed"),
]
leg_shape = axA.legend(handles=shape_handles, frameon=False,
                       fontsize=LEGEND_FS, loc="lower right",
                       handlelength=1.0, handletextpad=0.25,
                       borderpad=0.15, labelspacing=0.15)
axA.add_artist(leg_shape)

p_handles = [
    Line2D([0], [0], marker="^", color="none",
           markerfacecolor=(*fade_to_white(
               ref_color,
               P_W_LO + (P_W_HI - P_W_LO) * p_norm(p)), 1.0),
           markeredgecolor=ENSEMBLE_EDGE["sparse"],
           markeredgewidth=EDGE_LW, markersize=LEG_MS,
           label=fr"$s={p:g}$")
    for p in p_vals
]
axA.legend(handles=p_handles, frameon=False, fontsize=LEGEND_FS,
           loc="upper left", handlelength=1.0, handletextpad=0.25,
           borderpad=0.15, labelspacing=0.15,
           title="sparsity", title_fontsize=LEGEND_FS)


# --- Panel B draw ---------------------------------------------------------
n_dense = np.linspace(N_MIN_T, N_MAX_T, 200)
for d in D_VALUES:
    axB.plot(n_dense, pfeas_kss(n_dense, d), color=D_COLORS[d],
             lw=0.8, ls="--", alpha=0.7, zorder=1)
    sub = trunc_agg[trunc_agg["d"] == d].sort_values("n")
    if sub.empty:
        continue
    axB.errorbar(sub["n"], sub["probability"], yerr=sub["se"],
                 fmt="o", color=D_COLORS[d], markersize=2.5 * 1.3,
                 markerfacecolor=D_COLORS[d],
                 markeredgecolor="black", markeredgewidth=0.3,
                 ecolor=D_COLORS[d], capsize=1.0, elinewidth=0.5,
                 zorder=3)

axB.set_xlim(N_MIN_T - 0.25, N_MAX_T + 0.25)
axB.set_xticks(NS_TRUNC)
axB.set_ylim(-0.04, 1.04)
axB.set_yticks([0.0, 0.5, 1.0])
axB.set_xlabel(r"Diversity, $n$", fontsize=LABEL_FS, labelpad=1)
axB.set_ylabel(r"$P_f$", fontsize=LABEL_FS, labelpad=1)
axB.tick_params(labelsize=TICK_FS, pad=1)
axB.set_box_aspect(1.0)
axB.text(0.0, 1.0, "b", transform=axB.transAxes,
         fontsize=SUBFIG_FS, fontweight="bold", va="bottom", ha="left")

boundsB = np.arange(D_VALUES[0] - 0.5, D_VALUES[-1] + 1.0, 1.0)
discrete_cmap_d = ListedColormap([D_COLORS[d] for d in D_VALUES])
discrete_norm_d = BoundaryNorm(boundsB, discrete_cmap_d.N)
smB = ScalarMappable(cmap=discrete_cmap_d, norm=discrete_norm_d)
smB.set_array([])
cbB = fig.colorbar(smB, cax=caxB, ticks=[D_VALUES[0], D_VALUES[-1]],
                   boundaries=boundsB, spacing="proportional")
caxB.set_title(r"$d$", fontsize=LABEL_FS, pad=2)
cbB.ax.tick_params(labelsize=TICK_FS, pad=1)


# --- Save (lock colorbars to data-box height like figure 1) ---------------
def _fit_cax_within_panel(ax_, cax_):
    ap = ax_.get_position()
    cp = cax_.get_position()
    cax_.set_axes_locator(None)
    cax_.set_position([cp.x0, ap.y0, cp.width, ap.height])
    cax_.set_in_layout(False)


PDF.parent.mkdir(parents=True, exist_ok=True)
fig.canvas.draw()
fig.set_layout_engine("none")
_fit_cax_within_panel(axA, caxA)
_fit_cax_within_panel(axB, caxB)
fig.canvas.draw()
fig.savefig(PDF, bbox_inches="tight", pad_inches=0.0)
fig.savefig(PNG, dpi=300, bbox_inches="tight", pad_inches=0.0)
print(f"wrote {PDF}")
print(f"wrote {PNG}")
print(f"  obs_vs_pred rows: taylor={len(taylor)} sparse={len(sparse)} "
      f"uniform={len(uniform)} growth={len(growth)} skew={len(skew)}")
print(f"  truncated cells: {len(trunc_agg)} (n={NS_TRUNC}, d={D_VALUES})")
