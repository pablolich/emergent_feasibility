"""Multipanel P(feasibility) figure: one square panel per relaxation of the
KSS ensemble.

Panels (2x2):
    taylor   sparse
    uniform  truncated

Each panel plots P_f vs n; color encodes d; the dense KSS independent-root
approximation P_f ~= 1 - (1 - 1/2^n)^(d^(n/2)) is overlaid per d as a faint
dashed reference. The sparse panel additionally encodes the retention
probability p via marker-face alpha (lower p = more transparent).

The truncated panel is framed in red because the KSS dense pattern breaks
there (sign-restricted draws are not second-moment-equivalent to KSS).

Reads from output/prob_feasibility/{ensemble}_n<N>_d<D>_p<P>[_chunk<C>].csv,
pooled by summing K and n_feasible per cell. Writes
figures/pdfs/feasibility_relaxations_multipanel.pdf.
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size":         20,
    "axes.titlesize":    22,
    "axes.labelsize":    22,
    "xtick.labelsize":   20,
    "ytick.labelsize":   20,
    "legend.fontsize":   18,
    "legend.title_fontsize": 20,
})

REPO = Path(__file__).resolve().parents[2]
CELLS_DIR = REPO / "output" / "prob_feasibility"
PDF = REPO / "figures" / "pdfs" / "feasibility_relaxations_multipanel.pdf"

ENSEMBLES = ["taylor", "sparse", "uniform", "truncated"]
TITLES = {
    "taylor":    "Taylor variance",
    "sparse":    "Sparsity",
    "uniform":   "Uniform distribution",
    "truncated": "Sign-restricted (competitive)",
}

# taylor/kss cells omit the `_p<P>` segment; truncated/uniform/sparse include
# it (placeholder for the dense ensembles, real connectance for sparse).
CELL_RE = {
    e: re.compile(rf"^{e}_n(\d+)_d(\d+)(?:_p[0-9.]+)?(?:_chunk\d+)?\.csv$")
    for e in ENSEMBLES
}


def load(ensemble: str) -> pd.DataFrame:
    rx = CELL_RE[ensemble]
    files = [f for f in CELLS_DIR.glob(f"{ensemble}_*.csv") if rx.match(f.name)]
    if not files:
        raise SystemExit(f"no {ensemble}_*.csv files matched in {CELLS_DIR}")
    long = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = ["n", "d", "p"] if ensemble == "sparse" else ["n", "d"]
    agg = (long.groupby(keys)
                .agg(K=("K", "sum"), n_feasible=("n_feasible", "sum"))
                .reset_index())
    agg["probability"] = agg["n_feasible"] / agg["K"]
    agg["se"] = np.sqrt(agg["probability"] * (1 - agg["probability"]) / agg["K"])
    return agg


data = {e: load(e) for e in ENSEMBLES}

ds_all = sorted({d for df in data.values() for d in df["d"].unique()})
ns_all = sorted({n for df in data.values() for n in df["n"].unique()})
ps_sparse = sorted(data["sparse"]["p"].unique())

cmap = plt.get_cmap("viridis")
colors = {d: cmap((i + 0.5) / len(ds_all)) for i, d in enumerate(ds_all)}
alpha_of = lambda p: max(0.2, float(p))

fig, axes = plt.subplots(2, 2, figsize=(14.0, 14.0), constrained_layout=True)
panel_axes = dict(zip(ENSEMBLES, axes.flat))

n_dense = np.linspace(min(ns_all), max(ns_all), 200)

for ensemble, ax in panel_axes.items():
    df = data[ensemble]
    ds_here = sorted(df["d"].unique())

    for d in ds_here:
        pred = 1.0 - (1.0 - 1.0 / 2.0**n_dense) ** (d ** (n_dense / 2.0))
        ax.plot(n_dense, pred, color=colors[d], lw=1.0, ls="--", alpha=0.5,
                zorder=1)

    if ensemble == "sparse":
        for d in ds_here:
            for p in ps_sparse:
                sub = df[(df["d"] == d) & (df["p"] == p)].sort_values("n")
                if sub.empty:
                    continue
                ax.errorbar(sub["n"], sub["probability"], yerr=sub["se"],
                            fmt="o", color=colors[d], markersize=5,
                            markerfacecolor=(*colors[d][:3], alpha_of(p)),
                            markeredgecolor="black", markeredgewidth=0.3,
                            ecolor=colors[d], capsize=2, zorder=3)
    else:
        for d in ds_here:
            sub = df[df["d"] == d].sort_values("n")
            if sub.empty:
                continue
            ax.errorbar(sub["n"], sub["probability"], yerr=sub["se"],
                        fmt="o", color=colors[d], markersize=5,
                        markerfacecolor=colors[d],
                        markeredgecolor="black", markeredgewidth=0.3,
                        ecolor=colors[d], capsize=2, zorder=3)

    ax.set_title(TITLES[ensemble])
    ax.set_xticks(ns_all)
    ax.set_xlim(min(ns_all) - 0.3, max(ns_all) + 0.3)
    ax.set_ylim(0.0, 1.0)
    ax.set_box_aspect(1.0)
    ax.grid(alpha=0.25, lw=0.5)

# Red frame on the truncated panel: the KSS dense pattern is broken there.
ax_trunc = panel_axes["truncated"]
for spine in ax_trunc.spines.values():
    spine.set_edgecolor("red")
    spine.set_linewidth(2.0)

# Axis labels: outer only (matplotlib doesn't auto-hide tick labels with sharey
# disabled, so be explicit).
for ax in axes[-1, :]:
    ax.set_xlabel(r"$n$ (number of species)")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$P(\mathrm{feasibility}) = \Pr(N_{R^+} \geq 1)$")

# Shared legends (placed in the figure margin so panels stay square).
d_handles = [Line2D([0], [0], color=colors[d], lw=1.5, ls="--",
                    label=fr"$d = {d}$")
             for d in ds_all]
p_handles = [Line2D([0], [0], marker="o", color="0.3", lw=0,
                    markerfacecolor=(0.3, 0.3, 0.3, alpha_of(p)),
                    markeredgecolor="black", markeredgewidth=0.3,
                    markersize=7, label=fr"$p = {p:.2f}$")
             for p in ps_sparse]

fig.legend(handles=d_handles, frameon=False,
           loc="center left", bbox_to_anchor=(1.0, 0.72),
           title="dense approx.")
fig.legend(handles=p_handles, frameon=False,
           loc="center left", bbox_to_anchor=(1.0, 0.32),
           title="sparse retention $p$")

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
totals = {e: (len(df), int(df["K"].sum())) for e, df in data.items()}
print(f"wrote {PDF}")
for e, (cells, K) in totals.items():
    print(f"  {e:9s}  cells={cells:4d}  K_total={K}")
