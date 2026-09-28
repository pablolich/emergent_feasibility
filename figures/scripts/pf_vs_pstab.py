"""Feasibility vs. stable feasibility -- R3.1.

One panel per degree d; within a panel, both curves come from the SAME trials,
so the gap between them is paired:

    P_f     = fraction of communities with at least one feasible equilibrium
    P_stab  = fraction with at least one feasible equilibrium that is also
              locally stable (max Re eig of M = diag(x*) J < 0)

The CSV also carries Pf_sweep, P_f from the published feasibility sweep
(independent seeds, K = 1000). It is a check that these cells sit on the same
ensemble -- reported on the console by scripts/pf_vs_pstab.jl, not plotted.

Cells with no stable equilibrium in any trial carry a rule-of-3 upper bound
(3/K) drawn as a downward arrow instead of a point at zero.

CSV in, PDF out: reads output/pf_vs_pstab.csv (scripts/pf_vs_pstab.jl).
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "output" / "pf_vs_pstab.csv"
PDF = REPO / "figures" / "pdfs" / "pf_vs_pstab.pdf"
PNG = REPO / "figures" / "pdfs" / "pf_vs_pstab.png"

WIDTH_IN = 9.6
HEIGHT_IN = 2.5
LABEL_FS = 11.5
TICK_FS = 9.5
TITLE_FS = 11.5
LEGEND_FS = 9.5

# Okabe-Ito.
C_FEAS = "#0173B2"
C_STAB = "#D55E00"
YMIN = 1e-3

if not CSV.exists():
    raise SystemExit(
        f"missing {CSV} -- run: julia --project=. scripts/pf_vs_pstab.jl")
tab = pd.read_csv(CSV)

ds = sorted(tab["d"].unique())
ns = sorted(tab["n"].unique())

fig, axes = plt.subplots(1, len(ds), figsize=(WIDTH_IN, HEIGHT_IN),
                         sharex=True, sharey=True)
axes = np.atleast_1d(axes)

for j, d in enumerate(ds):
    ax = axes[j]
    cell = tab[tab["d"] == d].sort_values("n")

    ax.errorbar(cell["n"], cell["Pf"], yerr=cell["se_Pf"], color=C_FEAS,
                lw=1.0, marker="o", markersize=3.0, markeredgecolor="white",
                markeredgewidth=0.3, elinewidth=0.7, capsize=1.4, zorder=3)

    seen = cell[cell["Pstab"] > 0]
    ax.errorbar(seen["n"], seen["Pstab"], yerr=seen["se_Pstab"], color=C_STAB,
                lw=1.0, marker="s", markersize=3.0, markeredgecolor="white",
                markeredgewidth=0.3, elinewidth=0.7, capsize=1.4, zorder=3)

    # Zero stable equilibria observed: only the rule-of-3 bound is honest.
    bound = cell[cell["Pstab"] == 0]
    if len(bound):
        ax.plot(bound["n"], bound["Pstab_upper"], ls="none", marker="v",
                markersize=3.4, color=C_STAB, zorder=3)

    ax.set_yscale("log")
    ax.set_ylim(YMIN, 1.6)
    ax.set_xticks(ns)
    ax.set_title(fr"$d = {d}$", fontsize=TITLE_FS, pad=4)
    ax.tick_params(labelsize=TICK_FS)
    ax.set_xlabel(r"$n$", fontsize=LABEL_FS)
    if j == 0:
        ax.set_ylabel("probability", fontsize=LABEL_FS)

handles = [
    Line2D([0], [0], color=C_FEAS, lw=1.2, marker="o", markersize=3.0,
           label=r"$P_f$  (feasible)"),
    Line2D([0], [0], color=C_STAB, lw=1.2, marker="s", markersize=3.0,
           label=r"$P_{\mathrm{stab}}$  (feasible & stable)"),
]

fig.tight_layout(pad=0.4, w_pad=0.6, rect=(0.0, 0.10, 1.0, 1.0))
# One legend under the row: a per-panel legend lands on top of the curves it
# explains.
fig.legend(handles=handles, fontsize=LEGEND_FS, loc="lower center", ncol=2,
           frameon=False, handlelength=1.6, columnspacing=1.8,
           borderpad=0.2, handletextpad=0.5, bbox_to_anchor=(0.5, -0.01))

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
fig.savefig(PNG, dpi=200, bbox_inches="tight")
print(f"wrote {PDF}")
print(f"wrote {PNG}")
for d in ds:
    cell = tab[tab["d"] == d].sort_values("n")
    trend = "  ".join(f"n{int(r.n)}: {r.Pf:.3f}/{r.Pstab:.4f}"
                      for r in cell.itertuples())
    print(f"  d={d}  P_f/P_stab   {trend}")
