"""Render P(feasibility) vs n for the uniform-coefficient ensemble
(Taylor base with each coefficient drawn from U(−√(3σ²), +√(3σ²))
instead of N(0, σ²); second-moment-equivalent to Taylor by construction),
with the dense independent-root approximation

    P_f ≈ 1 - (1 - 1/2^n) ** (d ** (n/2))

overlaid as faint dashed reference lines per d. Color encodes d. Scatter
draws from output/prob_feasibility/uniform_n<N>_d<D>_p<P>[_chunk<C>].csv
(uniform is dense — `p` is a placeholder, ignored by the ensemble),
pooled by summing K and n_feasible across all matching files for each
(n, d) cell.
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CELLS_DIR = REPO / "output" / "prob_feasibility"
PDF = REPO / "figures" / "pdfs" / "feasibility_uniform.pdf"

CELL_RE = re.compile(r"^uniform_n(\d+)_d(\d+)_p[0-9.]+(?:_chunk\d+)?\.csv$")

rows = [pd.read_csv(f) for f in CELLS_DIR.glob("uniform_*.csv") if CELL_RE.match(f.name)]
if not rows:
    raise SystemExit(f"no uniform_*.csv files matched in {CELLS_DIR}")
long = pd.concat(rows, ignore_index=True)

agg = (long.groupby(["n", "d"])
            .agg(K=("K", "sum"), n_feasible=("n_feasible", "sum"))
            .reset_index())
agg["probability"] = agg["n_feasible"] / agg["K"]
agg["se"] = np.sqrt(agg["probability"] * (1 - agg["probability"]) / agg["K"])

ds = sorted(agg["d"].unique())
ns_all = sorted(agg["n"].unique())

cmap = plt.get_cmap("viridis")
colors = {d: cmap((i + 0.5) / len(ds)) for i, d in enumerate(ds)}

fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)

n_dense = np.linspace(min(ns_all), max(ns_all), 200)
for d in ds:
    pred = 1.0 - (1.0 - 1.0 / 2.0**n_dense) ** (d ** (n_dense / 2.0))
    ax.plot(n_dense, pred, color=colors[d], lw=1.0, ls="--", alpha=0.5,
            zorder=1)

    sub = agg[agg["d"] == d].sort_values("n")
    if sub.empty:
        continue
    ax.errorbar(sub["n"], sub["probability"], yerr=sub["se"],
                fmt="o", color=colors[d], markersize=6,
                markerfacecolor=colors[d],
                markeredgecolor="black", markeredgewidth=0.4,
                ecolor=colors[d], capsize=2, zorder=3)

d_handles = [Line2D([0], [0], color=colors[d], lw=1.5, ls="--",
                    label=fr"$d = {d}$")
             for d in ds]
ax.legend(handles=d_handles, frameon=False, fontsize=9,
          loc="upper right", title="dense approx.")

ax.set_xlabel(r"$n$ (number of species)")
ax.set_ylabel(r"$P(\mathrm{feasibility}) = \Pr(N_{R^+} \geq 1)$")
ax.set_xticks(ns_all)
ax.set_ylim(0.0, 1.0)
ax.grid(alpha=0.25, lw=0.5)

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
print(f"wrote {PDF}  (files: {len(long)}, cells: {len(agg)})")
