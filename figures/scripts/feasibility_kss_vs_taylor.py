"""Render P(feasibility) vs n for KSS and Taylor ensembles, with the
independent-root approximation

    P_f ≈ 1 - (1 - 1/2^n) ** (d ** (n/2))

overlaid as lines per d. Scatter shows the Monte Carlo estimates from
output/prob_feasibility/{kss,taylor}_n<N>_d<D>[_chunk<C>].csv. Single-cell
files and chunk files for the same (ensemble, n, d) are independent runs
with distinct seeds — pooled here by summing K and n_feasible across all
matching files, then recomputing the Wald SE on the combined count.
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CELLS_DIR = REPO / "output" / "prob_feasibility"
PDF = REPO / "figures" / "pdfs" / "feasibility_kss_vs_taylor.pdf"

CELL_RE = re.compile(r"^(kss|taylor)_n(\d+)_d(\d+)(?:_chunk\d+)?\.csv$")

rows = [pd.read_csv(f) for f in CELLS_DIR.glob("*.csv") if CELL_RE.match(f.name)]
long = pd.concat(rows, ignore_index=True)

agg = (long.groupby(["ensemble", "n", "d"])
            .agg(K=("K", "sum"), n_feasible=("n_feasible", "sum"))
            .reset_index())
agg["probability"] = agg["n_feasible"] / agg["K"]
agg["se"] = np.sqrt(agg["probability"] * (1 - agg["probability"]) / agg["K"])

wide = agg.pivot_table(index=["n", "d"], columns="ensemble",
                       values=["probability", "se", "K"])
wide.columns = [f"{a}_{b}" for a, b in wide.columns]
wide = wide.reset_index().sort_values(["d", "n"])

ds = sorted(wide["d"].unique())
ns_all = sorted(wide["n"].unique())

cmap = plt.get_cmap("viridis")
colors = {d: cmap((i + 0.5) / len(ds)) for i, d in enumerate(ds)}

fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)

n_dense = np.linspace(min(ns_all), max(ns_all), 200)
for d in ds:
    pred = 1.0 - (1.0 - 1.0 / 2.0**n_dense) ** (d ** (n_dense / 2.0))
    ax.plot(n_dense, pred, color=colors[d], lw=1.5, zorder=1,
            label=fr"$d = {d}$ approx.")

    sub = wide[wide["d"] == d].sort_values("n")
    ax.errorbar(sub["n"], sub["probability_kss"], yerr=sub["se_kss"],
                fmt="o", color=colors[d], markersize=6,
                markerfacecolor=colors[d], markeredgecolor="black",
                markeredgewidth=0.5, capsize=2, zorder=3,
                label=fr"$d = {d}$ KSS" if d == ds[0] else None)
    ax.errorbar(sub["n"], sub["probability_taylor"], yerr=sub["se_taylor"],
                fmt="s", color=colors[d], markersize=6,
                markerfacecolor="white", markeredgecolor=colors[d],
                markeredgewidth=1.2, capsize=2, zorder=3,
                label=fr"$d = {d}$ Taylor" if d == ds[0] else None)

handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels, frameon=False, fontsize=9, loc="upper right",
          ncol=2)

ax.set_xlabel(r"$n$ (number of species)")
ax.set_ylabel(r"$P(\mathrm{feasibility}) = \Pr(N_{R^+} \geq 1)$")
ax.set_xticks(ns_all)
ax.set_ylim(0.0, 1.0)
ax.grid(alpha=0.25, lw=0.5)

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
print(f"wrote {PDF}  (files: {len(long)}, cells: {len(wide)})")
