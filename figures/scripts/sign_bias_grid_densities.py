"""Coefficient densities across the (b_growth, b_inter) corner grid of the
R2.4 disentangling experiment.

One panel per ensemble in the 3x3 grid: b_growth increases left to right,
b_inter increases bottom to top, so the four corners are the ensembles that
carry the argument -- (0,0) Taylor/KSS at bottom left, (1,1) `truncated` at
top right, and the two single-ingredient corners off-diagonal. Within a panel
the growth term (|l| = 0, biased positive) and the interaction terms
(|l| >= 1, biased negative) are drawn separately; grey dashed is the common
N(0, sigma^2) reference, which every cell matches on second moment.

CSV in, PDF out: densities and corner labels come from
scripts/sign_bias_grid_densities.jl.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "output" / "sign_bias_grid_densities.csv"
PDF = REPO / "figures" / "pdfs" / "sign_bias_grid_densities.pdf"
PNG = REPO / "figures" / "pdfs" / "sign_bias_grid_densities.png"

WIDTH_IN = 7.0
HEIGHT_IN = 5.7
LABEL_FS = 8
TICK_FS = 6.5
TITLE_FS = 7.5
CORNER_FS = 7
LEGEND_FS = 7

COLORS = {"growth": "#c0392b", "interaction": "#2471a3"}
PRETTY = {"growth": r"growth  $|l|=0$", "interaction": r"interaction  $|l|\geq 1$"}

df = pd.read_csv(CSV).fillna({"corner": ""})
sigma = float(df["sigma"].iloc[0])
bg_values = sorted(df["b_growth"].unique())              # left to right
bi_values = sorted(df["b_inter"].unique(), reverse=True)  # top to bottom

xs_ref = np.linspace(-4 * sigma, 4 * sigma, 401)
pdf_ref = np.exp(-(xs_ref**2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

fig, axes = plt.subplots(
    len(bi_values), len(bg_values),
    figsize=(WIDTH_IN, HEIGHT_IN), sharex=True, sharey=True,
)

for i, bi in enumerate(bi_values):
    for j, bg in enumerate(bg_values):
        ax = axes[i, j]
        cell = df[(df["b_growth"] == bg) & (df["b_inter"] == bi)]

        ax.plot(xs_ref, pdf_ref, ls="--", lw=0.8, color="0.7", zorder=1)
        ax.axvline(0.0, lw=0.6, color="0.88", zorder=0)

        # Growth sits under interaction with a wider stroke, so the two
        # stay distinguishable where they coincide (b_g = b_i).
        for term, sub in cell.groupby("term"):
            sub = sub.sort_values("x")
            wide = term == "growth"
            ax.plot(
                sub["x"], sub["pdf"], lw=2.6 if wide else 1.4,
                color=COLORS[term], label=PRETTY[term],
                zorder=2.5 if wide else 3,
            )
            ax.axvline(
                float(sub["mean_an"].iloc[0]),
                lw=0.9, ls=":", color=COLORS[term], zorder=2.2,
            )

        label = cell["corner"].iloc[0]
        if label:
            ax.set_facecolor("#f4f1ea")
            ax.annotate(
                label, xy=(0.5, 0.93), xycoords="axes fraction",
                ha="center", va="top", fontsize=CORNER_FS, fontweight="bold",
            )

        ax.set_title(
            rf"$b_g = {bg:g}$,  $b_i = {bi:g}$", fontsize=TITLE_FS, pad=3
        )
        ax.tick_params(labelsize=TICK_FS)
        ax.set_xlim(xs_ref[0], xs_ref[-1])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

for j in range(len(bg_values)):
    axes[-1, j].set_xlabel(r"coefficient $a$", fontsize=LABEL_FS)
for i in range(len(bi_values)):
    axes[i, 0].set_ylabel("density", fontsize=LABEL_FS)

# Axis-direction labels as free text: tight_layout ignores fig.text, so the
# reserved rect below is the only thing setting the bottom margin.
fig.tight_layout(rect=(0.055, 0.085, 1.0, 1.0))

fig.text(
    0.53, 0.046, r"growth-rate sign bias  $b_g$  $\longrightarrow$",
    ha="center", va="center", fontsize=LABEL_FS, fontweight="bold",
)
fig.text(
    0.013, 0.57, r"interaction sign bias  $b_i$  $\longrightarrow$",
    ha="center", va="center", rotation=90, fontsize=LABEL_FS,
    fontweight="bold",
)

handles, labels = axes[0, 0].get_legend_handles_labels()
handles.append(plt.Line2D([], [], ls="--", lw=0.8, color="0.7"))
labels.append(r"$N(0, \sigma^2)$")
fig.legend(
    handles, labels, fontsize=LEGEND_FS, ncol=len(labels),
    loc="lower center", frameon=False, bbox_to_anchor=(0.53, -0.004),
)

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF)
fig.savefig(PNG, dpi=200)
print(f"wrote {PDF}")
print(f"wrote {PNG}")
