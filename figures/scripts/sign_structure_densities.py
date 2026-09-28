"""Coefficient densities for the four (mean x shape) cells of the R2.4 / R3.3
sign-structure design.

Panels are laid out as the 2x2 of the design table: rows are E[a] = 0 (top)
and E[a] != 0 (bottom); columns are symmetric (left) and asymmetric (right)
shape. Curve darkness encodes the sign-bias magnitude b; the b = 1 curve is
the extreme (bottom-right is then exactly the manuscript's `truncated`
ensemble). Every cell carries the same second moment E[a^2] = sigma^2, so the
grey dashed N(0, sigma^2) is a common reference in all four panels.

CSV in, PDF out: densities and moments come from
scripts/sign_structure_densities.jl.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "output" / "sign_structure_densities.csv"
PDF = REPO / "figures" / "pdfs" / "sign_structure_densities.pdf"
PNG = REPO / "figures" / "pdfs" / "sign_structure_densities.png"

# revtex4-2 prx,reprint: \columnwidth = 246 pt; this is a two-column figure.
WIDTH_IN = 7.0
HEIGHT_IN = 4.6
LABEL_FS = 8
TICK_FS = 7
TITLE_FS = 8
LEGEND_FS = 6.5

df = pd.read_csv(CSV)
b_values = sorted(df["b"].unique())
b_max = max(b_values)
sigma = float(df["sigma"].iloc[0])

# Panel grid mirrors the design table: (row, col) -> cell id. The id is the key
# into the CSV; DISPLAY is what the panel is labelled, so renaming the label
# never touches the join.
GRID = [["C1", "C4"], ["C3", "C2"]]
DISPLAY = {"C1": "1", "C2": "2", "C3": "3", "C4": "4"}
ROW_LABELS = [r"$E[a] = 0$", r"$E[a] \neq 0$"]
COL_LABELS = ["symmetric shape", "asymmetric shape"]

greys = plt.get_cmap("viridis")(np.linspace(0.75, 0.1, len(b_values)))

fig, axes = plt.subplots(
    2, 2, figsize=(WIDTH_IN, HEIGHT_IN), sharex=True, sharey=True
)

xs_ref = np.linspace(-4 * sigma, 4 * sigma, 401)
pdf_ref = np.exp(-(xs_ref**2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

for i, row in enumerate(GRID):
    for j, cell in enumerate(row):
        ax = axes[i, j]
        sub = df[df["cell"] == cell]

        ax.plot(xs_ref, pdf_ref, ls="--", lw=0.8, color="0.65", zorder=1)
        ax.axvline(0.0, lw=0.6, color="0.85", zorder=0)

        for k, b in enumerate(b_values):
            s = sub[sub["b"] == b].sort_values("x")
            extreme = b == b_max
            ax.plot(
                s["x"], s["pdf"],
                lw=1.6 if extreme else 0.9,
                color=greys[k],
                alpha=1.0 if extreme else 0.8,
                label=f"$b = {b:g}$",
                zorder=3 if extreme else 2,
            )
            if extreme:
                ax.axvline(
                    float(s["mean_an"].iloc[0]),
                    lw=0.9, ls=":", color=greys[k], zorder=2,
                )

        ensemble = sub["ensemble"].iloc[0]
        ax.set_title(f"{DISPLAY[cell]}: {ensemble}", fontsize=TITLE_FS, pad=4)
        ax.tick_params(labelsize=TICK_FS)
        ax.set_xlim(xs_ref[0], xs_ref[-1])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

for j, lab in enumerate(COL_LABELS):
    axes[0, j].annotate(
        lab, xy=(0.5, 1.22), xycoords="axes fraction",
        ha="center", va="bottom", fontsize=LABEL_FS, fontweight="bold",
    )
for i, lab in enumerate(ROW_LABELS):
    axes[i, 0].annotate(
        lab, xy=(-0.22, 0.5), xycoords="axes fraction",
        ha="center", va="center", rotation=90, fontsize=LABEL_FS,
        fontweight="bold",
    )

for j in (0, 1):
    axes[1, j].set_xlabel(r"coefficient $a$", fontsize=LABEL_FS)
for i in (0, 1):
    axes[i, 0].set_ylabel("density", fontsize=LABEL_FS)

handles, labels = axes[0, 0].get_legend_handles_labels()
handles.append(plt.Line2D([], [], ls="--", lw=0.8, color="0.65"))
labels.append(r"$N(0, \sigma^2)$")
fig.legend(
    handles, labels, fontsize=LEGEND_FS, ncol=len(labels),
    loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.01),
)

fig.tight_layout(rect=(0.02, 0.05, 1.0, 0.94))
PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
fig.savefig(PNG, dpi=200, bbox_inches="tight")
print(f"wrote {PDF}")
print(f"wrote {PNG}")
