"""Render Var[T_{i j_1 ... j_p}] heatmaps for KSS and Taylor ensembles.

Reads output/variance_structure.csv (produced by scripts/variance_structure.jl)
and writes figures/pdfs/variance_structure.pdf.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "output" / "variance_structure.csv"
PDF = REPO / "figures" / "pdfs" / "variance_structure.pdf"

df = pd.read_csv(CSV)
ps = sorted(df["p"].unique())
ds = sorted(df["d"].unique())
y_labels = [d + 1 for d in ds]  # SI convention: y-axis is interaction order d+1

kss = df.pivot(index="d", columns="p", values="var_kss").to_numpy()
taylor = df.pivot(index="d", columns="p", values="var_taylor").to_numpy()

extent = [min(ps) - 0.5, max(ps) + 0.5, y_labels[0] - 0.5, y_labels[-1] + 0.5]

cmap = plt.get_cmap("Spectral_r").copy()
cmap.set_bad(color="white")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

im0 = axes[0].imshow(
    np.ma.masked_invalid(kss),
    origin="lower", aspect="auto", extent=extent, cmap=cmap,
)
axes[0].set_title("KSS (multinomial)")
fig.colorbar(im0, ax=axes[0], label=r"$\mathrm{Var}[T_{ij_1\dots j_p}]$")

tay = np.ma.masked_invalid(taylor)
tay = np.ma.masked_where(tay <= 0, tay)
im1 = axes[1].imshow(
    tay,
    origin="lower", aspect="auto", extent=extent, cmap=cmap,
    norm=LogNorm(vmin=float(tay.min()), vmax=float(tay.max())),
)
axes[1].set_title("Taylor (rate = 1)")
fig.colorbar(im1, ax=axes[1], label=r"$\mathrm{Var}[T_{ij_1\dots j_p}]$")

for ax in axes:
    ax.set_xticks(ps)
    ax.set_yticks(y_labels)
    ax.set_xlabel(r"Coefficient order $p$")
    ax.set_ylabel(r"Interaction order $d+1$")

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
print(f"wrote {PDF}")
