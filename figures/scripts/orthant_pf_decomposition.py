"""Where the closed-form P_f goes wrong -- deliverable T1.

The paper's feasibility formula stacks three separate steps on top of the truth,
and this figure separates them. All four quantities come from the SAME trials:

    Pf_emp        = mean_k 1[N_+ >= 1]                    truth
    Pf_indep      = 1 - mean_k (1 - 2^-n)^{N_R(k)}        + independence (B)
    Pf_paper_emp  = 1 - (1 - 2^-n)^{mean_k N_R(k)}        + Jensen
    Pf_paper      = 1 - (1 - 2^-n)^{sqrt(d)^n}            + the closed form

so the consecutive gaps are the three error terms, and they sum to the whole
discrepancy Pf_emp - Pf_paper:

    err_indep  = Pf_emp - Pf_indep             independence (assumption B)
    err_jensen = Pf_indep - Pf_paper_emp       SIGNED <= 0: a^t is convex in t,
                                               so the paper's form overestimates
    err_closed = Pf_paper_emp - Pf_paper       closed form + path loss; doubles
                                               as a check on E[N_R] = sqrt(d)^n

Two rows: the ladder of the four levels, then the signed decomposition of the
gap between its top and bottom rung. Bar colours match the ladder level each
error descends to, so a tall blue bar and a wide black-to-blue gap in the panel
above are the same number.

KSS only. The sign-restricted arm -- where assumption A fails outright and the
independence term alone carries most of a unit of probability -- is not shown
here; P1 still carries it.

CSV in, PDF out: reads output/orthant_stats.csv (scripts/merge_orthant_stats.jl).
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "output" / "orthant_stats.csv"
PDF = REPO / "figures" / "pdfs" / "orthant_pf_decomposition.pdf"
PNG = REPO / "figures" / "pdfs" / "orthant_pf_decomposition.png"

WIDTH_IN = 7.6
HEIGHT_IN = 4.2
LABEL_FS = 8
TICK_FS = 6.5
TITLE_FS = 8
LEGEND_FS = 6.5

ENSEMBLES = [("kss", "KSS")]

# Okabe-Ito. Each error is drawn in the colour of the ladder level it descends
# to, so the bar and the gap above it are visibly the same quantity.
TRUTH = "#000000"
LADDER = [
    ("Pf_emp", TRUTH, "-", r"$P_f$ measured"),
    ("Pf_indep", "#0173B2", "-", r"$+$ independence"),
    ("Pf_paper_emp", "#DE8F05", "-", r"$+$ Jensen"),
    ("Pf_paper", "#029E73", "--", r"$+$ closed form"),
]
ERRORS = [
    ("err_indep", "#0173B2", "independence"),
    ("err_jensen", "#DE8F05", "Jensen"),
    ("err_closed", "#029E73", "closed form"),
]

if not CSV.exists():
    raise SystemExit(
        f"missing {CSV} -- run: julia --project=. scripts/merge_orthant_stats.jl")
stats = pd.read_csv(CSV)

ns = sorted(stats["n"].unique())
ds = sorted(stats["d"].unique())

fig, axes = plt.subplots(2 * len(ENSEMBLES), len(ds),
                         figsize=(WIDTH_IN, HEIGHT_IN),
                         sharex=True, sharey="row")

for e, (ens, ens_label) in enumerate(ENSEMBLES):
    for j, d in enumerate(ds):
        cell = stats[(stats["ensemble"] == ens) & (stats["d"] == d)].sort_values("n")

        # --- the ladder -------------------------------------------------
        ax = axes[2 * e, j]
        for col, color, ls, _ in LADDER:
            ax.plot(cell["n"], cell[col], ls=ls, lw=1.0, color=color,
                    marker="o", markersize=2.6, markeredgecolor="white",
                    markeredgewidth=0.3, zorder=3)
        ax.errorbar(cell["n"], cell["Pf_emp"], yerr=cell["Pf_emp_se"],
                    fmt="none", ecolor=TRUTH, elinewidth=0.7, capsize=1.4,
                    zorder=4)
        ax.set_ylim(-0.03, 1.03)
        # Column titles once, on the very top row: repeating them mid-figure
        # makes tight_layout reserve that headroom between every pair of rows.
        if e == 0:
            ax.set_title(fr"$d = {d}$", fontsize=TITLE_FS, pad=4)
        if j == 0:
            ax.set_ylabel(r"$P_f$", fontsize=LABEL_FS)
            ax.legend(handles=[Line2D([0], [0], color=c, ls=ls, lw=1.2,
                                      marker="o", markersize=2.6, label=lab)
                               for _, c, ls, lab in LADDER],
                      fontsize=LEGEND_FS, ncol=1, loc="upper right",
                      frameon=False, handlelength=1.6, labelspacing=0.35,
                      borderpad=0.2, handletextpad=0.5)

        # --- its decomposition ------------------------------------------
        ax = axes[2 * e + 1, j]
        ax.axhline(0.0, lw=0.7, color="0.35", zorder=2)
        # Signed stacking: positive and negative terms grow away from 0
        # independently, so a cancelling pair stays visible as two bars.
        pos = np.zeros(len(cell))
        neg = np.zeros(len(cell))
        for col, color, _ in ERRORS:
            v = cell[col].to_numpy()
            base = np.where(v >= 0, pos, neg)
            ax.bar(cell["n"], v, bottom=base, width=0.66, color=color,
                   edgecolor="white", linewidth=0.4, zorder=3)
            pos = pos + np.clip(v, 0, None)
            neg = neg + np.clip(v, None, 0)
        ax.plot(cell["n"], cell["Pf_emp"] - cell["Pf_paper"], ls="none",
                marker="D", markersize=3.0, markerfacecolor="white",
                markeredgecolor=TRUTH, markeredgewidth=0.8, zorder=4)
        if j == 0:
            ax.set_ylabel(r"$P_f$ error", fontsize=LABEL_FS)
            err_handles = [Patch(facecolor=c, edgecolor="white", linewidth=0.4,
                                 label=lab) for _, c, lab in ERRORS]
            err_handles += [Line2D([0], [0], ls="none", marker="D",
                                   markersize=3.0, markerfacecolor="white",
                                   markeredgecolor=TRUTH, markeredgewidth=0.8,
                                   label="total")]
            ax.legend(handles=err_handles, fontsize=LEGEND_FS, ncol=1,
                      loc="lower right", frameon=False, handlelength=1.2,
                      labelspacing=0.35, borderpad=0.2, handletextpad=0.5)


for ax in axes.ravel():
    ax.set_xticks(ns)
    ax.set_xlim(min(ns) - 0.55, max(ns) + 0.55)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(axis="y", alpha=0.22, lw=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
for ax in axes[-1, :]:
    ax.set_xlabel(r"$n$", fontsize=LABEL_FS)

fig.tight_layout(rect=(0.045, 0.02, 1.0, 1.0), h_pad=0.9)

# One row label per ensemble, spanning its ladder + decomposition pair. Placed
# in figure coordinates AFTER tight_layout: a rotated annotation anchored to an
# axes edge is counted in that axes' bbox, and half of a label this long hanging
# below the ladder panel pushes every row apart by its own height.
for e, (_, ens_label) in enumerate(ENSEMBLES):
    top = axes[2 * e, 0].get_position()
    bot = axes[2 * e + 1, 0].get_position()
    fig.text(0.008, 0.5 * (top.y1 + bot.y0), ens_label, rotation=90,
             ha="left", va="center", fontsize=LABEL_FS, fontweight="bold")

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF, bbox_inches="tight")
fig.savefig(PNG, dpi=200, bbox_inches="tight")
print(f"wrote {PDF}")
print(f"wrote {PNG}")
for ens, _ in ENSEMBLES:
    s = stats[stats["ensemble"] == ens]
    print(f"  {ens}: |err_indep| <= {s['err_indep'].abs().max():.3f}, "
          f"|err_jensen| <= {s['err_jensen'].abs().max():.3f}, "
          f"|err_closed| <= {s['err_closed'].abs().max():.3f}"
          f"   (max Jensen sign: {s['err_jensen'].max():+.3f})")
