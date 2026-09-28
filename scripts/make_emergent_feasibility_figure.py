"""Build the central phase-transition figure (fig:emergent_feasibility).

P_f(n, d) = 1 - (1 - 1/2^n)^(d^(n/2))  # first-order approximation; see Methods.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm, colors
from mpl_toolkits.axes_grid1 import make_axes_locatable

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "output" / "prob_feasibility"
DATA_GLOB = "kss_n*_d*.csv"
OUT_PDF = REPO_ROOT / "figures" / "pdfs" / "emergent_feasibility.pdf"
OUT_PNG = REPO_ROOT / "figures" / "pdfs" / "emergent_feasibility.png"

D_VALUES = [1, 2, 3, 4, 5, 6]
N_MIN, N_MAX = 1.0, 7.0
D_MIN, D_MAX = 1.0, 6.5
N_PAD = 0.25
Y_PAD = 0.04

# revtex4-2 prx,reprint: \columnwidth = 246 pt = 3.404 in, body text = 10 pt.
COLUMN_WIDTH_IN = 3.404
LABEL_FS = 10 / 1.5 * 1.2
TICK_FS = 8 / 1.5 * 1.2
SUBFIG_FS = 11 / 1.5 * 1.2
HEAT_TEXT_FS = 9 / 1.5 * 1.2
PAD_IN = 0.03

CURVE_CMAP = plt.get_cmap("Greys_r")
HEATMAP_CMAP = plt.get_cmap("Greys_r")
CURVE_COLORS = {
    d: CURVE_CMAP(0.15 + 0.60 * i / (len(D_VALUES) - 1))
    for i, d in enumerate(D_VALUES)
}


def pfeas(n, d):
    return 1.0 - (1.0 - 1.0 / 2.0**n) ** (d ** (n / 2.0))


def _fit_cax_within_panel(fig, ax_, cax_):
    """Match cax y-extent to the data box; title and tick labels may overflow."""
    ap = ax_.get_position()
    cp = cax_.get_position()
    cax_.set_axes_locator(None)
    cax_.set_position([cp.x0, ap.y0, cp.width, ap.height])
    cax_.set_in_layout(False)


def load_sims():
    files = sorted(DATA_DIR.glob(DATA_GLOB))
    if not files:
        raise FileNotFoundError(
            f"No KSS simulation CSVs found under {DATA_DIR} matching {DATA_GLOB}."
        )
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df = df[df["ensemble"] == "kss"]
    agg = (
        df.groupby(["n", "d"], as_index=False)[["K", "n_feasible"]]
          .sum()
    )
    agg["pfeas"] = agg["n_feasible"] / agg["K"]
    return agg[["n", "d", "pfeas"]]


def draw_panel_A(ax, cax, sims):
    n_grid = np.linspace(N_MIN, N_MAX, 400)
    for d in D_VALUES:
        ax.plot(n_grid, pfeas(n_grid, d), color=CURVE_COLORS[d], lw=1.0, zorder=2)

    for d in D_VALUES:
        sub = sims[sims["d"] == d]
        if sub.empty:
            continue
        ax.scatter(
            sub["n"], sub["pfeas"],
            s=20 / 1.3**2, color=CURVE_COLORS[d],
            edgecolor="black", linewidth=0.3, zorder=3,
        )

    ax.set_xlim(N_MIN - N_PAD, N_MAX + N_PAD)
    ax.set_xticks(np.arange(int(N_MIN), int(N_MAX) + 1))
    ax.set_ylim(-Y_PAD, 1.0 + Y_PAD)
    ax.set_box_aspect(1.0)
    ax.set_xlabel("")
    ax.set_ylabel("Probability of feasibility, $P_f$", fontsize=LABEL_FS,
                  labelpad=1)
    ax.tick_params(labelsize=TICK_FS, pad=1)
    ax.text(0.0, 1.0, "a", transform=ax.transAxes,
            fontsize=SUBFIG_FS, fontweight="bold", va="bottom", ha="left",
            color="black")

    bounds = np.arange(0.5, len(D_VALUES) + 1.0, 1.0)
    discrete_cmap = colors.ListedColormap([CURVE_COLORS[d] for d in D_VALUES])
    norm = colors.BoundaryNorm(bounds, discrete_cmap.N)
    sm = cm.ScalarMappable(cmap=discrete_cmap, norm=norm)
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, cax=cax, ticks=[1, 6], boundaries=bounds, spacing="proportional")
    cax.set_title("$d$", fontsize=LABEL_FS, pad=2)
    cbar.ax.tick_params(labelsize=TICK_FS, pad=1)


def draw_panel_B(ax, cax):
    n_grid = np.linspace(N_MIN, N_MAX, 400)
    d_grid = np.linspace(D_MIN, D_MAX, 400)
    N, D = np.meshgrid(n_grid, d_grid)
    Z = pfeas(N, D)

    im = ax.imshow(
        Z, origin="lower",
        extent=(N_MIN, N_MAX, D_MIN, D_MAX),
        aspect="auto",
        cmap=HEATMAP_CMAP, vmin=0.0, vmax=1.0,
        interpolation="bilinear",
    )

    ax.contour(N, D, Z, levels=[0.5], colors="black", linestyles="--", linewidths=1.2)

    ax.text(4.0, 5.5, "Emergent feasibility",
            color="black", fontsize=HEAT_TEXT_FS, ha="center", va="center")

    ax.set_xlim(N_MIN, N_MAX)
    ax.set_xticks(np.arange(int(N_MIN), int(N_MAX) + 1))
    ax.set_ylim(D_MIN, D_MAX)
    ax.set_box_aspect(1.0)
    ax.set_yticks(D_VALUES)
    ax.set_xlabel("")
    ax.set_ylabel("Interaction order, $d$", fontsize=LABEL_FS, labelpad=1)
    ax.tick_params(labelsize=TICK_FS, pad=1)
    ax.text(0.0, 1.0, "b", transform=ax.transAxes,
            fontsize=SUBFIG_FS, fontweight="bold", va="bottom", ha="left",
            color="black")

    cbar = ax.figure.colorbar(im, cax=cax, ticks=[0.0, 0.5, 1.0])
    cax.set_title("$P_f$", fontsize=LABEL_FS, pad=2)
    cbar.ax.tick_params(labelsize=TICK_FS, pad=1)


def main():
    sims = load_sims()

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig_h = COLUMN_WIDTH_IN * 8.1 / 14.4
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(COLUMN_WIDTH_IN, fig_h), constrained_layout=True,
        gridspec_kw={"wspace": 0.12},
    )
    fig.set_constrained_layout_pads(w_pad=0.0, h_pad=0.0, wspace=0.08,
                                    hspace=0.0)
    caxA = make_axes_locatable(axA).append_axes("right", size="4%", pad=0.05)
    caxB = make_axes_locatable(axB).append_axes("right", size="4%", pad=0.05)

    draw_panel_A(axA, caxA, sims)
    draw_panel_B(axB, caxB)

    fig.supxlabel("Diversity, $n$", fontsize=LABEL_FS, y=0.0)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    _fit_cax_within_panel(fig, axA, caxA)
    _fit_cax_within_panel(fig, axB, caxB)
    fig.canvas.draw()
    # The tight bbox follows advance widths, and the panel-a ylabel spans the
    # full height: at zero pad the italic f of $P_f$ overhangs the page by 1.5 pt.
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=PAD_IN)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=PAD_IN)
    plt.close(fig)

    print(f"wrote {OUT_PDF}")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
