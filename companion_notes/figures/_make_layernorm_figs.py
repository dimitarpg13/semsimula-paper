"""Figures for the notes of layernorm/ (2026-12-09).

Read from notebooks/conservative_arch/scaleup/results/<SR2-NP-L8 0.53B tag>/layernorm/. Writes into figures/layernorm/:
  eig_failure.png  the input on which the low-rank modes' Gram SVD did not converge (fine-tune without the projection,
                   step 41, layer 5, token 246; gram_failure_step41_layer5_element246.npz): left, the norms of the
                   factor G's 32 columns, grouped by the well they belong to; right, the eigenvalues of the Gram matrix
                   as the solver received it (float32 product, symmetrised, float64, diagonal ramp) against the exact
                   ones (squared singular values of G in float64), with the largest entry error of the solved matrix
                   against the exact Gram (its float32 forming error) and the floor at which lowrank_modes drops a mode
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#00a888"
HERE = Path(__file__).resolve().parent
OUT = HERE / "layernorm"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
R05 = RES / ("cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_"
             "untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn") / "layernorm"


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def eig_failure():
    z = np.load(R05 / "gram_failure_step41_layer5_element246.npz")
    G, M = z["G"].astype(np.float64), z["M_batched"]
    P = G.shape[1]
    cn = np.linalg.norm(G, axis=0)
    ev = np.sort(np.linalg.eigvalsh(M))
    exact = np.sort(np.linalg.svd(G, compute_uv=False) ** 2)
    form_err = np.abs(M - G.T @ G).max()          # the solved matrix against the exact Gram (the ramp is below 2e-13)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    wells = np.arange(P) // 4
    x = wells + (np.arange(P) % 4 - 1.5) * 0.12
    a.scatter(x, cn, s=28, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    a.set_yscale("log")
    a.set_xticks(range(P // 4))
    a.set_xlabel("well $k$ (its 4 columns $\\sqrt{g_k}\\, B_k$)")
    a.set_ylabel("column norm of $G$")
    a.set_title("The factor $G$: 8 wells, 13 decades")
    a.annotate("well 2: $\\sqrt{g_2}\\,|B_2| \\approx 3 \\times 10^{-14}$", xy=(2, cn[8:12].max()), xytext=(2.4, 1e-11),
               color=INK,
               fontsize=10, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    style(a)

    i = np.arange(1, P + 1)
    b.plot(i, ev, "o-", color=BLUE, ms=4.5, lw=1.6, label="as solved (float32 product, ramp)", zorder=3)
    b.plot(i, exact, "s--", color=ORANGE, ms=4, lw=1.2, label="exact (float64 SVD of $G$)", zorder=2)
    b.axhline(form_err, color=AQUA, lw=1.2, ls=":")
    b.text(P + 0.3, form_err * 1.6, f"its largest entry error {form_err:.1e}", color=INK, fontsize=9, ha="right")
    b.axhline(1e-10, color=MUTED, lw=1.0, ls="-.")
    b.text(P + 0.3, 2.5e-11, "floor: modes at or below are dropped", color=INK, fontsize=9, ha="right", va="top")
    b.set_yscale("log")
    b.set_xlabel("eigenvalue index, ascending")
    b.set_ylabel("eigenvalue of $G^{\\top} G$")
    b.set_title("The Gram matrix the SVD did not solve")
    b.legend(frameon=False, fontsize=9, loc="upper left")
    style(b)
    fig.tight_layout()
    save(fig, "eig_failure.png")


if __name__ == "__main__":
    eig_failure()
