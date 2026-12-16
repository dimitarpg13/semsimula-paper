"""Figures for expressivity/How_a_Detached_Context_Starves_the_Gen1_SPLM.md. Reads
notebooks/conservative_arch/dyck_gen1/results/gradient_paths.npz (written by gradient_paths.py there) and writes:

  figures/expressivity/detached_context_paths.png
      2 x 4 grid of maps over (loss position t, input position s), colour = log10 |J[t, s]|:
        top row     the true dependence of the loss at t on the input at s (finite differences on the forward pass)
        bottom row  the gradient autograd hands to training, along the same direction
      columns: the SARF-faithful SPLM with the leak (causal_force = False), as built (context detached), with a live
      context (the same forward as built, exact gradient), the matched transformer.
      White cells are exactly zero.

  figures/expressivity/detached_context_last_position.png
      the last row of those maps (the loss at the final position t = T - 1, against each input s):
      the true dependence of the as-built SARF-faithful SPLM, the gradient training sees for it, and the gradient of the
      live-context version (whose forward is the same function, so its true dependence is the same curve).

The weights are random (ordinary size); the magnitudes mean nothing about a trained model. The zeros are structural:
they hold for every value of the weights.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
DYCK = HERE.parents[1] / "notebooks/conservative_arch/dyck_gen1"
OUT = HERE / "expressivity"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
C = ["#3B82F6", "#DC2626", "#059669", "#F59E0B", "#7C3AED"]          # the repository's fixed categorical order
TOKENS = {1: "BOS", 3: "(", 4: ")", 5: "[", 6: "]"}

COLS = [("leaky", "SARF-faithful SPLM, leak\n(causal_force = False)"),
        ("detached", "SARF-faithful SPLM as built\n(context detached)"),
        ("live", "SARF-faithful SPLM, live context\n(same forward, exact gradient)"),
        ("gpt", "transformer\n(matched)")]
ROWS = [("true", "true dependence\n(forward pass)"), ("grad", "gradient training sees\n(autograd)")]


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def paths(z):
    T = int(z["T"])
    blues = plt.get_cmap("Blues")
    cmap = LinearSegmentedColormap.from_list("blues_cut", blues(np.linspace(0.22, 1.0, 256)))
    cmap.set_bad("white")
    vals = np.concatenate([np.abs(z[f"{k}_{r}"]).ravel() for k, _ in COLS for r, _ in ROWS])
    vals = vals[vals > 0]
    vmin, vmax = np.floor(np.log10(vals.min())), np.ceil(np.log10(vals.max()))

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.2), constrained_layout=True)
    for j, (k, title) in enumerate(COLS):
        for i, (r, rlab) in enumerate(ROWS):
            ax = axes[i, j]
            J = np.abs(z[f"{k}_{r}"])
            img = np.full_like(J, np.nan)
            img[J > 0] = np.log10(J[J > 0])
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
            ax.plot([-0.5, T - 0.5], [-0.5, T - 0.5], color=MUTED, lw=0.6, ls=":")
            for sp in ax.spines.values():
                sp.set_color(MUTED)
                sp.set_linewidth(0.8)
            ax.set_xticks([0, 6, 12, 18, 23])
            ax.set_yticks([0, 6, 12, 18, 23])
            ax.tick_params(colors=INK, labelsize=9)
            if i == 0:
                ax.set_title(title, fontsize=11)
            if i == 1:
                ax.set_xlabel("input position s", color=INK)
            if j == 0:
                ax.set_ylabel(f"{rlab}\n\nloss position t", color=INK)
            nz = int((J[np.tril_indices(T, -1)] > 0).sum())
            ax.text(0.97, 0.03, f"s < t: {nz} of {T * (T - 1) // 2}\nnon-zero", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.8))
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.01)
    cb.set_label(r"$\log_{10}\,|\partial \ell_t / \partial e_s \cdot u_s|$", color=INK)
    cb.ax.legend(handles=[Patch(facecolor="white", edgecolor=MUTED, label="exactly 0")], loc="upper center",
                 bbox_to_anchor=(0.5, -0.03), frameon=False, fontsize=10, handlelength=1.2)
    fig.suptitle("Which earlier inputs a position's loss depends on (top), and which of them training can reach (bottom)",
                 fontsize=13, fontweight="bold", color=INK)
    p = OUT / "detached_context_paths.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


def last_position(z):
    T = int(z["T"])
    t = T - 1
    s = np.arange(T)
    true = np.abs(z["detached_true"][t])
    g_det = np.abs(z["detached_grad"][t])
    g_live = np.abs(z["live_grad"][t])
    floor = 10 ** (np.floor(np.log10(true[true > 0].min())) - 1.0)

    fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    style(ax)
    ax.set_yscale("log")
    ok = true > 0
    ax.plot(s[ok], true[ok], color=C[0], lw=2, marker="o", ms=8, mec="white", mew=1.5, zorder=3,
            label="true dependence (as built = live: the same forward)")
    ax.plot(s[g_live > 0], g_live[g_live > 0], ls="none", marker="o", ms=13, mfc="none", mec=C[2], mew=2, zorder=4,
            label="gradient, live context: equal to the true dependence")
    zero = g_det == 0
    ax.plot(s[~zero], g_det[~zero], ls="none", marker="D", ms=8, color=C[1], mec="white", mew=1.5, zorder=5,
            label="gradient, as built (context detached)")
    ax.plot(s[zero], np.full(zero.sum(), floor), ls="none", marker="D", ms=8, color=C[1], mec="white", mew=1.5,
            zorder=5)
    ax.axhline(floor * 3, color=MUTED, lw=0.8, ls="--")
    ax.text(-0.3, floor * 1.35, "exactly 0", fontsize=9, color=MUTED, va="bottom")
    lo = floor / 2
    ax.set_ylim(lo, 1.0)
    ax.set_xlim(-0.7, T - 0.3)
    ax.set_xticks(s)
    ax.set_xticklabels([f"{i}\n{TOKENS.get(int(v), '?')}" for i, v in enumerate(z["x"][0])], fontsize=8)
    ax.set_xlabel("input position s, and its token", color=INK)
    ax.set_ylabel(r"$|\partial \ell_t / \partial e_s \cdot u_s|$, $t = T - 1$", color=INK)
    ax.set_title(f"The loss at the last position (t = {t}): what it depends on, and what training is told",
                 color=INK, loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    p = OUT / "detached_context_last_position.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


def main():
    z = np.load(DYCK / "results/gradient_paths.npz")
    paths(z)
    last_position(z)


if __name__ == "__main__":
    sys.exit(main())
