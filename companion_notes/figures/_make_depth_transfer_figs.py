"""Figures for semantic_templates/Readers_Carried_Across_Depth.md, test XD (2026-12-23).

Reads notebooks/conservative_arch/scaleup/results/template_matcher/template_depth_transfer.json (debug/template_depth_transfer.py)
and writes into figures/template_hosts/:
  xd_frames.png    measured: the median cosine between a particle's whitened states at successive layers, in the stored
                   coordinates (each layer's own eigenvector basis) and with the state's own axes kept, both models
  xd_transfer.png  measured, the frame the calls are scored in: (a), (b) the transfer ratio R_ij of the reader fitted at layer i
                   and read at layer j, SR2-NP-L8 and GPT-2 W2, layers below the entry bar shaded; (c) R_{i,i+1} per entering
                   pair with 95% intervals, the mean of each model and the bars of XD1 and XD2
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
BLUE, RED, GREY = "#3B82F6", "#EF4444", "#9CA3AF"
INK, MUTED = "#1F2937", "#6B7280"
HERE = Path(__file__).resolve().parent
OUT = HERE / "template_hosts"
OUT.mkdir(exist_ok=True)
J = json.load(open(HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/template_matcher/template_depth_transfer.json"))
FR = J["calls_frame"]
MODELS = [("l8", "SR2-NP-L8", BLUE), ("w2", "GPT-2 W2", RED)]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# xd_frames.png
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for s, name, col in MODELS:
    c = J[s]["successive_cosine"]
    x = np.arange(len(c["own"]))
    ax.plot(x, c["own"], "o-", color=col, lw=2, label=f"{name}, own axes kept")
    ax.plot(x, c["eig"], "s--", color=col, lw=1.2, alpha=0.7, label=f"{name}, stored coordinates")
lay = J["l8"][FR]["layers"]
ax.set_xticks(np.arange(len(lay) - 1), [f"{lay[i]} to {lay[i + 1]}" for i in range(len(lay) - 1)], rotation=35, ha="right")
ax.axhline(0, color=GREY, lw=0.8)
ax.set_ylim(-0.3, 1.05)
ax.set_ylabel("median cosine, same particle")
ax.set_title("A particle's state at successive layers, two coordinate frames")
ax.legend(fontsize=8.5, loc="center right", frameon=False)
save(fig, "xd_frames.png")

# xd_transfer.png
fig = plt.figure(figsize=(14.5, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.32)
norm = TwoSlopeNorm(vmin=-0.2, vcenter=0.5, vmax=1.2)
for k, (s, name, col) in enumerate(MODELS):
    q = J[s][FR]
    R = np.array(q["R"])
    lay = q["layers"]
    ent = set(q["entering"])
    ax = fig.add_subplot(gs[0, k])
    im = ax.imshow(np.clip(R, -0.2, 1.2), cmap="RdBu", norm=norm)
    for i in range(len(lay)):
        for j in range(len(lay)):
            if lay[j] not in ent or lay[i] not in ent:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="white", alpha=0.75, lw=0))
            else:
                ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(lay)), lay)
    ax.set_yticks(range(len(lay)), lay)
    ax.set_xlabel("layer read, j")
    ax.set_ylabel("layer fitted, i")
    ax.set_title(f"({'ab'[k]}) {name}: transfer ratio")
fig.colorbar(im, ax=fig.axes[:2], shrink=0.8, label="R, faded: a layer below the entry bar")
ax = fig.add_subplot(gs[0, 2])
off = {"l8": -0.12, "w2": 0.12}
for s, name, col in MODELS:
    q = J[s][FR]
    pp = q["per pair"]
    lay = q["layers"]
    xs = [lay.index(p.split("->")[0]) + off[s] for p in pp]
    v = np.array([pp[p] for p in pp])
    ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color=col, capsize=3, label=f"{name}, pairs")
    m = q["mean R(i,i+1)"]
    ax.axhspan(m[1], m[2], color=col, alpha=0.12, lw=0)
    ax.axhline(m[0], color=col, lw=1.5, label=f"{name}, mean {m[0]:.2f}")
ax.axhline(0.7, color=BLUE, lw=1, ls=":", label="XD1 bar, 0.7")
ax.axhline(0.5, color=RED, lw=1, ls=":", label="XD2 bar, 0.5")
lay = J["l8"][FR]["layers"]
ax.set_xticks(range(len(lay) - 1), [f"{lay[i]} to {lay[i + 1]}" for i in range(len(lay) - 1)], rotation=35, ha="right")
ax.set_ylabel("R, reader carried one layer on")
ax.set_title("(c) Successive layers, 95% intervals")
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
save(fig, "xd_transfer.png")
