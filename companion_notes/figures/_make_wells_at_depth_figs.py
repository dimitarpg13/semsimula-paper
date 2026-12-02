"""Figures for depth_ladder/Wells_at_Eight_Layers_Over_Training.md (2026-12-02).

Read from notebooks/conservative_arch/scaleup/results/wells_at_depth/ (debug/pm_depth_readout.py, debug/pm_layer_ablation.py)
and from the training logs' paired evaluations (the table in the note's §3). Writes into figures/wells_at_depth/:
  wd_depths.png     the effective depth a_{l,v} of each well v at each layer l of L8-PMX-K16-NP at steps 1,500, 3,000,
                    5,000 and 25,500 (positive: a well, which attracts; negative: a hill, which repels)
  wd_gain_share.png left, the wells arm against its partner without wells at the same step, at two and at eight layers;
                    right, the wells' force against the conservative force, layer by layer, at the four steps
  wd_removal.png    the perplexity ratio with the wells removed in a group of layers against the intact model, at
                    steps 1,500, 5,000 and 25,500; and the same for PMX-K16-NP at two layers (best checkpoint)
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE, RED, MID = "#2a78d6", "#eb6834", "#e34948", "#f0efec"
RAMP4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]       # ordinal blue ramp, steps 250 / 400 / 550 / 700
HERE = Path(__file__).resolve().parent
OUT = HERE / "wells_at_depth"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/wells_at_depth"
R1 = json.load(open(RES / "pm_depth_readout_l8pmx.json"))
AB = json.load(open(RES / "pm_layer_ablation_l8pmx.json"))
STEP = lambda ck: int(ck.split("_step")[1].split("_")[0])
R1 = dict(sorted(((STEP(k), v) for k, v in R1.items())))
AB = dict(sorted(((STEP(k), v) for k, v in AB.items())))


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax, grid=True):
    if grid:
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


# ---- wd_depths.png ----
cmap = LinearSegmentedColormap.from_list("hill_well", [RED, MID, BLUE])
A = {s: np.array([l["depth"] for l in r["layers"]]) for s, r in R1.items()}
vmax = max(np.abs(a).max() for a in A.values())
fig, axs = plt.subplots(1, len(A), figsize=(14, 3.6), sharey=True)
for ax, (s, a) in zip(axs, A.items()):
    im = ax.imshow(a, cmap=cmap, norm=TwoSlopeNorm(0.0, -vmax, vmax), aspect="auto")
    ax.set_title(f"step {s:,}"); ax.set_xlabel("well")
    ax.set_xticks([0, 5, 10, 15]); ax.set_yticks(range(a.shape[0])); style(ax, grid=False)
axs[0].set_ylabel("layer")
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.01); cb.set_label("depth: well (+), hill (−)", color=MUTED)
cb.ax.tick_params(colors=MUTED); cb.outline.set_edgecolor(MUTED)
save(fig, "wd_depths.png")

# ---- wd_gain_share.png ----
# the paired evaluations of the training logs (note §3): change of the wells arm against its partner at the same step
G_STEPS = [500, 1000, 1500, 2000, 3000, 4000, 5000, 8000, 10000, 15000, 20000, 25000]
G_L2 = [-1.3, -0.8, -1.3, -2.0, -2.7, -5.2, -7.9, -13.1, -12.7, -10.0, -10.1, -8.6]
G_L8 = [-1.3, -3.2, -5.5, -3.4, -1.4, -0.5, 0.4, 0.4, 0.0, -0.7, -2.0, -1.5]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
ax = axs[0]
ax.axhline(0, color=MUTED, lw=1)
ax.plot(G_STEPS, G_L2, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, label="two layers (PMX-K16-NP / SR2-NP)")
ax.plot(G_STEPS, G_L8, color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2, label="eight layers (L8-PMX-K16-NP / SR2-NP-L8)")
ax.set_xscale("log"); ax.set_xticks([500, 1000, 2000, 5000, 10000, 25000]); ax.set_xticklabels(["500", "1k", "2k", "5k", "10k", "25k"])
ax.set_xlabel("training step"); ax.set_ylabel("validation perplexity change, %")
ax.set_title("The wells' gain over training"); style(ax); ax.legend(frameon=False, loc="lower left")
ax = axs[1]
for c, (s, r) in zip(RAMP4, R1.items()):
    ax.plot(range(len(r["layers"])), [l["pm_share"] for l in r["layers"]], color=c, lw=2, marker="o", ms=8, mec="white", mew=2,
            label=f"step {s:,}")
ax.set_xlabel("layer"); ax.set_ylabel("|wells' force| / |conservative force|")
ax.set_title("The wells' force, layer by layer"); style(ax); ax.legend(frameon=False, loc="upper center", ncol=2)
save(fig, "wd_gain_share.png")

# ---- wd_removal.png ----
L2AB = json.load(open(RES / "pm_layer_ablation_pmx16np_l2.json"))
L2AB = next(iter(L2AB.values()))
GROUPS = [("l0", "layer 0"), ("low", "layers 1–3"), ("mid", "layers 4–5"), ("top", "layers 6–7"), ("all", "all")]
RAMP3 = [RAMP4[0], RAMP4[1], RAMP4[3]]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw={"width_ratios": [5, 2.2]})
ax = axs[0]
w = 0.26
for j, (c, (s_, r)) in enumerate(zip(RAMP3, AB.items())):
    ratio = [1 + r["change"][g][0] for g, _ in GROUPS]
    x = np.arange(len(GROUPS)) + (j - 1) * w
    ax.bar(x, ratio, width=w - 0.03, color=c, label=f"step {s_:,}", zorder=3)
    for xi, v in zip(x, ratio):
        if v > 2:
            ax.text(xi, v * 1.08, f"×{v:.0f}" if v > 10 else f"×{v:.1f}", ha="center", color=INK, fontsize=9)
ax.set_yscale("log"); ax.set_ylim(0.9, 400)
ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels([n for _, n in GROUPS])
ax.set_xlabel("wells removed in"); ax.set_ylabel("perplexity, removed / intact (log)")
ax.set_title("Eight layers (L8-PMX-K16-NP)"); style(ax); ax.legend(frameon=False, loc="upper left")
ax = axs[1]
G2 = [("l0", "layer 0"), ("l1", "layer 1"), ("all", "both")]
ratio = [1 + L2AB["change"][g][0] for g, _ in G2]
ax.bar(range(len(G2)), ratio, width=0.6, color=RAMP4[3], zorder=3)
for xi, v in enumerate(ratio):
    ax.text(xi, v * 1.08, f"×{v:.0f}" if v > 10 else f"×{v:.1f}", ha="center", color=INK, fontsize=9)
ax.set_xticks(range(len(G2))); ax.set_xticklabels([n for _, n in G2]); ax.set_xlabel("wells removed in")
ax.set_title("Two layers (PMX-K16-NP), best"); style(ax)
fig.suptitle("Hills below, wells above: removing only the hills breaks the model at both depths", fontweight="bold", y=1.02)
save(fig, "wd_removal.png")
