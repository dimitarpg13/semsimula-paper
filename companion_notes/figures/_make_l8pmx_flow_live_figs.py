"""Figures for depth_ladder/L8_PMX_K16_NP_Flow_With_the_Wells_Live.md (2026-12-03).

Read from notebooks/conservative_arch/scaleup/results/: depth_smoothness/l8pmx_along_training/ (debug/
refinement_flow_confirmation.py with the wells live on L8-PMX-K16-NP's checkpoints at steps 1,500, 3,000 and 5,000, and
flowlayers= on the best checkpoint), the arm's results folder (the best checkpoint, FLOW-C and FLOW-R, wells frozen and live),
and SR2-NP-L8's readings in depth_smoothness/sr2np_l8_along_training/ and depth_smoothness/sr2np_l8/. Writes into
figures/l8pmx_flow_live/:
  fl_along_training.png  the penalty of the per-layer flow at eight substeps per layer against the training step, both
                         models (log scale), and against the mean kick share over the eight layers
  fl_by_layer.png        the penalty with one layer on its flow and the others as trained, both models, best checkpoints;
                         right, the same penalty against that layer's kick share
  fl_groups.png          the penalties of layer 0, layers 1 to 4 and layers 5 to 7 stacked, next to the penalty with every
                         layer on its flow, both models
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
HERE = Path(__file__).resolve().parent
OUT = HERE / "l8pmx_flow_live"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
DS = RES / "depth_smoothness"
ARM = RES / ("cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_L8probe_ob_"
             "untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn")
PMX_FILES = {1500: DS / "l8pmx_along_training/refine_l8pmx_step1500.json",
             3000: DS / "l8pmx_along_training/refine_l8pmx_step3000.json",
             5000: DS / "l8pmx_along_training/refine_l8pmx_step5000.json",
             31000: ARM / "refinement_flow_confirmation_l8-pmx-k16-np-wellslive.json"}
NP_FILES = {s: DS / f"sr2np_l8_along_training/refine_l8_step{s}.json" for s in (1500, 3000, 5000, 22500)}
NP_FILES[31000] = DS / "sr2np_l8/refinement_flow_confirmation_sr2-np-l8.json"
PMX_FROZEN = ARM / "refinement_flow_confirmation_l8-pmx-k16-np.json"
NAMES = {"pmx": "L8-PMX-K16-NP, wells live", "np": "SR2-NP-L8"}
COL = {"pmx": ORANGE, "np": BLUE}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def read(p):
    d = json.load(open(p)); g = d["gate3"]["per-layer flow"]
    kick = np.array([d["kick_share"][str(l)]["h_share_median"] for l in range(8)])
    return g["64"] - g["8"], kick


def groups(p):
    fl = json.load(open(p))["flowlayers"]
    return {g: v["loss"] - fl["base"] for g, v in fl["groups"].items()}


def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(x)).astype(float) for x in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1])


RD = {"pmx": {s: read(p) for s, p in PMX_FILES.items()}, "np": {s: read(p) for s, p in NP_FILES.items()}}
FROZEN = read(PMX_FROZEN)[0]
GP = {"pmx": groups(DS / "l8pmx_along_training/flowlayers_l8pmx_step31000.json"),
      "np": groups(DS / "sr2np_l8_along_training/flowlayers_l8_step31000.json")}

# ---- fl_along_training.png ----
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.28})
ax = axs[0]
ax.axvspan(21.125, 32.5, color=GRID, alpha=0.6, lw=0, zorder=0)
ax.text(26.8, 1.3e-4, "decay", ha="center", va="bottom", color=MUTED, fontsize=9)
for m in ("np", "pmx"):
    ss = sorted(RD[m])
    xs, ys = [s / 1e3 for s in ss], [RD[m][s][0] for s in ss]
    solid = len(ss) if m == "np" else 3                 # L8-PMX: no checkpoint read between steps 5,000 and 31,000
    ax.plot(xs[:solid], ys[:solid], color=COL[m], lw=2, zorder=3)
    ax.plot(xs[solid - 1:], ys[solid - 1:], color=COL[m], lw=1.5, ls=(0, (3, 2)), zorder=3)
    ax.plot(xs, ys, "o", color=COL[m], ms=8, mec="white", mew=2, zorder=4, label=NAMES[m])
    s = ss[-1]
    ax.annotate(f"{RD[m][s][0]:.3f}", (s / 1e3, RD[m][s][0]), xytext=(-8, 6 if m == "pmx" else -14), textcoords="offset points",
                ha="right", color=INK, fontsize=9)
ax.plot([31], [FROZEN], ls="none", marker="o", ms=8, mfc="white", mec=ORANGE, mew=2, zorder=4,
        label="L8-PMX-K16-NP, wells frozen")
ax.annotate(f"{FROZEN:.3f}", (31, FROZEN), xytext=(-8, 4), textcoords="offset points", ha="right", color=INK, fontsize=9)
ax.set_yscale("log"); ax.set_ylim(1e-4, 2); ax.set_xlim(0, 33); style(ax)
ax.set_xlabel("training step, thousands"); ax.set_ylabel("penalty of the per-layer flow at 8 substeps, nats")
ax.set_title("Along training"); ax.legend(frameon=False, fontsize=9, loc="upper left")
ax = axs[1]
for m in ("np", "pmx"):
    ss = sorted(RD[m])
    xs = [RD[m][s][1].mean() for s in ss]; ys = [RD[m][s][0] for s in ss]
    ax.plot(xs, ys, color=COL[m], lw=1.5, zorder=3)
    ax.plot(xs, ys, "o", color=COL[m], ms=8, mec="white", mew=2, zorder=4, label=NAMES[m])
    for s, x, y in zip(ss, xs, ys):
        off = (7, -4) if m == "np" else ((6, -13) if s == 5000 else (-7, 5))
        ax.annotate(f"{s:,}", (x, y), xytext=off, ha="right" if off[0] < 0 else "left",
                    textcoords="offset points", color=INK, fontsize=8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-4, 2); style(ax)
ax.set_xticks([0.02, 0.03, 0.05, 0.1, 0.2, 0.3]); ax.set_xticklabels(["0.02", "0.03", "0.05", "0.1", "0.2", "0.3"])
ax.minorticks_off()
ax.set_xlabel("kick share, mean over the eight layers"); ax.set_ylabel("penalty at 8 substeps, nats")
ax.set_title("Against the kick share (labels: step)"); ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "fl_along_training.png")

# ---- fl_by_layer.png ----
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.25})
ax = axs[0]
for j, m in enumerate(("np", "pmx")):
    ax.bar(np.arange(8) + (j - 0.5) * 0.4, [GP[m][str(l)] for l in range(8)], width=0.36, color=COL[m], zorder=3,
           label=NAMES[m])
ax.set_yscale("log"); ax.set_ylim(1e-4, 0.5); ax.set_xticks(range(8)); style(ax)
ax.set_xlabel("the one layer on its flow (8 substeps), the others as trained"); ax.set_ylabel("penalty, nats")
ax.set_title("One layer at a time, best checkpoints"); ax.legend(frameon=False, fontsize=9, loc="upper right")
ax = axs[1]
for m in ("np", "pmx"):
    k = RD[m][31000][1]; p = np.array([GP[m][str(l)] for l in range(8)])
    ax.plot(k[1:], p[1:], "o", color=COL[m], ms=8, mec="white", mew=1.5, zorder=4, label=NAMES[m])
    ax.plot(k[0], p[0], "s", color=COL[m], ms=8, mec="white", mew=1.5, zorder=4)
    for l in range(8):
        ax.annotate(str(l), (k[l], p[l]), xytext=(6, -3), textcoords="offset points", fontsize=9, color=INK)
    print(m, "Spearman, kick share against the one-layer penalty, layers 1 to 7:", round(spearman(k[1:], p[1:]), 3))
ax.plot([], [], "s", color=MUTED, label="layer 0 (square)")
ax.set_yscale("log"); ax.set_ylim(1e-4, 0.5); style(ax)
ax.set_xlabel("kick share of the layer's trained step"); ax.set_ylabel("penalty of the layer alone, nats")
ax.set_title("Against the layer's kick share"); ax.legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "fl_by_layer.png")

# ---- fl_groups.png ----
fig, ax = plt.subplots(figsize=(7, 4.8))
gs = [("0", "layer 0", BLUE), ("1-4", "layers 1–4", ORANGE), ("5-7", "layers 5–7", AQUA)]
for j, m in enumerate(("np", "pmx")):
    bot = 0.0
    for g, name, c in gs:
        ax.bar(j - 0.19, GP[m][g], bottom=bot, width=0.36, color=c, edgecolor="white", lw=2, zorder=3,
               label=name if j == 0 else None)
        bot += GP[m][g]
    every = RD[m][31000][0]
    ax.bar(j + 0.19, every, width=0.36, color=MUTED, edgecolor="white", lw=2, zorder=3,
           label="every layer on its flow" if j == 0 else None)
    ax.annotate(f"sum {bot:.3f}", (j - 0.19, bot), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.annotate(f"{every:.3f}", (j + 0.19, every), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, color=INK)
    print(m, {g: round(v, 4) for g, v in GP[m].items()}, "every", round(every, 4), "groups/every", round(bot / every, 3))
ax.set_xticks([0, 1]); ax.set_xticklabels(["SR2-NP-L8", "L8-PMX-K16-NP,\nwells live"]); ax.set_ylabel("penalty, nats")
ax.set_ylim(0, 0.5); style(ax); ax.set_title("Groups, stacked, against every layer")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "fl_groups.png")
for m in ("np", "pmx"):
    print(m, "penalty and mean kick share by step:", {s: (round(v[0], 5), round(float(v[1].mean()), 3)) for s, v in RD[m].items()})
