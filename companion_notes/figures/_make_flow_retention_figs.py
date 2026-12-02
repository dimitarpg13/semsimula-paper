"""Figures for depth_ladder/Flow_Retention_Along_Training.md (2026-12-02).

Read from notebooks/conservative_arch/scaleup/results/depth_smoothness/: sr2np_l8_along_training/ (debug/template_depth_test.py
flowonly=1 mapchange=1, and debug/refinement_flow_confirmation.py owt factors=1,2,4,8 walks=flow, on SR2-NP-L8's checkpoints at
steps 1,500, 3,000, 5,000 and 22,500) and sr2np_l8/ (the same two scripts on the best checkpoint, step 31,000). SR2's
two-layer numbers are copied from depth_ladder/Two_Billion_Token_Runs.md and Refinement_Invariance_Tests.md. Writes into
figures/flow_retention/:
  fr_penalty.png  the whole-stack penalty of the per-layer flow at eight substeps per trained layer, in nats, against the
                  tokens trained: SR2-NP-L8 at eight layers (0.53B run) and SR2 at two layers (2.13B run, and the end of the
                  0.53B run); left the first 0.55B tokens, right the whole 2.13B with a straight-line extrapolation
  fr_layers.png   per layer, at the five checkpoints of SR2-NP-L8: the flow gap of the trained step (g_1) and the kick share
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP5 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # ordinal blue ramp, steps 250 / 350 / 450 / 550 / 700
HERE = Path(__file__).resolve().parent
OUT = HERE / "flow_retention"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/depth_smoothness"
TOK = 16384                                        # tokens per optimiser step (32 sequences of 512), both runs
STEPS = [1500, 3000, 5000, 22500, 31000]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def refine(s):
    p = RES / (f"sr2np_l8_along_training/refine_l8_step{s}.json" if s != 31000 else "sr2np_l8/refinement_flow_confirmation_sr2-np-l8.json")
    d = json.load(open(p)); g = d["gate3"]["per-layer flow"]
    return d, g["64"] - g["8"]


def flow(s):
    p = RES / (f"sr2np_l8_along_training/flow_l8_step{s}.json" if s != 31000 else "sr2np_l8/flow_l8.json")
    return json.load(open(p))


PEN = {s: refine(s)[1] for s in STEPS}
L8_TOK = np.array(STEPS) * TOK / 1e9
L8_PEN = np.array([PEN[s] for s in STEPS])
SR2B_STEPS = [6500, 16500, 32500, 48500, 65000, 84500, 97500, 113500, 130000]
SR2B_PEN = [0.008, 0.079, 0.486, 0.619, 0.691, 0.797, 0.807, 0.879, 0.922]   # Two_Billion_Token_Runs.md, FLOW-R at N = 16
SR2B_TOK = np.array(SR2B_STEPS) * TOK / 1e9
SR2_05 = 0.129                                     # SR2 at the end of its 0.53B run, on the same batches (FLOW-C)
RATE = (PEN[22500] - PEN[5000]) / (22500 - 5000)   # nats per step at the peak rate, 5,000 to 22,500

# ---- fr_penalty.png ----
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.35]})
for k, ax in enumerate(axs):
    ax.plot(SR2B_TOK, SR2B_PEN, color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3,
            label="SR2, two layers, 2.13B run")
    ax.plot(L8_TOK, L8_PEN, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=4,
            label="SR2-NP-L8, eight layers, 0.53B run")
    ax.plot([32500 * TOK / 1e9], [SR2_05], ls="none", marker="o", ms=8, mfc="white", mec=ORANGE, mew=2, zorder=4,
            label="SR2, two layers, end of the 0.53B run")
    style(ax); ax.set_xlabel("tokens trained, billions"); ax.set_ylabel("penalty of the per-layer flow, nats")
ax = axs[0]
ax.set_xlim(-0.01, 0.56); ax.set_ylim(-0.02, 0.55)
ax.axvspan(21125 * TOK / 1e9, 32500 * TOK / 1e9, color=GRID, alpha=0.6, lw=0, zorder=0)
ax.text(0.44, 0.33, "decay of the\n0.53B runs", ha="center", va="top", color=MUTED, fontsize=9)
for s, t, v in zip(STEPS[2:], L8_TOK[2:], L8_PEN[2:]):
    ax.annotate(f"{v:.3f}", (t, v), xytext=(-6, 8), textcoords="offset points", ha="right", color=INK, fontsize=9)
ax.set_title("The first 0.53B tokens"); ax.legend(frameon=False, loc="upper left", fontsize=9)
ax = axs[1]
ax.set_xlim(-0.03, 2.2); ax.set_ylim(-0.02, 1.0)
ax.axvspan(84500 * TOK / 1e9, 130000 * TOK / 1e9, color=GRID, alpha=0.6, lw=0, zorder=0)
ax.text(1.75, 0.36, "decay of the\n2.13B run", ha="center", color=MUTED, fontsize=9)
x = np.array([22500, 84500]); y = PEN[22500] + RATE * (x - 22500)
ax.plot(x * TOK / 1e9, y, color=BLUE, lw=1.5, ls=(0, (4, 3)), zorder=2)
ax.text(0.80, 0.24, f"dashed: the stable-phase rate held\nto step 84,500 gives {y[-1]:.2f}\n(extrapolation, not measured)",
        ha="left", va="top", color=MUTED, fontsize=9)
ax.annotate(f"{SR2B_PEN[-1]:.3f}", (SR2B_TOK[-1], SR2B_PEN[-1]), xytext=(0, 9), textcoords="offset points", ha="center",
            color=INK, fontsize=9)
ax.set_title("The whole 2.13B tokens")
fig.suptitle("Per-layer flow against the trained model, eight substeps per layer", fontweight="bold", y=1.02)
save(fig, "fr_penalty.png")

# ---- fr_layers.png ----
G1 = {s: [r["gap"]["1"] for r in flow(s)["text"]] for s in STEPS}
KS = {s: [refine(s)[0]["kick_share"][str(l)]["h_share_median"] for l in range(8)] for s in STEPS}
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, D, yl, ti in ((axs[0], G1, "flow gap of the trained step, $g_1$", "Each layer against its own flow"),
                      (axs[1], KS, "kick share (position, median)", "The kick's part of each layer step")):
    for c, s in zip(RAMP5, STEPS):
        ax.plot(range(8), D[s], color=c, lw=2, marker="o", ms=8, mec="white", mew=2, label=f"step {s:,}")
    ax.set_xlabel("layer"); ax.set_ylabel(yl); ax.set_title(ti); ax.set_xticks(range(8)); style(ax)
axs[0].legend(frameon=False, loc="upper center", fontsize=9)
save(fig, "fr_layers.png")
