"""Figure for transformer/Laminar_or_Turbulent_The_Flow_Analogy.md, section 6 (2026-12-13).

Read from the outputs of debug/flow_sensitivity.py in notebooks/conservative_arch/scaleup/results/flow_sensitivity/.
Writes figures/transformer/lt_sensitivity.png, three panels, SR2-NP-L8 against FF14, GPT-2 small as a reference:
  (a) the growth G_{0 -> l} of a small random perturbation of the states entering layer 0, after l layers (log scale)
  (b) the growth of a perturbation through one layer, G_{l -> l+1}
  (c) the many-body share of each layer's update
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GREY = "#1F2937", "#6B7280", "#9CA3AF"
CONS, TF = "#3B82F6", "#DC2626"                    # SR2-NP-L8, FF14: the depth-smoothness figures' validated pair
HERE = Path(__file__).resolve().parent
OUT = HERE / "transformer"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/flow_sensitivity"
runs = [("sr2", "SR2-NP-L8", CONS, "-o"), ("ff14", "FF14 (GPT-2)", TF, "-o"), ("gpt2small", "GPT-2 small (reference)", MUTED, "--s")]
S = {k: json.load(open(RES / f"flow_sensitivity_{k}.json"))["summary"] for k, *_ in runs if (RES / f"flow_sensitivity_{k}.json").exists()}


def style(ax):
    ax.grid(True, color="#E5E7EB", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=MUTED)


fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))
for k, name, col, fmt in runs:
    if k not in S:
        continue
    s = S[k]; L = len(s["G_single"]); lw = 1.4 if k == "gpt2small" else 2
    axs[0].plot(np.arange(L + 1), s["G_0_to"], fmt, color=col, lw=lw, ms=4.5, label=name)
    axs[1].plot(np.arange(L), s["G_single"], fmt, color=col, lw=lw, ms=4.5, label=name)
    axs[2].plot(np.arange(L), s["share"], fmt, color=col, lw=lw, ms=4.5, label=name)
ax = axs[0]
ax.set_yscale("log"); ax.axhline(1, color=GREY, lw=1, ls=":")
ax.set_yticks([0.15, 0.2, 0.3, 0.5, 0.7, 1.0], ["0.15", "0.2", "0.3", "0.5", "0.7", "1"]); ax.minorticks_off()
ax.set_xlabel("layers passed"); ax.set_ylabel("growth of the perturbation")
ax.set_title("A perturbation at layer 0, after l layers"); ax.legend(frameon=False, fontsize=9, loc="upper right")
ax = axs[1]
ax.axhline(1, color=GREY, lw=1, ls=":"); ax.set_ylim(0, None)
ax.set_xlabel("layer l"); ax.set_ylabel("growth through the layer")
ax.set_title("Through one layer")
ax = axs[2]
ax.set_ylim(0, None); ax.set_xlabel("layer l"); ax.set_ylabel("share from other tokens")
ax.set_title("Many-body share of the update")
for ax in axs:
    style(ax)
fig.tight_layout()
fig.savefig(OUT / "lt_sensitivity.png", bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote lt_sensitivity.png")
