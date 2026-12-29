"""Figure for pair_force_without_content/05_Against_the_Frozen_Tables_Arm.md (2026-12-28).

Generates figures/pair_force_without_content/two_deficits.png: how far two arms trail their twins over the run.

  (a) the paired gap in validation loss, ln(PPL_arm / PPL_twin) in nats per token, at every evaluation step:
      SR2-NC against SR2 (no content term in the context channels; to step 19,500, the run is in progress) and
      SR2-NP-AT against SR2-NP (input table and head frozen at closed-form tables; the whole run).
  (b) the twin's step with the same training loss, as a share of the arm's step, over the stable phase of the
      learning rate (fits of the logged training losses; see debug/deficit_curves.py).

Numbers are read from notebooks/conservative_arch/scaleup/results/pair_force_without_content/
deficit_curves_nc_and_at.json (debug/deficit_curves.py). Steps and losses only.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "notebooks/conservative_arch/scaleup/results/pair_force_without_content"
OUT = HERE / "pair_force_without_content"
OUT.mkdir(exist_ok=True)

INK, MUTED = "#1F2937", "#6B7280"
BLUE, AMBER = "#2563EB", "#D97706"                      # no content term, frozen tables (validated pair)
DECAY = 21.125                                          # the learning rate decays from this step, in thousands

R = json.loads((RES / "deficit_curves_nc_and_at.json").read_text())["pairs"]
NC, AT = R["SR2-NC against SR2"], R["SR2-NP-AT against SR2-NP"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, which="major", axis="y", color="#E5E7EB", lw=0.8)
    ax.set_axisbelow(True)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})

# (a) the paired gap in validation loss
LO = -0.12
for P, c in ((AT, AMBER), (NC, BLUE)):
    s = np.array(P["val_steps"]) / 1000; g = np.array(P["val_gap"])
    a1.plot(s, g, color=c, lw=2, marker="o", ms=3.5, mfc=c, mec="white", mew=0.6)
a1.axhline(0, color=MUTED, lw=1)
a1.axvline(DECAY, color=MUTED, lw=1, ls=":")
a1.text(DECAY + 0.3, LO + 0.012, "learning rate\ndecays from here", color=MUTED, fontsize=9.5, va="bottom")
a1.annotate("frozen tables\n(SR2-NP-AT against SR2-NP)", xy=(10.0, 0.133), xytext=(6.2, 0.205), color=INK, fontsize=10,
            ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a1.annotate("no content term\n(SR2-NC against SR2),\nto step 19,500", xy=(13.0, 0.143), xytext=(15.6, 0.045), color=INK,
            fontsize=10, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a1.annotate("ahead by 0.77 nats\nat step 500", xy=(1.55, LO), xytext=(3.4, -0.085), color=INK, fontsize=9.5,
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
a1.set_xlim(0, 33); a1.set_ylim(LO, 0.26)
a1.set_xlabel("training step (thousands)", color=INK)
a1.set_ylabel("arm's validation loss above its twin's (nats per token)", color=INK)
a1.set_title("(a) How far each arm trails its twin")
style(a1)

# (b) the twin's step with the same training loss, as a share of the arm's step
for P, c, lab in ((AT, AMBER, "frozen tables"), (NC, BLUE, "no content term")):
    b = np.array(P["steps_behind"], dtype=float)
    a2.plot(b[:, 0] / 1000, b[:, 2], color=c, lw=2, label=lab)
a2.axhline(0.5, color=MUTED, lw=1, ls=":")
a2.text(4.2, 0.51, "half the steps", color=MUTED, fontsize=9.5, va="bottom")
a2.set_xlim(4, 21.2); a2.set_ylim(0.4, 1.0)
a2.set_xlabel("arm's training step (thousands)", color=INK)
a2.set_ylabel("twin's step with the same training loss,\nas a share of the arm's step", color=INK)
a2.set_title("(b) The same deficit, in training steps")
a2.legend(frameon=False, loc="upper right", labelcolor=INK)
style(a2)

fig.tight_layout()
fig.savefig(OUT / "two_deficits.png", dpi=150, bbox_inches="tight", facecolor="white")
print("wrote", OUT / "two_deficits.png")
