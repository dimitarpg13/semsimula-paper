"""Figure for depth_ladder/FO_b_PMX_K16_at_2B_Two_Layers.md (2026-12-31).

Generates figures/first_order_2b/fo2b_order_gap.png: how far each first-order model at 2.13B tokens is from its
second-order twin over the run, in hundredths of a nat per token.

  with 16 wells:  FO-b-PMX-K16-2B's validation loss less PMX-K16-2B's;
  without wells:  FO-b-2B's validation loss less SR2-2B's.

The twins see the same batches and are evaluated on the same windows at the same 260 steps. Numbers are read from
the four runs' printed training logs in notebooks/conservative_arch/scaleup/results/. Steps and losses only.
"""

import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "notebooks/conservative_arch/scaleup/results"
OUT = HERE / "first_order_2b"
HEAD = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_"
TAIL = "_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn"
LOGS = {
    "SR2-2B": ("sr2_st130000_L2probe", "L2_SR2-2B_OWT_130Ksteps_training_output.txt"),
    "FO-b-2B": ("sr2_fob_st130000_L2probe", "L2_FO-b_2B_OWT_130Ksteps_output.txt"),
    "PMX-K16-2B": ("pm16_pmx16_sr2_st130000_L2probe", "L2_PMX-K16_2B_OWT_130Ksteps_output.txt"),
    "FO-b-PMX-K16-2B": ("pm16_pmx16_sr2_fob_st130000_L2probe", "L2_FO-b-PMX-K16_2B_OWT_130Ksteps_output.txt"),
}
INK, MUTED = "#1F2937", "#6B7280"
BLUE, AMBER = "#2563EB", "#D97706"                      # with 16 wells, without wells
WARM, STABLE, LAST = 6500, 84500, 130000


def val(name):
    tag, fname = LOGS[name]
    out = {}
    for line in (RES / f"{HEAD}{tag}{TAIL}" / fname).read_text(errors="replace").splitlines():
        m = re.search(r">>> EVAL step\s+([\d,]+)\s+val_loss=([\d.]+)", line)
        if m:
            out[int(m.group(1).replace(",", ""))] = float(m.group(2))
    assert sorted(out) == list(range(500, LAST + 1, 500)), (name, len(out))
    return out


V = {n: val(n) for n in LOGS}
steps = np.arange(500, LAST + 1, 500)
wells = np.array([100 * (V["FO-b-PMX-K16-2B"][s] - V["PMX-K16-2B"][s]) for s in steps])
plain = np.array([100 * (V["FO-b-2B"][s] - V["SR2-2B"][s]) for s in steps])
for name, g in (("with 16 wells", wells), ("without wells", plain)):
    print(f"{name}: smallest {g.min():+.2f} at step {steps[g.argmin()]:,}, largest {g.max():+.2f} at step {steps[g.argmax()]:,}, "
          f"last three {np.round(g[-3:], 2)}")

fig, ax = plt.subplots(figsize=(8.8, 4.8))
ax.axvspan(0, WARM / 1000, color="#F3F4F6", lw=0)
ax.axvspan(STABLE / 1000, LAST / 1000, color="#F3F4F6", lw=0)
for x, label in ((62.0, "constant learning rate"), (0.5 * (STABLE + LAST) / 1000, "decay")):
    ax.text(x, 10.3, label, color=MUTED, fontsize=9.5, ha="center", va="top")
ax.axhline(0, color=MUTED, lw=1)
ax.axvline(32.5, color=MUTED, lw=0.9, ls=(0, (4, 3)))
ax.text(33.3, -10.6, "the 0.53B-token runs\nend at step 32,500", color=MUTED, fontsize=9, va="bottom", ha="left")
ax.plot(steps / 1000, plain, color=AMBER, lw=1.8, label="without wells: FO-b-2B less SR2-2B")
ax.plot(steps / 1000, wells, color=BLUE, lw=1.8, label="with 16 wells: FO-b-PMX-K16-2B less PMX-K16-2B")
ax.annotate("steps 9,000 to 10,000", xy=(9.6, -3.0), xytext=(13.5, -4.3), color=INK, fontsize=9.5, ha="left",
            va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("steps 45,500 to 49,500", xy=(46.3, 2.4), xytext=(50.5, -3.2), color=INK, fontsize=9.5, ha="left",
            va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.text(129.5, wells[-1] + 0.75, "with 16 wells", color=INK, fontsize=9.5, ha="right", va="bottom")
ax.text(129.5, 1.15, "without wells", color=INK, fontsize=9.5, ha="right", va="top")
ax.text(129.5, 8.7, "above the line: second order ahead", color=MUTED, fontsize=9.5, va="top", ha="right")
ax.text(129.5, -1.2, "below the line: first order ahead", color=MUTED, fontsize=9.5, va="top", ha="right")
ax.set_xlim(0, 131); ax.set_ylim(-11.5, 10.5)
ax.set_xlabel("training step (thousands)", color=INK)
ax.set_ylabel("first-order validation loss less second-order\n(hundredths of a nat per token)", color=INK)
ax.set_title("First order against second order at 2.13B tokens: the gap over the run")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED, labelcolor=INK)
ax.grid(True, which="major", axis="y", color="#E5E7EB", lw=0.8)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=9.5)
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fo2b_order_gap.png", dpi=150, facecolor="white")
print("wrote", (OUT / "fo2b_order_gap.png").relative_to(HERE.parent.parent))
