"""Figures for depth_ladder/The_Depth_Knob_Screen.md (2026-12-10).

Read from notebooks/conservative_arch/scaleup/results/<SR2-NP-L8-LN0 tag>/layernorm/, the outputs of
refinement_flow_confirmation.py knob=4,5,7,10,14,21,28 on the step-22,500 checkpoint (the screen's branch point) and
on the best checkpoint (step 31,000). Writes into figures/depth_knob/:
  knob_baseline.png  the depth-knob walk before any training on it: layer 0 as trained, then N steps of 7/N layer
                     units over layers 1 to 7 with the depth code at each step's midpoint. Left, the penalty
                     ln(PPL_N / PPL_7) in nats; right, the kinetic energy of the steps after layer 0. Both checkpoints.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
# One model at two training steps: an ordinal blue ramp, light = earlier (validated, light surface).
LIGHT, DARK = "#84b9f3", "#1757ac"
HERE = Path(__file__).resolve().parent
OUT = HERE / "depth_knob"
OUT.mkdir(exist_ok=True)
RES = (HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
       / ("cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro"
          "_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn")
       / "layernorm")
CKPTS = (("step 22,500 (branch point)", "step22500", LIGHT), ("step 31,000 (best)", "best", DARK))


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def knob(stem):
    d = json.loads((RES / f"refinement_flow_confirmation_sr2-np-l8-ln0-{stem}-knob.json").read_text())["knob"]
    ns = sorted(int(n) for n in d["loss"])
    pen = [d["loss"][str(n)] - d["loss"]["7"] for n in ns]
    ke = [d["ke"][str(n)] for n in ns]
    return ns, pen, ke


def baseline():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, stem, colour in CKPTS:
        ns, pen, ke = knob(stem)
        a.plot(ns, pen, "-o", color=colour, lw=2, ms=7, mec="white", mew=1.5, label=label)
        b.plot(ns, ke, "-o", color=colour, lw=2, ms=7, mec="white", mew=1.5, label=label)
    for ax in (a, b):
        style(ax)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([4, 5, 7, 10, 14, 21, 28])
        ax.set_xticklabels(["4", "5", "7", "10", "14", "21", "28"])
        ax.set_xlabel("steps N over layers 1 to 7 (7 = trained)", color=INK)
        ax.axvline(7, color=MUTED, lw=1, ls=":")
    a.set_ylabel("penalty, nats", color=INK)
    a.set_title("Penalty against the trained walk")
    b.set_ylabel("kinetic energy", color=INK)
    b.set_title("Kinetic energy after layer 0")
    b.set_ylim(0, None)
    a.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "knob_baseline.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote knob_baseline.png")


if __name__ == "__main__":
    baseline()
