"""Figure for layernorm/Earlier_Readings_Reconciled.md (2026-12-12): where the per-layer kinetic energy goes.

Read from notebooks/conservative_arch/scaleup/results/: kinetic_decay_<name>.json in the layernorm/ folders of
SR2-NP-L8 and SR2-NP-L8-LN0 (best checkpoints, debug/kinetic_decay_split.py), and kinetic_decay_splm-baseline.json in
semsimula_gamma_diagnostic/ (the earlier study's model, the same script's splm-profile mode). Writes into
figures/layernorm/:
  kinetic_split.png  left: per layer, the work the forces do over the energy friction removes along the step, W / D;
                     above 1 the kinetic energy grows. Right: per layer, the share of the step's displacement energy
                     the projection's removal takes away, 1 - T_D / T_D,pre; layer 0, where the projection carries the
                     embedding onto the sphere, is left out.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#2f9e66"
HERE = Path(__file__).resolve().parent
OUT = HERE / "layernorm"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
TAIL = "_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn"
HEAD = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2"
GEN3 = (("SR2-NP-L8 (projection at every layer)", RES / (HEAD + TAIL) / "layernorm/kinetic_decay_sr2-np-l8-0p5b-best.json",
         ORANGE, "o"),
        ("SR2-NP-L8-LN0 (projection at layer 0 only)",
         RES / (HEAD + "_ln0_ro" + TAIL) / "layernorm/kinetic_decay_sr2-np-l8-ln0-best.json", BLUE, "s"))
SPLM = RES / "semsimula_gamma_diagnostic/kinetic_decay_splm-baseline.json"


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


def main():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for name, path, col, mk in GEN3:
        r = json.loads(path.read_text())
        lays = list(range(1, r["L"]))
        a1.plot(lays, [r["layers"][str(i)]["work_over_friction"] for i in lays], color=col, marker=mk, lw=2, ms=7,
                label=name)
        a2.plot(lays, [r["layers"][str(i)]["projection_removes"] for i in lays], color=col, marker=mk, lw=2, ms=7,
                label=name)
    s = json.loads(SPLM.read_text())
    a1.plot([q["layer"] for q in s["layers"]], [q["W_over_D"] for q in s["layers"]], color=GREEN, marker="^", lw=2,
            ms=7, label="original SPLM, the earlier study's model (L = 6)")
    a1.axhline(1.0, color=MUTED, lw=1.2, ls="--")
    a1.text(5.3, 0.55, "dashed: the forces put back\nexactly what friction removes", color=MUTED, va="center", fontsize=9)
    a1.set_xlim(0.7, 7.3)
    a1.set_xticks(range(1, 8))
    a1.set_ylim(0, 6)
    a1.set_xlabel("layer step")
    a1.set_ylabel("forces' work / friction's removal, W / D")
    a1.set_title("The forces offset the friction, with or without the projection")
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a2.set_xlim(0.7, 7.3)
    a2.set_ylim(-0.05, 1.0)
    a2.set_xlabel("layer step")
    a2.set_ylabel("share of the step's displacement energy removed")
    a2.set_title("The projection acts on the position")
    a2.legend(frameon=False, fontsize=9, loc="center right")
    for ax in (a1, a2):
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "kinetic_split.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote kinetic_split.png")


if __name__ == "__main__":
    main()
