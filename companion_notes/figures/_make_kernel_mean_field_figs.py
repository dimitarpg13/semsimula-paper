"""Figures for mean_field/Kernel_Mean_Field_Pair_Force.md (test KM-A, 2026-12-18).

Generates PNGs into figures/mean_field_kernel/:

  km_rho.png        -- rho, the fraction of the cost of switching the pair force off that each field recovers when it
                       stands in for the trained routed force in every layer, per variant, for F3.1 and FO-b-PMX-K16;
                       error bars are one standard error of the substitution cost over windows, divided by the cost
                       of switching the force off.
  km_subsample.png  -- the median relative change of the force per token when a fixed random half of the earlier
                       positions is removed, against position, for the routed force, the exact kernel field and the
                       field with 256 random features; one panel per model, solid layer 0, dashed layer 1.

Numbers are read from notebooks/conservative_arch/scaleup/results/mean_field_kernel/kernel_mean_field_probe_<name>.json
(debug/kernel_mean_field_probe.py).
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "notebooks/conservative_arch/scaleup/results/mean_field_kernel"
OUT = HERE / "mean_field_kernel"
OUT.mkdir(exist_ok=True)

MODELS = [("F3.1", "f31_owt", "#16A34A"), ("FO-b-PMX-K16", "fobk16_owt", "#7C3AED")]   # Probe A's colours
R = {n: json.loads((RES / f"kernel_mean_field_probe_{s}.json").read_text()) for n, s, _ in MODELS}
VARIANTS = [("kernel", "exact\nkernel"), ("gauss", "separable,\nexact Gaussian"), ("rff16", "16\nfeatures"),
            ("rff64", "64\nfeatures"), ("rff256", "256\nfeatures")]


def rho():
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    x = np.arange(len(VARIANTS)); w = 0.36
    for k, (name, _, col) in enumerate(MODELS):
        sub, off = R[name]["substitution"], R[name]["off"]
        c_off = off["all"][0] if isinstance(off["all"], list) else off["all"]
        y = [sub[v]["rho"]["all"] for v, _ in VARIANTS]
        e = [sub[v]["cost"]["all"][1] / c_off for v, _ in VARIANTS]
        xs = x + (k - 0.5) * w
        ax.bar(xs, y, w - 0.04, color=col, label=name, yerr=e, capsize=3, ecolor="#374151",
               error_kw={"lw": 1})
        for xi, yi, ei in zip(xs, y, e):
            ax.text(xi, yi + ei + 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(1.0, color="black", lw=1)
    ax.text(len(VARIANTS) - 0.45, 1.02, "the trained routed force", ha="right", va="bottom", fontsize=9)
    ax.axhline(0.0, color="#6B7280", lw=0.8)
    ax.text(len(VARIANTS) - 0.45, -0.02, "the pair force switched off", ha="right", va="top", fontsize=9,
            color="#374151")
    ax.set_xticks(x, [lab for _, lab in VARIANTS])
    ax.set_ylabel("fraction of the switch-off cost recovered")
    ax.set_ylim(-0.12, 1.65)
    ax.set_title("The field in place of the routed pair force, every layer (64 windows of 512 tokens)")
    ax.legend(loc="upper right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "km_rho.png"); plt.close(fig)


def subsample():
    centres = np.array([(16 + 31) / 2, (32 + 63) / 2, (64 + 127) / 2, (128 + 255) / 2, (256 + 511) / 2])
    lines = [("routed", "trained routed force (top 16)", "#6B7280"), ("kernel", "exact kernel field", "#2563EB"),
             ("rff256", "field, 256 features", "#D97706")]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)
    for ax, (name, _, _) in zip(axes, MODELS):
        S = R[name]["subsample"]
        for key, lab, col in lines:
            for l, ls in (("0", "-"), ("1", "--")):
                y = S[key][l]["median_by_bin"]
                ax.plot(centres, y, ls=ls, color=col, lw=2, marker="o", ms=5,
                        label=f"{lab}, layer {l}" if name == MODELS[0][0] else None)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(centres, ["16–31", "32–63", "64–127", "128–255", "256–511"])
        ax.minorticks_off()
        ax.set_xlabel("position")
        ax.set_title(name)
        ax.grid(True, which="major", color="#E5E7EB", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("median relative change of the force\nwhen half the earlier positions are removed")
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(OUT / "km_subsample.png"); plt.close(fig)


if __name__ == "__main__":
    rho(); subsample()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
