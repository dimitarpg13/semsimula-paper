"""Figure for expressivity/The_v0_Class_Test.md (2026-12-15). Writes figures/expressivity/v0_class.png:

  left, middle   the window curve of SR2-NP-L8 and of SR2-NP-L8-2B: the change of the per-token loss against the
                 model as trained when the channels' content term is kept only for the last W positions (W = 0 is the
                 v0 twin), one line per position band. Points at zero, where the window covers the band's whole
                 history, are not drawn on the logarithmic axis.
  right          the copy test: the loss on the second copy of n random tokens, as trained, with the content read cut
                 to 64 positions, for the v0 twin, and for the matched GPT-2s.

Reads v0_class_test.py's JSON outputs from notebooks/conservative_arch/scaleup/results/v0_class/; a model whose
output is absent is skipped.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
RAMP4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]       # ordinal blue ramp: position bands, light = earliest
C1, C2, C3 = "#257de0", "#f47230", "#00b894"                # categorical slots 1-3 (validated, light surface)
HERE = Path(__file__).resolve().parent
OUT = HERE / "expressivity"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/v0_class"
MODELS = (("sr2_np_l8", "SR2-NP-L8 (0.53B tokens)", "GPT-2 W2"), ("sr2_np_l8_2b", "SR2-NP-L8-2B (2.13B tokens)", "GPT-2 G2B"))
WGRID = [0, 4, 16, 64, 128, 256]
BANDS = ["1-63", "64-127", "128-255", "256-511"]


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def main():
    data = {k: json.loads((RES / f"v0_class_{k}.json").read_text())
            for k, _, _ in MODELS if (RES / f"v0_class_{k}.json").exists()}
    if not data:
        print("no v0_class outputs; nothing drawn")
        return
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
    x = np.arange(len(WGRID))
    for ax, (key, title, _) in zip(axes[:2], MODELS):
        style(ax)
        ax.set_title(title)
        if key not in data:
            ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", color=MUTED)
            continue
        wc = data[key]["window_curve"]
        for b, col in zip(BANDS, RAMP4):
            m = np.array([wc[str(W)][b]["d_ce"][0] for W in WGRID])
            se = np.array([wc[str(W)][b]["d_ce"][1] for W in WGRID])
            ok = m > 1e-6
            ax.errorbar(x[ok], m[ok], yerr=se[ok], color=col, lw=2, marker="o", ms=8, capsize=3,
                        label=f"positions {b.replace('-', '–')}")
        ax.set_yscale("log")
        ax.set_xticks(x, ["0 (twin)"] + [str(W) for W in WGRID[1:]])
        ax.set_xlabel("content window W (positions)")
        ax.set_ylabel("loss change against the model as trained (nats)")
        ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax = axes[2]
    style(ax)
    ax.set_title("Copy test: second copy of n random tokens")
    ns = [32, 64, 128, 192]
    for key, title, gname in MODELS:
        if key not in data:
            continue
        ls = "-" if key == "sr2_np_l8" else "--"
        short = "0.5B" if key == "sr2_np_l8" else "2B"
        cp = data[key]["copy"]
        for k, col in (("model", C1), ("W64", C2), ("W0", MUTED), ("gpt2", C3)):
            if k not in cp[str(ns[0])]:
                continue
            m = [cp[str(n)][k]["second"][0] for n in ns]
            se = [cp[str(n)][k]["second"][1] for n in ns]
            ax.errorbar(ns, m, yerr=se, color=col, ls=ls, lw=2, marker="o", ms=7, capsize=3)
    first = np.mean([data[k]["copy"][str(n)]["model"]["first"][0] for k in data for n in ns])
    ax.axhline(first, color=MUTED, lw=1, ls=":")
    ax.text(ns[0], first + 0.25, "first copy (unpredictable)", color=MUTED, fontsize=9)
    ax.set_xticks(ns)
    ax.set_xlabel("n, the length of the string and the distance to its copy")
    ax.set_ylabel("loss on the second copy (nats)")
    ax.set_ylim(0, 13.5)
    from matplotlib.lines import Line2D
    what = [Line2D([], [], color=c, lw=2, marker="o", ms=7, label=l) for c, l in
            ((C1, "as trained"), (C2, "content window 64"), (MUTED, "v0 twin"), (C3, "matched GPT-2"))]
    scale = [Line2D([], [], color=INK, lw=2, ls="-", label="0.53B tokens (GPT-2 W2)"),
             Line2D([], [], color=INK, lw=2, ls="--", label="2.13B tokens (GPT-2 G2B)")]
    leg = ax.legend(handles=what, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.add_artist(leg)
    ax.legend(handles=scale, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 0.62))
    fig.tight_layout()
    fig.savefig(OUT / "v0_class.png", bbox_inches="tight")
    print("wrote", OUT / "v0_class.png")


if __name__ == "__main__":
    main()
