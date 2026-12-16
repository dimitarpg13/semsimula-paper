"""Figure for expressivity/The_Dyck_Test_of_the_Gen1_SPLM.md. Writes figures/expressivity/dyck_gen1.png:

  left    top accuracy at memory positions on the deep test, by depth bin
  middle  the same, by back distance (from the closing bracket to the position just before the opening bracket it
          closes: the latest earlier position with the same depth and the same top)
  right   overall, one row per arm, seeds as dots and the median as a bar

Medians over the seeds, the spread over seeds as a band (left, middle). The counts-only ceiling (the best any model
that sees only the bracket counts can do, section 2.4 of the note) is the black dashed line; chance is 1/2.
Reads notebooks/conservative_arch/dyck_gen1/results/main/*.json; an arm without runs is skipped.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DYCK = HERE.parents[1] / "notebooks/conservative_arch/dyck_gen1"
sys.path.insert(0, str(DYCK))
from dyck_tasks import make_splits, annotate, bag_bound_positions, summarise, DEPTH_BINS, LAG_BINS  # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
C = ["#3B82F6", "#DC2626", "#059669", "#F59E0B", "#7C3AED"]          # the repository's fixed categorical order
GREY_D, GREY_L = "#374151", "#9CA3AF"                               # the two baselines
OUT = HERE / "expressivity"
OUT.mkdir(exist_ok=True)

# arm: (label, colour, line style, marker). The trained-context arms share their as-built arm's colour, dashed.
ARMS = {
    "splm":  ("SPLM (original)", C[0], "-", "o"),
    "sarf":  ("SARF-faithful SPLM", C[1], "-", "s"),
    "r6h1":  ("R6.h.1 (K-EMA)", C[2], "-", "^"),
    "r6e":   ("R6.e (LegT)", C[3], "-", "D"),
    "r6i":   ("R6.i (S4D)", C[4], "-", "v"),
    "sarfg": ("SARF-faithful SPLM, context trained", C[1], "--", "s"),
    "r6h1g": ("R6.h.1, context trained", C[2], "--", "^"),
    "gpt":   ("transformer", GREY_D, "-", "P"),
    "lstm":  ("LSTM", GREY_L, "-", "X"),
}


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def main():
    runs = {}
    for arm in ARMS:
        rs = [json.loads(p.read_text()) for p in sorted((DYCK / "results/main").glob(f"{arm}_s*_lr*.json"))]
        rs = [r for r in rs if r.get("arm") == arm and "deep" in r]
        if rs:
            runs[arm] = rs
    if not runs:
        print("no main runs; nothing drawn")
        return
    x, _ = make_splits(n_train=10)["deep"]
    ann = annotate(x)
    ceil = summarise(bag_bound_positions(ann), ann, ann["memory"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    panels = ((axes[0], "by_depth", DEPTH_BINS, "depth of the stack"),
              (axes[1], "by_back", LAG_BINS, "back distance (positions)"))
    for ax, key, bins, xlabel in panels:
        style(ax)
        labels = [f"{lo}" if lo == hi else f"{lo}–{hi}" for lo, hi in bins]
        xs = np.arange(len(bins))
        for arm, rs in runs.items():
            name, col, ls, mk = ARMS[arm]
            vals = np.array([[r["deep"]["memory"][key][f"{lo}-{hi}"][1] for lo, hi in bins] for r in rs], float)
            med = np.nanmedian(vals, axis=0)
            ax.plot(xs, med, ls=ls, marker=mk, color=col, lw=2, ms=8, label=name, zorder=3)
            if len(rs) > 1:
                ax.fill_between(xs, np.nanmin(vals, axis=0), np.nanmax(vals, axis=0), color=col, alpha=0.12, lw=0)
        cv = [ceil[key][f"{lo}-{hi}"][1] for lo, hi in bins]
        ax.plot(xs, cv, ls=(0, (5, 3)), color=INK, lw=1.6, label="counts-only ceiling", zorder=4)
        ax.axhline(0.5, color=MUTED, lw=1, ls=":")
        ax.text(xs[-1] + 0.15, 0.5, "chance", color=MUTED, va="center", fontsize=9)
        ax.set_xticks(xs, labels)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.45, 1.02)
        ax.set_ylabel("top accuracy (deep test)")
    axes[0].set_title("By depth")
    axes[1].set_title("By back distance")

    ax = axes[2]
    style(ax)
    order = [a for a in ARMS if a in runs]
    ys = np.arange(len(order))[::-1]
    for y, arm in zip(ys, order):
        name, col, ls, mk = ARMS[arm]
        accs = [r["deep"]["memory"]["acc"] for r in runs[arm]]
        ax.barh(y, np.median(accs) - 0.45, left=0.45, height=0.6, color=col, alpha=0.35 if ls == "--" else 0.6,
                hatch="//" if ls == "--" else None, edgecolor=col, lw=0)
        ax.scatter(accs, [y] * len(accs), color=col, marker=mk, s=40, zorder=3, edgecolor="white", lw=0.8)
        ax.text(0.452, y, f" {np.median(accs):.3f}", va="center", ha="left", fontsize=9, color=INK)
    ax.axvline(ceil["acc"], color=INK, ls=(0, (5, 3)), lw=1.6)
    ax.axvline(0.5, color=MUTED, ls=":", lw=1)
    ax.set_yticks(ys, [ARMS[a][0] for a in order])
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("top accuracy (deep test)")
    ax.set_title("Overall")
    ax.grid(axis="y", visible=False)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Dyck-2 to depth 12: which bracket must close next, at positions where it was opened earlier",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = OUT / "dyck_gen1.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
