"""Figures for expressivity/The_Writing_Gradient_Tests.md.

Figure 1, figures/expressivity/writing_gradient_tests_1_3.png:

  left    test 1: the writing term over the gradient training follows, norm of the mean over 50 batches, one dot per
          seed (log scale); hollow dots: the same models at initialisation
  middle  test 2: the median ratio r(t, s) by lag bin, median over seeds, the spread over seeds as a band (log scale);
          the dotted line is the horizon threshold 0.1
  right   test 3: probe accuracy for the bracket below the top, by the number of closed pairs between it and position t
          (the pair closed at t included), median over seeds with the spread as a band; the dashed black line is the
          counts-only ceiling on the same positions

Figure 2, figures/expressivity/writing_gradient_test_4.png, one panel per arm: the change in validation loss (first 500
validation strings) over the 1,000 steps of test 4, from the trained as-built model, one line per seed; solid: continued
with the live twin (the exact gradient), dashed grey: continued as built. Step 0 is the last logged validation loss of the
original training (the same weights and the same 500 strings). The dotted line is the median context-trained model of the
Dyck test, relative to the median as-built model, on the same strings.

Reads notebooks/conservative_arch/detached_context/results/wg/*.json, results/switch/*.json and the training logs in
notebooks/conservative_arch/dyck_gen1/results/logs/.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DC = HERE.parents[1] / "notebooks/conservative_arch/detached_context"
WG = DC / "results/wg"
SW = DC / "results/switch"
LOGS = DC.parent / "dyck_gen1/results/logs"
sys.path.insert(0, str(DC))
sys.path.insert(1, str(DC.parent / "dyck_gen1"))
from dyck_tasks import make_splits, annotate, bag_bound_positions  # noqa: E402
from writing_gradient import below_top, WW_PAIR_BINS, CH_BINS      # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
C = ["#3B82F6", "#DC2626", "#059669", "#F59E0B", "#7C3AED"]          # the repository's fixed categorical order
OUT = HERE / "expressivity"
OUT.mkdir(exist_ok=True)

# the same colours as the Dyck figure; the trained-context arms share their as-built arm's colour, dashed
ARMS = {
    "splm":  ("SPLM (original)", C[0], "-", "o"),
    "sarf":  ("SARF-faithful SPLM", C[1], "-", "s"),
    "r6h1":  ("R6.h.1 (K-EMA)", C[2], "-", "^"),
    "r6e":   ("R6.e (LegT)", C[3], "-", "D"),
    "r6i":   ("R6.i (S4D)", C[4], "-", "v"),
    "sarfg": ("SARF-faithful SPLM, context trained", C[1], "--", "s"),
    "r6h1g": ("R6.h.1, context trained", C[2], "--", "^"),
}
SEEDS = (0, 1, 2)


def load(kind, arm, seed, init=False):
    p = WG / f"{kind}_{arm}_s{seed}{'_init' if init else ''}.json"
    return json.loads(p.read_text()) if p.exists() else None


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def ceiling_by_pairs():
    """Counts-only ceiling on the test positions of test 3, by closed-pair bin (the same selection as run_ww)."""
    x, _ = make_splits()["deep"]
    ann = annotate(x)
    btype, bpos = below_top(x)
    rows, cols = np.nonzero(ann["memory"] & (ann["depth"] >= 2))
    pairs = (cols - bpos[rows, cols] - 1) // 2
    bound = bag_bound_positions(ann)[rows, cols]
    test = rows >= 1000
    return [float(bound[test & (pairs >= lo) & (pairs <= hi)].mean()) for lo, hi in WW_PAIR_BINS]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.1, 1.1]})

    # test 1
    ax = axes[0]
    style(ax)
    order = list(ARMS)
    ys = np.arange(len(order))[::-1]
    for y, arm in zip(ys, order):
        name, col, ls, mk = ARMS[arm]
        tr = [load("ws", arm, s)["groups"]["all"]["w_over_g_det"] for s in SEEDS if load("ws", arm, s)]
        ax.scatter(tr, [y] * len(tr), color=col, marker=mk, s=60, zorder=3, edgecolor="white", lw=0.8)
        ax.plot([np.median(tr)] * 2, [y - 0.3, y + 0.3], color=col, lw=2, ls=ls, zorder=2)
        ini = [r["groups"]["all"]["w_over_g_det"] for r in (load("ws", arm, s, init=True) for s in SEEDS) if r]
        if ini:
            ax.scatter(ini, [y] * len(ini), facecolor="none", edgecolor=col, marker=mk, s=60, lw=1.4, zorder=3)
    ax.axvline(1.0, color=MUTED, ls=":", lw=1)
    ax.text(1.05, ys[-1] - 0.75, "writing = reading", color=MUTED, fontsize=9, va="center")
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 30)
    ax.set_ylim(ys[-1] - 1.0, ys[0] + 0.6)
    ax.set_yticks(ys, [ARMS[a][0] for a in order])
    ax.set_xlabel("writing term / gradient followed (norms of the means)")
    ax.set_title("Test 1: the gradient the detach drops", loc="left")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], facecolor="none", edgecolor=MUTED, marker="o", s=60, lw=1.4, label="at initialisation")
    ax.scatter([], [], color=MUTED, marker="o", s=60, label="trained (line: median)")
    ax.legend(loc="lower left", frameon=False, fontsize=9)

    # test 2
    ax = axes[1]
    style(ax)
    xs = np.arange(len(CH_BINS))
    for arm, (name, col, ls, mk) in ARMS.items():
        prof = np.array([[b["median"] for b in load("ch", arm, s)["profile"]] for s in SEEDS if load("ch", arm, s)])
        ax.plot(xs, np.median(prof, axis=0), ls=ls, marker=mk, color=col, lw=2, ms=8, label=name, zorder=3)
        ax.fill_between(xs, prof.min(axis=0), prof.max(axis=0), color=col, alpha=0.12, lw=0)
    ax.axhline(0.1, color=MUTED, ls=":", lw=1)
    ax.text(xs[-1], 0.108, "horizon threshold 0.1", color=MUTED, fontsize=9, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.08, 2.2)
    ticks = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xticks(xs, [f"{lo}–{hi}" for lo, hi in CH_BINS])
    ax.set_xlabel("lag t − s (positions)")
    ax.set_ylabel("median r(t, s)")
    ax.set_title("Test 2: how far back the exact gradient reaches", loc="left")

    # test 3
    ax = axes[2]
    style(ax)
    xs = np.arange(len(WW_PAIR_BINS))
    for arm in ("sarf", "sarfg", "r6h1", "r6h1g"):
        name, col, ls, mk = ARMS[arm]
        acc = np.array([[v[1] for v in load("ww", arm, s)["targets"]["below_top"]["by_closed_pairs"].values()]
                        for s in SEEDS if load("ww", arm, s)])
        ax.plot(xs, np.median(acc, axis=0), ls=ls, marker=mk, color=col, lw=2, ms=8, zorder=3)
        ax.fill_between(xs, acc.min(axis=0), acc.max(axis=0), color=col, alpha=0.12, lw=0)
    ax.plot(xs, ceiling_by_pairs(), ls=(0, (5, 3)), color=INK, lw=1.6, zorder=4, label="counts-only ceiling")
    ax.set_xticks(xs, [f"{lo}" if lo == hi else f"{lo}–{hi}" for lo, hi in WW_PAIR_BINS])
    ax.set_xlabel("closed pairs between the bracket below the top and t")
    ax.set_ylabel("probe accuracy (test half)")
    ax.set_ylim(0.55, 1.0)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_title("Test 3: the bracket below the top, read from the context", loc="left")

    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("The writing gradient on the trained Gen 1 Dyck models", fontsize=13, fontweight="bold")
    path = OUT / "writing_gradient_tests_1_3.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"wrote {path}")
    print("counts-only ceiling by closed-pair bin:", [round(v, 3) for v in ceiling_by_pairs()])


def last_val500(arm, seed):
    """Validation loss on the first 500 strings at the last step of the original training, from its log."""
    text = (LOGS / f"main_{arm}_s{seed}_lr0.003.log").read_text()
    return float(re.findall(r"step 4000 train \S+ val (\S+)", text)[-1])


def test4():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained", sharey=True)
    for ax, arm, ref in zip(axes, ("sarf", "r6h1"), ("sarfg", "r6h1g")):
        style(ax)
        name, col = ARMS[arm][0], ARMS[arm][1]
        for seed in SEEDS:
            v0 = last_val500(arm, seed)
            for mode, c, ls in (("live", col, "-"), ("asbuilt", MUTED, "--")):
                run = json.loads((SW / f"{arm}_s{seed}_{mode}.json").read_text())
                pts = [(0, 0.0)] + [(e["step"], e["val_loss_500"] - v0) for e in run["log"] if "val_loss_500" in e]
                x, y = zip(*pts)
                ax.plot(x, y, color=c, ls=ls, lw=2, marker="o", ms=5, zorder=3)
                if arm == "r6h1" and seed == 2 and mode == "asbuilt":   # the one control that rises (see §7.4)
                    ax.annotate("seed 2", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                                color=MUTED, fontsize=9, va="center")
        gap = np.median([last_val500(ref, s) for s in SEEDS]) - np.median([last_val500(arm, s) for s in SEEDS])
        ax.axhline(gap, color=INK, ls=":", lw=1.4)
        ax.text(20, gap + 0.002, f"{ARMS[ref][0]} (median)", color=INK, fontsize=9, va="bottom")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlim(0, 1100)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_xlabel("steps after the end of as-built training")
        ax.set_title(name, loc="left")
    axes[0].set_ylabel("change in validation loss")
    axes[0].plot([], [], color=MUTED, ls="-", lw=2, label="continued with the live twin (exact gradient; arm colour)")
    axes[0].plot([], [], color=MUTED, ls="--", lw=2, label="continued as built (control)")
    fig.legend(loc="outside lower center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Test 4: switching the writing gradient on after training", fontsize=13, fontweight="bold")
    path = OUT / "writing_gradient_test_4.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
    test4()
