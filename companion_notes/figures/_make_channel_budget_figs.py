"""Figures for pair_force_without_content/11_The_Budget_of_a_Moving_Average_Bank.md (2026-12-30).

Generates PNGs into figures/pair_force_without_content/:

  channel_budget.png -- computed, no training. For the moving-average banks of three models (the common starting
                        decays, SR2-NP-NC-XF at its last logged step, SR2-NP-NC-XF-L8 at step 8,400), over the 511
                        earlier tokens of a 512-token window:
                        (a) the share of a source's state that the best linear read of the five summaries recovers,
                            against the source's distance;
                        (b) the same shares added up from distance 1 outward: where the five units of budget lie.
  recall_test.png    -- the recall test (trained on CPU, three seeds per point).
                        (a) the share of the wanted value recovered against the number of items in the window, for
                            five moving averages and for content-addressed channels (five and one), with the bound
                            min(5, n) / n that no reader of five moving averages can exceed and the level 1 / n of a
                            reader that returns the mean of all the values;
                        (b) the same share by the distance to the wanted item, at 128 items, with the bound at the
                            trained decays.

Numbers are read from notebooks/conservative_arch/channel_budget/results/ (channel_budget.py, recall_test.py).

  python _make_channel_budget_figs.py [budget] [recall]
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "notebooks/conservative_arch/channel_budget/results"
OUT = HERE / "pair_force_without_content"
OUT.mkdir(exist_ok=True)

INK, MUTED = "#1F2937", "#6B7280"
BLUE, AMBER, GREY = "#2563EB", "#D97706", "#9CA3AF"      # blue: content-addressed; amber: moving averages; grey: reference
BROWN = "#7C2D12"                                         # a second moving-average bank, also told apart by its dash-dot line


def style(ax, grid="both"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, which="major", axis=grid, color="#E5E7EB", lw=0.8)
    ax.set_axisbelow(True)


def fig_budget():
    R = json.loads((RES / "budget.json").read_text())
    names = list(R["banks"])
    look = {names[0]: (GREY, "--", 1.8), names[1]: (AMBER, "-", 2.2), names[2]: (BROWN, "-.", 2.0)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.7))
    for name in names:
        b = R["banks"][name]
        rho = np.array(b["rho"]); k = np.arange(1, len(rho) + 1)
        c, ls, lw = look[name]
        lab = f"{name} (decay lengths " + ", ".join(f"{t:,.0f}" if t >= 200 else f"{t:.1f}" for t in b["decay_lengths"]) + " tokens)"
        a1.loglog(k, rho, color=c, ls=ls, lw=lw, label=lab)
        a2.semilogx(k, np.cumsum(rho), color=c, ls=ls, lw=lw)
    a1.axhline(1.0, color=BLUE, lw=1.6)
    a1.text(1.15, 1.25, "a content-addressed channel: up to 1 for the source\nthe token asks for, at any distance",
            color=INK, fontsize=9.5, va="bottom")
    a1.set(xlim=(1, 511), ylim=(1e-4, 12), xlabel="distance of the source from the token (tokens)",
           ylabel="share of the source's state recovered", title="a. What the five summaries hold of each source (computed)")
    a2.axhline(5.0, color=INK, lw=1, ls=":")
    a2.text(1.15, 5.08, "the whole budget: five, the number of channels", color=INK, fontsize=9.5, va="bottom")
    a2.set(xlim=(1, 511), ylim=(0, 5.6), xlabel="distance (tokens)",
           ylabel="shares added up from distance 1", title="b. Where the budget lies (computed)")
    for ax in (a1, a2):
        style(ax)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=1, fontsize=10, frameon=False)
    fig.text(0.5, -0.21, "Computed from the trained decays, over the 511 earlier tokens of a 512-token window, the token's own state taken as known.",
             ha="center", va="top", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "channel_budget.png", bbox_inches="tight", facecolor="white")
    print("wrote channel_budget.png")


def load_recall(sub="recall"):
    runs = {}
    for f in sorted((RES / sub).glob("*.json")):
        r = json.loads(f.read_text())
        runs.setdefault((r["arm"], r["n"]), []).append(r)
    return runs


def longer_column(ax, look, ms_scale=1.0):
    """The largest window again with twice the steps (results/recall_longer), as a column of its own at the right."""
    longer = load_recall("recall_longer")
    x = 300.0
    ax.axvline(195.0, color="#D1D5DB", lw=0.9)
    ax.plot([240, 375], [5 / 128] * 2, color=INK, lw=1.4, ls="--")
    ax.plot([240, 375], [1 / 128] * 2, color=GREY, lw=2.6, ls=":")
    ax.text(x, 0.52, "trained\ntwice\nas long", ha="center", va="center", fontsize=9.5, color=INK)
    for arm, (c, mk, ls, mfc, ms, lab) in look.items():
        if (arm, 128) not in longer:
            continue
        v = np.array([r["share_recovered"] for r in longer[(arm, 128)]])
        ax.errorbar([x], [v.mean()], yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], color=c, ls="none", marker=mk,
                    ms=ms * ms_scale, mfc=mfc, mec=c, mew=1.6, capsize=3)
    return x


def fig_recall():
    runs = load_recall()
    ns = [2, 4, 8, 16, 32, 64, 128]
    # the single channel is drawn first and larger, as open squares, so that the five-channel points show inside them
    look = {"ca1": (BLUE, "s", "--", "white", 10, "one content-addressed channel (trained)"),
            "ca": (BLUE, "o", "-", BLUE, 5.5, "five content-addressed channels (trained)"),
            "ma": (AMBER, "o", "-", AMBER, 6.5, "five moving averages (trained)")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.7))
    nn = np.array(ns, dtype=float)
    a1.plot(nn, np.minimum(5, nn) / nn, color=INK, lw=1.4, ls="--", label="bound for any reader of five moving averages: min(5, n) / n")
    a1.plot(nn, 1 / nn, color=GREY, lw=2.6, ls=":", label="a reader that returns the mean of all the values: 1 / n")
    told = json.loads((RES / "budget.json").read_text())["told_the_position"]
    a1.plot([int(k) for k in told], [v["fitted_mean_share"] for v in told.values()], ls="none", marker="D", ms=6, mfc="white", mec=INK, mew=1.3,
            label="five moving averages, linear reader told where the wanted item is (fitted)")
    for arm, (c, mk, ls, mfc, ms, lab) in look.items():
        xs = [n for n in ns if (arm, n) in runs]
        if not xs:
            continue
        v = [np.array([r["share_recovered"] for r in runs[(arm, n)]]) for n in xs]
        m = np.array([x.mean() for x in v])
        a1.errorbar(xs, m, yerr=[m - [x.min() for x in v], [x.max() for x in v] - m], color=c, ls=ls, lw=1.6, marker=mk, ms=ms,
                    mfc=mfc, mec=c, mew=1.6, capsize=3, label=lab)
    a1.set_xscale("log", base=2)
    xl = longer_column(a1, look)
    a1.set_xticks(ns + [xl]); a1.set_xticklabels([str(n) for n in ns] + ["128"])
    a1.minorticks_off()
    a1.set(xlim=(1.6, 420), ylim=(-0.04, 1.06), xlabel="items in the window, n", ylabel="share of the wanted value recovered",
           title="a. Recall against the number of items (trained)")
    # (b) by distance at the largest n that every arm has finished. A share at one distance rests on about
    # 20,000 / n windows (sampling error near 0.03 at n = 128), so the distances are pooled in octaves.
    done = [n for n in ns if all((arm, n) in runs for arm in look)]
    n = max(done)
    edges = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128)]
    edges = [(lo, hi) for lo, hi in edges if hi <= n]
    xc = [np.sqrt(lo * hi) for lo, hi in edges]
    pool = lambda y: [float(np.mean(y[lo - 1:hi])) for lo, hi in edges]
    rho = np.mean([r["budget_by_distance_at_trained_decays"] for r in runs[("ma", n)]], axis=0)
    a2.plot(xc, pool(rho), color=INK, lw=1.4, ls="--", marker="D", ms=6, mfc="white", mec=INK, mew=1.3)
    for arm in ("ca1", "ca", "ma"):
        c, mk, ls, mfc, ms, lab = look[arm]
        y = np.mean([r["share_recovered_by_distance"] for r in runs[(arm, n)]], axis=0)
        a2.plot(xc, pool(y), color=c, ls=ls, lw=1.6, marker=mk, ms=ms, mfc=mfc, mec=c, mew=1.6)
    a2.set_xscale("log", base=2)
    a2.set_xticks(xc); a2.set_xticklabels([str(lo) if lo == hi else f"{lo} to {hi}" for lo, hi in edges], fontsize=9.5)
    a2.minorticks_off()
    a2.set(xlim=(0.85, xc[-1] * 1.25), ylim=(-0.04, 1.06), xlabel="distance to the wanted item (tokens, pooled)", ylabel="share of the wanted value recovered",
           title=f"b. Recall against the distance, {n} items (trained)")
    a2.annotate("bound at the trained decays: what the five moving\naverages hold of an item at this distance",
                xy=(xc[1], pool(rho)[1]), xytext=(2.6, 0.55), color=INK, fontsize=9.5, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    for ax in (a1, a2):
        style(ax)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=10, frameon=False)
    seeds = sorted({r["seed"] for rs in runs.values() for r in rs})
    fig.text(0.5, -0.16, f"Trained on CPU: {len(seeds)} seeds per point (markers: mean; bars: lowest and highest seed), {runs[next(iter(runs))][0]['steps']:,} steps of 128 windows "
             "(6,000 in the last column of panel a); evaluated on 20,000 fresh windows.", ha="center", va="top", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "recall_test.png", bbox_inches="tight", facecolor="white")
    print("wrote recall_test.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["budget", "recall"]
    if "budget" in which:
        fig_budget()
    if "recall" in which:
        fig_recall()
