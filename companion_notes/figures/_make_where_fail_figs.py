"""Figures for expressivity/Where_the_v0_Models_Fail_on_Dyck.md.

figures/expressivity/where_fail_stage_a.png
  left     top accuracy at memory positions on the extrapolation strings, at every depth from 1 to 31 (median over
           the three seeds). Depths 1 to 11, solid: positions in strings never deeper than 12 (the control). Depths
           1 to 11, dotted: positions after the stack has gone deeper than 12 in the same string. Depths 12 and up
           (shaded; a memory position at depth d follows a stack of d + 1, deeper than any in training): all
           positions. The failure threshold 0.90 is the dotted grey line; the analytical estimate of the failure
           depth is marked for each damping (section 2.2 of the note).
  middle,  the Gen 1 deep test by position in the string, at fixed depth, for the two context-trained arms
  right    (call WF1 used the depth ranges 5 to 6 and 7 to 9): one line per depth range, darker = deeper.

figures/expressivity/where_fail_stage_b.png
  stage B inside the trained depth: top accuracy on the Gen 1 deep test at memory depths 1 to 11 (median over the
  three seeds), left the single-channel SARF-faithful SPLM (the Gen 1 model, the same model trained at learning rate 1e-2, and
  the damping fixed at 0.30), right R6.h.1 (the Gen 1 model at damping 0.30, and the damping fixed at 1.0). The
  analytical estimate of the failure depth for each model's damping is a dashed vertical in its colour when it
  falls inside the axis, and is named in the legend otherwise.

figures/expressivity/where_fail_stage_c1.png
  stage C1, models trained on strings nested up to 32 deep and up to 128 brackets long. Left: top accuracy on the C1
  test at every depth from 1 to 31 (median over the three seeds), the four arms and the counts-only reference; the
  analytical estimate of the failure depth of each SPLM is a dashed vertical in its colour. Middle and right: the
  two SPLMs by depth range, one line per range of the distance back to the opening bracket on top of the stack,
  darker = further back (an analysis added after the results, c1_by_distance.py).

figures/expressivity/where_fail_stage_c2.png  (for expressivity/The_Width_Sweep_on_Dyck.md)
  stage C2, the width sweep: top accuracy on the C1 test by depth range (median over the three seeds), one line per
  width (8, 16, 32 and 64; darker = wider; width 64 is C1). First three panels: R6.h.1 at distances 8 to 15, 16 to 31
  and 32 to 63 back to the top of the stack. Last panel: the LSTM at distances 32 to 63 (c2_by_seed.py, an analysis
  added after the results).

Reads notebooks/conservative_arch/dyck_where_fail/results/stage_a.json, stage_a_split.json and stage_b_split.json,
results_c1/score.json and by_distance.json, and results_c2/by_seed.json.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
WF = HERE.parents[1] / "notebooks/conservative_arch/dyck_where_fail"
OUT = HERE / "expressivity"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
C = ["#3B82F6", "#DC2626", "#059669", "#F59E0B", "#7C3AED"]          # the repository's fixed categorical order
GREY_D, GREY_L = "#374151", "#9CA3AF"
# the colours of the Gen 1 Dyck figure: single-channel SARF-faithful red, R6.h.1 green, the baselines grey
ARMS = {
    "sarfg": ("single-channel SARF-faithful SPLM, context trained", C[1], "s"),
    "r6h1g": ("R6.h.1, context trained", C[2], "^"),
    "gpt":   ("transformer", GREY_D, "P"),
    "lstm":  ("LSTM", GREY_L, "X"),
}
POS_BINS = [(1, 16), (17, 32), (33, 48), (49, 64)]
DEPTH_RAMP = {"2-2": "#c9c8c2", "3-4": "#9a9993", "5-6": "#5f5e5a", "7-9": "#0b0b0b"}   # one hue, light to dark


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def main():
    res = json.loads((WF / "results/stage_a.json").read_text())
    split = json.loads((WF / "results/stage_a_split.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw=dict(width_ratios=[1.7, 1, 1]))
    ax = axes[0]

    ax.axvspan(11.5, 31.5, color="#f3f2ee", zorder=0)
    ax.text(12, 0.975, "stack deeper than in training", color=MUTED, fontsize=9)
    ax.axhline(0.90, color=MUTED, lw=1, ls=(0, (1, 2)))
    ax.text(31.4, 0.905, "fails below 0.90", color=MUTED, fontsize=9, ha="right", va="bottom")
    inside, beyond = np.arange(1, 12), np.arange(12, 32)
    for arm, (lab, col, mk) in ARMS.items():
        ctl = [split[arm][str(d)]["control"][1] for d in inside]
        aft = [split[arm][str(d)]["after"][1] for d in inside]
        far = [res["arms"][arm]["a2_depth"][str(d)][1] for d in beyond]
        ax.plot(np.r_[inside, beyond], np.r_[ctl, far], color=col, lw=2, marker=mk, ms=4, label=lab)
        ax.plot(inside, aft, color=col, lw=1.4, ls=(0, (1, 1.5)))
    ax.plot([], [], color=MUTED, lw=1.4, ls=(0, (1, 1.5)), label="after the stack has gone deeper than 12")
    for g, col, txt in ((0.977, C[1], "estimate, damping 0.98"), (0.30, C[2], "estimate, damping 0.30")):
        dstar = 64 * np.log2(100) / (1 + 64 * g / np.log(2))
        ax.axvline(dstar, color=col, lw=1, ls=(0, (4, 3)), alpha=0.8)
        ax.text(dstar + 0.25, 0.53, f"{txt}\n({dstar:.1f})", color=MUTED, fontsize=8.5, va="bottom")
    ax.set_xlim(0.5, 31.5)
    ax.set_ylim(0.5, 1.01)
    ax.set_xlabel("depth at the memory position")
    ax.set_ylabel("top accuracy (median of 3 seeds)")
    ax.set_title("Extrapolation strings: accuracy at every depth")
    style(ax)
    ax.legend(loc="upper center", fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.13), ncol=3)

    centres = [(lo + hi) / 2 for lo, hi in POS_BINS]
    for bx, arm in zip(axes[1:], ("sarfg", "r6h1g")):
        lab, col, mk = ARMS[arm]
        for dk, shade in DEPTH_RAMP.items():
            xs, ys = [], []
            for (plo, phi), c in zip(POS_BINS, centres):
                n, a, _ = res["arms"][arm]["a1"][f"d{dk}|p{plo}-{phi}"]
                if a is not None and n >= 200:
                    xs.append(c); ys.append(a)
            name = dk.split("-")[0] if dk.split("-")[0] == dk.split("-")[1] else dk.replace("-", " to ")
            bx.plot(xs, ys, color=shade, lw=2, marker=mk, ms=5, label=f"depth {name}")
        bx.set_xticks(centres)
        bx.set_xticklabels([f"{lo}–{hi}" for lo, hi in POS_BINS])
        bx.set_ylim(0.5, 1.01)
        bx.set_xlabel("position in the string")
        bx.set_title(f"Deep test by position:\n{lab}", fontsize=11)
        style(bx)
        bx.legend(loc="lower left", fontsize=8.5, frameon=False)

    fig.tight_layout()
    fig.savefig(OUT / "where_fail_stage_a.png", bbox_inches="tight")
    print("wrote", OUT / "where_fail_stage_a.png")


# stage B: (key in stage_b_split.json, label, colour, marker, line style)
STAGE_B = {
    "single-channel SARF-faithful SPLM, context trained": [
        ("sarfg (parent)", "Gen 1: rate 3e-3, damping learned", GREY_L, "o", (0, (4, 2))),
        ("sarfg 1e-2", "rate 1e-2, damping learned", C[1], "s", "-"),
        ("sarfg_g030", "rate 1e-2, damping fixed at 0.30", "#7F1D1D", "D", "-"),
    ],
    "R6.h.1, context trained": [
        ("r6h1g (parent)", "Gen 1: damping fixed at 0.30", GREY_L, "o", (0, (4, 2))),
        ("r6h1g_g100", "damping fixed at 1.0", C[2], "^", "-"),
    ],
}


def stage_b():
    res = json.loads((WF / "results/stage_b_split.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    xs = np.arange(1, 12)
    for ax, (title, rows) in zip(axes, STAGE_B.items()):
        ax.axhline(0.90, color=MUTED, lw=1, ls=(0, (1, 2)))
        ax.text(11.4, 0.903, "fails below 0.90", color=MUTED, fontsize=9, ha="right", va="bottom")
        for key, lab, col, mk, ls in rows:
            r = res[key]
            ys = [r["deep_test"][str(d)][1] for d in xs]
            g = float(np.median(r["gamma"]))
            ds = r["d_star"]
            inside = ds <= 11.5
            ax.plot(xs, ys, color=col, lw=2, ls=ls, marker=mk, ms=5,
                    label=(f"{lab}, median {g:.2f}" if "learned" in lab else lab)
                    + f"; estimate {ds:.1f}" + ("" if inside else ", beyond the axis"))
            if inside:
                ax.axvline(ds, color=col, lw=1, ls=(0, (4, 3)), alpha=0.9)
                ax.text(ds + 0.12, 0.712, f"estimate\n{ds:.1f}", color=MUTED, fontsize=8.5, va="bottom")
        ax.set_xticks(xs)
        ax.set_xlim(0.6, 11.4)
        ax.set_ylim(0.70, 1.01)
        ax.set_xlabel("depth at the memory position")
        ax.set_title(f"Deep test inside the trained depth:\n{title}", fontsize=11)
        style(ax)
        ax.legend(loc="upper center", fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.13), ncol=1)
    axes[0].set_ylabel("top accuracy (median of 3 seeds)")
    fig.tight_layout()
    fig.savefig(OUT / "where_fail_stage_b.png", bbox_inches="tight")
    print("wrote", OUT / "where_fail_stage_b.png")


C1_DEPTH_BINS = [(1, 2), (3, 4), (5, 8), (9, 16), (17, 31)]
C1_LAG_BINS = [(2, 7), (8, 15), (16, 31), (32, 63), (64, 128)]
LAG_RAMP = ["#c9c8c2", "#9a9993", "#6f6e69", "#3f3e3b", "#0b0b0b"]   # one hue, light to dark = near to far


def stage_c1():
    sc = json.loads((WF / "results_c1/score.json").read_text())
    bd = json.loads((WF / "results_c1/by_distance.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw=dict(width_ratios=[1.7, 1, 1]))
    ax = axes[0]
    ax.axhline(0.90, color=MUTED, lw=1, ls=(0, (1, 2)))
    ax.text(31.4, 0.895, "fails below 0.90", color=MUTED, fontsize=9, ha="right", va="top")
    xs = np.arange(1, 32)
    for arm, (lab, col, mk) in ARMS.items():
        ys = [sc["arms"][arm]["depth"][str(d)][1] for d in xs]
        ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=4, label=lab)
    ax.plot(xs, [sc["counts_only"][str(d)] for d in xs], color=MUTED, lw=1.4, ls=(0, (4, 2)),
            label="counts-only ceiling")
    for arm, txt in (("sarfg", "estimate, damping {:.2f}"), ("r6h1g", "estimate, damping {:.2f}")):
        ds, g, col = sc["arms"][arm]["d_star"], sc["arms"][arm]["gamma"], ARMS[arm][1]
        ax.axvline(ds, color=col, lw=1, ls=(0, (4, 3)), alpha=0.8)
        ax.text(ds + 0.25, 0.53, txt.format(g) + f"\n({ds:.1f})", color=MUTED, fontsize=8.5, va="bottom")
    ax.set_xlim(0.5, 31.5)
    ax.set_ylim(0.5, 1.01)
    ax.set_xlabel("depth at the memory position")
    ax.set_ylabel("top accuracy (median of 3 seeds)")
    ax.set_title("C1 test (trained to depth 32, up to 128 brackets)")
    style(ax)
    ax.legend(loc="upper center", fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.13), ncol=2)

    cx = np.arange(len(C1_DEPTH_BINS))
    for bx, arm in zip(axes[1:], ("r6h1g", "sarfg")):
        lab, col, mk = ARMS[arm]
        for (lo, hi), shade in zip(C1_LAG_BINS, LAG_RAMP):
            pts = [(i, bd[arm]["lag"][f"{dlo}-{dhi}|{lo}-{hi}"][1]) for i, (dlo, dhi) in enumerate(C1_DEPTH_BINS)]
            pts = [(i, a) for i, a in pts if a is not None]
            bx.plot([i for i, _ in pts], [a for _, a in pts], color=shade, lw=2, marker=mk, ms=5,
                    label=f"distance {lo} to {hi}")
        bx.axhline(0.90, color=MUTED, lw=1, ls=(0, (1, 2)))
        bx.set_xticks(cx)
        bx.set_xticklabels([f"{lo}–{hi}" for lo, hi in C1_DEPTH_BINS])
        bx.set_ylim(0.5, 1.01)
        bx.set_xlabel("depth at the memory position")
        bx.set_title(f"C1 test by distance back to the top:\n{lab}", fontsize=11)
        style(bx)
        bx.legend(loc="lower left", fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "where_fail_stage_c1.png", bbox_inches="tight")
    print("wrote", OUT / "where_fail_stage_c1.png")


WIDTHS = [8, 16, 32, 64]
WIDTH_RAMP = {"r6h1g": ["#9fd8bf", "#4fb38a", "#059669", "#04533b"],     # one hue per arm, light to dark = narrow
              "lstm": ["#c9c8c2", "#9a9993", "#5f5e5a", "#0b0b0b"]}       # to wide


def stage_c2():
    bs = json.loads((WF / "results_c2/by_seed.json").read_text())["cells"]
    panels = [("r6h1g", (8, 15)), ("r6h1g", (16, 31)), ("r6h1g", (32, 63)), ("lstm", (32, 63))]
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.2), sharey=True)
    cx = np.arange(len(C1_DEPTH_BINS))
    for ax, (arm, (lo, hi)) in zip(axes, panels):
        lab, _, mk = ARMS[arm]
        ax.axhline(0.90, color=MUTED, lw=1, ls=(0, (1, 2)))
        ends = []
        for w, shade in zip(WIDTHS, WIDTH_RAMP[arm]):
            pts = [(i, bs[f"{w}|{arm}|{dlo}-{dhi}|{lo}-{hi}"][1]) for i, (dlo, dhi) in enumerate(C1_DEPTH_BINS)]
            pts = [(i, a) for i, a in pts if a is not None]
            ax.plot([i for i, _ in pts], [a for _, a in pts], color=shade, lw=2, marker=mk, ms=5,
                    label=f"width {w}")
            ends.append([pts[-1][1], w, pts[-1][0]])
        ends.sort()                                   # direct labels at the line ends, pushed apart where they meet
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.022)
        for y, w, x in ends:
            ax.text(x + 0.12, y, f"{w}", color=MUTED, fontsize=8.5, va="center")
        ax.set_xticks(cx)
        ax.set_xticklabels([f"{a}–{b}" for a, b in C1_DEPTH_BINS])
        ax.set_xlim(-0.3, len(C1_DEPTH_BINS) - 0.4)
        ax.set_ylim(0.5, 1.01)
        ax.set_xlabel("depth at the memory position")
        ax.set_title(f"{'R6.h.1' if arm == 'r6h1g' else 'LSTM'}, distance {lo} to {hi}", fontsize=11)
        style(ax)
        ax.legend(loc="lower left", fontsize=8.5, frameon=False)
    axes[0].set_ylabel("top accuracy (median of 3 seeds)")
    axes[0].text(-0.2, 0.895, "fails below 0.90", color=MUTED, fontsize=9, ha="left", va="top")
    fig.tight_layout()
    fig.savefig(OUT / "where_fail_stage_c2.png", bbox_inches="tight")
    print("wrote", OUT / "where_fail_stage_c2.png")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["c2"]:
        stage_c2()
    else:
        main()
        stage_b()
        stage_c1()
        stage_c2()
