"""Figures for depth_ladder/The_Variable_Step_Branch_Probe.md (2026-12-09).

Read from notebooks/conservative_arch/scaleup/results/: the probe's folder (tag with vs8-12-16) and the trunk's (SR2-NP-L8-2B).
Writes into figures/variable_step_probe/:
  vb_refinement.png  (a) Gate 3 as trained at N = 8, 12, 16, 24 on the probe's step-84,500 checkpoint and the trunk's
                     step-84,500 snapshot; (b) the whole stack on its per-layer flow, P_k at k = 1, 2, 4, 8 substeps per
                     layer, on the same two; (c) Cell 6's refinement probe along the 9,500 probe steps, the penalties at
                     N = 24 and N = 32
  vb_layers.png      per layer: (a) the trained step's flow gap g(1); (b) the fitted order of the gap's fall, with the
                     FL1 thresholds (largest gap 0.40, order 1.5)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE = "#2a78d6", "#eb6834"          # probe, trunk (validated pair, light surface)
HERE = Path(__file__).resolve().parent
OUT = HERE / "variable_step_probe"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
MID = "cgqk_norc_nophi_xilive_sr2"
TAIL = "st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn"
HEAD = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_"
PROBE = RES / f"{HEAD}{MID}_vs8-12-16_{TAIL}"
TRUNK = RES / f"{HEAD}{MID}_{TAIL}"


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def gate3(out_txt, key):
    """The penalties line of a refinement_flow_confirmation output: {N: nats}, N = 8 at 0."""
    found = False
    for line in Path(out_txt).read_text().splitlines():
        if line.strip().startswith(key + "  ") and "PPL N=" in line:
            found = True
        if "pen N=" in line and found:
            pen = {8: 0.0}
            for tok in line.split()[1:]:
                n, v = tok.split(":")
                pen[int(n.split("=")[1])] = float(v)
            return pen
    raise ValueError(out_txt)


def fit_p(g):
    """FL1's order fit, g(k) = a (k^-p - 16^-p) over k = 1, 2, 4, 8, least squares in a on a fine grid of p."""
    ks = np.array([1, 2, 4, 8.])
    y = np.array([g[str(k)] for k in (1, 2, 4, 8)])
    best = None
    for p in np.arange(0.2, 6.0001, 0.001):
        x = ks ** -p - 16. ** -p
        a = (x @ y) / (x @ x)
        r = ((y - a * x) ** 2).sum()
        if best is None or r < best[0]:
            best = (r, p)
    return best[1]


def refinement():
    g3p = gate3(PROBE / "refinement_flow_confirmation_sr2-np-l8-2b-vs-step84500-g3_output.txt", "as trained")
    g3t = gate3(TRUNK / "refinement_flow_confirmation_sr2-np-l8-2b-trunk-step84500-g3_step84500_output.txt", "as trained")
    flp = gate3(PROBE / "refinement_flow_confirmation_sr2-np-l8-2b-vs-step84500-flow_output.txt", "per-layer flow")
    flt = gate3(TRUNK / "refinement_flow_confirmation_sr2-np-l8-2b-trunk-step84500-flow_step84500_output.txt", "per-layer flow")
    course = json.load(open(PROBE / "vs_probe_paired_evals.json"))["refinement_course"]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.3))
    ns = [8, 12, 16, 24]
    a.axvspan(8, 16, color=GRID, alpha=0.6, lw=0)
    a.text(12, 1.05, "trained counts\n(probe)", ha="center", va="center", color=MUTED, fontsize=9)
    for pen, col, name in ((g3t, ORANGE, "trunk"), (g3p, BLUE, "probe")):
        a.plot(ns, [pen[n] for n in ns], color=col, lw=2, marker="o", ms=8, mec="white", mew=2, label=name, zorder=3)
    a.axhline(0, color=MUTED, lw=0.8)
    a.annotate(f"trunk {g3t[24]:.2f}", (24, g3t[24]), xytext=(-8, 0), textcoords="offset points", ha="right",
               va="center", color=INK, fontsize=10)
    a.annotate(f"probe {g3p[24]:.3f}", (24, g3p[24]), xytext=(-8, 12), textcoords="offset points", ha="right",
               color=INK, fontsize=10)
    a.set_xticks(ns)
    a.set_xlabel("steps $N$ over the same time $T = 8$")
    a.set_ylabel("Gate 3 penalty, nats")
    a.set_title("(a) As trained, step 84,500")
    a.legend(frameon=False, loc="upper left")
    style(a)

    ks = [1, 2, 4, 8]
    for pen, col, name in ((flt, ORANGE, "trunk"), (flp, BLUE, "probe")):
        y = [0.0] + [pen[8 * k] for k in ks[1:]]
        b.plot(ks, y, color=col, lw=2, marker="o", ms=8, mec="white", mew=2, label=name, zorder=3)
        b.annotate(f"{name} {y[-1]:.2f}", (8, y[-1]), xytext=(-8, 10), textcoords="offset points", ha="right",
                   color=INK, fontsize=10)
    b.set_xscale("log", base=2)
    b.set_xticks(ks)
    b.set_xticklabels([str(k) for k in ks])
    b.set_xlabel("substeps per layer $k$ (walk of $N = 8k$)")
    b.set_ylabel("$P_k$, nats")
    b.set_title("(b) Whole stack on its per-layer flow")
    b.legend(frameon=False, loc="upper right")
    style(b)

    st = [r["step"] for r in course]
    for n, ls in ((24, "-"), (32, "--")):
        y = [r["pen_nats"][str(n)] for r in course]
        c.plot(st, y, color=BLUE, lw=2, ls=ls, marker="o", ms=7, mec="white", mew=2, label=f"$N = {n}$", zorder=3)
        c.annotate(f"$N = {n}$", (st[0], y[0]), xytext=(6, 6), textcoords="offset points", color=INK, fontsize=10)
    c.axhline(0, color=MUTED, lw=0.8)
    c.set_xticks([76000, 78000, 80000, 82000, 84000])
    c.set_xticklabels(["76,000", "78,000", "80,000", "82,000", "84,000"])
    c.set_xlabel("probe training step")
    c.set_ylabel("Gate 3 penalty, nats")
    c.set_title("(c) Probe, beyond its trained counts")
    c.legend(frameon=False, loc="upper right")
    style(c)
    fig.tight_layout()
    save(fig, "vb_refinement.png")


def layers():
    rp = json.load(open(PROBE / "flow_l8_2b_vs_step84500.json"))["text"]
    rt = json.load(open(TRUNK / "flow_l8_2b_trunk_step84500.json"))["text"]
    L = np.arange(8)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for rows, col, name, dx in ((rt, ORANGE, "trunk", 0.1), (rp, BLUE, "probe", -0.1)):
        a.scatter(L + dx, [r["gap"]["1"] for r in rows], s=60, color=col, edgecolor="white", linewidth=1.5,
                  label=name, zorder=3)
        b.scatter(L[1:] + dx, [fit_p(r["gap"]) for r in rows[1:]], s=60, color=col, edgecolor="white",
                  linewidth=1.5, label=name, zorder=3)
    a.axhline(0.40, color=MUTED, lw=1, ls="--")
    a.text(7.45, 0.41, "FL1 largest 0.40", ha="right", va="bottom", color=MUTED, fontsize=9)
    a.set_xticks(L)
    a.set_xlabel("layer $\\ell$")
    a.set_ylabel("flow gap $g_\\ell(1)$")
    a.set_title("(a) The trained step's distance from its flow")
    a.legend(frameon=False, loc="upper center")
    style(a)
    b.axhline(1.5, color=MUTED, lw=1, ls="--")
    b.text(7.45, 1.45, "FL1 order 1.5", ha="right", va="top", color=MUTED, fontsize=9)
    b.set_xticks(L[1:])
    b.set_ylim(0.6, 3.0)
    b.set_xlabel("layer $\\ell$")
    b.set_ylabel("fitted order $p_\\ell$")
    b.set_title("(b) How fast the gap falls with substeps")
    b.legend(frameon=False, loc="lower right")
    style(b)
    fig.tight_layout()
    save(fig, "vb_layers.png")


if __name__ == "__main__":
    refinement()
    layers()
