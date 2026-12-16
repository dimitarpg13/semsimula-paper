"""Figures for depth_ladder/depth_knob_theory/ (2026-12-12). Writes into figures/depth_knob_theory/:

  kt_walk.png            part 1: the depth-knob walk at 4, 5, 7 and 14 steps, computed from the plan
                         (_depth_walk_plan): step intervals over layers 1 to 7, each step's midpoint, the layer whose
                         weights it takes and the depth-code positions at the layer midpoints.
  kt_stylised.png        part 4: the quadratic model of Proposition 4 for four slopes b, and the free-error optimum of
                         Proposition 5 for three training schemes. Computed from the formulas; not measured.
  kt_line.png            part 3: the loss along the line between two walks' logits (Lemma 1), measured.
  kt_decomposition.png   part 7: dCE = KL + CAL against the references 7 and 14, both checkpoints.
  kt_calibration.png     part 7: top-1 expected calibration error by count, and reliability at 4, 7 and 14 steps.
  kt_kinetic.png         part 7: the kinetic energy split into the endpoint term and the excess, by count.
  kt_order.png           part 7: the end-state distance from the 56-step walk by count, with the fitted order, and the
                         end-state distance and the square root of the divergence between successive doublings.
  kt_velocity.png        part 7 and The_Velocity_Across_a_Change_of_Step.md: the walk as the model runs it against the
                         walk with the velocity rebuilt after layer 0, step 22,500: the penalty against the trained walk,
                         and the end-state distance from the 56-step walk.
  kt_kb_interpolation.png part 9: arm KB against the plain arm: the divergence from the 14-step walk with Corollary 3a's
                         line, and the perplexity at every count.
  kt_kbke.png            part 10: arm KB-KE against arm KB: the kinetic energy split, the divergence from each arm's
                         14-step walk, and the perplexity at every count.

The measured figures read depth_knob_theory_check.py's JSON outputs from
notebooks/conservative_arch/scaleup/results/<SR2-NP-L8-LN0 tag>/depth_knob/ and are skipped when those are absent.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
# One model at two training steps: an ordinal blue ramp, light = earlier (as in figures/depth_knob/).
LIGHT, DARK = "#84b9f3", "#1757ac"
# Categorical slots 1-3 (validated all-pairs on the light surface; slots 2 and 3 carry direct labels).
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
# Diverging by the sign of b: one blue pole, a red arm light to dark (validated all-pairs); b = 0 is a muted reference.
DIV_POS, DIV_NEG1, DIV_NEG2 = "#1b64be", "#e8705f", "#a3231b"
HERE = Path(__file__).resolve().parent
OUT = HERE / "depth_knob_theory"
OUT.mkdir(exist_ok=True)
RES = (HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
       / ("cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro"
          "_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn")
       / "depth_knob")
# The theory readings run with the velocity rebuilt after layer 0 (reencode=1); "step22500" alone is the walk as the
# model runs it, read once for the comparison of kt_velocity.png.
CKPTS = (("step 22,500 (branch point)", "step22500-reenc", LIGHT), ("step 31,000 (best)", "best-reenc", DARK))
ASIS = "step22500"
SPAN = 7


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def count_axis(ax, ticks=(4, 5, 7, 10, 14, 21, 28, 56)):
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("steps N over layers 1 to 7", color=INK)


def load(stem):
    p = RES / f"depth_knob_theory_sr2-np-l8-ln0-{stem}.json"
    return json.loads(p.read_text()) if p.exists() else None


def mean(a):
    return float(np.mean(a))


def se(a):
    return float(np.std(a, ddof=1) / np.sqrt(len(a)))


# ------------------------------------------------------------------ part 1: the walk
def fig_walk():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    counts = (4, 5, 7, 14)
    for row, n in enumerate(counts):
        yv = len(counts) - row
        tau = SPAN / n
        ax.barh(yv, 1.0, left=0.0, height=0.34, color=GRID, edgecolor="white", lw=2)
        for i in range(n):
            a, b = 1 + i * tau, 1 + (i + 1) * tau
            ax.barh(yv, b - a, left=a, height=0.34, color=LIGHT if i % 2 == 0 else C1, edgecolor="white", lw=2)
            t = 1 + (i + 0.5) * tau
            ax.plot(t, yv, "o", color=INK, ms=4.5, zorder=3)
            if n <= 7:
                ax.text(t, yv + 0.27, f"layer {min(int(np.floor(t)), 7)}", ha="center", va="bottom", fontsize=8,
                        color=MUTED)
        ax.text(8.12, yv, f"N = {n},  step {tau:.2f}", va="center", ha="left", color=INK, fontsize=10)
    ax.text(0.5, len(counts) + 0.42, "layer 0\n(trained step)", ha="center", va="bottom", fontsize=8, color=MUTED)
    for l in range(1, 8):
        ax.axvline(l, color=GRID, lw=1, zorder=0)
    for l in range(8):
        ax.plot(l + 0.5, 0.35, "^", color=DARK, ms=7, clip_on=False)
    ax.text(8.12, 0.35, "depth codes at the\nlayer midpoints", va="center", ha="left", color=INK, fontsize=9)
    ax.set_xlim(0, 8)
    ax.set_ylim(0.1, len(counts) + 0.9)
    ax.set_yticks([])
    ax.set_xticks(range(9))
    ax.set_xlabel("depth time (layer units)", color=INK)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.set_title("The depth-knob walk: layer 0 as trained, then N equal steps over layers 1 to 7", loc="left",
                 color=INK)
    fig.subplots_adjust(right=0.8, left=0.03, bottom=0.17, top=0.86)
    fig.savefig(OUT / "kt_walk.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ part 4: the stylised model
def fig_stylised():
    ns = np.geomspace(3, 64, 300)
    u = SPAN / ns
    u_f, u_c = SPAN / 14, (SPAN / 4, SPAN / 5)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    kappa = 1.0
    f_at = lambda bb, uu: bb * uu + 0.5 * kappa * uu ** 2
    cases = ((0.25, DIV_POS, "b = +0.25: falls with the count everywhere"),
             (-0.25, DIV_NEG1, "b = -0.25: best count above the fine one"),
             (-1.5, DIV_NEG2, "b = -1.5: coarse walks beat the fine one"))
    for bb, col, lab in cases:
        y = f_at(bb, u) - f_at(bb, u_f)
        a.plot(ns, y, color=col, lw=2, label=lab)
    y0 = f_at(0.0, u) - f_at(0.0, u_f)
    a.plot(ns, y0, color=MUTED, lw=1.5, ls="--", label="b = 0: the boundary of Corollary 4a")
    for n_ in (4, 5, 14):
        a.axvline(n_, color=MUTED, lw=1, ls=":")
    a.axhline(0, color=MUTED, lw=0.8)
    a.text(4.45, -0.93, "coarse", ha="center", color=MUTED, fontsize=9)
    a.text(14, -0.93, "fine", ha="center", color=MUTED, fontsize=9)
    a.set_ylim(-1.0, 1.7)
    a.set_ylabel("loss minus the fine walk's (units of the curvature)", color=INK)
    a.set_title("Proposition 4: the slope b decides", loc="left", color=INK)
    a.legend(frameon=True, framealpha=1, facecolor="white", edgecolor="none", fontsize=8.5, loc="upper right")

    def scheme(T, Q):
        kap = (T / Q) ** 2
        bb = -T / Q
        return bb * u + 0.5 * kap * u ** 2, Q / T
    uc4, uc5 = u_c
    schemes = (
        ("one count, 7", 1.0, 1.0, C1, (7,)),
        ("variable steps, 7, 10, 14", np.mean([SPAN / 7, SPAN / 10, SPAN / 14]),
         np.mean([(SPAN / 7) ** 2, (SPAN / 10) ** 2, (SPAN / 14) ** 2]), C2, (7, 10, 14)),
        ("knob, 4 and 5 against 14", u_f + 0.3 * (uc4 + uc5) / 2,
         u_f ** 2 + 0.3 * (uc4 ** 2 + uc5 ** 2) / 2 + 1.0 * ((uc4 - u_f) ** 2 + (uc5 - u_f) ** 2) / 2, C3, (4, 5, 14)),
    )
    for lab, T, Q, col, trained in schemes:
        y, ustar = scheme(T, Q)
        b.plot(ns, y, color=col, lw=2, label=f"{lab} (best near N = {SPAN / ustar:.1f})")
        for n_ in trained:
            uu = SPAN / n_
            b.plot(n_, -T / Q * uu + 0.5 * (T / Q) ** 2 * uu ** 2, "o", color=col, ms=8, mec="white", mew=2, zorder=3)
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_ylabel("loss minus the flow's (units of K squared)", color=INK)
    b.set_title("Proposition 5: the free-error optimum", loc="left", color=INK)
    b.legend(frameon=False, fontsize=8.5, loc="upper right")
    b.set_ylim(-0.65, 0.35)
    for ax in (a, b):
        style(ax)
        count_axis(ax, (4, 5, 7, 10, 14, 28, 56))
    fig.text(0.01, 0.005, "Stylised model at order p = 1; computed from the formulas, not measured.", color=MUTED,
             fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "kt_stylised.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ part 3: the line between two walks
def fig_line():
    d = load("step22500-reenc-line")
    if d is None or "lines" not in d:
        print("kt_line.png skipped: no line reading yet")
        return
    al = np.asarray(d["lines"]["alpha"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    panels = ((7, ((4, C1), (14, C2))), (14, ((4, C1), (7, C3))))
    i1 = int(np.argmin(np.abs(al - 1.0)))
    for ax, (r, walks) in zip(axes, panels):
        for n, col in walks:
            key = f"{n}|{r}"
            if key not in d["lines"]:
                continue
            fm = np.mean(np.asarray(d["lines"][key]), 0)
            y = fm - fm[i1]
            cal = mean(d["pairs"][key]["cal"])
            ax.plot(al, y, color=col, lw=2, label=f"from N = {n}: CAL {cal:+.3f}")
            ax.plot([0.6, 1.4], [-cal * (-0.4), -cal * 0.4], color=col, lw=1, ls="--")
            ax.plot([0, 1], [y[int(np.argmin(np.abs(al)))], 0], "o", color=col, ms=7, mec="white", mew=1.5)
        ax.axvline(1, color=MUTED, lw=1, ls=":")
        ax.axvline(0, color=MUTED, lw=1, ls=":")
        ax.axhline(0, color=MUTED, lw=0.8)
        style(ax)
        ax.set_xlabel("alpha (0 = the other walk, 1 = the reference)", color=INK)
        ax.set_title(f"reference: the {r}-step walk", loc="left", color=INK)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].set_ylabel("loss minus the reference's (nats)", color=INK)
    fig.text(0.01, 0.005, "SR2-NP-L8-LN0, step 22,500; Cell 6b-7's 12 batches. Dashed: the slope at the reference, "
             "minus the mean calibration term (Lemma 1).", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "kt_line.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ part 7: measured
def fig_decomposition(data):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), sharex=True)
    for row, (lab, stem, _) in enumerate(CKPTS):
        d = data[stem]
        for col_i, r in enumerate((7, 14)):
            ax = axes[row, col_i]
            ns = [n for n in d["meta"]["counts"] if n != r and f"{n}|{r}" in d["pairs"]]
            pr = [d["pairs"][f"{n}|{r}"] for n in ns]
            kl = [mean(p["kl"]) for p in pr]
            cal = [mean(p["cal"]) for p in pr]
            cal_se = [se(p["cal"]) for p in pr]
            dce = [mean(p["dce"]) for p in pr]
            ax.plot(ns, kl, "-o", color=C1, lw=2, ms=6, mec="white", mew=1.2, label="KL, never negative")
            ax.errorbar(ns, cal, yerr=cal_se, fmt="-o", color=C2, lw=2, ms=6, mec="white", mew=1.2, capsize=3,
                        label="CAL, the calibration term")
            ax.plot(ns, dce, "s", color=INK, ms=5, label="dCE = KL + CAL")
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.axvline(r, color=MUTED, lw=1, ls=":")
            ax.set_yscale("symlog", linthresh=0.05)
            style(ax)
            count_axis(ax)
            ax.set_title(f"{lab}: against the {r}-step walk", loc="left", color=INK, fontsize=11)
            if col_i == 0:
                ax.set_ylabel("nats (symmetric log above 0.05)", color=INK)
            if row == 0 and col_i == 0:
                ax.legend(frameon=False, fontsize=9, loc="upper right")
            if row == 0:
                ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(OUT / "kt_decomposition.png", dpi=150)
    plt.close(fig)


def fig_calibration(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3))
    for lab, stem, colr in CKPTS:
        d = data[stem]
        ns = sorted(int(n) for n in d["calib"])
        ece = []
        for n in ns:
            c = d["calib"][str(n)]
            ece.append(float(np.sum(np.abs(np.asarray(c["acc"]) - np.asarray(c["conf"]))) / np.sum(c["count"])))
        a.plot(ns, ece, "-o", color=colr, lw=2, ms=7, mec="white", mew=1.5, label=lab)
    a.set_ylabel("top-1 expected calibration error", color=INK)
    a.set_title("Calibration by count", loc="left", color=INK)
    a.axvline(7, color=MUTED, lw=1, ls=":")
    a.legend(frameon=False, fontsize=9)
    style(a)
    count_axis(a)
    d = data[CKPTS[0][1]]
    b.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    for n, colr in ((4, C1), (7, C2), (14, C3)):
        c = d["calib"][str(n)]
        cnt, conf, acc = (np.asarray(c[k]) for k in ("count", "conf", "acc"))
        m = cnt >= 50
        b.plot(conf[m] / cnt[m], acc[m] / cnt[m], "-o", color=colr, lw=2, ms=6, mec="white", mew=1.2,
               label=f"N = {n}")
    b.set_xlabel("mean confidence in the bin", color=INK)
    b.set_ylabel("accuracy in the bin", color=INK)
    b.set_title("Reliability at step 22,500", loc="left", color=INK)
    b.legend(frameon=False, fontsize=9, loc="upper left")
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    style(b)
    fig.text(0.01, 0.005, "Bins with fewer than 50 of the 24,576 tokens are left out.", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "kt_calibration.png", dpi=150)
    plt.close(fig)


def fig_kinetic(data):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, (lab, stem, _) in zip(axes, CKPTS):
        d = data[stem]
        ns = sorted(int(n) for n in d["walks"])
        end = [mean(d["walks"][str(n)]["END"]) for n in ns]
        exc = [mean(d["walks"][str(n)]["EXC"]) for n in ns]
        xs = np.arange(len(ns))
        ax.bar(xs, end, width=0.62, color=C1, edgecolor="white", lw=2, label="endpoint term")
        ax.bar(xs, exc, width=0.62, bottom=end, color=C2, edgecolor="white", lw=2, label="excess")
        for x_, e_, x2 in zip(xs, end, exc):
            ax.text(x_, e_ + x2 + 0.01, f"{e_ / (e_ + x2):.2f}", ha="center", va="bottom", fontsize=8.5, color=MUTED)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("steps N over layers 1 to 7", color=INK)
        ax.set_title(lab, loc="left", color=INK)
        style(ax)
        ax.grid(False, axis="x")
    axes[0].set_ylabel("kinetic energy per token and coordinate", color=INK)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(0.01, 0.005, "Number above each bar: the straightness, the endpoint term's share of the kinetic energy "
             "(Proposition 6).", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "kt_kinetic.png", dpi=150)
    plt.close(fig)


def doublings(d):
    """D and the square root of KL between successive doublings 7-14, 14-28, 28-56, each against the walk read as
    the reference (14 for the first two, 56 for the last)."""
    keys = (("7|14", 7), ("28|14", 14), ("28|56", 28))
    ns = [n for k, n in keys]
    dd = [mean(d["pairs"][k]["D"]) for k, n in keys]
    sk = [np.sqrt(mean(d["pairs"][k]["kl"])) for k, n in keys]
    return ns, dd, sk


def fig_order(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    for lab, stem, colr in CKPTS:
        d = data[stem]
        ref = max(d["meta"]["counts"])
        ns = [n for n in d["meta"]["counts"] if n != ref]
        dd = [mean(d["pairs"][f"{n}|{ref}"]["D"]) for n in ns]
        ft = d["fits"]["D"]
        a.plot(ns, dd, "o", color=colr, ms=7, mec="white", mew=1.5, zorder=3,
               label=f"{lab}: fitted p = {ft['p']:.2f}")
        nn = np.geomspace(min(ft["counts"]), max(ft["counts"]), 100)
        a.plot(nn, ft["C"] * np.abs((SPAN / nn) ** ft["p"] - (SPAN / ref) ** ft["p"]), color=colr, lw=1.5)
        n2, d2, s2 = doublings(d)
        b.plot(n2, d2, "-o", color=colr, lw=2, ms=7, mec="white", mew=1.5, label=f"{lab}: D")
        b.plot(n2, s2, "--s", color=colr, lw=1.5, ms=6, mec="white", mew=1.2, label=f"{lab}: square root of KL")
    n2, d2, _ = doublings(data[CKPTS[0][1]])
    g = np.array([7, 28])
    for order, ls_, yoff in ((1, ":", 1.0), (2, "-.", 1.0)):
        y = d2[0] * 1.25 * (g / 7.0) ** (-order)
        b.plot(g, y, color=MUTED, lw=1.2, ls=ls_)
        b.text(28 * 1.04, y[-1], f"order {order}", color=MUTED, fontsize=8.5, va="center")
    a.set_yscale("log")
    a.set_ylabel("relative end-state distance D", color=INK)
    a.set_title("End states against the 56-step walk", loc="left", color=INK)
    a.legend(frameon=False, fontsize=8.5, loc="lower left")
    style(a)
    count_axis(a, ticks=(4, 5, 7, 10, 14, 21, 28))
    b.set_yscale("log")
    b.set_xscale("log")
    b.minorticks_off()
    b.set_xticks([7, 14, 28])
    b.set_xticklabels(["7 to 14", "14 to 28", "28 to 56"])
    b.set_xlim(5.5, 40)
    b.set_xlabel("doubling of the count", color=INK)
    b.set_ylabel("distance between the two walks", color=INK)
    b.set_title("Successive doublings", loc="left", color=INK)
    b.legend(frameon=False, fontsize=8, loc="lower left")
    style(b)
    fig.text(0.01, 0.005, "Left: points, every count read; lines, the fit D = C |tau^p - tau_56^p| over 7 to 28 steps "
             "(Corollary 3b). Right: grey guides fall as the first and second power of the step.",
             color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "kt_order.png", dpi=150)
    plt.close(fig)


def fig_velocity(data, asis):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3))
    rows = (("as the model runs it", asis, C2), ("velocity rebuilt after layer 0", data[CKPTS[0][1]], C1))
    for lab, d, colr in rows:
        ns = [n for n in d["meta"]["counts"] if n != 7]
        pen = [mean(d["walks"][str(n)]["ce"]) - mean(d["walks"]["7"]["ce"]) for n in ns]
        a.plot(ns, pen, "-o", color=colr, lw=2, ms=7, mec="white", mew=1.5, label=lab)
        ref = max(d["meta"]["counts"])
        ns2 = [n for n in d["meta"]["counts"] if n != ref]
        dd = [mean(d["pairs"][f"{n}|{ref}"]["D"]) for n in ns2]
        b.plot(ns2, dd, "-o", color=colr, lw=2, ms=7, mec="white", mew=1.5, label=lab)
    a.set_yscale("log")
    a.axvline(7, color=MUTED, lw=1, ls=":")
    a.text(7.3, 0.5, "trained count", color=MUTED, fontsize=8.5, va="center")
    a.set_ylabel("loss minus the trained walk's (nats)", color=INK)
    a.set_title("Penalty against the 7-step walk", loc="left", color=INK)
    a.legend(frameon=False, fontsize=9, loc="upper left")
    style(a)
    count_axis(a)
    b.set_yscale("log")
    count_axis(b, ticks=(4, 5, 7, 10, 14, 21, 28))
    b.set_ylabel("relative end-state distance D", color=INK)
    b.set_title("End states against the 56-step walk", loc="left", color=INK)
    b.legend(frameon=False, fontsize=9, loc="lower left")
    style(b)
    fig.text(0.01, 0.005, "SR2-NP-L8-LN0, step 22,500; Cell 6b-7's 12 batches. The 7-step walk is the same either way.",
             color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "kt_velocity.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ part 9: the check on arm KB
KB_RES = (HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
          / ("cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro"
             "_kb14c4-5w0p3b1r1000vr_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank"
             "_lr0p0012_noattn") / "depth_knob")
KB_TRAINED = (4, 5, 14)


def fig_kb(plain):
    """Arm KB (the relaunch, best checkpoint) against the plain arm's best: the divergence from the 14-step walk with
    Corollary 3a's leading-order line from 5 steps, and the perplexity at every count read."""
    kbp = KB_RES / "depth_knob_theory_sr2-np-l8-ln0-kb-vr-best-reenc.json"
    if not kbp.exists():
        print("kt_kb_interpolation.png skipped: no arm KB reading")
        return
    kb = json.loads(kbp.read_text())
    band = KB_RES / "refinement_flow_confirmation_sr2-np-l8-ln0-kb-vr-best-knob-band.json"
    band = json.loads(band.read_text())["knob"]["loss"] if band.exists() else {}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for d, lab, col in ((plain, "SR2-NP-L8-LN0 (plain arm)", C1), (kb, "arm KB", C2)):
        ns = [n for n in d["meta"]["counts"] if n != 14 and f"{n}|14" in d["pairs"]]
        kl = [mean(d["pairs"][f"{n}|14"]["kl"]) for n in ns]
        a1.plot(ns, kl, "-", color=col, lw=2, label=lab)
        for n, v in zip(ns, kl):
            filled = d is kb and n in KB_TRAINED
            a1.plot([n], [v], "o", ms=7, color=col, mec=col if filled else col, mew=1.5,
                    mfc=col if (filled or d is plain) else "white")
    kl5 = mean(kb["pairs"]["5|14"]["kl"])
    u = lambda n: SPAN / n
    ng = np.geomspace(5, 11, 60)               # the line falls to 0 at 14: drawn to 11, below the axis after
    a1.plot(ng, [((u(n) - u(14)) / (u(5) - u(14))) ** 2 * kl5 for n in ng], "--", color=INK, lw=1.4,
            label="Corollary 3a from 5 steps, order 1")
    a1.set_yscale("log")
    a1.set_ylim(1e-4, 0.6)
    style(a1)
    count_axis(a1)
    a1.set_ylabel("divergence from the 14-step walk, nats", color=INK)
    a1.set_title("Divergence from the fine walk", loc="left", color=INK)
    a1.annotate("7 steps: 8 times the line", xy=(7, mean(kb["pairs"]["7|14"]["kl"])), xytext=(8.2, 0.13),
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    a1.legend(frameon=False, fontsize=9, loc="lower right")
    ref = mean(plain["walks"]["7"]["ce"])
    for d, col, lab in ((plain, C1, "SR2-NP-L8-LN0 (plain arm)"), (kb, C2, "arm KB")):
        pts = {int(n): mean(w["ce"]) for n, w in d["walks"].items()}
        if d is kb:
            pts.update({int(n): v for n, v in band.items()})
        ns = sorted(pts)
        a2.plot(ns, [np.exp(pts[n]) for n in ns], "-", color=col, lw=2, label=lab)
        for n in ns:
            filled = d is plain or n in KB_TRAINED
            a2.plot([n], [np.exp(pts[n])], "o", ms=7, color=col, mec=col, mew=1.5, mfc=col if filled else "white")
    a2.axhline(np.exp(ref), color=MUTED, lw=1, ls=":")
    a2.text(40, np.exp(ref) - 0.35, "plain arm, trained walk", fontsize=9, color=MUTED, ha="right", va="top")
    a2.set_ylim(np.exp(ref) - 1.2, 54.5)
    a2.text(4.15, 54.3, f"plain arm at 4 steps: {np.exp(mean(plain['walks']['4']['ce'])):.2f}, off the scale",
            fontsize=9, color=MUTED, va="top")
    style(a2)
    count_axis(a2)
    a2.set_ylabel("perplexity, 12 batches", color=INK)
    a2.set_title("Perplexity at each step count", loc="left", color=INK)
    a2.legend(frameon=False, fontsize=9, loc="center right")
    fig.text(0.01, 0.01, "Arm KB: filled = a count the objective trains (4, 5, 14), open = never trained. "
             "Both models at step 31,000.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "kt_kb_interpolation.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ part 10: the check on arm KB-KE
KE_RES = (HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
          / ("cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro"
             "_kb14c4-5w0p3b1r1000ke0p025vr_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc"
             "_lowrank_lr0p0012_noattn") / "depth_knob")


def fig_kbke(plain):
    """Arm KB-KE against arm KB, both at step 31,000: the kinetic energy split into the endpoint term and the excess,
    the divergence from each arm's own 14-step walk, and the perplexity at every count read (band included)."""
    kbp = KB_RES / "depth_knob_theory_sr2-np-l8-ln0-kb-vr-best-reenc.json"
    kep = KE_RES / "depth_knob_theory_sr2-np-l8-ln0-kb-ke-best-reenc.json"
    if not (kbp.exists() and kep.exists()):
        print("kt_kbke.png skipped: no arm KB or arm KB-KE reading")
        return
    kb, ke = json.loads(kbp.read_text()), json.loads(kep.read_text())

    def band(res, stem):
        p = res / f"refinement_flow_confirmation_sr2-np-l8-ln0-{stem}-best-knob-band.json"
        return json.loads(p.read_text())["knob"]["loss"] if p.exists() else {}

    arms = ((kb, "arm KB", C2, band(KB_RES, "kb-vr")), (ke, "arm KB-KE", C3, band(KE_RES, "kb-ke")))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 4.5))
    for d, lab, col, _ in arms:
        ns = sorted(int(n) for n in d["walks"])
        exc = [mean(d["walks"][str(n)]["EXC"]) for n in ns]
        end = [mean(d["walks"][str(n)]["END"]) for n in ns]
        a1.plot(ns, exc, "-", color=col, lw=2, marker="o", ms=6, label=f"{lab}, excess")
        a1.plot(ns, end, "--", color=col, lw=2, marker="o", ms=6, mfc="white", mew=1.5, label=f"{lab}, endpoint term")
    a1.set_ylim(0, 0.46)
    style(a1)
    count_axis(a1)
    a1.set_ylabel("kinetic energy per token and coordinate", color=INK)
    a1.set_title("The kinetic energy, split", loc="left", color=INK)
    a1.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
    for d, lab, col, _ in arms:
        ns = [n for n in d["meta"]["counts"] if n != 14 and f"{n}|14" in d["pairs"]]
        kl = [mean(d["pairs"][f"{n}|14"]["kl"]) for n in ns]
        a2.plot(ns, kl, "-", color=col, lw=2, label=lab)
        for n, v in zip(ns, kl):
            a2.plot([n], [v], "o", ms=7, color=col, mec=col, mew=1.5, mfc=col if n in KB_TRAINED else "white")
    a2.set_yscale("log")
    a2.set_ylim(3e-4, 0.05)
    style(a2)
    count_axis(a2)
    a2.set_ylabel("divergence from the arm's 14-step walk, nats", color=INK)
    a2.set_title("Divergence from the fine walk", loc="left", color=INK)
    a2.legend(frameon=False, fontsize=9, loc="upper right")
    ref = mean(plain["walks"]["7"]["ce"])
    for d, lab, col, bd in arms:
        pts = {int(n): mean(w["ce"]) for n, w in d["walks"].items()}
        pts.update({int(n): v for n, v in bd.items()})
        ns = sorted(pts)
        a3.plot(ns, [np.exp(pts[n]) for n in ns], "-", color=col, lw=2, label=lab)
        for n in ns:
            a3.plot([n], [np.exp(pts[n])], "o", ms=7, color=col, mec=col, mew=1.5,
                    mfc=col if n in KB_TRAINED else "white")
    a3.axhline(np.exp(ref), color=MUTED, lw=1, ls=":")
    a3.text(56, np.exp(ref) - 0.06, "SR2-NP-L8-LN0, trained walk", fontsize=9, color=MUTED, ha="right", va="top")
    a3.set_ylim(np.exp(ref) - 0.35, 50.0)
    style(a3)
    count_axis(a3)
    a3.set_ylabel("perplexity, 12 batches", color=INK)
    a3.set_title("Perplexity at each step count", loc="left", color=INK)
    a3.legend(frameon=False, fontsize=9, loc="upper right")
    fig.text(0.01, 0.01, "Filled = a count the objective trains (4, 5, 14), open = never trained (right two panels); "
             "left panel: solid = excess, dashed = endpoint term. Both arms at step 31,000.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "kt_kbke.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_walk()
    fig_stylised()
    fig_line()
    data = {stem: load(stem) for _, stem, _ in CKPTS}
    if all(v is not None and "fits" in v for v in data.values()):
        fig_decomposition(data)
        fig_calibration(data)
        fig_kinetic(data)
        fig_order(data)
        asis = load(ASIS)
        if asis is not None and "fits" in asis:
            fig_velocity(data, asis)
        fig_kb(data["best-reenc"])
        fig_kbke(data["best-reenc"])
    else:
        print("measured figures skipped: missing", [s for s, v in data.items() if v is None or "fits" not in v])
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
