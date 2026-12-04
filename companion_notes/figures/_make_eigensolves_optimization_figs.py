"""Figures for productization/eigensolves_optimization/ (2026-12-04).

Read from notebooks/conservative_arch/scaleup/results/eigensolve_routes/ (debug/eigensolve_routes.py on the SR2-NP-L8
best checkpoint). Writes into figures/eigensolves_optimization/:
  eo_step_budget.png    roofline estimate of each component's time in one forward and backward of a training
                        micro-batch (16 x 512 tokens) on an A100 80 GB; the mode solve with its range (SVD at 10 to 30 ms
                        per call)
  eo_kernels.png        kernels launched per micro-batch by component, forward and backward
  eo_stiff_modes.png    modes per token whose omega dt exceeds 0.25, 0.5, 1 and 2, layer by layer (mean)
  eo_dominant_wells.png left, the strongest well's share of tr(M), layer by layer; right, the largest omega dt left to
                        the explicit kick once the m strongest wells are solved (99th percentile over tokens)
  eo_warm_start.png     left, how far M moves from the previous layer; right, the error of the stiffnesses and of the
                        operator after one and two corrections of the previous layer's eigenbasis (99th percentile)
  eo_route3_terms.png   error of the Taylor-in-time flow (float32) against the eigendecomposition, by number of terms
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE, RED, LIGHT = "#2a78d6", "#eb6834", "#e34948", "#c9c8c3"
RAMP4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]       # ordinal blue ramp, steps 250 / 400 / 550 / 700
HERE = Path(__file__).resolve().parent
OUT = HERE / "eigensolves_optimization"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/eigensolve_routes"

NAMES = {
    "well_parameters": "well generator (wells from the context)",
    "mode_solve": "mode solve (Gram, SVD, lift)",
    "layer_step_other": "rest of the layer step",
    "curvature_G": "curvature factor G, diagonal spring",
    "osc_coeffs": "oscillator coefficients (series)",
    "forces": r"$V_\theta$ force at the midpoint",
    "fock_and_glue": "Fock registers and glue",
    "exact_substeps": "exact substeps (project, lift)",
    "context_channels": "context channels",
}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax, grid=True, axis="both"):
    if grid:
        ax.grid(True, axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


# ------------------------------------------------------------------ accounting
BW, MM, FLOOR = 0.75 * 2.039e12, {"float32": 0.5 * 156e12, "float64": 0.75 * 19.5e12}, 4e-6


def est(r, svd):
    lab, ph, op, kind, dt, fl, bs, bf = r
    tm = (bs * 16 + bf) / BW
    if kind == "solver":
        return svd
    if kind == "mm":
        return max(FLOOR, fl * 16 / MM.get(dt.split("/")[0], MM["float32"]), tm)
    return max(FLOOR, tm)


A = json.load(open(RES / "accounting.json"))
rows = [r for r in A["rows"] if r[2] != "_unsafe_view"]
comp = {}
for r in rows:
    c = comp.setdefault(r[0], {"e10": 0.0, "e20": 0.0, "e30": 0.0, "kf": 0, "kb": 0})
    for s in (10, 20, 30):
        c[f"e{s}"] += est(r, s / 1e3)
    c["k" + r[1][0]] += 1
keys = [k for k in NAMES if k in comp]
other = [k for k in comp if k not in NAMES]
vals = [comp[k]["e20"] * 1e3 for k in keys] + [sum(comp[k]["e20"] for k in other) * 1e3]
labels = [NAMES[k] for k in keys] + ["head, loss, embedding, other"]
order = np.argsort(vals)
tot = sum(vals)
fig, ax = plt.subplots(figsize=(8.6, 4.6))
y = np.arange(len(vals))
cols = [ORANGE if labels[i].startswith("mode solve") else BLUE for i in order]
ax.barh(y, [vals[i] for i in order], color=cols, height=0.62)
ms = labels.index("mode solve (Gram, SVD, lift)")
yi = list(order).index(ms)
lo, hi = comp["mode_solve"]["e10"] * 1e3, comp["mode_solve"]["e30"] * 1e3
ax.plot([lo, hi], [yi, yi], color=INK, lw=1.2)
for xx in (lo, hi):
    ax.plot([xx, xx], [yi - 0.18, yi + 0.18], color=INK, lw=1.2)
for j, i in enumerate(order):
    txt = f"{vals[i]:.0f} ms  ({100 * vals[i] / tot:.0f}%)"
    ax.text(max(vals[i], hi if i == ms else 0) + 6, j, txt, va="center", fontsize=9.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([labels[i] for i in order], color=INK)
ax.set_xlabel("estimated ms per micro-batch, forward and backward (16 x 512 tokens, A100 80 GB)", color=MUTED)
ax.set_xlim(0, max(vals) * 1.32)
ax.set_title(f"Where a training micro-batch goes: roofline estimate, {tot / 1e3:.2f} s in all", loc="left", color=INK)
style(ax, axis="x")
save(fig, "eo_step_budget.png")

kf = [comp[k]["kf"] for k in keys] + [sum(comp[k]["kf"] for k in other)]
kb = [comp[k]["kb"] for k in keys] + [sum(comp[k]["kb"] for k in other)]
order = np.argsort([a + b for a, b in zip(kf, kb)])
fig, ax = plt.subplots(figsize=(8.6, 4.6))
ax.barh(y, [kf[i] for i in order], color=BLUE, height=0.62, label="forward")
ax.barh(y, [kb[i] for i in order], left=[kf[i] for i in order], color=ORANGE, height=0.62, label="backward",
        edgecolor="white", linewidth=1.5)
nk = sum(kf) + sum(kb)
for j, i in enumerate(order):
    ax.text(kf[i] + kb[i] + 120, j, f"{kf[i] + kb[i]:,}  ({100 * (kf[i] + kb[i]) / nk:.0f}%)", va="center",
            fontsize=9.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([labels[i] for i in order], color=INK)
ax.set_xlabel("kernels launched per micro-batch, forward and backward", color=MUTED)
ax.set_xlim(0, max(a + b for a, b in zip(kf, kb)) * 1.25)
ax.legend(frameon=False, loc="lower right")
ax.set_title(f"Kernel launches: {nk:,} per micro-batch", loc="left", color=INK)
style(ax, axis="x")
save(fig, "eo_kernels.png")

# ------------------------------------------------------------------ routes
RP = RES / "routes.json"
if RP.exists():
    R = json.load(open(RP))
    L = {int(k): v for k, v in R["layers"].items()}
    lays = sorted(L)
    THR = R["thresholds"]

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for th, c in zip(THR, RAMP4):
        m = [L[l][f"n_over_{th}"]["mean"] for l in lays]
        ax.plot(lays, m, "-o", color=c, lw=2, ms=6, label=rf"$\omega\,\Delta t > {th:g}$".replace(r"\,", " "))
    ax.axhline(16, color=MUTED, lw=1, ls=":"); ax.text(lays[-1], 16.4, "modes the solve keeps (16)", ha="right", fontsize=9, color=MUTED)
    ax.set_xlabel("layer", color=MUTED); ax.set_ylabel("modes per token (mean)", color=MUTED)
    ax.set_xticks(lays); ax.set_xlim(lays[0] - 0.3, lays[-1] + 0.3)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    ax.set_title("How many of the 32 modes are stiff", loc="left", color=INK)
    style(ax)
    save(fig, "eo_stiff_modes.png")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(lays, [L[l]["share_1"]["q"][0] for l in lays], "-o", color=BLUE, lw=2, ms=6, label="strongest well")
    a1.plot(lays, [L[l]["share_2"]["q"][0] for l in lays], "-o", color=ORANGE, lw=2, ms=6, label="two strongest")
    a1.set_ylim(0, 1.02); a1.set_xticks(lays)
    a1.set_xlabel("layer", color=MUTED); a1.set_ylabel("share of tr(M), median over tokens", color=MUTED)
    a1.legend(frameon=False, fontsize=9.5, loc="lower right"); a1.set_title("Weight of the strongest wells", loc="left", color=INK)
    style(a1)
    for mw, c in zip((1, 2, 3, 4), RAMP4):
        a2.plot(lays, [L[l][f"rest_wdt_dom{mw}"]["q"][2] for l in lays], "-o", color=c, lw=2, ms=6,
                label=f"{mw} well{'s' if mw > 1 else ''} solved")
    a2.axhline(2.0, color=RED, lw=1.2, ls="--"); a2.text(lays[-1], 2.05, "stability wall of the explicit kick", color=RED, fontsize=9, ha="right")
    a2.set_xticks(lays); a2.set_xlabel("layer", color=MUTED)
    a2.set_ylabel(r"largest $\omega\,\Delta t$ left to the kick, p99".replace(r"\,", " "), color=MUTED)
    a2.legend(frameon=False, fontsize=9.5); a2.set_title("Stiffness left after the strongest wells", loc="left", color=INK)
    style(a2)
    save(fig, "eo_dominant_wells.png")

    lw = [l for l in lays if "drift_M" in L[l]]
    if lw:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
        a1.plot(lw, [L[l]["drift_M"]["q"][0] for l in lw], "-o", color=BLUE, lw=2, ms=6, label="change of M, median")
        a1.plot(lw, [L[l]["sin_angle_top4"]["q"][0] for l in lw], "-o", color=ORANGE, lw=2, ms=6,
                label="largest angle of the top-4 modes (sine), median")
        a1.set_yscale("log"); a1.set_xticks(lw); a1.set_xlabel("layer", color=MUTED)
        a1.set_yticks([0.3, 0.5, 1, 2, 3]); a1.set_yticklabels(["0.3", "0.5", "1", "2", "3"]); a1.minorticks_off()
        a1.set_ylabel("relative to the previous layer", color=MUTED)
        a1.legend(frameon=False, fontsize=9.5); a1.set_title("How far the curvature moves per layer", loc="left", color=INK)
        style(a1)
        a2.plot(lw, [L[l]["warm1_eig_err"]["q"][2] for l in lw], "-o", color=BLUE, lw=2, ms=6,
                label="stiffnesses, one or two corrections")
        a2.plot(lw, [L[l]["warm1_op_err"]["q"][2] for l in lw], "-o", color=ORANGE, lw=2, ms=6, label="operator, one correction")
        a2.plot(lw, [L[l]["warm2_op_err"]["q"][2] for l in lw], "--o", color=ORANGE, lw=1.4, ms=5, label="operator, two corrections")
        a2.set_yscale("log"); a2.set_xticks(lw); a2.set_xlabel("layer", color=MUTED)
        a2.set_ylabel("error relative to the largest stiffness, p99", color=MUTED)
        a2.legend(frameon=False, fontsize=9.5); a2.set_title("Warm start from the previous layer", loc="left", color=INK)
        style(a2)
        save(fig, "eo_warm_start.png")

    NT = R["nterms"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for key, c, lab in (("r3_dx_err", BLUE, "displacement"), ("r3_v_err", ORANGE, "velocity")):
        p99 = [max(L[l][f"{key}_{N}"]["q"][2] for l in lays) for N in NT]
        mx = [max(L[l][f"{key}_{N}"]["q"][3] for l in lays) for N in NT]
        ax.plot(NT, p99, "-o", color=c, lw=2, ms=6, label=f"{lab}, p99 (worst layer)")
        ax.plot(NT, mx, "--o", color=c, lw=1.4, ms=5, label=f"{lab}, max", alpha=0.85)
    ax.set_yscale("log"); ax.set_xticks(NT); ax.set_ylim(5e-8, 3e-6)
    ax.set_xlabel("terms of the series", color=MUTED); ax.set_ylabel("relative error against the eigendecomposition", color=MUTED)
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("The flow without eigenvectors, in float32", loc="left", color=INK)
    style(ax)
    save(fig, "eo_route3_terms.png")
