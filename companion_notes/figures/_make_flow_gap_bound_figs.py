"""Figures for depth_ladder/The_Flow_Gap_Bound.md (2026-12-08).

Read from notebooks/conservative_arch/scaleup/results/<run tag>/flow_gap_bound_<name>.json and .npz, written by
debug/flow_gap_bound_check.py on SR2-NP-L8-2B's best checkpoint (step 126,500) and SR2-NP-L8's at 0.53B tokens. Writes
into figures/flow_gap_bound/:
  fgb_profile.png  the kick force along one trained step, per layer, 2B: its distance from the force the step uses
                   (relative), and its cosine with that force, at the 64 substep midpoints of the flow
  fgb_bound.png    every token of every layer, 2B: the flow gap g(1) against the bound in its path form, with the line
                   gap = bound; right, the same with the simple form kappa0 (delta_r + rho sigma_U)
  fgb_terms.png    per layer, medians: the gap and the three terms of the identity, 0.53B and 2B
  fgb_factors.png  per layer, medians: the bound's factors kappa0, delta_r, sigma_U, rho and the remainder's stiffness
                   number (omega_r tau)^2, 0.53B and 2B
  fgb_rho.png      the placement factor rho(theta) of a mode, with the distribution of the models' theta = omega tau / 2
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#00a888"
RAMP8 = ["#b9d4f5", "#86b6ef", "#5598e7", "#3a86de", "#2a78d6", "#1c5cab", "#14488a", "#0d366b"]  # ordinal: layers 0..7
HERE = Path(__file__).resolve().parent
OUT = HERE / "flow_gap_bound"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
TAG = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2{st}_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn"
RUNS = {"2B": (TAG.format(st="_st130000"), "sr2-np-l8-2b-step126500"),
        "0.53B": (TAG.format(st=""), "sr2-np-l8-0p5b-best")}


def load(run):
    folder, name = RUNS[run]
    d = RES / folder
    return json.load(open(d / f"flow_gap_bound_{name}.json")), np.load(d / f"flow_gap_bound_{name}.npz")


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
    ax.tick_params(colors=MUTED)


J2, Z2 = load("2B")
J05, Z05 = load("0.53B")
L = len(J2["rows"])


def med(J, key):
    return np.array([r["k16"][key]["median"] for r in J["rows"]])


# ---- fgb_profile
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
for l in range(L):
    s = Z2[f"L{l}_profile_s"]
    a1.plot(s, Z2[f"L{l}_profile_dr"], color=RAMP8[l], lw=2, label=f"layer {l}")
    a2.plot(s, Z2[f"L{l}_profile_cos"], color=RAMP8[l], lw=2, label=f"layer {l}")
for a in (a1, a2):
    a.axvline(0.5, color=MUTED, lw=1, ls=":")
    a.set_xlabel("time within the step, in units of the step")
    style(a)
a1.set_ylabel("distance from the step's kick force, relative")
a1.set_title("How far the force moves from the one the step uses")
a2.set_ylabel("cosine with the step's kick force")
a2.set_title("Its direction")
a2.legend(frameon=False, fontsize=9, ncol=2, loc="lower left")
fig.suptitle("SR2-NP-L8-2B: the kick force along one trained step (median over 2,048 tokens)", y=1.02, fontsize=12)
save(fig, "fgb_profile.png")

# ---- fgb_bound
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for a, key, title in ((axes[0], "bound_path", "Bound, path form"), (axes[1], "bound_simple", "Bound, simple form")):
    lo, hi = 1e9, 0
    for l in range(L):
        g, b = Z2[f"L{l}_g1"], Z2[f"L{l}_{key}"]
        idx = np.random.default_rng(0).choice(len(g), min(400, len(g)), replace=False)
        a.scatter(b[idx], g[idx], s=8, color=RAMP8[l], alpha=0.6, lw=0, label=f"layer {l}")
        lo, hi = min(lo, g[idx].min(), b[idx].min()), max(hi, g[idx].max(), b[idx].max())
    x = np.array([lo, hi])
    a.plot(x, x, color=INK, lw=1.2, label="gap = bound")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("bound, relative to the flow's displacement")
    a.set_title(title)
    style(a)
axes[0].set_ylabel("flow gap g(1) of the trained step")
axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
fig.suptitle("SR2-NP-L8-2B: every token below the line (400 tokens per layer shown)", y=1.02, fontsize=12)
save(fig, "fgb_bound.png")

# ---- fgb_terms
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
x = np.arange(L)
for a, (run, J) in zip(axes, (("0.53B", J05), ("2B", J2))):
    w = 0.2
    a.bar(x - 1.5 * w, med(J, "g1"), w, color=INK, label="gap g(1)")
    a.bar(x - 0.5 * w, med(J, "term_i"), w, color=BLUE, label="(i) force variation")
    a.bar(x + 0.5 * w, med(J, "term_ii"), w, color=ORANGE, label="(ii) impulse placement")
    a.bar(x + 1.5 * w, med(J, "term_iii"), w, color=AQUA, label="(iii) friction splitting")
    a.set_xticks(x)
    a.set_xlabel("layer")
    a.set_title(f"SR2-NP-L8, {run} tokens")
    style(a)
axes[0].set_ylabel("relative to the flow's displacement (median)")
axes[1].legend(frameon=False, fontsize=9)
save(fig, "fgb_terms.png")

# ---- fgb_factors
keys = [("kappa0", "free-drift kick share"), ("delta_r", "force variation along the step"),
        ("sigma_U", "share on the stiff modes"), ("rho_max", "placement factor"),
        ("kick_stiffness", "remainder stiffness number")]
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
for a, (k, t) in zip(axes, keys):
    a.plot(x, med(J05, k), "o-", color=BLUE, lw=2, ms=6, label="0.53B")
    a.plot(x, med(J2, k), "o-", color=ORANGE, lw=2, ms=6, label="2B")
    a.set_xticks(x)
    a.set_xlabel("layer")
    a.set_title(t, fontsize=10)
    style(a)
axes[0].legend(frameon=False, fontsize=9)
fig.suptitle("The bound's factors per layer (medians over 2,048 tokens)", y=1.04, fontsize=12)
save(fig, "fgb_factors.png")

# ---- fgb_rho: two panels on one x axis (no second y scale)
th = np.linspace(1e-3, 6, 2000)
rho = np.abs(np.sin(th) * (th - np.sin(th))) / th ** 2
fig, (a, b) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
a.plot(2 * th, rho, color=INK, lw=2, label="placement factor, no friction")
a.plot(2 * th, th ** 2 / 6, color=MUTED, lw=1.2, ls="--", label="small-step limit")
a.set_ylim(0, 0.32)
a.set_ylabel("placement factor rho")
a.set_title("A constant force applied as one mid-step impulse")
a.legend(frameon=False, fontsize=9, loc="upper right")
style(a)
for run, Z, c in (("0.53B", Z05, BLUE), ("2B", Z2, ORANGE)):
    t = np.concatenate([Z[f"L{l}_theta"].ravel() for l in range(L)])
    b.hist(2 * t, bins=np.linspace(0, 12, 61), histtype="step", color=c, lw=1.8, density=True, label=f"SR2-NP-L8, {run}")
b.set_xlabel("omega tau, how far a mode turns in one step")
b.set_ylabel("share of modes (density)")
b.legend(frameon=False, fontsize=9, loc="upper right")
style(b)
save(fig, "fgb_rho.png")
