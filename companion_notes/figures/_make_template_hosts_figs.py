"""Figures for semantic_templates/Template_Hosts_Time_Flow_and_Energy.md (2026-12-23).

Writes into figures/template_hosts/:
  th_path.png     measured: (a) the cosine of successive layer displacements, SR2-NP-L8 against FF14 at 0.53B tokens
                  (debug/depth_smoothness.py and debug/template_depth_test.py outputs in results/depth_smoothness/);
                  (b) the tangential direction coherence and (c) the finite-difference forecast error per layer,
                  SR2-NP-L8-4B against the matched GPT-2 at 2.13B tokens (Cell 6b-10 output in the 4B results folder)
  th_refine.png   measured: Gate 3 of Cell 6b-7, the perplexity when the same total time T = 8 is run in N steps, SR2-NP-L8
                  at 0.53B, 2.13B and 4.26B tokens (the trained N is 8)
  th_well.png     textbook model, made-up constants: (a) the force of a Gaussian well and of a steering push along a line
                  through the well's centre; (b) the total energy of two damped particles against time, with the well's rim;
                  (c) the binding plane, kinetic energy against distance, with the bound region and both paths
  th_knob.png     measured: the plain arm SR2-NP-L8-LN0 against arm KB, its branch trained on variable step counts (fine walk
                  14, coarse walks 4 and 5): (a) perplexity against the number of steps, (b) the relative end-state distance
                  from the 14-step walk (debug/depth_knob_theory_check.py outputs in each arm's results folder, depth_knob/)
  th_flow.png     schematic, made-up landscape and maps: (a) damped paths in one landscape with a template well;
                  (b) a chain of eight unrelated maps, where a template region has to be drawn anew for every block
"""
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Patch

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
GREEN, BLUE, RED, PURPLE, GREY, ORANGE = "#22C55E", "#3B82F6", "#EF4444", "#8B5CF6", "#9CA3AF", "#F59E0B"
INK, MUTED = "#1F2937", "#6B7280"
CONS, TF = BLUE, RED
HERE = Path(__file__).resolve().parent
OUT = HERE / "template_hosts"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
TAG = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_{st}L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn"
RUNS = [("0.53B tokens", "", "32500steps", GREY),
        ("2.13B tokens", "st130000_", "130Ksteps", ORANGE),
        ("4.26B tokens", "st260000_pool4000M_", "260Ksteps", BLUE)]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def style(ax):
    ax.grid(True, color="#E5E7EB", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=MUTED)


# ---- th_path.png (measured) ----
ds = RES / "depth_smoothness"
ff = json.load(open(ds / "depth_smoothness_ff14.json"))
fl = json.load(open(ds / "sr2np_l8/flow_l8.json"))
c10 = (RES / TAG.format(st="st260000_pool4000M_") / "Cell-6b-10_is_trajectory_more_forecastable_than_transformer_L8-SR2-NP_OWT_260Ksteps_output.txt").read_text()


def row(label):
    """mean values per layer from a Cell 6b-10 row such as 'Fock  tan  l1: +0.848/+0.867 ...'"""
    line = next(x for x in c10.splitlines() if x.strip().startswith(label))
    return [float(a) for a, _ in re.findall(r"l\d+: ([+-]?[0-9.]+)/([+-]?[0-9.]+)", line)]


coh_f, coh_g = row("Fock  tan"), row("GPT-2 tan")
fd_f, fd_g = row("Fock  finite-diff"), row("GPT-2 finite-diff")
assert len(coh_f) == len(coh_g) == len(fd_f) == len(fd_g) == 7, (len(coh_f), len(coh_g), len(fd_f), len(fd_g))
fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
ax = axs[0]
pairs = np.arange(len(ff["cos_succ"]))
ax.plot(pairs, fl["cos successive D (text)"], "-o", color=CONS, lw=2, ms=5, label="SR2-NP-L8")
ax.plot(pairs, ff["cos_succ"], "-o", color=TF, lw=2, ms=5, label="FF14 (GPT-2)")
ax.axhline(0, color=GREY, lw=1, ls=":")
ax.set_ylim(-0.25, 1.05)
ax.set_xticks(pairs, [f"{l},{l + 1}" for l in pairs])
ax.set_xlabel("layers l, l+1")
ax.set_title("(a) Successive steps, 0.53B tokens")
ax.set_ylabel("cosine of successive displacements")
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.6))
style(ax)
ax = axs[1]
lay = np.arange(1, 8)
ax.plot(lay, coh_f, "-o", color=CONS, lw=2, ms=5, label="SR2-NP-L8-4B")
ax.plot(lay, coh_g, "-o", color=TF, lw=2, ms=5, label="matched GPT-2, 2.13B")
ax.axhline(0, color=GREY, lw=1, ls=":")
ax.text(7.1, 0.02, "unrelated steps", color=MUTED, fontsize=9, va="bottom", ha="right")
ax.set_ylim(-0.25, 1.05)
ax.set_xticks(lay)
ax.set_xlabel("layer l")
ax.set_ylabel("direction coherence (tangential)")
ax.set_title("(b) Coherence, Cell 6b-10")
ax.legend(frameon=False, loc="center right")
style(ax)
ax = axs[2]
ax.plot(lay, fd_f, "-o", color=CONS, lw=2, ms=5, label="SR2-NP-L8-4B")
ax.plot(lay, fd_g, "-o", color=TF, lw=2, ms=5, label="matched GPT-2, 2.13B")
ax.axhline(np.sqrt(2), color=GREY, lw=1, ls=":")
ax.text(7.1, np.sqrt(2) + 0.03, "unrelated steps", color=MUTED, fontsize=9, va="bottom", ha="right")
ax.axhline(1, color=GREY, lw=1, ls="--")
ax.text(7.1, 0.97, "stay put", color=MUTED, fontsize=9, va="top", ha="right")
ax.set_ylim(0, 2.1)
ax.set_xticks(lay)
ax.set_xlabel("layer l")
ax.set_ylabel("forecast error from the last step")
ax.set_title("(c) Forecast error, Cell 6b-10")
ax.legend(frameon=False, loc="lower left")
style(ax)
fig.tight_layout()
save(fig, "th_path.png")

# ---- th_refine.png (measured) ----
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for label, st, steps, col in RUNS:
    txt = (RES / TAG.format(st=st) / f"Cell-6b-7_flow_or_maps_L8_SR2-NP_OWT_{steps}_output.txt").read_text()
    blk = txt[txt.index("GATE 3  AXIS 2"):]
    blk = blk[:blk.index("N_i -> N_j")]
    rows = [r for r in re.findall(r"^\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", blk, re.M)]
    n = np.array([int(r[0]) for r in rows])
    ppl = np.array([float(r[4]) for r in rows])
    assert 8 in n and len(n) == 10, (label, n)
    ax.plot(n, ppl, "-o", color=col, lw=2, ms=5, label=f"{label} (trained {ppl[n == 8][0]:.2f})")
    print(label, dict(zip(n.tolist(), ppl.tolist())))
ax.axvline(8, color=GREY, lw=1, ls=":")
ax.text(8.3, 30, "trained steps", color=MUTED, fontsize=9)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
ax.set_xlabel("steps N for the same total time T = 8")
ax.set_ylabel("validation perplexity")
ax.set_title("Gate 3: the trained stack cannot be subdivided")
ax.legend(frameon=False, loc="lower left", fontsize=9)
style(ax)
fig.tight_layout()
save(fig, "th_refine.png")

# ---- th_well.png (textbook model) ----
# One-dimensional particle of mass 1 in the Gaussian well V(x) = D (1 - exp(-x^2 / 2)), lengths in inflection radii,
# depth D = m upsilon^2 = 1, friction gamma. Bound exactly when E_kin / D < BC(d) = exp(-d^2 / 2).
D, GAM, DT = 1.0, 0.04, 0.01
V = lambda x: D * (1 - np.exp(-x * x / 2))
F_well = lambda x: -D * x * np.exp(-x * x / 2)


def run(x0, v0, t_end=60.0):
    x, v, out = x0, v0, []
    for _ in range(int(t_end / DT)):            # velocity Verlet with linear friction (made-up constants)
        a = F_well(x) - GAM * v
        x = x + v * DT + 0.5 * a * DT * DT
        v = (v + 0.5 * a * DT + 0.5 * (F_well(x) - GAM * v) * DT) / (1 + 0.5 * GAM * DT)
        out.append((x, v))
        if abs(x) > 5:                          # left the well's neighbourhood
            break
    o = np.array(out)
    return o[:, 0], o[:, 1]


paths = {"slow, captured": (run(-3.0, 0.6), GREEN), "fast, passes": (run(-3.0, 1.0), RED)}
fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.0))
ax = axs[0]
xs = np.linspace(-4, 4, 400)
ax.plot(xs, F_well(xs), color=GREEN, lw=2.2, label="Gaussian well: restoring, local")
alpha = float(np.max(np.abs(F_well(xs))))
ax.plot(xs, np.full_like(xs, alpha), color=PURPLE, lw=2.2, ls="--", label="steering: the same push everywhere")
ax.axhline(0, color=GREY, lw=1)
ax.axvline(0, color=GREY, lw=1, ls=":")
ax.set_xlabel("position along a line through the centre (inflection radii)")
ax.set_ylabel("force")
ax.set_title("(a) A basin against a constant push")
ax.legend(frameon=False, loc="lower left", fontsize=9)
style(ax)
ax = axs[1]
for name, ((x, v), col) in paths.items():
    t = np.arange(1, len(x) + 1) * DT
    ax.plot(t, 0.5 * v * v + V(x), color=col, lw=2, label=name)
    print(name, "final |x| =", round(abs(x[-1]), 2), "final E =", round(0.5 * v[-1] ** 2 + V(x[-1]), 3))
ax.axhline(D, color=INK, lw=1.2, ls="--")
ax.text(58, D + 0.02, "rim of the well", color=INK, fontsize=9, va="bottom", ha="right")
ax.set_xlabel("time")
ax.set_ylabel("total energy")
ax.set_title("(b) Friction only lowers the energy")
ax.legend(frameon=False, loc="upper right", fontsize=9)
style(ax)
ax = axs[2]
d = np.linspace(0, 4.5, 300)
bc = np.exp(-d * d / 2)
ax.fill_between(d, 0, bc, color=GREEN, alpha=0.12, lw=0)
ax.plot(d, bc, color=GREEN, lw=2)
for name, ((x, v), col) in paths.items():
    ax.plot(np.abs(x), 0.5 * v * v / D, color=col, lw=1.1, alpha=0.85, label=name)
hs, ls = ax.get_legend_handles_labels()
hs.append(Patch(color=GREEN, alpha=0.12)); ls.append("bound region")
ax.set_xlim(0, 4.5)
ax.set_ylim(0, 0.9)
ax.set_xlabel("distance from the centre (inflection radii)")
ax.set_ylabel("kinetic energy / depth")
ax.set_title("(c) The binding condition")
ax.legend(hs, ls, frameon=False, loc="upper right", fontsize=9)
style(ax)
fig.tight_layout()
save(fig, "th_well.png")

# ---- th_knob.png (measured) ----
KNOB = {"plain arm SR2-NP-L8-LN0 (trained at 7)": ("ln0_ro_", "depth_knob_theory_sr2-np-l8-ln0-best-reenc.json", GREY, [7]),
        "arm KB (trained at 4, 5 and 14)": ("ln0_ro_kb14c4-5w0p3b1r1000vr_", "depth_knob_theory_sr2-np-l8-ln0-kb-vr-best-reenc.json", BLUE, [4, 5, 14])}
KTAG = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_{k}L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn"
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0))
for label, (k, fn, col, trained) in KNOB.items():
    j = json.load(open(RES / KTAG.format(k=k) / "depth_knob" / fn))
    ns = sorted(int(n) for n in j["walks"])
    ppl = [float(np.exp(np.mean(j["walks"][str(n)]["ce"]))) for n in ns]
    print(label, dict(zip(ns, [round(x, 2) for x in ppl])))
    axs[0].plot(ns, ppl, "-o", color=col, lw=2, ms=5, label=label)
    axs[0].plot(trained, [ppl[ns.index(t)] for t in trained], "s", color=col, ms=10, mfc="none", mew=1.6)
    dn = [n for n in ns if n != 14]
    dd = [float(np.mean(j["pairs"][f"{n}|14"]["D"])) for n in dn]
    print(label, "D vs 14:", dict(zip(dn, [round(x, 3) for x in dd])))
    axs[1].plot(dn, dd, "-o", color=col, lw=2, ms=5, label=label)
for ax in axs:
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 5, 7, 10, 14, 21, 28, 56], ["4", "5", "7", "10", "14", "21", "28", "56"])
    ax.set_xlabel("steps for the same total time")
    style(ax)
axs[0].set_ylabel("perplexity, Cell 6b-7 batches")
axs[0].set_title("(a) Perplexity across step counts")
axs[0].text(0.30, 0.55, "squares: counts drawn in training", transform=axs[0].transAxes, color=MUTED, fontsize=9)
axs[0].legend(frameon=False, loc="upper right", fontsize=9)
axs[1].set_ylabel("end-state distance from the 14-step walk")
axs[1].set_ylim(0, None)
axs[1].set_title("(b) Where the walks end")
axs[1].legend(frameon=False, loc="upper left", fontsize=9)
fig.tight_layout()
save(fig, "th_knob.png")

# ---- th_flow.png (schematic) ----
rng = np.random.default_rng(5)
fig, axs = plt.subplots(1, 2, figsize=(12, 5.0))
ax = axs[0]
wells = [((1.4, 0.9), 1.3, 0.8, GREEN), ((-1.2, -0.6), 0.9, 1.0, GREY), ((0.6, -1.5), 0.7, 0.7, GREY)]


def pot(p):
    return -sum(dep * np.exp(-((p[..., 0] - c[0]) ** 2 + (p[..., 1] - c[1]) ** 2) / (2 * w * w)) for c, dep, w, _ in wells)


def force(p):
    f = np.zeros(2)
    for c, dep, w, _ in wells:
        r = p - np.array(c)
        f += -dep * r / (w * w) * np.exp(-(r @ r) / (2 * w * w))
    return f


g = np.linspace(-3, 3, 200)
X, Y = np.meshgrid(g, g)
ax.contour(X, Y, pot(np.stack([X, Y], -1)), levels=14, colors=GREY, linewidths=0.6)
for (c, _, w, col) in wells:
    ax.add_patch(Ellipse(c, 2 * w, 2 * w, fill=False, ec=col, lw=2 if col == GREEN else 1, ls="-" if col == GREEN else ":"))
ax.text(1.4, 1.9, "template well", color=GREEN, ha="center", fontsize=10)
for x0, v0, col in (((-2.6, 2.4), (1.1, -0.35), BLUE), ((-2.7, 1.2), (1.3, 0.1), BLUE), ((2.6, -2.6), (-0.2, 1.4), BLUE)):
    p, v, path = np.array(x0, float), np.array(v0, float), []
    for _ in range(2200):
        v = v + 0.01 * (force(p) - 0.35 * v)
        p = p + 0.01 * v
        path.append(p.copy())
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], color=col, lw=1.6)
    ax.plot(path[::275, 0], path[::275, 1], "o", color=col, ms=4)
ax.set_xlim(-3, 3)
ax.set_ylim(-3, 3)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("(a) One law, one landscape: paths settle")
ax = axs[1]
p = np.array([-2.2, -1.8])
pts = [p.copy()]
cents = []
for l in range(8):
    th = rng.uniform(-np.pi, np.pi)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    p = 0.55 * R @ p + rng.normal(0, 0.9, 2)
    p = np.clip(p, -2.7, 2.7)
    pts.append(p.copy())
    while True:                                 # keep the drawn regions apart, so that their numbers stay readable
        c = rng.uniform(-2.3, 2.3, 2)
        if all(np.hypot(*(c - q)) > 1.3 for q in cents):
            break
    cents.append(c)
    ax.add_patch(Ellipse(c, rng.uniform(0.8, 1.4), rng.uniform(0.5, 1.0), angle=rng.uniform(0, 180), fill=False, ec=ORANGE, lw=1.2, ls="--"))
    ax.text(c[0], c[1], f"{l + 1}", color=ORANGE, fontsize=9, ha="center", va="center")
pts = np.array(pts)
ax.plot(pts[:, 0], pts[:, 1], "-", color=RED, lw=1.2)
ax.plot(pts[:, 0], pts[:, 1], "o", color=RED, ms=5)
for i in (0, len(pts) - 1):
    ax.text(pts[i][0] + 0.08, pts[i][1] + 0.12, "start" if i == 0 else "after block 8", color=RED, fontsize=9)
ax.set_xlim(-3, 3)
ax.set_ylim(-3, 3)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("(b) Unrelated maps: a region per block")
fig.tight_layout()
save(fig, "th_flow.png")
