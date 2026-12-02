"""Figures for depth_ladder/Near_Flow_Criteria.md (2026-12-02).

Two schematics computed from a toy, and data figures read from notebooks/conservative_arch/scaleup/results/depth_smoothness/
(template_depth_test.py flowonly=1 and refinement_flow_confirmation.py on SR2-NP-L8's checkpoints; depth_smoothness.py on
FF14 and GPT-2 small). Writes into figures/near_flow_criteria/:
  nf_layer_flow.png    a toy layer: a damped oscillator with a nonlinear remainder force, one step of the splitting the
                       ladder uses (exact linear flow, one kick in the middle) cut into k substeps, against the exact flow;
                       right, the gap g_k against k, the toy and SR2-NP-L8's layers, with the slope of a second-order step
  nf_stack_fan.png     the whole stack as a sum of propagated layer defects (the identity of §4.2), drawn on a toy stack
  nf_gap_vs_kick.png   SR2-NP-L8, every layer at every checkpoint: the flow gap of the trained step against the kick share
  nf_decomposition.png the growth from step 1,500 of the median gap, the step length, the absolute defect and the
                       whole-stack penalty (indexed); right, the absolute defect per layer at each checkpoint
  nf_convergence.png   the whole-stack penalty against the substeps per layer at each checkpoint, and as a fraction of its limit
  nf_criteria_map.png  SR2-NP-L8 along training, FF14 and GPT-2 small on the plane of the per-layer gap (left) or the
                       absolute defect (right) against the whole-stack penalty
  nf_attribution.png   the penalty with only some layers on their flow (written when the flowlayers outputs exist)
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE, AQUA, YELLOW, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"
RAMP5 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # ordinal blue ramp, steps 250 / 350 / 450 / 550 / 700
HERE = Path(__file__).resolve().parent
OUT = HERE / "near_flow_criteria"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/depth_smoothness"
STEPS = [1500, 3000, 5000, 22500, 31000]              # 31,000: the run's best checkpoint
R = np.sqrt(384.0)                                 # radius of the LayerNorm sphere, d = 384


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax, grid=True):
    if grid:
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def flow(s):
    p = RES / (f"sr2np_l8_along_training/flow_l8_step{s}.json" if s != 31000 else "sr2np_l8/flow_l8.json")
    return json.load(open(p))["text"]


def refine(s):
    p = RES / (f"sr2np_l8_along_training/refine_l8_step{s}.json" if s != 31000 else "sr2np_l8/refinement_flow_confirmation_sr2-np-l8.json")
    return json.load(open(p))


FL = {s: flow(s) for s in STEPS}
RF = {s: refine(s) for s in STEPS}
G1 = {s: np.array([r["gap"]["1"] for r in FL[s]]) for s in STEPS}
DISP = {s: np.array([r["disp"] for r in FL[s]]) for s in STEPS}
NORM = {s: np.array([r["state"] for r in FL[s]]) for s in STEPS}
EPS = {s: G1[s] * DISP[s] / NORM[s] for s in STEPS}                    # absolute defect, relative to the state's norm
KICK = {s: np.array([RF[s]["kick_share"][str(l)]["h_share_median"] for l in range(8)]) for s in STEPS}
PEN = {s: {n: RF[s]["gate3"]["per-layer flow"][str(8 * n)] - RF[s]["gate3"]["per-layer flow"]["8"] for n in (2, 4, 8)} for s in STEPS}


# ---- toy layer: m h'' = -gamma m h' - K (h - mu) + r(h), K exact with friction, r by one kick per substep ----
GAM, W0 = 0.1, 1.3
K_lin = np.array([[0.0, 1.0], [-W0 ** 2, -GAM]])                  # per coordinate: (x, v)' = K_lin (x, v)


def remainder(h):
    return 0.9 * np.array([np.sin(1.7 * h[1]), -np.tanh(1.2 * h[0])]) - 0.4 * h * (h @ h) / 4.0


def lin_flow(h, v, t):
    w, V = np.linalg.eig(K_lin)
    E = (V @ np.diag(np.exp(w * t)) @ np.linalg.inv(V)).real
    out = E @ np.vstack([h, v])
    return out[0], out[1]


def split_step(h, v, dt, k):
    tau = dt / k
    for _ in range(k):
        h, v = lin_flow(h, v, tau / 2)
        v = v + tau * remainder(h)
        h, v = lin_flow(h, v, tau / 2)
    return h, v


def exact(h, v, dt, n=20000):
    def f(y):
        hh, vv = y[:2], y[2:]
        return np.concatenate([vv, -W0 ** 2 * hh - GAM * vv + remainder(hh)])
    y, tau, path = np.concatenate([h, v]), dt / n, []
    for _ in range(n):
        k1 = f(y); k2 = f(y + tau / 2 * k1); k3 = f(y + tau / 2 * k2); k4 = f(y + tau * k3)
        y = y + tau / 6 * (k1 + 2 * k2 + 2 * k3 + k4); path.append(y[:2].copy())
    return y[:2], np.array(path)


h0, v0, DT = np.array([1.0, 0.2]), np.array([-0.2, 1.1]), 1.6
h_inf, path = exact(h0, v0, DT)
KS = [1, 2, 4, 8, 16, 32]
HK = {k: split_step(h0, v0, DT, k)[0] for k in KS}
D = np.linalg.norm(h_inf - h0)
g_toy = {k: np.linalg.norm(HK[k] - h_inf) / D for k in KS}

fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.22})
ax = axs[0]
ax.plot(path[:, 0], path[:, 1], color=MUTED, lw=2, zorder=1, label="the layer's flow over one layer time")
ax.annotate("", xy=h_inf, xytext=h0, arrowprops=dict(arrowstyle="->", color=MUTED, lw=1, ls="--"))
ax.annotate(r"$D$: the flow's displacement", (h0 + h_inf) / 2, xytext=(14, -6), textcoords="offset points", color=MUTED, fontsize=10)
ax.plot(*h0, "o", color=INK, ms=9, zorder=4); ax.annotate("input", h0, xytext=(8, -4), textcoords="offset points", color=INK)
for c, k in zip([ORANGE, RAMP5[2], RAMP5[3], RAMP5[4]], [1, 2, 4, 8]):
    ax.plot(*HK[k], "o", color=c, ms=9, mec="white", mew=2, zorder=5,
            label=f"{k} substep{'s' if k > 1 else ''}" + (" (the trained step)" if k == 1 else ""))
ax.plot(*h_inf, "o", ms=13, mfc="none", mec=INK, mew=1.5, zorder=6, label="flow endpoint")
ax.annotate("", xy=HK[1], xytext=h_inf, arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.5, shrinkA=6, shrinkB=5))
ax.annotate(r"$g_{1} \, \Vert D \Vert$", (HK[1] + h_inf) / 2, xytext=(0, -22), textcoords="offset points", color=INK, ha="center")
ax.set_ylim(-0.42, 0.68); ax.set_xlabel("state, coordinate 1"); ax.set_ylabel("state, coordinate 2")
ax.set_title("One layer: substeps converge to the flow"); style(ax)
ax.legend(frameon=False, loc="lower right", fontsize=9, ncol=2)
ax = axs[1]
kk = np.array(KS[:-1], dtype=float)
ax.plot(kk, [g_toy[k] for k in KS[:-1]], color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2, label="toy layer", zorder=4)
for l, c in zip([1, 3, 5, 7], RAMP5[1:]):
    r = FL[31000][l]["gap"]
    ax.plot([1, 2, 4, 8], [r[str(k)] for k in (1, 2, 4, 8)], color=c, lw=1.8, marker="o", ms=7, mec="white", mew=1.5,
            label=f"SR2-NP-L8, layer {l}")
ref = 0.3 * kk ** -2.0
ax.plot(kk, ref, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.annotate("slope −2", (kk[-1], ref[-1]), xytext=(4, -2), textcoords="offset points", color=MUTED, fontsize=9)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(kk); ax.set_xticklabels([str(int(k)) for k in kk])
ax.set_xlabel("substeps k"); ax.set_ylabel(r"flow gap $g_k$")
ax.set_title("The gap falls as the square of the substep"); style(ax); ax.legend(frameon=False, fontsize=9, loc="lower left")
save(fig, "nf_layer_flow.png")

# ---- the stack as a sum of propagated defects (Lady Windermere's fan, on a one-dimensional toy stack) ----
Lt = 6
xg = np.linspace(0, Lt, 400)
ztr = lambda x: 1.2 * np.sin(0.55 * x) + 0.15 * x
DEF = {1: 0.22, 2: -0.12, 4: 0.18, 5: 0.30}           # defects of the layers on their flow; layers 0 and 3 kept as trained
GROW = 0.18                                           # the tail's growth per layer (its Jacobian)
fig, ax = plt.subplots(figsize=(12, 5.4))
ax.plot(xg, ztr(xg), color=INK, lw=2.5, zorder=4, label="trained stack")
ax.plot(range(Lt + 1), ztr(np.arange(Lt + 1)), "o", color=INK, ms=8, mec="white", mew=2, zorder=5)
tot = 0.0
for c, (l, d) in zip([RAMP5[1], RAMP5[2], RAMP5[3], RAMP5[4]], DEF.items()):
    x = np.linspace(l + 1, Lt, 100)
    off = d * np.exp(GROW * (x - l - 1))
    ax.plot([l, l + 1], [ztr(l), ztr(l + 1) + d], color=c, lw=1.8, zorder=3)
    ax.plot(x, ztr(x) + off, color=c, lw=1.6, ls=(0, (5, 3)), zorder=3)
    ax.plot(l + 1, ztr(l + 1) + d, "o", color=c, ms=7, zorder=4)
    ax.annotate("", xy=(l + 1, ztr(l + 1) + d), xytext=(l + 1, ztr(l + 1)), arrowprops=dict(arrowstyle="->", color=c, lw=1.2))
    ax.annotate(rf"$\delta_{{{l}}}$", (l + 1, ztr(l + 1) + d / 2), xytext=(6, 0), textcoords="offset points", color=INK, va="center")
    ax.plot(Lt + 0.04, ztr(Lt) + off[-1], "s", color=c, ms=7, zorder=4)
    tot += off[-1]
ax.annotate("", xy=(Lt + 0.35, ztr(Lt) + tot), xytext=(Lt + 0.35, ztr(Lt)), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2))
ax.plot(Lt + 0.35, ztr(Lt) + tot, "o", color=ORANGE, ms=8, zorder=5)
ax.annotate("sum of the tails = the stack's\ndeparture at the readout,\nto first order", (Lt + 0.35, ztr(Lt) + tot),
            xytext=(12, 0), textcoords="offset points", color=INK, fontsize=10, va="center")
ax.annotate(r"tail of layer 2: $J_{3 \to L} \, \delta_{2}$", (4.5, ztr(4.5) - 0.12 * np.exp(GROW * 1.5)),
            xytext=(2.3, 0.45), textcoords="data", color=MUTED, fontsize=10,
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
ax.set_xticks(range(Lt + 1)); ax.set_xticklabels([f"$z_{{{l}}}$" for l in range(Lt)] + [f"readout $z_{{{Lt}}}$"])
ax.set_xlabel(r"the state after each layer ($\delta_{\ell}$ appears where layer $\ell$'s step ends)")
ax.set_yticks([]); ax.set_ylabel("state (one coordinate)"); ax.set_xlim(-0.2, Lt + 2.3); style(ax, grid=False)
ax.set_title("The whole stack: each layer's defect, carried by the layers above it to the readout")
ax.plot([], [], color=RAMP5[3], lw=1.6, ls=(0, (5, 3)), label="one layer on its flow, the rest as trained")
ax.legend(frameon=False, loc="lower right")
save(fig, "nf_stack_fan.png")

# ---- the gap of the trained step against the kick share ----
fig, ax = plt.subplots(figsize=(7.6, 5.6))
xs = np.linspace(0.005, 0.4, 100)
for x, lab in ((0.1, "0.1"), (0.3, "0.3"), (1.0, "1")):
    ax.plot(xs, x * xs, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"ratio {lab}", (0.4, x * 0.4), xytext=(3, 0), textcoords="offset points", color=MUTED, fontsize=9, va="center")
for c, s in zip(RAMP5, STEPS):
    ax.plot(KICK[s][1:], G1[s][1:], "o", color=c, ms=8, mec="white", mew=1.5, label=f"step {s:,}", zorder=4)
    ax.plot(KICK[s][:1], G1[s][:1], "o", mfc="white", mec=c, ms=8, mew=2, zorder=4)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.007, 0.5); ax.set_ylim(0.004, 0.6)
ax.set_xlabel("kick share (position, median)"); ax.set_ylabel(r"flow gap of the trained step, $g_1$")
ax.set_title("The gap of the trained step follows the kick share"); style(ax)
ax.legend(frameon=False, loc="upper left", fontsize=9, title="layers 1 to 7 (layer 0 hollow)", title_fontsize=9)
save(fig, "nf_gap_vs_kick.png")

# ---- the decomposition ----
med_g = np.array([np.median(G1[s][1:]) for s in STEPS])
step_len = np.array([DISP[s][1:].sum() / R for s in STEPS])
abs_def = np.array([EPS[s].sum() for s in STEPS])                  # every layer, the same set as the whole-stack penalty
pen = np.array([PEN[s][8] for s in STEPS])
fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.9))
ax = axs[0]
for y, c, lab in ((pen, BLUE, "whole-stack penalty"), (abs_def, ORANGE, "absolute defect, sum over all layers"),
                  (step_len, AQUA, "step length, sum over layers 1 to 7"), (med_g, YELLOW, "median relative gap, layers 1 to 7")):
    ax.plot(STEPS, y / y[0], color=c, lw=2, marker="o", ms=8, mec="white", mew=2, label=lab)
    dy = {BLUE: -9, ORANGE: 9}.get(c, 0)
    ax.annotate(f"×{y[-1] / y[0]:.0f}", (STEPS[-1], y[-1] / y[0]), xytext=(8, dy), textcoords="offset points", color=INK, va="center", fontsize=10)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(STEPS); ax.set_xticklabels(["1.5k", "3k", "5k", "22.5k", "31k"])
ax.set_xlabel("training step"); ax.set_ylabel("value / value at step 1,500 (log)")
ax.set_title("Growth from step 1,500"); style(ax); ax.legend(frameon=False, fontsize=9, loc="upper left")
ax = axs[1]
for c, s in zip(RAMP5, STEPS):
    ax.plot(range(8), EPS[s], color=c, lw=2, marker="o", ms=8, mec="white", mew=2, label=f"step {s:,}")
ax.set_yscale("log"); ax.set_xlabel("layer"); ax.set_ylabel(r"absolute defect $g_1 \Vert D \Vert / \Vert h \Vert$")
ax.set_title("Absolute defect per layer"); ax.set_xticks(range(8)); style(ax); ax.legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "nf_decomposition.png")

# ---- convergence in the substeps ----
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
for c, s in zip(RAMP5, STEPS):
    axs[0].plot([2, 4, 8], [PEN[s][n] for n in (2, 4, 8)], color=c, lw=2, marker="o", ms=8, mec="white", mew=2, label=f"step {s:,}")
    axs[1].plot([2, 4, 8], [PEN[s][n] / PEN[s][8] for n in (2, 4, 8)], color=c, lw=2, marker="o", ms=8, mec="white", mew=2)
axs[0].set_yscale("log"); axs[0].set_ylabel("penalty of the per-layer flow, nats (log)"); axs[0].set_title("The penalty at 2, 4 and 8 substeps")
axs[1].axhline(1, color=MUTED, lw=1); axs[1].set_ylabel("penalty / penalty at 8 substeps"); axs[1].set_title("Approach to the limit: from below early, from above late")
for ax in axs:
    ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8]); ax.set_xticklabels(["2", "4", "8"]); ax.set_xlabel("substeps per layer"); style(ax)
axs[1].legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right")
save(fig, "nf_convergence.png")

# ---- the criteria map ----
REF = {}
for name, f, c in (("FF14", "depth_smoothness_ff14.json", ORANGE), ("GPT-2 small", "depth_smoothness_gpt2small.json", RED)):
    d = json.load(open(RES / f)); L = d["L"]
    g1 = np.array([fg["1"] for fg in d["flow_gap"]])
    rs = np.array(d["rel_step"][:L])
    pw = d["gate3"]["piecewise"]
    REF[name] = (np.median(g1[1:]), float(np.mean(g1 * rs)), pw[str(8 * L)] - pw[str(L)], c)
# the stack from layer 1 on (layer 0 as trained), where the attribution ran; at step 5,000 the sum of groups 1-4 and 5-7
P17 = {}
for s in (5000, 22500, 31000):
    p = RES / f"sr2np_l8_along_training/flowlayers_l8_step{s}.json"
    if p.exists():
        fl = json.load(open(p))["flowlayers"]; gp = {g: v["loss"] - fl["base"] for g, v in fl["groups"].items()}
        P17[s] = gp["1-7"] if "1-7" in gp else gp["1-4"] + gp["5-7"]
fig, axs = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
for ax, xkey in ((axs[0], "rel"), (axs[1], "abs")):
    xs8 = [np.median(G1[s][1:]) if xkey == "rel" else float(np.mean(EPS[s])) for s in STEPS]
    ax.plot(xs8, pen, color=BLUE, lw=1.5, zorder=3)
    for c, s, x, y in zip(RAMP5, STEPS, xs8, pen):
        ax.plot(x, y, "o", color=c, ms=9, mec="white", mew=2, zorder=4)
        ax.annotate(f"{s:,}", (x, y), xytext=(7, -3), textcoords="offset points", color=INK, fontsize=9)
    if P17:
        ss = sorted(P17)
        xh = [np.median(G1[s][1:]) if xkey == "rel" else float(np.mean(EPS[s][1:])) for s in ss]
        ax.plot(xh, [P17[s] for s in ss], color=BLUE, lw=1, ls=(0, (3, 2)), zorder=3)
        for s, x in zip(ss, xh):
            ax.plot(x, P17[s], "o", color="white", mec=RAMP5[STEPS.index(s)], mew=2, ms=8, zorder=4)
    for name, (mg, ma, p, c) in REF.items():
        x = mg if xkey == "rel" else ma
        ax.plot(x, p, "D", color=c, ms=9, mec="white", mew=2, zorder=4)
        ax.annotate(name, (x, p), xytext=(-8, 10) if name == "GPT-2 small" else (6, -14), textcoords="offset points", color=INK, fontsize=9,
                    ha="right" if name == "GPT-2 small" else "left")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(2e-3, 25); style(ax)
axs[0].set_xlabel(r"median relative gap $g_1$, layers 1 on"); axs[0].set_ylabel("penalty at 8 substeps per layer, nats")
axs[1].set_xlabel(r"mean absolute defect $g_1 \Vert D \Vert / \Vert h \Vert$ over the layers on their flow")
axs[0].set_title("Per-layer criterion against whole-stack criterion"); axs[1].set_title("With the step length folded in")
axs[0].plot([], [], "o", color=BLUE, label="SR2-NP-L8 along training (step), every layer on its flow")
axs[0].plot([], [], "o", color="white", mec=BLUE, mew=2, label="SR2-NP-L8, layers 1 to 7 on their flow, layer 0 as trained")
axs[0].plot([], [], "D", color=MUTED, label="transformers, fully trained, every layer on its flow")
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
save(fig, "nf_criteria_map.png")
print("reference points", {k: tuple(round(x, 3) for x in v[:3]) for k, v in REF.items()})

# ---- attribution (written when the outputs exist) ----
AT = {}
for s in (5000, 22500, 31000):
    p = RES / f"sr2np_l8_along_training/flowlayers_l8_step{s}.json"
    if p.exists():
        fl = json.load(open(p))["flowlayers"]
        AT[s] = {g: v["loss"] - fl["base"] for g, v in fl["groups"].items()}
if AT:
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.9), gridspec_kw={"width_ratios": [1.35, 1, 1.05], "wspace": 0.3})
    single = sorted(s for s in AT if all(str(l) in AT[s] for l in range(8)))
    SC = {22500: RAMP5[2], 31000: RAMP5[4]}
    ax = axs[0]
    w = 0.8 / max(len(single), 1)
    for j, s in enumerate(single):
        x = np.arange(8) + (j - (len(single) - 1) / 2) * w
        ax.bar(x, [AT[s][str(l)] for l in range(8)], width=w - 0.05, color=SC[s], label=f"step {s:,}", zorder=3)
    ax.set_xticks(range(8)); ax.set_xlabel("the one layer on its flow (8 substeps), the others as trained")
    ax.set_ylabel("penalty, nats"); ax.set_title("One layer at a time"); style(ax); ax.legend(frameon=False, fontsize=9)
    ax = axs[1]
    groups = [("0", "layer 0", BLUE), ("1-4", "layers 1–4", ORANGE), ("5-7", "layers 5–7", AQUA)]
    ss = sorted(AT)
    for j, s in enumerate(ss):
        bot = 0.0
        for g, name, c in groups:
            v = AT[s][g]
            ax.bar(j - 0.19, v, bottom=bot, width=0.36, color=c, edgecolor="white", lw=2, zorder=3, label=name if j == 0 else None)
            bot += v
        ax.bar(j + 0.19, PEN[s][8], width=0.36, color=MUTED, edgecolor="white", lw=2, zorder=3,
               label="every layer on its flow" if j == 0 else None)
    ax.set_xticks(range(len(ss))); ax.set_xticklabels([f"step {s:,}" for s in ss]); ax.set_ylabel("penalty, nats")
    ax.set_title("Groups, stacked, against every layer"); style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    ax = axs[2]
    pts = {s: (EPS[s], np.array([AT[s][str(l)] for l in range(8)])) for s in single}
    if len(single) > 1:                             # each layer's path from the first to the last checkpoint
        for l in range(8):
            ax.plot([pts[s][0][l] for s in single], [pts[s][1][l] for s in single], color=MUTED, lw=0.8, zorder=2)
    for s in single:
        ax.plot(*pts[s], "o", color=SC[s], ms=8, mec="white", mew=1.5, zorder=4, label=f"step {s:,}")
    e, p = pts[single[-1]]
    for l in range(8):                              # one label per layer, at its last checkpoint
        ax.annotate(str(l), (e[l], p[l]), xytext={4: (-13, 2)}.get(l, (6, -3)), textcoords="offset points",
                    fontsize=9, color=INK)
    xs = np.array([2e-3, 1.0])
    for k in (0.03, 0.1, 0.3, 1.0):
        ax.plot(xs, k * xs, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.annotate(f"$s = {k:g}$", (1.0, k), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color=MUTED, annotation_clip=False)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(2e-3, 1.0); ax.set_ylim(1e-4, 1.2)
    ax.set_xlabel(r"absolute defect $\varepsilon_{\ell}$"); ax.set_ylabel("penalty of the layer alone, nats")
    ax.set_title("Penalty against defect, per layer"); style(ax); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "nf_attribution.png")
    for s in ss:
        print("attribution", s, {g: round(v, 4) for g, v in AT[s].items()}, "all", round(PEN[s][8], 4))
