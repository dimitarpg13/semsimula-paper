"""Figures for deep_dives/layer_step_and_micro_batching/ (2026-12-04).

Read from notebooks/conservative_arch/scaleup/results/layer_step_anatomy/ (debug/layer_step_anatomy.py on the
SR2-NP-L8 best checkpoint) and from SR2-NP-L8's training log. Writes into figures/layer_step_micro_batching/:
  ls_lr_schedule.png    the learning rate of SR2-NP-L8's run: Cell 6's lr_schedule (WSD) and the logged values
  ls_saved_memory.png   what autograd saves for the backward pass (the saved tensors the loss's graph reaches), one
                        window of 512 tokens, layer checkpointing off: left by component, right by layer, the register
                        path apart
  ls_sessions.png       SR2-NP-L8's two training sessions on 85.1 GB A100s: peak memory and seconds per optimizer
                        step at every logged step, layer checkpointing on (session 1) and off (session 2)
  ls_clip_geometry.png  sum-then-clip against clip-then-sum on two made-up micro-batch gradients, one an outlier
  ls_group_norms.png    left, each clip group's gradient norm at the final checkpoint against its threshold; right,
                        the summed pre-clip norm along SR2-NP-L8's run
"""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE, RED, LIGHT = "#2a78d6", "#eb6834", "#e34948", "#c9c8c3"
HERE = Path(__file__).resolve().parent
OUT = HERE / "layer_step_micro_batching"; OUT.mkdir(exist_ok=True)
SC = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
RES = SC / "layer_step_anatomy"
RUN = SC / ("cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_"
            "untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn")
MIB = 2 ** 20

NAMES = {
    "fock_and_glue": "register blend, destruction gate, repulsion",
    "registers": "register creation (forward_prefix)",
    "curvature_G": "curvature factor G, diagonal spring",
    "well_parameters": "well generator (wells from the context)",
    "layer_step_other": "rest of the layer step",
    "forces": r"$V_\theta$ force at the midpoint",
    "context_channels": "context channels",
    "exact_substeps": "exact substeps (project, lift)",
    "head_and_loss": "output head and cross-entropy",
    "osc_coeffs": "oscillator coefficients (series)",
    "v_regulariser": r"$V_\theta$ regulariser after the stack",
    "layernorm_project": "LayerNorm projection",
}
REGISTER = {"fock_and_glue", "registers"}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax, grid=True, axis="both"):
    if grid:
        ax.grid(True, axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


def log_rows():
    rows = []
    for line in (RUN / "training_log.jsonl").read_text().splitlines():
        d = json.loads(line)
        if "event" not in d and "mem_peak_gb" in d:
            rows.append(d)
    return rows


# ------------------------------------------------------------------ learning rate
def wsd(step, total=32_500, lr=1.2e-3, warm=0.05, stable=0.60, floor=6e-5):
    we, se = int(warm * total), int((warm + stable) * total)
    if step < we:
        return lr * (step + 1) / we
    if step < se:
        return lr
    p = min((step - se) / (total - se), 1.0)
    return floor + (lr - floor) * 0.5 * (1 + math.cos(math.pi * p))


rows = log_rows()
fig, ax = plt.subplots(figsize=(8.6, 3.6))
s = np.arange(0, 32_500)
ax.plot(s, [wsd(int(t)) * 1e3 for t in s], color=BLUE, lw=2, label="lr_schedule (Cell 6)", zorder=2)
ax.plot([r["step"] for r in rows[::10]], [r["lr"] * 1e3 for r in rows[::10]], "o", ms=5, mfc="white", mec=INK,
        mew=1.2, label="logged (every 500th step shown)", zorder=3)
for x, t, ha in ((0, "warmup", "left"), (11_375, "stable", "center"), (26_800, "cosine decay to the floor", "center")):
    ax.text(x, 1.27, t, ha=ha, fontsize=9.5, color=MUTED)
for x in (1_625, 21_125):
    ax.axvline(x, color=GRID, lw=1, zorder=1)
ax.set_ylim(0, 1.38); ax.set_xlim(-300, 33_000)
ax.set_xlabel("optimizer step"); ax.set_ylabel(r"learning rate, $10^{-3}$")
ax.set_title("SR2-NP-L8: the learning rate of every optimizer step")
ax.legend(frameon=False, loc="lower left", fontsize=9.5)
style(ax)
save(fig, "ls_lr_schedule.png")

# ------------------------------------------------------------------ saved memory, checkpointing off
M = json.loads((RES / "memory.json").read_text())
saved = M["off"]["saved"]
tot = sum(r[4] for r in saved)
by_comp = {}
for comp, lay, shape, dt, nb in saved:
    by_comp[comp] = by_comp.get(comp, 0) + nb
comps = [c for c, v in sorted(by_comp.items(), key=lambda kv: kv[1]) if v > 0.5 * MIB]
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.28})
ax = axs[0]
y = np.arange(len(comps))
ax.barh(y, [by_comp[c] / MIB for c in comps], height=0.62, color=[ORANGE if c in REGISTER else BLUE for c in comps])
for i, c in enumerate(comps):
    ax.text(by_comp[c] / MIB + 8, i, f"{by_comp[c] / MIB:.0f} MiB  {100 * by_comp[c] / tot:.0f}%", va="center",
            fontsize=9, color=INK)
ax.set_yticks(y); ax.set_yticklabels([NAMES.get(c, c) for c in comps], fontsize=9.5)
ax.set_xlim(0, max(by_comp.values()) / MIB * 1.3)
ax.set_xlabel("saved for the backward pass, MiB per window of 512 tokens")
ax.set_title(f"By component: {tot / MIB:,.0f} MiB per window")
style(ax, axis="x")
ax = axs[1]
layers = ["outside"] + [str(i) for i in range(8)]
reg = {k: 0 for k in layers}; rest = {k: 0 for k in layers}
for comp, lay, shape, dt, nb in saved:
    (reg if comp in REGISTER else rest)[str(lay)] += nb
x = np.arange(len(layers))
ax.bar(x, [rest[k] / MIB for k in layers], width=0.62, color=BLUE, label="token path and wells")
ax.bar(x, [reg[k] / MIB for k in layers], width=0.62, bottom=[rest[k] / MIB for k in layers], color=ORANGE,
       label="register path", edgecolor="white", linewidth=1.5)
ax.set_xticks(x); ax.set_xticklabels(["head,\nloss"] + [f"layer\n{i}" for i in range(8)], fontsize=9)
ax.set_ylabel("MiB per window")
ax.set_title("By layer step")
ax.legend(frameon=False, loc="upper left", fontsize=9.5, bbox_to_anchor=(0, 1.0), ncol=2)
ax.set_ylim(0, 360)
style(ax, axis="y")
save(fig, "ls_saved_memory.png")

# ------------------------------------------------------------------ the two sessions
fig, axs = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, gridspec_kw={"hspace": 0.18})
st = np.array([r["step"] for r in rows]); pk = np.array([r["mem_peak_gb"] for r in rows])
sp = np.array([r["sec_per_step"] or np.nan for r in rows])
ev = pk > 60                                     # the logged peak covers the evaluation that ran before the step
ax = axs[0]
ax.plot(st[~ev], pk[~ev], "o", ms=3, color=BLUE, label="training peak")
ax.plot(st[ev], pk[ev], "o", ms=3, color=ORANGE, label="peak including an evaluation (no EVAL_LAYER_CHECKPOINT)")
ax.axvline(23_365, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(11_500, 30, "session 1: LAYER_CHECKPOINT = True\n19.8 GB", ha="center", fontsize=9.5, color=INK)
ax.text(28_000, 58, "session 2: False\n44.3 GB", ha="center", fontsize=9.5, color=INK)
ax.set_ylim(0, 88); ax.set_ylabel("peak allocated, GB")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("SR2-NP-L8 on 85.1 GB A100s, 16 windows x 2 micro-batches per step")
style(ax)
ax = axs[1]
ax.plot(st, sp, "o", ms=3, color=BLUE)
ax.axvline(23_365, color=MUTED, lw=1, ls=(0, (4, 3)))
s1 = np.nanmedian(sp[(st >= 1000) & (st <= 23_000)]); s2 = np.nanmedian(sp[st >= 24_500])
ax.text(11_500, s1 + 0.25, f"median {s1:.2f} s", ha="center", fontsize=9.5, color=INK)
ax.text(28_000, s2 + 0.25, f"median {s2:.2f} s", ha="center", fontsize=9.5, color=INK)
ax.set_ylim(0, 4.6); ax.set_ylabel("seconds per optimizer step")
ax.set_xlabel("optimizer step (evaluations and checkpoint saves included)")
style(ax)
save(fig, "ls_sessions.png")

# ------------------------------------------------------------------ clip geometry (made-up vectors)
g1, g2 = np.array([0.18, 0.08]), np.array([0.25, 1.45])          # a typical micro-batch and an outlier
thr_cts, thr_default = 0.3, 1.0
stc = (g1 + g2) * min(1.0, thr_default / np.linalg.norm(g1 + g2))
cts = g1 * min(1.0, thr_cts / np.linalg.norm(g1)) + g2 * min(1.0, thr_cts / np.linalg.norm(g2))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw={"wspace": 0.3})
for ax, title, res, col in ((axs[0], "Sum, then clip at 1.0 (every other group)", stc, RED),
                            (axs[1], "Clip each at 0.3, then sum (groups E and P)", cts, BLUE)):
    def arrow(v, c, o=(0, 0), lw=2.2, ls="-"):
        ax.annotate("", xy=(o[0] + v[0], o[1] + v[1]), xytext=o,
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))
    arrow(g1, MUTED); arrow(g2, LIGHT)
    ax.text(g1[0] + 0.02, g1[1] - 0.07, f"micro-batch 1, direction {math.degrees(math.atan2(g1[1], g1[0])):.0f} deg",
            fontsize=9.5, color=MUTED)
    ax.text(g2[0] + 0.03, g2[1] - 0.02, f"micro-batch 2 (outlier), {math.degrees(math.atan2(g2[1], g2[0])):.0f} deg",
            fontsize=9.5, color=MUTED)
    if res is cts:
        c2 = g2 * thr_cts / np.linalg.norm(g2)
        arrow(c2, MUTED, o=g1, lw=1.4, ls=(0, (3, 2)))
        ax.add_patch(plt.Circle((0, 0), thr_cts, fill=False, color=GRID, lw=1.2, ls=(0, (3, 2))))
    else:
        ax.add_patch(plt.Circle((0, 0), thr_default, fill=False, color=GRID, lw=1.2, ls=(0, (3, 2))))
    arrow(res, col, lw=3)
    ang = math.degrees(math.atan2(res[1], res[0]))
    ax.text(res[0] + 0.04, res[1] + 0.02, f"result: norm {np.linalg.norm(res):.2f}, direction {ang:.0f} deg",
            fontsize=9.5, color=col, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlim(-0.2, 1.25); ax.set_ylim(-0.2, 1.6); ax.set_aspect("equal")
    ax.set_title(title); style(ax)
fig.text(0.5, -0.02, "Illustration with made-up two-dimensional vectors; dashed circles: the clip threshold",
         ha="center", fontsize=9.5, color=MUTED)
save(fig, "ls_clip_geometry.png")

# ------------------------------------------------------------------ group norms
A = json.loads((RES / "accum.json").read_text())
grp = {k: v for k, v in A["groups"].items() if v["norm"] > 1e-3}
keys = sorted(grp, key=lambda k: grp[k]["norm"])
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.45})
ax = axs[0]
y = np.arange(len(keys))
over = [grp[k]["norm"] > grp[k]["threshold"] for k in keys]
ax.barh(y, [grp[k]["norm"] for k in keys], height=0.6, color=[RED if o else BLUE for o in over])
for i, k in enumerate(keys):
    ax.plot([grp[k]["threshold"]] * 2, [i - 0.38, i + 0.38], color=INK, lw=2)
ax.set_yticks(y); ax.set_yticklabels([k.replace("override:", "") for k in keys], fontsize=9.5)
ax.set_xlabel("norm of the accumulated gradient (bar) and the group's clip threshold (tick)")
ax.set_title("Final checkpoint, two micro-batches of 2 windows")
style(ax, axis="x")
ax = axs[1]
gn = np.array([r["grad_norm"] for r in rows])
ax.plot(st, gn, "o", ms=3, color=BLUE)
ax.axhline(np.median(gn), color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(32_500, 0.9, f"median {np.median(gn):.2f} (dashed)", ha="right", fontsize=9.5, color=MUTED)
ax.set_ylim(0, 1.1); ax.set_xlabel("optimizer step")
ax.set_ylabel("summed pre-clip norm over the groups")
ax.set_title("Along the run, every 50 steps")
style(ax)
save(fig, "ls_group_norms.png")
