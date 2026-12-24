#!/usr/bin/env python3
"""Figures of depth_ladder/Content_Selective_Poisson_Wells_Proposal.md (2026-12-24).

  cw_carry.png    measured: (a) the wells' settled gain at two and eight layers (PMX-K16-NP against SR2-NP, L8-PMX-K16-NP
                  against SR2-NP-L8, 0.53B tokens); (b) what L8-PMX-K16-NP at step 25,500 routes through its wells and its
                  context channels: perplexity change when each path is removed or replaced (numbers from
                  depth_ladder/Wells_at_Eight_Layers_Over_Training.md, sections 3.4 and 3.5, and
                  depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md).
  cw_stage0.png   measured, Stage 0' of Implementing_Semantic_Templates_A_Path.md (2026-10-23, CPU, the two-layer PMX-K16
                  configuration): (a) the relative spread of token-to-centre distances against the dimension the distance is
                  measured in (debug/narrow_wells_design_output.txt, part 4); (b) the share of the occupations' variance that
                  position explains, by the initial half-life range (debug/pm_halflife_range_output.txt); (c) the overlap's
                  selectivity after 300 CPU training steps, isotropic modes against the rank-8 matcher
                  (debug/pm_match_short_train_output.txt).
  cw_clock.png    illustration with synthetic tokens (not a trained model): occupations computed by the model's formula
                  phi_v(t) = sum_{s<t} lambda_v^(t-1-s) E_v(s), for broad creation with half-lives 4-128 and for selective
                  creation with half-lives 1-16, on a sequence whose content changes in segments.
  cw_design.png   schematic in two dimensions: one Gaussian per mode for creation and force (today) against narrow
                  detectors in a projection and broad pulling wells (proposed).
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
GREEN, BLUE, RED, PURPLE, GREY, ORANGE = "#22C55E", "#3B82F6", "#EF4444", "#8B5CF6", "#9CA3AF", "#F59E0B"
INK, MUTED = "#1F2937", "#6B7280"
HERE = Path(__file__).resolve().parent
OUT = HERE / "content_wells"
OUT.mkdir(exist_ok=True)
DBG = HERE.parents[1] / "notebooks/conservative_arch/scaleup/debug"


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


# ---- cw_carry.png (measured) ----
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.9]})
ax = axs[0]
names = ["two layers", "eight layers"]
base, wells = np.array([58.51, 49.27]), np.array([54.21, 48.55])
gain = 100 * (1 - wells / base)
b = ax.bar(names, gain, color=[ORANGE, BLUE], width=0.55)
for r, g, s0, s1 in zip(b, gain, base, wells):
    ax.text(r.get_x() + r.get_width() / 2, g + 0.15, f"{g:.2f}%\n{s0:.2f} to {s1:.2f}", ha="center", va="bottom", fontsize=10, color=INK)
ax.set_ylim(0, 9.5)
ax.set_ylabel("settled perplexity cut by the wells (%)")
ax.set_title("(a) The wells' gain at 0.53B tokens")
style(ax)
ax = axs[1]
rows = [("context channels from another sequence", 326.0, PURPLE),
        ("wells removed", 156.4, RED),
        ("occupations frozen at their late mean, every token", 0.77, ORANGE),
        ("occupations frozen at their late mean, from token 128", 0.10, ORANGE),
        ("occupations from another sequence", 0.10, GREEN)]
y = np.arange(len(rows))[::-1]
ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
ax.set_xscale("log")
ax.set_xlim(0.03, 2000)
for yy, (lab, v, _) in zip(y, rows):
    ax.text(v * 1.15, yy, f"+{v:g}%", va="center", fontsize=10, color=INK)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("perplexity change against the unchanged model (%, log scale)")
ax.set_title("(b) L8-PMX-K16-NP: what goes through the wells")
style(ax)
fig.tight_layout()
save(fig, "cw_carry.png")

# ---- cw_stage0.png (measured) ----
nw = (DBG / "narrow_wells_design_output.txt").read_text()
part4 = nw[nw.index("PART 4"):]
spread = {0: {}, 1: {}}
for m in re.finditer(r"layer (\d), r =\s*(\d+): spread ([0-9.]+)", part4):
    spread[int(m.group(1))][int(m.group(2))] = float(m.group(3))
hl = (DBG / "pm_halflife_range_output.txt").read_text()
share = {}
for line in hl.splitlines():
    m = re.match(r"\s*(init|trained)\s+layer (\d)", line)
    if m:
        share[(m.group(1), int(m.group(2)))] = dict((a, float(v)) for a, v in re.findall(r"(\d+-\d+): (-?[0-9.]+)", line))
st = (DBG / "pm_match_short_train_output.txt").read_text()
sel = {}
for blk in st.split("PM-MATCH SHORT TRAIN: ")[1:]:
    arm = blk.split(",")[0]
    sel[arm] = [float(v) for v in re.findall(r"layer \d: selectivity ([0-9.]+)", blk)]
assert set(sel) == {"iso", "lr8"} and all(len(v) == 2 for v in sel.values()), sel
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axs[0]
for l, c in ((0, ORANGE), (1, BLUE)):
    rs = sorted(spread[l])
    ax.plot(rs, [spread[l][r] for r in rs], "o-", color=c, lw=2, label=f"layer {l}")
ax.set_xscale("log", base=2)
ax.set_xticks([4, 8, 16, 64, 384])
ax.set_xticklabels(["4", "8", "16", "64", "384"])
ax.set_xlabel("dimension the distance is measured in")
ax.set_ylabel("relative spread of token-to-centre distances")
ax.set_title("(a) Distances grade only in a projection")
ax.legend(frameon=False)
style(ax)
ax = axs[1]
ranges = ["4-128", "2-64", "2-32", "1-32", "1-16", "1-8"]
x = np.arange(len(ranges))
for i, (l, c) in enumerate(((0, ORANGE), (1, BLUE))):
    ax.bar(x + (i - 0.5) * 0.38, [share[("trained", l)][r] for r in ranges], width=0.38, color=c, label=f"layer {l}")
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(ranges)
ax.set_xlabel("initial half-life range (tokens)")
ax.set_ylabel("share of occupation variance explained by position")
ax.set_title("(b) Short half-lives keep the content")
ax.legend(frameon=False)
style(ax)
ax = axs[2]
x = np.arange(2)
ax.bar(x - 0.19, sel["iso"], width=0.38, color=GREY, label="isotropic modes (today)")
ax.bar(x + 0.19, sel["lr8"], width=0.38, color=GREEN, label="rank-8 matcher")
for xx, v in zip(x - 0.19, sel["iso"]):
    ax.text(xx, v + 0.03, f"{v:.3f}", ha="center", fontsize=9, color=INK)
for xx, v in zip(x + 0.19, sel["lr8"]):
    ax.text(xx, v + 0.03, f"{v:.2f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(x)
ax.set_xticklabels(["layer 0", "layer 1"])
ax.set_ylabel("overlap selectivity (coefficient of variation)")
ax.set_title("(c) After 300 training steps")
ax.set_ylim(0, 2.1)
ax.legend(frameon=False, loc="upper right")
style(ax)
fig.tight_layout()
save(fig, "cw_stage0.png")

# ---- cw_clock.png (illustration, synthetic tokens) ----
rng = np.random.default_rng(7)
T, K = 256, 4
seg = np.repeat(rng.permutation(np.tile(np.arange(K), 4)), T // 16)      # content changes every 16 tokens
kind = np.where(rng.random(T) < 0.75, seg, rng.integers(0, K, T))       # three tokens in four of the segment's kind


def occupation(E, hl):
    lam = 0.5 ** (1.0 / hl)
    phi = np.zeros_like(E)
    for t in range(1, E.shape[0]):
        phi[t] = lam * phi[t - 1] + E[t - 1]
    return phi


broad = 0.5 * (1 + 0.03 * rng.standard_normal((T, K)))                  # every token overlaps every mode about equally
sharp = np.where(kind[:, None] == np.arange(K)[None], 1.0, 0.03) * (1 + 0.1 * rng.standard_normal((T, K)))
hl_long, hl_short = np.logspace(np.log10(4), np.log10(128), K), np.logspace(0, np.log10(16), K)
cols = [ORANGE, BLUE, GREEN, PURPLE]
fig, axs = plt.subplots(2, 1, figsize=(13, 6.2), sharex=True)
for ax, E, hlv, title in ((axs[0], broad, hl_long, "(a) Broad creation, half-lives 4 to 128 tokens: a clock that levels off"),
                          (axs[1], sharp, hl_short, "(b) Selective creation, half-lives 1 to 16 tokens: the occupations follow the content")):
    phi = occupation(E, hlv)
    phi = phi / phi.max(0, keepdims=True)
    for v in range(K):
        ax.plot(np.arange(T), phi[:, v], color=cols[v], lw=1.6, label=f"mode {v + 1}, half-life {hlv[v]:.0f}")
    for s0 in range(0, T, 16):
        ax.axvspan(s0, s0 + 16, ymin=0.94, ymax=1.0, color=cols[seg[s0]], alpha=0.9, lw=0)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("occupation / its maximum")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
    style(ax)
axs[1].set_xlabel("token position (the strip at the top marks the kind of content in each 16-token segment)")
fig.tight_layout()
save(fig, "cw_clock.png")

# ---- cw_design.png (schematic) ----
fig, axs = plt.subplots(1, 2, figsize=(13, 5.4))
cent = [(-1.2, 0.9), (1.1, 1.0), (0.2, -1.2), (-1.4, -0.8)]
pts = np.concatenate([np.array(c) + 0.28 * rng.standard_normal((40, 2)) for c in cent])
lab = np.repeat(np.arange(4), 40)
for ax, title in ((axs[0], "Today: one broad Gaussian per mode, shared by every layer"),
                  (axs[1], "Proposed: narrow detectors, broad pulling wells per layer")):
    for k in range(4):
        ax.scatter(*pts[lab == k].T, s=10, color=cols[k], alpha=0.75)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.0, 3.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GREY)
    ax.set_title(title, fontsize=11)
ax = axs[0]
for r in (1.2, 2.2, 3.2):
    ax.add_patch(Circle((0.6, 0.4), r, fill=False, ls="--", color=RED, lw=1.4, alpha=0.9 - 0.2 * r / 3.2))
ax.text(0.6, 0.4, "x", color=RED, ha="center", va="center", fontsize=13, weight="bold")
ax.text(-3.0, -2.75, "creation and force: the same wide Gaussian\nevery token overlaps it about equally", fontsize=9.5, color=INK,
        bbox=dict(facecolor="white", edgecolor=GREY, boxstyle="round,pad=0.3"))
ax = axs[1]
for k, c in enumerate(cent):
    ax.add_patch(Ellipse(c, 1.0, 0.7, angle=20 * k, fill=False, color=cols[k], lw=2))
for r in (1.2, 2.2, 3.2):
    ax.add_patch(Circle((0.6, 0.4), r, fill=False, ls="--", color=RED, lw=1.4, alpha=0.9 - 0.2 * r / 3.2))
ax.text(0.6, 0.4, "x", color=RED, ha="center", va="center", fontsize=13, weight="bold")
ax.text(-3.0, -2.75, "creation: a narrow detector per mode (solid)\nforce: a wide well per layer (dashed), weighted by the count", fontsize=9.5, color=INK,
        bbox=dict(facecolor="white", edgecolor=GREY, boxstyle="round,pad=0.3"))
fig.tight_layout()
save(fig, "cw_design.png")
