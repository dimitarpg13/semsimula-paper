"""Figures for depth_ladder/Well_Gap_Tests_on_the_Twins.md (2026-12-01).

Read from the outputs of debug/well_gap_analysis.py in notebooks/conservative_arch/scaleup/results/well_gap/.
Writes into figures/well_gap/:
  wg_gate.png     the matched twin gap d_i of each head well against the anharmonicity number A_i of the second-order well,
                  layer 0 and layer 1 apart (WG1 pools them)
  wg_memory.png   the second layer's velocity share and retention in every second-order model, with the calls' thresholds
                  and the free-flight retention (WG6, WG7)
  wg_gaps.png     the twin gap against the same-order reference gaps, per layer, over the occupied head wells
                  (occupancy at least 0.05) and over the four head wells as specified
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GREY = "#1F2937", "#6B7280", "#9CA3AF"
L0, L1 = "#3B82F6", "#DC2626"                      # layer 0, layer 1 (validated pair)
HERE = Path(__file__).resolve().parent
OUT = HERE / "well_gap"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/well_gap"
A = json.load(open(RES / "well_gap_analysis.json"))
M, PR, RF = A["models"], A["pairs"], A["refs"]
NAMES = {"sr2": "SR2", "sr2np": "SR2-NP", "pmx": "PMX", "pmx16": "PMX-K16", "pmx16np": "PMX-K16-NP", "pm2": "PM2-PMX16",
         "ts_sr2": "SO-TS", "ts_pm2": "PM2-TS", "code_sr2": "SO-CODE", "code_pm2": "PM2-CODE"}
BARE = ("sr2", "sr2np", "ts_sr2", "code_sr2")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax):
    ax.grid(True, color="#E5E7EB", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=MUTED)


# ---- wg_gate.png ----
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for l, c in (("0", L0), ("1", L1)):
    x, y = [], []
    for G in PR.values():
        g = G[l]
        for i in g["head"]:
            if g["A_well"][i] is not None:
                x.append(g["A_well"][i]); y.append(g["d"][i])
    ax.scatter(x, y, s=64, color=c, edgecolor="white", lw=2, zorder=3, label=f"layer {l} ({len(x)} wells)")
ax.set_xlabel("anharmonicity number of the second-order well, median"); ax.set_ylabel("matched twin gap")
ax.set_title("The gap rises with A only between the layers")
style(ax); ax.legend(frameon=False, loc="upper left")
save(fig, "wg_gate.png")

# ---- wg_memory.png ----
so = [m for m in NAMES if m in M]
order = sorted(so, key=lambda m: (m not in BARE, M[m]["1"]["velocity_share"]))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, key, thr, title in ((axs[0], "velocity_share", 0.20, "Share of the step the velocity carries"),
                            (axs[1], "velocity_retention", 0.60, "Retention of the carried displacement")):
    v = [M[m]["1"][key] for m in order]
    ax.barh(range(len(order)), v, color=[L0 if m in BARE else GREY for m in order], height=0.6)
    ax.axvline(thr, color=INK, lw=1.5, ls="--"); ax.text(thr, len(order) - 0.4, f"call: {thr:.2f} ", color=INK, fontsize=9, ha="right")
    if key == "velocity_retention":
        ax.axvline(A["nominal_retention"], color=L1, lw=2)
        ax.text(A["nominal_retention"], -0.9, f" free flight {A['nominal_retention']:.3f}", color=L1, fontsize=9)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAMES[m] for m in order]); ax.set_title(title); style(ax)
    ax.set_xlabel("median over tokens, second layer")
axs[0].text(0.98, 0.02, "blue: no wells; grey: with wells", transform=axs[0].transAxes, ha="right", color=MUTED, fontsize=9)
save(fig, "wg_memory.png")

# ---- wg_gaps.png ----
def occ_gap(g, thr=0.05):
    idx = [i for i in g["head"] if g["occupancy"][i] >= thr]
    return float(np.mean([g["d"][i] for i in idx])) if idx else np.nan

rows = [(k, PR[k], "twin") for k in PR] + [(k, RF[k], "reference") for k in RF]
fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
for ax, l in zip(axs, ("0", "1")):
    for j, (k, G, kind) in enumerate(rows):
        c = L0 if kind == "twin" else GREY
        ax.scatter(occ_gap(G[l]), j, s=64, color=c, edgecolor="white", lw=2, zorder=3)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([k.replace("owt second order: ", "").replace("owt first order: ", "")
                                                        .replace("ts first order: ", "ts: ") for k, _, _ in rows], fontsize=9)
    ax.invert_yaxis(); ax.set_title(f"layer {l}"); ax.set_xlabel("gap over the occupied head wells"); style(ax)
fig.text(0.5, -0.01, "blue: twin pairs (second order, first order); grey: same-order references", ha="center", color=MUTED, fontsize=9)
save(fig, "wg_gaps.png")
