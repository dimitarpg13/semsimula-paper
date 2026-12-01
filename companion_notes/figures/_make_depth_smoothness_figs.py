"""Figures for transformer/Depth_Smoothness_GPT2_vs_Conservative.md (2026-12-01).

Read from the outputs of debug/depth_smoothness.py (FF14), debug/template_depth_test.py (flowonly=1 mapchange=1) and
debug/refinement_flow_confirmation.py (kind owt) on SR2-NP-L8, in notebooks/conservative_arch/scaleup/results/depth_smoothness/.
Writes into figures/transformer/:
  ds_path.png         per layer: the cosine of successive displacements, the flow gap of the trained step, and the change of
                      the layer map from one layer to the next; FF14 against SR2-NP-L8
  ds_flow_order.png   the flow gap g_k against the number of substeps k, every layer after the first, both models, with
                      reference slopes 1 and 2
  ds_refinement.png   the whole-stack refinement penalty against the steps per trained layer: FF14 (piecewise and interpolated
                      walks) and SR2-NP-L8 (as trained and per-layer flow)
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GREY = "#1F2937", "#6B7280", "#9CA3AF"
CONS, TF = "#3B82F6", "#DC2626"                    # SR2-NP-L8, FF14 (validated pair)
HERE = Path(__file__).resolve().parent
OUT = HERE / "transformer"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/depth_smoothness"
ff = json.load(open(RES / "depth_smoothness_ff14.json"))
fl = json.load(open(RES / "sr2np_l8/flow_l8.json"))
rf = RES / "sr2np_l8/refinement_flow_confirmation_sr2-np-l8.json"
rf = json.load(open(rf)) if rf.exists() else None
L = ff["L"]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax):
    ax.grid(True, color="#E5E7EB", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=MUTED)


# ---- ds_path.png ----
rows = fl["text"]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
pairs = np.arange(L - 1)
ax = axs[0]
ax.plot(pairs, fl["cos successive D (text)"], "-o", color=CONS, lw=2, ms=5, label="SR2-NP-L8")
ax.plot(pairs, ff["cos_succ"], "-o", color=TF, lw=2, ms=5, label="FF14 (GPT-2)")
ax.axhline(0.5, color=GREY, lw=1, ls=":"); ax.set_ylim(-0.05, 1.05)
ax.set_xticks(pairs, [f"{l},{l + 1}" for l in pairs]); ax.set_xlabel("layers l, l+1")
ax.set_title("Successive displacements: cosine"); ax.legend(frameon=False, loc="center right")
ax = axs[1]
lay = np.arange(L)
ax.plot(lay, [r["gap"]["1"] for r in rows], "-o", color=CONS, lw=2, ms=5, label="SR2-NP-L8")
ax.plot(lay, [r["1"] for r in ff["flow_gap"]], "-o", color=TF, lw=2, ms=5, label="FF14 (GPT-2)")
ax.set_ylim(0, None); ax.set_xticks(lay); ax.set_xlabel("layer l")
ax.set_title("Trained step's distance from its flow"); ax.set_ylabel("flow gap (k = 1 against 16 substeps)")
ax = axs[2]
ax.plot(pairs, [r["mapchange"] for r in rows[:-1]], "-o", color=CONS, lw=2, ms=5, label="SR2-NP-L8")
ax.plot(pairs, ff["mapchange"], "-o", color=TF, lw=2, ms=5, label="FF14 (GPT-2)")
ax.set_ylim(0, None); ax.set_xticks(pairs, [f"{l},{l + 1}" for l in pairs]); ax.set_xlabel("layers l, l+1")
ax.set_title("Change of the layer map"); ax.set_ylabel("next layer's step against this one's")
for a in axs:
    style(a)
fig.tight_layout(); save(fig, "ds_path.png")

# ---- ds_flow_order.png ----
fig, ax = plt.subplots(figsize=(6.2, 4.4))
ks = np.array([1, 2, 4, 8])
for l in range(1, L):
    ax.loglog(ks, [rows[l]["gap"][str(k)] for k in ks], "-", color=CONS, lw=1.2, alpha=0.8)
    ax.loglog(ks, [ff["flow_gap"][l][str(k)] for k in ks], "-", color=TF, lw=1.2, alpha=0.8)
ax.loglog(ks, 0.6 / ks, ":", color=INK, lw=1); ax.text(8.3, 0.6 / 8, "slope 1", color=INK, va="center", fontsize=9)
ax.loglog(ks, 0.2 / ks ** 2, ":", color=INK, lw=1); ax.text(8.3, 0.2 / 64, "slope 2", color=INK, va="center", fontsize=9)
ax.plot([], [], color=CONS, lw=2, label="SR2-NP-L8, layers 1 to 7"); ax.plot([], [], color=TF, lw=2, label="FF14, blocks 1 to 7")
ax.set_xticks(ks, [str(k) for k in ks]); ax.set_xlabel("substeps k"); ax.set_ylabel("flow gap g_k (against k = 16)")
ax.set_title("Each layer's own flow: convergence"); ax.legend(frameon=False, loc="lower left"); style(ax)
ax.set_xlim(0.9, 13)
fig.tight_layout(); save(fig, "ds_flow_order.png")

# ---- ds_refinement.png ----
if rf is not None:
    # N = 1.5 L is not a refinement: at dt = T/N the even layers run 4/3 of their trained depth time and the odd ones 2/3,
    # so it is drawn hollow and left off the lines
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    curves = [(ff["gate3"][n], ls, TF, lab) for n, ls, lab in (("piecewise", "-", "FF14, weights held per block"),
                                                                ("interpolated", "--", "FF14, blocks interpolated"))]
    curves += [(rf["gate3"][n], ls, CONS, lab) for n, ls, lab in (("as trained", "-", "SR2-NP-L8, as trained"),
                                                                   ("per-layer flow", "--", "SR2-NP-L8, per-layer flow"))]
    for d, ls, col, lab in curves:
        ns = sorted(int(n) for n in d if int(n) % L == 0)
        ax.plot([n / L for n in ns], [d[str(n)] - d[str(L)] for n in ns], ls, marker="o", color=col, lw=2, ms=5, label=lab)
        fr = [int(n) for n in d if int(n) % L]
        ax.plot([n / L for n in fr], [d[str(n)] - d[str(L)] for n in fr], "o", mfc="white", mec=col, mew=1.5, ms=6)
    ax.plot([], [], "o", mfc="white", mec=MUTED, mew=1.5, ms=6, label="k = 1.5: depth time reshared, not refined")
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xlabel("steps per trained layer (same total depth)"); ax.set_ylabel("penalty, nats")
    ax.set_title("Whole-stack refinement"); style(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=10)
    fig.tight_layout(); save(fig, "ds_refinement.png")
