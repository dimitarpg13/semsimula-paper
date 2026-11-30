"""Figures for semantic_templates/Why_the_Well_Frame_Does_Not_Read_Meaning.md (2026-11-29).

Reads, from notebooks/conservative_arch/scaleup/results/well_frame_diagnostics/:
  template_depth_{np,sr2,sr2_2b,l8}.json   the verbatim test's scores per reading (R1 on unseen wordings, paraphrases)
  well_frame_alignment.json                the twin, connective and completeness tests (debug/well_frame_alignment.py)
  diag_{np,sr2,sr2_2b,l8}.json             the frame diagnostics D2, D3, D5 (debug/well_frame_diagnostics.py)
Writes into figures/well_frame/:
  wf_charts.png      schematic: one word at two positions, read in each token's own chart and in one common chart
  wf_decision.png    for every reading of the four models: how well the matcher's deciding coordinate separates modus ponens
                     from its near misses (AUROC), against R1 on unseen wordings
  wf_chain.png       the frame taken apart at layer 1 (state, its part in the wells' window, the rotating basis, the moving
                     origin, the frame's blocks): R1 and the deciding coordinate's AUROC, four models
  wf_centres.png     how closely the wells' centres follow the particle: the variances of the two parts of the frame
                     coordinate, and the correlation they imply, per layer
  wf_depth.png       SR2-NP-L8 by layer: R1 of the state and of the frame, the twin test, and what the dominant well carries
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GREY = "#1F2937", "#6B7280", "#9CA3AF"
HERE = Path(__file__).resolve().parent; OUT = HERE / "well_frame"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/well_frame_diagnostics"
MODELS = (("np", "SR2-NP", "o"), ("sr2", "SR2", "s"), ("sr2_2b", "SR2-2B", "^"), ("l8", "SR2-NP-L8", "D"))
# reading families, fixed order and colour
FAM = (("state", "state h", "#2563EB"), ("window", "state inside / outside the wells' window (S, C)", "#059669"),
       ("rot", "state in the rotating basis (Uh)", "#D97706"), ("frame", "frame and its coordinates (W, U, Wu, Wr)", "#DC2626"))
COL = {f: c for f, _, c in FAM}
TD = {m: json.loads((RES / f"template_depth_{m}.json").read_text())["primary"] for m, _, _ in MODELS}
AL = json.loads((RES / "well_frame_alignment.json").read_text())
DG = {m: json.loads((RES / f"diag_{m}.json").read_text()) for m, _, _ in MODELS}


def fam(k):
    if k[0] == "h": return "state"
    if k[0] in "SC" and k[1:].isdigit(): return "window"
    if k.startswith("Uh"): return "rot"
    return "frame"


def ax_clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- 1. schematic
def chart(ax, c, ang, col, lab, w=2.6, h=1.2, axes=True):
    ax.add_patch(Ellipse(c, w, h, angle=ang, fc=col, ec=col, alpha=0.12, lw=1.2))
    ax.add_patch(Ellipse(c, w, h, angle=ang, fc="none", ec=col, alpha=0.8, lw=1.2))
    if axes:
        t = np.deg2rad(ang); e1 = np.array([np.cos(t), np.sin(t)]); e2 = np.array([-np.sin(t), np.cos(t)])
        for e, s in ((e1, 1.0), (e2, 0.55)):
            ax.add_patch(FancyArrowPatch(c, np.array(c) + s * e, arrowstyle="-|>", mutation_scale=9, color=col, lw=1.1))
    ax.plot(*c, "+", color=col, ms=8, mew=1.5); ax.text(c[0], c[1] - h / 2 - 0.25, lab, color=col, ha="center", va="top", fontsize=9)


fig, axs = plt.subplots(1, 3, figsize=(16, 4.9))
cA, cB, aA, aB = (1.2, 1.0), (3.9, 1.7), 20, 75
hi, hj, hn = np.array([2.35, 1.45]), np.array([2.55, 1.25]), np.array([4.3, 2.55])
ax = axs[0]
chart(ax, cA, aA, "#2563EB", "well of clause 1's context\ncentre $\\mu(\\xi_i)$, basis $B(\\xi_i)$")
chart(ax, cB, aB, "#DC2626", "")
ax.text(4.75, 0.35, "well of the second sentence's context\ncentre $\\mu(\\xi_j)$, basis $B(\\xi_j)$", color="#DC2626", ha="center", va="top", fontsize=9)
for p, t, c, off, ha in ((hi, '"cold" in clause 1 ($h_i$)', INK, (-0.1, 0.22), "right"), (hj, '"cold" repeated ($h_j$)', INK, (0.15, -0.3), "left"),
                         (hn, '"long", a near miss', MUTED, (0.15, 0.1), "left")):
    ax.plot(*p, "o", color=c, ms=7); ax.text(p[0] + off[0], p[1] + off[1], t, fontsize=9, color=c, ha=ha)
ax.set_title("the model's own coordinates: the twin is close", loc="left")
ax = axs[1]
def coords(p, c, ang):
    t = np.deg2rad(ang); R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); return R @ (p - np.array(c))
ui, uj, un = coords(hi, cA, aA), coords(hj, cB, aB), coords(hn, cB, aB)
ax.axhline(0, color=GREY, lw=0.8); ax.axvline(0, color=GREY, lw=0.8)
for u, t, c, dy in ((ui, "$u_i$: \"cold\" in its own chart", "#2563EB", 0.12), (uj, "$u_j$: \"cold\" in its own chart", "#DC2626", 0.12),
                    (un, "\"long\" in $u_j$'s chart:\nnext to $u_i$, not $u_j$", MUTED, -0.42)):
    ax.plot(*u, "o", color=c, ms=7); ax.text(u[0] + 0.05 if dy > 0 else u[0] - 0.9, u[1] + dy, t, fontsize=9, color=c)
ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect("equal")
ax.set_title("each token in its own chart: the twin is lost", loc="left"); ax.set_xlabel("stiff coordinate 1"); ax.set_ylabel("stiff coordinate 2")
ax = axs[2]
vi, vj, vn = coords(hi, cB, aB), coords(hj, cB, aB), coords(hn, cB, aB)
ax.axhline(0, color=GREY, lw=0.8); ax.axvline(0, color=GREY, lw=0.8)
for u, t, c in ((vi, "\"cold\" (clause 1)", INK), (vj, "\"cold\" (repeated)", INK), (vn, "\"long\"", MUTED)):
    ax.plot(*u, "o", color=c, ms=7); ax.text(u[0] + 0.08, u[1] - 0.22, t, fontsize=9, color=c)
ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect("equal")
ax.set_title("every token in one common chart: the twin returns", loc="left"); ax.set_xlabel("stiff coordinate 1"); ax.set_ylabel("stiff coordinate 2")
for a in axs: ax_clean(a)
axs[0].set_xlim(-0.3, 5.6); axs[0].set_ylim(-0.6, 3.3); axs[0].set_aspect("equal"); axs[0].set_xticks([]); axs[0].set_yticks([])
fig.text(0.01, -0.02, "Schematic, two of the 384 dimensions; not data. The frame coordinate is $u = B(\\xi)^{\\top}(h - \\mu(\\xi))$, "
         "measured from a centre and in a basis that the token's own context sets.", fontsize=9, color=MUTED)
fig.tight_layout(); fig.savefig(OUT / "wf_charts.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- 2. decision coordinate against R1
fig, ax = plt.subplots(figsize=(8.4, 6))
for m, nm, mk in MODELS:
    for k, v in AL[m].items():
        if k in TD[m] and "compl_auroc" in v:
            ax.scatter(v["compl_auroc"], TD[m][k]["R1 unseen"], marker=mk, s=42, color=COL[fam(k)], edgecolor="white", lw=0.6, zorder=3)
xs = np.array([v["compl_auroc"] for m, _, _ in MODELS for k, v in AL[m].items() if k in TD[m]])
ys = np.array([TD[m][k]["R1 unseen"] for m, _, _ in MODELS for k in AL[m] if k in TD[m]])
r = np.corrcoef(xs, ys)[0, 1]
ax.axhline(0.5, color=MUTED, lw=0.8, ls="--"); ax.text(0.56, 0.505, "R1 at chance (the templates stay silent)", color=MUTED, fontsize=9)
ax.set_xlabel("AUROC of the deciding coordinate: modus ponens against its near misses"); ax.set_ylabel("R1 on unseen wordings")
ax.set_title(f"The frame fails where the matcher decides (correlation {r:.2f}, {len(xs)} readings)", loc="left")
h1 = [plt.Line2D([], [], ls="", marker="o", color=c, label=l) for _, l, c in FAM]
h2 = [plt.Line2D([], [], ls="", marker=mk, color=GREY, label=nm) for _, nm, mk in MODELS]
ax.legend(handles=h1 + h2, frameon=False, fontsize=8.5, loc="upper left"); ax_clean(ax)
fig.tight_layout(); fig.savefig(OUT / "wf_decision.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- 3. the chain at layer 1
CH = (("h1", "state $h$"), ("S1", "inside the\nwindow $S$"), ("Uh1", "rotating\nbasis $B^{\\top}h$"), ("U1", "moving origin\n$u = B^{\\top}(h-\\mu)$"),
      ("Wu1", "frame block\n$u$, $\\Delta u$"), ("Wr1", "frame block\nshares, radii"), ("W1", "whole frame $W$"))
fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
cm = {"np": "#2563EB", "sr2": "#059669", "sr2_2b": "#D97706", "l8": "#7C3AED"}
for m, nm, mk in MODELS:
    x = range(len(CH))
    axs[0].plot(x, [TD[m][k]["R1 unseen"] for k, _ in CH], marker=mk, color=cm[m], lw=1.6, ms=6, label=nm)
    axs[1].plot(x, [AL[m][k]["compl_auroc"] for k, _ in CH], marker=mk, color=cm[m], lw=1.6, ms=6, label=nm)
axs[0].axhline(0.5, color=MUTED, lw=0.8, ls="--"); axs[1].axhline(0.5, color=MUTED, lw=0.8, ls="--")
axs[0].set_ylabel("R1 on unseen wordings"); axs[1].set_ylabel("AUROC, modus ponens against near misses")
axs[0].set_title("taking the layer-1 frame apart: R1", loc="left"); axs[1].set_title("the deciding coordinate", loc="left")
for a in axs:
    a.set_xticks(range(len(CH))); a.set_xticklabels([l for _, l in CH], fontsize=8.5); a.set_ylim(0.4, 1.02); ax_clean(a)
axs[0].legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "wf_chain.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- 4. the centres follow the particle
def rho(d5):
    a, b = d5["var_Bth_over_var_u"], d5["var_Btmu_over_var_u"]; return (a + b - 1) / (2 * np.sqrt(a * b))
fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
for m, nm, mk in MODELS:
    ls = sorted(DG[m]["layers"], key=int); x = [int(l) for l in ls]
    d5 = [DG[m]["layers"][l]["D5"] for l in ls]
    axs[0].plot(x, [d["var_Btmu_over_var_u"] for d in d5], marker=mk, color=cm[m], lw=1.6, ms=6, label=f"{nm}: centre part")
    axs[0].plot(x, [d["var_Bth_over_var_u"] for d in d5], marker=mk, color=cm[m], lw=1.2, ms=6, ls=":", mfc="white", label=f"{nm}: state part")
    axs[1].plot(x, [rho(d) for d in d5], marker=mk, color=cm[m], lw=1.6, ms=6, label=nm)
axs[0].axhline(1, color=MUTED, lw=0.8, ls="--"); axs[0].text(7, 1.05, "variance of the frame coordinate itself", color=MUTED, fontsize=9, ha="right")
axs[0].set_ylabel("variance over the frame coordinate's variance"); axs[0].set_title("u = (state part) − (centre part)", loc="left")
axs[1].set_ylabel("implied correlation of the two parts"); axs[1].set_ylim(0, 1); axs[1].set_title("the centres follow the particle", loc="left")
for a in axs:
    a.set_xlabel("layer (code numbering)"); a.set_xticks(range(8)); ax_clean(a)
hs, ls_ = axs[0].get_legend_handles_labels(); fig.legend(hs, ls_, frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0))
axs[1].legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "wf_centres.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- 5. SR2-NP-L8 by depth
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
L = range(8)
axs[0].plot(L, [TD["l8"][f"h{l}"]["R1 unseen"] for l in L], "o-", color=COL["state"], lw=1.6, label="state entering the layer, $h$")
axs[0].plot(L, [TD["l8"][f"W{l}"]["R1 unseen"] for l in L], "D-", color=COL["frame"], lw=1.6, label="the layer's well frame $W$")
axs[0].axhline(0.5, color=MUTED, lw=0.8, ls="--"); axs[0].set_ylabel("R1 on unseen wordings"); axs[0].set_title("R1", loc="left")
axs[1].plot(L, [AL["l8"][f"h{l}"]["top1"] for l in L], "o-", color=COL["state"], lw=1.6, label="state $h$")
axs[1].plot(L, [AL["l8"][f"W{l}"]["top1"] for l in L], "D-", color=COL["frame"], lw=1.6, label="frame $W$")
axs[1].axhline(AL["l8"]["h0"]["chance"], color=MUTED, lw=0.8, ls="--"); axs[1].text(7, AL["l8"]["h0"]["chance"] + 0.02, "chance", color=MUTED, fontsize=9, ha="right")
axs[1].set_ylabel("twin found first (share)"); axs[1].set_ylim(0, 1.02); axs[1].set_title("does the repeated word find its twin?", loc="left")
d2 = [DG["l8"]["layers"][str(l)]["D2"] for l in L]
axs[2].plot(L, [d["entropy_bits"] for d in d2], "s-", color="#059669", lw=1.6, label="wells in use (entropy of the dominant well, bits)")
axs[2].plot(L, [d["mi_dominant_token_bits"] for d in d2], "o-", color=COL["state"], lw=1.6, label="dominant well ~ the word (bits)")
axs[2].plot(L, [d["premises"]["mi_dominant_kind_bits"] for d in d2], "^-", color=COL["frame"], lw=1.6, label="dominant well ~ the kind of premise (bits)")
axs[2].set_ylabel("bits"); axs[2].set_title("what the dominant well carries", loc="left")
for a in axs:
    a.set_xlabel("layer (code numbering; the state entering it)"); a.set_xticks(list(L)); ax_clean(a)
axs[0].legend(frameon=False, fontsize=8.5, loc="center right"); axs[1].legend(frameon=False, fontsize=8.5, loc="center right")
axs[2].legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
fig.tight_layout(); fig.savefig(OUT / "wf_depth.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
