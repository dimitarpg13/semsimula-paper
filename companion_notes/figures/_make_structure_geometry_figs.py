"""Figures for capabilities/Semantic_Structure_Identification_Results.md, 2026-12-07.

Writes into figures/structure_geometry/:
  sg_membership.png   along depth, one column per structure type (noun chunk, entity, clause, coreference chain), one
                      colour per model; top: the registered membership AUROC of the whitened distance over all 384
                      directions, with the 95% bootstrap interval over sequences as a band; bottom: the held-out AUROC
                      in the k* leading separating directions; dashed in both: the part-of-speech-matched control
                      (unrelated pairs with the same distance and the same two parts of speech); 0.5 is no grouping
  sg_subspace.png     left: the held-out AUROC of the k leading separating directions at the last layer, noun chunks,
                      with the minimum dimension k* marked; right: k* along depth with its bootstrap interval; dashed in
                      both: the part-of-speech-matched control
  sg_alignment.png    the two Gen 3 models (columns), noun chunks and coreference chains (rows): the mean squared cosine
                      of the principal angles between the k* structure subspace and the wells' stiff span, the context
                      field and the read-out, per layer, as a multiple of k*/d, its value for a random subspace;
                      solid: the registered pairs, dashed: the part-of-speech-matched control
Colours: Okabe-Ito (designed for colour-blind readers), one fixed colour per model and per subspace.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "structure_geometry"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks" / "conservative_arch" / "scaleup" / "results" / "structure_geometry"

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
MODELS = (("sr2-np-l8", "SR2-NP-L8", "#0072B2"), ("l8-pmx-k16-np", "L8-PMX-K16-NP", "#E69F00"),
          ("ff14", "FF14 (GPT-2)", "#009E73"))
TYPES = (("chunk", "noun chunks"), ("entity", "named entities"), ("clause", "clauses"),
         ("coref", "coreference chains"))
R = {m: json.loads((RES / f"{m}_structure_scores.json").read_text()) for m, _, _ in MODELS
     if (RES / f"{m}_structure_scores.json").exists()}
RP = {m: json.loads((RES / f"{m}_structure_scores_pos.json").read_text()) for m, _, _ in MODELS
      if (RES / f"{m}_structure_scores_pos.json").exists()}
LAYERS = range(9)


def tidy(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- membership along depth
def at_kstar(row):
    return row["auroc_by_k"][str(row["k_star"])]


fig, axes = plt.subplots(2, 4, figsize=(15, 8), sharey="row")
for col, (typ, tlab) in enumerate(TYPES):
    for m, lab, c in MODELS:
        if m not in R:
            continue
        rows = [R[m][f"layer {li}, {typ}"] for li in LAYERS]
        ax = axes[0, col]
        lo = [r["auroc_full_ci"][0] for r in rows]; hi = [r["auroc_full_ci"][1] for r in rows]
        ax.fill_between(LAYERS, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(LAYERS, [r["auroc_full"] for r in rows], color=c, lw=2, marker="o", ms=4, label=lab)
        axes[1, col].plot(LAYERS, [at_kstar(r) for r in rows], color=c, lw=2, marker="o", ms=4, label=lab)
        if m in RP:
            rp = [RP[m][f"layer {li}, {typ}"] for li in LAYERS]
            ax.plot(LAYERS, [r["auroc_full"] for r in rp], color=c, lw=1.6, ls="--")
            axes[1, col].plot(LAYERS, [at_kstar(r) for r in rp], color=c, lw=1.6, ls="--")
    axes[0, col].set_title(tlab)
    for ax in axes[:, col]:
        ax.axhline(0.5, color=MUTED, lw=1, ls=":")
        ax.set_xticks(list(LAYERS)); tidy(ax)
    axes[1, col].set_xlabel("layer (0 = embedding)")
axes[0, 0].set_ylabel("all 384 directions:\nAUROC of the whitened distance")
axes[1, 0].set_ylabel("the k* separating directions:\nheld-out AUROC")
handles = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=4) for _, _, c in MODELS]
labels = [lab for _, lab, _ in MODELS]
if RP:
    handles.append(plt.Line2D([], [], color=MUTED, lw=1.6, ls="--")); labels.append("part-of-speech-matched control")
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels), frameon=False,
           fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "sg_membership.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- minimum subspace
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
for m, lab, c in MODELS:
    if m not in R:
        continue
    row = R[m]["layer 8, chunk"]
    ks = sorted(int(k) for k in row["auroc_by_k"])
    ax.plot(ks, [row["auroc_by_k"][str(k)] for k in ks], color=c, lw=2, marker="o", ms=3.5, label=lab)
    ks_ = row["k_star"]
    ax.plot([ks_], [row["auroc_by_k"][str(ks_)]], marker="o", ms=10, mfc="none", mec=c, mew=2)
    rows = [R[m][f"layer {li}, chunk"] for li in LAYERS]
    k = np.array([r["k_star"] for r in rows]); ci = np.array([r["k_star_ci"] for r in rows])
    ax2.fill_between(LAYERS, ci[:, 0], ci[:, 1], color=c, alpha=0.18, lw=0)
    ax2.plot(LAYERS, k, color=c, lw=2, marker="o", ms=4, label=lab)
    if m in RP:
        rp = RP[m]["layer 8, chunk"]
        ax.plot(ks, [rp["auroc_by_k"][str(k_)] for k_ in ks], color=c, lw=1.6, ls="--")
        ax2.plot(LAYERS, [RP[m][f"layer {li}, chunk"]["k_star"] for li in LAYERS], color=c, lw=1.6, ls="--")
ax.axhline(0.5, color=MUTED, lw=1, ls="--")
ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 16, 64, 384]); ax.set_xticklabels(["1", "4", "16", "64", "384"])
ax.set_xlabel("k, leading separating directions"); ax.set_ylabel("held-out membership AUROC")
ax.set_title("noun chunks, last layer: AUROC of k directions (k* circled)")
hl, ll = ax.get_legend_handles_labels()
if RP:
    hl.append(plt.Line2D([], [], color=MUTED, lw=1.6, ls="--")); ll.append("part-of-speech-matched control")
ax.legend(hl, ll, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, 0.05)); tidy(ax)
ax2.set_yscale("log", base=2); ax2.set_yticks([1, 4, 16, 64, 384]); ax2.set_yticklabels(["1", "4", "16", "64", "384"])
ax2.set_xticks(list(LAYERS)); ax2.set_xlabel("layer (0 = embedding)"); ax2.set_ylabel("k* (95% interval)")
ax2.set_title("noun chunks: minimum dimension k* along depth"); tidy(ax2)
fig.tight_layout(); fig.savefig(OUT / "sg_subspace.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- alignment
SUBS = (("stiff", "wells' stiff span", "#0072B2"), ("context", "context field", "#009E73"),
        ("readout", "read-out", "#D55E00"))
gen3 = [x for x in MODELS[:2] if x[0] in R]
fig, axes = plt.subplots(2, len(gen3), figsize=(6.4 * len(gen3), 8.2), sharey=True, squeeze=False)
for row, (typ, tlab) in enumerate((("chunk", "noun chunks"), ("coref", "coreference chains"))):
    for ax, (m, lab, _) in zip(axes[row], gen3):
        for src, ls in ((R, "-"), (RP, "--")):
            if m not in src:
                continue
            rows = [src[m][f"layer {li}, {typ}"] for li in range(8)]
            for key, slab, c in SUBS:
                ax.plot(range(8), [r["alignment"][key]["mean_cos2"] / r["alignment"][key]["random_expected_cos2"]
                                   for r in rows], color=c, lw=2 if ls == "-" else 1.6, ls=ls,
                        marker="o" if ls == "-" else None, ms=4)
        ax.axhline(1, color=MUTED, lw=1, ls=":")
        ax.set_yscale("log"); ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["0.5", "1", "2", "5", "10",
                                                                                              "20", "50"])
        ax.set_title(f"{lab}: {tlab}")
        ax.set_xticks(range(8)); tidy(ax)
        if row == 1:
            ax.set_xlabel("layer (state read by the next step)")
    axes[row][0].set_ylabel("overlap, multiple of a random subspace")
handles = [plt.Line2D([], [], color=c, lw=2) for _, _, c in SUBS] + \
          [plt.Line2D([], [], color=INK, lw=2, marker="o", ms=4), plt.Line2D([], [], color=INK, lw=1.6, ls="--")]
labels = [slab for _, slab, _ in SUBS] + ["registered pairs", "part-of-speech-matched control"]
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "sg_alignment.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("sg_*.png")))
