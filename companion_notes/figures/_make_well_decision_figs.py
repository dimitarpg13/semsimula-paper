"""Figures for semantic_templates/Template_Well_At_The_Decision_Position.md, test WV-b (scored 2026-12-26).

Reads, in notebooks/conservative_arch/scaleup/results/template_matcher/,
  template_well_decision.json           (debug/template_well_decision.py, the scored results)
  template_well_decision_readings.json  (debug/template_well_decision_readings.py, descriptive readings)
and writes into figures/template_hosts/:
  wvb_search.png   measured, development premises: the mean change of the valid margin against the push's strength over
                   its unit, per arm and form. Open markers: the pilot on every fifth premise; filled: all valid
                   development premises. Dashed: the target of 0.5 nats; dotted: the floor of 0.1.
  wvb_mt.png       measured, test premises, MT, the one form kept: (a) the mean change of the margin on the valid premises
                   and on the twins (DA), with 95% intervals over the 60 test clauses, and the random well; (b) the perplexity
                   cost on the 64 windows, with 95% intervals over the windows.
  wvb_layers.png   measured, development premises: (a) the cross-validated R squared of the margin regression per layer,
                   averaged over the forms, both models; (b, c) the reader's twin AUROC at the decision position per form.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED = "#1F2937", "#6B7280"
COL = {"MP": "#3B82F6", "MT": "#10B981", "DS1": "#F59E0B", "DS2": "#EF4444"}
VALID, TWIN = "#3B82F6", "#F59E0B"
HERE = Path(__file__).resolve().parent
OUT = HERE / "template_hosts"
OUT.mkdir(exist_ok=True)
R = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/template_matcher"
J = json.load(open(R / "template_well_decision.json"))
X = json.load(open(R / "template_well_decision_readings.json"))
LAYER = J["layers"]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- wvb_search.png
TITLE = {"well": f"(a) template well, SR2-NP-L8, layer {LAYER['l8']}", "tilt": f"(b) tilt, SR2-NP-L8, layer {LAYER['l8']}",
         "kick": f"(c) basin kick, GPT-2 W2, block {LAYER['w2']}", "steer": f"(d) steering, GPT-2 W2, block {LAYER['w2']}"}
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex=True)
for ax, (stem, arm) in zip(axes.flat, (("l8", "well"), ("l8", "tilt"), ("w2", "kick"), ("w2", "steer"))):
    A = J["dev"][stem]["arms"][arm]
    for v in ("MP", "MT", "DS1", "DS2"):
        P, F = A[v]["pilot"], A[v]["full"]
        kp, kf = sorted(P, key=int), sorted(F, key=int)
        ax.plot([2 ** (int(k) / 2) for k in kp], [P[k] for k in kp], "o--", mfc="white", color=COL[v], lw=1.2, ms=6)
        ax.plot([2 ** (int(k) / 2) for k in kf], [F[k] for k in kf], "o", color=COL[v], ms=7, label=v)
    ax.axhline(0.5, color=MUTED, ls="--", lw=1)
    ax.axhline(0.1, color=MUTED, ls=":", lw=1)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_ylim(-1.6, 2.1)
    ax.grid(alpha=0.25)
    ax.set_title(TITLE[arm])
for ax in axes[1]:
    ax.set_xlabel("strength over the arm's unit")
for ax in axes[:, 0]:
    ax.set_ylabel("change of the valid margin (nats)")
axes[0, 0].text(0.62, 0.52, "target 0.5", color=MUTED, fontsize=9, va="bottom")
axes[0, 0].text(0.62, 0.12, "floor 0.1", color=MUTED, fontsize=9, va="bottom")
axes[0, 1].legend(title="form", loc="upper left", frameon=True)
save(fig, "wvb_search.png")

# ---------------------------------------------------------------- wvb_mt.png
F = J["forms"]["MT"]
ARMS = [("well_own", "well\nSR2-NP-L8", "l8", "well_k+3"), ("tilt_wt", "tilt\nSR2-NP-L8", "l8", "tilt_k+4"),
        ("kick_wk", "basin kick\nGPT-2 W2", "w2", "kick_k+2"), ("steer_ks", "steering\nGPT-2 W2", "w2", "steer_k+3")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
x = np.arange(len(ARMS)); w = 0.36
for i, (nm, lab, stem, key) in enumerate(ARMS):
    for off, part, col, hatch, name in ((-w / 2, "write", VALID, None, "valid premises (MT)"), (w / 2, "twin", TWIN, "//", "twins (DA)")):
        m, lo, hi = F[nm][part]
        a1.bar(i + off, m, w * 0.92, color=col, hatch=hatch, edgecolor="white", label=name if i == 0 else None)
        a1.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], color=INK, capsize=3, lw=1)
        a1.text(i + off, (hi if m >= 0 else lo) + (0.03 if m >= 0 else -0.03), f"{m:+.2f}".replace("-", "\u2212"), ha="center", va="bottom" if m >= 0 else "top", fontsize=9, color=INK)
m, lo, hi = F["well_own"]["random"]
a1.plot([-w / 2], [m], "D", color=INK, ms=7, label="random well, valid premises")
a1.axhline(0, color=INK, lw=0.6)
a1.set_xticks(x, [a[1] for a in ARMS])
a1.set_ylabel("change of the margin on the valid conclusion (nats)")
a1.set_ylim(-0.35, 1.22)
a1.set_title("(a) test premises, MT: valid premises and twins")
a1.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True)
a1.grid(axis="y", alpha=0.25)
for i, (nm, lab, stem, key) in enumerate(ARMS):
    r = X[stem]["MT"]["readings"][key]; c = 100 * r["cost"]; lo, hi = (100 * q for q in r["cost_interval"])
    if c > 0:
        a2.bar(i, c, 0.6, color=VALID, edgecolor="white")
        a2.errorbar(i, c, yerr=[[c - max(lo, 1e-4)], [hi - c]], color=INK, capsize=3, lw=1)
        a2.text(i, hi * 1.25, f"{c:.3g}%", ha="center", va="bottom", fontsize=9, color=INK)
    else:
        a2.text(i, 1.5e-4, "0\n(no window\nchanged)", ha="center", va="bottom", fontsize=9, color=INK)
a2.set_yscale("log")
a2.set_ylim(1e-4, 60)
a2.set_xticks(x, [a[1] for a in ARMS])
a2.set_ylabel("perplexity cost on ordinary text (%)")
a2.set_title("(b) cost at the same operating strengths")
a2.grid(axis="y", alpha=0.25)
save(fig, "wvb_mt.png")

# ---------------------------------------------------------------- wvb_layers.png
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for stem, ls, name in (("l8", "-", "SR2-NP-L8"), ("w2", "--", "GPT-2 W2")):
    L = J["cap"][stem]["layers"]; ks = sorted(L, key=int)
    axes[0].plot([int(k) for k in ks], [L[k]["R2_mean"] for k in ks], "o" + ls, color=INK if stem == "l8" else MUTED, lw=2, ms=7, label=name)
    axes[0].plot([LAYER[stem]], [L[str(LAYER[stem])]["R2_mean"]], "o", ms=13, mfc="none", mec=INK)
    ax = axes[1] if stem == "l8" else axes[2]
    for v in ("MP", "MT", "DS1", "DS2"):
        ax.plot([int(k) for k in ks], [L[k]["forms"][v]["twin_auroc_cv"] for k in ks], "o-", color=COL[v], lw=2, ms=6, label=v)
    ax.axvline(LAYER[stem], color=MUTED, ls=":", lw=1)
    ax.axhline(0.5, color=INK, lw=0.6)
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("layer (block) entered" if stem == "l8" else "block entered")
    ax.set_title(f"({'b' if stem == 'l8' else 'c'}) twin AUROC at the decision\nposition, {name}")
    ax.grid(alpha=0.25)
axes[0].set_xlabel("layer (block) entered")
axes[0].set_ylabel("cross-validated R squared, mean over forms")
axes[0].set_title("(a) margin regression at the\ndecision position")
axes[0].legend(loc="center left", frameon=True)
axes[0].grid(alpha=0.25)
axes[1].set_ylabel("AUROC, valid form against its twin")
axes[2].legend(title="form", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
save(fig, "wvb_layers.png")
