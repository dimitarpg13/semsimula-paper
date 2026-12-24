"""Figure for semantic_templates/Template_Well_Against_Steering.md, test WV (scored 2026-12-24).

Reads notebooks/conservative_arch/scaleup/results/template_matcher/template_well_steering.json (debug/template_well_steering.py)
and writes into figures/template_hosts/:
  wv_push.png  measured, development premises: the mean change of the valid conclusion's margin against the push's strength,
               per form. (a) the template well in SR2-NP-L8 at layer 6, strength as the depth over its unit D0 (the binding
               depth at the natural threshold); (b) the steering vector in GPT-2 W2 at block 7, strength as the length of the
               added vector over the median length of the state. Open markers: the pilot on every fifth premise; filled
               markers: all valid development premises. Dashed: the target of 0.5 nats and the floor of 0.1 below which a
               form is dropped.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED = "#1F2937", "#6B7280"
COL = {"MP": "#3B82F6", "MT": "#10B981", "DS1": "#F59E0B", "DS2": "#EF4444"}
HERE = Path(__file__).resolve().parent
OUT = HERE / "template_hosts"
OUT.mkdir(exist_ok=True)
J = json.load(open(HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/template_matcher/template_well_steering.json"))


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
for ax, stem in zip(axes, ("l8", "w2")):
    D = J["dev"][stem]
    for v, fm in D["forms"].items():
        # well: depth over D0; steering: |alpha v| over the median |h| at "Therefore"
        r = 1.0 if stem == "l8" else fm["v_norm"] / fm["state_norm_median"]
        scale = lambda k, r=r: r * 2 ** (int(k) / 2)
        P, F = fm["pilot"], fm["full"]
        kp = sorted(P, key=int)
        kf = sorted(F, key=int)
        ax.plot([scale(k) for k in kp], [P[k] for k in kp], "o--", mfc="white", color=COL[v], lw=1.2, ms=5)
        ax.plot([scale(k) for k in kf], [F[k] for k in kf], "o", color=COL[v], ms=6, label=v)
    ax.axhline(0.5, color=MUTED, ls="--", lw=1)
    ax.axhline(0.1, color=MUTED, ls=":", lw=1)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xscale("log")
    ax.grid(alpha=0.25)
for ax in axes:
    ax.text(ax.get_xlim()[0] * 1.05, 0.52, "target 0.5", color=MUTED, fontsize=9, va="bottom")
    ax.text(ax.get_xlim()[0] * 1.05, 0.12, "floor 0.1", color=MUTED, fontsize=9, va="bottom")
axes[0].set_title("(a) template well, SR2-NP-L8, layer 6")
axes[0].set_xlabel("depth of the well over its unit (binding depth)")
axes[0].set_ylabel("change of the valid margin (nats)")
axes[0].text(0.97, 0.06, "largest change of any form: 0.0019 nats", transform=axes[0].transAxes, ha="right", fontsize=9, color=INK,
             bbox=dict(facecolor="white", edgecolor=MUTED, boxstyle="round,pad=0.3"))
axes[1].set_title("(b) steering vector, GPT-2 W2, block 7")
axes[1].set_xlabel("length of the added vector over the length of the state")
axes[1].legend(title="form", loc="lower left", frameon=True)
axes[0].set_ylim(-0.6, 0.6)
fig.suptitle("Test WV, development premises: neither push raises the conclusion's margin", y=1.02, fontsize=12, fontweight="bold")
fig.tight_layout()
save(fig, "wv_push.png")
