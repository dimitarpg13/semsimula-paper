"""Figures for semantic_templates/decision_well_analysis/, the analysis of why test WV-b misses (2026-12-26).

Reads notebooks/conservative_arch/scaleup/results/template_matcher/template_well_decision_analysis.json
(debug/template_well_decision_analysis.py, descriptive readings of the saved WV-b files) and writes into figures/template_hosts/:
  wvb_push_share.png    computed from the development states: per model and form, the share of the centre's offset from the
                        valid mean that lies on the margin coordinate, against the share of the push at the valid mean that
                        lands on it, both in squared cloud standard deviations
  wvb_narrowing.png     (a) computed exactly, GPT-2 W2's basin kick at unit strength at its own block: the share of each
                        development premise's deviation from the centre that the kick removes, per coordinate; (b) measured,
                        MT test premises, SR2-NP-L8: the same share on the state entering the next layer, for the well and the
                        tilt at their operating strengths (calibrated proxy, see the analysis script)
  wvb_doubling.png      measured, development pilot: the change of the valid margin at twice the unit over the change at the
                        unit, per arm and form
  wvb_mt_shift.png      measured, MT test premises: the mean move of every coordinate of the state entering the next layer,
                        in cloud standard deviations, valid premises and twins, for the four arms at their operating strengths
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED = "#1F2937", "#6B7280"
COL = {"MP": "#3B82F6", "MT": "#10B981", "DS1": "#F59E0B", "DS2": "#EF4444"}
VALID, TWIN = "#3B82F6", "#F59E0B"
HOST = {"l8": "#0D9488", "w2": "#7C3AED"}
NAME = {"l8": "SR2-NP-L8", "w2": "GPT-2 W2"}
FORMS = ("MP", "MT", "DS1", "DS2")
CO = ["1", "2", "3", "4", "5", "6", "M"]
HERE = Path(__file__).resolve().parent
OUT = HERE / "template_hosts"
OUT.mkdir(exist_ok=True)
R = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/template_matcher"
J = json.load(open(R / "template_well_decision_analysis.json"))


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def pct(x):
    return f"{100 * x:.0f}%" if x >= 0.095 else f"{100 * x:.1f}%"


# ---------------------------------------------------------------- wvb_push_share.png
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
w = 0.36
for ax, stem in zip(axes, ("l8", "w2")):
    F = J[stem]["forms"]
    gap = [F[v]["pull"]["gap_share_on_margin_coordinate"] for v in FORMS]
    push = [F[v]["pull"]["share_at_mean_by_coordinate"][6] for v in FORMS]
    x = np.arange(4)
    ax.bar(x - w / 2, gap, w * 0.92, color=VALID, edgecolor="white", label="centre's offset from the valid mean")
    ax.bar(x + w / 2, push, w * 0.92, color=TWIN, hatch="//", edgecolor="white", label="push at the valid mean")
    for i in range(4):
        ax.text(i - w / 2, gap[i] + 0.015, pct(gap[i]), ha="center", va="bottom", fontsize=9, color=INK)
        ax.text(i + w / 2, push[i] + 0.015, pct(push[i]), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, FORMS)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(f"({'a' if stem == 'l8' else 'b'}) {NAME[stem]}, {'layer' if stem == 'l8' else 'block'} {J[stem]['layer']}")
axes[0].set_ylabel("share on the margin coordinate\n(squared cloud standard deviations)")
axes[0].legend(loc="upper center", fontsize=9, frameon=True, bbox_to_anchor=(1.0, -0.1), ncol=2)
save(fig, "wvb_push_share.png")

# ---------------------------------------------------------------- wvb_narrowing.png
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
x = np.arange(7)
for v in FORMS:
    a1.plot(x, J["w2"]["forms"][v]["pull"]["kick_unit_narrowing_exact"], "o-", color=COL[v], lw=2, ms=6, label=v)
a1.set_yscale("log")
a1.axhline(1, color=INK, lw=0.8, ls="--")
a1.text(6.35, 1.0, "1: deviation\nremoved", color=INK, fontsize=8.5, va="center")
a1.text(6.35, 4.0, "above 1:\nthrown past\nthe centre", color=MUTED, fontsize=8.5, va="center")
a1.set_ylim(0.03, 14)
a1.set_xlim(-0.4, 7.7)
a1.set_xticks(x, CO)
a1.set_xlabel("coordinate (1 to 6: reader, M: margin)")
a1.set_ylabel("share of the deviation from the centre removed")
a1.set_title("(a) GPT-2 W2, basin kick at unit strength,\nexact, development premises")
a1.legend(title="form", loc="lower left", frameon=True, fontsize=9)
a1.grid(alpha=0.25)
T = J["l8"]["forms"]["MT"]["test"]["arms"]
a2.plot(x, T["well_k+3"]["valid"]["narrowing"], "o-", color=HOST["l8"], lw=2, ms=7, label="template well (2.8 units)")
a2.plot(x, T["tilt_k+4"]["valid"]["narrowing"], "o--", mfc="white", color=MUTED, lw=1.5, ms=7, label="tilt (4 units)")
a2.axhline(1, color=INK, lw=0.8, ls="--")
a2.axhline(0, color=INK, lw=0.6)
a2.set_xticks(x, CO)
a2.set_ylim(-0.3, 2.9)
a2.set_xlabel("coordinate (1 to 6: reader, M: margin)")
a2.set_title("(b) SR2-NP-L8, MT test premises, state\nentering layer 4 (calibrated proxy)")
a2.legend(loc="upper right", frameon=True, fontsize=9)
a2.grid(alpha=0.25)
save(fig, "wvb_narrowing.png")

# ---------------------------------------------------------------- wvb_doubling.png
fig, ax = plt.subplots(figsize=(9.5, 4.8))
ARM = (("l8", "well", "o", True, "template well"), ("l8", "tilt", "o", False, "tilt"),
       ("w2", "kick", "s", True, "basin kick"), ("w2", "steer", "s", False, "steering"))
CAP = 25
for j, (stem, arm, mk, filled, lab) in enumerate(ARM):
    xs = np.arange(4) + (j - 1.5) * 0.15
    ys = [J[stem]["forms"][v]["strength"][arm]["ratio_2_over_1"] for v in FORMS]
    for xi, yi in zip(xs, ys):
        yp = min(yi, CAP)
        ax.plot([xi], [yp], mk, ms=9, color=HOST[stem], mfc=HOST[stem] if filled else "white", mew=2)
        if yi > CAP:
            ax.annotate(f"{yi:.0f}", (xi, yp), xytext=(4, -2), textcoords="offset points", fontsize=8.5, color=INK, va="top")
    ax.plot([], [], mk, ms=9, color=HOST[stem], mfc=HOST[stem] if filled else "white", mew=2, label=f"{lab}, {NAME[stem]}")
for yv, t in ((1, "saturated: 1"), (2, "linear: 2"), (4, "quadratic: 4")):
    ax.axhline(yv, color=MUTED, lw=1, ls=":")
    ax.text(3.62, yv, t, color=MUTED, fontsize=9, va="center")
ax.set_yscale("log")
ax.set_ylim(0.6, 32)
ax.set_xlim(-0.5, 4.3)
ax.set_xticks(np.arange(4), FORMS)
ax.set_ylabel("change at twice the unit over\nthe change at the unit")
ax.set_title("How the margin's change grows with the strength (development pilot)")
ax.legend(loc="upper center", fontsize=9, frameon=True, ncol=4, bbox_to_anchor=(0.5, -0.1))
ax.grid(axis="y", alpha=0.25)
ax.text(0.99, 0.02, f"values above {CAP} drawn at {CAP}, labelled", transform=ax.transAxes, ha="right", fontsize=8.5, color=MUTED)
save(fig, "wvb_doubling.png")

# ---------------------------------------------------------------- wvb_mt_shift.png
P = (("l8", "well_k+3", "(a) template well, SR2-NP-L8, 2.8 units"), ("l8", "tilt_k+4", "(b) tilt, SR2-NP-L8, 4 units"),
     ("w2", "kick_k+2", "(c) basin kick, GPT-2 W2, 2 units"), ("w2", "steer_k+3", "(d) steering, GPT-2 W2, 2.8 units"))
fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
w = 0.38
for ax, (stem, key, title) in zip(axes.flat, P):
    a = J[stem]["forms"]["MT"]["test"]["arms"][key]
    for off, part, col, hatch, lab in ((-w / 2, "valid", VALID, None, "valid premises (MT)"), (w / 2, "twin", TWIN, "//", "twins (DA)")):
        ax.bar(x + off, a[part]["mean_dY_sd"], w * 0.92, color=col, hatch=hatch, edgecolor="white", label=lab)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(x, CO)
    ax.grid(axis="y", alpha=0.25)
    dv, dt = a["valid"]["dm"], a["twin"]["dm"]
    ax.set_title(title + f"\nmargin change: valid {dv:+.2f}, twins {dt:+.2f} nats".replace("-", "\u2212"), fontsize=11)
for ax in axes[1]:
    ax.set_xlabel("coordinate (1 to 6: reader, M: margin)")
for ax in axes[:, 0]:
    ax.set_ylabel("mean move (cloud standard deviations)")
axes[0, 0].legend(loc="upper right", frameon=True, fontsize=9)
fig.tight_layout()
save(fig, "wvb_mt_shift.png")
