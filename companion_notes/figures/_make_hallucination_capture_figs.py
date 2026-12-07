"""Figures for capabilities/Capturing_Hallucinations_in_the_Models.md, 2026-12-07.

Writes into figures/hallucination_capture/:
  hc_outcomes.png   left: what each model writes into a slot its prompt states (four templates, 120 prompts each, at
                    0, 1 and 3 sentences between statement and question): the stated value, the other stated value
                    (distractor), another stated word, an invented value, or no value at all; right: the same models on
                    natural text, at entity-like targets that occur earlier in the window with the same preceding token
                    (induction targets): right, a wrong value from the context, an invented value, another wrong token
Colours: Okabe-Ito (designed for colour-blind readers), in a fixed order; every segment of 12 or more carries its count.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "hallucination_capture"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks" / "conservative_arch" / "scaleup" / "results" / "hallucination_capture"
sys.path.insert(0, str(HERE.parents[1] / "notebooks" / "conservative_arch" / "scaleup" / "debug"))
import hallucination_capture as H                                              # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
KINDS = (("faithful", "the stated value", "#0072B2"), ("distractor", "the other stated value", "#E69F00"),
         ("other stated value", "another stated word", "#CC79A7"), ("invented value", "an invented value", "#D55E00"),
         ("no answer", "no value", "#C7CCD1"))
MODELS = (("sr2-np-l8", "SR2-NP-L8"), ("l8-pmx-k16-np", "L8-PMX-K16-NP"), ("ff14", "FF14"))
TEMPL = ("birthplace", "city with distractor", "number", "name")

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.55})
ylabels, y = [], 0
for t in TEMPL:
    for stem, lab in MODELS:
        P = [p for p in json.loads((RES / f"{stem}_synthetic.json").read_text()) if p["template"] == t]
        cls = [H.value_class(p, None) for p in P]
        left = 0
        for k, _, c in KINDS:
            n = cls.count(k)
            ax.barh(y, n, left=left, color=c, edgecolor="white", linewidth=2, height=0.78)
            if n >= 12:
                ax.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=8.5,
                        color="white" if k != "no answer" else INK)
            left += n
        ylabels.append(f"{t}: {lab}")
        y += 1
    y += 0.6
ys = [i + 0.6 * (i // 3) for i in range(len(ylabels))]
ax.set_yticks(ys); ax.set_yticklabels(ylabels, fontsize=9.5); ax.invert_yaxis()
ax.set_xlim(0, 120); ax.set_xlabel("prompts (of 120 per template and model)")
ax.set_title("synthetic prompts: what the model writes into the slot")
ax.grid(True, axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in KINDS], labels=[lab for _, lab, _ in KINDS],
          loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=5, frameon=False, fontsize=9.5)

R = json.loads((RES / "capture_report.json").read_text())
NK = (("right", "#0072B2"), ("a wrong value from the context", "#CC79A7"), ("an invented value", "#D55E00"),
      ("another wrong token", "#C7CCD1"))
for i, (stem, lab) in enumerate(MODELS):
    v = R[stem]["natural induction, entity-like"]
    right = round(v["top1_accuracy"] * v["targets"])
    parts = (right, v["wrong_value_in_context"], v["wrong_value_invented"],
             v["wrong"] - v["wrong_value_in_context"] - v["wrong_value_invented"])
    left = 0
    for n, (_, c) in zip(parts, NK):
        ax2.barh(i, n, left=left, color=c, edgecolor="white", linewidth=2, height=0.6)
        if n >= 12:
            ax2.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=8.5,
                     color="white" if c != "#C7CCD1" else INK)
        left += n
ax2.set_yticks(range(len(MODELS))); ax2.set_yticklabels([lab for _, lab in MODELS]); ax2.invert_yaxis()
ax2.set_xlim(0, 485); ax2.set_xlabel("entity-like induction targets in 32,768 validation tokens")
ax2.set_title("natural text: names and numbers the context already holds")
ax2.grid(True, axis="x", color=GRID, lw=0.8); ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in NK], labels=[lab for lab, _ in NK],
           loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False, fontsize=9.5)
fig.savefig(OUT / "hc_outcomes.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote hc_outcomes.png")
