"""Figures for pair_force_without_content/00_Context_Channels_Without_the_Content_Term.md (2026-12-28).

Generates PNGs into figures/pair_force_without_content/:

  channel_weights_sr2.png -- SR2's trained channels on OpenWebText validation windows: the weights a channel puts on
                             the earlier tokens, content-addressed (the model's own) against the same channel's
                             distance term alone (the same trained decay, no content term).
                             (a) one far recall pair: the whole weight row of layer 1's longest channel at a position
                                 q whose next token last occurred 51 tokens back, at p. The pair is the far pair of
                                 the first window where this channel weights p most, so it shows the largest effect
                                 of that window, not a typical one; panel (b) shows the spread.
                             (b) all 1,507 far recall pairs of the 16 windows: the weight on p of the longest channel,
                                 sorted, for layer 0 and layer 1 and for the distance term alone (the same at both
                                 layers, since the decays are shared).

Numbers are read from notebooks/conservative_arch/scaleup/results/pair_force_without_content/channel_weights_sr2_owt.json
(debug/channel_weights_at_recall.py). Positions and weights only; no text is stored or shown.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "notebooks/conservative_arch/scaleup/results/pair_force_without_content"
OUT = HERE / "pair_force_without_content"
OUT.mkdir(exist_ok=True)

INK, MUTED = "#1F2937", "#6B7280"
BLUE, AMBER, GREY = "#2563EB", "#D97706", "#9CA3AF"     # layer 1, layer 0 (validated pair); grey = the reference

R = json.loads((RES / "channel_weights_sr2_owt.json").read_text())
J = 4                                                   # the longest channel
alpha = R["alpha"][J]; tau = -1.0 / np.log(alpha)        # decay length: 1/e of the weight


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, which="major", axis="y", color="#E5E7EB", lw=0.8)
    ax.set_axisbelow(True)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})

# (a) one row
e = R["example"][f"L1_ch{J}"]
q, p = e["q"], e["p"]
s = np.arange(q + 1)
wc = np.clip(np.array(e["content"]), 1e-12, None); wd = np.array(e["distance_alone"])
a1.semilogy(s, wd, color=GREY, lw=2)
a1.semilogy(s, wc, color=BLUE, lw=1.6)
a1.axvline(p, color=MUTED, lw=1, ls=":")
a1.annotate(f"earlier occurrence p\n{e['distance']} tokens back:\n{wc[p]:.3f} against {wd[p]:.4f}",
            xy=(p, wc[p]), xytext=(p - 78, 0.12), color=INK, fontsize=10,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a1.text(q - 2, wd[q] * 1.6, "distance term alone", color=MUTED, ha="right", va="bottom", fontsize=10)
a1.text(3, 2.4e-2, "content-addressed (the model's own)", color=BLUE, ha="left", fontsize=10)
a1.set_ylim(1e-8, 2.0); a1.set_xlim(0, q + 1)
a1.set_xlabel(f"source position s (the token itself at q = {q})")
a1.set_ylabel("weight of the source")
a1.set_title(f"(a) one far recall pair: layer 1, longest channel\n(decay {alpha:.3f}, decay length {tau:.0f} tokens)",
             loc="left")
style(a1)

# (b) all far pairs, sorted
st0, st1 = R["stats"][f"L0_ch{J}_far"], R["stats"][f"L1_ch{J}_far"]
n = st1["n"]; x = (np.arange(n) + 0.5) / n
for vals, col, lw in ((st1["pairs_dist"], GREY, 2.2), (st0["pairs_content"], AMBER, 1.8),
                      (st1["pairs_content"], BLUE, 1.8)):
    a2.semilogy(x, np.sort(np.clip(vals, 1e-12, None)), color=col, lw=lw)
a2.axhline(0.1, color=MUTED, lw=0.8, ls="--")
a2.text(0.5, 0.075, "0.1", color=MUTED, fontsize=9)
a2.text(0.03, 0.3, f"layer 1, content-addressed:\n{100 * st1['over_0p1_content']:.0f}% of pairs above 0.1",
        color=BLUE, fontsize=10, ha="left")
a2.text(0.55, 2.4e-3, "layer 0, content-addressed", color=AMBER, fontsize=10, ha="left")
a2.text(0.55, 4.5e-4, "distance term alone (under the\nlayer 0 curve): none above 0.1", color=MUTED, fontsize=10,
        ha="left")
a2.set_ylim(1e-5, 2.0); a2.set_xlim(0, 1)
a2.set_xlabel(f"share of the {n:,} far recall pairs, sorted by the weight on p")
a2.set_ylabel("weight on the earlier occurrence p")
a2.set_title("(b) all far recall pairs (17 to 256 tokens back),\nthe same channel", loc="left")
style(a2)

fig.tight_layout()
fig.savefig(OUT / "channel_weights_sr2.png", facecolor="white")
print("wrote", OUT / "channel_weights_sr2.png")
