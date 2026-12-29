"""Figure for pair_force_without_content/02_Top_K_64_Arm.md (2026-12-29).

Generates figures/pair_force_without_content/pfk64_paired_gap.png: how far SR2-NC-PFK64 (the routed pair force
with 64 sources) is from its twin SR2-NC (16 sources) over its run to step 15,000, in hundredths of a nat per token.

  validation: 100 ln(PPL_arm / PPL_twin) at every evaluation step (the two arms are evaluated on the same windows);
  training:   100 times the difference of the logged training losses (the two arms see the same batches), averaged
              over the ten logged steps of each block of 500 steps.

Numbers are read from the two printed training logs in notebooks/conservative_arch/scaleup/results/. Steps and
losses only.
"""

import math
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "notebooks/conservative_arch/scaleup/results"
OUT = HERE / "pair_force_without_content"
TAIL = ("_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate"
        "_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn")
ARM = RES / f"cfc_baoab_owt_xi5long_topk64{TAIL}" / "L2_SR2-NC-PFK64_0.5B_OWT_32500steps_output.txt"
TWIN = RES / f"cfc_baoab_owt_xi5long_topk16{TAIL}" / "L2_SR2-NC_0.5B_OWT_32500steps_output.txt"

INK, MUTED = "#1F2937", "#6B7280"
BLUE, AMBER = "#2563EB", "#D97706"                      # validation, training (the pair of two_deficits.png)
LAST, BAR = 15000, -0.5


def load(path):
    val, trn = {}, {}
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"\s*>>> EVAL step ([\d,]+)\s+val_loss=\S+\s+val_ppl=([\d.]+)", line)
        if m:
            val[int(m.group(1).replace(",", ""))] = float(m.group(2))
        m = re.match(r"step\s+(\d+)/\d+\s+ntp=([\d.]+)", line)
        if m:
            trn[int(m.group(1))] = float(m.group(2))
    return val, trn


(va, ta), (vb, tb) = load(ARM), load(TWIN)
vs = [s for s in sorted(set(va) & set(vb)) if s <= LAST]
vg = [100 * math.log(va[s] / vb[s]) for s in vs]
ts, tg = [], []
for end in range(500, LAST + 1, 500):
    blk = [s for s in range(end - 450, end + 1, 50) if s in ta and s in tb]
    if len(blk) == 10:
        ts.append(end - 225); tg.append(100 * float(np.mean([ta[s] - tb[s] for s in blk])))
win = [g for s, g in zip(vs, vg) if s >= 10000]
print(f"validation gap, steps 10,000 to 15,000: mean {np.mean(win):+.2f}, min {min(win):+.2f}, max {max(win):+.2f}"
      f" ({len(win)} evaluations)")
for lo, hi in ((500, 2500), (3000, 5000), (5500, 9500), (10000, 15000)):
    v = [g for s, g in zip(vs, vg) if lo <= s <= hi]
    t = [100 * (ta[s] - tb[s]) for s in range(lo - 450, hi + 1, 50) if s in ta and s in tb]
    print(f"steps {lo:>6,} to {hi:>6,}: validation {np.mean(v):+.2f} ({len(v)} evaluations)   "
          f"training {np.mean(t):+.2f} ({len(t)} logged steps)")

fig, ax = plt.subplots(figsize=(8.8, 4.6))
ax.axvspan(10, 15, color="#F3F4F6", lw=0)
ax.text(12.5, 3.02, "the rule's window", color=MUTED, fontsize=9.5, ha="center", va="top")
ax.axhline(0, color=MUTED, lw=1)
ax.axhline(BAR, color=MUTED, lw=1, ls=":")
ax.text(0.25, BAR - 0.07, "the bar: 0.5 better than SR2-NC", color=MUTED, fontsize=9.5, va="top")
ax.plot(np.array(ts) / 1000, tg, color=AMBER, lw=2)
ax.plot(np.array(vs) / 1000, vg, color=BLUE, lw=2, marker="o", ms=4.5, mfc=BLUE, mec="white", mew=0.8)
ax.annotate("validation loss,\nat each evaluation", xy=(8.5, vg[vs.index(8500)]), xytext=(5.6, 2.55), color=INK,
            fontsize=10, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("training loss,\nmean of each 500 steps", xy=(ts[7] / 1000, tg[7]), xytext=(7.4, 0.32), color=INK,
            fontsize=10, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set_xlim(0, 15.5); ax.set_ylim(-1.0, 3.1)
ax.set_xlabel("training step (thousands)", color=INK)
ax.set_ylabel("SR2-NC-PFK64's loss above SR2-NC's\n(hundredths of a nat per token)", color=INK)
ax.set_title("64 sources against 16: the gap over the run")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED, labelcolor=INK)
ax.grid(True, which="major", axis="y", color="#E5E7EB", lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "pfk64_paired_gap.png", dpi=150, facecolor="white")
print("wrote", (OUT / "pfk64_paired_gap.png").relative_to(HERE.parent.parent))
