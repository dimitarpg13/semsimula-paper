"""Figure for pair_force_without_content/09_SR2_NP_NC_XF_Results.md (2026-12-29).

Generates figures/pair_force_without_content/xf_paired_gap.png: how far SR2-NP-NC-XF (moving-average channels,
the exchange field in the pair slot) is from SR2-NP (content-addressed channels, no pair force) over the run, in
hundredths of a nat per token.

  validation: 100 times the difference of the validation losses at every evaluation step (the two models are
              evaluated on the same windows);
  training:   100 times the difference of the logged training losses (the two models see the same batches),
              averaged over the logged steps of each block of 1,000 steps.

Numbers are read from SR2-NP-NC-XF's printed training log and SR2-NP's training_log.jsonl in
notebooks/conservative_arch/scaleup/results/. Steps and losses only.
"""

import json
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "notebooks/conservative_arch/scaleup/results"
OUT = HERE / "pair_force_without_content"
HEAD = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_"
TAIL = "L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_"
ARM = RES / f"{HEAD}xinc_rglive_xilive_rfqk_rfclip0p3_sr2_{TAIL}attnpot" / "L2_SR2-NP-NC-XF_0.5B_OWT_32500steps_output.txt"
REF = RES / f"{HEAD}xilive_sr2_{TAIL}noattn" / "training_log.jsonl"

INK, MUTED = "#1F2937", "#6B7280"
BLUE, AMBER = "#2563EB", "#D97706"                      # validation, training (the pair of pfk64_paired_gap.png)
WARM, STABLE, LAST = 1625, 21125, 32500

va, ta = {}, {}
for line in ARM.read_text(errors="replace").splitlines():
    m = re.match(r"\s*>>> EVAL step ([\d,]+)\s+val_loss=([\d.]+)", line)
    if m:
        va[int(m.group(1).replace(",", ""))] = float(m.group(2))
    m = re.match(r"step\s+(\d+)/\d+\s+ntp=([\d.]+)", line)
    if m:
        ta[int(m.group(1))] = float(m.group(2))
vb, tb = {}, {}
for line in REF.read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        if r.get("val_loss") is not None:
            vb[r["step"]] = r["val_loss"]
        elif r.get("train_loss") is not None:
            tb[r["step"]] = r["train_loss"]

vs = sorted(set(va) & set(vb))
assert vs == sorted(va) == sorted(vb) and len(vs) == 65, len(vs)
vg = [100 * (va[s] - vb[s]) for s in vs]
ts, tg = [], []
for end in range(1000, LAST + 1, 1000):
    blk = [s for s in range(end - 950, end + 1, 50) if s in ta and s in tb]
    if len(blk) == 20:
        ts.append(end - 475); tg.append(100 * float(np.mean([ta[s] - tb[s] for s in blk])))
for name, lo, hi in (("warm-up", 0, WARM), ("constant rate", WARM, STABLE), ("decay", STABLE, LAST),
                     ("2,000 to 10,000", 1999, 10000), ("10,500 to 21,000", 10000, STABLE),
                     ("21,500 to 26,000", STABLE, 26000), ("26,500 to 30,000", 26000, 30000),
                     ("30,500 to 32,500", 30000, LAST)):
    v = [g for s, g in zip(vs, vg) if lo < s <= hi]
    print(f"{name:>18}: validation {np.mean(v):+.2f} ({len(v)} evaluations)")
last3 = [s for s in vs if s >= 31500]
print(f"settled: arm {np.mean([np.exp(va[s]) for s in last3]):.2f}, SR2-NP {np.mean([np.exp(vb[s]) for s in last3]):.2f}, "
      f"gap {np.mean([vg[vs.index(s)] for s in last3]):+.2f}; ahead at {sum(g < 0 for g in vg)} of {len(vg)} evaluations; "
      f"largest lead {min(vg):+.2f} at step {vs[int(np.argmin(vg))]:,}; training, last block {tg[-1]:+.2f}")

fig, ax = plt.subplots(figsize=(8.8, 4.6))
ax.axvspan(0, WARM / 1000, color="#F3F4F6", lw=0)
ax.axvspan(STABLE / 1000, LAST / 1000, color="#F3F4F6", lw=0)
for x, label in ((0.5 * (WARM + STABLE) / 1000, "constant learning rate"), (0.5 * (STABLE + LAST) / 1000, "decay")):
    ax.text(x, 2.6, label, color=MUTED, fontsize=9.5, ha="center", va="top")
ax.axhline(0, color=MUTED, lw=1)
ax.plot(np.array(ts) / 1000, tg, color=AMBER, lw=2)
ax.plot(np.array(vs) / 1000, vg, color=BLUE, lw=2, marker="o", ms=4, mfc=BLUE, mec="white", mew=0.8)
ax.annotate("validation loss,\nat each evaluation", xy=(6.5, vg[vs.index(6500)]), xytext=(11.5, -14.2), color=INK,
            fontsize=10, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("training loss,\nmean of each 1,000 steps", xy=(ts[13] / 1000, tg[13]), xytext=(18.5, -9.0), color=INK,
            fontsize=10, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.text(3.0, 0.35, "above the line: SR2-NP ahead", color=MUTED, fontsize=9.5, va="bottom")
ax.text(27.0, -2.4, "below: the arm ahead", color=MUTED, fontsize=9.5, va="top", ha="center")
ax.set_xlim(0, 33); ax.set_ylim(-17, 3)
ax.set_xlabel("training step (thousands)", color=INK)
ax.set_ylabel("SR2-NP-NC-XF's loss less SR2-NP's\n(hundredths of a nat per token)", color=INK)
ax.set_title("The exchange field against the content term: the gap over the run")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED, labelcolor=INK)
ax.grid(True, which="major", axis="y", color="#E5E7EB", lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "xf_paired_gap.png", dpi=150, facecolor="white")
print("wrote", (OUT / "xf_paired_gap.png").relative_to(HERE.parent.parent))
