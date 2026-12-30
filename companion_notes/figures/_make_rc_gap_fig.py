"""Figure for pair_force_without_content/10_SR2_NP_NC_RC_Results.md (2026-12-30).

Generates figures/pair_force_without_content/rc_paired_gap.png: how far SR2-NP-NC-RC (moving-average channels, the
register path's read switched on) is from SR2-NP (content-addressed channels) and from SR2-NP-NC-XF (moving-average
channels, the exchange field) over the run, in hundredths of a nat per token: 100 times the difference of the
validation losses at every evaluation step. The three models are evaluated on the same windows at the same steps.

Also prints the numbers of the note's section 2: the gaps by phase, the settled levels, and the gap of the logged
training losses (the three models see the same batches), averaged over each block of 1,000 steps.

Numbers are read from the training_log.jsonl of SR2-NP-NC-RC and of SR2-NP and from SR2-NP-NC-XF's printed training
log, in notebooks/conservative_arch/scaleup/results/. Steps and losses only.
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
HEAD = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_"
TAIL = "L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_"
ARM = RES / f"{HEAD}nophi_xinc_xilive_sr2_{TAIL}noattn" / "training_log.jsonl"
REF = RES / f"{HEAD}norc_nophi_xilive_sr2_{TAIL}noattn" / "training_log.jsonl"
XF = RES / f"{HEAD}norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_{TAIL}attnpot" / "L2_SR2-NP-NC-XF_0.5B_OWT_32500steps_output.txt"

INK, MUTED = "#1F2937", "#6B7280"
BLUE, AMBER = "#2563EB", "#D97706"                      # against SR2-NP, against SR2-NP-NC-XF (validated pair)
WARM, STABLE, LAST, READ_WARM = 1625, 21125, 32500, 4000


def from_jsonl(path):
    v, t = {}, {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("val_loss") is not None:
                v[r["step"]] = r["val_loss"]
            elif r.get("train_loss") is not None:
                t[r["step"]] = r["train_loss"]
    return v, t


def from_log(path):
    v, t = {}, {}
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"\s*>>> EVAL step ([\d,]+)\s+val_loss=([\d.]+)", line)
        if m:
            v[int(m.group(1).replace(",", ""))] = float(m.group(2))
        m = re.match(r"step\s+(\d+)/\d+\s+ntp=([\d.]+)", line)
        if m:
            t[int(m.group(1))] = float(m.group(2))
    return v, t


va, ta = from_jsonl(ARM)
vb, tb = from_jsonl(REF)
vx, tx = from_log(XF)
vs = sorted(va)
assert vs == sorted(vb) == sorted(vx) and len(vs) == 65, (len(va), len(vb), len(vx))
gb = [100 * (va[s] - vb[s]) for s in vs]
gx = [100 * (va[s] - vx[s]) for s in vs]

PHASES = (("500 to 1,500", 0, 1500), ("2,000 to 4,000", 1500, 4000), ("4,500 to 10,000", 4000, 10000),
          ("10,500 to 21,000", 10000, 21000), ("21,500 to 26,000", 21000, 26000), ("26,500 to 30,000", 26000, 30000),
          ("30,500 to 32,500", 30000, LAST))
for name, lo, hi in PHASES:
    i = [k for k, s in enumerate(vs) if lo < s <= hi]
    print(f"{name:>18}: {len(i):2d} evaluations; against SR2-NP {np.mean([gb[k] for k in i]) / 100:+.3f}, "
          f"against SR2-NP-NC-XF {np.mean([gx[k] for k in i]) / 100:+.3f} nats")
last3 = [s for s in vs if s >= 31500]
for label, v in (("SR2-NP-NC-RC", va), ("SR2-NP", vb), ("SR2-NP-NC-XF", vx)):
    print(f"{label:>14}: last three {', '.join(f'{np.exp(v[s]):.2f}' for s in last3)}; settled "
          f"{np.mean([np.exp(v[s]) for s in last3]):.2f}; best {min(np.exp(x) for x in v.values()):.2f} at step "
          f"{min(v, key=v.get):,}")
for label, g in (("SR2-NP", gb), ("SR2-NP-NC-XF", gx)):
    ahead = [s for s, x in zip(vs, g) if x < 0]
    print(f"against {label}: ahead at {len(ahead)} of {len(g)} evaluations"
          + (f" (steps {min(ahead):,} to {max(ahead):,})" if ahead else "")
          + f"; largest lead {min(g) / 100:+.3f} at step {vs[int(np.argmin(g))]:,}; settled gap "
          f"{np.mean([g[vs.index(s)] for s in last3]) / 100:+.4f}; last 13 evaluations: mean {np.mean(g[-13:]) / 100:+.4f}, "
          f"sd {np.std(g[-13:], ddof=1) / 100:.4f}")
for label, t in (("SR2-NP", tb), ("SR2-NP-NC-XF", tx)):
    out = []
    for end in range(1000, LAST + 1, 1000):
        blk = [s for s in range(end - 950, end + 1, 50) if s in ta and s in t]
        if len(blk) == 20:
            out.append((end, float(np.mean([ta[s] - t[s] for s in blk]))))
    print(f"training loss against {label}, mean of each 1,000 steps: "
          + ", ".join(f"{e // 1000}k {g:+.3f}" for e, g in out if e in (2000, 4000, 8000, 10000, 12000, 16000, 20000, 24000, 28000, 32000))
          + f"; first block above zero ends at step {next((e for e, g in out if g > 0 and e > 2000), None)}")

fig, ax = plt.subplots(figsize=(8.8, 4.6))
ax.axvspan(0, WARM / 1000, color="#F3F4F6", lw=0)
ax.axvspan(STABLE / 1000, LAST / 1000, color="#F3F4F6", lw=0)
for x, label in ((0.5 * (WARM + STABLE) / 1000, "constant learning rate"), (0.5 * (STABLE + LAST) / 1000, "decay")):
    ax.text(x, 13.4, label, color=MUTED, fontsize=9.5, ha="center", va="top")
ax.axhline(0, color=MUTED, lw=1)
ax.axvline(READ_WARM / 1000, color=MUTED, lw=0.8, ls=(0, (3, 3)))
ax.text(READ_WARM / 1000 + 0.25, -5.6, "the read\nfully open", color=MUTED, fontsize=9.5, va="bottom")
x = np.array(vs) / 1000
ax.plot(x, gx, color=AMBER, lw=2, marker="o", ms=4, mfc=AMBER, mec="white", mew=0.8)
ax.plot(x, gb, color=BLUE, lw=2, marker="o", ms=4, mfc=BLUE, mec="white", mew=0.8)
ax.annotate("against SR2-NP-NC-XF\n(the exchange field)", xy=(9.0, gx[vs.index(9000)]), xytext=(10.6, 7.0), color=INK,
            fontsize=10, ha="center", va="top", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("against SR2-NP\n(the content term)", xy=(15.0, gb[vs.index(15000)]), xytext=(17.6, -2.2), color=INK,
            fontsize=10, ha="center", va="top", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.text(27.0, 0.45, "above the line: the other model ahead", color=MUTED, fontsize=9.5, va="bottom", ha="center")
ax.set_xlim(0, 33); ax.set_ylim(-6, 14); ax.set_yticks(range(-5, 15, 5))
ax.set_xlabel("training step (thousands)", color=INK)
ax.set_ylabel("SR2-NP-NC-RC's validation loss less the other's\n(hundredths of a nat per token)", color=INK)
ax.set_title("SR2-NP-NC-RC against SR2-NP and SR2-NP-NC-XF: the gap over the run")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED, labelcolor=INK)
ax.grid(True, which="major", axis="y", color="#E5E7EB", lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "rc_paired_gap.png", dpi=150, facecolor="white")
print("wrote", (OUT / "rc_paired_gap.png").relative_to(HERE.parent.parent))
