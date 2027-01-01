"""Figure for pair_force_without_content/13_SR2_NP_NC_XF_L8_Results.md (2026-12-31).

Generates figures/pair_force_without_content/xf_l8_paired_gap.png: how far the model with moving-average channels
and the exchange field is from the model with content-addressed channels over the run, at eight layers
(SR2-NP-NC-XF-L8 against SR2-NP-L8) and at two layers (SR2-NP-NC-XF against SR2-NP), in hundredths of a nat per
token: 100 times the difference of the validation losses at every evaluation step. Each pair is evaluated on the
same windows at the same steps.

Also prints the numbers the note quotes: the gap by phase, the settled levels, the gain from depth of each family,
the training-loss gap on the shared batches, and the gradient norm of the two eight-layer runs.

Numbers are read from the training_log.jsonl of the two eight-layer runs and of SR2-NP, and from SR2-NP-NC-XF's
printed training log, in notebooks/conservative_arch/scaleup/results/. Steps, losses and gradient norms only.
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
MID = "_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_"
XF = "xinc_rglive_xilive_rfqk_rfclip0p3_sr2_"
ARM8 = RES / f"{HEAD}{XF}L8probe{MID}lr0p0012_attnpot" / "training_log.jsonl"
REF8 = RES / f"{HEAD}xilive_sr2_L8probe{MID}lr0p0012_noattn" / "training_log.jsonl"
ARM2 = RES / f"{HEAD}{XF}L2probe{MID}idt4_lr0p0012_attnpot" / "L2_SR2-NP-NC-XF_0.5B_OWT_32500steps_output.txt"
REF2 = RES / f"{HEAD}xilive_sr2_L2probe{MID}idt4_lr0p0012_noattn" / "training_log.jsonl"

INK, MUTED = "#1F2937", "#6B7280"
BLUE = "#2563EB"                                        # the eight-layer pair, the subject; the two-layer pair is grey
WARM, STABLE, LAST = 1625, 21125, 32500


def jsonl(path):
    """Validation loss, training loss and gradient norm by step. A step logged twice (a resumed run) keeps its last record."""
    v, t, g = {}, {}, {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("val_loss") is not None:
            v[r["step"]] = r["val_loss"]
        elif r.get("train_loss") is not None:
            t[r["step"]] = r["train_loss"]
            if r.get("grad_norm") is not None:
                g[r["step"]] = r["grad_norm"]
    return v, t, g


def printed(path):
    v, t = {}, {}
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"\s*>>> EVAL step ([\d,]+)\s+val_loss=([\d.]+)", line)
        if m:
            v[int(m.group(1).replace(",", ""))] = float(m.group(2))
        m = re.match(r"step\s+(\d+)/\d+\s+ntp=([\d.]+)", line)
        if m:
            t[int(m.group(1))] = float(m.group(2))
    return v, t


va8, ta8, ga8 = jsonl(ARM8)
vb8, tb8, gb8 = jsonl(REF8)
va2, ta2 = printed(ARM2)
vb2, tb2, _ = jsonl(REF2)
vs = sorted(va8)
assert vs == sorted(vb8) == sorted(va2) == sorted(vb2) and len(vs) == 65, (len(va8), len(vb8), len(va2), len(vb2))
g8 = np.array([va8[s] - vb8[s] for s in vs])
g2 = np.array([va2[s] - vb2[s] for s in vs])
sv = np.array(vs)

print("paired gap on validation, nats (eight layers | two layers):")
for name, lo, hi in (("warm-up", 0, WARM), ("constant rate", WARM, STABLE), ("decay", STABLE, LAST),
                     ("2,000 to 10,000", 1999, 10000), ("10,500 to 21,000", 10000, STABLE)):
    k = (sv > lo) & (sv <= hi)
    print(f"  {name:>18}: {g8[k].mean():+.4f} | {g2[k].mean():+.4f}   ({int(k.sum())} evaluations)")
last3 = sv >= 31500
ppl = lambda v: float(np.mean([np.exp(v[s]) for s in sv[last3]]))
pa8, pb8, pa2, pb2 = ppl(va8), ppl(vb8), ppl(va2), ppl(vb2)
print(f"settled: XF-L8 {pa8:.4f}, SR2-NP-L8 {pb8:.4f}, gap {np.log(pa8 / pb8):+.5f} nats, ratio {pa8 / pb8:.4f}; "
      f"two layers {pa2:.2f} against {pb2:.2f}, gap {np.log(pa2 / pb2):+.5f}")
print(f"gain from depth, settled: field model {np.log(pa2 / pa8):.4f} nats, content-addressed model {np.log(pb2 / pb8):.4f}")
print(f"eight layers: ahead at {int((g8 < 0).sum())} of {len(g8)} evaluations (steps {[int(s) for s in sv[g8 < 0]]}); "
      f"largest gap {g8.max():+.4f} at step {int(sv[g8.argmax()]):,}; at step 32,500 {g8[-1]:+.4f}")
pre = (sv >= 19000) & (sv <= 21000)
for name, v in (("XF-L8", va8), ("SR2-NP-L8", vb8), ("XF, two layers", va2), ("SR2-NP, two layers", vb2)):
    print(f"  gain of the decay, {name}: {np.mean([v[s] for s in sv[pre]]) - np.log(ppl(v)):.4f} nats")
print("training-loss gap on the shared batches, eight layers, nats:")
for name, lo, hi in (("warm-up", 0, WARM), ("constant rate", WARM, STABLE), ("decay", STABLE, LAST)):
    d = [ta8[s] - tb8[s] for s in ta8 if s in tb8 and lo < s <= hi]
    print(f"  {name:>18}: {np.mean(d):+.4f}   ({len(d)} logged steps)")
for name, g in (("XF-L8", ga8), ("SR2-NP-L8", gb8)):
    x = np.array([g[s] for s in sorted(g)])
    print(f"  gradient norm before clipping, {name}: above 1.0 at {int((x > 1.0).sum())} of {len(x)} logged steps, "
          f"median {np.median(x):.3f}, largest {x.max():.3f}")

fig, ax = plt.subplots(figsize=(8.8, 4.8))
ax.axvspan(0, WARM / 1000, color="#F3F4F6", lw=0)
ax.axvspan(STABLE / 1000, LAST / 1000, color="#F3F4F6", lw=0)
for x, label in ((0.5 * (WARM + STABLE) / 1000, "constant learning rate"), (0.5 * (STABLE + LAST) / 1000, "decay")):
    ax.text(x, 16.3, label, color=MUTED, fontsize=9.5, ha="center", va="top")
ax.axhline(0, color=MUTED, lw=1)
ax.plot(sv / 1000, 100 * g2, color=MUTED, lw=2, marker="o", ms=4, mfc=MUTED, mec="white", mew=0.8)
ax.plot(sv / 1000, 100 * g8, color=BLUE, lw=2, marker="o", ms=4, mfc=BLUE, mec="white", mew=0.8)
ax.text(12.0, 14.6, "eight layers", color=INK, fontsize=10.5, ha="center", va="top", fontweight="bold")
ax.text(18.0, -6.2, "two layers", color=INK, fontsize=10.5, ha="center", va="top", fontweight="bold")
ax.text(32.7, 100 * g8[-1], f"{100 * g8[-1]:+.1f}", color=INK, fontsize=9.5, va="center")
ax.text(32.7, 100 * g2[-1] - 0.6, f"{100 * g2[-1]:+.1f}", color=INK, fontsize=9.5, va="center")
ax.text(26.8, 3.0, "above the line: the content-addressed model ahead", color=MUTED, fontsize=9, va="bottom", ha="center")
ax.text(26.8, -3.2, "below: the field model ahead", color=MUTED, fontsize=9, va="top", ha="center")
ax.set_xlim(0, 35); ax.set_ylim(-17, 17)
ax.set_xlabel("training step (thousands)", color=INK)
ax.set_ylabel("field model's validation loss less the\ncontent-addressed model's (hundredths of a nat)", color=INK)
ax.set_title("Moving averages with the exchange field against content-addressed channels")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED, labelcolor=INK)
ax.grid(True, which="major", axis="y", color="#E5E7EB", lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "xf_l8_paired_gap.png", dpi=150, facecolor="white")
print("wrote", (OUT / "xf_l8_paired_gap.png").relative_to(HERE.parent.parent))
