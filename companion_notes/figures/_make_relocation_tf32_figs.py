"""Figures for causal_auditing/Relocation_Probe_False_Alarm_from_TF32.md.

  rt_tau_over_training.png   |tau| of every relocation audit of the SR2-NP-L8-2B trunk to step 90,000: the GPU audits
                             with TF32 matmuls (steps 5,000 to 85,000), the first GPU audit with TF32 off (90,000) and
                             the CPU reruns of the 88,843 checkpoint in float32 and float64, against the threshold
  rt_rows_by_dtype.png       the 64 rows of the CPU reruns: |honest - standard| per row, NLL and largest logit
                             difference, float32 against float64

Data: notebooks/conservative_arch/scaleup/results/<2B trunk tag>/ (scaf_leak_monitor.jsonl, scaf_step90000_tf32_off.json,
scaf_relocation_dtype_step88843/relocation_rows_float{32,64}.json and relocation_summary_float{32,64}.json). CPU, seconds.

Usage:
    python _make_relocation_tf32_figs.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
GREEN, BLUE, RED, PURPLE, GREY, ORANGE = "#22C55E", "#3B82F6", "#EF4444", "#8B5CF6", "#9CA3AF", "#F59E0B"
INK, MUTED = "#1F2937", "#6B7280"

HERE = Path(__file__).resolve().parent
OUT = HERE / "relocation_tf32"
OUT.mkdir(exist_ok=True)
TAG = ("cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_"
       "L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn")
RES = HERE.parent.parent / "notebooks" / "conservative_arch" / "scaleup" / "results" / TAG
DT = RES / "scaf_relocation_dtype_step88843"
THRESH = 1e-3
ULP_NLL = float(np.spacing(np.float32(3.9)))       # float32 spacing of a mean NLL in [2, 4)


def fig_tau():
    recs = [json.loads(l) for l in open(RES / "scaf_leak_monitor.jsonl") if l.strip()]
    seen = {}
    for r in recs:                                  # 35,000 was audited twice (end of session 1, start of session 2)
        seen.setdefault(r["step"], []).append(r["tau_leak"])
    steps = np.array(sorted(seen))
    taus = np.array([np.mean(seen[s]) for s in steps])
    off = json.load(open(RES / "scaf_step90000_tf32_off.json"))
    cpu = {d: json.load(open(DT / f"relocation_summary_{d}.json")) for d in ("float32", "float64")}

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    neg, pos = taus < 0, taus >= 0
    ax.semilogy(steps / 1e3, np.abs(taus), color=GREY, lw=1, zorder=1)
    ax.scatter(steps[neg] / 1e3, np.abs(taus[neg]), color=RED, s=36, zorder=3, label="GPU, TF32 on, tau < 0")
    ax.scatter(steps[pos] / 1e3, np.abs(taus[pos]), facecolor="white", edgecolor=RED, s=36, lw=1.5, zorder=3,
               label="GPU, TF32 on, tau > 0")
    ax.scatter([off["step"] / 1e3], [abs(off["tau_leak"])], marker="D", color=GREEN, s=50, zorder=4,
               label="GPU, TF32 off (90,000), tau < 0")
    ax.scatter([88.843], [abs(cpu["float32"]["tau_leak"])], marker="^", facecolor="white", edgecolor=BLUE, s=60, lw=1.5,
               zorder=4, label="CPU float32 (88,843), tau > 0")
    ax.scatter([88.843], [abs(cpu["float64"]["tau_leak"])], marker="v", color=PURPLE, s=60, zorder=4,
               label="CPU float64 (88,843), tau < 0")
    ax.axhline(THRESH, color=INK, lw=1.2, ls="--")
    ax.text(1, THRESH * 1.5, "threshold 1e-3", color=INK, fontsize=9)
    ax.axhline(ULP_NLL, color=MUTED, lw=1, ls=":")
    ax.text(1, ULP_NLL * 1.5, "one float32 step of a mean NLL near 3.9", color=MUTED, fontsize=9)
    ax.set_xlabel("training step (thousands)")
    ax.set_ylabel("|tau| (nats)")
    ax.set_title("The relocation gap of the SR2-NP-L8-2B trunk")
    ax.set_xlim(0, 95)
    ax.set_ylim(1e-16, 1e-1)
    ax.legend(loc="center left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "rt_tau_over_training.png")
    plt.close(fig)
    return steps, taus


def fig_rows():
    rows = {d: json.load(open(DT / f"relocation_rows_{d}.json")) for d in ("float32", "float64")}
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for ax, field, title in ((axes[0], "gap", "|NLL honest - NLL standard| per row"),
                             (axes[1], "max_abs_logit_diff", "largest |logit difference| per row")):
        for k, (d, c) in enumerate((("float32", BLUE), ("float64", PURPLE))):
            v = np.abs(np.array([r[field] for r in rows[d]]))
            v = np.where(v > 0, v, np.nan)
            y = np.full(v.shape, k) + np.random.default_rng(k).uniform(-0.15, 0.15, v.shape)
            ax.scatter(v, y, s=14, color=c, alpha=0.7)
        ax.set_xscale("log")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["float32", "float64"])
        ax.set_ylim(-0.6, 1.6)
        ax.set_title(title)
        ax.set_xlabel("nats" if field == "gap" else "logit units")
    fig.tight_layout()
    fig.savefig(OUT / "rt_rows_by_dtype.png")
    plt.close(fig)
    z32 = sum(1 for r in rows["float32"] if r["gap"] == 0.0)
    z64 = sum(1 for r in rows["float64"] if r["gap"] == 0.0)
    return z32, z64


if __name__ == "__main__":
    steps, taus = fig_tau()
    print(f"{len(steps)} audited steps; tau < 0 at {int((taus < 0).sum())}; |tau| max {np.abs(taus).max():.3e}; "
          f"float32 spacing near 3.9: {ULP_NLL:.3e}")
    z32, z64 = fig_rows()
    print(f"rows with an exactly zero gap: float32 {z32}/64, float64 {z64}/64 (not drawn on the log axis)")
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
