"""Figures for training_instabilities/Creation_Readout_Underflow_and_the_NaN_at_Step_59034.md.

  cru_readout_at_t0.png        the readout at t = 0 as a fraction of the exact value v_0, against the first score,
                               for the single shift and the per-row shift, computed in float32
  cru_query_norm_by_layer.png  the smallest query norm per layer on the step-59,034 replay, before and after the fix
  cru_backward_by_layer.png    the largest finite gradient per layer in the backward of the replay: into the query
                               before its normalisation, and at the weighted values of the readout

Data: notebooks/conservative_arch/scaleup/results/<2B trunk tag>/nan_replay_step59034/
(creation_readout_diag.json, creation_readout_fix_test.json). CPU, seconds.

Usage:
    python _make_creation_readout_underflow_figs.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
GREEN, BLUE, RED, PURPLE, GREY, ORANGE = "#22C55E", "#3B82F6", "#EF4444", "#8B5CF6", "#9CA3AF", "#F59E0B"
INK, MUTED = "#1F2937", "#6B7280"

HERE = Path(__file__).resolve().parent
OUT = HERE / "creation_readout_underflow"
OUT.mkdir(exist_ok=True)
TAG = ("cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_"
       "L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn")
RES = HERE.parent.parent / "notebooks" / "conservative_arch" / "scaleup" / "results" / TAG / "nan_replay_step59034"
F32_MAX = float(np.finfo(np.float32).max)


def readout_t0(s0, shift):
    """a_0 / v_0 in float32, op for op as the readout computes it at t = 0."""
    e = np.exp(np.float32(s0) - np.float32(shift), dtype=np.float32)
    z = np.maximum(e, np.float32(1e-30))
    return e / z


def fig_readout_at_t0():
    s0 = np.linspace(-100.0, 40.0, 1401).astype(np.float32)
    single = np.array([readout_t0(s, 40.0) for s in s0])
    thresh = 40.0 + np.log(1e-30)
    perrow = np.array([readout_t0(s, 40.0 if s - 40.0 >= np.log(1e-30) else -35.0) for s in s0])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.semilogy(s0, np.where(single > 0, single, np.nan), color=RED, lw=2, label="single shift 40")
    ax.semilogy(s0, perrow, color=GREEN, lw=2, ls="--", label="per-row shift")
    ax.axvline(thresh, color=MUTED, lw=1, ls=":")
    ax.text(thresh + 1.5, 1e-20, f"threshold {thresh:.2f}", color=MUTED, fontsize=9)
    zero_at = float(s0[np.argmax(single > 0)])
    ax.axvspan(-100, zero_at, color=GREY, alpha=0.18)
    ax.text(-98, 1e-36, "exactly 0 in float32", color=INK, fontsize=9)
    ax.set_xlim(-100, 40)
    ax.set_ylim(1e-40, 10)
    ax.set_xlabel("first score of the row")
    ax.set_ylabel("readout at t = 0 / exact value")
    ax.set_title("The readout at the first position")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "cru_readout_at_t0.png")
    plt.close(fig)
    return thresh, zero_at


def fig_query_norm():
    rep = json.load(open(RES / "creation_readout_fix_test.json"))
    names = {(0, 3): ("NaN sequence (mb 0, seq 3)", RED, "s"), (0, 0): ("control (mb 0, seq 0)", BLUE, "^"),
             (1, 0): ("control (mb 1, seq 0)", PURPLE, "v")}
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    layers = np.arange(8)
    for r in rep:
        label, c, m = names[(r["mb"], r["i"])]
        ax.semilogy(layers, r["original"]["Q_norm_min_per_layer"], color=c, lw=2, marker="o", label=f"{label}, before")
        ax.semilogy(layers, r["rowshift"]["Q_norm_min_per_layer"], color=c, lw=1.0, ls="--", marker=m, ms=6,
                    mfc="none", label=f"{label}, after")
    ax.axhline(1e-12, color=MUTED, lw=1, ls=":")
    ax.text(0.1, 2e-12, "normalisation floor 1e-12", color=MUTED, fontsize=9)
    ax.set_xlabel("layer")
    ax.set_ylabel("smallest query norm")
    ax.set_title("Query norms collapse before the fix")
    ax.set_ylim(1e-17, 1e3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "cru_query_norm_by_layer.png")
    plt.close(fig)


def fig_backward():
    rep = {(s["mb"], s["i"]): s for s in json.load(open(RES / "creation_readout_diag.json"))}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for (key, label, c) in (((0, 3), "NaN sequence", RED), ((0, 0), "control", BLUE)):
        s = rep[key]
        for ax, src, field in ((axes[0], s["qk"], "g_Q_before_norm"), (axes[1], s["calls"], "g_weighted_V")):
            vals, nan_layers = [], []
            for k, rec in enumerate(src):
                g = rec.get(field) or {}
                v = g.get("absmax_finite")
                vals.append(v if v else np.nan)
                if g.get("n_nan", 0) > 0:
                    nan_layers.append(k)
            ax.semilogy(range(8), vals, color=c, lw=2, marker="o", label=label)
            if nan_layers:
                ax.scatter(nan_layers, [1e-12] * len(nan_layers), marker="x", color=c, s=50, zorder=5,
                           label=f"{label}: NaN present")
    axes[0].set_title("Gradient into the query, before normalisation")
    axes[1].set_title("Gradient at the readout's weighted values")
    axes[1].axhline(F32_MAX, color=MUTED, lw=1, ls=":")
    axes[1].text(0.1, F32_MAX * 3, "float32 maximum", color=MUTED, fontsize=9)
    for ax in axes:
        ax.set_xlabel("layer")
        ax.set_ylabel("largest finite |gradient|")
        ax.legend(loc="center left", frameon=False, fontsize=8)
    axes[1].set_ylim(1e-13, 1e41)
    fig.tight_layout()
    fig.savefig(OUT / "cru_backward_by_layer.png")
    plt.close(fig)


if __name__ == "__main__":
    t, z = fig_readout_at_t0()
    print(f"threshold {t:.3f}; single-shift readout at t = 0 is exactly 0 below s0 = {z:.2f}")
    fig_query_norm()
    fig_backward()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
