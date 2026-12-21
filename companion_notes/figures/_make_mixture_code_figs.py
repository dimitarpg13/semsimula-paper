"""Figures for mean_field/Why_the_Mixture_Earns_Nothing_on_Code.md (tests SG and KM-C, 2026-12-20).

Generates PNGs into figures/mean_field_kernel/:

  sg_gain.png    -- test SG on FO-b-PM2-CODE: the gain over the twin trained without a pair force, in nats per target,
                    of the routed model and of the mixture, (a) by target group and (b) by the distance to the
                    target's last earlier occurrence (positions 32-511, targets among the sources); error bars are
                    95% intervals from 2,000 bootstrap draws over the 512 windows.
  kc_ladder.png  -- test KM-C against KM-R2: rho, the fraction of the cost of switching the pair force off that a
                    field recovers in place of the routed force in every layer, for the router-free kernel, the
                    three-term fits and the 256 random features with and without the fit through the draw, on
                    F3.1 and FO-b-PMX-K16 (OpenWebText) and FO-b-PM2-CODE (Python code); for the features the bar is
                    the mean over three draws and the dots the draws; error bars one standard error of the
                    substitution cost over windows, divided by the cost of switching the force off; the dashed line
                    is the 0.75 of calls KC1 to KC3.

Numbers are read from selection_gain_fobpm2code.json (debug/selection_gain.py), in the routed code model's results
folder, and from mean_field_kernel/kernel_mean_field_features_<name>.json (debug/kernel_mean_field_features.py).
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent / "notebooks/conservative_arch/scaleup/results"
ROUTED = ("cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_fob_"
          "st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn")
OUT = HERE / "mean_field_kernel"
OUT.mkdir(exist_ok=True)

ROUTED_COL, MIX_COL = "#2563EB", "#D97706"
MODELS = [("F3.1", "f31_owt", "#16A34A"), ("FO-b-PMX-K16", "fobk16_owt", "#7C3AED"),
          ("FO-b-PM2-CODE", "fobpm2code_code", ROUTED_COL)]


def _bars(ax, x, groups, key, col, w, label):
    y = np.array([g[key][0] for g in groups])
    lo = y - np.array([g[key][1] for g in groups]); hi = np.array([g[key][2] for g in groups]) - y
    ax.bar(x, y, w - 0.04, color=col, yerr=[lo, hi], capsize=3, ecolor="#374151", error_kw={"lw": 1}, label=label)


def sg_gain():
    sg = json.loads((RESULTS / ROUTED / "selection_gain_fobpm2code.json").read_text())
    G = sg["groups"]
    by_group = [("first occurrence", "first\noccurrence"), ("repeat (not induction)", "repeat"),
                ("induction", "induction"),
                ("positions 32-511, target among the sources, selected (S)", "selected\n(S)"),
                ("positions 32-511, target among the sources, not selected (U)", "not selected\n(U)"),
                ("positions 32-511, target not among the sources", "not among\nthe sources")]
    bins = [k for k in G if k.startswith("S and U, distance")]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.0, 1.0]})
    for ax, keys, title in ((axes[0], by_group, "(a) by target group"),
                            (axes[1], [(k, k.replace("S and U, distance ", "").replace("-", "–")) for k in bins],
                             "(b) by distance to the last earlier occurrence")):
        groups = [G[k] for k, _ in keys]
        x = np.arange(len(keys)); w = 0.38
        _bars(ax, x - w / 2, groups, "gain", ROUTED_COL, w, "routed force")
        _bars(ax, x + w / 2, groups, "gain_mix", MIX_COL, w, "mixture")
        for xi, g in zip(x, groups):
            ax.text(xi, -0.0305, f"{100 * g['share']:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#374151")
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(x, [lab for _, lab in keys], fontsize=9)
        ax.set_ylim(-0.031, 0.093)
        ax.set_title(title, fontsize=11)
        ax.grid(True, axis="y", color="#E5E7EB", lw=0.6); ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("gain over the twin without a pair force\n(nats per target)")
    axes[1].set_xlabel("distance in tokens (positions 32–511, target among the sources)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    axes[0].text(-0.45, -0.027, "share of targets:", ha="left", va="bottom", fontsize=8.5, color="#374151")
    fig.suptitle("Test SG on FO-b-PM2-CODE: where the routed force's gain lies (512 windows, 95% intervals)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "sg_gain.png"); plt.close(fig)


LADDER = [("kernel_t", "kernel\n(no router)"), ("forceM_t", "three terms,\nforce fit"),
          ("capM_t", "three terms,\ncapped fit"), ("rff_256", "256\nfeatures"),
          ("rffit_256", "256 features,\nfitted through")]


def kc_ladder():
    KF = {n: json.loads((RESULTS / "mean_field_kernel" / f"kernel_mean_field_features_{s}.json").read_text())
          for n, s, _ in MODELS}
    fig, ax = plt.subplots(figsize=(11.6, 5.4))
    x = np.arange(len(LADDER)); w = 0.27
    for k, (name, _, col) in enumerate(MODELS):
        sub, c_off = KF[name]["substitution"], KF[name]["off"]["all"][0]
        for xi, (v, _) in zip(x + (k - 1) * w, LADDER):
            if v in sub:
                ys = [sub[v]["rho"]["all"]]; y = ys[0]; e = sub[v]["cost"]["all"][1] / c_off; alpha = 1.0
            else:
                draws = [sub[f"{v}_{sd}"] for sd in range(KF[name]["seeds"])]
                ys = [d["rho"]["all"] for d in draws]; y = float(np.mean(ys))
                e = float(np.mean([d["cost"]["all"][1] for d in draws])) / c_off; alpha = 0.55
            ax.bar(xi, y, w - 0.03, color=col, alpha=alpha, yerr=e, capsize=3, ecolor="#374151", error_kw={"lw": 1})
            if len(ys) > 1:
                ax.scatter([xi] * len(ys), ys, s=18, color=col, edgecolor="white", linewidth=1.0, zorder=3)
            top = max(y + e, max(ys)) + 0.04 if y >= 0 else min(y - e, min(ys)) - 0.04
            ax.text(xi, top, f"{y:.2f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=8)
    ax.legend(handles=[Patch(color=c, label=n) for n, _, c in MODELS], loc="lower left", frameon=False, fontsize=9)
    ax.axhline(1.0, color="black", lw=1)
    ax.text(len(LADDER) - 0.5, 1.0, "the trained\nrouted force", ha="left", va="center", fontsize=9)
    ax.axhline(0.75, color="#6B7280", lw=0.9, ls="--")
    ax.text(len(LADDER) - 0.5, 0.72, "0.75, the bar\nof KC1 to KC3", ha="left", va="top", fontsize=9, color="#374151")
    ax.axhline(0.0, color="#6B7280", lw=0.8)
    ax.text(len(LADDER) - 0.5, 0.0, "the pair force\nswitched off", ha="left", va="center", fontsize=9, color="#374151")
    ax.set_xlim(-0.55, len(LADDER) + 0.55)
    ax.set_xticks(x, [lab for _, lab in LADDER], fontsize=9)
    ax.set_ylabel("fraction of the switch-off cost recovered")
    ax.set_ylim(-0.75, 1.75)
    ax.set_title("KM-C against KM-R2: fields in place of the routed pair force, every layer (64 windows of 512 tokens)",
                 fontsize=11)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "kc_ladder.png"); plt.close(fig)


if __name__ == "__main__":
    sg_gain(); kc_ladder()
    print("wrote sg_gain.png, kc_ladder.png")
