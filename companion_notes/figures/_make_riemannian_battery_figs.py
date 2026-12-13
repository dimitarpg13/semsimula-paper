"""Figures for riemannian/The_Diagnostic_Battery_Read_Again.md (2026-12-12): Arms 2 and 5 of the June Riemannian
diagnostic battery, read again on the same three TinyStories checkpoints and batches.

Read from notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/recheck/
riemannian_battery_recheck.json, written by scaleup/debug/riemannian_battery_recheck.py. Writes into
figures/riemannian_battery/:
  arm2_layer_time.png  left: token-mean cosine between the observed second difference of the hidden states and each
                       prediction; middle: magnitude compliance, 1 - mean |a - p|^2 / mean |a|^2, of the same
                       predictions; right: the share of the observed second difference that the model's own layer-time
                       step equation leaves out, per layer (the projection, and in the Fock models the non-conservative
                       increment).
  arm5_held_out.png    left: R^2 of the linear fit of the layer update on the layer input, in sample (June) and on a
                       held-out batch, plain, with ridge, and with the incoming step added, against pure-noise
                       references; middle: agreement (matrix cosine) of maps fitted on different batches; right: the
                       asymmetry ratio |M - M^T| / |M|, June's fit and the ridge fit, against a random matrix (1.41) and
                       a symmetric map fitted the same way (0.20).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
COLS = {"Multi-Xi SPLM": "#257de0", "Fock v2.1": "#f47230", "Fock Attention": "#00b894"}
HERE = Path(__file__).resolve().parent
OUT = HERE / "riemannian_battery"
OUT.mkdir(exist_ok=True)
REC = (HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/recheck"
       / "riemannian_battery_recheck.json")


def style(ax, zero=False):
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    if zero:
        ax.axhline(0, color=MUTED, lw=1)


def bars(ax, groups, values, width=0.26):
    """values: {model: [v per group]}; grouped bars with a white gap between neighbours."""
    x = np.arange(len(groups))
    for i, (name, vals) in enumerate(values.items()):
        ax.bar(x + (i - 1) * width, vals, width, color=COLS[name], edgecolor="white", lw=1.5, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.5)


def main():
    r = json.loads(REC.read_text())["models"]
    names = [n for n in COLS if n in r]

    # ---- Arm 2 ----
    preds = [("june_undamped", "June,\nundamped"), ("june_damped", "June,\ndamped"),
             ("step_equation", "step equation,\nlayer time"), ("force_only", "force\nonly"),
             ("friction_only", "friction\nonly")]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    for ax, key, title in ((a1, "cos", "Direction: cosine with the observed"), (a2, "r2", "Magnitude compliance")):
        vals = {n: [r[n]["arm2"]["predictions"][k][key]["mean"] for k, _ in preds] for n in names}
        bars(ax, [lab for _, lab in preds], vals)
        style(ax, zero=True)
        ax.set_title(title)
    a1.set_ylabel("token-mean cosine")
    a2.set_ylabel(r"$1 - \overline{|a-p|^2}\,/\,\overline{|a|^2}$")
    a1.legend(frameon=False, fontsize=9.5, loc="upper right")
    top = 1.0
    for n in names:
        res = r[n]["arm2"]["bending_and_tangent"]["residual_share"]["per_layer"]
        top = max(top, max(res))
        a3.plot(range(1, len(res) + 1), res, color=COLS[n], marker="o", lw=2, ms=6.5, label=n)
    style(a3)
    a3.axhline(1.0, color=MUTED, lw=1, ls="--")
    a3.text(1, 1.0 + 0.03 * top, "as large as the observed", color=MUTED, fontsize=8.5)
    a3.set_ylim(0, top * 1.08)
    a3.set_xlabel("layer (middle of the triplet)")
    a3.set_ylabel("share left out by the step equation")
    a3.set_title("What the step equation leaves out")
    fig.tight_layout()
    fig.savefig(OUT / "arm2_layer_time.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- Arm 5 ----
    fig, (b1, b2, b3) = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.35, 0.8, 0.8]})
    m5 = {n: r[n]["arm5"]["mean"] for n in names}
    g1 = [("june_insample_r2_full", "in sample\n(June)"), ("heldout_r2_full", "held out"),
          ("ridge_heldout_r2", "held out,\nridge"), ("heldout_r2_h_and_step", "held out,\nwith incoming step")]
    bars(b1, [lab for _, lab in g1], {n: [m5[n][k] for k, _ in g1] for n in names})
    style(b1, zero=True)
    noise_in, noise_out = 0.50, float(np.mean([m5[n]["heldout_r2_noise"] for n in names]))
    b1.axhline(noise_in, color=MUTED, lw=1, ls="--")
    b1.text(1.5, noise_in + 0.02, "pure noise, in sample", color=MUTED, fontsize=8.5, ha="center")
    b1.axhline(noise_out, color=MUTED, lw=1, ls=":")
    b1.text(1.5, noise_out + 0.02, "pure noise, held out", color=MUTED, fontsize=8.5, ha="center")
    b1.set_ylabel(r"$R^2$ of the linear fit")
    b1.set_title("Fit of the layer update on the layer input")
    b1.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(0.0, 0.1))
    g2 = [("map_cosine_between_batches", "plain"), ("ridge_map_cosine_between_batches", "ridge")]
    bars(b2, [lab for _, lab in g2], {n: [m5[n][k] for k, _ in g2] for n in names})
    style(b2, zero=True)
    b2.set_ylabel("cosine of the fitted matrices")
    b2.set_title("Same map from different batches?")
    g3 = [("june_asymmetry", "June\n(plain, in sample)"), ("ridge_asymmetry", "ridge")]
    bars(b3, [lab for _, lab in g3], {n: [m5[n][k] for k, _ in g3] for n in names})
    style(b3)
    b3.axhline(np.sqrt(2), color=MUTED, lw=1, ls="--")
    b3.set_xlim(-0.5, 2.45)
    b3.text(2.42, np.sqrt(2) + 0.03, "random\nmatrix", color=MUTED, fontsize=8.5, ha="right", va="bottom")
    b3.axhline(0.20, color=MUTED, lw=1, ls=":")
    b3.text(2.42, 0.23, "symmetric\nmap, same fit", color=MUTED, fontsize=8.5, ha="right", va="bottom")
    b3.set_ylim(0, 1.6)
    b3.set_ylabel(r"$\|M - M^\top\| / \|M\|$")
    b3.set_title("Asymmetry ratio")
    fig.tight_layout()
    fig.savefig(OUT / "arm5_held_out.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
