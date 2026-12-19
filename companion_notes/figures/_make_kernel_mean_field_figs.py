"""Figures for mean_field/Kernel_Mean_Field_Pair_Force.md (test KM-A, 2026-12-18).

Generates PNGs into figures/mean_field_kernel/:

  km_rho.png        -- rho, the fraction of the cost of switching the pair force off that each field recovers when it
                       stands in for the trained routed force in every layer, per variant, for F3.1 and FO-b-PMX-K16;
                       error bars are one standard error of the substitution cost over windows, divided by the cost
                       of switching the force off.
  km_subsample.png  -- the median relative change of the force per token when a fixed random half of the earlier
                       positions is removed, against position, for the routed force, the exact kernel field and the
                       field with 256 random features; one panel per model, solid layer 0, dashed layer 1.

Numbers are read from notebooks/conservative_arch/scaleup/results/mean_field_kernel/kernel_mean_field_probe_<name>.json
(debug/kernel_mean_field_probe.py).

Figures for mean_field/Repairing_the_Kernel_Mean_Field_Surrogate.md (tests KM-R and KT-D, 2026-12-19):

  kr_ladder.png     -- rho per variant of KM-R's ladder, for F3.1 and FO-b-PMX-K16; for the random features the bar is
                       the mean over three draws and the dots are the draws; error bars as in km_rho.png.
  kr_bands.png      -- the cost against the trained model by position band (0-31, 32-127, 128-511) of the pair force
                       switched off, of the router-free kernel at one constant scale and of the same kernel with the
                       per-position scale; one panel per model; error bars one standard error over windows.
  kt_timing.png     -- KT-D: median seconds of a training step (2 x 512 tokens) and of inference over one sequence of
                       512 and of 2,048 tokens, per variant, on F3.1; one panel per measurement.

Numbers are read from kernel_mean_field_repair_<name>.json (debug/kernel_mean_field_repair.py) and
kernel_mean_field_timing_f31_owt_ktd.json (debug/kernel_mean_field_timing.py).

Figures for mean_field/Random_Features_for_the_Kernel_Mean_Field_Mixture.md (test KM-R2, 2026-12-19):

  kf_ladder.png     -- rho per variant of KM-R2, for F3.1 and FO-b-PMX-K16; the exact variants are single bars, the
                       feature variants the mean over three draws with the draws as dots; error bars as in km_rho.png;
                       the dashed line is the 0.75 of calls KF4 and KF5.
  kf_narrowness.png -- per term of the mixture (two layers, four heads, three terms), the relative error of the force
                       of 256 random features against the term's exact force (mean over three draws, scored window 0)
                       against the term's narrowness, for the uncapped fit (forceM_t) and the capped one (capM_t);
                       one panel per model; the dotted line is the cap, 2.

Numbers are read from kernel_mean_field_features_<name>.json (debug/kernel_mean_field_features.py).
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "notebooks/conservative_arch/scaleup/results/mean_field_kernel"
OUT = HERE / "mean_field_kernel"
OUT.mkdir(exist_ok=True)

MODELS = [("F3.1", "f31_owt", "#16A34A"), ("FO-b-PMX-K16", "fobk16_owt", "#7C3AED")]   # Probe A's colours
R = {n: json.loads((RES / f"kernel_mean_field_probe_{s}.json").read_text()) for n, s, _ in MODELS}
VARIANTS = [("kernel", "exact\nkernel"), ("gauss", "separable,\nexact Gaussian"), ("rff16", "16\nfeatures"),
            ("rff64", "64\nfeatures"), ("rff256", "256\nfeatures")]


def rho():
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    x = np.arange(len(VARIANTS)); w = 0.36
    for k, (name, _, col) in enumerate(MODELS):
        sub, off = R[name]["substitution"], R[name]["off"]
        c_off = off["all"][0] if isinstance(off["all"], list) else off["all"]
        y = [sub[v]["rho"]["all"] for v, _ in VARIANTS]
        e = [sub[v]["cost"]["all"][1] / c_off for v, _ in VARIANTS]
        xs = x + (k - 0.5) * w
        ax.bar(xs, y, w - 0.04, color=col, label=name, yerr=e, capsize=3, ecolor="#374151",
               error_kw={"lw": 1})
        for xi, yi, ei in zip(xs, y, e):
            ax.text(xi, yi + ei + 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(1.0, color="black", lw=1)
    ax.text(len(VARIANTS) - 0.45, 1.02, "the trained routed force", ha="right", va="bottom", fontsize=9)
    ax.axhline(0.0, color="#6B7280", lw=0.8)
    ax.text(len(VARIANTS) - 0.45, -0.02, "the pair force switched off", ha="right", va="top", fontsize=9,
            color="#374151")
    ax.set_xticks(x, [lab for _, lab in VARIANTS])
    ax.set_ylabel("fraction of the switch-off cost recovered")
    ax.set_ylim(-0.12, 1.65)
    ax.set_title("The field in place of the routed pair force, every layer (64 windows of 512 tokens)")
    ax.legend(loc="upper right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "km_rho.png"); plt.close(fig)


def subsample():
    centres = np.array([(16 + 31) / 2, (32 + 63) / 2, (64 + 127) / 2, (128 + 255) / 2, (256 + 511) / 2])
    lines = [("routed", "trained routed force (top 16)", "#6B7280"), ("kernel", "exact kernel field", "#2563EB"),
             ("rff256", "field, 256 features", "#D97706")]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)
    for ax, (name, _, _) in zip(axes, MODELS):
        S = R[name]["subsample"]
        for key, lab, col in lines:
            for l, ls in (("0", "-"), ("1", "--")):
                y = S[key][l]["median_by_bin"]
                ax.plot(centres, y, ls=ls, color=col, lw=2, marker="o", ms=5,
                        label=f"{lab}, layer {l}" if name == MODELS[0][0] else None)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(centres, ["16–31", "32–63", "64–127", "128–255", "256–511"])
        ax.minorticks_off()
        ax.set_xlabel("position")
        ax.set_title(name)
        ax.grid(True, which="major", color="#E5E7EB", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("median relative change of the force\nwhen half the earlier positions are removed")
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(OUT / "km_subsample.png"); plt.close(fig)


KR = {n: json.loads((RES / f"kernel_mean_field_repair_{s}.json").read_text()) for n, s, _ in MODELS}
LADDER = [("kernel", "kernel,\nconstant\nscale"), ("kernel_t", "kernel,\nper-position\nscale"),
          ("pair1_t", "one\nGaussian,\npair fit"), ("force1_t", "one\nGaussian,\nforce fit"),
          ("forceM_full_t", "three\nterms,\nfull width"), ("forceM_t", "three\nterms,\n32 directions"),
          ("rff_64", "64\nfeatures\nper term"), ("rff_256", "256\nfeatures\nper term")]


def ladder():
    fig, ax = plt.subplots(figsize=(11.6, 5.6))
    x = np.arange(len(LADDER)); w = 0.36
    for k, (name, _, col) in enumerate(MODELS):
        sub, c_off = KR[name]["substitution"], KR[name]["off"]["all"][0]
        xs = x + (k - 0.5) * w
        for xi, (v, _) in zip(xs, LADDER):
            if v.startswith("rff_"):
                draws = [sub[f"{v}_{sd}"] for sd in range(KR[name]["seeds"])]
                ys = [d["rho"]["all"] for d in draws]
                y, e = float(np.mean(ys)), float(np.mean([d["cost"]["all"][1] for d in draws])) / c_off
                ax.bar(xi, y, w - 0.04, color=col, alpha=0.55, yerr=e, capsize=3, ecolor="#374151",
                       error_kw={"lw": 1})
                ax.scatter([xi] * len(ys), ys, s=22, color=col, edgecolor="white", linewidth=1.2, zorder=3)
            else:
                y, e = sub[v]["rho"]["all"], sub[v]["cost"]["all"][1] / c_off
                ys = [y]
                ax.bar(xi, y, w - 0.04, color=col, yerr=e, capsize=3, ecolor="#374151", error_kw={"lw": 1})
            off = 0.06 if v.startswith("rff_") else 0.03
            if y >= 0:
                ax.text(xi, max(y + e, max(ys)) + off, f"{y:.2f}", ha="center", va="bottom", fontsize=8.5)
            else:
                ax.text(xi, min(y - e, min(ys)) - off, f"{y:.2f}", ha="center", va="top", fontsize=8.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=n) for n, _, c in MODELS], loc="upper left", frameon=False,
              ncol=2)
    ax.axhline(1.0, color="black", lw=1)
    ax.text(len(LADDER) - 0.42, 1.0, "the trained\nrouted force", ha="left", va="center", fontsize=9)
    ax.axhline(0.0, color="#6B7280", lw=0.8)
    ax.text(len(LADDER) - 0.42, 0.0, "the pair force\nswitched off", ha="left", va="center", fontsize=9,
            color="#374151")
    ax.set_xlim(-0.55, len(LADDER) + 0.45)
    ax.axvline(5.5, color="#9CA3AF", lw=0.8, ls=":")
    ax.text(5.6, 2.08, "linear time", ha="left", va="top", fontsize=9, color="#374151")
    ax.text(5.4, 2.08, "evaluated exactly", ha="right", va="top", fontsize=9, color="#374151")
    ax.set_xticks(x, [lab for _, lab in LADDER], fontsize=9)
    ax.set_ylabel("fraction of the switch-off cost recovered")
    ax.set_ylim(-1.0, 2.15)
    ax.set_title("KM-R: each repair in place of the routed pair force, every layer (64 windows of 512 tokens)")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "kr_ladder.png"); plt.close(fig)


def bands():
    B = ["0-31", "32-127", "128-511"]
    rows = [("off", "pair force switched off", "#9CA3AF"), ("kernel", "kernel, constant scale", "#2563EB"),
            ("kernel_t", "kernel, per-position scale", "#D97706")]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    x = np.arange(len(B)); w = 0.26
    for ax, (name, _, _) in zip(axes, MODELS):
        for k, (key, lab, col) in enumerate(rows):
            src = KR[name]["off"] if key == "off" else KR[name]["substitution"][key]["cost"]
            y = [src[b][0] for b in B]; e = [src[b][1] for b in B]
            ax.bar(x + (k - 1) * w, y, w - 0.03, color=col, yerr=e, capsize=3, ecolor="#374151",
                   error_kw={"lw": 1}, label=lab if name == MODELS[0][0] else None)
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(x, [f"positions {b.replace('-', '–')}" for b in B])
        ax.set_title(name)
        ax.grid(True, axis="y", color="#E5E7EB", lw=0.6); ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("cost against the trained model\n(nats per token; below 0 is better)")
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / "kr_bands.png"); plt.close(fig)


def timing():
    T = json.loads((RES / "kernel_mean_field_timing_f31_owt_ktd.json").read_text())
    V = [("routed", "routed\n(trained)"), ("mf", "one\nGaussian,\n64 features"),
         ("mfmix", "three terms,\n64 features\nper term"), ("dense", "router-free\nkernel"),
         ("none", "no pair\nforce")]
    cols = {"routed": "#6B7280", "mf": "#0EA5E9", "mfmix": "#D97706", "dense": "#2563EB", "none": "#D1D5DB"}
    panels = [("training step, 2 × 512 tokens", T["train"]["times"]),
              ("inference, 512 tokens", T["inference"]["512"]["times"]),
              ("inference, 2,048 tokens", T["inference"]["2048"]["times"])]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.6))
    for ax, (title, tt) in zip(axes, panels):
        x = np.arange(len(V))
        y = [float(np.median(tt[v])) for v, _ in V]
        ax.bar(x, y, 0.7, color=[cols[v] for v, _ in V])
        for xi, (v, _) in zip(x, V):
            ax.scatter([xi] * len(tt[v]), tt[v], s=10, color="#111827", zorder=3)
        for xi, (v, _), yi in zip(x, V, y):
            ax.text(xi, max(tt[v]) + 0.03 * max(y), f"{yi:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, [lab for _, lab in V], fontsize=8.5)
        ax.set_title(title)
        ax.set_ylim(0, max(y) * 1.18)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("seconds (median; dots are blocks)")
    fig.suptitle("KT-D on F3.1, CPU, 8 threads, float32", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "kt_timing.png"); plt.close(fig)


KF = {n: json.loads((RES / f"kernel_mean_field_features_{s}.json").read_text()) for n, s, _ in MODELS}
KF_LADDER = [("kernel_t", "kernel\n(teacher)"), ("forceM_t", "three terms,\nforce fit"),
             ("capM_t", "three terms,\ncapped fit"), ("rff_256", "256\nfeatures"),
             ("orf_256", "256\northogonal\nfeatures"), ("rff_1024", "1,024\nfeatures"),
             ("rffcap_256", "256 features,\ncapped fit"), ("rffit_256", "256 features,\nfitted\nthrough"),
             ("rffit_64", "64 features,\nfitted\nthrough")]


def kf_ladder():
    fig, ax = plt.subplots(figsize=(12.4, 5.8))
    x = np.arange(len(KF_LADDER)); w = 0.36
    for k, (name, _, col) in enumerate(MODELS):
        sub, c_off = KF[name]["substitution"], KF[name]["off"]["all"][0]
        xs = x + (k - 0.5) * w
        for xi, (v, _) in zip(xs, KF_LADDER):
            if v in sub:
                ys = [sub[v]["rho"]["all"]]
                y, e = ys[0], sub[v]["cost"]["all"][1] / c_off
                ax.bar(xi, y, w - 0.04, color=col, yerr=e, capsize=3, ecolor="#374151", error_kw={"lw": 1})
            else:
                draws = [sub[f"{v}_{sd}"] for sd in range(KF[name]["seeds"])]
                ys = [d["rho"]["all"] for d in draws]
                y, e = float(np.mean(ys)), float(np.mean([d["cost"]["all"][1] for d in draws])) / c_off
                ax.bar(xi, y, w - 0.04, color=col, alpha=0.55, yerr=e, capsize=3, ecolor="#374151",
                       error_kw={"lw": 1})
                ax.scatter([xi] * len(ys), ys, s=22, color=col, edgecolor="white", linewidth=1.2, zorder=3)
            off = 0.05
            if y >= 0:
                ax.text(xi, max(y + e, max(ys)) + off, f"{y:.2f}", ha="center", va="bottom", fontsize=8.5)
            else:
                ax.text(xi, min(y - e, min(ys)) - off, f"{y:.2f}", ha="center", va="top", fontsize=8.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=n) for n, _, c in MODELS], loc="lower left", frameon=False, ncol=1)
    ax.axhline(1.0, color="black", lw=1)
    ax.text(len(KF_LADDER) - 0.42, 1.0, "the trained\nrouted force", ha="left", va="center", fontsize=9)
    ax.axhline(0.75, color="#6B7280", lw=0.9, ls="--")
    ax.text(len(KF_LADDER) - 0.42, 0.72, "0.75, the bar\nof KF4 and KF5", ha="left", va="top", fontsize=9,
            color="#374151")
    ax.axhline(0.0, color="#6B7280", lw=0.8)
    ax.text(len(KF_LADDER) - 0.42, 0.0, "the pair force\nswitched off", ha="left", va="center", fontsize=9,
            color="#374151")
    ax.set_xlim(-0.55, len(KF_LADDER) + 0.75)
    ax.axvline(2.5, color="#9CA3AF", lw=0.8, ls=":")
    ax.text(2.6, 1.82, "linear time", ha="left", va="top", fontsize=9, color="#374151")
    ax.text(2.4, 1.82, "evaluated exactly", ha="right", va="top", fontsize=9, color="#374151")
    ax.set_xticks(x, [lab for _, lab in KF_LADDER], fontsize=9)
    ax.set_ylabel("fraction of the switch-off cost recovered")
    ax.set_ylim(-0.85, 1.9)
    ax.set_title("KM-R2: the mixture and its features in place of the routed pair force, every layer "
                 "(64 windows of 512 tokens)", fontsize=11)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "kf_ladder.png"); plt.close(fig)


def kf_narrowness():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)
    for ax, (name, _, col) in zip(axes, MODELS):
        td, sp = KF[name]["term_diagnostic"], KF[name]["spearman"]
        for v, lab, mk, fill in (("forceM_t", "force fit", "o", True), ("capM_t", "capped fit", "s", False)):
            nu = np.array([r["nu"] for r in td[v]]); err = np.array([r["rel_err_mean"] for r in td[v]])
            ax.scatter(nu, err, s=34, marker=mk, facecolor=col if fill else "white", edgecolor=col,
                       linewidth=1.3, zorder=3, label=f"{lab} (Spearman {sp[v]:.2f})")
        ax.axvline(KF[name]["kappa"], color="#9CA3AF", lw=0.9, ls=":")
        ax.text(KF[name]["kappa"] * 1.12, 0.012, "cap", fontsize=9, color="#374151")
        ax.set_xscale("symlog", linthresh=0.1); ax.set_yscale("log")
        ax.set_xlim(-0.02, 1000)
        ax.set_xlabel("narrowness of the term")
        ax.set_title(name)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("relative error of the features' force\n(256 per term, mean of 3 draws)")
    fig.tight_layout(); fig.savefig(OUT / "kf_narrowness.png"); plt.close(fig)


if __name__ == "__main__":
    rho(); subsample(); ladder(); bands(); timing(); kf_ladder(); kf_narrowness()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
