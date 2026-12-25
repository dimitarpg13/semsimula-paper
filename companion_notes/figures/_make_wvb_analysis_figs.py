"""Figures for semantic_templates/Where_a_Template_Well_Can_Write.md: why WV's well could not write, what WV-b changes.

Writes into figures/template_hosts/:
  wvb_timeline.png  schematic: the tokens after "Therefore" and the layers; where WV's well acts, where the margin is
                    decided (the decision position t*), and the two paths from a push to the margin.
  wvb_centring.png  synthetic illustration (a two-dimensional Gaussian cloud with made-up constants, not a trained model):
                    a well centred on the cloud's mean (WV) against one centred on the top third by margin (WV-b), the
                    cloud before and after the pull, and the per-premise change of the margin.
  wvb_write.png     synthetic illustration, same cloud: the mean change of the margin against the well's depth, for the
                    two centres and for a true gradient only partly aligned with the regression direction; the ceilings
                    R^2 times the top-third gap.
  wvb_margins.png   measured, development premises of WV: (a) the valid margins of SR2-NP-L8 per form, with the top-third
                    threshold; (b) the share of their variance that lies between clauses, within clauses and between
                    wordings, both models.
  wvb_ceiling.png   measured gap, analytic ceiling: the largest mean write of a well that pulls the valid premises all the
                    way to the top-third centre, R^2 times the measured top-third gap, against R^2, per form (SR2-NP-L8).
  wvb_basin.png     measured at "Therefore" (WV's well, SR2-NP-L8, layer 6): the well's Gaussian factor exp(-q/2) at the
                    median quadratic of the valid premises and of the twins.

Reads notebooks/conservative_arch/scaleup/results/template_matcher/template_margin_spread.json
(debug/template_margin_spread.py) and template_well_steering.json (debug/template_well_steering.py).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
GREEN, BLUE, RED, PURPLE, GREY, ORANGE = "#22C55E", "#3B82F6", "#EF4444", "#8B5CF6", "#9CA3AF", "#F59E0B"
INK, MUTED = "#1F2937", "#6B7280"
COL = {"MP": "#3B82F6", "MT": "#10B981", "DS1": "#F59E0B", "DS2": "#EF4444"}
HERE = Path(__file__).resolve().parent
OUT = HERE / "template_hosts"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/template_matcher"
SPREAD = json.load(open(RES / "template_margin_spread.json"))
WV = json.load(open(RES / "template_well_steering.json"))
FORMS = ("MP", "MT", "DS1", "DS2")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------------------------------------------- wvb_timeline
def timeline():
    toks = ["Therefore", ",", " the", " road", " is", " closed / not"]
    L = 8
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    for j, t in enumerate(toks):
        for l in range(L):
            fc = "white"
            if j == 0 and l == 6:
                fc = "#DBEAFE"
            if j == 4 and l == 5:
                fc = "#DCFCE7"
            ax.add_patch(Rectangle((j - 0.32, l - 0.3), 0.64, 0.6, fc=fc, ec=GREY, lw=0.8))
        ax.text(j, -0.85, repr(t.strip()) if j < 5 else "next token:\n' closed' or ' not'", ha="center", va="top", fontsize=10,
                color=INK if j < 5 else RED)
    ax.text(-0.75, 6, "layer 6\n(WV)", ha="right", va="center", fontsize=9, color=BLUE)
    ax.text(-0.75, 3.5, "layers 0 to 7\n(state entering\neach layer)", ha="right", va="center", fontsize=9, color=MUTED)
    # WV's well
    ax.annotate("WV: well at 'Therefore',\ncentred on the valid premises'\nmean state there", xy=(0, 6.3), xytext=(0.15, 8.35),
                fontsize=9.5, color=BLUE, ha="left", arrowprops=dict(arrowstyle="->", color=BLUE))
    # WV-b's well
    ax.annotate("WV-b: well at the decision position t*,\nat the layer that predicts the margin best,\ncentred on the confident third",
                xy=(4, 5.3), xytext=(2.35, 8.35), fontsize=9.5, color="#15803D", ha="left",
                arrowprops=dict(arrowstyle="->", color="#15803D"))
    # same-token path at t*
    ax.add_patch(FancyArrowPatch((4.38, 5.0), (4.38, 7.5), arrowstyle="-|>", mutation_scale=14, color="#15803D", lw=2))
    ax.add_patch(FancyArrowPatch((4.38, 7.5), (4.9, 7.5), arrowstyle="-|>", mutation_scale=14, color="#15803D", lw=2))
    ax.text(4.95, 7.5, "logits at t*:\nmargin's first\ndiffering token", fontsize=9, color="#15803D", va="center")
    # cross-token path from Therefore
    for jj in (1, 2, 3, 4):
        ax.add_patch(FancyArrowPatch((0.3, 6.0), (jj - 0.3, 6.6 if jj < 4 else 6.8), arrowstyle="-|>", mutation_scale=10,
                                     color=BLUE, lw=1.0, ls="--", alpha=0.75, connectionstyle="arc3,rad=-0.15"))
    ax.text(-1.5, -2.35, "dashed, cross-token path: through the context channels only;\nmeasured in WV: the state at 'Therefore' moved 2 to 10 units,\n"
            "the margin less than 0.01 nats", fontsize=9, color=BLUE, ha="left", va="top",
            bbox=dict(facecolor="white", edgecolor="#BFDBFE", boxstyle="round,pad=0.3"))
    ax.add_patch(Rectangle((0.62, -1.42), 3.76, 0.22, fc=GREY, alpha=0.35, ec="none"))
    ax.text(2.5, -1.55, "shared by the two conclusions (3 to 5 tokens): cancels in the margin", ha="center", fontsize=9, color=MUTED)
    ax.set_xlim(-1.6, 6.4)
    ax.text(6.35, -2.35, "solid, same-token path at t*:\nthe push changes the state\nthat predicts the next token;\nWV-b's layer is chosen by the\nmargin's $R^2$ (drawn at layer 5)",
            fontsize=9, color="#15803D", ha="right", va="top", bbox=dict(facecolor="white", edgecolor="#BBF7D0", boxstyle="round,pad=0.3"))
    ax.set_ylim(-4.0, 9.4)
    ax.axis("off")
    ax.set_title("Where the margin is decided: the decision position t*, not 'Therefore' (schematic)")
    save(fig, "wvb_timeline.png")


# -------------------------------------------------------------------------------------------- synthetic cloud model
RNG = np.random.default_rng(7)
C_TOY = np.array([[1.0, 0.35], [0.35, 0.55]])
BETA = np.array([1.0, 0.6])
N = 900
Y0 = RNG.multivariate_normal([0, 0], C_TOY, size=N)
VAR_HAT = BETA @ C_TOY @ BETA
SIG_EPS = np.sqrt(VAR_HAT)  # R^2 = 0.5 in the toy
M0 = Y0 @ BETA + SIG_EPS * RNG.standard_normal(N)
R2_TOY = np.var(Y0 @ BETA) / M0.var()
TOP = np.argsort(M0)[-N // 3:]
C_WV = Y0.mean(0)
C_WVB = Y0[TOP].mean(0)
GAP = M0[TOP].mean() - M0.mean()
CINV = np.linalg.inv(np.cov(Y0.T))


def flow(Y, c, depth, T=1.0, n=200):
    """gradient flow of U = -depth exp(-q/2), q = (1/4)(Y-c)^T C^-1 (Y-c), for time T (unit metric)"""
    Y = Y.copy()
    dt = T / n
    for _ in range(n):
        d = Y - c
        q = 0.25 * np.einsum("ni,ij,nj->n", d, CINV, d)
        Y -= dt * depth * np.exp(-q / 2)[:, None] * 0.25 * d @ CINV
    return Y


def centring():
    depth = 3.0
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    fig.subplots_adjust(wspace=0.32)
    g = np.linspace(-3.2, 3.2, 15)
    GX, GY = np.meshgrid(g, g)
    G = np.c_[GX.ravel(), GY.ravel()]
    for ax, c, name, col in ((axes[0], C_WV, "(a) WV: centre at the cloud's mean", BLUE),
                             (axes[1], C_WVB, "(b) WV-b: centre at the top third", "#15803D")):
        mm = np.linspace(-4, 4, 9)
        for v in mm:  # margin contours beta^T Y = v
            xs = np.linspace(-3.5, 3.5, 2)
            ax.plot(xs, (v - BETA[0] * xs) / BETA[1], color=GREY, lw=0.6, alpha=0.6)
        d = G - c
        q = 0.25 * np.einsum("ni,ij,nj->n", d, CINV, d)
        F = -np.exp(-q / 2)[:, None] * 0.25 * d @ CINV
        ax.quiver(G[:, 0], G[:, 1], F[:, 0], F[:, 1], color=col, alpha=0.55, width=0.004, scale=2.2)
        Y1 = flow(Y0, c, depth)
        ax.scatter(Y0[:, 0], Y0[:, 1], s=5, color=GREY, alpha=0.45, label="before")
        ax.scatter(Y1[:, 0], Y1[:, 1], s=5, color=col, alpha=0.55, label="after the pull")
        ax.plot(*Y0.mean(0), "k+", ms=14, mew=2)
        ax.plot(*c, marker="*", color=col, ms=16, mec="white")
        dm = (Y1 - Y0) @ BETA
        ax.set_title(name, fontsize=11)
        ax.text(0.03, 0.97, f"mean change of the margin: {dm.mean():+.3f}\nspread of the margin: {M0.std():.2f} -> {(M0 + dm).std():.2f}",
                transform=ax.transAxes, va="top", fontsize=9.5, bbox=dict(facecolor="white", edgecolor=MUTED, boxstyle="round,pad=0.3"))
        ax.set_xlim(-3.4, 3.4)
        ax.set_ylim(-3.0, 3.0)
        ax.set_xlabel("coordinate 1 of the well")
        ax.set_ylabel("coordinate 2 of the well")
        ax.text(3.3, -2.85, "grey lines: equal predicted margin", ha="right", fontsize=8.5, color=MUTED)
        ax.legend(loc="lower left", fontsize=8.5, markerscale=3)
    ax = axes[2]
    for c, col, lab in ((C_WV, BLUE, "WV centre"), (C_WVB, "#15803D", "WV-b centre")):
        Y1 = flow(Y0, c, depth)
        dm = (Y1 - Y0) @ BETA
        ax.scatter(Y0 @ BETA - (Y0 @ BETA).mean(), dm, s=5, color=col, alpha=0.5, label=f"{lab}: mean {dm.mean():+.3f}")
    ax.axhline(0, color=INK, lw=0.6)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel("predicted margin minus its mean")
    ax.set_ylabel("change of the margin")
    ax.set_title("(c) per premise", fontsize=11)
    ax.legend(fontsize=9, markerscale=3)
    fig.suptitle("A well pulls a cloud toward its centre (synthetic cloud, made-up constants, depth 3, true gradient = regression direction)",
                 fontsize=11.5, y=1.02)
    save(fig, "wvb_centring.png")


def write_curve():
    depths = 2.0 ** np.arange(-3, 7.5, 0.5)
    # a true gradient only partly along the regression direction: b = rho*beta + a component C-orthogonal to beta
    # the alignment is the ratio of the true to the predicted change for a full pull: rho = b.(c - mean) / beta.(c - mean);
    # the added component is orthogonal to (c - mean), so the ratio is exactly rho in this sample
    off = C_WVB - C_WV
    perp = np.array([-off[1], off[0]])
    perp *= np.sqrt(BETA @ C_TOY @ BETA / (perp @ C_TOY @ perp))
    rho = 0.4
    b_part = rho * BETA + np.sqrt(1 - rho ** 2) * perp
    rows = {"WV centre": [], "WV-b centre": [], "WV-b centre, alignment 0.4": []}
    for D in depths:
        Y1w = flow(Y0, C_WV, D)
        Y1b = flow(Y0, C_WVB, D)
        rows["WV centre"].append(((Y1w - Y0) @ BETA).mean())
        rows["WV-b centre"].append(((Y1b - Y0) @ BETA).mean())
        rows["WV-b centre, alignment 0.4"].append(((Y1b - Y0) @ b_part).mean())
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for (k, v), col, ls in zip(rows.items(), (BLUE, "#15803D", "#15803D"), ("-", "-", "--")):
        ax.plot(depths, v, ls, marker="o", ms=4, color=col, label=k)
    ceil = (C_WVB - C_WV) @ BETA
    ax.axhline(ceil, color="#15803D", ls=":", lw=1.2)
    ax.text(depths[0], ceil * 1.02, f"full pull, alignment 1: {ceil:.2f}   ($R^2$ x gap = {R2_TOY:.2f} x {GAP:.2f} = {R2_TOY * GAP:.2f})",
            fontsize=9, color="#15803D", va="bottom")
    ax.axhline(rho * ceil, color="#15803D", ls=":", lw=0.8, alpha=0.7)
    ax.text(depths[-1], rho * ceil * 1.04, f"full pull, alignment 0.4: {rho * ceil:.2f}", fontsize=9, color="#15803D", va="bottom",
            ha="right", alpha=0.9)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("depth of the well (toy units)")
    ax.set_ylabel("mean change of the margin (toy units)")
    ax.set_title("The mean write against depth (synthetic cloud)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=9)
    ax.grid(alpha=0.25)
    save(fig, "wvb_write.png")


# -------------------------------------------------------------------------------------------------- measured figures
def margins():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    bins = np.linspace(-14, 14, 57)
    for v in FORMS:
        r = SPREAD["l8"][v]
        m = np.array(r["m0"])
        ax.hist(m, bins=bins, histtype="step", lw=1.6, color=COL[v], label=f"{v}: mean {r['mean']:.1f}, sd {r['sd']:.1f}, gap {r['top_third_gap']:.1f}")
        ax.axvline(r["top_third_threshold"], color=COL[v], ls=":", lw=1.1)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel("margin of the valid conclusion, no push (nats)")
    ax.set_ylabel("development premises")
    ax.set_title("(a) SR2-NP-L8: valid margins; dotted, top-third threshold", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left")
    ax = axes[1]
    x = np.arange(len(FORMS))
    w = 0.38
    for i, (stem, name) in enumerate((("l8", "SR2-NP-L8"), ("w2", "GPT-2 W2"))):
        cl = [SPREAD[stem][v]["share_clause"] for v in FORMS]
        wi = [SPREAD[stem][v]["share_within_clause"] for v in FORMS]
        wo = [SPREAD[stem][v]["share_wording"] for v in FORMS]
        xs = x + (i - 0.5) * w
        ax.bar(xs, cl, w * 0.92, color=PURPLE if i == 0 else BLUE, alpha=0.85, label=f"{name}: between clauses")
        ax.bar(xs, wi, w * 0.92, bottom=cl, color=GREY, alpha=0.8, label="within a clause" if i == 1 else None)
        ax.plot(xs, wo, "v", color=ORANGE, ms=7, label="between wordings" if i == 1 else None)
    ax.set_xticks(x, FORMS)
    ax.set_ylim(0, 1.38)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("share of the margin's variance")
    ax.set_title("(b) what the margin varies with", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper center", ncol=2, framealpha=0.95)
    save(fig, "wvb_margins.png")


def ceiling():
    r2 = np.linspace(0, 0.6, 121)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for v in FORMS:
        gap = SPREAD["l8"][v]["top_third_gap"]
        ax.plot(r2, r2 * gap, color=COL[v], lw=1.8, label=f"{v}: gap {gap:.2f} nats; 0.25 needs $R^2$ >= {0.25 / gap:.3f}")
        ax.plot(r2, 0.5 * r2 * gap, color=COL[v], lw=1.0, ls="--", alpha=0.7)
    ax.axhline(0.25, color=MUTED, ls="--", lw=1)
    ax.text(0.595, 0.265, "WB1's bar: 0.25 nats", color=MUTED, fontsize=9, ha="right")
    ax.axhline(0.1, color=MUTED, ls=":", lw=1)
    ax.text(0.595, 0.115, "floor: 0.1 nats", color=MUTED, fontsize=9, ha="right")
    ax.text(0.595, 0.98, "dashed: half the pull", ha="right", fontsize=9, color=MUTED)
    ax.set_xlabel("$R^2$ of the margin on the well's coordinates (to be read out of sample, by clause)")
    ax.set_ylabel("largest mean write (nats)")
    ax.set_title("A well centred on the confident third: the ceiling of its write (SR2-NP-L8)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 1.9)
    ax.grid(alpha=0.25)
    save(fig, "wvb_ceiling.png")


def basin():
    F = WV["dev"]["l8"]["forms"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(FORMS))
    wv = [np.exp(-F[v]["q_valid_median"] / 2) for v in FORMS]
    wt = [np.exp(-F[v]["q_twin_median"] / 2) for v in FORMS]
    ax.bar(x - 0.2, wv, 0.38, color=GREEN, label="valid premises")
    ax.bar(x + 0.2, wt, 0.38, color=RED, label="twins")
    for i, v in enumerate(FORMS):
        ax.text(x[i] + 0.2, wt[i] + 0.015, f"{wt[i]:.3f}", ha="center", fontsize=9)
        ax.text(x[i] - 0.2, wv[i] + 0.015, f"{wv[i]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, FORMS)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("Gaussian factor exp(-q/2) at the median q")
    ax.set_title("WV's well at 'Therefore' (SR2-NP-L8, layer 6): who sits in the basin")
    ax.legend(fontsize=9)
    save(fig, "wvb_basin.png")


if __name__ == "__main__":
    timeline()
    centring()
    write_curve()
    margins()
    ceiling()
    basin()
    print(f"toy: R^2 {R2_TOY:.3f}, top-third gap {GAP:.3f}, ceiling {(C_WVB - C_WV) @ BETA:.3f}")
