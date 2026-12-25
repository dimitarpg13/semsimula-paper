"""Figures for Appendix A of semantic_templates/Readers_Carried_Across_Depth.md: how the reader at "Therefore" is built and reads.

Reads notebooks/conservative_arch/scaleup/results/template_matcher/template_reader_example_l8.json (debug/template_reader_example.py:
the reader of tests XD and WV fitted at layer 6 of SR2-NP-L8, and one test clause pair read by it), and writes into figures/template_hosts/:
  xd_reader_plane.png  measured. The development premises in the reader's discriminant coordinates, by kind, with the cloud
                       centres of the main kinds and the six example test premises: (a) coordinates 1 and 2, (b) coordinates 1
                       and 4; (c) the example premises' log odds for the four templates.
  xd_reader_twins.png  measured. The twin reading of the example clause: per twin pair, the valid template's log odds of the valid
                       premises and of the twins, one dot per wording, (a) fitted and read at layer 6, (b) fitted at layer 6 and read
                       at layer 7 with nothing refitted, (c) refitted at layer 7; the per-pair AUROC above each pair.
  xd_twin_count.png    measured. How the example clause's twin AUROCs are counted at layer 6: (a) to (d) for each twin pair the
                       grid of valid-against-twin comparisons (valid minus twin log odds, green where the valid premise wins,
                       same-wording cells framed); (e) over all 60 test clauses, each pair's twin AUROC and its same-wording
                       win share, with chance and the mean of the four pairs.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
GREEN, BLUE, RED, PURPLE, GREY, ORANGE = "#22C55E", "#3B82F6", "#EF4444", "#8B5CF6", "#9CA3AF", "#F59E0B"
INK, MUTED = "#1F2937", "#6B7280"
HERE = Path(__file__).resolve().parent
OUT = HERE / "template_hosts"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/template_matcher"
J = json.load(open(RES / "template_reader_example_l8.json"))
T4 = ("MP", "MT", "DS1", "DS2")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def group(cl):
    k = cl.split(":")[-1]
    if cl == "text":
        return "ordinary text", PURPLE
    if k in ("MP", "MT", "MTnot"):
        return "valid, conditional", BLUE
    if k in ("AC", "DA", "DAnot"):
        return "twin, conditional", RED
    if k in ("DS1", "DS1not", "DS2"):
        return "valid, disjunctive", GREEN
    if k in ("P", "Q"):
        return "twin, disjunctive", ORANGE
    return "controls (near miss, other subject, unrelated)", GREY


STAR_OFF = {"MP": (10, -4), "AC": (10, 4), "MT": (10, 4), "DA": (10, 2), "DS1": (10, -12), "P": (-26, -14)}


def scatter_plane(ax, i, j):
    seen = set()
    order = sorted(J["dev_y"], key=lambda c: ["controls (near miss, other subject, unrelated)", "ordinary text", "twin, conditional",
                                             "valid, conditional", "twin, disjunctive", "valid, disjunctive"].index(group(c)[0]))
    rng = np.random.default_rng(0)
    for cl in order:
        pts = np.array(J["dev_y"][cl])
        if len(pts) > 90:
            pts = pts[rng.choice(len(pts), 90, replace=False)]
        name, col = group(cl)
        ax.scatter(pts[:, i], pts[:, j], s=6, color=col, alpha=0.35 if col != GREY else 0.18, label=name if name not in seen else None)
        seen.add(name)
    for cl in ("cond:MP", "cond:AC", "cond:MT", "cond:DA", "disj:DS1", "disj:P", "disj:DS2", "disj:Q", "text"):
        ax.plot(J["centres_y"][cl][i], J["centres_y"][cl][j], "o", ms=8, mfc="white", mec=group(cl)[1], mew=2)
    for e in J["examples"]:
        x, y = e["y"][i], e["y"][j]
        ax.plot(x, y, marker="*", ms=16, color=group(("disj:" if e["wording"] == "either-or" else "cond:") + e["kind"])[1], mec=INK, mew=0.8)
        ax.annotate(e["kind"], (x, y), xytext=STAR_OFF[e["kind"]], textcoords="offset points", fontsize=9, color=INK, weight="bold")
    ax.set_xlabel(f"discriminant coordinate {i + 1}")
    ax.set_ylabel(f"discriminant coordinate {j + 1}")


def plane():
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.0), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1]))
    fig.subplots_adjust(wspace=0.25)
    ax = axes[0]
    scatter_plane(ax, 0, 1)
    ax.set_title(f"(a) coordinates 1 and 2 (of {J['d']}), layer {J['layer']}", fontsize=11)
    ax.text(-1.0, -2.45, "second sentence\naffirmed", ha="center", fontsize=9.5, color=INK)
    ax.text(1.05, -2.45, "second sentence\ndenied ('not')", ha="center", fontsize=9.5, color=INK)
    ax.text(0.85, 3.0, "'it is not true that ...'", ha="left", fontsize=9.5, color=INK)
    ax.set_ylim(-3.2, 4.2)
    ax.set_xlim(-3.2, 3.6)
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.36, -0.07), ncol=3, fontsize=9, markerscale=2.5, frameon=False)
    ax.text(0.99, 0.99, "dots: development premises\n(90 per kind at most)\ncircles: cloud centres\nstars: the six test premises",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top", ha="right")
    ax = axes[1]
    scatter_plane(ax, 0, 3)
    ax.set_title("(b) coordinates 1 and 4: polarity and frame", fontsize=11)
    ax.set_ylim(-3.2, 3.2)
    ax.set_xlim(-3.2, 3.6)
    ax.text(0.99, 0.02, "coordinate 4: disjunctive (up) against conditional (down);\nno coordinate separates MP from AC or MT from DA",
            transform=ax.transAxes, fontsize=8, color=MUTED, ha="right", va="bottom")
    ax = axes[2]
    ex = J["examples"]
    x = np.arange(len(ex))
    w = 0.2
    cols = {"MP": BLUE, "MT": "#1D4ED8", "DS1": GREEN, "DS2": "#15803D"}
    for k, tt in enumerate(T4):
        ax.bar(x + (k - 1.5) * w, [e["at_layer"]["log_odds"][tt] for e in ex], w * 0.95, color=cols[tt], label=f"template {tt}")
    for i, e in enumerate(ex):
        a = e["at_layer"]
        ax.text(i, 0.25, f"top {a['top']}\nfires: {a['fires'] or 'no'}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [e["kind"] for e in ex])
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylim(min(min(e["at_layer"]["log_odds"].values()) for e in ex) - 0.6, 1.3)
    ax.set_ylabel("log odds of the template (nats)")
    ax.set_title("(c) the six test premises read", fontsize=11)
    ax.legend(fontsize=8.5, loc="lower left", ncol=2)
    save(fig, "xd_reader_plane.png")


def twins():
    names = ("fit here, read here", "fit here, read next layer", "refit at next layer")
    titles = ("(a) fitted at layer 6, read at layer 6", "(b) fitted at layer 6, read at layer 7", "(c) refitted at layer 7, read at layer 7")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=False)
    for ax, nm, ti in zip(axes, names, titles):
        tw = J["example_clause_twins"][nm]
        for p, (pair, r) in enumerate(tw.items()):
            v, t = np.array(r["valid_log_odds"]), np.array(r["twin_log_odds"])
            jv = (np.random.default_rng(p).random(len(v)) - 0.5) * 0.12
            jt = (np.random.default_rng(p + 10).random(len(t)) - 0.5) * 0.12
            ax.scatter(p - 0.13 + jv, v, s=26, color=GREEN, label="valid premises" if p == 0 else None, zorder=3)
            ax.scatter(p + 0.13 + jt, t, s=26, color=RED, label="twins" if p == 0 else None, zorder=3)
            top = max(v.max(), t.max())
            ax.text(p, top + 0.35, f"AUROC {r['auroc']:.2f}", ha="center", fontsize=9)
        mean = np.mean([r["auroc"] for r in tw.values()])
        ax.set_xticks(range(len(tw)), list(tw.keys()), fontsize=9)
        ax.set_title(ti + f"\nmean twin AUROC {mean:.2f}", fontsize=10.5)
        ax.grid(alpha=0.2, axis="y")
        lo = min(min(r["valid_log_odds"] + r["twin_log_odds"]) for r in tw.values())
        hi = max(max(r["valid_log_odds"] + r["twin_log_odds"]) for r in tw.values())
        ax.set_ylim(lo - 0.4, hi + 0.9)
    axes[0].set_ylabel("log odds of the valid template (nats)")
    axes[0].legend(fontsize=9, loc="lower left")
    fig.suptitle("The twin reading of one test clause pair, one dot per wording (SR2-NP-L8)", fontsize=12, y=1.04)
    save(fig, "xd_reader_twins.png")


def count():
    tw = J["example_clause_twins"]["fit here, read here"]
    allc = J["all_clauses_twins"]["fit here, read here"]
    fig = plt.figure(figsize=(17, 9.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.95], wspace=0.42, hspace=0.55)
    slots = [gs[0, 0], gs[0, 1], gs[1, 0], gs[1, 1]]
    for k, ((pair, r), sl) in enumerate(zip(tw.items(), slots)):
        ax = fig.add_subplot(sl)
        v, w = np.array(r["valid_log_odds"]), np.array(r["twin_log_odds"])
        diff = v[:, None] - w[None, :]
        won = (diff > 0) + 0.5 * (diff == 0)
        ax.imshow(np.where(diff > 0, 1.0, 0.0), cmap=plt.matplotlib.colors.ListedColormap(["#FCA5A5", "#86EFAC"]), vmin=0, vmax=1, aspect="equal")
        for i in range(len(v)):
            for j in range(len(w)):
                ax.text(j, i, f"{diff[i, j]:+.4f}" if abs(diff[i, j]) < 0.005 else f"{diff[i, j]:+.2f}", ha="center", va="center", fontsize=8 if abs(diff[i, j]) >= 0.005 else 7, color=INK)
                if r["valid_wordings"][i] == r["twin_wordings"][j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.6, ec=INK))
        vf, tf = pair.split(" vs ")
        ax.set_yticks(range(len(v)), [f"{wd}  {x:.2f}" for wd, x in zip(r["valid_wordings"], v)], fontsize=8.5)
        ax.set_xticks(range(len(w)), [f"{wd}  {x:.2f}" for wd, x in zip(r["twin_wordings"], w)], fontsize=8, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_ylabel(f"{vf} premise: wording, log odds", fontsize=9.5)
        ax.set_xlabel(f"{tf} premise (twin): wording, log odds", fontsize=9.5)
        n_won, n = won.sum(), won.size
        ax.set_title(f"({'abcd'[k]}) {vf} against {tf}, {vf} template\n{n_won:g} of {n} comparisons won: AUROC {r['auroc']:.2f}", fontsize=10.5)
    ax = fig.add_subplot(gs[:, 2])
    pairs = list(allc["per_pair"])
    x = np.arange(len(pairs))
    pooled = [allc["per_pair"][q] for q in pairs]
    same = [allc["same_wording_wins"][q]["share"] for q in pairs]
    ax.bar(x - 0.19, pooled, 0.36, color=BLUE, label="twin AUROC (all wordings against all)")
    ax.bar(x + 0.19, same, 0.36, color=PURPLE, alpha=0.75, label="same wording: share won")
    for xi, a_, s_ in zip(x, pooled, same):
        ax.text(xi - 0.19, a_ + 0.015, f"{a_:.2f}", ha="center", fontsize=9)
        ax.text(xi + 0.19, s_ + 0.015, f"{s_:.2f}", ha="center", fontsize=9)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":", label="chance")
    ax.axhline(allc["mean"], color=INK, lw=1.2, ls="--", label=f"twin AUROC, mean of the four pairs: {allc['mean']:.3f}")
    ax.set_xticks(x, [q.replace(" vs ", "\nagainst ") for q in pairs], fontsize=9.5)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("over the 60 test clauses")
    ax.set_title(f"(e) all {allc['n_clauses']} test clauses, layer 6", fontsize=10.5)
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    fig.suptitle("How a twin AUROC is counted: one test clause, the reader fitted and read at layer 6 of SR2-NP-L8\n"
                 "cells: valid minus twin log odds, green where the valid premise reads higher; framed cells: the same wording", fontsize=12, y=1.0)
    save(fig, "xd_twin_count.png")


if __name__ == "__main__":
    plane()
    twins()
    count()
