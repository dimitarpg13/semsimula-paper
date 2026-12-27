#!/usr/bin/env python3
"""Figures of companion_notes/semantic_templates/match_carry_act/ (2026-12-27), a design note: no model is run.

Writes into figures/match_carry_act/:
  mca_premise.png   schematic: an MP premise and its AC twin as token rows, the order-2 match from the second sentence to
                    the clause it repeats, the carrier from "Therefore" to the decision position, the action there
  mca_forms.png     the eight kinds of premise as two bits per frame (which slot the second sentence repeats, its
                    polarity), with the reader's twin AUROC at "Therefore" measured in test XD / WV (quoted, not recomputed)
  mca_order_toy.png synthetic: on made-up clause vectors, the twin AUROC (MP against AC) of an order-1 statistic, of a
                    quadratic read-out of a distance-only (mean-field) summary per word order, and of the order-2 match;
                    (b) the order-2 match against the noise of the content code
  mca_carrier.png   analytic: the weight a distance-only context channel puts on a token delta positions back, per decay,
                    with its largest value over the decays, against a content-addressed weight
  mca_gate.png      analytic, equal-variance Gaussian scores: the largest selectivity share J = TPR - FPR a gate can reach
                    at a given AUROC, with the one-body separations measured at "Therefore" and at the decision position

Run with a Python that has numpy, scipy and matplotlib. Deterministic (seeded).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import norm

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED = "#1F2937", "#6B7280"
SLOT1, SLOT2, SENT2, ACT = "#3B82F6", "#10B981", "#F59E0B", "#EF4444"
HOST = {"l8": "#0D9488", "w2": "#7C3AED"}
HERE = Path(__file__).resolve().parent
OUT = HERE / "match_carry_act"
OUT.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ----------------------------------------------------------------------------------------------------------------- 1
def premise():
    rows = [
        ("MP (valid)", ["If", "the gate is locked", ",", "then", "the road is closed", ".", "The gate is locked", ".",
                        "Therefore", ", the road is", "closed | not closed"], 1),
        ("AC (twin)", ["If", "the gate is locked", ",", "then", "the road is closed", ".", "The road is closed", ".",
                       "Therefore", ", the road is", "closed | not closed"], 2),
    ]
    width = {"If": 0.5, ",": 0.25, "then": 0.6, ".": 0.25, "Therefore": 1.15}
    fig, ax = plt.subplots(figsize=(14.5, 6.4))
    for r, (label, toks, rep) in enumerate(rows):
        y = 4.0 - 3.3 * r
        x = 1.75
        ax.text(0.0, y, label, ha="left", va="center", fontsize=11, fontweight="bold", color=INK)
        pos = {}
        for i, t in enumerate(toks):
            w = width.get(t, 0.105 * len(t) + 0.3)
            fc, ec = "white", "#D1D5DB"
            if i == 1:
                fc, ec = "#DBEAFE", SLOT1
            elif i == 4:
                fc, ec = "#D1FAE5", SLOT2
            elif i == 6:
                fc, ec = ("#DBEAFE" if rep == 1 else "#D1FAE5"), SENT2
            elif i == 9:
                fc, ec = "#FEE2E2", ACT
            elif i == 10:
                fc, ec = "#F3F4F6", MUTED
            box = FancyBboxPatch((x, y - 0.28), w, 0.56, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec,
                                 lw=2.0 if i in (1, 4, 6, 9) else 1.0)
            ax.add_patch(box)
            ax.text(x + w / 2, y, t, ha="center", va="center", fontsize=9.5, color=INK)
            pos[i] = (x + w / 2, x, w)
            x += w + 0.08
        # match arc: second sentence to the clause it repeats
        xs, xt = pos[6][0], pos[rep * 3 - 2][0]
        arc = FancyArrowPatch((xs, y + 0.3), (xt, y + 0.3), connectionstyle="arc3,rad=0.35", arrowstyle="-|>",
                              mutation_scale=14, color=SENT2, lw=2.0)
        ax.add_patch(arc)
        other = pos[4 if rep == 1 else 1][0]
        arc2 = FancyArrowPatch((xs, y + 0.3), (other, y + 0.3), connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                               mutation_scale=12, color=MUTED, lw=1.0, ls="--")
        ax.add_patch(arc2)
        ax.text(xs + 0.9, y + 1.45, "match (order 2): the second sentence\nrepeats the clause in slot %d" % rep, ha="left",
                fontsize=9.5, color=SENT2)
        # carrier and action
        xth, xdp = pos[8][0], pos[9][0]
        car = FancyArrowPatch((xth, y - 0.32), (xdp, y - 0.32), connectionstyle="arc3,rad=0.45", arrowstyle="-|>",
                              mutation_scale=14, color=INK, lw=1.6)
        ax.add_patch(car)
        ax.text((xth + xdp) / 2, y - 0.95, "carrier: g, π", ha="center", fontsize=9.5, color=INK)
        txt = "action: set the polarity (g = 1)" if rep == 1 else "no action (g = 0)"
        ax.text(pos[9][0], y + 0.5, txt, ha="center", fontsize=9.5, color=ACT)
        ax.annotate("t*", (pos[9][1] + pos[9][2] - 0.1, y - 0.28), (pos[9][1] + pos[9][2] + 0.1, y - 0.75),
                    fontsize=10, color=ACT, arrowprops=dict(arrowstyle="-", color=ACT, lw=1.0))
    ax.text(1.75, -0.6, "slot 1 (antecedent)", color=SLOT1, fontsize=9.5)
    ax.text(4.0, -0.6, "slot 2 (consequent)", color=SLOT2, fontsize=9.5)
    ax.text(6.3, -0.6, "second sentence (orange edge), filled with the colour of the clause it repeats;"
            " t* = the decision position", color=SENT2, fontsize=9.5)
    ax.set_xlim(-0.1, 16.6)
    ax.set_ylim(-0.9, 6.0)
    ax.axis("off")
    ax.set_title("A valid premise and its twin differ only in which clause the second sentence repeats", pad=4)
    save(fig, "mca_premise.png")


# ----------------------------------------------------------------------------------------------------------------- 2
def forms():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    grids = {
        "conditional frame: if P then Q": {(0, 0): ("MP", "valid: Q"), (1, 1): ("MT", "valid: not P"),
                                          (1, 0): ("AC", "twin"), (0, 1): ("DA", "twin")},
        "disjunctive frame: P or Q": {(0, 1): ("DS1", "valid: Q"), (1, 1): ("DS2", "valid: P"),
                                      (0, 0): ("twin of DS1", "twin"), (1, 0): ("twin of DS2", "twin")},
    }
    notes = {
        "conditional frame: if P then Q": ("pairs differ in the slot only (order 2)",
                                           "reader at \"Therefore\": 0.46 to 0.53 (SR2-NP-L8), 0.35 to 0.61 (GPT-2 W2)"),
        "disjunctive frame: P or Q": ("pairs differ in the polarity only (order 1)",
                                      "reader at \"Therefore\": 0.90 to 1.00 (SR2-NP-L8), 0.97 to 1.00 (GPT-2 W2)"),
    }
    for ax, (title, g) in zip(axes, grids.items()):
        for (r, c), (name, what) in g.items():
            valid = what.startswith("valid")
            ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, fc="#DBEAFE" if valid else "#FEF3C7", ec="white", lw=3))
            ax.text(c + 0.5, 1 - r + 0.58, name, ha="center", va="center", fontsize=13, fontweight="bold", color=INK)
            ax.text(c + 0.5, 1 - r + 0.33, what, ha="center", va="center", fontsize=10, color=INK)
        if title.startswith("cond"):
            pairs = [((0, 0), (1, 0)), ((1, 1), (0, 1))]
        else:
            pairs = [((0, 1), (0, 0)), ((1, 1), (1, 0))]
        for (r1, c1), (r2, c2) in pairs:
            p1 = (c1 + 0.5 + (0.32 if c1 == c2 else 0), 1 - r1 + (0.5 if r1 == r2 else (0.12 if r1 < r2 else 0.88)))
            p2 = (c2 + 0.5 + (0.32 if c1 == c2 else 0), 1 - r2 + (0.5 if r1 == r2 else (0.88 if r1 < r2 else 0.12)))
            if r1 == r2:
                p1 = (c1 + (0.12 if c1 > c2 else 0.88), 1 - r1 + 0.12)
                p2 = (c2 + (0.88 if c1 > c2 else 0.12), 1 - r2 + 0.12)
            ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="<|-|>", mutation_scale=13, color=MUTED, lw=1.5))
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xticks([0.5, 1.5], ["affirmed", "denied"])
        ax.set_yticks([1.5, 0.5], ["repeats slot 1", "repeats slot 2"])
        ax.tick_params(length=0)
        ax.set_xlabel("polarity of the second sentence")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlim(0, 2)
        ax.set_ylim(-0.55, 2)
        ax.set_title(title, pad=34)
        ax.text(1.0, -0.22, notes[title][0], ha="center", fontsize=10, color=INK)
        ax.text(1.0, -0.42, notes[title][1], ha="center", fontsize=9, color=MUTED)
    fig.suptitle("The eight kinds of premise as two bits; arrows join each valid form to its twin", fontweight="bold")
    fig.tight_layout()
    save(fig, "mca_forms.png")


# ----------------------------------------------------------------------------------------------------------------- 3
def auroc(pos, neg):
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s)) + 1.0
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ridge_fit(X, y, lam=1.0):
    mu = X.mean(0)
    Xc = X - mu
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - y.mean()))
    return lambda Z: (Z - mu) @ w


def toy(d=32, n=3000, alpha=0.8, gamma=0.5, seed=7):
    rng = np.random.default_rng(seed)

    def unit(k):
        v = rng.standard_normal((k, d))
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    R1, R2, R0, IF, THEN, TH = unit(6)

    def premises(k, order):
        P, Q = unit(k), unit(k)
        out = {}
        for kind, S in (("MP", P), ("AC", Q)):
            x1, x2, xs = P + gamma * R1, Q + gamma * R2, S + gamma * R0
            if order == "P first":
                seq = [np.broadcast_to(IF, P.shape), x1, np.broadcast_to(THEN, P.shape), x2, xs,
                       np.broadcast_to(TH, P.shape)]
            else:
                seq = [x2, np.broadcast_to(IF, P.shape), x1, xs, np.broadcast_to(TH, P.shape)]
            T = len(seq)
            w = alpha ** np.arange(T - 1, -1, -1.0)
            w = w / w.sum()
            xi = sum(wi * s for wi, s in zip(w, seq))
            out[kind] = dict(occ=np.hstack([x1, x2, xs]), xi=xi, z=(P, Q, S))
        return out

    def quad(X):
        iu = np.triu_indices(X.shape[1])
        return np.hstack([X, (X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]]])

    res = {}
    for name, orders in (("P first", ["P first"]), ("Q first", ["Q first"]), ("mixed", ["P first", "Q first"])):
        tr = [premises(n // len(orders), o) for o in orders]
        te = [premises(n // len(orders), o) for o in orders]
        y = np.r_[np.ones(n // len(orders) * len(orders)), -np.ones(n // len(orders) * len(orders))]
        for stat, key, f in (("order 1", "occ", lambda X: X), ("mean field, quadratic", "xi", quad)):
            Xtr = np.vstack([f(t[k][key]) for k in ("MP", "AC") for t in tr])
            ytr = np.r_[np.ones(sum(len(t["MP"][key]) for t in tr)), -np.ones(sum(len(t["AC"][key]) for t in tr))]
            s = ridge_fit(Xtr, ytr, lam=10.0)
            pos = np.concatenate([s(f(t["MP"][key])) for t in te])
            neg = np.concatenate([s(f(t["AC"][key])) for t in te])
            res[(stat, name)] = auroc(pos, neg)
        del y

        def match(t, k):
            P, Q, S = t[k]["z"]
            return np.sum(S * P, 1) - np.sum(S * Q, 1)
        pos = np.concatenate([match(t, "MP") for t in te])
        neg = np.concatenate([match(t, "AC") for t in te])
        res[("order 2 match", name)] = auroc(pos, neg)
    return res


def match_noise(d, sig, n=4000, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    for s in sig:
        P = rng.standard_normal((n, d)) / np.sqrt(d)
        Q = rng.standard_normal((n, d)) / np.sqrt(d)
        noise = lambda: s * rng.standard_normal((n, d)) / np.sqrt(d)
        z1, z2 = P + noise(), Q + noise()
        mp = np.sum((P + noise()) * z1, 1) - np.sum((P + noise()) * z2, 1)
        z1b, z2b = P + noise(), Q + noise()
        ac = np.sum((Q + noise()) * z1b, 1) - np.sum((Q + noise()) * z2b, 1)
        out.append(auroc(mp, ac))
    return np.array(out)


def order_toy():
    res = toy()
    for k, v in res.items():
        print("toy", k, round(v, 3))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    stats = ["order 1", "mean field, quadratic", "order 2 match"]
    cols = {"order 1": MUTED, "mean field, quadratic": HOST["l8"], "order 2 match": SENT2}
    names = ["P first", "Q first", "mixed"]
    for i, st in enumerate(stats):
        vals = [res[(st, nm)] for nm in names]
        xs = np.arange(3) + (i - 1) * 0.26
        a.bar(xs, vals, 0.24, color=cols[st], label=st)
        for x, v in zip(xs, vals):
            a.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    a.axhline(0.5, color=INK, lw=0.8, ls=":")
    a.set_xticks(range(3), ["word order P first\n(\"if P, then Q\")", "word order Q first\n(\"Q if P\")",
                            "both orders\nmixed"])
    a.set_ylim(0, 1.12)
    a.set_ylabel("twin AUROC, MP against AC, fresh clauses")
    a.set_title("(a) What each kind of statistic can separate")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    sig = np.linspace(0, 3, 31)
    for d, ls in ((8, ":"), (32, "-"), (128, "--")):
        b.plot(sig, match_noise(d, sig), color=SENT2, ls=ls, lw=2, label=f"effective dimension {d}")
    b.axhline(0.5, color=INK, lw=0.8, ls=":")
    b.set_xlabel("noise of the content code, relative to the clause's own length")
    b.set_ylabel("twin AUROC of the order-2 match")
    b.set_ylim(0.45, 1.03)
    b.set_title("(b) The order-2 match against the code's noise")
    b.legend(frameon=False, loc="lower left")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Synthetic: random clause vectors, no trained model", fontsize=10, color=MUTED, y=1.0)
    fig.tight_layout()
    save(fig, "mca_order_toy.png")


# ----------------------------------------------------------------------------------------------------------------- 4
def carrier():
    D = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    # SR2-NP-L8's trained decays (best checkpoint, sigmoid of xi_module.raw_alpha)
    for al, c in ((0.40, "#BFDBFE"), (0.52, "#93C5FD"), (0.86, "#3B82F6"), (0.984, "#1D4ED8"), (0.996, "#1E3A8A")):
        ax.plot(D, (1 - al) * al ** D, "o-", color=c, ms=4, lw=1.6, label=f"decay {al}")
    env = (1 / (D + 1)) * (D / (D + 1)) ** D
    ax.plot(D, env, color=INK, lw=2.2, label="largest over all decays")
    for b, ls in ((2.0, "--"), (4.0, ":")):
        lift = np.exp(b) * env / (np.exp(b) * env + 1 - env)
        ax.plot(D, lift, color=SENT2, lw=2, ls=ls, label=f"with a content-logit advantage of {b:g}")
    ax.axvspan(3, 5, color="#FEE2E2", alpha=0.7, lw=0)
    ax.text(4, 0.0011, "\"Therefore\" to the\ndecision position:\n3 to 5 tokens", ha="center", fontsize=9.5,
            color=ACT)
    ax.set_yscale("log")
    ax.set_ylim(0.0003, 1.6)
    ax.set_xlabel("distance Δ from the token that carries the match's result, in tokens")
    ax.set_ylabel("weight of that token in the channel")
    ax.set_title("By distance alone a channel keeps at most a tenth of one token; the content logit can lift it")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, -0.02, "Analytic: weight (1 − α)α^Δ of a normalised exponential average over a long context; "
             "with advantage b, p becomes e^b p / (e^b p + 1 − p).", fontsize=9, color=MUTED)
    save(fig, "mca_carrier.png")
    for d in (3, 4, 5):
        print("carrier envelope", d, round(float((1 / (d + 1)) * (d / (d + 1)) ** d), 4))


# ----------------------------------------------------------------------------------------------------------------- 5
def gate():
    A = np.linspace(0.5, 0.999, 400)
    dp = np.sqrt(2) * norm.ppf(A)
    J = 2 * norm.cdf(dp / 2) - 1
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    ax.plot(A, J, color=INK, lw=2.2)
    marks = [(0.50, "conditional pairs at \"Therefore\"\nboth hosts (0.35 to 0.61)", MUTED, (0.53, 0.30)),
             (0.83, "conditional pairs at t*\nSR2-NP-L8, best layer", HOST["l8"], (0.66, 0.62)),
             (0.95, "MT against DA at t*\nGPT-2 W2, block 6", HOST["w2"], (0.80, 0.86))]
    for a, lab, c, xy in marks:
        j = 2 * norm.cdf(np.sqrt(2) * norm.ppf(a) / 2) - 1
        ax.plot([a], [j], "o", color=c, ms=8, zorder=3)
        ax.annotate(f"{lab}\nAUROC {a:.2f}: share {j:.2f}", (a, j), xy, fontsize=9, color=c,
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.8))
        print("gate", a, round(float(j), 3))
    ax.set_xlabel("AUROC of the gate's score, valid premise against twin")
    ax.set_ylabel("largest J = TPR − FPR,\nthe share of a firing's effect that is selective")
    ax.set_xlim(0.48, 1.0)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("A gate's separation caps the selectivity a gated action can reach")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, -0.02, "Analytic: equal-variance Gaussian scores, best threshold. The separations are the reader's "
             "twin AUROCs measured in tests XD and WV-b.", fontsize=9, color=MUTED)
    save(fig, "mca_gate.png")


def norm_flip(d=32, n=4000, alpha=0.8, gamma=0.5, seed=5):
    """Printed check for the text: the squared length of the distance-only summary at "Therefore", one fixed statistic,
    ranks MP above AC with an AUROC below 0.5 in one word order and above it in the other."""
    rng = np.random.default_rng(seed)

    def unit(k):
        v = rng.standard_normal((k, d))
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    R1, R2, R0, IF, THEN, TH = unit(6)
    for order in ("P first", "Q first"):
        P, Q = unit(n), unit(n)
        out = {}
        for kind, S in (("MP", P), ("AC", Q)):
            x1, x2, xs = P + gamma * R1, Q + gamma * R2, S + gamma * R0
            B = lambda v: np.broadcast_to(v, P.shape)
            seq = [B(IF), x1, B(THEN), x2, xs, B(TH)] if order == "P first" else [x2, B(IF), x1, xs, B(TH)]
            w = alpha ** np.arange(len(seq) - 1, -1, -1.0)
            w = w / w.sum()
            xi = sum(a * s for a, s in zip(w, seq))
            out[kind] = np.sum(xi * xi, 1)
        print("norm of the summary,", order, "AUROC MP above AC:", round(auroc(out["MP"], out["AC"]), 3))


if __name__ == "__main__":
    premise()
    forms()
    order_toy()
    carrier()
    gate()
    norm_flip()
