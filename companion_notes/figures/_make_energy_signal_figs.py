"""Figures for capabilities/Energy_Signal_and_Model_Errors.md (CG8), 2026-12-04.

Writes into figures/energy_signal/:
  es_toy_step.png       a one-dimensional token in a landscape of two Gaussian wells, moved by the layer step's
                        splitting (exact damped flow of the quadratic at the step's start, the remainder as a kick at
                        the midpoint): the energy along the trajectory, the per-step anomaly against the friction, and
                        the anomaly against the rate of change of the remainder at two step sizes
  es_score_geometry.png synthetic tokens: what the gain in AUROC over the entropy measures, for a signal that repeats
                        the entropy's information and one that carries information of its own
  es_smoke_ledger.png   the per-layer energy ledger of SR2-NP-L8 and L8-PMX-K16-NP on one batch of the smoke run
                        (signals only, no errors): friction, anomaly and the work across layer boundaries
  es_cg8_gains.png      the CG8 result: each signal's gain in AUROC over the entropy for predicting a top-1 error,
                        with its 95% interval, on both models, beside the top probability as a reference
  es_cg8_room.png       the room the event leaves (2026-12-07, Energy_Signal_Sensitivity_Checks.md): the energy readings
                        beside the top probability and two readings from outside the model, GPT-2 small on the same tokens
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
GREEN, BLUE, RED, PURPLE, GREY, ORANGE = "#22C55E", "#3B82F6", "#EF4444", "#8B5CF6", "#9CA3AF", "#F59E0B"
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
HERE = Path(__file__).resolve().parent
OUT = HERE / "energy_signal"; OUT.mkdir(exist_ok=True)
CG8 = HERE.parents[1] / "notebooks" / "conservative_arch" / "scaleup" / "results" / "cg8"
SMOKE = CG8 / "smoke"   # one batch per model


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


# ---- the toy: one token, two Gaussian wells, the layer step's splitting ----
W_, MU, S_ = np.array([1.0, 0.7]), np.array([-1.2, 1.4]), np.array([0.7, 0.5])
M, GAM = 1.0, 0.1


def V(x):
    return -(W_ * np.exp(-(x - MU) ** 2 / (2 * S_ ** 2))).sum()


def F(x):        # -V'
    e = W_ * np.exp(-(x - MU) ** 2 / (2 * S_ ** 2))
    return -(e * (x - MU) / S_ ** 2).sum()


def V2(x):       # V''
    e = W_ * np.exp(-(x - MU) ** 2 / (2 * S_ ** 2))
    return (e * (1 / S_ ** 2 - (x - MU) ** 2 / S_ ** 4)).sum()


def damped_flow(x, v, x0, k, f0, t):
    """Exact flow of m x'' = f0 - k (x - x0) - gamma m x' for time t (affine system, matrix exponential)."""
    A = np.array([[0.0, 1.0, 0.0], [-k / M, -GAM, (f0 + k * x0) / M], [0.0, 0.0, 0.0]])
    y = expm(A * t) @ np.array([x, v, 1.0])
    return y[0], y[1]


def step(x, v, tau):
    """A-B-A with friction inside the flow: the quadratic of the step's start (its stiff part, k >= 0) exactly,
    the remainder of the force as a kick at the midpoint."""
    k, f0 = max(V2(x), 0.0), F(x)
    xm, vm = damped_flow(x, v, x, k, f0, tau / 2)
    r = F(xm) - (f0 - k * (xm - x))
    rdot = (-V2(xm) + k) * vm                   # d r / dt along the motion at the midpoint
    vm = vm + tau * r / M
    x1, v1 = damped_flow(xm, vm, x, k, f0, tau / 2)
    return x1, v1, abs(rdot)


def energy(x, v):
    return 0.5 * M * v * v + V(x)


def run(x, v, tau, n):
    xs, vs, an, rd = [x], [v], [], []
    for _ in range(n):
        x1, v1, r = step(x, v, tau)
        fric = GAM * M * (v * v + v1 * v1) / 2 * tau
        an.append(abs(energy(x1, v1) - energy(x, v) + fric)); rd.append(r)
        x, v = x1, v1; xs.append(x); vs.append(v)
    return np.array(xs), np.array(vs), np.array(an), np.array(rd)


fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"wspace": 0.3})
xs, vs, an, rd = run(-2.6, 0.9, 1.0, 40)
ax = axs[0]
grid = np.linspace(-3.2, 3.0, 400)
ax.plot(grid, [V(g) for g in grid], color=INK, lw=2, zorder=2)
ax.scatter(xs, [V(x) for x in xs], c=np.arange(len(xs)), cmap="Blues", s=34, edgecolor=INK, lw=0.5, zorder=3)
ax.set_xlabel("position h (one dimension)"); ax.set_ylabel("potential V(h)")
ax.set_title("A token crossing between two wells, step = 1"); style(ax)
ax = axs[1]
E = np.array([energy(x, v) for x, v in zip(xs, vs)])
ax.plot(np.arange(len(E)), E, color=BLUE, lw=2, marker="o", ms=4, label="energy along the step's trajectory")
fr = np.concatenate([[0], np.cumsum([GAM * M * (vs[i] ** 2 + vs[i + 1] ** 2) / 2 for i in range(len(vs) - 1)])])
ax.plot(np.arange(len(E)), E[0] - fr, color=GREY, lw=1.6, ls=(0, (4, 3)), label="what friction alone would leave")
ax.set_xlabel("step"); ax.set_ylabel("energy, kinetic plus potential")
ax.set_title("The step gains energy where the force turns"); style(ax); ax.legend(frameon=False, fontsize=9, loc="upper right")
ax = axs[2]
rng = np.random.default_rng(0)
for tau, c, lab in ((1.0, BLUE, "step 1"), (0.5, ORANGE, "step 1/2")):
    A_, R_ = [], []
    for _ in range(40):
        _, _, a, r = run(rng.uniform(-3, 3), rng.normal(0, 0.8), tau, int(30 / tau))
        A_.append(a); R_.append(r)
    A_, R_ = np.concatenate(A_), np.concatenate(R_)
    ok = (A_ > 1e-12) & (R_ > 1e-6)
    ax.scatter(R_[ok], A_[ok], s=6, color=c, alpha=0.35, lw=0, label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("rate of change of the remainder force at mid-step"); ax.set_ylabel("energy anomaly of the step")
ax.set_title("Anomaly grows with the remainder's change"); style(ax); ax.legend(frameon=False, fontsize=9, markerscale=3, loc="upper left")
save(fig, "es_toy_step.png")

# ---- the score's geometry, on synthetic tokens ----
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

rng = np.random.default_rng(1)
n, nseq = 16384, 32
seq = np.repeat(np.arange(nseq), n // nseq)
d, u = rng.normal(size=n), rng.normal(size=n)
err = rng.random(n) < 1 / (1 + np.exp(-(-0.8 + 1.5 * d + 0.6 * u)))
ent = d + 0.5 * rng.normal(size=n)
s_red = np.exp(d + 0.7 * rng.normal(size=n))      # repeats what the entropy knows
s_own = np.exp(u + 0.7 * rng.normal(size=n))      # carries information of its own


def cv_pred(X):
    pred = np.zeros(n)
    for f in range(5):
        te = seq % 5 == f
        mu, sd = X[~te].mean(0), X[~te].std(0)
        pred[te] = LogisticRegression(max_iter=1000).fit((X[~te] - mu) / sd, err[~te]).predict_proba((X[te] - mu) / sd)[:, 1]
    return pred


p0 = cv_pred(ent[:, None])
preds = {"entropy alone": p0, "entropy + a signal that repeats it": cv_pred(np.stack([ent, np.log(s_red)], 1)),
         "entropy + a signal with its own information": cv_pred(np.stack([ent, np.log(s_own)], 1))}
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.28})
ax = axs[0]
for (lab, p), c in zip(preds.items(), (GREY, BLUE, ORANGE)):
    fpr, tpr, _ = roc_curve(err, p)
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{lab}: AUROC {roc_auc_score(err, p):.3f}")
ax.plot([0, 1], [0, 1], color=GRID, lw=1)
ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate"); ax.set_title("Error detection, synthetic tokens")
style(ax); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax = axs[1]
for j, (lab, c) in enumerate((("a signal that repeats the entropy", BLUE), ("a signal with its own information", ORANGE))):
    p = list(preds.values())[j + 1]
    g = roc_auc_score(err, p) - roc_auc_score(err, p0)
    bs = []
    for _ in range(300):
        pick = rng.choice(nseq, nseq)
        idx = np.concatenate([np.flatnonzero(seq == q) for q in pick])
        bs.append(roc_auc_score(err[idx], p[idx]) - roc_auc_score(err[idx], p0[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    ax.plot([lo, hi], [j, j], color=c, lw=3, solid_capstyle="round"); ax.plot(g, j, "o", color=c, ms=9, mec="white", mew=1.5)
    ax.text(hi + 0.002, j, f"{g:+.3f}", va="center", fontsize=9.5, color=INK)
for x, lab in ((0.01, "0.01"), (0.02, "0.02")):
    ax.axvline(x, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(x, 1.45, lab, ha="center", fontsize=9, color=MUTED)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks([0, 1]); ax.set_yticklabels(["repeats the entropy", "own information"]); ax.set_ylim(-0.6, 1.7)
ax.set_xticks([0, 0.005, 0.01, 0.015, 0.02, 0.025]); ax.set_xticklabels(["0", "0.005", "0.01", "0.015", "0.02", "0.025"])
ax.set_xlabel("gain in AUROC over the entropy, with a 95% interval"); ax.set_title("What the score measures"); style(ax)
save(fig, "es_score_geometry.png")

# ---- the per-layer energy ledger of the smoke run (signals only) ----
fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"wspace": 0.22})
for ax, (stem, title) in zip(axs, (("np", "SR2-NP-L8"), ("pmx", "L8-PMX-K16-NP"))):
    dd = np.load(SMOKE / f"smoke-{stem}_signals.npz")
    m, dH, ki, ko, W = dd["m"], dd["layer_dH"], dd["layer_k_in"], dd["layer_k_out"], dd["layer_W"]
    fric = 0.1 * m * (ki + ko) / 2                      # gamma = 0.1, step 1
    anom = np.abs(dH + fric)
    reg = 0.1 * ki                                        # the registered expected dissipation, without the mass
    L = dH.shape[0]
    rows = (("friction the step should remove", np.median(fric, 1), GREEN, "-"),
            ("anomaly: energy change beyond friction", np.median(anom, 1), RED, "-"),
            ("work across the layer boundary", np.r_[np.median(np.abs(W), 1), np.nan], PURPLE, "-"),
            ("registered expected dissipation (no mass)", np.median(reg, 1), GREY, (0, (4, 3))))
    for lab, y, c, ls in rows:
        ax.plot(np.arange(L), np.where(y > 0, y, np.nan), color=c, lw=2, ls=ls, marker="o", ms=6, mec="white", mew=1.2, label=lab)
    ax.set_yscale("log"); ax.set_xticks(range(L)); ax.set_xlabel("layer"); ax.set_ylabel("median over 2,048 tokens")
    ax.set_title(f"{title}: one batch, signals only"); style(ax)
axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
save(fig, "es_smoke_ledger.png")

# ---- the CG8 result: gain over the entropy for a top-1 error, with the bootstrap interval ----
SC = json.loads((CG8 / "cg8_scores.json").read_text())
ROWS = (("s_E", "registered energy anomaly", BLUE), ("s_Em", "mass-consistent anomaly", GREY),
        ("s_G", "the wells' deflection", BLUE), ("s_K", "stiffest mode", GREY),
        ("s_W", "work across the layer boundary", GREY), ("pmax", "top probability (reference)", ORANGE))
fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, (stem, title) in zip(axs, (("sr2-np-l8", "SR2-NP-L8"), ("l8-pmx-k16-np", "L8-PMX-K16-NP"))):
    r = SC[stem]["top1_wrong"]
    for j, (k, lab, c) in enumerate(ROWS):
        y = len(ROWS) - 1 - j
        if not isinstance(r[k], dict):
            ax.text(0.0005, y, "zero by construction (no wells)", va="center", fontsize=9, color=MUTED); continue
        g, (lo, hi) = r[k]["gain"], r[k]["ci95"]
        ax.plot([lo, hi], [y, y], color=c, lw=3, solid_capstyle="round")
        ax.plot(g, y, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.text(max(hi, g) + 0.0008, y, f"{g:+.4f}", va="center", fontsize=9, color=INK)
    for x, lab in ((0.01, "0.01"), (0.02, "0.02")):
        ax.axvline(x, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(x, len(ROWS) - 0.35, lab, ha="center", fontsize=9, color=MUTED)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-0.003, 0.032); ax.set_ylim(-0.6, len(ROWS) - 0.1)
    ax.set_xlabel("gain in AUROC over the entropy (top-1 error), 95% interval")
    ax.set_title(f"{title}: entropy alone {r['base_auroc']:.3f}"); style(ax)
axs[0].set_yticks(range(len(ROWS))); axs[0].set_yticklabels([lab for _, lab, _ in ROWS][::-1])
for t, (_, _, c) in zip(axs[0].get_yticklabels(), ROWS[::-1]):
    t.set_color(INK if c != GREY else MUTED)
save(fig, "es_cg8_gains.png")

# ---- the room the event leaves: CG8's energy readings beside the output's own and an outside reading ----
SENS = CG8 / "sensitivity"
if (SENS / "cg8_headroom.json").exists():
    HR = json.loads((SENS / "cg8_headroom.json").read_text())
    CK = json.loads((SENS / "cg8_sensitivity_checks.json").read_text())
    ROWS = (("registered energy anomaly", BLUE), ("mass-consistent anomaly", GREY),
            ("every per-layer reading at once", GREY), ("top probability (the output)", ORANGE),
            ("GPT-2's entropy (outside)", PURPLE), ("GPT-2's probability of the model's top-1 token (outside)", PURPLE))
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (stem, title) in zip(axs, (("sr2-np-l8", "SR2-NP-L8"), ("l8-pmx-k16-np", "L8-PMX-K16-NP"))):
        sc, hr, ck = SC[stem]["top1_wrong"], HR[stem]["all"], CK[stem]
        vals = ((sc["s_E"]["gain"], *sc["s_E"]["ci95"]), (sc["s_Em"]["gain"], *sc["s_Em"]["ci95"]),
                tuple(ck["layers_lr_over_H"]), tuple(hr["pmax"]["over_H"]), tuple(hr["ref_H"]["over_H"]),
                tuple(hr["ref_p_top"]["over_H"]))
        for j, ((lab, c), (g, lo, hi)) in enumerate(zip(ROWS, vals)):
            y = len(ROWS) - 1 - j
            ax.plot([lo, hi], [y, y], color=c, lw=3, solid_capstyle="round")
            ax.plot(g, y, "o", color=c, ms=8, mec="white", mew=1.5)
            ax.text(max(hi, g) + 0.0015, y, f"{g:+.4f}", va="center", fontsize=9, color=INK)
        for x, lab in ((0.01, "0.01"), (0.02, "0.02")):
            ax.axvline(x, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(x, len(ROWS) - 0.35, lab, ha="center", fontsize=9, color=MUTED)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlim(-0.004, 0.085); ax.set_ylim(-0.6, len(ROWS) - 0.1)
        ax.set_xlabel("gain in AUROC over the entropy (top-1 error), 95% interval")
        ax.set_title(f"{title}: entropy alone {sc['base_auroc']:.3f}"); style(ax)
    axs[0].set_yticks(range(len(ROWS))); axs[0].set_yticklabels([lab for lab, _ in ROWS][::-1])
    save(fig, "es_cg8_room.png")
