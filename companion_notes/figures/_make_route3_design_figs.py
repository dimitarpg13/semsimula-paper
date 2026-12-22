"""Figures for productization/route3_design/ (2026-12-05).

Reads notebooks/conservative_arch/scaleup/results/eigensolve_routes/ (routes.json: the per-layer omega dt of SR2-NP-L8's
best checkpoint; gpu_g4_sr2np_l8_2b_session2_output.txt and gpu_a100_sr2np_l8_2b_session3_output.txt: the G4 and A100
route timings) and results/route3_switch/ (route3_switch.json: the gradient cosines; gpu_a100_sr2np_l8_2b_session3_output.txt:
the A100 switch timing). Computes the rest. Writes into figures/route3_design/:
  rd_series_bound.png     left, the majorant rho^n / n! of the series' terms for five values of rho, with float32's
                          unit roundoff and the 20-term mark; right, the number of terms the bound needs for float32,
                          against rho, for one piece and for two
  rd_omega_tau.png        per layer of SR2-NP-L8, the quantiles of omega tau (top mode, half step) over the tokens,
                          against the largest omega tau for which 20 terms meet float32 by the bound
  rd_toy_check.png        the series in float32 against the exact flow from the float64 eigendecomposition, on a random
                          factor G (d = 384, P = 32) scaled to four stiffnesses: the error in the stiffest mode,
                          relative to the size of its first terms, largest over 64 tokens, against the number of
                          terms, and with four pieces at the stiffest
  rd_gpu_timing.png       left, the G4 and A100 timing of the part of one layer step each route replaces, per
                          micro-batch; right, the A100 whole forward and backward pass with route 3's switch off and on
  rd_grad_cosines.png     cosine between each variant's gradient and the current scheme's, by clip group
  rd_split_error.png      the splitting-error test (2026-12-21, results/splitting_error/splitting_error.json): per
                          layer, the median and 90th percentile over the tokens of each step's error against the fine-step
                          reference, e_h and e_v; the reference's own error and the current-versus-series reference gap
  rd_split_ratio.png      the same test, from the per-token batch files: left, per layer, the series step's error over
                          the current step's, token by token (median, quartiles, 5th to 95th percentiles), with the
                          share of tokens on which the series step is closer; right, the half-step factor of both steps
                          against the band of SPL2 and the asymptotic quarter
  rd_split_sweep.png      the same test's convergence sweep (sweep.json, one window): per layer, the median e_h of the
                          current step, the series step and the current step in the book's palindromic order
                          (eq:gx-palindrome, SR1) at n = 1 to 32 sub-steps against the reference, with slopes 1/n and 1/n^2

Run with no argument for every figure, or with names (bound, omega, toy, gpu, grad, split) for some.
"""
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE, RED, LIGHT = "#2a78d6", "#eb6834", "#e34948", "#c9c8c3"
BLUES = ["#b9d3f2", "#8ab6ea", "#5a96df", "#2a78d6", "#174f96"]          # one hue, light to dark (magnitude)
HERE = Path(__file__).resolve().parent
OUT = HERE / "route3_design"; OUT.mkdir(exist_ok=True)
SC = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
U32 = 2.0 ** -24                                                          # float32 unit roundoff
GAMMA, TAU = 0.1, 0.5                                                     # SR2-NP-L8: friction, half step


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax, grid=True, axis="both"):
    if grid:
        ax.grid(True, axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


def rho_of(omega_tau, gamma_tau=GAMMA * TAU):
    """The majorant's ratio for one mode: rho = gamma tau / 2 + sqrt(gamma^2 tau^2 / 4 + omega^2 tau^2)."""
    return 0.5 * gamma_tau + math.sqrt(0.25 * gamma_tau ** 2 + omega_tau ** 2)


def bound(rho, n):
    """The truncation bound after n terms, relative to the majorant's constant: rho^n e^rho / n!."""
    return math.exp(n * math.log(rho) + rho - math.lgamma(n + 1)) if rho > 0 else 0.0


def terms_needed(rho, tol=U32):
    n = 2
    while bound(rho, n) > tol:
        n += 1
    return n


# ----------------------------------------------------------------------------------------------------------------
def fig_series_bound():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.4))
    n = np.arange(0, 41)
    for rho, c in zip((0.5, 1.0, 2.0, 3.0, 4.0), BLUES):
        y = [math.exp(k * math.log(rho) - math.lgamma(k + 1)) for k in n]
        a.semilogy(n, y, color=c, lw=2, label=rf"$\rho = {rho:g}$")
    a.axhline(U32, color=RED, lw=1.2, ls="--"); a.text(0.5, U32 * 0.02, "float32 unit roundoff", color=RED, ha="left")
    a.axvline(20, color=MUTED, lw=1, ls=":"); a.text(20.5, 1e-24, "20 terms", color=MUTED)
    a.set_ylim(1e-26, 1e2); a.set_xlabel("term index n"); a.set_ylabel(r"$\rho^n / n!$")
    a.set_title("The majorant of the n-th term"); a.legend(frameon=False, fontsize=9); style(a)

    r = np.linspace(0.05, 8, 300)
    a1 = [terms_needed(x) for x in r]
    a2 = [2 * terms_needed(x / 2) for x in r]
    b.plot(r, a1, color=BLUE, lw=2, label="one piece: terms")
    b.plot(r, a2, color=ORANGE, lw=2, label="two pieces: terms in all (both pieces)")
    b.axhline(20, color=MUTED, lw=1, ls=":"); b.text(0.1, 21, "20 terms", color=MUTED)
    r20 = max(x for x in np.linspace(0.05, 8, 4000) if terms_needed(x) <= 20)
    b.axvline(r20, color=BLUE, lw=1, ls="--")
    b.text(r20 + 0.08, 4, rf"20 terms suffice up to $\rho \approx {r20:.2f}$", color=BLUE)
    rmax = rho_of(1.99)
    b.plot([rmax], [terms_needed(rmax)], "o", color=INK, ms=8)
    b.annotate(rf"SR2-NP-L8, largest $\omega\tau$ = 1.99" + "\n" + rf"($\rho$ = {rmax:.2f}): {terms_needed(rmax)} terms",
               (rmax, terms_needed(rmax)), xytext=(3.6, 10), color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    b.set_xlabel(r"$\rho$ (about $\omega\tau$ of the stiffest mode)"); b.set_ylabel("terms for float32, by the bound")
    b.set_title("How many terms the bound asks for"); b.legend(frameon=False, fontsize=9, loc="upper left"); style(b)
    save(fig, "rd_series_bound.png")
    return r20


def fig_omega_tau(r20):
    r = json.loads((SC / "eigensolve_routes/routes.json").read_text())
    layers = sorted(int(k) for k in r["layers"])
    qs = np.array([r["layers"][str(l)]["wdt_top"]["q"] for l in layers]) / 2.0   # omega dt -> omega tau
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    labels = ["median", "90th percentile", "99th percentile", "largest"]
    for j, (lab, c) in enumerate(zip(labels, BLUES[1:])):
        ax.plot(layers, qs[:, j], "-o", color=c, lw=2, ms=6, label=lab)
    lim = r20 - 0.5 * GAMMA * TAU                                          # invert rho_of approximately
    ax.axhline(lim, color=RED, lw=1.2, ls="--")
    ax.text(7.1, lim + 0.05, f"20 terms meet float32 by the bound\nup to about {lim:.2f}", color=RED, ha="right",
            va="bottom", fontsize=9)
    ax.set_xticks(layers); ax.set_xlabel("layer"); ax.set_ylabel(r"$\omega\tau$ of the top mode")
    ax.set_ylim(0, lim + 0.7)
    ax.set_title(r"SR2-NP-L8: $\omega\tau$ over the tokens, by layer (16 windows)")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); style(ax)
    save(fig, "rd_omega_tau.png")


# ----------------------------------------------------------------------------------------------------------------
def exact_flow(G, v, a, m, gamma, tau):
    """Float64: the exact flow of x'' = a - gamma x' - (G G^T / m) x over tau, x(0) = 0, x'(0) = v, from the
    eigendecomposition of M = G^T G (each mode a damped oscillator in closed form, the complement a damped free
    particle). G (n, d, P), v and a (n, d), m (n, 1)."""
    G, v, a, m = (t.astype(np.float64) for t in (G, v, a, m))
    lam, V = np.linalg.eigh(np.einsum("ndp,ndq->npq", G, G))
    U = np.einsum("ndp,npq->ndq", G, V) / np.sqrt(np.clip(lam, 1e-300, None))[:, None, :]
    w2 = lam / m                                                          # omega^2 per mode
    # damped frequency, imaginary for an over-damped mode: cos(r tau) and sin(r tau) / r are even in r, so the
    # complex evaluation gives the hyperbolic forms there and is real
    r = np.sqrt((w2 - 0.25 * gamma ** 2).astype(complex))
    e = math.exp(-0.5 * gamma * tau)
    S = np.where(np.abs(r) > 0, np.sin(r * tau) / np.where(np.abs(r) > 0, r, 1), tau).real
    C = np.cos(r * tau).real
    E11, E12, E22 = e * (C + 0.5 * gamma * S), e * S, e * (C - 0.5 * gamma * S)
    Q = (1 - E11) / w2
    vz, az = np.einsum("ndq,nd->nq", U, v), np.einsum("ndq,nd->nq", U, a)
    vc, ac = v - np.einsum("ndq,nq->nd", U, vz), a - np.einsum("ndq,nq->nd", U, az)
    A = (1 - math.exp(-gamma * tau)) / gamma
    B = (gamma * tau - 1 + math.exp(-gamma * tau)) / gamma ** 2
    x = np.einsum("ndq,nq->nd", U, E12 * vz + Q * az) + A * vc + B * ac
    vel = np.einsum("ndq,nq->nd", U, E22 * vz + E12 * az) + math.exp(-gamma * tau) * vc + A * ac
    return x, vel


def series_flow(G, v, a, m, gamma, tau, n_terms, pieces=1, dtype=np.float32):
    """The route-3 series in `dtype`, the same recurrence as cfc_baoab.lowrank_series_damped_substep."""
    G, v, a, m = (t.astype(dtype) for t in (G, v, a, m))
    M = np.einsum("ndp,ndq->npq", G, G)
    sv, sa = np.einsum("ndp,nd->np", G, v), np.einsum("ndp,nd->np", G, a)
    t = tau / pieces
    k2 = (t * t / m).astype(dtype)
    xa = xb = 0.0; xc = None; va, vb, vc = 1.0, 0.0, None
    for _ in range(pieces):
        am, an, bm, bn = xa, t * va, xb, t * vb
        cm, cn = xc, (None if vc is None else (t * vc).astype(dtype))
        A, B, Ad, Bd = am + an, bm + bn, an, bn
        Cs = cm if cn is None else (cn if cm is None else cm + cn)
        Cd = cn
        for k in range(n_terms - 1):
            den = (k + 2) * (k + 1)
            anew = -gamma * t * (k + 1) * an / den
            bnew = ((t * t) if k == 0 else 0.0) / den - gamma * t * (k + 1) * bn / den
            src = (am * sv + bm * sa).astype(dtype)
            if cm is not None:
                src = src + np.einsum("npq,nq->np", M, cm)
            cnew = (-k2 * src / den).astype(dtype)
            if cn is not None:
                cnew = (cnew - dtype(gamma * t * (k + 1) / den) * cn).astype(dtype)
            am, an, bm, bn, cm, cn = an, anew, bn, bnew, cn, cnew
            A, B, Ad, Bd = A + anew, B + bnew, Ad + (k + 2) * anew, Bd + (k + 2) * bnew
            Cs = cnew if Cs is None else Cs + cnew
            Cd = (k + 2) * cnew if Cd is None else Cd + (k + 2) * cnew
        xa, xb, xc = A, B, Cs
        va, vb, vc = Ad / t, Bd / t, (Cd / t).astype(dtype)
    x = dtype(xa) * v + dtype(xb) * a + np.einsum("ndp,np->nd", G, xc)
    vel = dtype(va) * v + dtype(vb) * a + np.einsum("ndp,np->nd", G, vc)
    return x, vel


def fig_toy_check():
    """The stiffest mode is where the series has to work: its error, relative to the size of its first terms
    (tau |u1.v| + tau^2 |u1.a| for the displacement, |u1.v| + tau |u1.a| for the velocity), largest over tokens."""
    rng = np.random.default_rng(20261205)
    n, d, P = 64, 384, 32
    G0 = rng.standard_normal((n, d, P)) / math.sqrt(d)
    sv = np.geomspace(1.0, 0.03, P)                                       # a spread of stiffnesses, as in a bank
    Uq, _ = np.linalg.qr(rng.standard_normal((n, P, P)))
    G0 = np.einsum("ndp,npq->ndq", G0, Uq * sv[None, None, :])
    v = rng.standard_normal((n, d)); a = rng.standard_normal((n, d)); m = rng.uniform(0.5, 2.0, (n, 1))
    lam_max = np.linalg.eigvalsh(np.einsum("ndp,ndq->npq", G0, G0)).max(-1)
    terms = list(range(2, 41))
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    rows = {}

    def err(G, xe, ve, N, pieces):
        lam, V = np.linalg.eigh(np.einsum("ndp,ndq->npq", G, G))
        u1 = np.einsum("ndp,np->nd", G, V[:, :, -1]) / np.sqrt(lam[:, -1])[:, None]
        uv, ua = np.abs((u1 * v).sum(-1)), np.abs((u1 * a).sum(-1))
        xs, vs = series_flow(G, v, a, m, GAMMA, TAU, N, pieces)
        ex = np.abs((u1 * (xs - xe)).sum(-1)) / (TAU * uv + TAU ** 2 * ua)
        ev = np.abs((u1 * (vs - ve)).sum(-1)) / (uv + TAU * ua)
        return float(max(ex.max(), ev.max()))

    for wt, c in zip((0.5, 2.0, 4.0, 8.0), BLUES[1:]):
        s = wt / (TAU * np.sqrt(lam_max / m[:, 0]))                       # each token's stiffest omega tau = wt
        G = G0 * s[:, None, None]
        xe, ve = exact_flow(G, v, a, m, GAMMA, TAU)
        rows[wt] = [err(G, xe, ve, N, 1) for N in terms]
        ax.semilogy(terms, rows[wt], "-", color=c, lw=2, label=rf"$\omega\tau$ = {wt:g}, one piece")
        if wt == 8.0:
            rows["8x4"] = [err(G, xe, ve, N, 4) for N in terms]
            ax.semilogy(terms, rows["8x4"], "--", color=ORANGE, lw=2, label=r"$\omega\tau$ = 8, four pieces")
    ax.axhline(U32, color=RED, lw=1.2, ls="--"); ax.text(40, U32 * 0.35, "float32 unit roundoff", color=RED, ha="right")
    ax.axvline(20, color=MUTED, lw=1, ls=":"); ax.text(20.4, 3e4, "20 terms", color=MUTED)
    ax.set_ylim(1e-8, 1e6); ax.set_xlabel("terms per piece")
    ax.set_ylabel("error in the stiffest mode,\nrelative to its first terms")
    ax.set_title("The series in float32 against the exact flow (float64 eigendecomposition)")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); style(ax)
    save(fig, "rd_toy_check.png")
    summary = {str(k): {str(N): f"{v[terms.index(N)]:.1e}" for N in (12, 20, 30)} for k, v in rows.items()}
    print("toy check, stiffest-mode error at 12, 20 and 30 terms:", json.dumps(summary))
    return summary


# ----------------------------------------------------------------------------------------------------------------
def fig_gpu_timing():
    def routes(name):
        txt = (SC / "eigensolve_routes" / name).read_text()
        return {k: float(v) for k, v in re.findall(
            r"^\s+(gram_svd|current|dom3|r3)\s+[\d.]+ ms per layer call\s+([\d.]+) ms", txt, re.M)}
    g4 = routes("gpu_g4_sr2np_l8_2b_session2_output.txt")
    a100 = routes("gpu_a100_sr2np_l8_2b_session3_output.txt")
    sw_txt = (SC / "route3_switch/gpu_a100_sr2np_l8_2b_session3_output.txt").read_text()
    sw = {k: (float(t), float(x)) for k, t, x in re.findall(
        r"^\s+(off|series|series_live)\s+([\d.]+) s per forward \+ backward\s+([\d.]+) times", sw_txt, re.M)}
    rows = [("current: SVD solve and the two A substeps", "current"),
            ("of which the Gram matrix and SVD alone", "gram_svd"),
            ("route 2: the 3 strongest wells' block", "dom3"),
            ("route 3: the two A substeps by the series", "r3")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.0, 3.8), gridspec_kw={"width_ratios": [1.9, 1.0]})
    y = np.arange(len(rows))[::-1].astype(float)
    h = 0.36
    for off, (card, ms, col) in zip((h / 2, -h / 2), (("A100 80 GB", a100, BLUE), ("G4 (RTX PRO 6000)", g4, ORANGE))):
        vals = [ms[k] for _, k in rows]
        ax.barh(y + off, vals, color=col, height=h, edgecolor="white", linewidth=2, label=card)
        for yi, v in zip(y + off, vals):
            ax.text(v + 15, yi, f"{v:,.1f}", va="center", color=INK, fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("ms per micro-batch (8 layers, 8,192 tokens), forward and backward")
    ax.set_xlim(0, 1350)
    ax.set_title("The part of the layer step each route replaces")
    ax.legend(loc="lower right", frameon=False)
    style(ax, axis="x")
    labels = [("switch off (current solve)", "off"), ("route 3, operator detached", "series"),
              ("route 3, operator live", "series_live")]
    yb = np.arange(len(labels))[::-1].astype(float)
    vals = [sw[k][0] for _, k in labels]
    bx.barh(yb, vals, color=BLUE, height=0.55, edgecolor="white", linewidth=2)
    for yi, (_, k) in zip(yb, labels):
        bx.text(sw[k][0] + 0.015, yi, f"{sw[k][0]:.3f} s  ({sw[k][1]:.2f}x)", va="center", color=INK, fontsize=9.5)
    bx.set_yticks(yb); bx.set_yticklabels([l[0] for l in labels])
    bx.set_xlabel("s per forward and backward pass")
    bx.set_xlim(0, 1.35)
    bx.set_title("A100 80 GB: the whole pass, 16 x 512 tokens")
    style(bx, axis="x")
    fig.tight_layout()
    save(fig, "rd_gpu_timing.png")


def fig_grad_cosines():
    r = json.loads((SC / "route3_switch/route3_switch.json").read_text())
    groups = ["V_theta", "depth_code", "xi_module", "E", "P", "lm_head"]
    labels = [r"$V_\theta$ (the well bank)", "depth_code", "xi_module (channels)", "E (embedding)",
              "P (positions)", "lm_head"]
    variants = [("prototype_vs_trained", "the CPU prototype", ORANGE, "s"),
                ("switch_vs_trained", "the switch, operator detached", BLUES[1], "o"),
                ("live_vs_trained", "the switch, operator live", BLUES[4], "D")]
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    y = np.arange(len(groups) + 1)[::-1]
    for key, lab, c, mk in variants:
        cos = [r[key]["grad_by_group"][g]["cos"] for g in groups] + [r[key]["grad_cos_all"]]
        ax.plot(cos, y, mk, color=c, ms=8, label=lab, ls="none")
    ax.set_yticks(y); ax.set_yticklabels(labels + ["whole gradient"])
    ax.axvline(1.0, color=MUTED, lw=1, ls=":")
    ax.set_xlim(0.82, 1.005); ax.set_xlabel("cosine with the current scheme's gradient")
    ax.set_title("Which gradient route 3 gives, by clip group (SR2-NP-L8, one window)")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3); style(ax, axis="x")
    save(fig, "rd_grad_cosines.png")


SPL = SC / "splitting_error"
STEPS = [("cur", "current step (A B O A)", ORANGE, "o", "-"), ("ser", "series step (A B A)", BLUES[4], "D", "-"),
         ("cur2", "current, two half steps", ORANGE, "o", ":"), ("ser2", "series, two half steps", BLUES[4], "D", ":"),
         ("ref", "reference: n = 64 against 128", MUTED, "s", "--"),
         ("c_vs_s", "current against series at n = 64", LIGHT, "^", "--")]


def fig_split_error():
    r = json.loads((SPL / "splitting_error.json").read_text())
    lay = sorted(int(k) for k in r["layers"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
    for ax, e, name in zip(axes, ("h", "v"), (r"$e_h$, position", r"$e_v$, velocity")):
        for key, lab, c, mk, ls in STEPS:
            q = np.array([r["layers"][str(l)]["quantiles"][f"{key}_{e}"] for l in lay])
            dx = {"cur": -0.08, "ser": 0.08, "cur2": -0.08, "ser2": 0.08}.get(key, 0.0)
            ax.plot(np.array(lay) + dx, q[:, 0], marker=mk, color=c, ls=ls, lw=1.6, ms=6, label=lab)
            if key in ("cur", "ser"):
                ax.vlines(np.array(lay) + dx, q[:, 0], q[:, 1], color=c, lw=1.2, alpha=0.7)
        ax.set_yscale("log"); ax.set_xticks(lay); ax.set_xlabel("layer")
        ax.set_title(f"{name}: one step's error against the flow"); style(ax)
    axes[0].set_ylabel("error / the reference's move")
    fig.text(0.5, 0.005, "markers: median over the tokens; bars: up to the 90th percentile", ha="center", fontsize=8.5, color=MUTED)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(1.08, -0.15), ncol=3)
    save(fig, "rd_split_error.png")


def fig_split_ratio():
    r = json.loads((SPL / "splitting_error.json").read_text())
    data = {}
    for f in sorted(SPL.glob("batch*.npz")):
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k != "val":
                l, name = k.split("/", 1)
                data.setdefault(int(l), {}).setdefault(name, []).append(z[k])
    lay = sorted(data)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for e, c, dx in (("h", BLUES[4], -0.12), ("v", ORANGE, 0.12)):
        for l in lay:
            ratio = np.concatenate(data[l][f"ser_{e}"]) / np.concatenate(data[l][f"cur_{e}"])
            p5, p25, p50, p75, p95 = np.quantile(ratio, [0.05, 0.25, 0.5, 0.75, 0.95])
            ax.vlines(l + dx, p5, p95, color=c, lw=1.0)
            ax.vlines(l + dx, p25, p75, color=c, lw=5.0, alpha=0.55)
            ax.plot(l + dx, p50, "o", color=c, ms=5, label=(rf"$e_{e}$" if l == lay[0] else None))
        for l in lay:
            sh = r["layers"][str(l)][f"share_ser_closer_{e}"] * 100
            ax.text(l + dx, 0.97 if e == "h" else 0.92, f"{sh:.0f}%", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=7.5, color=c)
    ax.axhline(1.0, color=MUTED, lw=1, ls=":")
    ax.set_xticks(lay); ax.set_xlabel("layer  (figures at the top: share of tokens on which the series step is closer)")
    ax.set_ylabel("series error / current error, per token")
    ax.set_title("Which step is closer, token by token", pad=18)
    ax.legend(frameon=False, fontsize=9, loc="lower left"); style(ax, axis="y")
    ax = axes[1]
    ax.axhspan(1 / 6, 1 / 3, color=GRID, alpha=0.8, label="SPL2 band, 1/6 to 1/3")
    ax.axhline(0.25, color=MUTED, lw=1, ls=":", label="third-order local error, 1/4")
    for key, lab, c, mk in (("cur", "current", ORANGE, "o"), ("ser", "series", BLUES[4], "D")):
        for e, ls in (("h", "-"), ("v", "--")):
            y = [r["layers"][str(l)][f"order_{key}_{e}"] for l in lay]
            ax.plot(lay, y, marker=mk, color=c, ls=ls, ms=5, lw=1.4, label=rf"{lab}, $e_{e}$")
    ax.set_xticks(lay); ax.set_xlabel("layer"); ax.set_ylabel("two half steps' median error / one step's")
    ax.set_title("The regime: halving the step"); ax.legend(frameon=False, fontsize=8, ncol=2); style(ax)
    save(fig, "rd_split_ratio.png")


def fig_split_sweep():
    r = json.loads((SPL / "sweep.json").read_text())
    ns = np.array(r["n"])
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2), sharex=True)
    for ax, (lay, d) in zip(axes.flat, sorted(r["layers"].items(), key=lambda kv: int(kv[0]))):
        for key, lab, c, mk, ls in (("cur", "current step (A B O A, as trained)", ORANGE, "o", "-"),
                                    ("ser", "series step (A B A)", BLUES[4], "D", "-"),
                                    ("pal", "current step, palindromic order (SR1)", BLUES[1], "s", "--")):
            ax.loglog(ns, [d[f"{key}_{n}"][0] for n in ns], marker=mk, color=c, ls=ls, lw=1.5, ms=4.5, label=lab)
        y0 = d["ser_8"][0]
        ax.loglog(ns[3:], y0 * (8.0 / ns[3:]) ** 2, color=MUTED, lw=0.9, ls=":")
        y1 = d["cur_8"][0]
        ax.loglog(ns[3:], y1 * (8.0 / ns[3:]), color=MUTED, lw=0.9, ls="-.")
        ax.set_title(f"layer {lay}", fontsize=10.5); style(ax)
        ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.minorticks_off()
    for ax in axes[1]:
        ax.set_xlabel("sub-steps per layer step, n")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"median $e_h$")
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=MUTED, ls="-.", lw=0.9), plt.Line2D([], [], color=MUTED, ls=":", lw=0.9)]
    l += ["slope 1/n (first order)", r"slope 1/n$^2$ (second order)"]
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Convergence to the layer's frozen flow (SR2-NP-L8, one window of 512 tokens)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "rd_split_sweep.png")


if __name__ == "__main__":
    import sys
    want = set(sys.argv[1:]) or {"bound", "omega", "toy", "gpu", "grad", "split"}
    if want & {"bound", "omega"}:
        r20 = fig_series_bound()
        if "omega" in want:
            fig_omega_tau(r20)
    if "toy" in want:
        fig_toy_check()
    if "gpu" in want:
        fig_gpu_timing()
    if "grad" in want:
        fig_grad_cosines()
    if "split" in want:
        fig_split_error()
        fig_split_ratio()
        fig_split_sweep()
