"""Figures and numerical checks for pair_reaction/tech_report/ (2026-12-31).

Writes into figures/pair_reaction/:
  pr_laws_schematic.png   SCHEMATIC. Who pushes whom under the one-way law, under a mutual force on the whole sequence,
                          and under the mutual law with every prefix settled apart.
  pr_cost.png             EXACT COUNTS. Pair evaluations per layer against the sequence length for the one-way law, the
                          mutual law, and the mutual law with a revision horizon of 4 and of 16 tokens.
  pr_reaction_enters.png  COMPUTED ON RANDOM WEIGHTS. Where the reaction reaches a prediction: by position and number of
                          layers, and by the strength of the pair energy with the context read and with it cut.
  pr_three_tokens_toy.png TOY SIMULATION. Three tokens in a plane under three force laws, and the motion of their centre.
  pr_energy_books.png     TOY SIMULATION. The energy balance of the same three tokens under the mutual and the one-way law.
  pr_kernel_fields.png    COMPUTED FROM THE FORMULAS. The force a source exerts on a probe token for three kernels, and the
                          dot-product kernel on a circle against a Gaussian of the distance.
  pr_accounting.png       COMPUTED ON RANDOM WEIGHTS. Four balances (pair forces of a prefix, forces inside a structure,
                          forces between two structures, symmetry of the force field's Jacobian) for three laws and two
                          forms of the pair potential.

CHECK lines verify, before any figure is drawn, each identity the report states. No model is trained and no data is read.
The harness model is notebooks/conservative_arch/pair_reaction/model_pair_reaction.py, on random weights, double precision.
"""
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GREY, GRID = "#1F2937", "#6B7280", "#9CA3AF", "#E5E7EB"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # fixed order, as in the other figure sets
HERE = Path(__file__).resolve().parent
OUT = HERE / "pair_reaction"; OUT.mkdir(exist_ok=True)
PR = HERE.parents[1] / "notebooks/conservative_arch/pair_reaction"
sys.path.insert(0, str(PR))
import model_pair_reaction as M          # noqa: E402
import checks as C                       # noqa: E402

torch.set_default_dtype(torch.float64)
FAILS = []


def check(name, ok, text):
    print(f'CHECK [{"ok" if ok else "FAIL"}] {name}: {text}', flush=True)
    if not ok:
        FAILS.append(name)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax, grid=True):
    if grid:
        ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=MUTED)


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


# =====================================================================================================================
# 1. SCHEMATIC: who pushes whom
# =====================================================================================================================
def fig_laws():
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 6.4), gridspec_kw={"width_ratios": [1, 1, 1.45]})
    n = 5
    xs = np.arange(1, n + 1, dtype=float)

    def tokens(ax, y, upto=n, read=None, faded_from=None):
        for i, x in enumerate(xs, start=1):
            if i > upto:
                continue
            fc = "white"
            ec = INK
            if read == i:
                fc = "#FDE7DC"
            if faded_from is not None and i >= faded_from:
                ec = GREY
            ax.add_patch(plt.Circle((x, y), 0.17, fc=fc, ec=ec, lw=1.6, zorder=3))
            ax.text(x, y, str(i), ha="center", va="center", fontsize=10, color=ec, zorder=4)

    def arc(ax, x0, x1, y, color, up=True, lw=1.5, ls="-", alpha=1.0):
        rad = (0.45 if up else -0.45) * (1 if x1 > x0 else -1)
        ax.annotate("", xy=(x1, y + (0.17 if up else -0.17)), xytext=(x0, y + (0.17 if up else -0.17)),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, alpha=alpha,
                                    connectionstyle=f"arc3,rad={-rad}", shrinkA=1, shrinkB=1), zorder=2)

    # (a) one-way
    ax = axes[0]
    tokens(ax, 0.0)
    for t in range(2, n + 1):
        for s in range(1, t):
            arc(ax, xs[s - 1], xs[t - 1], 0.0, BLUE, up=True, lw=1.2)
    ax.set_title("One-way law", loc="left")
    ax.text(1, -0.75, "action only: every arrow points\nfrom an earlier token to a later one.\nOne pass serves every prediction.",
            fontsize=9.5, color=MUTED, va="top")
    # (b) mutual on the whole sequence
    ax = axes[1]
    tokens(ax, 0.0)
    for t in range(2, n + 1):
        for s in range(1, t):
            arc(ax, xs[s - 1], xs[t - 1], 0.0, BLUE, up=True, lw=1.2)
            arc(ax, xs[t - 1], xs[s - 1], 0.0, ORANGE, up=False, lw=1.2)
    ax.set_title("Mutual force, whole sequence", loc="left")
    ax.text(1, -1.45, "reaction added in one pass: token 3 is\npushed by tokens 4 and 5, which come\nafter the token it predicts.\nNot a causal predictor.",
            fontsize=9.5, color=MUTED, va="top")
    # (c) mutual, per prefix
    ax = axes[2]
    row_y = {2: 3.3, 3: 1.75, 4: -0.25, 5: -2.75}
    for p in range(2, n + 1):
        y = row_y[p]
        tokens(ax, y, upto=p, read=p)
        for t in range(2, p + 1):
            for s in range(1, t):
                arc(ax, xs[s - 1], xs[t - 1], y, BLUE, up=True, lw=1.0)
                arc(ax, xs[t - 1], xs[s - 1], y, ORANGE, up=False, lw=1.0)
        ax.text(n + 0.55, y, f"prefix {p}: reads token {p},\npredicts token {p + 1}", fontsize=9, color=MUTED, va="center")
    ax.set_title("Mutual law, every prefix settled apart", loc="left")
    for ax, (lo, hi) in zip(axes, [(-4.4, 4.2), (-4.4, 4.2), (-4.4, 4.2)]):
        ax.set_xlim(0.4, n + (2.9 if ax is axes[2] else 0.6)); ax.set_ylim(lo, hi)
        ax.set_aspect("equal"); ax.axis("off")
    axes[0].plot([], [], color=BLUE, lw=1.6, label="action: on the later token")
    axes[0].plot([], [], color=ORANGE, lw=1.6, label="reaction: on the earlier token")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("Schematic: which token is pushed by which, five tokens", x=0.02, y=0.97, ha="left", fontsize=12.5,
                 fontweight="bold")
    save(fig, "pr_laws_schematic.png")


# =====================================================================================================================
# 2. EXACT COUNTS: the cost
# =====================================================================================================================
def pairs_oneway(T):
    return T * (T - 1) // 2


def pairs_mutual(T):
    return (T - 1) * T * (T + 1) // 6


def pairs_horizon(T, w):
    """Prefix p settles its last min(p, w) tokens mutually and lets the committed earlier tokens act on them."""
    tot = 0
    for p in range(1, T + 1):
        live = min(p, w)
        tot += live * (live - 1) // 2 + live * (p - live)
    return tot


def fig_cost():
    for T in (2, 5, 32, 100):
        brute = sum(1 for p in range(1, T + 1) for t in range(1, p + 1) for s in range(1, t))
        triples = sum(1 for p in range(1, T + 1) for u in range(1, p + 1) for t in range(1, u))
        check(f"cost T={T}", brute == pairs_mutual(T) == triples and pairs_horizon(T, 1) == pairs_oneway(T)
              and pairs_horizon(T, T) == pairs_mutual(T),
              f"prefix pairs {brute} = (T-1)T(T+1)/6 = {pairs_mutual(T)}; horizon 1 = one-way {pairs_oneway(T)}; horizon T = mutual")
    check("cost ratio", pairs_mutual(32) * 3 == pairs_oneway(32) * 33 and pairs_mutual(1024) * 3 == pairs_oneway(1024) * 1025,
          f"ratio (T+1)/3: {pairs_mutual(32) / pairs_oneway(32):.1f} at 32, {pairs_mutual(1024) / pairs_oneway(1024):.1f} at 1,024")
    Ts = np.unique(np.round(np.logspace(np.log10(8), np.log10(1024), 40)).astype(int))
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    series = [("one-way law", [pairs_oneway(int(T)) for T in Ts], BLUE, "-"),
              ("mutual, horizon 4", [pairs_horizon(int(T), 4) for T in Ts], AQUA, "-"),
              ("mutual, horizon 16", [pairs_horizon(int(T), 16) for T in Ts], YELLOW, "-"),
              ("mutual law, every prefix", [pairs_mutual(int(T)) for T in Ts], ORANGE, "-")]
    for name, ys, col, ls in series:
        ax.plot(Ts, ys, color=col, lw=2.0, ls=ls)
        ax.text(Ts[-1] * 1.06, ys[-1], name, color=INK, fontsize=10, va="center")
    for T in (32, 1024):
        ax.plot([T, T], [pairs_oneway(T), pairs_mutual(T)], color=GREY, lw=1.0, ls=":")
    ax.text(150, 1.6e3, "mutual law against the one-way law:\n"
            f"{pairs_mutual(32) / pairs_oneway(32):.0f} times the count at 32 tokens,\n"
            f"{pairs_mutual(1024) / pairs_oneway(1024):.0f} times at 1,024", ha="left", va="top", fontsize=10, color=MUTED)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(8, 1024 * 7.5)
    ax.set_xticks([8, 16, 32, 64, 128, 256, 512, 1024]); ax.set_xticklabels(["8", "16", "32", "64", "128", "256", "512", "1,024"])
    ax.minorticks_off()
    ax.set_xlabel("sequence length, tokens"); ax.set_ylabel("pair evaluations per layer")
    ax.set_title("Exact counts: pair evaluations per layer for all the predictions of one sequence", loc="left")
    style(ax)
    save(fig, "pr_cost.png")
    return {w: pairs_horizon(32, w) / pairs_oneway(32) for w in (1, 2, 4, 8, 16, 32)}


# =====================================================================================================================
# 3. COMPUTED ON RANDOM WEIGHTS: where the reaction reaches a prediction
# =====================================================================================================================
def set_scale(m, c):
    with torch.no_grad():
        m.raw_v_phi_scale.fill_(math.log(math.expm1(c)) if c > 1e-12 else math.log(c))


def prefix_logits(mode, x, L, c, cut_context=False, seed=0):
    torch.manual_seed(seed)
    m = C.boost(M.PairReactionLM(C.cfg_small(L=L), pair_mode=mode, xi_live=True)).double()
    set_scale(m, c); m.eval()
    old = M.causal_cumulative_mean
    if cut_context:
        M.causal_cumulative_mean = lambda h: torch.zeros_like(h)
    try:
        with torch.enable_grad():
            lg, _ = m.forward_prefix(x)
    finally:
        M.causal_cumulative_mean = old
    return lg.detach()


def fig_reaction_enters(routes):
    torch.manual_seed(1)
    T = 12
    x = torch.randint(0, 23, (4, T))
    c0 = math.log(2.0)                                           # the checks' scale: softplus(0)
    by_L = {}
    for L in (1, 2, 4, 8):
        a = prefix_logits("oneway_live", x, L, c0); b = prefix_logits("mutual", x, L, c0)
        by_L[L] = (a - b).abs().amax(dim=(0, 2)).numpy()
    check("one layer", by_L[1].max() == 0.0, f"mutual = one-way at every position, max |difference| {by_L[1].max():.1e}")
    check("first position", max(by_L[L][0] for L in by_L) == 0.0 and min(by_L[L][1:].min() for L in (2, 4, 8)) > 1e-6,
          f"0 at position 1 for every depth; later positions from {min(by_L[L][1:].min() for L in (2, 4, 8)):.1e}")
    cs = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    live, cut, own = [], [], []
    for c in cs:
        ow = prefix_logits("oneway_live", x, 4, c); mu = prefix_logits("mutual", x, 4, c); no = prefix_logits("none", x, 4, c)
        live.append((ow - mu).abs().max().item()); own.append((ow - no).abs().max().item())
        ow = prefix_logits("oneway_live", x, 4, c, True); mu = prefix_logits("mutual", x, 4, c, True)
        cut.append((ow - mu).abs().max().item())
    s_live, s_cut, s_own = slope(cs[:4], live[:4]), slope(cs[:4], cut[:4]), slope(cs[:4], own[:4])
    check("order with the context read", abs(s_live - 1.0) < 0.02, f"slope {s_live:.3f} in the pair strength (first order)")
    check("order with the context cut", abs(s_cut - 2.0) < 0.05, f"slope {s_cut:.3f} (second order)")
    check("order of the one-way force's own effect", abs(s_own - 1.0) < 0.02, f"slope {s_own:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 4.9), gridspec_kw={"wspace": 0.27})
    ax = axes[0]
    pos = np.arange(1, T + 1)
    for L, col in ((2, AQUA), (4, BLUE), (8, ORANGE)):
        ax.plot(pos[1:], by_L[L][1:], color=col, lw=2.0, marker="o", ms=4.5)
        ax.text(pos[-1] + 0.25, by_L[L][-1], f"{L} layers", color=INK, fontsize=10, va="center")
    ax.set_yscale("log"); ax.set_xlim(0.5, T + 2.2); ax.set_xticks(pos)
    ax.set_xlabel("position of the predicting token"); ax.set_ylabel("largest change of a logit, mutual against one-way")
    ax.set_title("By position and depth:\nrandom model", loc="left")
    ax.text(0.40, 0.05, "exactly 0 at position 1 at every depth,\nand at every position with one layer", transform=ax.transAxes,
            fontsize=9.5, color=MUTED, va="bottom")
    style(ax)
    ax = axes[1]
    ax.plot(cs, own, color=GREY, lw=2.0, marker="o", ms=4.5, label=f"the one-way pair force itself (slope {s_own:.2f})")
    ax.plot(cs, live, color=ORANGE, lw=2.0, marker="o", ms=4.5, label=f"the reaction, context read (slope {s_live:.2f})")
    ax.plot(cs, cut, color=BLUE, lw=2.0, marker="o", ms=4.5, label=f"the reaction, context cut (slope {s_cut:.2f})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=9.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("scale on each layer's pair energy"); ax.set_ylabel("largest change of a logit")
    ax.set_title("By the scale of the pair energy:\nrandom model, four layers", loc="left")
    style(ax)
    ax = axes[2]                                   # the same two routes on the Dyck arms, at the weights they start from
    sc, rd, ct = routes["scales"], routes["read"], routes["cut"]
    ax.plot(sc, rd, color=ORANGE, lw=2.0, marker="o", ms=4.5)
    ax.plot(sc, ct, color=BLUE, lw=2.0, marker="o", ms=4.5)
    ax.text(sc[0], rd[0] * 40, "context read", color=INK, fontsize=10, va="bottom")
    ax.text(sc[1] * 1.6, ct[1] * 0.55, "context cut", color=INK, fontsize=10, va="top")
    ax.axvline(sc[3], color=MUTED, lw=1.0, ls=(0, (1, 2)))
    ax.text(sc[3] * 0.85, ct[0] * 1.2, "starting scale\nof the arms, 0.049", color=MUTED, fontsize=9.5, ha="right", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("scale on each layer's pair energy"); ax.set_ylabel("largest change of a logit")
    ax.set_title("By the scale of the pair energy:\nDyck arms at their starting weights, eight layers", loc="left")
    style(ax)
    fig.suptitle("Computed, no training: where the reaction reaches a prediction, mutual law against one-way law", x=0.02,
                 y=1.04, ha="left", fontsize=12.5, fontweight="bold")
    save(fig, "pr_reaction_enters.png")
    return dict(by_L={L: v.tolist() for L, v in by_L.items()}, cs=cs, live=live, cut=cut, own=own,
                slopes=(s_live, s_cut, s_own))


# =====================================================================================================================
# 4, 5. TOY SIMULATION: three tokens in a plane
# =====================================================================================================================
def v_radial(x, y, eps=0.35):
    """Difference-only and radial: a softened attraction."""
    return -1.0 / torch.sqrt(((x - y) ** 2).sum(-1) + eps ** 2)


A_VEC = torch.tensor([0.55, 0.25])


def v_charged(x, y, eps=0.35):
    """The same attraction times a bounded 'charge' of each state: not a function of the difference."""
    qx, qy = 1.0 + 0.04 * torch.tanh(x @ A_VEC), 1.0 + 0.04 * torch.tanh(y @ A_VEC)
    return -qx * qy / torch.sqrt(((x - y) ** 2).sum(-1) + eps ** 2)


def toy_forces(h, v, law):
    """Pair forces on p tokens (p, 2). Slot 1 of v is the later token of a pair."""
    p = h.shape[0]
    q = h.detach().clone().requires_grad_(True)
    src = h.detach()
    e_act = sum(v(q[t], src[s]) for t in range(p) for s in range(t))
    action = -torch.autograd.grad(e_act, q)[0]
    q2 = h.detach().clone().requires_grad_(True)
    e_rea = sum(v(src[t], q2[s]) for t in range(p) for s in range(t))
    reaction = -torch.autograd.grad(e_rea, q2)[0]
    if law == "oneway":
        return action, action, reaction
    if law == "mutual":
        return action + reaction, action, reaction
    raise ValueError(law)


def toy_run(v, law, steps, dt, gamma, h0, mass=1.0):
    h = h0.clone(); h_prev = h0.clone()
    traj, energy, rec = [h.clone()], [], []
    for _ in range(steps):
        f, action, reaction = toy_forces(h, v, law)
        h_new = h + (h - h_prev) / (1 + gamma * dt) + dt * dt / (mass * (1 + gamma * dt)) * f
        vel = (h_new - h_prev) / (2 * dt)                     # centred velocity at the current state
        p = h.shape[0]
        e_pair = sum(v(h[t], h[s]) for t in range(p) for s in range(t)).item()
        rec.append((0.5 * mass * (vel ** 2).sum().item() + e_pair, mass * gamma * (vel ** 2).sum().item(),
                    (reaction * vel).sum().item()))
        h_prev, h = h, h_new
        traj.append(h.clone())
    return torch.stack(traj).numpy(), np.array(rec)


H0 = torch.tensor([[-1.15, -0.35], [1.05, -0.55], [0.15, 1.10]])


def fig_three_tokens():
    runs = [("One-way law", v_radial, "oneway"),
            ("Mutual law,\ndifference-only potential", v_radial, "mutual"),
            ("Mutual law, potential\nnot difference-only", v_charged, "mutual")]
    out = [toy_run(v, law, 520, 0.05, 2.2, H0)[0] for _, v, law in runs]
    com = [tr.mean(axis=1) for tr in out]
    drift = [np.linalg.norm(c - c[0], axis=1) for c in com]
    check("toy: one-way law, first token", np.abs(out[0][:, 0] - out[0][0, 0]).max() == 0.0,
          "token 1 never moves under the one-way law")
    check("toy: third law keeps the centre", drift[1].max() < 1e-12, f"largest displacement of the centre {drift[1].max():.1e}")
    check("toy: the other two move the centre", drift[0].max() > 0.05 and drift[2].max() > 0.05,
          f"one-way {drift[0].max():.3f}, mutual not difference-only {drift[2].max():.3f}")
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 4.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.2], "wspace": 0.28})
    lim = 1.9
    check("toy: every path stays in the frame", float(np.abs(np.concatenate([tr.reshape(-1, 2) for tr in out])).max()) < lim,
          f"largest coordinate {float(np.abs(np.concatenate([tr.reshape(-1, 2) for tr in out])).max()):.2f}")
    cols = [BLUE, ORANGE, AQUA]
    for ax, (name, _, _), tr, cm in zip(axes[:3], runs, out, com):
        for i in range(3):
            ax.plot(tr[:, i, 0], tr[:, i, 1], color=cols[i], lw=1.8)
            ax.plot(*tr[0, i], marker="o", ms=9, mfc="white", mec=cols[i], mew=1.8)
            ax.plot(*tr[-1, i], marker="o", ms=6, color=cols[i])
            if i == 1:      # token 2 starts at the lower right: its label goes below, clear of the paths
                ax.text(tr[0, i, 0], tr[0, i, 1] - 0.16, "token 2", fontsize=9.5, color=INK, ha="center", va="top")
            else:
                ax.text(tr[0, i, 0] + 0.12, tr[0, i, 1] + 0.12, f"token {i + 1}", fontsize=9.5, color=INK, ha="left")
        ax.plot(cm[:, 0], cm[:, 1], color=INK, lw=2.2)
        ax.plot(*cm[0], marker="x", ms=8, color=INK, mew=2)
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    axes[0].text(-lim * 0.94, -lim * 0.93, "open circle: start; dot: end;\nblack: the centre of the three", fontsize=9, color=MUTED,
                 va="bottom")
    ax = axes[3]
    steps = np.arange(len(drift[0]))
    top = max(drift[0].max(), drift[2].max())
    for d, ls in zip(drift, ["-", (0, (1, 1.5)), (0, (5, 2))]):
        ax.plot(steps, d, color=INK, lw=2.0, ls=ls)
    ax.text(steps[-1] * 0.98, drift[0][-1] + 0.03 * top, "one-way", ha="right", va="bottom", fontsize=9.5, color=INK)
    ax.text(265, 0.26 * top, "mutual,\nnot difference-only", ha="left", va="center", fontsize=9.5, color=INK)
    ax.text(steps[-1] * 0.98, 0.03 * top, "mutual, difference-only: 0", ha="right", va="bottom", fontsize=9.5, color=INK)
    ax.set_xlabel("step"); ax.set_ylabel("displacement of the centre")
    ax.set_title("The centre of the three tokens", loc="left", fontsize=11)
    style(ax)
    fig.suptitle("Toy simulation: three tokens in a plane, an attraction between each pair, damped steps",
                 x=0.02, y=1.02, ha="left", fontsize=12.5, fontweight="bold")
    save(fig, "pr_three_tokens_toy.png")
    return dict(drift_oneway=float(drift[0][-1]), drift_charged=float(drift[2][-1]), drift_third_law=float(drift[1].max()))


def fig_energy_books():
    dt, gamma, steps = 0.005, 0.9, 5200
    res = {}
    for law in ("mutual", "oneway"):
        _, rec = toy_run(v_radial, law, steps, dt, gamma, H0)
        H = rec[:, 0]; D = np.cumsum(rec[:, 1]) * dt; Mw = np.cumsum(rec[:, 2]) * dt
        res[law] = (H, D, Mw)
    t = np.arange(steps) * dt
    Hm, Dm, _ = res["mutual"]; Ho, Do, Mo = res["oneway"]
    span = Hm[0] - Hm[-1]
    r_mu = np.abs(Hm + Dm - Hm[0]).max(); r_ow = np.abs(Ho + Do - Ho[0]).max(); r_fix = np.abs(Ho + Do + Mo - Ho[0]).max()
    check("energy books, mutual law", r_mu < 0.01 * span, f"energy + heat stays within {r_mu:.1e} (energy lost {span:.3f})")
    check("energy books, one-way law", r_ow > 20 * r_mu, f"energy + heat moves by {r_ow:.3f}")
    check("energy books, one-way law with the unpaid work", r_fix < 0.01 * span,
          f"energy + heat + work of the missing reactions stays within {r_fix:.1e}")
    mono = bool((np.diff(Hm) <= 1e-9).all())
    check("energy falls under the mutual law", mono, "the energy never rises from one step to the next")
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    ax.plot(t, Hm + Dm - Hm[0], color=ORANGE, lw=5.0, alpha=0.55)
    ax.plot(t, Ho + Do - Ho[0], color=BLUE, lw=2.2)
    ax.plot(t, Ho + Do + Mo - Ho[0], color=BLUE, lw=2.2, ls=(0, (4, 2)))
    y_end = (Ho + Do - Ho[0])[-1]
    ax.text(t[-1] * 1.02, 0.0 + 0.012, "mutual law:\nenergy + heat", color=INK, fontsize=9.5, va="bottom")
    ax.text(t[-1] * 1.02, y_end, "one-way law:\nenergy + heat", color=INK, fontsize=9.5, va="center")
    ax.text(t[-1] * 1.02, -0.012, "one-way law: energy + heat\n+ work of the missing reactions", color=INK, fontsize=9.5, va="top")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlim(0, t[-1] * 1.42); ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("time"); ax.set_ylabel("change since the start")
    ax.set_title("Toy simulation: the energy balance of three tokens", loc="left")
    style(ax)
    save(fig, "pr_energy_books.png")
    return dict(resid_mutual=float(r_mu), drift_oneway=float(y_end), resid_fixed=float(r_fix), span=float(span))


# =====================================================================================================================
# 6. COMPUTED FROM THE FORMULAS: kernels
# =====================================================================================================================
def fig_kernel_fields():
    rng = np.random.default_rng(0)
    # the identity: exp(beta x'Ay) = exp(beta/2 x'Ax) exp(beta/2 y'Ay) exp(-beta/2 (x-y)'A(x-y)) for symmetric A
    worst = 0.0
    for _ in range(200):
        d = 5
        B = rng.normal(size=(d, d)); A = B @ B.T / d
        x, y = rng.normal(size=d), rng.normal(size=d); beta = rng.uniform(0.2, 2.0)
        lhs = math.exp(beta * x @ A @ y)
        rhs = math.exp(beta / 2 * x @ A @ x) * math.exp(beta / 2 * y @ A @ y) * math.exp(-beta / 2 * (x - y) @ A @ (x - y))
        worst = max(worst, abs(lhs - rhs) / lhs)
    check("dot-product kernel = charges times a Gaussian of the difference", worst < 1e-12, f"largest relative gap {worst:.1e}")

    src = np.array([1.0, 0.5])
    g = np.linspace(-2.2, 2.2, 15)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X, Y], -1)
    R = P - src
    eps = 0.45
    F_rad = -R / ((R ** 2).sum(-1, keepdims=True) + eps ** 2) ** 1.5
    W = np.array([[1.5, 0.9], [0.0, 0.5]]); Am = W.T @ W
    F_ani = -np.exp(-0.5 * np.einsum("...i,ij,...j->...", R, Am, R))[..., None] * (R @ Am)
    beta = 0.55
    F_dot = np.exp(beta * (P @ src))[..., None] * src
    # central or not: the angle between the force and the line to the source
    def off_line(F):
        u = -R / np.linalg.norm(R, axis=-1, keepdims=True)
        f = F / np.linalg.norm(F, axis=-1, keepdims=True)
        return np.degrees(np.arccos(np.clip((u * f).sum(-1), -1, 1))).max()
    check("radial kernel is central", off_line(F_rad) < 1e-5, f"largest angle to the line between the tokens {off_line(F_rad):.1e} deg")
    check("the other two are not", off_line(F_ani) > 20 and off_line(F_dot) > 20,
          f"anisotropic {off_line(F_ani):.0f} deg, dot product {off_line(F_dot):.0f} deg")
    # on a circle: tangential parts of the dot-product force and of a Gaussian of the distance
    Rc = float(np.linalg.norm(src))
    ang = np.linspace(-np.pi, np.pi, 361)
    a0 = math.atan2(src[1], src[0])
    pts = Rc * np.stack([np.cos(a0 + ang), np.sin(a0 + ang)], -1)
    tang = np.stack([-np.sin(a0 + ang), np.cos(a0 + ang)], -1)
    f_dot = np.exp(beta * (pts @ src))[:, None] * src
    f_gau = math.exp(beta * Rc ** 2) * np.exp(-beta / 2 * ((pts - src) ** 2).sum(-1))[:, None] * (src - pts)
    t_dot, t_gau = (f_dot * tang).sum(-1), (f_gau * tang).sum(-1)
    check("on a circle the two kernels push alike", np.abs(t_dot - t_gau).max() < 1e-12,
          f"largest gap of the tangential forces {np.abs(t_dot - t_gau).max():.1e}")

    fig, axes = plt.subplots(1, 4, figsize=(16.4, 4.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.2], "wspace": 0.30})
    for ax, F, name in zip(axes[:3], (F_rad, F_ani, F_dot),
                           ("Function of the distance", "Function of the difference,\nin a learned metric", "Dot-product kernel")):
        mag = np.linalg.norm(F, axis=-1)
        U = F / mag[..., None] * (mag / mag.max())[..., None] ** 0.45
        ax.quiver(X, Y, U[..., 0], U[..., 1], color=BLUE, angles="xy", scale_units="xy", scale=3.4, width=0.006)
        ax.plot(*src, marker="o", ms=10, color=ORANGE, mec="white", mew=1.2, zorder=5)
        ax.text(src[0] + 0.14, src[1] + 0.14, "source", fontsize=9.5, color=INK)
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_xlim(-2.45, 2.45); ax.set_ylim(-2.45, 2.45); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    axes[0].set_xlabel("force on the probe: along the line\nto the source", fontsize=9.5, color=MUTED)
    axes[1].set_xlabel("opposite on the two tokens,\nnot along the line", fontsize=9.5, color=MUTED)
    axes[2].set_xlabel("one direction everywhere,\nset by the source", fontsize=9.5, color=MUTED)
    ax = axes[3]
    ax.plot(np.degrees(ang), t_dot, color=BLUE, lw=4.0, alpha=0.45)
    ax.plot(np.degrees(ang), t_gau, color=ORANGE, lw=1.6, ls=(0, (4, 2)))
    ax.text(0.5, -0.20, "thick: dot-product kernel;\ndashed: Gaussian of the distance", transform=ax.transAxes,
            fontsize=9.5, color=MUTED, ha="center", va="top")
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("angle from the source, degrees"); ax.set_ylabel("force along the circle")
    ax.set_title("Both tokens on one circle", loc="left", fontsize=11)
    style(ax)
    fig.suptitle("Computed from the formulas: the force of one source on a probe token, three kernels", x=0.02, y=1.03,
                 ha="left", fontsize=12.5, fontweight="bold")
    save(fig, "pr_kernel_fields.png")


# =====================================================================================================================
# 7. COMPUTED ON RANDOM WEIGHTS: the balances
# =====================================================================================================================
def pair_field(mm, h, law, pairs=None):
    """Pair force on every token of h (B, T, d) under a law, from a chosen set of ordered pairs (default: s < t)."""
    T = h.shape[1]
    lower = torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=-1)
    q = h.detach().clone().requires_grad_(True)
    if law == "oneway":
        mask = lower if pairs is None else pairs
        e = mm.V_phi(q, h.detach()).masked_fill(~mask, 0.0).sum()
    elif law == "mutual":
        mask = lower if pairs is None else pairs
        e = mm.V_phi(q, q).masked_fill(~mask, 0.0).sum()
    elif law == "bothways":                      # every token reads every other token; nothing reacts
        mask = (lower | lower.T) if pairs is None else (pairs | pairs.T)
        e = mm.V_phi(q, h.detach()).masked_fill(~mask, 0.0).sum()
    else:
        raise ValueError(law)
    return -torch.autograd.grad(e, q)[0]


def jac_asym(mm, h1, law):
    """Antisymmetric share of the Jacobian of the pair-force field of one sequence (T, d):
    |J - J'| / (2 |J|), 0 for a symmetric Jacobian (a gradient field), 1 for an antisymmetric one."""
    T, d = h1.shape
    lower = torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=-1)

    def field(flat):
        q = flat.reshape(1, T, d)
        if law == "mutual":
            e = mm.V_phi(q, q).masked_fill(~lower, 0.0).sum()
            return -torch.autograd.grad(e, q, create_graph=True)[0].reshape(-1)
        src = q                                   # sources follow the state, the force holds them fixed:
        a = q.clone()                             # differentiate the node a, with the sources on another node
        mask = lower if law == "oneway" else (lower | lower.T)
        e = mm.V_phi(a, src).masked_fill(~mask, 0.0).sum()
        return -torch.autograd.grad(e, a, create_graph=True)[0].reshape(-1)

    J = torch.autograd.functional.jacobian(field, h1.reshape(-1).clone())
    return ((J - J.T).norm() / (2 * J.norm())).item()


def fig_accounting():
    T, B, d = 10, 4, 16
    in_a = torch.zeros(T, dtype=torch.bool); in_a[[1, 2, 5, 6, 7]] = True
    lower = torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=-1)
    both_a = lower & in_a.unsqueeze(1) & in_a.unsqueeze(0)
    cross = lower & (in_a.unsqueeze(1) ^ in_a.unsqueeze(0))
    rows = [("one-way", "as built", "oneway", False), ("one-way", "difference-only", "oneway", True),
            ("two-sided", "as built", "bothways", False), ("two-sided", "difference-only", "bothways", True),
            ("mutual", "as built", "mutual", False), ("mutual", "difference-only", "mutual", True)]
    table = []
    for law_name, pot_name, law, diff in rows:
        vals = {k: [] for k in ("prefix", "self", "between", "jac")}
        for seed in range(5):
            mm = C.build("mutual", xi_live=True, seed=seed, diff_only=diff)
            torch.manual_seed(100 + seed)
            h = torch.randn(B, T, d)
            f = pair_field(mm, h, law)
            vals["prefix"].append((f.sum(1).norm(dim=-1) / f.norm(dim=-1).sum(1)).mean().item())
            f_in = pair_field(mm, h, law, both_a)
            vals["self"].append((f_in[:, in_a].sum(1).norm(dim=-1) / f_in[:, in_a].norm(dim=-1).sum(1)).mean().item())
            f_x = pair_field(mm, h, law, cross)
            on_a, on_b = f_x[:, in_a].sum(1), f_x[:, ~in_a].sum(1)
            vals["between"].append(((on_a + on_b).norm(dim=-1) / (on_a.norm(dim=-1) + on_b.norm(dim=-1))).mean().item())
            vals["jac"].append(jac_asym(mm, h[0, :6], law))
        table.append((law_name, pot_name, {k: (float(np.mean(v)), float(np.min(v)), float(np.max(v))) for k, v in vals.items()}))
        print(f'  {law_name:10s} {pot_name:16s} ' + '  '.join(f'{k} {np.mean(v):.3e} [{np.min(v):.1e}, {np.max(v):.1e}]'
                                                            for k, v in vals.items()))
    get = {(a, b): v for a, b, v in table}
    z = get[("mutual", "difference-only")]
    check("mutual, difference-only: all three force balances close", max(z[k][2] for k in ("prefix", "self", "between")) < 1e-12,
          f"largest {max(z[k][2] for k in ('prefix', 'self', 'between')):.1e}")
    check("mutual law: the force field is a gradient field, both potentials",
          max(get[("mutual", p)]["jac"][2] for p in ("as built", "difference-only")) < 1e-10,
          f"Jacobian asymmetry at most {max(get[('mutual', p)]['jac'][2] for p in ('as built', 'difference-only')):.1e}")
    check("one-way law: the force field is not a gradient field",
          min(get[("one-way", p)]["jac"][1] for p in ("as built", "difference-only")) > 0.05
          and min(get[("two-sided", p)]["jac"][1] for p in ("as built", "difference-only")) > 0.05,
          f"Jacobian asymmetry at least {min(get[('one-way', p)]['jac'][1] for p in ('as built', 'difference-only')):.2f}")
    ab = get[("mutual", "as built")]["prefix"]
    check("mutual law, potential as built: forces do not balance", ab[0] > 0.05 and ab[1] > 1e-6,
          f"prefix imbalance {ab[0]:.2f} on average, {ab[1]:.2f} to {ab[2]:.2f} over the five models")

    cols_k = [("prefix", "the pair forces\nof a prefix\nsum to zero"), ("self", "a structure\ndoes not push\non itself"),
              ("between", "two structures\npush each other\noppositely"), ("jac", "the force field\nis the gradient\nof one energy")]
    fig, ax = plt.subplots(figsize=(11.8, 5.6))
    floor = 1e-17
    for i, (law_name, pot_name, v) in enumerate(table):
        yrow = len(table) - 1 - i
        for j, (k, _) in enumerate(cols_k):
            mean = v[k][0]
            closed = v[k][2] < 1e-10
            x0 = j
            ax.add_patch(plt.Rectangle((x0 + 0.04, yrow + 0.08), 0.92, 0.84, fc="#E7F6EF" if closed else "#FDEDE6",
                                       ec="white", lw=1.5))
            ax.text(x0 + 0.5, yrow + 0.5, "0 to rounding" if closed else f"{mean:.2f}\n({v[k][1]:.2f} to {v[k][2]:.2f})",
                    ha="center", va="center", fontsize=10 if closed else 9.5, color=INK,
                    fontweight="bold" if closed else "normal")
        ax.text(-0.06, yrow + 0.5, f"{law_name}, {pot_name}", ha="right", va="center", fontsize=10.5, color=INK)
    for j, (_, lab) in enumerate(cols_k):
        ax.text(j + 0.5, len(table) + 0.12, lab, ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xlim(-1.9, len(cols_k)); ax.set_ylim(-0.9, len(table) + 2.0); ax.axis("off")
    ax.text(-1.9, len(table) + 1.55, "Computed on random weights: which balances close", fontsize=12.5, fontweight="bold", color=INK,
            va="bottom")
    ax.text(-1.9, -0.2, "First three columns: the imbalance relative to the forces (0 = the balance closes, 1 = nothing cancels).\n"
            "Last column: the antisymmetric share of the force field's Jacobian (0 = a gradient field).\n"
            "Mean and range over 5 random models.", fontsize=9.5, color=MUTED, va="top")
    save(fig, "pr_accounting.png")
    return table


def info_arm_start():
    """The Dyck arms at their starting weights: how far apart the two laws' predictions begin."""
    import train_arm as TA
    torch.manual_seed(7)
    x = torch.randint(0, TA.DYCK_CFG.vocab_size, (4, TA.T_DYCK))
    out = {}
    for pair in (("ow", "mu"), ("owd", "mud")):
        lg = []
        for arm in pair:
            m = TA.build("dyck", arm, 0).double(); m.eval()
            with torch.enable_grad():
                lg.append(m.forward_prefix(x)[0].detach())
        out[pair] = ((lg[0] - lg[1]).abs().max().item(), lg[0].abs().max().item())
    np_ = TA.build("dyck", "np", 0).double(); np_.eval()
    ow = TA.build("dyck", "ow", 0).double(); ow.eval()
    with torch.enable_grad():
        d_own = (np_.forward_prefix(x)[0].detach() - ow.forward_prefix(x)[0].detach()).abs().max().item()
    print(f"INFO Dyck arms at their starting weights (seed 0, scale 0.049): largest logit change, mutual against one-way "
          f"{out[('ow', 'mu')][0]:.2e} (as built), {out[('owd', 'mud')][0]:.2e} (difference-only); "
          f"one-way against no pair force {d_own:.2e}; largest logit {out[('ow', 'mu')][1]:.2f}")
    return out


def info_arm_routes():
    """The Dyck arms at their starting weights: the two routes by which the reaction reaches a prediction,
    by the scale on the pair energy. Proposition 6 gives their orders as the scale goes to zero; this says
    which route is the larger at the scale the arms start from."""
    import train_arm as TA
    torch.manual_seed(7)
    x = torch.randint(0, TA.DYCK_CFG.vocab_size, (2, TA.T_DYCK))
    start = math.log1p(math.exp(-3.0))                     # softplus(-3), the arms' starting scale

    def logits(arm, scale, cut):
        m = TA.build("dyck", arm, 0).double(); m.eval()
        set_scale(m, scale)
        old = M.causal_cumulative_mean
        if cut:
            M.causal_cumulative_mean = lambda h: torch.zeros_like(h)
        try:
            with torch.enable_grad():
                return m.forward_prefix(x)[0].detach()
        finally:
            M.causal_cumulative_mean = old

    scales = [1e-4, 1e-3, 1e-2, start, 0.5, 5.0]
    read = [(logits("ow", c, False) - logits("mu", c, False)).abs().max().item() for c in scales]
    cut = [(logits("ow", c, True) - logits("mu", c, True)).abs().max().item() for c in scales]
    s_read, s_cut = slope(scales[:3], read[:3]), slope(scales[:3], cut[:3])
    a1, a2 = read[0] / scales[0], cut[0] / scales[0] ** 2
    check("Dyck arms, orders of the two routes at small scale", abs(s_read - 1) < 0.1 and abs(s_cut - 2) < 0.1,
          f"context read {s_read:.2f}, context cut {s_cut:.2f}")
    check("Dyck arms, the two routes are of one size at the starting scale", 0.5 < read[3] / cut[3] < 3.0,
          f"context read {read[3]:.2e}, context cut {cut[3]:.2e} at scale {start:.4f}; the routes cross near {a1 / a2:.3f}")
    print("INFO Dyck arms at their starting weights, mutual against one-way, by scale: "
          + "; ".join(f"{c:.3g}: read {a:.2e} cut {b:.2e}" for c, a, b in zip(scales, read, cut)))
    return dict(scales=scales, read=read, cut=cut, cross=a1 / a2)


def one_step(mm, h, h_prev, x, ell, law):
    """One step of the model from the states h, with the pair force of the given law. Returns the new states
    before and after the projection."""
    with torch.enable_grad():
        a = h.detach().clone().requires_grad_(True)
        xi = M.causal_cumulative_mean(h.detach())
        G = -torch.autograd.grad(mm.V_theta(xi, a).sum(), a)[0]
    action, reaction = mm.pair_forces(h.detach(), ell)
    pair = {"none": torch.zeros_like(G), "oneway": action, "mutual": action + reaction}[law]
    denom = 1.0 + mm.cfg.dt * mm.gamma
    kappa = mm.cfg.dt ** 2 / (mm.compute_mass(x) * denom)
    pre = (h + (h - h_prev) / denom + kappa * (G + pair)).detach()
    return pre, mm._project(pre).detach()


def info_centre_projection():
    """Proposition 11 is a statement before the projection. How far does the projection let the pair forces
    move the centre of a system? Measure: the shift of the centre that the pair force causes in one step,
    over the mean shift it causes in a token."""
    import train_arm as TA
    torch.manual_seed(1)
    x1 = torch.randint(0, 23, (4, 10))
    torch.manual_seed(7)
    x2 = torch.randint(0, TA.DYCK_CFG.vocab_size, (4, TA.T_DYCK))
    cases = [("random model of the checks, difference-only", C.build("mutual", xi_live=True, seed=0, diff_only=True, L=4), x1),
             ("PR-MU-D at its starting weights", TA.build("dyck", "mud", 0).double(), x2),
             ("PR-MU at its starting weights", TA.build("dyck", "mu", 0).double(), x2)]
    out = {}
    for name, mm, x in cases:
        mm.eval()
        with torch.enable_grad():
            _, traj = mm._stack_forward(mm._embed(x), x, return_trajectory=True)
        traj = [tr.double() for tr in traj]
        pre, post, rec = [], [], 0.0
        for ell in (1, 2):                                  # steps taken from projected states
            h, hp = traj[ell], traj[ell - 1]
            none, mut = one_step(mm, h, hp, x, ell, "none"), one_step(mm, h, hp, x, ell, "mutual")
            rec = max(rec, (mut[1] - traj[ell + 1]).abs().max().item())
            for k, acc in ((0, pre), (1, post)):
                d = mut[k] - none[k]
                acc.append((d.mean(1).norm(dim=-1) / d.norm(dim=-1).mean(1)).mean().item())
        out[name] = (float(np.mean(pre)), float(np.mean(post)), rec)
        print(f"INFO centre shift over mean token shift, {name}: before the projection {out[name][0]:.1e}, "
              f"after it {out[name][1]:.1e}")
    check("one step rebuilt by hand equals the model's own step", max(v[2] for v in out.values()) < 1e-9,
          f"largest gap {max(v[2] for v in out.values()):.1e}")
    d_only = [v for k, v in out.items() if "PR-MU at" not in k]
    check("difference-only, before the projection: the pair forces do not move the centre", max(v[0] for v in d_only) < 1e-8,
          f"largest {max(v[0] for v in d_only):.1e}")
    check("difference-only, after the projection: they do", min(v[1] for v in d_only) > 1e-4,
          f"{d_only[0][1]:.3f} (random model), {d_only[1][1]:.4f} (PR-MU-D at its starting weights)")
    return out


def main():
    info_arm_start()
    routes = info_arm_routes()
    info_centre_projection()
    fig_laws()
    ratios = fig_cost()
    print("horizon ratios at 32 tokens:", {w: round(r, 2) for w, r in ratios.items()})
    r = fig_reaction_enters(routes)
    print("reaction, by depth:", {L: [f"{v:.1e}" for v in vals] for L, vals in r["by_L"].items()})
    print("reaction, by scale:", [f"{c:.0e}: live {a:.2e} cut {b:.2e} own {o:.2e}" for c, a, b, o in zip(r["cs"], r["live"], r["cut"], r["own"])])
    print("toy:", fig_three_tokens())
    print("energy:", fig_energy_books())
    fig_kernel_fields()
    fig_accounting()
    print()
    if FAILS:
        print(f"{len(FAILS)} CHECK(S) FAILED: {FAILS}"); sys.exit(1)
    print("all checks ok")


if __name__ == "__main__":
    main()
