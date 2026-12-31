"""Figures and numerical checks for depth_ladder/whole_stack_refinement/ (2026-12-31).

Writes into figures/whole_stack_refinement/:
  wsr_measured.png            MEASURED. The whole-stack penalty of the as-trained walk at 12, 16 and 24 steps for FF14 and
                              SR2-NP-L8 (0.53B tokens, trained at one step count), the SR2-NP-L8-2B trunk at step 84,500 and
                              its branch probe trained at 8, 12 and 16 steps. Same validation tokens for the four models.
  wsr_map_vs_flow.png         CLOSED FORM. A linear field: one residual step, two and four smaller ones, and the flow.
  wsr_hold_rule.png           EXACT, FROM THE RULE. Which layer's weights each step of the hold walk uses, at six step counts.
  wsr_two_refinements_toy.png COMPUTED ON A TOY. Two particles, the second reading the first: the walk that re-reads the context
                              at every step against the walk that holds it inside each layer.
  wsr_modified_potential.png  COMPUTED ON A TOY. One explicit step down a potential is, to one order more, the exact flow of
                              another potential.

The checks (CHECK lines) verify every expansion the note states, on smooth toy fields, before any figure is drawn. The
measured numbers are read from notebooks/conservative_arch/scaleup/results/depth_smoothness/ (FF14, SR2-NP-L8) and typed in
from depth_ladder/The_Variable_Step_Branch_Probe.md, section 4.2 (the trunk and the probe), which prints them.
"""
import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import expm

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GREY, GRID = "#1F2937", "#6B7280", "#9CA3AF", "#E5E7EB"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # fixed order, as in the near-flow figures
HERE = Path(__file__).resolve().parent
OUT = HERE / "whole_stack_refinement"; OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results/depth_smoothness"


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


def flow(f, x0, t, rtol=1e-12, atol=1e-13):
    """The exact flow of dx/dt = f(x) over time t, by a tight Runge-Kutta reference."""
    if t == 0:
        return np.array(x0, float)
    return solve_ivp(lambda _, y: f(y), (0.0, t), np.array(x0, float), method="DOP853", rtol=rtol, atol=atol).y[:, -1]


def jvp(f, x, w, eps=1e-6):
    """The Jacobian of f at x applied to w, by a central difference."""
    return (f(x + eps * w) - f(x - eps * w)) / (2 * eps)


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


# =====================================================================================================================
# CHECKS 1 to 3: the residual block as two explicit steps in sequence (attention branch a, then feed-forward branch m)
# =====================================================================================================================
def a_br(x):
    return np.array([math.sin(x[1]) - 0.5 * x[0], 0.3 * math.cos(x[0]) * x[1]])


def m_br(x):
    return np.array([0.4 * x[0] * x[1], -0.6 * x[0] + 0.2 * math.sin(x[1])])


def F(x):
    return a_br(x) + m_br(x)


def block(x, h):
    """One block step of length h: x + h a(x), then that + h m(.)."""
    y = x + h * a_br(x)
    return y + h * m_br(y)


def block_k(x, h, k):
    for _ in range(k):
        x = block(x, h / k)
    return x


x0 = np.array([0.7, -0.4])
FpF = jvp(F, x0, F(x0))                      # F'F
mpa = jvp(m_br, x0, a_br(x0))                # m'a
apm = jvp(a_br, x0, m_br(x0))                # a'm
apa = jvp(a_br, x0, a_br(x0))
mpm = jvp(m_br, x0, m_br(x0))

# CHECK 1: the block against the flow of a + m: defect = (h^2/2) [ (m'a - a'm) - a'a - m'm ] + O(h^3)
lead = 0.5 * ((mpa - apm) - apa - mpm)
res = []
for h in (0.2, 0.1, 0.05, 0.025):
    res.append(np.linalg.norm(block(x0, h) - flow(F, x0, h) - h * h * lead))
ratios = [res[i] / res[i + 1] for i in range(3)]
print(f"CHECK 1  block minus flow minus (h^2/2)[(m'a - a'm) - a'a - m'm]: residuals {['%.2e' % r for r in res]}, "
      f"ratios on halving h {['%.2f' % r for r in ratios]} (8 = third order)")
assert all(6.5 < r < 9.5 for r in ratios)

# CHECK 2: k steps of h/k against one step of h: difference = h^2 (1 - 1/k) [ F'F/2 - m'a ] + O(h^3)
for k in (2, 3, 4, 8):
    res = []
    for h in (0.2, 0.1, 0.05, 0.025):
        res.append(np.linalg.norm(block_k(x0, h, k) - block(x0, h) - h * h * (1 - 1 / k) * (0.5 * FpF - mpa)))
    ratios = [res[i] / res[i + 1] for i in range(3)]
    print(f"CHECK 2  k = {k}: k steps minus one step minus h^2 (1 - 1/k)[F'F/2 - m'a]: ratios {['%.2f' % r for r in ratios]}")
    assert all(6.5 < r < 9.5 for r in ratios)

# the plain explicit step (no splitting): difference = (h^2/2)(1 - 1/k) F'F
def euler_k(x, h, k):
    for _ in range(k):
        x = x + (h / k) * F(x)
    return x


for k in (2, 4):
    res = [np.linalg.norm(euler_k(x0, h, k) - euler_k(x0, h, 1) - 0.5 * h * h * (1 - 1 / k) * FpF) for h in (0.1, 0.05, 0.025)]
    print(f"CHECK 2b plain explicit step, k = {k}: ratios {['%.2f' % (res[i] / res[i + 1]) for i in range(2)]}")
    assert all(6.5 < res[i] / res[i + 1] < 9.5 for i in range(2))

# CHECK 3: with u = 1/k, [k steps of h/k] - flow = h^2 c2 u + h^3 (c31 u + c32 u^2) + O(h^4):
#          the h^2 term is linear in u, the h^3 term quadratic and no more.
ks = np.array([1, 2, 3, 4, 6, 8]); us = 1.0 / ks


def coeffs(h):
    D = np.array([block_k(x0, h, int(k)) - flow(F, x0, h) for k in ks])   # (6, 2)
    return D


h1, h2 = 0.02, 0.01
D1, D2 = coeffs(h1), coeffs(h2)
# Richardson: D = h^2 A(u) + h^3 B(u) + O(h^4)  ->  A = (D2/h2^2 * h1 - D1/h1^2 * h2)/(h1 - h2),  B = (D1/h1^2 - D2/h2^2)/(h1 - h2)
A = (D2 / h2 ** 2 * h1 - D1 / h1 ** 2 * h2) / (h1 - h2)
B = (D1 / h1 ** 2 - D2 / h2 ** 2) / (h1 - h2)
for name, C, deg in (("h^2 coefficient", A, 1), ("h^3 coefficient", B, 2)):
    for d in (deg - 1, deg):
        if d < 1:
            continue
        V = np.vstack([us ** j for j in range(1, d + 1)]).T          # no constant term: the flow's coefficient is removed
        fit = V @ np.linalg.lstsq(V, C, rcond=None)[0]
        print(f"CHECK 3  {name} as a polynomial in 1/k of degree {d} without constant term: "
              f"largest misfit {np.abs(fit - C).max() / np.abs(C).max():.1e} of its size")
Vl = us[:, None]; fitA = Vl @ np.linalg.lstsq(Vl, A, rcond=None)[0]
assert np.abs(fitA - A).max() / np.abs(A).max() < 2e-2
V2 = np.vstack([us, us ** 2]).T; fitB = V2 @ np.linalg.lstsq(V2, B, rcond=None)[0]
fitB1 = Vl @ np.linalg.lstsq(Vl, B, rcond=None)[0]
assert np.abs(fitB - B).max() / np.abs(B).max() < 5e-2 < np.abs(fitB1 - B).max() / np.abs(B).max()

# =====================================================================================================================
# CHECK 4: one explicit step down V is the flow of V~ = V + (h/4)|grad V|^2 to third order
# =====================================================================================================================
def gradV(x):        # V = (x0^2 - 1)^2 / 4 + x1^2 / 2 + x0 x1 / 2
    return np.array([x[0] ** 3 - x[0] + 0.5 * x[1], x[1] + 0.5 * x[0]])


def hessV(x):
    return np.array([[3 * x[0] ** 2 - 1, 0.5], [0.5, 1.0]])


def grad_mod(x, h):  # grad of V + (h/4)|grad V|^2 = grad V + (h/2) Hess V grad V
    return gradV(x) + 0.5 * h * hessV(x) @ gradV(x)


xg = np.array([0.3, 0.8]); hs = np.array([0.4, 0.2, 0.1, 0.05, 0.025])
e_plain = [np.linalg.norm((xg - h * gradV(xg)) - flow(lambda y: -gradV(y), xg, h)) for h in hs]
e_mod = [np.linalg.norm((xg - h * gradV(xg)) - flow(lambda y, h=h: -grad_mod(y, h), xg, h)) for h in hs]
print(f"CHECK 4  explicit step against the flow of V: order {slope(hs[1:], e_plain[1:]):.2f}; "
      f"against the flow of V + (h/4)|grad V|^2: order {slope(hs[1:], e_mod[1:]):.2f}")
assert 1.8 < slope(hs[1:], e_plain[1:]) < 2.2 and 2.8 < slope(hs[1:], e_mod[1:]) < 3.2
# the modified field of a field that is not a gradient is not a gradient: its Jacobian is not symmetric
Jm = np.array([jvp(lambda y: F(y) - 0.5 * 0.1 * jvp(F, y, F(y)), x0, e, 1e-4) for e in np.eye(2)]).T
print(f"CHECK 4b the field a + m: asymmetry of its Jacobian {abs(np.array([jvp(F, x0, e) for e in np.eye(2)]).T[0, 1] - np.array([jvp(F, x0, e) for e in np.eye(2)]).T[1, 0]):.3f}; "
      f"of its modified field's at h = 0.1: {abs(Jm[0, 1] - Jm[1, 0]):.3f}")

# =====================================================================================================================
# CHECKS 5 to 8: the conservative step on a toy. Two particles on a line, unit mass, friction gamma.
#   particle 1: force -w1^2 h1 + r(h1);  particle 2: force -w2^2 (h2 - xi) + r(h2), context xi = c h1 (it reads particle 1).
#   r(h) = beta sin(kappa h) is the remainder, the gradient of (beta/kappa) cos(kappa h) with the sign of a force.
# =====================================================================================================================
GAM, W1, W2, CC, BETA, KAP = 0.1, 0.9, 1.3, 0.8, 0.5, 2.0
T_DEPTH, LAYERS = 8.0, 8
Z0 = np.array([1.0, 0.0, -0.5, 0.3])                    # h1, v1, h2, v2


def r_rem(h):
    return BETA * math.sin(KAP * h)


def lin_flow(h, v, w, centre, tau):
    """Exact flow over tau of  h' = v, v' = -gamma v - w^2 (h - centre)."""
    M = expm(np.array([[0.0, 1.0], [-w * w, -GAM]]) * tau)
    y = M @ np.array([h - centre, v])
    return y[0] + centre, y[1]


def cons_step(h, v, w, centre, tau, remainder=True):
    """The palindromic splitting: exact linear flow over tau/2, the kick over tau, exact linear flow over tau/2."""
    h, v = lin_flow(h, v, w, centre, tau / 2)
    if remainder:
        v = v + tau * r_rem(h)
    return lin_flow(h, v, w, centre, tau / 2)


def joint_field(z):
    h1, v1, h2, v2 = z
    return np.array([v1, -GAM * v1 - W1 * W1 * h1 + r_rem(h1), v2, -GAM * v2 - W2 * W2 * (h2 - CC * h1) + r_rem(h2)])


def walk_whole(n):
    """n steps of T/n; the context is read again at the start of every step."""
    h1, v1, h2, v2 = Z0; tau = T_DEPTH / n
    for _ in range(n):
        xi = CC * h1
        h1, v1 = cons_step(h1, v1, W1, 0.0, tau)
        h2, v2 = cons_step(h2, v2, W2, xi, tau)
    return np.array([h1, v1, h2, v2])


def walk_layers(k):
    """Each of the 8 layers in k substeps of 1/k; the context is read once at the layer's start and held."""
    h1, v1, h2, v2 = Z0; tau = T_DEPTH / LAYERS / k
    for _ in range(LAYERS):
        xi = CC * h1
        for _ in range(k):
            h1, v1 = cons_step(h1, v1, W1, 0.0, tau)
            h2, v2 = cons_step(h2, v2, W2, xi, tau)
    return np.array([h1, v1, h2, v2])


def layers_limit():
    """The limit of walk_layers: in each layer the exact flow with the context held."""
    z = Z0.copy()
    for _ in range(LAYERS):
        xi = CC * z[0]
        f = lambda y, xi=xi: np.array([y[1], -GAM * y[1] - W1 * W1 * y[0] + r_rem(y[0]),
                                       y[3], -GAM * y[3] - W2 * W2 * (y[2] - xi) + r_rem(y[2])])
        z = flow(f, z, T_DEPTH / LAYERS)
    return z


# CHECK 5: without the remainder the step is the flow at any step length (the linear part is integrated exactly)
hA, vA = cons_step(0.7, -0.2, W2, 0.3, 4.0, remainder=False)
hB, vB = 0.7, -0.2
for _ in range(16):
    hB, vB = cons_step(hB, vB, W2, 0.3, 0.25, remainder=False)
print(f"CHECK 5  no remainder: one step of 4 against 16 steps of 1/4, difference {abs(hA - hB) + abs(vA - vB):.1e}")
assert abs(hA - hB) + abs(vA - vB) < 1e-12

# CHECK 6: orders. Inside a layer (context held): second order. Over the stack (context read again): first order.
z_joint = flow(joint_field, Z0, T_DEPTH)
z_lay = layers_limit()
ns = np.array([8, 16, 32, 64, 128, 256]); kk = np.array([1, 2, 4, 8, 16, 32])
e_whole = np.array([abs(walk_whole(int(n))[2] - z_joint[2]) for n in ns])
e_lay = np.array([abs(walk_layers(int(k))[2] - z_lay[2]) for k in kk])
gap_limits = abs(z_lay[2] - z_joint[2])
p_whole, p_lay = -slope(ns[2:], e_whole[2:]), -slope(kk[1:5], e_lay[1:5])
print(f"CHECK 6  particle 2's end position. Context read at every step, against the joint flow: {['%.2e' % e for e in e_whole]}, "
      f"order {p_whole:.2f}")
print(f"         context held per layer, against that walk's own limit: {['%.2e' % e for e in e_lay]}, order {p_lay:.2f}")
print(f"         the two limits differ by {gap_limits:.3e}; walk of 8 steps: {abs(walk_whole(8)[2] - z_lay[2]):.3e} from the held limit")
assert 0.85 < p_whole < 1.15 and 1.85 < p_lay < 2.15
assert np.allclose(walk_whole(8), walk_layers(1))

# CHECK 6b: the leading defect of holding the context over one step. Against the joint flow, particle 2's velocity after one
#           step of tau is off by -(tau^2 / 2) (d force / d xi) (d xi / ds) = -(tau^2 / 2) w2^2 c v1, to third order.
ZB = np.array([0.6, 0.9, -0.5, 0.3])                    # a start with particle 1 moving
res = []
for tau in (0.1, 0.05, 0.025, 0.0125):
    xi = CC * ZB[0]
    v2_step = cons_step(ZB[2], ZB[3], W2, xi, tau)[1]
    v2_flow = flow(joint_field, ZB, tau)[3]
    res.append(abs(v2_step - v2_flow + 0.5 * tau * tau * W2 * W2 * CC * ZB[1]))
print(f"CHECK 6b one step with the context held, against the joint flow: velocity defect + (tau^2/2) w2^2 c v1 = "
      f"{['%.1e' % r for r in res]}, ratios on halving {['%.2f' % (res[i] / res[i + 1]) for i in range(3)]}")
assert all(7.0 < res[i] / res[i + 1] < 10.0 for i in range(3))     # 8 = third order, approached from above

# CHECK 7: the energy of particle 2 along the joint flow: dE/ds = -gamma v^2 + (dV/dxi)(dxi/ds)
sol = solve_ivp(lambda _, y: joint_field(y), (0, T_DEPTH), Z0, method="DOP853", rtol=1e-12, atol=1e-13, dense_output=True)
ss = np.linspace(0, T_DEPTH, 4001); Z = sol.sol(ss)
h1, v1, h2, v2 = Z
E2 = 0.5 * v2 ** 2 + 0.5 * W2 ** 2 * (h2 - CC * h1) ** 2 + (BETA / KAP) * np.cos(KAP * h2)
diss = -GAM * v2 ** 2
work = -W2 ** 2 * (h2 - CC * h1) * CC * v1                      # dV/dxi * dxi/ds, with xi = c h1
lhs = np.gradient(E2, ss, edge_order=2)
print(f"CHECK 7  energy balance of particle 2 along the joint flow: largest |dE/ds + gamma v^2 - (dV/dxi) xi'| = "
      f"{np.abs(lhs - diss - work)[5:-5].max():.1e} (the terms reach {np.abs(work).max():.2f})")
assert np.abs(lhs - diss - work)[5:-5].max() < 1e-4
# and with the context held (inside one layer) the energy only falls
f_held = lambda y: np.array([y[0 + 1], -GAM * y[1] - W2 * W2 * (y[0] - 0.8) + r_rem(y[0])])
solh = solve_ivp(lambda _, y: f_held(y), (0, 6.0), [-0.5, 0.9], method="DOP853", rtol=1e-12, atol=1e-13, dense_output=True)
sh = np.linspace(0, 6.0, 2001); hh, vh = solh.sol(sh)
Eh = 0.5 * vh ** 2 + 0.5 * W2 ** 2 * (hh - 0.8) ** 2 + (BETA / KAP) * np.cos(KAP * hh)
print(f"CHECK 7b context held: the energy's largest rise between samples {np.diff(Eh).max():.1e} (never rises)")
assert np.diff(Eh).max() < 1e-12

# CHECK 8: the hold rule. Step j of n uses layer floor(8 j / n); the depth time each layer's weights act for.
def hold_times(n, L=8):
    t = np.zeros(L)
    for j in range(n):
        t[min(int(math.floor(j * L / n + 1e-9)), L - 1)] += L / n
    return t


for n in (8, 10, 12, 16, 20, 24):
    print(f"CHECK 8  N = {n:2d}: time under each layer's weights {np.round(hold_times(n), 3).tolist()}")
assert np.allclose(hold_times(12), [4 / 3, 2 / 3] * 4) and np.allclose(hold_times(16), 1) and np.allclose(hold_times(24), 1)

# CHECK 9: at first order in the size of the fields, the walk at 12 steps differs from the walk at 8 by
#          (1/3) sum over pairs of (f_even - f_odd), each taken at the start state.
rng = np.random.default_rng(3)
Ws = rng.normal(size=(8, 2, 2)); bs = rng.normal(size=(8, 2))


def f_layer(l, x):
    return np.tanh(Ws[l] @ x + bs[l])


def hold_walk(x, n, eps, L=8):
    for j in range(n):
        l = min(int(math.floor(j * L / n + 1e-9)), L - 1)
        x = x + (L / n) * eps * f_layer(l, x)
    return x


xs = np.array([0.2, -0.1])
pred = sum((f_layer(2 * i, xs) - f_layer(2 * i + 1, xs)) / 3 for i in range(4))
for eps in (1e-2, 1e-3, 1e-4):
    d = (hold_walk(xs, 12, eps) - hold_walk(xs, 8, eps)) / eps
    print(f"CHECK 9  field size {eps:.0e}: (walk at 12 - walk at 8) / size differs from (1/3) sum (f_even - f_odd) by "
          f"{np.linalg.norm(d - pred):.1e} (the sum's norm is {np.linalg.norm(pred):.2f})")
assert np.linalg.norm((hold_walk(xs, 12, 1e-4) - hold_walk(xs, 8, 1e-4)) / 1e-4 - pred) < 1e-3
d16 = (hold_walk(xs, 16, 1e-4) - hold_walk(xs, 8, 1e-4)) / 1e-4
print(f"CHECK 9b the walk at 16 has no such term: (walk at 16 - walk at 8) / size = {np.linalg.norm(d16):.1e}")
assert np.linalg.norm(d16) < 1e-3

# CHECK 10: the linear field. One step multiplies by 1 + lambda, k steps by (1 + lambda/k)^k, the flow by exp(lambda).
lam = -2.0
print(f"CHECK 10 lambda = -2: one step {1 + lam:+.3f}, two {(1 + lam / 2) ** 2:+.3f}, three {(1 + lam / 3) ** 3:+.3f}, "
      f"four {(1 + lam / 4) ** 4:+.3f}, the flow {math.exp(lam):+.3f}")
Rm = np.array([[-1.0, 0.0], [0.0, 1.0]])             # a reflection: I + A with A = diag(-2, 0)
print(f"CHECK 10b a reflection I + A has determinant {np.linalg.det(Rm):+.0f}; every flow map exp(A t) has a positive one")
print("all checks pass\n")

# =====================================================================================================================
# FIGURE 1: measured
# =====================================================================================================================
ff = json.load(open(RES / "depth_smoothness_ff14.json"))["gate3"]["piecewise"]
sr = json.load(open(RES / "sr2np_l8/refinement_flow_confirmation_sr2-np-l8.json"))


def find_ppl(obj, want):
    """The as-trained perplexities by step count, wherever the json keeps them."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if want in str(k).lower() and isinstance(v, dict):
                return v
            got = find_ppl(v, want)
            if got:
                return got
    return None


NS = [8, 12, 16, 24]
pen_ff = [ff[str(n)] - ff["8"] for n in NS]
tr = find_ppl(sr, "trained")
if tr is not None and all(str(n) in tr for n in NS):
    vals = {n: float(tr[str(n)]) for n in NS}
    pen_sr = [math.log(vals[n] / vals[8]) if vals[8] > 20 else vals[n] - vals[8] for n in NS]
    src = "json"
else:                                                   # refine.log prints them: 47.81, 63.39, 91.30, 208.22
    pen_sr = [math.log(p / 47.81) for p in (47.81, 63.39, 91.30, 208.22)]
    src = "refine.log"
pen_trunk = [math.log(p / 46.89) for p in (46.89, 62.31, 96.00, 462.18)]     # branch-probe note, section 4.2
pen_probe = [math.log(p / 48.15) for p in (48.15, 46.85, 47.47, 52.40)]
print(f"measured ({src}):")
for name, p in (("FF14", pen_ff), ("SR2-NP-L8", pen_sr), ("trunk 84,500", pen_trunk), ("probe 84,500", pen_probe)):
    print(f"   {name:13s} penalty at 12, 16, 24 steps: {['%+.3f' % v for v in p[1:]]}")
assert abs(pen_ff[2] - 2.728) < 2e-3 and abs(pen_sr[2] - 0.647) < 2e-3 and abs(pen_trunk[2] - 0.717) < 2e-3
assert abs(pen_probe[3] - 0.085) < 2e-3

fig, ax = plt.subplots(figsize=(9.0, 5.0)); style(ax)
xs_ = np.arange(4)
series = (("the transformer FF14, 0.53B tokens, trained at 8", pen_ff, ORANGE, "o"),
          ("SR2-NP-L8-2B at step 84,500, trained at 8", pen_trunk, AQUA, "s"),
          ("SR2-NP-L8, 0.53B tokens, trained at 8", pen_sr, BLUE, "D"),
          ("the branch probe at step 84,500, trained at 8, 12 and 16", pen_probe, YELLOW, "^"))
for name, p, col, mk in series:
    ax.plot(xs_, p, color=col, lw=2, marker=mk, ms=8, mec="white", mew=1.5, label=name, zorder=3)
ax.axhline(0, color=GREY, lw=1)
for name, p, dy in (("4.37", pen_ff, 0.0), ("2.29", pen_trunk, 0.0), ("1.47", pen_sr, 0.0), ("0.09", pen_probe, 0.0)):
    ax.text(3.08, p[3] + dy, name, color=INK, fontsize=10, va="center", ha="left")
ax.text(1.0, pen_ff[1] + 0.18, "2.12", color=INK, fontsize=10, ha="center", va="bottom")
ax.text(2.0, pen_ff[2] + 0.2, "2.73", color=INK, fontsize=10, ha="right", va="bottom")
ax.text(2.0, pen_trunk[2] + 0.17, "0.72", color=INK, fontsize=10, ha="right", va="bottom")
ax.text(2.0, pen_sr[2] - 0.17, "0.65", color=INK, fontsize=10, ha="left", va="top")
ax.text(2.0, pen_probe[2] - 0.15, "−0.01", color=INK, fontsize=10, ha="center", va="top")
ax.text(0.03, 4.25, "A transformer trained at 8, 12 and 16 steps\nhas not been measured (the arm FF14-VS).",
        color=MUTED, fontsize=10, va="top", ha="left")
ax.set_xticks(xs_); ax.set_xticklabels(["8\n(evaluated count)", "12", "16", "24\n(no model here was trained at it)"])
ax.set_xlim(-0.15, 3.45); ax.set_ylim(-0.35, 4.7)
ax.set_xlabel("steps over the same depth time", color=INK)
ax.set_ylabel("loss at that step count less loss at 8 (nats per token)", color=INK)
ax.set_title("Measured: the whole stack walked at more, smaller steps")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9.5)
save(fig, "wsr_measured.png")

# =====================================================================================================================
# FIGURE 2: a map is not a flow (closed form)
# =====================================================================================================================
fig, axs = plt.subplots(1, 2, figsize=(11.6, 5.2), gridspec_kw=dict(width_ratios=[1.0, 1.15]))
ax = axs[0]; style(ax)
Am = np.array([[-0.35, -1.5], [1.5, -0.35]]); p0 = np.array([1.0, 0.0])
tt = np.linspace(0, 1, 200); curve = np.array([expm(Am * t) @ p0 for t in tt])
ax.plot(curve[:, 0], curve[:, 1], color=INK, lw=2.2, label="the flow over one unit of depth time", zorder=2)
for k, col, mk in ((1, ORANGE, "o"), (2, AQUA, "s"), (4, BLUE, "D")):
    pts = [p0]
    for _ in range(k):
        pts.append(pts[-1] + (1.0 / k) * Am @ pts[-1])
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.6, marker=mk, ms=6.5, mec="white", mew=1.2,
            label=f"{k} explicit step{'s' if k > 1 else ''} of length {'1' if k == 1 else '1/' + str(k)}", zorder=3)
end = curve[-1]
ax.plot([end[0]], [end[1]], marker="*", ms=15, color=YELLOW, mec=INK, mew=0.8, ls="none", zorder=5,
        label="a step that integrates the linear field exactly: any length")
ax.plot([p0[0]], [p0[1]], marker="o", ms=5, color=INK, ls="none", zorder=6)
ax.text(p0[0] + 0.03, p0[1] - 0.09, "start", color=INK, fontsize=10, va="top")
ax.set_aspect("equal"); ax.set_xlim(-0.35, 1.3); ax.set_ylim(-0.2, 1.65)
ax.set_xlabel("first coordinate", color=INK); ax.set_ylabel("second coordinate", color=INK)
ax.set_title("(a) One step, smaller steps, and the flow")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=9.5)

ax = axs[1]; style(ax)
lams = np.linspace(-3.2, 1.0, 400)
ax.axhline(0, color=GREY, lw=1)
ax.plot(lams, np.exp(lams), color=INK, lw=2.2, label="the flow: exp(λ)")
ax.plot(lams, 1 + lams, color=ORANGE, lw=1.8, label="1 step: 1 + λ")
ax.plot(lams, (1 + lams / 2) ** 2, color=AQUA, lw=1.8, label="2 steps: (1 + λ/2)²")
ax.plot(lams, (1 + lams / 4) ** 4, color=BLUE, lw=1.8, label="4 steps: (1 + λ/4)⁴")
ax.axvline(-2, color=MUTED, lw=0.9, ls=(0, (4, 3)))
ax.plot([-2, -2, -2, -2], [-1, 0, (1 - 0.5) ** 4, math.exp(-2)], ls="none", marker="o", ms=6, color=INK, zorder=5)
ax.annotate("one step turns the\nstate around: −1", xy=(-2, -1), xytext=(-1.55, -1.55), color=INK, fontsize=9.5,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8), va="center")
ax.annotate("two steps: 0\nfour: 0.06\nthe flow: 0.14", xy=(-2, 0.07), xytext=(-3.1, 1.25), color=INK, fontsize=9.5,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8), va="center")
ax.set_xlim(-3.2, 1.0); ax.set_ylim(-2.3, 2.8)
ax.set_xlabel("λ, the rate of the linear field (per unit of depth time)", color=INK)
ax.set_ylabel("factor applied to the state", color=INK)
ax.set_title("(b) The same, for every rate")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9.5)
fig.suptitle("Closed form, a linear field: a residual step is not the flow of its field", fontsize=12.5, fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "wsr_map_vs_flow.png")

# =====================================================================================================================
# FIGURE 3: the hold rule (exact, from the rule)
# =====================================================================================================================
fig, ax = plt.subplots(figsize=(9.6, 4.9)); style(ax, grid=False)
counts = [8, 10, 12, 16, 20, 24]
TONE = ("#2a78d6", "#86b6ef")                              # even layers, odd layers (one hue, two steps of its ramp)
for row, n in enumerate(counts):
    y = len(counts) - 1 - row; hstep = 8 / n
    for j in range(n):
        l = min(int(math.floor(j * 8 / n + 1e-9)), 7); s0 = j * hstep
        ax.add_patch(plt.Rectangle((s0 + 0.012, y - 0.3), hstep - 0.024, 0.6, facecolor=TONE[l % 2], edgecolor="white", lw=0))
        if s0 + hstep > l + 1 + 1e-9 and l < 7:            # the part of the step that lies in the next layer's interval
            ax.add_patch(plt.Rectangle((l + 1, y - 0.3), s0 + hstep - 0.012 - (l + 1), 0.6, facecolor="none",
                                       edgecolor="white" if l % 2 == 0 else BLUE, hatch="////", lw=0))
        ax.text(s0 + hstep / 2, y, str(l), color="white" if l % 2 == 0 else INK, fontsize=9.5, ha="center", va="center",
                zorder=6, bbox=dict(boxstyle="round,pad=0.12", facecolor=TONE[l % 2], edgecolor="none"))
    t = hold_times(n)
    note = "every layer acts for 1" if np.allclose(t, 1) else \
        "layers act for " + " or ".join(sorted({("%.2f" % v).rstrip("0").rstrip(".") for v in t}, reverse=True))
    ax.text(8.15, y, note, color=INK, fontsize=9.5, va="center", ha="left")
    ax.text(-0.15, y, f"{n} steps", color=INK, fontsize=10.5, va="center", ha="right")
for b in range(9):
    for y in range(len(counts)):
        ax.plot([b, b], [y + 0.32, y + 0.5], color=INK, lw=1.0, zorder=5)
        ax.plot([b, b], [y - 0.5, y - 0.32], color=INK, lw=1.0, zorder=5)
ax.add_patch(plt.Rectangle((8.15, -0.72), 0.5, 0.3, facecolor=TONE[0], edgecolor="white", hatch="////", lw=0))
ax.text(8.75, -0.57, "depth time of the next layer,\nwalked with this layer's weights", color=INK, fontsize=9, va="center", ha="left")
ax.set_xlim(-1.3, 12.2); ax.set_ylim(-0.95, len(counts) - 0.25)
ax.set_yticks([]); ax.set_xticks(range(9))
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_bounds(0, 8)
ax.set_xlabel("depth time (ticks between the rows: the eight trained layers' own intervals)", color=INK)
ax.xaxis.set_label_coords(0.39, -0.09)
ax.set_title("From the rule: the layer whose weights each step uses (number in the box)")
save(fig, "wsr_hold_rule.png")

# =====================================================================================================================
# FIGURE 4: two refinements on the toy (computed)
# =====================================================================================================================
fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.7))
ax = axs[0]; style(ax)
sol_j = solve_ivp(lambda _, y: joint_field(y), (0, T_DEPTH), Z0, method="DOP853", rtol=1e-11, atol=1e-12, dense_output=True)
sgrid = np.linspace(0, T_DEPTH, 600)
ax.axhline(0, color=INK, lw=2.2, label="the joint flow (both particles move together)", zorder=2)
# the held-context flow, layer by layer
z = Z0.copy(); hs_held, ss_held = [], []
for l in range(LAYERS):
    xi = CC * z[0]
    f = lambda y, xi=xi: np.array([y[1], -GAM * y[1] - W1 * W1 * y[0] + r_rem(y[0]),
                                   y[3], -GAM * y[3] - W2 * W2 * (y[2] - xi) + r_rem(y[2])])
    s_ = solve_ivp(lambda _, y: f(y), (0, 1.0), z, method="DOP853", rtol=1e-11, atol=1e-12, dense_output=True)
    tloc = np.linspace(0, 1, 60); hs_held.extend(s_.sol(tloc)[2]); ss_held.extend(l + tloc); z = s_.y[:, -1]
ss_held = np.array(ss_held); hs_held = np.array(hs_held)
ax.plot(ss_held, hs_held - sol_j.sol(ss_held)[2], color=BLUE, lw=1.8,
        label="each layer's flow, the context held inside the layer", zorder=3)
# the trained walk: 8 steps
zs = [Z0.copy()]
for _ in range(8):
    h1_, v1_, h2_, v2_ = zs[-1]; xi = CC * h1_
    a1 = cons_step(h1_, v1_, W1, 0.0, 1.0); a2 = cons_step(h2_, v2_, W2, xi, 1.0)
    zs.append(np.array([a1[0], a1[1], a2[0], a2[1]]))
zs = np.array(zs)
ax.plot(range(9), zs[:, 2] - sol_j.sol(np.arange(9.0))[2], ls="none", marker="o", ms=8, color=ORANGE, mec="white", mew=1.4,
        label="the walk of 8 steps (the model as trained)", zorder=4)
for b in range(1, 8):
    ax.axvline(b, color=GRID, lw=0.8, zorder=1)
ax.set_xlabel("depth time", color=INK); ax.set_ylabel("second particle's position\nless the joint flow's", color=INK)
ax.set_title("(a) Three objects that share eight steps")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=9.5)

ax = axs[1]; style(ax)
ax.loglog(ns / 8, e_whole, color=ORANGE, lw=2, marker="o", ms=7, mec="white", mew=1.3,
          label="context read again at every step:\ndistance from the joint flow", zorder=3)
ax.loglog(kk[:5], e_lay[:5], color=BLUE, lw=2, marker="D", ms=7, mec="white", mew=1.3,
          label="context held inside each layer:\ndistance from that walk's own limit", zorder=3)
ax.axhline(gap_limits, color=MUTED, lw=1.1, ls=(0, (4, 3)))
ax.text(31, gap_limits * 0.8, "distance between the two limits", color=MUTED, fontsize=9.5, va="top", ha="right")
kref = np.array([4.0, 32.0])
ax.loglog(kref, e_whole[2] * 0.45 * (kref / 4) ** -1, color=GREY, lw=1.2); ax.text(30, e_whole[2] * 0.45 / 8 * 0.62, "slope −1", color=MUTED, fontsize=9.5, ha="right")
ax.loglog(kref[:1].tolist() + [16.0], [e_lay[2] * 0.4, e_lay[2] * 0.4 / 16], color=GREY, lw=1.2)
ax.text(6.3, e_lay[2] * 0.4 / 4 * 0.45, "slope −2", color=MUTED, fontsize=9.5, ha="right")
ax.set_xticks([1, 2, 4, 8, 16, 32]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
ax.set_xlabel("steps per trained layer", color=INK)
ax.set_ylabel("distance at the end of the depth", color=INK); ax.set_ylim(4e-5, 0.6)
ax.set_title("(b) How fast each walk approaches its limit")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=9.5)
fig.suptitle("Computed on a toy (two particles, the second reads the first): two refinements, two limits", fontsize=12.5,
             fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "wsr_two_refinements_toy.png")

# =====================================================================================================================
# FIGURE 5: the modified potential (computed on a one-dimensional toy)
# =====================================================================================================================
fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.5))
ax = axs[0]; style(ax)
xx = np.linspace(-1.75, 1.75, 500)
V1 = lambda x: 0.25 * (x * x - 1) ** 2
dV1 = lambda x: x ** 3 - x
ax.plot(xx, V1(xx), color=INK, lw=2.2, label="the potential V")
for h, col in ((0.15, BLUE), (0.3, ORANGE)):
    ax.plot(xx, V1(xx) + 0.25 * h * dV1(xx) ** 2, color=col, lw=1.8, label=f"V + (h/4)|V′|², step length h = {h}")
ax.set_ylim(-0.05, 1.5); ax.set_xlabel("position", color=INK); ax.set_ylabel("potential", color=INK)
ax.set_title("(a) The potential a coarse step follows")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=9.5)

ax = axs[1]; style(ax)
hs1 = np.array([0.2, 0.1, 0.05, 0.025, 0.0125]); xq = 1.3
ep = [abs((xq - h * dV1(xq)) - flow(lambda y: -dV1(y), [xq], h)[0]) for h in hs1]
em = [abs((xq - h * dV1(xq)) - flow(lambda y, h=h: -(dV1(y) + 0.5 * h * (3 * y * y - 1) * dV1(y)), [xq], h)[0]) for h in hs1]
ax.loglog(hs1, ep, color=INK, lw=2, marker="o", ms=7, mec="white", mew=1.3, label="distance from the flow of V")
ax.loglog(hs1, em, color=BLUE, lw=2, marker="D", ms=7, mec="white", mew=1.3, label="distance from the flow of V + (h/4)|V′|²")
print(f"figure 5: orders {slope(hs1[1:], ep[1:]):.2f} and {slope(hs1[1:], em[1:]):.2f} at position {xq}; "
      f"h V'' runs from {hs1[-1] * (3 * xq * xq - 1):.2f} to {hs1[0] * (3 * xq * xq - 1):.2f}")
ax.text(hs1[2] * 0.9, ep[2] * 1.5, f"order {slope(hs1[1:], ep[1:]):.1f}", color=INK, fontsize=10, ha="right")
ax.text(hs1[2] * 1.12, em[2] * 0.55, f"order {slope(hs1[1:], em[1:]):.1f}", color=INK, fontsize=10, ha="left")
ax.set_xticks(hs1); ax.set_xticklabels([("%g" % h) for h in hs1]); ax.minorticks_off()
ax.set_xlabel("step length h", color=INK); ax.set_ylabel("distance after one explicit step", color=INK)
ax.set_title("(b) One explicit step against the two flows")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=9.5)
fig.suptitle("Computed on a toy: one explicit step down a potential is, to one order more, the flow of another potential",
             fontsize=12.5, fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "wsr_modified_potential.png")
