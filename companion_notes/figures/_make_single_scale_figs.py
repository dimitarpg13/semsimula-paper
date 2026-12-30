"""Figures for semantic_templates/The_Single_Scale_of_Semantic_Templates.md (2026-12-20).

No trained model is read here. Every curve is computed from the closed forms of the note, in units of the inflection
radius x* (so kappa = 1/sqrt(2) and the calibrated mode width sigma = 1/2), except where a panel says otherwise.
Measured numbers that appear as markers are quoted from the notes named in the captions. Writes into figures/single_scale/:
  ss_scale.png       (a) well, force, overlap and density membership against distance; (b) the calibrated mode over its well
  ss_units.png       (a) one template in the geometry matcher's cloud widths and in inflection radii; (b) four conventions, one curve
  ss_dimension.png   (a) where a cloud's own members sit, in inflection radii, against the matching dimension; (b) their overlaps
  ss_gate.png        (a) the firing gate against distance for three sharpnesses; (b) the training signal at the gate against the threshold
  ss_capture.png     (a) firing and capture in the plane of distance and kinetic energy; (b, c) two simulated probes in one well
  ss_operating.png   (a) the separation a template needs from its hardest rival; (b) the overlap ceiling for admission to a bank
  ss_creation.png    (a) the no-autocatalysis radius; (b) the live count with products inside and outside the binding region; (c) width mismatch
  ss_trajectory.png  (a) the 2022 trajectory rule at the calibrated width against the impact parameter; (b) its dilution with window length
"""
from pathlib import Path
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.stats import chi2, norm
from scipy.special import erf

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GREY, PALE = "#1F2937", "#6B7280", "#9CA3AF", "#F3F4F6"
C = ["#3B82F6", "#DC2626", "#059669", "#F59E0B", "#7C3AED"]          # fixed categorical order
OUT = Path(__file__).resolve().parent / "single_scale"; OUT.mkdir(exist_ok=True)
K2 = 0.5                                                             # kappa^2 with x* = 1


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def bc(d):
    return np.exp(-K2 * d ** 2)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


# 1. the single scale
d = np.linspace(0, 3.2, 600)
fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.8))      # drawn near the book's text width (6 in), so its type prints near 7 pt
ax = axs[0]
ax.plot(d, 1 - bc(d), color=C[1], lw=2, label="normalised well potential")
ax.plot(d, bc(d), color=C[0], lw=2, label="overlap of two calibrated modes")
ax.plot(d, 2 * K2 * d * bc(d) / (2 * K2 * math.exp(-0.5)), color=C[2], lw=2, label="restoring force, scaled to its peak")
ax.plot(d, bc(d) ** 4, color=C[4], lw=1.6, ls="--", label="density membership weight (overlap to the 4th)")
ax.axvline(1, color=INK, lw=0.8, ls=":")
ax.text(1.0, 1.035, "x*: force maximum, steepest overlap, overlap 0.607", fontsize=9.5, color=INK, ha="center", va="bottom", transform=ax.get_xaxis_transform())
ax.set_xlabel("centroid distance, in inflection radii"); ax.set_ylabel("value")
ax.set_title("(a) one length, four curves", loc="left", pad=22, fontsize=11); ax.legend(fontsize=9.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1); clean(ax)
ax = axs[1]
x = np.linspace(-3.2, 3.2, 600)
ax.plot(x, 1 - bc(x), color=C[1], lw=2, label="well profile")
dens = np.exp(-x ** 2 / (2 * 0.25)); ax.plot(x, dens, color=C[0], lw=2, label="calibrated mode density, width x*/2 (peak 1)")
ax.plot(x, np.sqrt(dens), color=C[0], lw=1.4, ls="--", label="its root density (peak 1)")
ax.fill_between(x, 0, dens, where=np.abs(x) <= 1, color=C[0], alpha=0.12, label="shaded: 95.4% of the mode lies inside x*")
for s in (-1, 1):
    ax.axvline(s, color=INK, lw=0.8, ls=":")
ax.set_xlabel("displacement from the centre, in inflection radii"); ax.set_ylabel("value")
ax.set_title("(b) the mode sits inside the harmonic core\n(one direction)", loc="left", pad=8, fontsize=11); ax.legend(fontsize=9.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1); clean(ax)
save(fig, "ss_scale.png")

# 2. units: one template, two width conventions; four conventions, one curve
fig, axs = plt.subplots(1, 2, figsize=(9.4, 5.0))      # drawn near the book's text width (6 in), so its type prints near 7 pt
ax = axs[0]
rings = [(1.0, C[0], "-", "1 cloud width (geometry matcher)"), (2.0, INK, "-", "1 inflection radius = 2 cloud widths\n(well radius 1 in the well frame)"),
         (2 * math.sqrt(2 * math.log(2)), C[3], "--", "binding radius at threshold 0.5\n(1.18 x*)"), (math.sqrt(chi2.ppf(0.99, 2)), C[2], ":", "99% reach of the cloud in 2 dimensions\n(1.52 x*)")]
for r, col, ls, lab in rings:
    ax.add_patch(Circle((0, 0), r, fc="none", ec=col, ls=ls, lw=1.8, label=lab))
rng = np.random.default_rng(7); pts = rng.normal(0, 1, (300, 2)); ax.scatter(*pts.T, s=5, color=C[0], alpha=0.35)
ax.plot(0, 0, "o", color=INK, ms=5)
ax.set_xlim(-3.8, 3.8); ax.set_ylim(-3.8, 3.8); ax.set_aspect("equal")
ax.set_xlabel("cloud widths"); ax.set_ylabel("cloud widths")
ax.set_title("(a) one template, two meanings of width", loc="left", fontsize=11); ax.legend(fontsize=9.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1); clean(ax)
ax = axs[1]
d = np.linspace(0, 3, 400)
ax.plot(d, 1 - (1 - np.exp(-K2 * d ** 2)), color=C[0], lw=5, alpha=0.35, label="book: one minus normalised V, kappa = 1/(x* root 2)")
ax.plot(d, np.exp(-d ** 2 / 2), color=C[0], lw=1.6, label="code bank: exp(-q/2), precision 1/x* squared")
ax.plot(d, np.exp(-(d ** 2) * 0.5), color=INK, lw=1.0, ls="--", label="deployment note: exp(-x Lambda x),\nLambda = 1/(2 x* squared)")
ax.plot(d, np.exp(-(2 * d) ** 2 / 2), color=C[4], lw=1.8, label="geometry matcher density at the same centres\n(overlap to the 4th)")
ax.set_xlabel("distance, in inflection radii"); ax.set_ylabel("value at distance")
ax.set_title("(b) four conventions, calibrated: three coincide", loc="left", fontsize=11); ax.legend(fontsize=9.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1); clean(ax)
save(fig, "ss_units.png")

# 3. dimension
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axs[0]
dims = np.arange(1, 65)
ax.plot(dims, np.sqrt(chi2.ppf(0.5, dims)) / 2, color=C[0], lw=2, label="median own member")
ax.plot(dims, np.sqrt(chi2.ppf(0.99, dims)) / 2, color=C[1], lw=2, label="99% reach")
for th, col in [(0.5, C[3]), (0.1, C[2])]:
    r = math.sqrt(2 * math.log(1 / th)); ax.axhline(r, color=col, ls="--", lw=1.2)
    ax.text(64, r + 0.06, f"binding radius at threshold {th}", ha="right", fontsize=8.5, color=col)
ax.axhline(1, color=INK, ls=":", lw=0.8); ax.text(64, 1.06, "x*", ha="right", fontsize=8.5)
for dd, lab, ha, off in [(8, "rank 8", "right", -0.4), (10, "geometry matcher", "left", 0.4), (31, "31, the most discriminant directions", "left", 0.4)]:
    ax.axvline(dd, color=GREY, lw=0.6)
    ax.text(dd + off, 0.3, lab, fontsize=8, color=MUTED, ha=ha)
ax.set_xlabel("dimension of the matching subspace"); ax.set_ylabel("distance from the centre, in inflection radii")
ax.set_title("(a) a cloud's own members leave the binding radius", loc="left"); ax.legend(fontsize=8.5, frameon=False, loc="upper left"); clean(ax)
ax = axs[1]
th = np.logspace(-6, 0, 500)
for i, dd in enumerate([2, 8, 16, 64]):
    ax.plot(th, chi2.sf(8 * np.log(1 / th), dd), color=C[i], lw=2, label=f"d = {dd}")
for t in (0.5, math.exp(-0.5)):
    ax.axvline(t, color=GREY, lw=0.8, ls=":")
ax.set_xscale("log"); ax.set_xlabel("threshold on the overlap"); ax.set_ylabel("share of own members above it")
ax.set_title("(b) the threshold that keeps a cloud's members depends on d", loc="left"); ax.legend(fontsize=9, frameon=False); clean(ax)
save(fig, "ss_dimension.png")

# 4. gate
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axs[0]
d = np.linspace(0, 2.5, 600); th0 = math.exp(-0.5)
for i, beta in enumerate([10, 30, 100]):
    ax.plot(d, 1 / (1 + np.exp(-beta * (bc(d) - th0))), color=C[i], lw=2, label=f"beta {beta}: gate width {7.245 / beta:.2f} x*")
ax.axvline(1, color=INK, ls=":", lw=0.8); ax.text(1.03, 0.55, "binding radius\nat threshold e^(-1/2)", fontsize=8.5)
ax.set_xlabel("distance to the template centre, in inflection radii"); ax.set_ylabel("firing rate over its maximum")
ax.set_title("(a) the gate, threshold e^(-1/2)", loc="left"); ax.legend(fontsize=8.5, frameon=False); clean(ax)
ax = axs[1]
t = np.linspace(0.001, 0.999, 500)
ax.plot(t, t * np.sqrt(2 * np.log(1 / t)), color=C[0], lw=2)
ax.axvline(th0, color=INK, ls=":", lw=0.8); ax.text(th0 + 0.015, 0.05, "maximum at e^(-1/2) = 0.607\nwhere the well pulls hardest", fontsize=8.5)
for tv, lab in [(0.9, "0.9"), (0.5, "0.5"), (0.1, "0.1"), (0.031, "0.031")]:
    ax.plot(tv, tv * math.sqrt(2 * math.log(1 / tv)), "o", color=C[1], ms=6)
    ax.text(tv, tv * math.sqrt(2 * math.log(1 / tv)) + 0.03, lab, ha="center", fontsize=8.5, color=C[1])
ax.set_xlabel("threshold on the overlap"); ax.set_ylabel("slope of the overlap at the gate, times x*")
ax.set_title("(b) training signal on the centre at the gate", loc="left"); clean(ax)
save(fig, "ss_gate.png")

# 5. capture: a 2D probe in one Gaussian well, BAOAB-free velocity Verlet with light damping
def simulate(x0, v0, gamma, steps=4000, dt=0.01):
    x = np.array(x0, float); v = np.array(v0, float); out = []
    def force(p):
        return -2 * K2 * p * math.exp(-K2 * p @ p)                 # depth 1, mass 1, x* = 1
    f = force(x)
    for _ in range(steps):
        v = v + 0.5 * dt * f; x = x + dt * v; f = force(x); v = v + 0.5 * dt * f; v = v * math.exp(-gamma * dt)
        out.append((x.copy(), 0.5 * v @ v, math.exp(-K2 * x @ x)))
    return out
runs = [("speed 0.7: captured", (-2.6, 0.4), (0.7, 0.0), 0.05, C[0]), ("speed 0.9: escapes", (-2.6, 0.4), (0.9, 0.0), 0.05, C[1])]
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
ax = axs[0]
d = np.linspace(0, 3, 400)
ax.fill_between(d, 0, bc(d), color=C[0], alpha=0.12, label="bound: kinetic energy over depth below the overlap")
ax.plot(d, bc(d), color=C[0], lw=2)
ax.axhline(0.5, color=C[3], ls="--", lw=1.2); ax.axvline(math.sqrt(2 * math.log(2)), color=C[3], ls="--", lw=1.2)
ax.text(1.25, 0.53, "threshold 0.5: a probe whose kinetic\nenergy is half the depth", fontsize=8.5, color=C[3])
ax.text(1.22, 0.85, "binding radius 1.18 x*", fontsize=8.5, color=C[3])
ax.set_xlabel("distance to the centre, in inflection radii"); ax.set_ylabel("kinetic energy over well depth")
ax.set_ylim(0, 1.05); ax.set_title("(a) firing is capture at a fixed energy", loc="left"); ax.legend(fontsize=8, frameon=False, loc="upper right"); clean(ax)
for lab, x0, v0, g, col in runs:
    tr = simulate(x0, v0, g)
    xy = np.array([p for p, _, _ in tr]); ke = np.array([k for _, k, _ in tr]); ov = np.array([o for _, _, o in tr])
    axs[1].plot(*xy.T, color=col, lw=1.4, label=lab)
    tt = np.arange(len(tr)) * 0.01
    en = ke - ov
    axs[2].plot(tt, en, color=col, lw=1.6, label=lab)
    if (en < 0).any():
        tc = tt[np.argmax(en < 0)]; axs[2].plot(tc, 0, "o", color=col, ms=7)
        axs[2].text(tc + 1.0, -0.55, "capture at the dot:\nthe template fires", fontsize=8.5, color=col)
axs[1].add_patch(Circle((0, 0), 1, fc="none", ec=INK, ls=":", lw=1)); axs[1].add_patch(Circle((0, 0), math.sqrt(2 * math.log(2)), fc="none", ec=C[3], ls="--", lw=1))
axs[1].plot(0, 0, "+", color=INK, ms=10)
axs[1].set_ylim(-2.2, 2.2); axs[1].set_aspect("equal"); axs[1].set_xlabel("inflection radii"); axs[1].set_ylabel("inflection radii")
axs[1].set_xlim(-3, 4); axs[1].set_title("(b) two probes, same start, damping 0.05", loc="left"); axs[1].legend(fontsize=8, frameon=False, loc="lower left"); clean(axs[1])
axs[2].axhline(0, color=INK, lw=0.8)
axs[2].set_xlabel("time, in units of x* over upsilon"); axs[2].set_ylabel("energy over depth")
axs[2].set_title("(c) energy over depth: below zero means captured", loc="left"); axs[2].legend(fontsize=8, frameon=False); clean(axs[2])
save(fig, "ss_capture.png")

# 6. operating point
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axs[0]
det = np.linspace(0.3, 0.995, 300)
for i, a in enumerate([0.01, 0.05, 0.10]):
    ax.plot(det, (norm.ppf(1 - a) + norm.ppf(det)) / 2, color=C[i], lw=2, label=f"false fires {int(a * 100)}%")
ax.axhline(0.475, color=C[1], ls=":", lw=1.2); ax.text(0.72, 0.6, "reader at Therefore against the twin: 0.48 x*\n(measured AUROC 0.75), dotted line", fontsize=8.5, color=C[1])
ax.axhline(3.0, color=C[2], ls=":", lw=1.2); ax.text(0.31, 3.06, "closest pair of geometry matcher clouds, MT and DS2: 3.0 x*", fontsize=8.5, color=C[2])
ax.set_xlabel("detection"); ax.set_ylabel("separation needed, in inflection radii")
ax.set_title("(a) separation from the hardest rival", loc="left"); ax.legend(fontsize=9, frameon=False, loc="center left"); clean(ax)
ax = axs[1]
a = np.logspace(-3, -0.5, 300)
for i, dv in enumerate([0.5, 0.9, 0.99]):
    dp = norm.ppf(1 - a) + norm.ppf(dv)
    ax.plot(a * 100, np.exp(-dp ** 2 / 8), color=C[i], lw=2, label=f"detection {int(dv * 100)}%")
ax.set_xscale("log"); ax.set_xlabel("false-fire rate, %"); ax.set_ylabel("largest admissible overlap with an existing template")
ax.set_title("(b) the admission ceiling of a bank", loc="left"); ax.legend(fontsize=9, frameon=False); clean(ax)
save(fig, "ss_operating.png")

# 7. creation
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
ax = axs[0]
dl = np.linspace(0, 4.5, 400); th = 0.5; r = math.sqrt(2 * math.log(1 / th))
ax.plot(dl, bc(dl), color=C[0], lw=2, label="trigger at the template centre")
ax.plot(dl, bc(np.maximum(dl - r, 0)), color=C[1], lw=2, label="worst trigger inside the binding region")
ax.axhline(th, color=C[3], ls="--", lw=1.2); ax.axvline(r, color=C[3], ls=":", lw=1); ax.axvline(2 * r, color=INK, ls=":", lw=1)
ax.text(2 * r + 0.08, 0.8, "safe placement beyond\ntwice the binding radius", fontsize=8.5)
ax.set_xlabel("placement displacement, in inflection radii"); ax.set_ylabel("overlap of the product with the matcher")
ax.set_title("(a) when a product re-triggers its template", loc="left"); ax.legend(fontsize=8, frameon=False, loc="lower left"); clean(ax)
ax = axs[1]
t = np.linspace(0, 12, 400); r0 = 1.0
for lab, dd, inside, col, ls in [("outside, no decay", 0.0, False, C[0], "-"), ("outside, decay 0.5", 0.5, False, C[0], "--"),
                                  ("inside, no decay", 0.0, True, C[1], "-"), ("inside, decay 0.5", 0.5, True, C[1], "--")]:
    if inside:
        g = r0 - dd; n = (np.exp(g * t) - 1) * r0 / g if g != 0 else r0 * t
    else:
        n = r0 * t if dd == 0 else (r0 / dd) * (1 - np.exp(-dd * t))
    ax.plot(t, n, color=col, ls=ls, lw=2, label=lab)
ax.set_yscale("log"); ax.set_ylim(0.1, 1e5)
ax.set_xlabel("time, in units of one over the firing rate"); ax.set_ylabel("expected live products")
ax.set_title("(b) one trigger: linear, saturating or runaway", loc="left"); ax.legend(fontsize=8, frameon=False); clean(ax)
ax = axs[2]
dims = np.arange(1, 129)
for i, rr in enumerate([1.05, 1.1, 1.2]):
    ax.plot(dims, (2 * rr / (1 + rr * rr)) ** (dims / 2), color=C[i], lw=2, label=f"widths differ by {int(round((rr - 1) * 100))}%")
ax.axhline(0.975, color=GREY, ls=":", lw=1); ax.text(128, 0.985, "cat and kitten, 0.975", ha="right", fontsize=8.5, color=MUTED)
ax.set_xlabel("dimension of the matching subspace"); ax.set_ylabel("overlap of two co-located modes")
ax.set_title("(c) a product with its own width is a stranger", loc="left"); ax.legend(fontsize=8.5, frameon=False, loc="lower left"); clean(ax)
save(fig, "ss_creation.png")

# 8. trajectory rule
def wbar(b, l):
    return np.exp(-2 * b ** 2) * (math.sqrt(math.pi / 2) / l) * erf(l / math.sqrt(2))
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axs[0]
b = np.linspace(0, 2.2, 400)
for i, l in enumerate([0.5, 1, 2, 4]):
    ax.plot(b, wbar(b, l), color=C[i], lw=2, label=f"window {l} x*")
ax.axhline(0.5, color=GREY, ls=":", lw=1)
ax.set_xlabel("closest approach to the template centre, in inflection radii"); ax.set_ylabel("average membership weight along the path")
ax.set_title("(a) the 2022 rule at the calibrated width", loc="left"); ax.legend(fontsize=9, frameon=False); clean(ax)
ax = axs[1]
l = np.logspace(-1, 1.3, 300)
for i, bb in enumerate([0, 0.5, 1.0]):
    ax.plot(l, wbar(bb, l), color=C[i], lw=2, label=f"closest approach {bb} x*")
ax.set_xscale("log"); ax.set_xlabel("window length along the path, in inflection radii"); ax.set_ylabel("average membership weight")
ax.set_title("(b) a long window dilutes a central pass", loc="left"); ax.legend(fontsize=9, frameon=False); clean(ax)
save(fig, "ss_trajectory.png")
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
