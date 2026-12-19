"""
Multi-channel ξ PARF-augmented SPLM — K-EMA × sparse PARF hybrid.

This module combines the two strongest SPLM extensions:

  1. **Multi-channel K-EMA ξ** from `multixi/model_multixi.py`:
     replaces the rank-1 causal cumulative mean with K learnable
     exponential moving averages at multiple decay scales, giving
     V_θ a multi-resolution summary of the past.

  2. **Sparse PARF pair-interactions** from `model_parf_sparse.py`:
     the Gumbel-softmax top-k pair routing that adds V_φ(h_t, h_s)
     particle-exchange forces on top of V_θ.

Architecture (per layer)
------------------------

    ξ^{(k)}_t  =  Σ_{s ≤ t} W_k[t, s] · h_s       (K causal EMAs, learnable α_k)
    V_θ       :  ℝ^{(K+1)·d} → ℝ                   (wide MLP on [ξ_1..ξ_K, h])
    V_φ       :  ℝ^d × ℝ^d → ℝ                     (unchanged structural/competitive pair potential)
    U_t       =  V_θ(ξ_t, h_t)  +  Σ_{s<t} ~m_{ts} · V_φ(h_t, h_s)
    f_t       =  -∇_{h_t} U_t
    h_new     =  velocity-Verlet(h, f, m, γ, dt)

The only change vs SparsePARFLM is that `causal_cumulative_mean` is
replaced by `MultiChannelXi` and V_theta is widened from 2d→1 to
(K+1)d→1.  Everything else — V_φ, score head, sparse routing,
mass model, LN-after-step, causal detach — is inherited unchanged.

Inheritance
-----------
    MultiXiPARFLM  →  SparsePARFLM  →  PARFLM

The model works with any V_φ variant (structural, competitive,
MLP) and all P8 patches (LN-before-distance, per-layer scale,
softsign, bilinear Θ).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).parent
_PARENT_DIR = _THIS_DIR.parent
sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(_PARENT_DIR))
sys.path.insert(0, str(_PARENT_DIR / "multixi"))

from model_parf_sparse import (  # noqa: E402
    SparsePARFConfig,
    SparsePARFLM,
    _has_analytical_grad,
)
from model_parf import StructuralVPhi  # noqa: E402  (vphi_analytic_force)
from model_multixi import (  # noqa: E402
    MultiChannelXi,
    ScalarPotentialMultiXi,
    log_spaced_alpha_inits,
)
from cfc_baoab import (  # noqa: E402
    cfc_substep,
    decode_velocity,
    encode_velocity,
    lowrank_cfc_substep, lowrank_damped_substep, lowrank_overdamped_substep,
    lowrank_iso_overdamped_substep,
    indefinite_lowrank_modes, indefinite_lowrank_modes_split, indefinite_lowrank_modes_chol,
    lowrank_iso_damped_substep, lowrank_series_damped_substep, series_terms_for, proj_modes, lift_modes,
    lowrank_modes,
    ou_step,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def _autocast_active(device_type: str) -> bool:
    """Whether autocast is on for this device type (works on torch 2.2 and >= 2.4)."""
    try:
        return torch.is_autocast_enabled(device_type)
    except TypeError:
        return (torch.is_autocast_cpu_enabled() if device_type == "cpu"
                else torch.is_autocast_enabled())


def _to_fp32(x):
    """Floating tensors (also inside lists and tuples) to float32; no copy if already float32."""
    if torch.is_tensor(x):
        return x.float() if x.is_floating_point() else x
    if isinstance(x, (list, tuple)):
        return type(x)(_to_fp32(v) for v in x)
    return x


@dataclass
class MultiXiPARFConfig(SparsePARFConfig):
    """Sparse PARF config extended with multi-channel K-EMA ξ parameters.

    Defaults give a 4-channel hand-picked multi-resolution past
    (matching the R6.h.0 K-EMA pilot):
      α₁ = 0.0   → ξ^(1) = h_t      (no past)
      α₂ = 0.5   → effective horizon ~2 tokens
      α₃ = 0.9   → effective horizon ~10 tokens
      α₄ = 0.99  → effective horizon ~100 tokens
    """
    xi_channels: int = 4
    xi_alpha_inits: List[float] = field(
        default_factory=lambda: [0.0, 0.5, 0.9, 0.99]
    )
    xi_learnable: bool = True
    xi_alpha_init_mode: str = "explicit"   # "explicit" | "log_spaced"
    xi_tau_max: float = 100.0

    # ── Pair-potential family (Gate 0, 2026-09-18) ───────────────────
    # 'sparse_topk'  : the deployed Gumbel straight-through top-k V_phi.
    #                  DEFAULT -- every run predating this option is
    #                  bit-identical under it, and nothing below is built.
    # 'xi_attention' : family A of paper_v5 sections/17f -- all-to-all soft
    #                  routing read off the DETACHED xi summary, so
    #                  alpha(t,s) is constant w.r.t. h_t and the induced
    #                  force remains the gradient of a scalar potential
    #                  (lem:cm-detached-routing).  Implemented by
    #                  model_xi_attention.XiRoutedConservativeAttention,
    #                  imported lazily because that module imports from
    #                  THIS one -- a module-level import would be circular.
    #                  Selecting it drops V_phi and score_head entirely.
    # ── Content-addressed xi routing (A2, 2026-09-18) ────────────────
    # The existing EMA is exactly softmax_s[(t-s)*log alpha_j], so adding a
    # content term inside that same softmax generalises it rather than
    # replacing it:
    #     alpha_j(t,s) = softmax_s[(t-s)*log alpha_j + q_j(h_t).k_j(h_s)/sqrt(d_k)]
    # W_q is zero-initialised, so with this off OR on at step 0 the model is
    # bit-identical -- which is what lets a probe warm-start from a trained
    # checkpoint exactly.  This targets the xi -> V_theta path (87.6% of
    # compute) rather than the pair path that `pair_potential` governs.
    xi_content_route: bool = False
    xi_content_d_k: int = 48
    xi_content_init_scale: float = 0.02

    # ── Relaxed force law (conservativity-price probe, 2026-09-19) ────
    # Measures what the gradient constraint costs, per
    # companion_notes/Measuring_the_Price_of_Conservativity.md.
    #
    # 'none'            : DEFAULT.  f = -grad U exactly.  Nothing is built
    #                     and every run predating this option is unchanged.
    # 'nonconservative' : Arm N.  f = -grad U + lambda * g_psi(xi, h), with
    #                     g_psi vector-valued, so the field need not be
    #                     integrable and the defect kappa is free to grow.
    # 'potential'       : Arm C.  The SAME parameter budget routed through a
    #                     scalar: f = -grad(U + lambda * Phi_psi(xi, h)).
    #                     The force is still a gradient, so kappa == 0 by
    #                     construction.  This is the control that separates
    #                     "the model wanted non-conservativity" from "the
    #                     model wanted more parameters".
    #
    # lambda is ALWAYS zero-initialised, making step 0 bit-identical and the
    # warm start exact.  psi is NOT: the force depends on the product, so
    # zeroing both makes both gradients vanish (see the note's SS3.3).
    # 'attention'       : Arm N-attn.  The added force is the §5.1 direct
    #                     exchange -- standard causal multi-head attention,
    #                     softmax(qk/sqrt(d_k)) @ v with an output
    #                     projection, nothing detached, injected rather than
    #                     derived from a potential.  Its conservative
    #                     counterpart is pair_potential='xi_attention'
    #                     (family A), which is the SAME mechanism made
    #                     conservative by the framework's own rules: routing
    #                     read off detached xi and the force taken as the
    #                     gradient of a scalar.  The pair measures what
    #                     conservativity costs using a mechanism already
    #                     known to work -- GPT-2 beats this model 1.49x with
    #                     it -- rather than a random field that may simply
    #                     have failed to find the useful direction.
    # 'attention_residual' : Arm R.  The SAME DirectExchangeForce as
    #                     'attention', same parameters and same lambda, but
    #                     its output is written into h AFTER the integrator
    #                     instead of entering f.  This is the only arm that
    #                     changes how routed information becomes
    #                     representation rather than what is routed.  A
    #                     transformer writes sum_j alpha_ij v_j straight into
    #                     the residual stream; every other arm here makes the
    #                     same quantity a FORCE, which sets velocity rather
    #                     than position and so arrives late and smeared by
    #                     the integrator.  Arm N measured the force delivery
    #                     at +0.21 PPL; R is the paired test of whether the
    #                     delivery, not the routing, is what costs the gap.
    #                     The write displaces position and PRESERVES
    #                     velocity: h_prev shifts with h, so the finite
    #                     difference (h - h_prev)/dt is unchanged.  That is
    #                     the natural lift of a transformer's velocity-free
    #                     residual write into a second-order state.
    force_relaxation: str = "none"
    relax_hidden: int = 128
    relax_init_scale: float = 0.02
    relax_lambda_per_layer: bool = True
    # How the added term is held at zero on step 0.
    #
    # 'zero_readout' : DEFAULT.  The field's OUTPUT layer is zeroed and its
    #                  input layer is random, so the term is identically
    #                  zero at init while the readout carries a live,
    #                  well-conditioned gradient from step 1 -- the standard
    #                  zero-init-the-output-projection trick.
    # 'scalar'       : a single learnable lambda in front of a fixed random
    #                  field, zero-initialised.  SUPERSEDED: lambda can
    #                  scale that field but not orient it, and a random
    #                  direction in d dimensions overlaps the useful one by
    #                  only about 1/sqrt(d) with arbitrary per-batch sign,
    #                  so lambda random-walks instead of growing.  Raising
    #                  relax_init_scale does not help: it scales signal and
    #                  noise together, and Adam is scale-invariant in the
    #                  gradient.  Kept to reproduce the 2026-09-19 run.
    relax_gate: str = "zero_readout"
    relax_attn_d_k: int = 48        # attention modes only
    relax_attn_heads: int = 4
    # Routing source for 'attention_potential'. Defaults to 'h' so the
    # conservative arm is parameter-matched against 'attention', which
    # routes from h. Both are conservative -- the lemma requires the
    # routing be detached, not that it come from xi -- so charging xi's
    # extra width to "conservativity" would confound the measurement.
    relax_attn_route_from: str = "h"
    # G3' (protocol SS5.10): QK-normalised routing for 'attention_potential'
    # -- cosine scores times a clamped learnable per-head logit scale, the
    # creation gate's `cgqk` scheme. Off by default: bit-identical to G3.
    relax_attn_qk_norm: bool = False
    # PM1 (protocol SS5.15, 2026-10-05): bosonic Poisson-mode registers. K
    # shared mode prototypes mu_v; each token creates particles in mode v at
    # rate equal to its overlap exp(-kappa_v^2 |h_s - mu_v|^2), and each
    # particle survives to the next token with probability lambda_v. The
    # occupation phi_v(t) = sum_{s<t} lambda_v^(t-1-s) overlap_v(s) is then
    # EXACTLY the Poisson mean of an immigration-death process. The force is
    # -grad_h of U = -sum_v phi_v(t) a_v exp(-kappa_v^2 |h - mu_v|^2): linear
    # in phi, so carrying only the mean is exact. Strict past (s < t), so phi
    # does not depend on h_t and the force is a gradient in h_t. 0 = off.
    poisson_modes: int = 0
    # SR2 (protocol SS5.9 / SS5.19, 2026-10-06): integrate the low-rank stiff
    # modes as exact forced DAMPED oscillators (book Prop 45) instead of the
    # split A(dt/2) O(dt) A(dt/2); the O-step then acts on the complement of
    # span(U) only. Needs integrator='baoab_cfc_lowrank' and a constant scalar
    # gamma. Off by default: bit-identical to the split scheme.
    lowrank_damped_flow: bool = False
    # Route 3 (companion_notes/productization/eigensolves_optimization/, files 6 to 8,
    # 2026-12-05): SR2's exact damped flow WITHOUT the modes. The A substeps sum
    # the flow of the whole low-rank part L = G G^T as a Taylor series in time in
    # the P-dimensional factor space (cfc_baoab.lowrank_series_damped_substep), so
    # the per-token SVD, its float64 work and its host synchronisations go away.
    # The scheme changes with it: all P modes are exact (not the
    # lowrank_max_modes stiffest), the kick subtracts the whole low-rank force,
    # and friction is exact on all of R^d inside the flow, with no O-step (PMX's
    # arrangement). A new integrator, so a new arm. Needs lowrank_damped_flow,
    # fixed_gamma and langevin_T = 0; not with PMX, FO-b or per-mode damping.
    # lowrank_series_terms terms per piece, lowrank_series_pieces pieces per half
    # step. False = off (bit-identical).
    lowrank_series_flow: bool = False
    lowrank_series_terms: int = 20
    lowrank_series_pieces: int = 1
    # With lowrank_series_flow: keep the operator G G^T live inside the flow, so
    # the backward pass differentiates the flow with respect to the bank (the
    # current scheme detaches its stiff modes; the series makes this cheap).
    # False = the operator detached, as the modes are (the CPU prototype).
    lowrank_series_live_operator: bool = False
    # Analytic V_phi force (2026-10-18; Eliminating_the_Autograd_Dependency_in_VPhi.md):
    # f_phi = -grad_h U_pair in closed form instead of torch.autograd.grad, so no
    # forward pass needs an autograd graph (no_grad inference) and training needs
    # one backward through V_phi instead of a double backward. Same function, so
    # equal to the autograd force up to float rounding. It includes the router
    # term: the straight-through gate's gradient through the score head's softmax
    # is live in eval as in training, and moves individual logits by up to 3.5 on
    # the trained G2 (debug/vphi_ste_term.py). Supported: sparse gathered V_phi of
    # kind structural / structural_competitive (the gathered form is the plain
    # Gaussian gate), Theta 'mlp' with tanh, detached or live sources, no value
    # transport, no exchange potential inside U_pair. False = off (bit-identical).
    vphi_analytic_force: bool = False
    # 2026-11-02: with vphi_analytic_force, wrap the closed-form pair force in
    # torch.utils.checkpoint (non-reentrant), so its (B, T, k, H) intermediates
    # are recomputed in the backward instead of kept: about 3/4 of a layer's
    # activation memory on the code arms, at the cost of one pair-force forward,
    # not the whole layer's. Same arithmetic (RNG state restored for the
    # recompute). Only while grad is enabled. False = off (bit-identical).
    vphi_force_checkpoint: bool = False
    # FO-b (depth_ladder/First_vs_Second_Order_Series.md SS5.13, 2026-10-19): a
    # true first-order (overdamped) layer step, the gradient flow dh/dt = mu f(h)
    # with mobility mu = dt / (2 m), dt the trained layer step cfg.dt. Same
    # A-B-A splitting and one force evaluation as the BAOAB step: the stiff
    # low-rank modes relax exactly (lowrank_overdamped_substep; with PMX the
    # frozen spring alpha I + modes on all of R^d, lowrank_iso_overdamped_substep), everything
    # else takes the gradient step mu dt f = (dt^2 / 2m) f -- the step FO-a's
    # soft directions take from rest -- and no velocity exists (h_prev_out =
    # h_new, no O-step, gamma unused). Unlike FO-a, which keeps the inertial
    # flow inside each step and only drops the velocity between layers, this
    # removes inertia everywhere. mu uses the trained cfg.dt, fixed at construction,
    # not the substep or a probe's step, so the per-layer flow and Cell 6b-7's
    # Gate 3 refine one fixed gradient flow. Supported: integrator=
    # 'baoab_cfc_lowrank' on every layer, with or without PMX's exact wells, T = 0.
    # False = off (bit-identical).
    first_order_overdamped: bool = False
    # SR3-crit (depth_ladder/SR_Series_Settling_and_Refinement.md SS5.13, 2026-10-20;
    # Position_Dependent_Damping_and_Reinforcement_Field.md SS11.2): per-mode
    # damping of the retained stiff modes inside SR2's exact damped flow,
    # gamma_i = gamma_0 + 2 zeta omega_i with omega_i^2 = kappa_i / m (the book's
    # mode-resolved friction, SS7a), zeta this value; the complement keeps
    # gamma_0 in the O-step. No parameters, no gradient through gamma (kappa_i
    # is detached by the eigensolve; m is detached here). None = off
    # (bit-identical SR2). Needs lowrank_damped_flow without PMX.
    stiff_mode_damping_ratio: float | None = None
    # Learned gamma(h) (protocol SS5.13, 2026-10-20, queue item 2): the damping
    # ratio of the stiff modes produced per token and layer by a small head on
    # the layer input, zeta(h) = zeta_0 exp(head(h)), applied as
    # gamma_i(h) = gamma_0 + 2 zeta(h) omega_i inside SR2's exact damped flow
    # (the complement keeps gamma_0). The head's last layer starts at zero, so
    # zeta = zeta_0 = damping_ratio_init exactly at initialisation: near SR2's own
    # damping (amended 2026-10-20 after SR3-crit, critical damping, settled 8.5%
    # behind SR2; the first design started at zeta = 1). The log parameterisation
    # moves zeta multiplicatively in both directions; zeta is capped at 10, and
    # the added term is never negative, so the damping never falls below SR2's.
    # Gradient flows through zeta; the head's parameters form the clip group
    # 'damping_head'. The trained distribution of zeta(h) is the arm's primary
    # measurement (zeta_stats). Overrides stiff_mode_damping_ratio. False = off.
    learned_damping_ratio: bool = False
    damping_head_hidden: int = 64
    damping_ratio_init: float = 0.005
    # Well reachability (protocol p-dead-wells, 2026-10-28): XI6-CODE's layer-1
    # wells all drifted off the states (nearest well 3.4 |h| away, occupancy 0),
    # where a well has no force and no gradient and cannot come back. With rho
    # set, every training layer step records its inputs, and
    # pop_well_reach_penalty() returns the mean over layers of
    #     mean_t relu(min_k |h_t - mu_k| / |h_t| - rho)^2,
    # the nearest well's excess distance relative to the state, which the caller
    # weights and adds to the loss. h and the context
    # channels are detached, so the term moves the wells (mu_proj and the depth
    # code) to the states, never the states or the channels to the wells; its
    # gradient does not depend on occupancy. At rho = 3 it is zero on every
    # layer-1 token of the healthy five-channel arms (largest ratio 2.52) and on
    # under 0.5% of layer-0 tokens. Needs a V_theta exposing attractor_centres.
    # None = off (bit-identical).
    well_reach_rho: Optional[float] = None
    poisson_halflife_min: float = 4.0     # tokens; per-mode half-lives are
    poisson_halflife_max: float = 128.0   # log-spaced over this range
    # PM1-cap (protocol SS5.15, 2026-10-08): bound every well depth smoothly,
    # a = cap * tanh(a_raw / cap), so no well can grow past |cap|. A
    # reparameterisation of the depth only: the force stays the exact gradient
    # of U at fixed phi. Depths start at 0 and tanh(0) = 0, so the force is
    # still exactly zero at step 0. None = off (bit-identical to PM1).
    poisson_depth_cap: Optional[float] = None
    # Per-layer flow inference mode (protocol SS5.19, FLOW-C / FLOW-R,
    # 2026-10-09): each layer runs as k substeps of dt/k, with the context xi,
    # V_theta's low-rank quadratic and (PM1) the occupations phi taken at the
    # layer's first substep, the remaining force applied as kicks at every
    # substep, and one LayerNorm projection at the end of the layer. On SR2
    # this refinement converges (FLOW-R). k = 1 is the trained model, bit for
    # bit. Inference only: eval mode, FockMultiXiPARFLM, integrator
    # 'baoab_cfc_lowrank', no reverse channel.
    substeps_per_layer: int = 1
    # PMX (protocol SS5.15, 2026-10-10): integrate the Poisson-mode wells
    # exactly. Their quadratic at the layer step's start (phi fixed) -- an
    # isotropic curvature alpha plus an indefinite rank-K part -- joins V_theta's
    # low-rank part in the exact damped flow, which then covers all of R^d
    # (no O-step); the kick keeps only what that misses (13% of PM1's layer-1
    # wells force with the rank part of the top 16 wells, 4.7% with all of
    # them; debug/pm_wells_curvature.py). Vtheta is
    # treated exactly as under SR2: its retained low-rank modes go into the
    # exact flow, the soft ones (lowrank_max_modes) stay in the kick. Needs
    # poisson_modes > 0, lowrank_damped_flow and langevin_T = 0. False = off
    # (bit-identical).
    poisson_wells_exact: bool = False
    # PMX's rank part per token: every well's force and isotropic curvature go
    # into the exact flow, but only the rank part W of the token's M strongest
    # wells (by force) joins the eigensolve; the rest of W stays in the kick
    # (13% of PM1's layer-1 wells force at M = 16). lowrank_max_modes + M must
    # be <= 32: the GPU's batched solvers stop at 32 x 32 (an 80 x 80 version
    # ran at > 26 s/step, 2026-10-10).
    poisson_wells_exact_modes: int = 16
    # Content-selective Poisson modes (Stage 0', 2026-10-23; Implementing_Semantic_Templates_A_Path.md
    # SS7, debug/narrow_wells_design.py). The default modes do not discriminate between tokens: the
    # centres sit outside layer 0's small state cloud, one set of centres serves two layers whose
    # clouds lie far apart, and in d = 384 an isotropic Gaussian cannot grade (distances concentrate).
    # rank r > 0 matches in a learned rank-r subspace per layer instead:
    #   E_v = exp(-kappa_v^2 |P_l (h - mu_{l,v})|^2),  kappa_v^2 = c_{l,v} / D2_l,
    # with per-layer centres mu_l (L, K, d), projection P_l (L, r, d), learned width factor c (L, K)
    # and D2_l a running median of the squared projected token distance (a buffer), so the width
    # follows the cloud as it grows. mu_l, P_l and D2_l are set from the layer's own token states on
    # the first training forward (P_l = their top-r principal directions; centres = k-means cluster
    # means in span(P_l), k-means++ seeded).
    # The potential stays a scalar function of h, so the force stays conservative; its curvature lies
    # in span(P_l). Explicit kick only (needs poisson_wells_exact = False). 0 = off (bit-identical).
    poisson_match_rank: int = 0
    poisson_match_c_init: float = 1.0          # selectivity >= 0.5, coverage 100% at K = 16 and 64 (debug/verify_pm_match.py)
    poisson_match_ema: float = 0.99
    # Particle store (Stage 0'', 2026-10-31; Implementing_Semantic_Templates_A_Path.md SS7): a
    # write-once, block-causal store of CREATED particles, the degree of freedom a template
    # needs and neither a slot register (rewritten in place, fixed M) nor a Poisson mode
    # (deepens a well at a fixed centre) supplies. K particle types. At every layer l each token
    # s bears, for each type j, a particle with existence e = E_j(h_s) -- the Stage 0' rank-r
    # overlap of the token with the type, its Poisson creation mean -- and payload
    # mu = h_s + delta_j, written once. A particle born at (layer b, token s) acts on every
    # token t > s at every layer l >= b through the well
    #     U = -sum a_{l,j} e lambda_j^(t-1-s) exp(-kappa_{l,j}^2 |P_l (h_t - mu)|^2),
    # the explicit -grad_{h_t} U (strict past, so e and mu are constant in h_t); the loss
    # reaches the creating token through e and mu (live, the Gen 3 convention). The number of
    # live particles at token t grows as K t: the state is no longer O(1) in the input. Depths
    # a start at 0 (force exactly 0 at step 0); half-lives lambda_j log-spaced over
    # [HALFLIFE_MIN, HALFLIFE_MAX] tokens; matcher mu_l, P_l, D2_l set from the layer's states
    # on the first training forward as in Stage 0'. One force evaluation per layer; explicit
    # kick only. 0 = off (bit-identical). Tag 'ps<K>r<rank>'.
    particle_store: int = 0
    particle_store_rank: int = 8
    particle_store_c_init: float = 1.0
    particle_store_ema: float = 0.99
    particle_store_halflife_min: float = 1.0   # the 1-16 range keeps content in the occupations (debug/pm_halflife_range.py)
    particle_store_halflife_max: float = 16.0
    # False: no spontaneous death (lambda = 1, no half-life parameter); a particle lives until a
    # reaction consumes it, which is what lets the live count grow with the input (a decaying
    # memory saturates at sum_j E_j / (1 - lambda_j), bounds note Lemma 2). Tag suffix 'nd'.
    particle_store_decay: bool = True
    particle_store_payload: str = "live"       # 'live' | 'detached': does the loss reach h_s through the payload mu?
    relax_attn_logit_scale_init: float = 1.0 / 0.07
    relax_attn_logit_scale_max: float = 100.0
    # Fix the gate instead of learning it. None learns lambda (or holds it
    # at 1 under zero_readout); a float pins every layer there and freezes
    # it, which is how the PPL-versus-kappa curve is swept. Two probes have
    # now shown a learned gate reports as much about the optimiser as about
    # the architecture: a scalar gate diffused as sqrt(t), and a zero
    # readout surged to 50% force share and raised the loss.
    relax_lambda_fixed: Optional[float] = None
    # Which hidden states the exchange field's LOSS GRADIENT reaches. The
    # forward force is identical in every setting; only the backward pass
    # differs (2026-09-29, the gradient-starvation probes):
    #   'default'  -- as trained: 'attention' back-propagates through q, k
    #                 and v into every token; 'attention_potential' detaches
    #                 alpha and h_src, and its force is constant in h_t, so
    #                 it sends NO gradient into any hidden state.
    #   'detached' -- 'attention' only: its inputs are detached, which puts
    #                 it in exactly the starved class 'attention_potential'
    #                 trains in.
    #   'live'     -- 'attention_potential' only: the same conservative
    #                 force, written out as sum_s alpha W_uq^T W_v h_s over
    #                 LIVE h and h_s, so the forward is unchanged and the
    #                 learning signal returns.
    relax_grad_path: str = "default"
    # The same choice for the two channels every arm carries (2026-10-01,
    # Gradient_Starvation_Investigation.md). Under causal_force both detach
    # their sources, so -- measured on the trained no-exchange and
    # conservative-only checkpoints -- NO loss gradient reaches an earlier
    # token through either. 'live' keeps every forward value as trained and
    # only lets the backward pass reach those tokens:
    #   vphi_grad_path='live' -- V_phi's sources (and the score head's source
    #       input) are live h; the force is still dV_phi/dh_t with sources
    #       held fixed, taken w.r.t. an alias of h_t so no reaction force
    #       appears.
    #   xi_grad_path='live'   -- xi is built from live h; the force is still
    #       the partial in h with xi held fixed (xi enters through a node the
    #       force is never differentiated w.r.t.).
    vphi_grad_path: str = "default"
    xi_grad_path: str = "default"

    # Router-free pair force (2026-12-19; companion_notes/mean_field/
    # Repairing_the_Kernel_Mean_Field_Surrogate.md, tests KM-A, KM-R, KT-D):
    #   'routed' -- the sparse top-k V_phi, as above (default);
    #   'dense'  -- the same structural V_phi heads averaged over EVERY
    #       earlier token, with no router:
    #           f_t = -s_l (min(t, k) / t) sum_{s<t} grad_{h_t} V_phi(h_t, h_s),
    #       k = vphi_field_k. A mean over t sources weighted like a sum over
    #       min(t, k) of them, as the routed force sums over its k sources
    #       (KM-R: the per-position scale). Sources are held fixed in the
    #       force, as in the routed force; with vphi_grad_path='live' the loss
    #       still reaches them. Built by a memory-bounded recompute: no graph
    #       is kept in the forward, and the backward rebuilds it for
    #       vphi_field_chunk query rows at a time. The score head (router) is
    #       left in the model unused. Needs the closed-form V_theta force (the
    #       BAOAB/CfC integrators). Check: scaleup/debug/verify_router_free_force.py.
    vphi_field: str = "routed"
    vphi_field_k: int = 16
    vphi_field_chunk: int = 128
    #   'mixrff' (2026-12-19; companion_notes/mean_field/Random_Features_for_
    #       the_Kernel_Mean_Field_Mixture.md, KM-R2 and its §7): the pair
    #       potential is a separable mixture of vphi_mix_terms Gaussians per head,
    #           V(h, h') = -C th~^T A th~' sum_m w_m exp(-c_m |l - l'|^2 - a_m |u - u'|^2),
    #       th~ = [W_theta h, 1] and l = W_l h with the heads' own maps, u the
    #       distance vector of vphi_mix_proj ('learned': a trained projection of
    #       vphi_mix_proj_dim rows, each of unit length; 'random': a fixed one;
    #       'full': the whole of LN(h)). It is carried by ONE fixed draw of
    #       vphi_mix_features random Fourier features per head and term, trained
    #       through: the frequencies are the draw scaled by the bandwidths. The
    #       force is that of 'dense', f_t = -s_l (min(t, k)/t) sum_{s<t}
    #       grad_{h_t} V(h_t, h_s), in linear time (a causal linear attention in
    #       chunks of vphi_mix_chunk positions), sources held fixed in the force.
    #       At the first forward the bandwidths are set from that batch so that
    #       term m has narrowness vphi_mix_nu[m] (its Gaussian's exponent at the
    #       median distances), a vphi_mix_type_share of it from the type distance;
    #       the weights start at vphi_mix_w0 and A at vphi_mix_A_init ('const':
    #       the constant-constant entry 1; 'eye': the identity; 'small': normal
    #       with std v_phi_init_scale). Check: scaleup/debug/verify_mix_field.py.
    vphi_mix_terms: int = 3
    vphi_mix_features: int = 256
    vphi_mix_proj: str = "learned"
    vphi_mix_proj_dim: int = 32
    vphi_mix_nu: tuple = (0.05, 0.5, 2.0)
    vphi_mix_type_share: float = 0.5
    vphi_mix_w0: float = 0.05
    vphi_mix_A_init: str = "const"
    vphi_mix_seed: int = 0
    vphi_mix_chunk: int = 64

    # 'sparse_topk' (V_phi, the PARF pair potential) | 'xi_attention' |
    # 'none' (2026-10-01): no pair potential at all -- V_phi, its score head
    # and its per-layer scale leave the model, the state_dict and the
    # optimiser. With it the model is multi-xi SPLM (V_theta(xi, h) + xi),
    # or Fock-SPLM when the Fock mechanism is on: runs 10 and 11 of the
    # depth-ladder protocol, the V_phi x Fock factorial. NOT
    # parameter-matched to the PARF arms.
    pair_potential: str = "sparse_topk"
    attn_n_heads: int = 4
    attn_d_k: int = 48
    attn_d_v: int = 48
    attn_kernel: str = "dot"               # 'dot' | 'rbf'
    attn_init_scale: float = 0.02          # small: enters as a perturbation
    attn_rbf_log_sigma_init: float = 0.0
    # Zero the query read-out W_uq so phi -- and hence the added potential
    # -- is identically zero at init.  Without it family A is NOT
    # bit-identical and cannot warm-start exactly.  'dot' kernel only.
    attn_zero_readout: bool = False

    # Stability: force clamping and LN-before-V_theta.
    force_clamp_max: Optional[float] = None   # clamp force to [-F, F] per dim
    ln_before_vtheta: bool = False            # LN(h) before V_theta evaluation

    # ── Integrator (see cfc_baoab.py) ────────────────────────────────
    # 'verlet'     : damped velocity-Verlet, friction folded into the
    #                1/(1+dt*gamma) coefficient.  The historical default;
    #                bit-identical to every run before this option existed.
    # 'baoab'      : palindromic splitting with an exact OU friction
    #                substep, exp(-gamma*dt), and a genuine velocity.
    # 'baoab_cfc'  : as 'baoab', but the stiff diagonal part of V_theta is
    #                propagated by its closed-form harmonic solution
    #                instead of an explicit kick -- unconditionally stable
    #                however sharp the wells become.  Requires a V_theta
    #                exposing ``harmonic_terms`` (anisotropic Gaussian).
    # 'baoab_cfc_lowrank' : as 'baoab_cfc', but the anisotropic *off*-diagonal
    #                coupling (the ``B_k B_k^T`` part) is ALSO integrated
    #                exactly, on the modes of the aggregate PSD low-rank
    #                operator ``L = sum_k g_k B_k B_k^T`` (mitigation "#1"
    #                of the CfC/BAOAB companion note).  This removes the last
    #                explicitly-integrated stiff channel, so an anisotropic
    #                well no longer has an ``omega dt < 2`` wall on any axis.
    #                Requires a V_theta exposing ``harmonic_terms_lowrank``.
    #                An A-substep Strang-splits the diagonal spring and the
    #                low-rank rotation (2nd order in their commutator, both
    #                factors unconditionally stable).
    #                STATUS (2026-08-30): mathematically correct and stable
    #                (see cfc_baoab.py's module docstring for the three bugs
    #                fixed getting it there), but NOT production-feasible at
    #                L=8/d=384/OWT scale -- the batched per-token SVD costs
    #                ~120 s/step at full width, ~50 s/step even restricted to
    #                the 2 stiffest layers via ``lowrank_layers`` (vs.
    #                ~10-15 s/step for 'baoab_cfc'), and the companion note's
    #                stiffness bracket (S:33) shows the curvature it bounds,
    #                sigma_max(B_k)^2, is only a weak correlate of the
    #                observed gradient spikes, not their driver.  Retained
    #                for completeness / smaller-scale future use; production
    #                training uses 'baoab_cfc'.
    integrator: str = "verlet"

    # Cap on the number of low-rank modes rotated exactly by the
    # 'baoab_cfc_lowrank' A-substep: keep only the ``lowrank_max_modes``
    # stiffest eigenmodes of ``L`` (the rest fall back to the explicit
    # kick, which is fine for the soft modes).  ``None`` keeps all
    # ``n_ctx * K * rank`` of them; a small cap bounds the per-token
    # ``P x P`` eigensolve when that aggregate is large.
    lowrank_max_modes: Optional[int] = None

    # Which driver extracts those eigenmodes.  'svd' is the historical path
    # (full torch.linalg.svd, or a randomised range-finder when truncating).
    # 'gram' eigendecomposes the P x P Gram G^T G instead -- measured 241x
    # faster at this model's shapes on an A100, because the randomised path
    # spends 99.6% of its time in three batched (d x q) QRs, and it returns
    # all P modes so truncation becomes unnecessary.  See _gram_eigh in
    # cfc_baoab.py for the condition-number tradeoff it accepts.
    lowrank_driver: str = "svd"

    # Restrict the (expensive) 'baoab_cfc_lowrank' exact off-diagonal
    # integration to a subset of layers -- the batched per-token SVD is the
    # whole cost of this arm, so running it on only the stiffest layers cuts
    # wall-clock roughly proportionally.  Layers not listed fall back to the
    # diagonal CfC substep ('baoab_cfc'), which is cheap and unconditionally
    # stable on its own diagonal spring.  ``None`` = every layer (original
    # behaviour).  Accepts any container of 0-based layer indices.
    lowrank_layers: Optional[frozenset] = None

    # Randomised-SVD cost knobs for the low-rank modes (see cfc_baoab.lowrank_modes):
    # subspace iterations and probe oversampling.  Fewer iterations / probes =
    # cheaper but slightly less accurate top-modes; the demoted soft modes go
    # to the (stable) explicit kick anyway, so modest values are safe.
    lowrank_niter: int = 2
    lowrank_oversample: int = 4

    # Compute -grad V_theta from its closed form instead of autograd.
    # This is what removes V_theta from the second-order `create_graph`
    # chain; orthogonal to the integrator choice, and forced on by the
    # BAOAB family (which needs the force split).  Ignored when V_theta
    # has no ``analytical_grad`` or when ln_before_vtheta is set.
    vtheta_analytic_force: bool = False

    # Thermostat temperature for the O-step.  0.0 = deterministic friction
    # only, which keeps a BAOAB run directly comparable to a Verlet one.
    langevin_T: float = 0.0
    langevin_noise_eval: bool = False         # sample noise in eval too


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def _router_free_v(heads, hq: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
    """V_phi(h_t, h_s) of structural heads on every pair (t, s): (B, Tq, Ts), summed over heads.

    The plain structural form -C Theta Phi / r that the routed path evaluates
    (forward_gathered, _pair_force_analytic); not V_phi.forward, which in the
    competitive heads normalises the type gate over the sources. Squared
    distances by the Gram expansion, so no (B, Tq, Ts, d) tensor is built.
    """
    d = hq.shape[-1]
    if heads[0].ln_before_distance:
        uq, us = F.layer_norm(hq, (d,)), F.layer_norm(hs, (d,))
    else:
        uq, us = hq, hs
    rr = ((uq * uq).sum(-1, keepdim=True) + (us * us).sum(-1).unsqueeze(1)
          - 2.0 * uq @ us.transpose(1, 2)).clamp_min(0.0)
    V = 0.0
    for hd in heads:
        lq, ls = hd.W_l(hq), hd.W_l(hs)
        D = ((lq * lq).sum(-1, keepdim=True) + (ls * ls).sum(-1).unsqueeze(1)
             - 2.0 * lq @ ls.transpose(1, 2)).clamp_min(0.0)
        lin1, lin2 = hd.phi_c_net[0], hd.phi_c_net[2]
        c = F.softplus(lin2(F.gelu(lin1(D.unsqueeze(-1)))).squeeze(-1))
        tq, ts = hd.W_theta(hq), hd.W_theta(hs)
        hid = ((hd.theta_w_q(tq) + hd.theta_w_d(tq) + hd.theta_b1).unsqueeze(2)
               + (hd.theta_w_s(ts) - hd.theta_w_d(ts)).unsqueeze(1))
        Theta = torch.tanh(hd.theta_w2(F.gelu(hid)).squeeze(-1))
        V = V + (-hd.C) * Theta * torch.exp(-c * D) / torch.sqrt(rr + hd.eps2)
    return V


def _router_free_weights(r0: int, r1: int, T: int, k: int, dtype, device) -> torch.Tensor:
    """W[t, s] = min(t, k) / t for s < t (rows r0..r1-1), else 0; row t = 0 is zero."""
    W = torch.tril(torch.ones(r1 - r0, T, dtype=dtype, device=device), r0 - 1)
    t = torch.arange(r0, r1, dtype=dtype, device=device).unsqueeze(1)
    return W * (torch.clamp(t, max=float(k)) / t.clamp_min(1.0))


class _RouterFreeForce(torch.autograd.Function):
    """f_t = -grad_{h_t} sum_{s<t} W_ts V_phi(h_t, h_s), sources held fixed.

    Forward keeps no graph; backward rebuilds it one block of query rows at a
    time and takes that block's vector-Jacobian product (the recompute of
    FlashAttention, Dao et al. 2022). Gradients reach the query states, the
    head parameters and, when h_src requires grad (vphi_grad_path='live'),
    the sources. Computed in float32 with autocast off.
    """

    @staticmethod
    def forward(ctx, h_q, h_src, heads, k, chunk, *params):
        ctx.heads, ctx.k, ctx.chunk = heads, int(k), int(chunk)
        ctx.src_grad = h_src.requires_grad
        ctx.save_for_backward(h_q, h_src)
        B, T, _ = h_q.shape
        out = []
        with torch.enable_grad(), torch.autocast(device_type=h_q.device.type, enabled=False):
            hs = h_src.detach().float()
            for r0 in range(0, T, ctx.chunk):
                r1 = min(T, r0 + ctx.chunk)
                hq = h_q[:, r0:r1].detach().float().requires_grad_(True)
                W = _router_free_weights(r0, r1, T, ctx.k, hq.dtype, hq.device)
                U = (W * _router_free_v(heads, hq, hs)).sum()
                g, = torch.autograd.grad(U, hq)
                out.append(-g)
        return torch.cat(out, 1).to(h_q.dtype)

    @staticmethod
    def backward(ctx, gf):
        h_q, h_src = ctx.saved_tensors
        params = [p for hd in ctx.heads for p in hd.parameters()]
        B, T, _ = h_q.shape
        gq = torch.zeros_like(h_q, dtype=torch.float32)
        gs = torch.zeros_like(h_src, dtype=torch.float32) if ctx.src_grad else None
        gp = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        with torch.enable_grad(), torch.autocast(device_type=h_q.device.type, enabled=False):
            hs = h_src.detach().float().requires_grad_(ctx.src_grad)
            for r0 in range(0, T, ctx.chunk):
                r1 = min(T, r0 + ctx.chunk)
                hq = h_q[:, r0:r1].detach().float().requires_grad_(True)
                W = _router_free_weights(r0, r1, T, ctx.k, hq.dtype, hq.device)
                U = (W * _router_free_v(ctx.heads, hq, hs)).sum()
                g, = torch.autograd.grad(U, hq, create_graph=True)
                live_p = [i for i, p in enumerate(params) if p.requires_grad]
                targets = [hq] + ([hs] if ctx.src_grad else []) + [params[i] for i in live_p]
                gr = torch.autograd.grad(-g, targets, gf[:, r0:r1].float(), allow_unused=True)
                gq[:, r0:r1] += gr[0]
                off = 1
                if ctx.src_grad:
                    if gr[1] is not None:
                        gs += gr[1]
                    off = 2
                for i, b in zip(live_p, gr[off:]):
                    if b is not None:
                        gp[i] += b
        out_p = tuple(a.to(p.dtype) if p.requires_grad else None for p, a in zip(params, gp))
        return (gq.to(h_q.dtype), None if gs is None else gs.to(h_src.dtype), None, None, None) + out_p


class _MixField(nn.Module):
    """The mixture pair potential carried by one fixed draw of random features (cfg.vphi_field='mixrff').

    Per head j (the structural heads' own W_theta and W_l) and term m:

        V_j(h, h') = -C_j th~^T A_j th~' sum_m w_jm k_jm(x, x'),   x = [W_l h; u(h)],
        k_jm(x, x') ~ z_jm(x) . z_jm(x'),  z_jm(x) = sqrt(2/R) cos(Omega_jm x + beta_jm),
        Omega_jm = G_jm diag(sqrt(2 c_jm) 1_{d_l}, sqrt(2 a_jm) 1_p),

    with G (standard normal) and beta (uniform on [0, 2 pi)) drawn once from vphi_mix_seed and kept as buffers, so a
    checkpoint keeps its draw. The force on token t, sources s < t held fixed,

        f_t = C_j grad_{h_t} [ th~_t^T M_t z_t ],   M_t = W_t sum_{s<t} w (A th~_s) z_s^T,  W_t = min(t, k) / t,

    is written in closed form, with the two contractions it needs, M_t z_t and M_t^T th~_t, taken as one causal
    linear attention in chunks: no (T, T) tensor and no per-position M_t is built. Autograd differentiates it in
    training like any other forward, so gradients reach the parameters and, through M_t, the sources.

    Every random draw (G, beta, the starting projection, a 'small' A) comes from generators seeded with
    vphi_mix_seed, never from torch's global stream, so a model with this field starts its other parameters exactly
    as the routed model built from the same seed does. NO_WEIGHT_DECAY names the parameters an optimizer split
    should keep out of weight decay: the log-bandwidths (decay would pull them toward c = a = 1), the term weights
    (scales) and the projection (its rows are normalised in use, so decay would only shrink their raw norm).
    """

    NO_WEIGHT_DECAY = ("logc", "loga", "w", "P")

    def __init__(self, heads, d: int, cfg):
        super().__init__()
        H, M, R = len(heads), int(cfg.vphi_mix_terms), int(cfg.vphi_mix_features)
        K1 = heads[0].W_theta.out_features + 1
        dl = heads[0].W_l.out_features
        proj = str(cfg.vphi_mix_proj)
        p = d if proj == "full" else int(cfg.vphi_mix_proj_dim)
        self.H, self.M, self.R, self.K1, self.dl, self.p, self.proj = H, M, R, K1, dl, p, proj
        self.ln = bool(heads[0].ln_before_distance)
        self.nu = tuple(float(x) for x in cfg.vphi_mix_nu)
        self.type_share = float(cfg.vphi_mix_type_share)
        self.chunk = int(cfg.vphi_mix_chunk)
        self.register_buffer("C", torch.tensor([float(hd.C) for hd in heads]))
        A = torch.zeros(H, K1, K1)
        kind = str(cfg.vphi_mix_A_init)
        if kind == "const":
            A[:, -1, -1] = 1.0
        elif kind == "eye":
            A[:] = torch.eye(K1)
        else:
            A.normal_(0.0, float(cfg.v_phi_init_scale),
                      generator=torch.Generator().manual_seed(int(cfg.vphi_mix_seed) + 1))
        self.A = nn.Parameter(A)
        self.logc = nn.Parameter(torch.zeros(H, M))
        self.loga = nn.Parameter(torch.zeros(H, M))
        self.w = nn.Parameter(torch.full((H, M), float(cfg.vphi_mix_w0)))
        g = torch.Generator().manual_seed(int(cfg.vphi_mix_seed))
        self.register_buffer("G", torch.randn(H, M, R, dl + p, generator=g))
        self.register_buffer("beta", torch.rand(H, M, R, generator=g) * (2.0 * math.pi))
        if proj == "full":
            self.P = None
        else:
            Q, Rr = torch.linalg.qr(torch.randn(d, p, generator=g))
            P0 = (Q * torch.sign(torch.diagonal(Rr)).unsqueeze(0)).t().contiguous()   # (p, d), orthonormal rows
            if proj == "learned":
                self.P = nn.Parameter(P0)
            else:
                self.register_buffer("P", P0)
        self.register_buffer("initialised", torch.zeros((), dtype=torch.bool))

    # ---- pieces
    def proj_matrix(self) -> Optional[torch.Tensor]:
        if self.P is None:
            return None
        if self.proj == "learned":     # unit rows: the projection's scale would duplicate the distance bandwidth
            return self.P / self.P.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return self.P

    def _maps(self, heads):
        Wt = torch.stack([hd.W_theta.weight for hd in heads]).float()      # (H, K, d)
        Wl = torch.stack([hd.W_l.weight for hd in heads]).float()          # (H, dl, d)
        return Wt, Wl

    def _inputs(self, h, Wt, Wl, Pn):
        """th~ (B,T,H,K1), l (B,T,H,dl), u (B,T,p), and the normalised state used by u."""
        th = torch.einsum("btd,hkd->bthk", h, Wt)
        th = torch.cat([th, torch.ones_like(th[..., :1])], -1)
        l = torch.einsum("btd,hld->bthl", h, Wl)
        un = F.layer_norm(h, (h.shape[-1],)) if self.ln else h
        u = un if Pn is None else un @ Pn.t()
        return th, l, u

    def _phase(self, l, u):
        """Omega x + beta: (B, T, H, M, R)."""
        sc = torch.sqrt(2.0 * torch.exp(self.logc.float())).unsqueeze(-1)   # (H, M, 1)
        sa = torch.sqrt(2.0 * torch.exp(self.loga.float())).unsqueeze(-1)
        G = self.G.float()
        return (torch.einsum("bthl,hmrl->bthmr", l, G[..., :self.dl]) * sc
                + torch.einsum("btp,hmrp->bthmr", u, G[..., self.dl:]) * sa + self.beta.float())

    @staticmethod
    def _pair_dists(a: torch.Tensor) -> torch.Tensor:
        """squared distances over the pairs s < t of a (T, n) or (H, T, n) tensor, flattened per leading index."""
        a2 = (a * a).sum(-1)
        D = (a2.unsqueeze(-1) + a2.unsqueeze(-2) - 2.0 * a @ a.transpose(-1, -2)).clamp_min(0.0)
        Tn = a.shape[-2]
        iu = torch.tril_indices(Tn, Tn, -1, device=a.device)
        return D[..., iu[0], iu[1]]

    @torch.no_grad()
    def medians(self, heads, h: torch.Tensor, max_pos: int = 256):
        """median squared type distance per head (H,) and median squared distance on u, over the pairs s < t of the
        first sequence of h (at most max_pos positions, evenly spaced)."""
        hf = h[0].float()
        if hf.shape[0] > max_pos:
            hf = hf[torch.linspace(0, hf.shape[0] - 1, max_pos, device=hf.device).long()]
        Wt, Wl = self._maps(heads)
        Pn = self.proj_matrix()
        th, l, u = self._inputs(hf.unsqueeze(0), Wt, Wl, None if Pn is None else Pn.float())
        Dl = self._pair_dists(l[0].transpose(0, 1))                          # (H, pairs)
        Du = self._pair_dists(u[0])
        return Dl.median(-1).values, Du.median()

    @torch.no_grad()
    def narrowness(self, heads, h: torch.Tensor) -> torch.Tensor:
        """nu_jm = c_jm Dl_j + a_jm Du at the medians of h: (H, M)."""
        Dl, Du = self.medians(heads, h)
        return torch.exp(self.logc.float()) * Dl.unsqueeze(-1) + torch.exp(self.loga.float()) * Du

    @torch.no_grad()
    def init_bandwidths(self, heads, h: torch.Tensor):
        """set log c, log a so that term m has narrowness nu[m] at the medians of h, a type_share of it from the type
        distance."""
        Dl, Du = self.medians(heads, h)
        nu = torch.tensor([max(x, 1e-4) for x in self.nu], device=Dl.device)           # (M,)
        ts = min(max(self.type_share, 1e-6), 1.0 - 1e-6)
        self.logc.copy_(torch.log(nu * ts).unsqueeze(0) - torch.log(Dl.clamp_min(1e-12)).unsqueeze(-1))
        self.loga.copy_((torch.log(nu * (1.0 - ts)) - torch.log(Du.clamp_min(1e-12))).expand(self.H, self.M))
        self.initialised.fill_(True)

    # ---- the force
    def force(self, heads, h_q: torch.Tensor, h_src: torch.Tensor, k: int) -> torch.Tensor:
        dt_out = h_q.dtype
        with torch.autocast(device_type=h_q.device.type, enabled=False):
            hq, hs = h_q.float(), h_src.float()
            B, T, d = hq.shape
            Wt, Wl = self._maps(heads)
            Pn = self.proj_matrix()
            Pn = None if Pn is None else Pn.float()
            A = self.A.float()
            wC = self.w.float()                                            # (H, M)
            R = self.R
            thq, lq, uq = self._inputs(hq, Wt, Wl, Pn)
            ths, ls, us = self._inputs(hs, Wt, Wl, Pn)
            phq = self._phase(lq, uq)
            zq = math.sqrt(2.0 / R) * torch.cos(phq)                         # (B,T,H,M,R)
            zs = math.sqrt(2.0 / R) * torch.cos(self._phase(ls, us))
            vs = torch.einsum("bthk,hjk->bthj", ths, A).unsqueeze(3) * wC.view(1, 1, self.H, self.M, 1)  # (B,T,H,M,K1)
            # causal linear attention over s < t, in chunks of C positions
            C = max(1, min(self.chunk, T))
            nc = (T + C - 1) // C
            pad = nc * C - T
            if pad:
                padf = lambda x: F.pad(x, (0,) * (2 * (x.dim() - 2)) + (0, pad))   # noqa: E731
                zq_, zs_, vs_, thq_ = padf(zq), padf(zs), padf(vs), padf(thq)
            else:
                zq_, zs_, vs_, thq_ = zq, zs, vs, thq
            sh = lambda x: x.reshape(B, nc, C, *x.shape[2:])                   # noqa: E731
            zq_, zs_, vs_, thq_ = sh(zq_), sh(zs_), sh(vs_), sh(thq_)
            S = torch.einsum("bnchmr,bnchmk->bnhmrk", zs_, vs_)              # per chunk
            S = torch.cat([torch.zeros_like(S[:, :1]), torch.cumsum(S, 1)[:, :-1]], 1)   # earlier chunks only
            mask = torch.tril(torch.ones(C, C, device=hq.device, dtype=hq.dtype), -1)
            A1 = torch.einsum("bnchmr,bnshmr->bnhmcs", zq_, zs_) * mask
            A2 = torch.einsum("bnchk,bnshmk->bnhmcs", thq_, vs_) * mask
            out1 = (torch.einsum("bnchmr,bnhmrk->bnchmk", zq_, S)
                    + torch.einsum("bnhmcs,bnshmk->bnchmk", A1, vs_))          # M_t z_t
            out2 = (torch.einsum("bnchk,bnhmrk->bnchmr", thq_, S)
                    + torch.einsum("bnhmcs,bnshmr->bnchmr", A2, zs_))          # M_t^T th~_t
            out1 = out1.reshape(B, nc * C, *out1.shape[3:])[:, :T]
            out2 = out2.reshape(B, nc * C, *out2.shape[3:])[:, :T]
            t = torch.arange(T, device=hq.device, dtype=hq.dtype)
            Wrow = (torch.clamp(t, max=float(k)) / t.clamp_min(1.0)).view(1, T, 1, 1, 1)
            Cj = self.C.float().view(1, 1, self.H, 1, 1)
            out1 = out1 * Wrow * Cj
            out2 = out2 * Wrow * Cj
            # through th~_t
            f = torch.einsum("bthk,hkd->btd", out1.sum(3)[..., :-1], Wt)
            # through z_t: d z / d phase = -sqrt(2/R) sin(phase)
            gph = -math.sqrt(2.0 / R) * torch.sin(phq) * out2                  # (B,T,H,M,R)
            sc = torch.sqrt(2.0 * torch.exp(self.logc.float())).view(1, 1, self.H, self.M, 1)
            sa = torch.sqrt(2.0 * torch.exp(self.loga.float())).view(1, 1, self.H, self.M, 1)
            G = self.G.float()
            gl = torch.einsum("bthmr,hmrl->bthl", gph * sc, G[..., :self.dl])
            f = f + torch.einsum("bthl,hld->btd", gl, Wl)
            gu = torch.einsum("bthmr,hmrp->btp", gph * sa, G[..., self.dl:])
            if Pn is not None:
                gu = gu @ Pn
            if self.ln:
                mu = hq.mean(-1, keepdim=True)
                sd = torch.sqrt(hq.var(-1, unbiased=False, keepdim=True) + 1e-5)
                uh = (hq - mu) / sd
                gu = (gu - gu.mean(-1, keepdim=True) - uh * (gu * uh).mean(-1, keepdim=True)) / sd
            f = f + gu
        return f.to(dt_out)

    def potential(self, heads, h_q: torch.Tensor, h_src: torch.Tensor, k: int) -> torch.Tensor:
        """sum_t W_t sum_{s<t} V(h_t, h_s) with the features, densely: (B,). For checks only (quadratic in T)."""
        hq, hs = h_q.float(), h_src.float()
        Wt, Wl = self._maps(heads)
        Pn = self.proj_matrix()
        Pn = None if Pn is None else Pn.float()
        thq, lq, uq = self._inputs(hq, Wt, Wl, Pn)
        ths, ls, us = self._inputs(hs, Wt, Wl, Pn)
        zq = math.sqrt(2.0 / self.R) * torch.cos(self._phase(lq, uq))
        zs = math.sqrt(2.0 / self.R) * torch.cos(self._phase(ls, us))
        T = hq.shape[1]
        Th = torch.einsum("bthk,hkj,bshj->bhts", thq, self.A.float(), ths)
        Kz = torch.einsum("bthmr,bshmr,hm->bhts", zq, zs, self.w.float())
        t = torch.arange(T, dtype=hq.dtype, device=hq.device)
        W = torch.tril(torch.ones(T, T, dtype=hq.dtype, device=hq.device), -1) * (
            torch.clamp(t, max=float(k)) / t.clamp_min(1.0)).unsqueeze(1)
        V = -(self.C.float().view(1, -1, 1, 1) * Th * Kz) * W
        return V.sum((1, 2, 3))


class _RelaxationField(nn.Module):
    """``(xi, h) -> R^out``.  out = d for Arm N, out = 1 for Arm C.

    Deliberately the same shape for both arms so the only difference is
    whether the output is a force or a potential.  Weights are drawn at
    ``init_scale``; the gate ``lambda`` in front of this module is what
    starts at zero.
    """

    def __init__(self, d: int, K: int, hidden: int, out_dim: int,
                 init_scale: float, gate: str = "zero_readout"):
        super().__init__()
        self.in_dim = (K + 1) * d
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=init_scale)
                nn.init.zeros_(m.bias)
        if gate == "zero_readout":
            # Output layer at zero: the field is identically zero at init,
            # so step 0 stays bit-identical, but dL/dW2 = delta (x)
            # GELU(W1 z) is non-zero and points where the loss wants to go.
            # W1 stays random and unlocks once W2 leaves zero.  Contrast the
            # 'scalar' gate, whose single coefficient can only rescale a
            # fixed random direction.
            nn.init.zeros_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)

    def forward(self, xis: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        B, T, K, d = xis.shape
        return self.net(torch.cat([xis.reshape(B, T, K * d), h], dim=-1))


def _matched_hidden(in_dim: int, d: int, hidden_n: int) -> int:
    """Hidden width for Arm C that matches Arm N's parameter count.

    Arm N:  in*H  + H + H*d + d
    Arm C:  in*H' + H' + H'  + 1
    """
    target = hidden_n * (in_dim + 1 + d) + d
    return max(1, round((target - 1) / (in_dim + 2)))


class MultiXiPARFLM(SparsePARFLM):
    """Sparse PARF with multi-channel K-EMA ξ replacing causal cumulative mean.

    Overrides two components of SparsePARFLM:
      1. V_theta: ScalarPotential(2d → 1) → ScalarPotentialMultiXi((K+1)d → 1)
      2. _layer_step: causal_cumulative_mean → MultiChannelXi

    All other layers (V_phi, score head, mass, LN, etc.) are inherited.
    """

    cfg: MultiXiPARFConfig

    def __init__(self, cfg: MultiXiPARFConfig):
        if not isinstance(cfg, MultiXiPARFConfig):
            raise TypeError(
                f"MultiXiPARFLM requires a MultiXiPARFConfig, "
                f"got {type(cfg)!r}."
            )
        # Resolve α-init before super().__init__ so the config is
        # fully populated when the parent stores it.
        if cfg.xi_alpha_init_mode == "log_spaced":
            alpha_inits = log_spaced_alpha_inits(
                cfg.xi_channels, cfg.xi_tau_max,
            )
            cfg.xi_alpha_inits = alpha_inits
        elif cfg.xi_alpha_init_mode == "explicit":
            alpha_inits = cfg.xi_alpha_inits
            if len(alpha_inits) != cfg.xi_channels:
                raise ValueError(
                    f"len(xi_alpha_inits)={len(alpha_inits)} != "
                    f"xi_channels={cfg.xi_channels}"
                )
        else:
            raise ValueError(
                f"unknown xi_alpha_init_mode={cfg.xi_alpha_init_mode!r} "
                "(expected 'explicit' or 'log_spaced')"
            )

        super().__init__(cfg)
        # FO-b's mobility mu = dt / (2 m) uses the trained layer step, fixed here:
        # probes that vary the step (Cell 6b-7 sets cfg.dt to the probe's dt) then
        # refine or extend one gradient flow instead of changing the mobility with it.
        self._fob_dt = float(cfg.dt)

        # ── Replace V_theta with the multi-xi version ──
        self.V_theta = ScalarPotentialMultiXi(
            d=cfg.d,
            hidden=cfg.v_hidden,
            depth=cfg.v_depth,
            K=cfg.xi_channels,
        )

        # ── K causal-EMA channels ──
        self.xi_module = MultiChannelXi(
            K=cfg.xi_channels,
            max_len=cfg.max_len,
            alpha_inits=alpha_inits,
            learnable=cfg.xi_learnable,
            content_route=getattr(cfg, "xi_content_route", False),
            d=cfg.d,
            content_d_k=getattr(cfg, "xi_content_d_k", 48),
            content_init_scale=getattr(cfg, "xi_content_init_scale", 0.02),
        )

        # ── Optional LN before V_theta (bounds force input range) ──
        if cfg.ln_before_vtheta:
            self.ln_before_v = nn.LayerNorm(cfg.d, eps=cfg.ln_eps)
        else:
            self.ln_before_v = None

        # ── Optional xi-routed conservative attention (family A) ──
        # getattr, not cfg.pair_potential: a checkpoint or notebook built
        # against an older config still loads and still takes the sparse
        # path, which is the whole point of the default.

        # Route 3: per layer, the series' relative tail of the last training forward (0-d device tensors, read
        # by the training loop at its logging step). A plain dict, not a buffer, so the state_dict is unchanged.
        self.series_tail = {}

        # ── Learned damping ratio zeta(h) of the stiff modes (2026-10-20) ──
        self.damping_head = None
        if getattr(cfg, "learned_damping_ratio", False):
            _hd = int(getattr(cfg, "damping_head_hidden", 64))
            self.damping_head = nn.Sequential(
                nn.Linear(cfg.d, _hd), nn.GELU(), nn.Linear(_hd, 1))
            nn.init.zeros_(self.damping_head[2].weight)
            nn.init.zeros_(self.damping_head[2].bias)             # zeta = zeta_0 exactly at initialisation
            self._zeta0 = float(getattr(cfg, "damping_ratio_init", 0.005))
            self._zeta_head_max = math.log(10.0 / self._zeta0)    # cap: zeta <= 10
            # per layer: median, p10, p90 of zeta and the fraction above 1, from the
            # last training forward (not the checkpoint recompute)
            self.register_buffer("zeta_stats", torch.zeros(cfg.L, 4), persistent=False)

        # ── Well reachability penalty (protocol p-dead-wells, 2026-10-28) ──
        # Each training layer step's detached inputs (h, xis), keyed by layer and
        # recorded in the BAOAB-family layer step only; pop_well_reach_penalty()
        # turns them into the penalty.
        self._well_reach_inputs: dict = {}
        if getattr(cfg, "well_reach_rho", None) is not None:
            if not str(getattr(cfg, "integrator", "verlet")).startswith("baoab"):
                raise ValueError("well_reach_rho is recorded in the BAOAB-family layer step; "
                                 f"integrator={getattr(cfg, 'integrator', 'verlet')!r}")
            # per layer: median of min_k |h - mu_k| / |h|, fraction of tokens above
            # rho, and the term, from the last training forward
            self.register_buffer("well_reach_stats", torch.zeros(cfg.L, 3), persistent=False)

        # ── Optional relaxed force law ──
        self.relax_field = None
        self.relax_lambda = None
        _relax = getattr(cfg, "force_relaxation", "none")
        if getattr(cfg, "relax_attn_qk_norm", False) and _relax != "attention_potential":
            raise ValueError(
                "relax_attn_qk_norm applies to force_relaxation="
                f"'attention_potential' only, got {_relax!r}")
        if _relax != "none":
            _VALID = ("nonconservative", "potential", "attention",
                      "attention_potential", "attention_residual")
            if _relax not in _VALID:
                raise ValueError(
                    f"force_relaxation must be 'none' or one of {_VALID}, "
                    f"got {_relax!r}")
            _H = getattr(cfg, "relax_hidden", 128)
            _in = (cfg.xi_channels + 1) * cfg.d
            if _relax == "nonconservative":
                _out, _hid = cfg.d, _H
            else:
                _out, _hid = 1, _matched_hidden(_in, cfg.d, _H)
            _gpath = getattr(cfg, "relax_grad_path", "default")
            _GPATH_OK = {"default": _VALID, "detached": ("attention",),
                         "live": ("attention_potential",)}
            if _gpath not in _GPATH_OK or _relax not in _GPATH_OK[_gpath]:
                raise ValueError(
                    f"relax_grad_path={_gpath!r} is not defined for "
                    f"force_relaxation={_relax!r}: 'detached' applies to "
                    f"'attention' and 'live' to 'attention_potential'.")
            _gate = getattr(cfg, "relax_gate", "zero_readout")
            if _gate not in ("zero_readout", "scalar"):
                raise ValueError(
                    f"relax_gate must be 'zero_readout' or 'scalar', "
                    f"got {_gate!r}")
            if _relax == "attention_potential":
                # The conservative twin of 'attention'. The SAME xi-routed
                # attention, but entering as a scalar potential so the force
                # stays a gradient.
                #
                # It must ADD, not replace. pair_potential='xi_attention'
                # sets V_phi and score_head to None, discarding a trained
                # component -- measured at 6.2e-05 even on a randomly
                # initialised model, and far larger on a real checkpoint.
                # Arm N adds its term, so the control must too, or the pair
                # differs by more than conservativity.
                from model_xi_attention import XiRoutedConservativeAttention
                self.relax_field = XiRoutedConservativeAttention(
                    d=cfg.d, xi_channels=cfg.xi_channels,
                    n_heads=getattr(cfg, "relax_attn_heads", 4),
                    d_k=getattr(cfg, "relax_attn_d_k", 48),
                    d_v=getattr(cfg, "relax_attn_d_k", 48),
                    kernel="dot",
                    init_scale=getattr(cfg, "relax_init_scale", 0.02),
                    zero_readout=(_gate == "zero_readout"),
                    route_from=getattr(cfg, "relax_attn_route_from", "h"),
                    qk_norm=getattr(cfg, "relax_attn_qk_norm", False),
                    logit_scale_init=getattr(
                        cfg, "relax_attn_logit_scale_init", 1.0 / 0.07),
                    logit_scale_max=getattr(
                        cfg, "relax_attn_logit_scale_max", 100.0),
                )
                self._relax_takes_h_only = False
            elif _relax in ("attention", "attention_residual"):
                # Identical construction for both, so R and N differ ONLY in
                # where the output is delivered. Lazy import:
                # model_fock_attention imports from THIS module.
                from model_fock_attention import DirectExchangeForce
                self.relax_field = DirectExchangeForce(
                    d=cfg.d,
                    d_k=getattr(cfg, "relax_attn_d_k", 48),
                    n_heads=getattr(cfg, "relax_attn_heads", 4),
                    init_scale=getattr(cfg, "relax_init_scale", 0.02),
                )
                if _gate == "zero_readout":
                    # W_O is the output projection, so zeroing it holds the
                    # exchange force at exactly zero while leaving Q/K/V
                    # random and giving W_O a live gradient -- the same
                    # discipline that fixed the scalar gate.
                    nn.init.zeros_(self.relax_field.W_O.weight)
                self._relax_takes_h_only = True
            else:
                self.relax_field = _RelaxationField(
                    d=cfg.d, K=cfg.xi_channels, hidden=_hid, out_dim=_out,
                    init_scale=getattr(cfg, "relax_init_scale", 0.02),
                    gate=_gate,
                )
                self._relax_takes_h_only = False
            _n_lam = cfg.L if getattr(cfg, "relax_lambda_per_layer", True) else 1
            _fixed = getattr(cfg, "relax_lambda_fixed", None)
            if _fixed is not None:
                del self.relax_lambda
                self.register_buffer(
                    "relax_lambda", torch.full((_n_lam,), float(_fixed)))
            elif _gate == "scalar":
                self.relax_lambda = nn.Parameter(torch.zeros(_n_lam))
            elif True:
                # The readout already holds the field at zero, so the
                # coefficient is a fixed 1 and carries no parameters.  It
                # stays a buffer so the force path is identical in both
                # modes and so the resume block still sees it as new.
                # `self.relax_lambda = None` above put the name in __dict__,
                # and register_buffer refuses an existing attribute.
                del self.relax_lambda
                self.register_buffer("relax_lambda", torch.ones(_n_lam))
            # Per-layer share of the force carried by the added term,
            # ||lambda g|| / ||conservative force||.  With 'zero_readout'
            # this replaces lambda as the measurement.
            self.register_buffer(
                "relax_share", torch.zeros(cfg.L), persistent=False)

        self.V_attn = None
        if getattr(cfg, "pair_potential", "sparse_topk") == "xi_attention":
            # Lazy import: model_xi_attention imports MultiXiPARFConfig
            # from this module, so a top-level import is circular.
            from model_xi_attention import XiRoutedConservativeAttention
            self.V_attn = XiRoutedConservativeAttention(
                d=cfg.d,
                xi_channels=cfg.xi_channels,
                n_heads=getattr(cfg, "attn_n_heads", 4),
                d_k=getattr(cfg, "attn_d_k", 48),
                d_v=getattr(cfg, "attn_d_v", 48),
                kernel=getattr(cfg, "attn_kernel", "dot"),
                init_scale=getattr(cfg, "attn_init_scale", 0.02),
                rbf_log_sigma_init=getattr(cfg, "attn_rbf_log_sigma_init", 0.0),
                zero_readout=getattr(cfg, "attn_zero_readout", False),
            )
            # Retire the sparse machinery so its parameters leave the
            # optimiser and the state_dict (same choice XiAttnPARFLM makes).
            self.V_phi = None
            self.score_head = None
        elif getattr(cfg, "pair_potential", "sparse_topk") == "none":
            self.V_phi = None
            self.score_head = None
            self.raw_v_phi_scale = None
        elif getattr(cfg, "pair_potential", "sparse_topk") != "sparse_topk":
            raise ValueError(
                f"pair_potential must be 'sparse_topk', 'xi_attention' or "
                f"'none', got {cfg.pair_potential!r}")

        # Source-gradient switches. Under causal_force=False the sources are
        # already live (and the force is not causal), so 'live' would mean
        # nothing; the xi-routed family has its own potential and is not
        # wired here.
        for _name in ("vphi_grad_path", "xi_grad_path"):
            _p = getattr(cfg, _name, "default")
            if _p not in ("default", "live"):
                raise ValueError(
                    f"{_name} must be 'default' or 'live', got {_p!r}")
            if _p == "live" and not cfg.causal_force:
                raise ValueError(
                    f"{_name}='live' needs causal_force=True: without it the "
                    f"sources are not detached in the first place.")
        if getattr(cfg, "vphi_grad_path", "default") == "live" and (
                self.V_attn is not None or self.V_phi is None):
            raise ValueError(
                "vphi_grad_path='live' is defined for the sparse top-k V_phi "
                f"only, not pair_potential={cfg.pair_potential!r}.")
        _vf = getattr(cfg, "vphi_field", "routed")
        if _vf not in ("routed", "dense", "mixrff"):
            raise ValueError(f"vphi_field must be 'routed', 'dense' or 'mixrff', got {_vf!r}")
        if _vf in ("dense", "mixrff"):
            if self.V_attn is not None or self.V_phi is None:
                raise ValueError(f"vphi_field={_vf!r} needs the structural V_phi "
                                 f"(pair_potential='sparse_topk'), got {cfg.pair_potential!r}")
            if not cfg.causal_force:
                raise ValueError(f"vphi_field={_vf!r} holds the sources fixed: it needs causal_force=True")
            if getattr(cfg, "v_phi_add_value_transport", False):
                raise ValueError(f"vphi_field={_vf!r} does not carry the value-transport term")
            if int(getattr(cfg, "vphi_field_k", 16)) < 1 or int(getattr(cfg, "vphi_field_chunk", 128)) < 1:
                raise ValueError("vphi_field_k and vphi_field_chunk must be positive")
        _vheads = (list(self.V_phi.heads) if hasattr(self.V_phi, "heads") else [self.V_phi]) \
            if self.V_phi is not None else []
        if _vf == "dense":
            for _hd in _vheads:
                if (not isinstance(_hd, StructuralVPhi) or _hd.theta_form != "mlp"
                        or _hd.theta_activation != "tanh"):
                    raise ValueError("vphi_field='dense' supports structural V_phi heads with "
                                     "theta_form='mlp' and theta_activation='tanh'")
        if _vf == "mixrff":
            if not all(isinstance(_hd, StructuralVPhi) for _hd in _vheads):
                raise ValueError("vphi_field='mixrff' needs structural V_phi heads (their W_theta and W_l)")
            if len({(_hd.W_theta.out_features, _hd.W_l.out_features, bool(_hd.ln_before_distance))
                    for _hd in _vheads}) != 1:
                raise ValueError("vphi_field='mixrff' needs heads of one shape and one distance convention")
            if str(getattr(cfg, "vphi_mix_proj", "learned")) not in ("learned", "random", "full"):
                raise ValueError(f"vphi_mix_proj must be 'learned', 'random' or 'full', "
                                 f"got {cfg.vphi_mix_proj!r}")
            if str(getattr(cfg, "vphi_mix_A_init", "const")) not in ("const", "eye", "small"):
                raise ValueError(f"vphi_mix_A_init must be 'const', 'eye' or 'small', "
                                 f"got {cfg.vphi_mix_A_init!r}")
            if len(tuple(cfg.vphi_mix_nu)) != int(cfg.vphi_mix_terms):
                raise ValueError("vphi_mix_nu needs one narrowness per term (vphi_mix_terms)")
            if not 0.0 <= float(cfg.vphi_mix_type_share) <= 1.0:
                raise ValueError("vphi_mix_type_share must be in [0, 1]")
            if min(int(cfg.vphi_mix_terms), int(cfg.vphi_mix_features), int(cfg.vphi_mix_proj_dim),
                   int(cfg.vphi_mix_chunk)) < 1:
                raise ValueError("vphi_mix_terms, _features, _proj_dim and _chunk must be positive")
            # Under V_phi, so it shares V_phi's clip group and its parameters in model.V_phi.parameters().
            self.V_phi.mix = _MixField(_vheads, cfg.d, cfg)

        if getattr(cfg, "lowrank_damped_flow", False) and getattr(cfg, "integrator", "verlet") != "baoab_cfc_lowrank":
            raise ValueError("lowrank_damped_flow (SR2) needs integrator='baoab_cfc_lowrank'")
        if getattr(cfg, "lowrank_damped_flow", False) and getattr(cfg, "fixed_gamma", None) is None:
            raise ValueError("lowrank_damped_flow (SR2) needs a constant gamma (fixed_gamma)")
        if getattr(cfg, "lowrank_series_flow", False):
            _bad = [n for n, on in (
                ("lowrank_damped_flow=False", not getattr(cfg, "lowrank_damped_flow", False)),
                ("fixed_gamma=None", getattr(cfg, "fixed_gamma", None) is None),
                ("langevin_T != 0", getattr(cfg, "langevin_T", 0.0) != 0.0),
                ("poisson_wells_exact", getattr(cfg, "poisson_wells_exact", False)),
                ("first_order_overdamped", getattr(cfg, "first_order_overdamped", False)),
                ("stiff_mode_damping_ratio", getattr(cfg, "stiff_mode_damping_ratio", None) is not None),
                ("learned_damping_ratio", getattr(cfg, "learned_damping_ratio", False))) if on]
            if _bad:
                raise ValueError("lowrank_series_flow (route 3) needs SR2's damped flow with a constant gamma at "
                                 f"T = 0, without PMX, FO-b or per-mode damping; got {', '.join(_bad)}")
        if getattr(cfg, "poisson_wells_exact", False):
            if not getattr(cfg, "poisson_modes", 0):
                raise ValueError("poisson_wells_exact (PMX) needs poisson_modes > 0")
            if not getattr(cfg, "lowrank_damped_flow", False):
                raise ValueError("poisson_wells_exact (PMX) needs lowrank_damped_flow (SR2)")
            if getattr(cfg, "langevin_T", 0.0) != 0.0:
                raise ValueError("poisson_wells_exact (PMX) applies no O-step, so it needs langevin_T = 0")
            _q = getattr(cfg, "lowrank_max_modes", None)
            _n = (32 if _q is None else int(_q)) + int(getattr(cfg, "poisson_wells_exact_modes", 16))
            if _n > 32:
                raise ValueError(f"poisson_wells_exact (PMX): lowrank_max_modes + poisson_wells_exact_modes = {_n} > 32; "
                                 "the GPU's batched eigensolvers stop at 32 x 32")

        # PM1 Poisson-mode registers. Created ONLY when enabled, so the
        # default model draws the same RNG stream and keeps the same
        # state_dict. Well depths start at zero: the force is exactly zero
        # at step 0 and the depths receive a gradient from step 1.
        self.pm_mu = None
        _K = int(getattr(cfg, "poisson_modes", 0) or 0)
        _cap = getattr(cfg, "poisson_depth_cap", None)
        if _cap is not None and (_K <= 0 or not _cap > 0):
            raise ValueError("poisson_depth_cap needs poisson_modes > 0 and a positive cap, "
                             f"got poisson_modes={_K}, poisson_depth_cap={_cap}")
        _R = int(getattr(cfg, "poisson_match_rank", 0) or 0)
        if _R > 0:
            if _K <= 0:
                raise ValueError("poisson_match_rank needs poisson_modes > 0")
            if getattr(cfg, "poisson_wells_exact", False):
                raise ValueError("poisson_match_rank: the low-rank matcher runs on the explicit kick only "
                                 "(poisson_wells_exact = False)")
            if _R > cfg.d:
                raise ValueError(f"poisson_match_rank = {_R} > d = {cfg.d}")
        if _K > 0 and _R > 0:
            # Content-selective modes: set from the token states on the first training forward
            # (_pm_match), so no RNG is drawn here.
            self.pm_mu = nn.Parameter(torch.zeros(cfg.L, _K, cfg.d))
            self.pm_P = nn.Parameter(torch.zeros(cfg.L, _R, cfg.d))
            self.pm_log_c = nn.Parameter(
                torch.full((cfg.L, _K), math.log(float(getattr(cfg, "poisson_match_c_init", 1.0)))))
            self.register_buffer("pm_D2", torch.ones(cfg.L))
            self.register_buffer("pm_match_ready", torch.zeros(cfg.L))
        elif _K > 0:
            self.pm_mu = nn.Parameter(torch.randn(_K, cfg.d))           # |mu| ~ sqrt(d), LN scale
            self.pm_log_kappa2 = nn.Parameter(
                torch.full((_K,), -math.log(cfg.d)))                   # exponent |h - mu|^2 / d
        if _K > 0:
            _hl = torch.logspace(
                math.log10(getattr(cfg, "poisson_halflife_min", 4.0)),
                math.log10(getattr(cfg, "poisson_halflife_max", 128.0)), _K)
            _lam = 0.5 ** (1.0 / _hl)
            self.pm_logit_lambda = nn.Parameter(torch.log(_lam / (1 - _lam)))
            self.pm_depth = nn.Parameter(torch.zeros(cfg.L, _K))
            self.register_buffer("pm_share", torch.zeros(cfg.L), persistent=False)

        # Particle store (Stage 0'', 2026-10-31). Created ONLY when enabled, so the
        # default model draws the same RNG stream and keeps the same state_dict;
        # nothing here draws RNG (the matcher is set from the states, _lowrank_match).
        # Depths start at zero: the force is exactly zero at step 0.
        self.pstore_mu = None
        self._pstore = None
        _S = int(getattr(cfg, "particle_store", 0) or 0)
        if _S > 0:
            _SR = int(getattr(cfg, "particle_store_rank", 8))
            if not 0 < _SR <= cfg.d:
                raise ValueError(f"particle_store_rank = {_SR} must lie in [1, d = {cfg.d}]")
            if getattr(cfg, "particle_store_payload", "live") not in ("live", "detached"):
                raise ValueError("particle_store_payload must be 'live' or 'detached'")
            self.pstore_mu = nn.Parameter(torch.zeros(cfg.L, _S, cfg.d))
            self.pstore_P = nn.Parameter(torch.zeros(cfg.L, _SR, cfg.d))
            self.pstore_log_c = nn.Parameter(
                torch.full((cfg.L, _S), math.log(float(getattr(cfg, "particle_store_c_init", 1.0)))))
            self.pstore_depth = nn.Parameter(torch.zeros(cfg.L, _S))
            self.pstore_delta = nn.Parameter(torch.zeros(_S, cfg.d))
            if getattr(cfg, "particle_store_decay", True):
                _hl = torch.logspace(
                    math.log10(getattr(cfg, "particle_store_halflife_min", 1.0)),
                    math.log10(getattr(cfg, "particle_store_halflife_max", 16.0)), _S)
                _lam = 0.5 ** (1.0 / _hl)
                self.pstore_logit_lambda = nn.Parameter(torch.log(_lam / (1 - _lam)))
            else:
                # no spontaneous death: a particle lives until a reaction consumes it,
                # so the live count at token t really grows with t (Lemma 2 of the
                # bounds note: a decaying memory is bounded, however large the store)
                self.pstore_logit_lambda = None
            self.register_buffer("pstore_D2", torch.ones(cfg.L))
            self.register_buffer("pstore_ready", torch.zeros(cfg.L))
            self.register_buffer("pstore_share", torch.zeros(cfg.L), persistent=False)
            # per layer: mean existence, median-over-types CV of the existence across
            # tokens, share of the reach (the pair weights at unit depth) carried by
            # earlier layers' particles -- do layer-0 particles touch layer-1 tokens?
            self.register_buffer("pstore_stats", torch.zeros(cfg.L, 3), persistent=False)

    # ------------------------------------------------------------------
    def _pm_match(self, h: torch.Tensor, layer_idx: int):
        """Content-selective overlap (cfg.poisson_match_rank > 0) at one layer.

        Returns E (B, T, K), z = h P_l^T (B, T, r), m = mu_l P_l^T (K, r) and
        kappa^2 (K,), float32; see _lowrank_match, which does the work for
        these modes and for the particle store alike.
        """
        return self._lowrank_match(h, layer_idx, self.pm_mu, self.pm_P, self.pm_log_c,
                                   self.pm_D2, self.pm_match_ready,
                                   float(getattr(self.cfg, "poisson_match_ema", 0.99)), 1234)

    def _lowrank_match(self, h: torch.Tensor, layer_idx: int, mu, P, log_c, D2, ready,
                       ema: float, seed: int):
        """Rank-r overlap E = exp(-kappa^2 |P_l (h - mu_{l,v})|^2) at one layer.

        Returns E (B, T, K), z = h P_l^T (B, T, r), m = mu_l P_l^T (K, r) and
        kappa^2 (K,), float32. On the first training forward of each layer the
        layer's centres, projection and width scale are set from the token
        states it receives (P_l: their top-r principal directions; centres: the
        means of K k-means clusters in span(P_l); D2_l: the median squared
        projected distance between tokens); afterwards D2_l follows the cloud as
        a running median. Both are done without gradient and draw no global RNG
        (a local generator seeded seed + l). mu (L, K, d), P (L, r, d) and
        log_c (L, K) are parameters, D2 (L,) and ready (L,) buffers, all owned by
        the caller (the Stage 0' modes: pm_*; the particle store: pstore_*).
        """
        l = int(layer_idx)
        hf = h.float()
        # The initialisation and the running median are state: they run in the
        # training forward inside the stack loop only. A layer-checkpoint recompute
        # in the backward (_in_stack_forward False) must see the D2 the forward
        # used, or it recomputes a different force than the forward applied and
        # moves D2 twice per step (2026-10-31: 6.6e-5 in the gradients, D2 220.9
        # vs 293.9 after one step on PM1-K16 pmlr8; debug/verify_particle_store.py).
        if self.training and getattr(self, "_in_stack_forward", True):
            with torch.no_grad():
                X = hf.detach().reshape(-1, hf.shape[-1])
                n = X.shape[0]
                if not bool(ready[l]):
                    g = torch.Generator(device="cpu").manual_seed(seed + l)
                    K, R = mu.shape[1], P.shape[1]
                    sub = torch.randperm(n, generator=g)[:min(n, 8192)].to(X.device)
                    Xs = X[sub]
                    _, _, Vh = torch.linalg.svd(Xs - Xs.mean(0, keepdim=True), full_matrices=False)
                    # Centres: k-means in the projected subspace (k-means++ seeding, 10 Lloyd passes),
                    # each centre the mean of its cluster's states. Random samples leave ~15% of the
                    # tokens unreached at K = 16 (minority regions get no centre).
                    Zs = Xs @ Vh[:R].t()
                    seeds = [int(torch.randint(len(Zs), (1,), generator=g))]
                    dmin = ((Zs - Zs[seeds[0]]) ** 2).sum(-1)
                    for _ in range(1, K):
                        pr = (dmin / dmin.sum().clamp_min(1e-30)).cpu()
                        seeds.append(int(torch.multinomial(pr, 1, generator=g)))
                        dmin = torch.minimum(dmin, ((Zs - Zs[seeds[-1]]) ** 2).sum(-1))
                    C = Zs[seeds].clone()
                    mu0 = Xs[seeds].clone()
                    for _ in range(10):
                        a_ = ((Zs * Zs).sum(-1, keepdim=True) + (C * C).sum(-1) - 2.0 * Zs @ C.t()).argmin(-1)
                        for v in range(K):
                            sel = a_ == v
                            if bool(sel.any()):
                                C[v] = Zs[sel].mean(0)
                                mu0[v] = Xs[sel].mean(0)
                    mu.data[l].copy_(mu0)
                    P.data[l].copy_(Vh[:R])
                    Z = Xs[:1024] @ Vh[:R].t()
                    D2s = ((Z * Z).sum(-1, keepdim=True) + (Z * Z).sum(-1) - 2.0 * Z @ Z.t()).clamp_min(0.0)
                    D2[l] = D2s[~torch.eye(len(Z), dtype=torch.bool, device=Z.device)].median()
                    ready[l] = 1.0
                else:
                    Z = X[:: max(1, n // 1024)][:1024] @ P[l].detach().float().t()
                    D2s = ((Z * Z).sum(-1, keepdim=True) + (Z * Z).sum(-1) - 2.0 * Z @ Z.t()).clamp_min(0.0)
                    cur = D2s[~torch.eye(len(Z), dtype=torch.bool, device=Z.device)].median()
                    a = ema
                    D2[l] = a * D2[l] + (1.0 - a) * cur
        Pl = P[l].float()                                                # (r, d)
        z = hf @ Pl.t()                                                  # (B, T, r)
        m = mu[l].float() @ Pl.t()                                       # (K, r)
        k2 = log_c[l].float().exp() / D2[l].float().clamp_min(1e-12)     # (K,)
        d2 = ((z * z).sum(-1, keepdim=True) + (m * m).sum(-1) - 2.0 * z @ m.t()).clamp_min(0.0)
        return torch.exp(-k2 * d2), z, m, k2

    # ------------------------------------------------------------------
    # Particle store (Stage 0'')
    def _ps_begin(self):
        """Start of a forward pass: empty the store. Called by _stack_forward."""
        if self.pstore_mu is not None:
            self._pstore = {}

    def _ps_pairs(self, h: torch.Tensor, layer_idx: int, detach_sources: bool = False):
        """Pair terms between the tokens at h (acting layer l) and every particle they see.

        Returns z = h P_l^T (B, T, r), kappa^2 (K,) and a list over birth layers
        b <= l of (w, wu, c): w (B, T, T, K), indexed [t, s, j], the weight
        a_{l,j} e_b[s, j] lambda_j^(t-1-s) 1[s < t] exp(-kappa_j^2 |z_t - c_{s,j}|^2)
        of the particle of type j that token s bore at layer b; wu the same
        without the depth a (the reach, for the readings); and c (B, T, K, r)
        its projected payload P_l (h_b[s] + delta_j). The potential is -sum w.
        This layer's own particles (e = E_j(h), payload h) are computed here and,
        inside the stack forward, recorded in the store for the layers above; a
        checkpoint recompute reads the forward's record and records nothing.
        detach_sources holds e and the payloads fixed (the autograd check of the
        force, which is the gradient in h_t at fixed sources).
        """
        cfg = self.cfg
        l = int(layer_idx)
        if self._pstore is None:
            raise RuntimeError("particle store: _ps_begin was not called (forward outside _stack_forward)")
        E, z, _, k2 = self._ps_match(h, l)                                # E (B, T, K), z (B, T, r)
        hb_now = h.float()
        if getattr(cfg, "particle_store_payload", "live") == "detached":
            hb_now = hb_now.detach()
        if getattr(self, "_in_stack_forward", True):
            self._pstore[l] = (E, hb_now)
        entries = [(b, self._pstore[b]) for b in sorted(self._pstore) if b < l] + [(l, (E, hb_now))]
        a = self.pstore_depth[l].float()                                  # (K,)
        K = a.shape[0]
        T = h.shape[1]
        t = torch.arange(T, device=h.device)
        lag = (t[:, None] - t[None, :] - 1)                               # t - 1 - s
        past = lag >= 0                                                   # s < t
        if self.pstore_logit_lambda is not None:
            log_lam = torch.nn.functional.logsigmoid(self.pstore_logit_lambda.float())
            Lam = torch.where(past, torch.exp(lag.clamp_min(0)[None].float() * log_lam[:, None, None]),
                              torch.zeros((), device=h.device))          # (K, T, T)
            Lam = Lam.permute(1, 2, 0)                                    # (T, T, K) [t, s, j]
        else:
            Lam = past.float().unsqueeze(-1).expand(T, T, K)              # no decay: every past particle, in full
        Pl = self.pstore_P[l].float()                                     # (r, d)
        dd = self.pstore_delta.float() @ Pl.t()                           # (K, r)
        zz = (z * z).sum(-1)                                              # (B, T)
        out = []
        for b, (e_b, h_b) in entries:
            if detach_sources:
                e_b, h_b = e_b.detach(), h_b.detach()
            c = (h_b @ Pl.t()).unsqueeze(-2) + dd                         # (B, T, K, r)  [s, j]
            cc = (c * c).sum(-1)                                          # (B, T, K)
            zc = torch.einsum("btr,bskr->btsk", z, c)                     # (B, T, T, K)
            d2 = (zz[:, :, None, None] + cc[:, None, :, :] - 2.0 * zc).clamp_min(0.0)
            wu = e_b.unsqueeze(1) * Lam.unsqueeze(0) * torch.exp(-k2 * d2)
            out.append((a * wu, wu, c))
        return z, k2, out

    def _ps_match(self, h: torch.Tensor, layer_idx: int):
        return self._lowrank_match(h, layer_idx, self.pstore_mu, self.pstore_P, self.pstore_log_c,
                                   self.pstore_D2, self.pstore_ready,
                                   float(getattr(self.cfg, "particle_store_ema", 0.99)), 4321)

    def particle_store_force(self, h: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """-grad_{h_t} U over every particle token t sees, U = -sum w (see _ps_pairs).

        The sources (e, payload) are of tokens s < t, so they are constant in h_t
        and this is the exact gradient in h_t; the loss still reaches them (live).
        -grad U = -2 P_l^T sum_{s,j} w kappa_j^2 (z_t - c_{s,j}).
        """
        with torch.autocast(device_type=h.device.type, enabled=False):
            z, k2, pairs = self._ps_pairs(h, layer_idx)
            g = None
            tot = prev = None
            for b_i, (w, wu, c) in enumerate(pairs):
                W = w * k2                                                # (B, T, T, K)
                s1 = W.sum((2, 3)).unsqueeze(-1) * z                      # (B, T, r)
                s2 = torch.einsum("btsk,bskr->btr", W, c)
                g = (s1 - s2) if g is None else g + (s1 - s2)
                if self.training and getattr(self, "_in_stack_forward", True):
                    with torch.no_grad():                                 # reach, independent of the depths
                        ws = wu.detach().sum()
                        tot = ws if tot is None else tot + ws
                        if b_i < len(pairs) - 1:
                            prev = ws if prev is None else prev + ws
            f = -2.0 * (g @ self.pstore_P[int(layer_idx)].float())       # (B, T, d)
            if self.training and getattr(self, "_in_stack_forward", True):
                with torch.no_grad():
                    E = self._pstore[int(layer_idx)][0].detach()          # this layer's existences (B, T, K)
                    cv = (E.std(dim=(0, 1)) / E.mean(dim=(0, 1)).clamp_min(1e-12)).median()
                    share_prev = (prev / tot.clamp_min(1e-30)) if prev is not None else E.new_tensor(0.0)
                    self.pstore_stats[int(layer_idx)] = torch.stack(
                        [E.mean(), cv, share_prev]).to(self.pstore_stats.dtype)
        return f.to(h.dtype)

    def particle_store_potential(self, h: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """U(h) = -sum w with every source held fixed: -autograd.grad(U, h) is particle_store_force."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            _, _, pairs = self._ps_pairs(h, layer_idx, detach_sources=True)
            return -sum(w.sum() for w, _, _ in pairs)

    def _stack_forward(self, h0, x, return_trajectory: bool = False):
        """The base walk, with the particle store emptied at the start of the pass
        and _in_stack_forward set as the Fock subclass sets it (True inside the
        loop only), so that the matcher's state and the store are written by the
        forward and read, not rewritten, by a checkpoint recompute."""
        self._ps_begin()
        self._in_stack_forward = True
        try:
            return super()._stack_forward(h0, x, return_trajectory)
        finally:
            self._in_stack_forward = False

    def poisson_mode_occupation(self, h: torch.Tensor, layer_idx: Optional[int] = None):
        """Mode overlaps E (B, T, K) and strict-past occupations phi (B, T, K).

        E[b, s, v] = exp(-kappa_v^2 |h_s - mu_v|^2) is token s's overlap with
        mode v (the single-particle note's overlap identity) and its creation
        rate. phi[b, t, v] = sum_{s<t} lambda_v^(t-1-s) E[b, s, v] is the
        Poisson mean of the immigration-death process: Poisson(E) particles
        enter per token, each survives a token with probability lambda_v.
        With cfg.poisson_match_rank > 0 the overlap is the layer's low-rank one
        (_pm_match) and layer_idx is required.
        """
        B, T, d = h.shape
        with torch.autocast(device_type=h.device.type, enabled=False):
            if getattr(self.cfg, "poisson_match_rank", 0):
                if layer_idx is None:
                    raise ValueError("poisson_match_rank > 0: poisson_mode_occupation needs layer_idx")
                E = self._pm_match(h, layer_idx)[0]
            else:
                hf = h.float()
                mu = self.pm_mu.float()
                k2 = self.pm_log_kappa2.float().exp()                    # (K,)
                d2 = ((hf * hf).sum(-1, keepdim=True) + (mu * mu).sum(-1)
                      - 2.0 * hf @ mu.t()).clamp_min(0.0)                # (B, T, K)
                E = torch.exp(-k2 * d2)
            phi = self._pm_occupation_from_overlap(E)
        return E, phi

    def _pm_occupation_from_overlap(self, E: torch.Tensor) -> torch.Tensor:
        """phi[b, t, v] = sum_{s<t} lambda_v^(t-1-s) E[b, s, v], float32 (B, T, K)."""
        T = E.shape[1]
        log_lam = torch.nn.functional.logsigmoid(self.pm_logit_lambda.float())
        t = torch.arange(T, device=E.device)
        lag = (t[:, None] - t[None, :] - 1)                              # t - 1 - s
        past = lag >= 0                                                  # s < t
        Lam = torch.where(past, torch.exp(lag.clamp_min(0)[None].float()
                                          * log_lam[:, None, None]),
                          torch.zeros((), device=E.device))              # (K, T, T)
        return torch.einsum("kts,bsk->btk", Lam, E)

    def poisson_mode_quadratic(self, h: torch.Tensor, layer_idx: int, top: Optional[int] = None):
        """PMX: the wells' force and Hessian pieces at h, with phi from h's context.

        Returns (F, alpha, r, dW), float32. F = -grad U at h over every well,
        exactly :meth:`poisson_mode_force`'s value, and alpha (B, T, 1) the
        isotropic curvature of every well. The rank part is returned for the
        token's ``top`` wells with the largest force |w_v| |r_v| (all K if None):
        r (B, T, M, d) with r_v = h - mu_v, and dW (B, T, M), so that the
        Hessian of those wells' share is alpha I - sum_v dW_v r_v r_v^T. Live
        tensors: the caller detaches what goes into the exact flow's spring.
        """
        if getattr(self.cfg, "poisson_match_rank", 0):
            raise NotImplementedError("poisson_mode_quadratic (PMX) does not support poisson_match_rank > 0")
        E, phi = self.poisson_mode_occupation(h)
        with torch.autocast(device_type=h.device.type, enabled=False):
            k2 = self.pm_log_kappa2.float().exp()
            a = self.pm_effective_depth(layer_idx)
            mu = self.pm_mu.float()
            w = phi * E * (2.0 * k2 * a)                                 # (B, T, K)
            hf = h.float()
            F = -(w.sum(-1, keepdim=True) * hf - w @ mu)
            alpha = w.sum(-1, keepdim=True)                              # (B, T, 1)
            K = w.shape[-1]
            if top is None or int(top) >= K:
                r = hf.unsqueeze(-2) - mu                                # (B, T, K, d)
                dW = 2.0 * k2 * w
            else:
                d2 = ((hf * hf).sum(-1, keepdim=True) + (mu * mu).sum(-1)
                      - 2.0 * hf @ mu.t()).clamp_min(0.0)                # |r_v|^2, (B, T, K)
                idx = (w.abs() * d2.sqrt()).topk(int(top), dim=-1).indices   # (B, T, M)
                r = hf.unsqueeze(-2) - mu[idx]                           # (B, T, M, d)
                dW = 2.0 * k2[idx] * w.gather(-1, idx)                   # (B, T, M)
        return F, alpha, r, dW

    def pm_effective_depth(self, layer_idx: int) -> torch.Tensor:
        """The well depths a_v the force uses at this layer (K,), float32.

        The raw parameter pm_depth unless poisson_depth_cap is set, in which
        case cap * tanh(pm_depth / cap). Diagnostics must read this, not
        pm_depth, so that a capped model reports the depths it acts with.
        """
        a = self.pm_depth[layer_idx].float()
        cap = getattr(self.cfg, "poisson_depth_cap", None)
        if cap is not None:
            a = cap * torch.tanh(a / cap)
        return a

    def poisson_mode_force(self, h: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """-grad_{h_t} U, U = -sum_v phi_v(t) a_v exp(-kappa_v^2 |h_t - mu_v|^2).

        phi uses tokens s < t only, so it is constant in h_t and this is the
        exact gradient in h_t; the loss still reaches earlier tokens through
        phi (live, the Gen 3 convention). a_v is pm_effective_depth.
        With cfg.poisson_match_rank > 0, |h - mu_v|^2 is |P_l (h - mu_{l,v})|^2
        (_pm_match), so -grad U = -P_l^T sum_v w_v P_l (h - mu_{l,v}).
        """
        if getattr(self.cfg, "poisson_match_rank", 0):
            with torch.autocast(device_type=h.device.type, enabled=False):
                E, z, m, k2 = self._pm_match(h, layer_idx)
                phi = self._pm_occupation_from_overlap(E)
                _ctx = getattr(self, "_flow_ctx", None)
                if _ctx is not None:
                    phi = _ctx.setdefault("phi", phi)
                w = phi * E * (2.0 * k2 * self.pm_effective_depth(layer_idx))    # (B, T, K)
                fz = -(w.sum(-1, keepdim=True) * z - w @ m)                     # (B, T, r)
                f = fz @ self.pm_P[int(layer_idx)].float()                      # (B, T, d)
            return f.to(h.dtype)
        E, phi = self.poisson_mode_occupation(h)
        _ctx = getattr(self, "_flow_ctx", None)
        if _ctx is not None:                    # per-layer flow: phi from the layer's first substep
            phi = _ctx.setdefault("phi", phi)
        with torch.autocast(device_type=h.device.type, enabled=False):
            k2 = self.pm_log_kappa2.float().exp()
            a = self.pm_effective_depth(layer_idx)
            w = phi * E * (2.0 * k2 * a)                                 # (B, T, K)
            hf = h.float()
            f = -(w.sum(-1, keepdim=True) * hf - w @ self.pm_mu.float())
        return f.to(h.dtype)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def zeta_stats_values(self):
        """Learned gamma(h): per layer [median, p10, p90, fraction above 1] of zeta from the last training forward."""
        if getattr(self, "damping_head", None) is None:
            return []
        return [[round(float(v), 4) for v in row] for row in self.zeta_stats]

    def relax_share_values(self) -> List[float]:
        """Per-layer ||added force|| / ||conservative force||, or [].

        Under ``relax_gate='zero_readout'`` this replaces lambda as the
        probe's primary measurement: the fraction of the dynamics the model
        has chosen to take outside the conservative class.
        """
        if getattr(self, "relax_share", None) is None:
            return []
        return [float(v) for v in self.relax_share.detach().cpu().tolist()]

    @torch.no_grad()
    def relax_lambda_values(self) -> List[float]:
        """Per-layer gate values, or [] when the relaxation is off."""
        if self.relax_lambda is None:
            return []
        return [float(v) for v in self.relax_lambda.detach().cpu().tolist()]

    @torch.no_grad()
    def xi_alpha_values(self) -> List[float]:
        """Current α_k values (diagnostic)."""
        return [float(a) for a in self.xi_module.alpha.detach().cpu().tolist()]

    def _well_reach_term(self, h: torch.Tensor, xis: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """mean_t relu(min_k |h_t - mu_k| / |h_t| - rho)^2 for one layer step.

        See ``well_reach_rho`` in the config. ``h`` and ``xis`` are the layer
        step's detached inputs, so only the well centres (mu_proj, and the
        depth code through attractor_centres' shift) receive its gradient,
        through the nearest well alone. Float32 outside autocast. Also fills
        ``well_reach_stats[layer_idx]``.
        """
        if not hasattr(self.V_theta, "attractor_centres"):
            raise RuntimeError("well_reach_rho needs a V_theta exposing attractor_centres(xis)")
        rho = float(self.cfg.well_reach_rho)
        if hasattr(self.V_theta, "set_active_layer"):
            self.V_theta.set_active_layer(layer_idx)                      # the layer's depth code
        with torch.autocast(device_type=h.device.type, enabled=False):
            hd = h.float()
            mu = self.V_theta.attractor_centres(xis.float())                  # (B, T, K, d)
            dist = (hd.unsqueeze(-2) - mu).norm(dim=-1).min(dim=-1).values   # (B, T)
            ratio = dist / hd.norm(dim=-1).clamp(min=1e-6)
            term = F.relu(ratio - rho).pow(2).mean()
        with torch.no_grad():
            r = ratio.detach().flatten()
            self.well_reach_stats[layer_idx % self.well_reach_stats.shape[0]] = torch.stack([
                r.median(), (r > rho).float().mean(), term.detach()]).to(self.well_reach_stats.dtype)
        return term

    @torch.no_grad()
    def well_reach_stats_values(self):
        """Well reachability: per layer [median nearest-well ratio, fraction above rho, term] from the last training forward."""
        if getattr(self, "well_reach_stats", None) is None:
            return []
        return [[round(float(v), 4) for v in row] for row in self.well_reach_stats]

    def pop_well_reach_penalty(self) -> torch.Tensor:
        """The reachability penalty of the last training forward: the mean over layers.

        Computed here, outside the layer loop, from each layer's recorded
        inputs (the term only needs the detached h and xis): under layer
        checkpointing the layer step is also re-run inside the forward (V_phi's
        autograd.grad unpacks checkpointed tensors) and in the backward, and a
        term built inside the step would change what the checkpoint saves.
        Call once after a training forward and before backward(), like
        pop_fock_gate_mean(). Zero when the penalty is off. The weight is
        applied by the caller.
        """
        inputs, self._well_reach_inputs = self._well_reach_inputs, {}
        if not inputs:
            return self.xi_module.raw_alpha.new_zeros(())
        vt = self.V_theta
        active = getattr(vt, "_active_layer", None)
        try:
            terms = [self._well_reach_term(h, xis, l) for l, (h, xis) in sorted(inputs.items())]
        finally:
            if active is not None:
                vt.set_active_layer(active)                               # as the forward left it
        return torch.stack(terms).mean()

    # ------------------------------------------------------------------
    def _use_analytic_vtheta(self) -> bool:
        """Whether -∇V_theta can and should be taken from its closed form.

        Requires (a) the caller to have asked for it or an integrator that
        needs the force split, (b) a V_theta that implements
        ``analytical_grad``, and (c) no LayerNorm between h and V_theta
        (``ln_before_vtheta``), whose Jacobian the closed form does not
        include.
        """
        cfg = self.cfg
        wants = (
            getattr(cfg, "vtheta_analytic_force", False)
            or getattr(cfg, "integrator", "verlet") != "verlet"
        )
        return (
            wants
            and self.ln_before_v is None
            and _has_analytical_grad(self.V_theta)
        )

    # ------------------------------------------------------------------
    def _relax_gate(self, layer_idx: int) -> torch.Tensor:
        """The per-layer gate, or the single shared one."""
        n = self.relax_lambda.numel()
        return self.relax_lambda[layer_idx % n]

    def _add_relax_residual(self, h_new, h_prev_out, h_in, layer_idx):
        """Arm R: write the exchange output into h, after the integrator.

        Returns ``(h_new, h_prev_out)`` unchanged unless
        ``force_relaxation='attention_residual'``.

        Both outputs are shifted by the same ``delta``. The state carried
        between layers is a (position, pseudo-previous-position) pair whose
        difference encodes velocity, so shifting only ``h_new`` would inject
        a spurious velocity of ``delta/dt`` as well as the displacement.
        Shifting both displaces the position and leaves the velocity alone,
        which is what a transformer's residual write does to a state that
        has no velocity at all.

        ``h_in`` is the layer INPUT, the same tensor arm N feeds to
        ``relax_field`` inside ``_layer_forces``, so the two arms route from
        identical inputs.
        """
        if self.relax_field is None:
            return h_new, h_prev_out
        if getattr(self.cfg, "force_relaxation", "none") != "attention_residual":
            return h_new, h_prev_out
        _delta = self._relax_gate(layer_idx) * self.relax_field(h_in)
        with torch.no_grad():
            # The analogue of arm N's force share: what fraction of the
            # displacement the integrator produced is this write adding.
            _step = (h_new - h_in).norm()
            self.relax_share[layer_idx] = _delta.norm() / (_step + 1e-12)
        return h_new + _delta, h_prev_out + _delta

    def _add_relax_potential(self, U_pair, xis, h_in, layer_idx):
        """Arm C: add lambda * Phi_psi to the potential, so the force it
        induces is still a gradient.  Added AFTER the per-layer V_phi scale
        so that lambda is the only gate in front of it."""
        if self.relax_field is None:
            return U_pair
        _mode = getattr(self.cfg, "force_relaxation", "none")
        if _mode not in ("potential", "attention_potential"):
            return U_pair
        if xis is None:
            raise RuntimeError(
                "force_relaxation='potential' needs xis; callers must pass "
                "xis=... to _pair_potential (see _layer_forces).")
        lam = self._relax_gate(layer_idx)
        if (_mode == "attention_potential"
                and getattr(self.cfg, "relax_grad_path", "default") == "live"):
            # Delivered as an explicit force in _layer_forces instead: same
            # value, but with a backward path into h. Adding it here too
            # would count it twice.
            return U_pair
        if _mode == "attention_potential":
            B, T, _ = h_in.shape
            h_src = h_in.detach() if self.cfg.causal_force else h_in
            _route = (h_in.detach()
                      if getattr(self.relax_field, "route_from", "xi") == "h"
                      else xis.detach())
            add = self.relax_field.potential(
                h_in, h_src, _route,
                self._pair_mask_for(T, h_in.device))
        else:
            add = self.relax_field(xis, h_in).sum()
        return U_pair + lam * add

    def _pair_force_analytic(
        self, h_in: torch.Tensor, layer_idx: int,
        h_src_live: Optional[torch.Tensor] = None,
        q_slice: Optional[slice] = None,
    ) -> torch.Tensor:
        """f_phi = -grad_{h_in} U_pair in closed form (cfg.vphi_analytic_force).

        U_pair = s_l * sum_t sum_{j in K(t)} V_phi(h_t, h_j) * m_tj, with the gathered
        structural V_phi = -C Theta Phi / r summed over heads and the straight-through
        gate m = stop_grad(m_hard - k y) + k y. Its query-side gradient has two parts:
          pair:   s_l * sum_j m_tj * grad V_phi(h_t, h_j)
          router: s_l * k * sum_j V_phi(h_t, h_j) * grad y_tj,
                  grad y_tj = y_tj (grad z_tj - sum_s y_ts grad z_ts),  z = score / tau.
        Sources are detached (causal_force) or a live alias (vphi_grad_path='live'):
        in both the force differentiates the query slot only, as autograd does.
        """
        cfg = self.cfg
        B, T, d = h_in.shape
        # Inference-only memory switch (2026-11-17, cfg.vphi_query_chunk, unset = off): every term below is a
        # sum over one query's own row (its top-k, its soft router weights, its router term), so the force can
        # be built a block of query rows at a time against all sources. Same values up to float rounding;
        # the (B, T, T, Hs) score-head tensors shrink to (B, chunk, T, Hs). Check: debug/verify_inference_chunking.py.
        _chunk = getattr(cfg, "vphi_query_chunk", None)
        if q_slice is None and _chunk and T > int(_chunk) and not torch.is_grad_enabled():
            _c = int(_chunk)
            return torch.cat([self._pair_force_analytic(h_in, layer_idx, h_src_live, q_slice=slice(a, min(a + _c, T)))
                              for a in range(0, T, _c)], dim=1)
        h_q = h_in if q_slice is None else h_in[:, q_slice]                # the query rows
        Tq = h_q.shape[1]
        _mode = getattr(cfg, "force_relaxation", "none")
        if (self.V_attn is not None or self.V_phi is None or not cfg.use_gathered_v_phi
                or getattr(cfg, "v_phi_add_value_transport", False)):
            raise ValueError("vphi_analytic_force supports the sparse gathered V_phi only")
        if (self.relax_field is not None and _mode in ("potential", "attention_potential")
                and not (_mode == "attention_potential"
                         and getattr(cfg, "relax_grad_path", "default") == "live")):
            raise ValueError("vphi_analytic_force: an exchange potential rides in U_pair; "
                             "use relax_grad_path='live' or the autograd force")
        heads = list(self.V_phi.heads) if hasattr(self.V_phi, "heads") else [self.V_phi]
        for hd in heads:
            if (not isinstance(hd, StructuralVPhi) or hd.theta_form != "mlp"
                    or hd.theta_activation != "tanh"):
                raise ValueError("vphi_analytic_force supports structural V_phi heads with "
                                 "theta_form='mlp' and theta_activation='tanh'")
        if h_src_live is not None:
            h_src = h_src_sc = h_src_live
        else:
            if not cfg.causal_force or not cfg.score_head_use_detached_h_src:
                raise ValueError("vphi_analytic_force needs detached sources "
                                 "(causal_force and score_head_use_detached_h_src)")
            h_src = h_src_sc = h_in.detach()

        def gelu_prime(x):
            return 0.5 * (1.0 + torch.erf(x * 0.7071067811865476)) + x * torch.exp(-0.5 * x * x) * 0.3989422804014327

        # ---- router: the score head exactly as ScoreHead.forward, keeping its pre-activation
        sh = self.score_head
        proj_t = sh.w_q(h_q) + sh.w_d(h_q) + sh.b1                         # (B, Tq, Hs)
        proj_u = sh.w_s(h_src_sc) - sh.w_d(h_src_sc)                       # (B, T, Hs)
        hid_s = proj_t.unsqueeze(2) + proj_u.unsqueeze(1)                  # (B, Tq, T, Hs)
        pi = sh.w2(F.gelu(hid_s)).squeeze(-1)                              # (B, T, T)
        causal = self._pair_mask_for(T, h_in.device)
        if q_slice is not None:
            causal = causal[q_slice]                                        # (Tq, T)
        idx, m_g, y = self._sparse_topk_indices(pi, causal, T, return_soft=True)
        k = idx.shape[-1]
        tau = float(self._gumbel_tau)
        causal_b = causal.unsqueeze(0).expand(B, Tq, T) if causal.dim() == 2 else causal
        causal_g = causal_b.gather(-1, idx).to(h_in.dtype)                  # (B, T, k)
        h_src_g = h_src.gather(1, idx.reshape(B, Tq * k, 1).expand(-1, -1, d)).view(B, Tq, k, d)
        s_ell = self.per_layer_scale(layer_idx)
        s_ell = 1.0 if s_ell is None else s_ell

        f_pair = h_q.new_zeros(B, Tq, d)
        V_tot = h_q.new_zeros(B, Tq, k)
        if heads and heads[0].ln_before_distance:
            u_q = F.layer_norm(h_q, (d,))
            sig = torch.sqrt(h_q.var(-1, unbiased=False, keepdim=True) + 1e-5)
            u_s = F.layer_norm(h_src_g, (d,))
        for hd in heads:
            # type gate Phi = exp(-c(D) D), c = softplus(MLP(D)), D = |W_l h_t - W_l h_j|^2
            l_q = hd.W_l(h_q); l_s = hd.W_l(h_src_g)
            diff_l = l_q.unsqueeze(2) - l_s                                 # (B, T, k, dl)
            D = (diff_l * diff_l).sum(-1)
            lin1, lin2 = hd.phi_c_net[0], hd.phi_c_net[2]
            a1 = lin1(D.unsqueeze(-1))                                      # (B, T, k, Hc)
            zc = lin2(F.gelu(a1)).squeeze(-1)
            c = F.softplus(zc)
            dc_dD = torch.sigmoid(zc) * ((gelu_prime(a1) * lin2.weight[0]) @ lin1.weight[:, 0])
            Phi = torch.exp(-c * D)
            dPhi_dD = -Phi * (c + D * dc_dD)
            # value aligner Theta = tanh(MLP(theta_t, theta_j))
            th_q = hd.W_theta(h_q); th_s = hd.W_theta(h_src_g)
            pt = (hd.theta_w_q(th_q) + hd.theta_w_d(th_q) + hd.theta_b1).unsqueeze(2)
            hid = pt + (hd.theta_w_s(th_s) - hd.theta_w_d(th_s))            # (B, T, k, H)
            Theta = torch.tanh(hd.theta_w2(F.gelu(hid)).squeeze(-1))
            gs = gelu_prime(hid) * hd.theta_w2.weight[0]
            # distance r = sqrt(|LN(h_t) - LN(h_j)|^2 + eps^2)
            if hd.ln_before_distance:
                diff_u = u_q.unsqueeze(2) - u_s
            else:
                diff_u = h_q.unsqueeze(2) - h_src_g
            r = torch.sqrt((diff_u * diff_u).sum(-1) + hd.eps2)
            V_tot = V_tot + (-hd.C) * Theta * Phi / r
            # pair weights: the live gate. Its value is the hard mask, but its gradient path into
            # the score head is part of the trained force's dependence on the parameters
            w = s_ell * m_g
            # f = C sum_j w [ (Phi/r) Theta' grad score + (Theta/r) Phi' grad D - (Theta Phi / r^2) grad r ]
            g_th = torch.einsum("btk,btkh->bth", w * (Phi / r) * (1 - Theta * Theta), gs)
            A_th = hd.theta_w_q.weight + hd.theta_w_d.weight                  # (H, K)
            t_theta = (g_th @ A_th) @ hd.W_theta.weight                        # (B, T, d)
            t_D = 2.0 * torch.einsum("btk,btkl->btl", w * (Theta / r) * dPhi_dD, diff_l) @ hd.W_l.weight
            v = torch.einsum("btk,btkd->btd", -w * Theta * Phi / (r * r * r), diff_u)
            if hd.ln_before_distance:                                        # J_LN is symmetric
                v = (v - v.mean(-1, keepdim=True) - u_q * (u_q * v).sum(-1, keepdim=True) / d) / sig
            f_pair = f_pair + hd.C * (t_theta + t_D + v)

        # router term: -s_l k/tau [ sum_j a_j y_j g_j - (sum_j a_j y_j) sum_s y_s g_s ] A_s
        G = gelu_prime(hid_s) * sh.w2.weight[0]                              # (B, T, T, Hs)
        y_m = y * causal_b.to(y.dtype)
        G_bar = torch.einsum("bts,btsh->bth", y_m, G)
        G_g = G.gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, G.shape[-1]))  # (B, T, k, Hs)
        wy = V_tot * causal_g * y.gather(-1, idx)                            # (B, T, k)
        inner = torch.einsum("btk,btkh->bth", wy, G_g) - wy.sum(-1, keepdim=True) * G_bar
        f_router = -(s_ell * float(k) / tau) * (inner @ (sh.w_q.weight + sh.w_d.weight))
        return f_pair + f_router

    def _pair_force_field(
        self, h_in: torch.Tensor, layer_idx: int,
        h_src_live: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The router-free pair force (cfg.vphi_field='dense', or 'mixrff' for the mixture's features):

            f_t = -s_l (min(t, k) / t) sum_{s<t} grad_{h_t} V_phi(h_t, h_s),

        every earlier token a source, no router, sources held fixed in the
        force (a live alias of h_in under vphi_grad_path='live', so the loss
        reaches them; else detached). The exchange potentials that ride in
        U_pair are not carried.
        """
        cfg = self.cfg
        _mode = getattr(cfg, "force_relaxation", "none")
        if (self.relax_field is not None and _mode in ("potential", "attention_potential")
                and not (_mode == "attention_potential"
                         and getattr(cfg, "relax_grad_path", "default") == "live")):
            raise ValueError("vphi_field='dense': an exchange potential rides in U_pair; "
                             "use relax_grad_path='live' or the routed force")
        heads = list(self.V_phi.heads) if hasattr(self.V_phi, "heads") else [self.V_phi]
        h_src = h_src_live if h_src_live is not None else h_in.detach()
        s_ell = self.per_layer_scale(layer_idx)
        if getattr(cfg, "vphi_field", "routed") == "mixrff":
            mix = self.V_phi.mix
            if not bool(mix.initialised):
                # the bandwidths are set from the first batch the field sees (one pair potential for every layer)
                mix.init_bandwidths(heads, h_in.detach())
            f = mix.force(heads, h_in, h_src, int(getattr(cfg, "vphi_field_k", 16)))
            return f if s_ell is None else s_ell * f
        params = [p for hd in heads for p in hd.parameters()]
        f = _RouterFreeForce.apply(h_in, h_src, heads, int(getattr(cfg, "vphi_field_k", 16)),
                                   int(getattr(cfg, "vphi_field_chunk", 128)), *params)
        return f if s_ell is None else s_ell * f

    def _pair_potential(
        self, h_in: torch.Tensor, layer_idx: int,
        xis: Optional[torch.Tensor] = None,
        h_src_live: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Scalar pair potential at ``h_in``.

        Sparse top-k V_φ by default; the xi-routed conservative attention
        potential when ``cfg.pair_potential == 'xi_attention'``.  ``xis`` is
        required only by the latter and is ignored by the former, so the
        sparse path keeps its original two-argument behaviour.

        ``h_src_live`` (``vphi_grad_path='live'``, sparse path only): a
        tensor equal in value to ``h_in`` but a DIFFERENT autograd node,
        used as V_φ's sources and the score head's source input in place
        of ``h_in.detach()``.  The caller differentiates w.r.t. ``h_in``
        alone, so the force is unchanged; the loss gradient reaches the
        sources through ``h_src_live``.
        """
        cfg = self.cfg
        B, T, d = h_in.shape

        if self.V_attn is not None:
            if xis is None:
                raise RuntimeError(
                    "pair_potential='xi_attention' needs the xi tensor for "
                    "routing, but _pair_potential was called without it. "
                    "Callers must pass xis=... (see _layer_forces)."
                )
            h_src = h_in.detach() if cfg.causal_force else h_in
            # Detach again unconditionally. xis is already built from
            # h.detach() whenever causal_force is set, but conservativity
            # must not silently depend on that flag: alpha has to be a
            # constant w.r.t. h_in for the force to stay a gradient.
            xi_route = xis.detach()
            causal = self._pair_mask_for(T, h_in.device)   # strict s < t
            U_pair = self.V_attn.potential(h_in, h_src, xi_route, causal)
            s_ell = self.per_layer_scale(layer_idx)
            if s_ell is not None:
                U_pair = U_pair * s_ell
            return self._add_relax_potential(U_pair, xis, h_in, layer_idx)

        if self.V_phi is None:
            # pair_potential='none': no pair term.  A constant zero, so a
            # potential-type exchange field still adds onto it, and
            # _layer_forces turns a constant into a zero force.
            return self._add_relax_potential(
                h_in.new_zeros(()), xis, h_in, layer_idx)

        if h_src_live is not None:
            h_src = h_src_for_score = h_src_live
        else:
            h_src = h_in.detach() if cfg.causal_force else h_in
            h_src_for_score = (
                h_in.detach() if cfg.score_head_use_detached_h_src else h_in
            )

        pi = self.score_head(h_in, h_src_for_score)              # (B, T, T)
        causal = self._pair_mask_for(T, h_in.device)

        if cfg.use_gathered_v_phi:
            idx, m_g = self._sparse_topk_indices(pi, causal, T)  # (B,T,k), (B,T,k)
            if h_src_live is not None:
                # Same values as the expanded gather below, but gathered
                # from (B, T, d) directly: a live source's backward is then a
                # scatter into (B, T, d), not into a (B, T, T, d) buffer.
                k = idx.shape[-1]
                h_src_g = h_src.gather(
                    1, idx.reshape(B, T * k, 1).expand(-1, -1, d),
                ).view(B, T, k, d)
            else:
                idx_for_gather = idx.unsqueeze(-1).expand(-1, -1, -1, d)
                h_src_g = h_src.unsqueeze(1).expand(-1, T, -1, -1).gather(
                    2, idx_for_gather,
                )                                                # (B, T, k, d)
            V_phi_g = self.V_phi.forward_gathered(h_in, h_src_g) # (B, T, k)
            U_pair = (V_phi_g * m_g).sum()
        else:
            tilde_m = self._sparse_mask(pi, causal, T)           # (B, T, T)
            if cfg.use_grad_checkpoint and torch.is_grad_enabled():
                P = torch.utils.checkpoint.checkpoint(
                    self.V_phi, h_in, h_src, use_reentrant=False,
                )
            else:
                P = self.V_phi(h_in, h_src)                      # (B, T, T)
            U_pair = (P * tilde_m).masked_fill(~causal, 0.0).sum()

        s_ell = self.per_layer_scale(layer_idx)
        if s_ell is not None:
            U_pair = U_pair * s_ell
        return self._add_relax_potential(U_pair, xis, h_in, layer_idx)

    # ------------------------------------------------------------------
    def _layer_forces(
        self,
        h_in: torch.Tensor,
        xis: torch.Tensor,
        layer_idx: int,
        *,
        split: bool = False,
        vtheta_comps=None,
    ):
        """Conservative force ``f = -∇_h (V_theta + V_φ)`` evaluated at ``h_in``.

        Returns ``f`` (default) or the pair ``(f_theta, f_phi)`` when
        ``split=True``, which the BAOAB/CfC integrator needs so it can
        route the two contributions through different substeps.

        ``vtheta_comps`` optionally carries well parameters already
        derived from ``xis`` by the caller (see
        ``AnisotropicMixtureGaussianVTheta.context_components``), so the
        CfC step does not re-derive them after having built them for its
        harmonic linearisation.

        Force computation is fp32-guarded for bf16 stability: under bf16
        autocast the potential may be bf16, so it is cast to fp32 before
        differentiation, keeping the gradient (which compounds across L
        layers) in full precision.  The cast is in-graph, so autograd
        still traces back through the bf16 V_theta / V_φ ops to their
        parameters.  No-op when already fp32.
        """
        cfg = self.cfg
        # vphi_grad_path='live': V_φ's sources are h_in itself, and every
        # force below is taken w.r.t. an ALIAS of it.  autograd.grad(., alias)
        # follows only the target slot, so the forward force is exactly the
        # trained one (sources held fixed, no reaction term), while the outer
        # loss reaches h_in through both the alias and the sources.
        h_src_live = None
        if getattr(cfg, "vphi_grad_path", "default") == "live":
            h_src_live = h_in
            h_in = h_in.view_as(h_in)
        _vphi_field = getattr(cfg, "vphi_field", "routed") != "routed"
        if _vphi_field and not self._use_analytic_vtheta():
            raise RuntimeError(f"vphi_field={cfg.vphi_field!r} needs the closed-form V_theta force "
                               "(a BAOAB/CfC integrator and an anisotropic-Gaussian V_theta)")
        _vphi_closed = ((getattr(cfg, "vphi_analytic_force", False) or _vphi_field)
                        and self._use_analytic_vtheta())
        if not _vphi_closed:
            U_pair = self._pair_potential(
                h_in, layer_idx, xis=xis, h_src_live=h_src_live)

        if self._use_analytic_vtheta():
            # Closed-form V_theta force: no autograd, so V_theta never
            # enters the second-order create_graph chain at all.  Only the
            # (much smaller) V_φ graph is differentiated twice.
            if vtheta_comps is None:
                f_theta = -self.V_theta.analytical_grad(xis, h_in)
            else:
                f_theta = -self.V_theta.analytical_grad(
                    xis, h_in, comps=vtheta_comps,
                )
            if _vphi_closed:
                # closed form, no autograd (cfg.vphi_analytic_force)
                if self.V_phi is None:
                    f_phi = torch.zeros_like(h_in)
                elif _vphi_field:
                    f_phi = self._pair_force_field(h_in, layer_idx, h_src_live=h_src_live)
                elif getattr(cfg, "vphi_force_checkpoint", False) and torch.is_grad_enabled():
                    f_phi = torch.utils.checkpoint.checkpoint(
                        self._pair_force_analytic, h_in, layer_idx,
                        h_src_live=h_src_live, use_reentrant=False,
                    )
                else:
                    f_phi = self._pair_force_analytic(h_in, layer_idx, h_src_live=h_src_live)
            elif not U_pair.requires_grad:
                # pair_potential='none' with no potential-type exchange
                # field: nothing to differentiate.
                # Guard (2026-11-17): under torch.no_grad a real pair potential also arrives here without a
                # graph, and its force used to be replaced by zeros without a word (SR2 evaluated that way
                # loses +0.016 nats: it runs with no pair force). Refuse instead.
                _has_pair = self.V_phi is not None or getattr(self, "V_attn", None) is not None or (
                    self.relax_field is not None
                    and getattr(cfg, "force_relaxation", "none") in ("potential", "attention_potential"))
                if _has_pair and not torch.is_grad_enabled():
                    raise RuntimeError(
                        "The V_phi pair force is an autograd gradient here, and autograd is disabled "
                        "(torch.no_grad / inference_mode): the force would silently be zero. Evaluate "
                        "under torch.enable_grad(), or set cfg.vphi_analytic_force = True (the closed-form "
                        "force, which needs no graph).")
                f_phi = torch.zeros_like(h_in)
            else:
                with torch.autocast(device_type="cuda", enabled=False):
                    grad_phi, = torch.autograd.grad(
                        U_pair.float(), h_in,
                        create_graph=self.training,
                        retain_graph=self.training,
                    )
                f_phi = -grad_phi
        else:
            if split:
                raise RuntimeError(
                    "The BAOAB/CfC integrators need the V_theta force in "
                    "closed form, but this V_theta has no analytical_grad "
                    "(or ln_before_vtheta is set, whose Jacobian the "
                    "closed form omits). Use integrator='verlet', or an "
                    "anisotropic-Gaussian V_theta."
                )
            h_for_v = (
                self.ln_before_v(h_in) if self.ln_before_v is not None else h_in
            )
            V_th_per_token = self.V_theta(xis, h_for_v)           # (B, T, 1)
            U = V_th_per_token.sum() + U_pair
            with torch.autocast(device_type="cuda", enabled=False):
                grad_U, = torch.autograd.grad(
                    U.float(), h_in,
                    create_graph=self.training,
                    retain_graph=self.training,
                )
            f_theta, f_phi = None, -grad_U

        # Arm N: an unconstrained field added to the force itself, so the
        # total need not be a gradient.  It goes into f_phi because that is
        # the term the CfC/BAOAB integrator treats as a plain kick -- only
        # V_theta's harmonic part is subtracted from f_kick and propagated
        # exactly, and this field has no harmonic decomposition.
        if (self.relax_field is not None
                and getattr(cfg, "force_relaxation", "none")
                in ("nonconservative", "attention")):
            _h_field = (h_in.detach()
                        if getattr(cfg, "relax_grad_path", "default") == "detached"
                        else h_in)
            _field = (self.relax_field(_h_field)
                      if getattr(self, "_relax_takes_h_only", False)
                      else self.relax_field(xis, _h_field))
            _add = self._relax_gate(layer_idx) * _field
            # Record the share of the force carried outside the conservative
            # class.  Under 'zero_readout' this IS the measurement, lambda
            # being fixed at 1.  Three norms per layer, negligible.
            with torch.no_grad():
                _cons = f_phi if f_theta is None else f_theta + f_phi
                self.relax_share[layer_idx] = (
                    _add.norm() / (_cons.norm() + 1e-12))
            f_phi = f_phi + _add

        # 'attention_potential' with relax_grad_path='live': the conservative
        # force -dV_attn/dh_t (alpha and h_s held fixed, as in the potential
        # path) written out explicitly over live tensors. Forward value is
        # the same; the loss gradient now reaches h through q, k and v.
        if (self.relax_field is not None
                and getattr(cfg, "force_relaxation", "none") == "attention_potential"
                and getattr(cfg, "relax_grad_path", "default") == "live"):
            _T = h_in.shape[1]
            f_phi = f_phi + self._relax_gate(layer_idx) * self.relax_field.force_live(
                h_in, h_in, self._pair_mask_for(_T, h_in.device))

        # PM1: the Poisson-mode force, a plain kick like the exchange field.
        if self.pm_mu is not None:
            _f_pm = self.poisson_mode_force(h_in, layer_idx)
            with torch.no_grad():
                _cons = f_phi if f_theta is None else f_theta + f_phi
                self.pm_share[layer_idx] = _f_pm.norm() / (_cons.norm() + 1e-12)
            f_phi = f_phi + _f_pm

        # Stage 0'': the particle store's force, a plain kick like the wells.
        if self.pstore_mu is not None:
            _f_ps = self.particle_store_force(h_in, layer_idx)
            with torch.no_grad():
                _cons = f_phi if f_theta is None else f_theta + f_phi
                self.pstore_share[layer_idx] = _f_ps.norm() / (_cons.norm() + 1e-12)
            f_phi = f_phi + _f_ps

        if split:
            return f_theta, f_phi

        f = f_phi if f_theta is None else f_theta + f_phi
        if cfg.force_clamp_max is not None:
            f = f.clamp(-cfg.force_clamp_max, cfg.force_clamp_max)
        return f

    # ------------------------------------------------------------------
    def _layer_step(
        self,
        h: torch.Tensor,
        h_prev: torch.Tensor,
        m_b: torch.Tensor,
        gamma: torch.Tensor,
        dt: float,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """One damped velocity-Verlet step with K-EMA ξ + sparse PARF routing.

        Identical to SparsePARFLM._layer_step except:
          - causal_cumulative_mean(xi_input) → self.xi_module(xi_input)
          - V_theta(xi_now, h_in) → V_theta(xis, h_in) with xis: (B, T, K, d)

        The force itself is computed by :meth:`_layer_forces`, whose
        ``autograd.grad`` call passes ``retain_graph=self.training``:
        retain_graph is only needed when create_graph=True, because only
        then does the gradient carry a grad_fn back into a graph that the
        *outer* ``loss.backward()`` will walk a second time.  In eval
        (create_graph=False) it would instead keep every layer's buffers
        alive with no outer backward ever around to free them -- across L
        layers that is exactly the eval-time OOM in forward_gathered.

        This method integrates with the historical Verlet update and is
        bit-identical to the pre-integrator-option behaviour.  The BAOAB /
        CfC integrators live in :meth:`_layer_step_langevin` and are
        reached through :meth:`_layer_step_ex`, because they need to
        return an outgoing velocity as well as a position.
        """
        cfg = self.cfg
        delta = h - h_prev

        # ── Multi-channel ξ (replaces causal_cumulative_mean) ──
        xi_live = getattr(cfg, "xi_grad_path", "default") == "live"
        if xi_live and not h.requires_grad:
            h = h.requires_grad_(True)
        xi_input = h.detach() if (cfg.causal_force and not xi_live) else h
        xis = self.xi_module(xi_input)                           # (B, T, K, d)

        h_in = h
        if not h_in.requires_grad:
            h_in = h_in.requires_grad_(True)
        if xi_live:
            # The force is differentiated w.r.t. h_in, and xi (which includes
            # h_t itself) was built from h: an alias keeps dV/dxi . dxi/dh_t
            # out of the force, so it stays the partial in h with xi fixed.
            h_in = h_in.view_as(h_in)

        f = self._layer_forces(h_in, xis, layer_idx)

        denom = 1.0 + dt * gamma
        h_new = h_in + delta / denom + (dt * dt / (m_b * denom)) * f

        if self._projects_after_step(layer_idx):
            h_new = self._project(h_new)
        return h_new

    # ------------------------------------------------------------------
    def _layer_step_langevin(
        self,
        h: torch.Tensor,
        h_prev: torch.Tensor,
        m_b: torch.Tensor,
        gamma: torch.Tensor,
        dt: float,
        layer_idx: int = 0,
    ) -> tuple:
        """One BAOAB-family step, returning ``(h_new, h_prev_out)``.

        Palindromic position-first (ABOBA) ordering, one force evaluation
        per layer to match the cost of the Verlet step it replaces::

            A  half substep   drift, or the exact harmonic flow under CfC
            B  full kick      everything the A substep did not integrate
            O  friction       exact exp(-gamma*dt) (+ FDT noise if T > 0)
            A  half substep   drift / harmonic flow again

        Under ``integrator='baoab_cfc'`` the A substeps propagate the
        stiff diagonal part of V_theta *exactly* (see
        ``cfc_baoab.cfc_substep``) and the B kick carries only the
        remainder ``f_theta - f_harm + f_phi``.  The two parts sum to the
        unmodified total force, so this changes how the dynamics is
        integrated without changing the force field being integrated --
        which is what makes a Verlet-vs-CfC comparison interpretable.

        The outgoing velocity is encoded back into ``h_prev_out`` so the
        ``(h, h_prev)`` state signature, the checkpoint layout and the
        inference path are all unchanged.
        """
        cfg = self.cfg
        use_cfc = cfg.integrator == "baoab_cfc"
        use_lowrank = cfg.integrator == "baoab_cfc_lowrank"
        # Per-layer opt-out: run the costly exact off-diagonal integration only
        # on the configured (stiffest) layers; elsewhere fall back to the cheap
        # diagonal CfC substep.  The two share the same frozen-force split, so
        # this only changes how the low-rank part is propagated on this layer.
        if use_lowrank:
            lr_layers = getattr(cfg, "lowrank_layers", None)
            if lr_layers is not None and layer_idx not in lr_layers:
                use_lowrank = False
                use_cfc = True

        # xi_grad_path='live': xi from live h.  No alias is needed here: the
        # force is taken w.r.t. h_mid, which is downstream of h, so no path
        # through xi can enter it; the forward is unchanged and the loss
        # gradient reaches h through xi (in the force and in the CfC
        # linearisation alike).
        xi_live = getattr(cfg, "xi_grad_path", "default") == "live"
        xi_input = h.detach() if (cfg.causal_force and not xi_live) else h
        # Per-layer flow (substeps_per_layer > 1): None outside that mode.
        flow_ctx = getattr(self, "_flow_ctx", None)
        if flow_ctx is not None and "xis" in flow_ctx:
            xis = flow_ctx["xis"]                                # context from the layer's first substep
        else:
            xis = self.xi_module(xi_input)                       # (B, T, K, d)
            if flow_ctx is not None:
                flow_ctx["xis"] = xis
            # Well reachability: record the training layer step's inputs, here where
            # xis is fresh (not a substep's reuse). A checkpoint recompute inside the
            # forward overwrites them with the same values; one in the backward runs
            # outside _stack_forward's loop and records nothing.
            if (getattr(self.cfg, "well_reach_rho", None) is not None and self.training
                    and getattr(self, "_in_stack_forward", True)):
                self._well_reach_inputs[layer_idx] = (h.detach(), xis.detach())

        # The well parameters depend only on xis, so derive them once here and
        # hand them to the linearisation and the force evaluation: without this
        # the bank (whose low-rank factor alone is K*d*rank floats per token) is
        # built twice per layer, which is most of the CfC arm's activation
        # footprint.
        vtheta_comps = None
        if (use_cfc or use_lowrank) and hasattr(self.V_theta, "context_components"):
            vtheta_comps = self.V_theta.context_components(xis)

        # Selective bf16 (2026-10-18): under autocast the context and V_theta's
        # well generator above run in bf16 (the large matmuls); everything from
        # the linearisation on -- eigensolves, exact substeps, force assembly,
        # the LayerNorm projection -- runs in float32. Without autocast this is
        # the same computation as before, in the same order.
        if _autocast_active(h.device.type):
            with torch.autocast(device_type=h.device.type, enabled=False):
                return self._layer_step_langevin_core(
                    _to_fp32(h), _to_fp32(h_prev), _to_fp32(m_b), _to_fp32(gamma), dt, layer_idx,
                    _to_fp32(xis), _to_fp32(vtheta_comps), flow_ctx, use_cfc, use_lowrank)
        return self._layer_step_langevin_core(
            h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank)

    def _layer_step_langevin_core(self, h, h_prev, m_b, gamma, dt, layer_idx,
                                  xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank):
        """The layer step from the linearisation on (see _layer_step_langevin)."""
        cfg = self.cfg
        half = 0.5 * dt
        h_in = h
        if not h_in.requires_grad:
            h_in = h_in.requires_grad_(True)

        v = decode_velocity(h_in, h_prev, dt)
        if getattr(cfg, "stiff_mode_damping_ratio", None) is not None or getattr(self, "damping_head", None) is not None:
            if not (use_lowrank and getattr(cfg, "lowrank_damped_flow", False)) or getattr(cfg, "poisson_wells_exact", False):
                raise NotImplementedError("stiff_mode_damping_ratio (SR3-crit) needs lowrank_damped_flow "
                                          "(SR2) on every layer, without PMX")
        if getattr(cfg, "first_order_overdamped", False):
            if not use_lowrank:
                raise NotImplementedError("first_order_overdamped (FO-b) supports integrator="
                                          "'baoab_cfc_lowrank' on every layer")
            if getattr(cfg, "langevin_T", 0.0):
                raise NotImplementedError("first_order_overdamped (FO-b) is defined at T = 0")

        # Cached, frozen linearisation of V_theta at h_in (reused by both A
        # substeps and the kick subtraction below), and the well parameters
        # so the force evaluation does not re-derive the bank.
        k_diag = s_lin = None
        lr_U = lr_kappa = lr_sL = lr_G = None
        pmx = use_lowrank and getattr(cfg, "poisson_wells_exact", False)
        series = use_lowrank and getattr(cfg, "lowrank_series_flow", False)
        if series:
            _ser = dict(n_terms=int(getattr(cfg, "lowrank_series_terms", 20)),
                        pieces=int(getattr(cfg, "lowrank_series_pieces", 1)),
                        live_operator=bool(getattr(cfg, "lowrank_series_live_operator", False)))
            _gam = float(cfg.fixed_gamma)
        if use_cfc or use_lowrank:
            if use_lowrank and not hasattr(self.V_theta, "harmonic_terms_lowrank"):
                raise RuntimeError(
                    "integrator='baoab_cfc_lowrank' needs a V_theta exposing "
                    "harmonic_terms_lowrank(xis, h) -- e.g. the anisotropic "
                    "Gaussian family in model_aniso_gaussian_vtheta.py. "
                    "Use integrator='baoab_cfc' or 'baoab' otherwise."
                )
            if use_cfc and not hasattr(self.V_theta, "harmonic_terms"):
                raise RuntimeError(
                    "integrator='baoab_cfc' needs a V_theta exposing "
                    "harmonic_terms(xis, h) -- e.g. the anisotropic "
                    "Gaussian family in model_aniso_gaussian_vtheta.py. "
                    "Use integrator='baoab' for other V_theta variants."
                )

        if use_lowrank:
            # Impulse / RESPA scheme: the stiff PSD low-rank part L = G G^T
            # is put in the exact fast flow (lowrank_cfc_substep), which
            # carries the drift; the clamped diagonal spring, V_phi and the
            # nonlinear V_theta residual are demoted to the explicit kick.
            if flow_ctx is not None and "lr" in flow_ctx:
                _lr = flow_ctx["lr"]                             # quadratic from the layer's first substep
            else:
                _lr = self.V_theta.harmonic_terms_lowrank(
                    xis, h_in, comps=vtheta_comps,
                )
                if flow_ctx is not None:
                    flow_ctx["lr"] = _lr
            _, _, lr_G, lr_Gmu = _lr
            if pmx:
                # PMX: the wells' quadratic at the step's start (in the
                # per-layer flow, at the layer's first substep) joins Vtheta's
                # low-rank part: K = alpha I + modes of G G^T - W on
                # span[G, r_v], integrated exactly with damping on all of R^d.
                if flow_ctx is not None and "pmq" in flow_ctx:
                    pm_h0, pm_F0, pm_alpha, pm_r, pm_dW = flow_ctx["pmq"]
                else:
                    pm_F0, pm_alpha, pm_r, pm_dW = self.poisson_mode_quadratic(
                        h_in, layer_idx, top=getattr(cfg, "poisson_wells_exact_modes", 16))
                    pm_h0 = h_in
                    if flow_ctx is not None:
                        flow_ctx["pmq"] = (pm_h0, pm_F0, pm_alpha, pm_r, pm_dW)
                # Vtheta's retained modes exactly as SR2 keeps them; their
                # projected force goes into the flow, the soft modes stay in the kick
                th_U, th_kappa = lowrank_modes(
                    lr_G, max_modes=getattr(cfg, "lowrank_max_modes", None),
                    niter=getattr(cfg, "lowrank_niter", 2),
                    oversample=getattr(cfg, "lowrank_oversample", 4),
                    driver=getattr(cfg, "lowrank_driver", "svd"),
                )
                # the same operator as indefinite_lowrank_modes on
                # B = [th_U sqrt(th_kappa), r_v], signs [+1, -dW], with the basis
                # built from th_U (already orthonormal): a 16-wide Gram solve, not 32
                # 2026-10-11: the well basis by Cholesky QR (indefinite_lowrank_modes_chol),
                # one batched SVD fewer than the split routine; same operator and span
                lr_U, lr_kappa = indefinite_lowrank_modes_chol(
                    th_U, th_kappa, pm_r.transpose(-1, -2).to(lr_G.dtype), pm_dW.to(lr_G.dtype))
                # the damped-mode series needs fewer terms at PMX's gamma * dt/2 (host float)
                pm_nterms = series_terms_for(float(getattr(cfg, "fixed_gamma", 0.0) or 0.0) * half)

                def _th_proj(f):
                    return torch.einsum('...dq,...q->...d', th_U,
                                        torch.einsum('...dq,...d->...q', th_U, f))
                pm_alpha_s = pm_alpha.detach().to(h_in.dtype)

                def _pm_quad_force(hh):
                    # F_w(h0) - H_w (hh - h0), live: the wells force the exact flow carries
                    dh = (hh - pm_h0).float()
                    Hdh = pm_alpha * dh - (pm_dW.unsqueeze(-1) * pm_r
                                           * (pm_r * dh.unsqueeze(-2)).sum(-1, keepdim=True)).sum(-2)
                    return (pm_F0 - Hdh).to(hh.dtype)
            elif series:
                # route 3: no modes; the factor-space operator M = G^T G (detached, as the modes are, unless
                # lowrank_series_live_operator) serves both A substeps
                _Gd = lr_G if _ser["live_operator"] else lr_G.detach()
                lr_M = _Gd.transpose(-1, -2) @ _Gd
            else:
                lr_U, lr_kappa = lowrank_modes(
                    lr_G, max_modes=getattr(cfg, "lowrank_max_modes", None),
                    niter=getattr(cfg, "lowrank_niter", 2),
                    oversample=getattr(cfg, "lowrank_oversample", 4),
                    driver=getattr(cfg, "lowrank_driver", "svd"),
                )
            lr_sL = lift_modes(lr_G, lr_Gmu)
            f_L = lr_sL - self._lowrank_matvec(lr_G, h_in)
            if getattr(cfg, "first_order_overdamped", False):
                if pmx:
                    # the force the exact flow carries, as in PMX's A substeps
                    def _a_force(hh):
                        return _th_proj(lr_sL - self._lowrank_matvec(lr_G, hh)) + _pm_quad_force(hh)
                    _kick_sub, _alpha = _a_force, pm_alpha_s
                else:
                    def _a_force(hh):
                        return lr_sL - self._lowrank_matvec(lr_G, hh)

                    def _kick_sub(hh):
                        return torch.einsum('...dq,...q->...d', lr_U,
                                            torch.einsum('...dq,...d->...q', lr_U, _a_force(hh)))
                    _alpha = None
                return self._overdamped_step(h_in, xis, vtheta_comps, layer_idx, dt, m_b,
                                             lr_U, lr_kappa, _alpha, _a_force, _kick_sub, flow_ctx)
            if pmx:
                h_mid, v_mid = lowrank_iso_damped_substep(
                    h_in, v, lr_U, lr_kappa, pm_alpha_s, _th_proj(f_L) + _pm_quad_force(h_in),
                    m_b, gamma, half, pm_nterms,
                )
            elif series:
                _st1 = {} if (self.training and getattr(self, "_in_stack_forward", True)) else None
                h_mid, v_mid = lowrank_series_damped_substep(
                    h_in, v, lr_G, f_L, m_b, _gam, half, M=lr_M, stats=_st1, **_ser)
            elif getattr(cfg, "lowrank_damped_flow", False):
                # SR3-crit: per-mode damping on span(U); None leaves the scalar gamma
                _zeta = getattr(cfg, "stiff_mode_damping_ratio", None)
                gamma_U = gamma
                if getattr(self, "damping_head", None) is not None:
                    # learned zeta(h) per token, (B, T, 1), from the layer input
                    _zeta = self._zeta0 * torch.exp(torch.clamp(
                        self.damping_head(h_in).float(), max=self._zeta_head_max))
                    if self.training and getattr(self, "_in_stack_forward", True):
                        with torch.no_grad():
                            _z = _zeta.detach().flatten()
                            self.zeta_stats[layer_idx] = torch.stack([
                                _z.median(), torch.quantile(_z, 0.10), torch.quantile(_z, 0.90),
                                (_z > 1.0).float().mean()]).to(self.zeta_stats.dtype)
                if _zeta is not None:
                    _mb = m_b.detach() if torch.is_tensor(m_b) else m_b
                    _zeta_t = _zeta if torch.is_tensor(_zeta) else float(_zeta)
                    gamma_U = gamma + 2.0 * _zeta_t * torch.sqrt(
                        torch.clamp(lr_kappa / _mb, min=0.0))
                h_mid, v_mid = lowrank_damped_substep(
                    h_in, v, lr_U, lr_kappa, f_L, m_b, gamma_U, half,
                )
            else:
                h_mid, v_mid = lowrank_cfc_substep(
                    h_in, v, lr_U, lr_kappa, f_L, m_b, half,
                )
        elif use_cfc:
            # Frozen over the layer step, as in any exponential
            # integrator: the linearisation is taken once, at h.
            k_diag, s_lin = self.V_theta.harmonic_terms(
                xis, h_in, comps=vtheta_comps,
            )
            h_mid, v_mid = cfc_substep(
                h_in, v, s_lin - k_diag * h_in, k_diag, m_b, half,
            )
        else:
            h_mid, v_mid = h_in + half * v, v

        if not h_mid.requires_grad:
            h_mid = h_mid.requires_grad_(True)

        # ── B: kick with whatever the A substeps did not already carry ──
        f_theta, f_phi = self._layer_forces(
            h_mid, xis, layer_idx, split=True, vtheta_comps=vtheta_comps,
        )
        f_kick = f_theta + f_phi
        if use_cfc:
            f_kick = f_kick - (s_lin - k_diag * h_mid)
        elif use_lowrank:
            # Subtract only the retained-mode projection P_U f_L of the
            # low-rank harmonic force -- exactly the part the A substeps
            # integrate exactly.  With no truncation span(lr_U) = range(L),
            # so P_U is the identity on f_L and this equals the full
            # subtraction (the step is unchanged); with lowrank_max_modes
            # set, the dropped soft modes stay in this explicit kick (stable,
            # being the sub-threshold ones) instead of being silently
            # cancelled out of the dynamics.
            f_L_mid = lr_sL - self._lowrank_matvec(lr_G, h_mid)
            if pmx:
                # the exact flow carries Vtheta's retained-mode force and the
                # wells' quadratic in full; the soft modes stay in the kick
                f_kick = f_kick - (_th_proj(f_L_mid) + _pm_quad_force(h_mid))
            elif series:
                # route 3: the flow carries the whole low-rank force
                f_kick = f_kick - f_L_mid
            else:
                f_L_mid = lift_modes(lr_U, proj_modes(lr_U, f_L_mid))
                f_kick = f_kick - f_L_mid
        if cfg.force_clamp_max is not None:
            f_kick = f_kick.clamp(-cfg.force_clamp_max, cfg.force_clamp_max)
        v_mid = v_mid + (dt / m_b) * f_kick

        # ── O: exact friction, optionally FDT-thermostatted ──
        _v_pre_o = v_mid
        if not (pmx or series):     # PMX, route 3: friction is inside the exact flow on all of R^d
            v_mid = ou_step(
                v_mid, gamma, dt, m=m_b,
                T=getattr(cfg, "langevin_T", 0.0),
                training=self.training,
                noise_eval=getattr(cfg, "langevin_noise_eval", False),
            )
        if use_lowrank and getattr(cfg, "lowrank_damped_flow", False) and not (pmx or series):
            # SR2: span(U) gets its friction inside the exact damped flow of
            # the A substeps, so undo the O-step there (complement unchanged).
            v_mid = v_mid + lift_modes(lr_U, proj_modes(lr_U, _v_pre_o - v_mid))

        # ── A: second half substep ──
        if use_lowrank:
            f_L = lr_sL - self._lowrank_matvec(lr_G, h_mid)
            if pmx:
                h_new, v_new = lowrank_iso_damped_substep(
                    h_mid, v_mid, lr_U, lr_kappa, pm_alpha_s, _th_proj(f_L) + _pm_quad_force(h_mid),
                    m_b, gamma, half, pm_nterms,
                )
            elif series:
                _st2 = {} if _st1 is not None else None
                h_new, v_new = lowrank_series_damped_substep(
                    h_mid, v_mid, lr_G, f_L, m_b, _gam, half, M=lr_M, stats=_st2, **_ser)
                if _st1 is not None and "tail" in _st1 and "tail" in _st2:
                    self.series_tail[int(layer_idx)] = torch.maximum(_st1["tail"], _st2["tail"])
            elif getattr(cfg, "lowrank_damped_flow", False):
                h_new, v_new = lowrank_damped_substep(
                    h_mid, v_mid, lr_U, lr_kappa, f_L, m_b, gamma_U, half,
                )
            else:
                h_new, v_new = lowrank_cfc_substep(
                    h_mid, v_mid, lr_U, lr_kappa, f_L, m_b, half,
                )
        elif use_cfc:
            h_new, v_new = cfc_substep(
                h_mid, v_mid, s_lin - k_diag * h_mid, k_diag, m_b, half,
            )
        else:
            h_new, v_new = h_mid + half * v_mid, v_mid

        if self._projects_after_step(layer_idx) and (flow_ctx is None or flow_ctx.get("project", True)):
            h_new = self._project(h_new)
        return h_new, encode_velocity(h_new, v_new, dt)

    def _overdamped_step(self, h_in, xis, vtheta_comps, layer_idx, dt, m_b,
                         lr_U, lr_kappa, alpha, a_force, kick_sub, flow_ctx):
        """FO-b (cfg.first_order_overdamped): one A-B-A step of the gradient flow.

        A: exact relaxation over dt/2 under the frozen spring the second-order
           step's A substeps integrate: the retained low-rank modes (SR2), or
           with PMX ``alpha I + modes`` on all of R^d (alpha not None);
        B: gradient step (mu dt) f on everything A does not integrate, at h_mid;
        A: relaxation again, from the moved point. mu = dt_trained / (2 m).
        B is one explicit (Euler) step of its part of the flow, so the scheme is
        first order in dt, as any first-order step with one force evaluation is;
        the per-layer flow (k substeps) converges to the gradient flow as 1/k
        (debug/verify_fob_switch.py). Returns ``(h_new, h_new)``: zero velocity
        into the next layer.
        """
        cfg = self.cfg
        half = 0.5 * dt
        mu = getattr(self, "_fob_dt", cfg.dt) / (2.0 * m_b)

        def relax(hh):
            if alpha is None:
                return lowrank_overdamped_substep(hh, lr_U, lr_kappa, a_force(hh), mu, half)
            return lowrank_iso_overdamped_substep(hh, lr_U, lr_kappa, alpha, a_force(hh), mu, half)
        h_mid = relax(h_in)
        if not h_mid.requires_grad:
            h_mid = h_mid.requires_grad_(True)
        f_theta, f_phi = self._layer_forces(
            h_mid, xis, layer_idx, split=True, vtheta_comps=vtheta_comps,
        )
        f_kick = f_theta + f_phi - kick_sub(h_mid)
        if cfg.force_clamp_max is not None:
            f_kick = f_kick.clamp(-cfg.force_clamp_max, cfg.force_clamp_max)
        h_mid = h_mid + (mu * dt) * f_kick
        h_new = relax(h_mid)
        if self._projects_after_step(layer_idx) and (flow_ctx is None or flow_ctx.get("project", True)):
            h_new = self._project(h_new)
        return h_new, h_new

    @staticmethod
    def _lowrank_matvec(G: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """``(G G^T) x`` without forming the d x d operator: G @ (G^T x)."""
        return lift_modes(G, proj_modes(G, x))

    # ------------------------------------------------------------------
    def _layer_step_ex(
        self,
        h: torch.Tensor,
        h_prev: torch.Tensor,
        m_b: torch.Tensor,
        gamma: torch.Tensor,
        dt: float,
        layer_idx: int = 0,
    ) -> tuple:
        """Dispatch to the configured integrator; see the base-class docstring.

        Arm R's residual write lands here rather than in ``_layer_forces``:
        it is applied to the integrator's OUTPUT, which is the whole point
        of the arm. ``_add_relax_residual`` is a no-op for every other mode,
        so this stays bit-identical outside ``attention_residual``.
        """
        if getattr(self.cfg, "integrator", "verlet") == "verlet":
            _h_new = self._layer_step(h, h_prev, m_b, gamma, dt, layer_idx)
            _h_prev_out = h
        else:
            _h_new, _h_prev_out = self._layer_step_langevin(
                h, h_prev, m_b, gamma, dt, layer_idx=layer_idx,
            )
        return self._add_relax_residual(_h_new, _h_prev_out, h, layer_idx)

    # ------------------------------------------------------------------
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
def _smoke():
    """Minimal round-trip on CPU."""
    for layer_ckpt in (False, True):
        for gathered in (False, True):
            tag_parts = []
            if layer_ckpt:
                tag_parts.append("layer_ckpt")
            if gathered:
                tag_parts.append("gathered")
            tag = "+".join(tag_parts) or "baseline"
            cfg = MultiXiPARFConfig(
                vocab_size=257, d=16, max_len=64, L=4,
                v_hidden=32, v_depth=2,
                v_phi_d_type=4, v_phi_d_angle=2,
                v_phi_phi_hidden=8, v_phi_theta_hidden=8,
                v_phi_mlp_hidden=16,
                mass_mode="global",
                top_k=8,
                score_head_hidden=8,
                xi_channels=4,
                xi_alpha_inits=[0.0, 0.5, 0.9, 0.99],
                xi_learnable=True,
                use_layer_checkpoint=layer_ckpt,
                use_gathered_v_phi=gathered,
            )
            torch.manual_seed(0)
            net = MultiXiPARFLM(cfg)
            n = net.num_params()
            alpha_str = ", ".join(f"{a:.3f}" for a in net.xi_alpha_values())
            print(f"[multixi-parf-smoke/{tag}] params: {n:,}")
            print(f"[multixi-parf-smoke/{tag}] K={cfg.xi_channels}  "
                  f"\u03b1=[{alpha_str}]")

            x = torch.randint(0, cfg.vocab_size, (2, 16))
            y = torch.randint(0, cfg.vocab_size, (2, 16))

            net.train()
            logits, loss = net(x, targets=y)
            print(f"[multixi-parf-smoke/{tag}] forward: logits "
                  f"{tuple(logits.shape)} loss {loss.item():.4f}")
            loss.backward()

            alpha_grad = net.xi_module.raw_alpha.grad
            assert alpha_grad is not None, "raw_alpha got no gradient"
            print(f"[multixi-parf-smoke/{tag}] raw_\u03b1 grad norm: "
                  f"{alpha_grad.norm().item():.3e}")
            print(f"[multixi-parf-smoke/{tag}] backward OK.")


if __name__ == "__main__":
    _smoke()
