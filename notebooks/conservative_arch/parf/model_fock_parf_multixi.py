"""
Fock-space Multi-Xi PARF-augmented SPLM — K-EMA × sparse PARF × latent registers.

Combines three extensions of the base SPLM:

  1. **Multi-channel K-EMA ξ** (from model_parf_multixi.py):
     K learnable causal EMAs at multiple decay scales, widening
     V_θ input from 2d to (K+1)d.

  2. **Sparse PARF pair-interactions** (from model_parf_sparse.py):
     Gumbel-softmax top-k pair routing with V_φ(h_t, h_s).

  3. **Fock-space latent register pool** (from model_fock_parf.py / v2):
     M latent register particles with creation/destruction gates
     that escape the v0 expressivity ceiling (Dyck_n recognition).

Memory optimisations:
  - Level-2 per-layer gradient checkpointing (use_reentrant=False)
  - Stage-1.5b gathered V_φ (O(T·k) instead of O(T²))

Supports both Fock gate variants via ``fock_version``:
  - ``'v1'``: mean-conditioned creation gate (FockPARFLM-style)
  - ``'v2'``: Q/K/V-structured creation + optional reverse channel

Inheritance
-----------
    FockMultiXiPARFLM  →  MultiXiPARFLM  →  SparsePARFLM  →  PARFLM
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

_THIS_DIR = Path(__file__).parent
_PARENT_DIR = _THIS_DIR.parent
sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(_PARENT_DIR))
sys.path.insert(0, str(_PARENT_DIR / "multixi"))

from model_parf_multixi import (  # noqa: E402
    MultiXiPARFConfig,
    MultiXiPARFLM,
)
from model_fock_parf import (  # noqa: E402
    CreationGate,
    DestructionGate,
)
from model_fock_parf_v2 import (  # noqa: E402
    QKVCreationGate,
    QKVCreationGate_v21,
    ReverseChannel,
    DestructionGate_v2,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class FockMultiXiPARFConfig(MultiXiPARFConfig):
    """Multi-Xi PARF config extended with Fock register-pool parameters.

    Inherits all multi-xi fields (xi_channels, xi_alpha_inits, etc.)
    and all sparse PARF fields (top_k, use_gathered_v_phi, etc.).

    Fock-specific knobs:

      fock_version          : str — 'v1' (mean-conditioned) or 'v2' (Q/K/V).
      n_registers           : int — Pool size M.
      register_salience_decay : float — Per-layer exponential decay of salience.
      register_salience_threshold : float — σ_j must exceed this for register
                              j to participate in dynamics.
      register_salience_init : float — Salience every register starts at.
                              **1.0 (the default) makes layer 0 unable to
                              train the creation gate**: the creation step is
                              ``r = blend*r + (1-blend)*readout`` with
                              ``blend = salience``, so at 1.0 the readout is
                              multiplied by zero and no gradient reaches
                              ``creation_gate_qkv`` from that layer. At L>=2
                              later layers (whose salience has decayed) train
                              it and the effect is invisible; at **L=1 it is
                              the whole model** and the Fock mechanism is
                              inert. Set below 1.0 — 0.5 is one decay step
                              from 1.0, i.e. the floor of what layer 1 sees
                              at L=2 — to make a single layer's registers
                              trainable. Must stay above
                              ``register_salience_threshold`` or every
                              register starts inactive. See §6.1 of
                              companion_notes/depth_ladder/README.md.
      creation_gate_hidden  : int — Hidden width of the v1 creation gate MLP.
      stack_discipline      : bool — LIFO (salience-ordered) activation.
      register_init_scale   : float — Std of the learnable vacuum embeddings.

    v2-only knobs:

      d_k                   : int — Key/query projection dimension.
      tau_create_init       : float|None — Learnable creation temperature.
      destruction_gate_hidden : int — Hidden width of the v2 destruction MLP.
      reverse_channel       : bool — Non-conservative force Q_i on tokens.
    """
    fock_version: str = "v1"
    n_registers: int = 16
    register_salience_decay: float = 0.9
    register_salience_threshold: float = 0.1
    register_salience_init: float = 1.0
    creation_gate_hidden: int = 64
    stack_discipline: bool = True
    register_init_scale: float = 0.02
    # v2-only
    d_k: int = 64
    tau_create_init: Optional[float] = 0.1
    destruction_gate_hidden: int = 64
    reverse_channel: bool = True
    # v2.1 creation gate improvements (§6 of Fock-PARFLM_Next_Steps.md)
    per_register_tau: bool = False      # B1: per-register learnable temperature
    per_register_keys: bool = False     # B2: per-register key subspaces
    ortho_register_init: bool = False   # B3: orthogonal register embed init
    # QK-normalisation of the creation gate (mirrors model_fock_parf_v2.py's
    # FockV2Config; ported here 2026-09 for the joint-coupling + QK-norm
    # arm). When True the gate scores q.k as cosine similarity times a
    # clamped per-register logit_scale, REPLACING log_tau rather than
    # multiplying it (Register_Temperature_Instability_in_the_Fock_
    # Creation_Gate.md SS10.2-SS10.4) -- log_tau is not registered in this
    # mode. The consuming code in _build_v2 already read these three via
    # getattr(cfg, name, default) with exactly these defaults, tolerating
    # their absence on older configs/checkpoints; they were never declared
    # here, which is what made `FockMultiXiPARFConfig(creation_qk_norm=...)`
    # raise TypeError instead of taking effect.
    creation_qk_norm: bool = False
    creation_logit_scale_init: float = 1.0 / 0.07
    creation_logit_scale_max: float = 100.0
    # B4: explicit repulsion penalty on the register bank (§20.6 of
    # Improving_the_Fock_Mechanism_to_match_Attention.md).  B3 only sets the
    # initial pairwise similarity to zero and B2 makes the collapsed manifold a
    # saddle; neither supplies a restoring force, so register rows drift back
    # together under NTP gradients (reg_cos_sim stays high).  This adds a
    # continuous penalty that keeps the bank rows separated during training.
    register_repulsion: bool = False        # enable the repulsion penalty
    register_repulsion_coeff: float = 0.0   # penalty weight lambda_rep
    register_repulsion_kind: str = "gram"   # "gram" (sq off-diag cosine) | "coulomb"
    # Reverse-channel stabilisation (§10.12 of
    # Improving_the_Fock_Mechanism_to_match_Attention.md; experiment E5c)
    reverse_channel_stable: bool = False   # QK-norm + output RMS-norm readout
    reverse_channel_pre_ln: bool = True    # pre-LayerNorm on q/k/v (stable only)
    reverse_channel_soft_norm: bool = False  # soft-floored output norm (eps=1.0)
                                           # instead of hard unit-RMS (eps=1e-6);
                                           # removes the 1/‖Q‖ Jacobian blow-up
    reverse_channel_warmup_steps: int = 0  # linear gate warmup over this many
                                           # training forward passes; 0 = off
    reverse_channel_per_layer: bool = False  # one gate scalar per layer instead of
                                             # a single global gate.  A shared scalar
                                             # aggregates gradients across all L
                                             # layers, so once the channel is load-
                                             # bearing it becomes a high-variance
                                             # knob that drives E/P divergence (see
                                             # §10.12 note).  Per-layer gates
                                             # decouple that aggregation.
    # Prefix-causal register lifecycle (fix for the cross-layer causal leak,
    # see Fock-PARFLM_Causal_Leak_Audit_Results.md).  When True (default),
    # the cross-layer register state is per position (B, T, M, d): the
    # register bank consumed at position t is built exclusively from tokens
    # 1…t (diagonal creation queries + constant-shift cumulative softmax),
    # salience/active-mask/destruction are per position, and registers no
    # longer join the extended Verlet state (that channel was full-window
    # and never token-visible, so token dynamics are unchanged).  False
    # reproduces the legacy (leaky) architecture, needed only for loading
    # and probing pre-fix checkpoints.  v2-only; ignored for fock_version
    # 'v1'.  No parameters are added or removed, so state_dicts remain
    # compatible in both directions.
    prefix_causal_registers: bool = True
    # CB series (depth_ladder/Abstract_Gating_Runs.md SS5.11): bound
    # how much of each layer step goes through the non-conservative reverse
    # channel.  Both act on the reverse-channel increment only; off (the
    # defaults) leaves the forward pass and the parameter set unchanged.
    #   fock_budget  (CB2): per token, ||increment|| <= rho * ||conservative
    #                step||, where the conservative step is h_new - h before
    #                the increment.  The cap factor is detached, so the model
    #                gets no gradient for inflating its conservative step to
    #                buy reverse-channel budget.  None = off.
    #   fock_gate    (CB3): a per-token, per-layer gate g in [0, 1] on the
    #                increment, g = clamp(1.2*sigmoid(w.[h_new, Q] + b) - 0.1,
    #                0, 1).  The stretch gives exact zeros (a token whose step
    #                is exactly the conservative one) and exact ones.  Its
    #                layer-mean is drained by pop_fock_gate_mean() for an L1
    #                penalty in the training loss.  Parameters are created
    #                without consuming the torch RNG.
    #   fock_gate_pin: verification only -- g == 1 exactly, gate parameters
    #                still present.
    fock_budget: Optional[float] = None
    fock_gate: bool = False
    fock_gate_bias_init: float = 2.0   # sigmoid(2)=0.881 -> g=0.957; inside the
                                       # stretch, so the gate has gradient at init
    fock_gate_pin: bool = False
    # FO series (depth_ladder/First_vs_Second_Order_Series.md SS5.13, FO-a,
    # 2026-10-18): first-order, memoryless training. h_prev := h at the start
    # of every layer step, so no velocity crosses a layer boundary and each
    # step starts from rest -- the Fock-G1 definition, and the trained
    # counterpart of Cell 6b-7's Gate 1 (which applies the same reset at
    # inference). Within a step the integrator is unchanged. No parameters are
    # added; False = off (bit-identical).
    first_order_memoryless: bool = False


# ---------------------------------------------------------------------------
# Fock Multi-Xi PARFLM
# ---------------------------------------------------------------------------
class FockMultiXiPARFLM(MultiXiPARFLM):
    """Multi-channel ξ PARFLM augmented with a Fock-space register pool.

    Inherits the full multi-xi sparse PARF dynamics (K-EMA ξ + widened V_θ +
    Gumbel-softmax top-k V_φ) and adds M latent register particles with
    creation/destruction gates.

    Register lifecycle per layer ℓ (identical to FockPARFLM/v2 but running
    on the multi-xi _layer_step):
      1. Creation gate fires → updates salience.
      2. Active mask derived from salience (optionally LIFO).
      3. Active registers concatenated to token hidden states.
      4. Multi-xi PARF dynamics on the extended (T+M) state.
      5. (v2 only, optional) Reverse channel force Q_i on tokens.
      6. Destruction gate → decay salience.
      7. Split token and register states for next layer.
    """

    cfg: FockMultiXiPARFConfig

    def __init__(self, cfg: FockMultiXiPARFConfig):
        if not isinstance(cfg, FockMultiXiPARFConfig):
            raise TypeError(
                f"FockMultiXiPARFLM requires a FockMultiXiPARFConfig, "
                f"got {type(cfg)!r}."
            )
        super().__init__(cfg)
        self._fock_cfg = cfg
        self._validate_salience_init()      # fail here, not on the first batch
        M, d, L = cfg.n_registers, cfg.d, cfg.L

        if cfg.ortho_register_init and M <= d:
            U, _, _ = torch.linalg.svd(torch.randn(d, d))
            self.register_embed = nn.Parameter(
                U[:M] * cfg.register_init_scale
            )
        else:
            self.register_embed = nn.Parameter(
                torch.randn(M, d) * cfg.register_init_scale
            )

        use_v21_gate = cfg.per_register_tau or cfg.per_register_keys

        if cfg.fock_version == "v1":
            self.creation_gates = nn.ModuleList([
                CreationGate(d, cfg.creation_gate_hidden, M, init_scale=0.02)
                for _ in range(L)
            ])
            self.destruction_gates = nn.ModuleList([
                DestructionGate(d, cfg.creation_gate_hidden, init_scale=0.02)
                for _ in range(L)
            ])
            self.creation_gate_qkv = None
            self.reverse_ch = None
            self.reverse_channel_scale = None
        elif cfg.fock_version == "v2":
            self.creation_gates = nn.ModuleList()  # unused for v2/v2.1
            if use_v21_gate:
                self.creation_gate_qkv = QKVCreationGate_v21(
                    d, cfg.d_k, M,
                    init_scale=cfg.register_init_scale,
                    tau_create_init=cfg.tau_create_init,
                    per_register_keys=cfg.per_register_keys,
                    # §49.9: default False. getattr keeps older configs
                    # (and pickled cfgs inside pre-§49 checkpoints) loadable.
                    qk_norm=getattr(cfg, "creation_qk_norm", False),
                    logit_scale_init=getattr(
                        cfg, "creation_logit_scale_init", 1.0 / 0.07),
                    logit_scale_max=getattr(
                        cfg, "creation_logit_scale_max", 100.0),
                )
            else:
                self.creation_gate_qkv = QKVCreationGate(
                    d, cfg.d_k, M,
                    init_scale=cfg.register_init_scale,
                    tau_create_init=cfg.tau_create_init,
                )
            self.destruction_gates = nn.ModuleList([
                DestructionGate_v2(
                    d, cfg.destruction_gate_hidden,
                    init_scale=cfg.register_init_scale,
                )
                for _ in range(L)
            ])
            if cfg.reverse_channel:
                self.reverse_ch = ReverseChannel(
                    d, cfg.d_k, init_scale=cfg.register_init_scale,
                    stable=cfg.reverse_channel_stable,
                    pre_ln=cfg.reverse_channel_pre_ln,
                    soft_norm=cfg.reverse_channel_soft_norm,
                )
                n_gate = cfg.L if cfg.reverse_channel_per_layer else 1
                self.reverse_channel_scale = nn.Parameter(torch.zeros(n_gate))
            else:
                self.reverse_ch = None
                self.reverse_channel_scale = None
        else:
            raise ValueError(
                f"fock_version must be 'v1' or 'v2', got {cfg.fock_version!r}"
            )

        # CB3 gate parameters.  torch.zeros/full, not nn.Linear, so building
        # them consumes no RNG and every other parameter initialises exactly
        # as in the ungated model.
        self.fock_gate_w = None
        self.fock_gate_b = None
        if getattr(cfg, "fock_gate", False) or getattr(cfg, "fock_budget", None) is not None:
            if self.reverse_ch is None:
                raise ValueError(
                    "fock_gate / fock_budget act on the reverse channel; they need "
                    "fock_version='v2' and reverse_channel=True.")
        if getattr(cfg, "fock_gate", False):
            self.fock_gate_w = nn.Parameter(torch.zeros(L, 2 * d))
            self.fock_gate_b = nn.Parameter(
                torch.full((L,), float(cfg.fock_gate_bias_init)))
        self._fock_gate_terms: List[torch.Tensor] = []
        # Per-layer CB readings from the latest forward (python floats, no
        # graph): eta = mean over tokens of ||increment|| / ||conservative
        # step||, gate_mean, gate_zero (fraction of tokens with g == 0).
        # Filled only when a CB switch is on or capture is active.
        self.cb_stats: List[dict] = []
        # True only inside _stack_forward's layer loop.  Under per-layer
        # checkpointing, backward() re-runs _fock_layer_step to recompute
        # activations; that recompute happens outside the loop, so it must
        # not reset or append to cb_stats / _fock_gate_terms.
        self._in_stack_forward = False

        # Warmup counter for the reverse-channel gate (incremented once per
        # training forward pass in _stack_forward).  Persisted so resumed
        # runs continue the schedule.
        self.register_buffer(
            "reverse_warmup_step",
            torch.zeros((), dtype=torch.long),
            persistent=True,
        )

        # Diagnostic capture buffer.  When not None, _fock_layer_step appends
        # one dict of per-layer health scalars per layer per forward pass.
        # Left None (and sub-module capture off) during normal training so it
        # is exactly zero cost; a probe flips it on for a single eval forward.
        self._fock_capture: Optional[List[dict]] = None

        # B4 register-repulsion: per-layer differentiable penalty terms on the
        # *dynamic* active register states, accumulated during a training
        # forward and drained by pop_repulsion_loss() before backward().  Reset
        # at layer 0 of each forward; only populated when training + enabled.
        self._repulsion_terms: List[torch.Tensor] = []

        # Variable-step walk (SR4a, protocol SS5.9; 2026-11-01). None walks the
        # trained L steps of cfg.dt. An integer N walks N steps of L*cfg.dt/N
        # over the same time T, each step using the trained layer that covers
        # its share of the walk (Cell 6b-7's 'hold' policy). Set by the
        # training loop per step; not part of cfg, so checkpoints are unchanged.
        self.stack_steps: Optional[int] = None
        # Index of the current step inside _stack_forward's loop, None outside
        # it. The per-forward resets below key on the first step, since under
        # 'hold' layer 0 can take several steps.
        self._stack_j: Optional[int] = None
        # Targeted per-layer substeps (2026-12-08): None, or a dict {layer index: k}. A listed layer
        # runs its share of the walk as the per-layer flow at k substeps of dt/k (context and V_theta's
        # quadratic from its first substep, one LayerNorm projection at the end), as
        # cfg.substeps_per_layer does for every layer at inference; the other layers take their one
        # trained step. Unlike substeps_per_layer it is allowed in training. Set by the training loop
        # per optimizer step; not part of cfg, so checkpoints are unchanged. None = off (bit-identical).
        self.layer_substeps: Optional[Dict[int, int]] = None
        # Index of the current substep inside a per-layer flow, None outside one: the per-forward
        # resets in _fock_layer_step fire on the first substep only.
        self._substep_j: Optional[int] = None
        # Depth-knob walk (2026-12-10; companion note depth_ladder/The_Depth_Knob_Screen.md): None, or a
        # step count N. Layer 0 takes its one trained step of cfg.dt; then N steps of (L-1)*cfg.dt/N
        # cover layers 1..L-1. Step i has its midpoint at t = 1 + (i + 1/2)(L-1)/N in layer units; it
        # takes its per-layer weights from layer min(floor(t), L-1) and V_theta's depth code at the
        # continuous position clamp(t - 1/2, 1, L-1) (codes at the layer midpoints, linearly
        # interpolated). N = L-1 is the trained walk, call for call. Defined for the plain arm (the
        # projection after layer 0 only, the read-out LayerNorm). Set by the training loop per walk;
        # not part of cfg, so checkpoints are unchanged. None = off (bit-identical).
        self.depth_walk: Optional[int] = None
        # With depth_walk set and this True, every step after layer 0 records its kinetic term
        # |h_out - h_in|^2 / (d tau), tau the step in layer units, averaged over tokens; the sum over
        # the walk (the discrete kinetic energy of Finlay et al. 2020) is drained by pop_kinetic_energy().
        self.depth_walk_kinetic: bool = False
        # Carry the velocity across a change of step length (see _stack_forward). False reproduces
        # the depth-knob walk and the targeted substeps as they ran before 2026-12-12 (arm KB).
        self.reencode_velocity: bool = True
        self._kinetic_terms: List[torch.Tensor] = []

    # ------------------------------------------------------------------
    def _validate_salience_init(self) -> float:
        """Resolve and range-check ``register_salience_init``.

        Called from ``__init__`` so a bad value fails at construction rather
        than on the first batch, and again from ``_init_registers`` so the
        invariant holds if the config is mutated after the fact.
        """
        s0 = float(getattr(self.cfg, "register_salience_init", 1.0))
        if not (self.cfg.register_salience_threshold < s0 <= 1.0):
            raise ValueError(
                f"register_salience_init={s0} must lie in "
                f"({self.cfg.register_salience_threshold}, 1.0]: at or below "
                f"the salience threshold every register starts inactive, and "
                f"above 1.0 is not a salience.")
        return s0

    def _init_registers(
        self, B: int, device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        M, d = self.cfg.n_registers, self.cfg.d
        # salience_init == 1.0 reproduces the historical behaviour exactly:
        # blend == 1 makes the creation readout a no-op at layer 0. Anything
        # below 1.0 opens that gradient path; it must stay above the activity
        # threshold or every register starts masked off.
        s0 = self._validate_salience_init()
        if (
            self.cfg.fock_version == "v2"
            and getattr(self.cfg, "prefix_causal_registers", False)
        ):
            # Per-position causal state, initialised position-independent
            # (Tr=1 broadcasts to T at the first blend).
            r = self.register_embed.view(1, 1, M, d).expand(B, 1, M, d)
            salience = torch.full((B, 1, M), s0, device=device)
            return r, salience
        r = self.register_embed.unsqueeze(0).expand(B, M, d).clone()
        if self.cfg.fock_version == "v1":
            salience = torch.zeros(B, M, device=device)
        else:
            salience = torch.full((B, M), s0, device=device)
        return r, salience

    # ------------------------------------------------------------------
    def _active_mask(self, salience: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        above_thresh = salience > cfg.register_salience_threshold

        if not cfg.stack_discipline:
            return above_thresh

        sorted_sal, sort_idx = salience.sort(dim=-1, descending=True)
        sorted_above = sorted_sal > cfg.register_salience_threshold
        sorted_active = torch.cumprod(sorted_above.float(), dim=-1).bool()

        active = torch.zeros_like(sorted_active)
        active.scatter_(-1, sort_idx, sorted_active)
        return active

    # ------------------------------------------------------------------
    def _fock_layer_step(
        self,
        h: torch.Tensor,
        h_prev: torch.Tensor,
        r: torch.Tensor,
        salience: torch.Tensor,
        m_b: torch.Tensor,
        gamma: torch.Tensor,
        dt: float,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One Fock-augmented multi-xi PARF layer step.

        Dispatches to v1 or v2 creation protocol based on cfg.fock_version.
        The inner dynamics call super()._layer_step which is the multi-xi
        version (K-EMA ξ + widened V_θ + gathered V_φ).

        When ``cfg.prefix_causal_registers`` is True (v2 only), the register
        state carried across layers is PER POSITION — ``r`` is (B, Tr, M, d)
        and ``salience`` (B, Tr, M) with Tr in {1, T} — so the register bank
        consumed at position t is built exclusively from tokens 1…t.  In
        this mode registers do NOT join the extended Verlet state: in the
        legacy step tokens never received force from register rows anyway
        (strict lower-triangular pair mask + detached h_src), so the token
        dynamics are unchanged; what is removed is the registers' own
        full-window evolution — the cross-layer leak channel identified in
        Fock-PARFLM_Causal_Leak_Audit_Results.md.
        """
        cfg = self.cfg
        B, T, d = h.shape
        M = cfg.n_registers
        decay = cfg.register_salience_decay
        prefix_causal = (
            cfg.fock_version == "v2"
            and getattr(cfg, "prefix_causal_registers", False)
        )

        # First step of the walk: layer 0 in the trained walk; under a
        # variable-step walk, step 0 (layer 0 may also take steps 1, 2, ...).
        # Outside the loop (a checkpoint recompute) _stack_j is None and the
        # test is layer 0, as before.
        _first = layer_idx == 0 if self._stack_j is None else self._stack_j == 0
        # Inside a per-layer flow only its first substep is the walk's first step.
        _first = _first and not self._substep_j
        if _first and self.training and getattr(cfg, "register_repulsion", False):
            self._repulsion_terms = []
        _record = self._in_stack_forward
        if _first and _record:
            # CB readings and gate terms are per forward pass; reset here, not
            # in the reverse-channel branch, which a layer with no active
            # registers skips.
            self.cb_stats = []
            if self.training:
                self._fock_gate_terms = []

        # --- Creation ---
        alpha_max = None
        if cfg.fock_version == "v1":
            h_mean = h.mean(dim=1)
            g_create = self.creation_gates[layer_idx](h_mean)
            salience = salience * decay + g_create * (1.0 - decay)
            r_causal = None
        elif (prefix_causal and not self.training and self.reverse_ch is None
              and getattr(cfg, "skip_unread_registers", False)):
            # Inference-only switch (2026-11-17, cfg.skip_unread_registers, unset = off). With no reverse
            # channel nothing reads the registers (the token step never receives r; the repulsion term is
            # training-only), so their creation and blending are skipped. The logits are unchanged; only
            # register diagnostics are lost. Check: debug/verify_inference_chunking.py.
            r_causal = None
        elif prefix_causal:
            # Diagonal creation queries: token t is scored by the register
            # bank as of position t; constant-shift cumulative softmax makes
            # the readout bit-exactly prefix-causal.
            readout, alpha_max = self.creation_gate_qkv.forward_prefix(h, r)
            blend = salience.unsqueeze(-1)                     # (B, Tr, M, 1)
            r = blend * r + (1.0 - blend) * readout            # (B, T, M, d)
            salience = salience * decay + alpha_max * (1.0 - decay)  # (B,T,M)
            r_causal = None
        else:
            r_new_content, r_causal, alpha_max = self.creation_gate_qkv(h, r)
            blend = salience.unsqueeze(-1)
            r = blend * r + (1.0 - blend) * r_new_content
            salience = salience * decay + alpha_max * (1.0 - decay)

        # --- Active mask ---
        active = self._active_mask(salience)  # (B, M) or (B, T, M)

        if prefix_causal:
            # --- Token dynamics only (registers not concatenated) ---
            # _layer_step_ex also returns what the next layer should use as
            # h_prev: the incoming h under Verlet, or the encoded outgoing
            # velocity under the BAOAB/CfC integrators.
            h_new, h_prev_out = super()._layer_step_ex(
                h, h_prev, m_b, gamma, dt, layer_idx=layer_idx,
            )
            r_new = r
        else:
            active_float = active.float().unsqueeze(-1)
            r_gated = r * active_float

            # --- Extend state ---
            h_ext = torch.cat([h, r_gated], dim=1)
            h_prev_ext = torch.cat([h_prev, r_gated], dim=1)

            if isinstance(m_b, torch.Tensor) and m_b.dim() >= 2:
                m_reg = self.m_global.expand(B, M, 1)
                m_ext = torch.cat([m_b, m_reg], dim=1)
            else:
                m_ext = m_b

            # --- Multi-xi PARF dynamics on extended state ---
            h_ext_new, h_prev_ext_out = super()._layer_step_ex(
                h_ext, h_prev_ext, m_ext, gamma, dt, layer_idx=layer_idx,
            )

            # --- Split back ---
            h_new = h_ext_new[:, :T, :]
            r_new = h_ext_new[:, T:, :]
            h_prev_out = h_prev_ext_out[:, :T, :]
            r_new = torch.where(active_float.bool(), r_new, r)

        # --- Register repulsion (B4): differentiable anti-collapse penalty on
        #     the dynamic active register states (mirrors the reg_cos_sim probe).
        #     Loss-only term — never enters the forward logits, so the
        #     last-position (full-prefix) bank is causally fine here.
        if self.training and getattr(cfg, "register_repulsion", False):
            if prefix_causal:
                self._repulsion_terms.append(
                    self._dynamic_repulsion(r_new[:, -1], active[:, -1])
                )
            else:
                self._repulsion_terms.append(
                    self._dynamic_repulsion(r_new, active)
                )

        # --- Reverse channel (v2 only) ---
        _cap_qforce_ratio = 0.0
        _cap_rev_scale = 0.0
        if (
            cfg.fock_version == "v2"
            and self.reverse_ch is not None
            and active.any()
        ):
            # Use position-dependent causal register content so that
            # the force on token t only reflects tokens 1…t (no leak).
            # prefix_causal mode: r_new IS the per-position causal state
            # and `active` the per-position mask.
            if prefix_causal:
                r_rev = r_new
            else:
                r_rev = r_causal if r_causal is not None else r_new
            Q_force = self.reverse_ch(h_new, r_rev, active)
            # Per-layer gate (shape (L,)) indexes by layer; global gate (shape
            # (1,)) is shared.  Selecting a 0-dim slice keeps the increment
            # broadcast and the _cap_rev_scale readout identical for both.
            rev_raw = (
                self.reverse_channel_scale[layer_idx]
                if self.reverse_channel_scale.numel() > 1
                else self.reverse_channel_scale
            )
            scale = torch.tanh(rev_raw)
            if cfg.reverse_channel_warmup_steps > 0:
                # Linear gate warmup: open the non-conservative force only as
                # the conservative backbone settles, avoiding the early-training
                # regime where it fires at random and fights V_theta/V_phi.
                warm = (
                    self.reverse_warmup_step.float()
                    / float(cfg.reverse_channel_warmup_steps)
                ).clamp(max=1.0)
                scale = scale * warm
            increment = (dt * dt / m_b) * scale * Q_force
            _cb_gate = getattr(cfg, "fock_gate", False)
            _cb_budget = getattr(cfg, "fock_budget", None)
            if _cb_gate or _cb_budget is not None or self._fock_capture is not None:
                # The conservative step this layer took, before the increment.
                d_cons = h_new - h
            g = None
            if _cb_gate:
                if getattr(cfg, "fock_gate_pin", False):
                    g = torch.ones_like(increment[..., :1])
                else:
                    z = (torch.cat([h_new, Q_force], dim=-1)
                         @ self.fock_gate_w[layer_idx]
                         + self.fock_gate_b[layer_idx]).unsqueeze(-1)
                    g = (1.2 * torch.sigmoid(z) - 0.1).clamp(0.0, 1.0)
                if self.training and _record:
                    self._fock_gate_terms.append(g.mean())
                increment = increment * g
            if _cb_budget is not None:
                n_c = d_cons.norm(dim=-1, keepdim=True)
                n_i = increment.norm(dim=-1, keepdim=True)
                cap = (float(_cb_budget) * n_c / n_i.clamp(min=1e-12)).clamp(max=1.0)
                increment = increment * cap.detach()
            if _record and (_cb_gate or _cb_budget is not None
                            or self._fock_capture is not None):
                with torch.no_grad():
                    eta = (increment.norm(dim=-1)
                           / d_cons.norm(dim=-1).clamp(min=1e-12))
                    self.cb_stats.append({
                        "layer": layer_idx,
                        "eta": float(eta.mean()),
                        "eta_p90": float(eta.float().flatten().quantile(0.9)),
                        "eta_max": float(eta.max()),
                        "gate_mean": float(g.mean()) if g is not None else 1.0,
                        "gate_zero": float((g == 0).float().mean())
                                     if g is not None else 0.0,
                    })
            if self._fock_capture is not None:
                with torch.no_grad():
                    h_rms = h_new.pow(2).mean().sqrt().clamp(min=1e-8)
                    _cap_qforce_ratio = float(
                        increment.pow(2).mean().sqrt() / h_rms
                    )
                    _cap_rev_scale = float(scale.reshape(-1)[0])
            h_new = h_new + increment
            if self._projects_after_step(layer_idx):
                h_new = self._project(h_new)

        # --- Destruction ---
        g_destroy = self.destruction_gates[layer_idx](r_new)  # (B,M) | (B,T,M)
        salience = salience * (1.0 - g_destroy * active.float())

        if self._fock_capture is not None:
            if prefix_causal:
                # Report the last-position (full-prefix) slice, which matches
                # the legacy global-state semantics.
                self._fock_capture.append(
                    self._fock_layer_stats(
                        layer_idx, r_new[:, -1], active[:, -1],
                        salience[:, -1], g_destroy[:, -1],
                        alpha_max[:, -1] if alpha_max is not None else None,
                        _cap_qforce_ratio, _cap_rev_scale,
                    )
                )
            else:
                self._fock_capture.append(
                    self._fock_layer_stats(
                        layer_idx, r_new, active, salience, g_destroy,
                        alpha_max, _cap_qforce_ratio, _cap_rev_scale,
                    )
                )

        # h_prev_out is the incoming h under Verlet (unchanged behaviour) or
        # the velocity-encoding h_new - dt*v_new under BAOAB/CfC.  Any later
        # increment to h_new (the reverse channel) is therefore absorbed as
        # the velocity change that force would produce, under either
        # integrator.
        return h_new, h_prev_out, r_new, salience

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _fock_layer_stats(
        self,
        layer_idx: int,
        r_new: torch.Tensor,
        active: torch.Tensor,
        salience: torch.Tensor,
        g_destroy: torch.Tensor,
        alpha_max: Optional[torch.Tensor],
        qforce_ratio: float,
        rev_scale: float,
    ) -> dict:
        """Snapshot per-layer Fock health scalars for the diagnostic probe.

        All quantities are cheap reductions over the batch; only called when
        ``self._fock_capture`` is not None (i.e. during a diagnostic forward).
        """
        active_f = active.float()
        active_frac = float(active_f.mean())

        # Register content diversity: mean pairwise cosine similarity among the
        # ACTIVE registers.  ~1.0 => registers have collapsed to one direction
        # (wasted capacity); ~0.0 => a diverse, well-used register bank.
        r_norm = F.normalize(r_new, dim=-1)                 # (B, M, d)
        gram = torch.bmm(r_norm, r_norm.transpose(1, 2))    # (B, M, M)
        M = gram.shape[-1]
        eye = torch.eye(M, device=gram.device).bool()
        pair_mask = active.unsqueeze(2) & active.unsqueeze(1) & ~eye  # (B,M,M)
        n_pairs = pair_mask.float().sum().clamp(min=1.0)
        reg_diversity = float((gram * pair_mask.float()).sum() / n_pairs)

        stats = {
            "layer": layer_idx,
            "active_frac": active_frac,
            "salience_mean": float(salience.mean()),
            "salience_std": float(salience.std()),
            "reg_cos_sim": reg_diversity,
            "destroy_mean": float((g_destroy * active_f).sum()
                                  / active_f.sum().clamp(min=1.0)),
            "qforce_ratio": qforce_ratio,
            "rev_scale": rev_scale,
        }
        if alpha_max is not None:
            stats["create_alpha_max"] = float(alpha_max.mean())
        if self.creation_gate_qkv is not None:
            stats["create_entropy"] = self.creation_gate_qkv.last_entropy
        if self.reverse_ch is not None:
            stats["rev_entropy"] = self.reverse_ch.last_entropy
            stats["rev_alpha_max"] = self.reverse_ch.last_alpha_max
        return stats

    # ------------------------------------------------------------------
    def _stack_forward(
        self,
        h0: torch.Tensor,
        x: torch.Tensor,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """Walk L Fock multi-xi layers with register lifecycle.

        Supports Level-2 per-layer gradient checkpointing when
        cfg.use_layer_checkpoint is True.
        """
        cfg = self.cfg
        B, T, d = h0.shape
        gamma, dt = self.gamma, cfg.dt
        m_b = self.compute_mass(x)

        # Advance the reverse-channel warmup once per training forward pass
        # (kept outside the per-layer checkpoint so it counts forwards, not
        # recomputations).
        if (
            self.training
            and self.reverse_channel_scale is not None
            and cfg.reverse_channel_warmup_steps > 0
        ):
            self.reverse_warmup_step += 1

        r, salience = self._init_registers(B, h0.device)
        self._ps_begin()        # Stage 0'': an empty particle store for this pass

        # Per-layer flow inference mode (cfg.substeps_per_layer, protocol
        # SS5.19): k substeps of dt/k per layer; see MultiXiPARFLMConfig.
        k_sub = getattr(cfg, "substeps_per_layer", 1)
        k_sub = 1 if k_sub is None else int(k_sub)
        if k_sub != 1:
            if k_sub < 1:
                raise ValueError(f"substeps_per_layer must be >= 1, got {k_sub}")
            if getattr(self, "pstore_mu", None) is not None:
                raise NotImplementedError("substeps_per_layer > 1 with a particle store: not defined yet")
            if self.training:
                raise RuntimeError("substeps_per_layer > 1 is an inference mode; call model.eval()")
            if self.reverse_ch is not None or getattr(cfg, "integrator", "verlet") != "baoab_cfc_lowrank":
                raise ValueError("substeps_per_layer > 1 is defined for integrator='baoab_cfc_lowrank' "
                                 "with no reverse channel (the per-layer flow of protocol SS5.19)")

        # Variable-step walk (self.stack_steps, SR4a): N steps of L*dt/N, layer
        # min(j*L // N, L-1) at step j. N = L is the trained walk, unchanged.
        n_walk = cfg.L if self.stack_steps is None else int(self.stack_steps)
        if n_walk != cfg.L:
            if n_walk < 1:
                raise ValueError(f"stack_steps must be >= 1, got {n_walk}")
            if k_sub != 1:
                raise ValueError("stack_steps and substeps_per_layer > 1 are separate modes: set one")
            if getattr(self, "pstore_mu", None) is not None:
                raise NotImplementedError("stack_steps with a particle store: not defined yet")
            dt = cfg.dt * cfg.L / n_walk

        # Targeted per-layer substeps (self.layer_substeps, 2026-12-08): the listed layers run the
        # per-layer flow at k substeps, the others their trained step; allowed in training.
        ls = self.layer_substeps
        if ls:
            if k_sub != 1 or n_walk != cfg.L:
                raise ValueError("layer_substeps, substeps_per_layer > 1 and stack_steps are separate modes: set one")
            if getattr(self, "pstore_mu", None) is not None:
                raise NotImplementedError("layer_substeps with a particle store: not defined yet")
            if self.reverse_ch is not None or getattr(cfg, "integrator", "verlet") != "baoab_cfc_lowrank":
                raise ValueError("layer_substeps is defined for integrator='baoab_cfc_lowrank' "
                                 "with no reverse channel (the per-layer flow of protocol SS5.19)")
            if not all(0 <= int(l_) < cfg.L and int(k_) >= 1 for l_, k_ in ls.items()):
                raise ValueError(f"layer_substeps: layers in 0..{cfg.L - 1}, counts >= 1; got {ls}")

        # Depth-knob walk (self.depth_walk, 2026-12-10): a plan of (layer, dt, depth position) per
        # step; None runs the loop below as before.
        plan = self._depth_walk_plan(k_sub, n_walk, ls)
        if plan is not None:
            n_walk = len(plan)
            self._kinetic_terms = []
        _kinetic = plan is not None and self.depth_walk_kinetic

        h = h0
        h_prev = h0
        # The velocity is carried as h_prev = h - dt v and decoded with each step's own dt
        # (cfc_baoab.encode_velocity / decode_velocity). Where the step length changes between
        # consecutive steps (the depth-knob walk after layer 0), h_prev is re-encoded for the new
        # length so that the velocity passes unchanged, as split_stack does (2026-12-12).
        dt_last: Optional[float] = None

        traj: Optional[List[torch.Tensor]] = None
        if return_trajectory:
            traj = [h.detach().cpu()]

        # CB readings / gate terms record only inside this loop (see
        # _in_stack_forward in __init__); recomputes in backward do not.
        self._in_stack_forward = True
        try:
            for j_walk in range(n_walk):
                if plan is None:
                    ell = j_walk if n_walk == cfg.L else min((j_walk * cfg.L) // n_walk, cfg.L - 1)
                    dt_j, pos_j = dt, None
                else:
                    ell, dt_j, pos_j = plan[j_walk]
                if self.reencode_velocity and dt_last is not None and dt_j != dt_last:
                    h_prev = h - (h - h_prev) * (dt_j / dt_last)
                dt_last = dt_j
                self._stack_j = j_walk
                if getattr(cfg, "first_order_memoryless", False):
                    h_prev = h                   # FO-a: v <- 0 at the layer boundary
                # Gate on grad-tracking, not train/eval mode: evaluate() runs
                # this forward inside torch.enable_grad() (the PARF/SARF force
                # needs autograd.grad at every layer regardless of train/eval),
                # so gating on self.training silently disables checkpointing
                # during evaluation.
                k_ell = int(ls.get(ell, 1)) if ls else 1
                if k_sub != 1:
                    # No layer checkpointing here (inference only). The
                    # per-layer context lives in self._flow_ctx for the
                    # layer's k substeps; registers evolve per substep.
                    self._flow_ctx = {}
                    try:
                        for j in range(k_sub):
                            self._flow_ctx["project"] = j == k_sub - 1
                            h_new, h_prev_out, r, salience = self._fock_layer_step(
                                h, h_prev, r, salience, m_b, gamma, dt / k_sub, layer_idx=ell,
                            )
                            if j < k_sub - 1:
                                h, h_prev = h_new, h_prev_out
                    finally:
                        self._flow_ctx = None
                elif k_ell != 1:
                    # Targeted per-layer flow (layer_substeps); checkpointed as one segment when
                    # layer checkpointing is on.
                    if cfg.use_layer_checkpoint and torch.is_grad_enabled():
                        def _ckpt_flow(
                            _h, _h_prev, _r, _sal, _m_b, _gamma,
                            _dt=dt, _ell=ell, _k=k_ell,
                        ):
                            return self._flow_layer(_h, _h_prev, _r, _sal, _m_b, _gamma, _dt, _ell, _k)

                        h_new, h_prev_out, r, salience = torch.utils.checkpoint.checkpoint(
                            _ckpt_flow, h, h_prev, r, salience, m_b, gamma, use_reentrant=False,
                        )
                    else:
                        h_new, h_prev_out, r, salience = self._flow_layer(
                            h, h_prev, r, salience, m_b, gamma, dt, ell, k_ell,
                        )
                elif cfg.use_layer_checkpoint and torch.is_grad_enabled():
                    # The depth position travels in the closure, so the recompute in backward
                    # takes the same depth code as the forward.
                    def _ckpt_step(
                        _h, _h_prev, _r, _sal, _m_b, _gamma,
                        _dt=dt_j, _ell=ell, _pos=pos_j,
                    ):
                        _kw = {} if _pos is None else {"depth_pos": _pos}
                        h_n, h_p, r_n, s_n = self._fock_layer_step(
                            _h, _h_prev, _r, _sal, _m_b, _gamma, _dt, _ell, **_kw,
                        )
                        return h_n, h_p, r_n, s_n

                    h_new, h_prev_out, r, salience = (
                        torch.utils.checkpoint.checkpoint(
                            _ckpt_step,
                            h, h_prev, r, salience, m_b, gamma,
                            use_reentrant=False,
                        )
                    )
                else:
                    _kw = {} if pos_j is None else {"depth_pos": pos_j}
                    h_new, h_prev_out, r, salience = self._fock_layer_step(
                        h, h_prev, r, salience, m_b, gamma, dt_j, layer_idx=ell, **_kw,
                    )

                if _kinetic and j_walk > 0:
                    # The step's kinetic term |dh|^2 / (d tau), tau = dt_j / cfg.dt (layer units), in
                    # float32, averaged over tokens.
                    _dh = h_new.float() - h.float()
                    self._kinetic_terms.append(
                        _dh.pow(2).sum(-1).mean() / (d * (dt_j / cfg.dt)))

                h_prev = h_prev_out
                h = h_new
                if traj is not None:
                    traj.append(h.detach().cpu())

        finally:
            self._in_stack_forward = False
            self._stack_j = None
            if plan is not None:
                # Leave V_theta on the last layer's own code, as the trained walk does, for what
                # reads it after the stack (the V regulariser, diagnostics).
                self.V_theta.set_active_layer(cfg.L - 1)

        return h, traj

    def _depth_walk_plan(self, k_sub, n_walk, ls):
        """The depth-knob walk's steps as (layer, dt, depth position), or None when depth_walk is off.
        See depth_walk in __init__. The other walk modes must be off; the arm must be the plain one."""
        if self.depth_walk is None:
            return None
        cfg = self.cfg
        n = int(self.depth_walk)
        if n < 1:
            raise ValueError(f"depth_walk must be >= 1, got {n}")
        if k_sub != 1 or n_walk != cfg.L or ls:
            raise ValueError("depth_walk, stack_steps, layer_substeps and substeps_per_layer are separate modes: set one")
        if getattr(self, "pstore_mu", None) is not None:
            raise NotImplementedError("depth_walk with a particle store: not defined yet")
        if self.reverse_ch is not None or getattr(cfg, "integrator", "verlet") != "baoab_cfc_lowrank":
            raise ValueError("depth_walk is defined for integrator='baoab_cfc_lowrank' with no reverse channel")
        if getattr(cfg, "first_order_memoryless", False) or getattr(cfg, "well_reach_rho", None) is not None:
            raise ValueError("depth_walk: not defined with FO-a or the well-reach term")
        if not (hasattr(self.V_theta, "set_active_position") and getattr(self, "_depth_routing_installed", False)):
            raise ValueError("depth_walk needs V_theta's depth code routed by install_aniso_depth_routing")
        if (any(self._projects_after_step(l) for l in range(1, cfg.L))
                or not getattr(cfg, "ln_readout", False) or cfg.L < 2):
            raise ValueError("depth_walk is defined for the plain arm: the projection after layer 0 only "
                             "(ln_after_step_layers=(0,) or none) and the read-out LayerNorm (ln_readout)")
        span = cfg.L - 1
        plan = [(0, cfg.dt, None)]
        if n == span:
            return plan + [(l, cfg.dt, None) for l in range(1, cfg.L)]       # the trained walk
        tau = span / n
        dt_n = cfg.dt * span / n
        for i in range(n):
            t_mid = 1.0 + (i + 0.5) * tau
            plan.append((min(int(t_mid), cfg.L - 1), dt_n, min(max(t_mid - 0.5, 1.0), float(span))))
        return plan

    def pop_kinetic_energy(self) -> torch.Tensor:
        """The depth-knob walk's kinetic energy, sum over its steps after layer 0 of
        mean_tokens |dh|^2 / (d tau) (see depth_walk_kinetic); zero when nothing was recorded.
        Clears the record."""
        terms, self._kinetic_terms = self._kinetic_terms, []
        if not terms:
            return torch.zeros((), device=self.E.weight.device)
        return torch.stack(terms).sum()

    def _flow_layer(self, h, h_prev, r, salience, m_b, gamma, dt, layer_idx, k):
        """Layer layer_idx's share dt as the per-layer flow at k substeps of dt/k (layer_substeps):
        the context and V_theta's quadratic from the first substep (self._flow_ctx), the kick at the
        real force at every substep, registers evolving per substep, and the LayerNorm projection at
        the last substep only. The same loop as the substeps_per_layer branch of _stack_forward,
        plus self._substep_j so that the per-forward resets fire once."""
        if self.reencode_velocity and k != 1:
            h_prev = h - (h - h_prev) / k                      # dt -> dt/k (see _stack_forward)
        self._flow_ctx = {}
        try:
            for j in range(k):
                self._substep_j = j
                self._flow_ctx["project"] = j == k - 1
                h_new, h_prev_out, r, salience = self._fock_layer_step(
                    h, h_prev, r, salience, m_b, gamma, dt / k, layer_idx=layer_idx,
                )
                if j < k - 1:
                    h, h_prev = h_new, h_prev_out
        finally:
            self._flow_ctx = None
            self._substep_j = None
        if self.reencode_velocity and k != 1:
            h_prev_out = h_new - (h_new - h_prev_out) * k      # dt/k -> dt
        return h_new, h_prev_out, r, salience

    # ------------------------------------------------------------------
    @torch.no_grad()
    def fock_diagnostics(self) -> dict:
        """Return a dict of Fock-specific diagnostic scalars for logging."""
        diag: dict = {}
        cfg = self._fock_cfg
        if cfg.fock_version == "v2" and self.creation_gate_qkv is not None:
            log_tau = self.creation_gate_qkv.log_tau
            if log_tau is not None:
                tau_vals = log_tau.exp().clamp(min=1e-4)
                if tau_vals.dim() == 0:
                    diag["fock_tau_create"] = tau_vals.item()
                else:
                    diag["fock_tau_create_mean"] = tau_vals.mean().item()
                    diag["fock_tau_create_min"] = tau_vals.min().item()
                    diag["fock_tau_create_max"] = tau_vals.max().item()
        if cfg.fock_version == "v2" and self.reverse_channel_scale is not None:
            diag["fock_rev_scale"] = torch.tanh(
                self.reverse_channel_scale
            ).mean().item()
            if cfg.reverse_channel_warmup_steps > 0:
                diag["fock_rev_warmup"] = min(
                    1.0,
                    float(self.reverse_warmup_step)
                    / float(cfg.reverse_channel_warmup_steps),
                )
            rc = self.reverse_ch
            if rc is not None and getattr(rc, "logit_scale", None) is not None:
                diag["fock_rev_logit_scale"] = (
                    rc.logit_scale.exp().clamp(max=rc.logit_scale_max).item()
                )
        return diag

    # ------------------------------------------------------------------
    def set_fock_capture(self, enabled: bool) -> None:
        """Toggle per-layer Fock health capture on the model and sub-modules.

        When enabled, the next forward pass records one stats dict per layer
        into ``self._fock_capture`` (cleared here on each enable).  Keep it on
        for a single eval forward, then read ``fock_component_report()`` and
        turn it off — it adds a small amount of work and memory per layer.
        """
        self._fock_capture = [] if enabled else None
        for mod in (self.creation_gate_qkv, self.reverse_ch):
            if mod is not None:
                mod.capture_stats = enabled

    # ------------------------------------------------------------------
    def fock_component_report(self, reset: bool = True) -> dict:
        """Aggregate captured per-layer stats into a component-health report.

        Returns a dict with:
          - ``per_layer``: list of the raw per-layer stat dicts.
          - ``summary``:   mean of each scalar across layers, plus derived
                           health flags that point at the weakest link.

        Run a diagnostic forward with ``set_fock_capture(True)`` first.
        """
        cap = self._fock_capture or []
        report: dict = {"per_layer": list(cap), "summary": {}}
        if not cap:
            if reset:
                self.set_fock_capture(False)
            return report

        keys = [
            "active_frac", "salience_mean", "salience_std", "reg_cos_sim",
            "destroy_mean", "qforce_ratio", "rev_scale", "create_alpha_max",
            "create_entropy", "rev_entropy", "rev_alpha_max",
        ]
        summ = {}
        for k in keys:
            vals = [d[k] for d in cap if d.get(k) is not None]
            if vals:
                summ[k] = sum(vals) / len(vals)
        report["summary"] = summ

        # Derived, decision-oriented health flags (heuristic thresholds).
        import math as _m
        flags = []
        M = self.cfg.n_registers
        T_hint = getattr(self.cfg, "max_len", None)
        if summ.get("reg_cos_sim", 0.0) > 0.6:
            flags.append(
                f"register bank COLLAPSING (cos_sim={summ['reg_cos_sim']:.2f}"
                f" > 0.6): registers are redundant -> B2 per-register keys /"
                f" B3 orthogonal init / stronger repulsion may add capacity"
            )
        if summ.get("active_frac", 1.0) < 1.5 / max(M, 1):
            flags.append(
                f"register UTILISATION low (active_frac={summ['active_frac']:.2f}"
                f", ~{summ['active_frac']*M:.1f}/{M} active): most of the pool"
                f" is idle -> raise salience_threshold headroom / rebalance"
                f" creation vs destruction, or M is oversized"
            )
        if summ.get("create_entropy") is not None and T_hint:
            frac = summ["create_entropy"] / _m.log(max(T_hint, 2))
            if frac > 0.85:
                flags.append(
                    f"creation attention near-UNIFORM (entropy"
                    f"={summ['create_entropy']:.2f}, {frac*100:.0f}% of max):"
                    f" registers aren't selecting tokens -> lower tau_create /"
                    f" per-register tau (B1) may sharpen routing"
                )
            elif frac < 0.15:
                flags.append(
                    f"creation attention near-DEGENERATE (entropy"
                    f"={summ['create_entropy']:.2f}, {frac*100:.0f}% of max):"
                    f" each register locks to ~1 token -> temperature may have"
                    f" collapsed; raise tau_create floor"
                )
        if summ.get("rev_scale") is not None and abs(summ["rev_scale"]) < 1e-3:
            flags.append(
                f"reverse channel effectively OFF (|scale|"
                f"={abs(summ['rev_scale']):.1e}): the non-conservative force is"
                f" not being used -> either it has no headroom here, or warmup"
                f" is still ramping / gate init needs help"
            )
        if summ.get("qforce_ratio") is not None and summ["qforce_ratio"] > 0.5:
            flags.append(
                f"reverse force DOMINATES token update (qforce_ratio"
                f"={summ['qforce_ratio']:.2f}): the exchange force is large vs"
                f" the conservative step -> watch for instability / tighten gate"
            )
        if summ.get("destroy_mean") is not None and summ["destroy_mean"] > 0.5:
            flags.append(
                f"destruction AGGRESSIVE (destroy_mean="
                f"{summ['destroy_mean']:.2f}): registers are annihilated fast,"
                f" shortening cross-layer memory -> lower destruction or raise"
                f" salience decay lambda for longer-lived memory"
            )
        report["flags"] = flags

        if reset:
            self.set_fock_capture(False)
        return report

    # ------------------------------------------------------------------
    def _dynamic_repulsion(
        self, r_new: torch.Tensor, active: torch.Tensor,
    ) -> torch.Tensor:
        """Per-layer repulsion penalty on the ACTIVE dynamic register states.

        Mirrors the ``reg_cos_sim`` diagnostic (mean pairwise cosine among
        active registers) but differentiable, so its gradient pushes the
        evolved register content apart.  ``gram`` penalises the mean squared
        off-diagonal cosine; ``coulomb`` applies a short-range 1/(1-cos) force.
        """
        cfg = self._fock_cfg
        coeff = getattr(cfg, "register_repulsion_coeff", 0.0)
        r = F.normalize(r_new, dim=-1)                     # (B, M, d)
        gram = torch.bmm(r, r.transpose(1, 2))            # (B, M, M)
        M = gram.shape[-1]
        eye = torch.eye(M, dtype=torch.bool, device=gram.device)
        pair = (active.unsqueeze(2) & active.unsqueeze(1)) & ~eye  # (B, M, M)
        pmask = pair.to(gram.dtype)
        n = pmask.sum().clamp(min=1.0)
        if getattr(cfg, "register_repulsion_kind", "gram") == "coulomb":
            cos = (gram * pmask).clamp(-0.999, 0.999)
            penalty = ((1.0 / (1.0 - cos + 1e-3)) * pmask).sum() / n
        else:  # "gram": mean squared off-diagonal cosine
            penalty = (gram.pow(2) * pmask).sum() / n
        return coeff * penalty

    # ------------------------------------------------------------------
    def pop_repulsion_loss(self) -> torch.Tensor:
        """Drain the accumulated per-layer repulsion terms into one scalar.

        Call once immediately after a training forward and before backward()
        (the terms hold live graph references).  Returns the mean penalty over
        layers, or a zero scalar when disabled / no active registers.  Keeping
        this out of ``forward`` guarantees the term never enters the eval PPL.
        """
        terms, self._repulsion_terms = self._repulsion_terms, []
        if not terms:
            return self.register_embed.new_zeros(())
        return torch.stack(terms).mean()

    def pop_fock_gate_mean(self) -> torch.Tensor:
        """Drain the CB3 gate's per-layer means into one scalar (the L1 term).

        Call once after a training forward and before backward(), like
        pop_repulsion_loss().  Zero when the gate is off or no layer had
        active registers.  The penalty weight is applied by the caller.
        """
        terms, self._fock_gate_terms = self._fock_gate_terms, []
        if not terms:
            return self.register_embed.new_zeros(())
        return torch.stack(terms).mean()

    # ------------------------------------------------------------------
    def get_register_overhead(self) -> int:
        """Count parameters specific to the Fock augmentation."""
        overhead = self.register_embed.numel()
        for gate in self.creation_gates:
            overhead += sum(p.numel() for p in gate.parameters())
        for gate in self.destruction_gates:
            overhead += sum(p.numel() for p in gate.parameters())
        if self.creation_gate_qkv is not None:
            overhead += sum(
                p.numel() for p in self.creation_gate_qkv.parameters()
            )
        if self.reverse_ch is not None:
            overhead += sum(p.numel() for p in self.reverse_ch.parameters())
        if self.reverse_channel_scale is not None:
            overhead += self.reverse_channel_scale.numel()
        return overhead


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
def _smoke():
    """Minimal forward+backward for v1 and v2 across checkpoint/gathered modes."""
    for version in ("v1", "v2"):
        for layer_ckpt in (False, True):
            for gathered in (False, True):
              for prefix_causal in ((False,) if version == "v1" else (False, True)):
                tag_parts = [version]
                if layer_ckpt:
                    tag_parts.append("lc")
                if gathered:
                    tag_parts.append("gv")
                if prefix_causal:
                    tag_parts.append("pc")
                tag = "+".join(tag_parts) or version

                cfg = FockMultiXiPARFConfig(
                    vocab_size=257, d=16, max_len=64, L=4,
                    v_hidden=32, v_depth=2,
                    v_phi_d_type=4, v_phi_d_angle=2,
                    v_phi_phi_hidden=8, v_phi_theta_hidden=8,
                    v_phi_mlp_hidden=16,
                    mass_mode="global",
                    top_k=4,
                    score_head_hidden=8,
                    xi_channels=4,
                    xi_alpha_inits=[0.0, 0.5, 0.9, 0.99],
                    xi_learnable=True,
                    use_layer_checkpoint=layer_ckpt,
                    use_gathered_v_phi=gathered,
                    # Fock
                    fock_version=version,
                    n_registers=8,
                    creation_gate_hidden=16,
                    stack_discipline=True,
                    register_salience_decay=(
                        0.9 if version == "v1" else 0.5
                    ),
                    register_salience_threshold=(
                        0.1 if version == "v1" else 0.005
                    ),
                    # v2-only
                    d_k=16,
                    destruction_gate_hidden=16,
                    reverse_channel=(version == "v2"),
                    prefix_causal_registers=prefix_causal,
                )
                torch.manual_seed(0)
                net = FockMultiXiPARFLM(cfg)
                total = sum(p.numel() for p in net.parameters())
                fock_oh = net.get_register_overhead()
                alpha_str = ", ".join(
                    f"{a:.3f}" for a in net.xi_alpha_values()
                )
                print(
                    f"[fock-multixi-smoke/{tag}] "
                    f"params={total:,}  fock_oh={fock_oh:,} "
                    f"({100*fock_oh/total:.1f}%)  "
                    f"K={cfg.xi_channels} α=[{alpha_str}]  "
                    f"M={cfg.n_registers}"
                )

                x = torch.randint(0, cfg.vocab_size, (2, 12))
                y = torch.randint(0, cfg.vocab_size, (2, 12))

                net.train()
                logits, loss = net(x, targets=y)
                print(
                    f"[fock-multixi-smoke/{tag}] "
                    f"forward: logits {tuple(logits.shape)} "
                    f"loss {loss.item():.4f}"
                )
                loss.backward()

                alpha_grad = net.xi_module.raw_alpha.grad
                assert alpha_grad is not None, "raw_alpha got no gradient"
                print(
                    f"[fock-multixi-smoke/{tag}] "
                    f"raw_α grad norm: {alpha_grad.norm().item():.3e}  "
                    f"backward OK."
                )
                net.zero_grad()

    print("\n✓ All Fock Multi-Xi smoke tests passed.")


if __name__ == "__main__":
    _smoke()
