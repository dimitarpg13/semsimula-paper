"""
The pair force with and without its reaction: one small model, four force laws, and a forward pass that
settles every prefix apart.

Note: companion_notes/pair_reaction/01_The_Mutual_Pair_Force_Test.md

The model is the repository's small pair-force model, PARFLM (parf/model_parf.py), unchanged in its
parameters. Each layer is one damped velocity-Verlet step under

    U_t = V_theta(xi_t, h_t) + sum_{s<t} V_phi(h_t, h_s),

xi_t being the causal mean of the states h_1..h_t. This class adds a switch on how the force is taken from
the pair term, and a second forward pass.

Force laws (pair_mode)
----------------------
  none             no pair term.
  oneway_detached  the force on token t is minus the gradient of U_t in h_t with the sources h_s held fixed,
                   and the sources are cut from the loss gradient as well. PARFLM as shipped (the causal
                   reduction, written with one detach).
  oneway_live      the same force (the same forward values), but the loss gradient also reaches the sources:
                   earlier states are trained to be good sources. The large models train this way.
  mutual           the force on every token is minus the gradient of ONE joint pair energy

                       E(h_1..h_p) = sum_{s<t<=p} V_phi(h_t, h_s)

                   so token s also feels the reaction -grad_{h_s} V_phi(h_t, h_s) of every later token t of
                   the same prefix. No new parameter: the reaction is fixed by the potential.

The split is made with graph nodes, not with detach. The step evaluates V_theta(xi, a) and V_phi(a, b) on a
node a = h.clone() and differentiates in a. Whatever enters through another node (the sources b, the context
xi) is held fixed by that derivative yet stays in the graph, so the loss gradient passes through it.
  oneway_detached  b = h.detach()
  oneway_live      b = h
  mutual           b = a
The context follows the same rule: xi_live=True computes xi from h (trained context, force at fixed context),
xi_live=False from h.detach() (PARFLM as shipped).

Difference-only potential (diff_only)
-------------------------------------
As built, V_phi(h_t, h_s) = -C Theta Phi / r reads the two states through their difference in Phi and in r,
but Theta takes the two value vectors separately, so the action on t and the reaction on s are not equal and
opposite. diff_only=True holds at zero the two weight blocks of Theta that read the value vectors one by one
(theta_w_q, theta_w_s) and leaves the block that reads their difference. V_phi is then a function of
h_t - h_s alone, and under the mutual law the two forces of a pair are equal and opposite: Newton's third
law holds exactly and the pair forces of a prefix sum to zero (checks.py, K10).

Causality
---------
With a one-way force the state of token s never depends on a later token, so one pass over the whole
sequence gives every next-token prediction. With the mutual force it does, so a whole-sequence pass would
let position s see its own target. forward_prefix removes this: the prediction after token p is read from
a system that holds tokens 1..p only. Row (b, p) of the batch is sequence b with valid length p + 1; pairs
whose later token lies beyond the valid length are masked, so no state inside a prefix depends on a token
outside it. For the one-way laws forward_prefix returns the whole-sequence pass exactly (checks.py).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CA = HERE.parent
sys.path.insert(0, str(CA))
sys.path.insert(0, str(CA / 'parf'))

from model_parf import PARFConfig, PARFLM                                    # noqa: E402
from sarf_mass_variant.model_sarf_mass import causal_cumulative_mean         # noqa: E402

MODES = ('none', 'oneway_detached', 'oneway_live', 'mutual')


class PairReactionLM(PARFLM):
    """PARFLM with a switch on the pair force law (see the module docstring)."""

    def __init__(self, cfg: PARFConfig, pair_mode: str = 'oneway_detached', xi_live: bool = False,
                 diff_only: bool = False):
        super().__init__(cfg)
        if pair_mode not in MODES:
            raise ValueError(f'pair_mode must be one of {MODES}; got {pair_mode!r}')
        if cfg.use_grad_checkpoint or cfg.use_layer_checkpoint:
            raise ValueError('checkpointing is not supported here: the node split needs the plain graph')
        if not cfg.causal_force:
            raise ValueError('set the force law with pair_mode and xi_live; leave cfg.causal_force at True')
        self.pair_mode = pair_mode
        self.xi_live = bool(xi_live)
        self.diff_only = bool(diff_only)
        if self.diff_only:
            if cfg.v_phi_kind != 'structural' or cfg.theta_form != 'mlp' or cfg.v_phi_n_heads != 1 \
                    or cfg.v_phi_add_value_transport or cfg.ln_before_distance:
                raise ValueError('diff_only is defined for the plain structural V_phi with the MLP Theta')
            with torch.no_grad():
                for w in (self.V_phi.theta_w_q.weight, self.V_phi.theta_w_s.weight):
                    w.zero_()
                    w.requires_grad_(False)
        self._row_len: Optional[torch.Tensor] = None      # valid length of each row; None = every position

    # ------------------------------------------------------------------ masks
    def _active_pairs(self, R: int, T: int, device) -> torch.Tensor:
        """True where the pair (t, s) acts: s < t, and t inside the row's valid length."""
        lower = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=-1)
        if self._row_len is None:
            return lower
        inside = torch.arange(T, device=device).unsqueeze(0) < self._row_len.unsqueeze(1)      # (R, T)
        return lower.unsqueeze(0) & inside.unsqueeze(2)                                         # (R, T, T)

    def _pair_sum(self, a: torch.Tensor, b: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """sum over the active pairs of V_phi(a_t, b_s), with the per-layer scale if the model has one."""
        R, T, _ = a.shape
        P = self.V_phi(a, b).masked_fill(~self._active_pairs(R, T, a.device), 0.0)
        s_ell = self.per_layer_scale(layer_idx)
        if s_ell is not None:
            P = P * s_ell
        return P.sum()

    # ------------------------------------------------------------------ one step
    def _layer_step(self, h, h_prev, m_b, gamma, dt, layer_idx: int = 0):
        delta = h - h_prev
        if not h.requires_grad:
            h = h.requires_grad_(True)
        xi = causal_cumulative_mean(h if self.xi_live else h.detach())
        a = h.clone()                                     # the node the force differentiates
        U = self.V_theta(xi, a).sum()
        if self.pair_mode != 'none':
            if self.pair_mode == 'oneway_detached':
                b = h.detach()
            elif self.pair_mode == 'oneway_live':
                b = h
            else:                                         # mutual: both slots on the differentiated node
                b = a
            U = U + self._pair_sum(a, b, layer_idx)
        grad_U, = torch.autograd.grad(U, a, create_graph=self.training, retain_graph=self.training)
        denom = 1.0 + dt * gamma
        h_new = h + delta / denom + (dt * dt / (m_b * denom)) * (-grad_U)
        if self._projects_after_step(layer_idx):
            h_new = self._project(h_new)
        return h_new

    # ------------------------------------------------------------------ diagnostics
    def pair_forces(self, h: torch.Tensor, layer_idx: int = 0,
                    row_len: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """The two parts of the mutual pair force at the states h (R, T, d), each computed on its own.

        action    on token t: -grad_{h_t} sum_{s<t} V_phi(h_t, h_s), sources fixed (the one-way force)
        reaction  on token s: -grad_{h_s} sum_{t>s} V_phi(h_t, h_s), queries fixed
        """
        old, self._row_len = self._row_len, row_len
        try:
            with torch.enable_grad():
                q = h.detach().clone().requires_grad_(True)
                action = -torch.autograd.grad(self._pair_sum(q, h.detach(), layer_idx), q)[0]
                s = h.detach().clone().requires_grad_(True)
                reaction = -torch.autograd.grad(self._pair_sum(h.detach(), s, layer_idx), s)[0]
        finally:
            self._row_len = old
        return action, reaction

    def pair_energy(self, h: torch.Tensor, layer_idx: int = 0,
                    row_len: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The joint pair energy E = sum over active pairs of V_phi(h_t, h_s), summed over the rows."""
        old, self._row_len = self._row_len, row_len
        try:
            return self._pair_sum(h, h, layer_idx)
        finally:
            self._row_len = old

    # ------------------------------------------------------------------ every prefix apart
    def forward_prefix(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None,
                       ignore_index: int = -100, n_buckets: int = 4, max_rows: Optional[int] = None,
                       return_logits: bool = True):
        """Next-token predictions with every prefix settled as its own system.

        x (B, T). Row (b, p) is sequence b with valid length p + 1; its prediction is read at position p.
        With targets, rows whose target is ignore_index are not computed and their logits are returned as 0.
        Rows are grouped into n_buckets by length and each group is cut to its longest row (exact: a token
        beyond a row's valid length acts on nothing inside it). max_rows caps the rows per call of the stack.

        Returns (logits (B, T, V) or None, loss or None).
        """
        B, T = x.shape
        dev = x.device
        b_idx = torch.arange(B, device=dev).repeat_interleave(T)
        p_idx = torch.arange(T, device=dev).repeat(B)
        if targets is not None:
            keep = targets.reshape(-1) != ignore_index
            b_idx, p_idx = b_idx[keep], p_idx[keep]
        edges = [round(T * (k + 1) / n_buckets) for k in range(n_buckets)]
        out_rows, out_b, out_p = [], [], []
        lo = 0
        for hi in edges:
            sel = (p_idx >= lo) & (p_idx < hi)
            lo = hi
            if not sel.any():
                continue
            bb, pp = b_idx[sel], p_idx[sel]
            step = len(bb) if max_rows is None else max_rows
            for i in range(0, len(bb), step):
                bc, pc = bb[i:i + step], pp[i:i + step]
                xr = x[bc, :hi]                                   # (R, hi): cut to the bucket's longest row
                self._row_len = pc + 1
                try:
                    h_L, _ = self._stack_forward(self._embed(xr), xr)
                finally:
                    self._row_len = None
                out_rows.append(self.compute_logits(h_L[torch.arange(len(bc), device=dev), pc]))
                out_b.append(bc)
                out_p.append(pc)
        rows = torch.cat(out_rows)
        bb, pp = torch.cat(out_b), torch.cat(out_p)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(rows, targets[bb, pp])
        logits = None
        if return_logits:
            logits = rows.new_zeros(B, T, rows.shape[-1])
            logits[bb, pp] = rows
        return logits, loss

    def loss_at_targets(self, x: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
        """The training loss: mean cross-entropy at the positions whose target is not ignore_index.

        Mutual law: each such position from its own prefix system. Other laws: one pass over the sequences,
        with the logits formed at those positions only (the same value as forward's loss, without the read-out
        at the positions that are not scored).
        """
        if self.pair_mode == 'mutual':
            return self.forward_prefix(x, targets, ignore_index=ignore_index, return_logits=False)[1]
        h_L, _ = self._stack_forward(self._embed(x), x)
        keep = targets != ignore_index
        return F.cross_entropy(self.compute_logits(h_L[keep]), targets[keep])

    def predict(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None, **kw):
        """The pass each force law is trained and scored with: every prefix apart for the mutual force,
        the whole sequence at once for the others (for which the two passes agree)."""
        if self.pair_mode == 'mutual':
            return self.forward_prefix(x, targets, **kw)
        logits, loss = self.forward(x, targets)
        return logits, loss
