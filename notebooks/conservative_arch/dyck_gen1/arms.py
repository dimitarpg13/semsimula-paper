"""
The arms of the Gen 1 Dyck test, built from the repository's own model classes at Dyck width.

Note: companion_notes/expressivity/The_Dyck_Test_of_the_Gen1_SPLM.md (section 3)

Every SPLM arm: d = 64, L = 8 integration steps, dt = 1, a V_theta MLP of depth 2, about 100k parameters.
  splm   the original SPLM (model.py): one causal cumulative mean of the embeddings, computed once. Its first
         integration step took the force through that mean (a future leak); here the mean is computed from
         the detached embeddings, the fix the later Gen 1 models carry (causal_force).
  sarf   the SARF-faithful SPLM (sarf_variant): the cumulative mean recomputed from the current states at
         every step, from detached states (causal_force = True).
  r6h1   R6.h.1: four causal EMAs per step (log-spaced decays, longest horizon 64 = the longest string),
         LayerNorm after each step, per-token log-frequency mass, fixed gamma 0.30, as the R6 ladder was
         trained (the horizon 100 of TinyStories scaled to the 64-token strings).
  r6e    R6.e: four HiPPO-LegT coefficients, learnable step, window theta = 64.
  r6i    R6.i: S4D, four learnable complex diagonal modes, LegT initialisation, theta = 64.
  sarfg  the SARF-faithful SPLM with the context trained: the mean reads the states with their gradient, and the force is
         taken at fixed context (the force on h_t never passes through the context), which keeps it causal.
  r6h1g  R6.h.1 with the context trained, the same way.
         Both are diagnostics: is the detached context what limits the Gen 1 cells? (note section 2.6)
Baselines at about 100k parameters:
  gpt    the matched GPT-2-style decoder (matched_baseline_model.py): d = 64, 2 blocks, 4 heads.
  lstm   one LSTM layer, 128 units, embedding 64, linear readout.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CA = HERE.parent
for p in (CA, CA / 'sarf_variant', CA / 'sarf_mass_variant', CA / 'energetic_minima', CA / 'multixi'):
    sys.path.insert(0, str(p))

from model import SPLMConfig, ScalarPotentialLM                                   # noqa: E402
from model_sarf import SPLMSARFConfig, ScalarPotentialLMSARF                       # noqa: E402
from multixi.model_multixi import (SPLMSARFMassLNMultiXiConfig,                    # noqa: E402
                                   ScalarPotentialLMSARFMassLNMultiXi)
from multixi.model_multixi_hippo import (SPLMSARFMassLNMultiHiPPOConfig,           # noqa: E402
                                         ScalarPotentialLMSARFMassLNMultiHiPPO)
from multixi.model_multixi_s4d import (SPLMSARFMassLNMultiS4DConfig,               # noqa: E402
                                       ScalarPotentialLMSARFMassLNMultiS4D)
from matched_baseline_model import MatchedConfig, MatchedGPT                        # noqa: E402

from dyck_tasks import VOCAB, MAX_LEN                                              # noqa: E402

D, L_STEPS = 64, 8
SPLM_HIDDEN, R6_HIDDEN = 256, 192          # about 100k parameters each
FIXED_GAMMA = 0.30
HORIZON = 64.0


class CausalSPLM(ScalarPotentialLM):
    """model.py with the context computed from the detached embeddings (no force through the mean)."""

    def _embed_and_pool(self, x):
        B, T = x.shape
        emb = self.E(x) + self.P[:T].unsqueeze(0)
        e = emb.detach()
        xi = e.cumsum(dim=1) / torch.arange(1, T + 1, device=x.device, dtype=emb.dtype).view(1, T, 1)
        return emb, xi


class TrainedContextSARF(ScalarPotentialLMSARF):
    """The SARF-faithful SPLM with the gradient through the context: xi from h (not detached), force at fixed xi."""

    def integrate(self, emb, return_trajectory=False, return_xi_trajectory=False):
        cfg = self.cfg
        h, v = emb, torch.zeros_like(emb)
        m, gamma, dt = self.m, self.gamma, cfg.dt
        T = h.shape[1]
        denom = torch.arange(1, T + 1, device=h.device, dtype=h.dtype).view(1, T, 1)
        for _ in range(cfg.L):
            if not h.requires_grad:
                h = h.requires_grad_(True)
            xi = h.cumsum(dim=1) / denom                  # context with its gradient (for training)
            h_in = h.clone()                              # the force differentiates this copy only
            V = self.V_theta(xi, h_in).sum()
            (grad_V,) = torch.autograd.grad(V, h_in, create_graph=self.training, retain_graph=True)
            v = (v + dt * (-grad_V) / m) / (1.0 + dt * gamma)
            h = h_in + dt * v
        return h, None, None


class TrainedContextMultiXi(ScalarPotentialLMSARFMassLNMultiXi):
    """R6.h.1 with the gradient through the context: xi from h (not detached), force at fixed xi."""

    def integrate(self, x, emb, return_trajectory=False, return_xi_trajectory=False):
        cfg = self.cfg
        h = self._project(emb) if cfg.ln_after_step else emb
        v = torch.zeros_like(h)
        gamma, dt = self.gamma, cfg.dt
        m_b = self.compute_mass(x, emb)
        for _ in range(cfg.L):
            if not h.requires_grad:
                h = h.requires_grad_(True)
            xis = self.xi_module(h)                       # context with its gradient (for training)
            h_in = h.clone()                              # the force differentiates this copy only
            V = self.V_theta(xis, h_in).sum()
            (grad_V,) = torch.autograd.grad(V, h_in, create_graph=self.training, retain_graph=True)
            v = (v + dt * (-grad_V) / m_b) / (1.0 + dt * gamma)
            h_new = h_in + dt * v
            h = self._project(h_new) if cfg.ln_after_step else h_new
        return h, None, None


class LSTMLM(nn.Module):
    def __init__(self, vocab=VOCAB, emb=64, hidden=128):
        super().__init__()
        self.E = nn.Embedding(vocab, emb)
        self.rnn = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, x, targets=None):
        h, _ = self.rnn(self.E(x))
        logits = self.out(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def _r6_common(logfreq_path):
    return dict(vocab_size=VOCAB, d=D, max_len=MAX_LEN, v_hidden=R6_HIDDEN, v_depth=2, L=L_STEPS,
                mass_mode='logfreq', logfreq_init_alpha=0.1, logfreq_path=str(logfreq_path),
                fixed_gamma=FIXED_GAMMA, ln_after_step=True, causal_force=True)


def build(arm: str, logfreq_path: Path) -> nn.Module:
    if arm == 'splm':
        return CausalSPLM(SPLMConfig(vocab_size=VOCAB, d=D, max_len=MAX_LEN, v_hidden=SPLM_HIDDEN,
                                     v_depth=2, L=L_STEPS))
    if arm in ('sarf', 'sarfg'):
        cfg = SPLMSARFConfig(vocab_size=VOCAB, d=D, max_len=MAX_LEN, v_hidden=SPLM_HIDDEN, v_depth=2, L=L_STEPS,
                             causal_force=True)
        return (TrainedContextSARF if arm == 'sarfg' else ScalarPotentialLMSARF)(cfg)
    if arm in ('r6h1', 'r6h1g'):
        cfg = SPLMSARFMassLNMultiXiConfig(**_r6_common(logfreq_path), xi_channels=4, xi_learnable=True,
                                          xi_alpha_init_mode='log_spaced', xi_tau_max=HORIZON)
        return (TrainedContextMultiXi if arm == 'r6h1g' else ScalarPotentialLMSARFMassLNMultiXi)(cfg)
    if arm == 'r6e':
        return ScalarPotentialLMSARFMassLNMultiHiPPO(SPLMSARFMassLNMultiHiPPOConfig(
            **_r6_common(logfreq_path), xi_channels=4, xi_basis='legt', xi_theta=HORIZON,
            xi_learnable_dt=True))
    if arm == 'r6i':
        return ScalarPotentialLMSARFMassLNMultiS4D(SPLMSARFMassLNMultiS4DConfig(
            **_r6_common(logfreq_path), xi_channels=4, xi_theta=HORIZON, xi_eigval_init='legt',
            xi_learnable_dt=True))
    if arm == 'gpt':
        return MatchedGPT(MatchedConfig(vocab_size=VOCAB, d=D, max_len=MAX_LEN, n_layer=2, n_head=4))
    if arm == 'lstm':
        return LSTMLM()
    raise ValueError(arm)


ARMS = ['splm', 'sarf', 'r6h1', 'r6e', 'r6i', 'sarfg', 'r6h1g', 'gpt', 'lstm']
SPLM_ARMS = {'splm', 'sarf', 'r6h1', 'r6e', 'r6i', 'sarfg', 'r6h1g'}


def write_logfreq(y_train: np.ndarray, path: Path) -> Path:
    """Per-token surprisal -log p(token) on the training targets (the log-frequency mass's input)."""
    counts = np.bincount(y_train[y_train >= 0].ravel(), minlength=VOCAB).astype(np.float64) + 1.0
    # parallel runs share this file: write a private copy, then swap it in, so no run reads a half-written file
    tmp = Path(path).with_name(f'{Path(path).stem}.{os.getpid()}.tmp.npy')
    np.save(tmp, -np.log(counts / counts.sum()).astype(np.float32))
    os.replace(tmp, path)
    return path


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
