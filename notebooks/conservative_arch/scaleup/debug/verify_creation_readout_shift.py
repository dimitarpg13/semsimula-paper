"""Checks of the per-row shift in ``_prefix_causal_creation_readout`` (parf/model_fock_parf_v2.py), on synthetic
scores (2026-12-07). CPU, seconds, a few hundred MB.

  1. Rows whose first score is above clamp + ln(1e-30) (~ -29): readout and alpha_max bit-identical to the
     single-shift readout it replaces.
  2. Every row: readout and alpha_max equal the exact prefix softmax (float64, logcumsumexp) to float32 rounding,
     including rows whose prefix scores sit far below -29, where the single shift returned ~0.
  3. Bit-identical to ``readout_rowshift``, the variant tested on the step-59,034 replay
     (debug/creation_readout_fix_test.py).
  4. Causality: changing scores and values at positions >= T/2 leaves every output at t < T/2 bit-identical.
  5. Worst case (a row with every score at -100, the floor of the capped logit scale): finite gradients.

Usage:
    python verify_creation_readout_shift.py
"""

import math
import sys
from pathlib import Path

import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG.parent.parent / 'parf'))
sys.path.insert(0, str(DBG))
from model_fock_parf_v2 import _prefix_causal_creation_readout as readout   # noqa: E402
from creation_readout_fix_test import readout_rowshift                     # noqa: E402


def single_shift(scores, V, clamp=40.0):
    """The readout before the per-row shift, op for op."""
    in_dtype = V.dtype
    exp_s = torch.exp(scores.float().clamp(max=clamp) - clamp)
    Z = torch.cumsum(exp_s, dim=-1).clamp(min=1e-30)
    r_mt = torch.cumsum(exp_s.unsqueeze(-1) * V.float().unsqueeze(1), dim=2) / Z.unsqueeze(-1)
    alpha_max = exp_s.cummax(dim=-1).values / Z
    return r_mt.permute(0, 2, 1, 3).to(in_dtype), alpha_max.permute(0, 2, 1).to(in_dtype)


def exact(scores, V, clamp=40.0):
    s = scores.double().clamp(max=clamp)
    lcse = torch.logcumsumexp(s, dim=-1)                                     # (B, M, T)
    w = torch.exp(s.unsqueeze(-2) - lcse.unsqueeze(-1))                      # (B, M, T_out, T_in)
    w = w * torch.tril(torch.ones(s.shape[-1], s.shape[-1], dtype=torch.float64))
    r = torch.einsum('bmts,bsd->btmd', w, V.double())
    a = torch.exp(torch.cummax(s, dim=-1).values - lcse).permute(0, 2, 1)
    return r, a


def main():
    torch.manual_seed(0)
    B, M, T, d = 4, 32, 256, 64
    sigma = torch.empty(M).uniform_(45.0, 100.0)                             # the trained range of the scale
    cos = torch.empty(B, M, T).uniform_(-1.0, 1.0)
    cos[:, ::3, :12] = torch.empty(B, (M + 2) // 3, 12).uniform_(-1.0, -0.5)  # underflow prefixes in every 3rd row
    cos[0, 1, :] = -1.0                                                      # one row at the floor all along
    scores = cos * sigma.view(1, M, 1)
    V = torch.randn(B, T, d) * 3.0
    ok = []

    r_new, a_new = readout(scores, V)
    r_old, a_old = single_shift(scores, V)
    high = (scores[..., 0].clamp(max=40.0) - 40.0) >= math.log(1e-30)       # (B, M)
    bh, mh = high.nonzero(as_tuple=True)
    c1 = torch.equal(r_new[bh, :, mh], r_old[bh, :, mh]) and torch.equal(a_new[bh, :, mh], a_old[bh, :, mh])
    print(f'1. rows above the threshold ({int(high.sum())}/{B * M}): bit-identical to the single shift: {c1}')
    ok.append(c1)

    r_ex, a_ex = exact(scores, V)
    err_r = float(((r_new.double() - r_ex).abs().amax(-1) / r_ex.abs().amax(-1).clamp(min=1e-12)).max())
    err_a = float((a_new.double() - a_ex).abs().max())
    err_r_old = float(((r_old.double() - r_ex).abs().amax(-1) / r_ex.abs().amax(-1).clamp(min=1e-12)).max())
    c2 = err_r < 1e-4 and err_a < 1e-5
    print(f'2. vs exact prefix softmax: readout rel err {err_r:.1e}, alpha_max abs err {err_a:.1e} '
          f'(single shift: readout rel err {err_r_old:.1e}): {c2}')
    ok.append(c2)

    r_rs, a_rs = readout_rowshift(scores, V)
    c3 = torch.equal(r_new, r_rs) and torch.equal(a_new, a_rs)
    print(f'3. bit-identical to the tested variant readout_rowshift: {c3}')
    ok.append(c3)

    s2, V2 = scores.clone(), V.clone()
    s2[..., T // 2:] = torch.empty(B, M, T - T // 2).uniform_(-100.0, 100.0)
    V2[:, T // 2:] = torch.randn(B, T - T // 2, d) * 3.0
    r_p, a_p = readout(s2, V2)
    c4 = torch.equal(r_p[:, :T // 2], r_new[:, :T // 2]) and torch.equal(a_p[:, :T // 2], a_new[:, :T // 2])
    print(f'4. future perturbation: outputs at t < T/2 bit-identical: {c4}')
    ok.append(c4)

    sg = scores.clone().requires_grad_(True)
    Vg = V.clone().requires_grad_(True)
    r_g, a_g = readout(sg, Vg)
    (r_g.square().mean() + a_g.mean()).backward()
    c5 = bool(torch.isfinite(sg.grad).all() and torch.isfinite(Vg.grad).all())
    print(f'5. gradients finite with a row at -100 throughout: {c5}  (max |grad scores| {float(sg.grad.abs().max()):.2e})')
    ok.append(c5)

    print('ALL PASS' if all(ok) else 'FAIL', flush=True)


if __name__ == '__main__':
    main()
