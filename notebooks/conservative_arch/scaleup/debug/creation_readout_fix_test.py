"""Test a fix for the creation readout's underflow on the step-59,034 replay (2026-12-07).

Diagnosis (debug/creation_readout_diag.py): ``_prefix_causal_creation_readout`` shifts the scores by the constant 40,
so exp(min(s, 40) - 40) underflows wherever every score of a prefix is below about -29 (scores reach -100 with the
creation logit scale at its cap). There the prefix sum Z is clamped at 1e-30 and the readout returns ~0 instead of
the softmax mean (at t = 0 the mean is V_0), and alpha_max ~0 instead of the peak weight (1 at t = 0). The register
state at such a position then shrinks layer after layer (r <- s r + (1 - s) readout), the next layer's QK
normalisation divides by a near-zero |Q| (backward gain up to 1e12), and the clamped 1/Z = 1e30 overflows float32.

The candidate fix rescues the underflow prefix exactly: for every (b, m) row whose prefix sum starts below 1e-30
(a prefix of the row, as Z only grows), the readout and alpha_max at those positions are recomputed with a second
constant shift c2 = hi - 40, hi = 40 + ln(1e-30) (every score in an underflow prefix is below hi), which puts the
whole score range [-100, hi] inside [-31, 40], where exp is accurate. Everywhere else the original values stand,
bit for bit, in the forward and in the backward. Bit-exact causality is kept: c2 is a constant, the rescued rows are
chosen by position 0 alone, and the rescue runs over the full length T.

A second variant, ``readout_rowshift``, picks one constant shift per (b, m) row at t = 0 instead (``clamp`` when the
first score is above hi, -35 below it): no host sync and no data-dependent shapes, which matters under layer
checkpointing. The two agree to float32 rounding (gradients within ~6e-7 relative); ``readout_rowshift`` is the one
adopted in parf/model_fock_parf_v2.py (check: debug/verify_creation_readout_shift.py).

For each sequence the script runs the original readout and both variants and reports: loss bits, gradient
finiteness and norm, the relative gradient change, and the smallest |Q| per layer. Run before the fix was applied:
afterwards the module's readout is the per-row shift, and 'original' means that.

Usage:
    python creation_readout_fix_test.py OUT BUNDLE FOLDER mb:i[,mb:i...] [threads=2]
"""

import json
import math
import sys
from pathlib import Path

import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
import replay_nonfinite_step as R                      # noqa: E402  (build, one)


def readout_fixed(scores, V, clamp=40.0, z_floor=1e-30):
    in_dtype = V.dtype
    s = scores.float()
    exp_s = torch.exp(s.clamp(max=clamp) - clamp)              # (B, M, T)
    Zraw = torch.cumsum(exp_s, dim=-1)
    Vf = V.float()
    weighted_V = exp_s.unsqueeze(-1) * Vf.unsqueeze(1)         # (B, M, T, d)
    numerator = torch.cumsum(weighted_V, dim=2)
    under = Zraw < z_floor                                     # a prefix of each row
    if not bool(under.any()):
        Z = Zraw.clamp(min=z_floor)                            # the original, op for op
        r_mt = numerator / Z.unsqueeze(-1)
        alpha_max = exp_s.cummax(dim=-1).values / Z
    else:
        Zsafe = torch.where(under, torch.ones_like(Zraw), Zraw)
        r_mt = numerator / Zsafe.unsqueeze(-1)
        alpha_max = exp_s.cummax(dim=-1).values / Zsafe
        b_r, m_r = under[..., 0].nonzero(as_tuple=True)        # rows with an underflow prefix (decided at t = 0)
        hi = clamp + math.log(z_floor)                         # every score in an underflow prefix is below hi
        c2 = hi - clamp
        e2 = torch.exp(s[b_r, m_r].clamp(min=c2 - 80.0, max=hi) - c2)   # (R, T), in [e^-80, e^40]
        Z2 = torch.cumsum(e2, dim=-1)
        r2 = torch.cumsum(e2.unsqueeze(-1) * Vf[b_r], dim=1) / Z2.unsqueeze(-1)   # (R, T, d)
        a2 = e2.cummax(dim=-1).values / Z2
        rr, tt = under[b_r, m_r].nonzero(as_tuple=True)        # the underflow positions of those rows
        idx = (b_r[rr], m_r[rr], tt)
        r_mt = r_mt.index_put(idx, r2[rr, tt])
        alpha_max = alpha_max.index_put(idx, a2[rr, tt])
    readout = r_mt.permute(0, 2, 1, 3).to(in_dtype)
    return readout, alpha_max.permute(0, 2, 1).to(in_dtype)


def readout_rowshift(scores, V, clamp=40.0, z_floor=1e-30, shift_low=-35.0):
    """Variant: one constant shift per (b, m) row, chosen at t = 0. Rows whose first score is above
    clamp + ln(z_floor) (~ -29) keep the shift ``clamp`` (bit for bit the original); rows below it take ``shift_low``,
    which maps every possible score in [-100, clamp] into [-65, 75], where float32 exp neither underflows nor
    overflows. No host sync, no data-dependent shapes; causal (decided at t = 0)."""
    in_dtype = V.dtype
    s = scores.float().clamp(max=clamp)
    low = (s[..., :1] - clamp) < math.log(z_floor)                       # (B, M, 1)
    shift = torch.where(low, torch.full_like(s[..., :1], shift_low), torch.full_like(s[..., :1], clamp))
    exp_s = torch.exp(s - shift)
    Z = torch.cumsum(exp_s, dim=-1).clamp(min=z_floor)
    weighted_V = exp_s.unsqueeze(-1) * V.float().unsqueeze(1)
    numerator = torch.cumsum(weighted_V, dim=2)
    r_mt = numerator / Z.unsqueeze(-1)
    alpha_max = exp_s.cummax(dim=-1).values / Z
    readout = r_mt.permute(0, 2, 1, 3).to(in_dtype)
    return readout, alpha_max.permute(0, 2, 1).to(in_dtype)


def grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def gnorm(gd, finite_only=True):
    tot = 0.0
    for gv in gd.values():
        gv = gv[torch.isfinite(gv)] if finite_only else gv
        tot += float((gv.double() ** 2).sum())
    return math.sqrt(tot)


def main():
    out, bundle, folder = Path(sys.argv[1]), Path(sys.argv[2]).expanduser().resolve(), sys.argv[3]
    seqs = [tuple(int(v) for v in s.split(':')) for s in sys.argv[4].split(',')]
    threads = next((int(a[8:]) for a in sys.argv[5:] if a.startswith('threads=')), 2)
    torch.set_num_threads(threads)
    b = torch.load(bundle, map_location='cpu', weights_only=False)
    model, g = R.build(out, bundle, folder)
    model.train()
    mod = sys.modules['model_fock_parf_v2']
    orig_readout = mod._prefix_causal_creation_readout

    qmin = []
    cg = model.creation_gate_qkv
    orig_norm = cg._apply_qk_norm

    def norm_rec(Q, K):
        with torch.no_grad():
            qmin.append(float(Q.norm(dim=-1).min()))
        return orig_norm(Q, K)

    cg._apply_qk_norm = norm_rec
    report = []
    for mb, i in seqs:
        xb, yb = b['batches'][mb]
        row = {'mb': mb, 'i': i}
        res = {}
        for name, fn in (('original', orig_readout), ('fixed', readout_fixed), ('rowshift', readout_rowshift)):
            mod._prefix_causal_creation_readout = fn
            qmin.clear()
            r = R.one(model, g, xb, yb, i, b['rng_state_cpu'])
            gd = grads(model)
            res[name] = (r, gd, list(qmin))
            row[name] = {'ntp': r['ntp'], 'rep': r['rep'], 'loss': r['loss'], 'n_bad_params': r['n_bad_params'],
                         'grad_norm_finite': gnorm(gd), 'Q_norm_min_per_layer': [float(f'{q:.3e}') for q in qmin]}
        (ro, go, _) = res['original']
        for name in ('fixed', 'rowshift'):
            rf, gf, _ = res[name]
            row[name]['ntp_bit_identical'] = ro['ntp'] == rf['ntp']
            if ro['n_bad_params'] == 0:
                diff = math.sqrt(sum(float(((gf[n] - go[n]).double() ** 2).sum()) for n in go))
                row[name]['grad_rel_change_vs_original'] = diff / max(gnorm(go), 1e-30)
                same = [n for n in go if torch.equal(go[n], gf[n])]
                row[name]['n_params_bit_identical_grad'] = f'{len(same)}/{len(go)}'
        gA, gC = res['fixed'][1], res['rowshift'][1]
        diff = math.sqrt(sum(float(((gC[n] - gA[n]).double() ** 2).sum()) for n in gA))
        row['rowshift_vs_fixed_grad_rel_diff'] = diff / max(gnorm(gA), 1e-30)
        row['rowshift_vs_fixed_rep'] = [res['fixed'][0]['rep'], res['rowshift'][0]['rep']]
        print(json.dumps(row), flush=True)
        report.append(row)
    (out / 'creation_readout_fix_test.json').write_text(json.dumps(report, indent=1))
    print('ALLDONE', flush=True)


if __name__ == '__main__':
    main()
