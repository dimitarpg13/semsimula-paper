"""Where does the creation readout's gradient overflow? (2026-12-07)

Anomaly mode puts the first NaN of the step-59,034 replay (mb 0, seq 3) in the backward of
``weighted_V = exp_s.unsqueeze(-1) * V`` inside ``_prefix_causal_creation_readout`` (parf/model_fock_parf_v2.py).
That readout shifts the scores by a constant (40) for bit-exact causality, so exp_s = exp(min(s, 40) - 40) and its
prefix sum Z can underflow when every score of a prefix is very negative; Z is clamped at 1e-30.

This script swaps in an op-for-op copy of the readout (same ops, same order: the loss must equal the scan's) that
records, per call: the score range, the registers and positions where Z < 1e-30 (the clamp is active), and in the
backward the largest gradient at r_mt, at the numerator and at weighted_V, with their non-finite counts.

Usage:
    python creation_readout_diag.py OUT BUNDLE FOLDER mb:i[,mb:i...] [threads=2]
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
import replay_nonfinite_step as R                      # noqa: E402  (build, one)


def stat(t):
    fin = torch.isfinite(t)
    return {'absmax_finite': float(t[fin].abs().max()) if bool(fin.any()) else None,
            'n_inf': int(torch.isinf(t).sum()), 'n_nan': int(torch.isnan(t).sum())}


def make_readout(calls):
    def readout(scores, V, clamp=40.0):
        rec = {'call': len(calls)}
        calls.append(rec)
        in_dtype = V.dtype
        s32 = scores.float().clamp(max=clamp) - clamp
        exp_s = torch.exp(s32)
        Zraw = torch.cumsum(exp_s, dim=-1)
        Z = Zraw.clamp(min=1e-30)
        weighted_V = exp_s.unsqueeze(-1) * V.float().unsqueeze(1)
        numerator = torch.cumsum(weighted_V, dim=2)
        r_mt = numerator / Z.unsqueeze(-1)
        alpha_max = exp_s.cummax(dim=-1).values / Z
        with torch.no_grad():
            sc = scores.float()
            clamped = Zraw < 1e-30                                       # (B, M, T)
            rows = clamped.any(-1).nonzero().tolist()                    # [[b, m], ...]
            rec.update({'score_min': float(sc.min()), 'score_max': float(sc.max()),
                        'n_clamped': int(clamped.sum()), 'V_absmax': float(V.abs().max()),
                        'Z_min': float(Zraw.min()), 'n_exp_zero': int((exp_s == 0).sum())})
            rec['clamped_rows'] = [{'b': b, 'm': m, 'n_pos': int(clamped[b, m].sum()),
                                    'last_clamped_t': int(clamped[b, m].nonzero().max()),
                                    'row_score_max': float(sc[b, m].max()),
                                    'prefix_score_max': float(sc[b, m][clamped[b, m]].max())} for b, m in rows[:8]]
        for name, t in (('g_r_mt', r_mt), ('g_numerator', numerator), ('g_weighted_V', weighted_V), ('g_exp_s', exp_s)):
            if t.requires_grad:
                t.register_hook(lambda g, name=name: rec.update({name: stat(g)}))
        readout_ = r_mt.permute(0, 2, 1, 3).to(in_dtype)
        return readout_, alpha_max.permute(0, 2, 1).to(in_dtype)
    return readout


def main():
    out, bundle, folder = Path(sys.argv[1]), Path(sys.argv[2]).expanduser().resolve(), sys.argv[3]
    seqs = [tuple(int(v) for v in s.split(':')) for s in sys.argv[4].split(',')]
    threads = next((int(a[8:]) for a in sys.argv[5:] if a.startswith('threads=')), 2)
    torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    b = torch.load(bundle, map_location='cpu', weights_only=False)
    model, g = R.build(out, bundle, folder)              # the harness loads the bundle's weights as the checkpoint
    model.train()
    mod = sys.modules['model_fock_parf_v2']
    calls = []
    mod._prefix_causal_creation_readout = make_readout(calls)

    # the two 1/||x|| backwards downstream of a readout: the next layer's query normalisation, and the repulsion's
    qk, rep = [], []
    cg = model.creation_gate_qkv
    orig_norm, orig_rep = cg._apply_qk_norm, model._dynamic_repulsion

    def norm_diag(Q, K):
        rec = {'call': len(qk)}
        qk.append(rec)
        with torch.no_grad():
            qn, kn = Q.norm(dim=-1), K.norm(dim=-1)
            rec.update({'Q_norm_min': float(qn.min()), 'Q_norm_median': float(qn.median()),
                        'n_Q_norm_lt_1e-3': int((qn < 1e-3).sum()), 'K_norm_min': float(kn.min())})
        if Q.requires_grad:
            Q.register_hook(lambda g: rec.update({'g_Q_before_norm': stat(g)}))
        Qn, Kn = orig_norm(Q, K)
        if Qn.requires_grad:
            Qn.register_hook(lambda g: rec.update({'g_Q_after_norm': stat(g)}))
        return Qn, Kn

    def rep_diag(r_new, active):
        rec = {'call': len(rep)}
        rep.append(rec)
        with torch.no_grad():
            nr = r_new.norm(dim=-1)
            rec.update({'n_active': int(active.sum()),
                        'r_norm_min_active': float(nr[active].min()) if bool(active.any()) else None,
                        'r_norm_min_all': float(nr.min())})
        if r_new.requires_grad:
            r_new.register_hook(lambda g: rec.update({'g_r_from_repulsion': stat(g)}))
        return orig_rep(r_new, active)

    cg._apply_qk_norm = norm_diag
    model._dynamic_repulsion = rep_diag
    scan = {(r['mb'], r['i']): r for r in map(json.loads, open(out / 'scan.jsonl'))} if (out / 'scan.jsonl').exists() else {}
    report = []
    for mb, i in seqs:
        calls.clear(); qk.clear(); rep.clear()
        xb, yb = b['batches'][mb]
        r = R.one(model, g, xb, yb, i, b['rng_state_cpu'])
        ref = scan.get((mb, i), {}).get('ntp')
        print(f'mb {mb} seq {i}: ntp {r["ntp"]:.12f}  scan {ref}  bit-identical {ref == r["ntp"]}  '
              f'non-finite params {r["n_bad_params"]}', flush=True)
        for c in calls:
            print('  ' + json.dumps(c), flush=True)
        for c in qk:
            print('  qk ' + json.dumps(c), flush=True)
        for c in rep:
            print('  rep ' + json.dumps(c), flush=True)
        report.append({'mb': mb, 'i': i, 'ntp': r['ntp'], 'scan_ntp': ref, 'n_bad_params': r['n_bad_params'],
                       'calls': list(calls), 'qk': list(qk), 'rep': list(rep)})
    (out / 'creation_readout_diag.json').write_text(json.dumps(report, indent=1))
    print('ALLDONE', flush=True)


if __name__ == '__main__':
    main()
