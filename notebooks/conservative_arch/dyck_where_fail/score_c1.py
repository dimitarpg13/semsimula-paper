"""
Score stage C1 of the test of where the v0 models fail (note section 7.1): top accuracy at every depth from 1 to 31
on the C1 test, the failure and halfway depths, the analytical estimate, and the calls WC1 to WC5.

    python3 score_c1.py   ->   results_c1/score.json, results_c1/score_output.txt
    python3 score_c1.py --lr sarfg=0.01 --suffix _sarfg_lr0.01   ->   score_sarfg_lr0.01.json, ..._output.txt

The rates are those kept in results_c1/chosen_lr.json unless --lr overrides them for an arm.

Every number is the median over the three seeds of a per-seed accuracy (memory positions pooled within the depth).
The estimate for the SARF-faithful SPLM is computed from the damping it ends with (median over seeds).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'dyck_gen1'))
from c1_data import make_c1                             # noqa: E402
from dyck_tasks import annotate, bag_bound_positions    # noqa: E402
from stage_a import d_star, FAIL, HALF, med             # noqa: E402

OUT = HERE / 'results_c1'
GEN1 = HERE.parent / 'dyck_gen1'
ARMS = ['r6h1g', 'sarfg', 'gpt', 'lstm']
SEEDS = [0, 1, 2]
REF = 0.95
BINS = [(1, 1), (2, 2), (3, 4), (5, 6), (7, 9), (10, 12), (13, 16), (17, 20), (21, 24), (25, 31)]
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lr', action='append', default=[], help='ARM=RATE, overrides the kept rate of one arm')
    ap.add_argument('--suffix', default='', help='appended to the names of the output files')
    a = ap.parse_args()
    ch = json.loads((OUT / 'chosen_lr.json').read_text())['chosen']
    for o in a.lr:
        arm, lr = o.split('=')
        assert arm in ARMS, arm
        ch[arm] = float(lr)
    sp = make_c1()
    ann = annotate(sp['test'][0])
    mem, dep = ann['memory'], ann['depth']
    bag = bag_bound_positions(ann)
    res = dict(chosen=ch, counts_only={str(d): float(bag[mem & (dep == d)].mean()) for d in range(1, 32)}, arms={})

    for arm in ARMS:
        lr = ch[arm]
        corr, deep, gam = [], [], []
        for s in SEEDS:
            tag = f'{arm}_s{s}_lr{lr:g}'
            z = np.load(OUT / 'main' / f'{tag}_correct.npz')
            assert (z['test_memory'] == mem).all()
            corr.append(z['test_correct'])
            deep.append(json.loads((OUT / 'main' / f'{tag}.json').read_text())['deep']['memory']['by_depth'])
            if arm == 'sarfg':
                sd = torch.load(OUT / 'main' / f'{tag}.pt', map_location='cpu')
                gam.append(float(F.softplus(sd['raw_gamma'])))
        r = dict(lr=lr)
        r['depth'] = {}
        for d in range(1, 32):
            mk = mem & (dep == d)
            v = [float(c[mk].mean()) for c in corr]
            r['depth'][str(d)] = (int(mk.sum()), med(v), v)
        r['bins'] = {}
        for lo, hi in BINS:
            mk = mem & (dep >= lo) & (dep <= hi)
            r['bins'][f'{lo}-{hi}'] = (int(mk.sum()), med([float(c[mk].mean()) for c in corr]))
        r['d_fail'] = next((d for d in range(1, 32) if r['depth'][str(d)][1] < FAIL), None)
        r['d_half'] = next((d for d in range(1, 32) if r['depth'][str(d)][1] < HALF), None)
        r['min_depth_acc'] = min(r['depth'][str(d)][1] for d in range(1, 32))
        r['gen1_deep_test'] = {k: med([x[k][1] for x in deep]) for k in deep[0]}
        if arm == 'r6h1g':
            r['gamma'], r['d_star'] = 0.30, d_star(0.30)
        elif arm == 'sarfg':
            r['gamma_per_seed'], r['gamma'] = gam, med(gam)
            r['d_star'] = d_star(r['gamma'])
        res['arms'][arm] = r

    R, S, G, L = (res['arms'][a] for a in ARMS)

    def in_band(df, ds):
        return df is not None and ds / 1.5 <= df <= 1.5 * ds

    calls = dict(
        WC1=dict(value=L['min_depth_acc'], hit=L['min_depth_acc'] >= REF),
        WC2=dict(value=G['min_depth_acc'], hit=G['min_depth_acc'] >= REF),
        WC3=dict(value=R['d_fail'], hit=R['d_fail'] is not None),
        WC4=dict(value=R['d_fail'], band=(R['d_star'] / 1.5, 1.5 * R['d_star']), hit=in_band(R['d_fail'], R['d_star'])),
        WC5=dict(value=S['d_fail'], band=(S['d_star'] / 1.5, 1.5 * S['d_star']), hit=in_band(S['d_fail'], S['d_star'])),
    )
    f1 = None
    if R['d_fail'] is not None:
        d = str(R['d_fail'])
        refs = {a: res['arms'][a]['depth'][d][1] for a in ('gpt', 'lstm')}
        f1 = dict(depth=R['d_fail'], references=refs, holds=max(refs.values()) >= REF)
    res['calls'], res['f1_first_prediction'] = calls, f1

    say('Stage C1: trained on strings nested up to 32 deep, up to 128 brackets')
    say(f'  learning rates kept: {ch}')
    say('')
    say('Median top accuracy by depth bin on the C1 test')
    say('  ' + ' ' * 7 + ''.join(f'{f"{lo}-{hi}":>8}' for lo, hi in BINS))
    for arm in ARMS:
        b = res['arms'][arm]['bins']
        say(f'  {arm:6s} ' + ''.join(f'{b[f"{lo}-{hi}"][1]:8.3f}' for lo, hi in BINS))
    say('')
    say('Median top accuracy at every depth')
    say('  depth  ' + ''.join(f'{a:>7s}' for a in ARMS) + '  counts-only')
    for d in range(1, 32):
        say(f'  {d:5d}  ' + ''.join(f'{res["arms"][a]["depth"][str(d)][1]:7.3f}' for a in ARMS)
            + f'  {res["counts_only"][str(d)]:.3f}')
    say('')
    say('Failure depth (first below 0.90), halfway depth (first below 0.75) and the estimate')
    for arm in ARMS:
        r = res['arms'][arm]
        est = f'   D* {r["d_star"]:.2f} (damping {r["gamma"]:.3f})' if 'd_star' in r else ''
        say(f'  {arm:6s} D_fail {str(r["d_fail"]):>4s}   D_half {str(r["d_half"]):>4s}{est}')
    say('')
    say('The Gen 1 deep test (depth 5 to 12, at most 64 brackets), models trained on the C1 strings')
    for arm in ARMS:
        g = res['arms'][arm]['gen1_deep_test']
        say(f'  {arm:6s} ' + '  '.join(f'{k}: {v:.3f}' for k, v in g.items()))
    say('')
    say('Calls')
    say(f'  WC1 LSTM lowest depth accuracy {L["min_depth_acc"]:.3f}  {"HIT" if calls["WC1"]["hit"] else "MISS"} (>= 0.95)')
    say(f'  WC2 transformer lowest depth accuracy {G["min_depth_acc"]:.3f}  {"HIT" if calls["WC2"]["hit"] else "MISS"} (>= 0.95)')
    say(f'  WC3 R6.h.1 failure depth {R["d_fail"]}  {"HIT" if calls["WC3"]["hit"] else "MISS"} (fails at some depth <= 31)')
    lo, hi = calls['WC4']['band']
    say(f'  WC4 R6.h.1 failure depth {R["d_fail"]} in [{lo:.1f}, {hi:.1f}]  {"HIT" if calls["WC4"]["hit"] else "MISS"}')
    lo, hi = calls['WC5']['band']
    say(f'  WC5 SARF-faithful failure depth {S["d_fail"]} in [{lo:.1f}, {hi:.1f}]  {"HIT" if calls["WC5"]["hit"] else "MISS"}')
    if f1:
        say(f'  F1 first prediction at depth {f1["depth"]}: transformer {f1["references"]["gpt"]:.3f}, '
            f'LSTM {f1["references"]["lstm"]:.3f} -> {"holds" if f1["holds"] else "cannot be read"}')
    (OUT / f'score{a.suffix}.json').write_text(json.dumps(res, indent=1))
    (OUT / f'score{a.suffix}_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
