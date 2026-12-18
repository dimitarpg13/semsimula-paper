"""
Score stage C2 of the test of where the v0 models fail (note section 7.2): at widths 8, 16 and 32 (results_c2/) and
64 (C1, results_c1/), the top accuracy on the C1 test at every depth from 1 to 31, pooled and in the distance ranges
2 to 7, 8 to 15, 16 to 31 and 32 to 63 back to the top of the stack; the failure depths; the analytical estimate at
each width; the calls WC6 to WC10. Widths whose runs are missing are reported as such.

    python3 score_c2.py   ->   results_c2/score.json, results_c2/score_output.txt

Every number is the median over the three seeds of a per-seed accuracy (memory positions pooled within the cell). A
failure depth is the first depth, among those with at least 100 memory positions in the cell, whose median is below
0.90; a reference holds at a depth when it scores at least 0.95 there.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'dyck_gen1'))
from c1_data import make_c1                             # noqa: E402
from dyck_tasks import annotate                         # noqa: E402

OUT = HERE / 'results_c2'
C1 = HERE / 'results_c1'
ARMS = ['r6h1g', 'gpt', 'lstm', 'sarfg']
WIDTHS = [8, 16, 32, 64]
SEEDS = [0, 1, 2]
FAIL, HALF, REF, MIN_N = 0.90, 0.75, 0.95, 100
DIST = {'2-7': (2, 7), '8-15': (8, 15), '16-31': (16, 31), '32-63': (32, 63)}
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def d_star(gamma: float, d: int) -> float:
    """The estimate of section 2.2 at width d: d log2(100) / (log2 2 + d gamma / ln 2)."""
    return d * math.log2(100) / (1 + d * gamma / math.log(2))


def run_dir(w):
    return (C1 if w == 64 else OUT / f'w{w}') / 'main'


def chosen_rate(w, arm):
    if w == 64:
        return json.loads((C1 / 'chosen_lr.json').read_text())['chosen'].get(arm)
    p = OUT / 'chosen_lr.json'
    return json.loads(p.read_text())['chosen'].get(str(w), {}).get(arm) if p.exists() else None


def first_below(curve, thr):
    return next((d for d in range(1, 32) if curve.get(d) is not None and curve[d] < thr), None)


def main():
    x = make_c1()['test'][0]
    ann = annotate(x)
    mem, dep, lag = ann['memory'], ann['depth'], ann['lag']
    res = dict(widths={})
    for w in WIDTHS:
        res['widths'][w] = {}
        for arm in ARMS:
            lr = chosen_rate(w, arm)
            tags = [f'{arm}_s{s}_lr{lr:g}' for s in SEEDS] if lr else []
            if not tags or not all((run_dir(w) / f'{t}_correct.npz').exists() for t in tags):
                res['widths'][w][arm] = None
                continue
            corr = []
            for t in tags:
                z = np.load(run_dir(w) / f'{t}_correct.npz')
                assert (z['test_memory'] == mem).all()
                corr.append(z['test_correct'])
            r = dict(lr=lr, curves={})
            for key, (lo, hi) in [('pooled', (0, 10 ** 6))] + list(DIST.items()):
                cur = {}
                for d in range(1, 32):
                    mk = mem & (dep == d) & (lag >= lo) & (lag <= hi)
                    cur[d] = float(np.median([c[mk].mean() for c in corr])) if mk.sum() >= MIN_N else None
                r['curves'][key] = cur
                r[f'fail_{key}'] = first_below(cur, FAIL)
            r['half_pooled'] = first_below(r['curves']['pooled'], HALF)
            r['min_pooled'] = min(v for v in r['curves']['pooled'].values() if v is not None)
            if arm == 'r6h1g':
                r['gamma'], r['d_star'] = 0.30, d_star(0.30, w)
            if arm == 'sarfg':
                g = [float(F.softplus(torch.load(run_dir(w) / f'{t}.pt', map_location='cpu')['raw_gamma']))
                     for t in tags]
                r['gamma_per_seed'], r['gamma'] = g, float(np.median(g))
                r['d_star'] = d_star(r['gamma'], w)
            res['widths'][w][arm] = r

    W = res['widths']
    say('Stage C2: the width sweep (widths 8, 16, 32; width 64 is C1)')
    say('')
    say('Failure depth (first depth below 0.90; cells need 100 memory positions), by distance back to the top')
    say('  width  arm     rate     pooled   2-7   8-15  16-31  32-63   halfway   lowest pooled   estimate')
    for w in WIDTHS:
        for arm in ARMS:
            r = W[w][arm]
            if r is None:
                say(f'  {w:5d}  {arm:6s}  not run yet')
                continue
            est = f'{r["d_star"]:.1f} (damping {r["gamma"]:.2f})' if 'd_star' in r else '-'
            f = lambda k: '  none' if r[f'fail_{k}'] is None else f'{r[f"fail_{k}"]:6d}'   # noqa: E731
            say(f'  {w:5d}  {arm:6s}  {r["lr"]:<7g} {f("pooled")} {f("2-7")} {f("8-15")} {f("16-31")} {f("32-63")}'
                f'   {"none" if r["half_pooled"] is None else r["half_pooled"]:>7}   {r["min_pooled"]:.3f}'
                f'           {est}')
    for arm in ARMS:
        say('')
        say(f'{arm}: median top accuracy at every depth, pooled over distances')
        say('  depth ' + ''.join(f'{f"w{w}":>8s}' for w in WIDTHS))
        for d in range(1, 32):
            cells = []
            for w in WIDTHS:
                v = None if W[w][arm] is None else W[w][arm]['curves']['pooled'][d]
                cells.append(f'{"-" if v is None else f"{v:.3f}":>8s}')
            say(f'  {d:5d} ' + ''.join(cells))

    calls = {}
    r8 = W[8]['r6h1g']
    if r8 is not None:
        f = r8['fail_8-15']
        calls['WC6'] = dict(value=f, hit=f is not None and f <= 12)
        f = r8['fail_16-31']
        calls['WC7'] = dict(value=f, hit=f is not None and f <= 3)
        f = r8['fail_2-7']
        calls['WC8'] = dict(value=f, lowest=min(v for v in r8['curves']['2-7'].values() if v is not None),
                            hit=f is None)
    if W[8]['lstm'] is not None:
        m = W[8]['lstm']['min_pooled']
        calls['WC9'] = dict(value=m, hit=m < REF)
    if all(W[w][a] is not None for w in (8, 16, 32) for a in ('r6h1g', 'gpt', 'lstm')):
        per = {}
        for w in (8, 16, 32):
            d = W[w]['r6h1g']['fail_pooled']
            refs = None if d is None else {a: W[w][a]['curves']['pooled'][d] for a in ('gpt', 'lstm')}
            per[w] = dict(depth=d, references=refs, holds=d is not None and max(refs.values()) >= REF)
        calls['WC10'] = dict(per_width=per, hit=all(v['holds'] for v in per.values()))
    res['calls'] = calls

    say('')
    say('Calls')
    if 'WC6' in calls:
        c = calls['WC6']
        say(f'  WC6  R6.h.1 at width 8 fails at distances 8 to 15 at depth {c["value"]} (called: by depth 12)  '
            f'{"HIT" if c["hit"] else "MISS"}')
        c = calls['WC7']
        say(f'  WC7  R6.h.1 at width 8 fails at distances 16 to 31 at depth {c["value"]} (called: by depth 3)  '
            f'{"HIT" if c["hit"] else "MISS"}')
        c = calls['WC8']
        say(f'  WC8  R6.h.1 at width 8 at distances 2 to 7: failure depth {c["value"]}, lowest {c["lowest"]:.3f} '
            f'(called: at least 0.90 at every depth)  {"HIT" if c["hit"] else "MISS"}')
    if 'WC9' in calls:
        c = calls['WC9']
        say(f'  WC9  the LSTM at width 8, lowest accuracy at any depth {c["value"]:.3f} (called: below 0.95)  '
            f'{"HIT" if c["hit"] else "MISS"}')
    if 'WC10' in calls:
        c = calls['WC10']
        for w, v in c['per_width'].items():
            refs = '' if v['references'] is None else ', '.join(f'{a} {x:.3f}' for a, x in v['references'].items())
            say(f'  WC10 width {w}: R6.h.1 fails at depth {v["depth"]}; {refs}  {"holds" if v["holds"] else "does not hold"}')
        say(f'  WC10 {"HIT" if c["hit"] else "MISS"}')
    if not calls:
        say('  no call can be scored yet')

    OUT.mkdir(exist_ok=True)
    (OUT / 'score.json').write_text(json.dumps(res, indent=1, default=str))
    (OUT / 'score_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
