"""
Stage C2 seed by seed and cell by cell (note section 7.2; an analysis added after the results, not part of the calls).

score_c2.py gives medians over the three seeds. This script adds what reading them needs:

- every seed's failure depths, pooled and by distance back to the top, and its lowest pooled accuracy, so that a
  width's median can be told apart from one seed;
- every seed's validation and test loss, and the top accuracy on the Gen 1 deep test (strings of at most 64 brackets);
- R6.h.1 by depth range and distance range at every width, median of the seeds, as for C1 in section 6.3;
- the transformer and the LSTM in the cells where R6.h.1 is below 0.90, at the same width;
- the damping the single-channel SARF-faithful SPLM ends with, seed by seed.

A cell needs at least 100 memory positions; a failure depth is the first depth, among those cells, below 0.90.

    python3 c2_by_seed.py   ->   results_c2/by_seed.json, results_c2/by_seed_output.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'dyck_gen1'))
from c1_data import make_c1                  # noqa: E402
from dyck_tasks import annotate               # noqa: E402

OUT = HERE / 'results_c2'
C1 = HERE / 'results_c1'
ARMS = ['r6h1g', 'gpt', 'lstm', 'sarfg']
WIDTHS = [8, 16, 32, 64]
SEEDS = [0, 1, 2]
FAIL, MIN_N = 0.90, 100
DIST = {'pooled': (0, 10 ** 6), '2-7': (2, 7), '8-15': (8, 15), '16-31': (16, 31), '32-63': (32, 63)}
DEPTH_BINS = [(1, 2), (3, 4), (5, 8), (9, 16), (17, 31)]
LAG_BINS = [(2, 7), (8, 15), (16, 31), (32, 63), (64, 128)]
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def run_dir(w):
    return (C1 if w == 64 else OUT / f'w{w}') / 'main'


def rate(w, arm):
    if w == 64:
        return json.loads((C1 / 'chosen_lr.json').read_text())['chosen'][arm]
    return json.loads((OUT / 'chosen_lr.json').read_text())['chosen'][str(w)][arm]


def first_below(acc, mask_fn):
    for d in range(1, 32):
        mk = mask_fn(d)
        if mk.sum() >= MIN_N and acc[mk].mean() < FAIL:
            return d
    return None


def fmt(v):
    return '  none' if v is None else f'{v:6d}'


def main():
    x = make_c1()['test'][0]
    ann = annotate(x)
    mem, dep, lag = ann['memory'], ann['depth'], ann['lag']
    res = {}
    corr = {}
    for w in WIDTHS:
        for arm in ARMS:
            lr = rate(w, arm)
            rows = []
            for s in SEEDS:
                tag = f'{arm}_s{s}_lr{lr:g}'
                z = np.load(run_dir(w) / f'{tag}_correct.npz')
                assert (z['test_memory'] == mem).all()
                c = z['test_correct']
                corr[(w, arm, s)] = c
                j = json.loads((run_dir(w) / f'{tag}.json').read_text())
                row = dict(seed=s, val=j['val']['loss'], test=j['test']['loss'],
                           deep_top=j['deep']['memory']['acc'],
                           deep_10_12=j['deep']['memory']['by_depth']['10-12'][1])
                for k, (lo, hi) in DIST.items():
                    row[f'fail_{k}'] = first_below(
                        c, lambda d, lo=lo, hi=hi: mem & (dep == d) & (lag >= lo) & (lag <= hi))
                row['min_pooled'] = min(c[mem & (dep == d)].mean() for d in range(1, 32)
                                        if (mem & (dep == d)).sum() >= MIN_N)
                if arm == 'sarfg':
                    sd = torch.load(run_dir(w) / f'{tag}.pt', map_location='cpu')
                    row['damping'] = float(F.softplus(sd['raw_gamma']))
                rows.append(row)
            res[f'{w}|{arm}'] = dict(lr=lr, seeds=rows)

    say('Stage C2 seed by seed (an analysis added after the results, not part of the calls)')
    say('')
    say('Failure depth per seed (first depth below 0.90, cells of at least 100 memory positions), lowest pooled')
    say('accuracy, validation and test loss, top accuracy on the Gen 1 deep test (all depths; depths 10 to 12)')
    say('  width  arm    seed  pooled   2-7   8-15  16-31  32-63   lowest    val    test   deep  deep10-12  damping')
    for w in WIDTHS:
        for arm in ARMS:
            for r in res[f'{w}|{arm}']['seeds']:
                dmp = f'{r["damping"]:.3f}' if 'damping' in r else '   -'
                say(f'  {w:5d}  {arm:6s} {r["seed"]:4d}  {fmt(r["fail_pooled"])} {fmt(r["fail_2-7"])}'
                    f' {fmt(r["fail_8-15"])} {fmt(r["fail_16-31"])} {fmt(r["fail_32-63"])}'
                    f'   {r["min_pooled"]:.3f}  {r["val"]:.3f}  {r["test"]:.3f}  {r["deep_top"]:.3f}'
                    f'      {r["deep_10_12"]:.3f}    {dmp}')
        say('')

    cells = {}
    for w in WIDTHS:
        for arm in ARMS:
            for dlo, dhi in DEPTH_BINS:
                for llo, lhi in LAG_BINS:
                    mk = mem & (dep >= dlo) & (dep <= dhi) & (lag >= llo) & (lag <= lhi)
                    n = int(mk.sum())
                    a = float(np.median([corr[(w, arm, s)][mk].mean() for s in SEEDS])) if n >= MIN_N else None
                    cells[f'{w}|{arm}|{dlo}-{dhi}|{llo}-{lhi}'] = (n, a)

    for arm in ['r6h1g', 'lstm', 'sarfg']:
        say(f'{arm}: median top accuracy by depth (rows) and distance back to the top (columns)')
        for w in WIDTHS:
            say(f'  width {w}')
            say('    depth     ' + ''.join(f'{f"{lo}-{hi}":>9s}' for lo, hi in LAG_BINS))
            for dlo, dhi in DEPTH_BINS:
                vals = [cells[f'{w}|{arm}|{dlo}-{dhi}|{llo}-{lhi}'][1] for llo, lhi in LAG_BINS]
                say(f'    {f"{dlo}-{dhi}":8s}  ' + ''.join(f'{"-" if v is None else f"{v:.3f}":>9s}' for v in vals))
        say('')

    say('Where R6.h.1 is below 0.90: the transformer and the LSTM of the same width in the same cell')
    say('  width  depth   distance   n       r6h1g    gpt     lstm')
    for w in WIDTHS:
        for dlo, dhi in DEPTH_BINS:
            for llo, lhi in LAG_BINS:
                k = f'{dlo}-{dhi}|{llo}-{lhi}'
                n, a = cells[f'{w}|r6h1g|{k}']
                if a is not None and a < FAIL:
                    g, lst = cells[f'{w}|gpt|{k}'][1], cells[f'{w}|lstm|{k}'][1]
                    say(f'  {w:5d}  {f"{dlo}-{dhi}":6s}  {f"{llo}-{lhi}":8s}  {n:6d}   {a:.3f}   {g:.3f}   {lst:.3f}')
    res['cells'] = {k: list(v) for k, v in cells.items()}
    (OUT / 'by_seed.json').write_text(json.dumps(res, indent=1, default=str))
    (OUT / 'by_seed_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
