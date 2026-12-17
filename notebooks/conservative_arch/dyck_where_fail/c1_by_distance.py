"""
Stage C1 by depth and by distance (note section 7.1; an analysis added after the results, not part of the calls).

On the C1 test, R6.h.1 trained on the C1 strings falls below 0.90 from depth 7, yet the same models score 0.97 to 0.99
at those depths on the Gen 1 deep test (at most 64 brackets). The C1 test strings are longer (up to 128 brackets), so
the top of the stack can be opened much further back. This script splits the memory positions of the C1 test by depth
and by the distance back to the opening bracket on top of the stack (`lag`), and, for comparison, by depth and by
position in the string. A long distance is possible only late in a string, so the position table is repeated with the
distance held short (2 to 7), and the share of memory positions with a short distance is given at every depth.
Medians over the three seeds; a cell needs at least 100 memory positions.

    python3 c1_by_distance.py   ->   results_c1/by_distance.json, results_c1/by_distance_output.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'dyck_gen1'))
from c1_data import make_c1                  # noqa: E402
from dyck_tasks import annotate               # noqa: E402

OUT = HERE / 'results_c1'
ARMS = ['r6h1g', 'sarfg', 'gpt', 'lstm']
SEEDS = [0, 1, 2]
MIN_N = 100
SHORT = (2, 7)
DEPTH_BINS = [(1, 2), (3, 4), (5, 8), (9, 16), (17, 31)]
LAG_BINS = [(2, 7), (8, 15), (16, 31), (32, 63), (64, 128)]
POS_BINS = [(1, 32), (33, 64), (65, 96), (97, 128)]
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def table(res, arm, key, bins, name):
    say(f'  {arm}: rows depth, columns {name}; median top accuracy (n memory positions)')
    say('    depth     ' + ''.join(f'{f"{lo}-{hi}":>17s}' for lo, hi in bins))
    for dlo, dhi in DEPTH_BINS:
        cells = []
        for lo, hi in bins:
            n, a = res[arm][key][f'{dlo}-{dhi}|{lo}-{hi}']
            cells.append(f'{"  -  " if a is None else f"{a:.3f}"} ({n:6d})'.rjust(17))
        say(f'    {f"{dlo}-{dhi}":8s}  ' + ''.join(cells))


def main():
    ch = json.loads((OUT / 'chosen_lr.json').read_text())['chosen']
    x = make_c1()['test'][0]
    ann = annotate(x)
    mem, dep, lag = ann['memory'], ann['depth'], ann['lag']
    pos = np.broadcast_to(np.arange(x.shape[1]), x.shape)
    res = {}
    for arm in ARMS:
        corr = [np.load(OUT / 'main' / f'{arm}_s{s}_lr{ch[arm]:g}_correct.npz')['test_correct'] for s in SEEDS]
        r = {'lag': {}, 'pos': {}, 'pos_short': {}}
        short = (lag >= SHORT[0]) & (lag <= SHORT[1])
        for key, axis, bins, extra in (('lag', lag, LAG_BINS, mem), ('pos', pos, POS_BINS, mem),
                                       ('pos_short', pos, POS_BINS, mem & short)):
            for dlo, dhi in DEPTH_BINS:
                for lo, hi in bins:
                    mk = extra & (dep >= dlo) & (dep <= dhi) & (axis >= lo) & (axis <= hi)
                    n = int(mk.sum())
                    r[key][f'{dlo}-{dhi}|{lo}-{hi}'] = (n, float(np.median([c[mk].mean() for c in corr]))
                                                        if n >= MIN_N else None)
        r['lag_only'] = {}
        for lo, hi in LAG_BINS:
            mk = mem & (lag >= lo) & (lag <= hi)
            r['lag_only'][f'{lo}-{hi}'] = (int(mk.sum()), float(np.median([c[mk].mean() for c in corr])))
        res[arm] = r
    share = {}
    for d in range(1, 32):
        md = mem & (dep == d)
        share[d] = (int(md.sum()), float((md & (lag >= SHORT[0]) & (lag <= SHORT[1])).sum() / md.sum()),
                    float(np.median(lag[md])))
    res['short_share_by_depth'] = share

    say('Stage C1 by depth and by distance back to the top of the stack (lag), and by position in the string')
    say('  An analysis added after the results. Cells need at least 100 memory positions.')
    say('')
    say('By distance alone (all depths pooled)')
    say('  arm     ' + ''.join(f'{f"{lo}-{hi}":>10s}' for lo, hi in LAG_BINS))
    for arm in ARMS:
        say(f'  {arm:6s}  ' + ''.join(f'{res[arm]["lag_only"][f"{lo}-{hi}"][1]:10.3f}' for lo, hi in LAG_BINS))
    for arm in ARMS:
        say('')
        table(res, arm, 'lag', LAG_BINS, 'distance back to the top')
    for arm in ('r6h1g', 'sarfg'):
        say('')
        table(res, arm, 'pos', POS_BINS, 'position in the string')
    for arm in ('r6h1g', 'sarfg', 'lstm'):
        say('')
        table(res, arm, 'pos_short', POS_BINS, f'position in the string, distance {SHORT[0]} to {SHORT[1]} only')
    say('')
    say(f'Share of memory positions with distance {SHORT[0]} to {SHORT[1]}, and the median distance, at every depth')
    say('  depth      n   share  median distance')
    for d, (n, sh, ml) in share.items():
        say(f'  {d:5d} {n:6d}  {sh:6.3f}  {ml:6.1f}')
    (OUT / 'by_distance.json').write_text(json.dumps(res, indent=1))
    (OUT / 'by_distance_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
