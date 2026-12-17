"""
Stage A2 split by what the string did before each position (note section 6.1; an analysis added after the
results, not part of the calls).

A memory position at depth d follows a stack of d + 1, so in training (deepest nesting 12) memory positions reach
depth 11 at most. On the extrapolation strings a position at a shallow depth can come after the string went deeper
than 12. Three groups of memory positions at depths 1 to 11:

  control   in strings whose deepest nesting is at most 12 (maximum depth 5 to 12): never beyond training
  before    in deeper strings, before the stack first exceeds 12
  after     in deeper strings, after the stack has exceeded 12

and, for comparison, the Gen 1 deep test at the same depths. Medians over the three seeds.

    python3 stage_a_split.py   ->   results/stage_a_split.json, results/stage_a_split_output.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEN1 = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GEN1))
from dyck_tasks import annotate, DYCK_CFG, generate_depth_controlled_dataset   # noqa: E402
from wf_strings import make_a2                                                  # noqa: E402

OUT = HERE / 'results'
ARMS = ['sarfg', 'r6h1g', 'sarf', 'r6h1', 'gpt', 'lstm']
SEEDS = [0, 1, 2]
TRAIN_DEPTH = 12
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def main():
    xa, _, dmax = make_a2()
    ann = annotate(xa)
    mem, dep = ann['memory'], ann['depth']
    exceeded = np.maximum.accumulate(dep, axis=1) > TRAIN_DEPTH          # the stack has gone beyond 12 by here
    deep_string = (dmax > TRAIN_DEPTH)[:, None]
    groups = dict(control=mem & ~deep_string, before=mem & deep_string & ~exceeded,
                  after=mem & deep_string & exceeded)
    xdp, _, _ = generate_depth_controlled_dataset(DYCK_CFG, 2000, min_depth=5, max_depth=12, seed=2000)
    annd = annotate(xdp)

    res = {}
    for arm in ARMS:
        corr = [np.load(OUT / 'stage_a' / f'{arm}_s{s}.npz')['corr_a'] for s in SEEDS]
        deep = [np.load(GEN1 / 'results/main' / f'{arm}_s{s}_lr0.003_correct.npz')['deep_correct'] for s in SEEDS]
        r = {}
        for d in range(1, 12):
            row = {}
            for g, m in groups.items():
                mk = m & (dep == d)
                n = int(mk.sum())
                row[g] = (n, float(np.median([c[mk].mean() for c in corr])) if n >= 50 else None)
            mk = annd['memory'] & (annd['depth'] == d)
            row['deep_test'] = (int(mk.sum()), float(np.median([c[mk].mean() for c in deep])))
            r[str(d)] = row
        res[arm] = r

    say('Stage A2 split by what the string did before the position (median top accuracy; n memory positions)')
    say('  control: strings never deeper than 12; before / after: deeper strings, before / after the stack first')
    say('  exceeds 12; deep test: the Gen 1 deep test. A cell needs at least 50 positions.')
    for arm in ARMS:
        say('')
        say(f'  {arm}')
        say('    depth   deep test     control      before       after')
        for d in range(1, 12):
            row = res[arm][str(d)]
            cells = []
            for g in ('deep_test', 'control', 'before', 'after'):
                n, a = row[g]
                cells.append(f'{"  -  " if a is None else f"{a:.3f}"} ({n:5d})')
            say(f'    {d:5d}   ' + '  '.join(cells))
    (OUT / 'stage_a_split.json').write_text(json.dumps(res, indent=1))
    (OUT / 'stage_a_split_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
