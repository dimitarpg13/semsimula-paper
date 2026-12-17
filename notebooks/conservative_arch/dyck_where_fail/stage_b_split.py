"""
Stage B inside the trained depth (note section 6.2; an analysis added after the results, not part of the calls).

The failure depth on the extrapolation strings is confounded by positions that follow an excursion beyond the
trained depth (see stage_a_split.py). This script reads the stage B models only where that cannot happen, at memory
depths 1 to 11:

  deep test  the Gen 1 deep test (random walk, deepest nesting 5 to 12)
  control    extrapolation strings whose deepest nesting is at most 12

with the Gen 1 parents (learning rate 3e-3) beside them, and the damping each model ends with (softplus of
raw_gamma for the SARF-faithful arms; the fixed value for R6.h.1). Medians over the three seeds. It also gives,
per model, the first depth at which each family falls below 0.90 and below 0.75.

    python3 stage_b_split.py   ->   results/stage_b_split.json, results/stage_b_split_output.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
GEN1 = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GEN1))
from dyck_tasks import annotate, DYCK_CFG, generate_depth_controlled_dataset   # noqa: E402
from wf_strings import make_a2                                                  # noqa: E402
from stage_a import d_star                                                      # noqa: E402

OUT = HERE / 'results'
SEEDS = [0, 1, 2]
TRAIN_DEPTH = 12
FAIL, HALF = 0.90, 0.75
# name, where the run lives, learning rate, the A2 cache
MODELS = [
    ('sarfg (parent)', GEN1 / 'results/main', 'sarfg', 0.003, OUT / 'stage_a' / 'sarfg_s{s}.npz'),
    ('sarfg 1e-2', OUT / 'main', 'sarfg', 0.01, OUT / 'stage_b' / 'sarfg_s{s}_lr0.01.npz'),
    ('sarfg_g030', OUT / 'main', 'sarfg_g030', 0.01, OUT / 'stage_b' / 'sarfg_g030_s{s}_lr0.01.npz'),
    ('r6h1g (parent)', GEN1 / 'results/main', 'r6h1g', 0.003, OUT / 'stage_a' / 'r6h1g_s{s}.npz'),
    ('r6h1g_g100', OUT / 'main', 'r6h1g_g100', 0.003, OUT / 'stage_b' / 'r6h1g_g100_s{s}_lr0.003.npz'),
]
FIXED = {'r6h1g': 0.30, 'r6h1g_g100': 1.0}
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def first_below(acc: dict, thr: float):
    for d in range(1, 12):
        if acc[d] is not None and acc[d] < thr:
            return d
    return None


def main():
    xa, _, dmax = make_a2()
    ann = annotate(xa)
    control = ann['memory'] & (dmax <= TRAIN_DEPTH)[:, None]
    xdp, _, _ = generate_depth_controlled_dataset(DYCK_CFG, 2000, min_depth=5, max_depth=12, seed=2000)
    annd = annotate(xdp)

    res = {}
    for name, where, arm, lr, a2 in MODELS:
        tag = [f'{arm}_s{s}_lr{lr:g}' for s in SEEDS]
        deep = [np.load(where / f'{t}_correct.npz')['deep_correct'] for t in tag]
        corr = [np.load(str(a2).format(s=s))['corr_a'] for s in SEEDS]
        if arm in FIXED:
            gam = [FIXED[arm]] * 3
        else:
            gam = [float(F.softplus(torch.load(where / f'{t}.pt', map_location='cpu')['raw_gamma'])) for t in tag]
        r = dict(lr=lr, gamma=gam, d_star=d_star(float(np.median(gam))), deep_test={}, control={})
        for d in range(1, 12):
            mk = annd['memory'] & (annd['depth'] == d)
            r['deep_test'][d] = (int(mk.sum()), float(np.median([c[mk].mean() for c in deep])))
            mk = control & (ann['depth'] == d)
            n = int(mk.sum())
            r['control'][d] = (n, float(np.median([c[mk].mean() for c in corr])) if n >= 50 else None)
        for fam in ('deep_test', 'control'):
            acc = {d: r[fam][d][1] for d in range(1, 12)}
            r[f'{fam}_fail'] = first_below(acc, FAIL)
            r[f'{fam}_half'] = first_below(acc, HALF)
        res[name] = r

    say('Stage B inside the trained depth: median top accuracy at memory depths 1 to 11 (n memory positions)')
    say('  deep test: the Gen 1 deep test; control: extrapolation strings never nested deeper than 12.')
    say('  A control cell needs at least 50 positions. Fail: first depth below 0.90; half: below 0.75.')
    for name, r in res.items():
        g = ', '.join(f'{x:.3f}' for x in r['gamma'])
        say('')
        say(f'  {name}   lr {r["lr"]:g}   damping per seed {g}   estimate D* {r["d_star"]:.2f}')
        say('    depth   deep test         control')
        for d in range(1, 12):
            cells = []
            for fam in ('deep_test', 'control'):
                n, a = r[fam][d]
                cells.append(f'{"  -  " if a is None else f"{a:.3f}"} ({n:5d})')
            say(f'    {d:5d}   ' + '   '.join(cells))
        for fam in ('deep_test', 'control'):
            f, h = r[f'{fam}_fail'], r[f'{fam}_half']
            say(f'    {fam:9s}  fail {"> 11" if f is None else f}   half {"> 11" if h is None else h}')
    (OUT / 'stage_b_split.json').write_text(json.dumps(res, indent=1))
    (OUT / 'stage_b_split_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
