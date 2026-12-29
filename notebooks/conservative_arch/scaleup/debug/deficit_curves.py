#!/usr/bin/env python3
"""How far an arm trails its twin over a run, in three measures, from the two logs (2026-12-28).

    python3 deficit_curves.py --pair NAME ARM_LOG TWIN_LOG [--pair NAME ARM_LOG TWIN_LOG ...] --out OUT.json

Each log is a training_log.jsonl (records with 'step' and 'val_ppl' or 'train_loss') or a run's printed output
(lines '>>> EVAL step 15,000  val_loss=...  val_ppl=...' and 'step  15000/32500  ntp=...  lr=...'). An arm and its
twin share the seed, the training batches and the evaluation windows, so a difference at one step is paired.

Per pair the script writes, to OUT.json and to a table on stdout:

  val gap     at every evaluation step both logs hold: ln(PPL_arm / PPL_twin), in nats per token.
  train gap   the training loss of the arm minus the twin's at the same logged step (the same batch), averaged over
              bins of 1,000 steps centred on each multiple of 1,000; mean and standard error over the bin's logged
              steps. Twenty paired readings per bin against one per evaluation: a check of the val gap that does not
              depend on the evaluation windows.
  slope       least-squares slope of the val gap and of the train gap on the step, in nats per 1,000 steps, over
              each range of --slopes.
  steps behind  the step at which the twin had the loss the arm has at step s. Both training-loss curves are
              smoothed by a least-squares fit L(s) = a + b ln s + c (ln s)^2 to the logged training losses of the
              stable phase of the learning rate (--fit-from to --fit-to), and the twin's fit is inverted on a grid
              of 10 steps. Reported as that step and as its ratio to s. It is defined only while the learning rate
              is constant: once it decays, the two runs are no longer on one curve read at two times.

The logs' own contents are not copied: only steps and losses go to the output, and only the logs' file names.
"""
import argparse, json, math, re
from pathlib import Path

import numpy as np


def load(path):
    val, tr = {}, {}
    with open(path, errors='replace') as f:
        for line in f:
            if line.lstrip().startswith('{'):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if 'step' in r and 'val_ppl' in r:
                    val[int(r['step'])] = math.log(float(r['val_ppl']))
                if 'step' in r and 'train_loss' in r:
                    tr[int(r['step'])] = float(r['train_loss'])
                continue
            m = re.match(r'\s*>>> EVAL step ([\d,]+)\s+val_loss=\S+\s+val_ppl=([\d.]+)', line)
            if m:
                val[int(m.group(1).replace(',', ''))] = math.log(float(m.group(2)))
                continue
            m = re.match(r'\s*step\s+(\d+)/\d+\s+ntp=([\d.]+)', line)
            if m:
                tr[int(m.group(1))] = float(m.group(2))
    return val, tr


def paired(a, b):
    st = sorted(set(a) & set(b))
    return np.array(st), np.array([a[s] - b[s] for s in st])


ap = argparse.ArgumentParser()
ap.add_argument('--pair', nargs=3, action='append', required=True, metavar=('NAME', 'ARM_LOG', 'TWIN_LOG'))
ap.add_argument('--out', required=True)
ap.add_argument('--fit-from', type=int, default=3000)
ap.add_argument('--fit-to', type=int, default=21000)
ap.add_argument('--slopes', default='5000-19500,10000-19500,15000-19500')
a = ap.parse_args()
ranges = [tuple(int(x) for x in r.split('-')) for r in a.slopes.split(',')]

out = {'fit_range': [a.fit_from, a.fit_to], 'pairs': {}}
for name, arm_log, twin_log in a.pair:
    (av, at), (tv, tt) = load(arm_log), load(twin_log)
    vs, vg = paired(av, tv)
    ts, tg = paired(at, tt)
    P = {'arm_log': Path(arm_log).name, 'twin_log': Path(twin_log).name, 'last_step': int(max(at)),
         'val_steps': vs.tolist(), 'val_gap': [round(float(x), 5) for x in vg],
         'arm_val_ppl': [round(math.exp(av[s]), 2) for s in vs], 'twin_val_ppl': [round(math.exp(tv[s]), 2) for s in vs]}
    bins = []
    for c in range(1000, int(ts.max()) + 1, 1000):
        m = (ts > c - 500) & (ts <= c + 500)
        if m.sum() >= 15:
            bins.append([c, round(float(tg[m].mean()), 5), round(float(tg[m].std(ddof=1) / math.sqrt(m.sum())), 5), int(m.sum())])
    P['train_bins'] = bins
    P['slopes'] = {}
    for lo, hi in ranges:
        hi_ = min(hi, int(vs.max()))
        mv, mt = (vs >= lo) & (vs <= hi_), (ts >= lo) & (ts <= hi_)
        P['slopes'][f'{lo}-{hi_}'] = {'val': round(float(np.polyfit(vs[mv] / 1000, vg[mv], 1)[0]), 5),
                                     'train': round(float(np.polyfit(ts[mt] / 1000, tg[mt], 1)[0]), 5)}
    fit = {}
    for lab, X in (('arm', at), ('twin', tt)):
        st = np.array(sorted(k for k in X if a.fit_from <= k <= a.fit_to))
        y = np.array([X[k] for k in st])
        p = np.polyfit(np.log(st), y, 2)
        fit[lab] = {'coef': [float(c) for c in p], 'n': int(len(st)), 'resid_sd': round(float(np.std(y - np.polyval(p, np.log(st)))), 4)}
    P['fit'] = fit
    grid = np.arange(1000, a.fit_to + 1, 10.0)
    twin_curve = np.polyval(fit['twin']['coef'], np.log(grid))
    top = min(a.fit_to, P['last_step'])
    behind = []
    for s0 in range(4000, top + 1, 500):
        la = np.polyval(fit['arm']['coef'], math.log(s0))
        s1 = float(grid[int(np.argmin(np.abs(twin_curve - la)))])
        behind.append([s0, int(s1), round(s1 / s0, 4)])
    if behind[-1][0] != top:
        la = np.polyval(fit['arm']['coef'], math.log(top))
        s1 = float(grid[int(np.argmin(np.abs(twin_curve - la)))])
        behind.append([top, int(s1), round(s1 / top, 4)])
    P['steps_behind'] = behind
    out['pairs'][name] = P

    print(f'\n== {name}: {P["arm_log"]}  against  {P["twin_log"]}')
    print(f'{"step":>7} {"arm ppl":>9} {"twin ppl":>9} {"val gap":>9} {"train gap (se)":>16} {"twin step, same loss":>22}')
    tb = {b[0]: b for b in bins}
    bh = {b[0]: b for b in behind}
    for s, g, pa, pt in zip(P['val_steps'], P['val_gap'], P['arm_val_ppl'], P['twin_val_ppl']):
        if s % 1000 and s != P['val_steps'][-1]:
            continue
        t = f'{tb[s][1]:+.3f} ({tb[s][2]:.3f})' if s in tb else ''
        b = f'{bh[s][1]:>8,} (x{bh[s][2]:.2f})' if s in bh else ''
        print(f'{s:>7,} {pa:9.2f} {pt:9.2f} {g:+9.3f} {t:>16} {b:>22}')
    for k, v in P['slopes'].items():
        print(f'  slope {k}: val {1000 * v["val"]:.2f}, train {1000 * v["train"]:.2f} thousandths of a nat per 1,000 steps')
    print(f'  fits: arm resid sd {fit["arm"]["resid_sd"]} over {fit["arm"]["n"]} steps, twin {fit["twin"]["resid_sd"]} over {fit["twin"]["n"]}')

Path(a.out).write_text(json.dumps(out, indent=1))
print(f'\nwrote {a.out}')
