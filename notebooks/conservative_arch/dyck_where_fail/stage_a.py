"""
Stage A of the test of where the v0 models fail (note sections 4.1 and 4.3): no training, the saved Gen 1 models.

  A1  top accuracy on the Gen 1 deep test by depth and by position in the string (scores WF1)
  A2  top accuracy on the extrapolation strings (wf_strings.py: 64 brackets, maximum depth 5 to 32) at every depth
      from 1 to 31 (scores WF2, WF3; gives the measured failure depth of each arm)

Every number is the median over the three seeds of a per-seed accuracy (memory positions pooled within the bin).
The analytical estimate of section 2.2 of the note is computed for each arm from its damping (trained or fixed).

    python3 stage_a.py   ->   results/stage_a.json, results/stage_a_output.txt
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
GEN1 = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GEN1))
from dyck_tasks import (annotate, top_correct, bag_bound_positions, DYCK_CFG,           # noqa: E402
                        generate_depth_controlled_dataset)
from wf_arms import build, SPLM_ARMS                                                     # noqa: E402
from wf_strings import make_a2                                                           # noqa: E402

OUT = HERE / 'results'
CACHE = OUT / 'stage_a'
CACHE.mkdir(parents=True, exist_ok=True)
ARMS_A = ['sarfg', 'r6h1g', 'sarf', 'r6h1', 'gpt', 'lstm']   # scored: sarfg, r6h1g; the rest reported only
SEEDS = [0, 1, 2]
FAIL, HALF = 0.90, 0.75                                      # failure threshold of the calls; halfway to chance
POS_BINS = [(1, 16), (17, 32), (33, 48), (49, 64)]
DEEP_DEPTH_BINS = [(1, 1), (2, 2), (3, 4), (5, 6), (7, 9), (10, 12)]
A2_DEPTH_BINS = DEEP_DEPTH_BINS + [(13, 16), (17, 20), (21, 24), (25, 32)]
MIN_POS = 200
WIDTH, LM_OVER_DELTA = 64, 100.0                             # the estimate's width and resolution (L_M / delta)
LF = GEN1 / 'results/logfreq_surprisal.npy'
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def d_star(gamma, d=WIDTH):
    """The estimate of Expressivity_Bounds_For_v0_Simulator.md section 7 (last display):
    D* = d log2(L_M/delta) / (log2 n + d gamma / ln 2), n = 2."""
    return d * math.log2(LM_OVER_DELTA) / (1.0 + d * gamma / math.log(2))


def load(arm, seed):
    model = build(arm, LF)
    sd = torch.load(GEN1 / 'results/main' / f'{arm}_s{seed}_lr0.003.pt', map_location='cpu')
    model.load_state_dict(sd)
    model.eval()
    return model


def damping_of(model):
    g = getattr(model, 'gamma', None)
    return None if g is None else float(g)


def logits_for(model, arm, x, bs=200):
    out = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i:i + bs])
        if arm in SPLM_ARMS:
            with torch.enable_grad():
                lg, _ = model(xb)
        else:
            with torch.no_grad():
                lg, _ = model(xb)
        out.append(lg.detach().float().numpy())
    return np.concatenate(out)


def acc(corr, mask):
    n = int(mask.sum())
    return (n, float(corr[mask].mean()) if n else None)


def med(vals):
    v = [x for x in vals if x is not None]
    return float(np.median(v)) if v else None


def main():
    torch.set_num_threads(4)
    res = dict(threshold_fail=FAIL, threshold_half=HALF, arms={})

    # ---------------------------------------------------------------- data
    xdp, _, _ = generate_depth_controlled_dataset(DYCK_CFG, 2000, min_depth=5, max_depth=12, seed=2000)
    annd = annotate(xdp)
    xa, ya, dmax = make_a2()
    anna = annotate(xa)
    pos = np.broadcast_to(np.arange(xa.shape[1]), xa.shape)
    posd = np.broadcast_to(np.arange(xdp.shape[1]), xdp.shape)
    bag_a = bag_bound_positions(anna)
    mem_a, dep_a = anna['memory'], anna['depth']
    mem_d, dep_d = annd['memory'], annd['depth']
    res['counts_only_a2'] = {str(d): float(bag_a[mem_a & (dep_a == d)].mean()) for d in range(1, 32)}

    for arm in ARMS_A:
        per_seed = []
        for s in SEEDS:
            f = CACHE / f'{arm}_s{s}.npz'
            if f.exists():
                z = np.load(f)
                corr_a, gam = z['corr_a'], (float(z['gamma']) if z['gamma'].size and not np.isnan(z['gamma']) else None)
            else:
                m = load(arm, s)
                gam = damping_of(m)
                corr_a = top_correct(logits_for(m, arm, xa), anna)
                np.savez_compressed(f, corr_a=corr_a, gamma=np.array(np.nan if gam is None else gam))
                say(f'  evaluated {arm} seed {s} on A2 ({len(xa)} strings)')
            zd = np.load(GEN1 / 'results/main' / f'{arm}_s{s}_lr0.003_correct.npz')
            corr_d = zd['deep_correct']                      # correct & memory, on the deep test
            assert (zd['deep_memory'] == mem_d).all()
            per_seed.append(dict(gamma=gam, corr_a=corr_a, corr_d=corr_d))

        r = dict(gamma=[p['gamma'] for p in per_seed])
        g = med(r['gamma'])
        r['d_star'] = None if g is None else d_star(g)
        r['d_star_per_seed'] = [None if p['gamma'] is None else d_star(p['gamma']) for p in per_seed]

        # A1: deep test, depth bin x position bin
        a1 = {}
        for lo, hi in DEEP_DEPTH_BINS:
            for plo, phi in POS_BINS:
                m = mem_d & (dep_d >= lo) & (dep_d <= hi) & (posd >= plo) & (posd <= phi)
                vals = [acc(p['corr_d'], m) for p in per_seed]
                a1[f'd{lo}-{hi}|p{plo}-{phi}'] = (vals[0][0], med([v[1] for v in vals]), [v[1] for v in vals])
            m = mem_d & (dep_d >= lo) & (dep_d <= hi)
            vals = [acc(p['corr_d'], m) for p in per_seed]
            a1[f'd{lo}-{hi}'] = (vals[0][0], med([v[1] for v in vals]), [v[1] for v in vals])
        r['a1'] = a1

        # A2: every depth, and depth bins
        a2d, a2b = {}, {}
        for d in range(1, 32):
            m = mem_a & (dep_a == d)
            vals = [acc(p['corr_a'], m) for p in per_seed]
            a2d[str(d)] = (vals[0][0], med([v[1] for v in vals]), [v[1] for v in vals])
        for lo, hi in A2_DEPTH_BINS:
            m = mem_a & (dep_a >= lo) & (dep_a <= hi)
            vals = [acc(p['corr_a'], m) for p in per_seed]
            a2b[f'{lo}-{hi}'] = (vals[0][0], med([v[1] for v in vals]), [v[1] for v in vals])
        r['a2_depth'], r['a2_bins'] = a2d, a2b
        r['d_fail'] = next((d for d in range(1, 32) if a2d[str(d)][1] < FAIL), None)
        r['d_half'] = next((d for d in range(1, 32) if a2d[str(d)][1] < HALF), None)
        # A2 by depth bin x position bin (reported, as a check on A1)
        a2p = {}
        for lo, hi in [(5, 6), (7, 9), (10, 12), (13, 16)]:
            for plo, phi in POS_BINS:
                m = mem_a & (dep_a >= lo) & (dep_a <= hi) & (pos >= plo) & (pos <= phi)
                vals = [acc(p['corr_a'], m) for p in per_seed]
                a2p[f'd{lo}-{hi}|p{plo}-{phi}'] = (vals[0][0], med([v[1] for v in vals]))
        r['a2_pos'] = a2p
        res['arms'][arm] = r

    # ---------------------------------------------------------------- calls
    sg, rg = res['arms']['sarfg'], res['arms']['r6h1g']
    wf1 = {}
    for lo, hi in [(5, 6), (7, 9)]:
        keep = [(plo, phi) for plo, phi in POS_BINS if sg['a1'][f'd{lo}-{hi}|p{plo}-{phi}'][0] >= MIN_POS]
        first, last = keep[0], keep[-1]
        a_first = sg['a1'][f'd{lo}-{hi}|p{first[0]}-{first[1]}'][1]
        a_last = sg['a1'][f'd{lo}-{hi}|p{last[0]}-{last[1]}'][1]
        wf1[f'{lo}-{hi}'] = dict(first=f'{first[0]}-{first[1]}', last=f'{last[0]}-{last[1]}', acc_first=a_first,
                                 acc_last=a_last, drop=a_first - a_last)
    calls = dict(
        WF1=dict(detail=wf1, hit=all(v['drop'] >= 0.10 for v in wf1.values())),
        WF2=dict(value=rg['a2_bins']['13-16'][1], hit=rg['a2_bins']['13-16'][1] >= FAIL),
        WF3=dict(value=rg['a2_bins']['25-32'][1], hit=rg['a2_bins']['25-32'][1] < FAIL),
    )
    res['calls'] = calls

    # ---------------------------------------------------------------- report
    say('Stage A of the test of where the v0 models fail')
    say('')
    say('Damping and the analytical estimate D* = 64 log2(100) / (1 + 64 gamma / ln 2)')
    for arm, r in res['arms'].items():
        if r['d_star'] is None:
            say(f'  {arm:6s} no damping (baseline)')
        else:
            say(f'  {arm:6s} damping per seed {", ".join(f"{g:.3f}" for g in r["gamma"])}  D* {r["d_star"]:.2f}')
    say('')
    say('A1  deep test, median top accuracy by depth bin (rows) and position bin (columns); n = memory positions')
    for arm in ARMS_A:
        say(f'  {arm}')
        for lo, hi in DEEP_DEPTH_BINS:
            cells = []
            for plo, phi in POS_BINS:
                n, a, _ = res['arms'][arm]['a1'][f'd{lo}-{hi}|p{plo}-{phi}']
                cells.append(f'p{plo:>2}-{phi:<2} {"  -  " if a is None else f"{a:.3f}"} (n {n:5d})')
            n, a, _ = res['arms'][arm]['a1'][f'd{lo}-{hi}']
            say(f'    d {lo:>2}-{hi:<2} all {a:.3f} | ' + ' | '.join(cells))
    say('')
    say('A2  extrapolation strings, median top accuracy by depth bin; the counts-only ceiling per depth in brackets')
    hdr = '  ' + ' ' * 7 + ''.join(f'{f"{lo}-{hi}":>8}' for lo, hi in A2_DEPTH_BINS)
    say(hdr)
    for arm in ARMS_A:
        b = res['arms'][arm]['a2_bins']
        say(f'  {arm:6s} ' + ''.join(f'{b[f"{lo}-{hi}"][1]:8.3f}' for lo, hi in A2_DEPTH_BINS))
    say('  n      ' + ''.join(f'{res["arms"]["sarfg"]["a2_bins"][f"{lo}-{hi}"][0]:8d}' for lo, hi in A2_DEPTH_BINS))
    say('')
    say('A2  median top accuracy at every depth')
    say('  depth  ' + ''.join(f'{a:>7s}' for a in ARMS_A) + '  counts-only')
    for d in range(1, 32):
        say(f'  {d:5d}  ' + ''.join(f'{res["arms"][a]["a2_depth"][str(d)][1]:7.3f}' for a in ARMS_A)
            + f'  {res["counts_only_a2"][str(d)]:.3f}')
    say('')
    say(f'Measured failure depth (first depth with median accuracy < {FAIL}) and halfway depth (< {HALF}), against D*')
    for arm in ARMS_A:
        r = res['arms'][arm]
        ds = '   -  ' if r['d_star'] is None else f'{r["d_star"]:6.2f}'
        say(f'  {arm:6s} D_fail {str(r["d_fail"]):>4s}   D_half {str(r["d_half"]):>4s}   D* {ds}')
    say('')
    say('Calls')
    for k, v in wf1.items():
        say(f'  WF1 depth {k}: positions {v["first"]} {v["acc_first"]:.3f} -> {v["last"]} {v["acc_last"]:.3f}, '
            f'drop {v["drop"]:.3f}')
    say(f'  WF1 {"HIT" if calls["WF1"]["hit"] else "MISS"} (a drop of at least 0.10 at both depth bins)')
    say(f'  WF2 R6.h.1 (context trained) at depths 13-16: {calls["WF2"]["value"]:.3f}  '
        f'{"HIT" if calls["WF2"]["hit"] else "MISS"} (at least 0.90)')
    say(f'  WF3 R6.h.1 (context trained) at depths 25-32: {calls["WF3"]["value"]:.3f}  '
        f'{"HIT" if calls["WF3"]["hit"] else "MISS"} (below 0.90)')

    (OUT / 'stage_a.json').write_text(json.dumps(res, indent=1))
    (OUT / 'stage_a_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
