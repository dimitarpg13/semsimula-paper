"""
Score stage B of the test of where the v0 models fail (note section 4.3): calls WF4 to WF6, the learning rates kept,
and the failure depth of the new arms on the extrapolation strings against the analytical estimate.

    python3 score_b.py   ->   results/stage_b.json, results/stage_b_output.txt

Run after queue_wf.py has finished (and stage_a.py, for the parents' numbers).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GEN1 = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GEN1))
from dyck_tasks import annotate, top_correct                         # noqa: E402
from wf_arms import build                                             # noqa: E402
from wf_strings import make_a2                                        # noqa: E402
from stage_a import logits_for, d_star, FAIL, HALF, A2_DEPTH_BINS, med   # noqa: E402

OUT = HERE / 'results'
CACHE = OUT / 'stage_b'
CACHE.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
LF = GEN1 / 'results/logfreq_surprisal.npy'
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def deep_bin(root, arm, lr, key='10-12'):
    vals = []
    for s in SEEDS:
        p = root / 'main' / f'{arm}_s{s}_lr{lr:g}.json'
        if p.exists():
            r = json.loads(p.read_text())
            vals.append(r['deep']['memory']['by_depth'][key][1] if r['status'] == 'ok' else None)
        else:
            vals.append(None)
    return vals


def a2_eval(arm, lr, xa, anna):
    mem, dep = anna['memory'], anna['depth']
    per_seed = []
    for s in SEEDS:
        pt = OUT / 'main' / f'{arm}_s{s}_lr{lr:g}.pt'
        if not pt.exists():
            continue
        f = CACHE / f'{arm}_s{s}_lr{lr:g}.npz'
        if f.exists():
            corr = np.load(f)['corr_a']
        else:
            m = build(arm, LF)
            m.load_state_dict(torch.load(pt, map_location='cpu'))
            m.eval()
            corr = top_correct(logits_for(m, arm, xa), anna)
            np.savez_compressed(f, corr_a=corr)
            say(f'  evaluated {arm} seed {s} on A2')
        per_seed.append(corr)
    depth = {}
    for d in range(1, 32):
        mk = mem & (dep == d)
        depth[str(d)] = (int(mk.sum()), med([float(c[mk].mean()) for c in per_seed]),
                         [float(c[mk].mean()) for c in per_seed])
    bins = {}
    for lo, hi in A2_DEPTH_BINS:
        mk = mem & (dep >= lo) & (dep <= hi)
        bins[f'{lo}-{hi}'] = (int(mk.sum()), med([float(c[mk].mean()) for c in per_seed]))
    d_fail = next((d for d in range(1, 32) if depth[str(d)][1] is not None and depth[str(d)][1] < FAIL), None)
    d_half = next((d for d in range(1, 32) if depth[str(d)][1] is not None and depth[str(d)][1] < HALF), None)
    return dict(n_seeds=len(per_seed), a2_depth=depth, a2_bins=bins, d_fail=d_fail, d_half=d_half)


def main():
    torch.set_num_threads(4)
    ch = json.loads((OUT / 'chosen_lr.json').read_text())
    chosen = {k: (None if v is None else float(v)) for k, v in ch['chosen'].items()}
    res = dict(chosen=chosen, select=ch['select'], arms={})

    sarfg_base = deep_bin(GEN1 / 'results', 'sarfg', 3e-3)
    r6_base = deep_bin(GEN1 / 'results', 'r6h1g', 3e-3)
    res['parents'] = dict(sarfg=dict(per_seed=sarfg_base, median=med(sarfg_base)),
                          r6h1g=dict(per_seed=r6_base, median=med(r6_base)))

    xa, _, _ = make_a2()
    anna = annotate(xa)
    est = dict(sarfg_g030=d_star(0.30), r6h1g_g100=d_star(1.0), sarfg=None)
    for arm in ('sarfg_g030', 'r6h1g_g100', 'sarfg'):
        lr = chosen.get(arm)
        if lr is None or (arm == 'sarfg' and lr != 1e-2):
            continue
        vals = deep_bin(OUT, arm, lr)
        r = dict(lr=lr, deep_10_12=vals, deep_10_12_median=med(vals))
        r.update(a2_eval(arm, lr, xa, anna))
        r['d_star'] = est[arm]
        res['arms'][arm] = r

    calls = {}
    a = res['arms'].get('sarfg_g030')
    calls['WF4'] = None if a is None else dict(value=a['deep_10_12_median'], hit=a['deep_10_12_median'] >= FAIL)
    a = res['arms'].get('r6h1g_g100')
    calls['WF5'] = None if a is None else dict(value=a['deep_10_12_median'], hit=a['deep_10_12_median'] < FAIL)
    a = res['arms'].get('sarfg')
    if chosen.get('sarfg') != 1e-2:
        calls['WF6'] = dict(void=True, kept=chosen.get('sarfg'))
    elif a is not None:
        calls['WF6'] = dict(value=a['deep_10_12_median'], base=res['parents']['sarfg']['median'],
                            hit=a['deep_10_12_median'] - res['parents']['sarfg']['median'] >= 0.10)
    res['calls'] = calls

    say('Stage B of the test of where the v0 models fail')
    say('')
    say('Learning-rate selection (validation loss after 1,000 steps, seed 0)')
    for arm, tab in ch['select'].items():
        say(f'  {arm:11s} ' + '  '.join(f'{lr}: {v["loss"]:.4f}' for lr, v in tab.items())
            + f'   kept {chosen[arm]:g}')
    say('')
    say(f'Parents (Gen 1, 3e-3), deep test depths 10-12: sarfg {res["parents"]["sarfg"]["median"]:.3f}, '
        f'r6h1g {res["parents"]["r6h1g"]["median"]:.3f}')
    for arm, r in res['arms'].items():
        say(f'  {arm:11s} lr {r["lr"]:g}  deep test depths 10-12 per seed '
            + ', '.join('-' if v is None else f'{v:.3f}' for v in r['deep_10_12'])
            + f'  median {r["deep_10_12_median"]:.3f}')
    say('')
    say('Extrapolation strings, median top accuracy by depth bin')
    say('  ' + ' ' * 12 + ''.join(f'{f"{lo}-{hi}":>8}' for lo, hi in A2_DEPTH_BINS))
    for arm, r in res['arms'].items():
        say(f'  {arm:11s} ' + ''.join(f'{r["a2_bins"][f"{lo}-{hi}"][1]:8.3f}' for lo, hi in A2_DEPTH_BINS))
    say('')
    say('Failure depth (first depth below 0.90) and halfway depth (below 0.75) against the estimate')
    for arm, r in res['arms'].items():
        ds = '   -  ' if r['d_star'] is None else f'{r["d_star"]:6.2f}'
        say(f'  {arm:11s} D_fail {str(r["d_fail"]):>4s}   D_half {str(r["d_half"]):>4s}   D* {ds}')
    say('')
    say('Calls')
    for k, v in calls.items():
        if v is None:
            say(f'  {k}: not available')
        elif v.get('void'):
            say(f'  {k}: VOID (sarfg keeps {v["kept"]:g}, not 1e-2)')
        else:
            extra = f' (base {v["base"]:.3f})' if 'base' in v else ''
            say(f'  {k}: {v["value"]:.3f}{extra}  {"HIT" if v["hit"] else "MISS"}')

    (OUT / 'stage_b.json').write_text(json.dumps(res, indent=1))
    (OUT / 'stage_b_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
