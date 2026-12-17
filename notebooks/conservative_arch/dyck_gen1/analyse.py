"""
Tables and the scoring of calls DY1 to DY11 of the Gen 1 Dyck test (note sections 5 and 6).
The thresholds below were fixed before any run.

    python3 analyse.py   ->   results/analysis_output.txt, results/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dyck_tasks import make_splits, annotate, bag_bound_positions, summarise, DEPTH_BINS, LAG_BINS  # noqa: E402
from arms import ARMS                                                                                 # noqa: E402

RES = HERE / 'results'
GEN1 = ['splm', 'sarf', 'r6h1', 'r6e', 'r6i']
NAMES = dict(splm='SPLM (original)', sarf='SARF-faithful SPLM', r6h1='R6.h.1 (K-EMA)', r6e='R6.e (LegT)', r6i='R6.i (S4D)',
             sarfg='SARF-faithful SPLM, context trained', r6h1g='R6.h.1, context trained', gpt='transformer', lstm='LSTM', ceiling='counts-only ceiling')
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def pool(entries, keys):
    """Pool (n, acc) entries over the given keys, weighted by n."""
    n = sum(entries[k][0] for k in keys if k in entries and entries[k][1] is not None)
    if n == 0:
        return 0, float('nan')
    return n, sum(entries[k][0] * entries[k][1] for k in keys if k in entries and entries[k][1] is not None) / n


def dl_keys(dbins, lbins):
    return [f'd{dl}-{dh}|l{ll}-{lh}' for dl, dh in dbins for ll, lh in lbins]


def stats(m):
    """The numbers the calls need, from one run's (or the ceiling's) deep-test memory summary."""
    bd, bl, bdl = m['by_depth'], m['by_lag'], m['by_depth_lag']
    return dict(
        acc=m['acc'],
        by_depth={k: v[1] for k, v in bd.items()},
        by_lag={k: v[1] for k, v in bl.items()},
        lag2_3=bl['2-3'][1],
        lag16_64=pool(bl, ['16-31', '32-64'])[1],
        lag2_7=pool(bl, ['2-3', '4-7'])[1],
        d34_l47=pool(bdl, dl_keys([(3, 4)], [(4, 7)]))[1],
        d712_l47=pool(bdl, dl_keys([(7, 9), (10, 12)], [(4, 7)]))[1],
        d1_4=pool(bd, ['1-1', '2-2', '3-4'])[1],
        d7_12=pool(bd, ['7-9', '10-12'])[1],
        n_by_depth={k: v[0] for k, v in bd.items()},
    )


def main():
    chosen = json.loads((RES / 'chosen_lr.json').read_text()) if (RES / 'chosen_lr.json').exists() else {}
    runs = {}
    for arm in ARMS:
        for p in sorted((RES / 'main').glob(f'{arm}_s*_lr*.json')):
            r = json.loads(p.read_text())
            if r['arm'] == arm:
                runs.setdefault(arm, []).append(r)

    x, _ = make_splits(n_train=10)['deep']
    ann = annotate(x)
    ceil = stats(summarise(bag_bound_positions(ann), ann, ann['memory']))

    say('Gen 1 Dyck test: top accuracy at memory positions (current token a closing bracket, stack not empty)')
    say(f'chosen peak learning rates: {chosen}')
    say('')
    say('Deep test (2,000 strings of depth 5 to 12), median over seeds [min, max]; status of every run')
    S = {}
    for arm in ARMS:
        rs = runs.get(arm, [])
        if not rs:
            say(f'  {NAMES[arm]:26s} no runs')
            continue
        S[arm] = [stats(r['deep']['memory']) for r in rs]
        accs = [s['acc'] for s in S[arm]]
        tests = [r['test']['memory']['acc'] for r in rs]
        nxt = [r['deep']['memory_next_close']['acc'] for r in rs]
        opn = [r['deep']['opening']['acc'] for r in rs]
        say(f'  {NAMES[arm]:26s} deep {np.median(accs):.4f} [{min(accs):.4f}, {max(accs):.4f}]   '
            f'iid test {np.median(tests):.4f}   next-is-close {np.median(nxt):.4f}   '
            f'opening positions {np.median(opn):.4f}   seeds {len(rs)}   '
            f'status {",".join(r["status"] for r in rs)}   val loss {np.median([r["val"]["loss"] for r in rs]):.4f}')
    say(f'  {NAMES["ceiling"]:26s} deep {ceil["acc"]:.4f}')

    def med(arm, key, sub=None):
        vals = [s[key] if sub is None else s[key][sub] for s in S[arm]]
        return float(np.median(vals))

    say('')
    say('By depth (deep test, median over seeds)')
    say('  ' + ' ' * 26 + ''.join(f'{f"d {lo}-{hi}":>9s}' for lo, hi in DEPTH_BINS))
    for arm in list(S) + ['ceiling']:
        vals = [ceil['by_depth'][f'{lo}-{hi}'] if arm == 'ceiling' else med(arm, 'by_depth', f'{lo}-{hi}')
                for lo, hi in DEPTH_BINS]
        say(f'  {NAMES[arm]:26s}' + ''.join(f'{v:9.4f}' for v in vals))
    say('  ' + 'positions'.ljust(26) + ''.join(f'{ceil["n_by_depth"][f"{lo}-{hi}"]:9d}' for lo, hi in DEPTH_BINS))
    say('')
    say('By lag (deep test, median over seeds)')
    say('  ' + ' ' * 26 + ''.join(f'{f"lag {lo}-{hi}":>11s}' for lo, hi in LAG_BINS))
    for arm in list(S) + ['ceiling']:
        vals = [ceil['by_lag'][f'{lo}-{hi}'] if arm == 'ceiling' else med(arm, 'by_lag', f'{lo}-{hi}')
                for lo, hi in LAG_BINS]
        say(f'  {NAMES[arm]:26s}' + ''.join(f'{v:11.4f}' for v in vals))

    say('')
    say('Calls (thresholds fixed before the runs)')
    calls = {}

    def call(name, hit, text):
        calls[name] = bool(hit)
        say(f'  {name}: {"HIT" if hit else "MISS"}  {text}')

    have = lambda *arms: all(a in S for a in arms)          # noqa: E731
    if have('splm'):
        worst = max(max(s['acc'] - ceil['acc'],
                        *[s['by_depth'][k] - ceil['by_depth'][k] for k, n in ceil['n_by_depth'].items() if n >= 500])
                    for s in S['splm'])
        call('DY1', worst <= 0.01, f'SPLM never above the counts-only ceiling by more than 0.01 '
                                    f'(largest excess over seeds and depth bins {worst:+.4f})')
        call('DY2', med('splm', 'acc') >= ceil['acc'] - 0.05,
             f'SPLM within 0.05 of the ceiling ({med("splm", "acc"):.4f} vs {ceil["acc"]:.4f})')
    if have('gpt', 'lstm'):
        ok, worst_bin = True, 1.0
        for arm in ('gpt', 'lstm'):
            ok &= med(arm, 'acc') >= 0.97
            for k in ceil['by_depth']:
                worst_bin = min(worst_bin, med(arm, 'by_depth', k))
            for k in ceil['by_lag']:
                worst_bin = min(worst_bin, med(arm, 'by_lag', k))
        ok &= worst_bin >= 0.95
        call('DY3', ok, f'transformer {med("gpt", "acc"):.4f}, LSTM {med("lstm", "acc"):.4f} (>= 0.97), '
                        f'lowest depth or lag bin {worst_bin:.4f} (>= 0.95)')
    if have('gpt', 'lstm', *GEN1):
        base = min(med('gpt', 'acc'), med('lstm', 'acc'))
        gaps = {a: base - med(a, 'acc') for a in GEN1}
        call('DY4', min(gaps.values()) >= 0.10, 'every Gen 1 arm at least 0.10 below the weaker baseline '
             f'(gaps: {", ".join(f"{a} {g:+.4f}" for a, g in gaps.items())})')
    if have('sarf'):
        call('DY5', med('sarf', 'acc') <= ceil['acc'] + 0.10,
             f'SARF-faithful SPLM at most 0.10 above the counts-only ceiling ({med("sarf", "acc"):.4f} vs {ceil["acc"]:.4f})')
    if have('r6h1'):
        drops = [s['lag2_3'] - s['lag16_64'] for s in S['r6h1']]
        call('DY6', np.median(drops) >= 0.10, f'R6.h.1 falls by at least 0.10 from lags 2-3 to lags 16-64 '
                                               f'(median drop {np.median(drops):+.4f})')
        spreads = [abs(s['d712_l47'] - s['d34_l47']) for s in S['r6h1']]
        call('DY7', np.median(spreads) <= 0.10, 'R6.h.1 at lags 4-7: depths 7-12 within 0.10 of depths 3-4 '
                                                 f'(median |difference| {np.median(spreads):.4f})')
        exc = [s['lag2_7'] - ceil['lag2_7'] for s in S['r6h1']]
        call('DY8', np.median(exc) >= 0.10, f'R6.h.1 above the counts-only ceiling by at least 0.10 at lags 2-7 '
                                             f'(median excess {np.median(exc):+.4f})')
    if have(*GEN1):
        collapsed = [a for a in GEN1 if med(a, 'd1_4') >= 0.90 and med(a, 'd7_12') <= 0.60]
        call('DY9', not collapsed, 'no Gen 1 arm shows the collapse of eq. (120): >= 0.90 at depths 1-4 and '
             '<= 0.60 at depths 7-12 (' + ', '.join(f'{a} {med(a, "d1_4"):.3f}/{med(a, "d7_12"):.3f}' for a in GEN1) + ')')
    if have('r6h1', 'r6h1g'):
        diff = med('r6h1g', 'acc') - med('r6h1', 'acc')
        call('DY10', diff >= 0.10, f'training the context lifts R6.h.1 by at least 0.10 ({diff:+.4f})')
    if have('sarfg'):
        call('DY11', med('sarfg', 'acc') >= 0.90, f'SARF-faithful SPLM with the context trained reaches 0.90 '
                                                  f'({med("sarfg", "acc"):.4f})')

    summary = dict(chosen_lr=chosen, ceiling=ceil, calls=calls,
                   arms={a: dict(seeds=[r['seed'] for r in runs[a]], stats=S[a]) for a in S})
    (RES / 'summary.json').write_text(json.dumps(summary, indent=1))
    (RES / 'analysis_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
