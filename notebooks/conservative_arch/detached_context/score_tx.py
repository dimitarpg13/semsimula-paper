"""
Score calls TX2 to TX4 of the transformer cut test (note: companion_notes/expressivity/The_Transformer_Cut_Test.md,
section 5) from the runs that exist. The thresholds were fixed before any run.

    python3 score_tx.py   ->   results/tx_summary.txt, results/tx_calls.json

TX2  Dyck-2: median deep-test top accuracy of gpt minus that of gptcut is at most 0.05.
TX3  induction: median test accuracy of gpt on the second copy is at least 0.9.
TX4  induction: median test accuracy of gptcut on the second copy is below 0.5.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
ARMS = ('gpt', 'gptcut')
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def load(task, arm):
    rs = [json.loads(p.read_text()) for p in sorted(RES.glob(f'{task}_{arm}_s*.json'))]
    return [r for r in rs if r.get('task') == task and r.get('arm') == arm]


def main():
    calls = {}
    say('Transformer cut test: gpt (uncut) against gptcut (keys and values from detached inputs)')

    dy = {a: load('dyck', a) for a in ARMS}
    if all(dy.values()):
        say('')
        say('Dyck-2, top accuracy at memory positions (deep test), median over seeds [per seed]')
        med = {}
        for a in ARMS:
            accs = [r['deep']['memory']['acc'] for r in dy[a]]
            med[a] = float(np.median(accs))
            say(f'  {a:7s} deep {med[a]:.4f} [{", ".join(f"{v:.4f}" for v in accs)}]   '
                f'typical test {np.median([r["test"]["memory"]["acc"] for r in dy[a]]):.4f}   '
                f'val loss {np.median([r["val"]["loss"] for r in dy[a]]):.4f}   '
                f'seeds {[r["seed"] for r in dy[a]]}   status {",".join(r["status"] for r in dy[a])}')
            for key in ('by_depth', 'by_lag', 'by_back'):
                bins = dy[a][0]['deep']['memory'][key]
                say(f'          {key:9s}' + ''.join(
                    f'  {k} {np.median([r["deep"]["memory"][key][k][1] for r in dy[a]]):.4f}' for k in bins))
        cost = med['gpt'] - med['gptcut']
        calls['TX2'] = bool(cost <= 0.05)
        say(f'  TX2: {"HIT" if calls["TX2"] else "MISS"}  the cut costs {cost:+.4f} (at most 0.05)')

    ind = {a: load('induction', a) for a in ARMS}
    if all(ind.values()):
        say('')
        say('Induction, accuracy on the second copy (test), median over seeds [per seed]')
        med = {}
        for a in ARMS:
            accs = [r['test']['repeat_acc'] for r in ind[a]]
            med[a] = float(np.median(accs))
            say(f'  {a:7s} second copy {med[a]:.4f} [{", ".join(f"{v:.4f}" for v in accs)}]   '
                f'first copy {np.median([r["test"]["first_copy_acc"] for r in ind[a]]):.4f}   '
                f'scored loss {np.median([r["test"]["scored_loss"] for r in ind[a]]):.4f}   '
                f'status {",".join(r["status"] for r in ind[a])}')
        calls['TX3'] = bool(med['gpt'] >= 0.9)
        calls['TX4'] = bool(med['gptcut'] < 0.5)
        say(f'  TX3: {"HIT" if calls["TX3"] else "MISS"}  uncut {med["gpt"]:.4f} (at least 0.9)')
        say(f'  TX4: {"HIT" if calls["TX4"] else "MISS"}  cut {med["gptcut"]:.4f} (below 0.5)')
    elif any(ind.values()):
        say('')
        say('Induction: incomplete, not scored')

    (RES / 'tx_calls.json').write_text(json.dumps(calls, indent=1))
    (RES / 'tx_summary.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
