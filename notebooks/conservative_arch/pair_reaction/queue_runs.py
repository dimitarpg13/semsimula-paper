"""
Run the mutual pair force test on one task: learning-rate selection, then three seeds per arm.

    nohup nice -n 10 python3 queue_runs.py --task dyck > results/queue_dyck.log 2>&1 &

Stage 1 (select): every arm, seed 0, 1,000 steps at three peak learning rates; the rate with the lowest
validation loss is kept (the test sets are not read). If any arm keeps the highest rate of the grid, one more
rate (three times higher) is run for every arm and the pick is made again.
Stage 2 (main): every arm, seeds 0, 1, 2, 4,000 steps at the kept rate.
Six jobs at a time, one thread each (a job holds under 3 GB). Resumable: finished jobs are skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ARMS = ['mu', 'mud', 'ow', 'owd', 'np']                    # the slow arms first
GRID = {'dyck': [1e-3, 3e-3, 1e-2], 'stories': [3e-4, 1e-3, 3e-3]}
SEEDS, WORKERS, THREADS = [0, 1, 2], 6, 1


def next_rate(lr: float) -> float:
    """The next rate of the 1, 3, 10 ladder: 1e-3 -> 3e-3 -> 1e-2 -> 3e-2."""
    exp = math.floor(math.log10(lr) + 1e-9)
    mant = round(lr / 10 ** exp)
    return float(f'{3 if mant == 1 else 1}e{exp if mant == 1 else exp + 1}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=list(GRID))
    ap.add_argument('--out', default=str(HERE / 'results'))
    ap.add_argument('--workers', type=int, default=WORKERS)
    ap.add_argument('--plumbing', action='store_true',
                    help='a few steps per job, to test the queue itself; give --out a scratch folder')
    a = ap.parse_args()
    if a.plumbing and Path(a.out).resolve() == (HERE / 'results').resolve():
        raise SystemExit('--plumbing needs its own --out folder')
    out = Path(a.out)
    logs = out / a.task / 'logs'
    logs.mkdir(parents=True, exist_ok=True)

    def run(job):
        arm, seed, lr, phase = job
        tag = f'{arm}_s{seed}_lr{lr:g}'
        if (out / a.task / phase / f'{tag}.json').exists():
            return tag, 0
        t0 = time.time()
        with open(logs / f'{phase}_{tag}.log', 'w') as f:
            rc = subprocess.call([sys.executable, str(HERE / 'train_arm.py'), '--task', a.task, '--arm', arm,
                                  '--seed', str(seed), '--lr', str(lr), '--phase', phase, '--out', str(out),
                                  '--threads', str(THREADS)] + (['--steps', '6'] if a.plumbing else []),
                                 stdout=f, stderr=subprocess.STDOUT)
        print(f'{time.strftime("%H:%M:%S")} {a.task} {phase} {tag} rc={rc} {time.time() - t0:.0f}s', flush=True)
        return tag, rc

    def pool(jobs):
        with ThreadPoolExecutor(a.workers) as ex:
            return list(ex.map(run, jobs))

    def pick(lrs):
        chosen = {}
        for arm in ARMS:
            best = None
            for lr in lrs:
                p = out / a.task / 'select' / f'{arm}_s0_lr{lr:g}.json'
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                if r['status'] != 'ok':
                    continue
                if best is None or r['val']['loss'] < best[1]:
                    best = (lr, r['val']['loss'])
            if best is None:
                raise SystemExit(f'no finished selection run for arm {arm}')
            chosen[arm] = best[0]
        return chosen

    lrs = list(GRID[a.task])
    print(f'{time.strftime("%H:%M:%S")} stage 1: select, rates {lrs}', flush=True)
    pool([(arm, 0, lr, 'select') for lr in lrs for arm in ARMS])
    chosen = pick(lrs)
    if any(lr == max(lrs) for lr in chosen.values()):
        lrs.append(next_rate(max(lrs)))
        print(f'{time.strftime("%H:%M:%S")} a pick sits at the top of the grid: adding {lrs[-1]:g}', flush=True)
        pool([(arm, 0, lrs[-1], 'select') for arm in ARMS])
        chosen = pick(lrs)
    (out / a.task / 'chosen_lr.json').write_text(json.dumps(dict(grid=lrs, chosen=chosen), indent=1))
    print(f'{time.strftime("%H:%M:%S")} kept rates: {chosen}', flush=True)

    print(f'{time.strftime("%H:%M:%S")} stage 2: main', flush=True)
    res = pool([(arm, seed, chosen[arm], 'main') for seed in SEEDS for arm in ARMS])
    bad = [t for t, rc in res if rc != 0]
    print(f'{time.strftime("%H:%M:%S")} done' + (f'; FAILED: {bad}' if bad else ''), flush=True)


if __name__ == '__main__':
    main()
