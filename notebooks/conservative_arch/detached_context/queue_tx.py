"""
Run the transformer cut test (note: companion_notes/expressivity/The_Transformer_Cut_Test.md): 2 tasks x 2 arms x
3 seeds, 4 workers of 2 threads. Resumable: a run whose json exists is skipped.

    nohup python3 queue_tx.py [--tasks dyck,induction] > results/queue_tx.log 2>&1 &
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
LOGS = OUT / 'logs'
WORKERS, THREADS = 4, 2


def run(job):
    task, arm, seed = job
    tag = f'{task}_{arm}_s{seed}'
    if (OUT / f'{tag}.json').exists():
        return
    t0 = time.time()
    with open(LOGS / f'{tag}.log', 'w') as fh:
        rc = subprocess.call([sys.executable, str(HERE / 'train_tx.py'), '--task', task, '--arm', arm,
                              '--seed', str(seed), '--threads', str(THREADS)], stdout=fh, stderr=subprocess.STDOUT)
    print(f'{time.strftime("%H:%M:%S")} {tag} rc={rc} {time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='dyck,induction')
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    jobs = [(t, arm, s) for t in a.tasks.split(',') for s in (0, 1, 2) for arm in ('gpt', 'gptcut')]
    print(f'{time.strftime("%H:%M:%S")} start: {len(jobs)} runs', flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(run, jobs))
    print(f'{time.strftime("%H:%M:%S")} all done', flush=True)


if __name__ == '__main__':
    main()
