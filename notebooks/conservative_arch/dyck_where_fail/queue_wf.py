"""
Stage B of the test of where the v0 models fail (note section 4.2): the damping swap and the larger learning rate.

    nohup python3 queue_wf.py > results/queue.log 2>&1 &

Stage 1 (select), seed 0, 1,000 steps, the rate with the lowest validation loss is kept (the test sets are not
looked at):
  sarfg_g030, r6h1g_g100   peak learning rate 3e-4, 1e-3, 3e-3 and 1e-2
  sarfg, r6h1g             1e-2 only; compared with their Gen 1 selection runs at 3e-4, 1e-3 and 3e-3
                           (dyck_gen1/results/select), which used the same data, seed and script
Stage 2 (main), seeds 0, 1, 2, 4,000 steps at the kept rate:
  sarfg_g030, r6h1g_g100   always
  sarfg                    only if 1e-2 is kept (call WF6); otherwise WF6 is void
  r6h1g                    never (whether 1e-2 would be kept is reported only)
Seed 0 of every arm first. Four jobs at a time, 2 threads each (each job peaks near 1.2 GB). Resumable: finished
jobs are skipped.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEN1 = HERE.parent / 'dyck_gen1'
OUT = HERE / 'results'
LOGS = OUT / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
GRID = [3e-4, 1e-3, 3e-3, 1e-2]
NEW, PARENTS = ['sarfg_g030', 'r6h1g_g100'], ['sarfg', 'r6h1g']
SELECT_STEPS, MAIN_STEPS, SEEDS, WORKERS, THREADS = 1000, 4000, [0, 1, 2], 4, 2


def run(job):
    arm, seed, lr, steps, phase = job
    tag = f'{arm}_s{seed}_lr{lr:g}'
    if (OUT / phase / f'{tag}.json').exists():
        return tag, 0
    t0 = time.time()
    with open(LOGS / f'{phase}_{tag}.log', 'w') as f:
        rc = subprocess.call([sys.executable, str(HERE / 'train_wf.py'), '--arm', arm, '--seed', str(seed),
                              '--lr', str(lr), '--steps', str(steps), '--phase', phase, '--out', str(OUT),
                              '--threads', str(THREADS)],
                             stdout=f, stderr=subprocess.STDOUT)
    print(f'{time.strftime("%H:%M:%S")} {phase} {tag} rc={rc} {time.time() - t0:.0f}s', flush=True)
    return tag, rc


def pool(jobs):
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(run, jobs))


def select_losses(arm):
    """Validation loss of every finished selection run of an arm, here and (for the parents) in the Gen 1 test."""
    out = {}
    for lr in GRID:
        for root in (OUT, GEN1 / 'results'):
            p = root / 'select' / f'{arm}_s0_lr{lr:g}.json'
            if p.exists():
                r = json.loads(p.read_text())
                if r['status'] == 'ok':
                    out[lr] = dict(loss=r['val']['loss'], source=str(p.relative_to(HERE.parent)))
                break
    return out


def main():
    print(f'{time.strftime("%H:%M:%S")} stage 1: select', flush=True)
    jobs = [(a, 0, lr, SELECT_STEPS, 'select') for a in NEW for lr in GRID]
    jobs += [(a, 0, 1e-2, SELECT_STEPS, 'select') for a in PARENTS]
    pool(jobs)

    chosen, table = {}, {}
    for a in NEW + PARENTS:
        losses = select_losses(a)
        table[a] = {f'{lr:g}': v for lr, v in losses.items()}
        chosen[a] = min(losses, key=lambda lr: losses[lr]['loss']) if losses else None
    (OUT / 'chosen_lr.json').write_text(json.dumps(dict(chosen=chosen, select=table), indent=1))
    print(f'{time.strftime("%H:%M:%S")} chosen learning rates: {chosen}', flush=True)

    print(f'{time.strftime("%H:%M:%S")} stage 2: main', flush=True)
    arms = [a for a in NEW if chosen[a] is not None]
    if chosen['sarfg'] == 1e-2:
        arms.append('sarfg')
        print('  WF6 active: sarfg keeps 1e-2, three main runs at 1e-2', flush=True)
    else:
        print(f'  WF6 void: sarfg keeps {chosen["sarfg"]:g}', flush=True)
    pool([(a, s, chosen[a], MAIN_STEPS, 'main') for s in SEEDS for a in arms])
    print(f'{time.strftime("%H:%M:%S")} all done', flush=True)


if __name__ == '__main__':
    main()
