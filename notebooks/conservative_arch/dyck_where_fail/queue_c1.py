"""
Stage C1 of the test of where the v0 models fail (note section 7.1): the four arms trained on the C1 strings.

    nohup python3 queue_c1.py > results_c1/queue.log 2>&1 &

Waits until stage B's queue (queue_wf.py) has finished, so that only one heavy job runs at a time.
Stage 1 (select): every arm, seed 0, 1,000 steps, peak learning rate 1e-3, 3e-3 and 1e-2; the rate with the lowest
validation loss is kept (the test sets are not looked at).
Stage 2 (main): every arm, seeds 0, 1, 2, 4,000 steps at the kept rate; the two SPLM arms first, by seed.
Four jobs at a time, 2 threads each (each SPLM job about 2.5 GB at its peak). Resumable: finished jobs are skipped.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results_c1'
LOGS = OUT / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
ARMS = ['r6h1g', 'sarfg', 'gpt', 'lstm']
GRID = [1e-3, 3e-3, 1e-2]
SELECT_STEPS, MAIN_STEPS, SEEDS, WORKERS, THREADS = 1000, 4000, [0, 1, 2], 4, 2


def stage_b_running() -> bool:
    r = subprocess.run(['pgrep', '-f', 'queue_wf.py'], capture_output=True, text=True)
    return bool(r.stdout.strip())


def run(job):
    arm, seed, lr, steps, phase = job
    tag = f'{arm}_s{seed}_lr{lr:g}'
    if (OUT / phase / f'{tag}.json').exists():
        return tag, 0
    t0 = time.time()
    with open(LOGS / f'{phase}_{tag}.log', 'w') as f:
        rc = subprocess.call([sys.executable, str(HERE / 'train_c1.py'), '--arm', arm, '--seed', str(seed),
                              '--lr', str(lr), '--steps', str(steps), '--phase', phase, '--out', str(OUT),
                              '--threads', str(THREADS)],
                             stdout=f, stderr=subprocess.STDOUT)
    print(f'{time.strftime("%H:%M:%S")} {phase} {tag} rc={rc} {time.time() - t0:.0f}s', flush=True)
    return tag, rc


def pool(jobs):
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(run, jobs))


def main():
    while stage_b_running():
        time.sleep(60)
    print(f'{time.strftime("%H:%M:%S")} stage 1: select', flush=True)
    pool([(a, 0, lr, SELECT_STEPS, 'select') for a in ARMS for lr in GRID])
    chosen, table = {}, {}
    for a in ARMS:
        losses = {}
        for lr in GRID:
            p = OUT / 'select' / f'{a}_s0_lr{lr:g}.json'
            if p.exists():
                r = json.loads(p.read_text())
                if r['status'] == 'ok':
                    losses[lr] = r['val']['loss']
        table[a] = {f'{lr:g}': v for lr, v in losses.items()}
        chosen[a] = min(losses, key=losses.get) if losses else None
    (OUT / 'chosen_lr.json').write_text(json.dumps(dict(chosen=chosen, select=table), indent=1))
    print(f'{time.strftime("%H:%M:%S")} chosen learning rates: {chosen}', flush=True)
    print(f'{time.strftime("%H:%M:%S")} stage 2: main', flush=True)
    jobs = [(a, s, chosen[a], MAIN_STEPS, 'main') for s in SEEDS for a in ARMS if chosen[a] is not None]
    pool(jobs)
    print(f'{time.strftime("%H:%M:%S")} all done', flush=True)


if __name__ == '__main__':
    main()
