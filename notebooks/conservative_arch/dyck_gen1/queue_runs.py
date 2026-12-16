"""
Run the whole Gen 1 Dyck test: learning-rate selection, then three seeds per arm (note section 4.3).

    nohup python3 queue_runs.py > results/queue.log 2>&1 &

Stage 1 (select): every arm, seed 0, 1,000 steps, peak learning rate 3e-4, 1e-3 and 3e-3; the rate with the
lowest validation loss is kept (the test sets are not looked at).
Stage 2 (main): every arm, seeds 0, 1, 2, 4,000 steps at the kept rate. Baselines first, then seed 0 of every
SPLM arm, then seeds 1 and 2.
Four jobs at a time, 2 threads each (each job holds well under 1 GB; 8 of the 16 logical cores). Resumable: finished jobs are skipped.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arms import ARMS, SPLM_ARMS   # noqa: E402

OUT = HERE / 'results'
LOGS = OUT / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
LRS = [3e-4, 1e-3, 3e-3]
SELECT_STEPS, MAIN_STEPS, SEEDS, WORKERS, THREADS = 1000, 4000, [0, 1, 2], 4, 2


def run(job):
    arm, seed, lr, steps, phase = job
    tag = f'{arm}_s{seed}_lr{lr:g}'
    if (OUT / phase / f'{tag}.json').exists():
        return tag, 0
    t0 = time.time()
    with open(LOGS / f'{phase}_{tag}.log', 'w') as f:
        rc = subprocess.call([sys.executable, str(HERE / 'train_arm.py'), '--arm', arm, '--seed', str(seed),
                              '--lr', str(lr), '--steps', str(steps), '--phase', phase, '--out', str(OUT),
                              '--threads', str(THREADS)],
                             stdout=f, stderr=subprocess.STDOUT)
    print(f'{time.strftime("%H:%M:%S")} {phase} {tag} rc={rc} {time.time() - t0:.0f}s', flush=True)
    return tag, rc


def pool(jobs):
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(run, jobs))


def main():
    order = [a for a in ARMS if a not in SPLM_ARMS] + [a for a in ARMS if a in SPLM_ARMS]
    print(f'{time.strftime("%H:%M:%S")} stage 1: select', flush=True)
    pool([(a, 0, lr, SELECT_STEPS, 'select') for a in order for lr in LRS])
    chosen = {}
    for a in ARMS:
        best = None
        for lr in LRS:
            p = OUT / 'select' / f'{a}_s0_lr{lr:g}.json'
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            if r['status'] != 'ok':
                continue
            if best is None or r['val']['loss'] < best[1]:
                best = (lr, r['val']['loss'])
        chosen[a] = best[0] if best else 1e-3
    (OUT / 'chosen_lr.json').write_text(json.dumps(chosen, indent=1))
    print(f'{time.strftime("%H:%M:%S")} chosen learning rates: {chosen}', flush=True)

    print(f'{time.strftime("%H:%M:%S")} stage 2: main', flush=True)
    jobs = [(a, s, chosen[a], MAIN_STEPS, 'main') for a in order if a not in SPLM_ARMS for s in SEEDS]
    jobs += [(a, s, chosen[a], MAIN_STEPS, 'main') for s in SEEDS for a in order if a in SPLM_ARMS]
    pool(jobs)
    print(f'{time.strftime("%H:%M:%S")} all done', flush=True)


if __name__ == '__main__':
    main()
