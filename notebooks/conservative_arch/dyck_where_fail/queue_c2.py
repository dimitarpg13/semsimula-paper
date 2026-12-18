"""
Stage C2 of the test of where the v0 models fail (note section 7.2): the width sweep, widths 8, 16 and 32, trained on
the C1 strings. Width 64 is C1 itself (results_c1/).

    nohup python3 queue_c2.py > results_c2/queue.log 2>&1 &

Part 1, the arms the calls WC6 to WC10 are about (R6.h.1, the transformer, the LSTM); part 2, the single-channel
SARF-faithful SPLM, reported without calls. Each part, at every width:
  select  seed 0, 1,000 steps, peak learning rate 1e-3, 3e-3 and 1e-2; where 1e-2 has the lowest validation loss,
          3e-2 is run as well. The rate with the lowest validation loss is kept (the test sets are not looked at).
  main    seeds 0, 1, 2, 4,000 steps at the kept rate.
Four jobs at a time, 2 threads each (each SPLM job about 2.5 GB at its peak), the longest jobs first. Waits while a C1
job is running, so that only one heavy queue runs at a time. Resumable: finished jobs are skipped.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c2_arms import C2_ARMS, EXTRA_ARMS, WIDTHS     # noqa: E402

OUT = HERE / 'results_c2'
GRID, TOP = [1e-3, 3e-3, 1e-2], 3e-2
SELECT_STEPS, MAIN_STEPS, SEEDS, WORKERS, THREADS = 1000, 4000, [0, 1, 2], 4, 2
COST = {'r6h1g': 1.0, 'sarfg': 0.9, 'gpt': 0.08, 'lstm': 0.03}     # rough seconds per step, for the order only


def other_queue_running() -> bool:
    r = subprocess.run(['pgrep', '-f', 'queue_c1.py|queue_c1_extra.py|train_c1.py'], capture_output=True, text=True)
    return bool(r.stdout.strip())


def wdir(w: int) -> Path:
    return OUT / f'w{w}'


def run(job):
    w, arm, seed, lr, steps, phase = job
    tag = f'{arm}_s{seed}_lr{lr:g}'
    if (wdir(w) / phase / f'{tag}.json').exists():
        return job, 0
    logs = wdir(w) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logs / f'{phase}_{tag}.log', 'w') as f:
        rc = subprocess.call([sys.executable, str(HERE / 'train_c2.py'), '--width', str(w), '--arm', arm,
                              '--seed', str(seed), '--lr', str(lr), '--steps', str(steps), '--phase', phase,
                              '--threads', str(THREADS)],
                             stdout=f, stderr=subprocess.STDOUT)
    print(f'{time.strftime("%H:%M:%S")} w{w} {phase} {tag} rc={rc} {time.time() - t0:.0f}s', flush=True)
    return job, rc


def pool(jobs):
    jobs = sorted(jobs, key=lambda j: -COST[j[1]] * (1 + j[0] / 64) * j[4])
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(run, jobs))


def losses(w, arm, rates):
    out = {}
    for lr in rates:
        p = wdir(w) / 'select' / f'{arm}_s0_lr{lr:g}.json'
        if p.exists():
            r = json.loads(p.read_text())
            if r['status'] == 'ok' and math.isfinite(r['val']['loss']):
                out[lr] = r['val']['loss']
    return out


def record(chosen, table):
    p = OUT / 'chosen_lr.json'
    old = json.loads(p.read_text()) if p.exists() else dict(chosen={}, select={})
    for w in chosen:
        old['chosen'].setdefault(str(w), {}).update(chosen[w])
        old['select'].setdefault(str(w), {}).update(table[w])
    p.write_text(json.dumps(old, indent=1))


def part(arms, name):
    print(f'{time.strftime("%H:%M:%S")} {name}: select', flush=True)
    pool([(w, a, 0, lr, SELECT_STEPS, 'select') for w in WIDTHS for a in arms for lr in GRID])
    top = [(w, a) for w in WIDTHS for a in arms
           if (ls := losses(w, a, GRID)) and min(ls, key=ls.get) == GRID[-1]]
    if top:
        print(f'{time.strftime("%H:%M:%S")} {name}: 1e-2 wins for {top}; trying 3e-2', flush=True)
        pool([(w, a, 0, TOP, SELECT_STEPS, 'select') for w, a in top])
    chosen, table = {}, {}
    for w in WIDTHS:
        chosen[w], table[w] = {}, {}
        for a in arms:
            ls = losses(w, a, GRID + [TOP])
            table[w][a] = {f'{lr:g}': v for lr, v in ls.items()}
            chosen[w][a] = min(ls, key=ls.get) if ls else None
    record(chosen, table)
    print(f'{time.strftime("%H:%M:%S")} {name}: chosen {chosen}', flush=True)
    print(f'{time.strftime("%H:%M:%S")} {name}: main', flush=True)
    pool([(w, a, s, chosen[w][a], MAIN_STEPS, 'main') for w in WIDTHS for a in arms for s in SEEDS
          if chosen[w][a] is not None])
    print(f'{time.strftime("%H:%M:%S")} {name}: done', flush=True)


def main():
    while other_queue_running():
        time.sleep(60)
    part(C2_ARMS, 'part 1 (the called arms)')
    part(EXTRA_ARMS, 'part 2 (the single-channel SARF-faithful SPLM, reported without calls)')
    print(f'{time.strftime("%H:%M:%S")} all done', flush=True)


if __name__ == '__main__':
    main()
