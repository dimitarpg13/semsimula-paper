"""
Stage C1, the learning rate above the grid (note section 7.1, learning rates).

Every C1 arm kept the top rate of its grid, 1e-2, and for the SARF-faithful SPLM the loss was still falling steeply
there. The author agreed on 2026-12-17 to one more selection run of that arm at 3e-2, and to its three main runs if
3e-2 is kept.

    nohup python3 queue_c1_extra.py > results_c1/queue_extra.log 2>&1 &

1. The selection run of `sarfg` at 3e-2 (seed 0, 1,000 steps), started at once.
2. Waits until queue_c1.py and every other C1 training run have finished (among them the repeated selection run of
   `r6h1g` at 1e-3).
3. Keeps, for every arm, the rate with the lowest validation loss among all its selection runs, skipping any run
   whose loss is not finite, and writes results_c1/chosen_lr.json; the choice from the original grid stays in it as
   `chosen_grid`.
4. If `sarfg` now keeps 3e-2: its three main runs at 3e-2, three jobs at a time. A change for any other arm is
   reported only, not run.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time

from queue_c1 import ARMS, GRID, MAIN_STEPS, OUT, SEEDS, SELECT_STEPS, run

EXTRA = {'sarfg': [3e-2]}


def others_running() -> bool:
    r = subprocess.run(['pgrep', '-f', 'queue_c1.py|train_c1.py'], capture_output=True, text=True)
    pids = {int(p) for p in r.stdout.split()} - {os.getpid()}
    return bool(pids)


def choose():
    chosen, table = {}, {}
    for a in ARMS:
        losses = {}
        for lr in GRID + EXTRA.get(a, []):
            p = OUT / 'select' / f'{a}_s0_lr{lr:g}.json'
            if p.exists():
                r = json.loads(p.read_text())
                v = r['val']['loss'] if r['status'] == 'ok' else float('nan')
                if math.isfinite(v):
                    losses[lr] = v
        table[a] = {f'{lr:g}': v for lr, v in sorted(losses.items())}
        chosen[a] = min(losses, key=losses.get) if losses else None
    return chosen, table


def main():
    for arm, rates in EXTRA.items():
        for lr in rates:
            run((arm, 0, lr, SELECT_STEPS, 'select'))
    while others_running():
        time.sleep(60)
    first = json.loads((OUT / 'chosen_lr.json').read_text())
    grid_choice = first.get('chosen_grid', first['chosen'])
    chosen, table = choose()
    (OUT / 'chosen_lr.json').write_text(json.dumps(dict(chosen=chosen, select=table, chosen_grid=grid_choice), indent=1))
    print(f'{time.strftime("%H:%M:%S")} chosen learning rates: {chosen} (from the grid alone: {grid_choice})', flush=True)
    changed = [a for a in ARMS if chosen[a] != grid_choice[a]]
    for a in changed:
        if a not in EXTRA:
            print(f'  {a}: the choice changed from {grid_choice[a]:g} to {chosen[a]:g}; not run (not agreed)', flush=True)
    jobs = [(a, s, chosen[a], MAIN_STEPS, 'main') for a in changed if a in EXTRA for s in SEEDS]
    if jobs:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(jobs)) as ex:
            list(ex.map(run, jobs))
    print(f'{time.strftime("%H:%M:%S")} all done', flush=True)


if __name__ == '__main__':
    main()
