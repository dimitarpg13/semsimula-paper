"""
Test 4 of the writing-gradient tests: switching the writing on in the middle of training.

Note: companion_notes/expressivity/The_Writing_Gradient_Tests.md (section 5)

    python3 switch_on.py run --arm sarf --seed 0 --mode live      # one continuation
    python3 switch_on.py all                                       # check WG0, then the 12 continuations
    python3 switch_on.py summary                                   # table and the calls SW1-SW3

Start: the trained as-built SARF-faithful SPLM (sarf) and R6.h.1 (r6h1) of the Dyck test's main runs, seeds 0 to 2.
Two continuations of 1,000 steps from each, on the same batches:
  asbuilt  the as-built model (the control);
  live     its live twin (live_twins.py): the same forward pass, the exact gradient.
Both start from the same function (check WG0a).

Training: batches of 64 training strings drawn with numpy's default_rng(100 + seed), with replacement; a fresh AdamW
(the checkpoints do not keep the optimiser state) with weight decay 0.01; 50 warm-up steps up to 3e-4, then a
constant 3e-4, the rate at the end of the original schedule; gradient clipping at 1.0.

Measured before and after: the validation loss (all 2,000 validation strings) and the top accuracy at the memory
positions of the deep test (and of the iid test). `all` runs check WG0 first and stops if it fails; 4 workers of 2
threads; resumable (a run whose json exists is skipped). Writes results/switch/<arm>_s<seed>_<mode>.json and the
final weights (.pt).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_twins as lt                                                       # noqa: E402
from dyck_tasks import make_splits                                             # noqa: E402
from train_arm import evaluate, logits_for, val_loss                           # noqa: E402

OUT = HERE / 'results' / 'switch'
LOGS = OUT / 'logs'
ARMS, MODES = ('sarf', 'r6h1'), ('asbuilt', 'live')
STEPS, WARM, LR, BATCH = 1000, 50, 3e-4, 64
WORKERS, THREADS = 4, 2


def measure(model, arm, sp):
    model.eval()
    out = dict(val_loss=val_loss(logits_for(model, sp['val'][0], arm), sp['val'][1]))
    for split in ('deep', 'test'):
        r, _, _ = evaluate(model, arm, *sp[split])
        out[f'{split}_top_acc'] = r['memory']['acc']
        out[f'{split}_loss'] = r['loss']
    return out


def run(arm, seed, mode, steps=STEPS, weights='trained'):
    sp = make_splits()
    xtr, ytr = sp['train']
    asb, twin = lt.load_pair(arm, seed, weights)
    model = twin if mode == 'live' else asb
    before = measure(model, arm, sp)
    opt = torch.optim.AdamW([p for _, p in lt.trainable(model)], lr=0.0, weight_decay=0.01)
    rng = np.random.default_rng(100 + seed)
    log, run_loss, run_gn, t0 = [], [], [], time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g['lr'] = LR * min(1.0, (step + 1) / WARM)
        idx = rng.integers(0, len(xtr), BATCH)
        model.train()
        _, loss = model(torch.from_numpy(xtr[idx]), torch.from_numpy(ytr[idx]))
        if not torch.isfinite(loss):
            log.append(dict(step=step, status='non-finite loss'))
            break
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for _, p in lt.trainable(model)], 1.0)
        opt.step()
        run_loss.append(loss.item()); run_gn.append(float(gn))
        if (step + 1) % 50 == 0 or step + 1 == steps:
            entry = dict(step=step + 1, train_loss=float(np.mean(run_loss)), grad_norm=float(np.mean(run_gn)),
                         elapsed_s=round(time.time() - t0, 1))
            if (step + 1) % 250 == 0 or step + 1 == steps:
                model.eval()
                entry['val_loss_500'] = val_loss(logits_for(model, sp['val'][0][:500], arm), sp['val'][1][:500])
            log.append(entry)
            run_loss, run_gn = [], []
            print(f'[{arm} s{seed} {mode}] {entry}', flush=True)
    after = measure(model, arm, sp)
    return model, dict(arm=arm, seed=seed, mode=mode, weights=weights, steps=steps, before=before, after=after,
                       delta={k: after[k] - before[k] for k in before}, log=log,
                       train_seconds=round(time.time() - t0, 1))


def _tag(arm, seed, mode):
    return f'{arm}_s{seed}_{mode}'


def _run_job(job):
    arm, seed, mode = job
    tg = _tag(arm, seed, mode)
    if (OUT / f'{tg}.json').exists():
        return
    t0 = time.time()
    cmd = [sys.executable, str(HERE / 'switch_on.py'), 'run', '--arm', arm, '--seed', str(seed), '--mode', mode,
           '--threads', str(THREADS)]
    with open(LOGS / f'{tg}.log', 'w') as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    print(f'{time.strftime("%H:%M:%S")} {tg} rc={rc} {time.time() - t0:.0f}s', flush=True)


def run_all():
    LOGS.mkdir(parents=True, exist_ok=True)
    wg0 = lt.OUT / 'wg0_output.txt'
    if not wg0.exists():
        subprocess.check_call([sys.executable, str(HERE / 'live_twins.py'), '--threads', str(2 * THREADS)])
    if not wg0.read_text().strip().splitlines()[-1].startswith('ALL PASS'):
        print('WG0 FAILED: no run', flush=True)
        return
    jobs = [(a, s, m) for a in ARMS for s in lt.SEEDS for m in MODES]
    missing = [j for j in jobs if lt.checkpoint(j[0], j[1]) is None]
    if missing:
        print(f'missing checkpoints, e.g. {missing[0]}: no run', flush=True)
        return
    print(f'{time.strftime("%H:%M:%S")} start: {len(jobs)} runs', flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(_run_job, jobs))
    print(f'{time.strftime("%H:%M:%S")} all done', flush=True)


def summary():
    L, calls, res = [], {}, {}
    L.append('Test 4: 1,000 steps from the trained as-built models; change in validation loss and deep-test top accuracy')
    L.append(f'{"arm":5s} seed  mode      val before  val after   change    deep before  after   change')
    for a in ARMS:
        for s in lt.SEEDS:
            for m in MODES:
                p = OUT / f'{_tag(a, s, m)}.json'
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                res[(a, s, m)] = r
                b, f, d = r['before'], r['after'], r['delta']
                L.append(f'{a:5s} {s:4d}  {m:8s}  {b["val_loss"]:.4f}      {f["val_loss"]:.4f}     {d["val_loss"]:+.4f}   '
                         f'{b["deep_top_acc"]:.4f}       {f["deep_top_acc"]:.4f}  {d["deep_top_acc"]:+.4f}')
    for a in ARMS:
        for s in lt.SEEDS:
            if (a, s, 'asbuilt') in res and (a, s, 'live') in res:
                gap = abs(res[(a, s, 'asbuilt')]['before']['val_loss'] - res[(a, s, 'live')]['before']['val_loss'])
                L.append(f'  same start check {a} s{s}: |val loss before, as built - live| = {gap:.1e}')

    def complete(a):
        return all((a, s, m) in res for s in lt.SEEDS for m in MODES)

    def dv(a, s, m, k):
        return res[(a, s, m)]['delta'][k]

    if complete('sarf'):
        calls['SW1'] = all(dv('sarf', s, 'live', 'val_loss') < dv('sarf', s, 'asbuilt', 'val_loss') for s in lt.SEEDS)
        calls['SW2'] = float(np.median([dv('sarf', s, 'live', 'deep_top_acc') - dv('sarf', s, 'asbuilt', 'deep_top_acc')
                                        for s in lt.SEEDS])) >= 0.03
    if complete('r6h1'):
        calls['SW3'] = all(dv('r6h1', s, 'live', 'val_loss') < dv('r6h1', s, 'asbuilt', 'val_loss') for s in lt.SEEDS)
    L.append('')
    L.append('Calls: ' + ', '.join(f'{k} {"hit" if v else "miss"}' for k, v in calls.items()))
    text = '\n'.join(L) + '\n'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.txt').write_text(text)
    (OUT / 'summary_calls.json').write_text(json.dumps({k: bool(v) for k, v in calls.items()}, indent=1))
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'all', 'summary'])
    ap.add_argument('--arm', choices=ARMS)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--mode', choices=MODES)
    ap.add_argument('--threads', type=int, default=THREADS)
    ap.add_argument('--steps', type=int, default=STEPS, help='smoke runs only (with --out)')
    ap.add_argument('--weights', default='trained', choices=['trained', 'init'], help='init: smoke runs only (with --out)')
    ap.add_argument('--out', default=None, help='write here instead of results/switch (smoke runs)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.cmd == 'all':
        return run_all()
    if a.cmd == 'summary':
        return summary()
    if not a.out and (a.steps != STEPS or a.weights != 'trained'):
        ap.error('--steps and --weights init are for smoke runs: give --out too')
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    model, res = run(a.arm, a.seed, a.mode, a.steps, a.weights)
    tg = _tag(a.arm, a.seed, a.mode)
    (out / f'{tg}.json').write_text(json.dumps(res, indent=1))
    torch.save(model.state_dict(), out / f'{tg}.pt')
    print(f'[{tg}] done: val loss {res["before"]["val_loss"]:.4f} -> {res["after"]["val_loss"]:.4f}, '
          f'deep top acc {res["before"]["deep_top_acc"]:.4f} -> {res["after"]["deep_top_acc"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
