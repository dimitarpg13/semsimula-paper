"""
Train one arm of the Gen 1 Dyck test and evaluate it (note section 4).

    python3 train_arm.py --arm r6h1 --seed 0 --lr 1e-3 --steps 4000 --phase main

Writes <out>/<phase>/<arm>_s<seed>_lr<lr>.json (configuration, training log, metrics) and, in the main phase,
the weights (.pt) and the per-position top correctness on the test sets (.npz).

Training (every arm alike): batches of 64 strings drawn with replacement from 50,000 training strings,
AdamW (weight decay 0.01), 200 warm-up steps then cosine decay to 0.1 of the peak rate, gradient clipping 1.0,
4 CPU threads. The validation loss is the mean cross-entropy over the 2,000 validation strings.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dyck_tasks import make_splits, annotate, top_correct, summarise, VOCAB   # noqa: E402
from arms import build, SPLM_ARMS, n_params, write_logfreq                     # noqa: E402


def logits_for(model, x_np, arm, bs=250):
    out = []
    for i in range(0, len(x_np), bs):
        xb = torch.from_numpy(x_np[i:i + bs])
        if arm in SPLM_ARMS:
            with torch.enable_grad():
                lg, _ = model(xb)
        else:
            with torch.no_grad():
                lg, _ = model(xb)
        out.append(lg.detach().float().numpy())
    return np.concatenate(out)


def val_loss(logits, y):
    lg = torch.from_numpy(logits).reshape(-1, VOCAB)
    return float(F.cross_entropy(lg, torch.from_numpy(y).reshape(-1), ignore_index=-100))


def evaluate(model, arm, x, y):
    lg = logits_for(model, x, arm)
    ann = annotate(x)
    corr = top_correct(lg, ann)
    valid = y != -100
    next_close = np.isin(y, [4, 6])
    res = dict(loss=val_loss(lg, y),
               next_token_acc=float((lg.argmax(-1) == y)[valid].mean()),
               memory=summarise(corr, ann, ann['memory']),
               memory_next_close=summarise(corr, ann, ann['memory'] & next_close),
               opening=summarise(corr, ann, ann['trivial']))
    return res, corr, ann


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--phase', default='main', choices=['select', 'main', 'smoke'])
    ap.add_argument('--out', default=str(HERE / 'results'))
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    out = Path(a.out) / a.phase
    out.mkdir(parents=True, exist_ok=True)
    tag = f'{a.arm}_s{a.seed}_lr{a.lr:g}'
    if (out / f'{tag}.json').exists():
        print(f'[skip] {tag} done'); return

    sp = make_splits()
    xtr, ytr = sp['train']
    lf = write_logfreq(ytr, Path(a.out) / 'logfreq_surprisal.npy')
    torch.manual_seed(a.seed)
    np_rng = np.random.default_rng(a.seed)
    model = build(a.arm, lf)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = 200

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        p = (s - warm) / max(1, a.steps - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    xva, yva = sp['val']
    log, run, t0, status = [], [], time.time(), 'ok'
    for step in range(a.steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        idx = np_rng.integers(0, len(xtr), 64)
        model.train()
        _, loss = model(torch.from_numpy(xtr[idx]), torch.from_numpy(ytr[idx]))
        if not torch.isfinite(loss):
            status = f'non-finite loss at step {step}'
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append(loss.item())
        if (step + 1) % 250 == 0 or step + 1 == a.steps:
            model.eval()
            vl = val_loss(logits_for(model, xva[:500], a.arm), yva[:500])
            log.append(dict(step=step + 1, train_loss=float(np.mean(run)), val_loss_500=vl,
                            elapsed_s=round(time.time() - t0, 1)))
            run = []
            print(f'[{tag}] step {step + 1} train {log[-1]["train_loss"]:.4f} val {vl:.4f} '
                  f'{log[-1]["elapsed_s"]:.0f}s', flush=True)

    model.eval()
    res = dict(arm=a.arm, seed=a.seed, lr=a.lr, steps=a.steps, phase=a.phase, status=status,
               n_params=n_params(model), train_seconds=round(time.time() - t0, 1), log=log)
    res['val'] = dict(loss=val_loss(logits_for(model, xva, a.arm), yva))
    if a.phase in ('main', 'smoke'):
        arrays = {}
        for split in ('test', 'deep'):
            r, corr, ann = evaluate(model, a.arm, *sp[split])
            res[split] = r
            arrays[f'{split}_correct'] = corr & ann['memory']
            arrays[f'{split}_memory'] = ann['memory']
        np.savez_compressed(out / f'{tag}_correct.npz', **arrays)
        torch.save(model.state_dict(), out / f'{tag}.pt')
    (out / f'{tag}.json').write_text(json.dumps(res, indent=1))
    print(f'[{tag}] done: val loss {res["val"]["loss"]:.4f}'
          + (f', deep top acc {res["deep"]["memory"]["acc"]:.4f}' if 'deep' in res else ''), flush=True)


if __name__ == '__main__':
    main()
