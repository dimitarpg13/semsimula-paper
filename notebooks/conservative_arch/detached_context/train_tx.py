"""
Train one arm of the transformer cut test on one task (note: companion_notes/expressivity/The_Transformer_Cut_Test.md).

    python3 train_tx.py --task dyck --arm gptcut --seed 0
    python3 train_tx.py --task induction --arm gpt --seed 1

Training is the Gen 1 Dyck test's (dyck_gen1/train_arm.py): batches of 64, AdamW (weight decay 0.01), 200 warm-up
steps then cosine decay to 0.1 of the peak, gradient clipping 1.0, 4,000 steps, peak rate 3e-3 (the rate the
transformer chose in the Dyck test's selection). Dyck draws its batches from the same 50,000 training strings
with the same generator as train_arm.py, so the uncut arm here repeats the Dyck test's transformer run.
Induction draws fresh strings for every batch.

Writes results/<task>_<arm>_s<seed>.json; the Dyck runs also write the per-position top correctness (.npz).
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
sys.path.insert(1, str(HERE.parent / 'dyck_gen1'))
import tx_arms                                                         # noqa: E402
import induction_task as ind                                           # noqa: E402

LR, STEPS, BATCH, WARM = 3e-3, 4000, 64, 200


def induction_eval(model, split):
    x, y, scored, first = split
    model.eval()
    with torch.no_grad():
        lg = torch.cat([model(torch.from_numpy(x[i:i + 250]))[0] for i in range(0, len(x), 250)])
    pred = lg.argmax(-1).numpy()
    loss = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.from_numpy(y).reshape(-1)))
    lsc = float(F.cross_entropy(lg[torch.from_numpy(scored)], torch.from_numpy(y[scored])))
    return dict(loss=loss, scored_loss=lsc,
                repeat_acc=float((pred == y)[scored].mean()),
                first_copy_acc=float((pred == y)[first].mean()),
                n_scored=int(scored.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=['dyck', 'induction'])
    ap.add_argument('--arm', required=True, choices=tx_arms.ARMS)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out', default=str(HERE / 'results'))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f'{a.task}_{a.arm}_s{a.seed}'
    if (out / f'{tag}.json').exists():
        print(f'[skip] {tag} done'); return

    if a.task == 'dyck':
        from dyck_tasks import make_splits, VOCAB, MAX_LEN            # noqa: E402
        from train_arm import logits_for, val_loss, evaluate           # noqa: E402
        sp = make_splits()
        xtr, ytr = sp['train']
        vocab, max_len = VOCAB, MAX_LEN
    else:
        sp = ind.make_splits()
        vocab, max_len = ind.VOCAB, ind.T

    torch.manual_seed(a.seed)
    np_rng = np.random.default_rng(a.seed)
    model = tx_arms.build(a.arm, vocab, max_len)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    def lr_at(s):
        if s < WARM:
            return LR * (s + 1) / WARM
        p = (s - WARM) / max(1, a.steps - WARM)
        return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    log, run, t0, status = [], [], time.time(), 'ok'
    for step in range(a.steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        if a.task == 'dyck':
            idx = np_rng.integers(0, len(xtr), BATCH)
            xb, yb = torch.from_numpy(xtr[idx]), torch.from_numpy(ytr[idx])
        else:
            xn, yn, _, _ = ind.make_batch(np_rng, BATCH)
            xb, yb = torch.from_numpy(xn), torch.from_numpy(yn)
        model.train()
        _, loss = model(xb, yb)
        if not torch.isfinite(loss):
            status = f'non-finite loss at step {step}'
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append(loss.item())
        if (step + 1) % 250 == 0 or step + 1 == a.steps:
            if a.task == 'dyck':
                model.eval()
                xva, yva = sp['val']
                vl = dict(val_loss_500=val_loss(logits_for(model, xva[:500], 'gpt'), yva[:500]))
            else:
                r = induction_eval(model, tuple(z[:500] for z in sp['val']))
                vl = dict(val_scored_loss_500=r['scored_loss'], val_repeat_acc_500=r['repeat_acc'])
            log.append(dict(step=step + 1, train_loss=float(np.mean(run)), elapsed_s=round(time.time() - t0, 1), **vl))
            run = []
            print(f'[{tag}] {log[-1]}', flush=True)

    model.eval()
    res = dict(task=a.task, arm=a.arm, seed=a.seed, lr=LR, steps=a.steps, status=status,
               n_params=tx_arms.n_params(model), train_seconds=round(time.time() - t0, 1), log=log)
    if a.task == 'dyck':
        xva, yva = sp['val']
        res['val'] = dict(loss=val_loss(logits_for(model, xva, 'gpt'), yva))
        arrays = {}
        for split in ('test', 'deep'):
            r, corr, ann = evaluate(model, 'gpt', *sp[split])
            res[split] = r
            arrays[f'{split}_correct'] = corr & ann['memory']
            arrays[f'{split}_memory'] = ann['memory']
        np.savez_compressed(out / f'{tag}_correct.npz', **arrays)
    else:
        res['val'] = induction_eval(model, sp['val'])
        res['test'] = induction_eval(model, sp['test'])
    torch.save(model.state_dict(), out / f'{tag}.pt')
    (out / f'{tag}.json').write_text(json.dumps(res, indent=1))
    print(f'[{tag}] done ' + (f'deep top acc {res["deep"]["memory"]["acc"]:.4f}' if a.task == 'dyck'
                              else f'repeat acc {res["test"]["repeat_acc"]:.4f}'), flush=True)


if __name__ == '__main__':
    main()
