"""
Train one arm of the mutual pair force test on one task and evaluate it.

    python3 train_arm.py --task dyck    --arm mu --seed 0 --lr 3e-3 --phase main
    python3 train_arm.py --task stories --arm ow --seed 1 --lr 1e-3 --phase main

Note: companion_notes/pair_reaction/01_The_Mutual_Pair_Force_Test.md

Arms (one model class, one set of starting weights per seed; the context is trained in every arm)
  np    no pair force
  ow    one-way pair force, sources trained                      (whole-sequence pass)
  mu    mutual pair force: the gradient of one joint pair energy (every prefix settled apart)
  owd   as ow, with the potential a function of the difference of the two states only
  mud   as mu, with that potential: action and reaction are equal and opposite

Tasks
  dyck     Dyck-2 strings of 8 to 30 brackets, depth up to 12 (parf/dyck_data.py); measures: validation loss,
           and the share of memory positions where the closing bracket the model prefers is the one that closes
           the top of the stack (dyck_gen1/dyck_tasks.py), on an iid test and on a deep test (depth 5 to 12).
  stories  TinyStories, GPT-2 tokens, windows of 32 tokens from the 5,000,000-token training cache;
           measure: mean cross-entropy on 2,048 fixed validation windows.

Training (every arm alike): AdamW (weight decay 0.01), 200 warm-up steps then cosine decay to 0.1 of the peak
rate, gradient clipping 1.0. A step draws a batch of sequences and, in each, a few target positions at random
among the valid ones; the loss is the mean next-token cross-entropy at those positions. A seed fixes the
sequences and the positions, so every arm of a seed is trained on the same (sequence, position) pairs. The
one-way arms read the sampled positions from one pass over the sequence; mu and mud read each from its own
prefix system. Sampling positions is what makes the mutual arms affordable: their cost per step grows with
the number of prefixes settled.

Phases
  smoke   a few steps, for timing and plumbing; writes nothing unless --out is given
  select  1,000 steps on seed 0 at one peak rate; validation loss only (the test sets are not read)
  main    the full run; writes the configuration, the log, the measures, the force report, and the weights
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CA = HERE.parent
sys.path.insert(0, str(HERE))
from model_pair_reaction import PairReactionLM, PARFConfig                    # noqa: E402
sys.path.insert(0, str(CA / 'dyck_gen1'))
from dyck_tasks import annotate, top_correct, summarise, bag_bound_positions   # noqa: E402
sys.path.insert(0, str(CA / 'parf'))
from dyck_data import DyckConfig, generate_dyck_dataset, generate_depth_controlled_dataset  # noqa: E402
from sarf_mass_variant.model_sarf_mass import causal_cumulative_mean          # noqa: E402

ARMS = {
    'np':  dict(pair_mode='none', diff_only=False),
    'ow':  dict(pair_mode='oneway_live', diff_only=False),
    'mu':  dict(pair_mode='mutual', diff_only=False),
    'owd': dict(pair_mode='oneway_live', diff_only=True),
    'mud': dict(pair_mode='mutual', diff_only=True),
}

DYCK_CFG = DyckConfig(n_types=2, max_depth=12, min_length=8, max_length=30, p_open=0.55)
T_DYCK = DYCK_CFG.max_length + 1                       # BOS + 30 brackets
T_STORIES = 32
N_VAL_STORIES = 2048

TASKS = {
    'dyck': dict(
        model=dict(vocab_size=DYCK_CFG.vocab_size, d=64, max_len=T_DYCK, L=8, v_hidden=256, v_depth=2,
                   v_phi_d_type=8, v_phi_d_angle=4, v_phi_phi_hidden=16, v_phi_theta_hidden=16,
                   mass_mode='global', per_layer_v_phi_scale=True, per_layer_scale_init=-3.0),
        batch=64, positions=4, steps=4000, select_steps=1000, log_every=250, max_rows=1024),
    'stories': dict(
        model=dict(vocab_size=50257, d=64, max_len=T_STORIES, L=4, v_hidden=256, v_depth=2,
                   v_phi_d_type=8, v_phi_d_angle=4, v_phi_phi_hidden=16, v_phi_theta_hidden=16,
                   mass_mode='global', per_layer_v_phi_scale=True, per_layer_scale_init=-3.0),
        batch=64, positions=4, steps=4000, select_steps=1000, log_every=250, max_rows=1024),
}
# The pair potential has the sizes the repository's trainer gives a model of width 64 (parf/train_parf.py, mode
# 'smoke'): type vector 8, value vector 4, hidden widths 16. Each layer multiplies its pair energy by a learned
# positive scale, started at softplus(-3) = 0.049, as the large models do: without it the pair force of the first
# layer, where the states are raw embeddings a short distance apart, is some fifty times the V_theta force at
# the start.


# ----------------------------------------------------------------------------- data
def pad_to(x, y, T):
    N, t = x.shape
    if t == T:
        return x, y
    xp = np.full((N, T), DYCK_CFG.pad_id, np.int64); xp[:, :t] = x
    yp = np.full((N, T), -100, np.int64); yp[:, :t] = y
    return xp, yp


def dyck_splits(n_train=50_000, n_val=2_000, n_test=2_000, n_deep=2_000):
    """Fixed seeds: train 0, validation 1000, iid test 3000, deep test 2000 (depth 5 to 12)."""
    out = {}
    for name, n, seed in (('train', n_train, 0), ('val', n_val, 1000), ('test', n_test, 3000)):
        out[name] = pad_to(*generate_dyck_dataset(DYCK_CFG, n, seed=seed), T_DYCK)
    xd, yd, _ = generate_depth_controlled_dataset(DYCK_CFG, n_deep, min_depth=5, max_depth=12, seed=2000)
    out['deep'] = pad_to(xd, yd, T_DYCK)
    return out


def stories_data():
    z = np.load(CA / 'data' / 'tinystories_gpt2_1files_5000000toks.npz')
    train, val = z['train'].astype(np.int64), z['val'].astype(np.int64)
    rng = np.random.default_rng(12345)                               # the validation windows, fixed for every run
    starts = rng.integers(0, len(val) - T_STORIES - 1, N_VAL_STORIES)
    xv = np.stack([val[s:s + T_STORIES] for s in starts])
    yv = np.stack([val[s + 1:s + 1 + T_STORIES] for s in starts])
    return train, xv, yv


def sample_positions(y, k, rng):
    """Keep k target positions per row, drawn without replacement among the valid ones; the rest become -100."""
    out = np.full_like(y, -100)
    for r in range(len(y)):
        valid = np.flatnonzero(y[r] != -100)
        pick = rng.choice(valid, size=min(k, len(valid)), replace=False)
        out[r, pick] = y[r, pick]
    return out


def stories_batch(train, B, rng):
    starts = rng.integers(0, len(train) - T_STORIES - 1, B)
    x = np.stack([train[s:s + T_STORIES] for s in starts])
    y = np.stack([train[s + 1:s + 1 + T_STORIES] for s in starts])
    return x, y


# ----------------------------------------------------------------------------- model
def build(task: str, arm: str, seed: int) -> PairReactionLM:
    torch.manual_seed(seed)
    return PairReactionLM(PARFConfig(**TASKS[task]['model']), xi_live=True, **ARMS[arm])


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict_logits(model, x_np, y_np, max_rows, bs):
    """Logits (N, T, V) as float32 numpy; positions whose target is -100 are returned as 0 for the mutual arms."""
    out = []
    for i in range(0, len(x_np), bs):
        xb, yb = torch.from_numpy(x_np[i:i + bs]), torch.from_numpy(y_np[i:i + bs])
        with torch.enable_grad():
            if model.pair_mode == 'mutual':
                lg, _ = model.forward_prefix(xb, yb, max_rows=max_rows)
            else:
                lg, _ = model(xb)
        out.append(lg.detach().float().numpy())
    return np.concatenate(out)


def per_position_loss(logits, y):
    """(N, T) cross-entropy, NaN where the target is -100."""
    lg = torch.from_numpy(logits)
    yy = torch.from_numpy(y)
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yy.reshape(-1), ignore_index=-100, reduction='none')
    ce = ce.reshape(y.shape).numpy().astype(np.float64)
    ce[y == -100] = np.nan
    return ce


def stories_window_loss(model, xv, yv, max_rows, bs=32):
    """Mean cross-entropy of each validation window (N,), without holding the logits of every window."""
    out = []
    for i in range(0, len(xv), bs):
        lg = predict_logits(model, xv[i:i + bs], yv[i:i + bs], max_rows, bs)
        out.append(per_position_loss(lg, yv[i:i + bs]).mean(axis=1))
    return np.concatenate(out)


def force_report(model, x_np, n_seq=8):
    """Per layer, on n_seq sequences: mean norm of the V_theta force, of the pair action and of the pair reaction
    over the valid positions, and how far the pair forces of a row are from summing to zero. For the one-way
    arms the reaction is the force the sources would feel; the model does not apply it."""
    if model.pair_mode == 'none':
        return None
    x = torch.from_numpy(x_np[:n_seq])
    B, T = x.shape
    if model.pair_mode == 'mutual':
        xr = x.repeat_interleave(T, dim=0)
        row_len = torch.arange(1, T + 1).repeat(B)
    else:
        xr, row_len = x, torch.full((B,), T)
    keep = xr[torch.arange(len(xr)), row_len - 1] != DYCK_CFG.pad_id if model.cfg.vocab_size < 100 else None
    if keep is not None:
        xr, row_len = xr[keep], row_len[keep]
    valid = (torch.arange(T).unsqueeze(0) < row_len.unsqueeze(1)).unsqueeze(-1)       # (R, T, 1)
    rl = row_len if model.pair_mode == 'mutual' else None
    model._row_len = rl
    rows = []
    try:
        with torch.enable_grad():
            h = model._embed(xr).detach()
            h_prev = h
            m_b, gamma, dt = model.compute_mass(xr), model.gamma, model.cfg.dt
            for ell in range(model.cfg.L):
                action, reaction = model.pair_forces(h, ell, rl)
                a = h.clone().requires_grad_(True)
                f_th = -torch.autograd.grad(model.V_theta(causal_cumulative_mean(h), a).sum(), a)[0]
                nv = valid.sum()
                mean_norm = lambda f: float((f.norm(dim=-1, keepdim=True) * valid).sum() / nv)
                tot = ((action + reaction) * valid).sum(dim=1).norm(dim=-1)
                scale = ((action.norm(dim=-1, keepdim=True) + reaction.norm(dim=-1, keepdim=True)) * valid).sum(dim=(1, 2))
                multi = row_len >= 2
                rows.append(dict(layer=ell, v_theta=mean_norm(f_th), action=mean_norm(action),
                                 reaction=mean_norm(reaction),
                                 momentum_imbalance=float((tot[multi] / scale[multi].clamp_min(1e-30)).mean())))
                h_new, h_prev_out = model._layer_step_ex(h, h_prev, m_b, gamma, dt, ell)
                h, h_prev = h_new.detach(), h_prev_out.detach()
    finally:
        model._row_len = None
    return rows


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=list(TASKS))
    ap.add_argument('--arm', required=True, choices=list(ARMS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--phase', default='main', choices=['smoke', 'select', 'main'])
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--out', default=str(HERE / 'results'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--batch', type=int, default=None, help='smoke only: override the batch size')
    ap.add_argument('--positions', type=int, default=None, help='smoke only: override the positions per sequence')
    ap.add_argument('--vphi', default=None, help='smoke only: d_type,d_angle,phi_hidden,theta_hidden')
    a = ap.parse_args()
    if a.phase != 'smoke' and (a.batch or a.positions or a.vphi):
        raise SystemExit('--batch, --positions and --vphi are for the smoke phase only')
    if a.batch:
        TASKS[a.task]['batch'] = a.batch
    if a.positions:
        TASKS[a.task]['positions'] = a.positions
    if a.vphi:
        dl, K, ph, th = (int(v) for v in a.vphi.split(','))
        TASKS[a.task]['model'].update(v_phi_d_type=dl, v_phi_d_angle=K, v_phi_phi_hidden=ph, v_phi_theta_hidden=th)

    torch.set_num_threads(a.threads)
    tk = TASKS[a.task]
    steps = a.steps or (tk['select_steps'] if a.phase == 'select' else tk['steps'])
    out = Path(a.out) / a.task / a.phase
    tag = f'{a.arm}_s{a.seed}_lr{a.lr:g}'
    write = a.phase != 'smoke'
    if write:
        out.mkdir(parents=True, exist_ok=True)
        if (out / f'{tag}.json').exists():
            print(f'[skip] {a.task} {tag} done'); return

    if a.task == 'dyck':
        sp = dyck_splits()
        xtr, ytr = sp['train']
        xva, yva = sp['val']
    else:
        train_ids, xva, yva = stories_data()

    model = build(a.task, a.arm, a.seed)
    np_rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    warm = 200

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        p = (s - warm) / max(1, steps - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def quick_val():
        model.eval()
        if a.task == 'stories':
            return float(stories_window_loss(model, xva[:256], yva[:256], tk['max_rows']).mean())
        lg = predict_logits(model, xva[:500], yva[:500], tk['max_rows'], 64)
        return float(np.nanmean(per_position_loss(lg, yva[:500])))

    print(f'[{a.task} {tag}] {n_params(model):,} trainable parameters, {steps} steps, batch {tk["batch"]}', flush=True)
    log, run, t0, status = [], [], time.time(), 'ok'
    for step in range(steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        if a.task == 'dyck':
            idx = np_rng.integers(0, len(xtr), tk['batch'])
            xb, yb = xtr[idx], ytr[idx]
        else:
            xb, yb = stories_batch(train_ids, tk['batch'], np_rng)
        yb = sample_positions(yb, tk['positions'], np_rng)
        model.train()
        xb, yb = torch.from_numpy(xb), torch.from_numpy(yb)
        loss = model.loss_at_targets(xb, yb)
        if not torch.isfinite(loss):
            status = f'non-finite loss at step {step}'
            break
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        run.append(loss.item())
        every = 5 if a.phase == 'smoke' else tk['log_every']
        if (step + 1) % every == 0 or step + 1 == steps:
            rec = dict(step=step + 1, train_loss=float(np.mean(run)), grad_norm=gn,
                       elapsed_s=round(time.time() - t0, 1))
            if a.phase != 'smoke':
                rec['val_loss_quick'] = quick_val()
            log.append(rec)
            run = []
            print(f'[{a.task} {tag}] step {step + 1} train {rec["train_loss"]:.4f} '
                  + (f'val {rec["val_loss_quick"]:.4f} ' if 'val_loss_quick' in rec else '')
                  + f'grad {gn:.2f} {rec["elapsed_s"]:.0f}s', flush=True)

    train_seconds = round(time.time() - t0, 1)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3 if sys.platform == 'darwin' else 1024 ** 2)
    print(f'[{a.task} {tag}] {train_seconds:.0f}s for {steps} steps = {train_seconds / steps:.3f} s per step, '
          f'peak memory {peak_gb:.2f} GB', flush=True)
    if not write:
        return

    model.eval()
    res = dict(task=a.task, arm=a.arm, seed=a.seed, lr=a.lr, steps=steps, phase=a.phase, status=status,
               n_params=n_params(model), train_seconds=train_seconds,
               seconds_per_step=round(train_seconds / max(1, steps), 3), peak_memory_gb=round(peak_gb, 2),
               config=dict(model=TASKS[a.task]['model'], batch=tk['batch'], positions=tk['positions'],
                           xi_live=True, **ARMS[a.arm]),
               gamma=float(model.gamma), mass=float(model.m_global), log=log)
    arrays = {}
    if a.task == 'dyck':
        lg = predict_logits(model, xva, yva, tk['max_rows'], 64)
        res['val'] = dict(loss=float(np.nanmean(per_position_loss(lg, yva))))
        if a.phase == 'main':
            for split in ('test', 'deep'):
                x, y = sp[split]
                lg = predict_logits(model, x, y, tk['max_rows'], 64)
                ann = annotate(x)
                corr = top_correct(lg, ann)
                ce = per_position_loss(lg, y)
                res[split] = dict(loss=float(np.nanmean(ce)),
                                  next_token_acc=float((lg.argmax(-1) == y)[y != -100].mean()),
                                  memory=summarise(corr, ann, ann['memory']),
                                  counts_only_ceiling=float(bag_bound_positions(ann)[ann['memory']].mean()))
                arrays[f'{split}_correct'] = corr & ann['memory']
                arrays[f'{split}_memory'] = ann['memory']
                arrays[f'{split}_loss'] = ce.astype(np.float32)
            res['forces'] = force_report(model, sp['test'][0])
    else:
        wl = stories_window_loss(model, xva, yva, tk['max_rows'])
        res['val'] = dict(loss=float(wl.mean()), n_windows=int(len(wl)),
                          se_over_windows=float(wl.std(ddof=1) / math.sqrt(len(wl))))
        if a.phase == 'main':
            arrays['val_window_loss'] = wl.astype(np.float32)
            res['forces'] = force_report(model, xva)
    if a.phase == 'main':
        np.savez_compressed(out / f'{tag}_arrays.npz', **arrays)
        torch.save(model.state_dict(), out / f'{tag}.pt')
    (out / f'{tag}.json').write_text(json.dumps(res, indent=1))
    print(f'[{a.task} {tag}] done: val loss {res["val"]["loss"]:.4f}'
          + (f', deep top accuracy {res["deep"]["memory"]["acc"]:.4f}' if 'deep' in res else ''), flush=True)


if __name__ == '__main__':
    main()
