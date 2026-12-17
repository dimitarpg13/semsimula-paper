"""
Pre-run checks of stage C1 (note section 7.1). CPU, a few minutes.

  K1 the strings: every string of every split is a valid Dyck-2 string, its length even and within the drawn range,
     its deepest nesting the D it was drawn for; memory positions per depth on the C1 test and in training.
  K2 the constants: every arm with positions has 130 learned positions; R6.h.1's slowest moving average starts at
     horizon 128 (decay 1 - 1/128); trainable parameter counts.
  K3 causality at full length (129 inputs): changing the tokens after a position leaves every logit up to it
     unchanged, for every C1 arm, in training and evaluation mode, with random weights of ordinary size.
  K4 the training path between positions: the gradient of the loss at the last position with respect to the position
     embedding of position 1 is nonzero for r6h1g and sarfg.
  K5 cost: seconds per training step (batch of 64 C1 training strings, 2 threads, under whatever else is running) and
     the peak memory of this process.

    python3 checks_c1.py   ->   results_c1/checks_output.txt
"""
from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'dyck_gen1'))
import c1_arms                                                    # noqa: E402
from c1_arms import build, C1_ARMS, SPLM_ARMS, n_params, write_logfreq   # noqa: E402
from c1_data import make_c1, C1_MAX_BRACKETS, C1_MAX_LEN          # noqa: E402
from dyck_tasks import annotate, DYCK_CFG                         # noqa: E402

OUT = HERE / 'results_c1'
OUT.mkdir(exist_ok=True)
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def scramble(model, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5)
    return model


def logits_of(model, x, arm):
    ctx = torch.enable_grad() if arm in SPLM_ARMS else torch.no_grad()
    with ctx:
        lg, _ = model(x)
    return lg.detach()


torch.set_num_threads(2)
sp = make_c1()
lf = write_logfreq(sp['train'][1], OUT / 'logfreq_surprisal.npy')
ok_all = True

say('K1 the strings')
for split in ('train', 'val', 'test'):
    x, y, dmax = sp[split]
    ann = annotate(x)
    n_br = (x != DYCK_CFG.pad_id).sum(1) - 1
    ok = bool((x[:, 0] == DYCK_CFG.bos_id).all())
    ok &= bool((n_br % 2 == 0).all() and (n_br <= C1_MAX_BRACKETS).all())
    ok &= bool((n_br >= np.maximum(8, 2 * dmax)).all())
    ok &= bool((ann['depth'].max(1) == dmax).all())
    last = n_br                                               # index of the last bracket in x
    ok &= bool((ann['depth'][np.arange(len(x)), last] == 0).all())
    ok &= bool(((y == DYCK_CFG.eos_id).sum(1) == 1).all())
    ok_all &= ok
    say(f'  {split:5s} {len(x):6d} strings, lengths {n_br.min()} to {n_br.max()} (mean {n_br.mean():.1f}), '
        f'maximum depth {dmax.min()} to {dmax.max()}: {"PASS" if ok else "FAIL"}')
    if split in ('train', 'test'):
        mem, dep = ann['memory'], ann['depth']
        counts = [int((mem & (dep == d)).sum()) for d in range(1, 32)]
        say(f'    memory positions by depth: ' + ', '.join(f'{d}:{c}' for d, c in zip(range(1, 32), counts)))
        if split == 'test':
            ok = min(counts) >= 200
            ok_all &= ok
            say(f'    at least 200 at every depth 1 to 31: {"PASS" if ok else "FAIL"}')

say('')
say('K2 the constants')
for arm in C1_ARMS:
    torch.manual_seed(1)
    m = build(arm, lf)
    P = getattr(m, 'P', None)
    rows = None if P is None else P.shape[0]
    ok = rows in (None, C1_MAX_LEN) and (arm != 'lstm' or rows is None) and (arm == 'lstm' or rows == C1_MAX_LEN)
    extra = ''
    if arm == 'r6h1g':
        a = m.xi_module.alpha.detach()
        ok &= abs(float(a[-1]) - (1 - 1 / C1_MAX_BRACKETS)) < 1e-5
        extra = f'  decays at initialisation {", ".join(f"{float(v):.4f}" for v in a)}'
    ok_all &= ok
    say(f'  {arm:6s} positions {rows}  parameters {n_params(m):,d}{extra}  {"PASS" if ok else "FAIL"}')

say('')
say('K3 causality at full length: max |logit change| at positions <= k after changing every token after k')
xc = torch.from_numpy(sp['test'][0][-8:].copy())                 # strings of maximum depth 32, long
T = xc.shape[1]
for arm in C1_ARMS:
    torch.manual_seed(1)
    m = scramble(build(arm, lf), 7)
    worst = {}
    for mode in ('train', 'eval'):
        m.train(mode == 'train')
        base = logits_of(m, xc, arm)
        w = 0.0
        for k in (10, 60, 110):
            x2 = xc.clone()
            g = torch.Generator().manual_seed(k)
            x2[:, k + 1:] = torch.randint(3, 7, (xc.shape[0], T - k - 1), generator=g)
            w = max(w, float((logits_of(m, x2, arm)[:, :k + 1] - base[:, :k + 1]).abs().max()))
        worst[mode] = w
    ok = max(worst.values()) < 1e-5
    ok_all &= ok
    say(f'  {arm:6s} train {worst["train"]:.2e}  eval {worst["eval"]:.2e}  {"PASS" if ok else "FAIL"}')

say('')
say('K4 the training path between positions: |d loss(last position) / d P[1]|')
xs = xc[:4, :100]
for arm in ('r6h1g', 'sarfg'):
    torch.manual_seed(1)
    m = scramble(build(arm, lf), 7)
    m.train()
    logits, _ = m(xs)
    loss = torch.nn.functional.cross_entropy(logits[:, -1], xs[:, -1])
    g, = torch.autograd.grad(loss, m.P)
    val = float(g[1].abs().max())
    ok = val > 1e-8
    ok_all &= ok
    say(f'  {arm:6s} {val:.2e}  expected nonzero  {"PASS" if ok else "FAIL"}')

say('')
say('K5 cost: seconds per training step (batch 64, 2 threads, under the current load), after one warm-up step')
xtr, ytr, _ = sp['train']
rng = np.random.default_rng(0)
for arm in C1_ARMS:
    torch.manual_seed(1)
    m = build(arm, lf)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    times = []
    for i in range(4):
        idx = rng.integers(0, len(xtr), 64)
        t0 = time.time()
        _, loss = m(torch.from_numpy(xtr[idx]), torch.from_numpy(ytr[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
        times.append(time.time() - t0)
    s = float(np.mean(times[1:]))
    say(f'  {arm:6s} {s:.2f} s per step  -> 1,000 steps {s * 1000 / 3600:.2f} h, 4,000 steps {s * 4000 / 3600:.2f} h')
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30      # bytes on macOS
say(f'  peak memory of this process {rss:.2f} GB')

say('')
say('ALL CHECKS PASS' if ok_all else 'SOME CHECK FAILED')
(OUT / 'checks_output.txt').write_text('\n'.join(lines) + '\n')
