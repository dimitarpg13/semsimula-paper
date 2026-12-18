"""
Pre-run checks of stage C2 (note section 7.2). CPU, a few minutes.

  K1 width 64 is C1: at width 64 every C2 arm has exactly the parameters, names, shapes and initial values of the C1
     arm at the same seed.
  K2 the widths: at widths 8, 16 and 32, R6.h.1's state, positions and potential input follow the width (5 d inputs)
     while the potential's hidden width stays 192 and the decays at initialisation stay those of C1; likewise the
     single-channel SARF-faithful SPLM (2 d inputs, hidden width 256); the LSTM has
     embedding d and 2 d units; the transformer has width d and 4 numbers per head; trainable parameter counts.
  K3 causality at full length (129 inputs): changing the tokens after a position leaves every logit up to it
     unchanged, for every arm at every width, in training and evaluation mode, with random weights of ordinary size.
  K4 the training path between positions: the gradient of the loss at the last position with respect to the position
     embedding of position 1 is nonzero for both SPLMs at every width.
  K5 cost: seconds per training step (batch of 64 C1 training strings, 2 threads, under whatever else is running) and
     the peak memory of this process.

    python3 checks_c2.py   ->   results_c2/checks_output.txt
"""
from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'dyck_gen1'))
import c1_arms                                                    # noqa: E402
import c2_arms                                                    # noqa: E402
from c2_arms import ALL_ARMS, WIDTHS, SPLM_ARMS, n_params, write_logfreq, set_width, gpt_heads   # noqa: E402
from c1_data import make_c1, C1_MAX_LEN                           # noqa: E402

OUT = HERE / 'results_c2'
OUT.mkdir(exist_ok=True)
lines = []
C1_DECAYS = (0.0, 0.802, 0.961, 0.992)


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def scramble(model, seed):
    """Random weights of ordinary size in every matrix (as in checks_c1.py)."""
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

say('K1 width 64 is C1: same parameter names, shapes and initial values at the same seed')
set_width(64)
for arm in ALL_ARMS:
    torch.manual_seed(1)
    a = c1_arms.build(arm, lf).state_dict()
    torch.manual_seed(1)
    b = c2_arms.build(arm, lf).state_dict()
    ok = list(a) == list(b) and all(a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in a)
    ok_all &= ok
    say(f'  {arm:6s} {len(a)} tensors  {"PASS" if ok else "FAIL"}')

say('')
say('K2 the widths')
for d in WIDTHS + [64]:
    set_width(d)
    for arm in ALL_ARMS:
        torch.manual_seed(1)
        m = c2_arms.build(arm, lf)
        if arm == 'r6h1g':
            lin = next(mod for mod in m.V_theta.modules() if isinstance(mod, nn.Linear))
            dec = [float(v) for v in m.xi_module.alpha.detach()]
            ok = (tuple(m.P.shape) == (C1_MAX_LEN, d) and lin.in_features == 5 * d and lin.out_features == 192
                  and all(abs(x - y) < 1e-3 for x, y in zip(dec, C1_DECAYS)))
            extra = (f'positions {tuple(m.P.shape)}, potential {lin.in_features} -> {lin.out_features}, '
                     f'decays {", ".join(f"{v:.3f}" for v in dec)}')
        elif arm == 'sarfg':
            lin = next(mod for mod in m.V_theta.modules() if isinstance(mod, nn.Linear))
            ok = tuple(m.P.shape) == (C1_MAX_LEN, d) and lin.in_features == 2 * d and lin.out_features == 256
            extra = f'positions {tuple(m.P.shape)}, potential {lin.in_features} -> {lin.out_features}'
        elif arm == 'lstm':
            ok = m.rnn.input_size == d and m.rnn.hidden_size == 2 * d
            extra = f'embedding {m.rnn.input_size}, units {m.rnn.hidden_size}, state {4 * d} numbers'
        else:
            emb = next(mod for mod in m.modules() if isinstance(mod, nn.Embedding))
            h = gpt_heads(d)
            ok = emb.weight.shape[1] == d and d % h == 0 and d // h >= 4
            extra = f'width {emb.weight.shape[1]}, {h} heads of {d // h}'
        ok_all &= ok
        say(f'  d={d:2d} {arm:6s} parameters {n_params(m):7,d}  {extra}  {"PASS" if ok else "FAIL"}')

say('')
say('K3 causality at full length: max |logit change| at positions <= k after changing every token after k')
xc = torch.from_numpy(sp['test'][0][-8:].copy())                 # strings of maximum depth 32, long
T = xc.shape[1]
for d in WIDTHS:
    set_width(d)
    for arm in ALL_ARMS:
        torch.manual_seed(1)
        m = scramble(c2_arms.build(arm, lf), 7)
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
        say(f'  d={d:2d} {arm:6s} train {worst["train"]:.2e}  eval {worst["eval"]:.2e}  {"PASS" if ok else "FAIL"}')

say('')
say('K4 the training path between positions: |d loss(last position) / d P[1]| for the two SPLMs')
xs = xc[:4, :100]
for d, arm in [(d, a) for d in WIDTHS for a in ('r6h1g', 'sarfg')]:
    set_width(d)
    torch.manual_seed(1)
    m = scramble(c2_arms.build(arm, lf), 7)
    m.train()
    logits, _ = m(xs)
    loss = torch.nn.functional.cross_entropy(logits[:, -1], xs[:, -1])
    g, = torch.autograd.grad(loss, m.P)
    val = float(g[1].abs().max())
    ok = val > 1e-8
    ok_all &= ok
    say(f'  d={d:2d} {arm:6s} {val:.2e}  expected nonzero  {"PASS" if ok else "FAIL"}')

say('')
say('K5 cost: seconds per training step (batch 64, 2 threads, under the current load), after one warm-up step')
xtr, ytr, _ = sp['train']
rng = np.random.default_rng(0)
for d in WIDTHS:
    set_width(d)
    for arm in ALL_ARMS:
        torch.manual_seed(1)
        m = c2_arms.build(arm, lf)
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
        say(f'  d={d:2d} {arm:6s} {s:.2f} s per step  -> 1,000 steps {s * 1000 / 3600:.2f} h, '
            f'4,000 steps {s * 4000 / 3600:.2f} h')
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30      # bytes on macOS
say(f'  peak memory of this process {rss:.2f} GB')

say('')
say('ALL CHECKS PASS' if ok_all else 'SOME CHECK FAILED')
(OUT / 'checks_output.txt').write_text('\n'.join(lines) + '\n')
