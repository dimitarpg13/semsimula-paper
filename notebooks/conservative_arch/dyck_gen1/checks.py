"""
Pre-run checks of the Gen 1 Dyck test (note section 4.4). Untrained models, CPU, a few seconds.

  C1 causality: changing the tokens after position k leaves every logit at positions <= k unchanged,
     for every arm, in training mode and in evaluation mode (a leak through the force, the context or the
     registers would show here; the original SPLM's first step leaked before the fix).
  C2 counts only: the original SPLM gives the same logits at position t for two prefixes with the same
     bracket counts and the same current token in different orders; the other SPLM arms do not (they
     see the order), which is the premise of the counts-only ceiling of section 2.3.
  C3 parameter counts.
  C4 the training path between positions: the gradient of the loss at the last position with respect to the
     position embedding of position 1 is exactly zero for the arms with a detached context (training never
     shapes what an earlier position passes forward) and nonzero for the arms with the context trained and
     for the transformer.

    python3 checks.py   ->   results/checks_output.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dyck_tasks import make_splits                         # noqa: E402
from arms import build, ARMS, SPLM_ARMS, n_params, write_logfreq   # noqa: E402

OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def scramble(model, seed):
    """Random weights of ordinary size (at initialisation the force is tiny and the order barely shows):
    every matrix drawn N(0, 1/fan_in), every vector and scalar left as built."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5)
    return model


def logits_of(model, x, arm):
    if arm in SPLM_ARMS:
        with torch.enable_grad():
            lg, _ = model(x)
    else:
        with torch.no_grad():
            lg, _ = model(x)
    return lg.detach()


torch.manual_seed(0)
torch.set_num_threads(4)
sp = make_splits(n_train=2000)
lf = write_logfreq(sp['train'][1], OUT / 'logfreq_surprisal.npy')
x = torch.from_numpy(sp['test'][0][:16].copy())
T = x.shape[1]
ok_all = True

say('C1 causality: max |logit change| at positions <= k after changing every token after k')
say('   (as built, and with random weights of ordinary size)')
for arm in ARMS:
  for weights in ('built', 'random'):
    torch.manual_seed(1)
    m = build(arm, lf)
    if weights == 'random':
        scramble(m, 7)
    worst = {}
    for mode in ('train', 'eval'):
        m.train(mode == 'train')
        base = logits_of(m, x, arm)
        w = 0.0
        for k in (5, 20, 40):
            x2 = x.clone()
            g = torch.Generator().manual_seed(k)
            x2[:, k + 1:] = torch.randint(3, 7, (x.shape[0], T - k - 1), generator=g)
            new = logits_of(m, x2, arm)
            w = max(w, float((new[:, :k + 1] - base[:, :k + 1]).abs().max()))
        worst[mode] = w
    passed = max(worst.values()) < 1e-5
    ok_all &= passed
    say(f'  {arm:6s} {weights:6s} train {worst["train"]:.2e}  eval {worst["eval"]:.2e}  {"PASS" if passed else "FAIL"}')

say('')
say('C2 counts only: |logit difference| at the last position of two prefixes with equal counts, equal last token')
say('   (random weights of ordinary size; the original SPLM must tie exactly for any weights)')
# valid prefixes with equal counts and equal last token, in different orders
pairs = [([1, 3, 5, 3], [1, 5, 3, 3]),                    # ( [ (     vs  [ ( (
         ([1, 3, 5, 6, 3, 5], [1, 5, 6, 3, 3, 5]),        # ( [ ] ( [ vs  [ ] ( ( [
         ([1, 3, 3, 5, 6, 5], [1, 5, 6, 3, 3, 5])]        # ( ( [ ] [ vs  [ ] ( ( [
for arm in [a for a in ARMS if a in SPLM_ARMS]:
    torch.manual_seed(1)
    m = scramble(build(arm, lf), 7)
    m.eval()
    diffs = []
    for a, b in pairs:
        if sorted(a) != sorted(b) or a[-1] != b[-1]:
            continue
        la = logits_of(m, torch.tensor([a]), arm)[0, -1]
        lb = logits_of(m, torch.tensor([b]), arm)[0, -1]
        diffs.append(float((la - lb).abs().max()))
    expect_same = arm == 'splm'
    passed = (max(diffs) < 1e-6) if expect_same else (min(diffs) > 1e-5)   # 100x float rounding (~1e-7)
    ok_all &= passed
    say(f'  {arm:6s} pairs {len(diffs)}  max diff {max(diffs):.2e}  min diff {min(diffs):.2e}  '
        f'expected {"equal" if expect_same else "different"}  {"PASS" if passed else "FAIL"}')

say('')
say('C4 the training path between positions: |d loss(last position) / d P[1]|')
xs = x[:4, :30]
for arm in [a for a in ARMS if a != 'lstm']:
    torch.manual_seed(1)
    m = scramble(build(arm, lf), 7)
    m.train()
    logits, _ = m(xs)
    loss = torch.nn.functional.cross_entropy(logits[:, -1], xs[:, -1])
    g, = torch.autograd.grad(loss, m.P)
    val = float(g[1].abs().max())
    expect_zero = arm in ('splm', 'sarf', 'r6h1', 'r6e', 'r6i')
    passed = (val == 0.0) if expect_zero else (val > 1e-8)
    ok_all &= passed
    say(f'  {arm:6s} {val:.2e}  expected {"zero" if expect_zero else "nonzero"}  {"PASS" if passed else "FAIL"}')

say('')
say('C3 parameter counts')
for arm in ARMS:
    torch.manual_seed(1)
    say(f'  {arm:6s} {n_params(build(arm, lf)):8,d}')

say('')
say('ALL CHECKS PASS' if ok_all else 'SOME CHECK FAILED')
(OUT / 'checks_output.txt').write_text('\n'.join(lines) + '\n')
