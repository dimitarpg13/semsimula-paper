"""
Pre-run checks of the test of where the v0 models fail (note section 4.4). CPU, about a minute.

  W1 causality of the two new arms: changing the tokens after position k leaves every logit at positions <= k
     unchanged, in training and in evaluation mode, as built and with random weights of ordinary size.
  W2 the training path between positions: the gradient of the loss at the last position with respect to the
     position embedding of position 1 is nonzero (the context is trained, as in the parent arms).
  W3 the damping stays fixed: after 5 training steps at the largest learning rate of the grid (1e-2), the damping
     of each new arm is still its target value, and the mass of sarfg_g030 has moved (it stays learned).
  W4 only the damping differs from the parent: at the same seed every parameter equals the parent's, except the
     damping's raw parameter in sarfg_g030; with the parent's damping set to the new value, the logits agree
     exactly.
  W5 the extrapolation strings (stage A2): every string is a valid Dyck-2 string of 64 brackets whose maximum depth
     is the depth it was drawn for; the memory positions per depth.
  W6 the saved Gen 1 deep-test arrays match the deep test regenerated here (the same memory positions), so the
     depth-by-position breakdown of stage A1 reads the right positions.

    python3 checks_wf.py   ->   results/checks_output.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GEN1 = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GEN1))
from dyck_tasks import (make_splits, annotate, DYCK_CFG, generate_depth_controlled_dataset)   # noqa: E402
from wf_arms import build, NEW_ARMS, SARF_FIXED_GAMMA, R6_SWAP_GAMMA, write_logfreq, n_params  # noqa: E402
from wf_strings import make_a2, A2_DEPTHS, N_BRACKETS                                          # noqa: E402

OUT = HERE / 'results'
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


def logits_of(model, x):
    with torch.enable_grad():
        lg, _ = model(x)
    return lg.detach()


torch.set_num_threads(4)
sp = make_splits(n_train=2000)
lf = write_logfreq(sp['train'][1], OUT / 'logfreq_surprisal_checks.npy')
x = torch.from_numpy(sp['test'][0][:16].copy())
T = x.shape[1]
ok_all = True

say('W1 causality: max |logit change| at positions <= k after changing every token after k')
for arm in NEW_ARMS:
    for weights in ('built', 'random'):
        torch.manual_seed(1)
        m = build(arm, lf)
        if weights == 'random':
            scramble(m, 7)
        worst = {}
        for mode in ('train', 'eval'):
            m.train(mode == 'train')
            base = logits_of(m, x)
            w = 0.0
            for k in (5, 20, 40):
                x2 = x.clone()
                g = torch.Generator().manual_seed(k)
                x2[:, k + 1:] = torch.randint(3, 7, (x.shape[0], T - k - 1), generator=g)
                w = max(w, float((logits_of(m, x2)[:, :k + 1] - base[:, :k + 1]).abs().max()))
            worst[mode] = w
        passed = max(worst.values()) < 1e-5
        ok_all &= passed
        say(f'  {arm:11s} {weights:6s} train {worst["train"]:.2e}  eval {worst["eval"]:.2e}  '
            f'{"PASS" if passed else "FAIL"}')

say('')
say('W2 the training path between positions: |d loss(last position) / d P[1]|')
xs = x[:4, :30]
for arm in NEW_ARMS:
    torch.manual_seed(1)
    m = scramble(build(arm, lf), 7)
    m.train()
    logits, _ = m(xs)
    loss = torch.nn.functional.cross_entropy(logits[:, -1], xs[:, -1])
    g, = torch.autograd.grad(loss, m.P)
    val = float(g[1].abs().max())
    passed = val > 1e-8
    ok_all &= passed
    say(f'  {arm:11s} {val:.2e}  expected nonzero  {"PASS" if passed else "FAIL"}')

say('')
say('W3 the damping stays fixed over 5 training steps at learning rate 1e-2')
xtr, ytr = sp['train']
for arm, target in (('sarfg_g030', SARF_FIXED_GAMMA), ('r6h1g_g100', R6_SWAP_GAMMA)):
    torch.manual_seed(1)
    m = build(arm, lf)
    m.train()
    mass0 = float(m.m) if arm == 'sarfg_g030' else None
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.01)
    rng = np.random.default_rng(0)
    for _ in range(5):
        idx = rng.integers(0, len(xtr), 64)
        _, loss = m(torch.from_numpy(xtr[idx]), torch.from_numpy(ytr[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
    gam = float(m.gamma)
    passed = abs(gam - target) < 1e-6
    extra = ''
    if mass0 is not None:
        moved = abs(float(m.m) - mass0) > 1e-6
        passed &= moved
        extra = f'  mass {mass0:.4f} -> {float(m.m):.4f} ({"learned" if moved else "NOT MOVING"})'
    ok_all &= passed
    say(f'  {arm:11s} damping {gam:.6f} (target {target}){extra}  {"PASS" if passed else "FAIL"}')

say('')
say('W4 only the damping differs from the parent arm (seed 1)')
for arm, parent in NEW_ARMS.items():
    torch.manual_seed(1)
    m = build(arm, lf)
    torch.manual_seed(1)
    p = build(parent, lf)
    sm, sp_ = m.state_dict(), p.state_dict()
    differ = [k for k in sm if not torch.equal(sm[k], sp_[k])]
    expect = ['raw_gamma'] if arm == 'sarfg_g030' else []
    if arm == 'sarfg_g030':
        with torch.no_grad():
            p.raw_gamma.copy_(m.raw_gamma)
    else:
        p._gamma_value = R6_SWAP_GAMMA
    m.eval(); p.eval()
    dl = float((logits_of(m, x) - logits_of(p, x)).abs().max())
    passed = differ == expect and dl == 0.0
    ok_all &= passed
    say(f'  {arm:11s} vs {parent:6s} parameters differing: {differ or "none"} (expected {expect or "none"}); '
        f'max |logit difference| with the damping matched {dl:.1e}  {"PASS" if passed else "FAIL"}')

say('')
say('W5 the extrapolation strings (stage A2)')
xa, ya, dmax = make_a2()
ann = annotate(xa)
valid = True
for r in range(len(xa)):
    depth, stack = 0, []
    for t in xa[r, 1:]:
        if DYCK_CFG.is_open(int(t)):
            stack.append(DYCK_CFG.bracket_type_of(int(t)))
        else:
            valid &= bool(stack) and stack.pop() == DYCK_CFG.bracket_type_of(int(t))
    valid &= not stack
valid &= bool((xa[:, 0] == DYCK_CFG.bos_id).all()) and xa.shape[1] == N_BRACKETS + 1
valid &= bool((ann['depth'].max(axis=1) == dmax).all())
ok_all &= valid
say(f'  {len(xa)} strings, {len(A2_DEPTHS)} maximum depths ({A2_DEPTHS[0]} to {A2_DEPTHS[-1]}), '
    f'all valid, 64 brackets, maximum depth as drawn: {"PASS" if valid else "FAIL"}')
mem = ann['memory']
dep = ann['depth']
row = '  memory positions by depth: ' + ', '.join(f'{d}:{int((mem & (dep == d)).sum())}' for d in range(1, 32))
say(row)
say(f'  total memory positions {int(mem.sum())}')

say('')
say('W6 the saved deep-test arrays of the Gen 1 test match the regenerated deep test')
xdp, _, _ = generate_depth_controlled_dataset(DYCK_CFG, 2000, min_depth=5, max_depth=12, seed=2000)
annd = annotate(xdp)
ok6 = True
for arm in ('sarfg', 'r6h1g'):
    for s in range(3):
        z = np.load(GEN1 / 'results/main' / f'{arm}_s{s}_lr0.003_correct.npz')
        ok6 &= z['deep_memory'].shape == annd['memory'].shape and bool((z['deep_memory'] == annd['memory']).all())
ok_all &= ok6
say(f'  deep test {xdp.shape}, memory positions {int(annd["memory"].sum())}; saved masks equal for sarfg and '
    f'r6h1g, seeds 0 to 2: {"PASS" if ok6 else "FAIL"}')

say('')
say('Parameter counts (trainable)')
for arm in list(NEW_ARMS) + list(NEW_ARMS.values()):
    torch.manual_seed(1)
    say(f'  {arm:11s} {n_params(build(arm, lf)):8,d}')

say('')
say('ALL CHECKS PASS' if ok_all else 'SOME CHECK FAILED')
(OUT / 'checks_output.txt').write_text('\n'.join(lines) + '\n')
