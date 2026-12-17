"""
Check TX1 of the transformer cut test (note: companion_notes/expressivity/The_Transformer_Cut_Test.md, §4):
the cut arm computes the same function as the uncut arm, and its training gradient from a later loss into
anything an earlier position computes is exactly zero, while its weights still receive a gradient.

  a  same seed, same weights: every parameter of gpt and gptcut is equal at initialisation;
  b  same forward: logits equal on a Dyck batch and an induction batch (training mode), random weights of
     ordinary size (every matrix with variance one over its input width);
  c  gradient paths, in float64 on one induction string of 24 positions: the true dependence of the loss at t on
     the input at s (central differences along a random unit direction, step 1e-4) against the gradient
     training sees, summed over the regions s < t and s = t;
  d  the weights of the key and value projections still receive a gradient in the cut arm.

    python3 checks_tx.py   ->   results/checks_tx_output.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / 'dyck_gen1'))
import tx_arms                                   # noqa: E402
import induction_task as ind                     # noqa: E402
from dyck_tasks import make_splits, VOCAB as DVOCAB, MAX_LEN   # noqa: E402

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
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) / p.shape[1] ** 0.5)
    return model


def pair(vocab, max_len, dtype=torch.float32):
    out = []
    for arm in tx_arms.ARMS:
        torch.manual_seed(0)
        out.append(scramble(tx_arms.build(arm, vocab, max_len).to(dtype), 7))
    return out


def losses_from_embedding(m, e, y):
    h = e
    for blk in m.blocks:
        h, _ = blk(h, kv_cache=None, use_cache=False)
    return F.cross_entropy((m.ln_f(h) @ m.E.weight.T)[0], y[0], reduction='none')


def main():
    torch.set_num_threads(2)
    ok = True
    # a: initial weights
    torch.manual_seed(0); g0 = tx_arms.build('gpt', ind.VOCAB, ind.T)
    torch.manual_seed(0); g1 = tx_arms.build('gptcut', ind.VOCAB, ind.T)
    same = all(torch.equal(p, q) for p, q in zip(g0.state_dict().values(), g1.state_dict().values()))
    say(f'TX1a same initial weights for the same seed: {same}  {"PASS" if same else "FAIL"}')
    ok &= same

    # b: same forward, training mode, random weights of ordinary size
    xd = torch.from_numpy(make_splits(n_train=10)['test'][0][:8])
    xi, yi, _, _ = ind.make_batch(np.random.default_rng(5), 8)
    for name, (vocab, ml, xb) in dict(dyck=(DVOCAB, MAX_LEN, xd), induction=(ind.VOCAB, ind.T, torch.from_numpy(xi))).items():
        a, b = pair(vocab, ml)
        a.train(); b.train()
        diff = float((a(xb)[0] - b(xb)[0]).abs().max())
        say(f'TX1b same forward on a {name} batch: largest logit difference {diff:.2e}  {"PASS" if diff == 0 else "FAIL"}')
        ok &= diff == 0

    # c: gradient paths on one induction string, float64
    torch.set_default_dtype(torch.float64)
    T, EPS = 24, 1e-4
    x = torch.from_numpy(xi[:1, :T]); y = torch.from_numpy(yi[:1, :T])
    U = torch.randn(T, tx_arms.D, generator=torch.Generator().manual_seed(11))
    U = U / U.norm(dim=1, keepdim=True)
    below, diag = np.tril(np.ones((T, T), bool), -1), np.eye(T, dtype=bool)
    for m, arm in zip(pair(ind.VOCAB, ind.T, torch.float64), tx_arms.ARMS):
        m.train()
        e0 = (m.E(x) + m.P[:T].unsqueeze(0)).detach()
        Jt = np.zeros((T, T)); Jg = np.zeros((T, T))
        for s in range(T):
            ep, em = e0.clone(), e0.clone()
            ep[0, s] += EPS * U[s]; em[0, s] -= EPS * U[s]
            Jt[:, s] = ((losses_from_embedding(m, ep, y) - losses_from_embedding(m, em, y)) / (2 * EPS)).detach().numpy()
        e = e0.clone().requires_grad_(True)
        lt = losses_from_embedding(m, e, y)
        for t in range(T):
            gr, = torch.autograd.grad(lt[t], e, retain_graph=True)
            Jg[t] = (gr[0] * U).sum(-1).numpy()
        nt_b, ng_b = np.linalg.norm(Jt[below]), np.linalg.norm(Jg[below])
        nt_d, ng_d = np.linalg.norm(Jt[diag]), np.linalg.norm(Jg[diag])
        say(f'TX1c {arm:6s} s < t: true {nt_b:.4e} gradient {ng_b:.4e} | s = t: true {nt_d:.4e} gradient {ng_d:.4e}')
        if arm == 'gptcut':
            passed = ng_b == 0.0 and nt_b > 0
            say(f'     cut arm: the loss depends on earlier inputs, and training sees none of it  {"PASS" if passed else "FAIL"}')
            ok &= passed
        np.savez(OUT / f'checks_tx_paths_{arm}.npz', true=Jt, grad=Jg, x=x.numpy())
    torch.set_default_dtype(torch.float32)

    # d: the cut arm's key and value weights still learn
    _, b = pair(ind.VOCAB, ind.T)
    b.train()
    _, loss = b(torch.from_numpy(xi), torch.from_numpy(yi))
    loss.backward()
    W = b.blocks[1].attn.qkv.weight.grad
    nk, nv = float(W[64:128].norm()), float(W[128:].norm())
    passed = nk > 0 and nv > 0
    say(f'TX1d cut arm, block 2: gradient norm of the key weights {nk:.3e}, of the value weights {nv:.3e}  {"PASS" if passed else "FAIL"}')
    ok &= passed
    say(f'\nTX1 overall: {"PASS" if ok else "FAIL"}')
    (OUT / 'checks_tx_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
