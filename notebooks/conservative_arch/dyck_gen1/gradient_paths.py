"""
What training sees of the path between positions: the true dependence of each position's loss on each input,
against the gradient autograd hands to the optimiser (note: companion_notes/expressivity/
How_a_Detached_Context_Starves_the_Gen1_SPLM.md, section 4).

For one Dyck string of T = 24 positions and four implementations of the same SARF-faithful SPLM step (width 64, 8 steps) plus
the matched transformer, with random weights of ordinary size, in float64:

  true   J_true[t, s] = d loss_t / d e_s . u_s   by central finite differences (eps = 1e-4) on the forward pass
  grad   J_grad[t, s] = < grad_{e_s} loss_t , u_s >   by autograd, as training computes it

where e_s is the input (token plus position embedding) at position s and u_s a fixed random unit direction.

  leaky     the SARF-faithful SPLM with causal_force = False: xi from live h, the force differentiated through xi (the old bug)
  detached  the SARF-faithful SPLM as built (causal_force = True): xi from h.detach()
  live      the same forward as detached, xi from live h, the force taken at fixed xi (an alias of h)
  gpt       the matched transformer

    python3 gradient_paths.py   ->   results/gradient_paths.npz, results/gradient_paths_output.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dyck_tasks import make_splits                                      # noqa: E402
from arms import build, write_logfreq, D, L_STEPS, SPLM_HIDDEN, VOCAB, MAX_LEN   # noqa: E402
from model_sarf import SPLMSARFConfig, ScalarPotentialLMSARF            # noqa: E402

OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
T, EPS = 24, 1e-4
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


def losses_from_embedding(model, kind, e, y):
    """Per-position cross-entropy, from the input embeddings e (1, T, d)."""
    if kind == 'gpt':
        h = e
        for blk in model.blocks:
            h, _ = blk(h, kv_cache=None, use_cache=False)
        logits = model.ln_f(h) @ model.E.weight.T
    else:
        h, _, _ = model.integrate(e)
        logits = h @ model.E.weight.T
    return F.cross_entropy(logits[0], y[0], reduction='none')            # (T,)


def main():
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    sp = make_splits(n_train=10)
    xs, ys = sp['test']
    r = next(i for i in range(len(xs)) if (ys[i] != -100).sum() >= T)
    x = torch.from_numpy(xs[r:r + 1, :T].copy())
    y = torch.from_numpy(ys[r:r + 1, :T].copy())
    lf = write_logfreq(sp['train'][1], OUT / 'logfreq_surprisal.npy')

    torch.manual_seed(0)
    base = scramble(build('sarf', lf).double(), 7)
    models = {}
    leaky = ScalarPotentialLMSARF(SPLMSARFConfig(vocab_size=VOCAB, d=D, max_len=MAX_LEN, v_hidden=SPLM_HIDDEN,
                                                 v_depth=2, L=L_STEPS, causal_force=False)).double()
    leaky.load_state_dict(base.state_dict())
    live = build('sarfg', lf).double()
    live.load_state_dict(base.state_dict())
    models['leaky'], models['detached'], models['live'] = leaky, base, live
    torch.manual_seed(0)
    models['gpt'] = scramble(build('gpt', lf).double(), 7)

    g = torch.Generator().manual_seed(11)
    U = torch.randn(T, D, generator=g)
    U = U / U.norm(dim=1, keepdim=True)
    res = {}
    for kind, m in models.items():
        m.train()                                    # the training graph (create_graph through the force)
        e0 = (m.E(x) + m.P[:T].unsqueeze(0)).detach()
        # true dependence, central differences along u_s
        Jt = np.zeros((T, T))
        # The inputs require a gradient, as the embeddings always do in training: the leaky code builds xi before
        # it marks h as requiring one, so an input without it would silently drop the leak at the first step.
        with torch.enable_grad():
            for s in range(T):
                ep, em = e0.clone(), e0.clone()
                ep[0, s] += EPS * U[s]
                em[0, s] -= EPS * U[s]
                lp = losses_from_embedding(m, kind, ep.requires_grad_(True), y).detach()
                lm = losses_from_embedding(m, kind, em.requires_grad_(True), y).detach()
                Jt[:, s] = ((lp - lm) / (2 * EPS)).numpy()
        # what autograd hands to training
        Jg = np.zeros((T, T))
        e = e0.clone().requires_grad_(True)
        lt = losses_from_embedding(m, kind, e, y)
        for t in range(T):
            gr, = torch.autograd.grad(lt[t], e, retain_graph=True)
            Jg[t] = (gr[0] * U).sum(-1).detach().numpy()
        res[kind] = (Jt, Jg)

    # the two models whose forward passes should be identical
    with torch.enable_grad():
        e0 = (base.E(x) + base.P[:T].unsqueeze(0)).detach()
        a = losses_from_embedding(base, 'detached', e0, y)
        b = losses_from_embedding(live, 'live', e0, y)
    say(f'forward, detached vs live: max |difference of per-position loss| = {float((a - b).abs().max()):.2e}')
    say('')
    tri = dict(below='s < t (earlier input, later loss)', diag='s = t', above='s > t (later input, earlier loss)')
    masks = dict(below=np.tril(np.ones((T, T), bool), -1), diag=np.eye(T, dtype=bool),
                 above=np.triu(np.ones((T, T), bool), 1))
    say(f'{"":10s} {"region":36s} {"true (FD)":>12s} {"gradient":>12s} {"|grad - true| / |true|":>24s}')
    for kind, (Jt, Jg) in res.items():
        for k, msk in masks.items():
            nt, ng = np.linalg.norm(Jt[msk]), np.linalg.norm(Jg[msk])
            rel = np.linalg.norm((Jg - Jt)[msk]) / nt if nt > 0 else float('nan')
            say(f'{kind:10s} {tri[k]:36s} {nt:12.4e} {ng:12.4e} {rel:24.3e}')
        say('')
    np.savez(OUT / 'gradient_paths.npz', T=T, x=x.numpy(), **{f'{k}_true': v[0] for k, v in res.items()},
             **{f'{k}_grad': v[1] for k, v in res.items()})
    (OUT / 'gradient_paths_output.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
