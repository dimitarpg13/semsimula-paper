"""
The live twins of the Gen 1 Dyck models, and check WG0.

Note: companion_notes/expressivity/The_Writing_Gradient_Tests.md (section 1.2)

A live twin has the weights and the forward pass of an as-built model, and the exact gradient of the same loss.
Its context is built from the live states, and the force is taken with respect to a copy of the state, so the
force is still the partial derivative at fixed context and the model stays causal.

  arm     as-built class                          live twin
  splm    CausalSPLM (dyck_gen1/arms.py)          LiveSPLM: the mean of the live embeddings, force at a copy
  sarf    ScalarPotentialLMSARF                   TrainedContextSARF (the step of the arm sarfg)
  r6h1    ScalarPotentialLMSARFMassLNMultiXi      TrainedContextMultiXi (the step of the arm r6h1g)
  r6e     ScalarPotentialLMSARFMassLNMultiHiPPO   the same step, which calls the model's own context module
  r6i     ScalarPotentialLMSARFMassLNMultiS4D     the same
  sarfg   the class of sarf, weights of sarfg     TrainedContextSARF
  r6h1g   the class of r6h1, weights of r6h1g     TrainedContextMultiXi

The three R6 classes share one integration loop and differ only in their context module, so one step serves them all.

Check WG0, on every checkpoint found (and on the weights at initialisation):
  WG0a  the as-built model and its twin give the same logits on 16 training strings, in training mode (the mode
        the gradients are taken in) and in evaluation mode: the largest difference is exactly 0.
  WG0b  causality and the cut: the gradient of the loss at position t with respect to the input embedding at s
        is exactly 0 for every s > t, in both models; for s < t it is exactly 0 in the as-built model and not
        0 in the twin.
  WG0c  the twin's gradient is the exact gradient: in float64, along the writing direction (the difference of
        the two gradients, where they disagree by the whole writing term), the central finite difference of the
        loss agrees with the twin at least 1,000 times more closely than with the as-built model.

    python3 live_twins.py            # every arm and seed: trained checkpoints found, and initial weights
    python3 live_twins.py --init     # initial weights only (runs before any checkpoint exists)

Writes results/wg/wg0_output.txt.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DYCK = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(DYCK))
from arms import (build, write_logfreq, CausalSPLM, TrainedContextSARF, TrainedContextMultiXi,   # noqa: E402
                  ScalarPotentialLMSARF, ScalarPotentialLMSARFMassLNMultiXi,
                  ScalarPotentialLMSARFMassLNMultiHiPPO, ScalarPotentialLMSARFMassLNMultiS4D)
from dyck_tasks import make_splits                                                                 # noqa: E402

OUT = HERE / 'results' / 'wg'
AS_BUILT_ARMS = ('splm', 'sarf', 'r6h1', 'r6e', 'r6i')
TRAINED_CONTEXT = {'sarfg': 'sarf', 'r6h1g': 'r6h1'}      # context-trained arm -> its as-built arm
GEN1_ARMS = AS_BUILT_ARMS + tuple(TRAINED_CONTEXT)
SEEDS = (0, 1, 2)
GROUPS = ('potential', 'embeddings', 'positions', 'mass and damping', 'context kernel')


class LiveSPLM(CausalSPLM):
    """The original SPLM with the exact gradient: the context is the mean of the live embeddings (as model.py
    computed it), and the force is taken with respect to a copy of the state, so it never passes through the
    context (the leak of model.py's first step is not restored)."""

    def _embed_and_pool(self, x):
        B, T = x.shape
        emb = self.E(x) + self.P[:T].unsqueeze(0)
        xi = emb.cumsum(dim=1) / torch.arange(1, T + 1, device=x.device, dtype=emb.dtype).view(1, T, 1)
        return emb, xi

    def integrate(self, emb, xi, return_trajectory=False):
        cfg = self.cfg
        h, v = emb, torch.zeros_like(emb)
        m, gamma, dt = self.m, self.gamma, cfg.dt
        for _ in range(cfg.L):
            if not h.requires_grad:
                h = h.requires_grad_(True)
            h_in = h.clone()                              # the force differentiates this copy only
            V = self.V_theta(xi, h_in).sum()
            (grad_V,) = torch.autograd.grad(V, h_in, create_graph=self.training, retain_graph=True)
            f = -grad_V
            v = (v + dt * f / m) / (1.0 + dt * gamma)
            h = h_in + dt * v
        return h, None


def _live_r6(cls):
    return type(f'Live{cls.__name__}', (cls,), {'integrate': TrainedContextMultiXi.integrate,
                                                '__module__': __name__})


LIVE_HIPPO = _live_r6(ScalarPotentialLMSARFMassLNMultiHiPPO)
LIVE_S4D = _live_r6(ScalarPotentialLMSARFMassLNMultiS4D)

AS_BUILT_CLASS = {'splm': CausalSPLM, 'sarf': ScalarPotentialLMSARF, 'sarfg': ScalarPotentialLMSARF,
                  'r6h1': ScalarPotentialLMSARFMassLNMultiXi, 'r6h1g': ScalarPotentialLMSARFMassLNMultiXi,
                  'r6e': ScalarPotentialLMSARFMassLNMultiHiPPO, 'r6i': ScalarPotentialLMSARFMassLNMultiS4D}
TWIN_CLASS = {'splm': LiveSPLM, 'sarf': TrainedContextSARF, 'sarfg': TrainedContextSARF,
              'r6h1': TrainedContextMultiXi, 'r6h1g': TrainedContextMultiXi, 'r6e': LIVE_HIPPO, 'r6i': LIVE_S4D}


# --------------------------------------------------------------------------------------------------------------
# Loading

def logfreq_path() -> Path:
    p = DYCK / 'results' / 'logfreq_surprisal.npy'
    if not p.exists():
        write_logfreq(make_splits()['train'][1], p)
    return p


def checkpoint(arm: str, seed: int) -> Path | None:
    """The main-run checkpoint of an arm and seed (dyck_gen1/results/main), or None if it does not exist yet."""
    found = sorted((DYCK / 'results' / 'main').glob(f'{arm}_s{seed}_lr*.pt'))
    if len(found) > 1:
        raise RuntimeError(f'more than one checkpoint for {arm} seed {seed}: {found}')
    return found[0] if found else None


def load_pair(arm: str, seed: int, weights: str = 'trained'):
    """(as-built model, live twin) with the same weights. weights='init' gives the initial weights of the run
    with this seed (train_arm.py seeds torch before building); a context-trained arm starts from the same
    initial weights as its as-built arm."""
    torch.manual_seed(seed)
    model = build(arm, logfreq_path())
    if weights == 'trained':
        ck = checkpoint(arm, seed)
        if ck is None:
            raise FileNotFoundError(f'no checkpoint for {arm} seed {seed}')
        model.load_state_dict(torch.load(ck, map_location='cpu'))
    elif weights != 'init':
        raise ValueError(weights)
    asb = copy.deepcopy(model)
    asb.__class__ = AS_BUILT_CLASS[arm]
    twin = copy.deepcopy(model)
    twin.__class__ = TWIN_CLASS[arm]
    return asb, twin


# --------------------------------------------------------------------------------------------------------------
# Gradients

def param_group(name: str) -> str:
    if name.startswith('V_theta.'):
        return 'potential'
    if name == 'E.weight':
        return 'embeddings'
    if name == 'P':
        return 'positions'
    if name in ('raw_m', 'raw_gamma', 'raw_m_bias', 'raw_logfreq_alpha'):
        return 'mass and damping'
    if name.startswith('xi_module.'):
        return 'context kernel'
    raise KeyError(name)


def trainable(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def group_index(model) -> dict:
    """{group: boolean mask over the flat parameter vector}, in the order of trainable(model)."""
    sizes = [(param_group(n), p.numel()) for n, p in trainable(model)]
    total = sum(s for _, s in sizes)
    masks = {g: np.zeros(total, bool) for g in GROUPS}
    i = 0
    for g, s in sizes:
        masks[g][i:i + s] = True
        i += s
    return masks


def flat_grad(model, x, y) -> tuple[np.ndarray, float]:
    """The gradient of the model's training loss on (x, y) as one float64 vector, and the loss."""
    model.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    loss.backward()
    g = [(p.grad if p.grad is not None else torch.zeros_like(p)).detach().double().reshape(-1)
         for _, p in trainable(model)]
    return torch.cat(g).numpy(), float(loss.detach())


def input_grads(model, x, y, t):
    """Row r: the gradient of the loss at position t[r] (target y[r, t[r]]) with respect to every input
    embedding e_s = E(x)_s + P_s of that row. Rows do not interact, so one backward pass serves them all.
    Returns (n, T, d)."""
    delta = torch.zeros(x.shape[0], x.shape[1], model.cfg.d, dtype=model.E.weight.dtype, requires_grad=True)
    hook = model.E.register_forward_hook(lambda mod, inp, out: out + delta)
    try:
        logits, _ = model(x)
    finally:
        hook.remove()
    rows = torch.arange(x.shape[0])
    loss = F.cross_entropy(logits[rows, t], y[rows, t], reduction='sum')
    (g,) = torch.autograd.grad(loss, delta)
    return g.detach()


# --------------------------------------------------------------------------------------------------------------
# Check WG0

def _logit_diffs(asb, twin, x):
    out = {}
    for mode in ('train', 'eval'):
        asb.train(mode == 'train'); twin.train(mode == 'train')
        with torch.enable_grad():
            a, _ = asb(x)
            b, _ = twin(x)
        out[mode] = float((a - b).abs().max())
    return out


def _input_grad_pattern(model, x, y, t):
    """(largest |gradient| at s > t, largest |gradient| at s < t) over the rows."""
    model.train()
    g = input_grads(model, x, y, t).norm(dim=-1)                    # (n, T)
    s = torch.arange(x.shape[1]).view(1, -1)
    after = g[s > t.view(-1, 1)]
    before = g[s < t.view(-1, 1)]
    return float(after.max()) if after.numel() else 0.0, float(before.max())


def _fd_check(asb, twin, x, y):
    """Along the writing direction u = w / |w| (w = twin gradient - as-built gradient, float64), compare each
    model's directional derivative with the central finite difference of the loss. The two derivatives differ
    by exactly |w| there, so the finite difference must side with one of them. Steps 1e-4 and 1e-5; the smaller
    error is kept (the S4D kernel of r6i is built in float32 inside a float64 model, which favours the larger
    step). Returns the absolute errors and |w|."""
    asb, twin = copy.deepcopy(asb).double(), copy.deepcopy(twin).double()
    asb.train(); twin.train()
    g_ex, _ = flat_grad(twin, x, y)
    g_det, _ = flat_grad(asb, x, y)
    w = g_ex - g_det
    w_norm = float(np.linalg.norm(w))
    u_flat = w / w_norm
    shapes = [p.shape for _, p in trainable(twin)]
    u, i = [], 0
    for sh in shapes:
        k = int(np.prod(sh)) if len(sh) else 1
        u.append(torch.from_numpy(u_flat[i:i + k]).reshape(sh))
        i += k

    def loss_at(scale):
        with torch.no_grad():
            for (_, p), ui in zip(trainable(twin), u):
                p.add_(scale * ui)
        _, loss = twin(x, y)
        with torch.no_grad():
            for (_, p), ui in zip(trainable(twin), u):
                p.sub_(scale * ui)
        return float(loss.detach())

    d_ex, d_det = float(g_ex @ u_flat), float(g_det @ u_flat)
    best = None
    for eps in (1e-4, 1e-5):
        fd = (loss_at(eps) - loss_at(-eps)) / (2 * eps)
        e = dict(eps=eps, fd=fd, twin=abs(d_ex - fd), asb=abs(d_det - fd))
        if best is None or e['twin'] < best['twin']:
            best = e
    best['w_norm'] = w_norm
    return best


def check_pair(arm, seed, weights, data):
    asb, twin = load_pair(arm, seed, weights)
    x16, y16, x4, y4, t4 = data
    ld = _logit_diffs(asb, twin, x16)
    a_after, a_before = _input_grad_pattern(asb, x4, y4, t4)
    w_after, w_before = _input_grad_pattern(twin, x4, y4, t4)
    fd = _fd_check(asb, twin, x4, y4)
    ok_a = ld['train'] == 0.0 and ld['eval'] == 0.0
    ok_b = a_after == 0.0 and w_after == 0.0 and a_before == 0.0 and w_before > 0.0
    ok_c = fd['twin'] < 1e-3 * fd['asb']
    line = (f'{arm:6s} s{seed} {weights:7s} | WG0a logits max diff train {ld["train"]:.1e} eval {ld["eval"]:.1e} '
            f'{"PASS" if ok_a else "FAIL"} | WG0b s>t: as built {a_after:.1e}, twin {w_after:.1e}; '
            f's<t: as built {a_before:.1e}, twin {w_before:.2e} {"PASS" if ok_b else "FAIL"} | '
            f'WG0c |w| {fd["w_norm"]:.2e}, finite-difference error: twin {fd["twin"]:.1e}, as built {fd["asb"]:.1e} '
            f'{"PASS" if ok_c else "FAIL"}')
    return ok_a and ok_b and ok_c, line


def wg0_data():
    xtr, ytr = make_splits()['train']
    rng = np.random.default_rng(4241)
    idx = rng.integers(0, len(xtr), 16)
    x16, y16 = torch.from_numpy(xtr[idx]), torch.from_numpy(ytr[idx])
    # four short strings for the input-gradient and finite-difference checks: the first 24 tokens, t inside
    lengths = (ytr != -100).sum(1)
    pick = np.flatnonzero(lengths >= 24)[:4]
    x4, y4 = torch.from_numpy(xtr[pick, :24]), torch.from_numpy(ytr[pick, :24])
    t4 = torch.tensor([12, 15, 18, 21])
    return x16, y16, x4, y4, t4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', action='store_true', help='initial weights only')
    ap.add_argument('--arms', default=','.join(GEN1_ARMS))
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    data = wg0_data()
    lines, all_ok, t0 = [], True, time.time()
    for arm in a.arms.split(','):
        for seed in SEEDS:
            todo = []
            if arm in AS_BUILT_ARMS:
                todo.append('init')
            if not a.init and checkpoint(arm, seed) is not None:
                todo.append('trained')
            for weights in todo:
                ok, line = check_pair(arm, seed, weights, data)
                all_ok &= ok
                lines.append(line)
                print(line, flush=True)
    lines.append(f'{"ALL PASS" if all_ok else "SOME FAIL"} ({len(lines)} models, {time.time() - t0:.0f} s)')
    print(lines[-1])
    name = 'wg0_output_init.txt' if a.init else 'wg0_output.txt'
    (OUT / name).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
