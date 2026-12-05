"""Does draining the repulsion terms after Cell 6's resonance check change anything but memory? (2026-12-04)

    THREADS=6 python3 resonance_drain_check.py OUT_DIR FOLDER [ckpt=<file>] [windows=2] [eval_iters=2]

Cell 6's resonance check, every RESONANCE_LOG_EVERY = 500 steps and just before the evaluation, runs a training-mode
forward_with_vreg on the step's last micro-batch with no backward pass and drops the loss, but does not call
model.pop_repulsion_loss(). The eight per-layer repulsion terms stay on the model, with the graphs they reach, until
the next training forward clears the list at layer 0: 35.7 GB for a micro-batch of 16 windows with layer checkpointing
off (companion_notes/deep_dives/layer_step_and_micro_batching/04_Memory_Checkpointing_and_Precision.md, section 4.6).
The proposed fix drains the list right after the check, model.pop_repulsion_loss() with its value discarded.

This script runs Cell 6's sequence twice from the same weights and batch-sampler seed, once as the notebook does it
and once with the drain:

    training step (GRAD_ACCUM = 2 micro-batches of `windows` windows, loss / 2 backward each, as Cell 6)
    resonance check (training mode, torch.enable_grad, forward_with_vreg, loss dropped)  [+ drain]
    evaluate() (model.eval(), `eval_iters` batches from the same sampler, model(x, y) and its weight-inert backward)
    training step again

and compares, bit for bit: the losses of both training steps, every gradient after the second one, and every
evaluation loss. It also counts the repulsion terms on the model and the bytes their graphs keep alive before the
evaluation (saved tensors reachable from the terms' autograd graphs, storages once, parameters not at all, as reading
4 of layer_step_anatomy.py). No optimizer step is taken, so both sequences see the same weights throughout. Layer
checkpointing is off, as in SR2-NP-L8-2B on 80 GB cards and the G4. Written to OUT_DIR/resonance_drain.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
sys.path.insert(0, str(DBG.parent))
import eigensolve_routes as ER                                  # noqa: E402  (build)
from layer_step_anatomy import graph_kept, training_loss       # noqa: E402

GRAD_ACCUM = 2


def train_step(model, g, rng, W):
    """Cell 6's micro-batch loop for one optimizer step, without the clipping and the optimizer: the losses and the
    accumulated gradients."""
    model.train()
    model.zero_grad(set_to_none=True)
    losses = []
    for _ in range(GRAD_ACCUM):
        xb, yb = g['get_batch'](g['val_ids'], W, 512, rng)
        x, y = torch.from_numpy(xb), torch.from_numpy(yb)
        loss = training_loss(model, g, x, y)
        (loss / GRAD_ACCUM).backward()
        losses.append(float(loss.detach()))
    return losses, x, y


def resonance_check(model, g, x, y):
    """Cell 6's throwaway forward (the observe() hooks only read)."""
    import torch.nn.functional as F
    with torch.enable_grad():
        h0 = model._embed(x)
        h_L, _ = model._stack_forward(h0, x, return_trajectory=False)
        logits = model.compute_logits(h_L)
        _rloss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if g['LAMBDA_V'] > 0:
            xis = model.xi_module(h_L.detach())
            _rloss = _rloss + g['LAMBDA_V'] * (model.V_theta(xis, h_L).float() ** 2).mean()
        if g['LAMBDA_FOCK_REG'] > 0:
            _rloss = _rloss - g['LAMBDA_FOCK_REG'] * torch.log(model.xi_module.alpha + g['FOCK_REG_EPS']).sum()
    del _rloss, logits, h_L, h0


def evaluate(model, g, rng, W, iters):
    """Cell 6's evaluate(): eval mode, batches from the training sampler, the loss and a weight-inert backward."""
    model.eval()
    losses = []
    try:
        for _ in range(iters):
            xb, yb = g['get_batch'](g['val_ids'], W, 512, rng)
            x, y = torch.from_numpy(xb), torch.from_numpy(yb)
            with torch.enable_grad():
                _, loss = model(x, y)
                losses.append(float(loss.detach()))
                loss.backward()
    finally:
        model.train()
    return losses


def sequence(model, g, W, iters, drain, params):
    torch.manual_seed(0)
    rng = np.random.default_rng(20261009)
    out = {}
    t0 = time.perf_counter()
    out['step1_losses'], x, y = train_step(model, g, rng, W)
    resonance_check(model, g, x, y)
    if drain:
        model.pop_repulsion_loss()
    terms = list(model._repulsion_terms)
    out['terms_before_eval'] = len(terms)
    out['held_bytes_before_eval'] = graph_kept([t.grad_fn for t in terms if t.grad_fn is not None], params)[2]
    del terms
    out['eval_losses'] = evaluate(model, g, rng, W, iters)
    out['terms_after_eval'] = len(model._repulsion_terms)
    out['step2_losses'], _, _ = train_step(model, g, rng, W)
    out['seconds'] = time.perf_counter() - t0
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return out, grads


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    W, iters = int(opts.get('windows', 2)), int(opts.get('eval_iters', 2))
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    out_dir.mkdir(parents=True, exist_ok=True)
    model, g, ckpt = ER.build(out_dir, folder, opts.get('ckpt'))
    model.cfg.use_layer_checkpoint = False
    assert g.get('REGISTER_REPULSION'), 'this arm has no register repulsion; nothing to drain'
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}

    res = {'folder': folder, 'ckpt': ckpt, 'windows': W, 'eval_iters': iters, 'grad_accum': GRAD_ACCUM}
    a, ga = sequence(model, g, W, iters, drain=False, params=params)
    print('as now :', json.dumps(a), flush=True)
    b, gb = sequence(model, g, W, iters, drain=True, params=params)
    print('drained:', json.dumps(b), flush=True)

    diff = {n: float((ga[n] - gb[n]).abs().max()) for n in ga if not torch.equal(ga[n], gb[n])}
    res.update({
        'as_now': a, 'drained': b,
        'step1_losses_equal': a['step1_losses'] == b['step1_losses'],
        'eval_losses_equal': a['eval_losses'] == b['eval_losses'],
        'step2_losses_equal': a['step2_losses'] == b['step2_losses'],
        'step2_grads_same_set': sorted(ga) == sorted(gb),
        'step2_grads_bit_identical': not diff and sorted(ga) == sorted(gb),
        'step2_grad_tensors': len(ga), 'step2_grad_diffs': diff,
        'held_mib_per_window_as_now': a['held_bytes_before_eval'] / W / 2 ** 20,
    })
    for k in ('step1_losses_equal', 'eval_losses_equal', 'step2_losses_equal', 'step2_grads_bit_identical'):
        print(f'{k:28s} {res[k]}')
    print(f"repulsion terms before the evaluation: {a['terms_before_eval']} as now, {b['terms_before_eval']} drained")
    print(f"held by them: {a['held_bytes_before_eval'] / 2 ** 20:,.1f} MiB as now "
          f"({res['held_mib_per_window_as_now']:,.1f} MiB per window), {b['held_bytes_before_eval'] / 2 ** 20:,.1f} drained")
    (out_dir / 'resonance_drain.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
