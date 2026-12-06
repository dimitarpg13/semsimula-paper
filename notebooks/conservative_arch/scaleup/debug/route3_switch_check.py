"""Checks of the route-3 switch cfg.lowrank_series_flow on a trained SR2 checkpoint, on the CPU (2026-12-05).

    THREADS=6 python3 route3_switch_check.py OUT_DIR FOLDER [ckpt=<file>] [windows=1] [base=<git rev>]

Route 3 (companion_notes/productization/eigensolves_optimization/, files 6 to 8) integrates SR2's low-rank flow by
a Taylor series in the factor space instead of the per-token SVD; cfg.lowrank_series_flow switches the model's layer
step to it (parf/model_parf_multixi.py, cfc_baoab.lowrank_series_damped_substep). FOLDER is a ladder run folder in
~/Downloads rebuilt by code_arm.build (OpenWebText validation tokens, batch seed 20261009), in training mode with
layer checkpointing off unless stated. The loss is Cell 6's training loss (layer_step_anatomy.training_loss).

    (1) Default unchanged. With the switch off, the loss, the logits and every gradient are compared with the same
        computation through _layer_step_langevin_core as it is at commit `base` (default HEAD), its source compiled
        in the current module's namespace: they must be bit-identical.
    (2) The switch against the CPU prototype. eigensolve_routes.py's variant r3 (all 32 modes, the series flow,
        no O-step, by rebinding the module's functions) is the computation files 6 and 7 measured; the switch must
        give the same logits and gradients up to float32 rounding. Both are compared with the trained step (the
        perplexity change of the scheme, +0.086% on 16 windows in file 7).
    (3) Convergence of the series: 20 terms against 40, and one piece against two, on the logits.
    (4) Layer checkpointing on with the switch: gradients must equal those with it off, bit for bit (the series is
        branch-free and deterministic, so the backward pass's recompute reproduces the forward).
    (2b) The same with cfg.lowrank_series_live_operator: the operator keeps its graph, so the backward pass
        differentiates the flow with respect to the bank; the forward is the same, the gradient is not.
    (5) CPU seconds of one forward and backward pass, trained step against the switch (informative only: on the CPU
        the SVD is not the expensive part, files 6 and 8).
Written to OUT_DIR/route3_switch.json.
"""
import ast
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
sys.path.insert(0, str(DBG.parent))
import eigensolve_routes as ER                     # noqa: E402  (build, the variants)
from layer_step_anatomy import CLIP_CFG, training_loss   # noqa: E402
from grad_clip_utils import assign_clip_group     # noqa: E402


def run(model, g, x, y):
    """Loss, logits of the last forward, gradients."""
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    cap = {}
    orig = model.compute_logits

    def logits_hook(h):
        out = orig(h)
        cap['logits'] = out.detach().clone()
        return out
    model.compute_logits = logits_hook
    try:
        loss = training_loss(model, g, x, y)
    finally:
        model.compute_logits = orig
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return float(loss.detach()), cap['logits'], grads


def compare(a, b):
    """Largest relative difference of the logits and of the gradients (per tensor, max |a-b| / max |a|)."""
    la, lb = a[1], b[1]
    out = {'loss_a': a[0], 'loss_b': b[0],
           'logits_rel': float((la - lb).abs().max() / la.abs().max()),
           'logits_equal': bool(torch.equal(la, lb)),
           'grad_sets_equal': sorted(a[2]) == sorted(b[2])}
    rel = {}
    for n in a[2]:
        if n in b[2]:
            d = float((a[2][n] - b[2][n]).abs().max())
            s = float(a[2][n].abs().max())
            rel[n] = d / s if s > 0 else d
    out['grads_equal'] = all(torch.equal(a[2][n], b[2][n]) for n in a[2] if n in b[2]) and out['grad_sets_equal']
    out['grad_rel_max'] = max(rel.values()) if rel else 0.0
    out['grad_rel_max_at'] = max(rel, key=rel.get) if rel else None
    out['grad_rel_median'] = float(np.median(list(rel.values()))) if rel else 0.0
    # the direction: cosine and norm ratio of the whole gradient and of each clip group (layer_step_anatomy's groups)
    common = [n for n in a[2] if n in b[2]]
    va = torch.cat([a[2][n].double().flatten() for n in common])
    vb = torch.cat([b[2][n].double().flatten() for n in common])
    out['grad_cos_all'] = float(va @ vb / (va.norm() * vb.norm()))
    out['grad_norm_ratio_all'] = float(vb.norm() / va.norm())
    groups = {}
    for n in common:
        groups.setdefault(assign_clip_group(n, CLIP_CFG)[0].replace('override:', ''), []).append(n)
    per = {}
    for gname, names in groups.items():
        ga = torch.cat([a[2][n].double().flatten() for n in names])
        gb = torch.cat([b[2][n].double().flatten() for n in names])
        na, nb = float(ga.norm()), float(gb.norm())
        per[gname] = {'norm_a': na, 'norm_b': nb,
                      'cos': float(ga @ gb / (na * nb)) if na > 0 and nb > 0 else None}
    out['grad_by_group'] = per
    if out['grad_rel_max_at']:
        t = out['grad_rel_max_at']
        out['grad_rel_max_at_norm_share'] = float(a[2][t].double().norm() / va.norm())
    return out


def base_core(rev):
    """_layer_step_langevin_core as it is at `rev`, compiled in the current module's namespace."""
    import model_parf_multixi as MPM
    rel = 'notebooks/conservative_arch/parf/model_parf_multixi.py'
    root = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=DBG, capture_output=True, text=True,
                          check=True).stdout.strip()
    src = subprocess.run(['git', 'show', f'{rev}:{rel}'], cwd=root, capture_output=True, text=True, check=True).stdout
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MultiXiPARFLM')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_layer_step_langevin_core')
    code = textwrap.dedent('\n'.join(src.splitlines()[fn.lineno - 1:fn.end_lineno]))
    ns = dict(MPM.__dict__)
    exec(compile(code, f'{rev}:{rel}', 'exec'), ns)
    return MPM.MultiXiPARFLM, ns['_layer_step_langevin_core']


def gpu_switch_timing(model, batch=16, block=512, reps=3, variants=('off', 'series', 'series_live')):
    """GPU time of one forward and backward pass of the whole model with the route-3 switch off and on, on the
    session's card (Colab, after Cell 5b and before Cell 6; needs the model code with the switch on GitHub):

        import sys; sys.path.insert(0, str(CA_DIR / 'scaleup' / 'debug')); import route3_switch_check as R3
        R3.gpu_switch_timing(model)

    Random tokens (the cost does not depend on the text), training mode, the session's layer checkpointing; one
    warm-up and `reps` timed passes per variant, median. 'series_live' keeps the operator's graph
    (cfg.lowrank_series_live_operator). Restores the switch, the gradients, the RNG states, the drained repulsion
    terms, the mode and model.series_tail (which Cell 6 prints as r3tail); nothing in the training state changes."""
    dev = next(model.parameters()).device
    cuda = dev.type == 'cuda'
    cfg = model.cfg
    keys = ('lowrank_series_flow', 'lowrank_series_live_operator')
    saved = {k: getattr(cfg, k, False) for k in keys}
    tails = dict(getattr(model, 'series_tail', {}))     # the series variants write here; Cell 6 prints whatever is left
    states = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if cuda else None)
    was_training = model.training
    vocab = int(getattr(cfg, 'vocab_size', 50257))
    gen = torch.Generator(device='cpu').manual_seed(0)
    x = torch.randint(0, vocab, (batch, block), generator=gen).to(dev)
    y = torch.randint(0, vocab, (batch, block), generator=gen).to(dev)

    def once():
        model.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        if hasattr(model, 'pop_repulsion_loss'):
            model.pop_repulsion_loss()

    res = {}
    model.train()
    try:
        for v in variants:
            cfg.lowrank_series_flow = v != 'off'
            cfg.lowrank_series_live_operator = v == 'series_live'
            once()
            ts = []
            for _ in range(reps):
                if cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                once()
                if cuda:
                    torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            res[v] = float(np.median(ts))
    finally:
        for k, val in saved.items():
            setattr(cfg, k, val)
        if hasattr(model, 'series_tail'):
            model.series_tail.clear()
            model.series_tail.update(tails)
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(states[0])
        if cuda:
            torch.cuda.set_rng_state_all(states[1])
        model.train(was_training)
    name = torch.cuda.get_device_name(dev) if cuda else 'cpu'
    print(f'ROUTE 3 SWITCH TIMING ({name}; batch {batch} x {block}; layer checkpoint '
          f'{cfg.use_layer_checkpoint}; median of {reps}):')
    for v, t in res.items():
        print(f'   {v:12s} {t:7.3f} s per forward + backward   {res["off"] / t:5.2f} times the current solve')
    return res


def set_series(model, on, terms=20, pieces=1, live=False):
    model.cfg.lowrank_series_flow = on
    model.cfg.lowrank_series_terms = terms
    model.cfg.lowrank_series_pieces = pieces
    model.cfg.lowrank_series_live_operator = live


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    W, rev = int(opts.get('windows', 1)), opts.get('base', 'HEAD')
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    out_dir.mkdir(parents=True, exist_ok=True)
    model, g, ckpt = ER.build(out_dir, folder, opts.get('ckpt'))
    model.train()
    model.cfg.use_layer_checkpoint = False
    assert getattr(model.cfg, 'lowrank_damped_flow', False), 'route 3 is defined on SR2 arms'
    K, r = ER._bank_kr(model)
    rng = np.random.default_rng(20261009)
    xb, yb = g['get_batch'](g['val_ids'], W, 512, rng)
    x, y = torch.from_numpy(xb), torch.from_numpy(yb)
    res = {'folder': folder, 'ckpt': ckpt, 'windows': W, 'base': rev,
           'lowrank_max_modes': getattr(model.cfg, 'lowrank_max_modes', None),
           'lowrank_driver': getattr(model.cfg, 'lowrank_driver', None), 'fixed_gamma': model.cfg.fixed_gamma}

    # (1) default unchanged
    set_series(model, False)
    t0 = time.perf_counter()
    cur = run(model, g, x, y)
    res['cpu_s_trained'] = time.perf_counter() - t0
    Cls, core0 = base_core(rev)
    core_now = Cls._layer_step_langevin_core
    Cls._layer_step_langevin_core = core0
    try:
        base = run(model, g, x, y)
    finally:
        Cls._layer_step_langevin_core = core_now
    res['default_vs_base'] = compare(base, cur)
    print('(1) default vs', rev, json.dumps(res['default_vs_base']), flush=True)

    # (2) the switch against the prototype r3, both against the trained step
    set_series(model, True)
    t0 = time.perf_counter()
    sw = run(model, g, x, y)
    res['cpu_s_series'] = time.perf_counter() - t0
    res['series_tail_by_layer'] = {int(k): float(v) for k, v in sorted(getattr(model, 'series_tail', {}).items())}
    print('    series tail by layer', json.dumps(res['series_tail_by_layer']), flush=True)
    set_series(model, False)
    ER.set_variant('r3', K, r)
    try:
        proto = run(model, g, x, y)
    finally:
        ER.set_variant('none', K, r)
    after = run(model, g, x, y)
    res['restored_after_prototype'] = compare(cur, after)['grads_equal']
    res['switch_vs_prototype'] = compare(proto, sw)
    res['switch_vs_trained'] = compare(cur, sw)
    res['prototype_vs_trained'] = compare(cur, proto)
    set_series(model, True, live=True)
    live = run(model, g, x, y)
    set_series(model, False)
    res['live_vs_switch'] = compare(sw, live)
    res['live_vs_trained'] = compare(cur, live)
    print('(2) switch vs prototype', json.dumps(res['switch_vs_prototype']), flush=True)
    print('    switch vs trained  ', json.dumps(res['switch_vs_trained']), flush=True)
    for k in ('switch_vs_prototype', 'switch_vs_trained', 'prototype_vs_trained', 'live_vs_switch', 'live_vs_trained'):
        v = res[k]
        print(f"    {k}: cosine {v['grad_cos_all']:.6f}, norm ratio {v['grad_norm_ratio_all']:.4f}; by group: "
              + ', '.join(f"{gn} {gv['cos']:.4f}" for gn, gv in v['grad_by_group'].items() if gv['cos'] is not None),
              flush=True)

    # (3) convergence of the series
    conv = {}
    for terms, pieces in ((40, 1), (20, 2), (12, 1)):
        set_series(model, True, terms, pieces)
        alt = run(model, g, x, y)
        conv[f'{terms}x{pieces}'] = compare(sw, alt)
    set_series(model, False)
    res['series_convergence_vs_20x1'] = conv
    print('(3)', json.dumps({k: (v['logits_rel'], v['grad_rel_max']) for k, v in conv.items()}), flush=True)

    # (4) layer checkpointing on, with the switch
    set_series(model, True)
    model.cfg.use_layer_checkpoint = True
    try:
        ck = run(model, g, x, y)
    finally:
        model.cfg.use_layer_checkpoint = False
        set_series(model, False)
    res['checkpoint_on_vs_off_series'] = compare(sw, ck)
    print('(4) checkpoint on vs off, series', json.dumps(res['checkpoint_on_vs_off_series']), flush=True)

    res['all_pass'] = bool(res['default_vs_base']['grads_equal'] and res['default_vs_base']['logits_equal']
                           and res['restored_after_prototype']
                           and res['switch_vs_prototype']['logits_rel'] < 1e-4
                           and res['checkpoint_on_vs_off_series']['grads_equal'])
    print('ALL PASS' if res['all_pass'] else 'NOT ALL PASS', flush=True)
    (out_dir / 'route3_switch.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
