"""Checks of the per-layer projection switch (cfg.ln_after_step_layers) and the read-out LayerNorm (cfg.ln_readout)
on a trained checkpoint, on the CPU (2026-12-09).

    THREADS=2 python3 projection_layers_check.py OUT_DIR FOLDER [ckpt=<file>] [windows=8] [chunk=2] [base=<git rev>]
                                                 [ref=<no_layernorm_check json>]

cfg.ln_after_step_layers (parf/model_parf.py) restricts the LayerNorm projection that ends each layer step to the
listed layers (None = every layer, the default); cfg.ln_readout applies the same LayerNorm to the final state in
compute_logits. The from-scratch arm without the per-step projection at layers 1-7 sets (0,) and True. FOLDER is a
ladder run folder in ~/Downloads rebuilt by code_arm.build; the loss is Cell 6's training loss
(layer_step_anatomy.training_loss).

    (1) Defaults unchanged. With both fields at their defaults, the training loss, the logits and every gradient are
        compared with the same computation through the seven methods the change touches, as they are at commit
        `base` (default HEAD), compiled in their modules' namespaces: they must be bit-identical.
    (2) Every layer listed: ln_after_step_layers = (0, ..., L-1) gives (1)'s numbers bit for bit.
    (3) The read-out LayerNorm on a projected stack: ln_readout = True with every step projected repeats the last
        projection; the logits' largest relative change (informative, float32 rounding).
    (4) The arm's configuration in eval mode: ln_after_step_layers = (0,), ln_readout = True on the windows of
        no_layernorm_check.py (seed 20261009, `windows`, `chunk`). Its NLL must equal that check's off1-7 variant,
        which removed the projection at layers 1-7 by patching and applied the read-out LayerNorm by hand
        (`ref`, if given).
    (5) The arm's configuration in training mode: loss and gradients finite, and the same parameters receive
        gradients as with the defaults.
    (6) Layer checkpointing on against off, the arm's configuration, training mode: gradients bit-identical.
Written to OUT_DIR/projection_layers_check_<name>.json.
"""
import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
sys.path.insert(0, str(DBG.parent))
import eigensolve_routes as ER                     # noqa: E402  (build)
from route3_switch_check import compare, run       # noqa: E402

# (module, class, method) touched by the change
TOUCHED = (('model_parf', 'PARFLM', 'compute_logits'),
           ('model_parf', 'PARFLM', '_layer_step'),
           ('model_parf_sparse', 'SparsePARFLM', '_layer_step'),
           ('model_parf_multixi', 'MultiXiPARFLM', '_layer_step'),
           ('model_parf_multixi', 'MultiXiPARFLM', '_layer_step_langevin_core'),
           ('model_parf_multixi', 'MultiXiPARFLM', '_overdamped_step'),
           ('model_fock_parf_multixi', 'FockMultiXiPARFLM', '_fock_layer_step'))


def base_methods(rev):
    """{(module, class, method): function} as at `rev`, each compiled in its current module's namespace."""
    root = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=DBG, capture_output=True, text=True,
                          check=True).stdout.strip()
    out = {}
    for mod, cls_name, name in TOUCHED:
        M = sys.modules[mod]
        rel = f'notebooks/conservative_arch/parf/{mod}.py'
        src = subprocess.run(['git', 'show', f'{rev}:{rel}'], cwd=root, capture_output=True, text=True,
                             check=True).stdout
        cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
        code = textwrap.dedent('\n'.join(src.splitlines()[fn.lineno - 1:fn.end_lineno]))
        # outside its class body a method has no __class__ cell: name zero-argument super()'s class and instance
        code = code.replace('super()', f'super({cls_name}, self)')
        ns = dict(M.__dict__)
        exec(compile(code, f'{rev}:{rel}', 'exec'), ns)
        out[(mod, cls_name, name)] = ns[name]
    return out


def swap(methods):
    """Install `methods` on their classes; return the ones they replace."""
    old = {}
    for (mod, cls_name, name), fn in methods.items():
        cls = getattr(sys.modules[mod], cls_name)
        old[(mod, cls_name, name)] = cls.__dict__[name]
        setattr(cls, name, fn)
    return old


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    W, chunk, rev = int(opts.get('windows', 8)), int(opts.get('chunk', 2)), opts.get('base', 'HEAD')
    torch.set_num_threads(int(os.environ.get('THREADS', '2')))
    out_dir.mkdir(parents=True, exist_ok=True)
    model, g, ckpt = ER.build(out_dir, folder, opts.get('ckpt'))
    cfg, L = model.cfg, model.cfg.L
    assert cfg.ln_after_step and getattr(cfg, 'ln_after_step_layers', None) is None and not cfg.ln_readout
    res = {'folder': folder, 'ckpt': str(ckpt), 'windows': W, 'chunk': chunk, 'base': rev}
    rng = np.random.default_rng(20261009)
    xb, yb = g['get_batch'](g['val_ids'], W, 512, rng)
    X, Y = torch.from_numpy(xb), torch.from_numpy(yb)
    x1, y1 = X[:1], Y[:1]

    def setcfg(layers, readout):
        cfg.ln_after_step_layers, cfg.ln_readout = layers, readout

    # (1) defaults against the base methods
    model.train()
    cur = run(model, g, x1, y1)
    old = swap(base_methods(rev))
    try:
        base = run(model, g, x1, y1)
    finally:
        swap(old)
    c = compare(base, cur)
    res['1_default_vs_base'] = {k: c[k] for k in ('loss_a', 'loss_b', 'logits_equal', 'grads_equal', 'grad_sets_equal')}
    res['1_default_vs_base']['grads_compared'] = len(cur[2])
    print('(1)', json.dumps(res['1_default_vs_base']), flush=True)

    # (2) every layer listed
    setcfg(tuple(range(L)), False)
    c = compare(cur, run(model, g, x1, y1))
    res['2_all_layers_listed'] = {k: c[k] for k in ('logits_equal', 'grads_equal', 'grad_sets_equal')}
    print('(2)', json.dumps(res['2_all_layers_listed']), flush=True)

    # (3) read-out LayerNorm on a projected stack
    setcfg(None, True)
    c = compare(cur, run(model, g, x1, y1))
    res['3_readout_on_projected'] = {k: c[k] for k in ('loss_a', 'loss_b', 'logits_rel', 'grad_rel_max')}
    print('(3)', json.dumps(res['3_readout_on_projected']), flush=True)

    # (4) the arm's configuration, eval mode, no_layernorm_check's windows
    setcfg((0,), True)
    model.eval()
    with torch.no_grad():
        lg = torch.cat([model.compute_logits(model._stack_forward(model._embed(X[i:i + chunk]), X[i:i + chunk],
                                                                  return_trajectory=False)[0])
                        for i in range(0, W, chunk)])
    nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), Y.reshape(-1)))
    res['4_arm_eval'] = {'nll': nll, 'finite': bool(torch.isfinite(lg).all())}
    if 'ref' in opts:
        ref = json.loads(Path(opts['ref']).read_text())
        r = ref['variants']['off1-7']['nll']
        res['4_arm_eval'].update({'ref_off1-7_nll': r, 'equal_to_ref': nll == r, 'diff': nll - r,
                                  'ref_trained_nll': ref['trained']['nll']})
    print('(4)', json.dumps(res['4_arm_eval']), flush=True)

    # (5) the arm's configuration, training mode
    model.train()
    arm = run(model, g, x1, y1)
    res['5_arm_train'] = {'loss': arm[0], 'loss_finite': bool(np.isfinite(arm[0])),
                          'grads_finite': all(bool(torch.isfinite(v).all()) for v in arm[2].values()),
                          'same_params_get_grads': sorted(arm[2]) == sorted(cur[2])}
    print('(5)', json.dumps(res['5_arm_train']), flush=True)

    # (6) layer checkpointing on against off
    model.cfg.use_layer_checkpoint = True
    try:
        ck = run(model, g, x1, y1)
    finally:
        model.cfg.use_layer_checkpoint = False
    c = compare(arm, ck)
    res['6_checkpoint_on_vs_off'] = {k: c[k] for k in ('logits_equal', 'grads_equal', 'grad_sets_equal')}
    print('(6)', json.dumps(res['6_checkpoint_on_vs_off']), flush=True)
    setcfg(None, False)

    res['all_pass'] = bool(res['1_default_vs_base']['logits_equal'] and res['1_default_vs_base']['grads_equal']
                           and res['2_all_layers_listed']['logits_equal'] and res['2_all_layers_listed']['grads_equal']
                           and res['4_arm_eval']['finite'] and res['4_arm_eval'].get('equal_to_ref', True)
                           and res['5_arm_train']['loss_finite'] and res['5_arm_train']['grads_finite']
                           and res['5_arm_train']['same_params_get_grads']
                           and res['6_checkpoint_on_vs_off']['grads_equal'])
    print('all_pass', res['all_pass'], flush=True)
    (out_dir / f"projection_layers_check_{opts.get('name', 'run')}.json").write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
