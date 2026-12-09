"""Checks of the targeted per-layer substeps (model.layer_substeps) on a trained checkpoint, on the CPU (2026-12-08).

    THREADS=6 python3 layer_substeps_check.py OUT_DIR FOLDER [ckpt=<file>] [windows=1] [base=<git rev>]
                                              [layers=0] [ks=2,4]

model.layer_substeps (parf/model_fock_parf_multixi.py, 2026-12-08) runs the listed layers' shares of the walk as the
per-layer flow at k substeps (the context and V_theta's quadratic from the first substep, the kick at the real force
at every substep, one LayerNorm projection at the end), the other layers one trained step, and is allowed in training.
It is the training form of cfg.substeps_per_layer, which does the same for every layer at inference. FOLDER is a
ladder run folder in ~/Downloads rebuilt by code_arm.build (OpenWebText validation tokens, batch seed 20261009). The
loss is Cell 6's training loss (layer_step_anatomy.training_loss).

    (1) Default unchanged. With layer_substeps None, the loss, the logits and every gradient are compared with the
        same computation through _stack_forward and _fock_layer_step as they are at commit `base` (default HEAD),
        compiled in the current module's namespace: they must be bit-identical.
    (2) One substep is the trained step: layer_substeps = {l: 1 for every layer} gives (1)'s numbers bit for bit.
    (3) The inference flow. In eval mode, without gradients, layer_substeps = {l: k for every layer} must give the
        logits of cfg.substeps_per_layer = k bit for bit, for each k in `ks`: the targeted mode runs the loop the
        registered flow readings use.
    (4) The targeted layers alone, in eval mode: the penalty ln(PPL / PPL trained) on the windows with `layers` at
        each k in `ks` (informative; refinement_flow_confirmation.py's flowlayers reading on Cell 6b-7's batches is
        the registered one).
    (5) Training mode with `layers` at the largest k: loss and gradients finite, the same parameters receive
        gradients as in the trained step, and the loss equals the eval-mode loss of the same forward.
    (6) Layer checkpointing on against off, `layers` at the largest k, training mode: gradients bit-identical.
    (7) CPU seconds of one forward and backward pass at k = 1 and at each k in `ks` (informative).
Written to OUT_DIR/layer_substeps_check.json.
"""
import ast
import json
import math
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
import eigensolve_routes as ER                     # noqa: E402  (build)
from layer_step_anatomy import training_loss       # noqa: E402
from route3_switch_check import compare, run       # noqa: E402


def base_methods(rev, names):
    """The methods `names` of FockMultiXiPARFLM as they are at `rev`, compiled in the current module's namespace."""
    import model_fock_parf_multixi as MF
    rel = 'notebooks/conservative_arch/parf/model_fock_parf_multixi.py'
    root = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=DBG, capture_output=True, text=True,
                          check=True).stdout.strip()
    src = subprocess.run(['git', 'show', f'{rev}:{rel}'], cwd=root, capture_output=True, text=True, check=True).stdout
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FockMultiXiPARFLM')
    out = {}
    for name in names:
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
        code = textwrap.dedent('\n'.join(src.splitlines()[fn.lineno - 1:fn.end_lineno]))
        ns = dict(MF.__dict__)
        exec(compile(code, f'{rev}:{rel}', 'exec'), ns)
        out[name] = ns[name]
    return MF.FockMultiXiPARFLM, out


def eval_logits(model, x):
    """Logits of an eval-mode forward without gradients (the no-pair, analytic-V_theta arms need none)."""
    with torch.no_grad():
        h0 = model._embed(x)
        h, _ = model._stack_forward(h0, x, return_trajectory=False)
        return model.compute_logits(h).detach().clone()


def nll(logits, y):
    import torch.nn.functional as F
    return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)))


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    W, rev = int(opts.get('windows', 1)), opts.get('base', 'HEAD')
    layers = tuple(int(v) for v in opts.get('layers', '0').split(','))
    ks = tuple(int(v) for v in opts.get('ks', '2,4').split(','))
    kmax = max(ks)
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    out_dir.mkdir(parents=True, exist_ok=True)
    model, g, ckpt = ER.build(out_dir, folder, opts.get('ckpt'))
    L = model.cfg.L
    model.train()
    model.cfg.use_layer_checkpoint = False
    rng = np.random.default_rng(20261009)
    xb, yb = g['get_batch'](g['val_ids'], W, 512, rng)
    x, y = torch.from_numpy(xb), torch.from_numpy(yb)
    res = {'folder': folder, 'ckpt': ckpt, 'windows': W, 'base': rev, 'layers': layers, 'ks': ks}

    # (1) default unchanged
    model.layer_substeps = None
    t0 = time.perf_counter()
    cur = run(model, g, x, y)
    res['cpu_s'] = {'1': time.perf_counter() - t0}
    Cls, old = base_methods(rev, ('_stack_forward', '_fock_layer_step'))
    now = {n: getattr(Cls, n) for n in old}
    for n, f in old.items():
        setattr(Cls, n, f)
    try:
        base = run(model, g, x, y)
    finally:
        for n, f in now.items():
            setattr(Cls, n, f)
    res['default_vs_base'] = compare(base, cur)
    print('(1) default vs', rev, json.dumps({k: res['default_vs_base'][k] for k in
                                             ('loss_a', 'loss_b', 'logits_equal', 'grads_equal')}), flush=True)

    # (2) one substep everywhere = the trained step
    model.layer_substeps = {l_: 1 for l_ in range(L)}
    ones = run(model, g, x, y)
    model.layer_substeps = None
    res['ones_vs_default'] = compare(cur, ones)
    print('(2) k = 1 everywhere vs default', json.dumps({k: res['ones_vs_default'][k] for k in
                                                         ('logits_equal', 'grads_equal')}), flush=True)

    # (3) every layer at k = cfg.substeps_per_layer = k, eval mode
    model.eval()
    trained = eval_logits(model, x)
    res['eval_nll_trained'] = nll(trained, y)
    eq = {}
    for k in ks:
        model.layer_substeps = {l_: k for l_ in range(L)}
        a = eval_logits(model, x)
        model.layer_substeps = None
        model.cfg.substeps_per_layer = k
        try:
            b = eval_logits(model, x)
        finally:
            model.cfg.substeps_per_layer = 1
        eq[str(k)] = {'logits_equal': bool(torch.equal(a, b)), 'max_abs_diff': float((a - b).abs().max()),
                      'penalty_all_layers': nll(a, y) - res['eval_nll_trained']}
    res['all_layers_vs_substeps_per_layer'] = eq
    print('(3) every layer at k vs substeps_per_layer', json.dumps(eq), flush=True)

    # (4) the targeted layers alone, eval mode
    pen = {}
    for k in ks:
        model.layer_substeps = {l_: k for l_ in layers}
        pen[str(k)] = nll(eval_logits(model, x), y) - res['eval_nll_trained']
    model.layer_substeps = None
    res['targeted_penalty_eval'] = pen
    print('(4) penalty with layers', layers, 'at k', json.dumps(pen), flush=True)

    # (5) training mode with the targeted layers at the largest k ((3) and (4) left the model in eval mode)
    model.train()
    model.layer_substeps = {l_: kmax for l_ in layers}
    tr = run(model, g, x, y)
    model.eval()
    ev = eval_logits(model, x)
    model.train()
    model.layer_substeps = None
    finite = math.isfinite(tr[0]) and all(bool(torch.isfinite(v).all()) for v in tr[2].values())
    res['train_targeted'] = {'loss': tr[0], 'finite': finite, 'grad_sets_equal_to_trained': sorted(tr[2]) == sorted(cur[2]),
                             'train_logits_equal_eval_logits': bool(torch.equal(tr[1], ev)),
                             'train_vs_eval_logits_max_abs': float((tr[1] - ev).abs().max()),
                             'vs_trained': {k: v for k, v in compare(cur, tr).items() if k != 'grad_by_group'}}
    print('(5) training, layers', layers, 'at k =', kmax, json.dumps({k: v for k, v in res['train_targeted'].items()
                                                                       if k != 'vs_trained'}), flush=True)

    # (6) layer checkpointing on against off, targeted
    model.layer_substeps = {l_: kmax for l_ in layers}
    model.cfg.use_layer_checkpoint = True
    try:
        ck = run(model, g, x, y)
    finally:
        model.cfg.use_layer_checkpoint = False
        model.layer_substeps = None
    res['checkpoint_on_vs_off_targeted'] = compare(tr, ck)
    print('(6) checkpoint on vs off, targeted', json.dumps({k: res['checkpoint_on_vs_off_targeted'][k] for k in
                                                            ('logits_equal', 'grads_equal', 'grad_rel_max')}), flush=True)

    # (7) CPU seconds at each k
    for k in ks:
        model.layer_substeps = {l_: k for l_ in layers}
        t0 = time.perf_counter()
        run(model, g, x, y)
        res['cpu_s'][str(k)] = time.perf_counter() - t0
    model.layer_substeps = None
    print('(7) CPU seconds per forward + backward', json.dumps(res['cpu_s']), flush=True)

    res['all_pass'] = bool(res['default_vs_base']['logits_equal'] and res['default_vs_base']['grads_equal']
                           and res['ones_vs_default']['logits_equal'] and res['ones_vs_default']['grads_equal']
                           and all(v['logits_equal'] for v in eq.values())
                           and finite and res['train_targeted']['grad_sets_equal_to_trained']
                           and res['checkpoint_on_vs_off_targeted']['grads_equal'])
    print('ALL PASS' if res['all_pass'] else 'NOT ALL PASS', flush=True)
    (out_dir / 'layer_substeps_check.json').write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    main()
