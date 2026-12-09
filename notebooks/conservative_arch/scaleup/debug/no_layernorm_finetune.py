"""Does a trained SR2 model recover when its per-step LayerNorm is removed? A short fine-tune on the CPU (2026-12-09).

    THREADS=6 python3 no_layernorm_finetune.py OUT_DIR FOLDER variant=<off_all|input_ln+off_all|vtan+off1-7|conf+off1-7|control>
        [ckpt=<file>] [name=<name>] [steps=100] [batch=2] [lr=1.2e-4] [warmup=10] [eval_at=0,10,25,50,75,100]
        [learn_gamma=1] [dyn_lr=1e-2] [diag=1]

The second stage of no_layernorm_check.py, which removes the projection from a model trained with it and reads the
cost without training. Here the model is trained further without it, on the CPU, to see whether the cost falls.

    variant=off_all            no projection after any layer step; one LayerNorm before the head.
    variant=input_ln+off_all   the same, with the embedding put on the sphere once, at the input.
    variant=vtan+off1-7        the projection kept at layer 0 only (it puts the embedding on the sphere) and the
                               velocity made tangent after every layer step: its all-ones component and its
                               component along the centred state are removed before the next layer decodes it
                               (as extra=vtan in no_layernorm_check.py); one LayerNorm before the head.
    variant=conf+off1-7        the projection kept at layer 0 only, and at layers 1 to 7 a radial confinement in
                               its place: the potential m phi_c(h), phi_c = (omega_c^2 / 2) (|h_c| - sqrt(d))^2 with
                               h_c the centred state, applied as a half kick (velocity += -(dt/2) grad phi_c) before
                               and after each of those layer steps. omega_c = softplus(raw), one scalar started at
                               1, trained in its own group at dyn_lr. The radial velocity is kept; one LayerNorm
                               before the head.
    variant=control            the model as trained, projection on: the same fine-tune, to separate recovery from
                               what a short fine-tune on these batches does to the trained model by itself.

The loss is Cell 6's training loss (layer_step_anatomy.training_loss). AdamW with the notebook's betas (0.9, 0.95),
weight decay 0.01 on matrices, gradient clipping at 1.0, fresh moments, a linear warmup over `warmup` steps to a
constant `lr` (default 1.2e-4, a tenth of the ladder's peak). Each step is `batch` windows of 512 tokens.

The CPU harness holds only the OpenWebText validation split (2M tokens). The scoring windows are the eight of
no_layernorm_check.py (batch seed 20261009), recomputed here; every training window is drawn (seed 20261209) from
starts whose 513 tokens do not overlap any scoring window. At each step in `eval_at` the script scores the eight
windows in eval mode and reports the penalty ln(PPL / PPL trained) against the unmodified model on the same tokens,
with the state's norm per layer, the friction gamma and the token masses.

learn_gamma=1 frees the friction. SR2 holds it fixed (FIXED_GAMMA = 0.10: `raw_gamma` without gradient and a stored
constant, parf/model_parf.py); here the constant is replaced by softplus(raw_gamma) started at the same value and
trained with the rest. The gradient reaches it through the exact damped modes (`damped_mode_coefficients` keeps
gamma a tensor) and the friction step on the other directions (`ou_step` takes the torch.exp path for a tensor);
a check after the first backward pass asserts that it arrives. The per-token mass is trained in every variant.
With learn_gamma=1 the friction and the mass's two scalars (`raw_m_bias`, `raw_logfreq_alpha`) form their own
parameter group at learning rate `dyn_lr` (default 1e-2): at the shared 1.2e-4 Adam could move gamma by about 0.001
in 100 steps, enough to show a direction but not where it settles. The gradient on gamma is logged at every step.
The logged gamma gradient is the one Adam receives, after clipping (the raw one is larger by grad_norm when that
exceeds 1).

diag=1 reruns a fine-tune that failed to look at the failure. Every step's loss, gradient norm and gamma are printed;
the low-rank modes' Gram eigensolve (cfc_baoab._gram_eigh) is wrapped to record, per layer, whether its input G is
finite and how large it is; the layer step is wrapped to record each layer's largest state norm and velocity norm.
A linear-algebra failure ends the run with these records written (key 'failure'), instead of a traceback, and
the failing call's input G (detached, on the CPU) saved to OUT_DIR/<output name>_gram_failure.pt. Since
cfc_baoab._gram_svd_desc (2026-12-09) retries a batched SVD that does not converge, each evaluation also records
the running count of those retries (cfc_baoab.GRAM_SVD_FALLBACKS, key 'gram_retries').
Written to OUT_DIR/no_layernorm_finetune_<name>_<variant>.json (..._<variant>_learngamma.json with learn_gamma=1;
..._diag.json added with diag=1).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
sys.path.insert(0, str(DBG.parent))
import eigensolve_routes as ER                     # noqa: E402  (build)
from layer_step_anatomy import training_loss       # noqa: E402
from layer_substeps_check import nll               # noqa: E402

BLOCK = 512


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    variant = opts['variant']
    assert variant in ('off_all', 'input_ln+off_all', 'vtan+off1-7', 'conf+off1-7', 'control'), variant
    name, steps, batch = opts.get('name', 'run'), int(opts.get('steps', 100)), int(opts.get('batch', 2))
    lr, warmup = float(opts.get('lr', 1.2e-4)), int(opts.get('warmup', 10))
    learn_gamma = opts.get('learn_gamma', '0') == '1'
    dyn_lr = float(opts.get('dyn_lr', 1e-2))
    diag = opts.get('diag', '0') == '1'
    fname = (f'no_layernorm_finetune_{name}_{variant}' + ('_learngamma' if learn_gamma else '')
             + ('_diag' if diag else '') + '.json')
    eval_at = sorted({int(v) for v in opts.get('eval_at', '0,10,25,50,75,100').split(',') if int(v) <= steps})
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    out_dir.mkdir(parents=True, exist_ok=True)
    model, g, ckpt = ER.build(out_dir, folder, opts.get('ckpt'))
    cfg, L, d = model.cfg, model.cfg.L, model.cfg.d
    assert cfg.ln_after_step and getattr(model, 'reverse_ch', None) is None
    model.cfg.use_layer_checkpoint = False
    ids = g['val_ids']

    # the scoring windows of no_layernorm_check.py: get_batch's first draw with seed 20261009, 8 windows
    n = len(ids) - BLOCK - 1
    ev_starts = np.random.default_rng(20261009).integers(0, n, size=8)
    xe = torch.from_numpy(np.stack([ids[s:s + BLOCK] for s in ev_starts]).astype(np.int64))
    ye = torch.from_numpy(np.stack([ids[s + 1:s + 1 + BLOCK] for s in ev_starts]).astype(np.int64))
    blocked = np.zeros(len(ids), dtype=bool)
    for s in ev_starts:
        blocked[max(0, s - BLOCK - 1):s + BLOCK + 1] = True       # a training window starting here would overlap
    allowed = np.flatnonzero(~blocked[:n])
    trng = np.random.default_rng(20261209)

    def train_batch():
        st = allowed[trng.integers(0, len(allowed), size=batch)]
        x = np.stack([ids[s:s + BLOCK] for s in st]).astype(np.int64)
        y = np.stack([ids[s + 1:s + 1 + BLOCK] for s in st]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)

    # the variant: patched methods on the instance
    state = {'layer': None, 'norms': None, 'vtan': False, 'conf': False, 'diag': None}
    orig_step, orig_proj, orig_logits, orig_embed = (model._layer_step_langevin, model._project,
                                                     model.compute_logits, model._embed)
    off = {'control': set(), 'vtan+off1-7': set(range(1, L)), 'conf+off1-7': set(range(1, L))}.get(variant, set(range(L)))
    if variant.startswith('conf'):
        model.register_parameter('raw_conf_omega', torch.nn.Parameter(torch.tensor(math.log(math.expm1(1.0)))))

    def conf_acc(h):                       # -grad phi_c: back toward norm sqrt(d), along the centred state
        hc = h - h.mean(-1, keepdim=True)
        n = hc.norm(dim=-1, keepdim=True)
        return -F.softplus(model.raw_conf_omega) ** 2 * (n - d ** 0.5) * hc / n.clamp_min(1e-30)

    def step(*a, **kw):
        state['layer'] = kw.get('layer_idx')
        conf_here = state['conf'] and state['layer'] in off
        if conf_here:                      # half kick before the step, through the encoded velocity
            dt_ = float(kw.get('dt', a[4] if len(a) > 4 else cfg.dt))
            h0_ = a[0]
            v0_ = (h0_ - a[1]) / dt_ + 0.5 * dt_ * conf_acc(h0_)
            a = (h0_, h0_ - dt_ * v0_) + tuple(a[2:])
        out = orig_step(*a, **kw)
        if conf_here:                      # and after it
            h_new = out[0]
            v_new = (h_new - out[1]) / dt_ + 0.5 * dt_ * conf_acc(h_new)
            out = (h_new, h_new - dt_ * v_new) + tuple(out[2:])
        if state['vtan']:                  # the velocity made tangent through the centred state
            dt_ = float(kw.get('dt', a[4] if len(a) > 4 else cfg.dt))
            h_new = out[0]
            v = (h_new - out[1]) / dt_
            hc = h_new - h_new.mean(-1, keepdim=True)
            u = hc / hc.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            vc = v - v.mean(-1, keepdim=True)
            out = (h_new, h_new - dt_ * (vc - (vc * u).sum(-1, keepdim=True) * u)) + tuple(out[2:])
        if state['norms'] is not None:
            state['norms'].setdefault(state['layer'], []).append((out[0].detach().norm(dim=-1) / d ** 0.5).reshape(-1))
        if state['diag'] is not None:      # the step's largest state and velocity norms, in units of sqrt(d)
            with torch.no_grad():
                dt_ = float(kw.get('dt', a[4] if len(a) > 4 else cfg.dt))
                hn, vn = out[0].detach(), (out[0].detach() - out[1].detach()) / dt_
                rec = state['diag']['layers'].setdefault(str(state['layer']), {})
                rec['h_max'] = float(hn.norm(dim=-1).max()) / d ** 0.5
                rec['v_max'] = float(vn.norm(dim=-1).max()) / d ** 0.5
                rec['finite'] = bool(torch.isfinite(hn).all() and torch.isfinite(vn).all())
        state['layer'] = None
        return out

    def proj(h):
        return h if state['layer'] in off else orig_proj(h)

    def logits_ln(h):
        return orig_logits(F.layer_norm(h, (d,), eps=cfg.ln_eps))

    def embed_ln(x, *a, **kw):
        return F.layer_norm(orig_embed(x, *a, **kw), (d,), eps=cfg.ln_eps)

    def patch(on):
        state['vtan'] = on and variant.startswith('vtan')          # off for the reference score of the trained model
        state['conf'] = on and variant.startswith('conf')
        if on and variant != 'control':
            model._project, model.compute_logits = proj, logits_ln
            if variant == 'input_ln+off_all':
                model._embed = embed_ln
        else:
            for k in ('_project', 'compute_logits', '_embed'):
                model.__dict__.pop(k, None)
        model._layer_step_langevin = step

    def evaluate():
        model.eval()
        state['norms'] = {}
        with torch.no_grad():
            lg = torch.cat([model.compute_logits(model._stack_forward(model._embed(xe[i:i + 2]), xe[i:i + 2],
                                                                      return_trajectory=False)[0])
                            for i in range(0, 8, 2)])
        norms = {str(k): float(torch.cat(v).median()) for k, v in sorted(state['norms'].items())}
        state['norms'] = None
        with torch.no_grad():
            mb = model.compute_mass(xe).float().reshape(-1)
            dyn = {'gamma': float(model.gamma), 'mass_median': float(mb.median()), 'mass_p10': float(mb.quantile(0.1)),
                   'mass_p90': float(mb.quantile(0.9))}
            if hasattr(model, 'raw_conf_omega'):
                dyn['omega_c'] = float(F.softplus(model.raw_conf_omega))
        model.train()
        return nll(lg, ye), bool(torch.isfinite(lg).all()), {'norms': norms, 'dyn': dyn}

    if diag:
        CB = sys.modules['cfc_baoab']
        orig_gram = CB._gram_eigh

        def gram_diag(Gd):
            if state['diag'] is not None:
                rec = state['diag']['layers'].setdefault(str(state['layer']), {})
                fin = torch.isfinite(Gd)
                rec['G_finite'] = bool(fin.all())
                rec['G_nonfinite_rows'] = int((~fin).flatten(-2).any(-1).sum())
                rec['G_absmax'] = float(Gd[fin].abs().max()) if bool(fin.any()) else float('nan')
                cn = Gd.double().norm(dim=-2)                          # column norms, (..., P)
                rec['G_colnorm_ratio_max'] = float((cn.amax(-1) / cn.amin(-1).clamp_min(1e-300)).max())
            try:
                return orig_gram(Gd)
            except torch.linalg.LinAlgError:
                torch.save({'Gd': Gd.detach().cpu(), 'layer': state['layer']},
                           out_dir / fname.replace('.json', '_gram_failure.pt'))
                raise
        CB._gram_eigh = gram_diag

    res = {'folder': folder, 'ckpt': ckpt, 'variant': variant, 'steps': steps, 'batch': batch, 'lr': lr,
           'warmup': warmup, 'eval_starts': [int(s) for s in ev_starts], 'log': [], 'evals': []}
    t0 = time.perf_counter()
    patch(False)
    res['nll_trained'], _, _ = evaluate()
    if learn_gamma:
        g0 = float(model.gamma)
        model._gamma_value = None
        model.raw_gamma.data.fill_(math.log(math.expm1(g0)))      # softplus(raw) = g0
        model.raw_gamma.requires_grad_(True)
        assert abs(float(model.gamma) - g0) < 1e-6
    res['learn_gamma'] = learn_gamma
    patch(True)
    print(f'variant {variant}: trained nll {res["nll_trained"]:.4f}', flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    dyn = []
    if learn_gamma:
        dyn = [model.raw_gamma] + [p for p in (getattr(model, 'raw_m_bias', None), getattr(model, 'raw_logfreq_alpha', None))
                                   if p is not None and p.requires_grad]
    if hasattr(model, 'raw_conf_omega'):
        dyn.append(model.raw_conf_omega)
    rest = [p for p in params if all(p is not q for q in dyn)]
    groups = [{'params': [p for p in rest if p.dim() >= 2], 'weight_decay': 0.01},
              {'params': [p for p in rest if p.dim() < 2], 'weight_decay': 0.0}]
    if dyn:
        groups.append({'params': dyn, 'weight_decay': 0.0, 'lr_scale': dyn_lr / lr})
        res['dyn_lr'] = dyn_lr
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
    model.train()
    for it in range(steps + 1):
        if it in eval_at:
            e, fin, ex = evaluate()
            norms = ex['norms']
            res['evals'].append({'step': it, 'nll': e, 'penalty': e - res['nll_trained'], 'finite': fin,
                                 'norm_by_layer': norms, **ex['dyn'],
                                 'gram_retries': dict(getattr(sys.modules.get('cfc_baoab'), 'GRAM_SVD_FALLBACKS', {}))})
            print(f'  step {it:4d}: penalty {e - res["nll_trained"]:+.4f}  finite {fin}  |h|/sqrt(d) '
                  + ' '.join(f'{norms[str(k)]:.2f}' for k in range(L))
                  + f'  gamma {ex["dyn"]["gamma"]:.4f}  mass {ex["dyn"]["mass_median"]:.3f}'
                  + (f'  omega_c {ex["dyn"]["omega_c"]:.3f}' if 'omega_c' in ex['dyn'] else '')
                  + f'  ({time.perf_counter() - t0:.0f}s)',
                  flush=True)
            (out_dir / fname).write_text(json.dumps(res, indent=1))
        if it == steps:
            break
        for grp in opt.param_groups:
            grp['lr'] = lr * min(1.0, (it + 1) / max(1, warmup)) * grp.get('lr_scale', 1.0)
        x, y = train_batch()
        opt.zero_grad(set_to_none=True)
        if diag:
            state['diag'] = {'step': it, 'layers': {}}
            try:
                loss = training_loss(model, g, x, y)
            except torch.linalg.LinAlgError as err:
                res['failure'] = {'step': it, 'error': str(err), **state['diag']}
                print(f'  step {it}: {err}', flush=True)
                for k, v in sorted(state['diag']['layers'].items()):
                    print(f'    layer {k}: {v}', flush=True)
                break
            last = state['diag']
            state['diag'] = None
        else:
            loss = training_loss(model, g, x, y)
        if not math.isfinite(float(loss)):
            res['log'].append({'step': it, 'loss': float(loss), 'abort': 'non-finite loss'})
            print(f'  step {it}: non-finite loss, abort', flush=True)
            break
        loss.backward()
        if learn_gamma and it == 0:
            gg = model.raw_gamma.grad
            assert gg is not None and math.isfinite(float(gg)) and float(gg) != 0.0, f'no gradient reaches gamma: {gg}'
            res['gamma_grad_step0'] = float(gg)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(gn):
            res['log'].append({'step': it, 'loss': float(loss), 'grad_norm': gn, 'skipped': True})
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        res['log'].append({'step': it, 'loss': float(loss), 'grad_norm': gn,
                           **({'gamma': float(model.gamma), 'gamma_grad': float(model.raw_gamma.grad)} if learn_gamma else {}),
                           **({'layers': last['layers']} if diag else {})})
        if diag:
            hm = max(v.get('h_max', 0.0) for v in last['layers'].values())
            vm = max(v.get('v_max', 0.0) for v in last['layers'].values())
            print(f'  step {it}: loss {float(loss):.3f}  grad_norm {gn:.2f}  gamma {float(model.gamma):.4f}  '
                  f'max |h| {hm:.2f}  max |v| {vm:.2f} sqrt(d)', flush=True)
    res['seconds'] = time.perf_counter() - t0
    (out_dir / fname).write_text(json.dumps(res, indent=1, default=float))
    print(f'wrote {fname} ({res["seconds"]:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
