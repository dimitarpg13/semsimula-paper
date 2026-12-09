"""What the per-step LayerNorm does in a trained SR2 model, and what removing it costs, on the CPU (2026-12-09).

    THREADS=6 python3 no_layernorm_check.py OUT_DIR FOLDER [ckpt=<file>] [name=<name>] [windows=8] [chunk=2]
                                            [extra=vtan|throttle|subsets]

The second-order core (SR2) ends every layer step with a LayerNorm projection without gain or bias
(`_project` in parf/model_parf.py, `cfg.ln_after_step`): the state is centred and scaled to norm sqrt(d), and the
velocity is left as it is. V_theta's wells are a sum of bounded Gaussians whose widths are calibrated to that norm
(`init_log_precision`, `precision_max` in parf/model_gaussian_vtheta.py), and nothing else confines the state. The
projection is applied once per step, so it is one of the operations that make a stack a map rather than a flow
(book, Remark 67).

This check is an inference-time ablation of a model trained with the projection; it does not train. FOLDER is a
ladder run folder in ~/Downloads rebuilt by code_arm.build; the tokens are `windows` windows of 512 from the
OpenWebText validation split (batch seed 20261009), scored in eval mode without gradients.

    (1) What the projection does, per layer, in the trained model: the state's norm before it, relative to
        sqrt(d); its component along the all-ones direction, which the centring removes; the size of the
        correction, |LN(h) - h|, relative to the step's displacement |h - h_in|; and the share of the velocity the
        next layer receives that is radial (along the projected state) or along the all-ones direction.
    (2) The cost of removing it: the penalty ln(PPL / PPL trained) in nats, on the same tokens, with the projection
        off at one layer at a time, at layers 1 to 7, and at every layer. Without the projection at the last layer
        the readout sees a state off the sphere the head was trained on, so every variant applies one LayerNorm
        before the head (checked to change nothing when the last layer projects).
    (3) The state's norm along the stack in each variant (median and 90th percentile of |h| / sqrt(d) per layer):
        whether it drifts without the projection.
    (4) The embedding put on the sphere once, at the input, and no projection after any step.
    (5) With extra=vtan, in place of (2)-(4): the velocity made tangent after every step. Its component along the
        all-ones direction and its radial component (along the centred state) are removed before the next layer
        decodes it, with the projection on (vtan), off at layers 1 to 7 (vtan+off1-7) and off everywhere
        (vtan+off_all). This is the velocity half of a constrained step on the sphere: does the trained model use
        the radial velocity the projection keeps cancelling, and does removing it stop the drift without a projection?
    (6) With extra=throttle, in place of (2)-(4): how the radial velocity acts with the projection on. Write the
        centred state before the projection as r u + t, where u is the unit direction of the centred input state of
        the step, r the radial coordinate and t the tangent part. The projection returns
        sqrt(d) (r u + t) / sqrt(r^2 + |t|^2), so an outward step (r above the input's norm) shrinks the tangent move;
        the radial velocity can also act by turning into tangent motion in the next layers' frames as the state
        turns. The trained run's r is recorded per token and layer; then
            replay        the trained model with r replaced by its own recorded value (a check: penalty 0);
            vtan          the velocity made tangent after every step, as in (5);
            vtan+replay   the same, with the trained r put back at every step: the shrinking restored, the turning not;
            nothrottle    the radial velocity kept, r set to the input's norm at layers 1 to 7: the turning kept, the
                          shrinking removed.
    (7) With extra=subsets, in place of (2)-(4): the projection kept at some layers and removed at the others, to
        see whether a projection every few layers resets the drift before it compounds: off at the odd layers
        (off1357), at the even layers after the first (off246), everywhere but layers 0 and 4 (keep04), at layers
        1 to 3 (off1-3) and at layers 4 to 7 (off4-7).
Written to OUT_DIR/no_layernorm_<name>.json (no_layernorm_<name>_<extra>.json with extra).
"""
import json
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
from layer_substeps_check import nll               # noqa: E402


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    W, chunk, name = int(opts.get('windows', 8)), int(opts.get('chunk', 2)), opts.get('name', 'run')
    extra = opts.get('extra', '')
    assert extra in ('', 'vtan', 'throttle', 'subsets'), extra
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    out_dir.mkdir(parents=True, exist_ok=True)
    model, g, ckpt = ER.build(out_dir, folder, opts.get('ckpt'))
    cfg, L, d = model.cfg, model.cfg.L, model.cfg.d
    assert cfg.ln_after_step, 'the arm has no per-step projection'
    # the Fock step projects a second time only after the v2 reverse channel; SR2-NP arms have none
    assert getattr(model, 'reverse_ch', None) is None, 'reverse channel present: a second projection per layer'
    model.eval()
    rng = np.random.default_rng(20261009)
    xb, yb = g['get_batch'](g['val_ids'], W, 512, rng)
    X, Y = torch.from_numpy(xb), torch.from_numpy(yb)

    st = {'layer': None, 'off': set(), 'rec': None, 'pre': None, 'vtan': False, 'h_in': None,
          'mode': '', 'tape': [], 'ri': 0}
    orig_step, orig_proj, orig_logits = model._layer_step_langevin, model._project, model.compute_logits
    sqd = d ** 0.5

    def proj(h):
        st['pre'] = h
        lay, mode = st['layer'], st['mode']
        if lay is None:
            return orig_proj(h)
        if lay in st['off']:
            return h
        if mode in ('tape', 'replay') or (mode == 'flat' and lay >= 1):
            hc_in = st['h_in'] - st['h_in'].mean(-1, keepdim=True)
            n_in = hc_in.norm(dim=-1, keepdim=True)
            u = hc_in / n_in.clamp_min(1e-30)
            pc = h - h.mean(-1, keepdim=True)
            r = (pc * u).sum(-1, keepdim=True)          # radial coordinate of the centred pre-projection state
            if mode == 'tape':
                st['tape'].append(r.clone())
            elif mode == 'replay':
                h = st['tape'][st['ri']] * u + (pc - r * u)
                st['ri'] += 1
            else:
                h = n_in * u + (pc - r * u)
        return orig_proj(h)

    def step(*a, **kw):
        lay = kw.get('layer_idx')
        st['layer'], st['pre'] = lay, None
        h_in = st['h_in'] = a[0]
        out = orig_step(*a, **kw)
        st['layer'] = None
        if st['vtan']:                     # the velocity made tangent to the sphere through the centred state
            dt_ = float(kw.get('dt', a[4] if len(a) > 4 else cfg.dt))
            h_new = out[0]
            v = (h_new - out[1]) / dt_
            hc = h_new - h_new.mean(-1, keepdim=True)
            u = hc / hc.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            vc = v - v.mean(-1, keepdim=True)
            vt = vc - (vc * u).sum(-1, keepdim=True) * u
            out = (h_new, h_new - dt_ * vt) + tuple(out[2:])
        if st['rec'] is not None:
            h_new, h_prev = out[0], out[1]
            r = st['rec'].setdefault(lay, {k: [] for k in ('norm', 'pre_norm', 'mean_share', 'corr', 'v_rad', 'v_mean')})
            n = h_new.norm(dim=-1)
            r['norm'].append((n / sqd).reshape(-1))
            pre = st['pre'] if st['pre'] is not None else h_new
            npre = pre.norm(dim=-1)
            r['pre_norm'].append((npre / sqd).reshape(-1))
            r['mean_share'].append((pre.mean(-1).abs() * sqd / npre.clamp_min(1e-30)).reshape(-1))
            r['corr'].append(((orig_proj(pre) - pre).norm(dim=-1) / (pre - h_in).norm(dim=-1).clamp_min(1e-30))
                             .reshape(-1))
            v = (h_new - h_prev) / float(kw.get('dt', a[4] if len(a) > 4 else cfg.dt))
            nv = v.norm(dim=-1).clamp_min(1e-30)
            r['v_rad'].append(((v * h_new).sum(-1).abs() / (nv * n.clamp_min(1e-30))).reshape(-1))
            r['v_mean'].append((v.mean(-1).abs() * sqd / nv).reshape(-1))
        return out

    model._project, model._layer_step_langevin = proj, step

    def forward(x, off, readout_ln, input_ln, vtan=False):
        st['off'], st['vtan'] = set(off), vtan
        with torch.no_grad():
            h0 = model._embed(x)
            if input_ln:
                h0 = F.layer_norm(h0, (d,), eps=cfg.ln_eps)
            h, _ = model._stack_forward(h0, x, return_trajectory=False)
            if readout_ln:
                h = F.layer_norm(h, (d,), eps=cfg.ln_eps)
            return orig_logits(h).detach()

    def score(off, readout_ln=True, input_ln=False, record=True, vtan=False, mode=''):
        st['rec'] = {} if record else None
        st['mode'], st['ri'] = mode, 0
        if mode == 'tape':
            st['tape'] = []
        lg = [forward(X[i:i + chunk], off, readout_ln, input_ln, vtan) for i in range(0, W, chunk)]
        if mode == 'replay':
            assert st['ri'] == len(st['tape']), (st['ri'], len(st['tape']))
        st['mode'] = ''
        lg = torch.cat(lg)
        res = {'nll': nll(lg, Y), 'finite': bool(torch.isfinite(lg).all())}
        if record:
            res['layers'] = {}
            for lay in sorted(st['rec']):
                r = {k: torch.cat(v).double().numpy() for k, v in st['rec'][lay].items()}
                res['layers'][str(lay)] = {k: {'median': float(np.median(a)), 'p90': float(np.percentile(a, 90))}
                                           for k, a in r.items()}
        st['rec'] = None
        return res

    res = {'folder': folder, 'ckpt': ckpt, 'windows': W, 'd': d, 'L': L}
    t0 = time.perf_counter()
    base = score(set(), readout_ln=False, mode='tape' if extra == 'throttle' else '')
    res['trained'] = base
    print(f'trained: nll {base["nll"]:.4f}  ({time.perf_counter() - t0:.0f}s)', flush=True)
    print('(1) what the projection does, per layer (medians): |h_pre|/sqrt(d), all-ones share, '
          '|LN(h)-h| / |h-h_in|, velocity radial share, velocity all-ones share', flush=True)
    for lay, r in base['layers'].items():
        print(f'   layer {lay}: {r["pre_norm"]["median"]:.3f}  {r["mean_share"]["median"]:.3f}  '
              f'{r["corr"]["median"]:.3f} (p90 {r["corr"]["p90"]:.3f})  {r["v_rad"]["median"]:.3f}  '
              f'{r["v_mean"]["median"]:.3f}', flush=True)

    variants = [('trained+readout', set(), False, False, '')] + \
               [(f'off{lay}', {lay}, False, False, '') for lay in range(L)] + \
               [('off1-7', set(range(1, L)), False, False, ''), ('off_all', set(range(L)), False, False, ''),
                ('input_ln+off_all', set(range(L)), True, False, '')]
    if extra == 'vtan':
        variants = [('vtan', set(), False, True, ''), ('vtan+off1-7', set(range(1, L)), False, True, ''),
                    ('vtan+off_all', set(range(L)), False, True, '')]
    if extra == 'subsets':
        variants = [(nm, set(off), False, False, '') for nm, off in
                    (('off1357', (1, 3, 5, 7)), ('off246', (2, 4, 6)), ('keep04', (1, 2, 3, 5, 6, 7)),
                     ('off1-3', (1, 2, 3)), ('off4-7', (4, 5, 6, 7)))]
    if extra == 'throttle':
        variants = [('replay', set(), False, False, 'replay'), ('vtan', set(), False, True, ''),
                    ('vtan+replay', set(), False, True, 'replay'), ('nothrottle', set(), False, False, 'flat')]
    res['variants'] = {}
    print('(2)-(4) penalty ln(PPL / PPL trained) in nats; |h|/sqrt(d) per layer (median)', flush=True)
    for nm, off, inp, vt, mode in variants:
        r = score(off, readout_ln=True, input_ln=inp, vtan=vt, mode=mode)
        r['penalty'] = r['nll'] - base['nll']
        r['off'] = sorted(off)
        res['variants'][nm] = r
        norms = ' '.join(f'{r["layers"][str(lay)]["norm"]["median"]:.2f}' for lay in range(L))
        print(f'   {nm:18s} penalty {r["penalty"]:+.4f}  finite {r["finite"]}  |h|/sqrt(d): {norms}', flush=True)
    res['seconds'] = time.perf_counter() - t0
    fn = f'no_layernorm_{name}' + (f'_{extra}' if extra else '') + '.json'
    (out_dir / fn).write_text(json.dumps(res, indent=1))
    print(f'wrote {fn} ({res["seconds"]:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
