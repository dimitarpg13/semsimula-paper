#!/usr/bin/env python3
"""PR1: the float64 mode solves in float32 -- what changes, and what it saves (2026-11-30, L8-PMX-K16-NP note §4).

    THREADS=6 python3 solve_precision.py OUT_DIR FOLDER [ckpt=<file>] [batches=4]      # CPU accuracy check

and, in a Colab session, after the model is built (Cell 5b) and before training resumes (Cell 6):

    import sys; sys.path.insert(0, str(CA_DIR / 'scaleup' / 'debug')); import solve_precision as SP
    SP.gpu_timing(model)                                                               # GPU timing

Three solve variants, switched by rebinding functions (cfc_baoab.py itself is not edited):

  f64      the solves as trained: everything below in float64 (the baseline)
  wells32  the wells' mode solve in float32: indefinite_lowrank_modes_chol and its Cholesky-QR basis
           (_cholqr_basis); V_theta's Gram solve and the oscillator coefficients stay in float64
  all32    also V_theta's Gram solve (_gram_eigh, inside lowrank_modes) and the damped-oscillator coefficients
           (damped_mode_coefficients) in float32

A float32 copy is the function's source with float64 replaced by float32, the tie-breaking diagonal ramp raised
from 1e-12 to 1e-6 of the shift (1e-12 is below float32's resolution) and the 1e-300 clamps raised to 1e-30 (1e-300
underflows to 0 in float32). Every output is cast back to the model's float32, as in the float64 path.

The CPU check reads the same 16 validation windows as the mechanism ablations (4 batches x 4 x 512 tokens, batch seed
20261009) and reports, for each float32 variant against f64 on the same tokens: the perplexity change, the largest
relative difference of the logits, the relative difference of the mode stiffnesses kappa (V_theta's modes and the
wells' modes separately), the number of non-finite logits and of solver failures, and the condition number of
V_theta's G (float64 run). Why: float64 was added on 2026-09-17 because float32 eigh failed on real G at the first
step (forming G^T G squares the condition number); the wells' directions are well conditioned (at most 8.71,
verify_pmx_fast.py), so their solve is the candidate for float32. The CPU says nothing about GPU speed; gpu_timing
measures that on the session's card.
"""
import inspect
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
PARF = DBG.parent.parent / 'parf'
if str(PARF) not in sys.path:
    sys.path.insert(0, str(PARF))
import cfc_baoab as CB

GROUPS = {'wells32': ('indefinite_lowrank_modes_chol', '_cholqr_basis'),
          'all32': ('indefinite_lowrank_modes_chol', '_cholqr_basis', '_gram_eigh', 'damped_mode_coefficients')}
ORIG = {n: getattr(CB, n) for n in GROUPS['all32']}


def _f32(name):
    src = inspect.getsource(ORIG[name])
    new = (src.replace('.double()', '.float()').replace('torch.float64', 'torch.float32')
              .replace('1e-12 /', '1e-6 /').replace('1e-300', '1e-30'))
    assert new != src, name
    ns = dict(vars(CB))
    exec(compile(new, f'<{name} float32>', 'exec'), ns)
    return ns[name]


F32 = {n: _f32(n) for n in ORIG}
for n, f in F32.items():                     # the float32 copies call each other's float32 versions only if both are on
    f.__globals__.update({k: v for k, v in ORIG.items()})


def set_variant(v):
    """Rebind the solves in cfc_baoab and in every module that imported them by name."""
    on = set(GROUPS.get(v, ()))
    for n in ORIG:
        fn = F32[n] if n in on else ORIG[n]
        for mod in list(sys.modules.values()):
            d = getattr(mod, '__dict__', None)
            if d is None:
                continue
            cur = d.get(n)
            if cur is ORIG[n] or cur is F32[n]:
                d[n] = fn
        for f in F32.values():               # calls inside the copies resolve through their own globals
            f.__globals__[n] = fn


def gpu_timing(model, steps=3, batch=16, block=512, variants=('f64', 'wells32', 'all32')):
    """Time forward + backward per variant on the session's card, with the model's current checkpointing setting.

    Random tokens (the timing does not depend on the text); one warm-up step per variant; the RNG states, the model's
    mode and its gradients are restored, and the solves are set back to float64 at the end."""
    dev = next(model.parameters()).device
    vocab = int(getattr(model.cfg, 'vocab_size', 50257))
    states = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if dev.type == 'cuda' else None, np.random.get_state())
    was_training = model.training
    model.train()
    out = {}
    try:
        g = torch.Generator(device='cpu').manual_seed(0)
        x = torch.randint(0, vocab, (batch, block), generator=g).to(dev)
        for v in variants:
            set_variant(v)
            ts = []
            for i in range(steps + 1):
                if dev.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                lo = model(x)[0]
                lo.float().logsumexp(-1).mean().backward()
                if dev.type == 'cuda':
                    torch.cuda.synchronize()
                if i:
                    ts.append(time.perf_counter() - t0)
                model.zero_grad(set_to_none=True)
                del lo
            out[v] = float(np.median(ts))
            print(f'   {v:8s} forward + backward {out[v]:.3f} s  (median of {steps}, batch {batch} x {block})', flush=True)
    finally:
        set_variant('f64')
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        torch.set_rng_state(states[0])
        if states[1] is not None:
            torch.cuda.set_rng_state_all(states[1])
        np.random.set_state(states[2])
    name = torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'
    print(f'GPU TIMING ({name}, layer checkpoint {getattr(model.cfg, "use_layer_checkpoint", None)}): '
          + ', '.join(f'{v} {out[v] / out["f64"]:.3f} x f64' for v in out), flush=True)
    return out


def _cpu_check():
    OUT = Path(sys.argv[1]); FOLDER = sys.argv[2]
    CKPT = next((a[5:] for a in sys.argv[3:] if a.startswith('ckpt=')), None)
    NB = int(next((a[8:] for a in sys.argv[3:] if a.startswith('batches=')), 4))
    sys.argv = [sys.argv[0], str(OUT / 'harness')]
    sys.path.insert(0, str(DBG))
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    import code_arm
    model, g, CKPT = code_arm.build(FOLDER, OUT, CKPT, code_val=False)
    model.to('cpu'); model.eval(); model.cfg.use_layer_checkpoint = False

    rec = {'vt': [], 'pm': [], 'cond': []}
    mods = [m.__dict__ for m in list(sys.modules.values()) if m is not CB and getattr(m, '__dict__', None) is not None
            and m.__dict__.get('indefinite_lowrank_modes_chol') is ORIG['indefinite_lowrank_modes_chol']]
    assert mods, 'no module imported the solves by name'
    o_lr = CB.lowrank_modes
    def lr(*a, **k):
        U, kap = o_lr(*a, **k); rec['vt'].append(kap.detach().float().clone()); return U, kap
    def pm(*a, **k):                         # through cfc_baoab, which set_variant rebinds
        U, kap = CB.indefinite_lowrank_modes_chol(*a, **k); rec['pm'].append(kap.detach().float().clone()); return U, kap
    for mm in mods:
        mm['lowrank_modes'], mm['indefinite_lowrank_modes_chol'] = lr, pm
    o_ge = ORIG['_gram_eigh']
    def ge(Gd):
        U, S = o_ge(Gd)
        Sd = S.detach().double(); top = Sd[..., :1]; keep = Sd > 1e-6 * top
        low = torch.where(keep, Sd, torch.full_like(Sd, float('inf'))).amin(-1)
        rec['cond'].append((top[..., 0] / low).flatten().float())
        return U, S

    rng = np.random.default_rng(20261009)
    batches = [g['get_batch'](g['val_ids'], 4, 512, rng) for _ in range(NB)]
    VAR = ('f64', 'wells32', 'all32')
    nll = {v: [] for v in VAR}; dlog = {v: 0.0 for v in VAR}; bad = {v: 0 for v in VAR}; fail = {v: 0 for v in VAR}
    dk = {v: {'vt': [], 'pm': []} for v in VAR}; secs = {v: 0.0 for v in VAR}
    for xb, yb in batches:
        x, y = torch.from_numpy(xb), torch.from_numpy(yb)
        ref = None; ref_k = None
        for v in VAR:
            set_variant(v)
            if v == 'f64':
                CB._gram_eigh = ge                   # records the condition numbers; removed in finally
            rec['vt'].clear(); rec['pm'].clear()
            t0 = time.perf_counter()
            try:
                with torch.enable_grad():
                    lo = model(x)[0].detach()
            except (RuntimeError, torch.linalg.LinAlgError) as e:
                fail[v] += 1; print(f'   [{v}] solver failure: {str(e)[:120]}', flush=True); continue
            finally:
                if v == 'f64':
                    CB._gram_eigh = ORIG['_gram_eigh']
            secs[v] += time.perf_counter() - t0
            bad[v] += int((~torch.isfinite(lo)).sum())
            ce = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]).float(), y.reshape(-1), reduction='none')
            nll[v].append(ce.reshape(x.shape).mean(1).numpy())
            ks = {'vt': list(rec['vt']), 'pm': list(rec['pm'])}
            if v == 'f64':
                ref, ref_k = lo, ks
            else:
                dlog[v] = max(dlog[v], float(((lo - ref).abs().max() / ref.abs().max())))
                for part in ('vt', 'pm'):
                    for a, b in zip(ks[part], ref_k[part]):
                        sc = b.abs().amax().clamp(min=1e-30)
                        dk[v][part].append(float((a - b).abs().amax() / sc))
            del lo
        print('   [batch done]', flush=True)
    base = np.concatenate(nll['f64'])
    print(f'PR1 SOLVE PRECISION: {FOLDER.split("xilive_")[1].split("_ob_")[0]}  ({CKPT}; {NB} x 4 x 512 tokens, batch seed 20261009)')
    cond = torch.cat(rec['cond']) if rec['cond'] else torch.zeros(1)
    print(f'   f64 perplexity {np.exp(base.mean()):.4f}   V_theta G condition number (modes above 1e-6 of the top): '
          f'median {float(cond.median()):.3g}, 99th percentile {float(cond.quantile(0.99)):.3g}, worst {float(cond.max()):.3g}')
    for v in VAR[1:]:
        if not nll[v]:
            print(f'   {v:8s} every batch failed ({fail[v]})'); continue
        d = np.concatenate(nll[v]) - base[:len(np.concatenate(nll[v]))]
        kv = max(dk[v]['vt'], default=0.0); kp = max(dk[v]['pm'], default=0.0)
        print(f'   {v:8s} perplexity change {np.expm1(d.mean()) * 100:+.5f}%  (largest per sequence {np.abs(d).max() * 100:.5f}%)  '
              f'logits max rel diff {dlog[v]:.2e}  kappa max rel diff: V_theta {kv:.2e}, wells {kp:.2e}  '
              f'non-finite logits {bad[v]}  solver failures {fail[v]}  CPU forward {secs[v] / max(secs["f64"], 1e-9):.2f} x f64')


if __name__ == '__main__':
    _cpu_check()
