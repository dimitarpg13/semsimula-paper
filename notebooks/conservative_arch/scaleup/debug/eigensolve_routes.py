#!/usr/bin/env python3
"""Where a training step spends its time, and three physics routes to a cheaper per-token mode solve
(2026-12-04, companion_notes/productization/eigensolves_optimization/).

    THREADS=2 python3 eigensolve_routes.py OUT_DIR FOLDER accounting [ckpt=<file>]
    THREADS=6 python3 eigensolve_routes.py OUT_DIR FOLDER routes [ckpt=<file>] [batches=4] [variants=k8,k4,...]
    python3 eigensolve_routes.py OUT_DIR - summary                      # the accounting table again, from accounting.json

and on a GPU, in a Colab session after the model is built (Cell 5b) and before training resumes (Cell 6):

    import sys; sys.path.insert(0, str(CA_DIR / 'scaleup' / 'debug')); import eigensolve_routes as ER
    ER.gpu_profile(model)                                               # GPU time by component, about 2-3 minutes
    ER.gpu_route_timing(model)                                          # the solve against routes 2 and 3, under a minute

FOLDER is a ladder run folder in ~/Downloads (built by code_arm.build from its tag, OpenWebText validation tokens).

accounting
    One forward and backward of one 512-token window in training mode (layer checkpointing off, as in the 2B run's
    training). Every aten operation is recorded with: its component (the context channels, the well parameters, the
    curvature factor G, the mode solve, the oscillator coefficients, the exact substeps, the forces, the LayerNorm
    projection, the Fock registers and the rest of the layer step, the head and the loss), forward or backward, its
    FLOPs (matrix products: 2 m k n), the bytes it reads and writes, its dtype, and whether it launches a kernel
    (views do not). Backward operations inherit the component of the forward operation whose autograd node runs
    them. Written to accounting.json; the summary adds a roofline estimate of each component's time on an A100 80 GB
    at the training batch (16 x 512), which is an estimate and not a measurement: the GPU profiler measures.

routes
    On the validation windows of the mechanism ablations (4 batches x 4 x 512 tokens, batch seed 20261009), for
    every token at every layer, from the factor G of V_theta's low-rank curvature L = G G^T (M = G^T G):
    (1) the spectrum: how many modes are stiff, omega dt above 0.25, 0.5, 1 and 2, omega = sqrt(kappa / m), dt the
        layer step;
    (2) the dominant wells: each well's share of tr(M), and the largest omega dt left once the m strongest wells
        (m = 1..4) are solved and the rest are left to the explicit kick (whose stability wall is omega dt = 2);
    (3) warm start: how far M and its stiff eigenspace move from one layer to the next, and the error of one and two
        Ogita-Aishima corrections of the previous layer's eigenbasis against the exact one;
    (4) the matrix-function route: the exact damped flow on R^d over the half step, by its Taylor series in time
        carried on P-vectors (one P x P matrix-vector product per term, no eigensolve), in float32 at 12, 20, 30 and
        40 terms, against the eigendecomposition of the same flow in float64;
    (5) end to end, against the trained solve on the same tokens: the perplexity change and the largest relative
        logit difference of fewer exact modes (k8, k4) and of all 32 (m32), of the dominant-well solve (dom1..dom4,
        and dom2x0, dom3x0 with the exact solve at the first layer), of the warm start (warm1, warm2), of the exact
        flow with friction on all of R^d and no O-step (iso32, by the eigendecomposition) and of route 3 itself (r3:
        the same flow by the Taylor series, no eigensolve in the flow; the kick still subtracts the projection on all
        32 modes, which equals the whole low-rank force). With nodiag, the readings (1)-(4) are skipped and the
        result goes to routes_extra.json (or name=<basename>).
    Written to routes.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

DBG = Path(__file__).resolve().parent
PARF = DBG.parent.parent / 'parf'
for p in (str(PARF), str(DBG)):
    if p not in sys.path:
        sys.path.insert(0, p)
import cfc_baoab as CB

ORIG = {n: getattr(CB, n) for n in ('lowrank_modes', '_gram_eigh', 'damped_mode_coefficients',
                                    'lowrank_damped_substep', 'ou_step')}


def rebind(name, fn):
    """Point every module that holds cfc_baoab's ``name`` (imported by name, or CB itself) at ``fn``."""
    known = {id(ORIG[name])}
    cur = getattr(CB, name)
    known.add(id(cur))
    for mod in list(sys.modules.values()):
        d = getattr(mod, '__dict__', None)
        if d is not None and id(d.get(name)) in known:
            d[name] = fn


def build(out, folder, ckpt):
    sys.argv = [sys.argv[0], str(Path(out) / 'harness')]
    import code_arm
    model, g, ckpt = code_arm.build(folder, out, ckpt, code_val=False)
    model.to('cpu')
    model.cfg.use_layer_checkpoint = False
    return model, g, ckpt


# --------------------------------------------------------------------------------------------------------------
# accounting
# --------------------------------------------------------------------------------------------------------------
LABEL = ['other']


def _tag(t, lab, on_node=None):
    st = [t.grad_fn] if isinstance(t, torch.Tensor) and t.grad_fn is not None else []
    while st:
        n = st.pop()
        if n is None or 'lab' in n.metadata:
            continue
        n.metadata['lab'] = lab
        if on_node is not None:
            on_node(n, lab)
        st.extend(f for f, _ in n.next_functions)


class _Tagger(TorchFunctionMode):
    """Labels every autograd node a torch call creates with the component active at the call."""

    def __init__(self, on_node=None):
        super().__init__()
        self.on_node = on_node

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for o in (out if isinstance(out, (tuple, list)) else [out]):
            _tag(o, LABEL[-1], self.on_node)
        return out


def _tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _tensors(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _tensors(y)


def _flops(name, args, out):
    a = [t for t in _tensors(args)]
    try:
        if name in ('mm',):
            (m, k), n = a[0].shape, a[1].shape[1]
            return 2 * m * k * n, 'mm'
        if name in ('addmm',):
            (m, k), n = a[1].shape, a[2].shape[1]
            return 2 * m * k * n, 'mm'
        if name in ('bmm',):
            b, m, k = a[0].shape
            return 2 * b * m * k * a[1].shape[2], 'mm'
        if name in ('baddbmm',):
            b, m, k = a[1].shape
            return 2 * b * m * k * a[2].shape[2], 'mm'
    except (IndexError, ValueError):
        pass
    if name.startswith('_linalg_svd') or name.startswith('linalg_svd') or name.startswith('_linalg_eigh') \
            or name.startswith('linalg_eigh') or 'cholesky' in name:
        return 0, 'solver'
    n = sum(t.numel() for t in _tensors(out))
    return n, 'elementwise'


class _Recorder(TorchDispatchMode):
    def __init__(self, params, scale_free=False):
        super().__init__()
        self.rows = []
        self.params = params                 # data_ptrs of parameter storages: their bytes do not scale with batch

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        node = torch._C._current_autograd_node()
        phase = 'bwd' if node is not None else 'fwd'
        lab = node.metadata.get('lab', 'unlabelled') if node is not None else LABEL[-1]
        name = func.overloadpacket.__name__
        rets = func._schema.returns
        is_view = any(r.alias_info is not None and not r.alias_info.is_write for r in rets)
        if is_view or name in ('detach', 'lift_fresh', 'empty', 'empty_like', 'empty_strided', 'set_', '_unsafe_view'):
            return out
        fl, kind = _flops(name, args, out)
        b_scaled = b_fixed = 0
        for t in _tensors((args, kwargs)):
            try:
                nb = min(t.numel() * t.element_size(), t.untyped_storage().nbytes())
                ptr = t.untyped_storage().data_ptr()
            except RuntimeError:
                continue
            if ptr in self.params:
                b_fixed += nb
            else:
                b_scaled += nb
        for t in _tensors(out):
            b_scaled += t.numel() * t.element_size()
        dts = {str(t.dtype).replace('torch.', '') for t in _tensors(out)} or {'none'}
        self.rows.append((lab, phase, name, kind, '/'.join(sorted(dts)), fl, b_scaled, b_fixed))
        return out


def _wrap_method(obj, attr, lab):
    fn = getattr(obj, attr)

    def w(*a, **k):
        LABEL.append(lab)
        try:
            return fn(*a, **k)
        finally:
            LABEL.pop()
    setattr(obj, attr, w)


def _wrap_cb(name, lab):
    fn = ORIG[name]

    def w(*a, **k):
        LABEL.append(lab)
        try:
            return fn(*a, **k)
        finally:
            LABEL.pop()
    rebind(name, w)


# A100 80 GB SXM4 (NVIDIA datasheet): HBM2e 2,039 GB/s, TF32 tensor 156 TFLOPS, FP64 tensor 19.5 TFLOPS. The
# effective rates below are assumptions for a roofline estimate (75% of the bandwidth, half the TF32 peak, 75% of the
# FP64 peak), and every kernel costs at least KERNEL_FLOOR (launch and tail).
BW_EFF = 0.75 * 2.039e12
MM_RATE = {'float32': 0.5 * 156e12, 'float64': 0.75 * 19.5e12, 'bfloat16': 0.5 * 312e12}
KERNEL_FLOOR = 4e-6


def _est_seconds(row, batch_scale, svd_call_s):
    lab, phase, name, kind, dt, fl, bs, bf = row
    t_mem = (bs * batch_scale + bf) / BW_EFF
    if kind == 'solver':
        return svd_call_s * batch_scale / 16.0           # svd_call_s is per call at 16 x 512 tokens
    if kind == 'mm':
        return max(KERNEL_FLOOR, fl * batch_scale / MM_RATE.get(dt.split('/')[0], MM_RATE['float32']), t_mem)
    return max(KERNEL_FLOOR, t_mem)


def accounting(out, folder, ckpt):
    torch.set_num_threads(int(os.environ.get('THREADS', '2')))
    model, g, ckpt = build(out, folder, ckpt)
    model.train()
    for name, _ in model.named_children():
        mod = getattr(model, name)
        lab = {'xi_module': 'context_channels', 'V_theta': 'vtheta_other'}.get(name, 'mod:' + name)
        mod.register_forward_pre_hook(lambda m, a, _l=lab: LABEL.append(_l))
        mod.register_forward_hook(lambda m, a, o: (LABEL.pop(), None)[1])   # a hook's return value replaces the output
    vt = model.V_theta
    for attr, lab in (('context_components', 'well_parameters'), ('harmonic_terms_lowrank', 'curvature_G'),
                      ('analytical_grad', 'forces')):
        if hasattr(vt, attr):
            _wrap_method(vt, attr, lab)
    for attr, lab in (('_fock_layer_step', 'fock_and_glue'), ('_layer_step_langevin', 'layer_glue'),
                      ('_layer_step_langevin_core', 'layer_step_other'), ('_layer_forces', 'forces'),
                      ('_project', 'layernorm_project')):
        if hasattr(model, attr):
            _wrap_method(model, attr, lab)
    for name, lab in (('lowrank_modes', 'mode_solve'), ('damped_mode_coefficients', 'osc_coeffs'),
                      ('lowrank_damped_substep', 'exact_substeps'), ('ou_step', 'o_step')):
        _wrap_cb(name, lab)
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    rng = np.random.default_rng(20261009)
    xb, yb = g['get_batch'](g['val_ids'], 1, 512, rng)
    x, y = torch.from_numpy(xb), torch.from_numpy(yb)
    rec = _Recorder(params)
    t0 = time.perf_counter()
    with _Tagger(), rec:
        LABEL.append('forward_rest')
        lo = model(x)[0]
        LABEL.pop()
        LABEL.append('loss')
        loss = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]).float(), y.reshape(-1))
        LABEL.pop()
        loss.backward()
    secs = time.perf_counter() - t0
    rows = rec.rows
    P = sum(p.numel() for p in model.parameters())
    out = Path(out)
    (out / 'accounting.json').write_text(json.dumps({
        'folder': folder, 'ckpt': ckpt, 'tokens': 512, 'params': P, 'cpu_seconds': secs,
        'columns': ['component', 'phase', 'op', 'kind', 'dtype', 'flops', 'bytes_batch', 'bytes_params'],
        'rows': rows}))
    summary(out)


def summary(out, *_):
    """The accounting table at the training batch (16 windows of 512 tokens per micro-batch) from accounting.json."""
    A = json.loads((Path(out) / 'accounting.json').read_text())
    rows = [r for r in A['rows'] if r[2] != '_unsafe_view']          # a view: no kernel (dropped from older files)
    folder, ckpt, P, secs = A['folder'], A['ckpt'], A['params'], A['cpu_seconds']
    print(f'ACCOUNTING  {folder.split("xilive_")[-1][:60]}  ({ckpt}); {P:,} parameters; one window of 512 tokens, '
          f'forward and backward, {len(rows):,} kernels recorded ({secs:.0f} s on the CPU)')
    comps = {}
    for r in rows:
        c = comps.setdefault(r[0], {'k_fwd': 0, 'k_bwd': 0, 'gf_mm32': 0.0, 'gf_mm64': 0.0, 'gb': 0.0,
                                    'gb64': 0.0, 'solver': 0, 'est': {}})
        c['k_' + r[1]] += 1
        if r[3] == 'mm':
            c['gf_mm64' if 'float64' in r[4] else 'gf_mm32'] += r[5] * 16 / 1e9
        if r[3] == 'solver':
            c['solver'] += 1
        gb = (r[6] * 16 + r[7]) / 1e9
        c['gb'] += gb
        if 'float64' in r[4]:
            c['gb64'] += gb
    for svd_ms in (10, 20, 30):
        for r in rows:
            comps[r[0]]['est'][svd_ms] = comps[r[0]]['est'].get(svd_ms, 0.0) + _est_seconds(r, 16, svd_ms / 1e3)
    tot = {s: sum(c['est'][s] for c in comps.values()) for s in (10, 20, 30)}
    print(f'   {"component":22s} {"kernels fwd":>11s} {"bwd":>6s} {"GFLOP mm f32":>13s} {"mm f64":>7s} {"GB moved":>9s} '
          f'{"of it f64":>9s} {"solves":>6s}  {"est. ms (svd 10/20/30 ms per call)":>36s}')
    for k, c in sorted(comps.items(), key=lambda kv: -kv[1]['est'][20]):
        print(f'   {k:22s} {c["k_fwd"]:11d} {c["k_bwd"]:6d} {c["gf_mm32"]:13.1f} {c["gf_mm64"]:7.1f} {c["gb"]:9.2f} '
              f'{c["gb64"]:9.2f} {c["solver"]:6d}  {c["est"][10] * 1e3:10.1f} {c["est"][20] * 1e3:10.1f} '
              f'{c["est"][30] * 1e3:10.1f}')
    nk = len(rows)
    print(f'   total: {nk:,} kernels per micro-batch forward and backward; roofline estimate at 16 x 512: '
          + ', '.join(f'{tot[s]:.3f} s (svd {s} ms)' for s in (10, 20, 30))
          + f'; floor-only time of the kernels {nk * KERNEL_FLOOR:.3f} s')


_MISSING = object()


def gpu_profile(model, batch=16, block=512, _cpu_test=False):
    """GPU time of one forward and backward by component, on the session's card (Colab, after Cell 5b, before Cell 6;
    about two to three minutes; nothing in the training state changes):

        import sys; sys.path.insert(0, str(CA_DIR / 'scaleup' / 'debug')); import eigensolve_routes as ER
        ER.gpu_profile(model)

    Random tokens (the cost does not depend on the text), the model's current settings (layer checkpointing and the
    rest). One warm-up step, one plain timed step, then one instrumented step: CUDA events at the entry and exit of
    each labelled function in the forward (exclusive time = its time minus that of the labelled functions it calls),
    and at the start and end of every autograd node in the backward, the node carrying the label of the forward call
    that created it. The events add a little CPU work, so the instrumented total is printed next to the plain one.
    The RNG states, the model's mode and gradients and all functions are restored at the end."""
    dev = next(model.parameters()).device
    assert dev.type == 'cuda' or _cpu_test, 'gpu_profile needs the model on a CUDA device'
    vocab = int(getattr(model.cfg, 'vocab_size', 50257))
    states = (torch.get_rng_state(), torch.cuda.get_rng_state_all(), np.random.get_state())
    was_training = model.training
    rec, stack, handles, inst = [], [], [], []

    def ev():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def wrap(fn, lab):
        def w(*a, **k):
            i = len(rec)
            rec.append([lab, 'fwd', ev(), None, stack[-1] if stack else -1])
            stack.append(i)
            LABEL.append(lab)
            try:
                return fn(*a, **k)
            finally:
                rec[i][3] = ev()
                stack.pop()
                LABEL.pop()
        return w

    def on_node(n, lab):
        box = {}

        def pre(*_):
            box['e0'] = ev()

        def post(*_):
            if 'e0' in box:
                rec.append([lab, 'bwd', box.pop('e0'), ev(), -1])
        try:
            n.register_prehook(pre)
            n.register_hook(post)
        except (RuntimeError, AttributeError):
            pass

    g = torch.Generator(device='cpu').manual_seed(0)
    x = torch.randint(0, vocab, (batch, block), generator=g).to(dev)

    def step():
        lo = model(x)[0]
        lo.float().logsumexp(-1).mean().backward()
        model.zero_grad(set_to_none=True)

    out = {}
    try:
        model.train()
        step()
        torch.cuda.synchronize()
        t0 = time.perf_counter(); step(); torch.cuda.synchronize(); plain = time.perf_counter() - t0
        for name, _ in model.named_children():
            lab = {'xi_module': 'context_channels', 'V_theta': 'vtheta_other'}.get(name, 'mod:' + name)
            mod = getattr(model, name)
            handles.append(mod.register_forward_pre_hook(
                lambda m, a, _l=lab: rec.append([_l, 'fwd', ev(), None, stack[-1] if stack else -1])
                or stack.append(len(rec) - 1) or LABEL.append(_l)))
            handles.append(mod.register_forward_hook(
                lambda m, a, o: (rec[stack[-1]].__setitem__(3, ev()), stack.pop(), LABEL.pop(), None)[-1]))
        vt = model.V_theta
        for obj, attr, lab in ((vt, 'context_components', 'well_parameters'), (vt, 'harmonic_terms_lowrank', 'curvature_G'),
                               (model, '_fock_layer_step', 'fock_and_glue'), (model, '_layer_step_langevin', 'layer_glue'),
                               (model, '_layer_step_langevin_core', 'layer_step_other'), (model, '_layer_forces', 'forces'),
                               (model, '_project', 'layernorm_project')):
            if hasattr(obj, attr):
                # an instance attribute may already be a patch of the model's own (install_aniso_depth_routing sets
                # _fock_layer_step on the instance): keep it and put it back, never delete it
                inst.append((obj, attr, obj.__dict__.get(attr, _MISSING)))
                setattr(obj, attr, wrap(getattr(obj, attr), lab))
        for name, lab in (('lowrank_modes', 'mode_solve'), ('damped_mode_coefficients', 'osc_coeffs'),
                          ('lowrank_damped_substep', 'exact_substeps'), ('ou_step', 'o_step')):
            rebind(name, wrap(ORIG[name], lab))
        CB._gram_eigh = wrap(ORIG['_gram_eigh'], 'mode_solve:gram_svd')
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with _Tagger(on_node):
            e_f0 = ev()
            LABEL.append('forward_rest')
            lo = model(x)[0]
            LABEL.pop()
            LABEL.append('loss')
            loss = lo.float().logsumexp(-1).mean()
            LABEL.pop()
            e_b0 = ev()
            loss.backward()
            e_b1 = ev()
        torch.cuda.synchronize()
        inst_total = time.perf_counter() - t0
        incl = [r[2].elapsed_time(r[3]) / 1e3 if r[3] is not None else 0.0 for r in rec]
        child = [0.0] * len(rec)
        for i, r in enumerate(rec):
            if r[4] >= 0:
                child[r[4]] += incl[i]
        for i, r in enumerate(rec):
            k = (r[0], r[1])
            out[k] = out.get(k, 0.0) + incl[i] - child[i]
        t_f, t_b = e_f0.elapsed_time(e_b0) / 1e3, e_b0.elapsed_time(e_b1) / 1e3
        lab_f = sum(v for (l, ph), v in out.items() if ph == 'fwd')
        lab_b = sum(v for (l, ph), v in out.items() if ph == 'bwd')
        out[('unlabelled', 'fwd')] = out.get(('unlabelled', 'fwd'), 0.0) + max(0.0, t_f - lab_f)
        out[('unlabelled', 'bwd')] = out.get(('unlabelled', 'bwd'), 0.0) + max(0.0, t_b - lab_b)
        name = torch.cuda.get_device_name(dev)
        print(f'GPU PROFILE ({name}; batch {batch} x {block}; layer checkpoint {getattr(model.cfg, "use_layer_checkpoint", None)}): '
              f'plain forward + backward {plain:.3f} s; instrumented {inst_total:.3f} s (forward {t_f:.3f}, backward {t_b:.3f})')
        comps = sorted({l for l, _ in out}, key=lambda l: -(out.get((l, 'fwd'), 0) + out.get((l, 'bwd'), 0)))
        tot = t_f + t_b
        print(f'   {"component":22s} {"forward s":>10s} {"backward s":>11s} {"share":>7s}')
        for l in comps:
            f_, b_ = out.get((l, 'fwd'), 0.0), out.get((l, 'bwd'), 0.0)
            print(f'   {l:22s} {f_:10.4f} {b_:11.4f} {100 * (f_ + b_) / tot:6.1f}%')
    finally:
        for h in handles:
            h.remove()
        for obj, attr, orig in reversed(inst):
            if orig is _MISSING:
                obj.__dict__.pop(attr, None)
            else:
                obj.__dict__[attr] = orig
        for name in ('lowrank_modes', 'damped_mode_coefficients', 'lowrank_damped_substep', 'ou_step'):
            rebind(name, ORIG[name])
        CB._gram_eigh = ORIG['_gram_eigh']
        LABEL[:] = ['other']
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        torch.set_rng_state(states[0])
        torch.cuda.set_rng_state_all(states[1])
        np.random.set_state(states[2])
    return out


# --------------------------------------------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------------------------------------------
from solve_precision import _oa_refine  # noqa: E402  (matrix products only; Ogita and Aishima 2018, Alg. 1)

THR = (0.25, 0.5, 1.0, 2.0)
NTERMS = (12, 20, 30, 40)
QS = (0.5, 0.9, 0.99, 1.0)


def _q(x, qs=QS):
    x = x.flatten().double()
    if x.numel() > 2_000_000:
        x = x[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]]
    return [float(v) for v in torch.quantile(x, torch.tensor(qs, dtype=torch.float64))]


class Diag:
    """Per-layer readings (1)-(4), filled by the hooks of the trained (f64) pass."""

    def __init__(self, K, r, dt):
        self.K, self.r, self.dt = K, r, dt
        self.pending = None
        self.prev = None
        self.layer = 0
        self.acc = {}

    def reset(self):
        self.pending, self.prev, self.layer = None, None, 0

    def add(self, layer, key, val):
        self.acc.setdefault(layer, {}).setdefault(key, []).append(val)

    def spectrum(self, G, m, gamma, t, h, v, f):
        lay = self.layer
        Gd = G.detach().double()
        B_, T_, d, P = Gd.shape
        M = Gd.transpose(-1, -2) @ Gd
        M = 0.5 * (M + M.transpose(-1, -2))
        lam, V = torch.linalg.eigh(M)
        lam, V = lam.flip(-1).clamp(min=0.0), V.flip(-1)
        md = torch.as_tensor(m).detach().double()
        md = md.reshape(1, 1, 1).expand(B_, T_, 1) if md.numel() == 1 else md.reshape(B_, T_, 1)
        wdt = (lam / md).sqrt() * self.dt                                       # omega dt per mode, layer step dt
        self.add(lay, 'wdt_top', wdt[..., 0])
        for th in THR:
            self.add(lay, f'n_over_{th}', (wdt > th).sum(-1).double())
        # (2) dominant wells: block k = columns k r .. k r + r - 1 of G
        tk = Gd.pow(2).sum(-2).reshape(B_, T_, self.K, self.r).sum(-1)          # g_k ||B_k||_F^2
        order = tk.argsort(-1, descending=True)
        share = tk.gather(-1, order) / tk.sum(-1, keepdim=True).clamp(min=1e-300)
        self.add(lay, 'share_1', share[..., 0])
        self.add(lay, 'share_2', share[..., :2].sum(-1))
        cols = order.unsqueeze(-1) * self.r + torch.arange(self.r)               # (B, T, K, r) column ids by strength
        for mw in (1, 2, 3, 4):
            rest = cols[..., mw:, :].reshape(B_, T_, -1)
            GR = Gd.gather(-1, rest.unsqueeze(-2).expand(B_, T_, d, rest.shape[-1]))
            lr_max = torch.linalg.eigvalsh(GR.transpose(-1, -2) @ GR)[..., -1].clamp(min=0.0)
            wR = (lr_max / md[..., 0]).sqrt() * self.dt
            self.add(lay, f'rest_wdt_dom{mw}', wR)
            self.add(lay, f'rest_over2_dom{mw}', (wR > 2.0).double())
            self.add(lay, f'rest_over1_dom{mw}', (wR > 1.0).double())
            sel = cols[..., :mw, :].reshape(B_, T_, -1)
            GS = Gd.gather(-1, sel.unsqueeze(-2).expand(B_, T_, d, sel.shape[-1]))
            ls = torch.linalg.eigvalsh(GS.transpose(-1, -2) @ GS).flip(-1)
            q = ls.shape[-1]
            self.add(lay, f'eig_err_dom{mw}', ((ls - lam[..., :q]).abs().amax(-1) / lam[..., :1].clamp(min=1e-300)[..., 0]))
        # (3) warm start from the previous layer's eigenbasis
        if self.prev is not None and self.prev[0].shape == M.shape:
            Mp, Vp = self.prev
            self.add(lay, 'drift_M', (M - Mp).flatten(-2).norm(dim=-1) / M.flatten(-2).norm(dim=-1).clamp(min=1e-300))
            s = torch.linalg.svdvals(V[..., :4].transpose(-1, -2) @ Vp[..., :4])
            self.add(lay, 'sin_angle_top4', (1.0 - s[..., -1].clamp(max=1.0) ** 2).clamp(min=0.0).sqrt())
            Vk = Vp
            sq = lam.clamp(min=0.0).sqrt()
            ref16 = V[..., :16]
            for k in (1, 2):
                Vk, lk = _oa_refine(M, Vk)
                self.add(lay, f'warm{k}_eig_err', (lk[..., :16] - lam[..., :16]).abs().amax(-1) / lam[..., :1].clamp(min=1e-300)[..., 0])
                X = Vk[..., :16] @ Vk[..., :16].transpose(-1, -2) - ref16 @ ref16.transpose(-1, -2)
                W = sq.unsqueeze(-1) * (V.transpose(-1, -2) @ X @ V) * sq.unsqueeze(-2)
                den = lam[..., :16].pow(2).sum(-1).sqrt().clamp(min=1e-300)
                self.add(lay, f'warm{k}_op_err', W.flatten(-2).norm(dim=-1) / den)
        self.prev = (M, V)
        # (4) the matrix-function route on this layer's first A substep (h, v, f as the model passes them)
        self._route3(Gd, M, lam, V, md, gamma, t, v.detach().double(), f.detach().double())
        self.layer += 1

    def _route3(self, Gd, M, lam, V, md, gamma, t, v, f):
        lay = self.layer
        g = float(torch.as_tensor(gamma).double().max())
        a = f / md
        # reference: eigendecomposition of the exact damped flow on R^d (all nonzero modes), float64
        keep = lam > 1e-14 * lam[..., :1]
        U = (Gd @ V) * torch.where(keep, lam.clamp(min=1e-300).rsqrt(), torch.zeros_like(lam)).unsqueeze(-2)
        cv, ca = (U * v.unsqueeze(-1)).sum(-2), (U * a.unsqueeze(-1)).sum(-2)
        vperp, aperp = v - (U * cv.unsqueeze(-2)).sum(-1), a - (U * ca.unsqueeze(-2)).sum(-1)
        E12, E22, Pc, Qc = ORIG['damped_mode_coefficients'](lam / md, g, t)
        z = torch.zeros_like(md[..., 0])
        e12, e22, p0, q0 = (c.unsqueeze(-1) for c in ORIG['damped_mode_coefficients'](z, g, t))
        dx_ref = e12 * vperp + q0 * aperp + (U * (E12 * cv + Qc * ca).unsqueeze(-2)).sum(-1)
        v_ref = e22 * vperp + p0 * aperp + (U * (E22 * cv + Pc * ca).unsqueeze(-2)).sum(-1)
        sx, sv = dx_ref.norm(dim=-1).clamp(min=1e-30), v_ref.norm(dim=-1).clamp(min=1e-30)
        # candidate: Taylor series in time of x'' = a - g x' - (G G^T / m) x, x(0) = 0, x'(0) = v, carried as
        # T_n = alpha_n v + beta_n a + G c_n (c_n in R^P), float32, one M c product per term
        G32 = Gd.float()
        M32 = G32.transpose(-1, -2) @ G32                                    # formed in float32: nothing inverts it
        sv32, sa32 = (G32 * v.float().unsqueeze(-1)).sum(-2), (G32 * a.float().unsqueeze(-1)).sum(-2)
        k2 = (t * t / md[..., 0]).float()                                    # t^2 / m per token
        for N in NTERMS:
            al = [0.0, t]; be = [0.0, 0.0]
            c = [torch.zeros_like(sv32), torch.zeros_like(sv32)]
            for n in range(N - 1):
                den = (n + 2) * (n + 1)
                al.append(-g * t * (n + 1) * al[n + 1] / den)
                be.append(((t * t) if n == 0 else 0.0) / den - g * t * (n + 1) * be[n + 1] / den)
                Mc = (M32 @ c[n].unsqueeze(-1)).squeeze(-1)
                c.append(-(g * t * (n + 1) * c[n + 1] + k2.unsqueeze(-1) * (al[n] * sv32 + be[n] * sa32 + Mc)) / den)
            A, Bs = sum(al), sum(be)
            Ad, Bd = sum(n * x for n, x in enumerate(al)) / t, sum(n * x for n, x in enumerate(be)) / t
            C = sum(c); Cd = sum(n * x for n, x in enumerate(c)) / t
            dx = A * v.float() + Bs * a.float() + (G32 * C.unsqueeze(-2)).sum(-1)
            vn = Ad * v.float() + Bd * a.float() + (G32 * Cd.unsqueeze(-2)).sum(-1)
            self.add(lay, f'r3_dx_err_{N}', (dx.double() - dx_ref).norm(dim=-1) / sx)
            self.add(lay, f'r3_v_err_{N}', (vn.double() - v_ref).norm(dim=-1) / sv)
        self.add(lay, 'wdt_half_top', (lam[..., 0] / md[..., 0]).sqrt() * t)


def _summ(acc):
    out = {}
    for lay, d in sorted(acc.items()):
        out[lay] = {k: {'q': _q(torch.cat([x.flatten() for x in v])),
                        'mean': float(torch.cat([x.flatten() for x in v]).double().mean())} for k, v in d.items()}
    return out


# end-to-end variants
STATE = {'Vprev': None, 'k': 0, 'G': None}


def _dom_gram_eigh(mw, K, r):
    def f(Gd):
        B_ = Gd.shape[:-2]
        d, P = Gd.shape[-2:]
        tk = Gd.detach().double().pow(2).sum(-2).reshape(*B_, K, r).sum(-1)
        order = tk.argsort(-1, descending=True)
        sel = (order[..., :mw].unsqueeze(-1) * r + torch.arange(r, device=Gd.device)).reshape(*B_, mw * r)
        GS = Gd.gather(-1, sel.unsqueeze(-2).expand(*B_, d, mw * r))
        U, S = ORIG['_gram_eigh'](GS)
        pad = P - mw * r
        return (torch.cat([U, U.new_zeros(*B_, d, pad)], -1), torch.cat([S, S.new_zeros(*B_, pad)], -1))
    return f


def _warm_gram_eigh(k):
    def f(Gd):
        dt_in, P = Gd.dtype, Gd.shape[-1]
        Vp = STATE['Vprev']
        if Vp is None or Vp.shape[:-2] != Gd.shape[:-2]:
            # layer 0: the exact solve, and the full eigenbasis of M (zero modes included) for the next layer to start from
            Gdd = Gd.double()
            M = Gdd.transpose(-1, -2) @ Gdd
            STATE['Vprev'] = torch.linalg.eigh(0.5 * (M + M.transpose(-1, -2)))[1].flip(-1)
            return ORIG['_gram_eigh'](Gd)
        Gdd = Gd.double()
        M = Gdd.transpose(-1, -2) @ Gdd
        M = 0.5 * (M + M.transpose(-1, -2))
        scale = M.diagonal(dim1=-2, dim2=-1).amax(-1).clamp(min=1e-300)
        ramp = torch.arange(P, dtype=M.dtype, device=M.device) * (1e-12 / max(P, 1))
        M = M + torch.diag_embed(scale.unsqueeze(-1) * ramp)
        V = Vp
        for _ in range(k):
            V, lam = _oa_refine(M, V)
        STATE['Vprev'] = V
        inv_sqrt = torch.where(lam > 0, lam.clamp(min=1e-300).rsqrt(), torch.zeros_like(lam))
        U = (Gdd @ V) * inv_sqrt.unsqueeze(-2)
        return U.to(dt_in), lam.sqrt().to(dt_in)
    return f


def _keep_modes(nk):
    def f(*a, **kw):
        U, kap = ORIG['lowrank_modes'](*a, **kw)
        U = U.clone(); kap = kap.clone()
        U[..., nk:] = 0.0
        kap[..., nk:] = 0.0
        return U, kap
    return f


def _all_modes(*a, **kw):
    """lowrank_modes with all P modes (no cap); also keeps G for the route-3 flow."""
    STATE['G'] = a[0] if a else kw['G']
    return ORIG['lowrank_modes'](*a, **{**kw, 'max_modes': None})


def _iso_substep(h, v, U, kappa, f_lr, m, gamma, t):
    """The exact damped flow with friction on all of R^d (no O-step): PMX's iso substep with no isotropic spring."""
    return CB.lowrank_iso_damped_substep(h, v, U, kappa, torch.zeros_like(h[..., :1]), f_lr, m, gamma, t)


def _taylor_flow(h, v, U, kappa, f_lr, m, gamma, t, N=20):
    """Route 3: the exact flow over t of x'' = f/m - gamma x' - (G G^T / m) x, x(0) = 0, x'(0) = v, friction on all of
    R^d, by its Taylor series in time carried as T_n = alpha_n v + beta_n a + G c_n (one P x P product per term), in the
    model's dtype. No modes: U and kappa are ignored; G is the (detached) factor lowrank_modes was given."""
    Gd = STATE['G'].detach().to(h.dtype)
    M = Gd.transpose(-1, -2) @ Gd
    g = float(torch.as_tensor(gamma).detach().max())
    a = f_lr / m
    sv, sa = (Gd * v.unsqueeze(-1)).sum(-2), (Gd * a.unsqueeze(-1)).sum(-2)
    k2 = t * t / m
    al, be = [0.0, t], [0.0, 0.0]
    c = [torch.zeros_like(sv), torch.zeros_like(sv)]
    for n in range(N - 1):
        den = (n + 2) * (n + 1)
        al.append(-g * t * (n + 1) * al[n + 1] / den)
        be.append(((t * t) if n == 0 else 0.0) / den - g * t * (n + 1) * be[n + 1] / den)
        Mc = (M @ c[n].unsqueeze(-1)).squeeze(-1)
        c.append(-(g * t * (n + 1) * c[n + 1] + k2 * (al[n] * sv + be[n] * sa + Mc)) / den)
    A_, B_ = sum(al), sum(be)
    Ad, Bd = sum(n * x for n, x in enumerate(al)) / t, sum(n * x for n, x in enumerate(be)) / t
    C = sum(c)
    Cd = sum(n * x for n, x in enumerate(c)) / t
    x = A_ * v + B_ * a + (Gd * C.unsqueeze(-2)).sum(-1)
    vel = Ad * v + Bd * a + (Gd * Cd.unsqueeze(-2)).sum(-1)
    return h + x, vel


def _no_ou(v, gamma, dt, m=None, T=0.0, training=True, noise_eval=False):
    return v


def _dom_x0(mw, K, r):
    inner = _dom_gram_eigh(mw, K, r)

    def f(Gd):
        STATE['k'] += 1
        return ORIG['_gram_eigh'](Gd) if STATE['k'] == 1 else inner(Gd)
    return f


def set_variant(v, K, r):
    for n in ('lowrank_modes', 'lowrank_damped_substep', 'ou_step'):
        rebind(n, ORIG[n])
    CB._gram_eigh = ORIG['_gram_eigh']
    STATE['Vprev'], STATE['k'], STATE['G'] = None, 0, None
    if v == 'm32':
        rebind('lowrank_modes', _all_modes)
    elif v in ('iso32', 'r3'):
        rebind('lowrank_modes', _all_modes)
        rebind('lowrank_damped_substep', _iso_substep if v == 'iso32' else _taylor_flow)
        rebind('ou_step', _no_ou)
    elif v.endswith('x0') and v.startswith('dom'):
        CB._gram_eigh = _dom_x0(int(v[3]), K, r)
    elif v in ('k8', 'k4'):
        rebind('lowrank_modes', _keep_modes(int(v[1:])))
    elif v.startswith('dom'):
        CB._gram_eigh = _dom_gram_eigh(int(v[3:]), K, r)
    elif v.startswith('warm'):
        CB._gram_eigh = _warm_gram_eigh(int(v[4:]))


def _bank_kr(model):
    bank = model.V_theta
    while not hasattr(bank, 'rank') and hasattr(bank, 'bank'):
        bank = bank.bank
    if not hasattr(bank, 'rank'):
        bank = next(m for m in model.V_theta.modules() if hasattr(m, 'rank') and hasattr(m, 'K'))
    return int(bank.K), int(bank.rank)


def gpu_route_timing(model, batch=16, block=512, layer=3, reps=10, _cpu_test=False):
    """GPU time of the part of one layer step that each route replaces, on the session's card (Colab, after Cell 5b,
    before Cell 6; under a minute):

        ER.gpu_route_timing(model)

    One forward pass at batch x block captures, at the given layer, the factor G and the first A substep's h, v, f_L,
    mass, friction and half step. Then, timed with CUDA events (median of reps after a warm-up), forward and backward
    with respect to h, v, f_L and the mass:
      gram_svd   _gram_eigh(G) alone: the Gram matrix, the float64 SVD and U = G V / sigma (the budget's unknown)
      current    lowrank_modes (16 modes) and the two A substeps (the oscillator coefficients included)
      dom3       the same with the 3 strongest wells' 12 x 12 block in place of the 32 x 32 solve
      r3         the two A substeps by the 20-term series (route 3), no solve
    Per layer call and per micro-batch (8 layers). The kick, the O-step and the rest of the step are not included: route
    3 also drops the O-step and the kick's projection, so its saving is if anything understated."""
    dev = next(model.parameters()).device
    assert dev.type == 'cuda' or _cpu_test, 'gpu_route_timing needs the model on a CUDA device'
    K, r = _bank_kr(model)
    vocab = int(getattr(model.cfg, 'vocab_size', 50257))
    states = (torch.get_rng_state(), torch.cuda.get_rng_state_all(), np.random.get_state())
    was_training = model.training
    cap = {'n': -1}

    def modes_hook(*a, **kw):
        cap['n'] += 1
        if cap['n'] == layer:
            cap['G'] = (a[0] if a else kw['G']).detach().clone()
            cap['kw'] = dict(kw)
        return ORIG['lowrank_modes'](*a, **kw)

    def sub_hook(h, v, U, kappa, f_lr, m, gamma, t):
        if cap['n'] == layer and 'h' not in cap:
            cap.update(h=h.detach().clone(), v=v.detach().clone(), f=f_lr.detach().clone(),
                       m=torch.as_tensor(m).detach().clone(), gamma=gamma, t=t)
        return ORIG['lowrank_damped_substep'](h, v, U, kappa, f_lr, m, gamma, t)

    out = {}
    try:
        model.train()
        g = torch.Generator(device='cpu').manual_seed(0)
        x = torch.randint(0, vocab, (batch, block), generator=g).to(dev)
        rebind('lowrank_modes', modes_hook)
        rebind('lowrank_damped_substep', sub_hook)
        with torch.no_grad():
            model(x)
        set_variant('f64', K, r)
        G, gamma, t = cap['G'], cap['gamma'], cap['t']

        def leaves():
            return [cap[k].clone().requires_grad_(True) for k in ('h', 'v', 'f')] + [cap['m'].clone().float().requires_grad_(True)]

        def substeps(sub, U, kap):
            h, v, f, m = leaves()
            h1, v1 = sub(h, v, U, kap, f, m, gamma, t)
            h2, v2 = sub(h1, v1, U, kap, f, m, gamma, t)
            (h2.float().square().mean() + v2.float().square().mean()).backward()

        def run_current():
            U, kap = ORIG['lowrank_modes'](G, **cap['kw'])
            substeps(ORIG['lowrank_damped_substep'], U, kap)

        def run_dom3():
            CB._gram_eigh = _dom_gram_eigh(3, K, r)
            try:
                U, kap = ORIG['lowrank_modes'](G, **cap['kw'])
            finally:
                CB._gram_eigh = ORIG['_gram_eigh']
            substeps(ORIG['lowrank_damped_substep'], U, kap)

        def run_r3():
            STATE['G'] = G
            substeps(_taylor_flow, None, None)

        def run_gram():
            ORIG['_gram_eigh'](G)

        for name, fn in (('gram_svd', run_gram), ('current', run_current), ('dom3', run_dom3), ('r3', run_r3)):
            fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(reps):
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); fn(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) / 1e3)
            out[name] = float(np.median(ts))
        tok = batch * block
        print(f'GPU ROUTE TIMING ({torch.cuda.get_device_name(dev)}; {tok:,} tokens, layer {layer}; median of {reps}):')
        for name in out:
            print(f'   {name:9s} {out[name] * 1e3:8.2f} ms per layer call   {8 * out[name] * 1e3:8.1f} ms per micro-batch (8 layers)')
        print(f'   route 3 against the current solve and substeps: {out["current"] / out["r3"]:.2f} times faster on this part; '
              f'saving {8 * (out["current"] - out["r3"]) * 1e3:.0f} ms per micro-batch')
    finally:
        STATE['G'] = None
        set_variant('f64', K, r)
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        torch.set_rng_state(states[0])
        torch.cuda.set_rng_state_all(states[1])
        np.random.set_state(states[2])
    return out


def routes(out, folder, ckpt):
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    NB = int(next((a[8:] for a in sys.argv[4:] if a.startswith('batches=')), 4))
    VAR = ('f64',) + tuple(next((a[9:] for a in sys.argv[4:] if a.startswith('variants=')),
                                'k8,k4,dom1,dom2,dom3,dom4,warm1,warm2').split(','))
    NODIAG = 'nodiag' in sys.argv[4:]
    argv = list(sys.argv)
    model, g, ckpt = build(out, folder, ckpt)
    sys.argv = argv
    model.eval()
    K, r = _bank_kr(model)
    dt = float(model.cfg.dt)
    print(f'ROUTES  {folder.split("xilive_")[-1][:60]}  ({ckpt}); wells K = {K}, rank {r}, P = {K * r}, '
          f'layer step dt = {dt:g}, mode cap {getattr(model.cfg, "lowrank_max_modes", None)}', flush=True)
    diag = Diag(K, r, dt)

    def modes_hook(*a, **kw):
        U, kap = ORIG['lowrank_modes'](*a, **kw)
        diag.pending = a[0] if a else kw['G']
        return U, kap

    def sub_hook(h, v, U, kappa, f_lr, m, gamma, t):
        if diag.pending is not None:
            G, diag.pending = diag.pending, None
            with torch.no_grad():
                diag.spectrum(G, m, gamma, t, h, v, f_lr)
        return ORIG['lowrank_damped_substep'](h, v, U, kappa, f_lr, m, gamma, t)

    rng = np.random.default_rng(20261009)
    batches = [g['get_batch'](g['val_ids'], 4, 512, rng) for _ in range(NB)]
    nll = {v: [] for v in VAR}; dlog = {v: 0.0 for v in VAR}; bad = {v: 0 for v in VAR}; fail = {v: 0 for v in VAR}
    secs = {v: 0.0 for v in VAR}
    for bi, (xb, yb) in enumerate(batches):
        x, y = torch.from_numpy(xb), torch.from_numpy(yb)
        ref = None
        for v in VAR:
            set_variant(v, K, r)
            if v == 'f64' and not NODIAG:
                rebind('lowrank_modes', modes_hook)
                rebind('lowrank_damped_substep', sub_hook)
                diag.reset()
            t0 = time.perf_counter()
            try:
                with torch.enable_grad():
                    lo = model(x)[0].detach()
            except (RuntimeError, torch.linalg.LinAlgError) as e:
                fail[v] += 1
                print(f'   [{v}] failure: {str(e)[:160]}', flush=True)
                continue
            finally:
                if v == 'f64':
                    rebind('lowrank_damped_substep', ORIG['lowrank_damped_substep'])
                    rebind('lowrank_modes', ORIG['lowrank_modes'])
            secs[v] += time.perf_counter() - t0
            bad[v] += int((~torch.isfinite(lo)).sum())
            ce = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]).float(), y.reshape(-1), reduction='none')
            nll[v].append(ce.reshape(x.shape).mean(1).numpy())
            if v == 'f64':
                ref = lo
            elif ref is not None:
                dlog[v] = max(dlog[v], float((lo - ref).abs().max() / ref.abs().max()))
            del lo
        print(f'   [batch {bi + 1} of {NB} done; layers read {diag.layer}]', flush=True)
    set_variant('f64', K, r)
    S = _summ(diag.acc)
    base = np.concatenate(nll['f64'])
    e2e = {}
    for v in VAR[1:]:
        if not nll[v]:
            e2e[v] = {'failed': fail[v]}
            continue
        dd = np.concatenate(nll[v]) - base[:len(np.concatenate(nll[v]))]
        e2e[v] = {'ppl_change_pct': float(np.expm1(dd.mean()) * 100), 'max_seq_pct': float(np.abs(dd).max() * 100),
                  'logit_rel': dlog[v], 'nonfinite': bad[v], 'failures': fail[v]}
    res = {'folder': folder, 'ckpt': ckpt, 'K': K, 'rank': r, 'dt': dt, 'batches': NB, 'thresholds': THR,
           'nterms': NTERMS, 'quantiles': QS, 'f64_ppl': float(np.exp(base.mean())), 'layers': S, 'end_to_end': e2e}
    name = next((a[5:] for a in sys.argv[4:] if a.startswith('name=')), 'routes_extra' if NODIAG else 'routes')
    (Path(out) / f'{name}.json').write_text(json.dumps(res, indent=1))
    # printed summary
    print(f'f64 perplexity {res["f64_ppl"]:.4f} on {NB} x 4 x 512 tokens (batch seed 20261009)')
    if NODIAG:
        S = {}
    print('(1) stiff modes per token (mean; 99th percentile; max), omega dt above 0.25 / 0.5 / 1 / 2; top omega dt median, p99, max')
    for lay, d in S.items():
        cnt = '  '.join(f'{d[f"n_over_{th}"]["mean"]:.2f};{d[f"n_over_{th}"]["q"][2]:.0f};{d[f"n_over_{th}"]["q"][3]:.0f}' for th in THR)
        w = d['wdt_top']['q']
        print(f'   layer {lay}: {cnt}   top omega dt {w[0]:.3f} {w[2]:.3f} {w[3]:.3f}')
    print('(2) strongest well share of tr(M) median (p10 via mean); rest omega dt p99 and share over 2 after m = 1..4 wells')
    for lay, d in S.items():
        rs = '  '.join(f'm{mw}: {d[f"rest_wdt_dom{mw}"]["q"][2]:.3f} ({d[f"rest_over2_dom{mw}"]["mean"] * 100:.3f}% >2, '
                       f'{d[f"rest_over1_dom{mw}"]["mean"] * 100:.2f}% >1)' for mw in (1, 2, 3, 4))
        print(f'   layer {lay}: share1 median {d["share_1"]["q"][0]:.3f}, share2 median {d["share_2"]["q"][0]:.3f};  {rs}')
    print('(3) warm start: drift of M (median, p99); sin of the largest angle of the top-4 eigenspace (median, p99); '
          'eigenvalue and operator error after 1 and 2 corrections (p99, max)')
    for lay, d in S.items():
        if 'drift_M' not in d:
            continue
        print(f'   layer {lay}: drift {d["drift_M"]["q"][0]:.3g} {d["drift_M"]["q"][2]:.3g}; angle {d["sin_angle_top4"]["q"][0]:.3g} '
              f'{d["sin_angle_top4"]["q"][2]:.3g}; warm1 eig {d["warm1_eig_err"]["q"][2]:.2e} {d["warm1_eig_err"]["q"][3]:.2e} '
              f'op {d["warm1_op_err"]["q"][2]:.2e} {d["warm1_op_err"]["q"][3]:.2e}; warm2 eig {d["warm2_eig_err"]["q"][2]:.2e} '
              f'{d["warm2_eig_err"]["q"][3]:.2e} op {d["warm2_op_err"]["q"][2]:.2e} {d["warm2_op_err"]["q"][3]:.2e}')
    print('(4) Taylor-in-time flow, float32, relative error of the displacement and the velocity (p99, max) at 12/20/30/40 terms')
    for lay, d in S.items():
        s = '  '.join(f'{N}: {d[f"r3_dx_err_{N}"]["q"][2]:.1e}/{d[f"r3_dx_err_{N}"]["q"][3]:.1e} '
                      f'{d[f"r3_v_err_{N}"]["q"][2]:.1e}/{d[f"r3_v_err_{N}"]["q"][3]:.1e}' for N in NTERMS)
        print(f'   layer {lay}: top omega t/2 max {d["wdt_half_top"]["q"][3]:.3f};  {s}')
    print('(5) end to end against the trained solve')
    for v, e in e2e.items():
        if 'failed' in e:
            print(f'   {v:6s} every batch failed ({e["failed"]})')
            continue
        print(f'   {v:6s} perplexity change {e["ppl_change_pct"]:+.5f}% (largest per sequence {e["max_seq_pct"]:.5f}%)  '
              f'logits max rel diff {e["logit_rel"]:.2e}  non-finite {e["nonfinite"]}  failures {e["failures"]}  '
              f'CPU forward {secs[v] / max(secs["f64"], 1e-9):.2f} x f64')


if __name__ == '__main__':
    OUT, FOLDER, MODE = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]     # the harness changes directory
    CKPT = next((a[5:] for a in sys.argv[4:] if a.startswith('ckpt=')), None)
    OUT.mkdir(parents=True, exist_ok=True)
    {'accounting': accounting, 'routes': routes, 'summary': summary}[MODE](OUT, FOLDER, CKPT)
