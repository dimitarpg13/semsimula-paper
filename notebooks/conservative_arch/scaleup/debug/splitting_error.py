#!/usr/bin/env python3
"""The splitting-error test of the series step (route 3): which step lands closer to the layer's own flow, the
current step or the series step? (2026-12-21; companion_notes/productization/route3_design/07_The_CPU_Queue.md,
section 7.1, calls SPL1-SPL3 confirmed by the author on 2026-12-21; results in 08_The_Splitting_Error.md. The same test
on the route-3 twin SR2-NP-L8-r3 is the twin's call R3T3, confirmed by the author on 2026-12-22, file 06, section 6.6.)

    THREADS=6 python3 splitting_error.py OUT_DIR FOLDER [ckpt=<file>] [batches=4] [layers=0,1,2,3,4,5,6,7]
                                          [nref=64,128] [ncur=64] [terms=30] [windows=4] [tokens=512] [chunk=1] [smoke]
    python3 splitting_error.py OUT_DIR - summary          # the readings and the calls again, from the batch files
    THREADS=6 python3 splitting_error.py OUT_DIR FOLDER sweep [layers=...] [nmax=32]  # the convergence order, one window
    python3 splitting_error.py TWIN_DIR - r3t3 BASE_DIR   # R3T3: the twin's series step against SR2-NP-L8's current

FOLDER is a ladder run folder in ~/Downloads (SR2-NP-L8: its best checkpoint unless ckpt= is given), rebuilt from its
tag by code_arm.build (through eigensolve_routes.build), on the OpenWebText validation tokens. The model may have been
trained with either step (lowrank_series_flow off, as SR2-NP-L8, or on, as the twin): both steps are measured either
way, and f32_f64 compares the float32 model with the step it was trained with. The tokens are drawn with a fixed seed
from the validation file, so two models on the same pool are measured on the same tokens.

The equation. At each layer the context xi, the well bank's parameters and the low-rank factor G of V_theta's
curvature (L = G G^T, M = G^T G) are computed once, at the layer's input, and held fixed. Every token then moves under
    h' = v,   v' = -gamma v + f(h) / m
over depth time dt = 1, with f the force the layer's kick evaluates (f_theta + f_phi, from the frozen context). The two
steps split this one field differently. The series step is a symmetric (Strang) splitting of it; the current step is
symmetric in its A sub-steps but not in B and O (its friction step follows the whole kick), so it is first-order
accurate in the coupling of force and friction (the book's cor:gx-order; 08_The_Splitting_Error.md, section 8.3):
    current  A B O A: the 16 stiffest modes of L in the exact damped flow (lowrank_damped_substep, modes from the
             float64 Gram solve), the kick f(h_mid) - P_U f_L(h_mid), the exact friction exp(-gamma dt) on the
             complement of span(U) (the O-step, undone on span(U)), the flow again;
    series   A B A: the whole low-rank force in the exact flow with friction on all of R^d (the Taylor series on the
             factor space, lowrank_series_damped_substep), the kick f(h_mid) - f_L(h_mid), the flow again.
f_L(h) = s_L - G G^T h is the linearisation of V_theta's low-rank part at the layer's input; it is the same in both
steps and in the reference, and since flow and kick always add up to f, the choice of L changes the splitting, not the
equation.

The reference. The same equation in n sub-steps of dt/n by the series step (each a full A B A, the kick at the
sub-step's midpoint, the frozen quantities unchanged), at n = 64 and 128; the current step at n = 64 as the check that
the reference does not favour the scheme it is built from.

Precision. The measurement runs in float64 (a second build of the model, converted with .double()), so that rounding
cannot blur errors of one step; the series uses 30 terms (20 reach float32's floor; 30 against 40 is checked).

Checks before any reading, per layer and batch (in the batch files and the summary):
    val_cur   the rebuilt current step against the model's own layer step (_layer_step_langevin_core, before the
              LayerNorm projection), switch off, same float64 input: should be at float64 rounding;
    val_ser   the rebuilt series step against the model's own step with the switch on (lowrank_series_flow, the same
              number of terms);
    f32_f64   the float32 model's own step (recorded in the forward) against the float64 one: rounding of float32;
    conv      the series step at 30 terms against 40;
    fd64      (smoke only) the force runs in float64: a finite difference at eps 1e-7 agrees with one at 1e-5.

The measures, per layer and token, against the reference at the largest n (h_in, v_in the layer's input):
    e_h = |h_out - h_ref| / |h_ref - h_in|,   e_v = |v_out - v_ref| / |v_ref - v_in|
for the current step (cur), the series step (ser), each as two half steps (cur2, ser2), the reference at the smaller n
against the larger (ref), and the current step at ncur sub-steps against the series step at the same n (c_vs_s).

The calls (07_The_CPU_Queue.md, 7.1), judged per layer on the medians over tokens, for e_h and e_v alike:
    SPL1  median e(ref) and median e(c_vs_s) below a tenth of min(median e(cur), median e(ser));
    SPL2  median e(cur2) / median e(cur) and median e(ser2) / median e(ser) between 1/6 and 1/3;
    SPL3  median e(ser) below median e(cur).
The summary also gives, per step, the geometric mean over the layers of the per-layer median e_h and e_v (geo_mean).

r3t3 (the twin's call R3T3). Hit if the geometric means of the twin's series step (TWIN_DIR, a run of this script on
the twin's best checkpoint) are both at least 10% below those of SR2-NP-L8's current step (BASE_DIR, the run of
2026-12-21: 0.0998 for e_h, 0.5858 for e_v): twin <= 0.9 x base, for e_h and e_v. Written to TWIN_DIR/r3t3.json.

sweep (the regime behind SPL2). On the first window of the first batch, per layer, both steps and two symmetric orders of
the current step, with its single force evaluation: sym, the kick split around the friction step (A, half kick, O, half
kick, A), and pal, the friction split around the kick (A, half O, kick, half O, A: the book's palindrome
eq:gx-palindrome, experiment SR1), at n = 1, 2, 4, ..., nmax
sub-steps against the reference at the largest n of the run (128): the median e_h and e_v at each n and the factor from
n to 2n. A third-order local error gives a factor of 1/4 once n is in the asymptotic regime; a factor near 1/8 or below
says terms of higher order still dominate at that step. Written to sweep.json.

Cost. Per layer and batch about 265 force evaluations (1 + 1 + 2 + 2 + 64 + 128 + 64, the two model steps and the
convergence check). One batch of 4 windows of 512 tokens at a time, measured chunk windows at a time (float64 G alone
is 100 MB a window); one file per batch (batch<i>.npz), so a run that stops resumes at the next batch. smoke = 1 window of 64 tokens, layers 0 and 7, n = 8 and 16, plus the fd64 check,
written into OUT_DIR/smoke.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
if str(DBG) not in sys.path:
    sys.path.insert(0, str(DBG))
import eigensolve_routes as ER          # noqa: E402  (puts parf/ on sys.path; build() rebuilds a ladder run)
import cfc_baoab as CB                  # noqa: E402

QS = (0.5, 0.9, 0.99, 1.0)
KEYS = ('cur', 'ser', 'cur2', 'ser2', 'ref', 'c_vs_s')


def opt(name, default, conv=str):
    for a in sys.argv[3:]:
        if a.startswith(name + '='):
            return conv(a[len(name) + 1:])
    return default


def ints(s):
    return [int(x) for x in str(s).split(',') if x != '']


def as64(x):
    return x.to(torch.float64) if torch.is_tensor(x) and x.is_floating_point() else x


class Capture:
    """Record the inputs of the layer step's core at every layer, and the model's own output before the LayerNorm
    projection, during the model's own forward pass."""

    def __init__(self, model):
        self.model, self.rec = model, {}

    def __enter__(self):
        m, rec = self.model, self.rec
        self.had = '_layer_step_langevin_core' in m.__dict__
        self.prev = m.__dict__.get('_layer_step_langevin_core')
        orig = m._layer_step_langevin_core

        def core(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank):
            hn, hpo = orig(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, {'project': False},
                           use_cfc, use_lowrank)
            rec[int(layer_idx)] = dict(
                h=h.detach().clone(), h_prev=h_prev.detach().clone(),
                m_b=m_b.detach().clone() if torch.is_tensor(m_b) else m_b,
                gamma=gamma.detach().clone() if torch.is_tensor(gamma) else gamma,
                dt=float(dt), xis=xis.detach().clone(), no_flow_ctx=flow_ctx is None,
                use_cfc=bool(use_cfc), use_lowrank=bool(use_lowrank),
                out_h=hn.detach().clone(), out_v=CB.decode_velocity(hn.detach(), hpo.detach(), float(dt)))
            return orig(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank)

        m._layer_step_langevin_core = core
        return self

    def __exit__(self, *a):
        if self.had:
            self.model._layer_step_langevin_core = self.prev
        else:
            del self.model._layer_step_langevin_core


class Layer:
    """One layer of the float64 model, frozen at a recorded input: the force at any state, and the two steps."""

    def __init__(self, m64, rec, layer, n_terms):
        cfg = m64.cfg
        assert rec['use_lowrank'] and not rec['use_cfc'] and rec['no_flow_ctx'], 'expects the SR2 low-rank step'
        for k in ('first_order_overdamped', 'poisson_wells_exact'):
            assert not getattr(cfg, k, False), k
        self.trained_series = bool(getattr(cfg, 'lowrank_series_flow', False))   # the step the model was trained with
        assert getattr(cfg, 'lowrank_damped_flow', False), 'expects SR2 (lowrank_damped_flow)'
        assert getattr(cfg, 'stiff_mode_damping_ratio', None) is None and getattr(m64, 'damping_head', None) is None
        assert not getattr(cfg, 'langevin_T', 0.0)
        self.m, self.layer, self.nt = m64, int(layer), int(n_terms)
        self.h, self.hp = as64(rec['h']), as64(rec['h_prev'])
        self.mass, self.gamma, self.dt = as64(rec['m_b']), as64(rec['gamma']), rec['dt']
        self.gam = float(cfg.fixed_gamma)
        g_rec = float(self.gamma) if not torch.is_tensor(self.gamma) or self.gamma.numel() == 1 else None
        assert g_rec is None or abs(g_rec - self.gam) < 1e-6, (g_rec, self.gam)
        if torch.is_tensor(self.gamma):          # the recorded float32 gamma is 0.1 + 1.5e-9: one gamma for all steps
            self.gamma = torch.full_like(self.gamma, self.gam)
        self.xis = as64(rec['xis'])
        self.v = CB.decode_velocity(self.h, self.hp, self.dt)
        self.clamp = getattr(cfg, 'force_clamp_max', None)
        self.nforce = 0
        self.route()
        with torch.enable_grad():
            vt = m64.V_theta
            self.comps = vt.context_components(self.xis) if hasattr(vt, 'context_components') else None
            _, _, G, Gmu = vt.harmonic_terms_lowrank(self.xis, self.h.clone().requires_grad_(True), comps=self.comps)
        self.G, self.Gmu = G.detach(), Gmu.detach()
        self.sL = CB.lift_modes(self.G, self.Gmu)
        self.U, self.kap = CB.lowrank_modes(
            self.G, max_modes=getattr(cfg, 'lowrank_max_modes', None), niter=getattr(cfg, 'lowrank_niter', 2),
            oversample=getattr(cfg, 'lowrank_oversample', 4), driver=getattr(cfg, 'lowrank_driver', 'svd'))
        self.M = self.G.transpose(-1, -2) @ self.G

    def route(self):
        """The depth-conditioned bank reads its layer from V_theta (install_aniso_depth_routing sets it in the
        model's forward); set it here, before anything of this layer is computed."""
        vt = self.m.V_theta
        if hasattr(vt, 'set_active_layer'):
            vt.set_active_layer(self.layer)

    def fL(self, x):
        return self.sL - self.m._lowrank_matvec(self.G, x)

    def force(self, x):
        self.route()
        with torch.enable_grad():
            xx = x.detach().clone().requires_grad_(True)
            ft, fp = self.m._layer_forces(xx, self.xis, self.layer, split=True, vtheta_comps=self.comps)
        self.nforce += 1
        return (ft + fp).detach()

    def _clamp(self, f):
        return f if self.clamp is None else f.clamp(-self.clamp, self.clamp)

    def current(self, x, v, tau):
        half, U, k, m = 0.5 * tau, self.U, self.kap, self.mass
        x1, v1 = CB.lowrank_damped_substep(x, v, U, k, self.fL(x), m, self.gamma, half)
        fk = self._clamp(self.force(x1) - CB.lift_modes(U, CB.proj_modes(U, self.fL(x1))))
        v1 = v1 + (tau / m) * fk
        vpre = v1
        v1 = CB.ou_step(v1, self.gamma, tau, m=m, T=0.0, training=False)
        v1 = v1 + CB.lift_modes(U, CB.proj_modes(U, vpre - v1))
        return CB.lowrank_damped_substep(x1, v1, U, k, self.fL(x1), m, self.gamma, half)

    def current_sym(self, x, v, tau):
        """The current step with the kick split around the friction (A, half kick, O, half kick, A; the same single
        force evaluation): symmetric off span(U) as well. Not the model's step; the sweep's check of the asymmetry."""
        half, U, k, m = 0.5 * tau, self.U, self.kap, self.mass
        x1, v1 = CB.lowrank_damped_substep(x, v, U, k, self.fL(x), m, self.gamma, half)
        fk = self._clamp(self.force(x1) - CB.lift_modes(U, CB.proj_modes(U, self.fL(x1))))
        v1 = v1 + (half / m) * fk
        vpre = v1
        v1 = CB.ou_step(v1, self.gamma, tau, m=m, T=0.0, training=False)
        v1 = v1 + CB.lift_modes(U, CB.proj_modes(U, vpre - v1))
        v1 = v1 + (half / m) * fk
        return CB.lowrank_damped_substep(x1, v1, U, k, self.fL(x1), m, self.gamma, half)

    def _o_off_span(self, v, tau):
        """The O-step over tau on the complement of span(U) (its friction undone on span(U), as in the model)."""
        U = self.U
        w = CB.ou_step(v, self.gamma, tau, m=self.mass, T=0.0, training=False)
        return w + CB.lift_modes(U, CB.proj_modes(U, v - w))

    def current_pal(self, x, v, tau):
        """The current step in the book's palindromic order (eq:gx-palindrome, SR1): A, O over tau/2, the kick, O over
        tau/2, A; the same single force evaluation. Not the model's step; the sweep's check of the asymmetry."""
        half, U, k, m = 0.5 * tau, self.U, self.kap, self.mass
        x1, v1 = CB.lowrank_damped_substep(x, v, U, k, self.fL(x), m, self.gamma, half)
        fk = self._clamp(self.force(x1) - CB.lift_modes(U, CB.proj_modes(U, self.fL(x1))))
        v1 = self._o_off_span(v1, half)
        v1 = v1 + (tau / m) * fk
        v1 = self._o_off_span(v1, half)
        return CB.lowrank_damped_substep(x1, v1, U, k, self.fL(x1), m, self.gamma, half)

    def series(self, x, v, tau, n_terms=None):
        nt, half, m = int(n_terms or self.nt), 0.5 * tau, self.mass
        x1, v1 = CB.lowrank_series_damped_substep(x, v, self.G, self.fL(x), m, self.gam, half,
                                                  n_terms=nt, pieces=1, M=self.M)
        fk = self._clamp(self.force(x1) - self.fL(x1))
        v1 = v1 + (tau / m) * fk
        return CB.lowrank_series_damped_substep(x1, v1, self.G, self.fL(x1), m, self.gam, half,
                                                n_terms=nt, pieces=1, M=self.M)

    def run(self, step, n):
        x, v, tau = self.h, self.v, self.dt / n
        for _ in range(n):
            x, v = step(x, v, tau)
        return x, v

    def model_step(self, series):
        """The model's own layer step on the same float64 input, before the LayerNorm projection."""
        cfg = self.m.cfg
        keep = (getattr(cfg, 'lowrank_series_flow', False), getattr(cfg, 'lowrank_series_terms', 20),
                getattr(cfg, 'lowrank_series_pieces', 1))
        try:
            cfg.lowrank_series_flow, cfg.lowrank_series_terms, cfg.lowrank_series_pieces = bool(series), self.nt, 1
            self.route()
            with torch.enable_grad():
                hn, hpo = self.m._layer_step_langevin_core(
                    self.h.clone(), self.hp.clone(), self.mass, self.gamma, self.dt, self.layer, self.xis, self.comps,
                    {'project': False}, False, True)
        finally:
            cfg.lowrank_series_flow, cfg.lowrank_series_terms, cfg.lowrank_series_pieces = keep
        self.nforce += 1
        hn = hn.detach()
        return hn, CB.decode_velocity(hn, hpo.detach(), self.dt)

    def omega_tau(self):
        """Per token, the largest omega tau of L over the half step, omega = sqrt(lambda / m)."""
        lam = torch.linalg.eigvalsh(0.5 * (self.M + self.M.transpose(-1, -2))).clamp(min=0.0)[..., -1]
        m = self.mass.squeeze(-1) if torch.is_tensor(self.mass) and self.mass.dim() == lam.dim() + 1 else self.mass
        return (torch.sqrt(lam / m) * 0.5 * self.dt).flatten()


def window(rec, a, b, n):
    """The recorded inputs of windows a..b-1 of a batch of n (tensors with the batch in front; the rest as they are)."""
    return {k: (x[a:b] if torch.is_tensor(x) and x.dim() >= 1 and x.shape[0] == n and n > 1 else x)
            for k, x in rec.items()}


def rel(out, ref, h0, v0):
    """Per token: e_h = |h - h_ref| / |h_ref - h0|, e_v = |v - v_ref| / |v_ref - v0|."""
    (x, v), (xr, vr) = out, ref
    eh = (x - xr).norm(dim=-1) / (xr - h0).norm(dim=-1)
    ev = (v - vr).norm(dim=-1) / (vr - v0).norm(dim=-1)
    return eh.flatten().numpy(), ev.flatten().numpy()


def maxrel(a, b, h0):
    """Largest over tokens of |a - b| / |b - h0| (a difference of two outputs, relative to the move)."""
    return float(((a - b).norm(dim=-1) / (b - h0).norm(dim=-1)).max())


def fd_check(L):
    """The force runs in float64: finite differences at eps 1e-5 and 1e-7 agree (in float32 the second is noise)."""
    g = torch.Generator().manual_seed(0)
    d = torch.randn(L.h.shape, generator=g, dtype=torch.float64)
    d = d / d.norm(dim=-1, keepdim=True)
    f0 = L.force(L.h)
    j5 = (L.force(L.h + 1e-5 * d) - f0) / 1e-5
    j7 = (L.force(L.h + 1e-7 * d) - f0) / 1e-7
    return float((j5 - j7).norm() / j5.norm())


def measure(L, nref, ncur, rec, conv=True):
    h0, v0 = L.h, L.v
    t0 = time.perf_counter()
    one_c, one_s = L.current(h0, v0, L.dt), L.series(h0, v0, L.dt)
    two_c, two_s = L.run(L.current, 2), L.run(L.series, 2)
    refs = {n: L.run(L.series, n) for n in sorted(nref)}
    cur_n = L.run(L.current, ncur)
    ref = refs[max(nref)]
    out = {}
    for k, o in (('cur', one_c), ('ser', one_s), ('cur2', two_c), ('ser2', two_s), ('ref', refs[min(nref)])):
        out[k + '_h'], out[k + '_v'] = rel(o, ref, h0, v0)
    out['c_vs_s_h'], out['c_vs_s_v'] = rel(cur_n, refs[ncur] if ncur in refs else L.run(L.series, ncur), h0, v0)
    out['omega_tau'] = L.omega_tau().numpy()
    mc, ms = L.model_step(False), L.model_step(True)
    val = {'val_cur': max(maxrel(one_c[0], mc[0], h0), maxrel(one_c[1], mc[1], v0)),
           'val_ser': max(maxrel(one_s[0], ms[0], h0), maxrel(one_s[1], ms[1], v0))}
    mt = ms if L.trained_series else mc                 # the float32 model ran the step it was trained with
    val['f32_f64'] = max(maxrel(as64(rec['out_h']), mt[0], h0), maxrel(as64(rec['out_v']), mt[1], v0))
    if conv:
        s40 = L.series(h0, v0, L.dt, n_terms=40)
        val['conv'] = max(maxrel(one_s[0], s40[0], h0), maxrel(one_s[1], s40[1], v0))
    val['seconds'] = time.perf_counter() - t0
    val['forces'] = L.nforce
    return out, val


def sweep(m64, rec, layers, nt, nmax, nref, out_dir):
    res = {}
    ns = [2 ** k for k in range(int(np.log2(nmax)) + 1)]
    for lay in layers:
        L = Layer(m64, window(rec[lay], 0, 1, rec[lay]['h'].shape[0]), lay, nt)
        t0 = time.perf_counter()
        ref = L.run(L.series, nref)
        r = {}
        keys = ('cur', 'ser', 'sym', 'pal')
        for key, step in zip(keys, (L.current, L.series, L.current_sym, L.current_pal)):
            for n in ns:
                eh, ev = rel(L.run(step, n), ref, L.h, L.v)
                r[f'{key}_{n}'] = [float(np.median(eh)), float(np.median(ev)), float(np.quantile(eh, 0.9)),
                                   float(np.quantile(ev, 0.9))]
        res[lay] = r
        line = []
        for key in keys:
            fh = [r[f'{key}_{2 * n}'][0] / r[f'{key}_{n}'][0] for n in ns[:-1]]
            fv = [r[f'{key}_{2 * n}'][1] / r[f'{key}_{n}'][1] for n in ns[:-1]]
            line.append(f'{key}: median e_h ' + ' '.join(f'{r[f"{key}_{n}"][0]:.3e}' for n in ns)
                        + '; factor n -> 2n: e_h ' + ' '.join(f'{x:.3f}' for x in fh)
                        + ' | e_v ' + ' '.join(f'{x:.3f}' for x in fv))
        print(f'   layer {lay} ({time.perf_counter() - t0:.0f} s), n = {ns}\n      ' + '\n      '.join(line), flush=True)
        del L
    (Path(out_dir) / 'sweep.json').write_text(json.dumps({'n': ns, 'nref': nref, 'layers': res}, indent=1))


def summarize(out_dir, quiet=False):
    files = sorted(Path(out_dir).glob('batch*.npz'), key=lambda p: int(p.stem[5:]))
    if not files:
        print('no batch files')
        return None
    data, vals = {}, {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k == 'val':
                for lay, d in z['val'].item().items():
                    for kk, vv in d.items():
                        vals.setdefault(lay, {}).setdefault(kk, []).append(vv)
                continue
            lay, name = k.split('/', 1)
            data.setdefault(int(lay), {}).setdefault(name, []).append(z[k])
    res = {'batches': len(files), 'layers': {}}
    for lay in sorted(data):
        d = {k: np.concatenate(v) for k, v in data[lay].items()}
        q = {k: [float(np.quantile(v, p)) for p in QS] for k, v in d.items()}
        med = {k: q[k][0] for k in q}
        r = {'tokens': int(d['cur_h'].size), 'quantiles': q}
        for e in ('h', 'v'):
            ratio = d[f'ser_{e}'] / d[f'cur_{e}']
            r[f'ratio_ser_cur_{e}_median'] = float(np.median(ratio))
            r[f'share_ser_closer_{e}'] = float((ratio < 1).mean())
            r[f'order_cur_{e}'] = med[f'cur2_{e}'] / med[f'cur_{e}']
            r[f'order_ser_{e}'] = med[f'ser2_{e}'] / med[f'ser_{e}']
            thr = 0.1 * min(med[f'cur_{e}'], med[f'ser_{e}'])
            r[f'spl1_{e}'] = bool(med[f'ref_{e}'] < thr and med[f'c_vs_s_{e}'] < thr)
            r[f'spl2_{e}'] = bool(1 / 6 <= r[f'order_cur_{e}'] <= 1 / 3 and 1 / 6 <= r[f'order_ser_{e}'] <= 1 / 3)
            r[f'spl3_{e}'] = bool(med[f'ser_{e}'] < med[f'cur_{e}'])
        for c in ('spl1', 'spl2', 'spl3'):
            r[c] = r[c + '_h'] and r[c + '_v']
        r['checks'] = {k: float(np.max(v)) for k, v in vals.get(lay, {}).items() if k not in ('seconds', 'forces')}
        r['seconds'] = float(np.sum(vals.get(lay, {}).get('seconds', [0.0])))
        res['layers'][lay] = r
    for c in ('spl1', 'spl2', 'spl3'):
        res[c.upper()] = all(r[c] for r in res['layers'].values())
    res['geo_mean'] = {f'{s}_{e}': float(np.exp(np.mean([np.log(r['quantiles'][f'{s}_{e}'][0])
                                                         for r in res['layers'].values()])))
                       for s in ('cur', 'ser') for e in ('h', 'v')}
    (Path(out_dir) / 'splitting_error.json').write_text(json.dumps(res, indent=1))
    if quiet:
        return res
    print(f'\nSPLITTING ERROR on {res["batches"]} batch(es); per layer, over tokens: median, p90, p99, max')
    for lay, r in res['layers'].items():
        q = r['quantiles']
        print(f' layer {lay}  ({r["tokens"]} tokens; omega tau max {q["omega_tau"][3]:.3f}, median {q["omega_tau"][0]:.3f})')
        for e in ('h', 'v'):
            for k in ('cur', 'ser', 'cur2', 'ser2', 'ref', 'c_vs_s'):
                v = q[f'{k}_{e}']
                print(f'    e_{e} {k:7s} {v[0]:.3e} {v[1]:.3e} {v[2]:.3e} {v[3]:.3e}')
            print(f'    e_{e} series/current per token: median {r[f"ratio_ser_cur_{e}_median"]:.3f}, '
                  f'series closer on {r[f"share_ser_closer_{e}"] * 100:.1f}% of tokens; '
                  f'half-step factor current {r[f"order_cur_{e}"]:.3f}, series {r[f"order_ser_{e}"]:.3f}')
        ck = ', '.join(f'{k} {v:.1e}' for k, v in r['checks'].items())
        print(f'    checks (largest): {ck};  {r["seconds"]:.0f} s')
        print(f'    SPL1 {"hit" if r["spl1"] else "MISS"} (h {r["spl1_h"]}, v {r["spl1_v"]})   '
              f'SPL2 {"hit" if r["spl2"] else "MISS"} (h {r["spl2_h"]}, v {r["spl2_v"]})   '
              f'SPL3 {"hit" if r["spl3"] else "MISS"} (h {r["spl3_h"]}, v {r["spl3_v"]})')
    print(f'\nCALLS over all layers: SPL1 {"HIT" if res["SPL1"] else "MISS"}, SPL2 {"HIT" if res["SPL2"] else "MISS"}, '
          f'SPL3 {"HIT" if res["SPL3"] else "MISS"}')
    gm = res['geo_mean']
    print(f'geometric mean over layers of the median: current e_h {gm["cur_h"]:.4f}, e_v {gm["cur_v"]:.4f}; '
          f'series e_h {gm["ser_h"]:.4f}, e_v {gm["ser_v"]:.4f}')
    return res


def r3t3(twin_dir, base_dir, margin=0.9):
    """R3T3: the twin's series step against SR2-NP-L8's current step, each on its own trained weights."""
    tw, ba = (summarize(d, quiet=True) for d in (twin_dir, base_dir))
    assert tw and ba, 'both runs need their batch files'
    assert sorted(tw['layers']) == sorted(ba['layers']), 'the two runs must cover the same layers'
    res = {'twin': Path(twin_dir).name, 'base': Path(base_dir).name, 'margin': margin}   # folder names: no local paths
    for e in ('h', 'v'):
        t, b = tw['geo_mean'][f'ser_{e}'], ba['geo_mean'][f'cur_{e}']
        res[f'twin_ser_{e}'], res[f'base_cur_{e}'], res[f'ratio_{e}'] = t, b, t / b
        res[f'hit_{e}'] = bool(t <= margin * b)
    res['R3T3'] = res['hit_h'] and res['hit_v']
    (Path(twin_dir) / 'r3t3.json').write_text(json.dumps(res, indent=1))
    print(f'R3T3: twin series over SR2-NP-L8 current, geometric mean over layers of the median: '
          f'e_h {res["ratio_h"]:.3f} ({res["twin_ser_h"]:.4f} / {res["base_cur_h"]:.4f}), '
          f'e_v {res["ratio_v"]:.3f} ({res["twin_ser_v"]:.4f} / {res["base_cur_v"]:.4f}); '
          f'hit needs both <= {margin}: {"HIT" if res["R3T3"] else "MISS"}')
    return res


def main():
    out_dir = Path(sys.argv[1]).resolve()
    folder = sys.argv[2]
    if len(sys.argv) > 4 and sys.argv[3] == 'r3t3':
        r3t3(out_dir, Path(sys.argv[4]).resolve())
        return
    if folder == '-' or (len(sys.argv) > 3 and sys.argv[3] == 'summary'):
        summarize(out_dir)
        return
    smoke = 'smoke' in sys.argv[3:]
    ckpt = opt('ckpt', None)
    nb = opt('batches', 1 if smoke else 4, int)
    layers = ints(opt('layers', '0,7' if smoke else '0,1,2,3,4,5,6,7'))
    nref = ints(opt('nref', '8,16' if smoke else '64,128'))
    ncur = opt('ncur', 8 if smoke else 64, int)
    nt = opt('terms', 30, int)
    win = opt('windows', 1 if smoke else 4, int)
    tok = opt('tokens', 64 if smoke else 512, int)
    chunk = opt('chunk', 1, int)
    if smoke:                            # never a batch file of the run itself
        out_dir = out_dir / 'smoke'
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = list(sys.argv)
    m32, g, ck = ER.build(out_dir, folder, ckpt)
    sys.argv = list(argv)
    m64, _, _ = ER.build(out_dir, folder, ckpt)
    sys.argv = list(argv)
    m64.double()
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))      # after the builds, which set their own
    m32.eval()
    m64.eval()
    cfg = m64.cfg
    print(f'SPLITTING ERROR  {folder.split("xilive_")[-1][:70]}  ({ck})\n'
          f'   dt {cfg.dt}, gamma {cfg.fixed_gamma}, mode cap {getattr(cfg, "lowrank_max_modes", None)}, driver '
          f'{getattr(cfg, "lowrank_driver", "svd")}, force clamp {getattr(cfg, "force_clamp_max", None)}, '
          f'layers {layers}, batches {nb} x {win} x {tok} tokens, reference n {nref}, current at n {ncur}, '
          f'series terms {nt}, threads {torch.get_num_threads()}; trained with the '
          f'{"series" if getattr(cfg, "lowrank_series_flow", False) else "current"} step', flush=True)
    rng = np.random.default_rng(20261009)
    batches = [g['get_batch'](g['val_ids'], win, tok, rng) for _ in range(nb)]
    if 'sweep' in sys.argv[3:]:
        xb, _ = batches[0]
        with Capture(m32) as cap, torch.enable_grad():
            m32(torch.from_numpy(xb))
        sweep(m64, cap.rec, layers, nt, opt('nmax', 32, int), max(nref), out_dir)
        return
    for bi, (xb, _) in enumerate(batches):
        f = out_dir / f'batch{bi}.npz'
        if f.exists():
            print(f'   batch {bi}: done earlier ({f.name})', flush=True)
            continue
        t0 = time.perf_counter()
        with Capture(m32) as cap, torch.enable_grad():
            m32(torch.from_numpy(xb))
        rec = cap.rec
        missing = [lay for lay in layers if lay not in rec]
        assert not missing, f'layers not recorded: {missing}'
        arrays, val = {}, {}
        for lay in layers:
            outs, v = {}, {}
            for w0 in range(0, win, chunk):
                L = Layer(m64, window(rec[lay], w0, w0 + chunk, win), lay, nt)
                o, vw = measure(L, nref, ncur, window(rec[lay], w0, w0 + chunk, win))
                if smoke and lay == layers[0] and w0 == 0:
                    vw['fd64'] = fd_check(L)
                for k, a in o.items():
                    outs.setdefault(k, []).append(a)
                for k, x in vw.items():
                    v[k] = v.get(k, 0.0) + x if k in ('seconds', 'forces') else max(v.get(k, 0.0), x)
                del L
            for k, a in outs.items():
                arrays[f'{lay}/{k}'] = np.concatenate(a)
            val[lay] = v
            print(f'   batch {bi} layer {lay}: cur e_h median {np.median(arrays[f"{lay}/cur_h"]):.3e}, '
                  f'ser {np.median(arrays[f"{lay}/ser_h"]):.3e}; checks '
                  + ', '.join(f'{k} {x:.1e}' for k, x in v.items() if k not in ('seconds', 'forces'))
                  + f'; {int(v["forces"])} forces in {v["seconds"]:.0f} s', flush=True)
        np.savez(f, val=np.array(val, dtype=object), **arrays)
        print(f'   batch {bi} written in {time.perf_counter() - t0:.0f} s', flush=True)
    summarize(out_dir)


if __name__ == '__main__':
    main()
