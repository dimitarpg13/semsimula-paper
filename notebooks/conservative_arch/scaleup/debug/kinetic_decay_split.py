"""Where a trained SR2 model's kinetic energy goes at each layer step: friction, the forces, the projection (2026-12-12).

    THREADS=6 python3 kinetic_decay_split.py OUT_DIR FOLDER [ckpt=<file>] [name=<name>] [windows=8] [chunk=2] [nquad=16]
    python3 kinetic_decay_split.py OUT_DIR splm-profile=<original SPLM checkpoint>   (the earlier study's model; see
                                                                                      splm_profile)

Why. The book (section 18, par:learned-gamma-diagnostic) quotes an earlier study of the original SPLM: the
per-layer kinetic energy decays far more slowly than the damping parameter implies (an effective damping of about
0.13 against 0.93), read as the per-step LayerNorm "absorbing about 85% of the intended dissipation". The passage is
red: the projection never acts on the velocity, and a decay rate read from the forward pass also carries the work the
forces do. This reading splits the decay, on the trained Gen 3 models, into its three possible causes.

What is read. FOLDER is a ladder run folder in ~/Downloads, built by code_arm.build (eigensolve_routes.build); the
tokens are `windows` windows of 512 from the OpenWebText validation split (batch seed 20261009), the windows of
no_layernorm_check.py, scored in eval mode without gradients. The integrator must be SR2's: 'baoab_cfc_lowrank' with
the damped flow on span(U) on every layer, scalar friction gamma, T = 0, no exact wells, no series flow.

Definitions, per layer step l and per token, with m the token's mass and dt the layer step:
  v            the velocity the integrator carries, decoded from (h, h_prev) as (h - h_prev) / dt;
  T = m |v|^2 / 2, T_in before the step, T_out after it (T_out of layer l is T_in of layer l + 1);
  the step     A (dt/2), B, O, A (dt/2): A is the exact damped flow of the frozen low-rank spring on span(U)
               (friction inside it) and free drift on the complement; B the kick (every force A does not carry);
               O the exact friction exp(-gamma dt) on the complement; then the projection of the position.
  D, friction  the energy friction removes along the step's actual path: inside each A substep
               D_A = integral of gamma m |w(s)|^2 ds, w(s) the mode velocities of the closed-form flow
               (cfc_baoab.damped_mode_coefficients, float64, Simpson on `nquad` intervals); in O,
               D_O = T(v after B) - T(v after O), both on the complement.
  W, forces    the work the forces do: in each A substep W_A = integral of m w(s).(a - w0^2 x(s)) ds (the spring and
               the constant part of the low-rank force); in B, W_B = T(v after B) - T(v before B).
  so that      T_out - T_in = W - D exactly; the projection changes the position only, so it adds nothing here
               (checked: T from the step's own output equals T of the last A substep's velocity).
  displacement Delta = h_out - h_in, the step as a trajectory shows it, and Delta_pre = h_pre - h_in before the
               projection; T_D = m |Delta|^2 / (2 dt^2). The projection removes R = h_pre - h_out; its radial share
               is (R.u)^2 / |R|^2, u the unit centred pre-projection state. T_D,pre - T_D is the displacement energy
               the projection's removal takes away.
  T-ratio      r_l = mean T_out(l) / mean T_out(l - 1), l = 1..L-1, as the earlier study read it (its T_list);
               friction alone would give exp(-2 gamma dt) at every layer. The earlier study's effective damping is
               -ln(median r); the one this integrator's friction implies is -ln(median r) / (2 dt).

Checks: the trained loss equals the earlier readings' on the same windows (no_layernorm_check.py); the velocity the
first A substep receives is the decoded one; the closed-form velocity at the end of each A substep equals the
substep's own; T_out - T_in = W - D per token to the quadrature's accuracy; the projection leaves T unchanged.
Written to OUT_DIR/kinetic_decay_<name>.json.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
sys.path.insert(0, str(DBG.parent))
import eigensolve_routes as ER                     # noqa: E402  (build)
from layer_substeps_check import nll               # noqa: E402


def simpson(n):
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    return w / (3.0 * n)


def splm_profile(out_dir, path):
    """The earlier study's model (the original SPLM, colab_kinetic_rate_regularisation.ipynb): its step is
    v <- (v + dt f / m) / (1 + gamma dt), h <- LN(h + dt v), so the friction is one scalar factor applied after the
    kick and the projection moves the position only. The checkpoint stores the per-layer mean kinetic energy the
    earlier reading used (kin_profiles[-1]['T_list'], the last training snapshot), and from it the split is exact:
    T_kick(l) = T(l) (1 + gamma dt)^2, W(l) = T_kick(l) - T(l - 1), D(l) = T_kick(l) - T(l)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    gam = float(torch.nn.functional.softplus(ck['model_state_dict']['raw_gamma'].double()).reshape(-1)[0])
    dt, prof = float(ck['config']['dt']), ck['kin_profiles'][-1]
    Tl, f = prof['T_list'], (1.0 + gam * dt) ** 2
    rows = []
    for lay in range(1, len(Tl)):
        Tk = Tl[lay] * f
        rows.append({'layer': lay, 'T_in': Tl[lay - 1], 'T_out': Tl[lay], 'ratio': Tl[lay] / Tl[lay - 1],
                     'W_share': (Tk - Tl[lay - 1]) / Tl[lay - 1], 'D_share': (Tk - Tl[lay]) / Tl[lay - 1],
                     'W_over_D': (Tk - Tl[lay - 1]) / (Tk - Tl[lay])})
    med = float(np.median([r['ratio'] for r in rows]))
    sw = sum(r['W_share'] * r['T_in'] for r in rows) / sum(r['D_share'] * r['T_in'] for r in rows)
    res = {'checkpoint': Path(path).name, 'use_layernorm': ck.get('use_layernorm'), 'kin_lambda': ck.get('kin_lambda'),
           'gamma_learned': gam, 'dt': dt, 'L': ck['config']['L'], 'step': prof['step'], 'T_list': Tl,
           'friction_alone_ratio': 1.0 / f, 'exp_minus_gamma': math.exp(-gam), 'layers': rows, 'median_ratio': med,
           'gamma_emp_earlier_convention': -math.log(med), 'earlier_absorbed_share': 1 + math.log(med) / gam,
           'friction_cancelled_share': 1 + math.log(med) / math.log(f), 'W_over_D_all': sw}
    print(f'{res["checkpoint"]}: gamma {gam:.4f}  dt {dt:g}  L {res["L"]}  step {res["step"]}  friction alone '
          f'{1 / f:.4f} (e^-gamma {math.exp(-gam):.4f})', flush=True)
    for r in rows:
        print(f'  layer {r["layer"]}: T {r["T_in"]:.4f} -> {r["T_out"]:.4f}  ratio {r["ratio"]:.3f}  '
              f'W/T_in {r["W_share"]:.3f}  D/T_in {r["D_share"]:.3f}  W/D {r["W_over_D"]:.3f}', flush=True)
    print(f'median ratio {med:.4f}  -ln(median) {-math.log(med):.4f}  1 - that/gamma {res["earlier_absorbed_share"]:.3f}'
          f'  friction cancelled (own friction) {res["friction_cancelled_share"]:.3f}  W/D all {sw:.3f}', flush=True)
    fn = f'kinetic_decay_splm-{Path(path).stem}.json'
    (out_dir / fn).write_text(json.dumps(res, indent=1))
    print(f'wrote {fn}', flush=True)


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    if folder.startswith('splm-profile='):
        out_dir.mkdir(parents=True, exist_ok=True)
        return splm_profile(out_dir, os.path.expanduser(folder.split('=', 1)[1]))
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    W, chunk, name = int(opts.get('windows', 8)), int(opts.get('chunk', 2)), opts.get('name', 'run')
    nq = int(opts.get('nquad', 16))
    assert nq % 2 == 0 and nq >= 2, 'nquad: an even number of Simpson intervals'
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    out_dir.mkdir(parents=True, exist_ok=True)
    model, g, ckpt = ER.build(out_dir, folder, opts.get('ckpt'))
    cfg, L, d = model.cfg, model.cfg.L, model.cfg.d
    # the integrator this split is written for (SR2): anything else raises rather than reads wrongly
    assert cfg.integrator == 'baoab_cfc_lowrank' and getattr(cfg, 'lowrank_damped_flow', False), cfg.integrator
    assert getattr(cfg, 'lowrank_layers', None) is None, 'the low-rank flow on some layers only'
    for flag in ('poisson_wells_exact', 'lowrank_series_flow', 'first_order_overdamped'):
        assert not getattr(cfg, flag, False), flag
    assert getattr(cfg, 'stiff_mode_damping_ratio', None) is None and getattr(model, 'damping_head', None) is None
    assert float(getattr(cfg, 'langevin_T', 0.0)) == 0.0, 'thermostat on'
    assert getattr(cfg, 'force_clamp_max', None) is None, 'force clamp on'
    assert getattr(model, 'reverse_ch', None) is None, 'reverse channel present'
    model.eval()
    rng = np.random.default_rng(20261009)
    xb, yb = g['get_batch'](g['val_ids'], W, 512, rng)
    X, Y = torch.from_numpy(xb), torch.from_numpy(yb)

    mod = sys.modules[type(model)._layer_step_langevin_core.__module__]
    orig_lds = mod.lowrank_damped_substep
    cb = sys.modules[orig_lds.__module__]
    assert cb.SERIES_TERMS_FIXED is None and not cb.SERIES_TERMS_AUTO
    calls = []

    def lds(h, v, U, kappa, f_lr, m, gamma, dt):
        out = orig_lds(h, v, U, kappa, f_lr, m, gamma, dt)
        calls.append(dict(v=v.detach(), vout=out[1].detach(), U=U.detach(), kappa=kappa.detach(),
                          f=f_lr.detach(), m=m.detach() if torch.is_tensor(m) else m, gamma=gamma, t=float(dt)))
        return out

    mod.lowrank_damped_substep = lds
    st = {'layer': None, 'pre': None}
    orig_step, orig_proj = model._layer_step_langevin, model._project

    def proj(h):
        if st['layer'] is not None:
            st['pre'] = h
        return orig_proj(h)

    acc = {}
    chk = {'v_decode': 0.0, 'A_end': 0.0, 'balance': 0.0, 'proj_T': 0.0, 'U_same': 0.0}
    wq = torch.tensor(simpson(nq), dtype=torch.float64)

    def proj_modes(U, x):
        return torch.einsum('...dq,...d->...q', U, x)

    def lift_modes(U, z):
        return torch.einsum('...dq,...q->...d', U, z)

    def a_substep(c, m_tok):
        """Friction D and force work W inside one A substep, per token, and its kinetic change on span(U)."""
        U = c['U'].double()
        mq = c['m'].double() if torch.is_tensor(c['m']) else torch.tensor(float(c['m']), dtype=torch.float64)
        gam = float(torch.as_tensor(c['gamma']).reshape(-1)[0])
        assert torch.as_tensor(c['gamma']).numel() == 1, 'per-token friction'
        wz0 = proj_modes(U, c['v'].double())
        a = proj_modes(U, c['f'].double()) / mq
        w0sq = c['kappa'].double() / mq
        t = c['t']
        pf = torch.zeros(wz0.shape[:-1], dtype=torch.float64)
        pw = torch.zeros_like(pf)
        wz = wz0
        for j in range(nq + 1):
            E12, E22, P, Q = cb.damped_mode_coefficients(w0sq, gam, t * j / nq, 40)
            wz = E22 * wz0 + P * a
            x = E12 * wz0 + Q * a
            pf = pf + wq[j] * t * gam * (wz * wz).sum(-1)
            pw = pw + wq[j] * t * (wz * (a - w0sq * x)).sum(-1)
        wz_model = proj_modes(U, c['vout'].double())
        chk['A_end'] = max(chk['A_end'], float((wz - wz_model).abs().max() / wz_model.abs().max().clamp_min(1e-30)))
        D, Wk = m_tok * pf, m_tok * pw
        dT = 0.5 * m_tok * ((wz * wz).sum(-1) - (wz0 * wz0).sum(-1))
        chk['balance'] = max(chk['balance'], float((dT - (Wk - D)).abs().sum() / (Wk.abs() + D.abs()).sum()))
        return D, Wk, gam

    def account(lay, a, out):
        h_in, h_prev, m_b, dt = a[0], a[1], a[2], float(a[4])
        assert len(calls) == 2, f'{len(calls)} damped substeps in one layer step'
        c1, c2 = calls
        mt = m_b.double() if torch.is_tensor(m_b) else torch.tensor(float(m_b), dtype=torch.float64)
        m_tok = mt[..., 0] if mt.dim() >= 1 and mt.shape[-1] == 1 else mt

        def T(v):
            return 0.5 * m_tok * (v * v).sum(-1)

        v_in = (h_in - h_prev).double() / dt
        chk['v_decode'] = max(chk['v_decode'], float((c1['v'].double() - v_in).abs().max()))
        chk['U_same'] = max(chk['U_same'], float((c1['U'] - c2['U']).abs().max()))
        D1, W1, gam = a_substep(c1, m_tok)
        D2, W2, _ = a_substep(c2, m_tok)
        st['gamma'] = gam
        U = c2['U'].double()
        vA1, vA2 = c1['vout'].double(), c2['v'].double()
        pu = lift_modes(U, proj_modes(U, vA2))
        vk = pu + (vA2 - pu) * math.exp(gam * dt)          # undo O on the complement: v after the kick
        WB, DO = T(vk) - T(vA1), T(vk) - T(vA2)
        T_in, T_out = T(v_in), T(c2['vout'].double())
        v_dec = (out[0] - out[1]).double() / dt
        chk['proj_T'] = max(chk['proj_T'], float(((T(v_dec) - T_out).abs() / T_out.clamp_min(1e-30)).max()))
        # the projection, on the step as a trajectory shows it
        h_out = out[0].double()
        pre = st['pre'].double() if st['pre'] is not None else h_out
        TDpre = 0.5 * m_tok * ((pre - h_in.double()) ** 2).sum(-1) / dt ** 2
        TDpost = 0.5 * m_tok * ((h_out - h_in.double()) ** 2).sum(-1) / dt ** 2
        R = pre - h_out
        pc = pre - pre.mean(-1, keepdim=True)
        u = pc / pc.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        nR = (R * R).sum(-1)
        rad = torch.where(nR > 0, (R * u).sum(-1) ** 2 / nR.clamp_min(1e-300), torch.zeros_like(nR))
        r = acc.setdefault(lay, {k: 0.0 for k in ('n', 'T_in', 'T_out', 'D_A', 'D_O', 'W_A', 'W_B', 'TD_pre',
                                                   'TD_post')} | {'ratio_tok': [], 'rad_share': []})
        r['n'] += int(T_in.numel())
        for k, val in (('T_in', T_in), ('T_out', T_out), ('D_A', D1 + D2), ('D_O', DO), ('W_A', W1 + W2),
                       ('W_B', WB), ('TD_pre', TDpre), ('TD_post', TDpost)):
            r[k] += float(val.sum())
        if float(T_in.max()) > 0:
            r['ratio_tok'].append((T_out / T_in.clamp_min(1e-30))[T_in > 0].reshape(-1))
        if st['pre'] is not None:
            r['rad_share'].append(rad.reshape(-1))

    def step(*a, **kw):
        lay = kw.get('layer_idx', a[5] if len(a) > 5 else 0)
        st['layer'], st['pre'] = lay, None
        calls.clear()
        out = orig_step(*a, **kw)
        st['layer'] = None
        account(lay, a, out)
        calls.clear()
        return out

    model._project, model._layer_step_langevin = proj, step
    t0 = time.perf_counter()
    lg = []
    with torch.no_grad():
        for i in range(0, W, chunk):
            h0 = model._embed(X[i:i + chunk])
            h, _ = model._stack_forward(h0, X[i:i + chunk], return_trajectory=False)
            lg.append(model.compute_logits(h).detach())
    lg = torch.cat(lg)
    gamma = st['gamma']                                # the friction the steps received
    dt = float(cfg.dt)
    res = {'folder': folder, 'ckpt': ckpt, 'windows': W, 'tokens': int(X.numel()), 'nquad': nq, 'd': d, 'L': L,
           'gamma': gamma, 'dt': dt, 'ln_after_step_layers': list(getattr(cfg, 'ln_after_step_layers', None) or [])
           or ('all' if cfg.ln_after_step else []), 'nll': nll(lg, Y), 'checks': chk,
           'friction_alone_ratio': math.exp(-2 * gamma * dt), 'layers': {}}
    for lay in sorted(acc):
        r = acc[lay]
        rt = torch.cat(r['ratio_tok']).numpy() if r['ratio_tok'] else np.array([])
        rs = torch.cat(r['rad_share']).numpy() if r['rad_share'] else np.array([])
        D, Wk = r['D_A'] + r['D_O'], r['W_A'] + r['W_B']
        out_l = {k: r[k] / r['n'] for k in ('T_in', 'T_out', 'D_A', 'D_O', 'W_A', 'W_B', 'TD_pre', 'TD_post')}
        out_l.update(D=D / r['n'], W=Wk / r['n'],
                     ratio=(r['T_out'] / r['T_in']) if r['T_in'] > 0 else None,
                     friction_share=(D / r['T_in']) if r['T_in'] > 0 else None,
                     work_share=(Wk / r['T_in']) if r['T_in'] > 0 else None,
                     work_over_friction=(Wk / D) if D > 0 else None,
                     ratio_tok_median=float(np.median(rt)) if rt.size else None,
                     projection_removes=(1 - r['TD_post'] / r['TD_pre']) if r['TD_pre'] > 0 else 0.0,
                     radial_share_median=float(np.median(rs)) if rs.size else None)
        res['layers'][str(lay)] = out_l
    lays = [res['layers'][str(lay)] for lay in range(L)]
    # the earlier study's reading: mean T after each layer, consecutive ratios, effective damping from their median
    ratios = [lays[i]['T_out'] / lays[i - 1]['T_out'] for i in range(1, L)]
    med = float(np.median(ratios))
    disp = [lays[i]['TD_post'] / lays[i - 1]['TD_post'] for i in range(1, L)]
    res['earlier_reading'] = {'T_ratios': ratios, 'median': med, 'gamma_emp_earlier_convention': -math.log(med),
                              'gamma_implied_by_friction': -math.log(med) / (2 * dt),
                              'friction_cancelled_share': 1 + math.log(med) / (2 * gamma * dt),
                              'displacement_T_ratios': disp,
                              'displacement_median': float(np.median(disp))}
    res['seconds'] = time.perf_counter() - t0

    print(f'{name}: nll {res["nll"]:.4f}  gamma {gamma:g}  dt {dt:g}  friction alone T-ratio {res["friction_alone_ratio"]:.4f}'
          f'  ({res["seconds"]:.0f}s, {W} x 512 tokens, Simpson {nq})', flush=True)
    print('CHECKS  ' + '  '.join(f'{k} {v:.1e}' for k, v in chk.items()), flush=True)
    print('per layer, means per token:  T_in  T_out  ratio(tok median)  friction D (A + O)  forces W (A + B)  '
          'W/D  |  displacement T pre -> post  removed  radial share', flush=True)
    for lay in range(L):
        q = lays[lay]
        rat = f'{q["ratio"]:.3f} ({q["ratio_tok_median"]:.3f})' if q['ratio'] is not None else '   -   '
        wd = f'{q["work_over_friction"]:.3f}' if q['work_over_friction'] is not None else '-'
        rs = f'{q["radial_share_median"]:.3f}' if q['radial_share_median'] is not None else '-'
        print(f'  layer {lay}: {q["T_in"]:.4f}  {q["T_out"]:.4f}  {rat}  {q["D"]:.4f} ({q["D_A"]:.4f} + {q["D_O"]:.4f})'
              f'  {q["W"]:.4f} ({q["W_A"]:+.4f} {q["W_B"]:+.4f})  {wd}  |  {q["TD_pre"]:.4f} -> {q["TD_post"]:.4f}'
              f'  {q["projection_removes"]:+.3f}  {rs}', flush=True)
    e = res['earlier_reading']
    print(f'EARLIER READING  T-ratios {" ".join(f"{x:.3f}" for x in e["T_ratios"])}  median {e["median"]:.4f}  '
          f'-ln(median) {e["gamma_emp_earlier_convention"]:.4f}  implied gamma {e["gamma_implied_by_friction"]:.4f} '
          f'(model {gamma:g})  friction cancelled {e["friction_cancelled_share"]:.3f}', flush=True)
    print(f'DISPLACEMENT T-ratios {" ".join(f"{x:.3f}" for x in e["displacement_T_ratios"])}  median '
          f'{e["displacement_median"]:.4f}', flush=True)
    fn = f'kinetic_decay_{name}.json'
    (out_dir / fn).write_text(json.dumps(res, indent=1))
    print(f'wrote {fn}', flush=True)


if __name__ == '__main__':
    main()
