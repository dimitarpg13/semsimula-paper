"""The flow gap of a trained layer step, split exactly into its three sources, and the bound on it (2026-12-08).

    THREADS=6 python3 flow_gap_bound_check.py OUT_DIR FOLDER [ckpt=<file>] [name=<stem>] [ks=16,64] [layers=0-7]
                                               [seqs=16]

Companion note: companion_notes/depth_ladder/The_Flow_Gap_Bound.md. FOLDER is a ladder run folder in ~/Downloads
(second-order arm, integrator 'baoab_cfc_lowrank' with the exact damped flow on span(U), no wells, no reverse channel),
rebuilt by code_arm.build with the harness's OpenWebText validation tokens.

The tokens are template_depth_test.py's ordinary-text batch: 16 windows of 160 tokens from validation offset 300,000
(stride 700), statistics over positions 32 to 159 (2,048 tokens), so g(1) at k = 16 reproduces that script's flow gap.

For each layer l the trained step is replayed from its captured inputs (h, h_prev, mass, friction, dt) with the
LayerNorm projection switched off, once as the trained step (k = 1) and once as the per-layer flow at k substeps of
dt/k (context and low-rank quadratic frozen at the first substep). Every kick is recorded: the position h_mid where it
is evaluated and the kick force r(h_mid) = f_theta + f_phi - P_U f_L. With the mode basis U, the stiffnesses kappa, the
mass m and the friction gamma of the step, the exact identity (note, sec. 3)

    step - flow_k = (i) + (ii) + (iii)

is evaluated term by term:
    (i)   force variation:   - sum_j (tau/k m) S(tau - s_j) [r(h_j) - r(h_mid)]
    (ii)  impulse placement: (tau/m) [S(tau/2) - (1/k) sum_j S(tau - s_j)] r(h_mid)
    (iii) complement friction splitting: (a_1 - a_k) v0 on the complement of span(U)
where S(t) is the position response to a unit velocity impulse: per mode the exact damped oscillator response E12(t)
(cfc_baoab.damped_mode_coefficients) on span(U), and on the complement the drift / friction / drift recursion of the
integrator. The identity residual |measured - (i) - (ii) - (iii)| / |measured| must be at rounding level: it checks
the derivation against the code.

The bound (note, sec. 4) per token, relative to the flow displacement |D| = |flow_16 - h|:
    g(1) <= kappa0 * delta_r + kappa0 * rho_max * sigma_U + (|(ii)_c| + |(iii)|) / |D|
    kappa0  = tau^2 |r(h_mid)| / (2 m |D|)            the free-drift kick share
    delta_r = max_j |r(h_j) - r(h_mid)| / |r(h_mid)|  the kick force's largest relative change along the flow path
    sigma_U = |P_U r(h_mid)| / |r(h_mid)|             the kick force's share on the exactly integrated modes
    rho_max = max over modes of |tau S(tau/2) - Q(tau)| / (tau^2 / 2), Q(t) the response to a constant unit force
and two sharper forms: the path form of (i)'s bound, sum_j (tau/k m)(tau - s_j)|r(h_j) - r(h_mid)|, and the
mode-aware form, which replaces tau - s_j on span(U) by the largest |S_i(tau - s_j)| over the modes (the operator norm
of S there) and takes (ii) as computed. All three must hold on every token; their ratio to g(1) is the tightness. Also the model's kick share
(the step replayed with the kick clamped to zero, as refinement_flow_confirmation.py does), the leading-order ratio
Omega_r tau / 6 of Near_Flow_Criteria.md sec. 4.1, and the share of each term in the gap. Where delta_r comes from: the flow's own mid-step state h_c and force r_c
(the two kicks that straddle tau/2) give delta_r_offset = |r_c - r(h_mid)| / |r(h_mid)| (the step's midpoint is off
the true path) and delta_r_path = max_j |r(h_j) - r_c| / |r(h_mid)| (the force changes along the path), and the
remainder's stiffness number (omega_r tau)^2 = tau^2 |r_c - r(h_mid)| / (m |h_c - h_mid|), a secant estimate along the
kick, which enters the stiff-remainder law g(1) ~ (omega_r tau)^2 / 8 + kappa0 rho_max sigma_U. The kick force's
profile along the step (k = max(ks)) and each mode's theta = omega tau / 2 go to the npz.

Written to OUT_DIR/flow_gap_bound_<name>.json (per-layer medians and percentiles) and flow_gap_bound_<name>.npz
(per-token values for the figures).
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
sys.path.insert(0, str(DBG.parent.parent / 'parf'))
import eigensolve_routes as ER                     # noqa: E402  (build)
import cfc_baoab as CB                             # noqa: E402
import model_parf_multixi as MX                    # noqa: E402


def parse(argv):
    out, folder = Path(argv[1]), argv[2]
    opts = dict(a.split('=', 1) for a in argv[3:])
    return out, folder, opts


def layers_of(spec, L):
    if spec is None:
        return list(range(L))
    out = []
    for part in spec.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    out, folder, opts = parse(sys.argv)
    torch.set_num_threads(int(os.environ.get('THREADS', opts.get('threads', 6))))
    out.mkdir(parents=True, exist_ok=True)
    name = opts.get('name', 'run')
    ks = [int(k) for k in opts.get('ks', '16,64').split(',')]
    assert 16 in ks, 'k = 16 is the reference of the flow gap g(1)'
    nseq = int(opts.get('seqs', 16))

    model, g, ckpt = ER.build(out, folder, opts.get('ckpt'))
    model.eval()
    cfg = model.cfg
    assert getattr(cfg, 'integrator', '') == 'baoab_cfc_lowrank', cfg.integrator
    assert getattr(cfg, 'lowrank_damped_flow', False), 'the exact damped flow on span(U) (SR2) is assumed'
    assert not getattr(cfg, 'poisson_wells_exact', False), 'no exact wells (PMX): their modes can be indefinite'
    assert not getattr(cfg, 'lowrank_series_flow', False), 'route 3 has no mode basis'
    assert not getattr(cfg, 'first_order_overdamped', False), 'a second-order arm is assumed'
    assert getattr(cfg, 'stiff_mode_damping_ratio', None) is None and getattr(model, 'damping_head', None) is None
    assert model.reverse_ch is None, 'conservative-only arm assumed'
    assert getattr(cfg, 'lowrank_layers', None) is None, 'the low-rank integrator on every layer is assumed'
    assert not getattr(cfg, 'langevin_T', 0.0)
    clamp = cfg.force_clamp_max
    L = cfg.L
    layers = layers_of(opts.get('layers'), L)

    val = g['val_ids']
    ws = torch.tensor(np.stack([val[300_000 + 700 * i:300_000 + 700 * i + 160] for i in range(nseq)]).astype(np.int64))
    sel = (slice(None), slice(32, 160))           # the statistics positions

    # ---- capture each layer's inputs in the trained forward
    os_ = model._layer_step_langevin
    args = {}

    def cap(h, h_prev, m_b, gamma, dt_, layer_idx=0):
        args[int(layer_idx)] = (h.detach().clone(), h_prev.detach().clone(), m_b, gamma, dt_)
        return os_(h, h_prev, m_b, gamma, dt_, layer_idx)
    model._layer_step_langevin = cap
    with torch.no_grad():
        model(ws)
    model._layer_step_langevin = os_
    assert sorted(args) == list(range(L)), sorted(args)

    # ---- recorders around the step's internals
    rec = {}
    vt = model.V_theta
    o_htl = vt.harmonic_terms_lowrank
    o_modes = MX.lowrank_modes
    o_forces = model._layer_forces

    def htl(xis, h, comps=None):
        o = o_htl(xis, h, comps=comps)
        rec.setdefault('lr', o)
        return o

    def modes(G, **kw):
        o = o_modes(G, **kw)
        rec.setdefault('modes', o)
        return o

    def forces(h, xis, layer_idx, split=False, vtheta_comps=None):
        o = o_forces(h, xis, layer_idx, split=split, vtheta_comps=vtheta_comps)
        assert split
        rec['kicks'].append((h.detach().clone(), (o[0] + o[1]).detach().clone()))
        return o
    vt.harmonic_terms_lowrank = htl
    MX.lowrank_modes = modes
    model._layer_forces = forces

    def replay(l, k, kick_zero=False):
        """Layer l's step from its captured inputs as the per-layer flow at k substeps, before the projection."""
        h, hp, mb, ga, dt_ = args[l]
        h, hp = h.clone(), hp.clone()              # the step sets requires_grad on its input in place
        if hasattr(vt, 'set_active_layer'):
            vt.set_active_layer(l)
        hp = h - (h - hp) / k                      # the velocity enters encoded at dt; re-encode it at dt/k
        rec.clear()
        rec['kicks'] = []
        model._flow_ctx = {}
        _clamp = cfg.force_clamp_max
        if kick_zero:
            cfg.force_clamp_max = 0.0              # clamps the kick and only the kick
        try:
            with torch.no_grad():
                for j in range(k):
                    model._flow_ctx['project'] = False
                    h, hp = os_(h, hp, mb, ga, dt_ / k, l)
        finally:
            model._flow_ctx = None
            cfg.force_clamp_max = _clamp
        return h.detach().clone(), dict(rec)

    res = {'folder': folder, 'ckpt': ckpt, 'ks': ks, 'layers': layers, 'force_clamp_max': clamp,
           'tokens': int(ws[sel].numel()), 'rows': []}
    npz = {}
    t0 = time.time()
    torch.set_grad_enabled(False)
    for l in layers:
        h, hp, mb, ga, tau = args[l]
        tau = float(tau)
        m = mb if torch.is_tensor(mb) else torch.tensor(float(mb))
        m = m.double()
        gam = float(ga) if not torch.is_tensor(ga) else float(ga.detach().reshape(-1)[0])
        v0 = CB.decode_velocity(h, hp, tau).double()
        step, r1 = replay(l, 1)
        nk, _ = replay(l, 1, kick_zero=True)
        G, Gmu = r1['lr'][2], r1['lr'][3]
        U, kap = r1['modes']
        U, kap, G = U.double(), kap.double(), G.double()
        sL = CB.lift_modes(G, Gmu.double())

        def kick(hm, F):
            fL = sL - CB.lift_modes(G, CB.proj_modes(G, hm.double()))
            r = F.double() - CB.lift_modes(U, CB.proj_modes(U, fL))
            return r.clamp(-clamp, clamp) if clamp is not None else r
        (hm1, F1), = r1['kicks']
        r_mid = kick(hm1, F1)
        w0sq = kap / m                             # (B, T, q) / (B, T, 1)

        def S(t):
            return CB.damped_mode_coefficients(w0sq, gam, t, 40)[0]

        def Qf(t):
            return CB.damped_mode_coefficients(w0sq, gam, t, 40)[3]

        def comp(x):
            return x - CB.lift_modes(U, CB.proj_modes(U, x))
        c1 = math.exp(-gam * tau)
        a1, b1 = 0.5 * tau * (1 + c1), 0.5 * tau * c1
        # the step's kick displacement (h_out - h_nk), exactly
        kd = (tau / m) * (CB.lift_modes(U, S(tau / 2) * CB.proj_modes(U, r_mid)) + b1 * comp(r_mid))
        row = {'layer': l, 'tau': tau, 'gamma': gam, 'mass_median': float(m.median()),
               'modes': int(U.shape[-1])}
        stepd = step.double()
        for k in ks:
            flow, rk = replay(l, k)
            assert torch.equal(rk['modes'][0], r1['modes'][0]), 'the mode basis is frozen at the first substep'
            tk = tau / k
            sj = [(j + 0.5) * tk for j in range(k)]
            ck = math.exp(-gam * tk)
            # complement coefficients of the k-substep composition: free part a_k, impulse responses b_j
            x, v = 0.0, 1.0
            for _ in range(k):
                x += 0.5 * tk * v
                v *= ck
                x += 0.5 * tk * v
            ak = x
            bj = []
            for j in range(k):
                x, v = 0.0, 1.0
                v *= ck
                x += 0.5 * tk * v
                for _ in range(j + 1, k):
                    x += 0.5 * tk * v
                    v *= ck
                    x += 0.5 * tk * v
                bj.append(x)
            rs = [kick(hm, F) for hm, F in rk['kicks']]
            assert len(rs) == k
            i_U = torch.zeros_like(CB.proj_modes(U, r_mid))
            i_c = torch.zeros_like(r_mid)
            Ssum = torch.zeros_like(i_U)
            dmax = torch.zeros(r_mid.shape[:-1], dtype=torch.float64)
            path = torch.zeros_like(dmax)
            pmode = torch.zeros_like(dmax)
            for j, rj in enumerate(rs):
                dr = rj - r_mid
                Sj = S(tau - sj[j])
                Ssum = Ssum + Sj
                i_U = i_U - (tk / m) * Sj * CB.proj_modes(U, dr)
                i_c = i_c - (tk / m) * bj[j] * comp(dr)
                nd = dr.norm(dim=-1)
                dmax = torch.maximum(dmax, nd)
                path = path + (tk / m.squeeze(-1)) * (tau - sj[j]) * nd
                # mode-aware: the operator norm of S on span(U) is its largest |S_i|, the complement's response b_j
                pmode = pmode + (tk / m.squeeze(-1)) * (Sj.abs().amax(dim=-1) * CB.proj_modes(U, dr).norm(dim=-1)
                                                        + bj[j] * comp(dr).norm(dim=-1))
            ii_U = (tau / m) * (S(tau / 2) - Ssum / k) * CB.proj_modes(U, r_mid)
            ii_c = ((tau / m) * b1 - (tk / m) * sum(bj)) * comp(r_mid)
            iii = (a1 - ak) * comp(v0)
            t_i = CB.lift_modes(U, i_U) + i_c
            t_ii = CB.lift_modes(U, ii_U) + ii_c
            meas = stepd - flow.double()
            resid = meas - t_i - t_ii - iii
            if k == 16:
                D = (flow.double() - h.double())
                nD = D.norm(dim=-1)
                gap = meas.norm(dim=-1) / nD
                nr = r_mid.norm(dim=-1)
                kappa0 = tau * tau * nr / (2 * m.squeeze(-1) * nD)
                sigU = CB.proj_modes(U, r_mid).norm(dim=-1) / nr
                rho = (tau * S(tau / 2) - Qf(tau)).abs() / (0.5 * tau * tau)
                rho_max = rho.amax(dim=-1)
                kshare = (step.double() - nk.double()).norm(dim=-1) / (step.double() - h.double()).norm(dim=-1)
                kd_err = float(((step.double() - nk.double()) - kd).norm(dim=-1).max())
                # leading-order ratio (Near_Flow_Criteria.md sec. 4.1): Omega_r tau / 6, Omega_r from the path ends
                Om = (rs[-1] - rs[0]).norm(dim=-1) / ((sj[-1] - sj[0]) * nr)
                bound_simple = kappa0 * (dmax / nr) + kappa0 * rho_max * sigU + (ii_c.norm(dim=-1) + iii.norm(dim=-1)) / nD
                bound_path = (path + (tau * tau / (2 * m.squeeze(-1))) * rho_max * CB.proj_modes(U, r_mid).norm(dim=-1)
                              + ii_c.norm(dim=-1) + iii.norm(dim=-1)) / nD
                bound_modes = (pmode + t_ii.norm(dim=-1) + iii.norm(dim=-1)) / nD
                # where delta_r comes from: the flow's own state and force at mid-step (the two kicks that straddle
                # tau/2) against the step's linear-flow midpoint h_mid, where the step evaluates its one kick
                hc = 0.5 * (rk['kicks'][k // 2 - 1][0] + rk['kicks'][k // 2][0]).double()
                rc = 0.5 * (rs[k // 2 - 1] + rs[k // 2])
                d_off = (rc - r_mid).norm(dim=-1) / nr
                d_path = torch.stack([(rj - rc).norm(dim=-1) for rj in rs]).amax(0) / nr
                off = (hc - hm1.double()).norm(dim=-1)
                lam = (rc - r_mid).norm(dim=-1) / off.clamp_min(1e-30)        # the remainder's stiffness, force / length
                q = {
                    'g1': gap, 'kappa0': kappa0, 'kick_share': kshare, 'delta_r': dmax / nr, 'sigma_U': sigU,
                    'rho_max': rho_max, 'bound_simple': bound_simple, 'bound_path': bound_path,
                    'bound_modes': bound_modes,
                    'term_i': t_i.norm(dim=-1) / nD, 'term_ii': t_ii.norm(dim=-1) / nD,
                    'term_iii': iii.norm(dim=-1) / nD, 'Omega_r_tau': Om * tau,
                    'delta_r_path': d_path, 'delta_r_offset': d_off, 'offset_over_D': off / nD,
                    'offset_over_kappa0': off / (nD * kappa0), 'kick_stiffness': lam * tau * tau / m.squeeze(-1),
                    'cos_i_ii': (t_i * t_ii).sum(-1) / (t_i.norm(dim=-1) * t_ii.norm(dim=-1)).clamp_min(1e-30),
                    'state_norm': h.double().norm(dim=-1), 'disp': nD,
                }
                qs = {kq: vq[sel].reshape(-1).float().numpy() for kq, vq in q.items()}
                for kq, vq in qs.items():
                    npz[f'L{l}_{kq}'] = vq

                def st(a):
                    return {'median': float(np.median(a)), 'p10': float(np.percentile(a, 10)),
                            'p90': float(np.percentile(a, 90)), 'max': float(a.max())}
                row['k16'] = {kq: st(vq) for kq, vq in qs.items()}
                row['k16']['bound_holds_simple'] = float((qs['g1'] <= qs['bound_simple'] * (1 + 1e-6)).mean())
                row['k16']['bound_holds_path'] = float((qs['g1'] <= qs['bound_path'] * (1 + 1e-6)).mean())
                row['k16']['bound_holds_modes'] = float((qs['g1'] <= qs['bound_modes'] * (1 + 1e-6)).mean())
                row['k16']['tightness_modes'] = st(qs['g1'] / qs['bound_modes'])
                row['k16']['tightness_simple'] = st(qs['g1'] / qs['bound_simple'])
                row['k16']['tightness_path'] = st(qs['g1'] / qs['bound_path'])
                row['k16']['ratio_g_kappa0'] = st(qs['g1'] / qs['kappa0'])
                row['k16']['leading_order_pred_over_meas'] = st(qs['kappa0'] * qs['Omega_r_tau'] / 6 / qs['g1'])
                # the stiff-remainder law (note, sec. 5): g(1) ~ (omega_r tau)^2 / 8 + kappa0 rho_max sigma_U
                row['k16']['stiff_law_over_meas'] = st((qs['kick_stiffness'] / 8 + qs['kappa0'] * qs['rho_max']
                                                        * qs['sigma_U']) / qs['g1'])
                row['kick_displacement_identity_err'] = kd_err
            if k == max(ks):
                # the kick force along the step: median over tokens of |r(h_j) - r(h_mid)| / |r(h_mid)| at each s_j
                nr_ = r_mid.norm(dim=-1)
                npz[f'L{l}_profile_s'] = np.array(sj) / tau
                npz[f'L{l}_profile_dr'] = np.array([float(((rj - r_mid).norm(dim=-1) / nr_)[sel].median()) for rj in rs])
                npz[f'L{l}_profile_dr_p90'] = np.array([float(np.percentile(((rj - r_mid).norm(dim=-1) / nr_)[sel]
                                                                            .reshape(-1).numpy(), 90)) for rj in rs])
                # its direction: cosine of r(h_j) with r(h_mid)
                npz[f'L{l}_profile_cos'] = np.array([float(((rj * r_mid).sum(-1) / (rj.norm(dim=-1) * nr_))[sel].median())
                                                     for rj in rs])
                npz[f'L{l}_profile_norm'] = np.array([float((rj.norm(dim=-1) / nr_)[sel].median()) for rj in rs])
                npz[f'L{l}_theta'] = (0.5 * tau * w0sq.clamp_min(0).sqrt())[sel].reshape(-1, w0sq.shape[-1]).float().numpy()
            rel = (resid.norm(dim=-1) / meas.norm(dim=-1).clamp_min(1e-30))[sel].reshape(-1)
            row[f'identity_resid_k{k}'] = {'median': float(rel.median()), 'max': float(rel.max())}
            # g(1) against the flow at k itself (k = 64: nearer the limit than the registered 16)
            row[f'g1_vs_k{k}'] = float(((stepd - flow.double()).norm(dim=-1)[sel]
                                        / (flow.double() - h.double()).norm(dim=-1)[sel]).median())
        res['rows'].append(row)
        kk = row['k16']
        print(f"layer {l}: g1 {kk['g1']['median']:.4f}  kappa0 {kk['kappa0']['median']:.3f}  kick share "
              f"{kk['kick_share']['median']:.3f}  delta_r {kk['delta_r']['median']:.3f} (path "
              f"{kk['delta_r_path']['median']:.3f}, offset {kk['delta_r_offset']['median']:.3f})  sigma_U "
              f"{kk['sigma_U']['median']:.3f}  rho_max {kk['rho_max']['median']:.3f}  | terms i {kk['term_i']['median']:.4f}"
              f"  ii {kk['term_ii']['median']:.4f}  iii {kk['term_iii']['median']:.5f}  | bound holds "
              f"{kk['bound_holds_simple']:.4f}/{kk['bound_holds_path']:.4f}/{kk['bound_holds_modes']:.4f}  tight "
              f"{kk['tightness_simple']['median']:.3f}/{kk['tightness_path']['median']:.3f}/{kk['tightness_modes']['median']:.3f}"
              f"  | identity resid max " + ' '.join(f"k{k}:{row[f'identity_resid_k{k}']['max']:.1e}" for k in ks)
              + f"  ({time.time() - t0:.0f}s)", flush=True)
    vt.harmonic_terms_lowrank = o_htl
    MX.lowrank_modes = o_modes
    model._layer_forces = o_forces
    (out / f'flow_gap_bound_{name}.json').write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f'flow_gap_bound_{name}.npz', **npz)
    print('written', out / f'flow_gap_bound_{name}.json')


if __name__ == '__main__':
    main()
