#!/usr/bin/env python3
"""Test KM-R of the kernel mean-field pair force: repairs of the separable surrogate (2026-12-19;
companion_notes/mean_field/Kernel_Mean_Field_Pair_Force.md, calls KR1-KR6).

    python3 kernel_mean_field_repair.py OUT FOLDER [ckpt=<file>] [val=<tokens.npy>] [threads=8] [name=<stem>]
                                        [windows=64] [fitwin=40] [steps=300] [M=3] [Rs=64,256] [seeds=3] [pairs=150000]
                                        [rss_gb=20] [smoke=1]

KM-A found that the trained kernel averaged over every earlier token (no router) does better than the routed force,
and that the separable surrogate recovers about half as much. KM-R repairs the surrogate and scores the repairs:

  teacher     the router-free trained kernel's field force, f_t = -grad_{h_t} (1/t) sum_{s<t} V_phi(h_t, h_s).
  scale       every field but `kernel` is multiplied by s_t = min(t, k) / k (k = 16, the routed sources: the routed
              force sums over min(t, k) sources, the field is a mean), then by s_l lambda, with lambda fitted per variant
              and layer by least squares to the model's own routed force on the fit windows (as KM-A fits it).
  variants    kernel     the teacher with KM-A's constant scale (the reference for the per-t scale);
              kernel_t   the teacher with the per-t scale;
              pair1_t    KM-A's fit (A, one bandwidth c, rho = mean 1/r, by least squares on pair values), exact;
              force1_t   one Gaussian over the type distance, A, c and w fitted to the teacher's force, exact;
              forceM_full_t  M Gaussian terms over the type distance and the distance r (MixHead), fitted to the
                         force, exact: does the form repair the surrogate?
              forceM_t   the same with r measured on the top `proj` principal directions of LN(h) in the layer (fit
                         windows), so that random features can carry its force (their noise in the force grows as
                         sqrt(dims / R)), exact;
              forceM_t at R random features per term, `seeds` draws each (the linear-time candidate).
  fits        on `fitwin` validation windows placed between Probe A's (the scored windows are never fitted): the last
              eighth held out for the reported fit error; Adam on the relative error of the force, positions weighted
              by s_t^2, two windows per step.
  scoring     the field in every layer, on Probe A's 64 windows: cost against the trained model, rho = 1 - cost / cost
              of the pair force off, overall and by band, and each as a fraction of kernel_t's rho.

Checks before any reading: the closed-form mixture force against autograd of its potential; the cumulative mean of the
features against the dense feature sum; the scaled dense force at s_t = 1 against KM-A's dense_force; causality of the
mixture field. smoke=1: 8 scored windows, 6 fit windows, 10 steps, R = 16, one draw, for a plumbing check only.
Writes OUT/kernel_mean_field_repair_<name>.txt and .json.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
SMOKE = OPTS.get('smoke') == '1'
NF = int(OPTS.get('fitwin', 6 if SMOKE else 40))
STEPS = int(OPTS.get('steps', 10 if SMOKE else 300))
MTERMS = int(OPTS.get('M', 3))
PROJ = int(OPTS.get('proj', 32))
RS_ = [int(x) for x in OPTS.get('Rs', '16' if SMOKE else '64,256').split(',')]
SEEDS = int(OPTS.get('seeds', 1 if SMOKE else 3))
KSRC = 16
NAME = OPTS.get('name', 'model') + ('_smoke' if SMOKE else '')
FOLDER_ARG = sys.argv[2]

# ---- the model and Probe A's windows, built exactly as kernel_mean_field_probe.py builds them
src = (DBG / 'kernel_mean_field_probe.py').read_text()
src = src[:src.index('# ---- the base pass')]
pass_on = {k: v for k, v in OPTS.items() if k in ('ckpt', 'val', 'threads', 'windows', 'pairs', 'rss_gb', 'smoke')}
pass_on.setdefault('rss_gb', '20')
sys.argv = [str(DBG / 'kernel_mean_field_probe.py'), sys.argv[1], sys.argv[2]] + [f'{k}={v}' for k, v in pass_on.items()]
G = {'__name__': 'kmf_repair', '__file__': str(DBG / 'kernel_mean_field_probe.py')}
exec(compile(src, str(DBG / 'kernel_mean_field_probe.py'), 'exec'), G)
KMF, m, st, ce_of, s_layer, heads, guard, rss_gb = (G[k] for k in ('KMF', 'm', 'st', 'ce_of', 's_layer', 'heads',
                                                                     'guard', 'rss_gb'))
X, Y, T, W_, BS, BANDS, v, starts, OUT = (G[k] for k in ('X', 'Y', 'T', 'W_', 'BS', 'BANDS', 'v', 'starts', 'OUT'))
NPAIRS = G['NPAIRS']
t0 = time.time()
torch.manual_seed(0)
S_T = KMF.source_scale(T, KSRC)


def record(Xb, Yb, with_off):
    """per-layer input states and the model's routed force; the trained and (optionally) pair-force-off losses."""
    H, Fm, ce_b, ce_o = {}, {}, np.zeros((len(Xb), T)), np.zeros((len(Xb), T))
    for i in range(0, len(Xb), BS):
        st['mode'] = 'base'; st['rec'] = []
        ce_b[i:i + BS] = ce_of(Xb[i:i + BS], Yb[i:i + BS]).numpy()
        for l, h, f in st['rec']:
            H.setdefault(l, []).append(h); Fm.setdefault(l, []).append(f)
        st['rec'] = None
        if with_off:
            st['mode'] = 'off'
            ce_o[i:i + BS] = ce_of(Xb[i:i + BS], Yb[i:i + BS]).numpy()
        guard(f'base pass, windows {i + BS}')
    st['mode'] = 'base'
    return {l: torch.cat(x) for l, x in H.items()}, {l: torch.cat(x) for l, x in Fm.items()}, ce_b, ce_o


# ---- base passes: the scored windows (Probe A's) and the fit windows (between them)
H, Fm, ce_base, ce_off = record(X, Y, True)
LAYERS = sorted(H)
grid = np.linspace(0, len(v) - (T + 1), 64).astype(np.int64)      # Probe A's full grid; the fit windows sit midway
fs = grid[np.round(np.linspace(0, 62, NF)).astype(int)] + (grid[1] - grid[0]) // 2
assert np.abs(fs[:, None] - grid[None, :]).min() > T + 1, 'a fit window overlaps a scored window'
XYf = np.stack([v[s:s + T + 1] for s in fs]); Xf, Yf = XYf[:, :T], XYf[:, 1:]
Hf, Fmf, _, _ = record(Xf, Yf, False)
NTR = NF - max(1, NF // 8)
print(f'base passes done ({time.time() - t0:.0f} s, peak {rss_gb():.1f} GB); layers {LAYERS}; fit windows {NF} '
      f'({NTR} fit, {NF - NTR} held out)', flush=True)

# ---- the teacher: the router-free trained kernel's field force on the fit windows (unscaled), and lambda_l
KERNEL = KMF.trained_dense(heads)


def kernel_mean_force(h):
    return torch.cat([KMF.dense_force(KERNEL, h[i:i + 1].detach(), 1.0) for i in range(len(h))]).detach()


def lam_fit(u, l):
    base = s_layer(l) * u
    return float((base * Fmf[l]).sum() / (base * base).sum())


def pca_proj(h, p):
    """top-p principal directions of u = LN(h) (or h) on the fit windows, and the share of E|u - u'|^2 they keep."""
    u = torch.nn.functional.layer_norm(h, (h.shape[-1],)) if getattr(heads[0], 'ln_before_distance', False) else h
    u = u.reshape(-1, u.shape[-1]).double(); u = u - u.mean(0)
    ev, V = torch.linalg.eigh(u.T @ u / len(u))
    ev, V = ev.flip(0), V.flip(1)
    return V[:, :p].T.float().contiguous(), float(ev[:p].sum() / ev.sum())


PROJS = {l: pca_proj(Hf[l][:NTR], PROJ) if PROJ > 0 else (None, 1.0) for l in LAYERS}
print('distance projection: width ' + str(Hf[LAYERS[0]].shape[-1]) + f', p {PROJ}; share of E|u - u\'|^2 kept ' +
      ', '.join(f'L{l} {PROJS[l][1]:.3f}' for l in LAYERS), flush=True)
TEACH = {}
for l in LAYERS:
    TEACH[l] = kernel_mean_force(Hf[l])
    guard(f'teacher layer {l}')
print(f'teacher done ({time.time() - t0:.0f} s, peak {rss_gb():.1f} GB)', flush=True)


# ---- the fits
def mix_dense(mh):
    def vd(hq, hs):
        return sum(k.dense_v(hq, hs) for k in mh)
    return vd


def rel_err(f, t):
    w = S_T.view(1, T, 1) ** 2
    return float(((f - t) ** 2 * w).sum() / ((t ** 2) * w).sum())


def cos_med(f, t):
    c = torch.nn.functional.cosine_similarity(f[:, 1:].reshape(-1, f.shape[-1]), t[:, 1:].reshape(-1, t.shape[-1]), dim=-1)
    return float(c.median())


def fit_force(mh, l, groups, tag):
    """Adam on the s_t^2-weighted relative error of the exact surrogate's field force against the teacher. groups:
    (parameters, step size) pairs, the step size matched to the parameters' own scale (w is of the order of the mean
    of 1/r, A of the aligner's coefficients, the log bandwidths of one); gradients clipped to norm 1. The parameters at
    the lowest running loss (mean of 20 steps) are kept."""
    opt = torch.optim.Adam([{'params': ps, 'lr': lr} for ps, lr in groups])
    params = [q for ps, _ in groups for q in ps]
    g = torch.Generator().manual_seed(11)
    w = S_T.view(1, T, 1) ** 2
    hist, best = [], (float('inf'), None)
    for it in range(STEPS):
        idx = torch.randint(NTR, (2,), generator=g)
        h = Hf[l][idx]; tgt = TEACH[l][idx]
        f = KMF.dense_force_t(mix_dense(mh), h, 1.0, create_graph=True)
        loss = ((f - tgt) ** 2 * w).sum() / ((tgt ** 2) * w).sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        hist.append(float(loss))
        if it >= 19 and np.mean(hist[-20:]) < best[0]:
            best = (float(np.mean(hist[-20:])), [q.detach().clone() for q in params])
        if it % 50 == 0 or it == STEPS - 1:
            print(f'    fit {tag} L{l} step {it}: loss {np.mean(hist[-20:]):.4f} [{time.time() - t0:.0f} s]', flush=True)
        guard(f'fit {tag} layer {l}')
    if best[1] is not None:
        with torch.no_grad():
            for q, b in zip(params, best[1]):
                q.copy_(b)
    with torch.no_grad():
        ho = torch.cat([KMF.dense_force_t(mix_dense(mh), Hf[l][i:i + 1], 1.0) for i in range(NTR, NF)])
    return {'train_loss_last': float(np.mean(hist[-20:])), 'train_loss_best': best[0], 'heldout_rel_err': rel_err(ho, TEACH[l][NTR:]),
            'heldout_cos_median': cos_med(ho, TEACH[l][NTR:])}


HEAD_PARAMS = [p for hd in heads for p in hd.parameters() if p.requires_grad]
for p in HEAD_PARAMS:
    p.requires_grad_(False)                       # the fits train the surrogate only, never the model's heads
SUR, FITREP = {}, {}
gp = torch.Generator().manual_seed(7)
LR = 3e-3


def groups_of(mh):
    """one group per head and kind, each with a step size LR times the scale of its initial values."""
    out = []
    for k in mh:
        out.append(([k.A], LR * float(k.A.detach().pow(2).mean().sqrt())))
        out.append(([k.w], LR * float(k.w.detach().abs().max())))
        out.append(([k.logc] + ([k.loga] if k.loga.requires_grad else []), 10 * LR))
    return out

for l in LAYERS:
    # pair1: KM-A's pair-value fit, on pairs from the fit windows
    hf = Hf[l][:NTR]
    tt = torch.randint(1, T, (NPAIRS,), generator=gp); ss = (torch.rand(NPAIRS, generator=gp) * tt).long()
    ww = torch.randint(NTR, (NPAIRS,), generator=gp)
    hq, hs = hf[ww, tt], hf[ww, ss]
    n_fit = (2 * NPAIRS) // 3
    p1, rep1 = [], []
    for hd in heads:
        A, c, rho, rep = KMF.fit_head(hd, hq, hs, n_fit)
        p1.append(KMF.MixHead(hd, A.clone(), torch.tensor([math.log(c)]), torch.tensor([-40.0]), torch.tensor([rho]),
                              P=PROJS[l][0]))
        rep1.append(rep)
    with torch.no_grad():
        ho = torch.cat([KMF.dense_force_t(mix_dense(p1), Hf[l][i:i + 1], 1.0) for i in range(NTR, NF)])
    FITREP[('pair1_t', l)] = {'heads': rep1, 'heldout_rel_err': rel_err(ho, TEACH[l][NTR:]),
                              'heldout_cos_median': cos_med(ho, TEACH[l][NTR:])}
    SUR[('pair1_t', l)] = p1
    # force1: one Gaussian over the type distance, fitted to the force (A, log c, w)
    f1 = []
    for k in p1:
        f1.append(KMF.MixHead(k.hd, torch.nn.Parameter(k.A.clone()), torch.nn.Parameter(k.logc.clone()),
                              torch.tensor([-40.0]), torch.nn.Parameter(k.w.clone()), P=k.P))
    FITREP[('force1_t', l)] = fit_force(f1, l, groups_of(f1), 'force1')
    SUR[('force1_t', l)] = f1
    # forceM: M terms over the type distance and the distance r, fitted to the force
    rr_med = {}
    with torch.no_grad():
        for vr, P_ in (('forceM_full_t', None), ('forceM_t', PROJS[l][0])):
            u_ = KMF.MixHead(heads[0], None, None, None, None, P=P_).u(hf[:1])
            rr_med[vr] = float(torch.cdist(u_[0], u_[0]).pow(2).median())
    for vr, P_ in (('forceM_full_t', None), ('forceM_t', PROJS[l][0])):
        fM = []
        for k in p1:
            c0 = float(torch.exp(k.logc[0])); a0 = 1.0 / max(rr_med[vr], 1e-6)
            lc = [math.log(c0), math.log(c0), math.log(max(c0, 1e-6) * 1e-3)][:MTERMS]
            la = [math.log(a0 * 1e-3), math.log(a0), math.log(a0 * 1e-3)][:MTERMS]
            wv = [float(k.w[0]), 0.5 * float(k.w[0]), 0.0][:MTERMS]
            fM.append(KMF.MixHead(k.hd, torch.nn.Parameter(k.A.clone()), torch.nn.Parameter(torch.tensor(lc)),
                                  torch.nn.Parameter(torch.tensor(la)), torch.nn.Parameter(torch.tensor(wv)), P=P_))
        FITREP[(vr, l)] = fit_force(fM, l, groups_of(fM), vr)
        SUR[(vr, l)] = fM
    print(f'fits L{l} done ({time.time() - t0:.0f} s, peak {rss_gb():.1f} GB): ' + '; '.join(
        f'{vr} held-out rel err {FITREP[(vr, l)]["heldout_rel_err"]:.3f}, cos {FITREP[(vr, l)]["heldout_cos_median"]:.3f}'
        for vr in ('pair1_t', 'force1_t', 'forceM_full_t', 'forceM_t')), flush=True)


for p in HEAD_PARAMS:
    p.requires_grad_(True)


# ---- the field forces: unscaled (s_t included where the variant has it), then times s_l lambda
def drawn(l, R, seed):
    out = []
    for j, k in enumerate(SUR[('forceM_t', l)]):
        mh = KMF.MixHead(k.hd, k.A.detach(), k.logc.detach(), k.loga.detach(), k.w.detach(), P=k.P)
        out.append(mh.draw(R, seed * 100 + j))
    return out


DRAWS = {(R, sd, l): drawn(l, R, sd) for R in RS_ for sd in range(SEEDS) for l in LAYERS}


FROZEN = {(vr, l): [KMF.MixHead(k.hd, k.A.detach(), k.logc.detach(), k.loga.detach(), k.w.detach(), P=k.P)
                    for k in SUR[(vr, l)]]
          for (vr, l) in SUR}
S3 = S_T.view(1, T, 1)
EXACT = ['pair1_t', 'force1_t', 'forceM_full_t', 'forceM_t']


def unscaled(h, l, vr):
    if vr in ('kernel', 'kernel_t'):
        f = kernel_mean_force(h)
        return f if vr == 'kernel' else S3 * f
    if vr in EXACT:
        return S3 * torch.cat([KMF.dense_force_t(mix_dense(FROZEN[(vr, l)]), h[i:i + 1], 1.0)
                               for i in range(len(h))]).detach()
    R, sd = (int(x) for x in vr.split('_')[1:])
    hs_ = DRAWS[(R, sd, l)]
    with torch.no_grad():
        return KMF.mix_force(hs_, h, KMF.mix_moments(hs_, h), S3)


VARIANTS = ['kernel', 'kernel_t'] + EXACT + [f'rff_{R}_{sd}' for R in RS_ for sd in range(SEEDS)]
LAM = {}
for vr in VARIANTS:
    for l in LAYERS:
        u = TEACH[l] if vr == 'kernel' else (S3 * TEACH[l] if vr == 'kernel_t' else unscaled(Hf[l], l, vr))
        LAM[(vr, l)] = lam_fit(u, l)
    guard(f'lambda {vr}')
print(f'lambda done ({time.time() - t0:.0f} s): ' + '; '.join(
    f'{vr} ' + ', '.join(f'L{l} {LAM[(vr, l)]:.2f}' for l in LAYERS) for vr in VARIANTS), flush=True)


def field_force(h_in, l, vr):
    return LAM[(vr, l)] * s_layer(l) * unscaled(h_in.detach(), l, vr)

# ---- checks
checks = []
l0 = LAYERS[0]; hb = H[l0][:2]; dr = DRAWS[(RS_[-1], 0, l0)]
mom = KMF.mix_moments(dr, hb)
f_cf = KMF.mix_force(dr, hb, mom, 1.0)
with torch.enable_grad():
    hq_ = hb.clone().requires_grad_(True)
    gU, = torch.autograd.grad(KMF.mix_potential(dr, hq_, [[x.detach() for x in mm] for mm in mom], 1.0), hq_)
checks.append(f'closed-form mixture force against autograd of its potential (R {RS_[-1]}, layer {l0}): relative '
              f'difference {float((f_cf + gU).norm() / f_cf.norm()):.2e}')


def feat_dense(mh):
    def vd(hq, hs):
        V = 0.0
        for k in mh:
            tq, ts = k.th(hq), k.th(hs) @ k.Af.T
            for (Om, beta, w), zq, zk in zip(k.feats, k.zs(hq), k.zs(hs)):
                V = V + (-k.C) * w * (tq @ ts.transpose(1, 2)) * (zq @ zk.transpose(1, 2))
        return V
    return vd


f_dn = KMF.dense_force_t(feat_dense(dr), hb, 1.0)
checks.append(f'cumulative mean of the features against the dense feature sum (R {RS_[-1]}): relative difference '
              f'{float((f_cf - f_dn).norm() / f_dn.norm()):.2e}')
# diagnostic (not a check): how well the drawn features reproduce the exact mixture kernel and its field force
FEATDIAG = []
with torch.no_grad():
    for l in LAYERS:
        h1 = H[l][:1]; ex = mix_dense(FROZEN[('forceM_t', l)])(h1, h1)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool), -1).unsqueeze(0)
        fe = KMF.dense_force_t(mix_dense(FROZEN[('forceM_t', l)]), h1, 1.0)
        for R in RS_:
            for sd in range(SEEDS):
                vf = feat_dense(DRAWS[(R, sd, l)])(h1, h1)
                ff = KMF.mix_force(DRAWS[(R, sd, l)], h1, KMF.mix_moments(DRAWS[(R, sd, l)], h1), 1.0)
                FEATDIAG.append({'layer': l, 'R': R, 'seed': sd,
                                 'kernel_rel_err': float((vf - ex)[mask].norm() / ex[mask].norm()),
                                 'force_rel_err': float((ff[:, 1:] - fe[:, 1:]).norm() / fe[:, 1:].norm())})
fa = KMF.dense_force_t(KERNEL, hb[:1], 1.0); fb = KMF.dense_force(KERNEL, hb[:1], 1.0)
checks.append(f'scaled dense force at s_t = 1 against KM-A\'s dense_force (trained kernel): relative difference '
              f'{float((fa - fb).norm() / fb.norm()):.2e}')
hp = hb[:1].clone(); hp2 = hp.clone(); hp2[:, 300:] += torch.randn_like(hp2[:, 300:])
ca = KMF.mix_force(dr, hp, KMF.mix_moments(dr, hp), 1.0); cb = KMF.mix_force(dr, hp2, KMF.mix_moments(dr, hp2), 1.0)
checks.append(f'causality: mixture field force at positions 0-299 after perturbing 300-511: max |d f| '
              f'{float((ca[:, :300] - cb[:, :300]).abs().max()):.2e}')
for c in checks:
    print('  check:', c, flush=True)

# ---- substitution on the scored windows
def win_band(ce, lo, hi):
    return ce[:, lo:hi].mean(1)


def mse(x):
    return [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))]


c_off = {b: mse(win_band(ce_off - ce_base, *r)) for b, r in {'all': (0, T), **BANDS}.items()}
SUB = {}
for vr in VARIANTS:
    st['mode'] = 'field'
    st['field'] = lambda h_in, l, vr=vr: field_force(h_in, l, vr)
    ce_f = np.zeros((W_, T))
    for i in range(0, W_, BS):
        ce_f[i:i + BS] = ce_of(X[i:i + BS], Y[i:i + BS]).numpy()
        guard(f'substitution {vr}')
    cost = {b: mse(win_band(ce_f - ce_base, *r)) for b, r in {'all': (0, T), **BANDS}.items()}
    rho = {b: 1.0 - cost[b][0] / c_off[b][0] for b in cost}
    SUB[vr] = {'cost': cost, 'rho': rho}
    print(f'  substitution {vr:13s}: cost {cost["all"][0]:+.4f} ({cost["all"][1]:.4f}) nats, rho {rho["all"]:.3f} '
          f'[{time.time() - t0:.0f} s, peak {rss_gb():.1f} GB]', flush=True)
st['mode'] = 'base'

# ---- report
rk = SUB['kernel_t']['rho']['all']
L = [f'Kernel mean-field pair force, test KM-R (repairs of the surrogate): {FOLDER_ARG}',
     f'{W_} scored windows (Probe A\'s); {NF} fit windows between them ({NTR} fit, {NF - NTR} held out); {STEPS} Adam '
     f'steps; M = {MTERMS} terms; R per term {RS_}, {SEEDS} draws; per-t scale s_t = min(t, {KSRC}) / {KSRC}',
     f'distance r of the mixture on the top {PROJ} principal directions of LN(h); share of E|u - u\'|^2 kept: '
     + ', '.join(f'L{l} {PROJS[l][1]:.3f}' for l in LAYERS),
     'lambda per variant (fitted to the routed force on the fit windows): ' + '; '.join(
         f'{vr} ' + ', '.join(f'L{l} {LAM[(vr, l)]:.2f}' for l in LAYERS) for vr in VARIANTS),
     '', 'checks:'] + [f'  {c}' for c in checks]
L += ['', 'fits, held-out windows: relative error of the field force against the teacher (s_t^2-weighted), median cosine']
for l in LAYERS:
    for vr in EXACT:
        r = FITREP[(vr, l)]
        L.append(f'  L{l} {vr:13s}: rel err {r["heldout_rel_err"]:.3f}, cos {r["heldout_cos_median"]:.3f}')
    for vr, j, k in [(vr, j, k) for vr in ('forceM_full_t', 'forceM_t') for j, k in enumerate(SUR[(vr, l)])]:
        terms = ', '.join(f'(c {math.exp(float(k.logc[i])):.3g}, a {math.exp(float(k.loga[i])):.3g}, w {float(k.w[i]):+.3g})'
                          for i in range(len(k.w)))
        L.append(f'      L{l} head {j} {vr} terms: {terms}')
L += ['', 'features against the exact mixture (window 0, pairs s < t): relative error of the kernel, of the field force']
for R in RS_:
    for l in LAYERS:
        xs = [d for d in FEATDIAG if d['R'] == R and d['layer'] == l]
        L.append(f'  R {R} L{l}: kernel ' + ', '.join(f'{d["kernel_rel_err"]:.3f}' for d in xs) + '; force '
                 + ', '.join(f'{d["force_rel_err"]:.3f}' for d in xs))
L += ['', f'pair force off: cost {c_off["all"][0]:+.4f} ({c_off["all"][1]:.4f}) nats per token; by band '
      + ', '.join(f'{b} {c_off[b][0]:+.4f}' for b in BANDS)]
L += ['', 'substitution: the field force in every layer; cost against the trained model, nats per token (se); rho = '
      '1 - cost / cost of the pair force off; frac = rho / rho of kernel_t; cost by band',
      f'  {"variant":13s} {"cost (all)":>16s} {"rho":>7s} {"frac":>6s}   ' + '   '.join(f'cost {b:>7s}' for b in BANDS)]
for vr in VARIANTS:
    r = SUB[vr]
    L.append(f'  {vr:13s} {r["cost"]["all"][0]:+.4f} ({r["cost"]["all"][1]:.4f}) {r["rho"]["all"]:7.3f} '
             f'{r["rho"]["all"] / rk:6.3f}   ' + '   '.join(f'{r["cost"][b][0]:+12.4f}' for b in BANDS))
for R in RS_:
    xs = [SUB[f'rff_{R}_{sd}']['rho']['all'] for sd in range(SEEDS)]
    L.append(f'  R {R} per term over {SEEDS} draws: rho mean {np.mean(xs):.3f}, min {min(xs):.3f}, max {max(xs):.3f}; '
             f'frac mean {np.mean(xs) / rk:.3f}')
L += ['', f'time {time.time() - t0:.0f} s; peak resident memory {rss_gb():.1f} GB']
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'kernel_mean_field_repair_{NAME}.txt').write_text('\n'.join(L) + '\n')
(OUT / f'kernel_mean_field_repair_{NAME}.json').write_text(json.dumps({
    'folder': FOLDER_ARG, 'windows': W_, 'fit_windows': NF, 'steps': STEPS, 'M': MTERMS, 'Rs': RS_, 'seeds': SEEDS,
    'proj': PROJ, 'proj_share': {str(l): PROJS[l][1] for l in LAYERS},
    'lambda': {f'{vr}|{l}': x for (vr, l), x in LAM.items()}, 'checks': checks, 'feature_diagnostic': FEATDIAG,
    'fits': {f'{vr}|{l}': {k: v for k, v in r.items() if k != 'heads'} for (vr, l), r in FITREP.items()},
    'off': c_off, 'substitution': SUB, 'peak_rss_gb': rss_gb()}, indent=1))
print('\n'.join(L))
