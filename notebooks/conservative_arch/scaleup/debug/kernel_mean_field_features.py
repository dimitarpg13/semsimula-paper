#!/usr/bin/env python3
"""Test KM-R2 of the kernel mean-field pair force: random features for the mixture surrogate (2026-12-19;
companion_notes/mean_field/Random_Features_for_the_Kernel_Mean_Field_Mixture.md, calls KF1-KF8).

    python3 kernel_mean_field_features.py OUT FOLDER [ckpt=<file>] [val=<tokens.npy>] [threads=8] [name=<stem>]
                                          [windows=64] [fitwin=40] [steps=300] [R=256] [Rsmall=64] [Rbig=1024]
                                          [seeds=3] [kappa=2] [pairs=150000] [rss_gb=20] [smoke=1]

KM-R found that the three-term mixture, fitted to the router-free kernel's force and evaluated exactly, carries the
kernel's value, and that its random features lose all of it on F3.1. KM-R2 asks why and tests cures:

  narrowness  nu_m = c_m D~ + a_m r~^2 per term, with D~ the head's median squared type distance and r~^2 the layer's
              median squared (projected) distance over the pairs s < t of the first fit window: the term is e^-nu_m at
              a pair at the median distances. Features estimate a Gaussian with an absolute error ~ 1/sqrt(R), so their
              relative error grows as e^nu / sqrt(R).
  variants    kernel_t         the teacher (router-free trained kernel, per-t scale);
              forceM_t         KM-R's fit, repeated with KM-R's code and seeds, exact;
              capM_t           the same fit with every term capped at nu <= kappa after each step, exact;
              rff_R_s          forceM_t, R features per term, KM-R's draws (seed 100 s + head);
              orf_R_s          forceM_t, R orthogonal features per term (Yu et al. 2016);
              rff_Rbig_s       forceM_t, Rbig features per term;
              rffcap_R_s       capM_t, R features per term;
              rffit_R_s        fitted THROUGH draw s of rff_R_s: the frequencies Omega_m = G_m diag(sqrt(2c), sqrt(2a))
                               are recomputed from the parameters, so the loss (the features' closed-form force against
                               the teacher) reaches A, w and both bandwidths;
              rffit_Rsmall_s   the same through a draw of Rsmall features per term (KM-R's rff_64 draws).
  scoring     as KM-R (Probe A's 64 windows; rho by band); per-window costs kept, for paired differences.

Checks before any reading: a fixed draw against KM-R's MixHead.draw with the same seed; the closed-form force of an
orthogonal draw against autograd of its potential; orthogonality of the orthogonal draws; their cumulative mean against
the dense feature sum; causality of a fitted draw's field; the fit-through gradient in a log bandwidth against a finite
difference; the largest narrowness after the capped fit. A pair fit whose search over log c ends at its upper bound
(the type factor flat in c on the sampled pairs; a term there has no gradient in c) starts the fits from the trained
head's c(0) instead; each case is reported. No fitted term of KM-R2 on the OpenWebText models sits at that bound, as
one started there would, so their numbers are unchanged. smoke=1: 8 scored windows, 6 fit
windows, 10 steps, R = 16, Rsmall = 8, Rbig = 64, one draw, for a plumbing check only.
Writes OUT/kernel_mean_field_features_<name>.txt, .json and _params.pt.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

DBG = Path(__file__).resolve().parent
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
SMOKE = OPTS.get('smoke') == '1'
NF = int(OPTS.get('fitwin', 6 if SMOKE else 40))
STEPS = int(OPTS.get('steps', 10 if SMOKE else 300))
MTERMS, PROJ, KSRC = 3, 32, 16
KAPPA = float(OPTS.get('kappa', 2.0))
RMAIN = int(OPTS.get('R', 16 if SMOKE else 256))
RSMALL = int(OPTS.get('Rsmall', 8 if SMOKE else 64))
RBIG = int(OPTS.get('Rbig', 64 if SMOKE else 1024))
SEEDS = int(OPTS.get('seeds', 1 if SMOKE else 3))
NAME = OPTS.get('name', 'model') + ('_smoke' if SMOKE else '')
FOLDER_ARG = sys.argv[2]

# ---- the model and Probe A's windows, built exactly as kernel_mean_field_probe.py builds them (as in KM-R)
src = (DBG / 'kernel_mean_field_probe.py').read_text()
src = src[:src.index('# ---- the base pass')]
pass_on = {k: v for k, v in OPTS.items() if k in ('ckpt', 'val', 'threads', 'windows', 'pairs', 'rss_gb', 'smoke')}
pass_on.setdefault('rss_gb', '20')
sys.argv = [str(DBG / 'kernel_mean_field_probe.py'), sys.argv[1], sys.argv[2]] + [f'{k}={v}' for k, v in pass_on.items()]
G = {'__name__': 'kmf_features', '__file__': str(DBG / 'kernel_mean_field_probe.py')}
exec(compile(src, str(DBG / 'kernel_mean_field_probe.py'), 'exec'), G)
KMF, m, st, ce_of, s_layer, heads, guard, rss_gb = (G[k] for k in ('KMF', 'm', 'st', 'ce_of', 's_layer', 'heads',
                                                                     'guard', 'rss_gb'))
X, Y, T, W_, BS, BANDS, v, starts, OUT = (G[k] for k in ('X', 'Y', 'T', 'W_', 'BS', 'BANDS', 'v', 'starts', 'OUT'))
NPAIRS = G['NPAIRS']
t0 = time.time()
torch.manual_seed(0)
S_T = KMF.source_scale(T, KSRC)
S3 = S_T.view(1, T, 1)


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


# ---- base passes: the scored windows (Probe A's) and the fit windows (between them), as KM-R
H, Fm, ce_base, ce_off = record(X, Y, True)
LAYERS = sorted(H)
grid = np.linspace(0, len(v) - (T + 1), 64).astype(np.int64)
fs = grid[np.round(np.linspace(0, 62, NF)).astype(int)] + (grid[1] - grid[0]) // 2
assert np.abs(fs[:, None] - grid[None, :]).min() > T + 1, 'a fit window overlaps a scored window'
XYf = np.stack([v[s:s + T + 1] for s in fs]); Xf, Yf = XYf[:, :T], XYf[:, 1:]
Hf, Fmf, _, _ = record(Xf, Yf, False)
NTR = NF - max(1, NF // 8)
print(f'base passes done ({time.time() - t0:.0f} s, peak {rss_gb():.1f} GB); layers {LAYERS}; fit windows {NF} '
      f'({NTR} fit, {NF - NTR} held out)', flush=True)

KERNEL = KMF.trained_dense(heads)


def kernel_mean_force(h):
    return torch.cat([KMF.dense_force(KERNEL, h[i:i + 1].detach(), 1.0) for i in range(len(h))]).detach()


def lam_fit(u, l):
    base = s_layer(l) * u
    return float((base * Fmf[l]).sum() / (base * base).sum())


def pca_proj(h, p):
    u = torch.nn.functional.layer_norm(h, (h.shape[-1],)) if getattr(heads[0], 'ln_before_distance', False) else h
    u = u.reshape(-1, u.shape[-1]).double(); u = u - u.mean(0)
    ev, V = torch.linalg.eigh(u.T @ u / len(u))
    ev, V = ev.flip(0), V.flip(1)
    return V[:, :p].T.float().contiguous(), float(ev[:p].sum() / ev.sum())


PROJS = {l: pca_proj(Hf[l][:NTR], PROJ) for l in LAYERS}
TEACH = {l: kernel_mean_force(Hf[l]) for l in LAYERS}
guard('teacher')
print(f'teacher done ({time.time() - t0:.0f} s, peak {rss_gb():.1f} GB)', flush=True)

# ---- the medians that define the narrowness: pairs s < t of the first fit window
LOWER = torch.tril(torch.ones(T, T, dtype=torch.bool), -1)
DMED, RMED, DPAIR, RPAIR = {}, {}, {}, {}
with torch.no_grad():
    for l in LAYERS:
        h1 = Hf[l][0]
        DPAIR[l] = [torch.cdist(hd.W_l(h1), hd.W_l(h1)).pow(2)[LOWER] for hd in heads]
        DMED[l] = [float(x.median()) for x in DPAIR[l]]
        u1 = KMF.MixHead(heads[0], None, None, None, None, P=PROJS[l][0]).u(h1)
        RPAIR[l] = torch.cdist(u1, u1).pow(2)[LOWER]
        RMED[l] = float(RPAIR[l].median())
print('medians: ' + '; '.join(f'L{l} type ' + ', '.join(f'{x:.3g}' for x in DMED[l]) + f', distance {RMED[l]:.3g}'
                              for l in LAYERS), flush=True)


def nu_of(k, l, j):
    with torch.no_grad():
        return (torch.exp(k.logc) * DMED[l][j] + torch.exp(k.loga) * RMED[l]).tolist()


# ---- the fixed draws: one class for fixed and fitted parameters
class FitFeat(KMF.MixHead):
    """the mixture with one fixed draw per term: standard normal directions G_m (R x (d_l + p)) and phases beta_m. The
    frequencies Omega_m = G_m diag(sqrt(2 c_m) 1_{d_l}, sqrt(2 a_m) 1_p) are recomputed from the parameters at every
    call, so a loss on the features' force reaches A, w and both bandwidths. G_m None: a constant term."""

    def __init__(self, hd, A, logc, loga, w, P, R, Gs, betas):
        super().__init__(hd, A, logc, loga, w, P=P)
        self.R, self.G, self.beta = R, Gs, betas
        self.dl = hd.W_l.out_features

    @property
    def Af(self):
        return self.A

    @property
    def feats(self):
        out = []
        for i, (Gm, bm) in enumerate(zip(self.G, self.beta)):
            if Gm is None:
                out.append((None, None, self.w[i])); continue
            sc = torch.cat([torch.sqrt(2 * torch.exp(self.logc[i])).expand(self.dl),
                            torch.sqrt(2 * torch.exp(self.loga[i])).expand(Gm.shape[1] - self.dl)])
            out.append((Gm * sc, bm, self.w[i]))
        return out

    def sub(self, i):
        """term i alone."""
        return FitFeat(self.hd, self.A, self.logc[i:i + 1], self.loga[i:i + 1], self.w[i:i + 1], self.P, self.R,
                       [self.G[i]], [self.beta[i]])


def _dims(k):
    return k.hd.W_l.out_features, (k.hd.W_l.in_features if k.P is None else k.P.shape[0])


def gauss_draw(k, R, seed):
    """the same generator sequence as KMF.MixHead.draw, so seed 100 s + j gives KM-R's draw."""
    g = torch.Generator().manual_seed(seed); dl, du = _dims(k); Gs, Bs = [], []
    for i in range(len(k.w)):
        if float(torch.exp(k.logc[i])) < 1e-8 and float(torch.exp(k.loga[i])) < 1e-8:
            Gs.append(None); Bs.append(None); continue
        Gs.append(torch.cat([torch.randn(R, dl, generator=g), torch.randn(R, du, generator=g)], 1))
        Bs.append(torch.rand(R, generator=g) * (2 * math.pi))
    return Gs, Bs


def orth_draw(k, R, seed):
    """orthogonal random features: blocks of n = d_l + p orthonormal rows (Haar, from the QR of a Gaussian matrix),
    each row rescaled to the length of an independent Gaussian n-vector."""
    g = torch.Generator().manual_seed(seed); dl, du = _dims(k); n = dl + du; Gs, Bs = [], []
    for i in range(len(k.w)):
        if float(torch.exp(k.logc[i])) < 1e-8 and float(torch.exp(k.loga[i])) < 1e-8:
            Gs.append(None); Bs.append(None); continue
        rows = []
        while sum(len(r) for r in rows) < R:
            Q, Rr = torch.linalg.qr(torch.randn(n, n, generator=g))
            Q = Q * torch.sign(torch.diagonal(Rr)).unsqueeze(0)
            rows.append(Q * torch.randn(n, n, generator=g).norm(dim=1, keepdim=True))
        Gs.append(torch.cat(rows)[:R].contiguous()); Bs.append(torch.rand(R, generator=g) * (2 * math.pi))
    return Gs, Bs


def feats_of(mh, R, seed_base, orth=False, trainable=False):
    out = []
    for j, k in enumerate(mh):
        Gs, Bs = (orth_draw if orth else gauss_draw)(k, R, seed_base + j)
        if trainable:
            ps = [torch.nn.Parameter(x.detach().clone()) for x in (k.A, k.logc, k.loga, k.w)]
        else:
            ps = [x.detach().clone() for x in (k.A, k.logc, k.loga, k.w)]
        out.append(FitFeat(k.hd, *ps, k.P, R, Gs, Bs))
    return out


def frozen_feats(mh):
    return [FitFeat(k.hd, k.A.detach().clone(), k.logc.detach().clone(), k.loga.detach().clone(), k.w.detach().clone(),
                    k.P, k.R, k.G, k.beta) for k in mh]


def feat_force(mh, h, chunk=4):
    """the features' closed-form field force (unscaled), head by head and in chunks of windows (memory)."""
    out = []
    for i in range(0, len(h), chunk):
        hb = h[i:i + chunk]; f = 0.0
        for k in mh:
            f = f + KMF.mix_force([k], hb, KMF.mix_moments([k], hb), 1.0)
        out.append(f)
    return torch.cat(out) if len(out) > 1 else out[0]


def mix_dense(mh):
    def vd(hq, hs):
        return sum(k.dense_v(hq, hs) for k in mh)
    return vd


def exact_force(mh, h, train=False):
    if train:
        return KMF.dense_force_t(mix_dense(mh), h, 1.0, create_graph=True)
    return torch.cat([KMF.dense_force_t(mix_dense(mh), h[i:i + 1], 1.0) for i in range(len(h))]).detach()


def rel_err(f, t):
    w = S_T.view(1, T, 1) ** 2
    return float(((f - t) ** 2 * w).sum() / ((t ** 2) * w).sum())


def cos_med(f, t):
    c = torch.nn.functional.cosine_similarity(f[:, 1:].reshape(-1, f.shape[-1]), t[:, 1:].reshape(-1, t.shape[-1]), dim=-1)
    return float(c.median())


def plain_err(f, e):
    return float((f[:, 1:] - e[:, 1:]).norm() / e[:, 1:].norm())


# ---- the fits (KM-R's procedure; force_fn exact or through the features; project = the cap)
LR = 3e-3


def groups_of(mh):
    out = []
    for k in mh:
        out.append(([k.A], LR * float(k.A.detach().pow(2).mean().sqrt())))
        out.append(([k.w], LR * float(k.w.detach().abs().max())))
        out.append(([k.logc] + ([k.loga] if k.loga.requires_grad else []), 10 * LR))
    return out


def cap_(mh, l, j0=0):
    with torch.no_grad():
        for j, k in enumerate(mh, start=j0):
            nu = torch.exp(k.logc) * DMED[l][j] + torch.exp(k.loga) * RMED[l]
            sh = torch.clamp(torch.log(nu / KAPPA), min=0.0)
            k.logc.sub_(sh); k.loga.sub_(sh)


def cap_init_(mh, l):
    """the cap at the start of a capped fit: each capped term's weight is rescaled so that the term's mean over the
    pairs s < t of the first fit window is unchanged (a widened term would otherwise start up to e^(nu - kappa) times
    too large, more than 300 steps at KM-R's step sizes can undo)."""
    with torch.no_grad():
        for j, k in enumerate(mh):
            def gmean():
                return torch.stack([torch.exp(-torch.exp(k.logc[i]) * DPAIR[l][j] - torch.exp(k.loga[i]) * RPAIR[l]).mean()
                                    for i in range(len(k.w))])
            before = gmean(); cap_([k], l, j0=j); after = gmean()
            k.w.mul_(before / after.clamp_min(1e-30))


def fit(mh, l, tag, through_features=False, project=None):
    if project:
        cap_init_(mh, l)
    groups = groups_of(mh)
    opt = torch.optim.Adam([{'params': ps, 'lr': lr} for ps, lr in groups])
    params = [q for ps, _ in groups for q in ps]
    g = torch.Generator().manual_seed(11)
    w = S_T.view(1, T, 1) ** 2
    hist, best = [], (float('inf'), None)
    for it in range(STEPS):
        idx = torch.randint(NTR, (2,), generator=g)
        h = Hf[l][idx]; tgt = TEACH[l][idx]
        f = feat_force(mh, h) if through_features else exact_force(mh, h, train=True)
        loss = ((f - tgt) ** 2 * w).sum() / ((tgt ** 2) * w).sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if project:
            project(mh, l)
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
        ho = feat_force(mh, Hf[l][NTR:NF]) if through_features else exact_force(mh, Hf[l][NTR:NF])
    return {'train_loss_last': float(np.mean(hist[-20:])), 'train_loss_best': best[0],
            'heldout_rel_err': rel_err(ho, TEACH[l][NTR:NF]), 'heldout_cos_median': cos_med(ho, TEACH[l][NTR:NF]),
            'nu': [nu_of(k, l, j) for j, k in enumerate(mh)],
            'terms': [[(float(torch.exp(k.logc[i])), float(torch.exp(k.loga[i])), float(k.w[i])) for i in range(len(k.w))]
                      for k in mh]}


HEAD_PARAMS = [p for hd in heads for p in hd.parameters() if p.requires_grad]
for p in HEAD_PARAMS:
    p.requires_grad_(False)
SUR, FITREP, C_FALLBACK = {}, {}, []
gp = torch.Generator().manual_seed(7)

for l in LAYERS:
    # KM-R's pair fit (the initial values of the mixture), with KM-R's generator sequence
    hf = Hf[l][:NTR]
    tt = torch.randint(1, T, (NPAIRS,), generator=gp); ss = (torch.rand(NPAIRS, generator=gp) * tt).long()
    ww = torch.randint(NTR, (NPAIRS,), generator=gp)
    hq, hs = hf[ww, tt], hf[ww, ss]
    n_fit = (2 * NPAIRS) // 3
    p1 = []
    for j, hd in enumerate(heads):
        A, c, rho, rep = KMF.fit_head(hd, hq, hs, n_fit)
        if c > 0.5e3:
            # the search over log c in [1e-6, 1e3] ended at its upper bound: on the sampled pairs the head's type factor
            # is flat in c (Phi ~ 0 at every pair when the layer's type distances are large against the head's width),
            # and a term at c = 1e3 is zero at every pair, with no gradient in c. Start instead from the trained head's
            # own c at D = 0. (At the lower bound the factor is ~1 and the gradient is not zero: that end is kept.)
            with torch.no_grad():
                lin1, lin2 = hd.phi_c_net[0], hd.phi_c_net[2]
                c_net0 = float(torch.nn.functional.softplus(lin2(torch.nn.functional.gelu(lin1(torch.zeros(1, 1))))))
            C_FALLBACK.append({'layer': l, 'head': j, 'c_search': c, 'c_start': c_net0})
            print(f'  pair fit L{l} head {j}: the search over log c ended at its upper bound (c {c:.3g}); the fit starts from '
                  f'the trained head\'s c(0) = {c_net0:.4g}', flush=True)
            c = c_net0
        p1.append((A.clone(), c, rho))
    with torch.no_grad():
        u_ = KMF.MixHead(heads[0], None, None, None, None, P=PROJS[l][0]).u(hf[:1])
        rr_med = float(torch.cdist(u_[0], u_[0]).pow(2).median())          # KM-R's initial distance scale

    def init_mix():
        fM = []
        for hd, (A, c, rho) in zip(heads, p1):
            c0 = float(torch.exp(torch.tensor([math.log(c)]))[0])           # KM-R's float32 round trip
            a0 = 1.0 / max(rr_med, 1e-6)
            lc = [math.log(c0), math.log(c0), math.log(max(c0, 1e-6) * 1e-3)][:MTERMS]
            la = [math.log(a0 * 1e-3), math.log(a0), math.log(a0 * 1e-3)][:MTERMS]
            wv = [rho, 0.5 * rho, 0.0][:MTERMS]
            fM.append(KMF.MixHead(hd, torch.nn.Parameter(A.clone()), torch.nn.Parameter(torch.tensor(lc)),
                                  torch.nn.Parameter(torch.tensor(la)), torch.nn.Parameter(torch.tensor(wv)),
                                  P=PROJS[l][0]))
        return fM

    for vr, proj in (('forceM_t', None), ('capM_t', cap_)):
        mh = init_mix()
        FITREP[(vr, l)] = fit(mh, l, vr, project=proj)
        SUR[(vr, l)] = mh
    print(f'exact fits L{l} done ({time.time() - t0:.0f} s, peak {rss_gb():.1f} GB): ' + '; '.join(
        f'{vr} held-out rel err {FITREP[(vr, l)]["heldout_rel_err"]:.3f}, largest nu '
        f'{max(max(x) for x in FITREP[(vr, l)]["nu"]):.2f}' for vr in ('forceM_t', 'capM_t')), flush=True)

FROZEN = {(vr, l): [KMF.MixHead(k.hd, k.A.detach(), k.logc.detach(), k.loga.detach(), k.w.detach(), P=k.P)
                    for k in SUR[(vr, l)]] for (vr, l) in SUR}

# ---- the feature variants
FEAT = {}
for l in LAYERS:
    for sd in range(SEEDS):
        FEAT[(f'rff_{RMAIN}_{sd}', l)] = feats_of(FROZEN[('forceM_t', l)], RMAIN, 100 * sd)
        FEAT[(f'orf_{RMAIN}_{sd}', l)] = feats_of(FROZEN[('forceM_t', l)], RMAIN, 20000 + 100 * sd, orth=True)
        FEAT[(f'rff_{RBIG}_{sd}', l)] = feats_of(FROZEN[('forceM_t', l)], RBIG, 10000 + 100 * sd)
        FEAT[(f'rffcap_{RMAIN}_{sd}', l)] = feats_of(FROZEN[('capM_t', l)], RMAIN, 30000 + 100 * sd)

# the fit-through gradient check (before the fits change anything): d loss / d log c of head 0, term 0
_l0 = LAYERS[0]
_ff = feats_of(FROZEN[('forceM_t', _l0)], RMAIN, 0, trainable=True)
_h, _t = Hf[_l0][:2], TEACH[_l0][:2]
_w = S_T.view(1, T, 1) ** 2


def _loss():
    f = feat_force(_ff, _h)
    return ((f - _t) ** 2 * _w).sum() / ((_t ** 2) * _w).sum()


_L = _loss(); _gc, = torch.autograd.grad(_L, _ff[0].logc)
_eps = 1e-2
with torch.no_grad():
    _ff[0].logc[0] += _eps; Lp = float(_loss()); _ff[0].logc[0] -= 2 * _eps; Lm = float(_loss()); _ff[0].logc[0] += _eps
FD_CHECK = (float(_gc[0]), (Lp - Lm) / (2 * _eps))
del _ff

for l in LAYERS:
    for R_, tag in ((RMAIN, 'rffit'), (RSMALL, 'rffit')):
        for sd in range(SEEDS):
            vr = f'{tag}_{R_}_{sd}'
            mh = feats_of(FROZEN[('forceM_t', l)], R_, 100 * sd, trainable=True)
            FITREP[(vr, l)] = fit(mh, l, vr, through_features=True)
            FEAT[(vr, l)] = frozen_feats(mh)
    print(f'fits through the features L{l} done ({time.time() - t0:.0f} s, peak {rss_gb():.1f} GB): ' + '; '.join(
        f'{vr} {FITREP[(vr, l)]["heldout_rel_err"]:.3f}' for vr in [f'rffit_{R_}_{sd}' for R_ in (RMAIN, RSMALL)
                                                                     for sd in range(SEEDS)]), flush=True)

for p in HEAD_PARAMS:
    p.requires_grad_(True)

FAMILIES = {'rff_main': [f'rff_{RMAIN}_{sd}' for sd in range(SEEDS)],
            'orf_main': [f'orf_{RMAIN}_{sd}' for sd in range(SEEDS)],
            'rff_big': [f'rff_{RBIG}_{sd}' for sd in range(SEEDS)],
            'rffcap_main': [f'rffcap_{RMAIN}_{sd}' for sd in range(SEEDS)],
            'rffit_main': [f'rffit_{RMAIN}_{sd}' for sd in range(SEEDS)],
            'rffit_small': [f'rffit_{RSMALL}_{sd}' for sd in range(SEEDS)]}
FEATVARS = [vr for f in FAMILIES.values() for vr in f]
VARIANTS = ['kernel_t', 'forceM_t', 'capM_t'] + FEATVARS


def unscaled(h, l, vr):
    if vr == 'kernel_t':
        return S3 * kernel_mean_force(h)
    if vr in ('forceM_t', 'capM_t'):
        return S3 * exact_force(FROZEN[(vr, l)], h)
    with torch.no_grad():
        return S3 * feat_force(FEAT[(vr, l)], h)


LAM = {}
for vr in VARIANTS:
    for l in LAYERS:
        u = S3 * TEACH[l] if vr == 'kernel_t' else unscaled(Hf[l], l, vr)
        LAM[(vr, l)] = lam_fit(u, l)
    guard(f'lambda {vr}')
print(f'lambda done ({time.time() - t0:.0f} s)', flush=True)


def field_force(h_in, l, vr):
    return LAM[(vr, l)] * s_layer(l) * unscaled(h_in.detach(), l, vr)


# ---- checks
checks = []
l0 = LAYERS[0]; hb = H[l0][:2]
ref = [KMF.MixHead(k.hd, k.A, k.logc, k.loga, k.w, P=k.P).draw(RMAIN, j) for j, k in enumerate(FROZEN[('forceM_t', l0)])]
with torch.no_grad():
    fa = feat_force(FEAT[(f'rff_{RMAIN}_0', l0)], hb); fb = KMF.mix_force(ref, hb, KMF.mix_moments(ref, hb), 1.0)
checks.append(f'fixed draw (FitFeat) against KM-R\'s MixHead.draw with the same seed (R {RMAIN}, layer {l0}): force '
              f'relative difference {float((fa - fb).norm() / fb.norm()):.2e}')
dr = FEAT[(f'orf_{RMAIN}_0', l0)]
with torch.no_grad():
    mom = KMF.mix_moments(dr, hb); f_cf = KMF.mix_force(dr, hb, mom, 1.0)
with torch.enable_grad():
    hq_ = hb.clone().requires_grad_(True)
    gU, = torch.autograd.grad(KMF.mix_potential(dr, hq_, [[x.detach() for x in mm] for mm in mom], 1.0), hq_)
checks.append(f'closed-form force of an orthogonal draw against autograd of its potential (R {RMAIN}, layer {l0}): '
              f'relative difference {float((f_cf + gU).norm() / f_cf.norm()):.2e}')
Gb = dr[0].G[0]; n_ = Gb.shape[1]; blk = Gb[:min(n_, len(Gb))]
gram = blk @ blk.T; offd = (gram - torch.diag(torch.diagonal(gram))).abs().max() / torch.diagonal(gram).mean()
checks.append(f'orthogonal draw (head 0, term 0, first block): largest off-diagonal of the Gram matrix / mean squared '
              f'row length {float(offd):.2e}; mean squared row length over all rows {float(Gb.pow(2).sum(1).mean()):.1f} '
              f'(n = {n_})')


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
checks.append(f'cumulative mean of an orthogonal draw\'s features against the dense feature sum: relative difference '
              f'{float((f_cf - f_dn).norm() / f_dn.norm()):.2e}')
fit0 = FEAT[(f'rffit_{RMAIN}_0', l0)]
hp = hb[:1].clone(); hp2 = hp.clone(); hp2[:, 300:] += torch.randn_like(hp2[:, 300:])
with torch.no_grad():
    ca = feat_force(fit0, hp); cb = feat_force(fit0, hp2)
checks.append(f'causality: field force of a draw fitted through (rffit_{RMAIN}_0) at positions 0-299 after perturbing '
              f'300-511: max |d f| {float((ca[:, :300] - cb[:, :300]).abs().max()):.2e}')
checks.append(f'fit-through gradient in log c (head 0, term 0, layer {l0}) against a central finite difference (step '
              f'{_eps}): autograd {FD_CHECK[0]:.4e}, finite difference {FD_CHECK[1]:.4e}, relative difference '
              f'{abs(FD_CHECK[0] - FD_CHECK[1]) / max(abs(FD_CHECK[1]), 1e-30):.2e}')
numax = max(max(x) for l in LAYERS for x in FITREP[('capM_t', l)]['nu'])
checks.append(f'capped fit: largest narrowness after the fit {numax:.4f} (kappa {KAPPA})')
for c in checks:
    print('  check:', c, flush=True)

# ---- diagnostics (not checks): per-term errors of the features, and per-layer errors of every feature variant
TERMDIAG = {}
DIAG = []
with torch.no_grad():
    for l in LAYERS:
        h1 = H[l][:1]
        fteach = S3 * kernel_mean_force(h1)
        for base, fam in (('forceM_t', 'rff_main'), ('capM_t', 'rffcap_main')):
            ex = FROZEN[(base, l)]
            for j, k in enumerate(ex):
                for i in range(len(k.w)):
                    se = KMF.MixHead(k.hd, k.A, k.logc[i:i + 1], k.loga[i:i + 1], k.w[i:i + 1], P=k.P)
                    fe = KMF.dense_force_t(mix_dense([se]), h1, 1.0)
                    errs, sq = [], []
                    for vr in FAMILIES[fam]:
                        sf = FEAT[(vr, l)][j].sub(i)
                        ff = KMF.mix_force([sf], h1, KMF.mix_moments([sf], h1), 1.0)
                        errs.append(plain_err(ff, fe)); sq.append(float((ff[:, 1:] - fe[:, 1:]).pow(2).sum()))
                    TERMDIAG.setdefault(base, []).append({
                        'layer': l, 'head': j, 'term': i, 'nu': nu_of(k, l, j)[i], 'rel_err': errs,
                        'rel_err_mean': float(np.mean(errs)), 'sq_err_mean': float(np.mean(sq)),
                        'exact_norm': float(fe[:, 1:].norm())})
        for fam, vrs in FAMILIES.items():
            base = 'capM_t' if fam == 'rffcap_main' else 'forceM_t'
            fe = KMF.dense_force_t(mix_dense(FROZEN[(base, l)]), h1, 1.0)
            for vr in vrs:
                ff = feat_force(FEAT[(vr, l)], h1)
                DIAG.append({'layer': l, 'family': fam, 'variant': vr,
                             'err_vs_exact': None if fam.startswith('rffit') else plain_err(ff, fe),
                             'err_vs_teacher': rel_err(S3 * ff, fteach)})
        guard(f'diagnostics layer {l}')
SPEAR = {}
for base, rows in TERMDIAG.items():
    nus = [r['nu'] for r in rows]; es = [r['rel_err_mean'] for r in rows]
    SPEAR[base] = float(spearmanr(nus, es).correlation) if len(rows) > 2 else float('nan')

# ---- substitution on the scored windows; per-window costs kept
def win_band(ce, lo, hi):
    return ce[:, lo:hi].mean(1)


def mse(x):
    return [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))]


c_off = {b: mse(win_band(ce_off - ce_base, *r)) for b, r in {'all': (0, T), **BANDS}.items()}
SUB, PW = {}, {}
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
    PW[vr] = win_band(ce_f - ce_base, 0, T)
    print(f'  substitution {vr:14s}: cost {cost["all"][0]:+.4f} ({cost["all"][1]:.4f}) nats, rho {rho["all"]:.3f} '
          f'[{time.time() - t0:.0f} s, peak {rss_gb():.1f} GB]', flush=True)
st['mode'] = 'base'
CO = c_off['all'][0]


def fam_rho(fam):
    return float(np.mean([SUB[vr]['rho']['all'] for vr in FAMILIES[fam]]))


def pdiff(a, b):
    """paired difference in rho of the mean per-window cost of the variants a against b (lists): mean, se."""
    ca = np.mean([PW[x] for x in a], 0); cb = np.mean([PW[x] for x in b], 0); d = -(ca - cb) / CO
    return [float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))]


PAIRS = {'forceM_t - kernel_t': (['forceM_t'], ['kernel_t']), 'capM_t - forceM_t': (['capM_t'], ['forceM_t']),
         'rffcap - capM_t': (FAMILIES['rffcap_main'], ['capM_t']),
         'rffit - rff': (FAMILIES['rffit_main'], FAMILIES['rff_main']),
         'rffit_small - rffit': (FAMILIES['rffit_small'], FAMILIES['rffit_main']),
         'orf - rff': (FAMILIES['orf_main'], FAMILIES['rff_main']),
         'rff_big - rff': (FAMILIES['rff_big'], FAMILIES['rff_main'])}
for sd in range(SEEDS):
    PAIRS[f'rffit_{RMAIN}_{sd} - rff_{RMAIN}_{sd}'] = ([f'rffit_{RMAIN}_{sd}'], [f'rff_{RMAIN}_{sd}'])
PD = {k: pdiff(*ab) for k, ab in PAIRS.items()}


def spread(fam):
    xs = [SUB[vr]['rho']['all'] for vr in FAMILIES[fam]]
    return float(max(xs) - min(xs))


l1 = LAYERS[-1]
CALLQ = {
    'KF1 Spearman (forceM_t terms, nu vs rel err)': SPEAR.get('forceM_t'),
    'KF2 capM_t / forceM_t': SUB['capM_t']['rho']['all'] / SUB['forceM_t']['rho']['all'],
    f'KF3 rffcap error vs capM_t, layer {l1}': float(np.mean([d['err_vs_exact'] for d in DIAG
                                                             if d['family'] == 'rffcap_main' and d['layer'] == l1])),
    'KF4 rffit_main rho': fam_rho('rffit_main'), 'KF5 rffit_small rho': fam_rho('rffit_small'),
    'KF6 orf - rff': fam_rho('orf_main') - fam_rho('rff_main'), 'KF7 rff_big rho': fam_rho('rff_big'),
    'KF8 spread rffit / spread rff': spread('rffit_main') / max(spread('rff_main'), 1e-12)}

# KM-R's numbers on the same model, for the repeat
KMR = OUT / f'kernel_mean_field_repair_{NAME}.json'
REPEAT = None
if KMR.exists():
    kr = json.loads(KMR.read_text())['substitution']
    REPEAT = {vr: (kr[vr]['rho']['all'], SUB[vr]['rho']['all']) for vr in ['kernel_t', 'forceM_t'] + FAMILIES['rff_main']
              if vr in kr}

# ---- report
L = [f'Kernel mean-field pair force, test KM-R2 (random features for the mixture): {FOLDER_ARG}',
     f'{W_} scored windows (Probe A\'s); {NF} fit windows ({NTR} fit, {NF - NTR} held out); {STEPS} Adam steps; '
     f'M = {MTERMS}; projection {PROJ} (share kept ' + ', '.join(f'L{l} {PROJS[l][1]:.3f}' for l in LAYERS) +
     f'); R {RMAIN}, Rsmall {RSMALL}, Rbig {RBIG}; {SEEDS} draws; kappa {KAPPA}',
     'median squared distances over the pairs s < t of the first fit window: ' + '; '.join(
         f'L{l} type (per head) ' + ', '.join(f'{x:.3g}' for x in DMED[l]) + f', distance {RMED[l]:.3g}' for l in LAYERS),
     '', 'checks:'] + [f'  {c}' for c in checks]
L += ['', 'pair fits whose search over log c ended at its upper bound (the fits start from the trained head\'s c(0)): ' + (
    '; '.join(f"L{x['layer']} head {x['head']} (search {x['c_search']:.3g}, start {x['c_start']:.4g})" for x in C_FALLBACK)
    or 'none')]
if REPEAT:
    L += ['', 'repeat of KM-R on this model (rho, KM-R then KM-R2): ' + '; '.join(
        f'{vr} {a:.3f}, {b:.3f}' for vr, (a, b) in REPEAT.items())]
L += ['', 'fits, held-out windows: relative error of the field force against the teacher (s_t^2-weighted), median cosine; '
      'terms (c, a, w, narrowness nu)']
for l in LAYERS:
    for vr in ['forceM_t', 'capM_t'] + FAMILIES['rffit_main'] + FAMILIES['rffit_small']:
        r = FITREP[(vr, l)]
        L.append(f'  L{l} {vr:14s}: rel err {r["heldout_rel_err"]:.3f}, cos {r["heldout_cos_median"]:.3f}')
        if vr in ('forceM_t', 'capM_t', f'rffit_{RMAIN}_0'):
            for j, (tm, nu) in enumerate(zip(r['terms'], r['nu'])):
                L.append(f'      head {j}: ' + ', '.join(f'(c {c:.3g}, a {a:.3g}, w {w:+.3g}, nu {n:.2f})'
                                                       for (c, a, w), n in zip(tm, nu)))
L += ['', 'features per term against the term\'s exact force (scored window 0): narrowness, relative error per draw']
for base, rows in TERMDIAG.items():
    L.append(f'  {base} (Spearman of nu against the mean relative error over its {len(rows)} terms: {SPEAR[base]:.3f})')
    for r in rows:
        L.append(f'    L{r["layer"]} head {r["head"]} term {r["term"]}: nu {r["nu"]:6.2f}; rel err ' +
                 ', '.join(f'{e:.3f}' for e in r['rel_err']))
L += ['', 'features per layer (scored window 0): relative error against the exact mixture of the same parameters; '
      's_t^2-weighted relative error against the teacher']
for fam, vrs in FAMILIES.items():
    for l in LAYERS:
        ds = [d for d in DIAG if d['family'] == fam and d['layer'] == l]
        ee = ', '.join('-' if d['err_vs_exact'] is None else f'{d["err_vs_exact"]:.3f}' for d in ds)
        L.append(f'  {fam:12s} L{l}: vs exact {ee}; vs teacher ' + ', '.join(f'{d["err_vs_teacher"]:.3f}' for d in ds))
L += ['', f'pair force off: cost {c_off["all"][0]:+.4f} ({c_off["all"][1]:.4f}) nats per token; by band '
      + ', '.join(f'{b} {c_off[b][0]:+.4f}' for b in BANDS)]
L += ['', 'substitution: the field force in every layer; cost against the trained model, nats per token (se); rho = '
      '1 - cost / cost of the pair force off; lambda per layer; cost by band',
      f'  {"variant":14s} {"cost (all)":>16s} {"rho":>7s}  {"lambda":>13s}   ' + '   '.join(f'cost {b:>7s}' for b in BANDS)]
for vr in VARIANTS:
    r = SUB[vr]
    L.append(f'  {vr:14s} {r["cost"]["all"][0]:+.4f} ({r["cost"]["all"][1]:.4f}) {r["rho"]["all"]:7.3f}  ' +
             '/'.join(f'{LAM[(vr, l)]:.2f}' for l in LAYERS).rjust(13) + '   ' +
             '   '.join(f'{r["cost"][b][0]:+12.4f}' for b in BANDS))
L += ['', 'families (rho, mean over draws; draws; spread)']
for fam, vrs in FAMILIES.items():
    xs = [SUB[vr]['rho']['all'] for vr in vrs]
    L.append(f'  {fam:12s}: {np.mean(xs):.3f}; ' + ', '.join(f'{x:.3f}' for x in xs) + f'; spread {spread(fam):.3f}')
L += ['', 'paired differences in rho over the scored windows (mean, se)']
for k, (a, b) in PD.items():
    L.append(f'  {k:28s}: {a:+.3f} ({b:.3f})')
L += ['', 'the quantities of the calls (scored by hand against the note):'] + [
    f'  {k}: {x:.3f}' if x is not None else f'  {k}: n/a' for k, x in CALLQ.items()]
L += ['', f'time {time.time() - t0:.0f} s; peak resident memory {rss_gb():.1f} GB']
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'kernel_mean_field_features_{NAME}.txt').write_text('\n'.join(L) + '\n')
(OUT / f'kernel_mean_field_features_{NAME}.json').write_text(json.dumps({
    'folder': FOLDER_ARG, 'windows': W_, 'fit_windows': NF, 'steps': STEPS, 'M': MTERMS, 'proj': PROJ,
    'R': RMAIN, 'Rsmall': RSMALL, 'Rbig': RBIG, 'seeds': SEEDS, 'kappa': KAPPA,
    'proj_share': {str(l): PROJS[l][1] for l in LAYERS}, 'dmed': {str(l): DMED[l] for l in LAYERS},
    'rmed': {str(l): RMED[l] for l in LAYERS}, 'checks': checks, 'repeat_kmr': REPEAT, 'c_fallback': C_FALLBACK,
    'fits': {f'{vr}|{l}': r for (vr, l), r in FITREP.items()}, 'lambda': {f'{vr}|{l}': x for (vr, l), x in LAM.items()},
    'term_diagnostic': TERMDIAG, 'spearman': SPEAR, 'feature_diagnostic': DIAG, 'off': c_off, 'substitution': SUB,
    'per_window_cost': {vr: x.tolist() for vr, x in PW.items()}, 'families': FAMILIES, 'paired': PD,
    'call_quantities': CALLQ, 'peak_rss_gb': rss_gb()}, indent=1))
torch.save({f'{vr}|{l}': [{'A': k.A.detach(), 'logc': k.logc.detach(), 'loga': k.loga.detach(), 'w': k.w.detach()}
                          for k in (SUR[(vr, l)] if (vr, l) in SUR else FEAT[(vr, l)])]
            for (vr, l) in list(SUR) + [(vr, l) for (vr, l) in FEAT if vr.startswith('rffit')]},
           OUT / f'kernel_mean_field_features_{NAME}_params.pt')
print('\n'.join(L))
