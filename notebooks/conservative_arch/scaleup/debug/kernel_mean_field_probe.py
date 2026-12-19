#!/usr/bin/env python3
"""Test KM-A of the kernel mean-field pair force: can a dense, 1/t-weighted pair force with a separable kernel stand in
for the trained routed (top-k) pair force? (2026-12-18; companion_notes/mean_field/Kernel_Mean_Field_Pair_Force.md,
calls KM1-KM5.)

    python3 kernel_mean_field_probe.py OUT FOLDER [ckpt=<file>] [val=<tokens.npy>] [windows=64] [threads=8]
                                       [name=<stem>] [Rs=16,64,256] [pairs=150000] [rss_gb=40] [smoke=1]

Built on mean_field_probe_a.py: the same model build, the same 64 windows of 512 tokens (so Probe A's numbers are on
the same tokens), the same method patch of _pair_force_analytic, the same per-layer scale lambda_l fitted by least
squares to the model's own force, and the same substitution loss, rho = 1 - cost / cost of the pair force off.

The variants, each a force in every layer in place of the routed one, form a ladder that attributes the loss:
  kernel   the trained V_phi itself, averaged over every earlier token with weight 1/t: the router is dropped and
           nothing else changes (dense, O(T^2); a reference);
  gauss    the separable surrogate with its Gaussian evaluated exactly: the aligner fitted as a bilinear form, the type
           gate with one bandwidth, 1/r replaced by its mean (dense, O(T^2); a reference);
  rff<R>   the same surrogate with R random Fourier features, computed as a cumulative mean: the candidate (O(T R)).
The surrogate is fitted per head and layer on pairs (t, s < t) sampled from the recorded layer inputs, t uniform and s
uniform below t, the weighting the 1/t field gives each pair; two thirds fit, one third reports the fit.

Two readings beyond Probe A:
  bands       the substitution cost and rho in the position bands 0-31, 32-127 and 128-511;
  subsample   on the recorded layer inputs, the force recomputed with a fixed random half of the source positions
              removed, against the force with all of them: the relative change per token, its median in position bins
              16-31, ..., 256-511, and the slope of its logarithm against log t. A mean field converges as more
              particles enter (slope near -1/2 for independent sources); a fixed-degree (top-16) force need not.
              Read for the routed force (the causal mask patched) and for the kernel and rff<max R> fields.

Checks before any reading: the closed-form field force against autograd of its potential; the cumulative mean against
the dense sum; the dense trained kernel against the head factors on sampled pairs; causality; the patched routed force
with every source kept against the force as recorded. Memory: one batch of 4 windows at a time; stops past rss_gb.
smoke=1: 8 windows, Rs=16, pairs=20000, for a plumbing check only (no reading of it is reported as a result).
Writes OUT/kernel_mean_field_probe_<name>.txt and .json.
"""
import json, resource, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(sys.argv[1]).resolve(); FOLDER = sys.argv[2]
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
import kernel_mean_field as KMF

SMOKE = OPTS.get('smoke') == '1'
W_, T, BS = int(OPTS.get('windows', 8 if SMOKE else 64)), 512, 4
RS = [int(x) for x in OPTS.get('Rs', '16' if SMOKE else '16,64,256').split(',')]
NPAIRS = int(OPTS.get('pairs', 20000 if SMOKE else 150000))
RSS_GB = float(OPTS.get('rss_gb', 40))
t0 = time.time()
torch.manual_seed(0)


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 30 if sys.platform == 'darwin' else r / 2 ** 20


def guard(where):
    if rss_gb() > RSS_GB:
        raise SystemExit(f'peak resident memory {rss_gb():.1f} GB passed the limit {RSS_GB} GB at {where}')


# ---- the model, built from its folder tag exactly as mean_field_probe_a.py does
src = (DBG / 'copy_split.py').read_text()
src = src[:src.index("\nif MODE == 'nll':")]
sys.argv = ['copy_split.py', str(OUT), 'probe', 'windows=1', f"threads={OPTS.get('threads', 8)}"] \
    + ([f"val={OPTS['val']}"] if 'val' in OPTS else [])
CS = {'__name__': 'copy_split', '__file__': str(DBG / 'copy_split.py')}
exec(compile(src, str(DBG / 'copy_split.py'), 'exec'), CS)
import verify_pm_switch as P
_build = P.build; got = {}
def build(*a, **k):
    r = _build(*a, **k); got['model'] = r[0]; return r
P.build = build
_, desc = CS['ladder_model'](FOLDER, OPTS.get('ckpt'))
m = got['model']; m.eval()
m.cfg.vphi_force_checkpoint = False
m.cfg.vphi_analytic_force = True                   # the closed-form routed force (Probe A's check 1: same loss)
assert getattr(m, 'V_phi', None) is not None, 'the model has no pair force'
print('model:', desc, flush=True)

v = np.load(CS['VAL']).astype(np.int64)
starts = np.linspace(0, len(v) - (T + 1), 64).astype(np.int64)[:W_]   # Probe A's windows (the first W_ of them)
XY = np.stack([v[s:s + T + 1] for s in starts]); X, Y = XY[:, :T], XY[:, 1:]
BANDS = {'0-31': (0, 32), '32-127': (32, 128), '128-511': (128, 512)}

heads = list(m.V_phi.heads) if hasattr(m.V_phi, 'heads') else [m.V_phi]
orig_pf = m._pair_force_analytic
st = {'mode': 'base', 'rec': None, 'field': None}


def pf(h_in, layer_idx, *a, **k):
    if st['mode'] == 'off':
        return torch.zeros_like(h_in)
    if st['mode'] == 'field':
        return st['field'](h_in, int(layer_idx))
    f = orig_pf(h_in, layer_idx, *a, **k)
    if st['rec'] is not None:
        st['rec'].append((int(layer_idx), h_in.detach().clone(), f.detach().clone()))
    return f
m._pair_force_analytic = pf


def ce_of(xb, yb):
    with torch.enable_grad():
        lg = m(torch.from_numpy(xb))[0].detach()
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), torch.from_numpy(yb).reshape(-1),
                           reduction='none').view(len(xb), -1)


def s_layer(l):
    s = m.per_layer_scale(l)
    return 1.0 if s is None else float(s.detach())


# ---- the base pass: each layer's input states and the model's force; the trained and pair-force-off losses
H = {}; Fm = {}; ce_base = np.zeros((W_, T)); ce_off = np.zeros((W_, T))
for i in range(0, W_, BS):
    st['mode'] = 'base'; st['rec'] = []
    ce_base[i:i + BS] = ce_of(X[i:i + BS], Y[i:i + BS]).numpy()
    for l, h, f in st['rec']:
        H.setdefault(l, []).append(h); Fm.setdefault(l, []).append(f)
    st['rec'] = None; st['mode'] = 'off'
    ce_off[i:i + BS] = ce_of(X[i:i + BS], Y[i:i + BS]).numpy()
    guard(f'base pass, windows {i + BS}')
H = {l: torch.cat(x) for l, x in H.items()}; Fm = {l: torch.cat(x) for l, x in Fm.items()}
LAYERS = sorted(H)
print(f'base pass done ({time.time() - t0:.0f} s, peak {rss_gb():.1f} GB); layers {LAYERS}', flush=True)

# ---- fit the surrogate per layer and head on sampled pairs
g = torch.Generator().manual_seed(7)
FIT = {}; SUR = {}
for l in LAYERS:
    w = torch.randint(W_, (NPAIRS,), generator=g)
    t_ = torch.randint(1, T, (NPAIRS,), generator=g)
    s_ = (torch.rand(NPAIRS, generator=g) * t_).long()
    hq, hs = H[l][w, t_], H[l][w, s_]
    nfit = 2 * NPAIRS // 3
    fits = [KMF.fit_head(hd, hq, hs, nfit) for hd in heads]
    for R in [None] + RS:
        SUR[(l, R)] = [KMF.KMFHead(hd, A, c, rho, R, seed=11 + 97 * l + j)
                       for j, (hd, (A, c, rho, _)) in enumerate(zip(heads, fits))]
    with torch.no_grad():                         # the surrogate's pair values against the trained ones, held-out pairs
        te = slice(nfit, None)
        V_true = sum(-hd.C * th * ph * ir for hd, (th, ph, _, ir) in
                     zip(heads, [KMF.trained_factors(hd, hq[te], hs[te]) for hd in heads]))
        vc = {('gauss' if R is None else f'rff{R}'): KMF.corr(sum(k.v_pairs(hq[te], hs[te]) for k in SUR[(l, R)]), V_true)
              for R in [None] + RS}
    FIT[l] = {'heads': [f[3] for f in fits], 'v_corr_all_heads': vc}
    guard(f'fit layer {l}')
print(f'fits done ({time.time() - t0:.0f} s)', flush=True)


# ---- the field forces (before lambda_l)
def field_force(h_in, l, variant, keep=None):
    h = h_in.detach()
    if variant == 'kernel':                       # one window at a time: the gate's MLP runs on every pair
        return torch.cat([KMF.dense_force(KERNEL, h[i:i + 1], s_layer(l), keep) for i in range(len(h))])
    if variant == 'gauss':
        return KMF.dense_force(KMF.surrogate_dense(SUR[(l, None)]), h, s_layer(l), keep)
    R = int(variant[3:]); hs_ = SUR[(l, R)]
    return KMF.mf_force(hs_, h, KMF.source_moments(hs_, h, keep), s_layer(l))


VARIANTS = ['kernel', 'gauss'] + [f'rff{R}' for R in RS]
KERNEL = KMF.trained_dense(heads)

checks = []
hb = H[LAYERS[0]][:2]; l0 = LAYERS[0]; kR = SUR[(l0, RS[-1])]
mom = KMF.source_moments(kR, hb)
f_cf = KMF.mf_force(kR, hb, mom, s_layer(l0))
with torch.enable_grad():
    hq_ = hb.clone().requires_grad_(True)
    gU, = torch.autograd.grad(KMF.mf_potential(kR, hq_, [x.detach() for x in mom], s_layer(l0)), hq_)
checks.append(f'closed-form field force against autograd of its potential (rff{RS[-1]}, layer {l0}): relative '
              f'difference {float((f_cf + gU).norm() / f_cf.norm()):.2e}')
f_dn = KMF.dense_force(KMF.surrogate_dense(kR), hb, s_layer(l0))
checks.append(f'cumulative mean against the dense sum over s < t with weight 1/t (rff{RS[-1]}): relative difference '
              f'{float((f_cf - f_dn).norm() / f_dn.norm()):.2e}')
with torch.no_grad():
    w = torch.randint(W_, (64,), generator=g); t_ = torch.randint(1, T, (64,), generator=g)
    s_ = (torch.rand(64, generator=g) * t_).long()
    Vd = KERNEL(H[l0][w, t_].unsqueeze(1), H[l0][w, s_].unsqueeze(1)).view(-1)
    Vg = m.V_phi.forward_gathered(H[l0][w, t_].unsqueeze(1), H[l0][w, s_].view(64, 1, 1, -1)).view(-1)
    Vf = sum(-hd.C * th * ph * ir for hd, (th, ph, _, ir) in
             zip(heads, [KMF.trained_factors(hd, H[l0][w, t_], H[l0][w, s_]) for hd in heads]))
checks.append(f'dense trained kernel against the model\'s gathered V_phi on 64 pairs: relative difference '
              f'{float((Vd - Vg).norm() / Vg.norm()):.2e}; the fit\'s head factors against it: '
              f'{float((Vf - Vg).norm() / Vg.norm()):.2e}')
hp = hb[:1].clone(); hq2 = hp.clone(); hq2[:, 300:] += torch.randn_like(hq2[:, 300:])
fa = field_force(hp, l0, f'rff{RS[-1]}').detach(); fb = field_force(hq2, l0, f'rff{RS[-1]}').detach()
checks.append(f'causality: field force at positions 0-299 after perturbing 300-511: max |d f| '
              f'{float((fa[:, :300] - fb[:, :300]).abs().max()):.2e}')
orig_mask = m._pair_mask_for
KEEP = {'mask': None}
def mask_for(Tm, device):
    c = orig_mask(Tm, device)
    return c if KEEP['mask'] is None else c & KEEP['mask'][:Tm].view(1, Tm).to(device)
m._pair_mask_for = mask_for
KEEP['mask'] = torch.ones(T, dtype=torch.bool)
f_keep = orig_pf(H[l0][:BS], l0)
KEEP['mask'] = None
checks.append(f'routed force with the source mask patched, every source kept, against the force as recorded: max |d f| '
              f'{float((f_keep - Fm[l0][:BS]).abs().max()):.2e}')
print('checks:\n  ' + '\n  '.join(checks), flush=True)


def pct(a):
    return [float(np.percentile(a, q)) for q in (10, 50, 90)]


# ---- force fidelity and lambda_l on the recorded states
FID = {}; LAM = {}
for vr in VARIANTS:
    for l in LAYERS:
        ff = torch.cat([field_force(H[l][i:i + BS], l, vr).detach() for i in range(0, W_, BS)])
        fm = Fm[l]
        lam = float((ff * fm).sum() / (ff * ff).sum().clamp_min(1e-30))
        cos = F.cosine_similarity(ff.reshape(-1, ff.shape[-1]), fm.reshape(-1, fm.shape[-1]), dim=-1).numpy()
        rel = ((lam * ff - fm).norm(dim=-1) / fm.norm(dim=-1).clamp_min(1e-30)).reshape(-1).numpy()
        keep = fm.norm(dim=-1).reshape(-1).numpy() > 0
        LAM[(vr, l)] = lam
        FID[(vr, l)] = {'lambda': lam, 'cos_p10_p50_p90': pct(cos[keep]), 'relerr_p10_p50_p90': pct(rel[keep])}
        guard(f'fidelity {vr} layer {l}')
print(f'fidelity done ({time.time() - t0:.0f} s, peak {rss_gb():.1f} GB)', flush=True)


# ---- substitution: the field force in every layer
def win_band(ce, lo, hi):
    return ce[:, lo:hi].mean(1)


def mse(x):
    return [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))]


c_off = {b: mse(win_band(ce_off - ce_base, *r)) for b, r in {'all': (0, T), **BANDS}.items()}
SUB = {}
for vr in VARIANTS:
    st['mode'] = 'field'
    st['field'] = lambda h_in, l, vr=vr: LAM[(vr, l)] * field_force(h_in, l, vr)
    ce_f = np.zeros((W_, T))
    for i in range(0, W_, BS):
        ce_f[i:i + BS] = ce_of(X[i:i + BS], Y[i:i + BS]).numpy()
        guard(f'substitution {vr}')
    cost = {b: mse(win_band(ce_f - ce_base, *r)) for b, r in {'all': (0, T), **BANDS}.items()}
    rho = {b: 1.0 - cost[b][0] / c_off[b][0] for b in cost}
    SUB[vr] = {'cost': cost, 'rho': rho, 'win_all': win_band(ce_f - ce_base, 0, T).tolist()}
    print(f'  substitution {vr:7s}: cost {cost["all"][0]:+.4f} ({cost["all"][1]:.4f}) nats, rho {rho["all"]:.3f} '
          f'[{time.time() - t0:.0f} s, peak {rss_gb():.1f} GB]', flush=True)
st['mode'] = 'base'

# ---- subsampling: remove a fixed random half of the source positions
KEEPMASK = torch.rand(T, generator=torch.Generator().manual_seed(3)) < 0.5
BINS = [(16, 32), (32, 64), (64, 128), (128, 256), (256, 512)]
SUBS = {}
for name in ['routed', 'kernel', f'rff{RS[-1]}']:
    per_l = {}
    for l in LAYERS:
        rels = []
        for i in range(0, W_, BS):
            hb_ = H[l][i:i + BS]
            if name == 'routed':
                KEEP['mask'] = KEEPMASK
                fh = orig_pf(hb_, l); fa_ = Fm[l][i:i + BS]
                KEEP['mask'] = None
            else:
                fa_ = field_force(hb_, l, name); fh = field_force(hb_, l, name, KEEPMASK)
            rels.append(((fh - fa_).norm(dim=-1) / fa_.norm(dim=-1).clamp_min(1e-30)).detach())
        rel = torch.cat(rels).numpy()                                      # (W_, T)
        med = [float(np.median(rel[:, a:b])) for a, b in BINS]
        xs = np.log([np.sqrt(a * (b - 1)) for a, b in BINS]); ys = np.log(med)
        slope = float(np.polyfit(xs, ys, 1)[0])
        per_l[l] = {'median_by_bin': med, 'slope': slope}
        guard(f'subsample {name} layer {l}')
    SUBS[name] = per_l
print(f'subsampling done ({time.time() - t0:.0f} s)', flush=True)

# ---- report
stem = OPTS.get('name', FOLDER[-40:]) + ('_smoke' if SMOKE else '')
L = [f'Kernel mean-field pair force, test KM-A: {FOLDER}', f'model {desc}',
     f'{W_} windows x {T} (Probe A\'s windows); variants {VARIANTS}; {len(heads)} heads; layers {LAYERS}; '
     f'{NPAIRS} sampled pairs per layer (2/3 fit, 1/3 held out)' + ('; SMOKE RUN: plumbing only' if SMOKE else ''), '',
     'checks:'] + ['  ' + c for c in checks] + ['',
     'surrogate fits per layer and head, held-out pairs: R^2 of the bilinear aligner, R^2 of the one-bandwidth type gate '
     '(bandwidth c), mean and coefficient of variation of 1/r; then the correlation of the whole surrogate with the '
     'trained V_phi summed over heads']
for l in LAYERS:
    for j, rp in enumerate(FIT[l]['heads']):
        L.append(f'  L{l} head {j}: Theta R2 {rp["theta_r2"]:.3f}; Phi R2 {rp["phi_r2"]:.3f} (c {rp["c"]:.3g}); '
                 f'1/r mean {rp["inv_r_mean"]:.3g}, cv {rp["inv_r_cv"]:.3f}; V corr (factorised) {rp["v_corr_factorised"]:.3f}')
    L.append(f'  L{l} all heads, V corr: ' + ', '.join(f'{k} {x:.3f}' for k, x in FIT[l]['v_corr_all_heads'].items()))
L += ['', f'pair force off: cost {c_off["all"][0]:+.4f} ({c_off["all"][1]:.4f}) nats per token; by band '
      + ', '.join(f'{b} {c_off[b][0]:+.4f}' for b in BANDS), '',
      'force fidelity per layer: cosine (p10 / median / p90), relative error after lambda (median), lambda']
for vr in VARIANTS:
    L.append(f'  {vr:7s} ' + '  '.join(
        f'L{l}: cos {FID[(vr, l)]["cos_p10_p50_p90"][0]:+.2f}/{FID[(vr, l)]["cos_p10_p50_p90"][1]:+.3f}/'
        f'{FID[(vr, l)]["cos_p10_p50_p90"][2]:+.2f} err {FID[(vr, l)]["relerr_p10_p50_p90"][1]:.2f} '
        f'lam {FID[(vr, l)]["lambda"]:.3g}' for l in LAYERS))
L += ['', 'substitution: the field force (times lambda) in every layer; cost against the trained model, nats per token '
      '(se over windows); rho = 1 - cost / cost of the pair force off, overall and by position band']
L.append(f'  {"variant":7s}  {"cost (all)":>18s}  {"rho":>6s}  ' + '  '.join(f'{"rho " + b:>12s}' for b in BANDS))
for vr in VARIANTS:
    s_ = SUB[vr]
    L.append(f'  {vr:7s}  {s_["cost"]["all"][0]:+.4f} ({s_["cost"]["all"][1]:.4f})  {s_["rho"]["all"]:6.3f}  '
             + '  '.join(f'{s_["rho"][b]:12.3f}' for b in BANDS))
L += ['', 'subsampling: a fixed random half of the source positions removed; relative change of the force per token, '
      'median by position bin ' + ', '.join(f'{a}-{b - 1}' for a, b in BINS) + '; slope of log median against log t']
for name, per_l in SUBS.items():
    L.append(f'  {name:8s} ' + '  '.join(f'L{l}: ' + ' '.join(f'{x:.3f}' for x in r['median_by_bin'])
                                         + f'  slope {r["slope"]:+.2f}' for l, r in per_l.items()))
L += ['', f'time {time.time() - t0:.0f} s; peak resident memory {rss_gb():.1f} GB']
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'kernel_mean_field_probe_{stem}.txt').write_text('\n'.join(L) + '\n')
(OUT / f'kernel_mean_field_probe_{stem}.json').write_text(json.dumps({
    'folder': FOLDER, 'model': desc, 'windows': W_, 'Rs': RS, 'variants': VARIANTS, 'layers': LAYERS, 'checks': checks,
    'pairs': NPAIRS, 'fits': {str(l): FIT[l] for l in LAYERS}, 'off': c_off,
    'fidelity': {f'{vr}|{l}': v_ for (vr, l), v_ in FID.items()}, 'substitution': SUB,
    'subsample': {n: {str(l): r for l, r in p.items()} for n, p in SUBS.items()}, 'peak_rss_gb': rss_gb()}, indent=1))
print('\n'.join(L))
