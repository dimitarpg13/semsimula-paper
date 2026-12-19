#!/usr/bin/env python3
"""Check of the mixture pair force carried by random features, cfg.vphi_field='mixrff' (model_parf_multixi._MixField,
2026-12-19; companion_notes/mean_field/Random_Features_for_the_Kernel_Mean_Field_Mixture.md §7, the GPU arm).

    python3 verify_mix_field.py OUT FOLDER [ckpt=<file>] [T=128] [threads=8] [val=<tokens.npy>]

    val: validation tokens, default the OpenWebText file the ladder's OWT arms are scored on

    V(h, h') = -C th~^T A th~' sum_m w_m exp(-c_m |l - l'|^2 - a_m |u - u'|^2),  carried by one fixed draw of features,
    f_t = -s_l (min(t, k) / t) sum_{s<t} grad_{h_t} V(h_t, h_s),   k = cfg.vphi_field_k,

computed in closed form as a causal linear attention in chunks. On a trained checkpoint's V_phi heads (their W_theta and
W_l) and its own layer inputs (two windows of T validation tokens), for each distance projection (learned, random, full):

  1  the force against plain autograd of sum_t W_t sum_{s<t} V(h_t, h_s) with the same features, W_t = min(t, k) / t;
  2  three chunk sizes give the same force;
  3  the gradients of a random projection of the force, in the states, the mixture's parameters and the heads' maps,
     with live sources, against plain autograd through an alias of h with a double backward;
  4  the features approach the exact Gaussian mixture: the force's relative error against the exact mixture's force
     falls from 256 to 4,096 features per term by at least half (the square root of 16 is 4);
  5  after the first-batch initialisation, each term's narrowness on that batch is its target.

In the model with vphi_field='mixrff' (learned projection):

  6  the bandwidths are set at the first forward, and each layer's pair force is s_l times the field's force;
  7  a training-mode loss and its gradients are finite when that forward is the field's first (layer checkpointing
     on), the score head (router) gets no gradient, the mixture's parameters and the heads' W_theta and W_l do;
  8  causality: the logits before T/2 do not change when the tokens from T/2 on are replaced;
  9  a state-dict round trip into a field built from another seed restores the draw: the same force;
 10  the model class builds the field from a config with vphi_field='mixrff', and refuses bad options;
 11  building the field draws nothing from torch's global random stream;
 12  the optimizer split (Cell 6's split_decay_params) keeps A in weight decay and the mixture's log-bandwidths,
     weights and projection out of it, and moves no other tensor.

Prints PASS/FAIL per check; writes OUT/verify_mix_field.txt.
"""
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(sys.argv[1]).resolve(); FOLDER = sys.argv[2]
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
import kernel_mean_field as KMF

T = int(OPTS.get('T', 128))
t0 = time.time()
torch.manual_seed(0)


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 30 if sys.platform == 'darwin' else r / 2 ** 20


# ---- the model, built from its folder tag as kernel_mean_field_probe.py builds it
src = (DBG / 'copy_split.py').read_text()
src = src[:src.index("\nif MODE == 'nll':")]
sys.argv = ['copy_split.py', str(OUT), 'probe', 'windows=1', f"threads={OPTS.get('threads', 8)}"] \
    + [f"val={OPTS.get('val', Path.home() / 'Downloads/semsimula_fock_gamma_sweep_aniso_gaussian_fockreg_d384/data/openwebtext_val_2M.npy')}"]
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
import model_parf_multixi as MX
assert getattr(m, 'V_phi', None) is not None, 'the model has no pair force'
heads = list(m.V_phi.heads) if hasattr(m.V_phi, 'heads') else [m.V_phi]
K = int(getattr(m.cfg, 'vphi_field_k', 16))
print('model:', desc, '| vphi_grad_path', getattr(m.cfg, 'vphi_grad_path', 'default'), flush=True)

v = np.load(CS['VAL']).astype(np.int64)
starts = np.linspace(0, len(v) - (T + 1), 64).astype(np.int64)[:2]
XY = np.stack([v[s:s + T + 1] for s in starts]); X, Y = torch.from_numpy(XY[:, :T]), torch.from_numpy(XY[:, 1:])

# the layer inputs of the trained (routed) model, as the reference states
m.cfg.vphi_analytic_force = True
rec = {}
_orig = m._pair_force_analytic


def _pf(h_in, layer_idx, *a, **k):
    rec.setdefault(int(layer_idx), h_in.detach().clone())
    return _orig(h_in, layer_idx, *a, **k)


m._pair_force_analytic = _pf
with torch.enable_grad():
    m(X)
m._pair_force_analytic = _orig
LAYERS = sorted(rec)
h0 = rec[LAYERS[0]]
results = []


def check(name, ok, detail):
    results.append((name, ok, detail))
    print(f'  {"PASS" if ok else "FAIL"}  {name}: {detail}', flush=True)


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


import copy
import types


def mixcfg(proj, R=256, seed=0, chunk=64):
    c = copy.copy(m.cfg)
    for k_, v_ in dict(vphi_mix_terms=3, vphi_mix_features=R, vphi_mix_proj=proj, vphi_mix_proj_dim=32,
                       vphi_mix_nu=(0.05, 0.5, 2.0), vphi_mix_type_share=0.5, vphi_mix_w0=0.05,
                       vphi_mix_A_init='small', vphi_mix_seed=seed, vphi_mix_chunk=chunk).items():
        setattr(c, k_, v_)
    return c


def exact_potential(mix, hq, hs):
    """the exact Gaussian mixture with the field's parameters, densely: sum_t W_t sum_{s<t} V(h_t, h_s)."""
    Wt, Wl = mix._maps(heads); Pn = mix.proj_matrix()
    thq, lq, uq = mix._inputs(hq, Wt, Wl, Pn); ths, ls, us = mix._inputs(hs, Wt, Wl, Pn)
    Th = torch.einsum('bthk,hkj,bshj->bhts', thq, mix.A, ths)
    Dl = ((lq.unsqueeze(2) - ls.unsqueeze(1)) ** 2).sum(-1).permute(0, 3, 1, 2)          # (B, H, T, S)
    uq2, us2 = (uq * uq).sum(-1), (us * us).sum(-1)
    Du = (uq2.unsqueeze(2) + us2.unsqueeze(1) - 2 * uq @ us.transpose(1, 2)).clamp_min(0).unsqueeze(1)
    G = sum(mix.w[:, mm].view(1, -1, 1, 1) * torch.exp(-torch.exp(mix.logc[:, mm]).view(1, -1, 1, 1) * Dl
                                                       - torch.exp(mix.loga[:, mm]).view(1, -1, 1, 1) * Du)
            for mm in range(mix.M))
    Tn = hq.shape[1]; t = torch.arange(Tn, dtype=hq.dtype)
    W = torch.tril(torch.ones(Tn, Tn), -1) * (torch.clamp(t, max=float(K)) / t.clamp_min(1.0)).unsqueeze(1)
    return (-(mix.C.view(1, -1, 1, 1) * Th * G) * W).sum()


d = h0.shape[-1]
for proj in ('learned', 'random', 'full'):
    mix = MX._MixField(heads, d, mixcfg(proj))
    mix.init_bandwidths(heads, h0)
    nu = mix.narrowness(heads, h0)
    tgt = torch.tensor(mix.nu).unsqueeze(0).expand_as(nu)
    check(f'5 [{proj}] narrowness after the initialisation', rel(nu, tgt) < 1e-4,
          f'mean over heads {[round(float(x), 4) for x in nu.mean(0)]} against {list(mix.nu)}')
    with torch.no_grad():
        f64 = mix.force(heads, h0, h0, K)
        mix.chunk = 32; f32 = mix.force(heads, h0, h0, K)
        mix.chunk = 128; f128 = mix.force(heads, h0, h0, K)
        mix.chunk = 64
    hq = h0.clone().requires_grad_(True)
    g, = torch.autograd.grad(mix.potential(heads, hq, h0, K).sum(), hq)
    d1 = rel(f64, -g)
    check(f'1 [{proj}] force against plain autograd', d1 < 1e-5, f'relative difference {d1:.2e}')
    d2 = max(rel(f32, f64), rel(f128, f64))
    check(f'2 [{proj}] chunks 32 and 128 against 64', d2 < 1e-5, f'largest relative difference {d2:.2e}')
    # 3: gradients with live sources
    Rp = torch.randn_like(h0)
    ps = [p for p in list(mix.parameters()) + [hd.W_theta.weight for hd in heads] + [hd.W_l.weight for hd in heads]]
    h = h0.clone().requires_grad_(True)
    f = mix.force(heads, h.view_as(h), h, K)
    ga = torch.autograd.grad((f * Rp).sum(), [h] + ps, allow_unused=True)
    h2 = h0.clone().requires_grad_(True); al = h2.view_as(h2)
    gg, = torch.autograd.grad(mix.potential(heads, al, h2, K).sum(), al, create_graph=True)
    gb = torch.autograd.grad((-gg * Rp).sum(), [h2] + ps, allow_unused=True)
    pr = [(a, b) for a, b in zip(ga, gb) if b is not None and float(b.norm()) > 0]
    hd_ = h0.clone().requires_grad_(True)
    gdet, = torch.autograd.grad((mix.force(heads, hd_, h0, K) * Rp).sum(), hd_)
    d3 = max(rel(a, b) for a, b in pr); src = rel(ga[0], gdet)
    check(f'3 [{proj}] gradients with live sources', d3 < 1e-4 and len(pr) == len(ps) + 1 and src > 1e-3,
          f'largest relative difference over the states and {len(pr) - 1} parameter tensors {d3:.2e}; '
          f'the source path changes the state gradient by {src:.2e}')
    # 4: the features approach the exact mixture
    hq = h0.clone().requires_grad_(True)
    ge, = torch.autograd.grad(exact_potential(mix, hq, h0), hq)
    errs = {}
    for R in (256, 4096):
        mR = MX._MixField(heads, d, mixcfg(proj, R=R, seed=3))
        mR.load_state_dict({k_: v_ for k_, v_ in mix.state_dict().items() if k_ not in ('G', 'beta')}, strict=False)
        with torch.no_grad():
            errs[R] = rel(mR.force(heads, h0, h0, K), -ge)
    check(f'4 [{proj}] the features approach the exact mixture', errs[4096] < 0.5 * errs[256],
          f'force error against the exact mixture {errs[256]:.3f} at 256 features, {errs[4096]:.3f} at 4,096')

# 6-9: in the model
with torch.enable_grad():
    lg_r = m(X)[0].detach()
m.cfg.vphi_field = 'mixrff'
for k_, v_ in vars(mixcfg('learned')).items():
    if k_.startswith('vphi_mix_'):
        setattr(m.cfg, k_, v_)
m.V_phi.mix = MX._MixField(heads, d, m.cfg)
rec6 = []
_orig_field = m._pair_force_field


def _pff(h_in, layer_idx, *a, **k):
    f = _orig_field(h_in, layer_idx, *a, **k)
    rec6.append((int(layer_idx), h_in.detach().clone(), f.detach().clone()))
    return f


m._pair_force_field = _pff
init_before = bool(m.V_phi.mix.initialised)
with torch.no_grad():
    lg_a = m(X)[0]
m._pair_force_field = _orig_field
ce = lambda lg_: float(F.cross_entropy(lg_.reshape(-1, lg_.shape[-1]).float(), Y.reshape(-1)))   # noqa: E731
worst = 0.0
for l, hin, fm in rec6:
    s = m.per_layer_scale(l); s = 1.0 if s is None else float(s)
    with torch.no_grad():
        worst = max(worst, rel(fm, s * m.V_phi.mix.force(heads, hin, hin, K)))
check('6 model: initialised at the first forward; pair force = s_l x field force',
      (not init_before) and bool(m.V_phi.mix.initialised) and worst < 1e-6,
      f'initialised before {init_before}, after {bool(m.V_phi.mix.initialised)}; largest relative difference over '
      f'{len(rec6)} layer calls {worst:.2e}; eval loss {ce(lg_a):.4f} with the fresh field, {ce(lg_r):.4f} routed')

m.train()
for p in m.parameters():
    p.grad = None
m.V_phi.mix.initialised.fill_(False)      # the first forward of a fresh field is a training one, as in Cell 6
_ckpt0 = m.cfg.use_layer_checkpoint; m.cfg.use_layer_checkpoint = True
lg = m(X)[0]
loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), Y.reshape(-1))
loss.backward()
finite = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p.grad).all()) for p in m.parameters()
                                             if p.grad is not None)
router_idle = all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in m.score_head.parameters())
mixg = {n: (p.grad is not None and float(p.grad.norm()) > 0) for n, p in m.V_phi.mix.named_parameters()}
mapg = all(hd.W_theta.weight.grad is not None and hd.W_l.weight.grad is not None for hd in heads)
m.cfg.use_layer_checkpoint = _ckpt0
check('7 model: training-mode loss and gradients (first forward, layer checkpointing on)',
      finite and router_idle and all(mixg.values()) and mapg and bool(m.V_phi.mix.initialised),
      f'loss {float(loss):.4f}; all gradients finite {finite}; score head without gradient {router_idle}; '
      f'mixture parameters with gradient {mixg}; heads\' W_theta and W_l with gradient {mapg}; '
      f'initialised {bool(m.V_phi.mix.initialised)}')
m.eval()

X2 = X.clone(); X2[:, T // 2:] = torch.randint(0, int(X.max()) + 1, X2[:, T // 2:].shape)
with torch.no_grad():
    lg_b = m(X2)[0]
dc = float((lg_a[:, :T // 2] - lg_b[:, :T // 2]).abs().max())
check('8 model: causality, logits before T/2 after replacing the tokens from T/2 on', dc == 0.0,
      f'max |d logit| {dc:.2e}')

other = MX._MixField(heads, d, mixcfg('learned', seed=11))
with torch.no_grad():
    f_a = m.V_phi.mix.force(heads, h0, h0, K)
    f_o = other.force(heads, h0, h0, K)
    other.load_state_dict(m.V_phi.mix.state_dict())
    f_b = other.force(heads, h0, h0, K)
check('9 state-dict round trip restores the draw', float((f_a - f_b).abs().max()) == 0.0 and rel(f_o, f_a) > 1e-3,
      f'max |d f| after loading {float((f_a - f_b).abs().max()):.2e}; another seed differs by {rel(f_o, f_a):.2e} '
      f'relative; initialised after loading {bool(other.initialised)}')

# 10: the model class builds the field from its config, and refuses bad options
cfg2 = copy.copy(m.cfg)
for k_, v_ in vars(mixcfg('learned')).items():
    if k_.startswith('vphi_mix_') or k_ == 'vphi_field':
        setattr(cfg2, k_, v_)
cfg2.vphi_field = 'mixrff'
m2 = type(m)(cfg2)
mx2 = getattr(m2.V_phi, 'mix', None)
shape_ok = mx2 is not None and tuple(mx2.G.shape) == (len(heads), 3, 256, heads[0].W_l.out_features + 32) \
    and isinstance(mx2.P, torch.nn.Parameter)
refused = []
for k_, v_ in (('vphi_mix_proj', 'pca'), ('vphi_mix_nu', (0.1, 0.2)), ('vphi_mix_type_share', 1.5),
               ('vphi_mix_A_init', 'zero'), ('vphi_mix_features', 0)):
    c3 = copy.copy(cfg2); setattr(c3, k_, v_)
    try:
        type(m)(c3)
    except ValueError:
        refused.append(k_)
del m2
check('10 the model class builds the field from its config and refuses bad options', shape_ok and len(refused) == 5,
      f'field built with the configured draw and a learned projection {shape_ok}; refused {refused}')

# 11: the field draws nothing from torch's global stream; 12: the optimizer split of Cell 6 and Cell 6b-18
st = torch.get_rng_state()
MX._MixField(heads, d, mixcfg('learned'))
check('11 building the field leaves the global random stream alone', torch.equal(st, torch.get_rng_state()),
      'A small, learned projection')


def split_decay(mdl):
    nd = {id(p) for mod in mdl.modules() for pn, p in mod.named_parameters(recurse=False)
          if pn in getattr(mod, 'NO_WEIGHT_DECAY', ())}
    dec, nod = [], []
    for n, p in mdl.named_parameters():
        if p.requires_grad:
            (dec if p.ndim >= 2 and id(p) not in nd else nod).append(n)
    return dec, nod


dec, nod = split_decay(m)
mixdec = sorted(n.split('.')[-1] for n in dec if n.startswith('V_phi.mix.'))
mixnod = sorted(n.split('.')[-1] for n in nod if n.startswith('V_phi.mix.'))
m.V_phi.mix = None
dec0, nod0 = split_decay(m)
check('12 optimizer split: the mixture keeps A in decay and its bandwidths, weights and projection out; '
      'nothing else moves', mixdec == ['A'] and mixnod == ['P', 'loga', 'logc', 'w']
      and [n for n in dec if not n.startswith('V_phi.mix.')] == dec0
      and [n for n in nod if not n.startswith('V_phi.mix.')] == nod0,
      f'decayed {mixdec}, not decayed {mixnod}; the other {len(dec0)} + {len(nod0)} tensors as without the field')

L = [f'Mixture pair force check (cfg.vphi_field=\'mixrff\'): {FOLDER}', f'model: {desc}',
     f'T {T}, k {K}, 2 windows; 3 terms, 256 features per term, narrowness at init (0.05, 0.5, 2.0), A small',
     ''] + [f'{"PASS" if ok else "FAIL"}  {n}: {dd}' for n, ok, dd in results] + \
    ['', f'{sum(ok for _, ok, _ in results)} of {len(results)} pass; time {time.time() - t0:.0f} s; peak {rss_gb():.1f} GB']
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'verify_mix_field.txt').write_text('\n'.join(L) + '\n')
print('\n'.join(L[-1:]))
