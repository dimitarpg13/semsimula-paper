#!/usr/bin/env python3
"""Check of the router-free pair force, cfg.vphi_field='dense' (model_parf_multixi._RouterFreeForce, 2026-12-19;
companion_notes/mean_field/Repairing_the_Kernel_Mean_Field_Surrogate.md §8, the GPU arm).

    python3 verify_router_free_force.py OUT FOLDER [ckpt=<file>] [T=128] [threads=8] [val=<tokens.npy>]

    val: validation tokens, default the OpenWebText file the ladder's OWT arms are scored on

    f_t = -s_l (min(t, k) / t) sum_{s<t} grad_{h_t} V_phi(h_t, h_s),   k = cfg.vphi_field_k,

computed with no graph in the forward and a recompute of the graph, a block of query rows at a time, in the backward.
On a trained checkpoint's V_phi heads and its own layer inputs (two windows of T validation tokens):

  1  the force against plain autograd of sum_{s<t} W_ts V_phi(h_t, h_s), W_ts = min(t, k) / t;
  2  two chunk sizes give the same force;
  3  the gradients of a random projection of the force, in the query states and in every head parameter, against
     plain autograd with a double backward (sources detached);
  4  the same with live sources (vphi_grad_path='live'): the source states' gradient included, against an autograd
     reference that differentiates the force through an alias of h, as the model does;
  5  in the model with vphi_field='dense': each layer's pair force against KM-A's dense kernel force
     (kernel_mean_field.dense_force_t with the per-position scale) times s_l;
  6  in the model: a training-mode loss and its gradients are finite, the score head (router) gets no gradient, the
     V_phi heads do;
  7  in the model: the logits at positions before T/2 do not change when the tokens from T/2 on are replaced.

Prints PASS/FAIL per check; writes OUT/verify_router_free_force.txt.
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


params = [p for hd in heads for p in hd.parameters()]
live_params = [p for p in params if p.requires_grad]


def W_full(Tn):
    return MX._router_free_weights(0, Tn, Tn, K, torch.float32, torch.device('cpu'))


def ref_force(hq, hs, create_graph):
    U = (W_full(hq.shape[1]) * MX._router_free_v(heads, hq, hs)).sum()
    g, = torch.autograd.grad(U, hq, create_graph=create_graph)
    return -g


# 1, 2: the force
with torch.no_grad():
    f64 = MX._RouterFreeForce.apply(h0, h0.detach(), heads, K, 64, *params)
    f32 = MX._RouterFreeForce.apply(h0, h0.detach(), heads, K, 32, *params)
hq = h0.clone().requires_grad_(True)
fr = ref_force(hq, h0.detach(), False).detach()
d1 = rel(f64, fr)
check('1 force against plain autograd', d1 < 1e-5, f'relative difference {d1:.2e}')
d2 = rel(f32, f64)
check('2 chunk 32 against chunk 64', d2 < 1e-6, f'relative difference {d2:.2e}')

# 3: gradients, sources detached
Rp = torch.randn_like(h0)
hq = h0.clone().requires_grad_(True)
f = MX._RouterFreeForce.apply(hq, h0.detach(), heads, K, 32, *params)
g_fn = torch.autograd.grad((f * Rp).sum(), [hq] + live_params, allow_unused=True)
hq2 = h0.clone().requires_grad_(True)
fr = ref_force(hq2, h0.detach(), True)
g_rf = torch.autograd.grad((fr * Rp).sum(), [hq2] + live_params, allow_unused=True)
pairs = [(a, b) for a, b in zip(g_fn, g_rf) if b is not None and float(b.norm()) > 0]
dq = rel(g_fn[0], g_rf[0]); dp = max(rel(a, b) for a, b in pairs[1:])
check('3 gradients, sources detached', dq < 1e-4 and dp < 1e-4,
      f'query states {dq:.2e}; largest over {len(pairs) - 1} head parameters {dp:.2e}')

# 4: gradients, live sources (the force taken through an alias of h, the sources h itself)
h = h0.clone().requires_grad_(True)
f = MX._RouterFreeForce.apply(h.view_as(h), h, heads, K, 32, *params)
g_fn = torch.autograd.grad((f * Rp).sum(), [h] + live_params, allow_unused=True)
h2 = h0.clone().requires_grad_(True)
hq_alias = h2.view_as(h2)
U = (W_full(T) * MX._router_free_v(heads, hq_alias, h2)).sum()
g, = torch.autograd.grad(U, hq_alias, create_graph=True)
g_rf = torch.autograd.grad((-g * Rp).sum(), [h2] + live_params, allow_unused=True)
pairs = [(a, b) for a, b in zip(g_fn, g_rf) if b is not None and float(b.norm()) > 0]
dh = rel(g_fn[0], g_rf[0]); dp = max(rel(a, b) for a, b in pairs[1:])
# and the source path is really there: the live gradient differs from the detached one
hd_ = h0.clone().requires_grad_(True)
fd = MX._RouterFreeForce.apply(hd_, h0.detach(), heads, K, 32, *params)
gd, = torch.autograd.grad((fd * Rp).sum(), hd_)
src_share = rel(g_fn[0], gd)
check('4 gradients, live sources', dh < 1e-4 and dp < 1e-4 and src_share > 1e-3,
      f'states {dh:.2e}; largest over head parameters {dp:.2e}; the source path changes the state gradient by '
      f'{src_share:.2e} relative')

# 5-7: in the model
m.cfg.vphi_field = 'dense'
m.cfg.vphi_field_chunk = 32
rec5 = []
_orig_field = m._pair_force_field


def _pff(h_in, layer_idx, *a, **k):
    f = _orig_field(h_in, layer_idx, *a, **k)
    rec5.append((int(layer_idx), h_in.detach().clone(), f.detach().clone()))
    return f


m._pair_force_field = _pff
with torch.no_grad():
    lg_a = m(X)[0]
m._pair_force_field = _orig_field
scale_t = torch.clamp(torch.arange(T, dtype=torch.float32), max=float(K))
worst = 0.0
for l, hin, fm in rec5:
    s = m.per_layer_scale(l); s = 1.0 if s is None else float(s)
    fk = s * KMF.dense_force_t(KMF.trained_dense(heads), hin, scale_t)
    worst = max(worst, rel(fm, fk))
check('5 model pair force against KM-A\'s dense kernel force (per-position scale) times s_l', worst < 1e-5,
      f'largest relative difference over {len(rec5)} layer calls {worst:.2e}')

m.train()
for p in m.parameters():
    p.grad = None
lg = m(X)[0]
loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), Y.reshape(-1))
loss.backward()
finite = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p.grad).all()) for p in m.parameters()
                                             if p.grad is not None)
sh_grads = [p.grad for p in m.score_head.parameters()]
router_idle = all(g is None or float(g.abs().max()) == 0.0 for g in sh_grads)
head_grad = sum(float(p.grad.norm()) for p in params if p.grad is not None)
check('6 training-mode loss and gradients', finite and router_idle and head_grad > 0,
      f'loss {float(loss):.4f}; all gradients finite {finite}; score head without gradient {router_idle}; '
      f'V_phi head gradient norm (sum) {head_grad:.3e}')
m.eval()

X2 = X.clone(); X2[:, T // 2:] = torch.randint(0, int(X.max()) + 1, X2[:, T // 2:].shape)
with torch.no_grad():
    lg_b = m(X2)[0]
dc = float((lg_a[:, :T // 2] - lg_b[:, :T // 2]).abs().max())
check('7 causality: logits before T/2 after replacing the tokens from T/2 on', dc == 0.0, f'max |d logit| {dc:.2e}')

L = [f'Router-free pair force check (cfg.vphi_field=\'dense\'): {FOLDER}', f'model: {desc}', f'T {T}, k {K}, 2 windows',
     ''] + [f'{"PASS" if ok else "FAIL"}  {n}: {d}' for n, ok, d in results] + \
    ['', f'{sum(ok for _, ok, _ in results)} of {len(results)} pass; time {time.time() - t0:.0f} s; peak {rss_gb():.1f} GB']
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'verify_router_free_force.txt').write_text('\n'.join(L) + '\n')
print('\n'.join(L[-1:]))
