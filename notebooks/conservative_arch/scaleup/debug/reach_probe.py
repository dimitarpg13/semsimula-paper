#!/usr/bin/env python3
"""How far back can a content-routed context channel reach? The content term against the decay (2026-12-18).

    python3 reach_probe.py OUT FOLDER [ckpt=<file>] [windows=8] [threads=6] [val=<openwebtext_val_2M.npy>] [name=<stem>]

Each channel j of SR2-NP-L8 reads the earlier positions s <= t with the weights
    w_j(t, s) = softmax over s <= t of  (t - s) log alpha_j + c_j(t, s),    c_j(t, s) = q_j(h_t).k_j(h_s) / sqrt(d_k).
The normaliser is at least the term of s = t, so w_j(t, s) <= alpha_j^(t-s) exp(c_j(t, s) - c_j(t, t)). Whatever the
content term does, the weight of a position Delta back is at most alpha_j^Delta times exp(S_j), where S_j bounds the
content spread c_j(t, s) - c_j(t, t). This probe measures, on OpenWebText windows of 512 tokens:
  1. the content spread D_j(t, Delta) = c_j(t, t - Delta) - c_j(t, t): its maximum and its 99.99th percentile, per
     channel and layer step, and the largest |c_j| (an estimate of the bound C of the content term; the spread is at
     most 2C);
  2. the weight the channels as trained put on positions Delta or more back, sum over s <= t - Delta of w_j(t, s),
     at the positions t of 448-511, for Delta in 32, 64, 128, 256, 384, against the decay alone (the v0 twin's weights);
  3. the reach: the distance beyond which alpha_j^Delta exp(S_j) is below 2^-p of the current position's weight, for
     p = 24 (the relative precision of float32) and the measured S_j.
The bound on the weights holds for every input; S_j measured here is the largest spread seen on these windows, not the
supremum over all inputs. Writes OUT/reach_<stem>.txt and .json. Inference only, on CPU.
"""
import json, math, sys, time
from pathlib import Path

import numpy as np
import torch

OUT = Path(sys.argv[1]).resolve(); FOLDER = sys.argv[2]
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
T = 512
NW = int(OPTS.get('windows', 8))
VAL = OPTS.get('val', str(Path.home() / 'Downloads/semsimula_splm_openwebtext/data/openwebtext_val_2M.npy'))
STEM = OPTS.get('name', 'run')
DELTAS = [32, 64, 128, 256, 384]
TBAND = (448, 512)
P_BITS = 24

src = (DBG / 'copy_split.py').read_text()
src = src[:src.index("\nif MODE == 'nll':")]
sys.argv = ['copy_split.py', str(OUT), 'probe', 'windows=1', f"threads={OPTS.get('threads', 6)}", f'val={VAL}']
CS = {'__name__': 'copy_split', '__file__': str(DBG / 'copy_split.py')}
exec(compile(src, str(DBG / 'copy_split.py'), 'exec'), CS)
import verify_pm_switch as P
_build = P.build; got = {}
def build(*a, **k):
    r = _build(*a, **k); got['model'] = r[0]; return r
P.build = build
_, desc = CS['ladder_model'](FOLDER, OPTS.get('ckpt'))
m = got['model']; m.eval()
print('model:', desc, flush=True)
xm = m.xi_module
assert getattr(xm, 'W_q', None) is not None, 'needs content-routed context channels'
MX = sys.modules[type(xm).__module__]
K = xm.K; dk = xm.content_d_k
alphas = xm.alpha.detach().double().numpy()

ti = torch.arange(T)
DIFF = ti.view(T, 1) - ti.view(1, T)                                  # t - s
CAUSAL = DIFF >= 0
stats = []                                                            # one entry per channel call (layer step), per batch
orig_xi = xm.forward


def xi_forward(h):
    out = orig_xi(h)
    with torch.no_grad():
        B = h.shape[0]
        q = xm.W_q(h).view(B, T, K, dk).permute(0, 2, 1, 3).double()
        kk = xm.W_k(h).view(B, T, K, dk).permute(0, 2, 1, 3).double()
        c = (q @ kk.transpose(-1, -2)) * (dk ** -0.5)                 # (B, K, T, T)
        diag = torch.diagonal(c, dim1=-2, dim2=-1)                    # c(t, t): (B, K, T)
        D = (c - diag.unsqueeze(-1)).masked_fill(~CAUSAL, float('-inf'))
        D = D.masked_fill(DIFF.view(1, 1, T, T) == 0, float('-inf'))  # s < t only
        base = torch.stack([MX.causal_ema_logits(T, xm.alpha[k].detach(), torch.float64, h.device)
                            for k in range(K)], dim=0)               # (K, T, T)
        w = torch.softmax(base.unsqueeze(0) + c, dim=-1)              # the weights as trained, in float64
        w0 = torch.softmax(base, dim=-1)                              # the decay alone (the v0 twin)
        e = {'cmax': c.masked_fill(~CAUSAL, 0).abs().amax(dim=(0, 2, 3)).tolist(), 'Dmax': [], 'Dq': [],
             'mass': {}, 'mass0': {}}
        for k in range(K):
            dk_ = D[:, k][torch.isfinite(D[:, k])]
            e['Dmax'].append(float(dk_.max()))
            e['Dq'].append(float(torch.quantile(dk_[torch.randperm(dk_.numel())[:2_000_000]], 0.9999)))
        for dl in DELTAS:
            far = (DIFF >= dl).view(1, 1, T, T)
            mw = (w * far).sum(-1)[:, :, TBAND[0]:TBAND[1]]          # (B, K, tband)
            m0 = (w0 * far).sum(-1)[:, :, TBAND[0]:TBAND[1]]
            e['mass'][dl] = [[float(mw[:, k].mean()), float(mw[:, k].max())] for k in range(K)]
            e['mass0'][dl] = [float(m0[0, k].mean()) for k in range(K)]
        stats.append(e)
    return out


xm.forward = xi_forward

v = np.load(VAL).astype(np.int64)
sp = (len(v) - (T + 1)) / NW
starts = (np.arange(NW) * sp + sp / 3).astype(np.int64)
X = np.stack([v[s:s + T] for s in starts])
t0 = time.time()
ncall_per_fwd = None
for b in range(0, NW, 4):
    n0 = len(stats)
    with torch.enable_grad():
        m(torch.from_numpy(X[b:b + 4]))
    ncall_per_fwd = len(stats) - n0
    print(f'windows {b}-{b + 3}: {ncall_per_fwd} channel calls, {time.time() - t0:.0f}s', flush=True)

L = ncall_per_fwd
nb = len(stats) // L
res = {'model': desc, 'folder': FOLDER, 'val': VAL, 'windows': NW, 'alphas': alphas.tolist(), 'layer_steps': L,
       'per_step': []}
lines = [f'model: {desc}', f'windows: {NW} of {T} tokens (OpenWebText validation)',
         'decays alpha_j: ' + ', '.join(f'{a:.4f}' for a in alphas),
         f'channel calls per forward (layer steps): {L}', '']
S_all = np.full(K, -np.inf); Sq_all = np.full(K, -np.inf); C_all = np.zeros(K)
mass = {dl: np.zeros((K, 2)) for dl in DELTAS}
for l in range(L):
    es = [stats[i * L + l] for i in range(nb)]
    Dmax = np.max([e['Dmax'] for e in es], axis=0); Dq = np.max([e['Dq'] for e in es], axis=0)
    cmax = np.max([e['cmax'] for e in es], axis=0)
    S_all = np.maximum(S_all, Dmax); Sq_all = np.maximum(Sq_all, Dq); C_all = np.maximum(C_all, cmax)
    step = {'layer_step': l + 1, 'spread_max': Dmax.tolist(), 'spread_q9999': Dq.tolist(), 'abs_c_max': cmax.tolist(),
            'mass_far': {}, 'mass_far_twin': {}}
    for dl in DELTAS:
        mm = np.array([[e['mass'][dl][k][0] for k in range(K)] for e in es]).mean(0)
        mx = np.array([[e['mass'][dl][k][1] for k in range(K)] for e in es]).max(0)
        step['mass_far'][dl] = {'mean': mm.tolist(), 'max': mx.tolist()}
        step['mass_far_twin'][dl] = es[0]['mass0'][dl]
        mass[dl][:, 0] = np.maximum(mass[dl][:, 0], mm); mass[dl][:, 1] = np.maximum(mass[dl][:, 1], mx)
    res['per_step'].append(step)

lines.append('content spread D_j = c_j(t, s) - c_j(t, t), s < t, over all layer steps (nats):')
lines.append('  channel   alpha    max |c|   max D    99.99th pct D')
for k in range(K):
    lines.append(f'  {k + 1:>7}   {alphas[k]:.4f}   {C_all[k]:7.2f}   {S_all[k]:6.2f}   {Sq_all[k]:6.2f}')
lines.append('')
lines.append(f'weight on positions Delta or more back, at positions {TBAND[0]}-{TBAND[1] - 1}, largest over layer steps '
             '(mean over positions / max over positions; the decay alone in brackets):')
for k in range(K):
    row = '  '.join(f'{dl}: {mass[dl][k, 0]:.2e}/{mass[dl][k, 1]:.2e} [{res["per_step"][0]["mass_far_twin"][dl][k]:.2e}]'
                    for dl in DELTAS)
    lines.append(f'  channel {k + 1}: {row}')
lines.append('')
lines.append(f'reach: the distance beyond which alpha_j^Delta exp(S_j) < 2^-{P_BITS} (S_j = the measured max spread; '
             'with S_j = 0 in brackets):')
reach = []
for k in range(K):
    la = -math.log(alphas[k])
    r = (max(S_all[k], 0.0) + P_BITS * math.log(2)) / la; r0 = P_BITS * math.log(2) / la
    reach.append([r, r0])
    lines.append(f'  channel {k + 1}: {r:9.0f} positions  [{r0:7.0f}]')
res.update(spread_max=S_all.tolist(), spread_q9999=Sq_all.tolist(), abs_c_max=C_all.tolist(),
           mass_far={str(dl): mass[dl].tolist() for dl in DELTAS}, reach=reach, p_bits=P_BITS,
           seconds=time.time() - t0)
lines.append(f'\n{time.time() - t0:.0f}s')
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'reach_{STEM}.txt').write_text('\n'.join(lines) + '\n')
(OUT / f'reach_{STEM}.json').write_text(json.dumps(res, indent=1))
print('\n'.join(lines))
