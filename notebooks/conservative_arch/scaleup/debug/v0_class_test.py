#!/usr/bin/env python3
"""Is a trained conservative model a v0 simulator in effect? Its context channels, cut back to fixed-size reads (2026-12-15).

    python3 v0_class_test.py OUT FOLDER [ckpt=<file>] [windows=16] [copies=16] [threads=6] [val=<openwebtext_val_2M.npy>]
                             [name=<stem>] [gpt2=<matched GPT-2 folder>] [smoke=1]

A model that reads earlier tokens only through its context channels (SR2-NP-L8: no pair force, no reverse channel)
reads them in each channel j and layer through w_j(t, s) = softmax over s <= t of (t - s) log alpha_j + q_j(h_t).k_j(h_s)
/ sqrt(d_k). Without the content term this is a normalised exponential moving average, which a recursion of fixed size
computes (N_t = alpha N_{t-1} + h_t, Z_t = alpha Z_{t-1} + 1, xi_t = N_t / Z_t): the v0 class's premise (a). The test
cuts the content term back to a window of W positions (s > t - W), leaving the distance term everywhere:

  W = 0      the v0 twin: every channel is the exact moving average; a fixed state of K (d + 1) numbers per layer
  0 < W < T  a fixed state too: the moving-average state plus the last W states and keys of each layer
  W >= T     the model as trained (checked to reproduce its own forward exactly)

Readings, on OpenWebText validation windows of 512 tokens:
  1. the window curve: the change of the per-token loss and the KL divergence from the model as trained, for
     W in 0, 4, 16, 64, 128, 256, by position band (1-63, 64-127, 128-255, 256-511); a read of bounded width w
     costs nothing from W = w on at every band, a read that grows with the history costs more the later the band;
  2. the copy test: [text][n random tokens][the same n tokens again], n in 32, 64, 128, 192; the loss on the second
     copy, as trained, for the v0 twin and for windows 16, 64 and 256 (and for a matched GPT-2 if gpt2= is given).
Checks: the re-implemented channel with W >= T reproduces the model; the twin's channels equal the streamed recursion;
a window leaves every position before W unchanged; with each channel reading its own position only, changing one token
changes no other position's logits (the channels are the model's only path between positions).
Writes OUT/v0_class_<stem>.txt and .json. Inference only, on CPU.
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

OUT = Path(sys.argv[1]).resolve(); FOLDER = sys.argv[2]
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
T = 512
NW, NC = int(OPTS.get('windows', 16)), int(OPTS.get('copies', 16))
SMOKE = OPTS.get('smoke', '0') == '1'
if SMOKE:
    NW, NC = 4, 4
VAL = OPTS.get('val', str(Path.home() / 'Downloads/semsimula_splm_openwebtext/data/openwebtext_val_2M.npy'))
STEM = OPTS.get('name', 'run')
WGRID = [0, 4, 16, 64, 128, 256]
WCOPY = [0, 16, 64, 256]
NCOPY = [32, 64, 128, 192]
BANDS = [(1, 64), (64, 128), (128, 256), (256, 512)]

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
assert getattr(m, 'V_phi', None) is None, 'a pair force reads earlier positions too: this test is for models without one'
MX = sys.modules[type(xm).__module__]

# ---------------------------------------------------------------- the channels with the content term cut back to W
st = {'W': None, 'self': False, 'rec': None}
orig_xi = xm.forward
def xi_forward(h):
    if st['W'] is None and not st['self']:
        out = orig_xi(h)
    else:
        B, T_, d = h.shape; alphas = xm.alpha; dk = xm.content_d_k
        base = torch.stack([MX.causal_ema_logits(T_, alphas[k], h.dtype, h.device) for k in range(xm.K)], dim=0)
        q = xm.W_q(h).view(B, T_, xm.K, dk).permute(0, 2, 1, 3)
        kk = xm.W_k(h).view(B, T_, xm.K, dk).permute(0, 2, 1, 3)
        content = (q @ kk.transpose(-1, -2)) * (dk ** -0.5)              # (B, K, T, T)
        ti = torch.arange(T_)
        diff = ti.view(T_, 1) - ti.view(1, T_)                          # t - s
        if st['self']:                                                  # each channel reads its own position only
            logits = (base.unsqueeze(0) + content).masked_fill((diff != 0).view(1, 1, T_, T_), float('-inf'))
        else:
            inwin = (diff < st['W']).to(h.dtype)                        # the content term inside the window only
            logits = base.unsqueeze(0) + content * inwin
        w = torch.softmax(logits, dim=-1)
        out = (w @ h.unsqueeze(1)).permute(0, 2, 1, 3).contiguous()
    if st['rec'] is not None:
        st['rec'].append((h.detach().clone(), out.detach().clone()))
    return out
xm.forward = xi_forward


def logits(x, W=None, self_only=False, rec=None):
    st.update(W=W, self=self_only, rec=rec)
    with torch.enable_grad():
        lg = m(torch.from_numpy(x))[0].detach()
    st.update(W=None, self=False, rec=None)
    return lg


def ce_kl(lg, y, lg_ref):
    ls = torch.log_softmax(lg.float(), -1); lr = torch.log_softmax(lg_ref.float(), -1)
    ce = -ls.gather(-1, torch.from_numpy(y).unsqueeze(-1)).squeeze(-1)
    kl = (lr.exp() * (lr - ls)).sum(-1)
    return ce.numpy(), kl.numpy()


# ---------------------------------------------------------------- data
v = np.load(VAL).astype(np.int64)
sp = (len(v) - (T + 1)) / NW
starts = (np.arange(NW) * sp + sp / 4).astype(np.int64)           # a quarter spacing in: not the other probes' windows
xy = np.stack([v[s:s + T + 1] for s in starts]); X, Y = xy[:, :T], xy[:, 1:]
freq = np.bincount(v, minlength=50257)
POOL = np.argsort(-freq)[:20000]                                    # random tokens: uniform over the 20,000 most frequent
rng = np.random.default_rng(20261215)

res = {'model': desc, 'folder': FOLDER, 'val': VAL, 'windows': NW, 'copies': NC, 'checks': [], 'window_curve': {},
       'copy': {}}
t0 = time.time()

# ---------------------------------------------------------------- checks
xb, yb = X[:4], Y[:4]
lg0 = logits(xb)
rec = []
lg_full = logits(xb, W=T, rec=rec)
res['checks'].append(f'window {T} (the content term everywhere) against the model: max |d logit| '
                     f'{float((lg_full - lg0).abs().max()):.2e}')
rec = []
lg_twin = logits(xb, W=0, rec=rec)
alphas = xm.alpha.detach().double().clamp(min=1e-6, max=1 - 1e-6).numpy()
worst = 0.0
for h, out in rec:                                                 # one record per layer step
    hh = h.double().numpy(); oo = out.double().numpy()              # (B, T, d), (B, T, K, d)
    for k in range(xm.K):
        N = np.zeros_like(hh[:, 0]); Z = 0.0; xs = np.empty_like(hh)
        for t in range(hh.shape[1]):
            N = alphas[k] * N + hh[:, t]; Z = alphas[k] * Z + 1.0; xs[:, t] = N / Z
        worst = max(worst, float(np.abs(xs - oo[:, :, k]).max() / np.abs(oo[:, :, k]).max()))
res['checks'].append(f'twin (W = 0): channels against the streamed recursion N = a N + h, Z = a Z + 1, over {len(rec)} '
                     f'layer steps: max relative difference {worst:.2e}')
lg64 = logits(xb, W=64)
res['checks'].append(f'window 64: positions 0-63 against the model: max |d logit| {float((lg64[:, :64] - lg0[:, :64]).abs().max()):.2e}')
xs_ = xb.copy(); xs_[:, 100] = (xs_[:, 100] + 1) % 50257
la, lb = logits(xb, self_only=True), logits(xs_, self_only=True)
other = torch.ones(T, dtype=torch.bool); other[100] = False
res['checks'].append(f'channels reading their own position only, token 100 changed: max |d logit| at the other positions '
                     f'{float((la[:, other] - lb[:, other]).abs().max()):.2e} (at position 100: '
                     f'{float((la[:, 100] - lb[:, 100]).abs().max()):.2e})')
print('\n'.join(res['checks']), f'({time.time() - t0:.0f} s)', flush=True)

# ---------------------------------------------------------------- reading 1: the window curve
acc = {W: {b: {'ce': [], 'kl': []} for b in BANDS} for W in WGRID}
base_ce = {b: [] for b in BANDS}
for i in range(0, NW, 4):
    xb, yb = X[i:i + 4], Y[i:i + 4]
    lg0 = logits(xb)
    ce0, _ = ce_kl(lg0, yb, lg0)
    for b in BANDS:
        base_ce[b] += list(ce0[:, b[0]:b[1]].mean(1))
    for W in WGRID:
        ce, kl = ce_kl(logits(xb, W=W), yb, lg0)
        for b in BANDS:
            acc[W][b]['ce'] += list((ce - ce0)[:, b[0]:b[1]].mean(1))
            acc[W][b]['kl'] += list(kl[:, b[0]:b[1]].mean(1))
    print(f'  window curve: windows {i + 4}/{NW}  ({time.time() - t0:.0f} s)', flush=True)
ms = lambda a: (float(np.mean(a)), float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0)
for W in WGRID:
    res['window_curve'][str(W)] = {f'{b[0]}-{b[1] - 1}': {'d_ce': ms(acc[W][b]['ce']), 'kl': ms(acc[W][b]['kl'])}
                                   for b in BANDS}
res['base_ce'] = {f'{b[0]}-{b[1] - 1}': ms(base_ce[b]) for b in BANDS}

# ---------------------------------------------------------------- reading 2: the copy test
g2 = None
if OPTS.get('gpt2'):
    g2, g2desc = CS['gpt2_model'](OPTS['gpt2']); res['gpt2'] = g2desc
cstarts = (np.arange(NC) * ((len(v) - T) / NC) + (len(v) - T) / (2 * NC)).astype(np.int64)
for n in NCOPY:
    rows = {k: {'second': [], 'first': []} for k in ['model'] + [f'W{W}' for W in WCOPY] + (['gpt2'] if g2 else [])}
    seqs = []
    for c in range(NC):
        r = POOL[rng.integers(0, len(POOL), n)]
        seqs.append(np.concatenate([v[cstarts[c]:cstarts[c] + T + 1 - 2 * n], r, r]))     # T + 1 tokens
    S = np.stack(seqs); Xc, Yc = S[:, :T], S[:, 1:]
    a = T + 1 - 2 * n                                               # first copy at a .. a+n-1, second at a+n .. a+2n-1 = T
    first = np.arange(a, a + n - 1)                                 # predicting r[i+1] inside the first copy
    second = np.arange(a + n, a + 2 * n - 1)                        # predicting r[i+1] inside the second copy
    for i in range(0, NC, 4):
        xb, yb = Xc[i:i + 4], Yc[i:i + 4]
        runs = [('model', lambda x: logits(x))] + [(f'W{W}', lambda x, W=W: logits(x, W=W)) for W in WCOPY] + \
               ([('gpt2', lambda x: g2(x))] if g2 else [])
        for k, f in runs:
            lg = f(xb)
            ls = torch.log_softmax(lg.float(), -1)
            ce = -ls.gather(-1, torch.from_numpy(yb).unsqueeze(-1)).squeeze(-1).numpy()
            rows[k]['second'] += list(ce[:, second].mean(1)); rows[k]['first'] += list(ce[:, first].mean(1))
    res['copy'][str(n)] = {k: {'second': ms(r_['second']), 'first': ms(r_['first'])} for k, r_ in rows.items()}
    print(f'  copy test: n = {n}  ({time.time() - t0:.0f} s)', flush=True)

# ---------------------------------------------------------------- report
L = [f'The v0-class test: {FOLDER}', f'model {desc}',
     f'{NW} validation windows x {T} ({Path(VAL).name}, a quarter spacing in); copy test {NC} sequences per n; '
     f'{time.time() - t0:.0f} s', '', 'checks:'] + [f'  {c}' for c in res['checks']]
L += ['', 'loss as trained, by band (nats): ' + '  '.join(f'{k} {v_[0]:.3f}' for k, v_ in res['base_ce'].items()),
      '', '1. The window curve: change of the per-token loss (nats) and KL from the model as trained, mean over windows (se)',
      '   W = window of the content term; W = 0 is the v0 twin (every channel the exact moving average)', '']
hdr = '      W' + ''.join(f'   {f"{b[0]}-{b[1] - 1}":>22s}' for b in BANDS)
for key in ('d_ce', 'kl'):
    L += [f'   {"loss change" if key == "d_ce" else "KL from the model"}:', hdr]
    for W in WGRID:
        L.append(f'   {W:4d}' + ''.join(f'   {res["window_curve"][str(W)][f"{b[0]}-{b[1] - 1}"][key][0]:+11.4f} '
                                         f'({res["window_curve"][str(W)][f"{b[0]}-{b[1] - 1}"][key][1]:.4f})'
                                         for b in BANDS))
    L.append('')
L += ['   share of the twin\'s loss change a window recovers, 1 - d(W) / d(0):', hdr]
for W in WGRID[1:]:
    row = []
    for b in BANDS:
        k_ = f'{b[0]}-{b[1] - 1}'; d0 = res['window_curve']['0'][k_]['d_ce'][0]; dw = res['window_curve'][str(W)][k_]['d_ce'][0]
        row.append(f'   {1 - dw / d0 if d0 > 0 else float("nan"):21.3f}')
    L.append(f'   {W:4d}' + ''.join(row))
L += ['', '2. The copy test: loss (nats) on the second copy of n random tokens, mean over sequences (se);',
      '   the first copy, unpredictable, for reference', '']
keys = list(next(iter(res['copy'].values())).keys())
L.append('      n   ' + ''.join(f'{k:>18s}' for k in keys))
for n in NCOPY:
    L.append(f'   {n:4d}   ' + ''.join(f'{res["copy"][str(n)][k]["second"][0]:9.3f} ({res["copy"][str(n)][k]["second"][1]:.3f})'
                                     for k in keys))
L.append(f'   first copy, n = {NCOPY[-1]}: ' + '  '.join(f'{k} {res["copy"][str(NCOPY[-1])][k]["first"][0]:.2f}' for k in keys))
txt = '\n'.join(L) + '\n'
print('\n' + txt)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'v0_class_{STEM}.txt').write_text(txt)
(OUT / f'v0_class_{STEM}.json').write_text(json.dumps(res, indent=1))
