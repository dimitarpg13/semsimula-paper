#!/usr/bin/env python3
"""How much weight does a content-addressed channel put on the earlier occurrence of the token to be recalled,
against the same channel's distance term alone? (2026-12-28, for the overview of the context-channel series,
companion_notes/pair_force_without_content/00_Context_Channels_Without_the_Content_Term.md §4.)

    python3 channel_weights_at_recall.py OUT FOLDER [ckpt=<file>] [windows=16] [threads=8] [val=<tokens.npy>]
                                         [name=<stem>] [maxfreq=8]

The model's own channel weights, read in one ordinary forward pass. At each layer the hook takes the states h the
channels read and rebuilds, for every channel j, the two weight matrices

  content-addressed  w_j(t,s) = softmax_s[(t-s) ln alpha_j + q_j(h_t).k_j(h_s)/sqrt(d_k)]   (the model's own)
  distance alone     w_j(t,s) = softmax_s[(t-s) ln alpha_j]                                 (same trained decay)

and checks that the first reproduces the channel summaries the model computed. Recall pairs as in
recall_pathway_probe.py: a position q whose target last occurred at an earlier input position p, near (q + 1 - p in
1-16) or far (17-256); tokens occurring more than `maxfreq` times in the window are excluded; the same windows (evenly
spaced, offset by half a spacing). Per layer, channel and band: the median and quartiles of both weights on p over
the pairs, the median ratio, and the share of pairs where p is the source with the largest content-addressed weight.
For window 0 it also stores, per layer and channel, the whole weight row of the far pair whose p gets the largest
content-addressed weight (positions and weights only, no tokens).

Writes OUT/channel_weights_<stem>.txt and .json. Inference only, on CPU.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(sys.argv[1]).resolve(); FOLDER = sys.argv[2]
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
W, T, MAXF = int(OPTS.get('windows', 16)), 512, int(OPTS.get('maxfreq', 8))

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
print('model:', desc, flush=True)
xm = m.xi_module
assert getattr(xm, 'W_q', None) is not None, 'the channels have no content term: nothing to compare'
MX = sys.modules[type(xm).__module__]
K, DK = xm.K, xm.content_d_k

v = np.load(CS['VAL']).astype(np.int64)
sp = (len(v) - (T + 1)) / W
starts = (np.arange(W) * sp + sp / 2).astype(np.int64)
xy = np.stack([v[s:s + T + 1] for s in starts]); X, Y = xy[:, :T], xy[:, 1:]


def classes(xr, yr):
    """near / far recall pairs (q, p), as in recall_pathway_probe.py"""
    cnt = np.bincount(xr, minlength=50257); last = {}; out = {'near': [], 'far': []}
    for q in range(len(xr)):
        last[int(xr[q])] = q
        t = int(yr[q]); p = last.get(t)
        if cnt[t] > MAXF or p is None or p == q:
            continue
        dist = q + 1 - p
        if 1 <= dist <= 16:
            out['near'].append((q, p))
        elif 17 <= dist <= 256:
            out['far'].append((q, p))
    return out


st = {'layer': None, 'rec': {}, 'calls': {}}
orig_step = m._layer_step_langevin
def step(h, h_prev, m_b, gamma, dt_, layer_idx=0):
    st['layer'] = int(layer_idx)
    return orig_step(h, h_prev, m_b, gamma, dt_, layer_idx)
m._layer_step_langevin = step
orig_xi = xm.forward
def xi_forward(h):
    out = orig_xi(h); st['calls'][st['layer']] = st['calls'].get(st['layer'], 0) + 1
    if st['layer'] not in st['rec']:
        st['rec'][st['layer']] = (h.detach().clone(), out.detach().clone())
    return out
xm.forward = xi_forward


def weights(h):
    """(B, K, T, T) content-addressed and (K, T, T) distance-alone weights, and the summaries from the first"""
    B, T_, d = h.shape; alphas = xm.alpha.detach()
    base = torch.stack([MX.causal_ema_logits(T_, alphas[k], h.dtype, h.device) for k in range(K)], dim=0)
    q = xm.W_q(h).view(B, T_, K, DK).permute(0, 2, 1, 3)
    kk = xm.W_k(h).view(B, T_, K, DK).permute(0, 2, 1, 3)
    w_c = torch.softmax(base.unsqueeze(0) + (q @ kk.transpose(-1, -2)) * DK ** -0.5, dim=-1)
    w_d = torch.softmax(base, dim=-1)
    return w_c, w_d, (w_c @ h.unsqueeze(1)).permute(0, 2, 1, 3)


acc = {}            # (layer, channel, band) -> lists
example = {}        # (layer, channel) -> row of window 0's far pair with the largest content-addressed weight on p
checks = []
for i in range(0, W, 4):
    xb = X[i:i + 4]; yb = Y[i:i + 4]; B = len(xb)
    cl = [classes(xb[b], yb[b]) for b in range(B)]
    st.update(rec={}, calls={})
    with torch.enable_grad():                       # the V_phi pair force is an autograd gradient here
        m(torch.from_numpy(xb))
    calls = st['calls']
    for L, (h, xi_model) in sorted(st['rec'].items()):
        with torch.no_grad():
            w_c, w_d, xi_re = weights(h)
        err = float((xi_re - xi_model).abs().max())
        if i == 0:
            checks.append(f'layer {L}: rebuilt summaries against the model\'s own: max |diff| {err:.2e}; '
                          f'channel calls per layer in one pass {calls} (the first call of each layer is read)')
        assert err < 1e-3, err
        for b in range(B):
            for band in ('near', 'far'):
                for q, p in cl[b][band]:
                    rc = w_c[b, :, q, :q + 1]                       # (K, q + 1)
                    top = rc.argmax(-1)
                    for j in range(K):
                        a = acc.setdefault((L, j, band), {'c': [], 'd': [], 'top': [], 'dist': [], 'chance': []})
                        a['c'].append(float(rc[j, p])); a['d'].append(float(w_d[j, q, p]))
                        a['top'].append(int(top[j]) == p); a['dist'].append(q + 1 - p)
                        a['chance'].append(1.0 / (q + 1))
            if i == 0 and b == 0:
                for j in range(K):
                    best = max(cl[0]['far'], key=lambda qp: float(w_c[0, j, qp[0], qp[1]]))
                    q, p = best
                    example[(L, j)] = {'q': q, 'p': p, 'distance': q + 1 - p,
                                       'content': [float(x) for x in w_c[0, j, q, :q + 1]],
                                       'distance_alone': [float(x) for x in w_d[j, q, :q + 1]]}
    print(f'windows {i + B}/{W}', flush=True)

alpha = [float(a) for a in xm.alpha.detach()]
tau = [-1.0 / np.log(a) for a in alpha]          # decay length: 1/e of the weight
n_pairs = {band: len(acc[(0, 0, band)]['c']) for band in ('near', 'far')}
stem = OPTS.get('name', Path(FOLDER).name[:40])
lines = [f'channel weights at recall positions: {FOLDER}', f'model: {desc}',
         f'windows {W} (offset half a spacing), maxfreq {MAXF}; pairs: near {n_pairs["near"]}, far {n_pairs["far"]}',
         'trained decays: ' + ', '.join(f'{a:.4f} (tau {t:.1f})' for a, t in zip(alpha, tau)), ''] + checks + ['',
         'weight on the earlier occurrence p: median [quartiles], content-addressed vs distance alone; median ratio; '
         'share of pairs where p has the largest content-addressed weight of all sources (chance: the mean of 1 / sources; '
         'with the distance alone the largest weight is always on the token itself); share of pairs with a weight on p '
         'above 0.1, content-addressed vs distance alone']
res = {}
for (L, j, band), a in sorted(acc.items()):
    c, d = np.array(a['c']), np.array(a['d'])
    r = {'n': int(len(c)), 'content_median': float(np.median(c)), 'content_q25': float(np.quantile(c, .25)),
         'content_q75': float(np.quantile(c, .75)), 'dist_median': float(np.median(d)),
         'dist_q25': float(np.quantile(d, .25)), 'dist_q75': float(np.quantile(d, .75)),
         'ratio_median': float(np.median(c / d)), 'top_share': float(np.mean(a['top'])),
         'top_chance': float(np.mean(a['chance'])),
         'over_0p1_content': float(np.mean(c > 0.1)), 'over_0p1_dist': float(np.mean(d > 0.1)),
         'distance_median': float(np.median(a['dist'])),
         'pairs_content': [float(f'{x:.4g}') for x in c], 'pairs_dist': [float(f'{x:.4g}') for x in d],
         'pairs_distance': [int(x) for x in a['dist']]}
    res[f'L{L}_ch{j}_{band}'] = r
    lines.append(f'layer {L} channel {j} (alpha {alpha[j]:.3f}) {band:>4}: content {r["content_median"]:.2e} '
                 f'[{r["content_q25"]:.1e}, {r["content_q75"]:.1e}]  distance alone {r["dist_median"]:.2e} '
                 f'[{r["dist_q25"]:.1e}, {r["dist_q75"]:.1e}]  ratio {r["ratio_median"]:.1f}  '
                 f'p on top {r["top_share"]:.3f} (chance {r["top_chance"]:.3f})  weight on p > 0.1: '
                 f'{r["over_0p1_content"]:.3f} vs {r["over_0p1_dist"]:.3f}')
lines.append('')
for (L, j), e in sorted(example.items()):
    lines.append(f'example, window 0, layer {L} channel {j}: q {e["q"]}, p {e["p"]}, distance {e["distance"]}; '
                 f'weight on p {e["content"][e["p"]]:.3e} vs {e["distance_alone"][e["p"]]:.3e}')
(OUT / f'channel_weights_{stem}.txt').write_text('\n'.join(lines) + '\n')
(OUT / f'channel_weights_{stem}.json').write_text(json.dumps(
    {'folder': FOLDER, 'model': desc, 'windows': W, 'maxfreq': MAXF, 'alpha': alpha, 'checks': checks,
     'pairs': n_pairs, 'stats': res,
     'example': {f'L{L}_ch{j}': e for (L, j), e in example.items()}}, indent=1))
print('\n'.join(lines))
