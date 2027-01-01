#!/usr/bin/env python3
"""Which pathway carries an earlier token to its recall? Cut one pathway at a layer and read the loss where the
token is recalled (2026-11-17, protocol p-bank-memory-conjecture: the recall pathway probe, LR2 and LR3).

    python3 recall_pathway_probe.py OUT FOLDER [ckpt=<file>] [windows=16] [threads=8] [val=<tokens.npy>]
                                    [name=<stem>] [maxfreq=8] [check=1] [arms=phioff_layers|phioff_deep|xi_layers]

Recall pairs, per window: a position q whose target last occurred at an earlier input position p, at distance
q + 1 - p in a band (near 1-16, far 17-256); tokens occurring more than `maxfreq` times in the window are excluded.
Control positions: targets that do not occur earlier in the window, with the same frequency filter. Cuts, each at
one layer, applied to every recall pair at once:
  - vel:  the velocity entering the layer is set to zero (h_prev = h); a second-order model only;
  - xi:   for each pair, p is removed from q's content-routed xi channels (its logit set to -inf); in a model whose
    channels have no content term (SR2-NC, SR2-NP-NC, tag 'xinc'; 2026-12-28) the logit is the distance term alone,
    so the cut removes p from q's moving averages and renormalises the rest;
  - phi:  for each pair, p is removed from q's V_phi sources (the causal mask at (q, p) set to False);
  - xiphi: both;
  - phioff: the whole pair force off (f_phi = 0), at one layer or at both (2026-11-22, the mean-field question:
    is the pair force's cost at recall positions or at positions that recall nothing?).
    With arms=phioff_layers (2026-11-22, for deep models such as L8-CODE) only the pair force is cut: off in every
    layer, and off in one layer at a time for each layer of the model. With arms=phioff_deep: off in every layer, in
    layer 0 only, and in every layer but layer 0 (the deep layers jointly).
  - fieldoff, readoff (2026-12-29, SR2-NP-NC-XF and SR2-NP-NC-RC, reading R2): the exchange field's force, or the
    register path's read, zero at every layer and at one layer at a time (route_switches.py).
With arms=xi_layers (2026-12-31, for models of more than two layers) only the xi cut is made, at one layer at a
time for each layer of the model: at which layers the wells are handed the recalled token.
For a model with a pair force the base pass also records the top-k sources the pair force selects at each layer,
and reads how often the earlier occurrence p is among q's selected sources, against the chance rate k / (sources
q can select). For a model with the exchange field or the register read the base pass also records their weights
(reading R3, route_switches.py): per layer, the field's routing weights per head and averaged over heads, and the
register path's kernel; for each recall pair, whether p gets the largest weight of all tokens s < q, the weight on
p renormalised over s < q, against the chance rate 1 / q, and the kernel's share on q itself.
Readings: the change of the per-token loss (nats) at near and far recall positions, at control positions and over
all positions, averaged within each window and then over windows, with the standard error over windows. The loss
of the unmodified model at each class is reported the same way (2026-12-31), so that two models read on the same
windows can be compared class by class. The windows are evenly
spaced over the validation set and offset by half a spacing, so they are not the windows of the earlier probes.
Writes OUT/recall_pathway_<stem>.txt and .json.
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
FOB = bool(getattr(m.cfg, 'first_order_overdamped', False))
xm = m.xi_module
CONTENT = getattr(xm, 'W_q', None) is not None   # False: moving averages only (tag 'xinc'), the xi cut has no content term
MX = sys.modules[type(xm).__module__]

# fresh windows: evenly spaced, offset by half a spacing
v = np.load(CS['VAL']).astype(np.int64)
sp = (len(v) - (T + 1)) / W
starts = (np.arange(W) * sp + sp / 2).astype(np.int64)
xy = np.stack([v[s:s + T + 1] for s in starts]); X, Y = xy[:, :T], xy[:, 1:]


def classes(xr, yr):
    """near / far recall pairs (q, p) and control positions q"""
    cnt = np.bincount(xr, minlength=50257); last = {}; out = {'near': [], 'far': [], 'control': []}
    for q in range(len(xr)):
        last[int(xr[q])] = q
        t = int(yr[q]); p = last.get(t)
        if cnt[t] > MAXF:
            continue
        if p is None:
            out['control'].append((q, -1)); continue
        if p == q:
            continue
        dist = q + 1 - p
        if 1 <= dist <= 16:
            out['near'].append((q, p))
        elif 17 <= dist <= 256:
            out['far'].append((q, p))
    return out


st = {'layer': None, 'cut': set(), 'cut_layer': None, 'REM': None}
orig_step = m._layer_step_langevin
def step(h, h_prev, m_b, gamma, dt_, layer_idx=0):
    st['layer'] = int(layer_idx)
    if 'vel' in st['cut'] and int(layer_idx) == st['cut_layer']:
        h_prev = h                                      # zero velocity into this layer
    return orig_step(h, h_prev, m_b, gamma, dt_, layer_idx)
m._layer_step_langevin = step

orig_xi = xm.forward
def xi_masked(h):
    """MultiChannelXi.forward, with -inf at the removed (q, p) entries: the content-routed branch, or the distance
    term alone when the channels have no content term"""
    B, T_, d = h.shape; alphas = xm.alpha
    base = torch.stack([MX.causal_ema_logits(T_, alphas[k], h.dtype, h.device) for k in range(xm.K)], dim=0)
    if CONTENT:
        dk = xm.content_d_k
        q = xm.W_q(h).view(B, T_, xm.K, dk).permute(0, 2, 1, 3)
        kk = xm.W_k(h).view(B, T_, xm.K, dk).permute(0, 2, 1, 3)
        logits = base.unsqueeze(0) + (q @ kk.transpose(-1, -2)) * (dk ** -0.5)
    else:
        logits = base.unsqueeze(0).expand(B, -1, -1, -1)
    if st['REM'] is not None:
        logits = logits.masked_fill(st['REM'].unsqueeze(1), float('-inf'))
    w = torch.softmax(logits, dim=-1)
    return (w @ h.unsqueeze(1)).permute(0, 2, 1, 3).contiguous()
def xi_forward(h):
    if 'xi' in st['cut'] and st['layer'] == st['cut_layer']:
        return xi_masked(h)
    return orig_xi(h)
xm.forward = xi_forward

orig_mask = m._pair_mask_for
def pair_mask(T_, device):
    mk = orig_mask(T_, device)
    if 'phi' in st['cut'] and st['layer'] == st['cut_layer'] and st['REM'] is not None:
        return mk.unsqueeze(0) & ~st['REM']
    return mk
m._pair_mask_for = pair_mask

PHI = getattr(m, 'V_phi', None) is not None
if PHI:
    orig_pf, orig_pp = m._pair_force_analytic, m._pair_potential
    def _phioff():
        cl = st['cut_layer']
        return 'phioff' in st['cut'] and (cl in (None, st['layer']) or (cl == 'deep' and st['layer'] >= 1))
    def pf(h_in, *a, **k):
        return torch.zeros_like(h_in) if _phioff() else orig_pf(h_in, *a, **k)
    def pp(h_in, *a, **k):
        return torch.zeros((), device=h_in.device) if _phioff() else orig_pp(h_in, *a, **k)
    m._pair_force_analytic, m._pair_potential = pf, pp
    orig_topk = m._sparse_topk_indices
    def topk(*a, **k):
        r = orig_topk(*a, **k)
        if st.get('record') is not None:
            st['record'][st['layer']] = r[0].detach()   # (B, T, k) source indices
        return r
    m._sparse_topk_indices = topk

ARMS = [('base', set(), None)] + ([] if FOB else [('vel@1', {'vel'}, 1)]) + \
       [('xi@1', {'xi'}, 1), ('phi@1', {'phi'}, 1), ('xiphi@1', {'xi', 'phi'}, 1), ('xiphi@0', {'xi', 'phi'}, 0),
        ('phi@0', {'phi'}, 0), ('phioff', {'phioff'}, None), ('phioff@0', {'phioff'}, 0), ('phioff@1', {'phioff'}, 1)]
if OPTS.get('arms') == 'phioff_layers':
    import re
    NL = int(re.search(r'_L(\d+)probe', desc).group(1))
    ARMS = [('base', set(), None), ('phioff', {'phioff'}, None)] + [(f'phioff@{L}', {'phioff'}, L) for L in range(NL)]
elif OPTS.get('arms') == 'phioff_deep':           # the deep layers jointly: off at every layer but layer 0
    ARMS = [('base', set(), None), ('phioff', {'phioff'}, None), ('phioff@0', {'phioff'}, 0), ('phioff@1+', {'phioff'}, 'deep')]
if getattr(m, 'V_phi', None) is None:              # SR2-NP (2026-11-21): no pair force, so only the xi cuts
    ARMS = [a for a in ARMS if a[0] in ('base', 'vel@1', 'xi@1')] + [('xi@0', {'xi'}, 0)]
XI_ONLY = OPTS.get('arms') == 'xi_layers'          # 2026-12-31: the xi cut at every layer of the model, and nothing else
if XI_ONLY:
    ARMS = [('base', set(), None)] + [(f'xi@{l_}', {'xi'}, l_) for l_ in range(m.cfg.L)]
CLS = ('near', 'far', 'control', 'all')
per = {a: {c: [] for c in CLS} for a, _, _ in ARMS}
from collections import defaultdict
sel = defaultdict(lambda: {c: [] for c in ('near', 'far')})      # per layer and window: selected rate, chance rate
# 2026-12-29: the exchange field and the register read off (R2) and their weights at the recall pairs (R3)
from route_switches import Routes, pair_rates
RT = Routes(m)
ROUTE = {'fieldoff': 'field', 'readoff': 'read'}
for _key, _route in ROUTE.items():
    if getattr(RT, _route) is not None and not XI_ONLY:
        ARMS += [(_key, {_key}, None)] + [(f'{_key}@{l_}', {_key}, l_) for l_ in range(m.cfg.L)]
HAS_ROUTES = RT.field is not None or RT.read is not None
per.update({a: {c: [] for c in CLS} for a, _, _ in ARMS if a not in per})
rsel = defaultdict(lambda: {c: [] for c in ('near', 'far')})     # per (matrix, layer) and window


def route_rates(cl, B):
    for Ls, rec in RT.record.items():
        mats = {}
        if 'field' in rec:
            Wf = rec['field'][0]                                   # (B, H, T, T)
            mats['field, heads averaged'] = Wf.mean(1)
            for c_ in range(Wf.shape[1]):
                mats[f'field head {c_}'] = Wf[:, c_]
        if 'read' in rec and 'write' in rec:
            mats['register kernel'] = RT.register_kernel(Ls)       # (B, T, T)
        for name, Wm in mats.items():
            for b in range(B):
                for c in ('near', 'far'):
                    if cl[b][c]:
                        hit, wp, ch, sf = pair_rates(Wm[b], cl[b][c])
                        rsel[(name, Ls)][c].append((float(np.mean(hit)), float(np.mean(wp)), float(np.mean(ch)),
                                                    float(np.mean(sf))))
n_cls = {c: 0 for c in ('near', 'far', 'control')}
base_abs = {c: [] for c in CLS}                   # the unmodified model's loss at each class, per window
checks = []
for i in range(0, W, 4):
    xb, yb = X[i:i + 4], Y[i:i + 4]; B = len(xb)
    cl = [classes(xb[b], yb[b]) for b in range(B)]
    REM = torch.zeros(B, T, T, dtype=torch.bool)
    for b in range(B):
        for c in ('near', 'far'):
            for q, p in cl[b][c]:
                REM[b, q, p] = True
    for c in n_cls:
        n_cls[c] += sum(len(cl[b][c]) for b in range(B))
    ce = {}
    for a, cut, L in ARMS:
        st.update(cut=cut, cut_layer=L, REM=REM if cut & {'xi', 'phi'} else None,
                  record={} if (a == 'base' and PHI) else None)
        _rk = next((k_ for k_ in cut if k_ in ROUTE), None)
        RT.set(off={ROUTE[_rk]} if _rk else (), layer=L if _rk else None,
               record={} if (a == 'base' and HAS_ROUTES) else None)
        with torch.enable_grad():                       # the V_phi pair force is an autograd gradient here
            lg = m(torch.from_numpy(xb))[0].detach()
        if RT.record:
            route_rates(cl, B)
            if OPTS.get('check', '0') == '1' and i == 0:
                checks += [f'{k_}: max |d| {v_:.2e}' for k_, v_ in RT.check_records().items()]
        RT.set()
        if st['record']:
            mk = orig_mask(T, 'cpu'); n_src = mk.sum(-1) if mk.dim() == 2 else None
            for Ls, idx in st['record'].items():
                k_ = idx.shape[-1]
                for b in range(B):
                    for c in ('near', 'far'):
                        if not cl[b][c]:
                            continue
                        hit = [float((idx[b, q] == p).any()) for q, p in cl[b][c]]
                        ch = [min(1.0, k_ / max(1, int(n_src[q]))) for q, _ in cl[b][c]]
                        sel[Ls][c].append((float(np.mean(hit)), float(np.mean(ch))))
        ce[a] = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(),
                                                  torch.from_numpy(yb).reshape(-1), reduction='none').view(B, T)
    if OPTS.get('check', '0') == '1' and i == 0:
        _cut = 'xiphi@1' if 'xiphi@1' in ce else 'xi@1'
        # the re-implemented xi branch reproduces the model's own with nothing removed; a cut leaves earlier
        # positions than the first recall position unchanged (causality)
        st.update(cut={'xi'}, cut_layer=1, REM=torch.zeros(B, T, T, dtype=torch.bool))
        with torch.enable_grad():
            lg_e = m(torch.from_numpy(xb))[0].detach()
        ce_e = torch.nn.functional.cross_entropy(lg_e.reshape(-1, lg_e.shape[-1]).float(),
                                                 torch.from_numpy(yb).reshape(-1), reduction='none').view(B, T)
        checks.append(f'xi re-implementation with nothing removed: max |d loss| {float((ce_e - ce["base"]).abs().max()):.2e}')
        if HAS_ROUTES:
            st.update(cut=set(), cut_layer=None, REM=None, record=None)
            with torch.enable_grad():
                lg_r = m(torch.from_numpy(xb))[0].detach()
            with RT.unpatched(), torch.enable_grad():
                lg_u = m(torch.from_numpy(xb))[0].detach()
            ce_r = torch.nn.functional.cross_entropy(lg_r.reshape(-1, lg_r.shape[-1]).float(),
                                                     torch.from_numpy(yb).reshape(-1), reduction='none').view(B, T)
            checks.append(f'route switches restored after the off arms: max |d loss| '
                          f'{float((ce_r - ce["base"]).abs().max()):.2e}; patched against unpatched forward: '
                          f'max |d logit| {float((lg_r - lg_u).abs().max()):.2e}')
            for a_ in [a_ for a_, c_, _ in ARMS if c_ & set(ROUTE)]:
                checks.append(f'{a_} acts: mean |d loss| over all positions {float((ce[a_] - ce["base"]).abs().mean()):.3e}')
        q0 = min(q for b in range(B) for c in ('near', 'far') for q, _ in cl[b][c])
        checks.append(f'cut {_cut} before the first recall position ({q0}): max |d loss| '
                      f'{float((ce[_cut][:, :q0] - ce["base"][:, :q0]).abs().max()):.2e}')
    for a, _, _ in ARMS:
        d_ = ce[a] - ce['base']
        for b in range(B):
            for c in ('near', 'far', 'control'):
                qs = [q for q, _ in cl[b][c]]
                per[a][c].append(float(d_[b, qs].mean()) if qs else float('nan'))
            per[a]['all'].append(float(d_[b].mean()))
    for b in range(B):
        for c in ('near', 'far', 'control'):
            qs = [q for q, _ in cl[b][c]]
            base_abs[c].append(float(ce['base'][b, qs].mean()) if qs else float('nan'))
        base_abs['all'].append(float(ce['base'][b].mean()))
    st.update(cut=set(), cut_layer=None, REM=None, record=None)
    print(f'windows {i + 4}/{W}', flush=True)

res = {'n': n_cls, 'arms': {}, 'checks': checks, 'first_order': FOB}
lines = [f'Recall pathway probe: {FOLDER}', f'model {desc}',
         f'{W} fresh validation windows x {T} ({Path(CS["VAL"]).name}; offset half a spacing); first order {FOB}; '
         f'tokens over {MAXF} occurrences per window excluded; positions: {n_cls}',
         'change of the per-token loss (nats) at the class, mean over windows (se over windows)', '',
         f'{"cut":>10}  {"near recall":>18}  {"far recall":>18}  {"control":>18}  {"all positions":>18}  {"far / control":>13}']
for a, _, _ in ARMS:
    r = {}
    for c in CLS:
        x_ = np.array(per[a][c]); x_ = x_[np.isfinite(x_)]
        r[c] = [float(x_.mean()), float(x_.std(ddof=1) / np.sqrt(len(x_))) if len(x_) > 1 else float('nan')]
    r['per_window'] = per[a]
    res['arms'][a] = r
    ratio = r['far'][0] / r['control'][0] if r['control'][0] != 0 else float('nan')
    lines.append(f'{a:>10}  {r["near"][0]:+9.4f} ({r["near"][1]:.4f})  {r["far"][0]:+9.4f} ({r["far"][1]:.4f})  '
                 f'{r["control"][0]:+9.4f} ({r["control"][1]:.4f})  {r["all"][0]:+9.4f} ({r["all"][1]:.4f})  {ratio:13.2f}')
res['base_loss'] = {}
for c in CLS:
    x_ = np.array(base_abs[c]); x_ = x_[np.isfinite(x_)]
    res['base_loss'][c] = [float(x_.mean()), float(x_.std(ddof=1) / np.sqrt(len(x_))) if len(x_) > 1 else float('nan')]
res['base_loss']['per_window'] = base_abs
_bl = res['base_loss']
lines += ['', 'loss of the unmodified model at the class (nats), mean over windows (se over windows)',
          f'{"base loss":>10}  {_bl["near"][0]:9.4f} ({_bl["near"][1]:.4f})  {_bl["far"][0]:9.4f} ({_bl["far"][1]:.4f})  '
          f'{_bl["control"][0]:9.4f} ({_bl["control"][1]:.4f})  {_bl["all"][0]:9.4f} ({_bl["all"][1]:.4f})']
if any(sel[L][c] for L in sel for c in sel[L]):
    lines += ['', 'the pair force\'s top-k sources: how often the earlier occurrence p is among q\'s selected sources '
              '(mean over windows, se), against the chance rate k / (sources q can select)']
    res['selection'] = {}
    for L in sorted(sel):
        for c in ('near', 'far'):
            if not sel[L][c]:
                continue
            hv = np.array([x[0] for x in sel[L][c]]); cv = np.array([x[1] for x in sel[L][c]])
            res['selection'][f'{c}@{L}'] = {'selected': [float(hv.mean()), float(hv.std(ddof=1) / np.sqrt(len(hv)))],
                                            'chance': float(cv.mean())}
            lines.append(f'  layer {L}, {c:>4} recall: selected {hv.mean():.3f} ({hv.std(ddof=1) / np.sqrt(len(hv)):.3f}); '
                         f'chance {cv.mean():.3f}; ratio {hv.mean() / cv.mean():.2f}')
if rsel:
    lines += ['', 'the routes\' weights at the recall pairs: how often the earlier occurrence p gets the largest weight of',
              'all tokens s < q (mean over windows, se), the mean weight on p renormalised over s < q, the chance rate 1 / q,',
              'and the share of the row on q itself (the register kernel only; the field has no weight on q)']
    res['route_weights'] = {}
    for (name, L_), d_ in sorted(rsel.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        for c in ('near', 'far'):
            if not d_[c]:
                continue
            hv, wv, cv, sv = (np.array([x[j] for x in d_[c]]) for j in range(4))
            se = float(hv.std(ddof=1) / np.sqrt(len(hv))) if len(hv) > 1 else float('nan')
            res['route_weights'][f'{name}/{c}@{L_}'] = {'largest': [float(hv.mean()), se], 'weight_on_p': float(wv.mean()),
                                                         'chance': float(cv.mean()), 'self_share': float(sv.mean())}
            lines.append(f'  layer {L_}, {name:>22}, {c:>4} recall: largest on p {hv.mean():.3f} ({se:.3f}); weight on p '
                         f'{wv.mean():.3f}; chance {cv.mean():.4f}; ratio {hv.mean() / cv.mean():.1f}'
                         + (f'; on q itself {sv.mean():.3f}' if name == 'register kernel' else ''))
if checks:
    lines += ['', 'checks:'] + ['  ' + c for c in checks]
stem = OPTS.get('name', FOLDER[-40:])
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'recall_pathway_{stem}.txt').write_text('\n'.join(lines) + '\n')
(OUT / f'recall_pathway_{stem}.json').write_text(json.dumps({'folder': FOLDER, 'model': desc, **res}, indent=1))
print('\n'.join(lines))
