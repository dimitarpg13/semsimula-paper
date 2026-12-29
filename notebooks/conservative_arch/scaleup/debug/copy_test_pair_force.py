#!/usr/bin/env python3
"""The copy test on any two-layer ladder model, with the pair force on or off and the content term kept or cut
(2026-12-28; the content term x pair force factorial, companion_notes/pair_force_without_content/01_Design_and_Calls.md).

    python3 copy_test_pair_force.py OUT FOLDER [ckpt=<file>] [copies=16] [threads=6] [val=<openwebtext_val_2M.npy>]
                                    [name=<stem>]

The sequences are the v0-class test's (v0_class_test.py, reading 2): [text][n random tokens][the same n tokens again],
n in 32, 64, 128, 192, the random tokens drawn uniformly from the 20,000 most frequent tokens of the validation set,
16 sequences per n from the same generator seed, so the numbers compare with that test's. The second copy can be
predicted only by finding, for the token at q, its earlier occurrence in the first copy and reading the token after
it, at p = q - n + 1: a read addressed by content. Variants of the model:

  model        as trained
  phioff       the pair force off at every layer (a model with a pair force)
  twin         the content term cut: each channel the moving average of its distance term alone, w_j(t, s)
               proportional to alpha_j^(t - s) (a model with a content term)
  twin+phioff  both cut: a state of fixed size, a v0 simulator (a model with both)
  fieldoff     the exchange field's force zero at every layer (a model with the field; 2026-12-29, SR2-NP-NC-XF R4)
  readoff      the register path's read zero at every layer (a model with the reverse channel; SR2-NP-NC-RC R4)

A model without a content term and without a pair force (SR2-NP-NC) is a v0 simulator as trained.

Readings: the loss on the second copy, mean over sequences, with its standard error, and on the first copy (which
cannot be predicted) for reference; for a model with a pair force, as trained, how often p is among the top-k
sources the pair force selects for q at each layer, against the chance rate k / (sources q can select); for a
model with the exchange field or the register read, as trained, how often p gets the largest weight of all tokens
s < q in the field's routing (per head and averaged over heads) and in the register path's kernel, per layer,
against the chance rate 1 / q (route_switches.py).

Checks: the re-implemented twin channels equal MultiChannelXi's own moving-average path on a random input; with
nothing cut the patched model reproduces its own forward exactly.
Writes OUT/copy_test_<stem>.txt and .json. Inference only, on CPU.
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
NC = int(OPTS.get('copies', 16))
VAL = OPTS.get('val', str(Path.home() / 'Downloads/semsimula_splm_openwebtext/data/openwebtext_val_2M.npy'))
STEM = OPTS.get('name', 'run')
NCOPY = [32, 64, 128, 192]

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
MX = sys.modules[type(xm).__module__]
CONTENT = getattr(xm, 'W_q', None) is not None
PHI = getattr(m, 'V_phi', None) is not None

# ---------------------------------------------------------------- the cuts
st = {'twin': False, 'phioff': False, 'layer': None, 'record': None}
orig_xi = xm.forward
def xi_twin(h):
    """each channel the moving average of its distance term alone: MultiChannelXi.forward with no content term"""
    B, T_, d = h.shape
    base = torch.stack([MX.causal_ema_logits(T_, xm.alpha[k], h.dtype, h.device) for k in range(xm.K)], dim=0)
    w = torch.softmax(base, dim=-1)                                  # (K, T, T)
    return (w.unsqueeze(0) @ h.unsqueeze(1)).permute(0, 2, 1, 3).contiguous()
def xi_forward(h):
    return xi_twin(h) if st['twin'] else orig_xi(h)
xm.forward = xi_forward

orig_step = m._layer_step_langevin
def step(h, h_prev, m_b, gamma, dt_, layer_idx=0):
    st['layer'] = int(layer_idx)
    return orig_step(h, h_prev, m_b, gamma, dt_, layer_idx)
m._layer_step_langevin = step

if PHI:
    orig_pf, orig_pp = m._pair_force_analytic, m._pair_potential
    def pf(h_in, *a, **k):
        return torch.zeros_like(h_in) if st['phioff'] else orig_pf(h_in, *a, **k)
    def pp(h_in, *a, **k):
        return torch.zeros((), device=h_in.device) if st['phioff'] else orig_pp(h_in, *a, **k)
    m._pair_force_analytic, m._pair_potential = pf, pp
    orig_topk = m._sparse_topk_indices
    def topk(*a, **k):
        r = orig_topk(*a, **k)
        if st['record'] is not None:
            st['record'][st['layer']] = r[0].detach()                # (B, T, k) source indices
        return r
    m._sparse_topk_indices = topk

from route_switches import Routes, pair_rates                       # 2026-12-29: the field and the register read
RT = Routes(m)
HAS_ROUTES = RT.field is not None or RT.read is not None
VARIANTS = [('model', False, False, None)] + ([('phioff', False, True, None)] if PHI else []) + \
           ([('twin', True, False, None)] if CONTENT else []) + \
           ([('twin+phioff', True, True, None)] if CONTENT and PHI else []) + \
           ([('fieldoff', False, False, 'field')] if RT.field is not None else []) + \
           ([('readoff', False, False, 'read')] if RT.read is not None else [])


def logits(x, twin=False, phioff=False, record=None, route=None, route_record=None):
    st.update(twin=twin, phioff=phioff, record=record)
    RT.set(off={route} if route else (), record=route_record)
    with torch.enable_grad():                                        # the pair force is an autograd gradient
        lg = m(torch.from_numpy(x))[0].detach()
    st.update(twin=False, phioff=False, record=None)
    return lg


PATCHED = ('_layer_step_langevin',) + (('_pair_force_analytic', '_pair_potential', '_sparse_topk_indices') if PHI else ())


def unpatched_logits(x):
    """the model's own forward, every patch removed for the call"""
    saved = {a: m.__dict__.pop(a) for a in PATCHED}; xf = xm.__dict__.pop('forward')
    try:
        with RT.unpatched(), torch.enable_grad():
            return m(torch.from_numpy(x))[0].detach()
    finally:
        m.__dict__.update(saved); xm.forward = xf


def ms(a):
    a = np.asarray(a, dtype=float)
    return [float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0]


# ---------------------------------------------------------------- data: the v0-class test's copy sequences
v = np.load(VAL).astype(np.int64)
freq = np.bincount(v, minlength=50257)
POOL = np.argsort(-freq)[:20000]
rng = np.random.default_rng(20261215)
cstarts = (np.arange(NC) * ((len(v) - T) / NC) + (len(v) - T) / (2 * NC)).astype(np.int64)

res = {'model': desc, 'folder': FOLDER, 'val': VAL, 'copies': NC, 'content_term': CONTENT, 'pair_force': PHI,
       'variants': [k for k, _, _, _ in VARIANTS], 'checks': [], 'copy': {}, 'selection': {}, 'route_weights': {}}

# ---------------------------------------------------------------- checks
g = torch.Generator().manual_seed(0)
h_chk = torch.randn(2, 64, m.cfg.d, generator=g)
ref = torch.stack([MX.causal_ema_weights(64, xm.alpha[k], h_chk.dtype, h_chk.device) @ h_chk for k in range(xm.K)], 2)
res['checks'].append(f'twin channels against causal_ema_weights: max |d| {float((xi_twin(h_chk) - ref).abs().max()):.2e}')

t0 = time.time()
for n in NCOPY:
    rows = {k: {'second': [], 'first': []} for k, _, _, _ in VARIANTS}
    sel = {}
    rsel = {}
    seqs = []
    for c in range(NC):
        r = POOL[rng.integers(0, len(POOL), n)]
        seqs.append(np.concatenate([v[cstarts[c]:cstarts[c] + T + 1 - 2 * n], r, r]))     # T + 1 tokens
    S = np.stack(seqs); Xc, Yc = S[:, :T], S[:, 1:]
    a = T + 1 - 2 * n                                                # first copy at a .. a+n-1, second at a+n .. a+2n-1 = T
    first = np.arange(a, a + n - 1)                                  # predicting r[i+1] inside the first copy
    second = np.arange(a + n, a + 2 * n - 1)                         # predicting r[i+1] inside the second copy
    for i in range(0, NC, 4):
        xb, yb = Xc[i:i + 4], Yc[i:i + 4]
        for k, tw, po, ro in VARIANTS:
            rec = {} if (k == 'model' and PHI) else None
            rrec = {} if (k == 'model' and HAS_ROUTES) else None
            lg = logits(xb, tw, po, rec, ro, rrec)
            if rrec:
                for L_, rr_ in rrec.items():
                    mats = {}
                    if 'field' in rr_:
                        mats['field, heads averaged'] = rr_['field'][0].mean(1)
                        for c_ in range(rr_['field'][0].shape[1]):
                            mats[f'field head {c_}'] = rr_['field'][0][:, c_]
                    if 'read' in rr_ and 'write' in rr_:
                        mats['register kernel'] = RT.register_kernel(L_)
                    for name, Wm in mats.items():
                        hit, ch = [], []
                        for b in range(Wm.shape[0]):
                            h_, _, c__, _ = pair_rates(Wm[b], [(int(q), int(q) - n + 1) for q in second])
                            hit += h_; ch += c__
                        rsel.setdefault((name, L_), {'hit': [], 'chance': []})
                        rsel[(name, L_)]['hit'].append(float(np.mean(hit)))
                        rsel[(name, L_)]['chance'].append(float(np.mean(ch)))
                if n == NCOPY[0] and i == 0:
                    res['checks'] += [f'{k_}: max |d| {v_:.2e}' for k_, v_ in RT.check_records().items()]
                RT.set()
            if n == NCOPY[0] and i == 0 and k == 'model':
                lg_own = unpatched_logits(xb)
                res['checks'].append(f'patched model with nothing cut against its own forward: max |d logit| '
                                     f'{float((lg - lg_own).abs().max()):.2e}')
            ls = torch.log_softmax(lg.float(), -1)
            ce = -ls.gather(-1, torch.from_numpy(yb).unsqueeze(-1)).squeeze(-1).numpy()
            rows[k]['second'] += list(ce[:, second].mean(1)); rows[k]['first'] += list(ce[:, first].mean(1))
            if rec:
                mk = m._pair_mask_for(T, 'cpu'); n_src = mk.sum(-1)
                for L_, idx in rec.items():
                    k_ = idx.shape[-1]
                    hit = [float((idx[b, q] == q - n + 1).any()) for b in range(idx.shape[0]) for q in second]
                    ch = [min(1.0, k_ / max(1, int(n_src[q]))) for b in range(idx.shape[0]) for q in second]
                    sel.setdefault(L_, {'hit': [], 'chance': []})
                    sel[L_]['hit'].append(float(np.mean(hit))); sel[L_]['chance'].append(float(np.mean(ch)))
    res['copy'][str(n)] = {k: {'second': ms(r_['second']), 'first': ms(r_['first'])} for k, r_ in rows.items()}
    res['selection'][str(n)] = {str(L_): {'selected': ms(s_['hit']), 'chance': float(np.mean(s_['chance']))}
                                for L_, s_ in sel.items()}
    res['route_weights'][str(n)] = {f'{name}/{L_}': {'largest': ms(s_['hit']), 'chance': float(np.mean(s_['chance']))}
                                    for (name, L_), s_ in rsel.items()}
    print(f'  copy test: n = {n}  ({time.time() - t0:.0f} s)', flush=True)

# ---------------------------------------------------------------- report
L = [f'Copy test with the pair force and the content term: {FOLDER}', f'model {desc}',
     f'content term: {"yes" if CONTENT else "no"}; pair force: {"yes" if PHI else "no"}; '
     f'{NC} sequences per n ({Path(VAL).name}); the v0-class test\'s sequences', '',
     'loss (nats) on the second copy of n random tokens, mean over sequences (se)', '']
keys = [k for k, _, _, _ in VARIANTS]
L.append('      n   ' + ''.join(f'{k:>18s}' for k in keys))
for n in NCOPY:
    L.append(f'   {n:4d}   ' + ''.join(f'{res["copy"][str(n)][k]["second"][0]:9.3f} ({res["copy"][str(n)][k]["second"][1]:.3f})'
                                     for k in keys))
L.append(f'   first copy, n = {NCOPY[-1]}: ' + '  '.join(f'{k} {res["copy"][str(NCOPY[-1])][k]["first"][0]:.2f}' for k in keys))
if PHI:
    L += ['', 'the pair force as trained: how often p = q - n + 1 (the first copy\'s next token) is among the top-k sources',
          'it selects for q, mean over batches of four sequences (se), against the chance rate k / (sources q can select)']
    for n in NCOPY:
        for L_, s_ in res['selection'][str(n)].items():
            L.append(f'   n = {n:3d}, layer {L_}: selected {s_["selected"][0]:.3f} ({s_["selected"][1]:.3f}); '
                     f'chance {s_["chance"]:.3f}; ratio {s_["selected"][0] / s_["chance"]:.2f}')
if HAS_ROUTES:
    L += ['', 'the routes as trained: how often p = q - n + 1 (the first copy\'s next token) gets the largest weight of all',
          'tokens s < q, mean over batches of four sequences (se), against the chance rate 1 / q']
    for n in NCOPY:
        for key, s_ in sorted(res['route_weights'][str(n)].items(), key=lambda kv: (kv[0].split('/')[1], kv[0])):
            name, L_ = key.rsplit('/', 1)
            L.append(f'   n = {n:3d}, layer {L_}, {name:>22}: largest on p {s_["largest"][0]:.3f} ({s_["largest"][1]:.3f}); '
                     f'chance {s_["chance"]:.4f}; ratio {s_["largest"][0] / s_["chance"]:.1f}')
L += ['', 'checks:'] + ['  ' + c for c in res['checks']]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'copy_test_{STEM}.txt').write_text('\n'.join(L) + '\n')
(OUT / f'copy_test_{STEM}.json').write_text(json.dumps(res, indent=1))
print('\n'.join(L))
