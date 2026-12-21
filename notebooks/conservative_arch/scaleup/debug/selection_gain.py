#!/usr/bin/env python3
"""Test SG: where on Python code does the routed pair force's gain over a twin trained without it lie? (2026-12-20;
companion_notes/mean_field/Why_the_Mixture_Earns_Nothing_on_Code.md, calls SG1-SG4.)

    python3 selection_gain.py OUT FOLDER np=<nll.npy> mix=<nll.npy> [ckpt=<file>] [windows=512] [threads=8]
                              [val=<tokens.npy>] [name=<stem>] [boot=2000] [rss_gb=30] [smoke=1]

FOLDER is the routed run's folder in ~/Downloads (FO-b-PM2-CODE). np= and mix= are the per-token losses of the twin
trained without a pair force and of the model trained with the mixture, on the same windows, written by
`copy_split.py OUT nll <name> <folder> windows=<same>` (one ladder build per process). The windows are copy_split.py's:
evenly spaced over the validation set, 513 tokens each, so every model is read on the same targets.

On the routed model, for each batch of 4 windows:
  base     the trained model, its routed force in closed form (cfg.vphi_analytic_force, as Probe A and KM-A read it).
           Each layer's selection is recorded: the 16 sources s < t that the score head picks for query t;
  masked   the same model with every source that carries the target removed from each query's routing: for query t,
           the sources s < t with x_s = y_t leave both the top 16 and the router's soft weights (a per-window causal
           mask, which _sparse_topk_indices accepts), and the top 16 are picked from the rest;
  off      the pair force switched off (the mechanism ablation, per token).
The target y_t of query t (the token that follows position t) is classed by copy_split.categories (first occurrence,
repeat, induction; token class) and by the routing. Among the targets that occur among the sources s < t: S if a source
that the routed force selects, at either layer, carries y_t; U if none does. The gain of the routed model over the twin
is g_t = nll_np - nll_routed, the mixture's g^mix_t = nll_np - nll_mix, both in nats.

Readings, each with a 95% interval from a bootstrap over windows (windows are the independent unit):
  check  the mean gain over every target, against the settled 1.0% (0.0101 nats);
  SG1    the mean gain on targets that occur earlier in the window (repeat, induction) less that on first occurrences;
  SG2    at query positions 32-511, the mean gain on S less that on U, matched on the distance from the query to the
         target's last occurrence among the sources (bins 1, 2-4, 5-16, 17-64, 65-256, 257-511; weighted by S's counts);
  SG3    on S at positions 32-511: the cost of `masked` against base, as a share of the gain there;
  SG4    on S at positions 32-511: the mixture's gain as a share of the routed model's.
Checks before any reading: the closed-form force against the model as built (max |d logit| on one batch); one recorded
selection per layer per forward; `masked` with an all-true per-window mask reproduces base exactly; no selected source
at or after its query; no selected source in `masked` carries the target. smoke=1: 8 windows and 200 bootstrap draws,
for a plumbing check only (no reading of it is reported as a result).
Writes OUT/selection_gain_<name>.txt, .json and .npz (the per-token arrays).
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
SMOKE = OPTS.get('smoke') == '1'
W, T, BS = int(OPTS.get('windows', 8 if SMOKE else 512)), 512, 4
BOOT = int(OPTS.get('boot', 200 if SMOKE else 2000))
RSS_GB = float(OPTS.get('rss_gb', 30))
NAME = OPTS.get('name', 'model') + ('_smoke' if SMOKE else '')
P0 = 32                                       # the S/U readings start here: 16 of at least 32 sources is a choice
DBINS = [(1, 2), (2, 5), (5, 17), (17, 65), (65, 257), (257, 512)]
SETTLED_GAIN = float(np.log(5.6783 / 5.6209))
t0 = time.time()


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 30 if sys.platform == 'darwin' else r / 2 ** 20


def guard(where):
    if rss_gb() > RSS_GB:
        raise SystemExit(f'peak resident memory {rss_gb():.1f} GB passed the limit {RSS_GB} GB at {where}')


# ---- the routed model and copy_split.py's windows, built as kernel_mean_field_probe.py builds them
src = (DBG / 'copy_split.py').read_text()
src = src[:src.index("\nif MODE == 'nll':")]
sys.argv = ['copy_split.py', str(OUT), 'nll', f'windows={W}', f"threads={OPTS.get('threads', 8)}"] \
    + ([f"val={OPTS['val']}"] if 'val' in OPTS else [])
CS = {'__name__': 'copy_split', '__file__': str(DBG / 'copy_split.py')}
exec(compile(src, str(DBG / 'copy_split.py'), 'exec'), CS)
import verify_pm_switch as P
_build = P.build; got = {}
def build(*a, **k):
    r = _build(*a, **k); got['model'] = r[0]; return r
P.build = build
run_built, desc = CS['ladder_model'](FOLDER, OPTS.get('ckpt'))
m = got['model']; m.eval()
assert getattr(m, 'V_phi', None) is not None, 'the model has no pair force'
assert getattr(m.cfg, 'vphi_field', 'routed') == 'routed', 'SG reads the routed pair force'
L = int(m.cfg.L)
print('model:', desc, flush=True)

X, Y = CS['windows']()
assert X.shape == (W, T), X.shape
NLL_NP = np.load(OPTS['np']).astype(np.float64); NLL_MIX = np.load(OPTS['mix']).astype(np.float64)
assert NLL_NP.shape == (W, T) and NLL_MIX.shape == (W, T), (NLL_NP.shape, NLL_MIX.shape)
kind, tcls, _ = CS['categories'](X, Y)

# ---- the patches: record each layer's selection; an optional per-window routing mask; the force switched off
st = {'layer': None, 'cap': None, 'tmask': None, 'off': False, 'in_pf': False}
orig_pf, orig_mask, orig_topk = m._pair_force_analytic, m._pair_mask_for, m._sparse_topk_indices


def pf(h_in, layer_idx, *a, **k):
    if st['off']:
        return torch.zeros_like(h_in)
    st['layer'] = int(layer_idx); st['in_pf'] = True
    try:
        return orig_pf(h_in, layer_idx, *a, **k)
    finally:
        st['in_pf'] = False


def mask_for(Tm, device):
    c = orig_mask(Tm, device)
    if st['in_pf'] and st['tmask'] is not None:
        return c.unsqueeze(0) & st['tmask'][:, :Tm, :Tm].to(device)
    return c


def topk(pi, causal, Tm, return_soft=False):
    r = orig_topk(pi, causal, Tm, return_soft=return_soft)
    if st['cap'] is not None:
        idx = r[0]
        cz = causal.unsqueeze(0).expand(pi.shape[0], -1, -1) if causal.dim() == 2 else causal
        st['cap'].append((st['layer'], idx.detach().clone(), cz.gather(-1, idx).detach().clone()))
    return r


def logits(xb):
    with torch.enable_grad():                     # the pair force is a gradient
        return m(torch.from_numpy(xb))[0].detach()


def ce(lg, yb):
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), torch.from_numpy(yb).reshape(-1),
                           reduction='none').view(len(yb), -1).numpy()


checks = []
lg_built = logits(X[:BS])                         # as built, before any patch
m.cfg.vphi_force_checkpoint = False
m.cfg.vphi_analytic_force = True
m._pair_force_analytic = pf; m._pair_mask_for = mask_for; m._sparse_topk_indices = topk
st['cap'] = []
lg_base = logits(X[:BS])
caps0 = st['cap']; st['cap'] = None
checks.append(f'closed-form routed force against the model as built: max |d logit| {float((lg_base - lg_built).abs().max()):.2e}')
checks.append(f'recorded selections per forward: layers {sorted(c[0] for c in caps0)} (one per layer: {list(range(L))})')
ok = sorted(c[0] for c in caps0) == list(range(L))
st['tmask'] = torch.ones(BS, T, T, dtype=torch.bool)
lg_ones = logits(X[:BS]); st['tmask'] = None
d1 = float((lg_ones - lg_base).abs().max())
checks.append(f'masked run with an all-true per-window mask against base: max |d logit| {d1:.2e}')
ok &= d1 == 0.0


def source_tokens(xb, idx):
    xt = torch.from_numpy(xb)
    B_, Tq, k = idx.shape
    return xt.gather(1, idx.reshape(B_, Tq * k)).view(B_, Tq, k)


# ---- the scored pass
NLL_R = np.zeros((W, T)); NLL_MASK = np.zeros((W, T)); NLL_OFF = np.zeros((W, T))
SEL = np.zeros((L, W, T), bool)
n_future = 0; n_target_masked = 0; n_bad_caps = 0
for i in range(0, W, BS):
    xb, yb = X[i:i + BS], Y[i:i + BS]
    yt = torch.from_numpy(yb)
    st['cap'] = []
    NLL_R[i:i + BS] = ce(logits(xb), yb)
    caps = st['cap']; st['cap'] = None
    n_bad_caps += sorted(c[0] for c in caps) != list(range(L))
    tq = torch.arange(T).view(1, T, 1)
    for l, idx, valid in caps:
        n_future += int((valid & (idx >= tq)).sum())
        SEL[l, i:i + BS] = ((source_tokens(xb, idx) == yt.unsqueeze(-1)) & valid).any(-1).numpy()
    st['tmask'] = torch.from_numpy(xb).unsqueeze(1) != yt.unsqueeze(2)       # (B, query t, source s): x_s != y_t
    st['cap'] = []
    NLL_MASK[i:i + BS] = ce(logits(xb), yb)
    for l, idx, valid in st['cap']:
        n_target_masked += int(((source_tokens(xb, idx) == yt.unsqueeze(-1)) & valid).sum())
    st['cap'] = None; st['tmask'] = None
    st['off'] = True
    NLL_OFF[i:i + BS] = ce(logits(xb), yb)
    st['off'] = False
    guard(f'windows {i + BS}')
    if (i // BS) % 8 == 0:
        print(f'  windows {i + BS}/{W}  [{time.time() - t0:.0f} s, peak {rss_gb():.1f} GB]', flush=True)
checks.append(f'batches whose forward did not record one selection per layer: {n_bad_caps}')
checks.append(f'selected sources at or after their query: {n_future}')
checks.append(f'selected sources carrying the target in the masked run: {n_target_masked}')
ok &= n_bad_caps == 0 and n_future == 0 and n_target_masked == 0
print('checks:\n  ' + '\n  '.join(checks) + f'\n  all pass: {ok}', flush=True)

# ---- classes
IN_SRC = np.zeros((W, T), bool); DSRC = np.zeros((W, T), np.int32); NSRC = np.zeros((W, T), np.int32)
for w in range(W):
    last, cnt = {}, {}
    for t in range(T):
        if t:
            last[X[w, t - 1]] = t - 1                 # the sources of query t are s < t
            cnt[X[w, t - 1]] = cnt.get(X[w, t - 1], 0) + 1
        s = last.get(Y[w, t])
        if s is not None:
            IN_SRC[w, t] = True; DSRC[w, t] = t - s; NSRC[w, t] = cnt[Y[w, t]]
# chance: the probability that 16 sources drawn at random from the t sources include one of the c that carry y_t
tt = np.broadcast_to(np.arange(T), (W, T)).astype(np.float64)
miss = np.ones((W, T))
for j in range(16):
    miss *= np.clip((tt - NSRC - j) / np.maximum(tt - j, 1), 0, 1)
CHANCE = 1 - miss
POS = np.broadcast_to(np.arange(T), (W, T))
S_ANY = SEL.any(0)
LATE = POS >= P0
MS, MU = LATE & IN_SRC & S_ANY, LATE & IN_SRC & ~S_ANY
G = NLL_NP - NLL_R; GM = NLL_NP - NLL_MIX; CM = NLL_MASK - NLL_R; COFF = NLL_OFF - NLL_R
BI = np.random.default_rng(0).integers(0, W, (BOOT, W))


def ws(v, mk):
    return (v * mk).sum(1), mk.sum(1)


def mean_ci(v, mk):
    s, n = ws(v, mk)
    est = s.sum() / max(n.sum(), 1)
    bs = s[BI].sum(1) / np.maximum(n[BI].sum(1), 1)
    return [float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def diff_ci(v, m1, m2):
    s1, n1 = ws(v, m1); s2, n2 = ws(v, m2)
    est = s1.sum() / max(n1.sum(), 1) - s2.sum() / max(n2.sum(), 1)
    bs = s1[BI].sum(1) / np.maximum(n1[BI].sum(1), 1) - s2[BI].sum(1) / np.maximum(n2[BI].sum(1), 1)
    return [float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def ratio_ci(num, den, mk):
    s1, n = ws(num, mk); s2, _ = ws(den, mk)
    est = s1.sum() / s2.sum()
    bs = s1[BI].sum(1) / s2[BI].sum(1)
    return [float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def matched_diff(v, mS, mU):
    """Mean of v on S less on U within each distance bin, averaged over the bins with S's counts as weights; a bin
    enters a draw only when both S and U have targets in it."""
    per = []
    for a, b in DBINS:
        bm = (DSRC >= a) & (DSRC < b)
        per.append(ws(v, mS & bm) + ws(v, mU & bm))          # per-window sums and counts: sS, nS, sU, nU
    def comb(tot):                                            # tot: list of (sS, nS, sU, nU), each summed over windows
        num = den = 0.0
        for sS, nS, sU, nU in tot:
            ok_ = (nS > 0) & (nU > 0)
            num = num + np.where(ok_, nS * (sS / np.maximum(nS, 1) - sU / np.maximum(nU, 1)), 0.0)
            den = den + np.where(ok_, nS, 0.0)
        return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
    est = comb([tuple(x.sum() for x in q) for q in per])
    bs = comb([tuple(x[BI].sum(1) for x in q) for q in per])
    return [float(est), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


ALL = np.ones((W, T), bool)
check_gain = mean_ci(G, ALL)
SG = {'SG1': diff_ci(G, kind > 0, kind == 0), 'SG2': matched_diff(G, MS, MU),
      'SG3': ratio_ci(CM, G, MS), 'SG4': ratio_ci(GM, G, MS)}
SG_aux = {'gain on S': mean_ci(G, MS), 'gain on U': mean_ci(G, MU), 'masked cost on S': mean_ci(CM, MS),
          'masked cost on U': mean_ci(CM, MU), 'mixture gain on S': mean_ci(GM, MS),
          'SG2 for the mixture (S - U, matched)': matched_diff(GM, MS, MU)}

GROUPS = {'all': ALL, 'first occurrence': kind == 0, 'repeat (not induction)': kind == 1, 'induction': kind == 2,
          'identifier-like': tcls == 1, 'indent/newline/space': tcls == 0, 'number': tcls == 2, 'punct/other': tcls == 3,
          'positions 0-31': ~LATE, f'positions {P0}-511, target among the sources, selected (S)': MS,
          f'positions {P0}-511, target among the sources, not selected (U)': MU,
          f'positions {P0}-511, target not among the sources': LATE & ~IN_SRC}
for a, b in DBINS:
    GROUPS[f'S and U, distance {a}-{b - 1}'] = LATE & IN_SRC & (DSRC >= a) & (DSRC < b)
rows = {}
for gname, mk in GROUPS.items():
    if not mk.any():
        continue
    rows[gname] = {'share': float(mk.mean()), 'gain': mean_ci(G, mk), 'gain_mix': mean_ci(GM, mk),
                   'cost_off': mean_ci(COFF, mk), 'cost_masked': mean_ci(CM, mk),
                   'share_of_gain': float((G * mk).sum() / G.sum())}
rates = {f'layer {l}': float(SEL[l][LATE & IN_SRC].mean()) for l in range(L)}
rates['either layer'] = float(S_ANY[LATE & IN_SRC].mean())
rates['chance, one layer'] = float(CHANCE[LATE & IN_SRC].mean())

# ---- report
f3 = lambda c: f'{c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]'
f2 = lambda c: f'{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]'
ppl = {k: float(np.exp(a.mean())) for k, a in (('routed', NLL_R), ('twin without a pair force', NLL_NP),
                                               ('mixture', NLL_MIX), ('routed, masked', NLL_MASK), ('routed, off', NLL_OFF))}
Ls = [f'Test SG, where the routed pair force gains on code: {FOLDER}', f'model {desc}',
      f'{W} windows x {T} = {W * T:,} targets (copy_split.py windows); bootstrap over windows, {BOOT} draws'
      + ('; SMOKE RUN: plumbing only' if SMOKE else ''), '', 'checks:'] + ['  ' + c for c in checks] + \
     [f'  all pass: {ok}', '', 'perplexity on these windows: ' + ', '.join(f'{k} {v:.4f}' for k, v in ppl.items()), '',
      f'check: mean gain of the routed model over the twin, nats per target: {f3(check_gain)} '
      f'(the settled values give {SETTLED_GAIN:.4f})', '',
      'the quantities of the calls (scored by hand against the note):',
      f'  SG1 gain on repeat/induction targets less on first occurrences: {f3(SG["SG1"])}',
      f'  SG2 gain on S less on U, positions {P0}-511, distance-matched: {f3(SG["SG2"])}',
      f'  SG3 masked cost on S / gain on S: {f2(SG["SG3"])}',
      f'  SG4 mixture gain on S / routed gain on S: {f2(SG["SG4"])}', '', 'beside them:']
Ls += [f'  {k}: {f3(v)}' for k, v in SG_aux.items()]
Ls += ['', f'share of the targets among the sources (positions {P0}-511) whose token a selected source carries: '
       + ', '.join(f'{k} {v:.3f}' for k, v in rates.items()), '',
       'by group: share of targets; mean gain of the routed model and of the mixture over the twin; cost of the pair force '
       'off and of the masked routing in the routed model; share of the total gain (nats per target, 95% intervals)']
for gname, r in rows.items():
    Ls.append(f'  {gname}')
    Ls.append(f'      share {r["share"]:6.1%}  gain {f3(r["gain"])}  mixture {f3(r["gain_mix"])}  '
              f'off {f3(r["cost_off"])}  masked {f3(r["cost_masked"])}  of the gain {r["share_of_gain"]:+.1%}')
Ls += ['', f'time {time.time() - t0:.0f} s; peak resident memory {rss_gb():.1f} GB']
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'selection_gain_{NAME}.txt').write_text('\n'.join(Ls) + '\n')
(OUT / f'selection_gain_{NAME}.json').write_text(json.dumps({
    'folder': FOLDER, 'model': desc, 'windows': W, 'boot': BOOT, 'checks': checks, 'checks_pass': bool(ok), 'ppl': ppl,
    'check_gain': check_gain, 'settled_gain': SETTLED_GAIN, 'calls': SG, 'aux': SG_aux, 'select_rates': rates,
    'groups': rows, 'p0': P0, 'dbins': DBINS, 'peak_rss_gb': rss_gb()}, indent=1))
np.savez_compressed(OUT / f'selection_gain_{NAME}.npz', nll_routed=NLL_R.astype(np.float32),
                    nll_masked=NLL_MASK.astype(np.float32), nll_off=NLL_OFF.astype(np.float32), selected=SEL,
                    in_src=IN_SRC, dist_src=DSRC)
print('\n'.join(Ls))
