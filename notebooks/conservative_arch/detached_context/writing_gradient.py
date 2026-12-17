"""
Tests 1 to 3 of the writing-gradient tests on the Gen 1 Dyck models, and the scoring of their calls.

Note: companion_notes/expressivity/The_Writing_Gradient_Tests.md (sections 2 to 4 and 6)

    python3 writing_gradient.py ws --arm sarf --seed 0 [--weights init]   # test 1: the writing share
    python3 writing_gradient.py ch --arm sarf --seed 0                    # test 2: how far back the gradient reaches
    python3 writing_gradient.py ww --arm sarf --seed 0                    # test 3: what the context holds
    python3 writing_gradient.py all                                       # check WG0, then every job
    python3 writing_gradient.py summary                                   # tables and calls -> results/wg/summary.*

`all` runs check WG0 (live_twins.py) on every checkpoint first and stops if it fails; then 4 workers of 2
threads. Resumable: a job whose json exists is skipped.

Test 1 (ws). 50 batches of 64 training strings, indices drawn with numpy's default_rng(4242), with replacement as
in training. On each batch, in training mode: g_det, the gradient of the as-built model; g_ex, that of its live
twin (the exact gradient); w = g_ex - g_det, the writing term. Over the batches: the means, the cosine of the
two mean gradients, the writing share |mean w| / |mean g_ex|, and the standard error of mean w (the norm of the
per-coordinate standard errors), over all parameters and per group (potential, embeddings, positions, mass and
damping, context kernel). Jobs: every Gen 1 arm trained, every as-built arm at initialisation, seeds 0 to 2.

Test 2 (ch). The first 100 deep-test strings; in each, up to 8 memory positions t drawn with default_rng(4243).
One backward pass per string (one copy of the string per t) gives the gradient of the loss at t with respect to
every input embedding e_s (E(x)_s + P_s). The ratio r(t, s) = |d l_t / d e_s| / |d l_t / d e_(t-1)|, in lag bins
of t - s: 2-3, 4-7, 8-15, 16-31, 32-63; the profile is the median per bin; the horizon is the first bin whose
median is below 0.1. The pass is taken on the live twin (for a context-trained arm the twin is the model itself),
so the gradient is the true dependence of the forward pass. Jobs: every Gen 1 arm trained, seeds 0 to 2.

Test 3 (ww). The context the potential reads at the last integration step (the 64-dimensional causal mean of the
SARF-faithful SPLM; the four channels of R6.h.1 concatenated, 256 dimensions), at the memory positions of the deep
test with depth at least 2. Targets: (a) the type of the bracket on top of the stack; (b) the type of the bracket
just below the top. Logistic regression (L2, C = 1) on standardised inputs, trained on strings 0-999 and tested on
1000-1999; (b) is also reported by the number of closed pairs between the bracket below the top and t. Reference:
the counts-only ceiling, the best a context holding only the bracket counts can do (about 0.7 on these positions). The
context is read from the as-built class (a context-trained arm's weights in the as-built class give the same
forward pass, WG0a). Jobs: sarf, sarfg, r6h1, r6h1g, seeds 0 to 2.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_twins as lt                                                       # noqa: E402
from dyck_tasks import make_splits, annotate, bag_bound_positions, N_TYPES, DYCK_CFG   # noqa: E402

OUT = lt.OUT
LOGS = OUT / 'logs'
WORKERS, THREADS = 4, 2
WS_SEED, WS_BATCHES, WS_BATCH = 4242, 50, 64
CH_SEED, CH_STRINGS, CH_POSITIONS = 4243, 100, 8
CH_BINS = [(2, 3), (4, 7), (8, 15), (16, 31), (32, 63)]
CH_FLOOR = 0.1
WW_ARMS = ('sarf', 'sarfg', 'r6h1', 'r6h1g')
WW_PAIR_BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 64)]


def tag(test, arm, seed, weights='trained'):
    return f'{test}_{arm}_s{seed}' + ('_init' if weights == 'init' else '')


def _norm(v):
    return float(np.linalg.norm(v))


def _cos(a, b):
    na, nb = _norm(a), _norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float('nan')


# --------------------------------------------------------------------------------------------------------------
# Test 1

def run_ws(arm, seed, weights, n_batches=WS_BATCHES):
    xtr, ytr = make_splits()['train']
    asb, twin = lt.load_pair(arm, seed, weights)
    asb.train(); twin.train()
    names = [n for n, _ in lt.trainable(twin)]
    sizes = [p.numel() for _, p in lt.trainable(twin)]
    masks = lt.group_index(twin)
    rng = np.random.default_rng(WS_SEED)
    Gd, Ge, loss_gap, losses = [], [], 0.0, []
    for _ in range(n_batches):
        idx = rng.integers(0, len(xtr), WS_BATCH)
        x, y = torch.from_numpy(xtr[idx]), torch.from_numpy(ytr[idx])
        gd, ld = lt.flat_grad(asb, x, y)
        ge, le = lt.flat_grad(twin, x, y)
        Gd.append(gd); Ge.append(ge); losses.append(ld)
        loss_gap = max(loss_gap, abs(ld - le))
    Gd, Ge = np.stack(Gd), np.stack(Ge)
    W = Ge - Gd
    n = len(W)
    res = dict(test='ws', arm=arm, seed=seed, weights=weights, batches=n, batch=WS_BATCH, mean_loss=float(np.mean(losses)),
               max_loss_gap=loss_gap, groups={})
    for g, m in [('all', np.ones(W.shape[1], bool))] + [(g, masks[g]) for g in lt.GROUPS]:
        if not m.any():
            continue
        gd, ge, w = Gd[:, m].mean(0), Ge[:, m].mean(0), W[:, m].mean(0)
        se_w = float(np.sqrt((W[:, m].var(0, ddof=1) / n).sum()))
        se_gd = float(np.sqrt((Gd[:, m].var(0, ddof=1) / n).sum()))
        res['groups'][g] = dict(
            n_params=int(m.sum()), w=_norm(w), g_det=_norm(gd), g_ex=_norm(ge), cos_det_ex=_cos(gd, ge),
            share=_norm(w) / _norm(ge) if _norm(ge) > 0 else float('nan'),
            w_over_g_det=_norm(w) / _norm(gd) if _norm(gd) > 0 else float('nan'),
            se_w=se_w, w_over_se=_norm(w) / se_w if se_w > 0 else float('nan'), se_g_det=se_gd,
            mean_batch_w=float(np.linalg.norm(W[:, m], axis=1).mean()),
            mean_batch_g_det=float(np.linalg.norm(Gd[:, m], axis=1).mean()))
    # per tensor: |mean w| and |mean g_det|
    res['tensors'], i = {}, 0
    for name, k in zip(names, sizes):
        res['tensors'][name] = dict(w=_norm(W[:, i:i + k].mean(0)), g_det=_norm(Gd[:, i:i + k].mean(0)))
        i += k
    if arm == 'splm':                       # structural check: the original SPLM writes only E and P
        outside = ~(masks['embeddings'] | masks['positions'])
        res['splm_w_outside_E_P_max_abs'] = float(np.abs(W[:, outside]).max())
        res['splm_w_inside_E_P_max_abs'] = float(np.abs(W[:, ~outside]).max())
    return res


# --------------------------------------------------------------------------------------------------------------
# Test 2

def context_kernel(model):
    xm = getattr(model, 'xi_module', None)
    if xm is None:
        return None
    out = {}
    if hasattr(xm, 'raw_alpha'):
        a = torch.sigmoid(xm.raw_alpha.detach()).double().numpy()
        out['decays'] = [float(v) for v in a]
        out['horizons_tokens'] = [float(1.0 / (1.0 - v)) if v < 1 else float('inf') for v in a]
    if hasattr(xm, 'discretisation_step'):
        out['dt'] = float(xm.discretisation_step())
    return out


def run_ch(arm, seed, weights='trained', n_strings=CH_STRINGS):
    xdp, ydp = make_splits()['deep']
    x, y = xdp[:n_strings], ydp[:n_strings]
    ann = annotate(x)
    rng = np.random.default_rng(CH_SEED)
    _, twin = lt.load_pair(arm, seed, weights)
    twin.train()
    lags, ratios, leak = [], [], 0.0
    for r in range(len(x)):
        mem = np.flatnonzero(ann['memory'][r])
        ts = np.sort(rng.choice(mem, size=min(CH_POSITIONS, len(mem)), replace=False))
        tc = int(ts.max()) + 1
        xb = torch.from_numpy(np.repeat(x[r:r + 1, :tc], len(ts), 0))
        yb = torch.from_numpy(np.repeat(y[r:r + 1, :tc], len(ts), 0))
        g = lt.input_grads(twin, xb, yb, torch.from_numpy(ts)).norm(dim=-1).double().numpy()   # (k, tc)
        for k, t in enumerate(ts):
            if t + 1 < tc:
                leak = max(leak, float(g[k, t + 1:].max()))
            base = g[k, t - 1]
            for s in range(0, t - 1):
                lags.append(int(t - s)); ratios.append(float(g[k, s] / base))
    lags, ratios = np.array(lags), np.array(ratios)
    prof = []
    for lo, hi in CH_BINS:
        m = (lags >= lo) & (lags <= hi)
        q = np.quantile(ratios[m], [0.25, 0.5, 0.75]) if m.any() else [np.nan] * 3
        prof.append(dict(bin=f'{lo}-{hi}', n=int(m.sum()), q25=float(q[0]), median=float(q[1]), q75=float(q[2])))
    below = [i for i, p in enumerate(prof) if p['median'] < CH_FLOOR]
    h_idx = below[0] if below else len(CH_BINS)
    return dict(test='ch', arm=arm, seed=seed, weights=weights, strings=len(x), pairs=int(len(lags)), profile=prof,
                horizon_index=h_idx, horizon=prof[h_idx]['bin'] if h_idx < len(CH_BINS) else 'beyond 63',
                max_grad_after_t=leak, context_kernel=context_kernel(twin))


# --------------------------------------------------------------------------------------------------------------
# Test 3

def below_top(x):
    """(N, T) type of the bracket just below the top of the stack (-1 if depth < 2), and its position."""
    N, T = x.shape
    typ = np.full((N, T), -1, np.int64)
    pos = np.full((N, T), -1, np.int64)
    for r in range(N):
        stack = []
        for i in range(T):
            t = int(x[r, i])
            if DYCK_CFG.is_open(t):
                stack.append((DYCK_CFG.bracket_type_of(t), i))
            elif DYCK_CFG.is_close(t):
                stack.pop()
            if len(stack) >= 2:
                typ[r, i], pos[r, i] = stack[-2]
    return typ, pos


def last_step_context(model, x, bs=200):
    """The context the potential reads at the last integration step, flattened per position: (N, T, D)."""
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.enable_grad():
            res = model(torch.from_numpy(x[i:i + bs]), return_xi_trajectory=True)
        xi = res[-1][-1]
        out.append(xi.reshape(xi.shape[0], xi.shape[1], -1).float().numpy())
    return np.concatenate(out)


def run_ww(arm, seed, weights='trained'):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    xdp, _ = make_splits()['deep']
    ann = annotate(xdp)
    btype, bpos = below_top(xdp)
    asb, _ = lt.load_pair(arm, seed, weights)
    ctx = last_step_context(asb, xdp)
    mask = ann['memory'] & (ann['depth'] >= 2)
    rows, cols = np.nonzero(mask)
    feats = ctx[rows, cols]
    top, below = ann['top'][rows, cols], btype[rows, cols]
    pairs = cols - bpos[rows, cols] - 1
    assert (pairs % 2 == 0).all() and (below >= 0).all()
    pairs //= 2
    train, test = rows < 1000, rows >= 1000
    sc = StandardScaler().fit(feats[train])
    ftr, fte = sc.transform(feats[train]), sc.transform(feats[test])
    # reference: the best a context holding only the bracket counts can do, the same for both targets (given the
    # counts, every order of the stack is equally likely, so any one slot is the majority type with probability
    # max(c0, c1) / d)
    counts_ceiling = float(bag_bound_positions(ann)[rows, cols][test].mean())
    res = dict(test='ww', arm=arm, seed=seed, weights=weights, dim=int(feats.shape[1]), n_train=int(train.sum()),
               n_test=int(test.sum()), counts_ceiling=counts_ceiling, targets={})
    for name, target in (('top', top), ('below_top', below)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(ftr, target[train])
        hit = clf.predict(fte) == target[test]
        maj = float(max(np.mean(target[test] == j) for j in range(N_TYPES)))
        entry = dict(acc=float(hit.mean()), train_acc=float(clf.score(ftr, target[train])), majority=maj,
                     n_iter=int(np.max(clf.n_iter_)))
        if name == 'below_top':
            entry['by_closed_pairs'] = {}
            pt = pairs[test]
            for lo, hi in WW_PAIR_BINS:
                m = (pt >= lo) & (pt <= hi)
                entry['by_closed_pairs'][f'{lo}-{hi}'] = (int(m.sum()), float(hit[m].mean()) if m.any() else None)
        res['targets'][name] = entry
    return res


# --------------------------------------------------------------------------------------------------------------
# Driver

def jobs():
    out = [('ws', a, s, 'trained') for a in lt.GEN1_ARMS for s in lt.SEEDS]
    out += [('ws', a, s, 'init') for a in lt.AS_BUILT_ARMS for s in lt.SEEDS]
    out += [('ch', a, s, 'trained') for a in lt.GEN1_ARMS for s in lt.SEEDS]
    out += [('ww', a, s, 'trained') for a in WW_ARMS for s in lt.SEEDS]
    return out


def _run_job(job):
    test, arm, seed, weights = job
    tg = tag(test, arm, seed, weights)
    if (OUT / f'{tg}.json').exists():
        return
    t0 = time.time()
    cmd = [sys.executable, str(HERE / 'writing_gradient.py'), test, '--arm', arm, '--seed', str(seed),
           '--weights', weights, '--threads', str(THREADS)]
    with open(LOGS / f'{tg}.log', 'w') as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    print(f'{time.strftime("%H:%M:%S")} {tg} rc={rc} {time.time() - t0:.0f}s', flush=True)


def run_all():
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f'{time.strftime("%H:%M:%S")} check WG0', flush=True)
    subprocess.check_call([sys.executable, str(HERE / 'live_twins.py'), '--threads', str(2 * THREADS)])
    if not (OUT / 'wg0_output.txt').read_text().strip().splitlines()[-1].startswith('ALL PASS'):
        print('WG0 FAILED: no measurement run', flush=True)
        return
    js = jobs()
    missing = [j for j in js if lt.checkpoint(j[1], j[2]) is None]
    if missing:
        print(f'missing checkpoints for {len(missing)} jobs, e.g. {missing[0]}: no measurement run', flush=True)
        return
    print(f'{time.strftime("%H:%M:%S")} start: {len(js)} jobs', flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(_run_job, js))
    print(f'{time.strftime("%H:%M:%S")} all done', flush=True)


# --------------------------------------------------------------------------------------------------------------
# Summary and calls

def _load(test, arm, seed, weights='trained'):
    p = OUT / f'{tag(test, arm, seed, weights)}.json'
    return json.loads(p.read_text()) if p.exists() else None


def _med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else float('nan')


def summary():
    L, calls = [], {}
    L.append('Test 1: the writing term over all parameters (mean over 50 batches of 64 training strings)')
    L.append(f'{"arm":6s} {"weights":7s} seed  |w|        |g_det|    |g_ex|     cos    share  w/g_det  w/se')
    ws = {}
    for weights, arms in (('trained', lt.GEN1_ARMS), ('init', lt.AS_BUILT_ARMS)):
        for a in arms:
            for s in lt.SEEDS:
                r = _load('ws', a, s, weights)
                if r is None:
                    continue
                g = r['groups']['all']
                ws[(a, s, weights)] = r
                L.append(f'{a:6s} {weights:7s} {s:4d}  {g["w"]:.3e}  {g["g_det"]:.3e}  {g["g_ex"]:.3e}  '
                         f'{g["cos_det_ex"]:+.3f} {g["share"]:.3f}  {g["w_over_g_det"]:7.3f}  {g["w_over_se"]:6.1f}')
    L.append('')
    L.append('Test 1 by group, trained as-built arms: writing share |mean w| / |mean g_ex| (median over seeds)')
    for a in lt.AS_BUILT_ARMS:
        row = []
        for grp in lt.GROUPS:
            v = [ws[(a, s, 'trained')]['groups'][grp]['share'] for s in lt.SEEDS
                 if (a, s, 'trained') in ws and grp in ws[(a, s, 'trained')]['groups']]
            row.append(f'{grp} {_med(v):.3f}' if v else f'{grp} -')
        L.append(f'  {a:6s} ' + '; '.join(row))
    for s in lt.SEEDS:
        r = ws.get(('splm', s, 'trained'))
        if r is not None:
            L.append(f'  structural check, splm seed {s}: max |w| outside E and P {r["splm_w_outside_E_P_max_abs"]:.2e}, '
                     f'inside {r["splm_w_inside_E_P_max_abs"]:.2e}')

    def g(a, s, key):
        r = ws.get((a, s, 'trained'))
        return r['groups']['all'][key] if r else None

    if all((a, s, 'trained') in ws for a in ('sarf', 'r6h1') for s in lt.SEEDS):
        calls['WS1'] = all(g(a, s, 'w_over_se') >= 5 for a in ('sarf', 'r6h1') for s in lt.SEEDS)
        calls['WS2'] = _med([g('sarf', s, 'w_over_g_det') for s in lt.SEEDS]) >= 1.0
        calls['WS3'] = _med([g('sarf', s, 'share') for s in lt.SEEDS]) > _med([g('r6h1', s, 'share') for s in lt.SEEDS])

    L.append('')
    L.append('Test 2: median of r(t, s) by lag bin, and the horizon (first bin below 0.1)')
    L.append(f'{"arm":6s} seed  ' + '  '.join(f'{lo}-{hi:<5d}' for lo, hi in CH_BINS) + '  horizon      grad after t')
    ch = {}
    for a in lt.GEN1_ARMS:
        for s in lt.SEEDS:
            r = _load('ch', a, s)
            if r is None:
                continue
            ch[(a, s)] = r
            L.append(f'{a:6s} {s:4d}  ' + '  '.join(f'{p["median"]:.3f}  ' for p in r['profile'])
                     + f'  {r["horizon"]:11s}  {r["max_grad_after_t"]:.1e}')
            kern = r.get('context_kernel') or {}
            if 'decays' in kern:
                L.append('             decays ' + ', '.join(f'{v:.4f}' for v in kern['decays'])
                         + ' (horizons ' + ', '.join(f'{v:.1f}' for v in kern['horizons_tokens']) + ' tokens)')
    if all((a, s) in ch for a in ('sarf', 'r6h1', 'r6h1g') for s in lt.SEEDS):
        hi = {a: [ch[(a, s)]['horizon_index'] for s in lt.SEEDS] for a in ('sarf', 'r6h1', 'r6h1g')}
        calls['CH1'] = _med(hi['r6h1']) <= 2                 # first bin below 0.1 is 2-3, 4-7 or 8-15
        calls['CH2'] = _med(hi['sarf']) >= len(CH_BINS)      # no bin below 0.1 through 32-63
        calls['CH3'] = sum(hg > hb for hg, hb in zip(hi['r6h1g'], hi['r6h1'])) >= 2

    L.append('')
    L.append('Test 3: probe test accuracy from the last-step context (memory positions, depth >= 2)')
    L.append(f'{"arm":6s} seed  top    below  (counts ceiling)  below by closed pairs ' + ' '.join(f'{lo}-{hi}' for lo, hi in WW_PAIR_BINS))
    ww = {}
    for a in WW_ARMS:
        for s in lt.SEEDS:
            r = _load('ww', a, s)
            if r is None:
                continue
            ww[(a, s)] = r
            t, b = r['targets']['top'], r['targets']['below_top']
            by = ' '.join(f'{v[1]:.3f}' if v[1] is not None else '-' for v in b['by_closed_pairs'].values())
            L.append(f'{a:6s} {s:4d}  {t["acc"]:.3f}  {b["acc"]:.3f}  ({r["counts_ceiling"]:.3f})            {by}')
    for cid, (ag, ab) in (('WW1', ('sarfg', 'sarf')), ('WW2', ('r6h1g', 'r6h1'))):
        if all((a, s) in ww for a in (ag, ab) for s in lt.SEEDS):
            mg = _med([ww[(ag, s)]['targets']['below_top']['acc'] for s in lt.SEEDS])
            mb = _med([ww[(ab, s)]['targets']['below_top']['acc'] for s in lt.SEEDS])
            calls[cid] = mg - mb >= 0.10

    L.append('')
    L.append('Calls: ' + ', '.join(f'{k} {"hit" if v else "miss"}' for k, v in calls.items()))
    text = '\n'.join(L) + '\n'
    (OUT / 'summary.txt').write_text(text)
    (OUT / 'summary_calls.json').write_text(json.dumps({k: bool(v) for k, v in calls.items()}, indent=1))
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('test', choices=['ws', 'ch', 'ww', 'all', 'summary'])
    ap.add_argument('--arm')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--weights', default='trained', choices=['trained', 'init'])
    ap.add_argument('--threads', type=int, default=THREADS)
    ap.add_argument('--out', default=None, help='write the json here instead of results/wg (smoke runs)')
    ap.add_argument('--batches', type=int, default=WS_BATCHES, help='test 1 batches (smoke runs only)')
    ap.add_argument('--strings', type=int, default=CH_STRINGS, help='test 2 strings (smoke runs only)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.test == 'all':
        return run_all()
    if a.test == 'summary':
        return summary()
    t0 = time.time()
    if not a.out and (a.batches != WS_BATCHES or a.strings != CH_STRINGS):
        ap.error('--batches and --strings are for smoke runs: give --out too')
    res = {'ws': lambda: run_ws(a.arm, a.seed, a.weights, a.batches),
           'ch': lambda: run_ch(a.arm, a.seed, a.weights, a.strings),
           'ww': lambda: run_ww(a.arm, a.seed, a.weights)}[a.test]()
    res['seconds'] = round(time.time() - t0, 1)
    dest = Path(a.out) if a.out else OUT / f'{tag(a.test, a.arm, a.seed, a.weights)}.json'
    dest.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ('tensors',)}, indent=1)[:3000])


if __name__ == '__main__':
    main()
