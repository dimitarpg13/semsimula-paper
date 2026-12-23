#!/usr/bin/env python3
"""Test XD: a reader of the logical form carried across depth (2026-12-23; written before any score of it).
    python3 template_depth_transfer.py VECDIR OUTDIR stem,stem [calls=own] [dry=1]
VECDIR holds depth_<stem>.pkl of template_vectors_extract.py with its 'white' entry (extractions of 2026-12-23 on). Calls XD1 to
XD3: companion_notes/semantic_templates/Template_Hosts_Time_Flow_and_Energy.md section 7.3, confirmed by the author on 2026-12-23.
The first stem is the conservative model (XD1), the second GPT-2 (XD2); XD3 is the first minus the second.

The reader is the one of template_summary_state.py: the state at "Therefore" reduced to 64 principal components of the development
premises, one Gaussian cloud per kind of premise in a discriminant subspace whose dimension is chosen by the five-fold content-wise
development score; "unless" left out. Fitted on layer i's development states, it reads the test premises' states at layer j with
nothing refitted. The twin AUROC is taken per test clause as in that script (on known wordings, the AUROC of the valid template's
log odds, valid form against its twin: MP-AC, MT-DA, DS1-P, DS2-Q, averaged over the four), and A_ij is its mean over the 60 clauses.
  R_ij = (A_ij - 0.5) / (A_jj - 0.5)
A layer enters when its own A_jj >= 0.60, a pair when both of its layers enter; the reading of XD1 and XD2 is the mean of
R_{i,i+1} over the entering pairs. Coordinates, since a reader carried to another layer needs the two layers in common coordinates:
  own   each layer whitened by its own ordinary-text statistics with the state's own axes kept: z U^T (symmetric whitening)
  eig   the coordinates stored by the extraction: each layer's own eigenvector basis, in its own eigenvalue order, signs arbitrary
  src   layer i's whitening applied to layer j's states (not called)
calls= names the frame the calls are scored in: own, agreed with the author on 2026-12-23 before any score (the note's amendment). The reader's own score A_jj is the same in own and eig (the principal components
and the clouds do not change under a rotation of their input), so the diagonal reproduces template_summary_state.py's twin reading
up to float16 rounding; the script checks it against template_summary_state_<stem>.json in OUTDIR when that file is there.
Descriptive, not called: the median cosine between a particle's states at successive layers in each frame, backward transfer
R_{i+1,i} and far transfer (i to i + 2 and beyond).
Intervals: 4,000 resamples of the 60 test clauses, drawn once and used for every model and frame, the entering layers fixed at the
full sample; the difference between the two models is paired by clause. Writes OUTDIR/template_depth_transfer.json."""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
DBG = Path(__file__).resolve().parent; sys.path.insert(0, str(DBG))
VEC, OUT_, STEMS_ = sys.argv[1:4]; MY = dict(a.split('=', 1) for a in sys.argv[4:] if '=' in a)
sys.argv = [sys.argv[0], VEC, OUT_, STEMS_]
_S = (DBG / 'template_summary_state.py').read_text(); exec(_S[:_S.rindex("if __name__ == '__main__':")])   # Reader, TWINS, T4, auroc, WC without "unless"
CALLS = MY.get('calls', 'own'); ENTER = .60; NB = 4000; FRAMES = ('own', 'eig', 'src')
BI = np.random.default_rng(23).integers(60, size=(NB, 60))          # the clause resamples, shared by every model and frame


def load(s):
    M_ = pickle.load(open(Path(VEC) / f'depth_{s}.pkl', 'rb')); meta, res, L_, wh = M_['meta'], M_['res'], M_['L'], M_['white']; del M_
    th = {k: np.stack([r['vec'][k][r['roles'].index('th')].astype(np.float64) for r in res]) for k in res[0]['vec']}; del res
    K = np.array([x['kind'] for x in meta]); want = np.array([x['want'] for x in meta], object); wi = np.array([x['wording'] for x in meta])
    sp = np.array([x['split'] for x in meta]); fr = np.array([x['frame'] for x in meta]); g = np.array([x['content'] for x in meta])
    lab = np.array(['text' if k == 'text' else f'{f}:{k}' for k, f in zip(K, fr)])
    return (K, want, wi, sp, fr, g, lab), th, {k: (np.asarray(m, np.float64), np.asarray(M, np.float64)) for k, (m, M) in wh.items()}, L_


def twin_index(M):
    """per test clause, per twin pair: (template column, rows of the valid form, rows of its twin), as in template_summary_state.score"""
    K, want, wi, sp, fr, g, lab = M; te = (sp == 'test') & (wi != 'unless'); cont = np.unique(g[te & (K != 'text')])
    idx = [[(T4.index(v), np.flatnonzero(te & (g == c) & (K == v) & (fr == f_)), np.flatnonzero(te & (g == c) & (K == t_) & (fr == f_))) for v, t_, f_ in TWINS] for c in cont]
    return cont, idx


def twins(LO, idx):
    return np.array([np.mean([auroc(LO[a, j], LO[b, j]) for j, a, b in row if len(a) and len(b)]) for row in idx])


def ci(b, full):
    return [float(full), *[float(x) for x in np.percentile(b, [2.5, 97.5])]]


def transfer(tw, layers):
    """tw[i, j]: per-clause twin AUROC of the reader fitted at layer i reading layer j. Returns the readings and their resamples."""
    n = len(layers); A = tw.mean(2); Ab = tw[:, :, BI].mean(3)              # (n, n) and (n, n, NB)
    ent = [j for j in range(n) if A[j, j] >= ENTER]; R, Rb = (A - .5) / (A.diagonal() - .5)[None], (Ab - .5) / (np.einsum('jjb->jb', Ab) - .5)[None]
    o = dict(layers=layers, A=A.round(4).tolist(), R=R.round(4).tolist(), entering=[layers[j] for j in ent])
    def mean_over(pairs, tag):
        if not pairs: o[tag] = None; return None
        full, b = np.mean([R[i, j] for i, j in pairs]), np.mean([Rb[i, j] for i, j in pairs], 0); o[tag] = ci(b, full); return b
    fw = [(i, i + 1) for i in range(n - 1) if i in ent and i + 1 in ent]; o['pairs'] = [f'{layers[i]}->{layers[j]}' for i, j in fw]
    o['per pair'] = {f'{layers[i]}->{layers[j]}': ci(Rb[i, j], R[i, j]) for i, j in fw}
    b = mean_over(fw, 'mean R(i,i+1)'); mean_over([(j, i) for i, j in fw], 'mean R(i+1,i) backward')
    for dl in range(2, n):
        mean_over([(i, i + dl) for i in range(n - dl) if i in ent and i + dl in ent], f'mean R(i,i+{dl})')
    return o, b


if __name__ == '__main__':
    out = dict(calls_frame=CALLS, enter=ENTER, resamples=NB); boot = {}; conts = []
    for s in STEMS:
        t0 = time.time(); M, th, wh, L_ = load(s); K, want, wi, sp, fr, g, lab = M; dev = (sp == 'dev') & (wi != 'unless')
        layers = sorted(th, key=lambda k: int(k[1:])); cont, idx = twin_index(M); conts.append(cont); assert len(cont) == 60, len(cont)
        rows = np.unique(np.concatenate([np.r_[a, b] for row in idx for _, a, b in row])); pos = np.full(len(K), -1); pos[rows] = np.arange(len(rows))
        idx = [[(j, pos[a], pos[b]) for j, a, b in row] for row in idx]
        U = {k: wh[k][1] / np.linalg.norm(wh[k][1], axis=0, keepdims=True) for k in layers}
        Minv = {k: (U[k] / np.linalg.norm(wh[k][1], axis=0, keepdims=True)).T for k in layers}          # inverse of M = U diag(1/s)
        X = dict(own={k: th[k] @ U[k].T for k in layers}, eig=th)
        chk = max(float(np.abs((th[k][:64] @ Minv[k]) @ wh[k][1] - th[k][:64]).max()) for k in layers)
        src = lambda ki, kj: (((th[kj][rows] @ Minv[kj]) + wh[kj][0] - wh[ki][0]) @ wh[ki][1]) @ U[ki].T
        n = len(layers); tw = {f: np.zeros((n, n, 60)) for f in FRAMES}; dsel = {}
        for f in ('own', 'eig'):
            for a, ki in enumerate(layers):
                R = Reader(X[f][ki][dev], lab[dev], want[dev], g[dev]); dsel[f, ki] = R.d
                for b, kj in enumerate(layers):
                    tw[f][a, b] = twins(R.read(X[f][kj][rows])[0], idx)
                    if f == 'own': tw['src'][a, b] = tw[f][a, b] if a == b else twins(R.read(src(ki, kj))[0], idx)
            print(f'{s} {f}: {n} readers fitted and read, {time.time() - t0:.0f}s', flush=True)
        cosr = {}
        for f in ('own', 'eig'):
            cosr[f] = [float(np.median((X[f][layers[i]] * X[f][layers[i + 1]]).sum(1) / (np.linalg.norm(X[f][layers[i]], axis=1) * np.linalg.norm(X[f][layers[i + 1]], axis=1) + 1e-12))) for i in range(n - 1)]
        old = Path(OUT_) / f'template_summary_state_{s}.json'; diag = {f: np.diagonal(tw[f].mean(2)) for f in ('own', 'eig')}
        rep = dict(own_vs_eig=float(np.abs(diag['own'] - diag['eig']).max()), inverse_check=chk)
        if old.exists():
            q = json.load(open(old)); rep['own_vs_battery'] = float(max(abs(diag['own'][a] - q[k]['twin'][0]) for a, k in enumerate(layers) if k in q))
        o = out[s] = dict(L=L_, d_chosen={f'{f} {k}': int(v) for (f, k), v in dsel.items()}, reproduction=rep, successive_cosine=cosr)
        if MY.get('dry'):
            print(s, 'dry run:', {k: th[k].shape for k in layers[:2]}, 'test rows', len(rows), 'clauses', len(cont), 'checks', {k: f'{v:.2e}' for k, v in rep.items()}, 'd', o['d_chosen'], flush=True); print('  successive-layer cosine', {f: [round(x, 3) for x in v] for f, v in cosr.items()}, flush=True); continue
        boot[s] = {}
        for f in FRAMES:
            o[f], boot[s][f] = transfer(tw[f], layers)
        print(f'{s} done {time.time() - t0:.0f}s', flush=True)
    assert all(np.array_equal(conts[0], c) for c in conts), 'the models do not share their test clauses'
    if not MY.get('dry'):
        s1, s2 = STEMS[:2]
        for f in FRAMES:
            a, b = out[s1][f]['mean R(i,i+1)'], out[s2][f]['mean R(i,i+1)']; out[f'{s1} minus {s2} {f}'] = ci(boot[s1][f] - boot[s2][f], a[0] - b[0])
        a, b, dd = out[s1][CALLS]['mean R(i,i+1)'], out[s2][CALLS]['mean R(i,i+1)'], out[f'{s1} minus {s2} {CALLS}']
        out['calls'] = dict(XD1=dict(reading=a, hit=a[0] >= .7), XD2=dict(reading=b, hit=b[0] <= .5), XD3=dict(reading=dd, hit=(dd[0] >= .2) and (dd[1] > 0)))
        (Path(OUT_) / 'template_depth_transfer.json').write_text(json.dumps(out, indent=1))
        for s in STEMS[:2]:
            for f in FRAMES:
                q = out[s][f]; print(f"{s} {f:3s} entering {','.join(q['entering'])} | mean R(i,i+1) {q['mean R(i,i+1)'][0]:.3f} [{q['mean R(i,i+1)'][1]:.3f}, {q['mean R(i,i+1)'][2]:.3f}] | backward {q['mean R(i+1,i) backward'][0]:.3f}")
        for c, v in out['calls'].items():
            print(c, 'HIT' if v['hit'] else 'MISS', ' '.join(f'{x:.3f}' for x in v['reading']))
