#!/usr/bin/env python3
"""The robust premises and their saved geometry, without pickle (2026-12-25).
    python3 template_robust_io.py jsonl OUTDIR              writes OUTDIR/data/robust.jsonl (the premises and the controls)
    python3 template_robust_io.py npz RUNDIR stem OUTDIR    RUNDIR/robust_<stem>.pkl -> OUTDIR/features/robust_<stem>.npz
    from template_robust_io import load_robust              load_robust(RUN, stem) returns dict(meta=..., res=...) as
                                                            template_robust_test.py saved it, from the pickle or the npz
The premises are rebuilt by template_robust_test.py's own builder (its source up to the model), so they are the premises the
test read, in its order. The 1,200 ordinary-text controls are stretches of OpenWebText validation tokens of a premise's length,
cut into that premise's pieces. Their text is not written out: each row gives where the stretch starts in the validation tokens
(the ladder's cache, openwebtext_val_2M.npy), how many tokens it has, and the item whose pieces it borrows. These are recovered by
replaying the test's seeded draw, which needs neither the model nor the tokens. Every row has the same fields: n_tokens is the item's
token count, source_start and pieces_of are -1 for a premise, and a control's P, Q, p2 and text are empty.
The geometry is what the test saved per item and per state (h0 the embedding, h1 and h2 the states after layers 0 and 1): the
cosines between the premise's particles, their norms and the connective's mean whitened state, all float16. In the npz they are
concatenated over the items in their order, with the particle counts, so no object arrays are needed:
    n_particles (N,)              particles of item i (the roles c, a1, a2, p2, th in that order, grouped by role)
    roles (sum n,)                each particle's role, an index into role_names
    G<l> (sum n**2,)              item i's n x n cosine matrix of state l, row by row
    norm<l> (sum n,)              the particles' norms in state l
    c<l> (N, 384)                 the connective's mean whitened state in state l
The run's dictionary of each item is the matching row of robust.jsonl. load_robust(RUN, stem) reads RUN/robust_<stem>.pkl if it
exists, otherwise RUN/features/robust_<stem>.npz with RUN/data/robust.jsonl (the layout of the dataset repo)."""
import json, sys, tempfile
from pathlib import Path
import numpy as np

DBG = Path(__file__).resolve().parent
ROLES = ('c', 'a1', 'a2', 'p2', 'th')
KEEP = ('split', 'content', 'frame', 'wording', 'kind', 'want', 'P', 'Q', 'p2')


def items():
    """the robust test's items in its order: the premises with their text, then the controls with their source"""
    src = (DBG / 'template_robust_test.py').read_text(); src = src[:src.index('import verify_pm_switch as P_')]
    argv = sys.argv; sys.argv = ['template_robust_test.py', tempfile.mkdtemp(), 'none']
    ns = {'__name__': 'robust_items', '__file__': str(DBG / 'template_robust_test.py')}
    try:
        exec(compile(src, 'template_robust_test.py', 'exec'), ns)
    finally:
        sys.argv = argv
    prem, rng = ns['items'], ns['rng']; at = {id(x): i for i, x in enumerate(prem)}
    rows = [dict(item=i, test='robust', **{k: x[k] for k in KEEP}, text=x['text'], n_tokens=len(x['ids']), source_start=-1,
                 pieces_of=-1) for i, x in enumerate(prem)]                 # every row has the same fields; -1: not a control
    for split, lo, hi in (('dev', 200_000, 900_000), ('test', 1_100_000, 1_900_000)):   # as template_robust_test.py draws them
        pool = [x for x in prem if x['split'] == split]
        for i in range(600):
            it = pool[rng.integers(len(pool))]; s = int(rng.integers(lo, hi))
            rows.append(dict(item=len(rows), test='robust', split=split, content=1000 + i, frame=it['frame'], wording='text',
                             kind='text', want='', P='', Q='', p2='', text='', n_tokens=len(it['ids']),
                             source_start=s, pieces_of=at[id(it)]))
    return rows, prem


def write_jsonl(out):
    rows, _ = items(); p = Path(out) / 'data' / 'robust.jsonl'; p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return p, rows


def check_meta(meta, rows, val=None):
    """the run's items are the rebuilt ones; with the validation tokens, the controls' text is the stretch they name"""
    import tiktoken
    enc = tiktoken.get_encoding('gpt2'); assert len(meta) == len(rows), (len(meta), len(rows)); nt = 0
    for x, r in zip(meta, rows):
        if r['kind'] != 'text':
            assert all(x[k] == r[k] for k in KEEP + ('text',)), r['item']
        else:
            assert x['kind'] == 'text' and all(x[k] == r[k] for k in ('split', 'content', 'frame', 'wording', 'want')), r['item']
            if val is not None:
                assert enc.decode([int(v) for v in val[r['source_start']:r['source_start'] + r['n_tokens']]]) == x['text'], r['item']; nt += 1
    return nt


def to_npz(pkl, out_npz, val=None):
    """convert a run's pickle to the npz above, after checking its items against the rebuilt ones; returns the check counts"""
    import pickle
    D = pickle.load(open(pkl, 'rb')); M, R = D['meta'], D['res']; rows, _ = items(); nt = check_meta(M, rows, val)
    n = np.array([len(r['roles']) for r in R], np.int16)
    a = dict(n_particles=n, roles=np.array([ROLES.index(x) for r in R for x in r['roles']], np.uint8), role_names=np.array(ROLES))
    for l in (0, 1, 2):
        assert all(r['st'][l]['G'].shape == (len(r['roles']),) * 2 for r in R)
        a[f'G{l}'] = np.concatenate([r['st'][l]['G'].reshape(-1) for r in R]).astype(np.float16)
        a[f'norm{l}'] = np.concatenate([r['st'][l]['norm'] for r in R]).astype(np.float16)
        a[f'c{l}'] = np.stack([r['st'][l]['c'] for r in R]).astype(np.float16)
    Path(out_npz).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(out_npz, **a)
    back = _from_npz(out_npz, rows)
    for r, b in zip(R, back['res']):                                  # the npz gives back exactly what the run saved
        assert r['roles'] == b['roles'] and all(np.array_equal(r['st'][l][k], b['st'][l][k]) for l in (0, 1, 2) for k in ('G', 'norm', 'c'))
    return dict(items=len(R), controls_checked_against_tokens=nt, particles=int(n.sum()))


def _from_npz(npz, rows):
    z = np.load(npz, allow_pickle=False); n = z['n_particles'].astype(np.int64); names = [str(x) for x in z['role_names']]
    po = np.r_[0, np.cumsum(n)]; go = np.r_[0, np.cumsum(n * n)]; S = {l: (z[f'G{l}'], z[f'norm{l}'], z[f'c{l}']) for l in (0, 1, 2)}
    ro = z['roles']; res = []
    for i in range(len(n)):
        st = {l: dict(G=G[go[i]:go[i + 1]].reshape(n[i], n[i]), norm=nm[po[i]:po[i + 1]], c=c[i]) for l, (G, nm, c) in S.items()}
        res.append(dict(roles=[names[k] for k in ro[po[i]:po[i + 1]]], st=st))
    meta = [{k: ('' if r[k] is None else r[k]) for k in KEEP + ('text',)} for r in rows]   # the controls' text is left empty
    return dict(meta=meta, res=res)


def load_robust(run, stem):
    run = Path(run); p = run / f'robust_{stem}.pkl'
    if p.exists():
        import pickle
        return pickle.load(open(p, 'rb'))
    rows = [json.loads(l) for l in open(run / 'data' / 'robust.jsonl')]
    return _from_npz(run / 'features' / f'robust_{stem}.npz', rows)


if __name__ == '__main__':
    if sys.argv[1] == 'jsonl':
        p, rows = write_jsonl(sys.argv[2]); print(p, len(rows), 'rows')
    elif sys.argv[1] == 'npz':
        run, stem, out = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
        vp = Path.home() / 'Downloads/semsimula_fock_gamma_sweep_aniso_gaussian_fockreg_d384/data/openwebtext_val_2M.npy'
        val = np.load(vp) if vp.exists() else None
        print(to_npz(run / f'robust_{stem}.pkl', out / 'features' / f'robust_{stem}.npz', val))
