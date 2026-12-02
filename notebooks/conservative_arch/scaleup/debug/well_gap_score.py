#!/usr/bin/env python3
"""Well-gap tests for book §27: the scoring of calls WG1 to WG8, as worded in Well_Gap_Tests_on_the_Twins.md §4 (2026-12-01).
    python3 well_gap_score.py RESULTS_DIR
Reads RESULTS_DIR/well_gap_analysis.json (well_gap_analysis.py) and well_gap_corpus.json (well_gap_corpus.py); prints each call's
verdict with the numbers it rests on and writes RESULTS_DIR/well_gap_scores.json. After the calls, two checks of how they are read
(not rescorings): WG1 within each layer, and WG4 and WG5 over the occupied head wells only (occupancy at least 0.05)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
RD = Path(sys.argv[1]); A = json.loads((RD / 'well_gap_analysis.json').read_text()); C = json.loads((RD / 'well_gap_corpus.json').read_text())
M, PR, RF = A['models'], A['pairs'], A['refs']
def lay(d, l): return d[str(l)] if str(l) in d else d[l]
out = {}
# WG1: pooled over the nine twin pairs, both layers, the four head wells: Spearman(A_i of the second-order well, d_i) >= 0.3
xs, ys = [], []
for key, G in PR.items():
    for l in (0, 1):
        g = lay(G, l)
        for i in g['head']:
            if g['A_well'][i] is not None: xs.append(g['A_well'][i]); ys.append(g['d'][i])
rho = spearmanr(xs, ys).correlation
out['WG1'] = dict(n=len(xs), spearman=float(rho), hit=bool(rho >= 0.3))
# WG2: bare cores, median step TS < OWT < code at both layers, SO and FO-b
o = []
for so in (('ts_sr2', 'sr2', 'code_sr2'), ('ts_fob', 'fob', 'code_fob')):
    for l in (0, 1):
        v = [lay(M[m], l)['step'] for m in so]; o.append(dict(models=so, layer=l, steps=v, ordered=bool(v[0] < v[1] < v[2])))
out['WG2'] = dict(orderings=o, hit=all(r['ordered'] for r in o))
# WG3: corpus C(64)/C(1) and kappa_G ordered TS < OWT < code
r = {c: C[c]['C']['64'] / C[c]['C']['1'] for c in ('ts', 'owt', 'code')}; k = {c: C[c]['kappa_G'] for c in ('ts', 'owt', 'code')}
out['WG3'] = dict(C64_over_C1=r, kappa_G=k, eta={c: C[c]['eta'] for c in r},
                  hit=bool(r['ts'] < r['owt'] < r['code'] and k['ts'] < k['owt'] < k['code']))
# WG4: bare-pair gap averaged over the two layers TS < OWT < code
gp = {c: float(np.mean([lay(PR[f'{c} bare'], l)['head_gap'] for l in (0, 1)])) for c in ('ts', 'owt', 'code')}
out['WG4'] = dict(gap=gp, hit=bool(gp['ts'] < gp['owt'] < gp['code']))
# WG5: SR2/FO-b-OWT gap > SR2/SR2-NP gap at both layers
rk = 'owt second order: pair force off (SR2 / SR2-NP)'
w5 = [(lay(PR['owt bare'], l)['head_gap'], lay(RF[rk], l)['head_gap']) for l in (0, 1)]
out['WG5'] = dict(twin_vs_ref=w5, hit=all(a > b for a, b in w5))
# WG6: every second-order model, median velocity share at layer 1 >= 0.20
so_models = [m for m in M if not m.endswith('_fob') and m not in ('fob', 'ts_fo')]
vs = {m: lay(M[m], 1).get('velocity_share') for m in so_models}
out['WG6'] = dict(share=vs, hit=all(v is not None and v >= 0.20 for v in vs.values()))
# WG7: bare second-order, median retention >= 0.60
vr = {m: lay(M[m], 1).get('velocity_retention') for m in ('sr2', 'ts_sr2', 'code_sr2')}
out['WG7'] = dict(retention=vr, nominal=A['nominal_retention'], hit=all(v is not None and v >= 0.60 for v in vr.values()))
# WG8: bare second-order, context kappa TS < OWT < code at both layers
kk = {l: [lay(M[m], l)['context']['kappa'] for m in ('ts_sr2', 'sr2', 'code_sr2')] for l in (0, 1)}
out['WG8'] = dict(kappa=kk, hit=all(v[0] < v[1] < v[2] for v in kk.values()))
for k_, v_ in out.items(): print(k_, 'HIT' if v_['hit'] else 'MISS', json.dumps({a: b for a, b in v_.items() if a != 'hit'}, default=float)[:600])
(RD / 'well_gap_scores.json').write_text(json.dumps(out, indent=1, default=float))

# ---- checks of how the calls are read (after the scoring; the verdicts above stand as worded) ----
chk = {}
for l in (0, 1):
    x, y = [], []
    for G in PR.values():
        g = lay(G, l)
        for i in g['head']:
            if g['A_well'][i] is not None: x.append(g['A_well'][i]); y.append(g['d'][i])
    s_ = spearmanr(x, y); chk[f'WG1 layer {l}'] = dict(n=len(x), spearman=float(s_.correlation), p=float(s_.pvalue))
def occ_gap(g, thr=0.05):
    idx = [i for i in g['head'] if g['occupancy'][i] >= thr]
    return float(np.mean([g['d'][i] for i in idx])) if idx else None
chk['WG4 occupied'] = {c: float(np.mean([occ_gap(lay(PR[f'{c} bare'], l)) for l in (0, 1)])) for c in ('ts', 'owt', 'code')}
chk['WG5 occupied'] = [(occ_gap(lay(PR['owt bare'], l)), occ_gap(lay(RF[rk], l))) for l in (0, 1)]
for k_, v_ in chk.items(): print('check', k_, json.dumps(v_, default=float))
out['checks'] = chk
(RD / 'well_gap_scores.json').write_text(json.dumps(out, indent=1, default=float))
