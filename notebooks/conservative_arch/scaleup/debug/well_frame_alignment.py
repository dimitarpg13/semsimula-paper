#!/usr/bin/env python3
"""Does a reading recognise the same word at two positions? The twin test behind the well-frame note (2026-11-29).
    python3 well_frame_alignment.py OUT name=<stem>:<depth_pkl> [name=<stem>:<depth_pkl> ...]
Reads the depth pickles written by template_depth_test.py or well_frame_diagnostics.py (per premise and per kind: the
cosine matrix G of the whitened particle vectors). On the modus-ponens premises of the conditional frame ("If P, then Q.
P. Therefore") the second sentence repeats clause 1 token for token, so particle j of the second sentence has a twin, particle
j of clause 1, at another position and under another context. For every kind, over the premises where the two have the same
length, and leaving out the first particle (capitalised in the second sentence, so a different token):
  twin      mean cosine of a second-sentence particle with its twin in clause 1
  other     mean cosine of a second-sentence particle with the particles of clause 2 (different words)
  contrast  twin minus other
  top1      share of second-sentence particles whose most similar particle among clause 1 and clause 2 is its twin
            (chance: 1 over the number of candidates, printed as chance)
  by_wording the contrast and top1 for each wording of the connective separately (in the json only)
The connective test, on every premise (all kinds, both frames, all twelve wordings, 'unless' with the disjunctive ones as
in the matcher): the matcher's 'connective position' projects the connective's mean whitened vector c (length 1) on the
axis from the disjunctive to the conditional centroid of the wordings' mean c. Here each wording is left out in turn, the
centroids come from the other eleven, and the score is the share of the held-out wording's premises on the side of their
own frame (conn_loo), and the median position of the held-out wording's premises relative to the spread of the others
(conn_margin: median signed position over the standard deviation of the eleven wordings' positions).
The completeness test, on the conditional frame: the coordinate that decides in the matcher is the second smallest of
the second sentence's best matches to clause 1 (the smallest is the capitalised first word). Modus ponens repeats clause 1;
a near miss replaces its predicate ('near') or its subject ('swap') with another word. compl_auroc is the AUROC of that
coordinate for modus ponens against the near misses; compl_gap the difference of its medians.
The matchers read premises only through G, so a kind whose contrast is near 0 cannot tell that the second sentence repeats
clause 1, which is what separates modus ponens from its near misses and fallacies.
Writes OUT/well_frame_alignment.json and prints a table. Note: companion_notes/semantic_templates/Why_the_Well_Frame_Does_Not_Read_Meaning.md."""
import json, pickle, sys
from pathlib import Path

import numpy as np


def _connective(meta, res):
    """leave-one-wording-out side accuracy and margin of the matcher's connective position, per kind"""
    P = [i for i, m in enumerate(meta) if m['kind'] != 'text' and m.get('frame') in ('cond', 'disj')]
    kinds = res[P[0]]['st'].keys(); out = {}
    for k in kinds:
        c = np.stack([res[i]['st'][k]['c'].astype(np.float64) for i in P]); c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-12
        wd = np.array([meta[i]['wording'] for i in P]); fr = np.array([meta[i]['frame'] for i in P]); ok, marg = [], []
        for w in sorted(set(wd)):
            tr = wd != w
            def cen(f):
                ms = [c[tr & (wd == x)].mean(0) for x in sorted(set(wd[tr & (fr == f)]))]
                ms = [m / np.linalg.norm(m) for m in ms]; v = np.mean(ms, 0); return v / np.linalg.norm(v)
            cc, cd = cen('cond'), cen('disj'); a = (cc - cd) / np.linalg.norm(cc - cd); mid = (cc + cd) / 2
            pos = (c - mid) @ a; sgn = np.where(fr == 'cond', 1.0, -1.0)
            ok.append(np.mean((pos[~tr] * sgn[~tr]) > 0)); marg.append(np.median(pos[~tr] * sgn[~tr]) / np.std(pos[tr]))
        out[k] = {'conn_loo': float(np.mean(ok)), 'conn_margin': float(np.median(marg))}
    return out


def _completeness(meta, res):
    """AUROC of the matcher's deciding coordinate (second smallest best match of the second sentence to clause 1), MP against near misses"""
    I = [i for i, m in enumerate(meta) if m.get('frame') == 'cond' and m['kind'] in ('MP', 'near', 'swap')]
    out = {}
    for k in res[I[0]]['st']:
        pos, neg = [], []
        for i in I:
            ro = np.array(res[i]['roles']); a1, p2 = np.where(ro == 'a1')[0], np.where(ro == 'p2')[0]
            G = res[i]['st'][k]['G'].astype(np.float64); bm = np.sort(G[np.ix_(p2, a1)].max(1))
            (pos if meta[i]['kind'] == 'MP' else neg).append(bm[1] if len(bm) > 1 else bm[0])
        x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1.0
        au = (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
        out[k] = {'compl_auroc': float(au), 'compl_gap': float(np.median(pos) - np.median(neg))}
    return out


OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
models = [a.split('=', 1)[1].split(':', 1) for a in sys.argv[2:] if a.startswith('name=')]
out = {}
for stem, path in models:
    d = pickle.load(open(path, 'rb')); meta, res = d['meta'], d['res']
    idx = [i for i, m in enumerate(meta) if m['kind'] == 'MP' and m['frame'] == 'cond']
    acc = {}
    for i in idx:
        ro = np.array(res[i]['roles']); a1, a2, p2 = (np.where(ro == r)[0] for r in ('a1', 'a2', 'p2'))
        if len(a1) != len(p2) or len(p2) < 2:
            continue
        cand = np.concatenate([a1, a2])
        for k, st in res[i]['st'].items():
            G = st['G'].astype(np.float64); r = acc.setdefault(k, dict(twin=[], other=[], top1=[], chance=[], wording=[]))
            for j in range(1, len(p2)):
                r['twin'].append(G[p2[j], a1[j]]); r['other'].append(G[p2[j], a2].mean())
                r['top1'].append(float(cand[np.argmax(G[p2[j], cand])] == a1[j])); r['chance'].append(1 / len(cand)); r['wording'].append(meta[i]['wording'])
    conn = _connective(meta, res); comp = _completeness(meta, res)
    out[stem] = {k: {'twin': float(np.mean(v['twin'])), 'other': float(np.mean(v['other'])),
                     'contrast': float(np.mean(v['twin']) - np.mean(v['other'])), 'top1': float(np.mean(v['top1'])),
                     'chance': float(np.mean(v['chance'])), 'n_particles': len(v['twin']),
                     'by_wording': {w: {'contrast': float(np.mean(np.array(v['twin'])[np.array(v['wording']) == w] - np.array(v['other'])[np.array(v['wording']) == w])),
                                        'top1': float(np.mean(np.array(v['top1'])[np.array(v['wording']) == w]))} for w in sorted(set(v['wording']))}, **conn.get(k, {}), **comp.get(k, {})} for k, v in acc.items()}
    print(f'== {stem}: {len(idx)} MP premises (conditional frame)')
    for k, v in out[stem].items():
        print(f"   {k:5s} twin {v['twin']:+.3f}  other {v['other']:+.3f}  contrast {v['contrast']:+.3f}  top1 {v['top1']:.3f} (chance {v['chance']:.3f})  n {v['n_particles']}"
              f"  connective: loo {v.get('conn_loo', float('nan')):.3f}  margin {v.get('conn_margin', float('nan')):+.2f}"
              f"  completeness: auroc {v.get('compl_auroc', float('nan')):.3f}  gap {v.get('compl_gap', float('nan')):+.3f}")
    del d, meta, res
(OUT / 'well_frame_alignment.json').write_text(json.dumps(out, indent=1))
