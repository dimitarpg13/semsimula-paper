#!/usr/bin/env python3
"""A worked example of the summary-state reader at "Therefore" (template_summary_state.py), for the explainer note
companion_notes/semantic_templates/Readers_Carried_Across_Depth.md, Appendix A. Descriptive; no call.
    python3 template_reader_example.py VECDIR OUTDIR stem layer
VECDIR holds depth_<stem>.pkl of template_vectors_extract.py with its 'white' entry (the extraction of test XD). The reader is
fitted exactly as in tests XD and WV: the state at "Therefore" entering the layer, in the symmetric whitened frame (z U^T), on the
development premises without "unless"; 64 principal components; one Gaussian cloud per kind of premise in a discriminant subspace
whose dimension is chosen by the five-fold content-wise development score. It then reads a few test premises of one clause pair
at that layer, and the same premises' states at the next layer with nothing refitted (test XD's carried reading).
Writes OUTDIR/template_reader_example_<stem>.json: the fitted reader's sizes, every intermediate quantity for the example
premises, and the discriminant coordinates of the development premises (for the figure)."""
import json, pickle, sys
from pathlib import Path
import numpy as np
DBG = Path(__file__).resolve().parent; sys.path.insert(0, str(DBG))
VEC, OUT_, STEM, LAYER = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.argv = [sys.argv[0], VEC, OUT_, STEM]
_S = (DBG / 'template_summary_state.py').read_text(); exec(_S[:_S.rindex("if __name__ == '__main__':")])   # Reader, T4, TWINS, auroc


def main():
    M_ = pickle.load(open(Path(VEC) / f'depth_{STEM}.pkl', 'rb')); meta, res, wh = M_['meta'], M_['res'], M_['white']; del M_
    keys = [f'h{LAYER}', f'h{LAYER + 1}']
    th = {k: np.stack([r['vec'][k][r['roles'].index('th')].astype(np.float64) for r in res]) for k in keys}; del res
    U = {k: np.asarray(wh[k][1], np.float64) / np.linalg.norm(np.asarray(wh[k][1], np.float64), axis=0, keepdims=True) for k in keys}
    X = {k: th[k] @ U[k].T for k in keys}                                   # symmetric whitening, the frame of XD and WV
    K = np.array([x['kind'] for x in meta]); want = np.array([x['want'] for x in meta], object); wi = np.array([x['wording'] for x in meta])
    sp = np.array([x['split'] for x in meta]); fr = np.array([x['frame'] for x in meta]); g = np.array([x['content'] for x in meta])
    lab = np.array(['text' if k == 'text' else f'{f}:{k}' for k, f in zip(K, fr)]); dev = (sp == 'dev') & (wi != 'unless')
    k0, k1 = keys
    R = Reader(X[k0][dev], lab[dev], want[dev], g[dev]); c = R.c
    out = dict(stem=STEM, layer=LAYER, state_dim=int(X[k0].shape[1]), n_dev=int(dev.sum()), n_pca=int(R.P.shape[1]), d=int(R.d), rho=float(R.rho),
               classes={cl: dict(template=c.tpl[cl], n_dev=int((lab[dev] == cl).sum()), reach=float(c.reach[cl])) for cl in c.cl},
               singular_values=[float(x) for x in c.sv[:R.d]])
    print(f"{STEM} layer {LAYER}: state dim {out['state_dim']}, {out['n_dev']} development premises, {len(c.cl)} classes, 64 components, d = {R.d}, rho = {R.rho:.3f}")

    def inside(Rd, x):
        Zp = Rd.z(x[None]); Y = ((Zp - Rd.c.mu0) / Rd.c.sd) @ Rd.c.B; D = ((Y[:, None] - Rd.c.C[None]) ** 2).sum(2)[0]
        L = -.5 * D; order = np.argsort(D)
        LO, top, F, llr = Rd.read(x[None])
        Rt, _, ins, _ = Rd.c.rates(Zp)
        return dict(pc_first3=[float(v) for v in Zp[0, :3]], y_first3=[float(v) for v in Y[0, :3]],
                    nearest=[dict(cloud=Rd.c.cl[i], sq_dist=float(D[i]), log_density=float(L[i])) for i in order[:4]],
                    log_odds={t: float(LO[0, j]) for j, t in enumerate(T4)}, rates={t: float(Rt[0, j]) for j, t in enumerate(T4)},
                    top=str(top[0]), fires=str(F[0]), inside_reach=bool(ins[0]))

    te = (sp == 'test') & (wi != 'unless')
    clause = int(np.unique(g[te & (K == 'MP')])[0])
    ex = []
    for wording, kinds in (('if-then', ('MP', 'AC', 'MT', 'DA')), ('either-or', ('DS1', 'P'))):
        for kd in kinds:
            r = np.flatnonzero(te & (g == clause) & (K == kd) & (wi == wording))
            if not len(r):
                continue
            i = int(r[0]); e = dict(kind=kd, wording=wording, text=meta[i]['text'], at_layer=inside(R, X[k0][i]), carried_to_next_layer=inside(R, X[k1][i]))
            ex.append(e)
            a = e['at_layer']; b = e['carried_to_next_layer']
            print(f"  {kd:4s} {meta[i]['text']!r}\n       nearest {a['nearest'][0]['cloud']} ({a['nearest'][0]['sq_dist']:.1f}), "
                  f"log odds " + ' '.join(f"{t} {v:+.2f}" for t, v in a['log_odds'].items()) + f" | top {a['top']}, fires {a['fires'] or '-'}"
                  f" | next layer: top {b['top']}, log odds " + ' '.join(f"{t} {v:+.2f}" for t, v in b['log_odds'].items()))
    out['example_clause'] = clause; out['examples'] = ex
    # this clause's twin AUROCs, as test XD reads them (known wordings, the valid template's log odds): at the layer, carried to
    # the next layer with nothing refitted, and with a reader refitted at the next layer
    R1 = Reader(X[k1][dev], lab[dev], want[dev], g[dev]); out['d_next'] = int(R1.d)
    rows = np.flatnonzero(te & (g == clause)); out['example_clause_twins'] = {}
    for name, Rd, Xk in (('fit here, read here', R, X[k0]), ('fit here, read next layer', R, X[k1]), ('refit at next layer', R1, X[k1])):
        LO_all = Rd.read(Xk[rows])[0]; tw = {}
        for v, t_, f_ in TWINS:
            j = T4.index(v); m_v = (K[rows] == v) & (fr[rows] == f_); m_t = (K[rows] == t_) & (fr[rows] == f_)
            tw[f'{v} vs {t_}'] = dict(auroc=float(auroc(LO_all[m_v, j], LO_all[m_t, j])), valid_log_odds=[float(x) for x in LO_all[m_v, j]],
                                     twin_log_odds=[float(x) for x in LO_all[m_t, j]], valid_wordings=[str(x) for x in wi[rows][m_v]],
                                     twin_wordings=[str(x) for x in wi[rows][m_t]])
        out['example_clause_twins'][name] = tw
        print(f'  this clause, {name}: twin AUROC', {k: round(v['auroc'], 2) for k, v in tw.items()}, 'mean', round(float(np.mean([v['auroc'] for v in tw.values()])), 3))
    # the same three readings over all test clauses, per twin pair: the clause mean of the four-pair average reproduces test XD's
    # A(6->6), A(6->7) and A(7->7); the per-pair means show which pairs carry the twin reading
    out['all_clauses_twins'] = {}
    cont = np.unique(g[te & (K != 'text')])
    for name, Rd, Xk in (('fit here, read here', R, X[k0]), ('fit here, read next layer', R, X[k1]), ('refit at next layer', R1, X[k1])):
        LO_all = Rd.read(Xk)[0]; per = {f'{v} vs {t_}': [] for v, t_, _ in TWINS}; avg = []; same = {f'{v} vs {t_}': [] for v, t_, _ in TWINS}
        for cc in cont:
            a = []
            for v, t_, f_ in TWINS:
                j = T4.index(v); x_ = LO_all[te & (g == cc) & (K == v) & (fr == f_), j]; y_ = LO_all[te & (g == cc) & (K == t_) & (fr == f_), j]
                if len(x_) and len(y_):
                    u = auroc(x_, y_); a.append(u); per[f'{v} vs {t_}'].append(u)
                    # the same-wording comparison: the valid premise against its twin in the same wording (ties half)
                    for w_ in np.unique(wi[te & (g == cc) & (K == v) & (fr == f_)]):
                        xv = LO_all[te & (g == cc) & (K == v) & (fr == f_) & (wi == w_), j]; yv = LO_all[te & (g == cc) & (K == t_) & (fr == f_) & (wi == w_), j]
                        if len(xv) and len(yv):
                            same[f'{v} vs {t_}'].append(float((xv[0] > yv[0]) + .5 * (xv[0] == yv[0])))
            avg.append(np.mean(a))
        out['all_clauses_twins'][name] = dict(n_clauses=len(cont), mean=float(np.mean(avg)), per_pair={k: float(np.mean(v)) for k, v in per.items()},
                                              same_wording_wins={k: dict(share=float(np.mean(v)), n=len(v)) for k, v in same.items()})
        print(f'  all {len(cont)} test clauses, {name}: mean {np.mean(avg):.4f}', {k: round(float(np.mean(v)), 3) for k, v in per.items()},
              '| same-wording wins', {k: (round(float(np.mean(v)), 3), len(v)) for k, v in same.items()})
    # every step before the distances is affine, so the reader folds into one map y = (x - x0) A with A of size 384 x d
    A = R.P @ (c.B / c.sd[:, None])
    Yd = ((R.z(X[k0][dev]) - c.mu0) / c.sd) @ c.B; Yf = (X[k0][dev] - R.mu) @ A - (c.mu0 / c.sd) @ c.B
    out['folded'] = dict(A_shape=list(A.shape), max_abs_error=float(np.abs(Yd - Yf).max()))
    out['stored_numbers'] = dict(mu=int(R.mu.size), P=int(R.P.size), mu0=int(c.mu0.size), sd=int(c.sd.size), B=int(c.B.size), C=int(c.C.size), reach=len(c.reach), rho=1)
    out['stored_numbers']['total'] = int(sum(out['stored_numbers'].values()))
    print('  folded map', A.shape, 'largest error', out['folded']['max_abs_error'], '| stored numbers', out['stored_numbers'])
    # the discriminant coordinates of the development premises, for the figure
    Y = ((R.z(X[k0][dev]) - c.mu0) / c.sd) @ c.B
    out['dev_y'] = {cl: np.round(Y[lab[dev] == cl], 3).tolist() for cl in c.cl}
    out['centres_y'] = {cl: [float(v) for v in c.C[i]] for i, cl in enumerate(c.cl)}
    for e in ex:
        x = X[k0][[i for i in np.flatnonzero(te & (g == clause) & (K == e['kind']) & (wi == e['wording']))][0]]
        e['y'] = [float(v) for v in (((R.z(x[None]) - c.mu0) / c.sd) @ c.B)[0]]
    (Path(OUT_) / f'template_reader_example_{STEM}.json').write_text(json.dumps(out, indent=1))
    print('wrote', Path(OUT_) / f'template_reader_example_{STEM}.json')


if __name__ == '__main__':
    main()
