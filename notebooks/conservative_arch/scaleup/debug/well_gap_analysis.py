#!/usr/bin/env python3
"""Well-gap tests for book §27: analysis of the per-model extractions of well_gap_extract.py (2026-12-01).
    python3 well_gap_analysis.py RESULTS_DIR [threads=6]
Reads RESULTS_DIR/wellgap_<stem>.npz and writes well_gap_analysis.json and well_gap_analysis_output.txt there.
Per model and layer (companion_notes/depth_ladder/Well_Gap_Tests_on_the_Twins.md, §3):
  step      median per-layer step s
  A         anharmonicity A_k(t) = step(t) sqrt(lambda_max(P_k(t))): the responsibility-weighted median over tokens and wells,
            the responsibility mass with A > 1, and per well the median over the tokens where the well dominates
  n         occupancy n_k = mean responsibility
  context   the context Gram: participation ratio of its eigenvalues, and kappa = tr / lambda_min on its numerically supported
            subspace (eigenvalues above 1e-6 of the largest); the same for each well's responsibility-weighted Gram
  velocity  layer 1: median share of the step carried by the inherited velocity, and median retention of the carried displacement
Per twin pair (second order, first order) and per same-order reference pair, per layer:
  Procrustes rotation R of the centred first-model states onto the second's (all tokens), with the relative residual
  for each well pair (i of the first model, j of the second, carried into the first's frame by R), on 2,048 tokens:
    centre   (mu_i - mu'_j)^T P_i (mu_i - mu'_j)          the offset in units of well i's own curvature
    shape    1 - |Q_i^T Q'_j|_F^2 / r                     the stiff subspaces (Q orthonormal bases of the columns of B)
    stiff    (log lambda_max P_i - log lambda_max P_j)^2   the largest curvature (rotation-invariant)
    weight   ((w_i - w_j) / w_i)^2                        the shares
  Delta_ij = median over tokens of the sum; Hungarian assignment of the first model's wells to the second's; d_i = sqrt(Delta)
  the pair's gap: the mean of d_i over the head wells (the four with the highest occupancy in the first model)."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
RD = Path(sys.argv[1]); OPTS = dict(a.split('=', 1) for a in sys.argv[2:]); torch.set_num_threads(int(OPTS.get('threads', 6)))
GAMMA, DT = 0.1, 4.0                       # the ladder's damping dial and the two-layer step (tag g0.1, idt4)
PAIRS = {'owt bare': ('sr2', 'fob'), 'owt 64 wells': ('pmx', 'pmx_fob'), 'owt 16 wells': ('pmx16', 'pmx16_fob'),
         'owt 2 wells': ('pm2', 'pm2_fob'), 'owt 16 wells, no pair force': ('pmx16np', 'pmx16np_fob'),
         'ts bare': ('ts_sr2', 'ts_fob'), 'ts 2 wells': ('ts_pm2', 'ts_pm2_fob'),
         'code bare': ('code_sr2', 'code_fob'), 'code 2 wells': ('code_pm2', 'code_pm2_fob')}
REFS = {'owt second order: pair force off (SR2 / SR2-NP)': ('sr2', 'sr2np'),
        'owt second order: pair force off (PMX-K16 / PMX-K16-NP)': ('pmx16', 'pmx16np'),
        'owt first order: pair force off (FO-b-PMX-K16 / NP)': ('pmx16_fob', 'pmx16np_fob'),
        'ts first order: two variants (FO / FO-b)': ('ts_fo', 'ts_fob')}
Z = {p.stem[len('wellgap_'):]: np.load(p) for p in sorted(RD.glob('wellgap_*.npz'))}
out, lines = {'models': {}, 'pairs': {}, 'refs': {}}, []
say = lambda s: (print(s, flush=True), lines.append(s))
def wmedian(x, w):
    o = np.argsort(x); c = np.cumsum(w[o]); return float(x[o][np.searchsorted(c, c[-1] / 2)])
def gram_stats(S1, S2, n):
    C = S2 / n - np.outer(S1 / n, S1 / n); e = np.clip(np.linalg.eigvalsh(C), 0, None); keep = e > 1e-6 * e.max()
    return dict(participation=float(e.sum() ** 2 / (e ** 2).sum()), kappa=float(e.sum() / e[keep].min()), supported=int(keep.sum()))
for name, z in Z.items():
    L = 2; M = {}
    for l in range(L):
        st, r, lam = z[f'step{l}'], z[f'r{l}'], z[f'lam{l}']; A = st[:, None] * np.sqrt(np.clip(lam, 0, None)); n_k = r.mean(0); dom = r.argmax(1)
        g = gram_stats(z[f'S1{l}'], z[f'S2{l}'], float(z[f'n{l}'])); gk = []
        for k in np.argsort(-n_k)[:4]:
            R0 = z[f'R0{l}'][k]; mk = z[f'R1{l}'][k] / R0; Ck = z[f'R2{l}'][k] / R0 - np.outer(mk, mk); e = np.clip(np.linalg.eigvalsh(Ck), 0, None)
            kp = e > 1e-6 * e.max(); gk.append(dict(well=int(k), occupancy=float(n_k[k]), kappa=float(e.sum() / e[kp].min()), participation=float(e.sum() ** 2 / (e ** 2).sum())))
        M[l] = dict(step=float(np.median(st)), A_weighted_median=wmedian(A.ravel(), r.ravel()), A_mass_above_1=float((r * (A > 1)).sum() / r.sum()),
                    occupancy=n_k.tolist(), A_per_well=[float(np.median(A[dom == k, k])) if (dom == k).any() else None for k in range(A.shape[1])],
                    context=g, context_head_wells=gk)
        if f'vshare{l}' in z: M[l].update(velocity_share=float(np.median(z[f'vshare{l}'])), velocity_retention=float(np.median(z[f'vret{l}'])))
    out['models'][name] = M
def gap(a, b, l):
    za, zb = Z[a], Z[b]; Ha, Hb = za[f'hin{l}'].astype(np.float64), zb[f'hin{l}'].astype(np.float64); ma, mb = Ha.mean(0), Hb.mean(0)
    U, _, Vt = np.linalg.svd((Hb - mb).T @ (Ha - ma)); R = U @ Vt                   # (h_b - m_b) R ~ (h_a - m_a)
    res = float(np.linalg.norm((Hb - mb) @ R - (Ha - ma)) ** 2 / np.linalg.norm(Ha - ma) ** 2)
    Rt = torch.tensor(R, dtype=torch.float32); n = 2048
    mu_a = torch.tensor(za[f'mu{l}'][:n].astype(np.float32)); a_a = torch.tensor(za[f'a{l}'][:n].astype(np.float32)); B_a = torch.tensor(za[f'B{l}'][:n].astype(np.float32))
    mu_b = (torch.tensor(zb[f'mu{l}'][:n].astype(np.float32)) - torch.tensor(mb, dtype=torch.float32)) @ Rt + torch.tensor(ma, dtype=torch.float32)
    B_b = torch.einsum('nkdr,de->nker', torch.tensor(zb[f'B{l}'][:n].astype(np.float32)), Rt)
    d = mu_a.unsqueeze(2) - mu_b.unsqueeze(1)                                          # (n, i, j, D)
    centre = (a_a.unsqueeze(2) * d * d).sum(-1) + torch.einsum('nijd,nidr->nijr', d, B_a).pow(2).sum(-1)
    Qa, Qb = torch.linalg.qr(B_a)[0], torch.linalg.qr(B_b)[0]; r_ = Qa.shape[-1]
    shape = 1 - torch.einsum('nidr,njds->nijrs', Qa, Qb).pow(2).sum((-1, -2)) / r_
    la, lb = torch.tensor(np.log(np.clip(za[f'lam{l}'][:n], 1e-12, None))), torch.tensor(np.log(np.clip(zb[f'lam{l}'][:n], 1e-12, None)))
    stiff = (la.unsqueeze(2) - lb.unsqueeze(1)) ** 2
    wa, wb = torch.tensor(za[f'w{l}'][:n]), torch.tensor(zb[f'w{l}'][:n]); weight = ((wa.unsqueeze(2) - wb.unsqueeze(1)) / wa.unsqueeze(2).clamp_min(1e-6)) ** 2
    parts = {k: v.median(0).values.numpy() for k, v in (('centre', centre), ('shape', shape), ('stiff', stiff), ('weight', weight))}
    D = (centre + shape + stiff + weight).median(0).values.numpy(); ri, cj = linear_sum_assignment(D)
    n_a = za[f'r{l}'].mean(0); di = np.sqrt(D[ri, cj]); head = np.argsort(-n_a)[:4]
    A_a = za[f'step{l}'][:, None] * np.sqrt(np.clip(za[f'lam{l}'], 0, None)); dom = za[f'r{l}'].argmax(1)
    return dict(procrustes_residual=res, assignment=[int(c) for c in cj], d=di.tolist(), occupancy=n_a.tolist(),
                A_well=[float(np.median(A_a[dom == k, k])) if (dom == k).any() else None for k in range(len(di))],
                head=[int(k) for k in head], head_gap=float(di[head].mean()),
                parts_matched={k: float(np.mean([v[i, j] for i, j in zip(ri, cj)])) for k, v in parts.items()})
for key, (a, b) in list(PAIRS.items()) + list(REFS.items()):
    if a in Z and b in Z: (out['pairs'] if key in PAIRS else out['refs'])[key] = {l: gap(a, b, l) for l in range(2)}
nominal = (1 + np.exp(-GAMMA * DT)) / 2
say(f'Free-flight retention of a carried displacement under the dial alone (no force, BAOAB): (1 + exp(-gamma dt)) / 2 = {nominal:.3f}')
say('\nPER MODEL (layer 0 | layer 1)')
for name, M in out['models'].items():
    f = lambda k: ' | '.join(f'{M[l][k]:.3g}' for l in range(2))
    v = f"  vshare {M[1]['velocity_share']:.3f} vret {M[1]['velocity_retention']:.3f}" if 'velocity_share' in M[1] else ''
    say(f"{name:12s} step {f('step')}  A_med {f('A_weighted_median')}  A>1 {f('A_mass_above_1')}  ctx kappa {M[0]['context']['kappa']:.3g} | {M[1]['context']['kappa']:.3g}{v}")
for title, D_ in (('TWIN PAIRS (second order -> first order)', out['pairs']), ('SAME-ORDER REFERENCES', out['refs'])):
    say(f'\n{title}: head gap and Procrustes residual (layer 0 | layer 1)')
    for key, G in D_.items():
        say(f"{key:58s} gap {G[0]['head_gap']:.3f} | {G[1]['head_gap']:.3f}   resid {G[0]['procrustes_residual']:.3f} | {G[1]['procrustes_residual']:.3f}")
out['nominal_retention'] = float(nominal)
(RD / 'well_gap_analysis.json').write_text(json.dumps(out, indent=1)); (RD / 'well_gap_analysis_output.txt').write_text('\n'.join(lines) + '\n')
print('wrote', RD / 'well_gap_analysis.json')
