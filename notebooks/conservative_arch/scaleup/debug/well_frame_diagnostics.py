#!/usr/bin/env python3
"""Why the well-frame vector does not read meaning: diagnostics D1 to D5 (2026-11-28; written before any of them was run).
    python3 well_frame_diagnostics.py OUTDIR FOLDER name=<stem> [layers=0,1,4,7] [ckpt=best] [threads=8] [limit=N]
Runs template_depth_test.py on its premises (no flow replay, no displacement kinds) and adds, for each layer in layers= (all by
default), vector kinds that take the well frame W<l> apart, so that template_depth_analysis.py scores each of them as a matcher:
  S<l>    the state that enters the layer projected onto the span of all wells' stiff directions (the columns of B_k, 8 x 4 = 32),
          in the model's own coordinates: what the frame's window sees, without the frame's rotating coordinates. The span is
          taken from an SVD of the 384 x 32 column matrix, keeping the singular directions above 384 float32 epsilons of the
          largest (its numerical rank; 2026-12-01, replacing a QR that assumed 32 independent columns). Per layer, diag_<stem>.json
          'window' gives the smallest rank, the tokens below full rank, and the ratio of the smallest to the largest singular value;
          a rank below 32 prints a warning. With full rank the projection is the QR one up to rounding.
  C<l>    the rest of that state (h minus S): what the window does not see
  U<l>    the stiff coordinates on entry, u_k = B_k^T (h - mu_k), all wells (the frame's u_in block alone)
  Uh<l>   B_k^T h, the state's part of u_k without the context offset B_k^T mu_k
  Wu<l>   the frame without shares and radii (u on entry and its change)
  Wr<l>   shares and radii only (log share, radius on entry and its change)
Diagnostics on the 12,288 ordinary-text tokens of the whitening (diag_<stem>.json):
  D2  per layer: the dominant well (largest share) per token, its distribution's entropy in bits (3 = all eight equally), the median
      largest share, the mutual information of the dominant well with the token's identity (plug-in, minus the mean of 20
      shuffles), and on the premises its mutual information with the kind of premise and with the frame (cond or disj)
  D3  per layer: participation ratio of the frame's correlation matrix (88 coordinates) and of each block; the mean absolute
      correlation between the eight radii on entry; the median radius on entry of the dominant well and the median smallest radius
      (a particle is inside a well's core when r is below about 2); the number of whitening eigenvalues above the ridge (0.1 of the mean)
  D5  per layer: total variance of B^T h, of B^T mu and of u = B^T h - B^T mu, the first two as ratios to the third
  ID  per kind: the share of the whitened variance explained by token identity (ids seen at least five times; adjusted for the
      number of groups): how much of a reading is the word itself
D1 and D4 are the scores of the added kinds in template_depth_analysis.py (run it on OUTDIR with this stem; write into another
OUTDIR than results/template_matcher so the template_depth_<stem>.json files there are not replaced).
Writes OUTDIR/depth_<stem>.pkl (as template_depth_test.py, plus 'dom': the dominant well per particle per layer) and diag_<stem>.json.
Note: companion_notes/semantic_templates/Why_the_Well_Frame_Does_Not_Read_Meaning.md."""
import sys
from pathlib import Path
DBG = Path(__file__).resolve().parent
src = (DBG / 'template_depth_test.py').read_text()
R = [("    if i == 0: keep['args'] = {}\n", ""), ("    if i == 0: flow['text'] = flow_rows(pos); keep['args'] = None\n", ""),            # no flow replay
     ("    if b == 0 and len(order) >= 32: keep['args'] = {}\n", ""),
     ("KINDS = [f'h{l}' for l in range(L_ + 1)] + [f'D{l}' for l in range(L_)] + [f'W{l}' for l in range(L_)]",
      "WIN_TOL = 384 * float(torch.finfo(torch.float32).eps); "      # the wells' window: numerical-rank tolerance (2026-12-01)
      "LAY = [int(x) for x in OPTS['layers'].split(',')] if 'layers' in OPTS else list(range(L_)); "
      "KINDS = [f'h{l}' for l in range(L_ + 1)] + [f'W{l}' for l in range(L_)] + [f'{p}{l}' for l in LAY for p in ('S', 'C', 'U', 'Uh', 'Wu', 'Wr')]"),
     ("            o[f'W{l}'] = torch.cat([lp.clamp_min(-20), ri, ro - ri, ui, uo - ui], 1).numpy()\n",
      "            o[f'W{l}'] = torch.cat([lp.clamp_min(-20), ri, ro - ri, ui, uo - ui], 1).numpy()\n"
      "            o[f'_lp{l}'], o[f'_ri{l}'] = lp.numpy(), ri.numpy(); uh = torch.einsum('nd,nkdr->nkr', h, B).flatten(1); o[f'_um{l}'] = (uh - ui).numpy()\n"
      "            if l in LAY:\n"
      "                M_ = B.permute(0, 2, 1, 3).flatten(2).double(); Uw, sv, _ = torch.linalg.svd(M_, full_matrices=False); ok_ = sv > WIN_TOL * sv[:, :1]\n"
      "                Qb = (Uw * ok_.unsqueeze(1)).float(); hs = torch.einsum('ndj,nj->nd', Qb, torch.einsum('ndj,nd->nj', Qb, h))\n"
      "                o[f'_rk{l}'], o[f'_cn{l}'] = ok_.sum(1).numpy(), (sv[:, -1] / sv[:, 0]).numpy()\n"
      "                o[f'S{l}'], o[f'C{l}'], o[f'U{l}'], o[f'Uh{l}'] = hs.numpy(), (h - hs).numpy(), ui.numpy(), uh.numpy()\n"
      "                o[f'Wu{l}'] = torch.cat([ui, uo - ui], 1).numpy(); o[f'Wr{l}'] = torch.cat([lp.clamp_min(-20), ri, ro - ri], 1).numpy()\n"),
     ("    for k in KINDS: TV[k].append(v[k])\n", "    for k in v: TV.setdefault(k, []).append(v[k])\n    TV.setdefault('_ids', []).append(ws[i:i + 16, 32:160].reshape(-1).numpy())\n"),
     ("n = lambda a: np.linalg.norm(a, axis=1)\n", "n = lambda a: np.linalg.norm(a, axis=1)\n_diag(TV, W, KINDS, L_, OUT / f'diag_{OPTS[\"name\"]}.json')\n"),
     ("if not GPT2: D_ = [np.concatenate(TV[f'D{l}']) for l in range(L_)]; flow['cos successive D (text)'] = [float(np.median((D_[l] * D_[l + 1]).sum(1) / (n(D_[l]) * n(D_[l + 1])))) for l in range(L_ - 1)]; flow['|D| (text)'] = [float(np.median(n(d))) for d in D_]\n", ""),
     ("        res[i] = dict(roles=ro_, st=st)", "        res[i] = dict(roles=ro_, st=st, dom={l: V[f'_lp{l}'][a:e_].argmax(1).astype(np.int8) for l in range(L_)})"),
     ("(OUT / f'flow_{OPTS[\"name\"]}.json').write_text(json.dumps(flow, indent=1)); pickle.dump(",
      "_diag_premises(meta, res, L_, OUT / f'diag_{OPTS[\"name\"]}.json'); pickle.dump(")]
for a, b in R:
    assert src.count(a) == 1, a
    src = src.replace(a, b)


def _mi(x, y):
    """plug-in mutual information in bits of two integer label arrays"""
    import numpy as np
    _, xi = np.unique(x, return_inverse=True); _, yi = np.unique(y, return_inverse=True); J = np.zeros((xi.max() + 1, yi.max() + 1))
    np.add.at(J, (xi, yi), 1); J /= J.sum(); px, py = J.sum(1, keepdims=True), J.sum(0, keepdims=True); nz = J > 0
    return float((J[nz] * np.log2(J[nz] / (px @ py)[nz])).sum())


def _mi_net(x, y, rng):
    import numpy as np
    return _mi(x, y) - float(np.mean([_mi(rng.permutation(x), y) for _ in range(20)]))


def _pr(C):
    import numpy as np
    e = np.clip(np.linalg.eigvalsh(C), 0, None); return float(e.sum() ** 2 / (e ** 2).sum())


def _diag(TV, W, KINDS, L_, path):
    import json, numpy as np
    rng = np.random.default_rng(3); ids = np.concatenate(TV['_ids']); cnt = np.bincount(ids); keep = cnt[ids] >= 5; out = dict(layers={}, identity={})
    corr = lambda x: np.corrcoef(x[:, x.std(0) > 1e-9].T)
    for l in range(L_):
        lp, ri, um = (np.concatenate(TV[f'_{p}{l}']) for p in ('lp', 'ri', 'um')); Wl = np.concatenate(TV[f'W{l}']); K = lp.shape[1]; ui = Wl[:, 3 * K:3 * K + um.shape[1]]
        dom = lp.argmax(1); pd = np.bincount(dom, minlength=K) / len(dom); H = float(-(pd[pd > 0] * np.log2(pd[pd > 0])).sum())
        e = np.clip(np.linalg.eigvalsh(np.cov((Wl - Wl.mean(0)).T)), 0, None); rc = np.corrcoef(ri.T); off = np.abs(rc[~np.eye(K, dtype=bool)])
        blk = dict(share=Wl[:, :K], r_in=Wl[:, K:2 * K], dr=Wl[:, 2 * K:3 * K], u_in=ui, du=Wl[:, 3 * K + um.shape[1]:])
        tv = lambda x: float(((x - x.mean(0)) ** 2).sum(1).mean()); uh = ui + um
        out['layers'][l] = dict(
            D2=dict(dominant_share_of_tokens={int(k): round(float(p), 4) for k, p in enumerate(pd)}, entropy_bits=H, median_largest_share=float(np.median(np.exp(lp.max(1)))),
                    mi_dominant_token_bits=_mi_net(dom[keep], ids[keep], rng), entropy_dominant_bits=H),
            D3=dict(pr_frame=_pr(corr(Wl)), pr_blocks={k: _pr(corr(v)) if v.shape[1] > 1 else 1.0 for k, v in blk.items()}, n_coords=int(Wl.shape[1]),
                    radii_mean_abs_corr=float(np.nanmean(off)), median_r_in_dominant=float(np.median(ri[np.arange(len(dom)), dom])), median_r_in_smallest=float(np.median(ri.min(1))),
                    median_r_in_each={int(k): float(np.median(ri[:, k])) for k in range(K)}, eig_above_ridge=int((e > .1 * e.mean()).sum())),
            D5=dict(var_Bth=tv(uh), var_Btmu=tv(um), var_u=tv(ui), var_Bth_over_var_u=tv(uh) / tv(ui), var_Btmu_over_var_u=tv(um) / tv(ui)))
    g = ids[keep]; G = len(np.unique(g))
    for k in KINDS:
        z = (np.concatenate(TV[k])[keep] - W[k][0]) @ W[k][1]; z = z - z.mean(0); sst = float((z ** 2).sum()); M = np.zeros((g.max() + 1, z.shape[1])); np.add.at(M, g, z)
        c_ = np.bincount(g); ssb = float(((M[c_ > 0] ** 2).sum(1) / c_[c_ > 0]).sum()); msw = (sst - ssb) / (len(g) - G)
        out['identity'][k] = dict(r2=ssb / sst, adjusted=(ssb - (G - 1) * msw) / (sst + msw))
    out['identity_meta'] = dict(tokens=int(keep.sum()), ids=int(G))
    out['window'] = {}                                   # the wells' window per layer: its numerical rank and conditioning
    for l in range(L_):
        if f'_rk{l}' not in TV:
            continue
        rk, cn = np.concatenate(TV[f'_rk{l}']), np.concatenate(TV[f'_cn{l}']); full = int(TV[f'U{l}'][0].shape[1])
        out['window'][l] = dict(columns=full, min_rank=int(rk.min()), tokens_below_full_rank=int((rk < full).sum()), tokens=int(len(rk)),
                                median_sv_ratio=float(np.median(cn)), min_sv_ratio=float(cn.min()))
        if (rk < full).any():
            print(f'WARNING layer {l}: the wells\' window has rank below {full} on {int((rk < full).sum())} of {len(rk)} tokens '
                  f'(min rank {int(rk.min())}); S and C use the numerical range only', flush=True)
    path.write_text(json.dumps(out, indent=1)); print('diagnostics on text written', path, flush=True)


def _diag_premises(meta, res, L_, path):
    import json, numpy as np
    rng = np.random.default_rng(4); out = json.loads(path.read_text()); P = [i for i, x in enumerate(meta) if x['kind'] != 'text']
    for l in range(L_):
        dom = np.concatenate([res[i]['dom'][l] for i in P]); kind = np.concatenate([[meta[i]['kind']] * len(res[i]['dom'][l]) for i in P])
        frame = np.concatenate([[meta[i]['frame']] * len(res[i]['dom'][l]) for i in P]); role = np.concatenate([res[i]['roles'] for i in P])
        pd = np.bincount(dom, minlength=8) / len(dom); th = role == 'th'
        out['layers'][str(l)]['D2'].update(premises=dict(dominant_share_of_particles={int(k): round(float(p), 4) for k, p in enumerate(pd)},
            mi_dominant_kind_bits=_mi_net(dom, kind, rng), mi_dominant_frame_bits=_mi_net(dom, frame, rng), mi_dominant_role_bits=_mi_net(dom, role, rng),
            mi_dominant_kind_at_therefore_bits=_mi_net(dom[th], kind[th], rng), entropy_frame_bits=_mi(frame, frame), entropy_kind_at_therefore_bits=_mi(kind[th], kind[th])))
    path.write_text(json.dumps(out, indent=1)); print('diagnostics on premises written', path, flush=True)


exec(compile(src, str(DBG / 'template_depth_test.py'), 'exec'), {'__name__': '__main__', '__file__': str(DBG / 'template_depth_test.py'),
                                                                   '_diag': _diag, '_diag_premises': _diag_premises})
