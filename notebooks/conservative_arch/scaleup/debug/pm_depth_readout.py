#!/usr/bin/env python3
"""The Poisson-mode wells layer by layer, over a run's checkpoints (2026-12-01).

    python3 pm_depth_readout.py OUT_DIR folder=<run folder> ckpts=<file>[,<file>...] [batches=1] [threads=6]

For L8-PMX-K16-NP (companion_notes/depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md, §8): did training switch the wells off,
or do they stop reaching the tokens, and at which layers? One centre mu_v and one width kappa_v serve every layer; only the
depth a_{l,v} is per layer (model_parf_multixi.py, pm_mu (K, d), pm_log_kappa2 (K,), pm_depth (L, K)). Each checkpoint is
rebuilt from the folder's tag (code_arm.build, OpenWebText validation tokens) and read, inference only:
  parameters  per layer: the effective depths a_{l,v} (pm_effective_depth) -- mean, largest |a|, and the number of wells
              with |a| at least a tenth of the layer's largest; the half-lives -ln 2 / ln lambda_v and kappa_v^2 d
  forward     on `batches` batches of 4 x 512 tokens (seed 20261009, as the other probes): per layer, at the layer's input
              state h, the median |h| against the median |mu_v|, the mean overlap E = exp(-kappa^2 |h - mu|^2) over tokens and
              wells, the share of tokens whose largest overlap exceeds 0.01, the median norm of the wells' force, and
              pm_share, the model's own ratio |wells' force| / |conservative force| at the layer's kick (_layer_forces);
              and the coherence of the wells' force over tokens, |sum_t F_t| / sum_t |F_t| (1: the same vector at every
              token, a drift; near 0: no common direction), of F and of its part tangent to the state, F - (F.h) h / |h|^2
              (the LayerNorm projection after each layer removes the radial part)
  perplexity  on the same tokens, as a check that the checkpoint loaded
Writes OUT_DIR/pm_depth_readout.json."""
import json, math, sys
from pathlib import Path
import numpy as np
import torch

OUT = Path(sys.argv[1]); OPTS = dict(a.split('=', 1) for a in sys.argv[2:])
FOLDER = OPTS['folder']; CKPTS = OPTS['ckpts'].split(','); NB_ = int(OPTS.get('batches', 1))
torch.set_num_threads(int(OPTS.get('threads', 6))); OUT.mkdir(parents=True, exist_ok=True)
sys.argv = [sys.argv[0], str(OUT / 'harness')]
sys.path.insert(0, str(Path(__file__).parent))
import code_arm                                                                     # noqa: E402

res = {}
for ck in CKPTS:
    model, g, _ = code_arm.build(FOLDER, OUT, ck, code_val='_code_' in FOLDER)
    model.to('cpu'); model.eval(); model.cfg.use_layer_checkpoint = False
    L, K = model.pm_depth.shape
    with torch.no_grad():
        A = torch.stack([model.pm_effective_depth(l) for l in range(L)]).numpy()   # (L, K)
        lam = torch.sigmoid(model.pm_logit_lambda.float()); hl = (-math.log(2) / torch.log(lam)).numpy()
        k2d = (model.pm_log_kappa2.float().exp() * model.cfg.d).numpy(); mun = model.pm_mu.float().norm(dim=-1).numpy()
    rec = {l: {'h': [], 'E': [], 'reach': [], 'F': [], 'Fsum': 0.0, 'Ftsum': 0.0, 'Fnorm': 0.0, 'Ftnorm': 0.0} for l in range(L)}
    orig = model.poisson_mode_quadratic
    def quad(h, layer_idx, top=None):
        out = orig(h, layer_idx, top=top)
        with torch.no_grad():
            E, _ = model.poisson_mode_occupation(h)
            r = rec[int(layer_idx)]
            r['h'].append(h.float().norm(dim=-1).flatten()); r['E'].append(E.mean().reshape(1))
            r['reach'].append((E.amax(-1) > 0.01).float().flatten()); r['F'].append(out[0].norm(dim=-1).flatten())
            F, hf = out[0].reshape(-1, out[0].shape[-1]), h.float().reshape(-1, h.shape[-1])
            Ft = F - (F * hf).sum(-1, keepdim=True) / (hf * hf).sum(-1, keepdim=True).clamp_min(1e-12) * hf
            r['Fsum'] = r['Fsum'] + F.sum(0); r['Ftsum'] = r['Ftsum'] + Ft.sum(0)
            r['Fnorm'] += float(F.norm(dim=-1).sum()); r['Ftnorm'] += float(Ft.norm(dim=-1).sum())
        return out
    model.poisson_mode_quadratic = quad
    rng = np.random.default_rng(20261009); nll, share = [], []
    for _ in range(NB_):
        xb, yb = g['get_batch'](g['val_ids'], 4, 512, rng)
        with torch.enable_grad():
            lo = model(torch.from_numpy(xb))[0].detach()
        nll.append(torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), torch.from_numpy(yb).reshape(-1)).item())
        share.append(model.pm_share.detach().float().numpy().copy())
    model.poisson_mode_quadratic = orig
    share = np.mean(share, 0); R = {'ppl': float(np.exp(np.mean(nll))), 'L': int(L), 'K': int(K),
                                    'halflife': [float(np.quantile(hl, q)) for q in (0.05, 0.5, 0.95)],
                                    'kappa2_d': [float(np.quantile(k2d, q)) for q in (0.05, 0.5, 0.95)],
                                    'mu_norm_median': float(np.median(mun)), 'layers': []}
    print(f'\n== {ck}\n   perplexity {R["ppl"]:.2f} on {NB_} x 4 x 512 tokens;  half-life p05/p50/p95 '
          + '/'.join(f'{v:.1f}' for v in R['halflife']) + ' tokens;  kappa^2 d ' + '/'.join(f'{v:.2f}' for v in R['kappa2_d'])
          + f';  median |mu| {R["mu_norm_median"]:.1f}')
    print('   layer  depth mean  max|a|  active  median|h|  mean overlap  tokens reached  median|F_w|  pm_share  coherence  tangent')
    for l in range(L):
        r = rec[l]; a = A[l]; amax = float(np.abs(a).max())
        row = dict(depth=a.tolist(), depth_mean=float(a.mean()), depth_absmax=amax,
                   active=int((np.abs(a) >= 0.1 * amax).sum()) if amax > 0 else 0,
                   h_median=float(torch.cat(r['h']).median()), overlap_mean=float(torch.cat(r['E']).mean()),
                   reached=float(torch.cat(r['reach']).mean()), F_median=float(torch.cat(r['F']).median()), pm_share=float(share[l]),
                   coherence=float(r['Fsum'].norm()) / max(r['Fnorm'], 1e-12),
                   coherence_tangent=float(r['Ftsum'].norm()) / max(r['Ftnorm'], 1e-12))
        R['layers'].append(row)
        print(f'   {l:5d}  {row["depth_mean"]:+10.3f}  {amax:6.3f}  {row["active"]:3d}/{K:<3d} {row["h_median"]:9.1f}  '
              f'{row["overlap_mean"]:12.3f}  {100 * row["reached"]:13.1f}%  {row["F_median"]:11.3f}  {row["pm_share"]:8.3f}  '
              f'{row["coherence"]:9.3f}  {row["coherence_tangent"]:7.3f}')
    res[ck] = R
    del model, g
(OUT / 'pm_depth_readout.json').write_text(json.dumps(res, indent=1)); print('wrote', OUT / 'pm_depth_readout.json')
