"""CPU check of cfc_baoab._gram_svd_desc, the retry inside _gram_eigh when the batched SVD raises.

Two parts:

A. **The failing input.** ``dump=PATH`` names a ``*_gram_failure.pt`` written by no_layernorm_finetune.py ``diag=1``
   (the ``G`` of the layer whose Gram SVD raised).  The as-coded SVD must raise on it, the patched ``_gram_eigh`` must
   return, and its operator ``U diag(S^2) U^T`` must match ``G G^T`` formed in float64, element by element.

B. **Bit-identity where the SVD converges.** On a trained checkpoint, the logits and, on one window, the gradients of
   every parameter with the patched module and with the pre-change solve (``torch.linalg.svd(M)`` without the retry)
   must be equal bit for bit, and the retry counter must stay at zero.

Usage (run from this folder):

    python3 gram_fallback_check.py OUT FOLDER [ckpt=...] [windows=4] [dump=PATH]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
sys.path.insert(0, str(DBG.parent))
import eigensolve_routes as ER                     # noqa: E402  (build)


def part_a(CB, path):
    d = torch.load(path)
    Gd = d['Gd']
    flat = Gd.reshape(-1, *Gd.shape[-2:])
    P = flat.shape[-1]
    M = flat.transpose(-1, -2) @ flat
    M = (0.5 * (M + M.transpose(-1, -2))).double()
    scale = M.diagonal(dim1=-2, dim2=-1).amax(-1).clamp(min=1e-300)
    M = M + torch.diag_embed(scale.unsqueeze(-1) * torch.arange(P, dtype=M.dtype) * (1e-12 / P))
    try:
        torch.linalg.svd(M)
        raised = False
    except torch.linalg.LinAlgError:
        raised = True
    before = dict(CB.GRAM_SVD_FALLBACKS)
    U, S = CB._gram_eigh(flat)
    after = dict(CB.GRAM_SVD_FALLBACKS)
    L_hat = (U.double() * S.double().unsqueeze(-2) ** 2) @ U.double().transpose(-1, -2)
    L = flat.double() @ flat.double().transpose(-1, -2)
    rel = ((L_hat - L).abs().amax((-1, -2)) / L.abs().amax((-1, -2)).clamp_min(1e-300))
    return {'dump': str(path), 'layer': d.get('layer'), 'elements': int(flat.shape[0]),
            'as_coded_svd_raised': raised,
            'retries': {k: after[k] - before[k] for k in after},
            'finite': bool(torch.isfinite(U).all() and torch.isfinite(S).all()),
            'operator_rel_err_max': float(rel.max()), 'operator_rel_err_median': float(rel.median()),
            'worst_element': int(rel.argmax())}


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    W = int(opts.get('windows', 4))
    torch.set_num_threads(int(os.environ.get('THREADS', '2')))
    out_dir.mkdir(parents=True, exist_ok=True)
    model, g, ckpt = ER.build(out_dir, folder, opts.get('ckpt'))
    CB = sys.modules['cfc_baoab']
    res = {'cfc_baoab': CB.__file__, 'ckpt': str(ckpt)}
    if 'dump' in opts:
        res['A'] = part_a(CB, opts['dump'])
        print('A', json.dumps(res['A']), flush=True)

    cfg, d = model.cfg, model.cfg.d
    rng = np.random.default_rng(20261209)
    xb, yb = g['get_batch'](g['val_ids'], W, 512, rng)
    X, Y = torch.from_numpy(xb), torch.from_numpy(yb)
    patched = CB._gram_svd_desc

    def pre_change(M, scale):                     # the solve as it was before the retry
        U, S, _ = torch.linalg.svd(M)
        return U, S

    def logits(x):
        h0 = model._embed(x)
        h, _ = model._stack_forward(h0, x, return_trajectory=False)
        return model.compute_logits(F.layer_norm(h, (d,), eps=cfg.ln_eps))

    def run(fn):
        CB._gram_svd_desc = fn
        model.eval()
        with torch.no_grad():
            lg = torch.cat([logits(X[i:i + 1]) for i in range(W)])
        model.train()
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits(X[:1]).reshape(-1, lg.shape[-1]), Y[:1].reshape(-1))
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        CB._gram_svd_desc = patched
        return lg, grads

    c0 = dict(CB.GRAM_SVD_FALLBACKS)
    lg_p, gr_p = run(patched)
    lg_o, gr_o = run(pre_change)
    lg_p2, gr_p2 = run(patched)
    c1 = dict(CB.GRAM_SVD_FALLBACKS)
    res['B'] = {
        'windows': W,
        'logits_equal_patched_vs_pre_change': bool(torch.equal(lg_p, lg_o)),
        'logits_equal_patched_rerun': bool(torch.equal(lg_p, lg_p2)),
        'grads_compared': len(gr_p),
        'grads_equal_patched_vs_pre_change': all(torch.equal(gr_p[n], gr_o[n]) for n in gr_p) and gr_p.keys() == gr_o.keys(),
        'grads_equal_patched_rerun': all(torch.equal(gr_p[n], gr_p2[n]) for n in gr_p),
        'retries_during_B': {k: c1[k] - c0[k] for k in c1},
        'nll': float(F.cross_entropy(lg_p.reshape(-1, lg_p.shape[-1]), Y.reshape(-1))),
    }
    print('B', json.dumps(res['B']), flush=True)
    (out_dir / f"gram_fallback_check_{opts.get('name', 'run')}.json").write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
