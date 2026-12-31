"""Build check for SR2-NP-XF-L8 (2026-12-31): SR2-NP-L8 with the exchange field, both content reads at eight layers.

SR2-NP-NC-XF-L8 has moving-average context channels and the exchange field (debug/verify_nc_exchange_l8_build.py).
This arm is that model with the content term of the channels switched back on (XI_CONTENT_ROUTE = True), or
equally SR2-NP-L8 with the field added: the one-switch test of whether the moving-average channels are what
SR2-NP-NC-XF-L8 lacks. Design: companion_notes/pair_force_without_content/12_Testing_the_Cause_of_the_Eight_Layer_Gap.md.

Builds the arm through the ladder notebook's own Cells 0-5b at fresh initialisation and reports:
  1. the tag and the Cell 5b banner lines; the parameter count, which must be SR2-NP-L8's trained count plus the
     field (76,594,057 + 589,832)
  2. the content term is present (query and key maps of the channels) and the field is the trained arm's
  3. eval and train losses on one batch, finite
  4. the field acts from step 0: the logits change when its readout is zeroed
  5. causality, in eval and in training mode
  6. CPU time of one forward and backward, and the memory autograd keeps for the backward without layer
     recompute, at 2 x 512 and scaled to 16 sequences
  7. layer recompute (LAYER_CHECKPOINT = True, needed on a 40 GB card): train loss and every parameter's gradient
     with the recompute against without it, on the same weights and batch

Usage: python3 verify_np_exchange_l8_build.py OUT_DIR
"""
import sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gradcheck_vphi_xi_paths as G
from verify_xinc_build import SR2NP, NOPHI, build, losses
from verify_nc_exchange_build import XF, FIELD
from verify_nc_exchange_l8_build import L8, SR2NP_L8_PARAMS, logits, train_grads
from verify_topk64_build import saved_bytes

NAME = 'SR2-NP-XF-L8'

if __name__ == '__main__':
    torch.set_num_threads(8)
    val = np.load(G.VAL)
    rng = np.random.default_rng(20261229)          # the batch of verify_nc_exchange_l8_build.py
    starts = rng.integers(0, len(val) - 513, size=2)
    x = torch.from_numpy(np.stack([val[s:s + 512] for s in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([val[s + 1:s + 513] for s in starts]).astype(np.int64))
    x2 = x.clone(); x2[:, 256:] = torch.from_numpy(rng.integers(0, 50257, size=(2, 256)))
    ce = lambda z: torch.nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]).float(), y.reshape(-1)).item()

    m, tag, banner = build(SR2NP + NOPHI + XF + L8)
    assert m.cfg.L == 8 and float(m.cfg.dt) == 1.0 and 'L8probe' in tag, (m.cfg.L, m.cfg.dt, tag)
    assert not m.cfg.use_layer_checkpoint and getattr(m, 'V_phi', None) is None
    assert m.xi_module.W_q is not None and 'xinc' not in tag and tag.endswith('attnpot'), tag
    n = m.num_params()
    assert n == SR2NP_L8_PARAMS + FIELD, n
    f = m.relax_field
    assert f.H == 8 and f.qk_norm and f.route_from == 'h' and m.cfg.relax_grad_path == 'live'
    assert m.relax_lambda.numel() == 8 and bool((m.relax_lambda == 1).all())
    l, l_tr = losses(m, x, y)
    l_tr.backward()
    assert torch.isfinite(l) and torch.isfinite(l_tr)
    ts = []
    for _ in range(3):
        m.zero_grad(set_to_none=True); torch.manual_seed(7)
        t0 = time.perf_counter(); _, l2 = m(x, y); l2.backward(); ts.append(time.perf_counter() - t0)
    t = float(np.median(ts))
    sv = saved_bytes(m, x, y)
    lines = [f'== {NAME}', f'   tag {tag}', *[f'   5b: {b}' for b in banner],
             f'   L {m.cfg.L}, step {float(m.cfg.dt)}; params {n:,} (SR2-NP-L8 {SR2NP_L8_PARAMS:,} + the field {FIELD:,})',
             f'   eval loss {l.item():.4f}   train loss {l_tr.item():.4f}   forward+backward {t:.2f} s '
             f'(median of 3, CPU, 2 x 512)',
             f'   saved for the backward, no layer recompute (2 x 512): {sv / 2**30:.2f} GiB; x 8 for 16 sequences: '
             f'{8 * sv / 2**30:.1f} GiB',
             f'   channels: content term on (W_q {tuple(m.xi_module.W_q.weight.shape)}, max |W_q| '
             f'{float(m.xi_module.W_q.weight.abs().max()):.1e} at the start)',
             f'   exchange field: {type(f).__name__}, heads {f.H}, key and value width {f.d_k}/{f.d_v}, route from '
             f'{f.route_from}, qk_norm {f.qk_norm}, grad path {m.cfg.relax_grad_path}, gate {m.cfg.relax_gate}, '
             f'lambda {m.relax_lambda.tolist()}']
    # 4. the field acts from step 0
    le = logits(m, x)
    w = f.W_uq.weight.detach().clone()
    with torch.no_grad():
        f.W_uq.weight.zero_()
    le0 = logits(m, x)
    with torch.no_grad():
        f.W_uq.weight.copy_(w)
    lines.append(f'   readout zeroed: eval loss {ce(le0):.4f} against {ce(le):.4f} (field on); max |d logit| '
                 f'{float((le - le0).abs().max()):.3e}')
    assert float((le - le0).abs().max()) > 0
    # 5. causality, eval and training mode
    for mode in (False, True):
        a_, b_ = logits(m, x, train=mode), logits(m, x2, train=mode)
        d_before = float((b_[:, :256] - a_[:, :256]).abs().max())
        d_after = float((b_[:, 256:] - a_[:, 256:]).abs().max())
        lines.append(f'   {"training" if mode else "eval"} mode, tokens from 256 on replaced: max |d logit| before 256 '
                     f'{d_before:.2e}, from 256 on {d_after:.2e}')
        assert d_before < 1e-5 and d_after > 0, (mode, d_before)
    # 7. layer recompute against none
    l_a, g_a = train_grads(m, x, y)
    m.cfg.use_layer_checkpoint = True
    t0 = time.perf_counter(); l_b, g_b = train_grads(m, x, y); t_ck = time.perf_counter() - t0
    m.cfg.use_layer_checkpoint = False
    assert set(g_a) == set(g_b)
    gn_a = float(torch.sqrt(sum((g.float() ** 2).sum() for g in g_a.values())))
    gn_d = float(torch.sqrt(sum(((g_b[k] - g_a[k]).float() ** 2).sum() for k in g_a)))
    lines.append(f'   layer recompute on against off: train loss {l_b:.6f} against {l_a:.6f} (difference '
                 f'{l_b - l_a:+.1e}); gradient, {len(g_a)} tensors: norm of the difference over the norm '
                 f'{gn_d / gn_a:.2e}; forward+backward with recompute {t_ck:.2f} s ({t_ck / t:.2f} of without)')
    assert abs(l_b - l_a) < 1e-5 and gn_d / gn_a < 1e-4, (l_b - l_a, gn_d / gn_a)
    print('\n'.join(lines))
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    (out / 'verify_np_exchange_l8_build_output.txt').write_text('\n'.join(lines) + '\n')
