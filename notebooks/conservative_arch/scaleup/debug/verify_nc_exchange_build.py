"""Build check for the conservative attention arm of the no-content series (2026-12-28): SR2-NP-NC with G3''s
exchange field in the pair slot: SR2-NP-NC-XF.

SR2-NP-NC is SR2 with no content term in the context channels (XI_CONTENT_ROUTE = False) and no pair force
(PAIR_POTENTIAL = 'none'). The arm adds the conservative exchange field exactly as G3' and XRB-F trained it:
LADDER_MECHANISM = 'attention_potential' (the xi-routed conservative attention class, routing from the token
states), RELAX_GRAD_PATH = 'live' (the same force, written out so the loss reaches the routing and the sources),
RELAX_ATTN_QK_NORM = True (cosine scores, a learned per-head scale capped at 100), RELAX_FIELD_CLIP = 0.3 (the
field's own gradient-clip group); 8 heads of key and value width 48, gate fixed at 1, the notebook's defaults.
Design: companion_notes/pair_force_without_content/03_Conservative_Attention_Arm.md.

Builds both through the ladder notebook's own Cells 0-5b at fresh initialisation and reports:
  1. the tags and the Cell 5b banner lines; the parameter count, which must exceed the twin's by the field's
     four maps and per-head scales (4 x 384 x 384 + 8 = 589,832)
  2. the starting weights the two arms share: identical or not (the field's draws may shift the seed's stream)
  3. eval and train losses on the same batch, all finite, and their difference
  4. the field acts from step 0: the loss changes when its readout is zeroed
  5. the field's force is minus the gradient of its potential at frozen routing: force_live against
     -autograd.grad(potential(h, h.detach(), route.detach())), relative error
  6. causality: tokens at positions 256 and later replaced, eval logits before 256 unchanged
  7. CPU time of one forward and backward (the ratio is a first estimate of the GPU step's)
  8. the memory autograd keeps for the backward (parameters left out), at 2 x 512 and scaled to 16 sequences
  9. one real layer step's gradient into earlier tokens, which must stay > 0

Usage: python3 verify_nc_exchange_build.py OUT_DIR
"""
import sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gradcheck_vphi_xi_paths as G
from verify_vphi_xi_grad_path import step_source_grad
from verify_xinc_build import SR2NP, NOPHI, NC, build, losses
from verify_topk64_build import saved_bytes

XF = [("LADDER_MECHANISM = 'none'", "LADDER_MECHANISM = 'attention_potential'"),
      ("RELAX_GRAD_PATH        = 'default'", "RELAX_GRAD_PATH        = 'live'"),
      ("RELAX_ATTN_QK_NORM          = False", "RELAX_ATTN_QK_NORM          = True"),
      ("RELAX_FIELD_CLIP            = None", "RELAX_FIELD_CLIP            = 0.3")]
ARMS = {'SR2-NP-NC': SR2NP + NOPHI + NC, 'SR2-NP-NC-XF': SR2NP + NOPHI + NC + XF}
FIELD = 4 * 384 * 384 + 8


def eval_logits(m, x):
    m.eval()
    with torch.enable_grad():
        return m(x)[0].detach()


if __name__ == '__main__':
    torch.set_num_threads(8)
    val = np.load(G.VAL)
    rng = np.random.default_rng(20261228)
    starts = rng.integers(0, len(val) - 513, size=2)
    x = torch.from_numpy(np.stack([val[s:s + 512] for s in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([val[s + 1:s + 513] for s in starts]).astype(np.int64))
    lines, res = [], {}
    for name, repl in ARMS.items():
        m, tag, banner = build(repl)
        assert m.xi_module.W_q is None and 'xinc' in tag and getattr(m, 'V_phi', None) is None
        l, l_tr = losses(m, x, y)
        l_tr.backward()
        assert torch.isfinite(l) and torch.isfinite(l_tr)
        ts = []
        for _ in range(3):
            m.zero_grad(set_to_none=True); torch.manual_seed(7)
            t0 = time.perf_counter(); _, l2 = m(x, y); l2.backward(); ts.append(time.perf_counter() - t0)
        sv = saved_bytes(m, x, y)
        src = [step_source_grad(m, x, l_) for l_ in range(m.cfg.L)]
        assert all(e > 0 for e, _ in src)
        r = res[name] = dict(tag=tag, params=m.num_params(), l=l.item(), l_tr=l_tr.item(), t=float(np.median(ts)),
                             sv=sv, sd={k: v.detach().clone() for k, v in m.state_dict().items()})
        block = [f'== {name}', f'   tag {tag}', *[f'   5b: {b}' for b in banner],
                 f'   params {r["params"]:,}   eval loss {r["l"]:.4f}   train loss {r["l_tr"]:.4f}   '
                 f'forward+backward {r["t"]:.2f} s (median of 3, CPU, 2 x 512)',
                 f'   saved for the backward (2 x 512): {sv / 2**30:.2f} GiB; x 8 for 16 sequences: '
                 f'{8 * sv / 2**30:.1f} GiB']
        block += [f'   layer {i} step: grad -> earlier tokens {e:.4e}   -> own token {s_:.4e}'
                  for i, (e, s_) in enumerate(src)]
        if name.endswith('-XF'):
            f = m.relax_field
            block.append(f'   exchange field: {type(f).__name__}, heads {f.H}, key and value width {f.d_k}/{f.d_v}, '
                         f'route from {f.route_from}, qk_norm {f.qk_norm}, grad path {m.cfg.relax_grad_path}, '
                         f'gate {m.cfg.relax_gate}, lambda {m.relax_lambda.tolist()}')
            assert f.H == 8 and f.qk_norm and f.route_from == 'h' and m.cfg.relax_grad_path == 'live'
            # 4. the field acts from step 0
            le = eval_logits(m, x)
            w = f.W_uq.weight.detach().clone()
            with torch.no_grad():
                f.W_uq.weight.zero_()
            le0 = eval_logits(m, x)
            with torch.no_grad():
                f.W_uq.weight.copy_(w)
            ce = lambda z: torch.nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]).float(), y.reshape(-1)).item()
            block.append(f'   readout zeroed: eval loss {ce(le0):.4f} against {ce(le):.4f} (field on); '
                         f'max |d logit| {float((le - le0).abs().max()):.3e}')
            assert float((le - le0).abs().max()) > 0
            # 5. force = -grad of the potential at frozen routing
            torch.manual_seed(3)
            h = torch.randn(2, 64, 384, dtype=torch.float32)
            causal = torch.tril(torch.ones(64, 64, dtype=torch.bool), diagonal=-1)
            hq = h.clone().requires_grad_(True)
            U = f.potential(hq, h.detach(), h.detach(), causal)
            g_ref = -torch.autograd.grad(U, hq)[0]
            g_live = f.force_live(h, h.detach(), causal)
            rel = float((g_live - g_ref).norm() / g_ref.norm())
            block.append(f'   force_live against -grad of the potential at frozen routing (2 x 64, random states): '
                         f'relative error {rel:.2e}')
            assert rel < 1e-5, rel
            # 6. causality
            x2 = x.clone(); x2[:, 256:] = torch.from_numpy(rng.integers(0, 50257, size=(2, 256)))
            le2 = eval_logits(m, x2)
            d_before = float((le2[:, :256] - le[:, :256]).abs().max())
            d_after = float((le2[:, 256:] - le[:, 256:]).abs().max())
            block.append(f'   tokens from 256 on replaced: max |d logit| before 256 {d_before:.2e}, from 256 on '
                         f'{d_after:.2e}')
            assert d_before < 1e-5 and d_after > 0
        lines += block
        print('\n'.join(block), flush=True)
        del m
    a, b = res['SR2-NP-NC'], res['SR2-NP-NC-XF']
    dp = b['params'] - a['params']
    assert dp == FIELD, dp
    shared = [k for k in a['sd'] if k in b['sd']]
    diff = [k for k in shared if a['sd'][k].shape != b['sd'][k].shape or not torch.equal(a['sd'][k], b['sd'][k])]
    only_b = [k for k in b['sd'] if k not in a['sd']]
    lines += ['',
              f'tags: twin {a["tag"]}',
              f'      arm  {b["tag"]}',
              f'parameters: the arm less the twin = {dp:,} (the field: 4 x 384 x 384 + 8 = {FIELD:,})',
              f'state entries only in the arm: {only_b}',
              f'shared starting tensors that differ: {len(diff)} of {len(shared)}' + (f' ({diff[:6]} ...)' if diff else ''),
              f'loss, the arm less the twin, at their own starting weights: eval {b["l"] - a["l"]:+.2e}   '
              f'train {b["l_tr"] - a["l_tr"]:+.2e}',
              f'forward+backward time, the arm over the twin: {b["t"] / a["t"]:.2f}',
              f'saved for the backward, the arm less the twin, 16 sequences: {8 * (b["sv"] - a["sv"]) / 2**30:+.2f} GiB']
    print('\n'.join(lines[-9:]))
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    (out / 'verify_nc_exchange_build_output.txt').write_text('\n'.join(lines) + '\n')
