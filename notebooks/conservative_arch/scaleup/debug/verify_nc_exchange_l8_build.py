"""Build check for the conservative attention arm at eight layers (2026-12-29): SR2-NP-NC-XF-L8.

SR2-NP-NC-XF is SR2-NP without the content term in its context channels (XI_CONTENT_ROUTE = False) and with
G3''s exchange field in the empty pair slot (debug/verify_nc_exchange_build.py). This arm is the same model at
LADDER_L = 8: eight layers at step 1 in place of two at step 4, the total integration time held at 8. The field's
four maps and per-head scales are shared by the layers, as the context channels' query and key maps are in
SR2-NP-L8. Design: companion_notes/pair_force_without_content/08_Conservative_Attention_at_Eight_Layers.md.

Builds three models through the ladder notebook's own Cells 0-5b at fresh initialisation, all at eight layers:
SR2-NP-L8 (the trained model the arm is read against), SR2-NP-NC-L8 (it without the content term, the arm
without its field) and the arm. Reports:
  1. the tags and the Cell 5b banner lines; the parameter counts: SR2-NP-L8's must be its trained count,
     76,594,057, the model without the content term 184,320 fewer (2 x 384 x 5 x 48), the arm 589,832 more than
     that (the field: 4 x 384 x 384 + 8)
  2. the starting weights the arm shares with each of the two: identical or not
  3. eval and train losses on the same batch, all finite, and their differences
  4. the field acts from step 0: the loss changes when its readout is zeroed
  5. the field's force is minus the gradient of its potential at frozen routing
  6. causality, in eval and in training mode: tokens at positions 256 and later replaced, logits before 256
     unchanged
  7. CPU time of one forward and backward (the ratio to SR2-NP-L8 is a first estimate of the GPU step's)
  8. the memory autograd keeps for the backward without layer recompute (parameters left out), at 2 x 512 and
     scaled to 16 sequences
  9. one real layer step's gradient into earlier tokens, at each of the eight layers, which must stay > 0
 10. layer recompute (LAYER_CHECKPOINT = True, needed on a 40 GB card): the arm's train loss and every
     parameter's gradient with the recompute against without it, on the same weights and batch

Usage: python3 verify_nc_exchange_l8_build.py OUT_DIR
"""
import sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gradcheck_vphi_xi_paths as G
from verify_vphi_xi_grad_path import step_source_grad
from verify_xinc_build import SR2NP, NOPHI, NC, QK, build, losses
from verify_nc_exchange_build import XF, FIELD
from verify_topk64_build import saved_bytes

L8 = [('LADDER_L         = 2 ', 'LADDER_L         = 8 ')]
ARMS = {'SR2-NP-L8': SR2NP + NOPHI + L8,
        'SR2-NP-NC-L8': SR2NP + NOPHI + NC + L8,
        'SR2-NP-NC-XF-L8': SR2NP + NOPHI + NC + XF + L8}
SR2NP_L8_PARAMS = 76_594_057        # the trained SR2-NP-L8, EXPERIMENTS.md


def logits(m, x, train=False):
    m.train(train)
    torch.manual_seed(7)
    with torch.enable_grad():
        return m(x)[0].detach()


def train_grads(m, x, y):
    m.train(); m.zero_grad(set_to_none=True); torch.manual_seed(7)
    _, l = m(x, y)
    l.backward()
    return l.item(), {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}


if __name__ == '__main__':
    torch.set_num_threads(8)
    val = np.load(G.VAL)
    rng = np.random.default_rng(20261229)
    starts = rng.integers(0, len(val) - 513, size=2)
    x = torch.from_numpy(np.stack([val[s:s + 512] for s in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([val[s + 1:s + 513] for s in starts]).astype(np.int64))
    x2 = x.clone(); x2[:, 256:] = torch.from_numpy(rng.integers(0, 50257, size=(2, 256)))
    ce = lambda z: torch.nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]).float(), y.reshape(-1)).item()
    lines, res = [], {}
    for name, repl in ARMS.items():
        m, tag, banner = build(repl)
        assert m.cfg.L == 8 and float(m.cfg.dt) == 1.0 and 'L8probe' in tag, (m.cfg.L, m.cfg.dt, tag)
        assert not m.cfg.use_layer_checkpoint and getattr(m, 'V_phi', None) is None
        nc = '-NC' in name
        assert (m.xi_module.W_q is None) == nc and ('xinc' in tag) == nc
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
                 f'   L {m.cfg.L}, step {float(m.cfg.dt)}; params {r["params"]:,}   eval loss {r["l"]:.4f}   '
                 f'train loss {r["l_tr"]:.4f}   forward+backward {r["t"]:.2f} s (median of 3, CPU, 2 x 512)',
                 f'   saved for the backward, no layer recompute (2 x 512): {sv / 2**30:.2f} GiB; x 8 for 16 '
                 f'sequences: {8 * sv / 2**30:.1f} GiB']
        block += [f'   layer {i} step: grad -> earlier tokens {e:.4e}   -> own token {s_:.4e}'
                  for i, (e, s_) in enumerate(src)]
        if name.endswith('-XF-L8'):
            f = m.relax_field
            block.append(f'   exchange field: {type(f).__name__}, heads {f.H}, key and value width {f.d_k}/{f.d_v}, '
                         f'route from {f.route_from}, qk_norm {f.qk_norm}, grad path {m.cfg.relax_grad_path}, '
                         f'gate {m.cfg.relax_gate}, lambda {m.relax_lambda.tolist()}')
            assert f.H == 8 and f.qk_norm and f.route_from == 'h' and m.cfg.relax_grad_path == 'live'
            assert m.relax_lambda.numel() == 8 and bool((m.relax_lambda == 1).all())
            # 4. the field acts from step 0
            le = logits(m, x)
            w = f.W_uq.weight.detach().clone()
            with torch.no_grad():
                f.W_uq.weight.zero_()
            le0 = logits(m, x)
            with torch.no_grad():
                f.W_uq.weight.copy_(w)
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
            # 6. causality, eval and training mode
            for mode in (False, True):
                a_, b_ = logits(m, x, train=mode), logits(m, x2, train=mode)
                d_before = float((b_[:, :256] - a_[:, :256]).abs().max())
                d_after = float((b_[:, 256:] - a_[:, 256:]).abs().max())
                block.append(f'   {"training" if mode else "eval"} mode, tokens from 256 on replaced: max |d logit| '
                             f'before 256 {d_before:.2e}, from 256 on {d_after:.2e}')
                assert d_before < 1e-5 and d_after > 0, (mode, d_before)
            # 10. layer recompute against none, same weights and batch
            l_a, g_a = train_grads(m, x, y)
            m.cfg.use_layer_checkpoint = True
            t0 = time.perf_counter(); l_b, g_b = train_grads(m, x, y); t_ck = time.perf_counter() - t0
            m.cfg.use_layer_checkpoint = False
            assert set(g_a) == set(g_b)
            worst = max(((float((g_b[k] - g_a[k]).abs().max()) / (float(g_a[k].abs().max()) + 1e-30), k) for k in g_a))
            gn_a = float(torch.sqrt(sum((g.float() ** 2).sum() for g in g_a.values())))
            gn_d = float(torch.sqrt(sum(((g_b[k] - g_a[k]).float() ** 2).sum() for k in g_a)))
            block.append(f'   layer recompute on against off: train loss {l_b:.6f} against {l_a:.6f} '
                         f'(difference {l_b - l_a:+.1e}); gradient, {len(g_a)} tensors: norm of the difference over '
                         f'the norm {gn_d / gn_a:.2e}, largest per-tensor max difference over max {worst[0]:.2e} '
                         f'({worst[1]}); forward+backward with recompute {t_ck:.2f} s')
            assert abs(l_b - l_a) < 1e-5 and gn_d / gn_a < 1e-4, (l_b - l_a, gn_d / gn_a)
            r['ck'] = t_ck
            del g_a, g_b
        lines += block
        print('\n'.join(block), flush=True)
        del m
    a, c, b = res['SR2-NP-L8'], res['SR2-NP-NC-L8'], res['SR2-NP-NC-XF-L8']
    assert a['params'] == SR2NP_L8_PARAMS, a['params']
    assert a['params'] - c['params'] == QK and b['params'] - c['params'] == FIELD, (a['params'], c['params'], b['params'])

    def differing(u, v):
        shared = [k for k in u['sd'] if k in v['sd']]
        return shared, [k for k in shared if u['sd'][k].shape != v['sd'][k].shape or not torch.equal(u['sd'][k], v['sd'][k])]
    sh_c, df_c = differing(c, b)
    sh_a, df_a = differing(a, b)
    only_b = [k for k in b['sd'] if k not in c['sd']]
    lines += ['',
              f'tags: SR2-NP-L8       {a["tag"]}',
              f'      SR2-NP-NC-L8    {c["tag"]}',
              f'      SR2-NP-NC-XF-L8 {b["tag"]}',
              f'parameters: SR2-NP-L8 {a["params"]:,} (trained count {SR2NP_L8_PARAMS:,}); without the content term '
              f'{c["params"]:,} ({QK:,} fewer); the arm {b["params"]:,} ({FIELD:,} more: the field)',
              f'state entries only in the arm, against SR2-NP-NC-L8: {only_b}',
              f'shared starting tensors that differ: {len(df_c)} of {len(sh_c)} against SR2-NP-NC-L8; '
              f'{len(df_a)} of {len(sh_a)} against SR2-NP-L8' + (f' ({df_a[:6]} ...)' if df_a else ''),
              f'eval loss at the starting weights: SR2-NP-L8 {a["l"]:.4f}, SR2-NP-NC-L8 {c["l"]:.4f}, the arm '
              f'{b["l"]:.4f} (the arm less SR2-NP-L8 {b["l"] - a["l"]:+.2e})',
              f'forward+backward time: the arm over SR2-NP-L8 {b["t"] / a["t"]:.2f}, over SR2-NP-NC-L8 '
              f'{b["t"] / c["t"]:.2f}; the arm with layer recompute over without {b["ck"] / b["t"]:.2f}',
              f'saved for the backward, no layer recompute, 16 sequences: SR2-NP-L8 {8 * a["sv"] / 2**30:.1f} GiB, '
              f'the arm {8 * b["sv"] / 2**30:.1f} GiB ({8 * (b["sv"] - a["sv"]) / 2**30:+.2f} GiB, ratio '
              f'{b["sv"] / a["sv"]:.3f}; per layer {(b["sv"] - c["sv"]) / 2**30:+.3f} GiB against SR2-NP-NC-L8)']
    print('\n'.join(lines[-10:]))
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    (out / 'verify_nc_exchange_l8_build_output.txt').write_text('\n'.join(lines) + '\n')
