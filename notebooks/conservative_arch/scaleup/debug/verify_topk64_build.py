"""Build check for SR2-NC-PFK64 (2026-12-28): SR2-NC with the router keeping 64 earlier tokens instead of 16.

SR2-NC is SR2 with no content term in the context channels (XI_CONTENT_ROUTE = False); SR2-NC-PFK64 changes one
more line, TOP_K = 64. Both are built with VPHI_FORCE_CHECKPOINT = True, the memory switch SR2-NC runs with on a
40 GB card (the pair force recomputed in the backward; same arithmetic, not in the tag). Design:
companion_notes/pair_force_without_content/01_Design_and_Calls.md.

Builds both through the ladder notebook's own Cells 0-5b at fresh initialisation and reports:

  1. the tag (topk64 in place of topk16) and the parameter count, which must be equal: K sets how many sources
     the router keeps, not any parameter's shape
  2. the starting weights, which must be identical (same seed, same shapes, same order of construction), so the
     two arms differ only in K from step 0
  3. the number of sources the router keeps, read from the selection itself at every call: 64 and 16, capped at
     T - 1 by the model
  4. eval and train losses on the same batch, all finite, and their difference (the launch check's tolerance)
  5. CPU time of one forward and backward (the ratio is a first estimate of the GPU step's)
  6. the memory autograd keeps for the backward, from saved-tensor hooks (parameters left out, storages counted
     once), with the pair-force checkpoint on and off, at 2 x 512 and scaled to the run's micro-batch of 16
  7. one real layer step's gradient into earlier tokens, which must stay > 0

Usage: python3 verify_topk64_build.py OUT_DIR
"""
import sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gradcheck_vphi_xi_paths as G
from verify_vphi_xi_grad_path import step_source_grad
from verify_xinc_build import SR2, NC, build, losses

VFC = [('VPHI_FORCE_CHECKPOINT = False', 'VPHI_FORCE_CHECKPOINT = True')]
K64 = [('TOP_K           = 16', 'TOP_K           = 64')]
ARMS = {'SR2-NC': SR2 + NC + VFC, 'SR2-NC-PFK64': SR2 + NC + VFC + K64}


def watch_k(m):
    """Record the number of sources the router keeps at every call."""
    seen, f = [], m._sparse_topk_indices

    def wrapped(*a, **kw):
        out = f(*a, **kw)              # (idx, m_g) or, for the closed-form force, (idx, m_g, y)
        seen.append(out[0].shape[-1])
        return out
    m._sparse_topk_indices = wrapped
    return seen


def saved_bytes(m, x, y):
    """Bytes autograd saves for the backward of one train forward, parameters left out, storages counted once."""
    pids = {p.untyped_storage().data_ptr() for p in m.parameters()}
    seen = {}

    def pack(t):
        try:
            st = t.untyped_storage()
            ptr = st.data_ptr()
            if ptr not in pids:
                seen[ptr] = max(seen.get(ptr, 0), st.nbytes())
        except Exception:
            pass
        return t
    m.train(); torch.manual_seed(7)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        _, l = m(x, y)
    del l
    return sum(seen.values())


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
        k_seen = watch_k(m)
        assert m.xi_module.W_q is None and 'xinc' in tag
        l, l_tr = losses(m, x, y)
        l_tr.backward()
        assert torch.isfinite(l) and torch.isfinite(l_tr)
        ts = []
        for _ in range(3):
            m.zero_grad(set_to_none=True); torch.manual_seed(7)
            t0 = time.perf_counter(); _, l2 = m(x, y); l2.backward(); ts.append(time.perf_counter() - t0)
        sv_on = saved_bytes(m, x, y)
        m.cfg.vphi_force_checkpoint = False
        sv_off = saved_bytes(m, x, y)
        m.cfg.vphi_force_checkpoint = True
        src = [step_source_grad(m, x, l_) for l_ in range(m.cfg.L)]
        assert all(e > 0 for e, _ in src)
        res[name] = dict(tag=tag, params=m.num_params(), l=l.item(), l_tr=l_tr.item(), t=float(np.median(ts)),
                         sv_on=sv_on, sv_off=sv_off, k=sorted(set(k_seen)),
                         sd={k: v.detach().clone() for k, v in m.state_dict().items()})
        r = res[name]
        block = [f'== {name}', f'   tag {tag}', *[f'   5b: {b}' for b in banner],
                 f'   params {r["params"]:,}   eval loss {r["l"]:.4f}   train loss {r["l_tr"]:.4f}   '
                 f'forward+backward {r["t"]:.2f} s (median of 3, CPU, 2 x 512)',
                 f'   sources kept by the router, per call: {r["k"]}',
                 f'   saved for the backward (2 x 512): {sv_on / 2**30:.2f} GiB with the pair-force checkpoint, '
                 f'{sv_off / 2**30:.2f} GiB without; x 8 for the micro-batch of 16: {8 * sv_on / 2**30:.1f} and '
                 f'{8 * sv_off / 2**30:.1f} GiB']
        block += [f'   layer {i} step: grad -> earlier tokens {e:.4e}   -> own token {s_:.4e}'
                  for i, (e, s_) in enumerate(src)]
        lines += block
        print('\n'.join(block), flush=True)
        del m
    a, b = res['SR2-NC'], res['SR2-NC-PFK64']
    assert 'topk16' in a['tag'] and 'topk64' in b['tag']
    assert a['tag'].replace('topk16', 'topk64') == b['tag']
    assert a['params'] == b['params']
    assert a['k'] == [16] and b['k'] == [64], (a['k'], b['k'])
    same = a['sd'].keys() == b['sd'].keys() and all(torch.equal(a['sd'][k], b['sd'][k]) for k in a['sd'])
    assert same
    lines += ['',
              f'tags differ only in topk16 -> topk64; parameters equal ({a["params"]:,}); starting weights identical',
              f'loss, SR2-NC-PFK64 less SR2-NC, same weights: eval {b["l"] - a["l"]:+.2e}   '
              f'train {b["l_tr"] - a["l_tr"]:+.2e}',
              f'forward+backward time, SR2-NC-PFK64 over SR2-NC: {b["t"] / a["t"]:.2f}',
              f'saved for the backward, SR2-NC-PFK64 less SR2-NC, micro-batch of 16: '
              f'{8 * (b["sv_on"] - a["sv_on"]) / 2**30:+.1f} GiB with the pair-force checkpoint, '
              f'{8 * (b["sv_off"] - a["sv_off"]) / 2**30:+.1f} GiB without']
    print('\n'.join(lines[-5:]))
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    (out / 'verify_topk64_build_output.txt').write_text('\n'.join(lines) + '\n')
