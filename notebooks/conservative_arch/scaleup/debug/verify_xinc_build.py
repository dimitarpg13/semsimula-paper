"""Build check for the content term x pair force factorial (2026-12-28): SR2-NC and SR2-NP-NC.

The two new arms are SR2 and SR2-NP with XI_CONTENT_ROUTE = False: each context channel is then a moving average
with a learned decay, with no query and key maps. Design and calls:
companion_notes/pair_force_without_content/01_Design_and_Calls.md.

Builds the four corners through the ladder notebook's own Cells 0-5b at fresh initialisation and reports, for each:

  1. the tag, the Cell 5b banner lines and the parameter count; for an arm without the content term, that
     xi_module.W_q and W_k are absent and the count is its twin's less 184,320 (2 x 384 x 5 x 48)
  2. eval and train forward, train loss.backward(), all finite
  3. CPU time of one forward and backward on the same batch (the ratio is a first estimate of the GPU step's)
  4. the moving-average path is the content-addressed path at W_q = 0: the twin's weights, less W_q and W_k,
     loaded into the arm without the content term give the same losses (W_q starts at zero in every
     content-addressed arm, so the two arms start from the same function)
  5. one real layer step's gradient into earlier tokens, which must stay > 0 in every arm

Usage: python3 verify_xinc_build.py OUT_DIR
"""
import contextlib, io, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gradcheck_vphi_xi_paths as G
from verify_vphi_xi_grad_path import c5b, step_source_grad

SR2NP = [('REVERSE_CHANNEL              = True', 'REVERSE_CHANNEL              = False'),
         ("XI_GRAD_PATH           = 'default'", "XI_GRAD_PATH           = 'live'"),
         ('LOWRANK_DAMPED_FLOW  = False', 'LOWRANK_DAMPED_FLOW  = True'),
         ('LAYER_CHECKPOINT = True', 'LAYER_CHECKPOINT = False')]
SR2 = SR2NP + [("VPHI_GRAD_PATH         = 'default'", "VPHI_GRAD_PATH         = 'live'"),
               ('VPHI_ANALYTIC_FORCE = False', 'VPHI_ANALYTIC_FORCE = True')]
NOPHI = [("PAIR_POTENTIAL  = 'sparse_topk'", "PAIR_POTENTIAL  = 'none'")]
NC = [('XI_CONTENT_ROUTE      = True', 'XI_CONTENT_ROUTE      = False')]
ARMS = {'SR2': SR2, 'SR2-NC': SR2 + NC, 'SR2-NP': SR2NP + NOPHI, 'SR2-NP-NC': SR2NP + NOPHI + NC}
TWIN = {'SR2-NC': 'SR2', 'SR2-NP-NC': 'SR2-NP'}
QK = 2 * 384 * 5 * 48


def build(repl):
    import os
    os.chdir(G.REPO / 'notebooks/conservative_arch/scaleup')
    g = {'__name__': '__main__'}
    c0 = G.cells['Cell 0:']
    for old, new in repl:
        assert c0.count(old) == 1, old
        c0 = c0.replace(old, new)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(G.strip(c0), 'Cell0', 'exec'), g)
        exec(compile(G.strip(G.cells['Cell 1:']), 'Cell1', 'exec'), g)
        g['CKPT_DIR'] = G.OUT / 'ckpt_empty'; g['CKPT_DIR'].mkdir(parents=True, exist_ok=True)
        g['RESULTS_DIR'] = G.OUT / 'results'; g['RESULTS_DIR'].mkdir(parents=True, exist_ok=True)
        g['DATA_DIR'] = G.OUT / 'data'; g['GDRIVE_ROOT'] = G.OUT
        exec(compile(G.strip(G.cells['Cell 1b:']), 'Cell1b', 'exec'), g)
        g['DATA_DIR'] = G.OUT / 'data'
        exec(compile(G.strip(G.cells['Cell 2:']), 'Cell2', 'exec'), g)
        exec('from data_module import get_batch', g)
        g['val_ids'] = np.load(G.VAL); g['train_ids'] = g['val_ids']
        exec(compile(G.strip(G.cells['Cell 4:']), 'Cell4', 'exec'), g)
        torch.manual_seed(0)
        exec(compile(G.strip(G.cells['Cell 5:']), 'Cell5', 'exec'), g)
        g['PROBE_MAX_STEPS'] = g.get('PROBE_MAX_STEPS')
        exec(compile(G.strip(c5b), 'Cell5b', 'exec'), g)
    text = out.getvalue().splitlines()
    banner = [l.strip() for l in text if 'xi-content' in l or 'CONTENT TERM' in l or 'PAIR POTENTIAL' in l
              or 'parameters.' in l or 'moving average with a learned' in l or 'key maps' in l]
    return g['model'], g['_variant_tag'], banner


def losses(m, x, y):
    m.eval()
    with torch.enable_grad():
        _, l = m(x, y)
    m.train(); torch.manual_seed(7)
    _, l_tr = m(x, y)
    return l, l_tr


if __name__ == '__main__':
    torch.set_num_threads(8)
    val = np.load(G.VAL)
    rng = np.random.default_rng(20261228)
    starts = rng.integers(0, len(val) - 513, size=2)
    x = torch.from_numpy(np.stack([val[s:s + 512] for s in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([val[s + 1:s + 513] for s in starts]).astype(np.int64))
    lines, times, params, states = [], {}, {}, {}
    for name, repl in ARMS.items():
        m, tag, banner = build(repl)
        nc = name in TWIN
        if nc:
            assert m.xi_module.W_q is None and m.xi_module.W_k is None
            assert not any(k.startswith(('xi_module.W_q', 'xi_module.W_k')) for k in m.state_dict())
            assert 'xinc' in tag
        else:
            assert m.xi_module.W_q is not None and float(m.xi_module.W_q.weight.abs().max()) == 0.0
            assert 'xinc' not in tag
        params[name] = m.num_params()
        l, l_tr = losses(m, x, y)
        l_tr.backward()
        assert torch.isfinite(l) and torch.isfinite(l_tr)
        gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in m.parameters() if p.grad is not None)).item()
        ts = []
        for _ in range(3):
            m.zero_grad(set_to_none=True); torch.manual_seed(7)
            t0 = time.perf_counter(); _, l2 = m(x, y); l2.backward(); ts.append(time.perf_counter() - t0)
        times[name] = float(np.median(ts))
        src = [step_source_grad(m, x, l_) for l_ in range(m.cfg.L)]
        assert all(e > 0 for e, _ in src)
        block = [f'== {name}', f'   tag {tag}', *[f'   5b: {b}' for b in banner],
                 f'   params {params[name]:,}   eval loss {l.item():.4f}   train loss {l_tr.item():.4f}   '
                 f'grad norm {gn:.3f}   forward+backward {times[name]:.2f} s (median of 3, CPU, 2 x 512)']
        block += [f'   layer {i} step: grad -> earlier tokens {e:.4e}   -> own token {s_:.4e}'
                  for i, (e, s_) in enumerate(src)]
        if nc:
            tw = TWIN[name]
            dp = params[tw] - params[name]
            block.append(f'   parameters: {tw} less this arm = {dp:,} (query and key maps: {QK:,})')
            assert dp == QK
            sd = {k: v for k, v in states[tw]['sd'].items() if not k.startswith(('xi_module.W_q', 'xi_module.W_k'))}
            m.load_state_dict(sd, strict=True)
            l_eq, l_tr_eq = losses(m, x, y)
            d_ev = abs(l_eq.item() - states[tw]['l']); d_tr = abs(l_tr_eq.item() - states[tw]['l_tr'])
            block.append(f'   {tw} weights at W_q = 0, loaded here: |d eval loss| {d_ev:.2e}   '
                         f'|d train loss| {d_tr:.2e}')
            assert d_ev < 1e-5 and d_tr < 1e-5
        else:
            states[name] = {'sd': {k: v.detach().clone() for k, v in m.state_dict().items()},
                            'l': l.item(), 'l_tr': l_tr.item()}
        lines += block
        print('\n'.join(block), flush=True)
        del m
    lines.append('')
    for name, tw in TWIN.items():
        lines.append(f'forward+backward time, {name} over {tw}: {times[name] / times[tw]:.2f}')
    print('\n'.join(lines[-3:]))
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    (out / 'verify_xinc_build_output.txt').write_text('\n'.join(lines) + '\n')
