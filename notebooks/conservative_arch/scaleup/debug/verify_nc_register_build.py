"""Build check for the register-path arm of the no-content series (2026-12-29): SR2-NP-NC with the Fock register
path read, the reverse channel, switched on (REVERSE_CHANNEL = True, the notebook's default):
SR2-NP-NC-RC.

SR2-NP-NC is SR2 with no content term in the context channels (XI_CONTENT_ROUTE = False) and no pair force
(PAIR_POTENTIAL = 'none'). Its 32 registers are already built, written and destroyed at every layer, prefix-causal,
but nothing reads them. The arm turns on the read exactly as G2 trained it: the stabilised reverse channel
(REVERSE_CHANNEL_STABLE, _PRE_LN, _SOFT_NORM, a gate per layer), its gate tanh(s) starting at s = 0 and opened
linearly over the first 4,000 steps. Design: companion_notes/pair_force_without_content/07_Register_Path_Arm.md.

Builds both through the ladder notebook's own Cells 0-5b at fresh initialisation and reports:
  1. the tags and the Cell 5b banner lines; the parameter count, which must exceed the twin's by the read's
     parameters and the per-layer gates
  2. the starting weights the two arms share: identical or not
  3. eval and train losses on the same batch, all finite, and their difference (zero is expected: the gate starts
     at tanh(0) = 0)
  4. the gate can open from its start: with the gate at zero and the warmup under way, the gate's gradient is
     non-zero and the read's maps get none
  5. the read acts once open: with the gate at tanh(0.5) and the warmup done, the loss changes, and the read's
     increment against the token states (rms ratio, per layer)
  6. causality with the read open, in eval and in training mode: tokens at positions 256 and later replaced,
     logits before 256 unchanged
  7. CPU time of one forward and backward (the ratio is a first estimate of the GPU step's)
  8. the memory autograd keeps for the backward (parameters left out), at 2 x 512 and scaled to 16 sequences
  9. one real layer step's gradient into earlier tokens, which must stay > 0

Usage: python3 verify_nc_register_build.py OUT_DIR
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

assert SR2NP[0][1] == 'REVERSE_CHANNEL              = False'
ARMS = {'SR2-NP-NC': SR2NP + NOPHI + NC, 'SR2-NP-NC-RC': SR2NP[1:] + NOPHI + NC}


def logits(m, x, train=False):
    m.train(train)
    torch.manual_seed(7)
    with torch.enable_grad():
        return m(x)[0].detach()


def ce(z, y):
    return torch.nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]).float(), y.reshape(-1)).item()


def read_ratios(m, x):
    """The read's increment rms over the token states' rms, per layer, from the model's own Fock capture."""
    m.eval()
    m._fock_capture = []
    try:
        with torch.enable_grad():
            m(x)
        return [float(s.get('qforce_ratio', float('nan'))) for s in m._fock_capture]
    finally:
        m._fock_capture = None


if __name__ == '__main__':
    torch.set_num_threads(8)
    val = np.load(G.VAL)
    rng = np.random.default_rng(20261229)
    starts = rng.integers(0, len(val) - 513, size=2)
    x = torch.from_numpy(np.stack([val[s:s + 512] for s in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([val[s + 1:s + 513] for s in starts]).astype(np.int64))
    x2 = x.clone(); x2[:, 256:] = torch.from_numpy(rng.integers(0, 50257, size=(2, 256)))
    lines, res = [], {}
    for name, repl in ARMS.items():
        m, tag, banner = build(repl)
        assert m.xi_module.W_q is None and 'xinc' in tag and getattr(m, 'V_phi', None) is None
        rc = name.endswith('-RC')
        assert (m.reverse_ch is not None) == rc and ('norc' in tag) == (not rc), tag
        l, l_tr = losses(m, x, y)
        l_tr.backward()
        assert torch.isfinite(l) and torch.isfinite(l_tr)
        block = [f'== {name}', f'   tag {tag}', *[f'   5b: {b}' for b in banner]]
        if rc:
            # 4. the gate opens from zero: after one training forward the warmup is at 1/4000 and tanh(0) = 0
            gs = m.reverse_channel_scale.grad
            gw = [p.grad for p in m.reverse_ch.parameters()]
            gw_norm = sum(float(g.norm()) for g in gw if g is not None)
            block.append(f'   at the start: gate s = {m.reverse_channel_scale.tolist()}, warmup step '
                         f'{int(m.reverse_warmup_step)} of {m.cfg.reverse_channel_warmup_steps}; '
                         f'grad of s {gs.tolist() if gs is not None else None}; grad norm of the read\'s maps '
                         f'{gw_norm:.3e}')
            assert gs is not None and float(gs.abs().max()) > 0 and gw_norm == 0
        ts = []
        for _ in range(3):
            m.zero_grad(set_to_none=True); torch.manual_seed(7)
            t0 = time.perf_counter(); _, l2 = m(x, y); l2.backward(); ts.append(time.perf_counter() - t0)
        sv = saved_bytes(m, x, y)
        src = [step_source_grad(m, x, l_) for l_ in range(m.cfg.L)]
        assert all(e > 0 for e, _ in src)
        r = res[name] = dict(tag=tag, params=m.num_params(), l=l.item(), l_tr=l_tr.item(), t=float(np.median(ts)),
                             sv=sv, sd={k: v.detach().clone() for k, v in m.state_dict().items()})
        block += [f'   params {r["params"]:,}   eval loss {r["l"]:.4f}   train loss {r["l_tr"]:.4f}   '
                  f'forward+backward {r["t"]:.2f} s (median of 3, CPU, 2 x 512)',
                  f'   saved for the backward (2 x 512): {sv / 2**30:.2f} GiB; x 8 for 16 sequences: '
                  f'{8 * sv / 2**30:.1f} GiB']
        block += [f'   layer {i} step: grad -> earlier tokens {e:.4e}   -> own token {s_:.4e}'
                  for i, (e, s_) in enumerate(src)]
        if rc:
            c = m.reverse_ch
            r['read'] = sum(p.numel() for p in c.parameters()) + m.reverse_channel_scale.numel()
            block.append(f'   reverse channel: {type(c).__name__}, d_k {c.d_k}, stable {c.stable}, pre_ln {c.pre_ln}, '
                         f'soft_norm {c.soft_norm}, gates {m.reverse_channel_scale.numel()} (per layer), warmup '
                         f'{m.cfg.reverse_channel_warmup_steps} steps; registers {m.cfg.n_registers}, prefix-causal '
                         f'{m.cfg.prefix_causal_registers}; {r["read"]:,} parameters')
            assert m.cfg.prefix_causal_registers and m.reverse_channel_scale.numel() == m.cfg.L
            # 5. the read acts once open
            le0 = logits(m, x)
            with torch.no_grad():
                m.reverse_channel_scale.fill_(0.5)
                m.reverse_warmup_step.fill_(10 * m.cfg.reverse_channel_warmup_steps)
            le = logits(m, x)
            ratios = read_ratios(m, x)
            block.append(f'   gate opened (tanh(0.5) = {np.tanh(0.5):.3f}, warmup done): eval loss {ce(le, y):.4f} '
                         f'against {ce(le0, y):.4f} shut; max |d logit| {float((le - le0).abs().max()):.3e}; '
                         f'read increment rms / state rms by layer {[round(v, 4) for v in ratios]}')
            assert float((le - le0).abs().max()) > 0
            # 6. causality with the read open, eval and training mode
            for mode in (False, True):
                a_, b_ = logits(m, x, train=mode), logits(m, x2, train=mode)
                d_before = float((b_[:, :256] - a_[:, :256]).abs().max())
                d_after = float((b_[:, 256:] - a_[:, 256:]).abs().max())
                block.append(f'   {"training" if mode else "eval"} mode, tokens from 256 on replaced: max |d logit| '
                             f'before 256 {d_before:.2e}, from 256 on {d_after:.2e}')
                assert d_before < 1e-5 and d_after > 0, (mode, d_before)
            m.eval()
        lines += block
        print('\n'.join(block), flush=True)
        del m
    a, b = res['SR2-NP-NC'], res['SR2-NP-NC-RC']
    dp = b['params'] - a['params']
    assert dp == b['read'], (dp, b['read'])
    shared = [k for k in a['sd'] if k in b['sd']]
    diff = [k for k in shared if a['sd'][k].shape != b['sd'][k].shape or not torch.equal(a['sd'][k], b['sd'][k])]
    diff_w = [k for k in diff if k != 'reverse_warmup_step']
    only_b = [k for k in b['sd'] if k not in a['sd']]
    lines += ['',
              f'tags: twin {a["tag"]}',
              f'      arm  {b["tag"]}',
              f'parameters: the arm less the twin = {dp:,} (the read and its per-layer gates: {b["read"]:,})',
              f'state entries only in the arm: {only_b}',
              f'shared starting tensors that differ: {len(diff_w)} of {len(shared)}' + (f' ({diff_w[:6]} ...)' if diff_w else ''),
              f'loss, the arm less the twin, at their own starting weights: eval {b["l"] - a["l"]:+.2e}   '
              f'train {b["l_tr"] - a["l_tr"]:+.2e}',
              f'forward+backward time, the arm over the twin: {b["t"] / a["t"]:.2f}',
              f'saved for the backward, the arm less the twin, 16 sequences: {8 * (b["sv"] - a["sv"]) / 2**30:+.2f} GiB']
    print('\n'.join(lines[-9:]))
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    (out / 'verify_nc_register_build_output.txt').write_text('\n'.join(lines) + '\n')
