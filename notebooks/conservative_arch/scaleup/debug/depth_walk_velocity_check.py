"""Depth-knob walk: is the velocity carried across the change of step length after layer 0? (2026-12-12)

The integrator carries a token's velocity as h_prev = h - dt v (parf/cfc_baoab.py, encode_velocity) and each step
decodes it with its own dt (decode_velocity). The depth-knob walk (model.depth_walk = N) takes layer 0's step with
cfg.dt and the N later steps with tau cfg.dt, tau = 7/N, and hands h_prev on unchanged, so the walk's first step decodes
v / tau. split_stack (refinement_ln_linearisation_split.py), which the CPU flow readings use, re-encodes h_prev where
the step length changes: h_prev <- h - (h - h_prev) (dt_new / dt_old).

This script measures, on SR2-NP-L8-LN0 (2 x 256 tokens of Cell 6b-7's first batch):
  1. the velocity layer 0 hands on against the velocity the walk's first step decodes, at N = 4, 5, 14, 28, 56;
  2. the walks as the model runs them ("as is") and with h_prev re-encoded at the change of step length
     ("re-encoded", a wrapper on _fock_layer_step), at N = 4, 5, 7, 14, 28, 56, 112: the cross-entropy, and the
     relative end-state distance D(N, 2N) between successive doublings, which falls by 2^p per doubling for a
     family of order p and stays flat for one that does not converge. N = 7 must be identical in both.
  3. with a model file that carries the fix (model.reencode_velocity, 2026-12-12): the model's own re-encode
     against the wrapper's, at N = 4, 5, 14, 56; they must agree bit for bit. Sections 1 and 2 then switch the
     model's re-encode off for "as is" and on for "re-encoded", and the wrapper only records.

Usage: python3 depth_walk_velocity_check.py OUT_DIR FOLDER [ckpt=<file>] [threads=2] [tokens=256]
"""
import sys, types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __name__ == '__main__':
    OUT = Path(sys.argv[1]); FOLDER = sys.argv[2]
    opt = lambda k, d=None: next((a[len(k) + 1:] for a in sys.argv[3:] if a.startswith(k + '=')), d)
    CKPT = opt('ckpt'); THREADS = int(opt('threads', '2')); TOK = int(opt('tokens', '256'))
    here = Path(__file__).parent
    sys.argv = [sys.argv[0], str(OUT / 'harness')]
    sys.path.insert(0, str(here))
    import verify_pm_switch as P
    _src = (here / 'copy_split.py').read_text()
    _argv = list(sys.argv); sys.argv = ['copy_split.py', str(OUT / 'harness'), 'none', f'threads={THREADS}']
    CS = types.SimpleNamespace(**(lambda g: (exec(compile(_src[:_src.index("\nif MODE == 'nll':")], 'copy_split.py', 'exec'), g), g)[1])(
        {'__name__': 'copy_split', '__file__': str(here / 'copy_split.py')}))
    sys.argv = _argv
    torch.set_num_threads(THREADS)
    repl, tag = CS.tag_repl(FOLDER)
    ck_dir = Path.home() / 'Downloads' / FOLDER / 'checkpoints'
    if not CKPT:
        _ck = [p.name for p in ck_dir.glob('fock_cfc_*_best.pt') if '_step' not in p.name]
        assert len(_ck) == 1, _ck
        CKPT = _ck[0]
    model, g, _ = P.build(FOLDER, repl, ckpt=CKPT)
    model.to('cpu'); model.eval()
    L = model.cfg.L; DT = model.cfg.dt
    rng = np.random.default_rng(20260920)
    xb, yb = g['get_batch'](g['val_ids'], 4, 512, rng)
    x, y = torch.from_numpy(xb[:2, :TOK]), torch.from_numpy(yb[:2, :TOK]).long()
    lines = []
    say = lambda s='': (print(s, flush=True), lines.append(s))
    say(f'DEPTH-WALK VELOCITY CHECK  ...{FOLDER[-60:]}  ckpt {CKPT[-40:]}  (2 x {TOK} tokens, Cell 6b-7 batch 1)')

    orig = model._fock_layer_step
    state = {'dt': None, 'rec': None}
    has_switch = hasattr(model, 'reencode_velocity')     # the model file carries the fix (2026-12-12)

    def wrapped(h, h_prev, r, sal, m_b, gamma, dt, layer_idx=0, **kw):
        if state['wrap_re'] and state['dt'] is not None and dt != state['dt']:
            h_prev = h - (h - h_prev) * (dt / state['dt'])
        if state['rec'] is not None:
            state['rec'].append((layer_idx, dt, h.detach(), h_prev.detach()))
        out = orig(h, h_prev, r, sal, m_b, gamma, dt, layer_idx=layer_idx, **kw)
        if state['rec'] is not None:
            state['rec'][-1] = state['rec'][-1] + (out[0].detach(), out[1].detach())
        state['dt'] = dt
        return out

    def run(n, reencode, record=False, via='model'):
        # via='model': the model's own re-encode where the model file has it, else the wrapper's; via='wrapper':
        # the wrapper's, the model's switched off
        model._fock_layer_step = wrapped
        by_model = has_switch and via == 'model'
        if has_switch:
            model.reencode_velocity = bool(reencode) and by_model
        state.update(dt=None, wrap_re=bool(reencode) and not by_model, rec=[] if record else None)
        model.depth_walk = n
        try:
            with torch.no_grad():
                h, _ = model._stack_forward(model._embed(x), x)
                lg = model.compute_logits(h).detach().float()
        finally:
            model.depth_walk = None
            del model._fock_layer_step
        ce = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)))
        return ce, h.detach().float(), state['rec']

    # 1. the velocity across layer 0 -> the walk
    say('\n1. Velocity handed on by layer 0 (decoded with its dt) vs decoded by the walk\'s first step (with its own dt)')
    for n in (4, 5, 14, 28, 56):
        for re_ in (False, True):
            _, _, rec = run(n, re_, record=True)
            l0, s1 = rec[0], rec[1]
            v_out = (l0[4] - l0[5]) / l0[1]
            v_in = (s1[2] - s1[3]) / s1[1]
            ratio = float(v_in.norm() / v_out.norm())
            say(f'   N={n:>3} tau {7 / n:.3f}  {"re-encoded" if re_ else "as is     "}: |v_in| / |v_out| = {ratio:.4f}'
                f'   (1/tau = {n / 7:.4f})')

    # 2. the walks with and without the re-encode
    say('\n2. Walks as the model runs them and with h_prev re-encoded: cross-entropy (nats) and D(N, 2N)')
    counts = (4, 5, 7, 14, 28, 56, 112)
    res = {}
    for re_ in (False, True):
        res[re_] = {n: run(n, re_)[:2] for n in counts}
    d7 = float((res[False][7][1] - res[True][7][1]).abs().max())
    say(f'   CHECK N=7: as is vs re-encoded, max |d h| {d7:.1e} (must be 0: at N = 7 every step has the trained length)')
    for re_ in (False, True):
        lab = 're-encoded' if re_ else 'as is'
        say(f'   {lab}:')
        say('      CE    ' + '  '.join(f'N={n}:{res[re_][n][0]:.4f}' for n in counts))
        dd = []
        for a, b in ((7, 14), (14, 28), (28, 56), (56, 112)):
            ha, hb = res[re_][a][1], res[re_][b][1]
            dd.append((a, b, float(((ha - hb).norm(dim=-1) / hb.norm(dim=-1).clamp_min(1e-12)).mean())))
        say('      D     ' + '  '.join(f'({a},{b}):{v:.4f}' for a, b, v in dd))
        say('      ratio ' + '  '.join(f'{dd[i][2] / dd[i + 1][2]:.2f}' for i in range(len(dd) - 1))
            + '   (2^p per doubling: 2 for order 1, 4 for order 2)')
    if has_switch:
        say("\n3. The model's own re-encode (model.reencode_velocity) against the wrapper's")
        for n in (4, 5, 14, 56):
            ce_m, h_m, _ = run(n, True, via='model')
            ce_w, h_w, _ = run(n, True, via='wrapper')
            dh = float((h_m - h_w).abs().max())
            say(f'   CHECK N={n:>3}: max |d h| {dh:.1e}, CE {ce_m:.6f} vs {ce_w:.6f} (must agree bit for bit)')
        model.reencode_velocity = True
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'depth_walk_velocity_check_output.txt').write_text('\n'.join(lines) + '\n')
    print(f'wrote {OUT}/depth_walk_velocity_check_output.txt')
