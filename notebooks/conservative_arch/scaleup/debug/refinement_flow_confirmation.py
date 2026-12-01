"""FLOW-C: confirmation of the per-layer flow (protocol SS5.19, pre-registered 2026-10-09).

The per-layer flow: each trained layer's share of the interval T is integrated
with N/L substeps, with the context xi, V_theta's low-rank quadratic and (PM1)
the occupation phi taken at the share's first substep, the explicit kick at
the real force, and one LayerNorm projection at the end of the share. At N = L
it is the trained model. The stack is refinement_ln_linearisation_split's,
with every switch on.

  1. GATE 3 under 'as trained' (Cell 6b-7's) and 'per-layer flow', all 12 of
     6b-7's batches, policy hold, N in NS at fixed T. Penalty ln(PPL_N/PPL_2).
  2. KICK SHARE at the trained N = 2: every layer step of the first batch is
     replayed from its captured inputs with the explicit kick exactly zero
     (force_clamp_max = 0 clamps the kick, and only the kick: the split force
     path returns before its own clamp). |h(no kick) - h| / |h - h_in| per
     token, median per layer; velocity likewise.

Checks first, all exact: switches off = 6b-7's _fom_stack; per-layer flow at
N = 2 = trained; one fresh xi / quadratic (/ phi) per trained layer at N = 8;
the replay with the normal clamp reproduces the captured output.

Usage: python3 refinement_flow_confirmation.py OUT_DIR FOLDER {f31|sr2|pm1|pmx|sr2-ts|fo-ts|fob|sr3|gzh|fob-pmx|code} [seed=<int>] [ckpt=<file>] [name=<stem>]
  code (2026-11-01): a second-order code arm (SO-CODE, L4-CODE, ...), rebuilt from its folder's tag as
  copy_split.py does (copy_split.tag_repl), evaluated on the code validation tokens; checked against the
  model's own substeps_per_layer path. Step counts scale with the trained depth: N = L, 1.5L, 2L, 3L,
  4L, 6L, 8L, penalties against N = L (at L = 2 these are the original 2, 3, 4, 6, 8, 12, 16).
  2026-11-10: also the first-order code arms and the code arms with wells (PM2-CODE, FO-b-PM2-CODE): a
  pmx16 tag freezes the wells' quadratic as the pmx kind does (split_stack pmq_freeze), a fob tag runs the
  first-order step as the fob kinds do; both are checked against the model's substeps_per_layer path.
  name=<stem>: the output's stem suffix (default: the kind).
  owt (2026-12-01): as code, for an OpenWebText ladder model of any depth (SR2-NP-L8 for the depth-smoothness calls
  DSM5 and DSM6, companion_notes/transformer/Depth_Smoothness_GPT2_vs_Conservative.md): built from the folder's tag,
  evaluated on the harness's OpenWebText validation tokens.
  sr2-ts (2026-10-19): SR2's architecture trained on TinyStories (the FO series' SO-TS), built
  through the current notebook with CORPUS = 'tinystories' and the run's own validation tokens
  and frequency table (first_order_ablation/fo_series/stage0_models.build_cfc_ts).
  fo-ts (2026-10-19): the same with FO-a (FIRST_ORDER_MEMORYLESS = True), the FO series' FO-TS. The
  velocity is reset where each trained layer begins and carried between the substeps inside it, as
  the model's own substeps_per_layer path does; checked against that path.
  fob (2026-10-20): SR2's architecture trained as a true first-order gradient flow (FIRST_ORDER_OVERDAMPED,
  FO-b-OWT). Its step hands on no velocity and its mobility is fixed at the trained dt, so the per-layer
  flow refines one gradient flow; checked against the model's own substeps_per_layer path.
  sr3 (2026-10-20): SR2 with per-mode critical damping of the stiff modes (STIFF_MODE_DAMPING_RATIO = 1.0, SR3-crit).
  fob-pmx (2026-10-22): PMX trained as a true first-order gradient flow (FO-b-PMX): PMX's frozen spring relaxed
  exactly, no velocity; the per-layer flow freezes the wells' quadratic as the pmx kind does and is checked
  against the model's own substeps_per_layer path.
  gzh (2026-10-22, D2): SR2 with the learned damping ratio zeta(h) (LEARNED_DAMPING_RATIO = True). As in the
  model's own substeps_per_layer path, the per-layer flow freezes the quadratic at the layer's first substep
  and recomputes zeta(h) from each substep's input; checked against that path.
  ckpt=<file>: a checkpoint file in FOLDER/checkpoints other than <prefix>_best.pt.
  threads=<n> (2026-12-01, code and owt kinds): torch threads, passed to copy_split (default 8).
  micro=<k> (2026-11-02): Gate 3 runs each 4-sequence batch as forwards of k sequences and averages their
  losses (equal-length sequences, so the same mean up to float rounding); peak memory scales with k. For
  L = 8 (L4-CODE peaked at 52 GB at the default, 4). The checks and the kick share are unchanged.
  pmx (CX3, 2026-10-11): SR2 + 64 Poisson modes with the wells integrated
  exactly; the per-layer flow also freezes the wells' quadratic and its
  linearisation point at the share's first substep (split_stack pmq_freeze),
  and is checked against the model's own substeps_per_layer path.
  checks: run the checks only (exit before the kick share and Gate 3).
  seed=<int> (FLOW-R, 2026-10-09): draw the 12 batches with this seed instead
  of Cell 6b-7's 20260920, and run 'as trained' at N = 2 and 8 only.
"""
import ast, json, sys
from pathlib import Path

import numpy as np
import torch

NS_FACTORS = (1, 1.5, 2, 3, 4, 6, 8)        # N = f * L; at L = 2: 2, 3, 4, 6, 8, 12, 16
N_BATCH, BATCH, BLOCK = 12, 4, 512

if __name__ == '__main__':
    OUT = Path(sys.argv[1]); FOLDER = sys.argv[2]; KIND = sys.argv[3]
    SEED = next((int(a[5:]) for a in sys.argv[4:] if a.startswith('seed=')), None)
    CHECKS_ONLY = 'checks' in sys.argv[4:]
    CKPT = next((a[5:] for a in sys.argv[4:] if a.startswith('ckpt=')), None)
    NAME = next((a[5:] for a in sys.argv[4:] if a.startswith('name=')), KIND)
    MICRO = next((int(a[6:]) for a in sys.argv[4:] if a.startswith('micro=')), BATCH)
    THREADS = next((int(a[8:]) for a in sys.argv[4:] if a.startswith('threads=')), 8)
    assert BATCH % MICRO == 0, MICRO
    assert KIND in ('f31', 'sr2', 'pm1', 'pmx', 'sr2-ts', 'fo-ts', 'fob', 'sr3', 'gzh', 'fob-pmx', 'code', 'owt'), KIND
    sys.argv = [sys.argv[0], str(OUT / 'harness')]
    sys.path.insert(0, str(Path(__file__).parent))
    import verify_pm_switch as P
    from refinement_ln_linearisation_split import split_stack
    repl = P.CONFIGS['F3.1'][1]
    if KIND in ('sr2', 'pmx', 'fob', 'sr3', 'gzh', 'fob-pmx'):
        repl = repl + (("LOWRANK_DAMPED_FLOW  = False", "LOWRANK_DAMPED_FLOW  = True"),)
    if KIND in ('pm1', 'pmx', 'fob-pmx'):
        repl = repl + P.PM_ON
        # 2026-10-24: K from the folder's pm<K> tag (the dose-response arms); K = 64 unchanged
        _k = next((int(t[2:]) for t in FOLDER.split('_') if t.startswith('pm') and t[2:].isdigit()), 64)
        if _k != 64:
            repl = repl + (("POISSON_MODES        = 64", f"POISSON_MODES        = {_k}"),)
    if KIND in ('pmx', 'fob-pmx'):
        repl = repl + (("POISSON_WELLS_EXACT  = False", "POISSON_WELLS_EXACT  = True"),)
    if KIND in ('code', 'owt'):
        # copy_split's definitions without its command dispatch, as vtheta_well_probe.py loads them
        import types
        _src = (Path(__file__).parent / 'copy_split.py').read_text()
        _argv = list(sys.argv); sys.argv = ['copy_split.py', str(OUT / 'harness'), 'none',
                                             f'threads={THREADS}']
        CS = types.SimpleNamespace(**(lambda g: (exec(compile(_src[:_src.index("\nif MODE == 'nll':")], 'copy_split.py', 'exec'), g), g)[1])(
            {'__name__': 'copy_split', '__file__': str(Path(__file__).parent / 'copy_split.py')}))
        sys.argv = _argv
        repl, _tag = CS.tag_repl(FOLDER)
        assert 'sr2' in _tag.split('_'), _tag
        if not CKPT:
            _ck = [p.name for p in (Path.home() / 'Downloads' / FOLDER / 'checkpoints').glob('fock_cfc_*_best.pt')
                   if '_step' not in p.name]
            assert len(_ck) == 1, _ck
            CKPT = _ck[0]
        model, g, _ = P.build(FOLDER, repl, ckpt=CKPT)
        assert g.get('_variant_tag', _tag) == _tag, (g.get('_variant_tag'), _tag)
        if KIND == 'code':
            g['val_ids'] = np.load(CS.VAL)           # the code validation tokens, not the harness's OpenWebText
        print(f'checkpoint: {CKPT}  ({"code validation tokens " + str(CS.VAL) if KIND == "code" else "OpenWebText validation tokens"})')
        # 2026-11-10: the C5 pair. Wells integrated exactly (pmx16) freeze as the pmx kind; fob as the fob kinds
        KIND_ARCH = 'pmx' if 'pmx16' in _tag.split('_') else 'sr2'
        assert bool(getattr(model.cfg, 'first_order_overdamped', False)) == ('fob' in _tag.split('_'))
    elif KIND in ('sr2-ts', 'fo-ts'):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'first_order_ablation/fo_series'))
        import importlib.util
        _sp = importlib.util.spec_from_file_location(
            'stage0_models', Path(__file__).resolve().parents[2] / 'first_order_ablation/fo_series/stage0_models.py')
        _s0 = importlib.util.module_from_spec(_sp)
        _argv = list(sys.argv); sys.argv = [sys.argv[0], str(OUT / 'ts_scratch')]
        _sp.loader.exec_module(_s0); sys.argv = _argv
        _fo = ((("FIRST_ORDER_MEMORYLESS = False", "FIRST_ORDER_MEMORYLESS = True"),) if KIND == 'fo-ts' else ())
        model, g, _sd = _s0.build_cfc_ts(FOLDER, _fo, ckpt_name=CKPT, return_g=True)
        assert bool(getattr(model.cfg, 'first_order_memoryless', False)) == (KIND == 'fo-ts')
        print(f'checkpoint: {CKPT or "<prefix>_best.pt"} (step {_sd.get("step")}, PPL {_sd.get("val_ppl", float("nan")):.3f})')
        KIND_ARCH = 'sr2'
    else:
        if KIND in ('fob', 'fob-pmx'):
            repl = repl + (("FIRST_ORDER_OVERDAMPED = False", "FIRST_ORDER_OVERDAMPED = True"),)
        if KIND == 'sr3':
            repl = repl + (("STIFF_MODE_DAMPING_RATIO = None", "STIFF_MODE_DAMPING_RATIO = 1.0"),)
        if KIND == 'gzh':
            repl = repl + (("LEARNED_DAMPING_RATIO = False", "LEARNED_DAMPING_RATIO = True"),)
        if 'nophi' in FOLDER.split('_'):         # FO-b-PMX-K16-NP (2026-11-24): no pair force, as copy_split.tag_repl
            repl = tuple(r for r in repl if 'VPHI_GRAD_PATH' not in r[0]) + \
                (("PAIR_POTENTIAL  = 'sparse_topk'", "PAIR_POTENTIAL  = 'none'"),)
        model, g, _ = P.build(FOLDER, repl, ckpt=CKPT)
        if CKPT:
            print(f'checkpoint: {CKPT}')
        KIND_ARCH = 'sr2' if KIND in ('fob', 'sr3', 'gzh') else ('pmx' if KIND == 'fob-pmx' else KIND)
        assert (getattr(model, 'damping_head', None) is not None) == (KIND == 'gzh')
        assert (getattr(model.cfg, 'stiff_mode_damping_ratio', None) == 1.0) == (KIND == 'sr3')
        assert bool(getattr(model.cfg, 'first_order_overdamped', False)) == (KIND in ('fob', 'fob-pmx'))
    model.to('cpu'); model.eval()
    assert bool(getattr(model.cfg, 'lowrank_damped_flow', False)) == (KIND_ARCH in ('sr2', 'pmx'))
    assert (getattr(model, 'pm_mu', None) is not None) == (KIND_ARCH in ('pm1', 'pmx'))
    assert bool(getattr(model.cfg, 'poisson_wells_exact', False)) == (KIND_ARCH == 'pmx')
    assert model.cfg.integrator == 'baoab_cfc_lowrank' and model.reverse_ch is None and model.cfg.ln_after_step
    assert model.cfg.force_clamp_max is None

    nb = json.load(open(P.G.NB))
    src = [''.join(c['source']) for c in nb['cells'] if ''.join(c['source']).startswith('# == Cell 6b-7:')][0]
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    exec(compile(ast.Module(body=keep, type_ignores=[]), 'Cell6b7_defs', 'exec'), g)
    policy_index, fom_stack = g['_fom_policy_index'], g['_fom_stack']

    rng = np.random.default_rng(20260920 if SEED is None else SEED)   # the cell's seed, or FLOW-R's
    batches = [g['get_batch'](g['val_ids'], BATCH, BLOCK, rng) for _ in range(12)][:N_BATCH]
    L, DT = model.cfg.L, model.cfg.dt
    T = L * DT
    NS = tuple(int(f * L) for f in NS_FACTORS)
    PM = KIND == 'pm1'
    PMX = KIND_ARCH == 'pmx'
    # PMX: phi is frozen by the flow context (with the wells' quadratic), not by split_stack's call-index cache
    FLOW = dict(ln_once=True, freeze=True, xi_freeze=True, phi_freeze=PM, pmq_freeze=PMX)
    TRAINED = dict(ln_once=False, freeze=False, xi_freeze=False, phi_freeze=False)

    lines = [f'{"FLOW-C" if SEED is None else "FLOW-R"}, the per-layer flow: {KIND}  ...{FOLDER[-70:]}  (L = {L}, dt = {DT:g})',
             f'   {N_BATCH} x {BATCH} x {BLOCK} tokens (' + ("Cell 6b-7's batches" if SEED is None else f'batch seed {SEED}')
             + f'); policy hold; T = {T:g}' + ('' if MICRO == BATCH else f'; Gate 3 in forwards of {MICRO}')]
    say = lambda s='': (print(s, flush=True), lines.append(s))

    def stack(n, arm):
        return split_stack(model, n, T / n, policy_index, **arm)

    # ---- checks ----
    xb, _ = batches[0]
    x = torch.from_numpy(xb[:2, :256])
    def logits(ctx):
        with ctx, torch.enable_grad():
            return model(x)[0].detach()
    ok = True
    for n in (L, L + 1):
        d = float((logits(fom_stack(model, n, T / n, 'hold')) - logits(stack(n, TRAINED))).abs().max()); ok &= d == 0.0
        say(f'CHECK  N={n}: as trained vs Cell 6b-7 _fom_stack, max |d logit| {d:.1e}')
    d = float((logits(stack(L, FLOW)) - logits(stack(L, TRAINED))).abs().max()); ok &= d == 0.0
    say(f'CHECK  N={L}: per-layer flow vs the trained model, max |d logit| {d:.1e}')
    nq = [0]
    if PMX:
        orig_pmq = model.poisson_mode_quadratic
        def count_pmq(*a, **k):
            nq[0] += 1
            return orig_pmq(*a, **k)
        model.poisson_mode_quadratic = count_pmq
    try:
        with stack(4 * L, FLOW) as st, torch.enable_grad():
            model(x)
    finally:
        if PMX:
            del model.__dict__['poisson_mode_quadratic']
    fresh = (st['fresh'], st['xfresh']) + ((st['pfresh'],) if PM else ()) + ((nq[0],) if PMX else ())
    ok &= all(f == L for f in fresh)
    say(f'CHECK  N={4 * L} per-layer flow: fresh quadratic / xi{" / phi" if PM else ""}{" / wells quadratic" if PMX else ""} = {fresh} (one per trained layer: {L})')
    if PMX or KIND in ('fo-ts', 'fob', 'sr3', 'gzh', 'code', 'owt'):
        # an independent implementation of the same flow: the model's inference mode, 4 substeps per layer
        flow8 = logits(stack(4 * L, FLOW))
        model.cfg.substeps_per_layer = 4
        try:
            with torch.enable_grad():
                sub4 = model(x)[0].detach()
        finally:
            model.cfg.substeps_per_layer = 1
        d = float((flow8 - sub4).abs().max() / sub4.abs().max()); ok &= d < 1e-5
        say(f'CHECK  N={4 * L} per-layer flow vs the model\'s substeps_per_layer = 4: max rel |d logit| {d:.1e}')

    # ---- kick share at the trained N = L ----
    cap = []
    orig_step = model._fock_layer_step
    def capture(h, h_prev, r, sal, m_b, gamma, dt, layer_idx=0):
        args = (h.detach().clone(), h_prev.detach().clone(), r.clone(), sal.clone())
        out = orig_step(h, h_prev, r, sal, m_b, gamma, dt, layer_idx=layer_idx)
        h, h_prev, r, sal = args
        cap.append(((h.detach().clone(), h_prev.detach().clone(), r.clone(), sal.clone(), m_b, gamma, dt, layer_idx),
                    (out[0].detach().clone(), out[1].detach().clone())))
        return out
    model._fock_layer_step = capture
    try:
        with torch.enable_grad():
            model(torch.from_numpy(xb))
    finally:
        # restore by ASSIGNMENT: the instance attribute is the ladder's depth
        # routing wrapper (install_aniso_depth_routing); popping it would
        # leave V_theta's active layer stuck at the last value
        model._fock_layer_step = orig_step
    assert model._fock_layer_step is orig_step and getattr(model, '_depth_routing_installed', False)
    kick = {}
    for (h, hp, r, sal, m_b, gamma, dt, li), (h_out, hp_out) in cap:
        with torch.enable_grad():
            rep, rep_p, _, _ = model._fock_layer_step(h, hp, r, sal, m_b, gamma, dt, layer_idx=li)
            model.cfg.force_clamp_max = 0.0
            try:
                nok, nok_p, _, _ = model._fock_layer_step(h, hp, r, sal, m_b, gamma, dt, layer_idx=li)
            finally:
                model.cfg.force_clamp_max = None
        d = float((rep.detach() - h_out).abs().max()); ok &= d == 0.0
        step = (h_out - h).norm(dim=-1)
        v_out, v_nok = (h_out - hp_out) / dt, (nok.detach() - nok_p.detach()) / dt
        kick[li] = dict(
            h_share_median=float(((nok.detach() - h_out).norm(dim=-1) / step.clamp_min(1e-12)).median()),
            h_share_p90=float(((nok.detach() - h_out).norm(dim=-1) / step.clamp_min(1e-12)).quantile(0.9)),
            v_share_median=float(((v_nok - v_out).norm(dim=-1) / v_out.norm(dim=-1).clamp_min(1e-12)).median()),
            replay_max_abs_diff=d)
        say(f'CHECK  layer {li}: replay with the normal clamp vs captured output, max |d| {d:.1e}')
    say(f'-> checks {"PASS" if ok else "FAIL"}')
    if not ok:
        raise SystemExit(1)
    if 'checks' in sys.argv[4:] or CHECKS_ONLY:
        print('checks only: stopping before the kick share and Gate 3', flush=True)
        raise SystemExit(0)

    say(f'\nKICK SHARE at the trained N = {L} (first batch, 4 x 512 tokens): |h(no kick) - h| / |h - h_in|')
    for li, k in kick.items():
        say(f'   layer {li}: position median {k["h_share_median"]:.3f} (p90 {k["h_share_p90"]:.3f}); velocity median {k["v_share_median"]:.3f}')

    # ---- Gate 3, both arms ----
    def ev(arm, n):
        tot = 0.0
        with stack(n, arm):
            for xb_, yb_ in batches:
                part = []
                for i in range(0, BATCH, MICRO):
                    with torch.enable_grad():
                        _, loss = model(torch.from_numpy(xb_[i:i + MICRO]), torch.from_numpy(yb_[i:i + MICRO]))
                    part.append(float(loss))
                tot += sum(part) / len(part)
        return tot / len(batches)

    out = {'kick_share': kick, 'gate3': {}}
    say(f'\nGATE 3: PPL at N steps of dt = T/N, then the penalty ln(PPL_N / PPL_{L}) in nats')
    for name, arm in (('as trained', TRAINED), ('per-layer flow', FLOW)):
        loss = {}
        for n in (NS if (SEED is None or name == 'per-layer flow') else (L, 4 * L)):
            loss[n] = ev(arm, n)
            print(f'      {name} N={n}: {np.exp(loss[n]):.2f}', flush=True)
        out['gate3'][name] = dict(loss)
        say(f'   {name:<15} PPL ' + '  '.join(f'N={n}:{np.exp(loss[n]):.2f}' for n in loss))
        say(f'   {"":<15} pen ' + '  '.join(f'N={n}:{loss[n] - loss[L]:.3f}' for n in loss if n != L))

    txt = '\n'.join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = (f'refinement_flow_confirmation_{NAME}' + ('' if SEED is None else f'_seed{SEED}')
            + ('' if not CKPT else '_' + CKPT.split('_')[-2] if CKPT.endswith('_snap.pt') else ''))
    (OUT / f'{stem}_output.txt').write_text(txt + '\n')
    (OUT / f'{stem}.json').write_text(json.dumps(out, indent=1))
    print(f'\nwrote {OUT}/{stem}_output.txt')
