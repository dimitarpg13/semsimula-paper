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
  wells=live (2026-12-02, companion_notes/depth_ladder/L8_PMX_K16_NP_Standard_Cells.md §3.1; the default for
  every model with the wells integrated exactly since 2026-12-02, companion_notes/depth_ladder/
  The_Per_Layer_Flow_Test.md §3.7): the per-layer flow re-takes the wells' quadratic and the occupation phi at
  every substep, as the trained step does once per layer; the context xi and V_theta's quadratic stay frozen at
  the share's first substep. Checked against the model's own substeps_per_layer path with a flow context that
  keeps neither (WellsLiveCtx). wells=frozen: the definition before, the wells' quadratic frozen at the share's
  first substep and phi at its first force evaluation, the first substep's midpoint, a point that moves with the
  substep length. At N = L both are the trained model. pm1 (2026-12-02): wells=live leaves the occupation live too
  (phi_freeze off, nothing cached); PM1's default stays frozen, the definition its call C5 was registered under.
  detach (2026-12-02): split_stack detaches each step's outputs from the steps before (values unchanged, checked
  bit for bit); peak memory no longer grows with N.
  checks: run the checks only (exit before the kick share and Gate 3).
  knob=<n,...> (2026-12-10, the depth-knob walk, companion_notes/depth_ladder/The_Depth_Knob_Screen.md; for
  SR2-NP-L8-LN0 and its branches): Gate 3 on the model's own depth_walk, layer 0's trained step and then n steps
  of (L-1)*dt/n over layers 1..L-1 with V_theta's depth code at each step's midpoint, under torch.no_grad, with
  the kinetic energy at each n and the penalty against n = L-1, the trained walk. Checks first: the walk at
  n = L-1 is the trained model bit for bit; the code at an integer position is that layer's code; the layer
  checkpoint's recompute takes the same code (loss and gradients); Cell 6's two-walk loss (forward_with_vreg,
  knob_coarse_loss, taken from the notebook) has KL 0 at the fine count, a positive KL below it, and finite
  gradients; its KL ramp (knob_kl_weight, Cell 0 KNOB_KL_RAMP_STEPS, 2026-12-11) is 0 at the branch step, half
  the weight half way, the full weight after it and at every step when off, and the weight it gives is the one
  the coarse loss applies. walks=none skips the other walks' Gate 3.
  reencode=0 (with knob=): the walk as it ran before 2026-12-12 (model.reencode_velocity off), the velocity handed
  from layer 0 to the walk without re-encoding it for the new step length; the screen's baseline reading and arm
  KB's training used it. Default 1, the model's default since the fix
  (companion_notes/depth_ladder/The_Velocity_Across_a_Change_of_Step.md).
  seed=<int> (FLOW-R, 2026-10-09): draw the 12 batches with this seed instead
  of Cell 6b-7's 20260920, and run 'as trained' at N = 2 and 8 only.
  topk=frozen (2026-12-20, the FS test, companion_notes/mean_field/The_Mixture_Pair_Force_Arm.md section 7.3): the
  per-layer flow also holds V_phi's top-k source selection per layer share, taken at the share's first substep
  (split_stack topk_freeze, TKF-A's switch); the sources' states, V_phi and the soft weights stay live. At N = L it
  is the trained model. Checked: N = L against the trained model, and at N = 4L three held selections for each one
  taken. router=off (with topk=frozen): the force also drops the straight-through router term (split_stack
  router_off), which changes the model at N = L too; the N = L check is then against the trained model with the
  router term off, and the change at N = L is printed. Both need a routed pair force.
"""
import ast, json, sys
from pathlib import Path

import numpy as np
import torch

NS_FACTORS = (1, 1.5, 2, 3, 4, 6, 8)        # N = f * L; at L = 2: 2, 3, 4, 6, 8, 12, 16
N_BATCH, BATCH, BLOCK = 12, 4, 512


class WellsLiveCtx(dict):
    """wells=live's flow context for the model's own substeps_per_layer path: it keeps the context xi ('xis') and
    V_theta's quadratic ('lr') for the layer's substeps, but never the wells' quadratic ('pmq') or phi, so the
    model re-takes both at every substep."""
    def __setitem__(self, k, v):
        if k != 'pmq':
            super().__setitem__(k, v)

    def setdefault(self, k, default=None):
        return default if k == 'phi' else super().setdefault(k, default)

if __name__ == '__main__':
    OUT = Path(sys.argv[1]); FOLDER = sys.argv[2]; KIND = sys.argv[3]
    SEED = next((int(a[5:]) for a in sys.argv[4:] if a.startswith('seed=')), None)
    CHECKS_ONLY = 'checks' in sys.argv[4:]
    CKPT = next((a[5:] for a in sys.argv[4:] if a.startswith('ckpt=')), None)
    NAME = next((a[5:] for a in sys.argv[4:] if a.startswith('name=')), KIND)
    MICRO = next((int(a[6:]) for a in sys.argv[4:] if a.startswith('micro=')), BATCH)
    THREADS = next((int(a[8:]) for a in sys.argv[4:] if a.startswith('threads=')), 8)
    # 2026-12-02 (flow retention along training, companion_notes/depth_ladder/Conservative_Parity_at_2B_Plan.md §4.3):
    # factors=<f,...> restricts N = f * L; walks=flow runs only the per-layer flow (the defaults are unchanged)
    NS_FACTORS = next((tuple(float(f) for f in a[8:].split(',')) for a in sys.argv[4:] if a.startswith('factors=')), NS_FACTORS)
    WALKS = next((a[6:].split(',') for a in sys.argv[4:] if a.startswith('walks=')), ['trained', 'flow'])
    # 2026-12-02 (flow retention by layer, companion_notes/depth_ladder/Flow_Retention_Along_Training.md §8):
    # flowlayers=<group>/<group>/... runs the per-layer flow at sub=<k> substeps (default 8) on the layers of each
    # group only, the other layers one trained step each; a group is 'a', 'a-b' or 'a,b,...'. walks=none skips Gate 3
    FLOWLAYERS = next((a[11:].split('/') for a in sys.argv[4:] if a.startswith('flowlayers=')), None)
    SUB = next((int(a[4:]) for a in sys.argv[4:] if a.startswith('sub=')), 8)
    WELLS = next((a[6:] for a in sys.argv[4:] if a.startswith('wells=')), None)
    DETACH = 'detach' in sys.argv[4:]
    KNOB = next((tuple(int(n) for n in a[5:].split(',')) for a in sys.argv[4:] if a.startswith('knob=')), None)
    KNOB_REENC = next((a[9:] for a in sys.argv[4:] if a.startswith('reencode=')), '1') == '1'
    TOPK_FROZEN = next((a[5:] for a in sys.argv[4:] if a.startswith('topk=')), 'live') == 'frozen'
    ROUTER_OFF = next((a[7:] for a in sys.argv[4:] if a.startswith('router=')), 'on') == 'off'
    assert TOPK_FROZEN or not ROUTER_OFF, 'router=off is read with topk=frozen'
    assert WELLS in (None, 'frozen', 'live'), WELLS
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
        if 'vfmix' in FOLDER.split('_'):         # F3.1-mix (2026-12-20): the router-free mixture pair force, as copy_split.tag_repl
            repl = repl + (("VPHI_FIELD             = 'routed'", "VPHI_FIELD             = 'mixrff'"),)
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

    # 2026-12-02: cfc_baoab._gram_eigh solves the low-rank modes by one batched SVD with no fallback, because it must
    # stay branch-free for the gradient-checkpoint recompute in training. With layer 0 on its flow at step 32,500 one
    # 32 x 32 Gram matrix failed to converge in the CPU LAPACK SVD. Here, where nothing is recomputed, a failing batch
    # is solved again through cfc_baoab._psd_eig_desc on the same hardened matrix (_gram_eigh's symmetrisation, float64
    # and ramp, repeated below): the SVD bit for bit for every matrix on which it converges, eigh for each failing
    # matrix alone. Where the SVD converges everywhere, nothing changes. SVD_FALLBACK counts the batches that failed.
    SVD_FALLBACK = [0]
    for _cb in [m for n, m in list(sys.modules.items()) if n.split('.')[-1] == 'cfc_baoab' and hasattr(m, '_gram_eigh')]:
        def _gram_eigh_fb(Gd, _orig=_cb._gram_eigh, _psd=_cb._psd_eig_desc):
            try:
                return _orig(Gd)
            except torch.linalg.LinAlgError:
                SVD_FALLBACK[0] += 1
            dt_in, Pn = Gd.dtype, Gd.shape[-1]
            M = Gd.transpose(-1, -2) @ Gd
            M = (0.5 * (M + M.transpose(-1, -2))).double()
            scale = M.diagonal(dim1=-2, dim2=-1).amax(-1).clamp(min=1e-300)
            M = M + torch.diag_embed(scale.unsqueeze(-1) * (torch.arange(Pn, dtype=M.dtype) * (1e-12 / max(Pn, 1))))
            V, lam = _psd(M)
            lam = lam.clamp(min=0.0)
            inv_sqrt = torch.where(lam > 0, lam.clamp(min=1e-300).rsqrt(), torch.zeros_like(lam))
            return ((Gd.double() @ V) * inv_sqrt.unsqueeze(-2)).to(dt_in), lam.sqrt().to(dt_in)
        _cb._gram_eigh = _gram_eigh_fb
    assert any(getattr(m, '_gram_eigh', None) is not None and m._gram_eigh.__name__ == '_gram_eigh_fb'
               for m in list(sys.modules.values()) if m is not None and getattr(m, '__name__', '').split('.')[-1] == 'cfc_baoab')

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
    # wells=live: with no flow context the model re-takes the wells' quadratic and phi at every substep, while
    # split_stack's own caches (freeze, xi_freeze) keep V_theta's quadratic and xi frozen; live is the default for
    # the exact wells (2026-12-02)
    assert WELLS is None or PMX or PM, 'wells= applies to a model with wells (pmx, or pm1)'
    WELLS = WELLS or ('live' if PMX else 'frozen')
    FLOW = dict(ln_once=True, freeze=True, xi_freeze=True, phi_freeze=PM and WELLS == 'frozen',
                pmq_freeze=PMX and WELLS == 'frozen',
                detach=DETACH, topk_freeze=TOPK_FROZEN, router_off=ROUTER_OFF)
    TRAINED = dict(ln_once=False, freeze=False, xi_freeze=False, phi_freeze=False, detach=DETACH)
    if TOPK_FROZEN:
        assert model.V_phi is not None and getattr(model.cfg, 'vphi_field', 'routed') == 'routed', \
            'topk=frozen needs the routed pair force'
    # 2026-12-10 (the plain arm, companion_notes/layernorm/): the as-trained walk with ONE per-step operation held per
    # layer share, as in the two-layer switches table (The_Per_Layer_Flow_Test.md, section 3.2): walks=lnonce (the
    # projection once, at the share's end), quadfrozen (V_theta's low-rank quadratic at the share's first substep),
    # xifrozen (the context channels at the share's first substep). The three together are the per-layer flow.
    SWITCHES = {'lnonce': ('LayerNorm once', dict(TRAINED, ln_once=True)),
                'quadfrozen': ('quadratic frozen', dict(TRAINED, freeze=True)),
                'xifrozen': ('context frozen', dict(TRAINED, xi_freeze=True))}
    assert all(w in ('trained', 'flow', 'none', *SWITCHES) for w in WALKS), WALKS

    lines = [f'{"FLOW-C" if SEED is None else "FLOW-R"}, the per-layer flow: {KIND}  ...{FOLDER[-70:]}  (L = {L}, dt = {DT:g})',
             f'   {N_BATCH} x {BATCH} x {BLOCK} tokens (' + ("Cell 6b-7's batches" if SEED is None else f'batch seed {SEED}')
             + f'); policy hold; T = {T:g}' + ('' if MICRO == BATCH else f'; Gate 3 in forwards of {MICRO}')
             + ('; wells live: their quadratic and phi re-taken at every substep' if PMX and WELLS == 'live'
                else '; wells frozen: their quadratic at the share\'s first substep, phi at its first force evaluation'
                if PMX else '; occupation live: phi re-taken at every force evaluation' if PM and WELLS == 'live' else '')
             + ('; steps detached' if DETACH else '')
             + ("; V_phi's top-k selection held per layer share" if TOPK_FROZEN else '')
             + ('; router term off' if ROUTER_OFF else '')]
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
    d = float((logits(stack(L, FLOW)) - logits(stack(L, dict(TRAINED, router_off=ROUTER_OFF)))).abs().max()); ok &= d == 0.0
    say(f'CHECK  N={L}: per-layer flow vs the trained model{" with the router term off" if ROUTER_OFF else ""}, max |d logit| {d:.1e}')
    if ROUTER_OFF:     # descriptive: what dropping the router term does to the trained model
        d = float((logits(stack(L, dict(TRAINED, router_off=True))) - logits(stack(L, TRAINED))).abs().max())
        say(f'       N={L}: the router term off vs on, max |d logit| {d:.1e} (not a check)')
    for w in [w for w in WALKS if w in SWITCHES]:     # one step per layer: holding an operation per share changes nothing
        d = float((logits(stack(L, SWITCHES[w][1])) - logits(stack(L, TRAINED))).abs().max()); ok &= d == 0.0
        say(f'CHECK  N={L}: {SWITCHES[w][0]} vs the trained model, max |d logit| {d:.1e}')
    if DETACH:
        d = float((logits(stack(2 * L, FLOW))
                   - logits(split_stack(model, 2 * L, T / (2 * L), policy_index, **dict(FLOW, detach=False)))).abs().max())
        ok &= d == 0.0
        say(f'CHECK  N={2 * L}: per-layer flow, steps detached vs not, max |d logit| {d:.1e}')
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
    want = (L, L) + ((L if WELLS == 'frozen' else 0,) if PM else ()) + ((L if WELLS == 'frozen' else 4 * L,) if PMX else ())
    ok &= fresh == want
    say(f'CHECK  N={4 * L} per-layer flow: fresh quadratic / xi{" / phi" if PM else ""}{" / wells quadratic" if PMX else ""} = {fresh} (one per trained layer: {L}'
        + ('' if WELLS == 'frozen' else f'; the wells one per substep: {4 * L}' if PMX else '; phi never cached: 0') + ')')
    if TOPK_FROZEN:    # each layer's first substep takes its selections, the three after it reuse them
        ok &= st['tfresh'] > 0 and st['tlate'] == 3 * st['tfresh']
        say(f"CHECK  N={4 * L} per-layer flow: top-k selections taken / held = {st['tfresh']} / {st['tlate']} (three held for each taken)")
        # descriptive: in the live per-layer flow (selection re-taken), the share of each query's k sources at a later
        # substep that were also selected at the layer's first substep (split_stack topk_churn), on the check sequences
        with split_stack(model, 4 * L, T / (4 * L), policy_index, **dict(FLOW, topk_freeze=False, router_off=False),
                         topk_churn=True) as st_c, torch.enable_grad():
            model(x)
        for li in range(L):
            c = [v for l_, v in st_c['churn'] if l_ == li]
            say(f'       N={4 * L} live flow, layer {li}: sources kept from the first substep, mean {np.mean(c):.3f} '
                f'(per later substep: {", ".join(f"{v:.3f}" for v in c)}) (not a check)')
    if PMX or KIND in ('fo-ts', 'fob', 'sr3', 'gzh', 'code', 'owt'):
        # an independent implementation of the same flow: the model's inference mode, 4 substeps per layer
        flow8 = logits(stack(4 * L, FLOW))
        model.cfg.substeps_per_layer = 4
        cls = type(model)
        if WELLS == 'live':
            # the model's loop assigns a plain dict to _flow_ctx; this property hands the step a WellsLiveCtx instead
            assert '_flow_ctx' not in cls.__dict__
            cls._flow_ctx = property(lambda s: s.__dict__.get('_flow_ctx_live'),
                                     lambda s, v: s.__dict__.__setitem__('_flow_ctx_live',
                                                                         None if v is None else WellsLiveCtx(v)))
        try:
            with torch.enable_grad():
                sub4 = model(x)[0].detach()
        finally:
            model.cfg.substeps_per_layer = 1
            if WELLS == 'live':
                del cls._flow_ctx
                model.__dict__.pop('_flow_ctx_live', None)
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
    if FLOWLAYERS:
        def sched_for(layers, k=SUB):
            return [(li, DT / (k if li in layers else 1)) for li in range(L) for _ in range(k if li in layers else 1)]
        def logits_sched(sc):
            with split_stack(model, 0, None, policy_index, sched=sc, **FLOW), torch.enable_grad():
                return model(x)[0].detach()
        d = float((logits_sched(sched_for(set())) - logits(stack(L, TRAINED))).abs().max()); ok &= d == 0.0
        say(f'CHECK  flowlayers: no layer flowed vs the trained model, max |d logit| {d:.1e}')
        d = float((logits_sched(sched_for(set(range(L)))) - logits(stack(SUB * L, FLOW))).abs().max()); ok &= d == 0.0
        say(f'CHECK  flowlayers: every layer at {SUB} substeps vs the per-layer flow at N={SUB * L}, max |d logit| {d:.1e}')
        # the velocity across a change of step length: decoded after the flowed layer's last substep with its own
        # length, and at the next layer's input with the next length, it must be the same (h_prev re-encoded)
        mid = L // 2
        seen = []
        orig = model._fock_layer_step
        def rec(h, h_prev, r, sal, m_b, gamma, dt, layer_idx=0):
            out = orig(h, h_prev, r, sal, m_b, gamma, dt, layer_idx=layer_idx)
            seen.append((layer_idx, dt, h.detach(), h_prev.detach(), out[0].detach(), out[1].detach()))
            return out
        model._fock_layer_step = rec
        try:
            logits_sched(sched_for({mid}))
        finally:
            model._fock_layer_step = orig
        for a_, b_ in ((mid - 1, mid), (mid, mid + 1)):
            last = [e for e in seen if e[0] == a_][-1]; first = [e for e in seen if e[0] == b_][0]
            v_out = (last[4] - last[5]) / last[1]; v_in = (first[2] - first[3]) / first[1]
            d = float((v_out - v_in).norm() / v_in.norm().clamp_min(1e-12)); ok &= d < 1e-5
            say(f'CHECK  flowlayers: velocity from layer {a_} (dt {last[1]:g}) into layer {b_} (dt {first[1]:g}), rel |d v| {d:.1e}')
    if KNOB:
        # ---- the depth-knob walk (2026-12-10) ----
        import contextlib
        n_tr = L - 1
        KNOB = tuple(sorted(set(KNOB) | {n_tr}))
        if hasattr(model, 'reencode_velocity'):
            model.reencode_velocity = KNOB_REENC
        elif KNOB_REENC:
            raise SystemExit('reencode=1 needs the model file with the velocity fix (model.reencode_velocity)')
        say('   depth knob: velocity ' + ('re-encoded after layer 0 (reencode=1)' if KNOB_REENC
                                          else 'handed on unchanged after layer 0, as before the fix (reencode=0)'))
        def knob_logits(n):
            model.depth_walk = n
            try:
                return logits(contextlib.nullcontext())
            finally:
                model.depth_walk = None
        d = float((knob_logits(n_tr) - logits(contextlib.nullcontext())).abs().max()); ok &= d == 0.0
        say(f'CHECK  depth knob N={n_tr} (layer 0, then one step per layer) vs the trained model, max |d logit| {d:.1e}')
        for n in (4, 14):
            model.depth_walk = n
            plan = model._depth_walk_plan(1, L, None)
            model.depth_walk = None
            say(f'   plan N={n}: ' + ' '.join(f'({l},{dt_ / DT:.3g},{"-" if p is None else f"{p:.3g}"})' for l, dt_, p in plan)
                + '   (layer, dt / trained dt, depth position)')
        vt = model.V_theta
        c = vt.depth_code.detach()
        vt.set_active_layer(3); vt.set_active_position(3.0)
        e1 = torch.equal(vt._depth_code_now().detach(), c[3])
        vt.set_active_position(3.25)
        e2 = float((vt._depth_code_now().detach() - (0.75 * c[3] + 0.25 * c[4])).abs().max())
        vt.set_active_layer(L - 1)
        ok &= e1 and e2 < 1e-6
        say(f'CHECK  depth code: position 3.0 = code 3 bit for bit: {e1}; position 3.25 vs 0.75 code 3 + 0.25 code 4, max |d| {e2:.1e}')
        # the layer checkpoint's recompute in backward must take the same (interpolated) code as the forward
        xs, ys = torch.from_numpy(batches[0][0][:2, :64]), torch.from_numpy(batches[0][1][:2, :64])
        params = [p for p in model.parameters() if p.requires_grad]
        def loss_grads(ckpt, n=10):
            model.cfg.use_layer_checkpoint = ckpt
            model.depth_walk = n
            model.zero_grad(set_to_none=True)
            try:
                with torch.enable_grad():
                    _, lo = model(xs, ys)
                    lo.backward()
            finally:
                model.depth_walk = None
            return float(lo), [None if p.grad is None else p.grad.detach().clone() for p in params]
        _ck0 = model.cfg.use_layer_checkpoint
        try:
            l_ck, g_ck = loss_grads(True)
            l_no, g_no = loss_grads(False)
        finally:
            model.cfg.use_layer_checkpoint = _ck0
            model.zero_grad(set_to_none=True)
        gd = max(float((a - b).abs().max() / b.abs().max().clamp_min(1e-30)) for a, b in zip(g_ck, g_no)
                 if a is not None and b is not None)
        same_none = all((a is None) == (b is None) for a, b in zip(g_ck, g_no))
        dc = next(i for i, p in enumerate(params) if p is model.V_theta.depth_code)
        ok &= l_ck == l_no and gd < 1e-6 and same_none
        say(f'CHECK  depth knob N=10, layer checkpointing on vs off: loss {l_ck:.6f} vs {l_no:.6f}; '
            f'max rel |d grad| {gd:.1e} over {sum(a is not None for a in g_ck)} tensors '
            f'(depth code grad norm {float(g_no[dc].norm()):.3e})')
        # Cell 6's two-walk loss, taken from the notebook: KL 0 at the fine count, positive below, gradients finite
        src6 = [''.join(c_['source']) for c_ in nb['cells'] if ''.join(c_['source']).startswith('# == Cell 6: Training loop')][0]
        defs6 = [n_ for n_ in ast.parse(src6).body if isinstance(n_, ast.FunctionDef)
                 and n_.name in ('fock_coupling_reg', 'forward_with_vreg', 'knob_coarse_loss', 'knob_kl_weight')]
        assert len(defs6) == 4, [n_.name for n_ in defs6]
        import torch.nn.functional as F
        g.update(model=model, model_cfg=model.cfg, F=F, torch=torch)
        exec(compile(ast.Module(body=defs6, type_ignores=[]), 'Cell6_knob_defs', 'exec'), g)
        model.train()
        try:
            model.depth_walk, model.depth_walk_kinetic = 21, True
            fw = g['forward_with_vreg'](xs, ys, g['LAMBDA_V'], g['LAMBDA_FOCK_REG'], g['FOCK_REG_EPS'], keep_logits=True)
            ke = model.pop_kinetic_energy()
            if g['REGISTER_REPULSION']:
                model.pop_repulsion_loss()
            (fw[0] + 0.01 * ke).backward()
            t = F.log_softmax(fw[4].detach().float(), dim=-1)
            _, ce21, kl21 = g['knob_coarse_loss'](xs, ys, 21, t)
            lc, ce4, kl4 = g['knob_coarse_loss'](xs, ys, 4, t)
            lc.backward()
            model.depth_walk, model.depth_walk_kinetic = None, False
            fin = all(bool(torch.isfinite(p.grad).all()) for p in params if p.grad is not None)
        finally:
            model.depth_walk, model.depth_walk_kinetic = None, False
            model.eval()
            model.zero_grad(set_to_none=True)
        ok &= abs(float(kl21)) < 1e-6 and float(kl4) > 0 and fin and bool(torch.isfinite(ke))
        say(f'CHECK  Cell 6 two-walk loss (train mode, 2 x 64 tokens): fine N=21 LM {float(fw[1]):.4f}, KE {float(ke):.4g}; '
            f'coarse at N=21: KL {float(kl21):.1e}; coarse N=4: LM {float(ce4):.4f}, KL {float(kl4):.4f}; gradients finite: {fin}')
        # Cell 6's KL ramp, on Cell 0's own namespace with the screen's settings put in and restored after
        _sv = {k_: g.get(k_) for k_ in ('KNOB_KL_WEIGHT', 'KNOB_KL_RAMP_STEPS', 'KNOB_BRANCH_STEP')}
        try:
            g.update(KNOB_KL_WEIGHT=1.0, KNOB_KL_RAMP_STEPS=1000, KNOB_BRANCH_STEP=22500)
            w_ramp = [g['knob_kl_weight'](s_) for s_ in (22500, 22501, 23000, 23500, 30000)]
            g.update(KNOB_KL_RAMP_STEPS=0)
            w_off = g['knob_kl_weight'](22501)
            g.update(KNOB_KL_WEIGHT=_sv['KNOB_KL_WEIGHT'])
            with torch.no_grad():
                lh, ceh, klh = g['knob_coarse_loss'](xs, ys, 4, t, kl_weight=0.5)
            same = float(lh) == float(g['KNOB_COARSE_WEIGHT'] * ceh + 0.5 * klh)
        finally:
            g.update(_sv)
            model.depth_walk, model.depth_walk_kinetic = None, False
            model.zero_grad(set_to_none=True)
        ok &= w_ramp == [0.0, 0.001, 0.5, 1.0, 1.0] and w_off == 1.0 and same
        say(f'CHECK  Cell 6 KL ramp (1,000 steps from 22,500): weight at steps 22,500 / 22,501 / 23,000 / 23,500 / 30,000 = '
            f'{" / ".join(f"{w:g}" for w in w_ramp)}; ramp off: {w_off:g}; coarse loss applies the weight given: {same}')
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
    if PMX or PM or DETACH or TOPK_FROZEN:
        out['options'] = {**({'wells': WELLS} if PMX or PM else {}), 'detach': DETACH,
                          **({'topk': 'frozen', 'router': 'off' if ROUTER_OFF else 'on'} if TOPK_FROZEN else {})}
    stem = (f'refinement_flow_confirmation_{NAME}' + ('' if SEED is None else f'_seed{SEED}')
            + ('' if not CKPT else '_' + CKPT.split('_')[-2] if CKPT.endswith('_snap.pt') else ''))
    def save():
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f'{stem}_output.txt').write_text('\n'.join(lines) + '\n')
        (OUT / f'{stem}.json').write_text(json.dumps(out, indent=1))
    say(f'\nGATE 3: PPL at N steps of dt = T/N, then the penalty ln(PPL_N / PPL_{L}) in nats')
    for name, arm in ([w for w, k in ((('as trained', TRAINED), 'trained'), (('per-layer flow', FLOW), 'flow')) if k in WALKS]
                      + [SWITCHES[w] for w in WALKS if w in SWITCHES]):
        loss = {}
        for n in (NS if (SEED is None or name == 'per-layer flow') else (L, 4 * L)):
            loss[n] = ev(arm, n)
            print(f'      {name} N={n}: {np.exp(loss[n]):.2f}', flush=True)
        out['gate3'][name] = dict(loss)
        say(f'   {name:<15} PPL ' + '  '.join(f'N={n}:{np.exp(loss[n]):.2f}' for n in loss))
        say(f'   {"":<15} pen ' + '  '.join(f'N={n}:{loss[n] - loss[L]:.3f}' for n in loss if n != L))

    if KNOB:
        say(f'\nGATE 3, DEPTH KNOB: layer 0 as trained, then N steps of {n_tr} dt / N over layers 1..{n_tr}, the depth code '
            f'at each step\'s midpoint; penalty ln(PPL_N / PPL_{n_tr}) in nats; KE = sum over the steps after layer 0 of '
            f'mean_tokens |dh|^2 / (d tau), tau in layer units')
        kres, kke = {}, {}
        for n in KNOB:
            model.depth_walk, model.depth_walk_kinetic = n, True
            tot = tk = 0.0
            try:
                for xb_, yb_ in batches:
                    part, kpart = [], []
                    for i in range(0, BATCH, MICRO):
                        with torch.no_grad():
                            _, loss_ = model(torch.from_numpy(xb_[i:i + MICRO]), torch.from_numpy(yb_[i:i + MICRO]))
                        kpart.append(float(model.pop_kinetic_energy()))
                        part.append(float(loss_))
                    tot += sum(part) / len(part)
                    tk += sum(kpart) / len(kpart)
            finally:
                model.depth_walk, model.depth_walk_kinetic = None, False
            kres[n], kke[n] = tot / len(batches), tk / len(batches)
            print(f'      depth knob N={n}: {np.exp(kres[n]):.2f}  KE {kke[n]:.4g}', flush=True)
            out['knob'] = {'loss': dict(kres), 'ke': dict(kke)}
            save()
        say('   depth knob      PPL ' + '  '.join(f'N={n}:{np.exp(kres[n]):.2f}' for n in kres))
        say('                   pen ' + '  '.join(f'N={n}:{kres[n] - kres[n_tr]:.3f}' for n in kres if n != n_tr))
        say('                    KE ' + '  '.join(f'N={n}:{kke[n]:.4g}' for n in kke))

    if FLOWLAYERS:
        def ev_sched(sc):
            tot = 0.0
            with split_stack(model, 0, None, policy_index, sched=sc, **FLOW):
                for xb_, yb_ in batches:
                    part = []
                    for i in range(0, BATCH, MICRO):
                        with torch.enable_grad():
                            _, loss = model(torch.from_numpy(xb_[i:i + MICRO]), torch.from_numpy(yb_[i:i + MICRO]))
                        part.append(float(loss))
                    tot += sum(part) / len(part)
            return tot / len(batches)
        def parse(gr):
            return sorted({li for part in gr.split(',') for li in
                           (range(int(part.split('-')[0]), int(part.split('-')[1]) + 1) if '-' in part else [int(part)])})
        base = ev_sched(sched_for(set()))
        out['flowlayers'] = {'sub': SUB, 'base': base, 'groups': {}}
        say(f'\nFLOW BY LAYER: the per-layer flow at {SUB} substeps on the layers of a group, the others as trained; '
            f'penalty ln(PPL / PPL_trained) in nats; trained PPL {np.exp(base):.2f}')
        for gr in FLOWLAYERS:
            ls = parse(gr)
            fb0 = SVD_FALLBACK[0]
            loss = ev_sched(sched_for(set(ls)))
            out['flowlayers']['groups'][gr] = {'layers': ls, 'loss': loss, 'svd_fallback_batches': SVD_FALLBACK[0] - fb0}
            say(f'   layers {gr:<8} PPL {np.exp(loss):8.2f}   penalty {loss - base:+.4f}'
                + (f'   (SVD fallback in {SVD_FALLBACK[0] - fb0} batched solves)' if SVD_FALLBACK[0] > fb0 else ''))
            save()
    save()
    print(f'\nwrote {OUT}/{stem}_output.txt')
