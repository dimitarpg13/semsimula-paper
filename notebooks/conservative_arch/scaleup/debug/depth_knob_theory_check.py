"""Depth-knob theory check (2026-12-12; companion_notes/depth_ladder/depth_knob_theory/, part 7).

Measures, on an SR2-NP-L8-LN0 checkpoint or a depth-knob branch of it, the quantities the theory note's propositions
are stated in, on Cell 6b-7's 12 batches (4 x 512 tokens each, seed 20260920), for the depth-knob walk (the model's
depth_walk: layer 0's trained step, then N steps of tau = (L-1)/N layer units) at each count N:

  1. The coarse-fine decomposition (Proposition 2). For a reference walk r and another walk n, per token, with y the
     next token:
       dCE = log p_r(y) - log p_n(y)                                  the excess loss of n over r
       KL  = sum_v p_r(v) [log p_r(v) - log p_n(v)]                    KL(p_r || p_n)
       CAL = sum_v (1[v = y] - p_r(v)) [log p_r(v) - log p_n(v)]       the calibration term
     so that dCE = KL + CAL. References: the trained walk (N = L-1), the knob's fine walk (14) and the finest walk read.
  2. Top-1 calibration of every walk: 15 equal-width confidence bins (count, summed confidence, summed accuracy), ECE.
  3. The kinetic energy and its split (Propositions 6 and 7): per token, over the steps after layer 0, d the width,
       E   = sum_i |dh_i|^2 / (d tau)            the model's own depth_walk_kinetic term, checked against it
       END = |h_T - h_0|^2 / (d (L-1))           fixed by the walk's endpoints
       EXC = sum_i |dh_i - mean_i dh_i|^2 / (d tau)   the excess: zero iff the walk is straight at constant speed
       S2  = sum_i |dh_{i+1} - dh_i|^2 / d       squared second differences, at most 4 tau EXC (Proposition 7)
  4. Convergence in the count (Proposition 3): the end state's relative distance to each reference walk's,
       D = |h_T(n) - h_T(r)| / |h_T(r)| per token, with KL(p_r || p_n); the order p fitted to
       D(N) = C |tau_N^p - tau_r^p| over the counts in fit=..., r the finest count.
  5. Optional (line=n:r,...): the loss along the line between two walks' logits (Lemma 1),
       f(alpha) = mean CE(softmax(z_n + alpha (z_r - z_n))) for alpha in -0.5, -0.4, ..., 1.5,
     whose slope at alpha = 1 is minus the mean calibration term and whose curvature integrates to the KL.

Checks first: the walk at N = L-1 is the trained model bit for bit; the cross-entropy computed from the walk's logits
equals the model's own loss; the recorded kinetic energy equals the model's pop_kinetic_energy(); E = END + EXC for every
token; S2 <= 4 tau EXC for every token; dCE = KL + CAL with CAL from its own formula; Proposition 1 on Cell 6's
knob_coarse_loss (taken from the notebook, w = 0.3, beta = 1): its value equals (w + beta) CE(q~, p_c) - beta H(p_f)
with q~ = (w onehot + beta p_f) / (w + beta), and its gradient at the coarse logits is (w + beta)(p_c - q~) / (tokens).

Usage: python3 depth_knob_theory_check.py OUT_DIR FOLDER [ckpt=<file>] [name=<stem>] [counts=4,5,7,10,14,21,28,56]
       [refs=7,14,56] [fit=7,10,14,21,28] [threads=6] [batches=12] [line=4:7,14:7] [reencode=1]
  reencode=1 (default): carry the velocity across the change of step length after layer 0 (h_prev re-encoded for
    the new length, as split_stack does; companion_notes/depth_ladder/The_Velocity_Across_a_Change_of_Step.md).
    The model does this itself since 2026-12-12 (model.reencode_velocity, on by default); for an older model file
    a wrapper on the step does it. reencode=0 reads the walk as it ran before the fix (model.reencode_velocity
    off): h_prev handed on unchanged, so the first step after layer 0 reads v / tau, the walk arm KB trained on.
  FOLDER: the run folder under ~/Downloads (its tag builds the model, as copy_split.tag_repl does).
  ckpt: a file in FOLDER/checkpoints (default: the canonical <prefix>_best.pt).
"""
import ast, json, sys, time, types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BATCH, BLOCK, SEED6B7 = 4, 512, 20260920
NBINS = 15


def fit_order(taus, ds, tau_ref):
    """Least squares in log space of D = C |tau^p - tau_ref^p| over p in [0.05, 5]; returns (p, C, rms log residual)."""
    taus, ds = np.asarray(taus, float), np.asarray(ds, float)
    best = None
    for p in np.arange(0.05, 5.0001, 0.001):
        base = np.abs(taus ** p - tau_ref ** p)
        if np.any(base <= 0):
            continue
        r = np.log(ds) - np.log(base)
        lc = r.mean()
        rms = float(np.sqrt(((r - lc) ** 2).mean()))
        if best is None or rms < best[2]:
            best = (float(p), float(np.exp(lc)), rms)
    return best


if __name__ == '__main__':
    OUT = Path(sys.argv[1]); FOLDER = sys.argv[2]
    opt = lambda k, d=None: next((a[len(k) + 1:] for a in sys.argv[3:] if a.startswith(k + '=')), d)
    CKPT = opt('ckpt'); NAME = opt('name', 'knob-theory')
    COUNTS = tuple(sorted({int(n) for n in opt('counts', '4,5,7,10,14,21,28,56').split(',')}))
    REFS = tuple(int(n) for n in opt('refs', '7,14,56').split(','))
    FIT = tuple(int(n) for n in opt('fit', '7,10,14,21,28').split(','))
    THREADS = int(opt('threads', '6')); NB = int(opt('batches', '12'))
    LINES = tuple(tuple(int(v) for v in s.split(':')) for s in opt('line', '').split(',') if s)
    REENCODE = opt('reencode', '1') == '1'
    ALPHAS = np.round(np.arange(-0.5, 1.5001, 0.1), 2)
    assert set(REFS) <= set(COUNTS) and set(FIT) <= set(COUNTS), (REFS, FIT, COUNTS)
    assert all(r in REFS and n in COUNTS and n != r for n, r in LINES), ('line=n:r needs r among the refs', LINES)
    N_FINEST = max(COUNTS)

    here = Path(__file__).parent
    sys.argv = [sys.argv[0], str(OUT / 'harness')]
    sys.path.insert(0, str(here))
    import verify_pm_switch as P
    _src = (here / 'copy_split.py').read_text()
    _argv = list(sys.argv); sys.argv = ['copy_split.py', str(OUT / 'harness'), 'none', f'threads={THREADS}']
    CS = types.SimpleNamespace(**(lambda g: (exec(compile(_src[:_src.index("\nif MODE == 'nll':")], 'copy_split.py', 'exec'), g), g)[1])(
        {'__name__': 'copy_split', '__file__': str(here / 'copy_split.py')}))
    sys.argv = _argv
    repl, tag = CS.tag_repl(FOLDER)
    assert 'ln0' in tag.split('_') and 'ro' in tag.split('_'), f'the depth-knob walk is defined for the plain arm: {tag}'
    ck_dir = Path.home() / 'Downloads' / FOLDER / 'checkpoints'
    if not CKPT:
        _ck = [p.name for p in ck_dir.glob('fock_cfc_*_best.pt') if '_step' not in p.name]
        assert len(_ck) == 1, _ck
        CKPT = _ck[0]
    model, g, _ = P.build(FOLDER, repl, ckpt=CKPT)
    _meta = torch.load(str(ck_dir / CKPT), map_location='cpu', weights_only=False, mmap=True)
    STEP, VAL_PPL = int(_meta.get('step', -1)), float(_meta.get('val_ppl', float('nan')))
    del _meta
    model.to('cpu'); model.eval()
    L, D_W = model.cfg.L, model.cfg.d
    SPAN = L - 1
    N_TR = SPAN
    assert N_TR in COUNTS and N_TR in REFS, 'the trained count L-1 must be read and used as a reference'

    # the scaled-SVD retry of refinement_flow_confirmation.py, counted (the plain arm had none in training)
    SVD_FALLBACK = [0]
    for _cb in [m for n_, m in list(sys.modules.items()) if n_.split('.')[-1] == 'cfc_baoab' and hasattr(m, '_gram_eigh')]:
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

    if hasattr(model, 'reencode_velocity'):
        # the model re-encodes h_prev itself (the fix of 2026-12-12); reencode=0 switches it off
        model.reencode_velocity = REENCODE
    elif REENCODE:
        # an older model file: a wrapper on the step re-encodes h_prev where the step length changes; reset at
        # every stack pass
        _step0, _stack0 = model._fock_layer_step, model._stack_forward
        _vs = {'dt': None}
        def _step_re(h, h_prev, r, sal, m_b, gamma, dt, layer_idx=0, **kw):
            if _vs['dt'] is not None and dt != _vs['dt']:
                h_prev = h - (h - h_prev) * (dt / _vs['dt'])
            _vs['dt'] = dt
            return _step0(h, h_prev, r, sal, m_b, gamma, dt, layer_idx=layer_idx, **kw)
        def _stack_re(*a, **k):
            _vs['dt'] = None
            return _stack0(*a, **k)
        model._fock_layer_step, model._stack_forward = _step_re, _stack_re

    rng = np.random.default_rng(SEED6B7)
    batches = [g['get_batch'](g['val_ids'], BATCH, BLOCK, rng) for _ in range(12)][:NB]

    lines = [f'DEPTH-KNOB THEORY CHECK  ...{FOLDER[-70:]}',
             f'   checkpoint {CKPT[-40:]}  (step {STEP:,}, stored val PPL {VAL_PPL:.2f})',
             f"   {NB} x {BATCH} x {BLOCK} tokens (Cell 6b-7's batches, seed {SEED6B7}); counts {COUNTS}; references {REFS}; "
             f'L = {L}, d = {D_W}, walk span {SPAN} layer units after layer 0',
             '   velocity ' + ('re-encoded at the change of step length after layer 0 (reencode=1)' if REENCODE
                           else 'handed on as the model does (the walk reads v / tau after layer 0)')]
    say = lambda s='': (print(s, flush=True), lines.append(s))

    def walk(n, x, kinetic=False):
        """The depth-knob walk at n steps under no_grad, as Cell 6 runs it: embed, stack, logits. Returns the float32
        logits, the states after layer 0 and after every later step (n + 1 of them), and the model's own kinetic
        energy when kinetic."""
        model.depth_walk, model.depth_walk_kinetic = n, kinetic
        try:
            with torch.no_grad():
                h_l, traj = model._stack_forward(model._embed(x), x, return_trajectory=True)
                logits = model.compute_logits(h_l).float()
            ke = float(model.pop_kinetic_energy()) if kinetic else None
        finally:
            model.depth_walk, model.depth_walk_kinetic = None, False
        assert len(traj) == n + 2, (len(traj), n)
        return logits, torch.stack([t.float() for t in traj[1:]], 0), ke

    def kinetic_split(H, n):
        """Per token: E, END, EXC, S2 of the walk's states H [n + 1, B, T, d] (after layer 0, then each step)."""
        tau = SPAN / n
        dH = H[1:] - H[:-1]
        E = dH.pow(2).sum(-1).sum(0) / (D_W * tau)
        END = (H[-1] - H[0]).pow(2).sum(-1) / (D_W * SPAN)
        EXC = (dH - dH.mean(0, keepdim=True)).pow(2).sum(-1).sum(0) / (D_W * tau)
        S2 = ((dH[1:] - dH[:-1]).pow(2).sum(-1).sum(0) / D_W) if n > 1 else torch.zeros_like(E)
        return E, END, EXC, S2, tau

    # ---------------- checks ----------------
    ok = True
    xb, yb = batches[0]
    x, y = torch.from_numpy(xb[:2, :256]), torch.from_numpy(yb[:2, :256]).long()
    lg_w, H_w, ke_w = walk(N_TR, x, kinetic=True)
    with torch.no_grad():
        lg_m, loss_m = model(x, y)
    d0 = float((lg_w - lg_m.float()).abs().max()); ok &= d0 == 0.0
    say(f'CHECK  walk at N={N_TR} vs the trained model: max |d logit| {d0:.1e}')
    ce_w = F.cross_entropy(lg_w.reshape(-1, lg_w.shape[-1]), y.reshape(-1))
    d1 = abs(float(ce_w) - float(loss_m)); ok &= d1 < 1e-5
    say(f'CHECK  cross-entropy from the logits {float(ce_w):.6f} vs the model\'s loss {float(loss_m):.6f}: |d| {d1:.1e}')
    for n in (4, 14):
        _, H_c, ke_c = walk(n, x, kinetic=True)
        E, END, EXC, S2, tau = kinetic_split(H_c, n)
        r1 = abs(float(E.mean()) - ke_c) / ke_c
        r2 = float(((E - END - EXC).abs() / E.clamp_min(1e-12)).max())
        fb = float((S2 <= 4 * tau * EXC * (1 + 1e-5) + 1e-9).float().mean())
        ok &= r1 < 1e-5 and r2 < 1e-4 and fb == 1.0
        say(f'CHECK  N={n}: kinetic energy from the states vs the model\'s own, rel |d| {r1:.1e}; E = END + EXC, '
            f'max rel |d| {r2:.1e}; S2 <= 4 tau EXC on {fb:.0%} of tokens')
    # Proposition 1 on Cell 6's knob_coarse_loss
    nb = json.load(open(P.G.NB))
    src6 = [''.join(c_['source']) for c_ in nb['cells'] if ''.join(c_['source']).startswith('# == Cell 6: Training loop')][0]
    defs6 = [n_ for n_ in ast.parse(src6).body if isinstance(n_, ast.FunctionDef) and n_.name == 'knob_coarse_loss']
    assert len(defs6) == 1
    W_C, BETA = 0.3, 1.0
    _sv = {k_: g.get(k_) for k_ in ('KNOB_COARSE_WEIGHT', 'KNOB_KL_WEIGHT')}
    g.update(model=model, model_cfg=model.cfg, F=F, torch=torch, KNOB_COARSE_WEIGHT=W_C, KNOB_KL_WEIGHT=BETA)
    exec(compile(ast.Module(body=defs6, type_ignores=[]), 'Cell6_knob_coarse_loss', 'exec'), g)
    xs, ys = torch.from_numpy(xb[:2, :64]), torch.from_numpy(yb[:2, :64]).long()
    lg_f, _, _ = walk(14, xs)
    logp_t = F.log_softmax(lg_f, -1)
    holder = {}
    _orig_cl = model.compute_logits
    def _cl_leaf(h):
        z = _orig_cl(h).detach().float().requires_grad_(True)
        holder['z'] = z
        return z
    model.compute_logits = _cl_leaf
    try:
        with torch.enable_grad():
            lc, ce_c, kl_c = g['knob_coarse_loss'](xs, ys, 4, logp_t)
            lc.backward()
    finally:
        del model.compute_logits
        model.depth_walk, model.depth_walk_kinetic = None, False
        model.zero_grad(set_to_none=True)
        g.update(_sv)
    z = holder['z']
    with torch.no_grad():
        logp_c = F.log_softmax(z, -1)
        p_f = logp_t.exp()
        onehot = F.one_hot(ys, z.shape[-1]).float()
        q_mix = (W_C * onehot + BETA * p_f) / (W_C + BETA)
        val_mix = (W_C + BETA) * float(-(q_mix * logp_c).sum(-1).mean()) - BETA * float(-(p_f * logp_t).sum(-1).mean())
        g_pred = (W_C + BETA) * (logp_c.exp() - q_mix) / ys.numel()
    d2 = abs(float(lc) - val_mix) / abs(float(lc))
    d3 = float((z.grad - g_pred).abs().max() / g_pred.abs().max())
    ok &= d2 < 1e-5 and d3 < 1e-4
    say(f'CHECK  Proposition 1 on Cell 6\'s knob_coarse_loss (N=4 against N=14, 2 x 64 tokens, w {W_C}, beta {BETA}): '
        f'loss {float(lc):.6f} vs (w+beta) CE(q~, p_c) - beta H(p_f) {val_mix:.6f}, rel |d| {d2:.1e}; '
        f'gradient at the coarse logits vs (w+beta)(p_c - q~)/tokens, max rel |d| {d3:.1e}')
    say(f'-> checks {"PASS" if ok else "FAIL"}')
    if not ok:
        raise SystemExit(1)

    # ---------------- the readings ----------------
    walks = {n: {k: [] for k in ('ce', 'E', 'END', 'EXC', 'S2', 'S2_over_bound')} for n in COUNTS}
    calib = {n: {'count': np.zeros(NBINS), 'conf': np.zeros(NBINS), 'acc': np.zeros(NBINS)} for n in COUNTS}
    pairs = {(n, r): {k: [] for k in ('dce', 'kl', 'cal', 'cal_check', 'D', 'D2')} for r in REFS for n in COUNTS if n != r}
    order = sorted(COUNTS, key=lambda n: (n not in REFS, n))
    lines_f = {(n, r): [] for n, r in LINES}
    out = {'meta': dict(folder=FOLDER, ckpt=CKPT, step=STEP, val_ppl=VAL_PPL, counts=COUNTS, refs=REFS, fit=FIT,
                        reencode=REENCODE,
                        batches=NB, batch=BATCH, block=BLOCK, seed=SEED6B7, L=L, d=D_W, nbins=NBINS)}
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f'depth_knob_theory_{NAME}'

    def save():
        (OUT / f'{stem}_output.txt').write_text('\n'.join(lines) + '\n')
        (OUT / f'{stem}.json').write_text(json.dumps(out, indent=1))

    def pair_stats(pr, cur, refd, yy):
        """Walk cur against reference refd, both (logp, p or None, ce, end state): appends the batch means of dCE, KL,
        CAL and the end-state distance to pr, and the largest |dCE - KL - CAL| with CAL from its own formula."""
        logp, _, ce, hT = cur
        lp_r, p_r, ce_r, hT_r = refd
        diff = lp_r - logp
        kl = (p_r * diff).sum(-1)
        cal = diff.gather(-1, yy.unsqueeze(-1)).squeeze(-1) - kl
        cal_direct = ((F.one_hot(yy, diff.shape[-1]).float() - p_r) * diff).sum(-1)
        del diff
        dce = ce - ce_r
        dist = (hT - hT_r).norm(dim=-1) / hT_r.norm(dim=-1).clamp_min(1e-12)
        pr['dce'].append(float(dce.mean())); pr['kl'].append(float(kl.mean())); pr['cal'].append(float(cal.mean()))
        pr['cal_check'].append(float((dce - kl - cal_direct).abs().max()))
        pr['D'].append(float(dist.mean())); pr['D2'].append(float(dist.pow(2).mean()))

    t0 = time.time()
    for b, (xb_, yb_) in enumerate(batches):
        xx, yy = torch.from_numpy(xb_), torch.from_numpy(yb_).long()
        ref = {}
        for n in order:
            lg, H, _ = walk(n, xx)
            logp = F.log_softmax(lg, -1)
            del lg
            ce = -logp.gather(-1, yy.unsqueeze(-1)).squeeze(-1)
            conf, pred = logp.max(-1)
            conf = conf.exp(); acc = (pred == yy).float()
            bins = torch.clamp((conf * NBINS).long(), max=NBINS - 1)
            for k in range(NBINS):
                m = bins == k
                calib[n]['count'][k] += float(m.sum()); calib[n]['conf'][k] += float(conf[m].sum()); calib[n]['acc'][k] += float(acc[m].sum())
            E, END, EXC, S2, tau = kinetic_split(H, n)
            w_ = walks[n]
            w_['ce'].append(float(ce.mean())); w_['E'].append(float(E.mean())); w_['END'].append(float(END.mean()))
            w_['EXC'].append(float(EXC.mean())); w_['S2'].append(float(S2.mean()))
            w_['S2_over_bound'].append(float((S2 / (4 * tau * EXC).clamp_min(1e-30)).mean()) if n > 1 else 0.0)
            hT = H[-1]
            del H
            cur = (logp, None, ce, hT)
            for (ln, lr) in LINES:                       # the loss along the line from walk ln to reference lr
                if (ln == n and lr in ref) or (lr == n and ln in ref):
                    lp_n, lp_r = (logp, ref[lr][0]) if ln == n else (ref[ln][0], logp)
                    fa = []
                    for a in ALPHAS:
                        za = lp_n + float(a) * (lp_r - lp_n)
                        fa.append(float((torch.logsumexp(za, -1) - za.gather(-1, yy.unsqueeze(-1)).squeeze(-1)).mean()))
                        del za
                    lines_f[(ln, lr)].append(fa)
            for r, refd in ref.items():                  # n against every reference read so far
                pair_stats(pairs[(n, r)], cur, refd, yy)
            if n in REFS:                                # and every reference read so far against n
                cur = (logp, logp.exp(), ce, hT)
                for r, refd in ref.items():
                    pair_stats(pairs[(r, n)], refd, cur, yy)
                ref[n] = cur
            del cur, logp
        del ref
        el = time.time() - t0
        print(f'   batch {b + 1}/{NB} done, {el / 60:.1f} min, ~{el / (b + 1) * (NB - b - 1) / 60:.0f} min left', flush=True)
        out['walks'] = {str(n): v for n, v in walks.items()}
        out['pairs'] = {f'{n}|{r}': v for (n, r), v in pairs.items()}
        out['calib'] = {str(n): {k: v.tolist() for k, v in c.items()} for n, c in calib.items()}
        if LINES:
            out['lines'] = {'alpha': ALPHAS.tolist(), **{f'{n}|{r}': v for (n, r), v in lines_f.items()}}
        save()

    # ---------------- summary ----------------
    cal_max = max(max(v['cal_check']) for v in pairs.values())
    ok_cal = cal_max < 1e-3
    say(f'CHECK  dCE = KL + CAL with CAL from its own formula, every token of every pair: max |d| {cal_max:.1e} '
        f'({"PASS" if ok_cal else "FAIL"})')
    mean = lambda a: float(np.mean(a))
    se = lambda a: float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float('nan')
    say(f'\nWALKS: perplexity, penalty against N={N_TR}, kinetic energy and its split (means over tokens; '
        f'S2/bound = mean of S2 / (4 tau EXC), at most 1)')
    for n in COUNTS:
        w_ = walks[n]
        say(f'   N={n:>3}  PPL {np.exp(mean(w_["ce"])):8.2f}  pen {mean(w_["ce"]) - mean(walks[N_TR]["ce"]):+.4f}  '
            f'E {mean(w_["E"]):.4f}  END {mean(w_["END"]):.4f}  EXC {mean(w_["EXC"]):.4f}  '
            f'END/E {mean(w_["END"]) / mean(w_["E"]):.3f}  S2 {mean(w_["S2"]):.4f}  S2/bound {mean(w_["S2_over_bound"]):.3f}')
    say('\nECE (top-1, 15 bins): ' + '  '.join(
        f'N={n}:{float(np.sum(np.abs(c["acc"] - c["conf"])) / np.sum(c["count"])):.4f}' for n, c in calib.items()))
    say('\nDECOMPOSITION dCE = KL + CAL against each reference (nats, mean over tokens, +- standard error over the '
        f'{NB} batches); D = relative end-state distance')
    for r in REFS:
        say(f'   reference N={r}')
        for n in COUNTS:
            if n == r:
                continue
            pr = pairs[(n, r)]
            say(f'      N={n:>3}  dCE {mean(pr["dce"]):+.4f} +- {se(pr["dce"]):.4f}   KL {mean(pr["kl"]):.4f}   '
                f'CAL {mean(pr["cal"]):+.4f} +- {se(pr["cal"]):.4f}   D {mean(pr["D"]):.4f}   KL/D^2 '
                f'{mean(pr["kl"]) / mean(pr["D2"]):.3f}')
    fits = {}
    taus = {n: SPAN / n for n in COUNTS}
    fit_n = [n for n in FIT if n != N_FINEST]
    for qty in ('D', 'sqrtKL'):
        ys_ = [mean(pairs[(n, N_FINEST)]['D']) if qty == 'D' else np.sqrt(mean(pairs[(n, N_FINEST)]['kl'])) for n in fit_n]
        p_, c_, rms = fit_order([taus[n] for n in fit_n], ys_, taus[N_FINEST])
        loc = {f'{a}-{b_}': float(np.log(ys_[i] / ys_[i + 1]) / np.log(taus[a] / taus[b_]))
               for i, (a, b_) in enumerate(zip(fit_n[:-1], fit_n[1:]))}
        fits[qty] = {'p': p_, 'C': c_, 'rms_log': rms, 'counts': fit_n, 'ref': N_FINEST, 'local_slopes': loc}
        say(f'\nORDER from {qty} against N={N_FINEST} over N in {fit_n}: p = {p_:.3f}, C = {c_:.4g}, rms log residual {rms:.3f}; '
            f'local slopes ' + '  '.join(f'{k}:{v:.2f}' for k, v in loc.items()))
    out['fits'] = fits
    for (n, r), fb_ in lines_f.items():
        fm = np.mean(np.asarray(fb_), 0)
        i1 = int(np.argmin(np.abs(ALPHAS - 1.0)))
        slope = float((fm[i1 + 1] - fm[i1 - 1]) / (ALPHAS[i1 + 1] - ALPHAS[i1 - 1]))
        say(f'\nLINE from N={n} to N={r}: f(0) {fm[int(np.argmin(np.abs(ALPHAS)))]:.4f}, f(1) {fm[i1]:.4f}, '
            f'min {fm.min():.4f} at alpha {ALPHAS[int(fm.argmin())]:.1f}; slope at 1 (central) {slope:+.4f} '
            f'vs -CAL {-mean(pairs[(n, r)]["cal"]):+.4f}')
    out['checks'] = {'pass': bool(ok and ok_cal), 'cal_identity_max_abs': cal_max, 'svd_fallback_batches': SVD_FALLBACK[0]}
    say(f'\nSVD fallback in {SVD_FALLBACK[0]} batched solves; {(time.time() - t0) / 60:.1f} min for the readings')
    save()
    print(f'\nwrote {OUT}/{stem}_output.txt')
