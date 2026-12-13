#!/usr/bin/env python3
"""Sensitive dependence and the many-body part of each layer step (2026-12-13): calls LT1 to LT5 of
companion_notes/transformer/Laminar_or_Turbulent_The_Flow_Analogy.md, section 5.

    python3 flow_sensitivity.py OUTDIR {ff14|sr2|gpt2small} [threads=6] [eps=1e-4] [ndir=4] [windows=16] [chunk=16]
    python3 flow_sensitivity.py OUTDIR score          (reads flow_sensitivity_{ff14,sr2}.json, scores the calls)
    python3 flow_sensitivity.py OUTDIR {ff14|sr2|gpt2small} spread=1
                                                      (check run after the scoring: the spread std(h) by layer)

  ff14       the parameter-matched GPT-2 (semsimula_matched_gpt2_L8_h6_untied_ff5376, best checkpoint), as depth_smoothness.py
  sr2        SR2-NP-L8 (0.53B tokens, best checkpoint), through the ladder notebook's own cells (copy_split.ladder_model)
  gpt2small  OpenAI's GPT-2 small from the Hugging Face cache, for reference: no calls

Tokens: depth_smoothness.py's path set, 16 windows of 160 OpenWebText validation tokens at 300,000 + 700 i, read at
positions 32 to 159. Everything in float64.

Coordinates: n(h) = (h - mean(h)) / std(h) per token (the final LayerNorm without its affine part). A perturbation of token t
is eps * std(h_t) * u_t, u_t a random unit vector orthogonal to the constant vector and to n(h_t), so that n(h_t) moves by
eps * u_t to first order. SR2-NP-L8 carries its velocity as the pair (h, h_prev): both are shifted by the same amount, so the
position moves and the velocity does not. Central differences at eps, checked against eps / 10 on the first direction.

  growth: all read tokens perturbed together at the entry of layer l, ndir directions; at each later layer l',
      G = |n(H+) - n(H-)| / (2 eps |U|) over the read tokens; geometric mean over directions per window.
  share:  one layer step; at 16 tokens per window (positions 64, 70, ..., 154), the response of the token's update
      (state out minus state in, raw) to (a) its own perturbation alone, (b) all earlier tokens' perturbations together,
      each token perturbed by an independent random direction of the same relative size; the identity removed from (a).
      share = sum over tokens of |b|^2 / sum of (|a|^2 + |b|^2), per window.
  spread: std(h_l+1) / std(h_l) for each read token, the median over tokens, then over windows. A perturbation that layer l
      passed on unchanged would shrink by its inverse in normalized coordinates; set against G_l->l+1 it separates a layer's
      own response from the dilution by the state's growth.

Checks first, all exact (torch.equal): GPT-2: the hand-run blocks reproduce the model's per-block states. SR2-NP-L8: each
layer replayed from the inputs recorded in its own forward pass reproduces that layer's outputs, and the chain's end is
the stack's output."""
import json, math, resource, sys, time
from pathlib import Path
import numpy as np, torch

OUT = Path(sys.argv[1]).resolve(); WHICH = sys.argv[2]
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
OUT.mkdir(parents=True, exist_ok=True)
DBG = Path(__file__).resolve().parent
READ = slice(32, 160)
SHARE_TOK = list(range(64, 155, 6))
SR2_FOLDER = ('semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_'
              'L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn')
VAL = Path.home() / 'Downloads/semsimula_fock_gamma_sweep_aniso_gaussian_fockreg_d384/data/openwebtext_val_2M.npy'


def score():
    r = {k: json.load(open(OUT / f'flow_sensitivity_{k}.json')) for k in ('ff14', 'sr2')}
    G = {k: r[k]['summary']['G_0_to_L'] for k in r}
    g = r['ff14']['summary']['g_along']
    sh = {k: float(np.median(r[k]['summary']['share'][1:])) for k in r}
    calls = [('LT1', 'FF14 G_0->8 > 1', G['ff14'] > 1, f"{G['ff14']:.3f}"),
             ('LT2', 'SR2-NP-L8 G_0->8 <= 1', G['sr2'] <= 1, f"{G['sr2']:.3f}"),
             ('LT3', 'FF14 G_0->8 >= 2 x SR2-NP-L8', G['ff14'] >= 2 * G['sr2'], f"ratio {G['ff14'] / G['sr2']:.2f}"),
             ('LT4', 'FF14 g_l > 1 at every layer 1..7', all(v > 1 for v in g[1:]), ' '.join(f'{v:.2f}' for v in g)),
             ('LT5', 'FF14 share (median 1..7) >= 2 x SR2-NP-L8', sh['ff14'] >= 2 * sh['sr2'],
              f"{sh['ff14']:.3f} against {sh['sr2']:.3f}, ratio {sh['ff14'] / max(sh['sr2'], 1e-12):.2f}")]
    lines = [f'{c}  {what}: {"HIT" if ok else "MISS"}  ({val})' for c, what, ok, val in calls]
    (OUT / 'flow_sensitivity_calls.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if WHICH == 'score':
    score(); sys.exit(0)

assert WHICH in ('ff14', 'sr2', 'gpt2small'), WHICH
torch.set_num_threads(int(OPTS.get('threads', 6)))
EPS = float(OPTS.get('eps', 1e-4)); NDIR = int(OPTS.get('ndir', 4)); NWIN = int(OPTS.get('windows', 16))
CHUNK = int(OPTS.get('chunk', 16))
lines = []
say = lambda t: (lines.append(t), print(t, flush=True))
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


# ---------------------------------------------------------------- models: entry states, one layer step, the position
def gpt2_side():
    """Returns (L, entry(x) -> [state entering layer 0..L], step(l, state) -> state, pos(state), shift(state, d), rep(state, K),
    what, check(x) -> bool). The state is the residual stream."""
    import contextlib, io
    if WHICH == 'ff14':
        nb = DBG.parent / 'colab_matched_gpt2_baseline_openwebtext.ipynb'
        cells = [''.join(c['source']) for c in json.load(open(nb))['cells']]
        ck = torch.load(Path.home() / 'Downloads/semsimula_matched_gpt2_L8_h6_untied_ff5376/checkpoints/gpt2_baseline_best.pt',
                        map_location='cpu', weights_only=False)
        g = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec('import math, torch, torch.nn as nn, torch.nn.functional as F, numpy as np', g)
            exec(cells[4], g)
        c = ck['config']
        m = g['GPT2'](vocab_size=c['vocab_size'], d=c['d'], n_layers=c['n_layers'], n_heads=c['n_heads'], d_ff=c['d_ff'],
                      max_len=c['max_len'], dropout=0.0, tie_embeddings=c['tie_embeddings'])
        m.load_state_dict(ck['model_state_dict']); m.double().eval()
        what = f"FF14 gpt2_baseline_best.pt (step {ck['step']}, val {ck['val_ppl']:.3f})"
        blocks = list(m.blocks)
        embed = lambda x: m.tok_emb(x) + m.pos_emb(torch.arange(x.shape[1]).unsqueeze(0))
        A = [lambda h, b=b: b.attn(b.ln1(h)) for b in blocks]
        F_ = [lambda h, b=b: b.mlp(b.ln2(h)) for b in blocks]
        hook = lambda st: (lambda mod, a: st.append(a[0]))
        kw = {}
        run_own = lambda x: m(x)
    else:
        from transformers import GPT2LMHeadModel
        m = GPT2LMHeadModel.from_pretrained('gpt2', local_files_only=True, attn_implementation='eager'); m.double().eval()
        what = f"GPT-2 small (Hugging Face 'gpt2', {m.config.n_layer} layers, d = {m.config.n_embd})"
        tr = m.transformer; blocks = list(tr.h)
        embed = lambda x: tr.wte(x) + tr.wpe(torch.arange(x.shape[1]).unsqueeze(0))
        A = [lambda h, b=b: b.attn(b.ln_1(h))[0] for b in blocks]
        F_ = [lambda h, b=b: b.mlp(b.ln_2(h)) for b in blocks]
        hook = lambda st: (lambda mod, a, k: st.append(a[0] if a else k['hidden_states']))
        kw = {'with_kwargs': True}
        run_own = lambda x: m(x)
    for p in m.parameters():
        p.requires_grad_(False)
    L = len(blocks)

    def step(l, h):
        h = h + A[l](h)
        return h + F_[l](h)

    def entry(x):
        S = [embed(x)]
        for l in range(L):
            S.append(step(l, S[-1]))
        return S

    def check(x):
        st = []
        hk = [b.register_forward_pre_hook(hook(st), **kw) for b in blocks]
        try:
            run_own(x)
        finally:
            for k_ in hk:
                k_.remove()
        return all(torch.equal(a, b) for a, b in zip(st, entry(x)[:L]))
    return L, entry, step, (lambda s: s), (lambda s, d: s + d), (lambda s, K: s.expand(K, *s.shape[1:]).clone()), what, check


def sr2_side():
    """The state entering layer l is (h, h_prev, r, salience), as the model's own _fock_layer_step takes it; m_b, gamma and dt
    are recorded per window and repeated over the copies."""
    sys.path.insert(0, str(DBG))
    src = (DBG / 'copy_split.py').read_text(); src = src[:src.index("\nif MODE == 'nll':")]
    argv = sys.argv
    import tempfile
    sys.argv = ['copy_split.py', tempfile.mkdtemp(), 'probe', 'windows=1', f"threads={OPTS.get('threads', 6)}"]
    CS = {'__name__': 'copy_split', '__file__': str(DBG / 'copy_split.py')}; exec(compile(src, 'copy_split.py', 'exec'), CS)
    import verify_pm_switch as P_          # imported while argv names the temporary folder: its helpers write there
    sys.argv = argv
    _b = P_.build; got = {}

    def build(*a, **k):
        r = _b(*a, **k); got['m'] = r[0]; return r
    P_.build = build
    D = Path.home() / 'Downloads' / SR2_FOLDER / 'checkpoints'
    cf = [p.name for p in D.glob('fock_cfc_*_best.pt') if '_step' not in p.name]; assert len(cf) == 1, cf
    CS['ladder_model'](SR2_FOLDER, cf[0]); m = got['m']; m.double().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    L = m.cfg.L; orig = m._fock_layer_step; rec = {}

    def wrap(h, h_prev, r, salience, m_b, gamma, dt, layer_idx, **kw):
        o = orig(h, h_prev, r, salience, m_b, gamma, dt, layer_idx, **kw)
        rec['args'][int(layer_idx)] = (h.detach(), h_prev.detach(), r.detach(), salience.detach(), m_b.detach(), gamma, dt, kw)
        rec['out'][int(layer_idx)] = tuple(v.detach() for v in o)
        return o
    m._fock_layer_step = wrap
    osf = m._stack_forward

    def sf(h0, x, return_trajectory=False):
        o = osf(h0, x, return_trajectory); rec['hL'] = o[0].detach(); return o
    m._stack_forward = sf
    cst = {}

    def entry(x):
        rec['args'] = {}; rec['out'] = {}
        with torch.enable_grad():
            m(x)
        S = [rec['args'][l][:4] for l in range(L)] + [rec['out'][L - 1][:4]]
        cst['c'] = {l: rec['args'][l][4:] for l in range(L)}
        cst['rec'] = {'args': dict(rec['args']), 'out': dict(rec['out']), 'hL': rec['hL']}
        return S

    def step(l, s):
        mb, gamma, dt, kw = cst['c'][l]
        K = s[0].shape[0]
        mb = mb.expand(K, *mb.shape[1:])
        m._in_stack_forward = True; m._stack_j = l
        try:
            with torch.enable_grad():
                o = orig(s[0], s[1], s[2], s[3], mb, gamma, dt, l, **kw)
        finally:
            m._in_stack_forward = False; m._stack_j = None
        return tuple(v.detach() for v in o)

    def check(x):
        entry(x); rc = cst['rec']; ok = True
        for l in range(L):
            o = step(l, rc['args'][l][:4])
            ok &= all(torch.equal(a, b) for a, b in zip(o, rc['out'][l]))
        return ok and torch.equal(rc['out'][L - 1][0], rc['hL'])
    rep = lambda s, K: tuple(v.expand(K, *v.shape[1:]).clone() for v in s)
    shift = lambda s, d: (s[0] + d, s[1] + d, s[2], s[3])
    return L, entry, step, (lambda s: s[0]), shift, rep, f'SR2-NP-L8 {cf[0]}', check


L, entry, step, pos, shift, rep, WHAT, check = sr2_side() if WHICH == 'sr2' else gpt2_side()
torch.set_default_dtype(torch.float64)          # after the build: the models are built as trained, then cast
say(f'FLOW SENSITIVITY: {WHAT}; L = {L}; eps {EPS}; {NDIR} directions; {NWIN} windows; threads {torch.get_num_threads()}')


def nrm(h):
    c = h - h.mean(-1, keepdim=True)
    return c / c.pow(2).mean(-1, keepdim=True).sqrt()


def tangent(h, gen, n):
    """n fields of random unit vectors, one per token, orthogonal to the constant vector and to n(h); shape (n, T, d)."""
    u = torch.randn((n,) + tuple(h.shape[1:]), generator=gen, dtype=torch.float64)
    nh = nrm(h)[0]; nh = nh / nh.norm(dim=-1, keepdim=True)
    u = u - u.mean(-1, keepdim=True)
    u = u - (u * nh).sum(-1, keepdim=True) * nh
    return u / u.norm(dim=-1, keepdim=True)


def std(h):
    c = h - h.mean(-1, keepdim=True)
    return c.pow(2).mean(-1, keepdim=True).sqrt()[0]


val = np.load(VAL).astype(np.int64)
x0 = torch.from_numpy(val[300_000:300_160]).unsqueeze(0)
ok = check(x0)
say(f'CHECK  exact replay of every layer (and the stack output) from the recorded inputs: {ok}')
if not ok:
    (OUT / f'flow_sensitivity_{WHICH}_output.txt').write_text('\n'.join(lines) + '\nCHECKS FAILED\n'); sys.exit('checks failed')

if OPTS.get('spread') == '1':
    R = []
    for w in range(NWIN):
        x = torch.from_numpy(val[300_000 + 700 * w:300_000 + 700 * w + 160]).unsqueeze(0)
        s = np.array([std(pos(st))[READ, 0].numpy() for st in entry(x)])            # (L + 1, read tokens)
        R.append(np.median(s[1:] / s[:-1], axis=1))
    R = np.median(np.array(R), axis=0)
    say('spread growth by layer, std(h_l+1) / std(h_l), median over read tokens, then windows: ' + ' '.join(f'{v:.3f}' for v in R))
    say('dilution of a perturbation the layer passes on unchanged (the inverse): ' + ' '.join(f'{1 / v:.3f}' for v in R))
    (OUT / f'flow_sensitivity_{WHICH}_spread.txt').write_text('\n'.join(lines) + '\n'); sys.exit(0)

gen = torch.Generator().manual_seed(20261213)
res = {'growth': [], 'lin': [], 'share': [], 'own_gain': [], 'cross_gain': []}
t0 = time.time()
for w in range(NWIN):
    x = torch.from_numpy(val[300_000 + 700 * w:300_000 + 700 * w + 160]).unsqueeze(0)
    S = entry(x)
    # ---- growth: G[l][l'] for l' > l, per direction ----
    Gw = np.full((L, L + 1, NDIR), np.nan); Lw = np.full((L, L + 1), np.nan)
    for l in range(L):
        h = pos(S[l]); U = tangent(h, gen, NDIR); U[:, :READ.start] = 0
        sd = std(h)
        dirs = [(EPS, i, 1) for i in range(NDIR)] + [(EPS, i, -1) for i in range(NDIR)] + [(EPS / 10, 0, 1), (EPS / 10, 0, -1)]
        K = len(dirs)
        st = shift(rep(S[l], K), torch.stack([sg * e * sd * U[i] for e, i, sg in dirs]))
        nU = float(U[0].norm())
        for l2 in range(l, L):
            st = step(l2, st)
            nh = nrm(pos(st))[:, READ]
            for i in range(NDIR):
                Gw[l, l2 + 1, i] = float((nh[i] - nh[NDIR + i]).norm() / (2 * EPS * float(U[i].norm())))
            g10 = float((nh[2 * NDIR] - nh[2 * NDIR + 1]).norm() / (2 * EPS / 10 * nU))
            Lw[l, l2 + 1] = abs(g10 - Gw[l, l2 + 1, 0]) / Gw[l, l2 + 1, 0]
    res['growth'].append(Gw.tolist()); res['lin'].append(float(np.nanmax(Lw)))
    # ---- many-body share per layer ----
    shw, ogw, cgw = [], [], []
    for l in range(L):
        h = pos(S[l]); u = tangent(h, gen, 1)[0]; dh = std(h) * u          # (T, d), relative size 1
        pert = []
        for t in SHARE_TOK:
            own = torch.zeros_like(dh); own[t] = dh[t]
            cr = torch.zeros_like(dh); cr[:t] = dh[:t]
            pert += [own, cr]
        P = torch.stack(pert)                                                  # (2 * 16, T, d)
        resp = []
        for c0 in range(0, P.shape[0], CHUNK // 2):
            Pc = P[c0:c0 + CHUNK // 2]
            st = shift(rep(S[l], 2 * Pc.shape[0]), torch.cat([EPS * Pc, -EPS * Pc]))
            o = pos(step(l, st)); k = Pc.shape[0]
            resp.append((o[:k] - o[k:]) / (2 * EPS))
        R = torch.cat(resp)                                                    # J applied to each perturbation, (32, T, d)
        a2 = b2 = 0.0; og = cg = 0.0
        for j, t in enumerate(SHARE_TOK):
            ua = R[2 * j][t] - dh[t]                                           # the update's response to its own perturbation
            ub = R[2 * j + 1][t]                                               # ... to all earlier tokens' perturbations
            a2 += float(ua.pow(2).sum()); b2 += float(ub.pow(2).sum())
            og += float(ua.norm() / dh[t].norm()); cg += float(ub.norm() / dh[:t].norm())
        shw.append(b2 / (a2 + b2)); ogw.append(og / len(SHARE_TOK)); cgw.append(cg / len(SHARE_TOK))
    res['share'].append(shw); res['own_gain'].append(ogw); res['cross_gain'].append(cgw)
    say(f'  window {w + 1}/{NWIN}: G_0->L {np.exp(np.log(Gw[0, L]).mean()):.4f}; share by layer '
        + ' '.join(f'{v:.3f}' for v in shw) + f'; linearity {res["lin"][-1]:.1e}; {time.time() - t0:.0f} s; peak RSS {rss():.1f} GB')

# ---- summary: geometric mean over directions per window, median over windows ----
Gm = np.exp(np.log(np.array(res['growth'])).mean(-1))                         # (W, L, L + 1)
med = lambda a: float(np.nanmedian(a))
G = [[med(Gm[:, l, l2]) if l2 > l else None for l2 in range(L + 1)] for l in range(L)]
G0 = [1.0] + [G[0][l2] for l2 in range(1, L + 1)]
g_along = [G0[l + 1] / G0[l] for l in range(L)]
lam = [math.log(G[l][L]) / (L - l) for l in range(L)]
single = [G[l][l + 1] for l in range(L)]
share = [med(np.array(res['share'])[:, l]) for l in range(L)]
summ = dict(G_0_to_L=G[0][L], G_0_to=G0, g_along=g_along, lambda_from=lam, G_single=single, share=share,
            own_gain=[med(np.array(res['own_gain'])[:, l]) for l in range(L)],
            cross_gain=[med(np.array(res['cross_gain'])[:, l]) for l in range(L)],
            G_0_to_L_windows=[float(v) for v in Gm[:, 0, L]], linearity_max=max(res['lin']))
say(f'G_0->l (median over windows): ' + ' '.join(f'{v:.4f}' for v in G0))
say(f'growth at each layer along the perturbation from layer 0, g_l: ' + ' '.join(f'{v:.3f}' for v in g_along))
say(f'single-layer growth G_l->l+1: ' + ' '.join(f'{v:.3f}' for v in single))
say(f'finite-time exponent from layer l to the top, lambda_l: ' + ' '.join(f'{v:+.3f}' for v in lam))
say(f'many-body share by layer: ' + ' '.join(f'{v:.3f}' for v in share))
say(f"own and cross gains by layer: " + ' '.join(f'{a:.3f}/{b:.3f}' for a, b in zip(summ['own_gain'], summ['cross_gain'])))
say(f'G_0->L per window: ' + ' '.join(f'{v:.3f}' for v in summ['G_0_to_L_windows']))
say(f'linearity (eps against eps/10, largest relative difference): {summ["linearity_max"]:.1e}; {time.time() - t0:.0f} s; peak RSS {rss():.1f} GB')
json.dump(dict(what=WHAT, eps=EPS, ndir=NDIR, windows=NWIN, summary=summ, raw=res), open(OUT / f'flow_sensitivity_{WHICH}.json', 'w'))
(OUT / f'flow_sensitivity_{WHICH}_output.txt').write_text('\n'.join(lines) + '\n')
