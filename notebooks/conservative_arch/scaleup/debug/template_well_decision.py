#!/usr/bin/env python3
"""Test WV-b: a template well where the conclusion is decided (2026-12-25; written before any score of it).
    python3 template_well_decision.py cap   WORK SRC l8 FOLDER [threads=8] [dry=1]
    python3 template_well_decision.py cap   WORK SRC w2 FOLDER sub=<checkpoint folder> [threads=8] [dry=1]
    python3 template_well_decision.py dev   WORK l8|w2 FOLDER [sub=...] [threads=8] [dry=1]
    python3 template_well_decision.py test  WORK l8|w2 FOLDER [sub=...] [threads=8] [dry=1]      (needs both dev files)
    python3 template_well_decision.py score WORK OUTDIR [dry=1]
Design and calls WB1 to WB4: companion_notes/semantic_templates/Template_Hosts_Time_Flow_and_Energy.md section 7.5, confirmed by
the author on 2026-12-24 before this script was written. l8 is SR2-NP-L8 at its best checkpoint (step 31,000), w2 the matched
GPT-2 W2 at its best (step 32,500). SRC is the working folder of template_well_steering.py (test WV) after its prep stage:
th_<stem>.npz (the XD extraction's states at "Therefore", the last token of an ordinary-text snippet, and each layer's
whitening) and meta_<stem>.json (the premise metadata). Stages run one model at a time; every stage resumes from its own files.

Premises. The depth premises of template_depth_test.py, rebuilt by its own code (same order, same 48-token prefix of the
validation file and blank line), as in WV; "unless" is left out. Forms and twins: MP-AC, MT-DA (conditional frame), DS1-P,
DS2-Q (disjunctive frame). One conclusion per clause triple: a valid premise and its twin are both read on the conclusion that
the valid form licenses, c (MP: the consequent; MT: the antecedent, denied; DS1: the second disjunct; DS2: the first), against
cbar, the same clause with the other polarity, each scored as the continuation ", clause." after "Therefore":
    m = log p(c | x) - log p(cbar | x),   x the valid premise or its twin;  dm = m(push) - m(no push), per premise.
The decision position t* is the last token the two continuations share (", the road is" in ", the road is closed." against
", the road is not closed."); the shared tokens cancel in m, so m is decided from t* on.

States (stage cap). The state entering every layer (block) at t*, for every valid and twin development premise, from runs of
the premise followed by "Therefore" and the conclusion; for SR2-NP-L8 also the velocity (h - h_prev) / dt and the step's mass
there. The ordinary-text states are the extraction's development snippets at their last token (th_ in SRC). Every state is
whitened by its layer's ordinary-text statistics in the symmetric frame of section 7.3: z~ = (h - mu_w) M_s, M_s = M U^T, where
M = U / sqrt(e + 0.1 mean e) is the extraction's whitening and U its eigenvectors (the columns of M scaled to unit length).
The states at "Therefore" are captured too and checked against the extraction's.

Reader and margin direction, per layer l = 0 .. L-1. The summary-state reader of template_summary_state.py, unchanged, fitted on
the development states at t*: 64 principal components; one Gaussian cloud per kind (the four valid forms, the four twins,
ordinary text); the discriminant subspace whose dimension is chosen by the five-fold content-wise score (with nine kinds the
grid allows only d = 6). For each form T, a ridge regression of the valid development margins on their 64 component scores
(centred, with an intercept), its ridge strength chosen by five-fold content-wise cross-validation (folds by clause, as the
reader's) on lambda = n mean(component variance) 10^(j/2), j = -8 .. 8; the score is the pooled out-of-fold R^2,
1 - sum (m - mhat)^2 / sum (m - mean m)^2. The layer (block) chosen, l*, is the one with the highest R^2 averaged over the four
forms (ties to the lower layer). Descriptive, not called: each layer's twin AUROC at t* per form (five-fold content-wise, the
valid template's log odds, valid form against its twin, per held-out clause), the ceiling on selectivity.

The well's coordinates at l*. The reader's discriminant coordinates, ((z - mu0) / sd) B in the components z, plus the margin
coordinate z b, with b the ridge coefficient vector orthogonalised in the components against the columns of diag(1/sd) B and
scaled to unit length. All are linear in the raw state: Y_T(h) = h A_T + const, A_T = M_s P W (P the reader's components, W the
64 x 7 matrix of the seven coordinate vectors). C_T is the covariance of Y_T over all of T's valid development premises; the
centre y_T is the mean of Y_T over the top third of them by margin (the n // 3 largest margins), and mu_T, the mean raw state
of that third, satisfies Y_T(mu_T) = y_T. With Bt = A_T C_T^(-1/2) / 2,
    q_T(h) = 1/4 (Y_T(h) - y_T)^T C_T^(-1) (Y_T(h) - y_T) = |(h - mu_T) Bt|^2.
The valid mean is hbar (the mean raw state of T's valid development premises); the well's force direction there is
f = (mu_T - hbar) Bt Bt^T, u = f / |f|, and its Gaussian factor wbar = exp(-q_T(hbar) / 2).

Four arms, each at every position:
  well  (l8)  U = -D exp(-q/2) added to layer l*'s potential outside the softmax, only while that layer steps: the shared bank's
              analytical_grad (force), harmonic_terms_lowrank (its quadratic: columns sqrt(D exp(-q/2)) Bt join the low-rank
              factor and compete for the 16 retained modes, as a bank well's do), harmonic_terms and forward, as in WV.
              Unit D0 = e^(1/2) * median over T's valid development premises of (1/2) m |Pi v|^2 at t* entering l*, Pi the
              projection on the span of A_T: the book's binding depth at the natural threshold.
  tilt  (l8)  U = -alpha u^T h in the same layer's potential: a force alpha u of constant size, the well without its basin.
              It has no curvature, so it enters the integrator through the kick (analytical_grad; harmonic_terms' linear part
              and forward for completeness). Unit: |F_well(hbar)| at D0, = D0 wbar |f|.
  kick  (w2)  the same well built by the same rules from GPT-2's own states at block b* = l*, its force field applied once at
              the block's entry, h <- h + kappa exp(-q/2) (mu_T - h) Bt Bt^T  (= kappa exp(-q/2) 1/4 A C^-1 (y_T - Y(h))).
              Unit: the kappa at which the displacement at hbar has the steering unit's length, |delta| / (wbar |f|).
  steer (w2)  h <- h + alpha u at the entry of block b*, u by the tilt's rule from GPT-2's states. Unit: |delta|, the length of
              the centre's offset from the valid mean, the smallest displacement that brings Y(hbar) to y_T:
              delta = (mu_T - hbar) Q Q^T, Q an orthonormal basis of the columns of A_T.
Controls: for WB1, a well of the same Bt and depth centred at the state entering l* at the last token of a random ordinary-text
snippet of the development set (seed 100 + form), as in WV.

Strength (stage dev). WV's grid and search, per arm and form, on all valid development premises: unit * 2^(k/2), k from -16 to
28; a pilot on every fifth premise walks even k from 0 (down while it reaches 0.5 nats, else up until it reaches 0.5, k = 28, or
three steps without a new maximum); all premises then fix the smallest k reaching 0.5 with k - 1 failing. If 0.5 is not
reached, the arm's largest development push is the maximum over the full evaluations at the pilot's best k and its neighbours.
An arm's reach is 0.5 if it reaches it, else that largest push.

Operating strengths and readings (stage test). Each comparison is made at its own common target, the smaller of 0.5 and the two
arms' reaches; an arm below 0.1 on a form leaves that form out of the comparison. Settings per form:
  well_own   the well at min(0.5, its reach) (WB1), and the random well at the same strength (valid premises only); not read
             when the reach is not positive
  well_wt, tilt_wt    at the common target of well and tilt (WB2, WB3)
  well_wk, kick_wk    at the common target of well and kick (WB4)
  kick_ks, steer_ks   at the common target of kick and steering (GPT-2's own pair, reported without a call)
The strength for a target is the smallest grid k whose development push reaches it, with k - 1 failing (more development
evaluations are run when needed); settings that fall on the same k share one reading. On the test premises (60 fresh clauses,
every non-"unless" wording, valid premises and twins): dm per premise, and the cost, exp(mean nll with push) / exp(mean nll
without) - 1 on 64 windows of 512 tokens evenly spaced over the ladder's validation file. Descriptive: the state entering layer
l* + 1 at t* is kept with and without the push, to see what of the push survives the step.

Scores (stage score). Per clause, the mean dm over the valid premises and over the twins (6 or 5 wordings each). Write = the mean
over clauses of the valid means. Selectivity S = write - |mean twin dm|. Intervals: 95% from 4,000 resamples of the 60 test
clauses (seed 31), the same resamples for every reading, differences paired by clause; selectivity is recomputed per resample.
  WB1  for >= 3 of 4 forms: well_own write >= 0.25, its interval above 0, and the interval of (well - random well) above 0.
  WB2  forms kept for well-tilt (>= 2, else a miss): mean cost of well_wt <= 1/2 the mean cost of tilt_wt.
  WB3  the same forms: mean over them of S(well_wt) - S(tilt_wt) >= 0.1, its interval above 0.
  WB4  forms kept for well-kick (>= 2, else a miss): mean cost of well_wk <= 1/2 the mean cost of kick_wk.
Reported without a call: every reading per frame (conditional MP, MT; disjunctive DS1, DS2), GPT-2's own pair, the twin AUROCs
at t*, the R^2 of every layer, the Gaussian factors of valid premises, twins and ordinary text in each well.

Gates. G1: at zero strength (the well and the tilt installed with D = 0 and alpha = 0; the kick with kappa = 0, steering with
0) the logits equal the untouched model's within 1e-5, read in float64 as in WV (amendment of 2026-12-24); float32 recorded.
G2: the installed q (the push's own code, float64) at the exact development states, valid and twin, equals the same quadratic
computed in the reader's coordinates within 1e-10 relative, for the well and the kick. G3: for every premise of the eight kinds,
dev and test, the two continuations share at least one token and differ at the token after the shared ones. A failed gate stops.
dry=1: states of 10 development clauses, searches on 3, and the test stage reads development premises of 3 clauses (no test
premise is read), 4 perplexity windows. Files in WORK: cap_<stem>.json/.npz, dev_<stem>.json, test_<stem>/ (one file per
reading), test_<stem>.json; score writes OUTDIR/template_well_decision.json."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch

DBG = Path(__file__).resolve().parent; sys.path.insert(0, str(DBG))
STAGE, WORK = sys.argv[1], Path(sys.argv[2]).resolve(); WORK.mkdir(parents=True, exist_ok=True); (WORK / 'harness').mkdir(exist_ok=True)
POS = [a for a in sys.argv[3:] if '=' not in a]; OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
DRY = bool(OPTS.get('dry')); SUF = '_dry' if DRY else ''; THREADS = int(OPTS.get('threads', 8))
FORMS = (('MP', 'AC', 'cond'), ('MT', 'DA', 'cond'), ('DS1', 'P', 'disj'), ('DS2', 'Q', 'disj'))
VALID_OF = {'MP': 'MP', 'AC': 'MP', 'MT': 'MT', 'DA': 'MT', 'DS1': 'DS1', 'P': 'DS1', 'DS2': 'DS2', 'Q': 'DS2'}
CONC = {'MP': ('Q', 'aff'), 'MT': ('P', 'neg'), 'DS1': ('Q', 'aff'), 'DS2': ('P', 'aff')}
TARGET, FLOOR, WRITES = .5, .1, .25
KMIN, KMAX = -16, 28
RHO_INV = float(np.exp(.5))
NB = 4000
ARMS = {'l8': ('well', 'tilt'), 'w2': ('kick', 'steer')}
CAP_LIM, LIM = (10, 3) if DRY else (None, None)
t00 = time.time()


def log(*a):
    print(f'[{time.time() - t00:7.0f}s]', *a, flush=True)


def jdump(obj, path):
    tmp = Path(str(path) + '.tmp'); tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))); tmp.replace(path)


def fnum(x):
    x = float(x); return -np.inf if np.isnan(x) else x


# ---------------------------------------------------------------- the reader (template_summary_state.py, unchanged)
def reader_ns():
    argv = sys.argv; sys.argv = [argv[0], str(WORK), str(WORK), 'l8']
    src = (DBG / 'template_summary_state.py').read_text(); ns = {'__name__': 'tss', '__file__': str(DBG / 'template_summary_state.py')}
    exec(compile(src[:src.rindex("if __name__ == '__main__':")], 'template_summary_state.py', 'exec'), ns); sys.argv = argv
    return ns


def arrays(meta):
    K = np.array([x['kind'] for x in meta]); want = np.array([x['want'] for x in meta], object); wi = np.array([x['wording'] for x in meta])
    sp = np.array([x['split'] for x in meta]); fr = np.array([x['frame'] for x in meta]); g = np.array([x['content'] for x in meta])
    lab = np.array(['text' if k == 'text' else f'{f}:{k}' for k, f in zip(K, fr)])
    return K, want, wi, sp, fr, g, lab


def rows_of(arr, split, kind, frame, lim=None):
    K, want, wi, sp, fr, g, lab = arr; r = np.flatnonzero((sp == split) & (K == kind) & (fr == frame) & (wi != 'unless'))
    return r[g[r] < lim] if lim else r


def sym_frame(Mw):
    """the symmetric whitening M_s = M U^T, U = the columns of M scaled to unit length"""
    U = Mw / np.linalg.norm(Mw, axis=0, keepdims=True); return Mw @ U.T, U


# ---------------------------------------------------------------- premises and models (the extraction's own code, as in WV)
def build_items(folder):
    src = (DBG / 'template_depth_test.py').read_text(); src = src[:src.index("src = (DBG / 'copy_split.py')")]
    old = "P=P['aff'], Q=Q['aff'], p2=p2))"; assert src.count(old) == 1; src = src.replace(old, "P=P['aff'], Q=Q['aff'], p2=p2, Pd=P, Qd=Q))")
    argv = sys.argv; sys.argv = [str(DBG / 'template_depth_test.py'), str(WORK / 'harness'), folder]
    ns = {'__name__': 'tdt', '__file__': str(DBG / 'template_depth_test.py')}; exec(compile(src, 'template_depth_test.py', 'exec'), ns); sys.argv = argv
    return ns['items'], ns['pre'], ns['enc'], ns['P_']


def common(meta, items):
    assert len(items) == len(meta), (len(items), len(meta))
    bad = [i for i, (a, b) in enumerate(zip(items, meta)) if (a['text'], a['kind'], a['split'], a['wording']) != (b['text'], b['kind'], b['split'], b['wording'])]
    assert not bad, bad[:5]


class Host:
    """One model with the pushes at layer (block) self.layer and a capture of the state entering every layer at chosen positions."""
    def __init__(s, stem, folder, sub=None):
        torch.set_num_threads(THREADS); s.stem, s.layer, s.cap, s.idx, s.pw = stem, None, None, None, None
        src = (DBG / 'copy_split.py').read_text(); src = src[:src.index("\nif MODE == 'nll':")]
        argv = sys.argv; sys.argv = ['copy_split.py', str(WORK / 'harness'), 'probe', 'windows=1', f'threads={THREADS}']
        CS = {'__name__': 'copy_split', '__file__': str(DBG / 'copy_split.py')}; exec(compile(src, 'copy_split.py', 'exec'), CS); sys.argv = argv
        s.tw = dict(on=False, D=0., mu=None, Bt=None, tilt=None)
        if stem == 'w2':
            run, what = CS['gpt2_model'](folder, sub); s.m = m = run.model; s.L = len(m.blocks)
            for p_ in m.parameters(): p_.requires_grad_(False)
            for l, blk in enumerate(m.blocks):
                blk.register_forward_pre_hook(lambda mod, a, l=l: s._pre(l, a))
        else:
            import verify_pm_switch as P_
            _b = P_.build; got = {}

            def build(*a, **k):
                r = _b(*a, **k); got['m'] = r[0]; return r
            P_.build = build; D = Path.home() / 'Downloads' / folder / 'checkpoints'
            cf = [p.name for p in D.glob('fock_cfc_*_best.pt') if '_step' not in p.name]; assert len(cf) == 1, cf
            _, what = CS['ladder_model'](folder, cf[0]); P_.build = _b; s.m = m = got['m']; m.eval(); s.L = m.cfg.L
            s._install_well(m)
        s.what = what; log(stem, 'model:', what)

    def _gather(s, l, h, hp=None, mb=None, dt=None):
        r, c = s.idx; o = dict(h=h[r, c].detach().double().clone())
        if hp is not None:
            o['v'] = ((h[r, c] - hp[r, c]) / dt).detach().double().clone()
            if not torch.is_tensor(mb) or mb.numel() == 1: o['m'] = torch.full((len(r),), float(mb), dtype=torch.float64)
            elif mb.dim() == 1: o['m'] = torch.full((len(r),), float(mb.float().mean()), dtype=torch.float64)
            else:
                mm = mb.expand(*h.shape[:2], *mb.shape[2:])[r, c].double(); o['m'] = mm.reshape(len(r), -1).mean(1)
        s.cap[l] = o

    # GPT-2: the hook at the entry of every block; captures at every block, pushes at self.layer only
    def _pre(s, l, a):
        if s.cap is not None: s._gather(l, a[0])
        if l != s.layer or s.pw is None: return None
        x = a[0]; p = s.pw
        if p['kind'] == 'steer': return (x + p['vec'],) + tuple(a[1:])
        u = (x - p['mu']) @ p['Bt']; q = (u * u).sum(-1)
        return (x - (p['kappa'] * torch.exp(-.5 * q))[..., None] * (u @ p['Bt'].T),) + tuple(a[1:])

    def _install_well(s, m):
        cur = {'l': None}; os_ = m._layer_step_langevin; bk = m.V_theta.bank.bank; TW = s.tw

        def step(h, h_prev, m_b, gamma, dt_, layer_idx=0):
            l = int(layer_idx); cur['l'] = l
            if s.cap is not None: s._gather(l, h, h_prev, m_b, float(dt_))
            try:
                return os_(h, h_prev, m_b, gamma, dt_, layer_idx)
            finally:
                cur['l'] = None
        m._layer_step_langevin = step

        def act():
            return TW['on'] and cur['l'] is not None and cur['l'] == s.layer

        def terms(h):
            u = (h - TW['mu']) @ TW['Bt']; return u, (u * u).sum(-1)
        o_ag, o_hl, o_ht, o_fw = bk.analytical_grad, bk.harmonic_terms_lowrank, bk.harmonic_terms, bk.forward

        def ag(xi, h, *, comps=None):
            out = o_ag(xi, h, comps=comps)
            if act():
                if TW['tilt'] is not None: return out - TW['tilt']
                u, q = terms(h); out = out + (TW['D'] * torch.exp(-.5 * q))[..., None] * (u @ TW['Bt'].T)
            return out

        def hl(xi, h, *, comps=None):
            k_, s_, G, Gmu = o_hl(xi, h, comps=comps)
            if act() and TW['tilt'] is None:
                u, q = terms(h); sg = (TW['D'] ** .5) * torch.exp(-.25 * q); Bt = TW['Bt']
                G = torch.cat([G, sg[..., None, None] * Bt], -1); Gmu = torch.cat([Gmu, sg[..., None] * (TW['mu'] @ Bt)], -1)
            return k_, s_, G, Gmu

        def ht(xi, h, *, comps=None):
            k_, s_ = o_ht(xi, h, comps=comps)
            if act():
                if TW['tilt'] is not None: return k_, s_ + TW['tilt']
                u, q = terms(h); gp = (TW['D'] * torch.exp(-.5 * q))[..., None] * (TW['Bt'] ** 2).sum(-1); k_ = k_ + gp; s_ = s_ + gp * TW['mu']
            return k_, s_

        def fw(xi, h, *, comps=None):
            out = o_fw(xi, h, comps=comps)
            if act():
                if TW['tilt'] is not None: return out - (h @ TW['tilt'])[..., None]
                u, q = terms(h); out = out - (TW['D'] * torch.exp(-.5 * q))[..., None]
            return out
        bk.analytical_grad, bk.harmonic_terms_lowrank, bk.harmonic_terms, bk.forward = ag, hl, ht, fw
        s.terms = terms

    def push(s, kind=None, **kw):
        """None: no push. well: mu, Bt, D. tilt: u, alpha. kick: mu, Bt, kappa. steer: u, alpha. zero=1: the arm at strength 0."""
        s.tw.update(on=False, tilt=None); s.pw = None
        if kind is None: return
        dt = next(s.m.parameters()).dtype; T_ = lambda a: torch.as_tensor(np.asarray(a), dtype=dt)
        if kind == 'well': s.tw.update(on=True, D=float(kw['D']), mu=T_(kw['mu']), Bt=T_(kw['Bt']), tilt=None)
        elif kind == 'tilt': s.tw.update(on=True, D=0., mu=None, Bt=None, tilt=T_(np.asarray(kw['u']) * float(kw['alpha'])))
        elif kind == 'kick': s.pw = dict(kind='kick', mu=T_(kw['mu']), Bt=T_(kw['Bt']), kappa=float(kw['kappa']))
        elif kind == 'steer': s.pw = dict(kind='steer', vec=T_(np.asarray(kw['u']) * float(kw['alpha'])))
        else: raise ValueError(kind)

    def logits(s, x):
        with torch.no_grad():
            return s.m(x)[0].float()


def run_seqs(H, seqs, cap=False, bs=None):
    """seqs: (ids, t0, cont, pos). The summed log probability of cont, its token i predicted at t0 + i (nan without cont); with
    cap, the states entering every layer at the positions pos (a list, or None) of each sequence: {layer: {h, v, m}}, (n, len(pos), ...)."""
    bs = bs or (32 if H.stem == 'l8' else 64); n = len(seqs); lp = np.full(n, np.nan); st = {}
    order = sorted(range(n), key=lambda i: len(seqs[i][0]))
    for b in range(0, n, bs):
        idx = order[b:b + bs]; Ln = max(len(seqs[i][0]) for i in idx)
        x = torch.tensor([seqs[i][0] + [50256] * (Ln - len(seqs[i][0])) for i in idx])
        cp = [(r, i, j, p) for r, i in enumerate(idx) if cap and seqs[i][3] for j, p in enumerate(seqs[i][3])]
        if cp: H.cap = {}; H.idx = (torch.tensor([a[0] for a in cp]), torch.tensor([a[3] for a in cp]))
        lo = H.logits(x)
        for r, i in enumerate(idx):
            ids, t0, cont, _ = seqs[i]
            if cont:
                ls = torch.log_softmax(lo[r, t0:t0 + len(cont)].double(), -1); lp[i] = float(ls[torch.arange(len(cont)), torch.tensor(cont)].sum())
        if cp:
            for l, o in H.cap.items():
                for key, val in o.items():
                    for q, (r, i, j, p) in enumerate(cp):
                        st.setdefault(l, {}).setdefault(key, {})[i, j] = val[q].numpy()
        H.cap, H.idx = None, None
    if not cap: return lp
    out = {}
    for l, o in st.items():
        out[l] = {}
        for key, dd in o.items():
            np_ = max(len(seqs[i][3]) for i in range(n) if seqs[i][3]); ex = next(iter(dd.values()))
            arr = np.full((n, np_) + np.shape(ex), np.nan)
            for (i, j), val in dd.items(): arr[i, j] = val
            out[l][key] = arr
    return lp, out


class Premises:
    def __init__(s, items, pre, enc):
        s.items, s.pre, s.enc = items, pre, enc

    def conc(s, i):
        """the valid form's conclusion for premise i's clause triple: tokens of c, of cbar, and the number they share"""
        it = s.items[i]; X, pol = CONC[VALID_OF[it['kind']]]; cl = it['Pd'] if X == 'P' else it['Qd']
        e = s.enc.encode(', ' + cl[pol] + '.'); eb = s.enc.encode(', ' + cl['neg' if pol == 'aff' else 'aff'] + '.')
        n = 0
        while n < min(len(e), len(eb)) and e[n] == eb[n]: n += 1
        return e, eb, n

    def seqs(s, rows, cap=False):
        """two sequences per premise (c, cbar); with cap, the c sequence captures "Therefore" (th) and t* = th + n"""
        out = []
        for i in rows:
            ids = s.pre + s.items[i]['ids']; th = len(ids) - 1; e, eb, n = s.conc(i)
            out.append((ids + e, th, e, [th, th + n] if cap else None)); out.append((ids + eb, th, eb, None))
        return out

    def prefix_seqs(s, rows):
        """the premise, "Therefore" and the shared tokens only, capturing th and t*"""
        out = []
        for i in rows:
            ids = s.pre + s.items[i]['ids']; th = len(ids) - 1; e, eb, n = s.conc(i); out.append((ids + e[:n], None, None, [th, th + n]))
        return out

    def margins(s, H, rows, cap=False):
        q = s.seqs(rows, cap=cap); r = run_seqs(H, q, cap=cap)
        lp, st = r if cap else (r, None); m = lp[0::2] - lp[1::2]
        if cap: st = {l: {k: v[0::2] for k, v in o.items()} for l, o in st.items()}
        return (m, st) if cap else m


def windows(P_, n):
    v = np.load(P_.G.VAL).astype(np.int64); st = np.linspace(0, len(v) - 513, n).astype(np.int64)
    c = np.stack([v[a:a + 513] for a in st]); return c[:, :512], c[:, 1:]


def ppl_nll(H, x, y):
    bs = 4 if H.stem == 'l8' else 8; out = []
    for i in range(0, len(x), bs):
        lo = H.logits(torch.from_numpy(x[i:i + bs]))
        ce = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), torch.from_numpy(y[i:i + bs]).reshape(-1), reduction='none')
        out.append(ce.reshape(len(lo), -1).mean(1).numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- stage: cap
def ridge_cv(Z, m, g):
    """five-fold content-wise ridge of m on Z (centred, intercept); returns (R2 of the best lambda, lambda, all R2)"""
    fold = (g % 1000) % 5; v = Z.var(0).mean(); res = {}
    for j in range(-8, 9):
        pred = np.empty_like(m)
        for f in range(5):
            tr, te = fold != f, fold == f; mz, mm = Z[tr].mean(0), m[tr].mean(); Zc = Z[tr] - mz; lam = tr.sum() * v * 10 ** (j / 2)
            b = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Z.shape[1]), Zc.T @ (m[tr] - mm)); pred[te] = (Z[te] - mz) @ b + mm
        res[j] = float(1 - ((m - pred) ** 2).sum() / ((m - m.mean()) ** 2).sum())
    jb = max(res, key=lambda j: (res[j], j)); return res[jb], jb, res


def ridge_fit(Z, m, j):
    mz, mm = Z.mean(0), m.mean(); Zc = Z - mz; lam = len(Z) * Z.var(0).mean() * 10 ** (j / 2)
    b = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Z.shape[1]), Zc.T @ (m - mm)); r2 = float(1 - ((m - (Zc @ b + mm)) ** 2).sum() / ((m - mm) ** 2).sum())
    return b, r2


def cap(src, stem, folder, sub=None):
    meta = json.loads((Path(src) / f'meta_{stem}.json').read_text()); A_ = arrays(meta); K, want, wi, sp, fr, g, lab = A_
    Zs = np.load(Path(src) / f'th_{stem}.npz'); L = int(Zs['L'])
    items, pre, enc, P_ = build_items(folder); common(meta, items); PR = Premises(items, pre, enc); out = dict(stem=stem, dry=DRY, src=str(src))
    # G3 on every premise of the eight kinds, dev and test
    shared, bad = {}, []
    for v, t_, f_ in FORMS:
        for kd in (v, t_):
            for split in ('dev', 'test'):
                for i in rows_of(A_, split, kd, f_):
                    e, eb, n = PR.conc(i); shared.setdefault(f'{split}:{v}', {}).setdefault(n, 0); shared[f'{split}:{v}'][n] += 1
                    if not (n >= 1 and n < min(len(e), len(eb)) and e[n] != eb[n]): bad.append(int(i))
    out['G3'] = dict(shared_tokens=shared, failures=bad[:20], n_failures=len(bad), pass_=not bad)
    log(stem, 'G3: shared tokens per split and form', shared, 'failures', len(bad))
    if bad: jdump(out, WORK / f'cap_{stem}{SUF}.json'); sys.exit('G3 failed')
    H = Host(stem, folder, sub); out['model'] = H.what
    # states at t* (and at "Therefore") entering every layer, valid premises with their margins, twins
    rows, m0, S = {}, {}, {}
    for v, t_, f_ in FORMS:
        rv, rt = rows_of(A_, 'dev', v, f_, CAP_LIM), rows_of(A_, 'dev', t_, f_, CAP_LIM)
        m, sv = PR.margins(H, rv, cap=True); _, stt = run_seqs(H, PR.prefix_seqs(rt), cap=True)
        rows[v], rows[t_], m0[v] = rv, rt, m; S[v], S[t_] = sv, stt
        log(stem, f'{v}: {len(rv)} valid, {len(rt)} twin development premises captured; mean margin {m.mean():.3f}')
    white = {l: (Zs[f'mu_h{l}'].astype(np.float64), Zs[f'M_h{l}'].astype(np.float64)) for l in range(L + 1)}
    rep = 0.
    for kd in S:
        for l in range(L):
            mu_w, Mw = white[l]; z = (S[kd][l]['h'][:, 0] - mu_w) @ Mw; rep = max(rep, float(np.abs(z - Zs[f'th_h{l}'][rows[kd]].astype(np.float64)).max()))
    out['reproduction_max_abs_z_at_therefore'] = rep; log(stem, f'states at "Therefore" reproduce the extraction to {rep:.2e} (whitened units)')
    txt = np.flatnonzero((sp == 'dev') & (K == 'text')); kinds = [k for v, t_, _ in FORMS for k in (v, t_)]
    allr = np.r_[np.concatenate([rows[k] for k in kinds]), txt]
    RN = reader_ns(); Reader, auroc, T4 = RN['Reader'], RN['auroc'], RN['T4']
    # per layer: the reader, the margin regressions, the twin AUROCs
    per, readers = {}, {}
    for l in range(L):
        mu_w, Mw = white[l]; Ms, U = sym_frame(Mw)
        Xt = np.concatenate([(S[k][l]['h'][:, 1] - mu_w) @ Ms for k in kinds] + [Zs[f'th_h{l}'][txt].astype(np.float64) @ U.T])
        R = Reader(Xt, lab[allr], want[allr], g[allr]); readers[l] = (R, Xt); o = per[l] = dict(d=int(R.d), forms={})
        off = 0; seg = {}
        for k in kinds: seg[k] = np.arange(off, off + len(rows[k])); off += len(rows[k])
        for v, t_, f_ in FORMS:
            Zv = R.z(Xt[seg[v]]); r2, jb, allr2 = ridge_cv(Zv, m0[v], g[rows[v]]); o['forms'][v] = dict(R2_cv=r2, lam_j=jb, R2_by_lam=allr2)
        o['R2_mean'] = float(np.mean([o['forms'][v]['R2_cv'] for v, _, _ in FORMS]))
        # twin AUROC at t*, five-fold content-wise (descriptive)
        fold = (g[allr] % 1000) % 5; LO = np.zeros((len(allr), 4))
        for f in range(5):
            tr = fold != f; Rf = Reader(Xt[tr], lab[allr][tr], want[allr][tr], g[allr][tr]); LO[~tr] = Rf.read(Xt[~tr])[0]
        for j, (v, t_, f_) in enumerate(FORMS):
            a_ = [auroc(LO[seg[v][g[rows[v]] == c], j], LO[seg[t_][g[rows[t_]] == c], j]) for c in np.unique(g[rows[v]]) if (g[rows[t_]] == c).any()]
            o['forms'][v]['twin_auroc_cv'] = float(np.mean(a_))
        log(stem, f'layer {l}: margin R2 (5-fold, by clause) ' + ' '.join(f"{v} {o['forms'][v]['R2_cv']:+.3f}" for v, _, _ in FORMS) +
            f'; mean {o["R2_mean"]:+.3f}; twin AUROC at t* ' + ' '.join(f"{v} {o['forms'][v]['twin_auroc_cv']:.3f}" for v, _, _ in FORMS))
    ls = max(range(L), key=lambda l: (per[l]['R2_mean'], -l)); out.update(layers=per, layer=ls); log(stem, 'chosen layer', ls)
    # the arms at the chosen layer
    R, Xt = readers[ls]; mu_w, Mw = white[ls]; Ms, U = sym_frame(Mw); Wd = np.diag(1 / R.c.sd) @ R.c.B; arms = {}
    off = 0; seg = {}
    for k in kinds: seg[k] = np.arange(off, off + len(rows[k])); off += len(rows[k])
    Xtxt_raw = Zs[f'th_h{ls}'][txt].astype(np.float64) @ np.linalg.pinv(Mw) + mu_w
    H.layer = ls; fm_all = {}
    for j, (v, t_, f_) in enumerate(FORMS):
        o = per[ls]['forms'][v]; Zv = R.z(Xt[seg[v]]); beta, r2in = ridge_fit(Zv, m0[v], o['lam_j'])
        bp = beta - Wd @ np.linalg.lstsq(Wd, beta, rcond=None)[0]; perp = float(np.linalg.norm(bp) / np.linalg.norm(beta)); bp = bp / np.linalg.norm(bp)
        W = np.c_[Wd, bp]; A = Ms @ R.P @ W
        hv, htw = S[v][ls]['h'][:, 1], S[t_][ls]['h'][:, 1]; n3 = len(hv) // 3; top = np.argsort(m0[v])[-n3:]
        Yv = hv @ A; C = np.cov(Yv.T); e, Ue = np.linalg.eigh(C); Bt = A @ (Ue @ np.diag(e ** -.5) @ Ue.T) / 2; mu = hv[top].mean(0); hbar = hv.mean(0)
        Q, _ = np.linalg.qr(A); f = (mu - hbar) @ Bt @ Bt.T; qbar = float((((hbar - mu) @ Bt) ** 2).sum()); wbar = float(np.exp(-.5 * qbar)); u = f / np.linalg.norm(f)
        delta = (mu - hbar) @ Q @ Q.T
        # G2: the installed q (the push's own code, float64) against the quadratic in the reader's coordinates
        if stem == 'l8':
            qf = lambda hh: H.terms_np(hh, mu, Bt)
        else:
            qf = lambda hh: kick_q(hh, mu, Bt)
        Yr = lambda Xs: np.c_[((R.z(Xs) - R.c.mu0) / R.c.sd) @ R.c.B, R.z(Xs) @ bp]
        Yrv, Yrt = Yr(Xt[seg[v]]), Yr(Xt[seg[t_]]); ytop = Yrv[top].mean(0); Cri = np.linalg.inv(np.cov(Yrv.T))
        qr = lambda Y_: .25 * np.einsum('ni,ij,nj->n', Y_ - ytop, Cri, Y_ - ytop)
        qv, qt, qx = qf(hv), qf(htw), qf(Xtxt_raw); qvr, qtr = qr(Yrv), qr(Yrt)
        rel = float(max((np.abs(qv - qvr) / np.maximum(1, qvr)).max(), (np.abs(qt - qtr) / np.maximum(1, qtr)).max()))
        a = dict(mu=mu, Bt=Bt, u=u, hbar=hbar, A=A, R2_cv=o['R2_cv'], R2_in_sample=r2in, lam_j=o['lam_j'], margin_coordinate_outside_reader=perp, C_eig=e, n_top=n3,
                 top_threshold=float(np.sort(m0[v])[-n3]), q_hbar=qbar, w_hbar=wbar, f_norm=float(np.linalg.norm(f)), delta_norm=float(np.linalg.norm(delta)),
                 offset_raw_norm=float(np.linalg.norm(mu - hbar)), G2=dict(max_rel_q_difference=rel, pass_=bool(rel <= 1e-10)),
                 q_median=dict(valid=float(np.median(qv)), twin=float(np.median(qt)), text=float(np.median(qx))),
                 factor_median=dict(valid=float(np.median(np.exp(-.5 * qv))), twin=float(np.median(np.exp(-.5 * qt))), text=float(np.median(np.exp(-.5 * qx)))),
                 text_inside_half=float((np.exp(-.5 * qx) > .5).mean()), twin_auroc_cv=o['twin_auroc_cv'], state_norm_median=float(np.median(np.linalg.norm(hv, axis=1))))
        if stem == 'l8':
            ek = .5 * S[v][ls]['m'][:, 1] * ((S[v][ls]['v'][:, 1] @ Q) ** 2).sum(1); D0 = RHO_INV * float(np.median(ek))
            a.update(D0=D0, tilt_unit=D0 * wbar * float(np.linalg.norm(f)), ekin_span_median=float(np.median(ek)))
        else:
            a.update(steer_unit=float(np.linalg.norm(delta)), kick_unit=float(np.linalg.norm(delta)) / (wbar * float(np.linalg.norm(f))))
        rng = np.random.default_rng(100 + j); pick = int(rng.choice(txt)); a.update(random_item=pick, random_mu=Zs[f'th_h{ls}'][pick].astype(np.float64) @ np.linalg.pinv(Mw) + mu_w)
        fm_all[v] = a
        log(stem, f'{v}: R2 {o["R2_cv"]:+.3f} (in sample {r2in:.3f}); margin coordinate {perp:.3f} outside the reader; top third above {a["top_threshold"]:.2f}; '
            f'q at the valid mean {qbar:.3f}; median factor valid {a["factor_median"]["valid"]:.3f} twin {a["factor_median"]["twin"]:.3f} text {a["factor_median"]["text"]:.3f}; G2 {rel:.1e}')
    out['G2'] = {v: fm_all[v]['G2'] for v in fm_all}
    if not all(fm_all[v]['G2']['pass_'] for v in fm_all): jdump(out, WORK / f'cap_{stem}{SUF}.json'); sys.exit('G2 failed')
    # G1 at zero strength, the first arm of each pair with its quadratic, the second without
    q = PR.seqs(rows['MP'][:4]) + PR.seqs(rows['DS1'][:4]); Ln = max(len(a) for a, _, _, _ in q); x = torch.tensor([a + [50256] * (Ln - len(a)) for a, _, _, _ in q])
    a0 = fm_all['MP']; z1, z2 = ARMS[stem]
    zero = [(z1, dict(mu=a0['mu'], Bt=a0['Bt'], D=0., kappa=0.)), (z2, dict(u=a0['u'], alpha=0.))]
    H.push(None); l0 = H.logits(x); split = float((l0 - torch.cat([H.logits(x[:8]), H.logits(x[8:])])).abs().max()); g1 = {}
    for nm, kw in zero:
        H.push(nm, **kw); g32 = float((H.logits(x) - l0).abs().max()); H.push(None)
        H.m.double(); torch.set_default_dtype(torch.float64)
        with torch.no_grad():
            H.push(None); d0 = H.m(x)[0]; H.push(nm, **kw); d1 = H.m(x)[0]; H.push(None)
        H.m.float(); torch.set_default_dtype(torch.float32); back = float((H.logits(x) - l0).abs().max()); assert back == 0, back
        g64 = float((d0 - d1).abs().max()); g1[nm] = dict(float64=g64, float32=g32, pass_=g64 <= 1e-5)
        log(stem, f'G1 {nm}: max |logit difference| at zero strength: float64 {g64:.2e}; float32 {g32:.2e}')
    g1['float32_untouched_batch_split'] = split; out['G1'] = g1
    if not all(g1[nm]['pass_'] for nm, _ in zero): jdump(out, WORK / f'cap_{stem}{SUF}.json'); sys.exit('G1 failed')
    out['forms'] = {v: {k: x for k, x in a.items() if k not in ('mu', 'Bt', 'u', 'hbar', 'A', 'random_mu')} for v, a in fm_all.items()}
    arr = {f'{v}_{k}': fm_all[v][k] for v in fm_all for k in ('mu', 'Bt', 'u', 'hbar', 'A', 'random_mu')}
    for k in rows: arr[f'rows_{k}'] = rows[k]
    for v in m0: arr[f'm0_{v}'] = m0[v]
    for k in kinds:
        for l in range(L): arr[f'h_{k}_{l}'] = S[k][l]['h'][:, 1].astype(np.float32)
    np.savez(WORK / f'cap_{stem}{SUF}.npz', **arr); jdump(out, WORK / f'cap_{stem}{SUF}.json'); log(stem, 'cap done')


def kick_q(hh, mu, Bt):
    """the kick's own quadratic, as _pre computes it, in float64"""
    x = torch.as_tensor(hh, dtype=torch.float64); u = (x - torch.as_tensor(mu)) @ torch.as_tensor(Bt); return (u * u).sum(-1).numpy()


def _terms_np(s, hh, mu, Bt):
    """the well's own quadratic (Host.terms, the code the bank's wrappers call), in float64"""
    TW = s.tw; keep = dict(TW); TW.update(mu=torch.as_tensor(mu), Bt=torch.as_tensor(Bt))
    try:
        return s.terms(torch.as_tensor(hh, dtype=torch.float64))[1].numpy()
    finally:
        TW.update(keep)
Host.terms_np = _terms_np


# ---------------------------------------------------------------- stage: dev
def search(F, pilot):
    """WV's search. F(k) -> mean dm on all valid development premises, pilot(k) on every fifth."""
    P = {}; k = 0; P[k] = pilot(k)
    if P[k] >= TARGET:
        while P[k] >= TARGET and k - 2 >= KMIN: k -= 2; P[k] = pilot(k)
        khi = k + 2 if P[k] < TARGET else k
    else:
        best, stall = P[k], 0
        while k + 2 <= KMAX:
            k += 2; P[k] = pilot(k)
            if P[k] >= TARGET: break
            stall = stall + 1 if P[k] <= best else 0; best = max(best, P[k])
            if stall >= 3: break
        khi = k if P[k] >= TARGET else None
    k05 = None
    if khi is not None:
        k = max(khi - 2, KMIN)
        while F(k) >= TARGET and k - 1 >= KMIN: k -= 1
        while F(k) < TARGET and k + 1 <= KMAX + 2: k += 1
        k05 = k if F(k) >= TARGET else None
    if k05 is None:
        kb = max(P, key=lambda q: (P[q], -q))
        for q in (kb - 1, kb, kb + 1):
            if KMIN <= q <= KMAX + 2: F(q)
    return P, k05


def setter(H, arm, a):
    """k -> the arm installed at unit * 2^(k/2); c replaces the well's centre (the random well)"""
    s = lambda k: 2 ** (k / 2)
    if arm == 'well': return lambda k, c=None: H.push('well', mu=a['mu'] if c is None else c, Bt=a['Bt'], D=a['D0'] * s(k))
    if arm == 'tilt': return lambda k, c=None: H.push('tilt', u=a['u'], alpha=a['tilt_unit'] * s(k))
    if arm == 'kick': return lambda k, c=None: H.push('kick', mu=a['mu'], Bt=a['Bt'], kappa=a['kick_unit'] * s(k))
    return lambda k, c=None: H.push('steer', u=a['u'], alpha=a['steer_unit'] * s(k))


def load_cap(stem):
    cj = json.loads((WORK / f'cap_{stem}{SUF}.json').read_text()); cz = np.load(WORK / f'cap_{stem}{SUF}.npz'); arms = {}
    for v, _, _ in FORMS:
        a = dict(cj['forms'][v]); a.update({k: cz[f'{v}_{k}'] for k in ('mu', 'Bt', 'u', 'hbar', 'A', 'random_mu')}); a['rows'] = cz[f'rows_{v}']; a['m0'] = cz[f'm0_{v}']; arms[v] = a
    return cj, cz, arms


def model_for(stem, folder, sub, layer):
    meta = json.loads((Path(json.loads((WORK / f'cap_{stem}{SUF}.json').read_text())['src']) / f'meta_{stem}.json').read_text())
    items, pre, enc, P_ = build_items(folder); common(meta, items); H = Host(stem, folder, sub); H.layer = layer
    return arrays(meta), Premises(items, pre, enc), H, P_


def dev(stem, folder, sub=None):
    cj, cz, arms = load_cap(stem); A_, PR, H, _ = model_for(stem, folder, sub, cj['layer'])
    path = WORK / f'dev_{stem}{SUF}.json'; out = json.loads(path.read_text()) if path.exists() else dict(stem=stem, dry=DRY, layer=cj['layer'], arms={})
    for arm in ARMS[stem]:
        for v, _, _ in FORMS:
            if out['arms'].get(arm, {}).get(v, {}).get('done'): log(stem, f'{arm} {v}: done before'); continue
            a = arms[v]; rows, m0 = a['rows'], a['m0']
            if LIM: keep = np.flatnonzero(np.array([PR.items[i]['content'] for i in rows]) < LIM); rows, m0 = rows[keep], m0[keep]
            pil = np.arange(len(rows))[::5]; cache = {}; setk = setter(H, arm, a)

            def F(k):
                if k not in cache:
                    setk(k); cache[k] = fnum((PR.margins(H, rows) - m0).mean()); H.push(None); log(stem, f'{arm} {v} full k={k:+d} dm {cache[k]:.4f}')
                return cache[k]

            def pilot(k):
                setk(k); r = fnum((PR.margins(H, rows[pil]) - m0[pil]).mean()); H.push(None); log(stem, f'{arm} {v} pilot k={k:+d} dm {r:.4f}'); return r
            P, k05 = search(F, pilot)
            out['arms'].setdefault(arm, {})[v] = dict(pilot={int(k): x for k, x in P.items()}, full={int(k): x for k, x in cache.items()}, k05=k05,
                                                      reach=TARGET if k05 is not None else float(max(cache.values())), n=len(rows), done=True)
            log(stem, f'{arm} {v}: k05 {k05}, reach {out["arms"][arm][v]["reach"]:.4f}'); jdump(out, path)
    out['done'] = True; jdump(out, path); log(stem, 'dev done')


# ---------------------------------------------------------------- stage: test
def plan():
    """per form, the settings to read and their targets, from both models' development reaches"""
    D = {s: json.loads((WORK / f'dev_{s}{SUF}.json').read_text()) for s in ('l8', 'w2')}
    assert all(D[s].get('done') for s in D), 'both dev stages must be complete'
    P = {}
    for v, _, _ in FORMS:
        r = {arm: D[s]['arms'][arm][v]['reach'] for s in D for arm in ARMS[s]}; o = P[v] = dict(reach=r, settings={})
        if r['well'] > 0: o['settings']['well_own'] = ('l8', 'well', min(TARGET, r['well']))
        for nm, x, y in (('wt', 'well', 'tilt'), ('wk', 'well', 'kick'), ('ks', 'kick', 'steer')):
            ok = r[x] >= FLOOR and r[y] >= FLOOR; t = min(TARGET, r[x], r[y]); o[f'common_{nm}'] = dict(target=t, kept=ok)
            if ok:
                for arm in (x, y): o['settings'][f'{arm}_{nm}'] = ('l8' if arm in ARMS['l8'] else 'w2', arm, t)
    return D, P


def test(stem, folder, sub=None):
    D, P = plan(); cj, cz, arms = load_cap(stem); A_, PR, H, P_ = model_for(stem, folder, sub, cj['layer'])
    TD = WORK / f'test_{stem}{SUF}'; TD.mkdir(exist_ok=True); path = WORK / f'test_{stem}{SUF}.json'
    out = json.loads(path.read_text()) if path.exists() else dict(stem=stem, dry=DRY, layer=cj['layer'], plan=P, forms={})
    NW = 4 if DRY else 64; xw, yw = windows(P_, NW)
    if (TD / 'nll0.npy').exists(): nll0 = np.load(TD / 'nll0.npy')
    else: nll0 = ppl_nll(H, xw, yw); np.save(TD / 'nll0.npy', nll0)
    out['ppl_base'] = float(np.exp(nll0.mean())); log(stem, f'perplexity without push {out["ppl_base"]:.4f}')
    nxt = cj['layer'] + 1 if cj['layer'] + 1 < H.L else None
    split = 'dev' if DRY else 'test'

    def reading(name, rv, rt, setk, k, c=None, valid_only=False, cost=True):
        f = TD / f'{name}.npz'
        if f.exists(): return dict(np.load(f))
        allr = rv if valid_only else np.r_[rv, rt]
        if setk is None: H.push(None)
        else: setk(k, c)
        if nxt is not None:
            m, st = PR.margins(H, allr, cap=True); hn = st[nxt]['h'][:, 1].astype(np.float32)
        else: m, hn = PR.margins(H, allr), np.zeros((len(allr), 0), np.float32)
        nll = ppl_nll(H, xw, yw) if (cost and setk is not None) else np.zeros(0)
        H.push(None); r = dict(rows=allr, m=m, h_next=hn, nll=nll); np.savez(f, **r); return r
    for j, (v, t_, f_) in enumerate(FORMS):
        o = out['forms'].setdefault(v, {}); a = arms[v]
        mine = {nm: s for nm, s in P[v]['settings'].items() if s[0] == stem}
        if not mine: log(stem, f'{v}: nothing to read'); jdump(out, path); continue
        rv, rt = rows_of(A_, split, v, f_, LIM), rows_of(A_, split, t_, f_, LIM)
        base = reading(f'{v}_base', rv, rt, None, None)
        for nm, (_, arm, t) in mine.items():
            if nm in o and o[nm].get('done'): continue
            full = {int(k): x for k, x in D[stem]['arms'][arm][v]['full'].items()}; full.update({int(k): x for k, x in o.get(f'extra_{arm}', {}).items()})
            rows, m0 = a['rows'], a['m0']
            if LIM: keep = np.flatnonzero(np.array([PR.items[i]['content'] for i in rows]) < LIM); rows, m0 = rows[keep], m0[keep]
            setk = setter(H, arm, a)

            def F(k):
                if k not in full:
                    setk(k); full[k] = fnum((PR.margins(H, rows) - m0).mean()); H.push(None); o.setdefault(f'extra_{arm}', {})[k] = full[k]
                    log(stem, f'{arm} {v} full k={k:+d} dm {full[k]:.4f}'); jdump(out, path)
                return full[k]
            k05 = D[stem]['arms'][arm][v]['k05']
            if t == TARGET and k05 is not None: k = k05
            else:
                k = min([q for q, x in full.items() if x >= t - 1e-12], default=None); assert k is not None, (v, arm, t, full)
                while k - 1 >= KMIN and F(k - 1) >= t - 1e-12: k -= 1
            r = reading(f'{v}_{arm}_k{k:+d}', rv, rt, setk, k)
            o[nm] = dict(arm=arm, target=t, k=k, strength=2 ** (k / 2), dev_dm=F(k), file=f'{v}_{arm}_k{k:+d}.npz',
                         test_dm_valid=float((r['m'] - base['m'])[:len(rv)].mean()), test_dm_twin=float((r['m'] - base['m'])[len(rv):].mean()),
                         cost=float(np.exp(r['nll'].mean() - nll0.mean()) - 1))
            if nm == 'well_own':
                rr = reading(f'{v}_random_k{k:+d}', rv, rt, setk, k, c=a['random_mu'], valid_only=True, cost=False)
                o[nm].update(random_file=f'{v}_random_k{k:+d}.npz', test_dm_random=float((rr['m'] - base['m'][:len(rv)]).mean()))
            o[nm]['done'] = True
            log(stem, f'{v} {nm}: target {t:.3f}, k {k:+d}, dev push {o[nm]["dev_dm"]:.4f}; test dm valid {o[nm]["test_dm_valid"]:+.4f} twin {o[nm]["test_dm_twin"]:+.4f}'
                + (f' random {o[nm]["test_dm_random"]:+.4f}' if nm == 'well_own' else '') + f'; cost {o[nm]["cost"]:.4%}')
            jdump(out, path)
    out['done'] = True; jdump(out, path); log(stem, 'test done')


# ---------------------------------------------------------------- stage: score
def score(outdir):
    T = {s: json.loads((WORK / f'test_{s}{SUF}.json').read_text()) for s in ('l8', 'w2')}; assert all(T[s].get('done') for s in T)
    C = {s: json.loads((WORK / f'cap_{s}{SUF}.json').read_text()) for s in T}; Dv = {s: json.loads((WORK / f'dev_{s}{SUF}.json').read_text()) for s in T}
    meta = json.loads((Path(C['l8']['src']) / 'meta_l8.json').read_text()); g = np.array([x['content'] for x in meta])
    cont = np.arange(3 if DRY else 60); BI = np.random.default_rng(31).integers(len(cont), size=(NB, len(cont)))
    P = T['l8']['plan']; per = {}; res = dict(dry=DRY, layers={s: C[s]['layer'] for s in C}, forms={})

    def ld(s, f): return dict(np.load(WORK / f'test_{s}{SUF}' / f))
    for v, _, _ in FORMS:
        res['forms'][v] = {}
        for s in T:
            o = T[s]['forms'].get(v, {}); base = None
            for nm, x in o.items():
                if not isinstance(x, dict) or 'file' not in x: continue
                base = base or ld(s, f'{v}_base.npz'); r = ld(s, x['file']); nv = int((np.array([meta[i]['kind'] for i in r['rows']]) == v).sum())
                dm = r['m'] - base['m']; gr = g[r['rows']]; val = np.arange(len(dm)) < nv
                pc = lambda msk: np.array([dm[msk & (gr == c)].mean() for c in cont])
                p = per[s, v, nm] = dict(valid=pc(val), twin=pc(~val))
                if 'random_file' in x:
                    rr = ld(s, x['random_file']); dr = rr['m'] - base['m'][:nv]; p['random'] = np.array([dr[gr[:nv] == c].mean() for c in cont])
                p['cost'] = x['cost']; p['nll'] = r['nll']
                if len(r['h_next']) and nm != 'base':
                    p['h_shift_median'] = float(np.median(np.linalg.norm(r['h_next'] - base['h_next'], axis=1)))
    wnll = {s: np.load(WORK / f'test_{s}{SUF}' / 'nll0.npy') for s in T}

    def ci_mean(x): return [float(x.mean()), *[float(q) for q in np.percentile(x[BI].mean(1), [2.5, 97.5])]]

    def sel(p):
        full = p['valid'].mean() - abs(p['twin'].mean()); b = p['valid'][BI].mean(1) - np.abs(p['twin'][BI].mean(1)); return full, b

    def ci_sel(p):
        f, b = sel(p); return [float(f), *[float(q) for q in np.percentile(b, [2.5, 97.5])]]
    for (s, v, nm), p in per.items():
        r = res['forms'][v].setdefault(nm, {}); r.update(model=s, write=ci_mean(p['valid']), twin=ci_mean(p['twin']), selectivity=ci_sel(p), cost=p['cost'],
                                                         target=T[s]['forms'][v][nm]['target'], k=T[s]['forms'][v][nm]['k'], dev_dm=T[s]['forms'][v][nm]['dev_dm'])
        if 'random' in p: r.update(random=ci_mean(p['random']), minus_random=ci_mean(p['valid'] - p['random']))
        if 'h_shift_median' in p: r['state_shift_next_layer_median'] = p['h_shift_median']
    calls = {}
    wr = {}
    for v, _, _ in FORMS:
        r = res['forms'][v].get('well_own'); wr[v] = bool(r and r['write'][0] >= WRITES and r['write'][1] > 0 and r['minus_random'][1] > 0)
    calls['WB1'] = dict(forms_writing=[v for v in wr if wr[v]], n=int(sum(wr.values())), hit=bool(sum(wr.values()) >= 3))

    def kept(nm): return [v for v, _, _ in FORMS if P[v][f'common_{nm}']['kept']]

    def cost_call(nm, x, y, sx, sy, cname):
        kf = kept(nm)
        if len(kf) < 2: calls[cname] = dict(kept=kf, hit=False, reason='fewer than two forms kept'); return kf
        cx, cy = (float(np.mean([per[s_, v, f'{a}_{nm}']['cost'] for v in kf])) for s_, a in ((sx, x), (sy, y)))
        W_ = np.random.default_rng(37).integers(len(wnll['l8']), size=(NB, len(wnll['l8'])))
        cb = {a: np.mean([np.exp(per[s_, v, f'{a}_{nm}']['nll'][W_].mean(1) - wnll[s_][W_].mean(1)) - 1 for v in kf], 0) for s_, a in ((sx, x), (sy, y))}
        calls[cname] = dict(kept=kf, **{f'{x}_cost': cx, f'{y}_cost': cy}, ratio=cx / cy if cy else None, hit=bool(cx <= .5 * cy),
                            window_resampled={x: [float(q) for q in np.percentile(cb[x], [2.5, 97.5])], y: [float(q) for q in np.percentile(cb[y], [2.5, 97.5])]})
        return kf
    kf = cost_call('wt', 'well', 'tilt', 'l8', 'l8', 'WB2')
    if len(kf) >= 2:
        f_ = np.mean([sel(per['l8', v, 'well_wt'])[0] - sel(per['l8', v, 'tilt_wt'])[0] for v in kf]); b_ = np.mean([sel(per['l8', v, 'well_wt'])[1] - sel(per['l8', v, 'tilt_wt'])[1] for v in kf], 0)
        rd = [float(f_), *[float(q) for q in np.percentile(b_, [2.5, 97.5])]]; calls['WB3'] = dict(kept=kf, reading=rd, hit=bool(rd[0] >= .1 and rd[1] > 0))
    else: calls['WB3'] = dict(kept=kf, hit=False, reason='fewer than two forms kept')
    cost_call('wk', 'well', 'kick', 'l8', 'w2', 'WB4')
    # not called: per frame, and GPT-2's own pair
    res['frames'] = {}
    for fn, fl in (('conditional', ('MP', 'MT')), ('disjunctive', ('DS1', 'DS2'))):
        o = res['frames'][fn] = {}
        for nm in sorted({k[2] for k in per}):
            have = [v for v in fl if any(k[1] == v and k[2] == nm for k in per)]
            if not have: continue
            s = next(k[0] for k in per if k[2] == nm); pp = dict(valid=np.mean([per[s, v, nm]['valid'] for v in have], 0), twin=np.mean([per[s, v, nm]['twin'] for v in have], 0))
            o[nm] = dict(forms=have, write=ci_mean(pp['valid']), twin=ci_mean(pp['twin']), cost=float(np.mean([per[s, v, nm]['cost'] for v in have])))
    ks = kept('ks')
    if ks:
        res['gpt2_own_pair'] = dict(kept=ks, selectivity_kick_minus_steer=[float(np.mean([sel(per['w2', v, 'kick_ks'])[0] - sel(per['w2', v, 'steer_ks'])[0] for v in ks]))],
                                    kick_cost=float(np.mean([per['w2', v, 'kick_ks']['cost'] for v in ks])), steer_cost=float(np.mean([per['w2', v, 'steer_ks']['cost'] for v in ks])))
    for s in C: C[s]['src'] = Path(C[s]['src']).name   # the working folder's name only, not the local path
    res['calls'] = calls; res['plan'] = P; res['cap'] = C; res['dev'] = Dv; res['test'] = T
    Path(outdir).mkdir(parents=True, exist_ok=True); jdump(res, Path(outdir) / f'template_well_decision{SUF}.json')
    for v, _, _ in FORMS:
        for nm, r in res['forms'][v].items():
            print(f"{v:3s} {nm:9s} ({r['model']}): k {r['k']:+d} target {r['target']:.3f} dev {r['dev_dm']:+.3f} | write {r['write'][0]:+.3f} [{r['write'][1]:+.3f}, {r['write'][2]:+.3f}] "
                  f"twin {r['twin'][0]:+.3f} sel {r['selectivity'][0]:+.3f} cost {r['cost']:.4%}" + (f" random {r['random'][0]:+.3f} minus-random lo {r['minus_random'][1]:+.3f}" if 'random' in r else ''))
    for c_, q in calls.items(): print(c_, 'HIT' if q['hit'] else 'MISS', {k: x for k, x in q.items() if k != 'hit'})


if __name__ == '__main__':
    if STAGE == 'cap': cap(POS[0], POS[1], POS[2], OPTS.get('sub'))
    elif STAGE == 'dev': dev(POS[0], POS[1], OPTS.get('sub'))
    elif STAGE == 'test': test(POS[0], POS[1], OPTS.get('sub'))
    elif STAGE == 'score': score(POS[0])
    else: sys.exit(__doc__)
