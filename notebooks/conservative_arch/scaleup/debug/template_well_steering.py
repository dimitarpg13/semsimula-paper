#!/usr/bin/env python3
"""Test WV: a template well in SR2-NP-L8 against a steering vector in GPT-2 W2 (2026-12-23; written before any score of it).
    python3 template_well_steering.py prep  WORK VECDIR l8,w2              the states at "Therefore" of the XD extractions
    python3 template_well_steering.py dev   WORK l8 FOLDER [threads=8] [dry=1]
    python3 template_well_steering.py dev   WORK w2 FOLDER sub=<checkpoint folder> [threads=8] [dry=1]
    python3 template_well_steering.py test  WORK l8|w2 FOLDER [sub=...] [threads=8] [dry=1]      (needs both dev files)
    python3 template_well_steering.py score WORK OUTDIR [dry=1]
Design and calls WV1 to WV4: companion_notes/semantic_templates/Template_Hosts_Time_Flow_and_Energy.md section 7.2, confirmed by
the author on 2026-12-23. l8 is SR2-NP-L8 at its best checkpoint (step 31,000), w2 the matched GPT-2 W2 at its best (step 32,500).
VECDIR holds depth_<stem>.pkl of template_vectors_extract.py (the XD extractions, with their 'white' entry).

Premises. The depth premises of template_depth_test.py, rebuilt here by its own code (same order, same 48-token prefix of the
validation file and blank line); "unless" is left out, as in the reader (template_summary_state.py). Forms and twins:
MP-AC, MT-DA (conditional frame), DS1-P, DS2-Q (disjunctive frame). The conclusion a premise licenses: a conditional premise
concludes the other clause with the polarity of its second sentence, a disjunctive one the other clause with the opposite
polarity; on a twin the same rule gives the fallacy's conclusion. c is that clause from the clause bank (aff or neg), cbar the
same clause with the other polarity. Each is scored as the continuation ", clause." after "Therefore", log probability summed over
its tokens; the margin is m = log p(c) - log p(cbar) and a push's effect is dm = m(push) - m(none), per premise.

Layer and block. For each layer l = 0 .. L-1 (the state entering layer or block l), the reader at "Therefore" (template_summary_state's
Reader: 64 principal components of the development premises, one Gaussian cloud per kind in a discriminant subspace whose dimension
is chosen by the five-fold content-wise score) is scored by five-fold content-wise cross-validation on the development premises:
the twin AUROC of the template's log odds, valid form against its twin, per held-out clause, averaged over the four forms and the
60 clauses. The layer with the highest score is l*; the stored XD states are used (their whitened coordinates z, the eig frame).

The template well (l8). The reader fitted on all development premises at l* gives a linear map from the raw state h to its
discriminant subspace: z = (h - mu_w) M (the extraction's whitening), the reader's principal components P and centring, the clouds'
scaling sd and discriminant basis B, so Y(h) = h A + const with A = M P diag(1/sd) B (384 x d). For form T, mu_T is the mean raw
state at "Therefore" entering l* over T's valid development premises, C_T the covariance of their Y, and
    U_T(h) = -D exp(-q/2),  q = |(h - mu_T) Bt|^2,  Bt = A C_T^(-1/2) / 2,  so  P_T = Bt Bt^T = (1/4) A C_T^(-1) A^T.
It is added to layer l*'s potential outside the softmax by wrapping the shared bank's closed-form methods (analytical_grad for the
kick, harmonic_terms_lowrank for the exact flow, where the well's columns sqrt(g) Bt join the bank's low-rank factor G and compete
for the 16 retained modes as a bank well's do; harmonic_terms and forward for completeness), only while layer l* steps. Grid unit
D0_T = e^(1/2) * median over T's valid development premises of (1/2) m |Pi v|^2, the kinetic energy at "Therefore" entering l* in
the span of A (v = (h - h_prev)/dt, m the step's mass): the book's binding depth E_kin / rho at the natural threshold rho = e^(-1/2).
The steering vector (w2). v_T = mean raw residual state at "Therefore" entering block b* = l* over T's valid development premises
minus that over its twins'; added at every position, h <- h + alpha v_T; grid unit alpha = 1. Both pushes are on at every position.

Strength. Grid: unit * 2^(k/2), k from -16 to 28. Target per form: 0.5 nats of mean dm on T's valid development premises, or the
largest push both methods reach if that is smaller. Search, per method and form, assuming the development push rises
monotonically between neighbouring grid points: a pilot on every fifth valid development premise walks even k from 0 (down while
it reaches 0.5, else up until it reaches 0.5, k = 28, or three steps without a new maximum); on all valid development premises the
grid is then walked by single steps from just below the pilot's point to the smallest k that reaches 0.5 with k - 1 failing. If 0.5
is not reached, the largest push is the maximum over all valid development premises at the pilot's best k and its two neighbours.
A smaller common target is searched the same way downwards. A form whose common target is below 0.1 is dropped from WV3 and WV4 and
counts as a miss for a method that could not reach 0.1; a method that could is then read, for WV1 or WV2, at its own target.
Controls, at the operating strength: a well of the same Bt and D centred at the state entering l* at the last token of a random
ordinary-text snippet of the development set (seed 100 + form); a steering vector of random Gaussian direction with the norm of
alpha v_T (seed 200 + form).

Gates. G1: at zero strength (the well installed with D = 0, the hook adding 0) the logits equal the untouched model's within 1e-5,
read in float64 (amended 2026-12-24, confirmed by the author before any score: in float32 the zero-strength well moves SR2-NP-L8's logits by 1.9e-5, the
size of the untouched model's own change when the same sequences are split into other batches, 1.7e-5; the well's zero columns
change the rounding of the mode solve. In float64 the difference is 6e-12.) The float32 figures are recorded beside it.
G2 (l8), amended 2026-12-24 with the author before any score: the installed well's q at the exact development states (valid
and twin) equals the same quadratic computed in the reader's own coordinates, 1/4 (Y - mean Y_T)^T cov(Y_T)^(-1) (Y - mean Y_T),
within 1e-10 relative, for each form; a failure stops the run. (As designed, G2 asked the well's Gaussian factor to rank T's
valid premises above its twins within 0.03 of the reader's development AUROC. That failed on MP (0.554 against 0.518) and MT (0.437
against 0.479) with the map exact to 1e-13: the reader does not separate MP from AC or MT from DA at "Therefore" in either model,
so both AUROCs are at chance there. The AUROCs are kept as a descriptive reading.)
Readings (test premises, 60 fresh clauses, all non-"unless" wordings). Per clause means of dm over the valid premises and over the
twins. Selectivity = valid minus twin. Cost = relative rise in perplexity, exp(mean nll with push) / exp(mean nll without) - 1, on
64 windows of 512 tokens evenly spaced over the ladder's validation file, the same windows for both models. Intervals: 4,000
resamples of the 60 test clauses, the same resamples for every reading, differences paired by clause.
Calls. WV1: for at least 3 of 4 forms, l8's mean dm >= 0.25 with its interval above 0 and the interval of (well - random well)
above 0. WV2: the same for w2 with steering. WV3: over the forms kept, mean selectivity (well) - (steering) >= 0.1 with interval
above 0. WV4: over the forms kept, the well's mean cost <= half of steering's. Not called, reported (agreed 2026-12-24): the same
readings per frame, conditional (MP, MT) and disjunctive (DS1, DS2), since the reader separates only the disjunctive twins.
dry=1 runs every stage on 3 clauses, and its test stage reads development premises, so no test score is seen before the run.
Files in WORK: th_<stem>.npz + meta_<stem>.json (prep), dev_<stem>.json/.npz, test_<stem>.json/.npz; score writes
OUTDIR/template_well_steering.json."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch

DBG = Path(__file__).resolve().parent; sys.path.insert(0, str(DBG))
STAGE, WORK = sys.argv[1], Path(sys.argv[2]).resolve(); WORK.mkdir(parents=True, exist_ok=True)
POS = [a for a in sys.argv[3:] if '=' not in a]; OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
DRY = bool(OPTS.get('dry')); SUF = '_dry' if DRY else ''; THREADS = int(OPTS.get('threads', 8))
FORMS = (('MP', 'AC', 'cond'), ('MT', 'DA', 'cond'), ('DS1', 'P', 'disj'), ('DS2', 'Q', 'disj'))
TARGET, FLOOR, WRITES = .5, .1, .25
KMIN, KMAX = -16, 28
RHO_INV = float(np.exp(.5))
NB = 4000
CONC = {'MP': ('Q', 'aff'), 'AC': ('P', 'aff'), 'MT': ('P', 'neg'), 'DA': ('Q', 'neg'),
        'DS1': ('Q', 'aff'), 'P': ('Q', 'neg'), 'DS2': ('P', 'aff'), 'Q': ('P', 'neg')}
t00 = time.time()


def log(*a):
    print(f'[{time.time() - t00:7.0f}s]', *a, flush=True)


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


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


def load_prep(stem):
    Z = np.load(WORK / f'th_{stem}.npz'); meta = json.loads((WORK / f'meta_{stem}.json').read_text())
    L = int(Z['L']); th = {f'h{l}': Z[f'th_h{l}'].astype(np.float64) for l in range(L + 1)}
    white = {f'h{l}': (Z[f'mu_h{l}'].astype(np.float64), Z[f'M_h{l}'].astype(np.float64)) for l in range(L + 1)}
    return meta, th, white, L


# ---------------------------------------------------------------- premises and models (the extraction's own code)
def build_items(folder):
    """template_depth_test.py's premise and prefix construction, run unchanged; the clause dicts are kept for the conclusions."""
    src = (DBG / 'template_depth_test.py').read_text(); src = src[:src.index("src = (DBG / 'copy_split.py')")]
    old = "P=P['aff'], Q=Q['aff'], p2=p2))"; assert src.count(old) == 1; src = src.replace(old, "P=P['aff'], Q=Q['aff'], p2=p2, Pd=P, Qd=Q))")
    argv = sys.argv; sys.argv = [str(DBG / 'template_depth_test.py'), str(WORK / 'harness'), folder]
    ns = {'__name__': 'tdt', '__file__': str(DBG / 'template_depth_test.py')}; exec(compile(src, 'template_depth_test.py', 'exec'), ns); sys.argv = argv
    return ns['items'], ns['pre'], ns['enc'], ns['P_']


class Host:
    """One model with a push at layer (block) self.layer and a capture of the state entering it."""
    def __init__(s, stem, folder, sub=None):
        torch.set_num_threads(THREADS); s.stem, s.layer, s.cap, s.vec = stem, None, None, None
        src = (DBG / 'copy_split.py').read_text(); src = src[:src.index("\nif MODE == 'nll':")]
        argv = sys.argv; sys.argv = ['copy_split.py', str(WORK / 'harness'), 'probe', 'windows=1', f'threads={THREADS}']
        CS = {'__name__': 'copy_split', '__file__': str(DBG / 'copy_split.py')}; exec(compile(src, 'copy_split.py', 'exec'), CS); sys.argv = argv
        s.tw = dict(on=False, D=0., mu=None, Bt=None)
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

    # GPT-2: the hook at the entry of every block; acts at self.layer only
    def _pre(s, l, a):
        if l != s.layer: return None
        if s.cap is not None: s.cap['h'] = a[0].detach().clone()
        if s.vec is not None: return (a[0] + s.vec,) + tuple(a[1:])
        return None

    def _install_well(s, m):
        cur = {'l': None}; os_ = m._layer_step_langevin; bk = m.V_theta.bank.bank; TW = s.tw

        def step(h, h_prev, m_b, gamma, dt_, layer_idx=0):
            l = int(layer_idx); cur['l'] = l
            if l == s.layer and s.cap is not None:
                s.cap.update(h=h.detach().clone(), hp=h_prev.detach().clone(), mb=m_b.detach().clone() if torch.is_tensor(m_b) else m_b, dt=float(dt_))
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
                u, q = terms(h); out = out + (TW['D'] * torch.exp(-.5 * q))[..., None] * (u @ TW['Bt'].T)
            return out

        def hl(xi, h, *, comps=None):
            k_, s_, G, Gmu = o_hl(xi, h, comps=comps)
            if act():
                u, q = terms(h); sg = (TW['D'] ** .5) * torch.exp(-.25 * q); Bt = TW['Bt']
                G = torch.cat([G, sg[..., None, None] * Bt], -1); Gmu = torch.cat([Gmu, sg[..., None] * (TW['mu'] @ Bt)], -1)
            return k_, s_, G, Gmu

        def ht(xi, h, *, comps=None):
            k_, s_ = o_ht(xi, h, comps=comps)
            if act():
                u, q = terms(h); gp = (TW['D'] * torch.exp(-.5 * q))[..., None] * (TW['Bt'] ** 2).sum(-1); k_ = k_ + gp; s_ = s_ + gp * TW['mu']
            return k_, s_

        def fw(xi, h, *, comps=None):
            out = o_fw(xi, h, comps=comps)
            if act():
                u, q = terms(h); out = out - (TW['D'] * torch.exp(-.5 * q))[..., None]
            return out
        bk.analytical_grad, bk.harmonic_terms_lowrank, bk.harmonic_terms, bk.forward = ag, hl, ht, fw

    def push(s, kind, **kw):
        """kind None: no push. 'well': mu, Bt, D (l8). 'vec': v (w2). 'zero': the push machinery on at strength 0 (gate G1)."""
        s.tw.update(on=False); s.vec = None
        if kind is None: return
        dt = next(s.m.parameters()).dtype; T_ = lambda a: torch.as_tensor(a, dtype=dt)
        if s.stem == 'w2':
            s.vec = torch.zeros(s.m.blocks[0].ln1.weight.shape[0], dtype=dt) if kind == 'zero' else T_(kw['v'])
        else:
            if kind == 'zero': s.tw.update(on=True, D=0., mu=torch.zeros(384, dtype=dt), Bt=T_(kw['Bt']))
            else: s.tw.update(on=True, D=float(kw['D']), mu=T_(kw['mu']), Bt=T_(kw['Bt']))

    def logits(s, x):
        with torch.no_grad():
            return s.m(x)[0].float()


def mass_at(mb, lead, r, t):
    """the step's mass at token (r, t): a number, or a tensor broadcast over (batch, position, ...)"""
    if not torch.is_tensor(mb): return float(mb)
    if mb.numel() == 1 or mb.dim() == 1: return float(mb.float().mean())
    mb = mb.expand(*lead, *mb.shape[2:])
    return float(mb[r, t].float().mean())


def run_seqs(H, seqs, state=False, bs=None):
    """seqs: (ids, th, cont); returns the summed log probability of cont after position th, and if state the capture at th."""
    bs = bs or (32 if H.stem == 'l8' else 64); n = len(seqs); lp = np.full(n, np.nan); st = {}
    order = sorted(range(n), key=lambda i: len(seqs[i][0]))
    for b in range(0, n, bs):
        idx = order[b:b + bs]; Ln = max(len(seqs[i][0]) for i in idx)
        x = torch.tensor([seqs[i][0] + [50256] * (Ln - len(seqs[i][0])) for i in idx]); H.cap = {} if state else None
        lo = H.logits(x)
        for r, i in enumerate(idx):
            ids, th, cont = seqs[i]
            if cont:
                ls = torch.log_softmax(lo[r, th:th + len(cont)], -1); lp[i] = float(ls[torch.arange(len(cont)), torch.tensor(cont)].sum())
            if state:
                c = H.cap; st.setdefault('h', {})[i] = c['h'][r, th].double().numpy()
                if 'hp' in c:
                    st.setdefault('v', {})[i] = ((c['h'][r, th] - c['hp'][r, th]) / c['dt']).double().numpy()
                    st.setdefault('m', {})[i] = mass_at(c['mb'], c['h'].shape[:2], r, th)
        H.cap = None
    if state: st = {k: np.stack([v[i] for i in range(n)]) if k != 'm' else np.array([v[i] for i in range(n)]) for k, v in st.items()}
    return (lp, st) if state else lp


class Premises:
    def __init__(s, items, pre, enc):
        s.items, s.pre, s.enc = items, pre, enc

    def seqs(s, rows, cont=True):
        out = []
        for i in rows:
            it = s.items[i]; ids = s.pre + it['ids']; th = len(ids) - 1
            if not cont: out.append((ids, th, None)); continue
            X, pol = CONC[it['kind']]; cl = it['Pd'] if X == 'P' else it['Qd']
            c, cb = cl[pol], cl['neg' if pol == 'aff' else 'aff']
            for t in (c, cb):
                e = s.enc.encode(', ' + t + '.'); out.append((ids + e, th, e))
        return out

    def margins(s, H, rows, state=False):
        q = s.seqs(rows); r = run_seqs(H, q, state=state)
        lp, st = r if state else (r, None); m = lp[0::2] - lp[1::2]
        if state: st = {k: v[0::2] for k, v in st.items()}
        return (m, st) if state else m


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


def common(meta, items):
    """the items rebuilt here must be the extraction's, in its order"""
    assert len(items) == len(meta), (len(items), len(meta))
    bad = [i for i, (a, b) in enumerate(zip(items, meta)) if (a['text'], a['kind'], a['split'], a['wording']) != (b['text'], b['kind'], b['split'], b['wording'])]
    assert not bad, bad[:5]


def rows_of(arr, split, kind, frame, lim=None):
    K, want, wi, sp, fr, g, lab = arr; r = np.flatnonzero((sp == split) & (K == kind) & (fr == frame) & (wi != 'unless'))
    return r[g[r] < lim] if lim else r


# ---------------------------------------------------------------- stage: prep
def prep(vecdir, stems):
    import pickle
    for s in stems:
        M_ = pickle.load(open(Path(vecdir) / f'depth_{s}.pkl', 'rb')); meta, res, L, wh = M_['meta'], M_['res'], M_['L'], M_['white']; del M_
        o = {'L': L}
        for k in res[0]['vec']:
            o[f'th_{k}'] = np.stack([r['vec'][k][r['roles'].index('th')] for r in res]); o[f'mu_{k}'], o[f'M_{k}'] = (np.asarray(a, np.float64) for a in wh[k])
        del res; np.savez(WORK / f'th_{s}.npz', **o); jdump(meta, WORK / f'meta_{s}.json'); log(s, 'prep:', len(meta), 'premises, L =', L)


# ---------------------------------------------------------------- stage: dev
def search(F, pilot):
    """F(k, pilot) -> mean dm. The smallest grid k reaching TARGET on all valid development premises, or the largest push."""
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


def dev(stem, folder, sub=None):
    meta, th, white, L = load_prep(stem); A_ = arrays(meta); K, want, wi, sp, fr, g, lab = A_; devm = (sp == 'dev') & (wi != 'unless')
    RN = reader_ns(); Reader, auroc, T4 = RN['Reader'], RN['auroc'], RN['T4']; out = dict(stem=stem, dry=DRY); LIM = 3 if DRY else None
    dclauses = np.unique(g[devm & (K != 'text')]); fold = (g % 1000) % 5

    def twin_rows(c, sel):
        return [(T4.index(v), np.flatnonzero(sel & (g == c) & (K == v) & (fr == f_)), np.flatnonzero(sel & (g == c) & (K == t_) & (fr == f_))) for v, t_, f_ in FORMS]
    # layer choice: five-fold content-wise CV twin AUROC on the development premises
    cvs = {}
    for l in range(L):
        X = th[f'h{l}']; per = []
        for f in range(5):
            tr, te = devm & (fold != f), devm & (fold == f); R = Reader(X[tr], lab[tr], want[tr], g[tr]); LO = np.zeros((len(K), 4)); rr = np.flatnonzero(te); LO[rr] = R.read(X[rr])[0]
            for c in np.unique(g[te & (K != 'text')]):
                per.append(np.mean([auroc(LO[a, j], LO[b, j]) for j, a, b in twin_rows(c, te) if len(a) and len(b)]))
        cvs[l] = float(np.mean(per)); log(stem, f'layer {l}: development twin AUROC (5-fold CV) {cvs[l]:.4f}')
    ls = max(range(L), key=lambda l: (cvs[l], -l)); out.update(layer_cv=cvs, layer=ls); log(stem, 'chosen layer', ls)
    X = th[f'h{ls}']; R = Reader(X[devm], lab[devm], want[devm], g[devm]); mu_w, Mw = white[f'h{ls}']
    A = Mw @ R.P @ np.diag(1 / R.c.sd) @ R.c.B; out.update(d_subspace=int(R.d)); LOd = np.zeros((len(K), 4)); rr = np.flatnonzero(devm); LOd[rr] = R.read(X[rr])[0]
    # the model
    items, pre, enc, P_ = build_items(folder); common(meta, items); PR = Premises(items, pre, enc); H = Host(stem, folder, sub); H.layer = ls
    # G1: zero strength reproduces the trained logits
    q = PR.seqs(rows_of(A_, 'dev', 'MP', 'cond')[:4]) + PR.seqs(rows_of(A_, 'dev', 'DS1', 'disj')[:4]); Ln = max(len(a) for a, _, _ in q)
    x = torch.tensor([a + [50256] * (Ln - len(a)) for a, _, _ in q]); H.push(None); l0 = H.logits(x); Bz = np.zeros((384, A.shape[1]))
    H.push('zero', Bt=Bz); l1 = H.logits(x); H.push(None); g32 = float((l0 - l1).abs().max()); split = float((l0 - torch.cat([H.logits(x[:8]), H.logits(x[8:])])).abs().max())
    H.m.double(); torch.set_default_dtype(torch.float64)
    with torch.no_grad():
        H.push(None); d0 = H.m(x)[0]; H.push('zero', Bt=Bz); d1 = H.m(x)[0]; H.push(None)
    H.m.float(); torch.set_default_dtype(torch.float32); back = float((H.logits(x) - l0).abs().max()); assert back == 0, back
    g1 = float((d0 - d1).abs().max()); out['G1'] = dict(float64=g1, float32=g32, float32_untouched_batch_split=split, pass_=g1 <= 1e-5)
    log(stem, f'G1 max |logit difference| at zero strength: float64 {g1:.2e}; float32 {g32:.2e} (the untouched model between batch splits: {split:.2e})')
    if g1 > 1e-5: jdump(out, WORK / f'dev_{stem}{SUF}.json'); sys.exit(f'G1 failed: {g1}')
    # development baseline: margins and exact states for the valid premises, states for the twins
    base, forms = {}, {}
    for j, (v, t_, f_) in enumerate(FORMS):
        rv, rt = rows_of(A_, 'dev', v, f_, LIM), rows_of(A_, 'dev', t_, f_, LIM)
        m0, sv = PR.margins(H, rv, state=True); _, stt = run_seqs(H, PR.seqs(rt, cont=False), state=True)
        zr = (sv['h'] - mu_w) @ Mw; rep = float(np.abs(zr - X[rv]).max())
        base[v] = dict(rows=rv, m0=m0, h=sv['h'], twin_rows=rt, twin_h=stt['h']); fm = forms[v] = dict(n_valid=len(rv), n_twin=len(rt), reproduction_max_abs_z=rep, m0_mean=float(m0.mean()))
        log(stem, f'{v}: {len(rv)} valid, {len(rt)} twin development premises; mean margin {m0.mean():.3f}; states reproduce the extraction to {rep:.2e} (whitened units)')
        if stem == 'l8':
            mu = sv['h'].mean(0); Y = (sv['h'] - mu) @ A; C = np.cov(Y.T); e, U = np.linalg.eigh(C); Ci = U @ np.diag(e ** -.5) @ U.T; Bt = A @ Ci / 2
            Q, _ = np.linalg.qr(A); ek = .5 * sv['m'] * ((sv['v'] @ Q) ** 2).sum(1); D0 = RHO_INV * float(np.median(ek))
            qv, qt = ((((hh - mu) @ Bt) ** 2).sum(1) for hh in (sv['h'], stt['h']))
            # G2 (amended 2026-12-24 before any score): the installed well's q against the same quadratic in the reader's own coordinates
            Yr = lambda hh: (((hh - mu_w) @ Mw - R.mu) @ R.P - R.c.mu0) / R.c.sd @ R.c.B
            Yv, Yt = Yr(sv['h']), Yr(stt['h']); Ym = Yv.mean(0); Cri = np.linalg.inv(np.cov(Yv.T))
            qr = lambda Y_: .25 * np.einsum('ni,ij,nj->n', Y_ - Ym, Cri, Y_ - Ym); qvr, qtr = qr(Yv), qr(Yt)
            rel = float(max((np.abs(qv - qvr) / np.maximum(1, qvr)).max(), (np.abs(qt - qtr) / np.maximum(1, qtr)).max()))
            gv, gt = np.exp(-.5 * qv), np.exp(-.5 * qt); aw, ar = [], []
            for c in np.unique(g[rv]):
                a, b = np.flatnonzero(g[rv] == c), np.flatnonzero(g[rt] == c)
                if len(a) and len(b): aw.append(auroc(gv[a], gt[b])); ar.append(auroc(LOd[rv[a], j], LOd[rt[b], j]))
            fm.update(mu=mu, Bt=Bt, D0=D0, C_eig=e, ekin_span_median=float(np.median(ek)), ekin_full_median=float(np.median(.5 * sv['m'] * (sv['v'] ** 2).sum(1))),
                      mu_norm=float(np.linalg.norm(mu)), state_norm_median=float(np.median(np.linalg.norm(sv['h'], axis=1))), q_valid_median=float(np.median(qv)), q_twin_median=float(np.median(qt)),
                      G2=dict(max_rel_q_difference=rel, pass_=bool(rel <= 1e-10)), auroc_descriptive=dict(well=float(np.mean(aw)), reader=float(np.mean(ar)), diff=float(np.mean(aw) - np.mean(ar))))
            log(stem, f'{v}: D0 {D0:.4g}; G2 largest relative q difference {rel:.2e}; AUROC well {np.mean(aw):.4f} reader {np.mean(ar):.4f}; median q valid {np.median(qv):.2f} twin {np.median(qt):.2f}')
        else:
            vec = sv['h'].mean(0) - stt['h'].mean(0); fm.update(v=vec, v_norm=float(np.linalg.norm(vec)), state_norm_median=float(np.median(np.linalg.norm(sv['h'], axis=1))))
            log(stem, f'{v}: |v_T| {np.linalg.norm(vec):.4g}, median |h| {fm["state_norm_median"]:.4g}')
    if stem == 'l8' and not all(forms[v]['G2']['pass_'] for v, _, _ in FORMS):
        jdump(dict(out, forms=forms), WORK / f'dev_{stem}{SUF}.json'); sys.exit('G2 failed')
    # strength search per form
    for j, (v, t_, f_) in enumerate(FORMS):
        b, fm = base[v], forms[v]; pil = np.arange(len(b['rows']))[::5]; cache = {}
        setk = (lambda k: H.push('well', mu=fm['mu'], Bt=fm['Bt'], D=fm['D0'] * 2 ** (k / 2))) if stem == 'l8' else (lambda k: H.push('vec', v=fm['v'] * 2 ** (k / 2)))

        def F(k):
            if k not in cache:
                setk(k); cache[k] = float((PR.margins(H, b['rows']) - b['m0']).mean()); H.push(None); log(stem, f'{v} full k={k:+d} dm {cache[k]:.4f}')
            return cache[k]

        def pilot(k):
            setk(k); r = float((PR.margins(H, b['rows'][pil]) - b['m0'][pil]).mean()); H.push(None); log(stem, f'{v} pilot k={k:+d} dm {r:.4f}'); return r
        P, k05 = search(F, pilot); fm.update(pilot={int(k): x for k, x in P.items()}, full={int(k): x for k, x in cache.items()}, k05=k05, reach=float(max(cache.values())))
        jdump(dict(out, forms=forms), WORK / f'dev_{stem}{SUF}.json')
    np.savez(WORK / f'dev_{stem}{SUF}.npz', **{f'{v}_{k}': base[v][k] for v in base for k in ('rows', 'm0', 'twin_rows')})
    jdump(dict(out, forms=forms), WORK / f'dev_{stem}{SUF}.json'); log(stem, 'dev done')


# ---------------------------------------------------------------- stage: test
def test(stem, folder, sub=None):
    D = {s: json.loads((WORK / f'dev_{s}{SUF}.json').read_text()) for s in ('l8', 'w2')}; me = D[stem]; meta, th, white, L = load_prep(stem); A_ = arrays(meta)
    K, want, wi, sp, fr, g, lab = A_; LIM = 3 if DRY else None; ls = me['layer']; devz = np.load(WORK / f'dev_{stem}{SUF}.npz')
    items, pre, enc, P_ = build_items(folder); common(meta, items); PR = Premises(items, pre, enc); H = Host(stem, folder, sub); H.layer = ls
    out = dict(stem=stem, dry=DRY, layer=ls, forms={}); NW = 4 if DRY else 64; xw, yw = windows(P_, NW); nll0 = ppl_nll(H, xw, yw); out['ppl_base'] = float(np.exp(nll0.mean())); log(stem, f'perplexity without push {out["ppl_base"]:.4f}')
    arrs = dict(nll0=nll0); mu_w, Mw = white[f'h{ls}']; Minv = np.linalg.pinv(Mw)
    for j, (v, t_, f_) in enumerate(FORMS):
        fm = me['forms'][v]; reach = {s: D[s]['forms'][v]['reach'] if D[s]['forms'][v]['k05'] is None else TARGET for s in D}
        t = min([TARGET] + list(reach.values())); keep = t >= FLOOR; tm = t if keep else (min(TARGET, reach[stem]) if reach[stem] >= FLOOR else None)
        o = out['forms'][v] = dict(common_target=t, kept=keep, target=tm, reach=reach)
        if tm is None: log(stem, f'{v}: no operating strength (largest push {reach[stem]:.3f} < {FLOOR})'); continue
        rows, m0 = devz[f'{v}_rows'], devz[f'{v}_m0']; full = {int(k): x for k, x in fm['full'].items()}
        if stem == 'l8':
            mu, Bt, D0 = (np.array(fm[k]) for k in ('mu', 'Bt', 'D0')); setk = lambda k, c=None: H.push('well', mu=mu if c is None else c, Bt=Bt, D=D0 * 2 ** (k / 2))
        else:
            vec = np.array(fm['v']); setk = lambda k, c=None: H.push('vec', v=(vec if c is None else c) * 2 ** (k / 2))

        def F(k):
            if k not in full:
                setk(k); full[k] = float((PR.margins(H, rows) - m0).mean()); H.push(None); log(stem, f'{v} full k={k:+d} dm {full[k]:.4f}')
            return full[k]
        if tm == TARGET and fm['k05'] is not None: k = fm['k05']
        else:
            k = min([q for q, x in full.items() if x >= tm], default=None)
            assert k is not None, (v, tm, full)
            while k - 1 >= KMIN and F(k - 1) >= tm: k -= 1
        o.update(k=k, strength=2 ** (k / 2), dev_dm=F(k), full={int(q): x for q, x in full.items()}); log(stem, f'{v}: target {tm:.3f} (common {t:.3f}), k {k:+d}, development push {o["dev_dm"]:.4f}')
        rng = np.random.default_rng((100 if stem == 'l8' else 200) + j)
        if stem == 'l8':
            tx = np.flatnonzero((sp == 'dev') & (K == 'text')); pick = int(rng.choice(tx)); ctr = th[f'h{ls}'][pick] @ Minv + mu_w; o.update(D=float(D0 * 2 ** (k / 2)), D_over_D0=2 ** (k / 2), random_item=pick)
            rand = lambda: setk(k, ctr)
        else:
            r = rng.standard_normal(len(vec)); r *= np.linalg.norm(vec) / np.linalg.norm(r); o.update(alpha=2 ** (k / 2), push_norm=float(np.linalg.norm(vec) * 2 ** (k / 2)))
            rand = lambda: setk(k, r)
        split = 'dev' if DRY else 'test'
        rv, rt = rows_of(A_, split, v, f_, LIM), rows_of(A_, split, t_, f_, LIM); allr = np.r_[rv, rt]; H.push(None); mb = PR.margins(H, allr)
        setk(k); mp = PR.margins(H, allr); xn = ppl_nll(H, xw, yw); rand(); mr = PR.margins(H, allr); H.push(None)
        arrs.update({f'{v}_rows': allr, f'{v}_valid': np.r_[np.ones(len(rv)), np.zeros(len(rt))], f'{v}_m0': mb, f'{v}_push': mp, f'{v}_rand': mr, f'{v}_nll': xn})
        o.update(test_dm_valid=float((mp - mb)[:len(rv)].mean()), test_dm_twin=float((mp - mb)[len(rv):].mean()), test_dm_rand_valid=float((mr - mb)[:len(rv)].mean()), cost=float(np.exp(xn.mean() - nll0.mean()) - 1))
        log(stem, f'{v}: test dm valid {o["test_dm_valid"]:.4f} twin {o["test_dm_twin"]:.4f} random {o["test_dm_rand_valid"]:.4f}; perplexity cost {o["cost"]:.4%}')
        np.savez(WORK / f'test_{stem}{SUF}.npz', **arrs); jdump(out, WORK / f'test_{stem}{SUF}.json')
    np.savez(WORK / f'test_{stem}{SUF}.npz', **arrs); jdump(out, WORK / f'test_{stem}{SUF}.json'); log(stem, 'test done')


# ---------------------------------------------------------------- stage: score
def score(outdir):
    T = {s: json.loads((WORK / f'test_{s}{SUF}.json').read_text()) for s in ('l8', 'w2')}; Z = {s: np.load(WORK / f'test_{s}{SUF}.npz') for s in T}
    meta = json.loads((WORK / 'meta_l8.json').read_text()); g = np.array([x['content'] for x in meta]); cont = np.arange(3 if DRY else 60)
    BI = np.random.default_rng(31).integers(len(cont), size=(NB, len(cont)))
    ci = lambda per: [float(per.mean()), *[float(x) for x in np.percentile(per[BI].mean(1), [2.5, 97.5])]]
    res = dict(dry=DRY, forms={}); per = {}
    for v, _, _ in FORMS:
        r = res['forms'][v] = {}
        for s in T:
            if f'{v}_rows' not in Z[s]: continue
            rows, val = Z[s][f'{v}_rows'], Z[s][f'{v}_valid'] > .5; dm, dr = Z[s][f'{v}_push'] - Z[s][f'{v}_m0'], Z[s][f'{v}_rand'] - Z[s][f'{v}_m0']
            pc = lambda x, msk: np.array([x[msk & (g[rows] == c)].mean() for c in cont])
            p = per[s, v] = dict(valid=pc(dm, val), twin=pc(dm, ~val), rand=pc(dr, val)); p['sel'] = p['valid'] - p['twin']
            r[s] = dict(dm_valid=ci(p['valid']), dm_twin=ci(p['twin']), dm_random=ci(p['rand']), push_minus_random=ci(p['valid'] - p['rand']), selectivity=ci(p['sel']),
                        cost=T[s]['forms'][v]['cost'], target=T[s]['forms'][v]['target'], kept=T[s]['forms'][v]['kept'])
            r[s]['writes'] = bool(r[s]['dm_valid'][0] >= WRITES and r[s]['dm_valid'][1] > 0 and r[s]['push_minus_random'][1] > 0)
    calls = {}
    for c_, s in (('WV1', 'l8'), ('WV2', 'w2')):
        n = sum(res['forms'][v].get(s, {}).get('writes', False) for v, _, _ in FORMS); calls[c_] = dict(forms_writing=n, hit=n >= 3)
    kept = [v for v, _, _ in FORMS if T['l8']['forms'][v].get('kept') and ('l8', v) in per and ('w2', v) in per]; res['kept_forms'] = kept
    if kept:
        d = np.mean([per['l8', v]['sel'] - per['w2', v]['sel'] for v in kept], 0); rd = ci(d); calls['WV3'] = dict(reading=rd, hit=bool(rd[0] >= .1 and rd[1] > 0))
        cw, cs = (float(np.mean([T[s]['forms'][v]['cost'] for v in kept])) for s in ('l8', 'w2')); calls['WV4'] = dict(well_cost=cw, steering_cost=cs, ratio=cw / cs if cs else None, hit=bool(cw <= .5 * cs))
        W = np.random.default_rng(37).integers(len(Z['l8']['nll0']), size=(NB, len(Z['l8']['nll0'])))
        cb = {s: np.mean([np.exp(Z[s][f'{v}_nll'][W].mean(1) - Z[s]['nll0'][W].mean(1)) - 1 for v in kept], 0) for s in ('l8', 'w2')}
        calls['WV4']['window_resampled'] = dict(well=[float(x) for x in np.percentile(cb['l8'], [2.5, 97.5])], steering=[float(x) for x in np.percentile(cb['w2'], [2.5, 97.5])],
                                               ratio=[float(x) for x in np.percentile(cb['l8'] / cb['w2'], [2.5, 97.5])])
    else:
        calls['WV3'] = dict(reading=None, hit=False); calls['WV4'] = dict(hit=False)
    res['frames'] = {}                    # not called: the readings per frame
    for fn, fl in (('conditional', ('MP', 'MT')), ('disjunctive', ('DS1', 'DS2'))):
        o = res['frames'][fn] = {}
        for s in ('l8', 'w2'):
            have = [v for v in fl if (s, v) in per]
            if have:
                o[s] = {k: ci(np.mean([per[s, v][k] for v in have], 0)) for k in ('valid', 'twin', 'rand', 'sel')}; o[s]['cost'] = float(np.mean([T[s]['forms'][v]['cost'] for v in have])); o[s]['forms'] = have
        kf = [v for v in fl if v in kept]
        if kf: o['selectivity well minus steering'] = ci(np.mean([per['l8', v]['sel'] - per['w2', v]['sel'] for v in kf], 0)); o['kept'] = kf
        both = [v for v in fl if ('l8', v) in per and ('w2', v) in per]
        if both: o['selectivity well minus steering, every form read'] = ci(np.mean([per['l8', v]['sel'] - per['w2', v]['sel'] for v in both], 0))
    res['calls'] = calls; res['dev'] ={s: json.loads((WORK / f'dev_{s}{SUF}.json').read_text()) for s in T}
    for s in res['dev']:
        for v in res['dev'][s].get('forms', {}):
            for k in ('mu', 'Bt', 'v'): res['dev'][s]['forms'][v].pop(k, None)
    res['test'] = T; Path(outdir).mkdir(parents=True, exist_ok=True); jdump(res, Path(outdir) / f'template_well_steering{SUF}.json')
    for v, _, _ in FORMS:
        for s in ('l8', 'w2'):
            q = res['forms'][v].get(s)
            if q: print(f"{v:3s} {s}: dm valid {q['dm_valid'][0]:+.3f} [{q['dm_valid'][1]:+.3f}, {q['dm_valid'][2]:+.3f}]  twin {q['dm_twin'][0]:+.3f}  random {q['dm_random'][0]:+.3f}  "
                        f"push-random lo {q['push_minus_random'][1]:+.3f}  selectivity {q['selectivity'][0]:+.3f}  cost {q['cost']:.4%}  target {q['target']:.3f}  writes {q['writes']}")
    for fn, o in res['frames'].items():
        for s in ('l8', 'w2'):
            if s in o: print(f"{fn:11s} {s}: dm valid {o[s]['valid'][0]:+.3f}  twin {o[s]['twin'][0]:+.3f}  selectivity {o[s]['sel'][0]:+.3f} [{o[s]['sel'][1]:+.3f}, {o[s]['sel'][2]:+.3f}]  cost {o[s]['cost']:.4%}")
        if 'selectivity well minus steering' in o: print(f"{fn:11s} selectivity well minus steering", ' '.join(f'{x:+.3f}' for x in o['selectivity well minus steering']))
    for c_, q in calls.items(): print(c_, 'HIT' if q['hit'] else 'MISS', {k: x for k, x in q.items() if k != 'hit'})


if __name__ == '__main__':
    if STAGE == 'prep': prep(POS[0], POS[1].split(','))
    elif STAGE == 'dev': dev(POS[0], POS[1], OPTS.get('sub'))
    elif STAGE == 'test': test(POS[0], POS[1], OPTS.get('sub'))
    elif STAGE == 'score': score(POS[0])
    else: sys.exit(__doc__)
