#!/usr/bin/env python3
"""Closed-form embedding and head tables from next-token counts: the readings of 2026-12-26.

    python3 analytic_tables.py WORK OUT STAGE [key=value ...]

Question (companion_notes/productization/analytic_tables/): the input embedding E and the output head W hold
38.6M of a Gen 3 model's 76.6M parameters. Can they be built in closed form from corpus counts?

Stages (each writes its own files in WORK and resumes from them; OUT receives the JSON of the readings):

  count    next-token pair counts n_xy over the training pool, less a held-out tail       -> WORK/counts.npz
  bigram   the smoothed bigram model p(y|x) = (n_xy + kappa_x p(y)) / (n_x + kappa_x): the smoothing kappa_x is
           chosen on the held-out tail; losses on the tail and on the validation windows   -> WORK/bigram.json
  svd      the spectral tables. With S_xy = log(1 + n_xy / (kappa_x p(y))) (sparse, >= 0),
               softmax_y( log p(y) + S_xy ) = p(y|x)   exactly,
           so the logits of the bigram model are a bias plus a matrix, and a rank-r factorisation of that matrix
           is a zero-layer model with an input table and an output table of width r. The factorisation minimises
               sum_xy a_x q_y ( S_xy - c_x - g_y - e_x . w_y )^2
           (c_x cancels in the softmax, g_y joins the bias), which for product weights is the SVD of
           D_a^1/2 S~ D_q^1/2 with S~ the weighted double-centred S. Weights a = p_in^alpha, q = p^alpha for
           alpha in ALPHAS (0 = uniform, 1 = frequency). Randomised subspace iteration, K columns.
                                                                              -> WORK/svd_a<alpha>.npz
  zero     zero-layer loss of each weighting at each rank, on the held-out tail and the validation windows
                                                                              -> WORK/zero.json
  tables   readings on trained tables (no model run): spectrum and effective rank by frequency band; held-out
           R^2 of a linear map from the spectral rows, and from other models' rows, to each trained table
                                                                              -> WORK/tables.json
  plug     readings that run a model on validation windows: trained tables replaced by their spectral
           predictions, by their own rank-r truncations, by narrower rows for the rare types
                                                                              -> WORK/plug_<name>.json
  arm      design readings for an arm with frozen spectral tables and two trained maps (spectral_tables.py):
           row lengths; the zero-layer loss when the state is normalised as the model normalises it; an
           untrained SR2-NP with the tables installed (parameters, loss at step 0 over the maps' starting
           scales, gradient norms); writes the tables file an arm would load  -> WORK/arm.json,
           WORK/spectral_tables_owt_a<alpha>_r384.npz
  ff14     design readings for a GPT-2 twin of FF14 with the same frozen tables (after arm): how FF14 carries its
           unigram prior without an output bias and what a frozen head can carry; FF14's residual stream; the
           untrained twin at step 0 over its starting scales and three forms of the head (output bias, none, none
           with ln_f's bias at the prior); gradient norms; the maps in a zero-layer probe under the GPT-2
           notebook's optimiser settings                                    -> WORK/ff14.json
  init     design readings for a twin of SR2-NP whose trained tables start at the spectral tables (after arm): the
           start against SR2-NP's random start (loss, lengths, entry sizes against AdamW's step, gradient norms),
           and a zero-layer probe of how much of each start AdamW keeps   -> WORK/init.json
  head     sizing of a trained part on the output side (after arm): how much of a trained head, as the states
           that reach it see it, each form reproduces from the frozen spectral output table: a trained map; the
           map and a gain per token type; the map and r trained columns; all three; r trained columns with no
           table. Least-squares fits to the trained head in the metric of the states' covariance, weighted by
           token frequency, then the loss with each fitted head on validation windows, from the model's own
           final states. For SR2-NP, FF14 and SR2-NP-L8                    -> WORK/head_<name>.json
  report   gathers the stage files into OUT/analytic_tables.json and prints the tables

Options: train=<tokens.npy> val=<tokens.npy> holdout=10000000 chunk=100000000 K=832 power=4 threads=8
         windows=128 models=<name:folder,...> plug=<name> plug_windows=64 arm_windows=16 probe_steps=400
         ff14_out=0.10,0.14,0.18,0.23,0.30 head_models=SR2-NP,FF14,SR2-NP-L8 head_windows=128 head_fit_windows=64
         head_iters=80

Every reading is descriptive and no model is trained. The one exception is in the arm stage: the two
384 x 384 maps of a zero-layer model are trained for a few hundred steps, to see that they train stably.
"""
import json, sys, time
from pathlib import Path

import numpy as np

WORK, OUT, STAGE = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
OPTS = dict(a.split('=', 1) for a in sys.argv[4:] if '=' in a)
DL = Path.home() / 'Downloads'
DATA = DL / 'semsimula_fock_gamma_sweep_aniso_gaussian_fockreg_d384/data'
TRAIN = Path(OPTS.get('train', DATA / 'openwebtext_train_1000M.npy'))
VAL = Path(OPTS.get('val', DATA / 'openwebtext_val_2M.npy'))
V = 50257
HOLD = int(OPTS.get('holdout', 10_000_000))
CHUNK = int(OPTS.get('chunk', 100_000_000))
K = int(OPTS.get('K', 832))
POWER = int(OPTS.get('power', 4))
THREADS = int(OPTS.get('threads', 8))
NWIN, T = int(OPTS.get('windows', 128)), 512
ALPHAS = (0.0, 0.5, 1.0)
RANKS = (48, 96, 192, 384, 768)
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def say(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


# ---------------------------------------------------------------------------------------------------- data
def val_windows(n=None):
    """The windows of frequency_quintile_loss.py: n windows of T + 1 validation tokens, evenly spaced."""
    v = np.load(VAL).astype(np.int64)
    starts = (np.arange(NWIN) * ((len(v) - (T + 1)) / NWIN)).astype(np.int64)
    xy = np.stack([v[s:s + T + 1] for s in starts])
    xy = xy if n is None else xy[:n]
    return xy[:, :T], xy[:, 1:]


def held_out_pairs():
    ids = np.load(TRAIN, mmap_mode='r')
    tail = np.asarray(ids[len(ids) - HOLD - 1:]).astype(np.int64)
    return tail[:-1], tail[1:]


def load_counts():
    import scipy.sparse as sp
    z = np.load(WORK / 'counts.npz')
    return sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=(V, V)), int(z['n_pairs'])


class Counts:
    """n_xy with a sorted key for lookups, and the marginals."""

    def __init__(self):
        self.C, self.n_pairs = load_counts()
        C = self.C
        assert C.has_canonical_format
        self.rows = np.repeat(np.arange(V, dtype=np.uint32), np.diff(C.indptr))
        self.key = self.rows * np.uint32(V) + C.indices.astype(np.uint32)
        assert np.all(self.key[1:] > self.key[:-1])
        self.n_in = np.asarray(C.sum(1)).ravel().astype(np.float64)       # n_x: count of x as the current token
        self.n_out = np.asarray(C.sum(0)).ravel().astype(np.float64)      # count of y as the next token
        self.followers = np.diff(C.indptr).astype(np.float64)             # distinct next tokens seen after x
        self.p = (self.n_out + 1.0) / (self.n_pairs + V)                  # add-one smoothed, as the runs' table
        self.p_in = (self.n_in + 1.0) / (self.n_pairs + V)

    def lookup(self, x, y):
        k = (x.astype(np.uint64) * V + y.astype(np.uint64)).astype(np.uint32)
        i = np.searchsorted(self.key, k)
        i[i == len(self.key)] = 0
        hit = self.key[i] == k
        return np.where(hit, self.C.data[i], 0).astype(np.float64)

    def kappa(self, spec):
        """'wb<c>': c times the number of distinct followers (Witten-Bell at c = 1); 'k<v>': the constant v."""
        if spec.startswith('wb'):
            return np.maximum(float(spec[2:] or 1) * self.followers, 1e-3)
        return np.full(V, float(spec[1:]))

    def nll(self, x, y, kap):
        n = self.lookup(x, y)
        return -(np.log(n + kap[x] * self.p[y]) - np.log(self.n_in[x] + kap[x]))


# --------------------------------------------------------------------------------------------------- count
def stage_count():
    import scipy.sparse as sp
    ids = np.load(TRAIN, mmap_mode='r')
    assert ids.dtype == np.uint16 and ids.max() < V if len(ids) < 10 ** 7 else ids.dtype == np.uint16
    n_tok = len(ids) - HOLD                       # tokens 0 .. n_tok-1 are counted; the tail is held out
    total = None
    for a in range(0, n_tok - 1, CHUNK):
        b = min(a + CHUNK, n_tok - 1)
        x = np.asarray(ids[a:b + 1]).astype(np.uint32)
        key = x[:-1] * np.uint32(V) + x[1:]
        u, c = np.unique(key, return_counts=True)
        rows = (u // V).astype(np.int64)
        indptr = np.zeros(V + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=V), out=indptr[1:])
        m = sp.csr_matrix((c.astype(np.int32), (u % V).astype(np.int32), indptr), shape=(V, V))
        total = m if total is None else total + m
        say(f'pairs {b:,}/{n_tok - 1:,}: distinct in chunk {len(u):,}, so far {total.nnz:,}')
    total.sort_indices(); total.sum_duplicates()
    assert int(total.sum()) == n_tok - 1
    np.savez(WORK / 'counts.npz', data=total.data.astype(np.int32), indices=total.indices.astype(np.int32),
             indptr=total.indptr.astype(np.int64), n_pairs=n_tok - 1)
    say(f'counts: {total.nnz:,} distinct pairs of {n_tok - 1:,}; singletons {(total.data == 1).sum():,}')


# -------------------------------------------------------------------------------------------------- bigram
GRID = ['wb0.125', 'wb0.25', 'wb0.5', 'wb1', 'wb2', 'wb4', 'k1', 'k10', 'k100', 'k1000', 'k10000']


def stage_bigram():
    c = Counts()
    xd, yd = held_out_pairs()
    xv, yv = (a.ravel() for a in val_windows())
    res = {'n_pairs': c.n_pairs, 'distinct_pairs': int(c.C.nnz), 'singletons': int((c.C.data == 1).sum()),
           'types_never_current': int((c.n_in == 0).sum()), 'types_never_next': int((c.n_out == 0).sum()),
           'held_out_pairs': len(xd), 'validation_targets': len(xv), 'grid': {}}
    for spec in GRID:
        kap = c.kappa(spec)
        res['grid'][spec] = {'held_out': float(c.nll(xd, yd, kap).mean()), 'validation': float(c.nll(xv, yv, kap).mean())}
        say(spec, res['grid'][spec])
    best = min(GRID, key=lambda s: res['grid'][s]['held_out'])
    res['chosen'] = best
    res['unigram'] = {'held_out': float(-np.log(c.p[yd]).mean()), 'validation': float(-np.log(c.p[yv]).mean())}
    res['bigram'] = res['grid'][best]
    res['held_out_pairs_unseen_share'] = float((c.lookup(xd, yd) == 0).mean())
    res['validation_pairs_unseen_share'] = float((c.lookup(xv, yv) == 0).mean())
    # the frequency bands of the alignment note, by rank of the next-token count
    order = np.argsort(-c.n_out, kind='stable')
    cum = np.cumsum(c.n_out[order]) / c.n_out.sum()
    res['band_token_share'] = {'top100': float(cum[99]), '100-1000': float(cum[999] - cum[99]),
                               '1000-10051': float(cum[10050] - cum[999]), 'rest': float(1 - cum[10050])}
    (WORK / 'bigram.json').write_text(json.dumps(res, indent=1))
    say('chosen', best, res['bigram'], 'unigram', res['unigram'])



# ----------------------------------------------------------------------------------------------------- svd
def chosen_kappa(c):
    return c.kappa(json.loads((WORK / 'bigram.json').read_text())['chosen'])


def log_ratio_matrix(c):
    """S_xy = log(1 + n_xy / (kappa_x p(y))) on the seen pairs; softmax_y(log p(y) + S_xy) is the bigram model."""
    import scipy.sparse as sp
    kap = chosen_kappa(c)
    data = np.log1p(c.C.data / (kap[c.rows] * c.p[c.C.indices]))
    return sp.csr_matrix((data, c.C.indices, c.C.indptr), shape=(V, V)), kap


def par(A, X):
    """A @ X for a sparse A and a dense block X, one thread per group of columns (scipy releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor
    out = np.empty((A.shape[0], X.shape[1]))
    groups = [g for g in np.array_split(np.arange(X.shape[1]), THREADS) if len(g)]

    def f(ix):
        out[:, ix] = A @ np.ascontiguousarray(X[:, ix])
    with ThreadPoolExecutor(len(groups)) as ex:
        list(ex.map(f, groups))
    return out


def stage_svd():
    import scipy.sparse as sp
    c = Counts()
    S, kap = log_ratio_matrix(c)
    # the identity, on a frequent, a middling and a rare current token
    for x in (int(np.argmax(c.n_in)), int(np.argsort(-c.n_in)[5000]), int(np.argsort(-c.n_in)[30000])):
        z = np.log(c.p) + S[x].toarray().ravel()
        pz = np.exp(z - z.max()); pz /= pz.sum()
        exact = (c.C[x].toarray().ravel() + kap[x] * c.p) / (c.n_in[x] + kap[x])
        assert np.abs(pz - exact / exact.sum()).max() < 1e-12, x
    say('identity softmax(log p + S) = bigram: checked on three rows; nnz', S.nnz)
    only = [float(a) for a in OPTS['alphas'].split(',')] if 'alphas' in OPTS else ALPHAS
    for alpha in only:
        f = WORK / f'svd_a{alpha:g}.npz'
        if f.exists():
            say(f.name, 'exists'); continue
        a = c.p_in ** alpha; a /= a.sum()
        q = c.p ** alpha; q /= q.sum()
        r, g = S @ q, S.T @ a                              # weighted row and column means
        m = float(a @ r)
        sa, sq = np.sqrt(a), np.sqrt(q)
        B = (sp.diags(sa) @ S @ sp.diags(sq)).tocsr()
        Bt = B.T.tocsr()
        fro2 = float((B.data ** 2).sum() - a @ r ** 2 - q @ g ** 2 + m ** 2)

        def MM(X):                                         # M X, M = D_a^1/2 (S - r 1' - 1 g' + m 1 1') D_q^1/2
            t = sq @ X
            return par(B, X) - np.outer(sa * r, t) - np.outer(sa, (sq * g) @ X) + m * np.outer(sa, t)

        def MtM(X):                                        # M' X
            t = sa @ X
            return par(Bt, X) - np.outer(sq, (sa * r) @ X) - np.outer(sq * g, t) + m * np.outer(sq, t)

        rng = np.random.default_rng(0)
        Q = np.linalg.qr(MM(rng.standard_normal((V, K))))[0]
        say(f'alpha {alpha:g}: first sketch')
        for i in range(POWER):
            Z = np.linalg.qr(MtM(Q))[0]
            Q = np.linalg.qr(MM(Z))[0]
            say(f'alpha {alpha:g}: power iteration {i + 1}/{POWER}')
        Ub, s, Vt = np.linalg.svd(MtM(Q).T, full_matrices=False)
        U = Q @ Ub
        resid = {}
        for i in (0, 47, 191, 383, 767):
            if i < K:
                resid[i + 1] = float(np.linalg.norm(MM(Vt[i][:, None]).ravel() - s[i] * U[:, i]) / s[i])
        say(f'alpha {alpha:g}: sigma_1 {s[0]:.4g}, sigma_384 {s[383]:.4g}, captured at 384 '
            f'{(s[:384] ** 2).sum() / fro2:.4f}; residuals {resid}')
        np.savez(f, U=U.astype(np.float32), s=s, Vv=Vt.T.astype(np.float32), a=a, q=q, g=g, r=r, m=m, fro2=fro2,
                 alpha=alpha, resid=json.dumps(resid))


def spectral(alpha, rank):
    """The tables of one weighting at one rank: input rows e_x, output rows w_y, and the bias log p(y) + g_y,
    so that the zero-layer logits are bias_y + e_x . w_y. Returns (E0, W0, column offsets g)."""
    z = np.load(WORK / f'svd_a{alpha:g}.npz')
    h = np.sqrt(z['s'][:rank])
    E0 = z['U'][:, :rank].astype(np.float64) * h / np.sqrt(z['a'])[:, None]
    W0 = z['Vv'][:, :rank].astype(np.float64) * h / np.sqrt(z['q'])[:, None]
    return E0, W0, z['g']


# ---------------------------------------------------------------------------------------------------- zero
def zero_layer_loss(E0, W0, bias, x, y, chunk=1024):
    """-log softmax_y(bias + E0[x] . W0) at each (x, y); one row of logits per distinct x."""
    import torch
    torch.set_num_threads(THREADS)
    ux, inv = np.unique(x, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    bounds = np.searchsorted(inv[order], np.arange(len(ux) + 1))
    Wt = torch.from_numpy(W0.astype(np.float32)).T.contiguous()
    b = torch.from_numpy(bias.astype(np.float32))
    Et = torch.from_numpy(E0.astype(np.float32))
    loss = np.empty(len(x), dtype=np.float32)
    for i0 in range(0, len(ux), chunk):
        i1 = min(i0 + chunk, len(ux))
        lp = torch.log_softmax(Et[torch.from_numpy(ux[i0:i1])] @ Wt + b, dim=1)
        idx = order[bounds[i0]:bounds[i1]]
        loss[idx] = -lp[torch.from_numpy(inv[idx] - i0), torch.from_numpy(y[idx])].numpy()
    return loss


def stage_zero():
    c = Counts()
    xd, yd = held_out_pairs()
    sub = np.random.default_rng(0).choice(len(xd), 2_000_000, replace=False)   # 2M of the held-out pairs
    xd, yd = xd[sub], yd[sub]
    xv, yv = (a.ravel() for a in val_windows())
    x, y = np.concatenate([xd, xv]), np.concatenate([yd, yv])
    nd = len(xd)
    kap = chosen_kappa(c)
    big = c.nll(x, y, kap).astype(np.float32)
    uni = -np.log(c.p[y]).astype(np.float32)
    res = {'held_out_pairs': nd, 'validation_targets': len(xv),
           'unigram': {'held_out': float(uni[:nd].mean()), 'validation': float(uni[nd:].mean())},
           'bigram': {'held_out': float(big[:nd].mean()), 'validation': float(big[nd:].mean())}, 'spectral': {}}
    np.save(WORK / 'zero_val_unigram.npy', uni[nd:]); np.save(WORK / 'zero_val_bigram.npy', big[nd:])
    for alpha in ALPHAS:
        z = np.load(WORK / f'svd_a{alpha:g}.npz')
        cap = np.cumsum(z['s'] ** 2) / float(z['fro2'])
        for rank in [r for r in RANKS if r <= len(z['s'])]:
            E0, W0, g = spectral(alpha, rank)
            ls = zero_layer_loss(E0, W0, np.log(c.p) + g, x, y)
            res['spectral'][f'a{alpha:g}_r{rank}'] = {
                'alpha': alpha, 'rank': rank, 'held_out': float(ls[:nd].mean()), 'validation': float(ls[nd:].mean()),
                'captured': float(cap[rank - 1])}
            np.save(WORK / f'zero_val_a{alpha:g}_r{rank}.npy', ls[nd:])
            say(f'alpha {alpha:g} rank {rank}:', res['spectral'][f'a{alpha:g}_r{rank}'])
    best = min(ALPHAS, key=lambda al: res['spectral'][f'a{al:g}_r384']['held_out'])
    res['best_alpha'] = best
    (WORK / 'zero.json').write_text(json.dumps(res, indent=1))
    say('best weighting at rank 384 on the held-out slice: alpha', best)


# -------------------------------------------------------------------------------------------------- tables
_P = 'semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_'
_S = 'probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_'
MODELS = {   # name: (run folder in ~/Downloads, checkpoint glob below it, training tokens)
    'SR2-NP': (_P + 'L2' + _S + 'idt4_lr0p0012_noattn', 'checkpoints/fock_cfc_*_best.published.pt', '0.5B'),
    'SR2-NP-L8': (_P + 'L8' + _S + 'lr0p0012_noattn', 'checkpoints/fock_cfc_*_best.published.pt', '0.5B'),
    'SR2-NP-L8-2B': (_P + 'st130000_L8' + _S + 'lr0p0012_noattn', 'checkpoints/fock_cfc_*_best.published.pt', '2B'),
    'SR2-NP-L8-4B': (_P + 'st260000_pool4000M_L8' + _S + 'lr0p0012_noattn', 'checkpoints/fock_cfc_*_best.published.pt', '4B'),
    'FF14': ('semsimula_matched_gpt2_L8_h6_untied_ff5376', 'checkpoints/gpt2_baseline_best.published.pt', '0.5B'),
    'FF14-4B': ('semsimula_matched_gpt2_L8_h6_untied_ff5376_4B', 'checkpoints_*/gpt2_baseline_best.published.pt', '4B'),
}


def load_tables(name):
    import torch
    folder, pat, _ = MODELS[name]
    ck = [p for p in (DL / folder).glob(pat) if '_step' not in p.name]
    assert len(ck) == 1, (name, ck)
    d = torch.load(ck[0], map_location='cpu', weights_only=False)
    sd = d['model_state_dict']
    E = sd['E.weight' if 'E.weight' in sd else 'tok_emb.weight'].double().numpy()
    return E, sd['lm_head.weight'].double().numpy(), {'step': int(d.get('step', -1)), 'val_loss': float(d.get('val_loss', np.nan))}


def run_frequencies():
    """The runs' own training frequencies (logfreq_surprisal of SR2-NP), the fifths and the bands of the alignment note."""
    import torch
    folder, pat, _ = MODELS['SR2-NP']
    ck = [p for p in (DL / folder).glob(pat) if '_step' not in p.name][0]
    s = torch.load(ck, map_location='cpu', weights_only=False)['model_state_dict']['logfreq_surprisal'].double().numpy()
    order = np.argsort(s, kind='stable')                       # most frequent first
    rank = np.empty(V, dtype=np.int64); rank[order] = np.arange(V)
    fifth = np.empty(V, dtype=np.int64)
    for qn, ids in enumerate(np.array_split(np.argsort(-s, kind='stable'), 5)):
        fifth[ids] = qn                                        # Q0 rarest .. Q4 most frequent
    return np.exp(-s), rank, fifth


BANDS = (('top100', 0, 100), ('100-1000', 100, 1000), ('1000-10051', 1000, 10051), ('rest', 10051, V))


def spectrum(X, w=None):
    """Singular values of the rows of X about their (weighted) mean, rows weighted by w."""
    w = np.ones(len(X)) if w is None else w
    w = w / w.sum()
    Xc = (X - w @ X) * np.sqrt(w)[:, None]
    s2 = np.linalg.svd(Xc, compute_uv=False) ** 2
    cum = np.cumsum(s2) / s2.sum()
    return {'participation_ratio': float(s2.sum() ** 2 / (s2 ** 2).sum()),
            'rank_for': {str(t): int(np.searchsorted(cum, t) + 1) for t in (0.5, 0.8, 0.9, 0.95, 0.99)},
            'captured_at': {str(r): float(cum[r - 1]) for r in (24, 48, 96, 192, 288)},
            'sigma2': (s2 / s2.sum()).tolist()}


RIDGE = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)        # ridge strengths, in units of the number of fitted types


def cv_r2(X, Ys, rank, fit_mask, seed=0, folds=5):
    """Held-out R^2 of a linear map with an intercept, X -> Y, for every target Y in the dict Ys at once.

    The map is fitted on the types in fit_mask less the fold and read on the fold. Predictors are standardised and
    targets centred on the fitted types, so the intercept is free. One SVD of the predictors per fold gives the
    least-squares map (ridge 0) and the ridge maps of every strength in RIDGE: with X = U S V', the coefficients are
    V diag(S / (S^2 + lambda n)) U'Y, n the number of fitted types. R^2 is pooled per frequency band:
    1 - sum |Y - Yhat|^2 / sum |Y - mean|^2, the mean row taken over all types.
    Returns {target: {'ls': {band: R^2}, 'ridge': {band: R^2}, 'ridge_strength': c}}; 'ridge' is the strength with the
    highest pooled held-out R^2 over the fitted types, one choice per target among len(RIDGE)."""
    keys = list(Ys)
    Yc = np.concatenate([Ys[k] - Ys[k].mean(0) for k in keys], 1)
    cuts = np.cumsum([0] + [Ys[k].shape[1] for k in keys])
    fold = np.random.default_rng(seed).integers(0, folds, size=len(X))
    Yhat = np.zeros((len(RIDGE),) + Yc.shape, dtype=np.float32)
    for k in range(folds):
        tr, te = fit_mask & (fold != k), fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        ym = Yc[tr].mean(0)
        U, S, Vt = np.linalg.svd((X[tr] - mu) / sd, full_matrices=False)
        UtY = U.T @ (Yc[tr] - ym)
        Xte = ((X[te] - mu) / sd) @ Vt.T
        n = int(tr.sum())
        for j, c in enumerate(RIDGE):
            Yhat[j, te] = (Xte * (S / (S ** 2 + c * n))) @ UtY + ym
    masks = {name: (rank >= lo) & (rank < hi) for name, lo, hi in BANDS}
    masks.update({'top1000': rank < 1000, 'top10051': rank < 10051, 'fitted': fit_mask})
    out = {}
    for t, key in enumerate(keys):                         # squared error per type first, then the band sums
        sl = slice(cuts[t], cuts[t + 1])
        tot_row = (Yc[:, sl] ** 2).sum(1)
        err_row = [((Yc[:, sl] - Yhat[j][:, sl]) ** 2).sum(1) for j in range(len(RIDGE))]
        r2 = [{name: float(1 - err_row[j][mk].sum() / tot_row[mk].sum()) for name, mk in masks.items()}
              for j in range(len(RIDGE))]
        jb = int(np.argmax([r['fitted'] for r in r2]))
        out[key] = {'ls': r2[0], 'ridge': r2[jb], 'ridge_strength': RIDGE[jb]}
    return out


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def stage_tables():
    pi, rank, fifth = run_frequencies()
    best = json.loads((WORK / 'zero.json').read_text())['best_alpha']
    names = OPTS['models'].split(',') if 'models' in OPTS else list(MODELS)
    tabs = {n: load_tables(n) for n in names}
    res = {'best_alpha': best, 'models': {n: dict(tabs[n][2], tokens=MODELS[n][2]) for n in names},
           'spectrum': {}, 'r2': {}}
    freq, rare = fifth == 4, fifth < 4
    for n in names:
        E, W, _ = tabs[n]
        res['spectrum'][n] = {}
        for role, X in (('input', E), ('head', W)):
            res['spectrum'][n][role] = {
                'all, unweighted': spectrum(X), 'all, frequency-weighted': spectrum(X, pi),
                'most frequent fifth, unweighted': spectrum(X[freq]),
                'four rarer fifths, unweighted': spectrum(X[rare]),
                'four rarer fifths, frequency-weighted': spectrum(X[rare], pi[rare]),
                'median_norm_by_fifth': [float(np.median(np.linalg.norm(X[fifth == k] - X.mean(0), axis=1))) for k in range(5)]}
        say('spectrum', n, {r: round(res['spectrum'][n][r]['all, frequency-weighted']['participation_ratio'], 1) for r in ('input', 'head')})
    # sources: the spectral tables of each weighting, and trained tables as yardsticks
    src = {}
    for alpha in ALPHAS:
        E0, W0, _ = spectral(alpha, 384)
        src[f'spectral input, alpha {alpha:g}'] = E0
        src[f'spectral output, alpha {alpha:g}'] = W0
    E0, W0, _ = spectral(best, 384)
    src['spectral input, unit rows'] = unit(E0)
    src['spectral output, unit rows'] = unit(W0)
    src['spectral input and output'] = np.concatenate([E0, W0], 1)
    E7, W7, _ = spectral(best, min(768, K))
    src['spectral input, rank 768'] = E7
    src['spectral output, rank 768'] = W7
    src['shuffled rows (null)'] = E0[np.random.default_rng(1).permutation(V)]
    fits = {'all types': np.ones(V, dtype=bool), 'most frequent fifth': rank < 10051}
    targets = {f'{n}|{role}': tabs[n][i] for n in names for i, role in enumerate(('input', 'head'))}
    for n in names:
        src[f'{n} input'], src[f'{n} head'] = tabs[n][0], tabs[n][1]
    got = {}
    for sn, X in src.items():
        got[sn] = {fn: cv_r2(X, targets, rank, fm) for fn, fm in fits.items()}
        say('r2 from', sn, {k: (round(v['ls']['top1000'], 3), round(v['ridge']['top1000'], 3), v['ridge_strength'])
                            for k, v in got[sn]['most frequent fifth'].items() if k.startswith('SR2-NP|')})
    for n in names:
        res['r2'][n] = {}
        for role in ('input', 'head'):
            d = {}
            for sn in src:
                if sn in (f'{n} input', f'{n} head'):
                    continue
                d[sn] = {fn: got[sn][fn][f'{n}|{role}'] for fn in fits}
            other = f'{n} head' if role == 'input' else f'{n} input'
            d['own other table'] = {fn: got[other][fn][f'{n}|{role}'] for fn in fits}
            res['r2'][n][role] = d
    (WORK / 'tables.json').write_text(json.dumps(res))


# ---------------------------------------------------------------------------------------------------- plug
def build_model(name):
    """The ladder notebook's own cells with the run folder's switches (copy_split.ladder_model), keeping the model."""
    import torch
    dbg = Path(__file__).resolve().parent
    sys.path.insert(0, str(dbg))
    src = (dbg / 'copy_split.py').read_text()
    src = src[:src.index("\nif MODE == 'nll':")]
    argv = sys.argv
    sys.argv = ['copy_split.py', str(WORK / 'harness'), 'probe', 'windows=1', f'threads={THREADS}']
    cs = {'__name__': 'copy_split', '__file__': str(dbg / 'copy_split.py')}
    exec(compile(src, str(dbg / 'copy_split.py'), 'exec'), cs)
    folder = MODELS[name][0]
    run, desc = cs['ladder_model'](folder, None)
    sys.argv = argv
    model = next(cl.cell_contents for cl in run.__closure__ if isinstance(cl.cell_contents, torch.nn.Module))
    return model, run, desc


def weighted_truncation(X, w, r, basis_rows=None):
    """Keep the weighted mean row; project the rest on the top r right singular directions of the weighted rows
    (of basis_rows if given, else of all)."""
    w = w / w.sum()
    mu = w @ X
    Xc = X - mu
    b = np.ones(len(X), dtype=bool) if basis_rows is None else basis_rows
    Vt = np.linalg.svd(Xc[b] * np.sqrt(w[b])[:, None], full_matrices=False)[2][:r]
    return mu + (Xc @ Vt.T) @ Vt


def linear_fit(X, Y, mask, ridge=0.0):
    """The map of cv_r2 fitted on every type in mask and applied to all types: standardised predictors, an
    intercept, ridge strength in units of the number of fitted types (0 = least squares)."""
    mu, sd, ym = X[mask].mean(0), X[mask].std(0) + 1e-12, Y[mask].mean(0)
    U, S, Vt = np.linalg.svd((X[mask] - mu) / sd, full_matrices=False)
    coef = (Vt.T * (S / (S ** 2 + ridge * int(mask.sum())))) @ (U.T @ (Y[mask] - ym))
    return ((X - mu) / sd) @ coef + ym


def stage_plug():
    import torch
    torch.set_num_threads(THREADS)
    name = OPTS.get('plug', 'SR2-NP')
    nw = int(OPTS.get('plug_windows', 64))
    X, Y = val_windows(nw)
    pi, rank, fifth = run_frequencies()
    best = json.loads((WORK / 'zero.json').read_text())['best_alpha']
    model, run, desc = build_model(name)
    say('model', name, desc)
    E = model.E.weight.detach().double().numpy().copy()
    W = model.lm_head.weight.detach().double().numpy().copy()
    E0, W0, _ = spectral(best, 384)
    freq, rare, allm = rank < 10051, rank >= 10051, np.ones(V, dtype=bool)
    variants = {'trained': (None, None)}
    Ef, Wf = linear_fit(E0, E, freq), linear_fit(W0, W, freq)
    Ea, Wa = linear_fit(E0, E, allm), linear_fit(W0, W, allm)
    variants.update({'spectral input': (Ef, None), 'spectral head': (None, Wf), 'spectral both': (Ef, Wf),
                     'spectral both, map on all types': (Ea, Wa),
                     'spectral input, frequent fifth only': (np.where(freq[:, None], Ef, E), None),
                     'spectral head, frequent fifth only': (None, np.where(freq[:, None], Wf, W)),
                     'spectral both, frequent fifth only': (np.where(freq[:, None], Ef, E), np.where(freq[:, None], Wf, W))})
    # added after the R^2 readings were seen (not part of the expectations): the ridge maps, with the strengths the
    # held-out types chose in the tables stage, from the rows as constructed and from rows scaled to unit length
    r2 = json.loads((WORK / 'tables.json').read_text())['r2'].get(name, {})
    if r2:
        def strength(role, source):
            return r2[role][source]['most frequent fifth']['ridge_strength']
        si, so = f'spectral input, alpha {best:g}', f'spectral output, alpha {best:g}'
        Er = linear_fit(E0, E, freq, strength('input', si)); Wr = linear_fit(W0, W, freq, strength('head', so))
        Eu = linear_fit(unit(E0), E, freq, strength('input', 'spectral input, unit rows'))
        Wu = linear_fit(unit(W0), W, freq, strength('head', 'spectral output, unit rows'))
        variants.update({'spectral both, ridge': (Er, Wr), 'spectral both, unit rows, ridge': (Eu, Wu),
                         'spectral input, unit rows, ridge': (Eu, None), 'spectral head, unit rows, ridge': (None, Wu),
                         'spectral both, unit rows, ridge, frequent fifth only':
                             (np.where(freq[:, None], Eu, E), np.where(freq[:, None], Wu, W))})
    for r, which in ((48, 'b'), (96, 'ihb'), (192, 'ihb'), (288, 'b')):
        Er, Wr = weighted_truncation(E, pi, r), weighted_truncation(W, pi, r)
        for k, v in (('i', (f'rank {r} input', (Er, None))), ('h', (f'rank {r} head', (None, Wr))), ('b', (f'rank {r} both', (Er, Wr)))):
            if k in which:
                variants[v[0]] = v[1]
    for r, which in ((48, 'b'), (96, 'ihb'), (192, 'b')):
        Er = np.where(rare[:, None], weighted_truncation(E, pi, r, rare), E)
        Wr = np.where(rare[:, None], weighted_truncation(W, pi, r, rare), W)
        for k, v in (('i', (f'rare rows rank {r} input', (Er, None))), ('h', (f'rare rows rank {r} head', (None, Wr))),
                     ('b', (f'rare rows rank {r} both', (Er, Wr)))):
            if k in which:
                variants[v[0]] = v[1]
    wn = pi / pi.sum()
    variants['input rows all equal (floor)'] = (np.tile(wn @ E, (V, 1)), None)
    variants['head rows all equal (floor)'] = (None, np.tile(wn @ W, (V, 1)))
    if 'only' in OPTS:
        variants = {k: v for k, v in variants.items() if k in OPTS['only'].split(';')}
    res = {'model': name, 'windows': nw, 'best_alpha': best, 'variants': {}, 'table_r2': {}}
    for vn, (En, Wn) in variants.items():        # how far each replacement is from the trained table, per token
        d = {}
        for role, Z, Zn in (('input', E, En), ('head', W, Wn)):
            if Zn is not None:
                Zc = Z - wn @ Z
                d[role] = {'weighted': float(1 - (wn @ ((Z - Zn) ** 2).sum(1)) / (wn @ (Zc ** 2).sum(1))),
                           'unweighted': float(1 - ((Z - Zn) ** 2).sum() / ((Z - Z.mean(0)) ** 2).sum())}
        res['table_r2'][vn] = d
    tag = name.replace('-', '').lower()
    for vn, (En, Wn) in variants.items():
        cache = WORK / f"plug_{tag}_{vn.replace(' ', '_').replace(',', '').replace('(', '').replace(')', '')}_{nw}.npy"
        if cache.exists():
            ce = np.load(cache)
        else:
            with torch.no_grad():
                model.E.weight.copy_(torch.from_numpy(E if En is None else En).float())
                model.lm_head.weight.copy_(torch.from_numpy(W if Wn is None else Wn).float())
            ce = np.zeros(X.shape, dtype=np.float32)
            for i in range(0, len(X), 4):
                lg = run(X[i:i + 4])
                ce[i:i + 4] = torch.nn.functional.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]).float(), torch.from_numpy(Y[i:i + 4]).reshape(-1),
                    reduction='none').reshape(lg.shape[:2]).numpy()
            np.save(cache, ce)
        res['variants'][vn] = ce
        say(f'{vn}: {ce.mean():.4f}')
    with torch.no_grad():                         # the trained tables with no layer between them
        model.E.weight.copy_(torch.from_numpy(E).float()); model.lm_head.weight.copy_(torch.from_numpy(W).float())
        h0 = model._embed(torch.from_numpy(X))
        lg = model.compute_logits(h0)
        res['variants']['trained tables, no layers'] = torch.nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]).float(), torch.from_numpy(Y).reshape(-1), reduction='none').reshape(X.shape).numpy()
    base = res['variants']['trained']
    out = {'model': name, 'checkpoint': desc, 'windows': nw, 'targets': int(X.size), 'best_alpha': best,
           'table_r2': res['table_r2'], 'variants': {}}
    Qy = fifth[Y]
    for vn, ce in res['variants'].items():
        dw = (ce - base).mean(1)
        out['variants'][vn] = {'loss': float(ce.mean()), 'minus_trained': float(dw.mean()),
                               'se': float(dw.std(ddof=1) / np.sqrt(len(dw))),
                               'frequent_fifth_targets': float(ce[Qy == 4].mean()), 'rarer_fifths_targets': float(ce[Qy < 4].mean())}
    (WORK / f'plug_{tag}.json').write_text(json.dumps(out, indent=1))
    say('written', f'plug_{tag}.json')



# ----------------------------------------------------------------------------------------------------- arm
def layer_norm_rows(X):
    """Each row as the model's LayerNorm leaves a state at its starting gain: mean 0 and variance 1 over the row."""
    X = X - X.mean(1, keepdims=True)
    return X / (X.std(1, keepdims=True) + 1e-5)


def held_out_windows(n):
    """n windows of T + 1 tokens, evenly spaced over the held-out tail of the training pool."""
    ids = np.load(TRAIN, mmap_mode='r')
    tail = np.asarray(ids[len(ids) - HOLD:]).astype(np.int64)
    starts = (np.arange(n) * ((len(tail) - (T + 1)) / n)).astype(np.int64)
    xy = np.stack([tail[s:s + T + 1] for s in starts])
    return xy[:, :T], xy[:, 1:]


def build_untrained(name):
    """build_model with the parameters as the notebook's cells initialise them. The harness loads the checkpoint
    as its last step, so the state is copied just before that load and put back after it."""
    import copy, torch
    keep = {}
    load = torch.nn.Module.load_state_dict

    def spy(self, sd, *a, **k):
        if not keep:
            keep['start'] = copy.deepcopy(self.state_dict())
        return load(self, sd, *a, **k)
    torch.nn.Module.load_state_dict = spy
    try:
        model, run, desc = build_model(name)
    finally:
        torch.nn.Module.load_state_dict = load
    model.load_state_dict(keep['start'])
    return model, run


def quantiles(a):
    return [float(v) for v in np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])]


def stage_arm():
    import hashlib, torch
    torch.set_num_threads(THREADS)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from spectral_tables import install_spectral_tables
    c = Counts()
    pi, rank, fifth = run_frequencies()
    best = json.loads((WORK / 'zero.json').read_text())['best_alpha']
    E0, W0, gy = spectral(best, 384)
    logp = np.log(c.p)
    res = {'alpha': best, 'rank': 384}

    # (a) the length of the rows, against the trained tables'
    Et, Wt, _ = load_tables('SR2-NP')
    res['row_length'] = {}
    for nm, X in (('spectral input', E0), ('spectral output', W0), ('SR2-NP input', Et), ('SR2-NP head', Wt)):
        n = np.linalg.norm(X - X.mean(0), axis=1)          # the mean row removed, as in the tables stage
        d = {'all types': quantiles(n), '1,000 most frequent': quantiles(n[rank < 1000]),
             'all types, mean row kept': quantiles(np.linalg.norm(X, axis=1)), 'length of the mean row': float(np.linalg.norm(X.mean(0)))}
        for q in range(5):
            d[f'Q{q}'] = quantiles(n[fifth == q])
        d['slope of log length on log frequency, 20,000 most frequent'] = float(
            np.polyfit(np.log(pi[rank < 20000]), np.log(n[rank < 20000]), 1)[0])
        res['row_length'][nm] = d
        say(nm, 'median length', d['all types'][2], 'by fifth', [round(d[f'Q{q}'][2], 3) for q in range(5)])

    # (b) the zero-layer model when the state that reaches the head is normalised
    xd, yd = held_out_pairs()
    rs = np.random.default_rng(0)
    sub = rs.choice(len(xd), 2_000_000, replace=False)
    xd, yd = xd[sub], yd[sub]
    small = rs.choice(len(xd), 150_000, replace=False)
    xv, yv = (a.ravel() for a in val_windows())
    x, y = np.concatenate([xd, xv]), np.concatenate([yd, yv])
    En = layer_norm_rows(E0)
    Wu = W0 / np.linalg.norm(W0, axis=1, keepdims=True)
    grid_raw = (0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.23, 0.27, 0.32)
    grid_unit = (0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0)
    res['zero_layer'] = {}
    for nm, Ein, Wout, grid, bias in (
            ('as factorised, bias log p + g', E0, W0, (1.0,), logp + gy),
            ('as factorised, bias log p', E0, W0, (1.0,), logp),
            ('state normalised, output rows as factorised, bias log p + g', En, W0, grid_raw, logp + gy),
            ('state normalised, output rows as factorised, bias log p', En, W0, grid_raw, logp),
            ('state normalised, output rows of unit length, bias log p', En, Wu, grid_unit, logp)):
        on_grid = [float(zero_layer_loss(Ein * s, Wout, bias, xd[small], yd[small]).mean()) for s in grid] if len(grid) > 1 else [None]
        s = grid[int(np.argmin(on_grid))] if len(grid) > 1 else 1.0
        ls = zero_layer_loss(Ein * s, Wout, bias, x, y)
        res['zero_layer'][nm] = {'scale': float(s), 'grid': list(grid), 'loss_on_grid': on_grid,
                                 'held_out': float(ls[:len(xd)].mean()), 'validation': float(ls[len(xd):].mean())}
        say(nm, {k: res['zero_layer'][nm][k] for k in ('scale', 'held_out', 'validation')})
    s_head = res['zero_layer']['state normalised, output rows as factorised, bias log p']['scale']

    # (c) an untrained SR2-NP, as it is and with the tables installed
    nw = int(OPTS.get('arm_windows', 16))
    X, Y = held_out_windows(nw)
    model, run = build_untrained('SR2-NP')
    with torch.no_grad():
        model.out_bias.copy_(torch.from_numpy(logp).float())      # the runs' start: the log unigram frequency

    def loss_of():
        ce = np.zeros(X.shape, dtype=np.float32)
        for i in range(0, len(X), 4):
            lg = run(X[i:i + 4])
            ce[i:i + 4] = torch.nn.functional.cross_entropy(
                lg.reshape(-1, lg.shape[-1]).float(), torch.from_numpy(Y[i:i + 4]).reshape(-1),
                reduction='none').reshape(lg.shape[:2]).numpy()
        return float(ce.mean())

    def no_layers():
        with torch.no_grad():
            lg = model.compute_logits(model._project(model._embed(torch.from_numpy(X))))
            return float(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), torch.from_numpy(Y).reshape(-1)))

    def grad_norms(names):
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            _, loss = model(torch.from_numpy(X[:4]), torch.from_numpy(Y[:4]))
            loss.backward()
        ps = dict(model.named_parameters())
        out = {n: float(ps[n].grad.norm()) for n in names}
        out['all parameters'] = float(torch.sqrt(sum((p.grad ** 2).sum() for p in ps.values() if p.grad is not None)))
        model.zero_grad(set_to_none=True)
        return out

    n_all = sum(p.numel() for p in model.parameters())
    arm = {'windows': nw, 'targets': int(X.size), 'unigram': float(-logp[Y].mean()),
           'bigram': float(c.nll(X.ravel(), Y.ravel(), chosen_kappa(c)).mean()),
           'SR2-NP untrained': {'parameters': n_all, 'loss': loss_of(), 'loss_no_layers': no_layers(),
                                'gradient_norm': grad_norms(('E.weight', 'lm_head.weight', 'P', 'out_bias'))}}
    say('untrained SR2-NP', arm['SR2-NP untrained'])
    removed = install_spectral_tables(model, E0, W0, s_head)       # the output table stored times s_head, maps = identity
    n_arm = sum(p.numel() for p in model.parameters())
    assert n_all - n_arm == removed, (n_all, n_arm, removed)
    eye = torch.eye(384)
    med = float(np.median(np.linalg.norm(E0, axis=1)))
    start_len = 0.02 * np.sqrt(384)                    # the length a row of SR2-NP's input table starts with
    arm['with the tables'] = {'parameters': n_arm, 'trained_parameters_removed': removed,
                              'maps': int(model.E.map.numel() + model.lm_head.map.numel()), 'output_scale': float(s_head),
                              'input_scale_for_starting_length': start_len / med,
                              'start': {'loss': loss_of(), 'loss_no_layers': no_layers(),
                                        'gradient_norm': grad_norms(('E.map', 'lm_head.map', 'P', 'out_bias'))}, 'grid': {}}
    say('the arm at its start (maps = identity)', arm['with the tables']['start'])
    for s_in in (start_len / med, 1.0):                # other starting scales: the maps as multiples of the identity
        for s_out in (0.05, 0.10, 0.14, 0.18, 0.23, 0.30):
            with torch.no_grad():
                model.E.map.copy_(s_in * eye); model.lm_head.map.copy_((s_out / s_head) * eye)
            arm['with the tables']['grid'][f'{s_in:.4g}, {s_out:.4g}'] = {
                'input_scale': float(s_in), 'output_scale': float(s_out), 'loss': loss_of(), 'loss_no_layers': no_layers()}
            say('scales', f'{s_in:.4g}, {s_out:.4g}', arm['with the tables']['grid'][f'{s_in:.4g}, {s_out:.4g}'])
    with torch.no_grad():
        model.E.map.copy_(start_len / med * eye); model.lm_head.map.copy_(eye)
    arm['with the tables']['gradient_norm_short_input_rows'] = grad_norms(('E.map', 'lm_head.map', 'P', 'out_bias'))
    res['model'] = arm
    del model

    # (d) do the two maps train stably at the run's peak learning rate? The zero-layer model alone, state normalised
    Fn = torch.nn.functional
    ids = np.load(TRAIN, mmap_mode='r')
    n_pool = len(ids) - HOLD - 1
    Ef, Wf = torch.from_numpy(E0).float(), torch.from_numpy(W0 * s_head).float()
    xe, ye = torch.from_numpy(xd[:8192]), torch.from_numpy(yd[:8192])
    steps, warm, ntok = int(OPTS.get('probe_steps', 400)), 50, 2048
    res['map_probe'] = {'steps': steps, 'warmup_steps': warm, 'tokens_per_step': ntok, 'held_out_pairs': int(len(xe)), 'runs': {}}
    for lr in (1.2e-3,):
        A = torch.eye(384, requires_grad=True); B = torch.eye(384, requires_grad=True)
        bias = torch.from_numpy(logp).float().requires_grad_(True)
        opt = torch.optim.AdamW([{'params': [A, B], 'weight_decay': 0.01}, {'params': [bias], 'weight_decay': 0.0}],
                                lr=lr, betas=(0.9, 0.95))

        def logits(xx):
            return (Fn.layer_norm(Ef[xx] @ A, (384,), eps=1e-5) @ B.T) @ Wf.T + bias

        def held():
            with torch.no_grad():
                return float(sum(Fn.cross_entropy(logits(xe[i:i + 2048]), ye[i:i + 2048], reduction='sum')
                                 for i in range(0, len(xe), 2048)) / len(xe))
        rng = np.random.default_rng(0)
        curve = [[0, held()]]
        for step in range(1, steps + 1):
            for gq in opt.param_groups:
                gq['lr'] = lr * min(1.0, step / warm)
            i = np.sort(rng.integers(0, n_pool, ntok))
            xx = torch.from_numpy(np.asarray(ids[i]).astype(np.int64)); yy = torch.from_numpy(np.asarray(ids[i + 1]).astype(np.int64))
            loss = Fn.cross_entropy(logits(xx), yy)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 25 == 0:
                curve.append([step, held()])
                say(f'map probe lr {lr:g} step {step}: held-out {curve[-1][1]:.4f}')
        with torch.no_grad():
            sa, sb = torch.linalg.svdvals(A), torch.linalg.svdvals(B)
            off = [float((M - torch.diag(torch.diag(M))).norm() / M.norm()) for M in (A, B)]
        res['map_probe']['runs'][f'{lr:g}'] = {
            'held_out': curve, 'largest_rise_between_readings': float(max(b2[1] - a2[1] for a2, b2 in zip(curve, curve[1:]))),
            'singular_values_A': [float(sa.max()), float(sa.median()), float(sa.min())],
            'singular_values_B': [float(sb.max()), float(sb.median()), float(sb.min())],
            'off_diagonal_share_of_norm': {'A': off[0], 'B': off[1]}}

    # (e) the file an arm would load: the output table already times its scale
    f = WORK / f'spectral_tables_owt_a{best:g}_r384.npz'
    e32, w32 = E0.astype(np.float32), (W0 * s_head).astype(np.float32)
    meta = {'corpus': 'openwebtext', 'pool': TRAIN.name, 'pairs': int(c.n_pairs), 'held_out_tokens': HOLD,
            'smoothing': json.loads((WORK / 'bigram.json').read_text())['chosen'], 'alpha': best, 'rank': 384,
            'columns': K, 'power_iterations': POWER, 'output_scale': float(s_head),
            'sha256_input': hashlib.sha256(e32.tobytes()).hexdigest(), 'sha256_output': hashlib.sha256(w32.tobytes()).hexdigest()}
    np.savez(f, input=e32, output=w32, column_offset=gy.astype(np.float32), meta=json.dumps(meta))
    res['file'] = dict(meta, name=f.name, bytes=f.stat().st_size)
    (WORK / 'arm.json').write_text(json.dumps(res, indent=1))
    say('written arm.json and', f.name, f.stat().st_size)


# ---------------------------------------------------------------------------------------------- gpt-2 twin
def gpt2_namespace():
    """The matched GPT-2 notebook's Cell 0 (its defaults) and Cell 3 (the model class), as copy_split.gpt2_model runs them."""
    import contextlib, io
    nb = Path(__file__).resolve().parents[1] / 'colab_matched_gpt2_baseline_openwebtext.ipynb'
    cells = [''.join(c['source']) for c in json.load(open(nb))['cells']]
    g = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec('import math, torch, torch.nn as nn, torch.nn.functional as F, numpy as np', g)
        exec(cells[1], g)
        exec(cells[4], g)
    return g


def build_ff14(trained):
    """FF14 as its checkpoint's config builds it (d = 384, L = 8, 6 heads, d_ff = 5376, untied, no output bias), with
    the trained weights or as the notebook's own initialisation leaves it (seed 0)."""
    import torch
    g = gpt2_namespace()
    folder, pat, _ = MODELS['FF14']
    ck = [p for p in (DL / folder).glob(pat) if '_step' not in p.name]
    assert len(ck) == 1, ck
    d = torch.load(ck[0], map_location='cpu', weights_only=False)
    cf = d['config']
    torch.manual_seed(0)
    m = g['GPT2'](vocab_size=cf['vocab_size'], d=cf['d'], n_layers=cf['n_layers'], n_heads=cf['n_heads'], d_ff=cf['d_ff'],
                  max_len=cf['max_len'], dropout=0.0, tie_embeddings=cf['tie_embeddings'])
    if trained:
        m.load_state_dict(d['model_state_dict'])
    m.eval()
    return m, g, cf, {'step': int(d['step']), 'val_ppl': float(d['val_ppl'])}


def stage_ff14():
    """Design readings for a GPT-2 twin of FF14 with the frozen spectral tables (working name FF14-AT): how FF14
    carries its unigram prior without an output bias, what the frozen head can carry, FF14's residual stream, the
    untrained twin at step 0 over its starting scales and three forms of the head, gradient norms at step 0, and a
    zero-layer probe of the maps under the GPT-2 notebook's optimiser settings. No GPU, no training of FF14."""
    import torch
    import torch.nn as nn
    Fn = torch.nn.functional
    torch.set_num_threads(THREADS)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from spectral_tables import SpectralEmbedding, SpectralHead
    arm0 = json.loads((WORK / 'arm.json').read_text())
    best, s_head = arm0['alpha'], arm0['model']['with the tables']['output_scale']
    C, n_pairs = load_counts()
    p = (np.asarray(C.sum(0)).ravel().astype(np.float64) + 1.0) / (n_pairs + V)      # the add-one unigram of Counts.p
    del C
    logp = np.log(p)
    pi, rank, fifth = run_frequencies()
    E0, W0, gy = spectral(best, 384)
    nw = int(OPTS.get('arm_windows', 16))
    X, Y = (np.ascontiguousarray(a) for a in held_out_windows(nw))    # the GPT-2 forward views its targets
    res = {'alpha': best, 'rank': 384, 'windows': nw, 'targets': int(X.size),
           'unigram_on_windows': float(-logp[Y].mean()), 'uniform': float(np.log(V))}
    for k in ('unigram', 'bigram'):
        res[f'{k}_on_windows_arm_stage'] = arm0['model'][k]

    ff, g, cf, ckinfo = build_ff14(trained=True)
    res['FF14'] = dict(ckinfo, config=cf, weight_decay=0.1, grad_clip=g['GRAD_CLIP'], betas=[g['BETA1'], g['BETA2']])
    Wt = ff.lm_head.weight.detach().double().numpy()
    Et = ff.tok_emb.weight.detach().double().numpy()
    beta_f = ff.ln_f.bias.detach().double().numpy()
    gam_f = ff.ln_f.weight.detach().double().numpy()

    def loss_on(m, layers=True, bs=4):
        ce = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                xb = torch.from_numpy(X[i:i + bs])
                if layers:
                    lg = m(xb)[0]
                else:
                    pos = torch.arange(xb.shape[1]).unsqueeze(0)
                    lg = m.lm_head(m.ln_f(m.tok_emb(xb) + m.pos_emb(pos)))
                ce.append(Fn.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), torch.from_numpy(Y[i:i + bs]).reshape(-1),
                                           reduction='none'))
        return float(torch.cat(ce).mean())

    # (a) the unigram prior. FF14 has no output bias: the part of its logits that does not depend on the state is the
    # head times ln_f's bias, W beta. Whatever the layers do, the logits of a model whose head is a fixed table T times a
    # trained map lie in the span of T's columns (plus a constant, which the softmax ignores). The best unigram model in
    # a span: min over v of the cross-entropy H(p, softmax(T v)), with p the training pool's add-one unigram.
    def in_span(T):
        Tt = torch.from_numpy(np.ascontiguousarray(T)).double()
        pt = torch.from_numpy(p).double()
        v = torch.zeros(Tt.shape[1], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([v], lr=1, max_iter=2000, tolerance_grad=1e-11, tolerance_change=1e-14, history_size=50,
                                line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            loss = -(pt * torch.log_softmax(Tt @ v, 0)).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            lq = torch.log_softmax(Tt @ v, 0).numpy()
        return lq, v.detach().numpy()

    def prior_reading(lq):
        z = lq - lq.mean()
        lz = logp - logp.mean()
        w = p / p.sum()
        r_w = float(np.sum(w * (z - np.sum(w * z)) * (lz - np.sum(w * lz))) /
                    np.sqrt(np.sum(w * (z - np.sum(w * z)) ** 2) * np.sum(w * (lz - np.sum(w * lz)) ** 2)))
        out = {'pool_cross_entropy': float(-(p * lq).sum()), 'on_windows': float(-lq[Y].mean()),
               'correlation_with_log_p': float(np.corrcoef(z, lz)[0, 1]), 'correlation_with_log_p_frequency_weighted': r_w}
        for q in range(5):
            out[f'Q{q}_mean_log_q_minus_log_p'] = float((lq - logp)[fifth == q].mean())
        return out
    H = float(-(p * logp).sum())
    pr = {'entropy_of_p': H, 'uniform': float(np.log(V))}
    with torch.no_grad():
        n_mean = []
        for i in range(0, len(X), 4):
            xb = torch.from_numpy(X[i:i + 4])
            pos = torch.arange(xb.shape[1]).unsqueeze(0)
            h = ff.tok_emb(xb) + ff.pos_emb(pos)
            for b in ff.blocks:
                h = b(h)
            n_mean.append(Fn.layer_norm(h, (h.shape[-1],), eps=ff.ln_f.eps).reshape(-1, h.shape[-1]).double())
        n_mean = torch.cat(n_mean).mean(0).numpy()
    for nm, z in (('FF14: head times ln_f bias', Wt @ beta_f),
                  ('FF14: head times the final state averaged over the windows', Wt @ (gam_f * n_mean + beta_f))):
        lq = z - np.log(np.exp(z - z.max()).sum()) - z.max()
        pr[nm] = dict(prior_reading(lq), vector_norm=float(np.linalg.norm(beta_f if 'bias' in nm else gam_f * n_mean + beta_f)))
        say(nm, pr[nm])
    spans = {}
    for nm, T in (('span of FF14 head columns', Wt), ('span of spectral output table', W0),
                  ('span of spectral output table at rank 768', spectral(best, 768)[1] if (WORK / f'svd_a{best:g}.npz').exists()
                   and np.load(WORK / f'svd_a{best:g}.npz')['s'].shape[0] >= 768 else None)):
        if T is None:
            continue
        lq, v = in_span(T)
        spans[nm] = dict(prior_reading(lq), coefficient_norm=float(np.linalg.norm(v)))
        if nm == 'span of spectral output table':
            v_spec = v
        say(nm, spans[nm])
    pr['best in span'] = spans
    res['unigram_prior'] = pr

    # (b) the lengths of FF14's rows and its residual stream on the windows: token row, position row, the stream after
    # each block, what each block adds, and the state after ln_f
    lens = {}
    for nm, Xr in (('spectral input', E0), ('FF14 input', Et), ('spectral output', W0), ('FF14 head', Wt)):
        nrm = np.linalg.norm(Xr, axis=1)
        d = {'all types': quantiles(nrm)}
        for q in range(5):
            d[f'Q{q}'] = quantiles(nrm[fifth == q])
        lens[nm] = d
    res['row_length_mean_row_kept'] = lens

    def stream(m):
        rec = {k: [] for k in ('token row', 'position row', 'start', 'after ln_f', 'cos(start, before ln_f)')}
        nb = len(m.blocks)
        for l in range(nb):
            rec[f'after block {l + 1}'] = []
            rec[f'added by block {l + 1}'] = []
        with torch.no_grad():
            for i in range(0, len(X), 4):
                xb = torch.from_numpy(X[i:i + 4])
                pos = torch.arange(xb.shape[1]).unsqueeze(0)
                te = m.tok_emb(xb)
                pe = m.pos_emb(pos).expand_as(te)
                h = te + pe
                h0 = h
                rec['token row'].append(te.norm(dim=-1).ravel()); rec['position row'].append(pe.norm(dim=-1).ravel())
                rec['start'].append(h.norm(dim=-1).ravel())
                for l, b in enumerate(m.blocks):
                    h2 = b(h)
                    rec[f'added by block {l + 1}'].append((h2 - h).norm(dim=-1).ravel())
                    rec[f'after block {l + 1}'].append(h2.norm(dim=-1).ravel())
                    h = h2
                rec['cos(start, before ln_f)'].append(Fn.cosine_similarity(h0, h, dim=-1).ravel())
                rec['after ln_f'].append(m.ln_f(h).norm(dim=-1).ravel())
        return {k: quantiles(torch.cat(v).numpy()) for k, v in rec.items()}
    res['stream'] = {'FF14 trained': stream(ff)}
    res['FF14']['loss_on_windows'] = loss_on(ff)
    say('FF14 trained: loss on the windows', res['FF14']['loss_on_windows'], 'stream', {k: round(v[2], 3) for k, v in res['stream']['FF14 trained'].items()})
    del ff

    # (c) the untrained FF14, and the untrained twin: tok_emb -> E0 * s_in times a map, lm_head -> W0 * s_out times a map,
    # both maps at the identity; three forms of the head: an output bias at log p (as the ladder's out_bias), no bias
    # (FF14's form), no bias with ln_f's bias started at the best in-span prior (FF14's form, prior placed in ln_f)
    class BiasedHead(nn.Module):
        def __init__(self, head, bias):
            super().__init__()
            self.head = head
            self.bias = nn.Parameter(bias)

        def forward(self, h):
            return self.head(h) + self.bias

    def grad_norms(m, extra_skip=()):
        m.zero_grad(set_to_none=True)
        with torch.enable_grad():
            _, loss = m(torch.from_numpy(X[:4]), torch.from_numpy(Y[:4]))
            loss.backward()
        groups = {}
        for n, q in m.named_parameters():
            if q.grad is None or n in extra_skip:
                continue
            key = n if n.startswith(('tok_emb', 'lm_head', 'pos_emb', 'ln_f')) else n.split('.')[0]
            groups[key] = groups.get(key, 0.0) + float((q.grad.double() ** 2).sum())
        out = {k: float(np.sqrt(v)) for k, v in groups.items()}
        out['all parameters'] = float(np.sqrt(sum(groups.values())))
        out['clip factor at 1.0'] = float(min(1.0, 1.0 / out['all parameters']))
        m.zero_grad(set_to_none=True)
        return out

    un, _, _, _ = build_ff14(trained=False)
    n_ff = sum(q.numel() for q in un.parameters())
    res['FF14 untrained'] = {'parameters': n_ff, 'loss': loss_on(un), 'loss_no_layers': loss_on(un, layers=False),
                             'gradient_norm': grad_norms(un)}
    res['stream']['FF14 untrained'] = stream(un)
    say('FF14 untrained', res['FF14 untrained'])
    d = 384
    removed = un.tok_emb.weight.numel() + un.lm_head.weight.numel()
    un.tok_emb = SpectralEmbedding(torch.from_numpy(E0).float(), d)
    un.lm_head = BiasedHead(SpectralHead(torch.from_numpy(W0 * s_head).float(), d), torch.from_numpy(logp).float())
    n_tw = sum(q.numel() for q in un.parameters())
    med = float(np.median(np.linalg.norm(E0, axis=1)))
    ff_med = float(np.median(np.linalg.norm(Et, axis=1)))
    init_len = 0.02 * np.sqrt(d)
    scales_in = {'FF14 starting length': init_len / med, 'FF14 trained length': ff_med / med, 'as factorised': 1.0,
                 'twice as factorised': 2.0, 'four times as factorised': 4.0}
    beta_prior = v_spec / s_head                     # ln_f bias whose head term s W0 beta is the best in-span prior
    tw = {'parameters with output bias': n_tw, 'parameters without output bias': n_tw - V,
          'trained parameters removed': removed, 'maps': int(un.tok_emb.map.numel() + un.lm_head.head.map.numel()),
          'output_scale_stored': float(s_head), 'input_scales': scales_in, 'median_spectral_input_row_mean_kept': med,
          'median_FF14_trained_input_row_mean_kept': ff_med, 'ln_f_bias_for_in_span_prior_norm': float(np.linalg.norm(beta_prior)),
          'grid': {}}
    eye = torch.eye(d)
    forms = ('output bias at log p', 'no output bias', 'no output bias, ln_f bias at the in-span prior')
    s_outs = tuple(float(s) for s in OPTS.get('ff14_out', '0.10,0.14,0.18,0.23,0.30').split(','))

    def set_form(form, s_in, s_out):
        with torch.no_grad():
            un.tok_emb.map.copy_(s_in * eye)
            un.lm_head.head.map.copy_((s_out / s_head) * eye)
            un.lm_head.bias.copy_(torch.from_numpy(logp).float() if form == forms[0] else torch.zeros(V))
            un.ln_f.bias.copy_(torch.from_numpy(beta_prior * s_head / s_out).float() if form == forms[2] else torch.zeros(d))
    for form in forms:
        for nm_in, s_in in scales_in.items():
            for s_out in s_outs:
                set_form(form, s_in, s_out)
                key = f'{form} | input {nm_in} ({s_in:.4g}) | output {s_out:g}'
                tw['grid'][key] = {'form': form, 'input': nm_in, 'input_scale': s_in, 'output_scale': s_out,
                                   'loss': loss_on(un), 'loss_no_layers': loss_on(un, layers=False)}
                say(key, {k: round(v, 4) for k, v in tw['grid'][key].items() if k in ('loss', 'loss_no_layers')})
    tw['gradient_norm'] = {}
    for form in forms:
        for nm_in in ('FF14 trained length', 'as factorised', 'four times as factorised'):
            set_form(form, scales_in[nm_in], s_head)
            tw['gradient_norm'][f'{form} | input {nm_in} | output {s_head:g}'] = grad_norms(
                un, extra_skip=() if form == forms[0] else ('lm_head.bias',))
    for nm_in in ('FF14 trained length', 'as factorised', 'four times as factorised'):
        set_form(forms[0], scales_in[nm_in], s_head)
        res['stream'][f'twin untrained, input {nm_in}'] = stream(un)
    res['twin'] = tw
    del un

    # (d) the two maps under the GPT-2 notebook's optimiser settings, in the zero-layer model of the arm stage (state
    # LayerNormed, here with ln_f's gain and bias trained): AdamW (0.9, 0.95), peak 1.2e-3 after 50 warm-up steps, weight
    # decay 0.1 on the maps and none on the 1-D parameters, the whole gradient clipped at norm 1.0; three forms of the head
    xd, yd = held_out_pairs()
    sub = np.random.default_rng(0).choice(len(xd), 2_000_000, replace=False)
    xe, ye = torch.from_numpy(xd[sub][:8192]), torch.from_numpy(yd[sub][:8192])       # the arm stage's held-out pairs
    del xd, yd
    ids = np.load(TRAIN, mmap_mode='r')
    n_pool = len(ids) - HOLD - 1
    Ef, Wf = torch.from_numpy(E0).float(), torch.from_numpy(W0 * s_head).float()
    steps, warm, ntok = int(OPTS.get('probe_steps', 400)), 50, 2048
    probe = {'steps': steps, 'warmup_steps': warm, 'tokens_per_step': ntok, 'held_out_pairs': int(len(xe)), 'weight_decay': 0.1,
             'grad_clip': 1.0, 'arm_stage_probe_for_comparison': arm0['map_probe']['runs']['0.0012']['held_out'], 'runs': {}}
    lr = 1.2e-3
    for form in forms:
        A = torch.eye(d, requires_grad=True); B = torch.eye(d, requires_grad=True)
        gam = torch.ones(d, requires_grad=True)
        bet = (torch.from_numpy(beta_prior).float() if form == forms[2] else torch.zeros(d)).requires_grad_(True)
        one_d = [gam, bet]
        bias = None
        if form == forms[0]:
            bias = torch.from_numpy(logp).float().requires_grad_(True)
            one_d.append(bias)
        opt = torch.optim.AdamW([{'params': [A, B], 'weight_decay': 0.1}, {'params': one_d, 'weight_decay': 0.0}],
                                lr=lr, betas=(0.9, 0.95))

        def logits(xx):
            z = (Fn.layer_norm(Ef[xx] @ A, (d,), gam, bet, eps=1e-5) @ B.T) @ Wf.T
            return z if bias is None else z + bias

        def held():
            with torch.no_grad():
                return float(sum(Fn.cross_entropy(logits(xe[i:i + 2048]), ye[i:i + 2048], reduction='sum')
                                 for i in range(0, len(xe), 2048)) / len(xe))
        rng = np.random.default_rng(0)
        curve, gns = [[0, held()]], []
        for step in range(1, steps + 1):
            for gq in opt.param_groups:
                gq['lr'] = lr * min(1.0, step / warm)
            i = np.sort(rng.integers(0, n_pool, ntok))
            xx = torch.from_numpy(np.asarray(ids[i]).astype(np.int64)); yy = torch.from_numpy(np.asarray(ids[i + 1]).astype(np.int64))
            loss = Fn.cross_entropy(logits(xx), yy)
            opt.zero_grad(set_to_none=True); loss.backward()
            gns.append(float(torch.nn.utils.clip_grad_norm_([A, B] + one_d, 1.0)))
            opt.step()
            if step % 25 == 0:
                curve.append([step, held()])
                say(f'probe {form} step {step}: held-out {curve[-1][1]:.4f}, gradient norm {gns[-1]:.3f}')
        with torch.no_grad():
            sa, sb = torch.linalg.svdvals(A), torch.linalg.svdvals(B)
        probe['runs'][form] = {'held_out': curve, 'gradient_norm_quantiles': quantiles(np.array(gns)),
                               'share_of_steps_clipped': float(np.mean(np.array(gns) > 1.0)),
                               'gradient_norm_first_10': gns[:10],
                               'singular_values_A': [float(sa.max()), float(sa.median()), float(sa.min())],
                               'singular_values_B': [float(sb.max()), float(sb.median()), float(sb.min())],
                               'ln_f_bias_norm_end': float(bet.detach().norm()), 'ln_f_gain_median_end': float(gam.detach().median())}
    res['map_probe'] = probe

    # (e) what weight decay 0.1 does to a matrix that no gradient holds, under FF14's schedule (WSD: warm-up 5%, stable
    # 60%, cosine to LR_MIN): each step multiplies it by 1 - lr * wd
    tot = cf['total_steps']
    we, se = int(g['WSD_WARMUP_FRAC'] * tot), int((g['WSD_WARMUP_FRAC'] + g['WSD_STABLE_FRAC']) * tot)
    lrs = np.array([cf['lr'] * (s + 1) / we if s < we else cf['lr'] if s < se else
                    g['LR_MIN'] + (cf['lr'] - g['LR_MIN']) * 0.5 * (1 + np.cos(np.pi * min((s - se) / (tot - se), 1.0)))
                    for s in range(tot)])
    res['decay_without_gradient'] = {'sum_of_learning_rates': float(lrs.sum()),
                                     'factor_at_0.1': float(np.prod(1 - 0.1 * lrs)), 'factor_at_0.01': float(np.prod(1 - 0.01 * lrs))}
    (WORK / 'ff14.json').write_text(json.dumps(res, indent=1))
    say('written ff14.json')


# ---------------------------------------------------------------------------------------- spectral start
def stage_init():
    """Design readings for a twin of SR2-NP whose two tables are trained, as in SR2-NP, but start at the spectral tables
    of the arm's file (the input table as factorised, the head times the output scale) instead of at random: the start
    against SR2-NP's own random start (loss, row lengths, entry sizes against AdamW's step, gradient norms at step 0),
    and a zero-layer probe of how much of each start AdamW keeps in the first 400 steps."""
    import torch
    Fn = torch.nn.functional
    torch.set_num_threads(THREADS)
    arm0 = json.loads((WORK / 'arm.json').read_text())
    best, s_head = arm0['alpha'], arm0['model']['with the tables']['output_scale']
    z = np.load(WORK / f'spectral_tables_owt_a{best:g}_r384.npz')
    E0, W0s = z['input'].astype(np.float32), z['output'].astype(np.float32)      # the file the arm loads
    C, n_pairs = load_counts()
    p = (np.asarray(C.sum(0)).ravel().astype(np.float64) + 1.0) / (n_pairs + V)
    del C
    logp = np.log(p)
    pi, rank, fifth = run_frequencies()
    nw = int(OPTS.get('arm_windows', 16))
    X, Y = held_out_windows(nw)
    model, run = build_untrained('SR2-NP')
    with torch.no_grad():
        model.out_bias.copy_(torch.from_numpy(logp).float())
    E_r, W_r = model.E.weight.detach().clone(), model.lm_head.weight.detach().clone()

    def loss_of():
        ce = np.zeros(X.shape, dtype=np.float32)
        for i in range(0, len(X), 4):
            lg = run(X[i:i + 4])
            ce[i:i + 4] = Fn.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), torch.from_numpy(Y[i:i + 4]).reshape(-1),
                                           reduction='none').reshape(lg.shape[:2]).numpy()
        return float(ce.mean())

    def grad_norms():
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            _, loss = model(torch.from_numpy(X[:4]), torch.from_numpy(Y[:4]))
            loss.backward()
        ps = dict(model.named_parameters())
        out = {n: float(ps[n].grad.norm()) for n in ('E.weight', 'lm_head.weight', 'P', 'out_bias')}
        out['all parameters'] = float(torch.sqrt(sum((q.grad ** 2).sum() for q in ps.values() if q.grad is not None)))
        model.zero_grad(set_to_none=True)
        return out

    def describe(Et, Wt):
        d = {}
        for nm, T in (('input table', Et), ('head', Wt)):
            T = T.numpy() if hasattr(T, 'numpy') else T
            a = np.abs(T)
            d[nm] = {'row_length': quantiles(np.linalg.norm(T, axis=1)),
                     'row_length_most_frequent_fifth': quantiles(np.linalg.norm(T[fifth == 4], axis=1)),
                     'median_abs_entry': float(np.median(a)), 'rms_entry': float(np.sqrt((T.astype(np.float64) ** 2).mean())),
                     'peak_lr_over_median_abs_entry': float(1.2e-3 / np.median(a))}
        return d
    res = {'alpha': best, 'output_scale': float(s_head), 'windows': nw, 'parameters': int(sum(q.numel() for q in model.parameters()))}
    res['random start'] = {'loss': loss_of(), 'gradient_norm': grad_norms(), 'tables': describe(E_r, W_r)}
    say('random start (SR2-NP)', {k: v for k, v in res['random start'].items() if k != 'tables'})
    with torch.no_grad():
        model.E.weight.copy_(torch.from_numpy(E0)); model.lm_head.weight.copy_(torch.from_numpy(W0s))
    res['spectral start'] = {'loss': loss_of(), 'gradient_norm': grad_norms(), 'tables': describe(E0, W0s),
                             'frozen_arm_start_for_comparison': arm0['model']['with the tables']['start']}
    say('spectral start', {k: v for k, v in res['spectral start'].items() if k != 'tables'})
    del model, run

    # the zero-layer probe of the arm stage (state LayerNormed, bias trained, AdamW (0.9, 0.95), peak 1.2e-3 after 50
    # warm-up steps, weight decay 0.01 on the matrices), with the two tables themselves trained, from either start
    xd, yd = held_out_pairs()
    sub = np.random.default_rng(0).choice(len(xd), 2_000_000, replace=False)
    xe, ye = torch.from_numpy(xd[sub][:8192]), torch.from_numpy(yd[sub][:8192])
    del xd, yd
    ids = np.load(TRAIN, mmap_mode='r')
    n_pool = len(ids) - HOLD - 1
    steps, warm, ntok, lr = int(OPTS.get('probe_steps', 400)), 50, 2048, 1.2e-3
    probe = {'steps': steps, 'warmup_steps': warm, 'tokens_per_step': ntok, 'held_out_pairs': int(len(xe)), 'weight_decay': 0.01,
             'frozen_arm_probe_for_comparison': arm0['map_probe']['runs']['0.0012']['held_out'], 'runs': {}}
    freq = torch.from_numpy(np.argsort(rank)[:1000])                 # the 1,000 most frequent types
    for start, (Es, Ws) in (('spectral start', (torch.from_numpy(E0), torch.from_numpy(W0s))), ('random start', (E_r, W_r))):
        Et = Es.clone().requires_grad_(True); Wt = Ws.clone().requires_grad_(True)
        bias = torch.from_numpy(logp).float().requires_grad_(True)
        opt = torch.optim.AdamW([{'params': [Et, Wt], 'weight_decay': 0.01}, {'params': [bias], 'weight_decay': 0.0}],
                                lr=lr, betas=(0.9, 0.95))

        def logits(xx):
            return Fn.layer_norm(Et[xx], (Et.shape[1],), eps=1e-5) @ Wt.T + bias

        def held():
            with torch.no_grad():
                return float(sum(Fn.cross_entropy(logits(xe[i:i + 2048]), ye[i:i + 2048], reduction='sum')
                                 for i in range(0, len(xe), 2048)) / len(xe))

        def kept():
            with torch.no_grad():
                out = {}
                for nm, T, S in (('input table', Et, Es), ('head', Wt, Ws)):
                    out[nm] = {'relative_change': float((T - S).norm() / S.norm()),
                               'relative_change_1000_most_frequent': float((T[freq] - S[freq]).norm() / S[freq].norm()),
                               'cosine_with_start_1000_most_frequent_median': float(Fn.cosine_similarity(T[freq], S[freq], dim=1).median())}
                return out
        rng = np.random.default_rng(0)
        curve, track = [[0, held()]], []
        for step in range(1, steps + 1):
            for gq in opt.param_groups:
                gq['lr'] = lr * min(1.0, step / warm)
            i = np.sort(rng.integers(0, n_pool, ntok))
            xx = torch.from_numpy(np.asarray(ids[i]).astype(np.int64)); yy = torch.from_numpy(np.asarray(ids[i + 1]).astype(np.int64))
            loss = Fn.cross_entropy(logits(xx), yy)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 25 == 0:
                curve.append([step, held()])
                if step % 100 == 0:
                    track.append([step, kept()])
                say(f'probe {start} step {step}: held-out {curve[-1][1]:.4f}')
        probe['runs'][start] = {'held_out': curve, 'kept': track}
    res['probe'] = probe
    (WORK / 'init.json').write_text(json.dumps(res, indent=1))
    say('written init.json')


# ---------------------------------------------------------------------------------------------------- head
HEAD_RANKS = (1, 4, 16, 64, 128)


def head_states(name, windows):
    """The states that reach the head of a trained model (the input of model.lm_head, after the readout's
    normalisation) on each array of windows, with the head W, the output bias b (zeros if the model has none) and
    the largest difference between the model's logits and h W^T + b on the first batch."""
    import torch
    got = []
    if name.startswith('FF14'):
        assert name == 'FF14', name
        model, _, _, info = build_ff14(trained=True)
        desc = f"FF14 step {info['step']}"

        def run(x):
            with torch.no_grad():
                return model(torch.from_numpy(np.ascontiguousarray(x)))[0]
    else:
        model, run, desc = build_model(name)
    hook = model.lm_head.register_forward_pre_hook(lambda mod, inp: got.append(inp[0].detach().float()))
    W = model.lm_head.weight.detach().double().numpy().copy()
    ob = getattr(model, 'out_bias', None)
    b = np.zeros(V) if ob is None else ob.detach().double().numpy().copy()
    out, worst = [], None
    for X in windows:
        H = np.zeros(X.shape + (W.shape[1],), dtype=np.float32)
        for i in range(0, len(X), 4):
            del got[:]
            lg = run(X[i:i + 4])
            h = got[-1]                                   # the call that made the logits is the last one
            assert h.shape[:2] == X[i:i + 4].shape, (h.shape, X[i:i + 4].shape)
            if worst is None:
                worst = float((lg.float() - (h @ torch.from_numpy(W).float().T + torch.from_numpy(b).float())).abs().max())
            H[i:i + 4] = h.numpy()
        out.append(H.reshape(-1, W.shape[1]))
    hook.remove()
    return out, W, b, desc, worst


def stage_head():
    """Sizing of a trained part on the output side. A model with the frozen spectral output table W0 and a trained
    map B has the head W0 B: every logit is a combination of the d columns of W0. Three trained additions are
    compared (07_The_Frozen_Tables_Arm.md, section 7.10): a gain per token type, diag(g) W0 B; r trained columns,
    W0 B + C U^T; a trained head. The reading asks how much of a TRAINED head each form can reproduce, in the terms
    in which the head's errors cost loss.

    The metric. With the state h that reaches the head, mean m and covariance S over positions, and a fitted head
    W^ in place of W, the logit of type y changes by (h - m) . (W^_y - W_y) once the output bias has taken the
    change at the mean state (every form here has a trained output bias). To second order the loss changes by half
    the variance of that change over types and positions; with the types weighted by their frequency p_y this is
        sum_y p_y (W^_y - W_y) S (W^_y - W_y)^T      up to a row common to all types, which the softmax ignores.
    So the fits are least squares on the rows W'_y = Lambda^1/2 Q^T W_y (S = Q Lambda Q^T), weighted by p_y, with a
    free common row. In these coordinates the state is h' = Lambda^-1/2 Q^T (h - m), of unit covariance, and
    logit_y = h' . W'_y + (m . W_y + b_y): the logits at the mean state stay the trained model's.

    The forms (W0 the stored spectral output table; B', C, U, g free; 1 c^T the common row):
      map                 W0 B'                          least squares
      map + gain          diag(g) W0 B'                  alternating: (B', c) given g; g_y given B' (one row each)
      map + r columns     W0 B' + C U^T                  the map's fit plus the best rank-r part of its residual
                                                         (the exact joint optimum: the residual is orthogonal to
                                                         the table's columns under the weights)
      map + gain + r      diag(g) W0 B' + C U^T          alternating over the three parts
      r columns alone     C U^T                          best rank r of the head itself, no table
    S comes from windows of the held-out tail of the training pool; the losses are on validation windows."""
    import torch
    torch.set_num_threads(THREADS)
    names = OPTS.get('head_models', 'SR2-NP,FF14,SR2-NP-L8').split(',')
    nw, nf = int(OPTS.get('head_windows', 128)), int(OPTS.get('head_fit_windows', 64))
    Xv, Yv = val_windows(nw)
    Xf, _ = (np.ascontiguousarray(a) for a in held_out_windows(nf))
    pi, rank, fifth = run_frequencies()
    w = pi / pi.sum()
    arm0 = json.loads((WORK / 'arm.json').read_text())
    z = np.load(WORK / f"spectral_tables_owt_a{arm0['alpha']:g}_r384.npz")
    W0 = z['output'].astype(np.float64)                   # stored times its scale; the map absorbs any scale
    one = np.ones((V, 1))

    def wls(R, Yt):
        """Weighted least squares of Yt on [R, 1]: the fitted rows."""
        A = np.hstack([R, one])
        G = (A * w[:, None]).T @ A
        return A @ np.linalg.lstsq(G, (A * w[:, None]).T @ Yt, rcond=None)[0]

    def low_rank(R, r):
        """Best rank-r part of R under the weights, after its weighted mean row is taken out (the common row):
        the rows projected on the top r eigenvectors of the weighted Gram matrix. Also its eigenvalues."""
        mu = w @ R
        Rc = R - mu
        lam, Vv = np.linalg.eigh((Rc * w[:, None]).T @ Rc)
        Vt = np.ascontiguousarray(Vv[:, ::-1][:, :r].T)       # a reversed view would take matmul off its fast path
        return mu + (Rc @ Vt.T) @ Vt, lam[::-1].clip(min=0)

    def cost(Wt, F):
        R = Wt - F
        R = R - w @ R
        return float(w @ (R ** 2).sum(1))

    def with_gain(Wt, r, iters=int(OPTS.get('head_iters', 80))):
        """diag(g) W0 B' + 1 c^T (+ a rank-r part): block coordinate descent, each block at its exact minimum."""
        g, Lr, last = np.ones(V), np.zeros_like(Wt), np.inf
        for it in range(iters):
            A = np.hstack([g[:, None] * W0, one])         # (B', c) given g and the rank-r part
            coef = np.linalg.lstsq((A * w[:, None]).T @ A, (A * w[:, None]).T @ (Wt - Lr), rcond=None)[0]
            u, c = W0 @ coef[:-1], coef[-1]
            g = ((Wt - Lr - c) * u).sum(1) / np.maximum((u ** 2).sum(1), 1e-30)    # each type's own least squares
            F = g[:, None] * u + c
            if r:
                Lr = low_rank(Wt - F, r)[0]
            now = cost(Wt, F + Lr)
            if last - now < 1e-7 * tot:
                break
            last = now
        sc = float(w @ g)                                 # the scale of g belongs to B'; report g with weighted mean 1
        return F + Lr, g / sc, it + 1

    for name in names:
        f = WORK / f"head_{name.replace('-', '').lower()}.json"
        if f.exists():
            say(name, 'done before:', f.name)
            continue
        (Hf, Hv), W, b, desc, worst = head_states(name, (Xf, Xv))
        say(name, desc[-60:], f'states {Hf.shape} + {Hv.shape}; logits rebuilt from the states to {worst:.1e}')
        m = Hf.astype(np.float64).mean(0)
        S = np.cov(Hf.astype(np.float64), rowvar=False)
        lam, Q = np.linalg.eigh(S)
        keep = lam > 1e-9 * lam.max()
        lam, Q = lam[keep], Q[:, keep]
        Wt = (W @ Q) * np.sqrt(lam)                       # rows W'_y
        mean_logit = W @ m + b
        Hw = torch.from_numpy(((Hv.astype(np.float64) - m) @ Q / np.sqrt(lam)).astype(np.float32))
        yv = torch.from_numpy(Yv.reshape(-1))
        tot = cost(Wt, np.zeros_like(Wt))

        def loss_of(F):
            Ft = torch.from_numpy(np.ascontiguousarray(F, dtype=np.float32)).T.contiguous()
            ml = torch.from_numpy(mean_logit.astype(np.float32))
            ce = torch.empty(len(Hw))
            for i in range(0, len(Hw), 2048):
                ce[i:i + 2048] = torch.nn.functional.cross_entropy(Hw[i:i + 2048] @ Ft + ml, yv[i:i + 2048], reduction='none')
            return ce.numpy()

        base = loss_of(Wt)
        with torch.no_grad():                             # the same loss from the states as the model holds them
            direct = torch.cat([torch.nn.functional.cross_entropy(
                torch.from_numpy(Hv[i:i + 2048]) @ torch.from_numpy(W.astype(np.float32)).T + torch.from_numpy(b.astype(np.float32)),
                yv[i:i + 2048], reduction='none') for i in range(0, len(Hv), 2048)]).numpy()
        res = {'model': name, 'checkpoint': desc, 'windows': nw, 'fit_windows': nf, 'targets': int(len(yv)),
               'logits_rebuilt_max_abs_difference': worst, 'state_dimensions_kept': int(keep.sum()),
               'state_covariance_eigenvalues': {'largest': float(lam.max()), 'median': float(np.median(lam)), 'smallest_kept': float(lam.min())},
               'model_loss_on_windows': float(direct.mean()), 'loss_from_whitened_states': float(base.mean()),
               'has_output_bias': bool(b.any()), 'forms': {}}
        gap = [None]

        def add(fn, F):
            ce = base if fn == 'trained head' else loss_of(F)
            d, se = paired(ce, base)
            res['forms'][fn] = {'reproduced': float(1 - cost(Wt, F) / tot), 'loss': float(ce.mean()), 'minus_trained': d, 'se': se}
            if fn == 'map':
                gap[0] = d
            if gap[0]:
                res['forms'][fn]['share_of_map_gap_closed'] = float(1 - d / gap[0])
            say(name, f"{fn}: reproduced {res['forms'][fn]['reproduced']:.3f}, loss {ce.mean():.4f} (+{d:.4f})")

        add('trained head', Wt)
        add('no state-dependent part (the logits at the mean state)', np.zeros_like(Wt))
        Fm = wls(W0, Wt)
        add('map', Fm)
        e = low_rank(Wt - Fm, 1)[1]
        res['residual_spectrum_after_map'] = [float(v) for v in (e / e.sum())[:256]]
        e = low_rank(Wt, 1)[1]
        res['own_spectrum'] = [float(v) for v in (e / e.sum())[:256]]
        Fg, g, its = with_gain(Wt, 0)
        add('map + gain', Fg)
        np.save(WORK / f"head_gain_{name.replace('-', '').lower()}.npy", g.astype(np.float32))
        gq = np.quantile(g, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
        res['gain'] = {'iterations': its, 'quantiles_0_1_5_25_50_75_95_99_100': [float(v) for v in gq],
                       'negative_share': float((g < 0).mean()),
                       'median_by_frequency_fifth_rarest_first': [float(np.median(g[fifth == q])) for q in range(5)],
                       'median_1000_most_frequent': float(np.median(g[rank < 1000])),
                       'corr_with_log_frequency': float(np.corrcoef(g, np.log(pi))[0, 1]),
                       'corr_with_log_frequency_frequent_fifth': float(np.corrcoef(g[fifth == 4], np.log(pi[fifth == 4]))[0, 1]),
                       'corr_with_output_bias': float(np.corrcoef(g, b)[0, 1]) if b.any() else None,
                       'trained_row_length_median_by_fifth': [float(np.median(np.linalg.norm(W[fifth == q], axis=1))) for q in range(5)],
                       'table_row_length_median_by_fifth': [float(np.median(np.linalg.norm(W0[fifth == q], axis=1))) for q in range(5)]}
        say(name, f'gain: {its} iterations, median by fifth (rarest first) '
            + ' '.join(f'{v:.2f}' for v in res['gain']['median_by_frequency_fifth_rarest_first']))
        del Fg
        for r in HEAD_RANKS:
            add(f'map + {r} columns', Fm + low_rank(Wt - Fm, r)[0])
        for r in HEAD_RANKS:
            Fgr, _, its = with_gain(Wt, r)
            add(f'map + gain + {r} columns', Fgr)
            res['forms'][f'map + gain + {r} columns']['iterations'] = its
        for r in HEAD_RANKS + (256,):
            add(f'{r} columns alone', low_rank(Wt, r)[0])
        f.write_text(json.dumps(res, indent=1))
        say('written', f.name)
        del Hf, Hv, Hw


# -------------------------------------------------------------------------------------------------- report
def by_window(a):
    return a.reshape(-1, T).mean(1)


def paired(a, b):
    d = by_window(a) - by_window(b)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def stage_report():
    big = json.loads((WORK / 'bigram.json').read_text())
    zero = json.loads((WORK / 'zero.json').read_text())
    tabs = json.loads((WORK / 'tables.json').read_text())
    best = zero['best_alpha']
    uni, bg = np.load(WORK / 'zero_val_unigram.npy'), np.load(WORK / 'zero_val_bigram.npy')
    gain_b = float(uni.mean() - bg.mean())
    zl = {}
    for k, v in zero['spectral'].items():
        ls = np.load(WORK / f'zero_val_{k}.npy')
        d, se = paired(ls, bg)
        zl[k] = dict(v, share_of_bigram_gain=float((uni.mean() - ls.mean()) / gain_b), minus_bigram=d, minus_bigram_se=se)
    for n in tabs['spectrum']:                      # the full spectra stay in WORK; the summary goes out
        for role in tabs['spectrum'][n]:
            for k, v in tabs['spectrum'][n][role].items():
                if isinstance(v, dict):
                    s2 = v.pop('sigma2', None)
                    if k in ('all, unweighted', 'all, frequency-weighted'):     # kept for the figure
                        v['cumulative'] = [round(float(c), 5) for c in np.cumsum(s2)]
    plugs = {}
    for f in sorted(WORK.glob('plug_*.json')):
        d = json.loads(f.read_text())
        nw = d['windows']
        d['bigram_on_these_windows'] = float(bg[:nw * T].mean())
        d['unigram_on_these_windows'] = float(uni[:nw * T].mean())
        plugs[d['model']] = d
    r2 = tabs['r2']['SR2-NP']
    fit = 'most frequent fifth'
    si, so = f'spectral input, alpha {best:g}', f'spectral output, alpha {best:g}'
    ex = {}
    a1, a0 = zl['a1_r384'], zl['a0_r384']
    ex['AT1'] = {'share_of_bigram_gain': a1['share_of_bigram_gain'], 'holds': bool(a1['share_of_bigram_gain'] >= 0.60)}
    ex['AT2'] = {'frequency': a1['validation'], 'uniform': a0['validation'], 'holds': bool(a1['validation'] < a0['validation'])}
    def g(role, source, band, kind='ls'):
        return r2[role][source][fit][kind][band]
    ex['AT3'] = {'spectral': g('input', si, 'top1000'), 'yardstick': g('input', 'SR2-NP-L8 input', 'top1000'),
                 'spectral_ridge': g('input', si, 'top1000', 'ridge'), 'yardstick_ridge': g('input', 'SR2-NP-L8 input', 'top1000', 'ridge')}
    ex['AT3']['holds'] = bool(ex['AT3']['spectral'] >= 0.5 * ex['AT3']['yardstick'])
    ex['AT4'] = {'input_from_spectral_input': g('input', si, 'top10051'), 'input_from_spectral_output': g('input', so, 'top10051'),
                 'head_from_spectral_output': g('head', so, 'top10051'), 'head_from_spectral_input': g('head', si, 'top10051')}
    ex['AT4']['holds'] = bool(ex['AT4']['input_from_spectral_input'] > ex['AT4']['input_from_spectral_output']
                              and ex['AT4']['head_from_spectral_output'] > ex['AT4']['head_from_spectral_input'])
    if 'SR2-NP' in plugs:
        pv = plugs['SR2-NP']['variants']
        ex['AT5'] = {'spectral_both': pv['spectral both']['loss'], 'bigram': plugs['SR2-NP']['bigram_on_these_windows'],
                     'holds': bool(pv['spectral both']['loss'] > plugs['SR2-NP']['bigram_on_these_windows'])}
        ex['AT6'] = {'rank_192_both_minus_trained': pv['rank 192 both']['minus_trained'], 'se': pv['rank 192 both']['se'],
                     'holds': bool(pv['rank 192 both']['minus_trained'] > 0.02)}
        ex['AT7'] = {'rare_rows_rank_96_both_minus_trained': pv['rare rows rank 96 both']['minus_trained'],
                     'se': pv['rare rows rank 96 both']['se'], 'holds': bool(pv['rare rows rank 96 both']['minus_trained'] < 0.02)}
    svd = {}
    for alpha in ALPHAS:
        z = np.load(WORK / f'svd_a{alpha:g}.npz')
        cum = np.cumsum(z['s'] ** 2) / float(z['fro2'])
        svd[f'{alpha:g}'] = {'captured': {str(r): float(cum[r - 1]) for r in RANKS if r <= len(cum)},
                             'residual': json.loads(str(z['resid'])), 'columns': int(len(z['s']))}
    out = {'training_pool': TRAIN.name, 'validation': VAL.name, 'counts': {k: big[k] for k in (
               'n_pairs', 'distinct_pairs', 'singletons', 'types_never_current', 'types_never_next', 'held_out_pairs',
               'held_out_pairs_unseen_share', 'validation_pairs_unseen_share', 'band_token_share')},
           'bigram': {'grid': big['grid'], 'chosen': big['chosen'], 'unigram': big['unigram'], 'loss': big['bigram'],
                      'gain_validation': gain_b},
           'factorisation': svd, 'zero_layer': {'best_alpha': best, 'held_out_pairs': zero['held_out_pairs'], 'spectral': zl},
           'tables': tabs, 'plug': plugs, 'expectations': ex}
    if (WORK / 'arm.json').exists():
        out['arm'] = json.loads((WORK / 'arm.json').read_text())
    if (WORK / 'ff14.json').exists():
        out['ff14'] = json.loads((WORK / 'ff14.json').read_text())
    if (WORK / 'init.json').exists():
        out['init'] = json.loads((WORK / 'init.json').read_text())
    heads = {d['model']: d for d in (json.loads(f.read_text()) for f in sorted(WORK.glob('head_*.json')))}
    if heads:
        out['head'] = heads
    (OUT / 'analytic_tables.json').write_text(json.dumps(out, indent=1))
    for k, v in ex.items():
        print(k, v)


if __name__ == '__main__':
    {'count': stage_count, 'bigram': stage_bigram, 'svd': stage_svd, 'zero': stage_zero, 'tables': stage_tables,
     'plug': stage_plug, 'arm': stage_arm, 'ff14': stage_ff14, 'init': stage_init, 'head': stage_head,
     'report': stage_report}[STAGE]()
