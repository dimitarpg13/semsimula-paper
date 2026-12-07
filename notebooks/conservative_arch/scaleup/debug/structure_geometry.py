"""Semantic structure identification: membership, minimum subspace, shape and alignment (2026-12-07).

    python3 structure_geometry.py OUT states <name> <folder | ff14> [n=<sequences>, smoke runs only]
    python3 structure_geometry.py OUT pairs
    python3 structure_geometry.py OUT score <name> [<name> ...]

The design is companion_notes/capabilities/Semantic_Structure_Identification.md (step 0 of the hallucination plan).
The modes keep the reading blind, as cg8_geometry_errors.py does: 'states' and 'pairs' write data with no score;
'score' is run only once the calls are confirmed.

Data: the 200 SY sequences of 512 OpenWebText tokens (sync/sy_cache/sy_tokens.npz, x) and their annotation
(sy_annotation.npz: word, pos, head, chunk, ent, coref, mention per token, from spaCy and fastcoref).

'states' runs one model over the 200 sequences (batches of 4) and keeps, for every token, its state at layer 0 (the
  layer step's input at the first layer, i.e. the embedding) and after each of the L layers, divided by its norm
  (h / |h|, as the SY centred states start), in float16, into BIG/<name>_states.npy of shape (L + 1, 200, 512, d).
  For a ladder model it also accumulates, per layer, three d x d matrices over all tokens:
    S_l   the sum of the stiff projectors U U^T of each token's V_theta wells (U from the low-rank substep, taken at
          the layer's first substep; the span the exact damped flow integrates), also restricted to the tokens of
          multi-word noun chunks and of entities;
    C_l   the covariance of the context field xi (B, T, channels, d) over tokens and channels;
  and the read-out Gram G = W^T W of the output head (lm_head if untied, else the embedding), its rows centred first,
  since a shift common to every logit leaves the softmax unchanged. For FF14 the states are
  the residual stream at the input of each block and the input of the final LayerNorm; G uses lm_head scaled by the
  final LayerNorm's gain; there is no S or C. Checks: the hooks leave the logits bit for bit unchanged; on a ladder
  model the head applied to the captured last state reproduces the logits.
'pairs' builds, from the annotation alone, the related and unrelated pairs of each structure type (noun chunk, entity,
  clause, coreference chain): a related pair is two tokens of one structure belonging to different words with
  different token ids; each is matched by an unrelated pair from the same sequence at the same token distance, two
  tokens in different structures of the same type (different words, different token ids). Clause: the words whose
  nearest ancestor-or-self that is a verb or auxiliary (or the root) is the same word. Coreference: different
  mentions of one chain. At most 40,000 related pairs per type (uniform subsample, seed 20261207). Also the structures
  themselves (token positions and the head word's first token) for the shape readings. Writes pairs.npz.
'pairs_pos' (a control, added after the calls SI1-SI6 were scored): the same related pairs, each matched by an
  unrelated pair at the same token distance whose two tokens also carry the same parts of speech as the related pair's
  (spaCy's universal tags), drawn from any sequence of the same fold; related pairs with no such partner are dropped.
  Within a noun chunk most pairs join a determiner or adjective to a noun, across chunks most join two nouns or a noun
  to the next determiner, so either membership reading can follow the tags rather than the grouping. Writes
  pairs_pos.npz; score it with pairs=pairs_pos.npz, which writes <name>_structure_scores_pos.json.
'score' computes, per type and layer, the membership AUROC (whitened, and unwhitened as a descriptive reading), the
  minimum subspace k*, the participation ratio, the shape readings on structures of three or more words against
  random spans of the same length, the contraction of each structure's spread from layer 0, and the principal angles
  to the stiff, context and read-out subspaces (random baseline k*/d); five folds by sequence, 200 bootstrap resamples
  over sequences. Writes <name>_structure_scores.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
SY = DBG.parent / 'sync' / 'sy_cache'
BIG = Path.home() / 'Downloads' / 'semsimula_structure_geometry'
SEED = 20261207
TYPES = ('chunk', 'entity', 'clause', 'coref')
KGRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384)
DMAX = {'chunk': 16, 'entity': 16, 'clause': 32, 'coref': 511}   # largest token distance of a pair

SUBSTEPS = ('lowrank_damped_substep', 'lowrank_iso_damped_substep')


# ----------------------------------------------------------------------------------------------------- states
def states(out, name, folder):
    torch.set_num_threads(6)
    BIG.mkdir(parents=True, exist_ok=True)
    x_all = np.load(SY / 'sy_tokens.npz')['x'].astype(np.int64)
    nlim = next((int(a_[2:]) for a_ in sys.argv[5:] if a_.startswith('n=')), None)      # smoke runs only
    if nlim:
        x_all = x_all[:nlim]
    ann = np.load(SY / 'sy_annotation.npz')
    multi = {k: np.zeros(x_all.shape, bool) for k in ('chunk', 'entity')}
    for key, arr in (('chunk', ann['chunk']), ('entity', ann['ent'])):
        for i in range(len(x_all)):
            ids, cnt = np.unique(arr[i][arr[i] >= 0], return_counts=True)
            for j in ids[cnt >= 2]:
                multi[key][i] |= arr[i] == j
    N, T = x_all.shape
    acc = {}
    if folder == 'ff14':
        import contextlib, io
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
        m.load_state_dict(ck['model_state_dict']); m.eval()
        L, d = len(m.blocks), c['d']
        W = (m.tok_emb.weight if m.tie_embeddings else m.lm_head.weight).detach().float() * m.ln_f.weight.detach().float()[None, :]
        W = W - W.mean(0, keepdim=True)                  # a shift common to every logit leaves the softmax unchanged
        acc['G'] = (W.T @ W).numpy()
        cap = []
        hooks = [b.register_forward_pre_hook(lambda mod, a: cap.append(a[0].detach())) for b in m.blocks]
        hooks.append(m.ln_f.register_forward_pre_hook(lambda mod, a: cap.append(a[0].detach())))
        x0 = torch.from_numpy(x_all[:4])
        for hk in hooks:
            hk.remove()
        with torch.no_grad():
            ref = m(x0)[0].clone()
        hooks = [b.register_forward_pre_hook(lambda mod, a: cap.append(a[0].detach())) for b in m.blocks]
        hooks.append(m.ln_f.register_forward_pre_hook(lambda mod, a: cap.append(a[0].detach())))

        def run(x):
            cap.clear()
            with torch.no_grad():
                lo = m(x)[0]
            return lo, list(cap)
        lo, st = run(x0)
        print(f'CHECK  hooks leave the logits unchanged: max |d logit| {float((lo - ref).abs().max()):.1e}', flush=True)
        assert float((lo - ref).abs().max()) == 0.0
        assert len(st) == L + 1, (len(st), L)
        what = f"FF14 (step {ck['step']}, val {ck['val_ppl']:.3f})"
    else:
        sys.path.insert(0, str(DBG))
        import cg8_geometry_errors as C
        import cfc_baoab as CB
        argv = list(sys.argv)
        model, _, ckpt = C.build(out, folder, None)
        sys.argv = argv
        model.eval()
        L, d = int(model.cfg.L), int(model.cfg.d)
        W = (model.lm_head.weight if model.lm_head is not None else model.E.weight).detach().float()
        W = W - W.mean(0, keepdim=True)                  # a shift common to every logit leaves the softmax unchanged
        acc['G'] = (W.T @ W).numpy()
        for k in ('S_all', 'S_chunk', 'S_entity', 'C'):
            acc[k] = np.zeros((L, d, d))
        acc['C_sum'], acc['C_n'] = np.zeros((L, d)), np.zeros(L)
        acc['n_tok'] = 0
        core = model._layer_step_langevin_core
        cap, cur = [], {}

        def wrapped(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank):
            if layer_idx == 0:
                cap.append(h.detach())
            cur['layer'], cur['want'] = layer_idx, True
            xf = xis.detach().float().reshape(-1, xis.shape[-1])
            cur['C'] = ((xf.T @ xf).double().numpy(), xf.sum(0).double().numpy(), xf.shape[0])
            h_new, h_prev_out = core(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank)
            cap.append(h_new.detach())
            cur['want'] = False
            return h_new, h_prev_out

        def sub(nm):
            orig = C.ORIG[nm]

            def f(*a, **kw):
                if cur.get('want'):
                    U = a[2].detach().float()                                       # (B, T, d, q)
                    cur['U'] = U
                    cur['want'] = False
                return orig(*a, **kw)
            return f
        x0 = torch.from_numpy(x_all[:4])
        with torch.no_grad():
            ref = model(x0)[0].clone()
        model._layer_step_langevin_core = wrapped
        for nm in SUBSTEPS:
            C.rebind(nm, sub(nm))
        layer_U = {}

        def run(x):
            cap.clear(); layer_U.clear()
            orig_wrapped = model._layer_step_langevin_core

            def w2(*a):
                out_ = orig_wrapped(*a)
                layer_U[cur['layer']] = (cur.pop('U', None), cur.pop('C'))
                return out_
            model._layer_step_langevin_core = w2
            try:
                with torch.no_grad():
                    lo = model(x)[0]
            finally:
                model._layer_step_langevin_core = orig_wrapped
            return lo, list(cap)
        lo, st = run(x0)
        dl = float((lo - ref).abs().max())
        print(f'CHECK  hooks leave the logits unchanged: max |d logit| {dl:.1e}', flush=True)
        assert dl == 0.0
        assert len(st) == L + 1, (len(st), L)
        with torch.no_grad():
            dh = float((model.compute_logits(st[-1]) - ref).abs().max())
        print(f'CHECK  the head on the captured last state reproduces the logits: max |d logit| {dh:.1e}', flush=True)
        assert dh < 1e-4
        what = f'{folder} ({ckpt})'
    S = np.lib.format.open_memmap(BIG / f'{name}_states.npy', mode='w+', dtype=np.float16, shape=(L + 1, N, T, d))
    for b in range(0, N, 4):
        x = torch.from_numpy(x_all[b:b + 4])
        lo, st = run(x)
        for li, h in enumerate(st):
            hf = h.float()
            S[li, b:b + 4] = (hf / hf.norm(dim=-1, keepdim=True).clamp_min(1e-12)).numpy().astype(np.float16)
        if folder != 'ff14':
            for li in range(L):
                U, (Cx, sx, nx) = layer_U[li]
                acc['C'][li] += Cx; acc['C_sum'][li] += sx; acc['C_n'][li] += nx
                if U is not None:
                    acc['S_all'][li] += torch.einsum('btdq,bteq->de', U, U).double().numpy()
                    for key in ('chunk', 'entity'):
                        Um = U[torch.from_numpy(multi[key][b:b + 4])]                   # (n, d, q)
                        acc[f'S_{key}'][li] += torch.einsum('ndq,neq->de', Um, Um).double().numpy()
            acc['n_tok'] += int(x.numel())
        print(f'   [sequences {b + 4} of {N}]', flush=True)
    S.flush()
    if 'C_n' in acc:                                     # the context field's covariance, not its second moment
        mu = acc['C_sum'] / acc['C_n'][:, None]
        acc['C'] = acc['C'] / acc['C_n'][:, None, None] - np.einsum('ld,le->lde', mu, mu)
        del acc['C_sum'], acc['C_n']
    np.savez_compressed(Path(out) / f'{name}_subspaces.npz', **{k: v for k, v in acc.items() if k != 'n_tok'})
    meta = {'name': name, 'model': what, 'L': L, 'd': d, 'states': str(BIG / f'{name}_states.npy'),
            'n_sequences': N, 'tokens': N * T, 'stiff_tokens': acc.get('n_tok'),
            'multi_word_tokens': {k: int(v.sum()) for k, v in multi.items()}}
    (Path(out) / f'{name}_states.json').write_text(json.dumps(meta, indent=1))
    print(f'wrote {name}_states.npy and {name}_subspaces.npz; no score computed', flush=True)


# ----------------------------------------------------------------------------------------------------- pairs
def structures_of(ann, i, typ, pos_tags):
    """List of structures (arrays of token positions) of one type in sequence i, and each one's head token."""
    word, head, pos = ann['word'][i], ann['head'][i], ann['pos'][i]
    tok_of_word = {}
    for t, w in enumerate(word):
        if w >= 0:
            tok_of_word.setdefault(int(w), []).append(t)
    whead = {w: int(head[ts[0]]) for w, ts in tok_of_word.items()}
    wpos = {w: pos_tags[pos[ts[0]]] if pos[ts[0]] >= 0 else 'X' for w, ts in tok_of_word.items()}
    if typ in ('chunk', 'entity', 'coref'):
        lab = ann[{'chunk': 'chunk', 'entity': 'ent', 'coref': 'coref'}[typ]][i]
        groups = {}
        for t, l in enumerate(lab):
            if l >= 0 and word[t] >= 0:
                groups.setdefault(int(l), []).append(t)
    else:
        def clause_of(w):
            seen = 0
            while wpos.get(w) not in ('VERB', 'AUX') and whead.get(w, w) != w and seen < 64:
                w = whead[w]; seen += 1
            return w
        groups = {}
        for w, ts in tok_of_word.items():
            if wpos.get(w) in ('PUNCT', 'SPACE'):
                continue
            groups.setdefault(clause_of(w), []).extend(ts)
    out = []
    for ts in groups.values():
        ts = np.array(sorted(ts))
        ws = {int(word[t]) for t in ts}
        if len(ws) < 2:
            continue
        hw = [w for w in ws if whead.get(w, w) not in ws or whead.get(w, w) == w]
        htok = tok_of_word[hw[0]][0] if len(hw) == 1 else -1
        out.append((ts, htok))
    return out


def pairs(out):
    ann = np.load(SY / 'sy_annotation.npz')
    x = np.load(SY / 'sy_tokens.npz')['x']
    pos_tags = [str(p) for p in ann['pos_tags']]
    rng = np.random.default_rng(SEED)
    res, meta = {}, {}
    for typ in TYPES:
        rel, unr, structs = [], [], []
        for i in range(len(x)):
            st = structures_of(ann, i, typ, pos_tags)
            sid = -np.ones(x.shape[1], np.int64)
            for j, (ts, htok) in enumerate(st):
                sid[ts] = j
                structs.append((i, ts, htok))
            word, ment, T = ann['word'][i], ann['mention'][i], x.shape[1]
            for dd in range(1, min(DMAX[typ], T - 1) + 1):
                s = np.arange(T - dd); t = s + dd
                ok = (sid[s] >= 0) & (sid[t] >= 0) & (word[s] != word[t]) & (x[i, s] != x[i, t])
                if typ == 'coref':
                    ok &= ment[s] != ment[t]
                same = ok & (sid[s] == sid[t]); diff = ok & (sid[s] != sid[t])
                rs, cs = s[same], s[diff]
                if len(rs) == 0:
                    continue
                if len(cs) == 0:
                    continue
                pick = cs[rng.integers(0, len(cs), len(rs))]
                rel += [(i, a, a + dd) for a in rs]
                unr += [(i, a, a + dd) for a in pick]
        rel, unr = np.array(rel, np.int64).reshape(-1, 3), np.array(unr, np.int64).reshape(-1, 3)
        if len(rel) > 40000:
            pick = np.sort(rng.choice(len(rel), 40000, replace=False))
            rel, unr = rel[pick], unr[pick]
        res[f'{typ}_rel'], res[f'{typ}_unr'] = rel, unr
        sz = np.array([len(ts) for _, ts, _ in structs])
        res[f'{typ}_struct_seq'] = np.array([i for i, _, _ in structs], np.int64)
        res[f'{typ}_struct_head'] = np.array([h for _, _, h in structs], np.int64)
        res[f'{typ}_struct_ptr'] = np.concatenate([[0], np.cumsum(sz)])
        res[f'{typ}_struct_tok'] = np.concatenate([ts for _, ts, _ in structs]) if structs else np.zeros(0, np.int64)
        meta[typ] = {'structures': len(structs), 'related_pairs': int(len(rel)),
                     'median_distance': float(np.median(rel[:, 2] - rel[:, 1])) if len(rel) else None,
                     'structures_3plus': int((sz >= 3).sum())}
        print(typ, meta[typ], flush=True)
    np.savez_compressed(Path(out) / 'pairs.npz', **res)
    (Path(out) / 'pairs.json').write_text(json.dumps(meta, indent=1))


def pairs_pos(out):
    """The related pairs of pairs.npz, each with an unrelated partner of the same distance, parts of speech and fold."""
    ann = np.load(SY / 'sy_annotation.npz')
    x = np.load(SY / 'sy_tokens.npz')['x']
    pos_tags = [str(p) for p in ann['pos_tags']]
    P = dict(np.load(Path(out) / 'pairs.npz'))
    rng = np.random.default_rng(SEED + 1)
    N, T = x.shape
    tag = np.where(ann['pos'] >= 0, ann['pos'], len(pos_tags))                    # (N, T); no tag is its own class
    nt = len(pos_tags) + 1

    def key(i, s, t):
        return (((t - s) * nt + tag[i, s]) * nt + tag[i, t]) * 5 + i % 5

    res, meta = {k: v for k, v in P.items() if '_struct_' in k}, {}
    for typ in TYPES:
        ci, cs, ct = [], [], []                                                  # every unrelated candidate
        for i in range(N):
            sid = -np.ones(T, np.int64)
            for j, (ts, _) in enumerate(structures_of(ann, i, typ, pos_tags)):
                sid[ts] = j
            word, ment = ann['word'][i], ann['mention'][i]
            for dd in range(1, min(DMAX[typ], T - 1) + 1):
                s = np.arange(T - dd); t = s + dd
                ok = (sid[s] >= 0) & (sid[t] >= 0) & (word[s] != word[t]) & (x[i, s] != x[i, t]) & (sid[s] != sid[t])
                if typ == 'coref':
                    ok &= ment[s] != ment[t]
                ci.append(np.full(ok.sum(), i)); cs.append(s[ok]); ct.append(t[ok])
        ci, cs, ct = np.concatenate(ci), np.concatenate(cs), np.concatenate(ct)
        ck = key(ci, cs, ct)
        order = np.argsort(ck, kind='stable'); ck, ci, cs, ct = ck[order], ci[order], cs[order], ct[order]
        rel = P[f'{typ}_rel']
        rk = key(rel[:, 0], rel[:, 1], rel[:, 2])
        lo, hi = np.searchsorted(ck, rk, 'left'), np.searchsorted(ck, rk, 'right')
        has = hi > lo
        pick = lo[has] + (rng.random(has.sum()) * (hi[has] - lo[has])).astype(np.int64)
        res[f'{typ}_rel'] = rel[has]
        res[f'{typ}_unr'] = np.stack([ci[pick], cs[pick], ct[pick]], 1)
        meta[typ] = {'related_pairs_kept': int(has.sum()), 'related_pairs_dropped': int((~has).sum()),
                     'candidates': int(len(ck))}
        print(typ, meta[typ], flush=True)
    np.savez_compressed(Path(out) / 'pairs_pos.npz', **res)
    (Path(out) / 'pairs_pos.json').write_text(json.dumps(meta, indent=1))


# ----------------------------------------------------------------------------------------------------- score
def auroc(pos, neg):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


class WeightedAUROC:
    """AUROC of fixed scores under resampling weights (a bootstrap over sequences gives each pair a count): the scores
    are ranked once, each resample is two weighted bincounts and a cumulative sum. Ties count one half, as in sklearn."""
    def __init__(self, pos, neg):
        _, g = np.unique(np.r_[pos, neg], return_inverse=True)
        self.gp, self.gn, self.m = g[:len(pos)], g[len(pos):], int(g.max()) + 1

    def __call__(self, wp, wn):
        bp = np.bincount(self.gp, weights=wp, minlength=self.m)
        bn = np.bincount(self.gn, weights=wn, minlength=self.m)
        below = np.cumsum(bn) - bn
        return float((bp * (below + 0.5 * bn)).sum() / (bp.sum() * bn.sum()))


def orth(V):
    q, _ = np.linalg.qr(V)
    return q


def score(out, names, pairs_file='pairs.npz', tag=''):
    from scipy.linalg import eigh
    from scipy.stats import spearmanr
    P = np.load(Path(out) / pairs_file)
    words = np.load(SY / 'sy_annotation.npz')['word']
    rng0 = np.random.default_rng(SEED)
    res = {}
    for name in names:
        meta = json.loads((Path(out) / f'{name}_states.json').read_text())
        S = np.load(meta['states'], mmap_mode='r')
        sub = np.load(Path(out) / f'{name}_subspaces.npz')
        L, d, N = meta['L'], meta['d'], meta['n_sequences']
        fold = np.arange(N) % 5
        r, spreads = {}, {}
        for li in range(L + 1):
            H = np.asarray(S[li], dtype=np.float32)                                  # (N, T, d), unit norm
            X = H - H.mean(1, keepdims=True)                                         # centred per sequence
            for typ in TYPES:
                rel, unr = P[f'{typ}_rel'], P[f'{typ}_unr']
                if len(rel) < 200:
                    continue
                dR = X[rel[:, 0], rel[:, 1]] - X[rel[:, 0], rel[:, 2]]
                dU = X[unr[:, 0], unr[:, 1]] - X[unr[:, 0], unr[:, 2]]
                fr, fu = fold[rel[:, 0]], fold[unr[:, 0]]
                full = {}
                sR = {k: np.zeros(len(rel)) for k in KGRID + ('full', 'rand')}
                sU = {k: np.zeros(len(unr)) for k in KGRID + ('full', 'rand')}
                pr_list, kbases = [], []
                for f in range(5):
                    tr = fold != f
                    Xt = X[tr].reshape(-1, d)
                    Sig = np.cov(Xt, rowvar=False) + 1e-6 * np.eye(d)
                    ev, EV = np.linalg.eigh(Sig)
                    Wm = EV @ np.diag(ev ** -0.5) @ EV.T                              # Sigma^{-1/2}
                    zR, zU = dR @ Wm, dU @ Wm
                    MR = (zR[fr != f].T @ zR[fr != f]) / max(1, (fr != f).sum())
                    MU = (zU[fu != f].T @ zU[fu != f]) / max(1, (fu != f).sum())
                    pr_list.append(float(np.trace(MR) ** 2 / np.trace(MR @ MR)))
                    lam, V = eigh(MU, MR + 1e-6 * np.trace(MR) / d * np.eye(d))
                    V = V[:, np.argsort(lam)[::-1]]
                    teR, teU = fr == f, fu == f
                    sR['full'][teR] = -np.linalg.norm(zR[teR], axis=1)
                    sU['full'][teU] = -np.linalg.norm(zU[teU], axis=1)
                    for k in KGRID:
                        Q = orth(V[:, :k])
                        sR[k][teR] = -np.linalg.norm(zR[teR] @ Q, axis=1)
                        sU[k][teU] = -np.linalg.norm(zU[teU] @ Q, axis=1)
                    kbases.append((Wm, V))
                aucs = {k: auroc(sR[k], sU[k]) for k in KGRID}
                best = max(aucs.values())
                kstar = min(k for k in KGRID if aucs[k] >= best - 0.01)
                # bootstrap over sequences: interval of the full-width AUROC and of k*
                seqR, seqU = rel[:, 0], unr[:, 0]
                wa = {k: WeightedAUROC(sR[k], sU[k]) for k in KGRID + ('full',)}
                bs_full, bs_k = [], []
                for _ in range(200):
                    cnt = np.bincount(rng0.choice(N, N), minlength=N)
                    cR, cU = cnt[seqR].astype(float), cnt[seqU].astype(float)
                    bs_full.append(wa['full'](cR, cU))
                    a_k = {k: wa[k](cR, cU) for k in KGRID}
                    bmax = max(a_k.values())
                    bs_k.append(min(k for k in KGRID if a_k[k] >= bmax - 0.01))
                # random directions at k*
                Q = orth(rng0.standard_normal((d, kstar)))
                Wm0 = kbases[0][0]
                rand_auc = auroc(-np.linalg.norm(dR @ Wm0 @ Q, axis=1), -np.linalg.norm(dU @ Wm0 @ Q, axis=1))
                row = {'pairs': int(len(rel)), 'auroc_full': auroc(sR['full'], sU['full']),
                       'auroc_full_unwhitened': auroc(-np.linalg.norm(dR, axis=1), -np.linalg.norm(dU, axis=1)),
                       'auroc_full_ci': [float(np.percentile(bs_full, 2.5)), float(np.percentile(bs_full, 97.5))],
                       'auroc_by_k': aucs, 'k_star': int(kstar),
                       'k_star_ci': [int(np.percentile(bs_k, 2.5)), int(np.percentile(bs_k, 97.5))],
                       'auroc_random_k_star': rand_auc, 'participation_ratio_within': float(np.mean(pr_list))}
                # shape, in the fold-0 subspace of k* (structures of 3+ tokens), against shuffled spans
                Qk_f = [(Wf, orth(Vf[:, :max(kstar, 2)])) for Wf, Vf in kbases]
                ptr, toks, seqs, heads = (P[f'{typ}_struct_ptr'], P[f'{typ}_struct_tok'], P[f'{typ}_struct_seq'],
                                          P[f'{typ}_struct_head'])
                lin, order, hub, lin_s, spread, spread_s = [], [], [], [], [], []
                for j in range(len(seqs)):
                    ts = toks[ptr[j]:ptr[j + 1]]
                    if len(set(words[seqs[j], ts].tolist())) < 3:
                        continue
                    Wm, Qk = Qk_f[fold[seqs[j]]]
                    Zf = X[seqs[j], ts] @ Wm
                    spread.append(float(np.linalg.norm(Zf - Zf.mean(0), axis=1).mean()))
                    Z = Zf @ Qk
                    Zc = Z - Z.mean(0)
                    sv = np.linalg.svd(Zc, compute_uv=False) ** 2
                    lin.append(sv[0] / sv.sum())
                    u = np.linalg.svd(Zc, full_matrices=False)[2][0]
                    order.append(abs(spearmanr(np.arange(len(ts)), Zc @ u).statistic))
                    if heads[j] >= 0 and heads[j] in ts:
                        dist = np.linalg.norm(Zc, axis=1)
                        hi = int(np.flatnonzero(ts == heads[j])[0])
                        others = np.delete(dist, hi)
                        hub.append(dist[hi] / max(others.mean(), 1e-12))
                    st0 = int(rng0.integers(0, X.shape[1] - len(ts)))
                    Zsf = X[seqs[j], st0:st0 + len(ts)] @ Wm
                    spread_s.append(float(np.linalg.norm(Zsf - Zsf.mean(0), axis=1).mean()))
                    Zs = Zsf @ Qk
                    Zs = Zs - Zs.mean(0)
                    svs = np.linalg.svd(Zs, compute_uv=False) ** 2
                    lin_s.append(svs[0] / svs.sum())
                row['shape'] = {'structures_3plus': len(lin), 'linearity_median': float(np.median(lin)) if lin else None,
                                'linearity_shuffled_median': float(np.median(lin_s)) if lin_s else None,
                                'order_abs_spearman_median': float(np.nanmedian(order)) if order else None,
                                'head_to_others_ratio_median': float(np.median(hub)) if hub else None,
                                'spread_median': float(np.median(spread)) if spread else None,
                                'spread_shuffled_median': float(np.median(spread_s)) if spread_s else None}
                spreads.setdefault(typ, {})[li] = np.array(spread)
                # alignment: principal angles between the k*-dim structure subspace and the model's own subspaces, in z
                Wm, V = kbases[0]
                Qs = orth(V[:, :kstar])
                Sig_half = np.linalg.inv(Wm)
                al = {}
                mats = {'readout': Sig_half @ sub['G'] @ Sig_half}
                if li < L and 'S_all' in sub.files:                                # layer li's step reads state li
                    key = {'chunk': 'S_chunk', 'entity': 'S_entity'}.get(typ, 'S_all')
                    mats['stiff'] = Wm @ sub[key][li] @ Wm.T
                    mats['context'] = Wm @ sub['C'][li] @ Wm.T
                for kname, Mx in mats.items():
                    ev2, EV2 = np.linalg.eigh((Mx + Mx.T) / 2)
                    B = EV2[:, np.argsort(ev2)[::-1][:kstar]]
                    cos2 = np.linalg.svd(Qs.T @ B, compute_uv=False) ** 2
                    Rb = orth(rng0.standard_normal((d, kstar)))
                    cos2r = np.linalg.svd(Qs.T @ Rb, compute_uv=False) ** 2
                    al[kname] = {'mean_cos2': float(cos2.mean()), 'random_expected_cos2': kstar / d,
                                 'random_draw_cos2': float(cos2r.mean())}
                row['alignment'] = al
                r[f'layer {li}, {typ}'] = row
                print(f'{name} layer {li} {typ}: AUROC {row["auroc_full"]:.3f}, k* {kstar} {row["k_star_ci"]}', flush=True)
            del H, X
        for typ, by_layer in spreads.items():                # contraction D_l(S) / D_0(S), per structure, median
            r[f'contraction, {typ}'] = {f'layer {li}': float(np.median(by_layer[li] / by_layer[0])) for li in by_layer}
        res[name] = r
        (Path(out) / f'{name}_structure_scores{tag}.json').write_text(json.dumps(r, indent=1, default=float))


if __name__ == '__main__':
    OUT, MODE = sys.argv[1], sys.argv[2]
    Path(OUT).mkdir(parents=True, exist_ok=True)
    if MODE == 'states':
        states(OUT, sys.argv[3], sys.argv[4])
    elif MODE == 'pairs':
        pairs(OUT)
    elif MODE == 'pairs_pos':
        pairs_pos(OUT)
    elif MODE == 'score':
        opt = [a for a in sys.argv[3:] if a.startswith('pairs=')]
        pf = opt[0].split('=', 1)[1] if opt else 'pairs.npz'
        score(OUT, [a for a in sys.argv[3:] if not a.startswith('pairs=')], pf,
              '' if pf == 'pairs.npz' else '_' + Path(pf).stem.split('_', 1)[1])
    else:
        raise SystemExit(f'unknown mode {MODE}')
