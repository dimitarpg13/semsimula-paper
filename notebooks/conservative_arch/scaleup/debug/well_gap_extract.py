#!/usr/bin/env python3
"""Well-gap tests for book §27 (when first-order dynamics suffices): per-model extraction (2026-12-01).
    python3 well_gap_extract.py OUTDIR FOLDER name=<stem> [threads=6] [check=1] [ckpt=<file in checkpoints/>]
The checkpoint is the run's canonical *_best.pt, or, where only step-tagged ones exist (the code two-well pair), the latest.
FOLDER is a ladder run folder in ~/Downloads (semsimula_fock_cfc_baoab_<corpus>_...); the corpus (owt, ts, code) is read from its
name, and the tokens are that corpus's own validation split: 96 windows of 160 tokens from offset 300,000 + 700 i, positions 32 to
159 (12,288 tokens), as the template and depth tests take them on OpenWebText.
For every layer l, at the state h that enters the layer (the theory's quantities, companion_notes/
Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md):
  step   |pre - h|, the layer's displacement before the end-of-layer LayerNorm (the per-layer step s)
  r      each well's responsibility at h: softmax over wells of log w_k - q_k / 2, q_k = (h - mu_k)^T P_k (h - mu_k)
  lam    the largest eigenvalue of each well's precision P_k = diag(a_k) + B_k B_k^T (400 power iterations; checked against eigvalsh)
  w      each well's share w_k(xi)
  the context xi the bank reads: running sums for its Gram matrix, overall and weighted by each well's responsibility
  hin    h itself (for the Procrustes alignment of twins)
  for the first 2,048 tokens: mu_k, a_k, B_k (float16), for the twins' well matching
  vshare, vret (l >= 1): the layer step replayed with the inherited velocity set to zero (h_prev = h); vshare is
         |pre - pre0| / |pre - h|, the share of the step the inherited velocity carries, and vret is |pre - pre0| / |h - h_prev|,
         what is left of the carried displacement h - h_prev after the layer acts on it
Writes OUTDIR/wellgap_<stem>.npz and wellgap_<stem>.json (shapes, settings, checks). check=1 runs one batch and the checks only:
every layer's components captured once, the replay with the actual h_prev reproduces pre, the power iteration matches eigvalsh."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
DBG = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]); FOLDER = sys.argv[2]; OPTS = dict(a.split('=', 1) for a in sys.argv[3:]); OUT.mkdir(parents=True, exist_ok=True)
NAME = OPTS['name']; CHECK = OPTS.get('check') == '1'; torch.set_num_threads(int(OPTS.get('threads', 6))); torch.manual_seed(0)
DL = Path.home() / 'Downloads'
corpus = FOLDER.split('semsimula_fock_cfc_baoab_')[1].split('_')[0]
VALS = {'owt': DL / 'semsimula_fock_gamma_sweep_aniso_gaussian_fockreg_d384/data/openwebtext_val_2M.npy',
        'ts': DL / ('semsimula_fock_cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_'
                    'L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/data/tinystories_val_2M.npy'),
        'code': DL / 'semsimula_code_gpt2/data/code_val_2M.npy'}
val = np.load(VALS[corpus]).astype(np.int64)
import verify_pm_switch as P_                                     # noqa: E402  (the ladder notebook's build)
src = (DBG / 'copy_split.py').read_text(); src = src[:src.index("\nif MODE == 'nll':")]
sys.argv = ['copy_split.py', str(OUT / 'harness'), 'probe', 'windows=1', f"threads={OPTS.get('threads', 6)}"]
CS = {'__name__': 'copy_split', '__file__': str(DBG / 'copy_split.py')}; exec(compile(src, 'copy_split.py', 'exec'), CS)
_b = P_.build; got = {}
def build(*a, **k):
    r = _b(*a, **k); got['m'] = r[0]; return r
P_.build = build
cks = sorted(p.name for p in (DL / FOLDER / 'checkpoints').glob('fock_cfc_*_best.pt'))
cf = [c for c in cks if '_step' not in c] or sorted((c for c in cks if '_step' in c), key=lambda c: int(c.split('_step')[1].split('_')[0]))[-1:]
if 'ckpt' in OPTS: cf = [OPTS['ckpt']]
assert len(cf) == 1, cks
CS['ladder_model'](FOLDER, cf[0]); m = got['m']; m.eval(); L_ = m.cfg.L
bank = m.V_theta.bank.bank if hasattr(m.V_theta.bank, 'bank') else m.V_theta.bank
rec, cur, keep = {}, {}, {'args': {}, 'replay': None}
olr = bank.harmonic_terms_lowrank
def lr(xi, h, *, comps=None):
    if cur.get('l') is not None and cur['l'] not in cur['done']:            # the first evaluation of the layer: at the state that enters it
        cur['done'].add(cur['l'])
        with torch.no_grad():
            rec['c', cur['l']] = [v.detach().float() for v in (comps if comps is not None else bank._components(xi))]
            rec['xi', cur['l']] = xi.detach().float()
    return olr(xi, h, comps=comps)
bank.harmonic_terms_lowrank = lr
os_ = m._layer_step_langevin
def step(h, h_prev, m_b, gamma, dt_, layer_idx=0):
    l = int(layer_idx); cur['l'] = l
    if l == 0: cur['done'] = set()
    rec['in', l] = h.detach().float(); keep['args'][l] = (h.detach(), h_prev.detach(), m_b, gamma, dt_)
    o = os_(h, h_prev, m_b, gamma, dt_, layer_idx); cur['l'] = None; return o
m._layer_step_langevin = step; opj = m._project
def proj(h):
    if cur.get('l') is not None: rec['pre', cur['l']] = h.detach().float(); rec['pn', cur['l']] = rec.get(('pn', cur['l']), 0) + 1
    if keep['replay'] is not None: keep['replay'] = h.detach().float()
    return opj(h)
m._project = proj; osf = m._stack_forward
def sf(h0, x, return_trajectory=False):
    for l in range(L_): rec['pn', l] = 0
    return osf(h0, x, return_trajectory)
m._stack_forward = sf
def replay(l, hp_override=None):
    """layer l's step from its recorded input; hp_override replaces h_prev (h_prev = h: no inherited velocity). Returns pre."""
    h, hp, mb, ga, dt_ = keep['args'][l]
    if hasattr(m.V_theta, 'set_active_layer'): m.V_theta.set_active_layer(l)
    keep['replay'] = True
    with torch.enable_grad(): os_(h, hp if hp_override is None else hp_override, mb, ga, dt_, l)
    r, keep['replay'] = keep['replay'], None; return r
def lam_max(a, B, it=400):
    """largest eigenvalue of diag(a) + B B^T per (token, well) by power iteration; a (n,K,d), B (n,K,d,r)"""
    v = torch.randn(a.shape, generator=torch.Generator().manual_seed(1)); v = v / v.norm(dim=-1, keepdim=True)
    for _ in range(it):
        w = a * v + torch.einsum('nkdr,nkr->nkd', B, torch.einsum('nkdr,nkd->nkr', B, v)); v = w / w.norm(dim=-1, keepdim=True)
    w = a * v + torch.einsum('nkdr,nkr->nkd', B, torch.einsum('nkdr,nkd->nkr', B, v)); return (w * v).sum(-1)
ws = torch.tensor(np.stack([val[300_000 + 700 * i:300_000 + 700 * i + 160] for i in range(96)]))
NSUB = 2048; acc = {l: {} for l in range(L_)}; checks = {}; t0 = time.time()
for bi in range(0, 16 if CHECK else 96, 16):
    keep['args'] = {}
    with torch.enable_grad(): m(ws[bi:bi + 16])
    assert all(rec['pn', l] == 1 for l in range(L_)), [rec['pn', l] for l in range(L_)]
    b, t_ = np.meshgrid(np.arange(16), np.arange(32, 160), indexing='ij'); pos = (torch.tensor(b.ravel()), torch.tensor(t_.ravel()))
    for l in range(L_):
        h, pre = rec['in', l][pos], rec['pre', l][pos]; mu, a, w, B = (v[pos] for v in rec['c', l]); xi = rec['xi', l][pos].flatten(1).double()
        d = h.unsqueeze(1) - mu; q = (a * d * d).sum(-1) + torch.einsum('nkd,nkdr->nkr', d, B).pow(2).sum(-1)
        lg = torch.log(w.clamp_min(1e-12)) - .5 * q; r = torch.softmax(lg, 1); lam = lam_max(a, B)
        A = acc[l]
        for k_, v_ in (('step', (pre - h).norm(dim=1)), ('r', r), ('lam', lam), ('w', w), ('hin', h)):
            A.setdefault(k_, []).append(v_.numpy().astype(np.float32))
        A['S1'] = A.get('S1', 0) + xi.sum(0); A['S2'] = A.get('S2', 0) + xi.T @ xi; A['n'] = A.get('n', 0) + xi.shape[0]
        rw = r.double(); A['R0'] = A.get('R0', 0) + rw.sum(0); A['R1'] = A.get('R1', 0) + rw.T @ xi
        A['R2'] = A.get('R2', 0) + torch.einsum('nk,ni,nj->kij', rw, xi, xi)
        if sum(len(x) for x in A.get('mu', [])) < NSUB:
            A.setdefault('mu', []).append(mu.half().numpy()); A.setdefault('a', []).append(a.half().numpy()); A.setdefault('B', []).append(B.half().numpy())
        if l >= 1:
            hp = keep['args'][l][1][pos].float(); pre0 = replay(l, hp_override=keep['args'][l][0])[pos]
            A.setdefault('vshare', []).append(((pre - pre0).norm(dim=1) / (pre - h).norm(dim=1).clamp_min(1e-12)).numpy())
            A.setdefault('vret', []).append(((pre - pre0).norm(dim=1) / (h - hp).norm(dim=1).clamp_min(1e-12)).numpy())
        if bi == 0:          # checks, on the first batch
            rp = replay(l)[pos]; checks[f'layer {l}: replay with the actual h_prev vs pre, max |d|'] = float((rp - pre).abs().max())
            P = torch.diag_embed(a[:20].double()) + B[:20].double() @ B[:20].double().transpose(-1, -2)
            ex = torch.linalg.eigvalsh(P)[..., -1]; err = ((lam[:20].double() - ex) / ex).abs()
            checks[f'layer {l}: power iteration vs eigvalsh, max and median rel err (20 tokens, all wells)'] = [float(err.max()), float(err.median())]
            checks[f'layer {l}: xi dim, wells K, rank r'] = [int(xi.shape[1]), int(mu.shape[1]), int(B.shape[-1])]
            if l >= 1 and ('_fob_' in FOLDER or '_fo_' in FOLDER):      # first order carries no velocity: zeroing it must change nothing
                checks[f'layer {l}: first order, max |pre - pre(no inherited velocity)|'] = float((pre - pre0).abs().max())
    print(f'{bi + 16}/96 {time.time() - t0:.0f}s', flush=True)
info = dict(folder=FOLDER, name=NAME, corpus=corpus, L=L_, tokens=int(acc[0]['n']), checks=checks, seconds=round(time.time() - t0))
for k_, v_ in checks.items(): print('CHECK', k_, v_)
if CHECK: print(json.dumps(info, indent=1)); sys.exit()
arr = {}
for l, A in acc.items():
    for k_ in ('step', 'r', 'lam', 'w', 'hin', 'vshare', 'vret', 'mu', 'a', 'B'):
        if k_ in A: arr[f'{k_}{l}'] = np.concatenate(A[k_])[:NSUB] if k_ in ('mu', 'a', 'B') else np.concatenate(A[k_])
    for k_ in ('S1', 'S2', 'R0', 'R1', 'R2'): arr[f'{k_}{l}'] = A[k_].numpy()
    arr[f'n{l}'] = np.array(A['n'])
np.savez_compressed(OUT / f'wellgap_{NAME}.npz', **arr); (OUT / f'wellgap_{NAME}.json').write_text(json.dumps(info, indent=1))
print('wrote', OUT / f'wellgap_{NAME}.npz', f'{time.time() - t0:.0f}s')
