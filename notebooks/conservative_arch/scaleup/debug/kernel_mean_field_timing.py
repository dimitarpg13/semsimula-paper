#!/usr/bin/env python3
"""Test KM-T of the kernel mean-field pair force: what does it save on a CPU, in training and at inference?
(2026-12-18; companion_notes/mean_field/Kernel_Mean_Field_Pair_Force.md, calls KT1-KT3; the variants mfmix and dense
added 2026-12-19 for test KT-D, calls KD1-KD3.)

    python3 kernel_mean_field_timing.py OUT FOLDER [ckpt=<file>] [val=<tokens.npy>] [threads=8] [name=<stem>] [R=64]
                                        [train_batch=2] [train_T=512] [train_blocks=6] [lengths=512,2048] [reps=4]
                                        [vars=routed,routed_cf,mf,none] [M=3] [proj=32] [chunk=512] [train_chunk=128]
                                        [rss_gb=40] [smoke=1]

Variants of one trained model's pair force, everything else in the step unchanged (`vars` picks them; the default is
KM-T's four):
  routed     the trained routed (top-16) force by autograd, as the ladder notebook trains it and as its evaluate() runs
             it (VPHI_ANALYTIC_FORCE = False; under enable_grad at inference);
  routed_cf  the same force in closed form (VPHI_ANALYTIC_FORCE = True; under no_grad at inference);
  mf         the kernel mean-field force with R random Fourier features per head (kernel_mean_field.py), in closed form,
             its bilinear aligner A a trainable parameter and the heads' own W_theta and W_l (under no_grad at
             inference);
  mfmix      the repaired surrogate of test KM-R (kernel_mean_field.MixHead): M Gaussian terms per head over the type
             vector and a proj-dimensional projection of LN(h), R random features per term, in closed form, A
             trainable, times the per-position scale min(t, 16) / 16;
  dense      the router-free trained kernel: the trained V_phi averaged over every earlier token with weight 1/t, by
             autograd (kernel_mean_field.dense_force_t; double backward in training, query rows in chunks of `chunk`
             at inference), times the same per-position scale: O(T^2), no router;
  none       no pair force.
Timing only: the mean-field surrogates are not fitted (A small and random, one bandwidth 1, 1/r -> 1), so its losses mean
nothing; the arithmetic per token is that of a fitted one. Past the trained context the position tables are tiled, as
cpu_throughput_benchmark.py does.

Training step: train mode, forward with targets and backward (no optimizer step, which all share), on train_batch x
train_T validation tokens; one warm-up step per variant, then train_blocks blocks, each running the four variants in a
rotated order (so drift cancels), and per variant the median step time; ratios against `routed` per block with
bootstrap 95% intervals over blocks. Inference: eval mode, one sequence per forward at each length, `reps` blocks in
rotated order after a warm-up, the median per variant. Peak resident memory is logged; the run stops past rss_gb.
smoke=1: one block, lengths=512, for a plumbing check only.
Writes OUT/kernel_mean_field_timing_<name>.txt and .json.
"""
import json, resource, sys, time
from pathlib import Path

import numpy as np
import torch

OUT = Path(sys.argv[1]).resolve(); FOLDER = sys.argv[2]
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
import kernel_mean_field as KMF

SMOKE = OPTS.get('smoke') == '1'
THREADS = int(OPTS.get('threads', 8)); R = int(OPTS.get('R', 64))
NB, TT = int(OPTS.get('train_batch', 2)), int(OPTS.get('train_T', 512))
NBLK = 1 if SMOKE else int(OPTS.get('train_blocks', 6))
LENGTHS = [512] if SMOKE else [int(x) for x in OPTS.get('lengths', '512,2048').split(',')]
REPS = 1 if SMOKE else int(OPTS.get('reps', 4))
RSS_GB = float(OPTS.get('rss_gb', 40))
VARS = OPTS.get('vars', 'routed,routed_cf,mf,none').split(',')
assert VARS[0] == 'routed', 'speedups are against routed: list it first'
MTERMS, PROJ, CHUNK = int(OPTS.get('M', 3)), int(OPTS.get('proj', 32)), int(OPTS.get('chunk', 512))
t0 = time.time()


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 30 if sys.platform == 'darwin' else r / 2 ** 20


def guard(where):
    if rss_gb() > RSS_GB:
        raise SystemExit(f'peak resident memory {rss_gb():.1f} GB passed the limit {RSS_GB} GB at {where}')


src = (DBG / 'copy_split.py').read_text()
src = src[:src.index("\nif MODE == 'nll':")]
sys.argv = ['copy_split.py', str(OUT), 'probe', 'windows=1', f'threads={THREADS}'] \
    + ([f"val={OPTS['val']}"] if 'val' in OPTS else [])
CS = {'__name__': 'copy_split', '__file__': str(DBG / 'copy_split.py')}
exec(compile(src, str(DBG / 'copy_split.py'), 'exec'), CS)
torch.set_num_threads(THREADS)
import verify_pm_switch as P
_build = P.build; got = {}
def build(*a, **k):
    r = _build(*a, **k); got['model'] = r[0]; return r
P.build = build
_, desc = CS['ladder_model'](FOLDER, OPTS.get('ckpt'))
m = got['model']
m.cfg.vphi_force_checkpoint = False
assert getattr(m, 'V_phi', None) is not None, 'the model has no pair force'
TMAX = max(LENGTHS + [TT])
if m.P.shape[0] < TMAX:                             # timing only: tile the position table, as cpu_throughput_benchmark
    reps_ = -(-TMAX // m.P.shape[0])
    m.P = torch.nn.Parameter(m.P.detach().repeat(reps_, 1)[:TMAX].clone()); m.cfg.max_len = TMAX
    if hasattr(m, 'xi_module'):
        m.xi_module.max_len = TMAX
n_par = sum(p.numel() for p in m.parameters())

heads = list(m.V_phi.heads) if hasattr(m.V_phi, 'heads') else [m.V_phi]
K1 = heads[0].W_theta.out_features + 1
gA = torch.Generator().manual_seed(5)
SUR = [KMF.KMFHead(hd, torch.nn.Parameter(0.01 * torch.randn(K1, K1, generator=gA)), 1.0, 1.0, R, seed=17 + j)
       for j, hd in enumerate(heads)]
n_mf = sum(k.A.numel() for k in SUR)
d_model = heads[0].W_l.in_features
gP = torch.Generator().manual_seed(23)
PROJ_M = torch.linalg.qr(torch.randn(d_model, PROJ, generator=gP))[0].T.contiguous() if PROJ > 0 else None
MIX = []
for j, hd in enumerate(heads):
    mh = KMF.MixHead(hd, torch.nn.Parameter(0.01 * torch.randn(K1, K1, generator=gA)),
                     torch.log(torch.tensor([0.1, 0.1, 1e-4])[:MTERMS]), torch.log(torch.tensor([1e-4, 0.03, 1e-4])[:MTERMS]),
                     torch.tensor([1.0, 0.5, 0.1])[:MTERMS], P=PROJ_M).draw(R, 31 + j)
    mh.Af = mh.A                                   # A trainable through the moments, as in mf
    MIX.append(mh)
n_mix = sum(k.A.numel() for k in MIX)
KERNEL = KMF.trained_dense(heads)
HEAD_PARAMS = [p_ for hd in heads for p_ in hd.parameters()]
TCHUNK = int(OPTS.get('train_chunk', 128))


def check_recompute():
    """the recompute force against plain autograd with create_graph on 1 x 96 tokens: the force, and the gradients of
    a random projection of it in the input and in every head weight."""
    g = torch.Generator().manual_seed(3)
    h = (torch.randn(1, 96, d_model, generator=g)).requires_grad_(True)
    rr = torch.randn(1, 96, d_model, generator=g)
    f0 = KMF.dense_force_t(KERNEL, h, 1.0, create_graph=True)
    g0 = torch.autograd.grad((f0 * rr).sum(), [h] + HEAD_PARAMS, allow_unused=True)
    f1 = KMF.dense_force_recompute(KERNEL, h, HEAD_PARAMS, chunk=40)
    g1 = torch.autograd.grad((f1 * rr).sum(), [h] + HEAD_PARAMS, allow_unused=True)
    num = sum(float((a - b).pow(2).sum()) for a, b in zip(g0, g1) if a is not None)
    den = sum(float(a.pow(2).sum()) for a in g0 if a is not None)
    return float((f1 - f0).norm() / f0.norm()), (num / den) ** 0.5
S_T = KMF.source_scale(max(LENGTHS + [TT]), 16)
orig_pf = m._pair_force_analytic
st = {'v': 'routed'}


def pf(h_in, layer_idx, *a, **k):
    if st['v'] == 'none':
        return torch.zeros_like(h_in)
    if st['v'] == 'mf':
        s = m.per_layer_scale(int(layer_idx)); s = 1.0 if s is None else s
        return KMF.mf_force(SUR, h_in, KMF.source_moments(SUR, h_in.detach()), s)
    if st['v'] in ('mfmix', 'dense'):
        s = m.per_layer_scale(int(layer_idx)); s = 1.0 if s is None else s
        sc = s * S_T[:h_in.shape[1]].view(1, -1, 1)
        if st['v'] == 'mfmix':
            return KMF.mix_force(MIX, h_in, KMF.mix_moments(MIX, h_in.detach()), sc)
        if m.training:
            return sc * KMF.dense_force_recompute(KERNEL, h_in, HEAD_PARAMS, chunk=TCHUNK)
        return KMF.dense_force_t(KERNEL, h_in, sc.view(-1), chunk=CHUNK)
    return orig_pf(h_in, layer_idx, *a, **k)
m._pair_force_analytic = pf


def set_variant(vname):
    st['v'] = vname
    m.cfg.vphi_analytic_force = vname != 'routed'


vv = np.load(CS['VAL']).astype(np.int64)
s0 = np.linspace(0, len(vv) - TT - 2, NB).astype(int)
xb = torch.from_numpy(np.stack([vv[s:s + TT] for s in s0])); yb = torch.from_numpy(np.stack([vv[s + 1:s + TT + 1] for s in s0]))


def train_step(vname):
    set_variant(vname)
    m.zero_grad(set_to_none=True)
    for k in SUR + MIX:
        k.A.grad = None
    t1 = time.perf_counter()
    with torch.enable_grad():
        loss = m(xb, yb)[1]
    loss.backward()
    dt = time.perf_counter() - t1
    guard(f'train step {vname}')
    return dt, float(loss)


def infer(vname, x):
    set_variant(vname)
    ctx = torch.enable_grad() if vname == 'routed' else torch.no_grad()
    t1 = time.perf_counter()
    with ctx:
        m(x)
    dt = time.perf_counter() - t1
    guard(f'inference {vname} T={x.shape[1]}')
    return dt


def rotations(n):
    return [VARS[i % len(VARS):] + VARS[:i % len(VARS)] for i in range(n)]


bs = np.random.default_rng(1)
def ci(x):
    if len(x) < 2:
        return [float('nan'), float('nan')]
    mm = [np.median(x[bs.integers(0, len(x), len(x))]) for _ in range(2000)]
    return [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]


CHECK = check_recompute() if 'dense' in VARS else None
if CHECK:
    print(f'check: recompute force against autograd: force {CHECK[0]:.2e}, gradients {CHECK[1]:.2e}', flush=True)
res = {'folder': FOLDER, 'model': desc, 'check_recompute': CHECK, 'threads': THREADS, 'R': R, 'vars': VARS, 'M': MTERMS, 'proj': PROJ,
       'chunk': CHUNK, 'mf_extra_parameters': n_mf, 'mfmix_extra_parameters': n_mix, 'smoke': SMOKE}
# ---- training step
m.train()
losses = {}
for vname in VARS:
    losses[vname] = train_step(vname)[1]                    # warm-up
TS = {v_: [] for v_ in VARS}
for order in rotations(NBLK):
    for vname in order:
        TS[vname].append(train_step(vname)[0])
    print(f'  train block {len(TS["routed"])}: ' + ', '.join(f'{v_} {TS[v_][-1]:.2f} s' for v_ in VARS)
          + f'  [{time.time() - t0:.0f} s, peak {rss_gb():.1f} GB]', flush=True)
TS = {k: np.array(x) for k, x in TS.items()}
res['train'] = {'batch': NB, 'T': TT, 'warmup_loss': losses, 'times': {k: x.tolist() for k, x in TS.items()},
                'median_s': {k: float(np.median(x)) for k, x in TS.items()},
                'speedup_vs_routed': {k: [float(np.median(TS['routed'] / x))] + ci(TS['routed'] / x) for k, x in TS.items()},
                'over_none': {k: [float(np.median(x / TS['none']))] + ci(x / TS['none']) for k, x in TS.items()}
                if 'none' in TS else {}}
# ---- inference
m.eval()
INF = {}
for Tn in LENGTHS:
    x = torch.from_numpy(vv[None, 1000:1000 + Tn].copy())
    for vname in VARS:
        infer(vname, x)                                     # warm-up
    tt = {v_: [] for v_ in VARS}
    for order in rotations(REPS):
        for vname in order:
            tt[vname].append(infer(vname, x))
    tt = {k: np.array(v_) for k, v_ in tt.items()}
    INF[Tn] = {'times': {k: v_.tolist() for k, v_ in tt.items()}, 'median_s': {k: float(np.median(v_)) for k, v_ in tt.items()},
               'tokens_per_s': {k: Tn / float(np.median(v_)) for k, v_ in tt.items()},
               'speedup_vs_routed': {k: [float(np.median(tt['routed'] / v_))] + ci(tt['routed'] / v_) for k, v_ in tt.items()}}
    print(f'  inference T={Tn}: ' + ', '.join(f'{k} {INF[Tn]["median_s"][k]:.2f} s' for k in VARS)
          + f'  [{time.time() - t0:.0f} s, peak {rss_gb():.1f} GB]', flush=True)
res['inference'] = {str(k): v_ for k, v_ in INF.items()}
res['peak_rss_gb'] = rss_gb()

stem = OPTS.get('name', FOLDER[-40:]) + ('_smoke' if SMOKE else '')
L = [f'Kernel mean-field pair force, test KM-T (CPU timing): {FOLDER}', f'model {desc}',
     f'{n_par:,} parameters (+{n_mf} for the mean-field aligners, +{n_mix} for the mixture\'s); {THREADS} threads; '
     f'float32; R = {R} features per head (mf) and per term (mfmix, {MTERMS} terms, projection {PROJ}); '
     f'{len(heads)} heads; variants {VARS}' + ('; SMOKE RUN: plumbing only' if SMOKE else '')]
if CHECK:
    L.append(f'dense in training: memory-bounded recompute, query rows in chunks of {TCHUNK} (check against plain '
             f'autograd: force {CHECK[0]:.2e}, gradients {CHECK[1]:.2e}); at inference chunks of {CHUNK}')
L += ['',
     f'training step (forward with targets + backward), batch {NB} x {TT}, {NBLK} blocks in rotated order; '
     'median seconds; speedup = routed time / variant time, median over blocks [bootstrap 95%]']
for k in VARS:
    sp = res['train']['speedup_vs_routed'][k]
    L.append(f'  {k:9s} {res["train"]["median_s"][k]:7.3f} s   speedup {sp[0]:.2f} [{sp[1]:.2f}, {sp[2]:.2f}]   '
             f'warm-up loss {losses[k]:.4f}')
for k, mo in res['train']['over_none'].items():
    if k != 'none':
        L.append(f'  {k} / none: {mo[0]:.3f} [{mo[1]:.3f}, {mo[2]:.3f}]')
L += ['', 'inference, one sequence per forward (routed under enable_grad, as evaluate() runs it; the rest under no_grad); '
      'median seconds, tokens per second, speedup against routed']
for Tn, r_ in INF.items():
    L.append(f'  T = {Tn}: ' + '; '.join(f'{k} {r_["median_s"][k]:.3f} s ({r_["tokens_per_s"][k]:.0f} tok/s, '
                                         f'x{r_["speedup_vs_routed"][k][0]:.2f})' for k in VARS))
L += ['', f'time {time.time() - t0:.0f} s; peak resident memory {rss_gb():.1f} GB']
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'kernel_mean_field_timing_{stem}.txt').write_text('\n'.join(L) + '\n')
(OUT / f'kernel_mean_field_timing_{stem}.json').write_text(json.dumps(res, indent=1, default=str))
print('\n'.join(L))
