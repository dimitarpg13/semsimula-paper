#!/usr/bin/env python3
"""Test KM-T of the kernel mean-field pair force: what does it save on a CPU, in training and at inference?
(2026-12-18; companion_notes/mean_field/Kernel_Mean_Field_Pair_Force.md, calls KT1-KT3.)

    python3 kernel_mean_field_timing.py OUT FOLDER [ckpt=<file>] [val=<tokens.npy>] [threads=8] [name=<stem>] [R=64]
                                        [train_batch=2] [train_T=512] [train_blocks=6] [lengths=512,2048] [reps=4]
                                        [rss_gb=40] [smoke=1]

Four variants of one trained model's pair force, everything else in the step unchanged:
  routed     the trained routed (top-16) force by autograd, as the ladder notebook trains it and as its evaluate() runs
             it (VPHI_ANALYTIC_FORCE = False; under enable_grad at inference);
  routed_cf  the same force in closed form (VPHI_ANALYTIC_FORCE = True; under no_grad at inference);
  mf         the kernel mean-field force with R random Fourier features per head (kernel_mean_field.py), in closed form,
             its bilinear aligner A a trainable parameter and the heads' own W_theta and W_l (under no_grad at
             inference);
  none       no pair force.
Timing only: the mean-field surrogate is not fitted (A small and random, one bandwidth 1, 1/r -> 1), so its losses mean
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
VARS = ['routed', 'routed_cf', 'mf', 'none']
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
orig_pf = m._pair_force_analytic
st = {'v': 'routed'}


def pf(h_in, layer_idx, *a, **k):
    if st['v'] == 'none':
        return torch.zeros_like(h_in)
    if st['v'] == 'mf':
        s = m.per_layer_scale(int(layer_idx)); s = 1.0 if s is None else s
        return KMF.mf_force(SUR, h_in, KMF.source_moments(SUR, h_in.detach()), s)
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
    for k in SUR:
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
    return [VARS[i % 4:] + VARS[:i % 4] for i in range(n)]


bs = np.random.default_rng(1)
def ci(x):
    if len(x) < 2:
        return [float('nan'), float('nan')]
    mm = [np.median(x[bs.integers(0, len(x), len(x))]) for _ in range(2000)]
    return [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]


res = {'folder': FOLDER, 'model': desc, 'threads': THREADS, 'R': R, 'mf_extra_parameters': n_mf, 'smoke': SMOKE}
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
                'mf_over_none': [float(np.median(TS['mf'] / TS['none']))] + ci(TS['mf'] / TS['none'])}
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
     f'{n_par:,} parameters (+{n_mf} for the mean-field aligners); {THREADS} threads; float32; R = {R} features per head, '
     f'{len(heads)} heads' + ('; SMOKE RUN: plumbing only' if SMOKE else ''), '',
     f'training step (forward with targets + backward), batch {NB} x {TT}, {NBLK} blocks in rotated order; '
     'median seconds; speedup = routed time / variant time, median over blocks [bootstrap 95%]']
for k in VARS:
    sp = res['train']['speedup_vs_routed'][k]
    L.append(f'  {k:9s} {res["train"]["median_s"][k]:7.3f} s   speedup {sp[0]:.2f} [{sp[1]:.2f}, {sp[2]:.2f}]   '
             f'warm-up loss {losses[k]:.4f}')
mo = res['train']['mf_over_none']
L.append(f'  mf / none: {mo[0]:.3f} [{mo[1]:.3f}, {mo[2]:.3f}]')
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
