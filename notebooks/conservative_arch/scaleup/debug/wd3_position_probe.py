#!/usr/bin/env python3
"""WD3: how well the state at each layer knows its position (2026-11-30, L8-PMX-K16-NP, note §8.3).

    THREADS=6 python3 wd3_position_probe.py OUT_DIR FOLDER [ckpt=<file>]

FOLDER is an OpenWebText ladder run folder in ~/Downloads, rebuilt from its tag (code_arm.build, code_val=False).
Best checkpoint, inference only, on the 16 validation windows of the mechanism ablations: 4 batches x 4 x 512
tokens, batch seed 20261009. At the input of layer 0 and the output of every layer, a ridge regression from the
state h (d = 384) to log(1 + t), t the position in the window, is fitted on three batches and scored by R^2 on the
fourth, each batch held out in turn. The ridge penalty is chosen from a grid by the same leave-one-batch-out split
inside the three fitting batches. The states are centred and scaled with the fitting batches' statistics.

Why: the Poisson-mode wells carry position (swapping their occupations between sequences costs 0.00% at two
layers), so if depth supplies what the wells add, the layers of a model without wells should know the position
about as well as the wells arm's do.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(sys.argv[1]); FOLDER = sys.argv[2]
CKPT = next((a[5:] for a in sys.argv[3:] if a.startswith('ckpt=')), None)
sys.argv = [sys.argv[0], str(OUT / 'harness')]
sys.path.insert(0, str(Path(__file__).parent))
torch.set_num_threads(int(os.environ.get('THREADS', '6')))
import code_arm

model, g, CKPT = code_arm.build(FOLDER, OUT, CKPT, code_val=False)
model.to('cpu'); model.eval(); model.cfg.use_layer_checkpoint = False
NL = int(model.cfg.n_layer) if hasattr(model.cfg, 'n_layer') else None

H = {}                                    # layer -> list of (B, T, d) states; -1 is the input of layer 0
orig_core = model._layer_step_langevin_core
def core(h, *a, **k):
    l = a[4]
    if l == 0:
        H.setdefault(-1, []).append(h.detach().float().clone())
    out = orig_core(h, *a, **k)
    H.setdefault(l, []).append(out[0].detach().float().clone())
    return out
model._layer_step_langevin_core = core

rng = np.random.default_rng(20261009)
NB = 4
for _ in range(NB):
    x, _y = g['get_batch'](g['val_ids'], 4, 512, rng)
    with torch.enable_grad():
        model(torch.from_numpy(x))
layers = sorted(H)
assert all(len(H[l]) == NB for l in layers), {l: len(H[l]) for l in layers}

T = 512
y_b = np.tile(np.log1p(np.arange(T, dtype=np.float64)), 4)          # one batch: 4 sequences x 512 positions
LAMS = 10.0 ** np.arange(-2, 5)

def fit_score(Xf, yf, Xt, yt, lam):
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-8
    A, B = (Xf - mu) / sd, (Xt - mu) / sd
    ym = yf.mean()
    w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (yf - ym))
    p = B @ w + ym
    return 1.0 - ((yt - p) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()

def r2(l):
    Xb = [H[l][i].reshape(-1, H[l][i].shape[-1]).numpy().astype(np.float64) for i in range(NB)]
    scores = []
    for test in range(NB):
        fit = [i for i in range(NB) if i != test]
        inner = [np.mean([fit_score(np.concatenate([Xb[j] for j in fit if j != v]), np.tile(y_b, len(fit) - 1),
                                    Xb[v], y_b, lam) for v in fit]) for lam in LAMS]
        lam = LAMS[int(np.argmax(inner))]
        scores.append(fit_score(np.concatenate([Xb[j] for j in fit]), np.tile(y_b, len(fit)), Xb[test], y_b, lam))
    return np.mean(scores), np.std(scores, ddof=1)

print(f'WD3 POSITION PROBE: {FOLDER.split("xilive_")[1].split("_ob_")[0]}  ({CKPT}; {NB} x 4 x 512 tokens, '
      f'batch seed 20261009; target log(1 + t))', flush=True)
for l in layers:
    m, s = r2(l)
    name = 'input of layer 0' if l == -1 else f'output of layer {l}'
    print(f'   {name:18s}  R^2 {m:.4f}  (spread over the held-out batches {s:.4f})', flush=True)
