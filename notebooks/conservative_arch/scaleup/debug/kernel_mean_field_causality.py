"""End-to-end causality check for test KM-A of the kernel mean-field pair force.

    python3 kernel_mean_field_causality.py OUT FOLDER [ckpt=<file>] [val=<tokens.npy>] [threads=8] [windows=4]

Builds the model exactly as kernel_mean_field_probe.py does, substitutes each field force (kernel, gauss is skipped:
it needs the fits; rff with fresh random features) for the trained pair force in every layer, and compares the
per-token losses of each window with those of the same window whose tokens from position 300 on are replaced by
random tokens. Positions 0-298 predict tokens that are unchanged, so a causal model gives identical losses there.
The trained routed force is checked the same way. No reading of KM-A is computed here.
"""
import sys
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
NW = int(OPTS.get('windows', 4))
src = (DBG / 'kernel_mean_field_probe.py').read_text()
src = src[:src.index('# ---- the base pass')]
sys.argv = [str(DBG / 'kernel_mean_field_probe.py'), sys.argv[1], sys.argv[2], 'smoke=1'] + \
    [f'{k}={v}' for k, v in OPTS.items() if k in ('ckpt', 'val', 'threads')]
G = {'__name__': 'kmf_causality', '__file__': str(DBG / 'kernel_mean_field_probe.py')}
exec(compile(src, str(DBG / 'kernel_mean_field_probe.py'), 'exec'), G)
KMF, st, ce_of, s_layer, heads = G['KMF'], G['st'], G['ce_of'], G['s_layer'], G['heads']
X, Y, T = G['X'], G['Y'], G['T']

rng = np.random.default_rng(7)
X2, Y2 = X[:NW].copy(), Y[:NW].copy()
X2[:, 300:] = rng.integers(0, int(X.max()) + 1, size=X2[:, 300:].shape)
Y2[:, 299:] = rng.integers(0, int(X.max()) + 1, size=Y2[:, 299:].shape)
KERNEL = KMF.trained_dense(heads)


def kernel_force(h_in, l):
    h = h_in.detach()
    return 16.0 * torch.cat([KMF.dense_force(KERNEL, h[i:i + 1], s_layer(l)) for i in range(len(h))])


def rff_force(R):
    sur = {}

    def f(h_in, l):
        if l not in sur:
            sur[l] = [KMF.KMFHead(hd, torch.eye(17), 0.05, 0.05, R, seed=11 + j) for j, hd in enumerate(heads)]
        h = h_in.detach()
        return 16.0 * KMF.mf_force(sur[l], h, KMF.source_moments(sur[l], h), s_layer(l))
    return f


rows = []
for name, mode, fn in [('routed (trained)', 'base', None), ('kernel', 'field', kernel_force),
                       ('rff64', 'field', rff_force(64))]:
    st['mode'] = mode; st['field'] = fn
    a = ce_of(X[:NW], Y[:NW]).numpy(); b = ce_of(X2, Y2).numpy()
    rows.append(f'{name:17s} max |d loss| at positions 0-298: {np.abs(a[:, :299] - b[:, :299]).max():.2e}; '
                f'at 300-511: {np.abs(a[:, 300:] - b[:, 300:]).max():.2e} (expected large)')
    print(rows[-1], flush=True)
st['mode'] = 'base'
out = Path(G['OUT']) / f"kernel_mean_field_causality_{OPTS.get('name', 'model')}.txt"
out.write_text('End-to-end causality of the substituted model, KM-A (tokens from 300 on replaced at random):\n'
               + '\n'.join(rows) + '\n')
print('wrote', out)
