"""Why causality test 1 can move earlier logits by one float step on a PMX model (2026-11-29, PMX-K16-NP).
    python3 causality_svd_fallback_probe.py OUT_DIR FOLDER <causality_check_checkpoint.py's options>
  e.g. ... OUT semsimula_..._nophi_xilive_pm16_pmx16_sr2_..._noattn False default live none default pm16 sr2 nophi pmx16
Replays test 1's draws at the cut p = 31 (same windows, same generator) and logs every torch.linalg.svd call of the
forward pass. cfc_baoab._psd_eig_desc diagonalises all tokens' well matrices in ONE batched SVD and, if any one of them
fails to converge, redoes the whole batch with eigh: a matrix after the cut can then move every token's result by
rounding, position 0 included. Prints, for the base window and each draw: whether the logits at <= p moved, the SVD
calls and any failure with its batch element (element // T = sequence, element % T = position).
Note: companion_notes/productization/Stage3f_PMX_K16_Without_Pair_Force.md, §7.4."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import torch
import causality_check_checkpoint as C

torch.manual_seed(0)
model, tag, _ = C.build(C.RC, C.FOLDER, C.VP, C.XI, C.MECH, C.RG)
model.eval()
LOG, _svd = [], torch.linalg.svd


def svd_logged(A, *a, **k):
    try:
        out = _svd(A, *a, **k)
        LOG.append(('ok', tuple(A.shape), ''))
        return out
    except RuntimeError as e:
        LOG.append(('FAIL', tuple(A.shape), str(e)[:120]))
        raise


torch.linalg.svd = svd_logged
V = model.cfg.vocab_size
val = np.load(C.G.VAL)
rng = np.random.default_rng(20261002)
starts = rng.integers(0, len(val) - 513, size=3)
x = torch.from_numpy(np.stack([val[s:s + 512] for s in starts]).astype(np.int64))
LOG.clear()
base = C.logits_of(model, x)
print(f'base: {len(LOG)} svd calls, failures {[l for l in LOG if l[0] == "FAIL"]}')
g = torch.Generator().manual_seed(1)
p = 31
for draw in range(3):
    xc = x.clone()
    xc[:, p + 1:] = torch.randint(0, V, xc[:, p + 1:].shape, generator=g)
    LOG.clear()
    lo = C.logits_of(model, xc)
    d = (lo[:, :p + 1] - base[:, :p + 1]).abs()
    print(f'draw {draw}: logits at <= {p}: max |d| {d.max().item():.3e}, moved at {int((d.amax(2) > 0).sum())} of '
          f'{d.shape[0] * d.shape[1]} (sequence, position) pairs; {len(LOG)} svd calls, '
          f'failures {[l for l in LOG if l[0] == "FAIL"]}')
