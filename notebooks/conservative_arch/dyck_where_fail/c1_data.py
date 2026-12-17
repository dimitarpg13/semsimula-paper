"""
The strings of stage C1 of the test of where the v0 models fail (note section 7.1): training on deeper, longer strings.

Note: companion_notes/expressivity/Where_the_v0_Models_Fail_on_Dyck.md

Every string: a maximum depth D drawn uniformly from 2 to 32, a length of n brackets drawn uniformly from the even
numbers between max(8, 2D) and 128, and a bracket shape drawn uniformly from all shapes of n brackets whose deepest
nesting is exactly D (wf_strings.sample_shape); the type of every opening bracket uniform and independent. D = 1 is
left out because a string never nested deeper than 1 has no memory position.

  train   50,000 strings, seed 10
  val      2,000 strings, seed 11
  test     200 strings for each D from 2 to 32 (6,200), seed 1200 + D; lengths drawn as in training
  deep     the Gen 1 deep test (2,000 strings of at most 64 brackets, depth 5 to 12), to compare with stages A and B

Row layout as in parf/dyck_data.py: x = BOS + brackets, y = brackets + EOS, x padded with PAD and y with -100, to
129 columns (BOS + 128 brackets). Generated once and cached in results_c1/data.npz.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEN1 = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GEN1))
from dyck_tasks import DYCK_CFG, N_TYPES, generate_depth_controlled_dataset   # noqa: E402
from wf_strings import sample_shape                                            # noqa: E402

C1_MAX_BRACKETS = 128
C1_MAX_LEN = C1_MAX_BRACKETS + 2          # learned positions: BOS + 128 brackets + EOS
C1_DEPTHS = list(range(2, 33))
CACHE = HERE / 'results_c1' / 'data.npz'


def draw_string(D: int, rng: random.Random) -> list[int]:
    """BOS + brackets + EOS, maximum depth exactly D, length drawn as described above."""
    lo = max(8, 2 * D)
    n = 2 * rng.randint(lo // 2, C1_MAX_BRACKETS // 2)
    toks, stack = [DYCK_CFG.bos_id], []
    for s in sample_shape(D, rng, n):
        if s == 1:
            t = rng.randrange(N_TYPES)
            stack.append(t)
            toks.append(DYCK_CFG.open_id(t))
        else:
            toks.append(DYCK_CFG.close_id(stack.pop()))
    return toks + [DYCK_CFG.eos_id]


def to_xy(seqs):
    x = np.full((len(seqs), C1_MAX_BRACKETS + 1), DYCK_CFG.pad_id, np.int64)
    y = np.full((len(seqs), C1_MAX_BRACKETS + 1), -100, np.int64)
    for i, s in enumerate(seqs):
        x[i, :len(s) - 1] = s[:-1]
        y[i, :len(s) - 1] = s[1:]
    return x, y


def sample_set(n, seed):
    rng = random.Random(seed)
    seqs, dm = [], []
    for _ in range(n):
        D = rng.choice(C1_DEPTHS)
        seqs.append(draw_string(D, rng)); dm.append(D)
    return (*to_xy(seqs), np.array(dm, np.int64))


def make_c1():
    """dict of split: (x, y, maximum depth per string); generated once, then read from the cache."""
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: (z[f'{k}_x'], z[f'{k}_y'], z[f'{k}_d']) for k in ('train', 'val', 'test', 'deep')}
    sp = dict(train=sample_set(50_000, 10), val=sample_set(2_000, 11))
    seqs, dm = [], []
    for D in C1_DEPTHS:
        rng = random.Random(1200 + D)
        for _ in range(200):
            seqs.append(draw_string(D, rng)); dm.append(D)
    sp['test'] = (*to_xy(seqs), np.array(dm, np.int64))
    xd, yd, dd = generate_depth_controlled_dataset(DYCK_CFG, 2000, min_depth=5, max_depth=12, seed=2000)
    sp['deep'] = (xd, yd, np.array(dd, np.int64))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **{f'{k}_{c}': v[i] for k, v in sp.items() for i, c in enumerate('xyd')})
    return sp


def make_splits_c1():
    """The splits in the form dyck_gen1/train_arm.py expects: (x, y) for train, val, test, deep."""
    return {k: (v[0], v[1]) for k, v in make_c1().items()}


if __name__ == '__main__':
    import time
    t0 = time.time()
    sp = make_c1()
    for k, (x, y, d) in sp.items():
        print(k, x.shape, 'max depth range', d.min(), d.max(), f'{time.time() - t0:.0f}s')
