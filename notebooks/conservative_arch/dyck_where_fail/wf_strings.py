"""
The extrapolation strings of the test of where the v0 models fail on Dyck (note section 4.1, stage A2).

Note: companion_notes/expressivity/Where_the_v0_Models_Fail_on_Dyck.md

For each maximum depth D, strings of exactly 64 brackets whose deepest nesting is exactly D, drawn uniformly
from all such bracket shapes, with the type of every opening bracket drawn uniformly and independently (as in
training). Fixing the length at 64, the longest training length, keeps the position range the same at every D,
so only the depth changes; the learned positions (66) cover it, so no model needs retraining.

Uniform sampling of the shape: a shape is a path of 64 steps, up (open) or down (close), from height 0 back to
height 0, never below 0. N(i, h, r) counts the ways to finish such a path from step i at height h, staying at or
below D, where r records whether height D has been reached; the path is drawn step by step with probabilities
proportional to these counts, which gives every shape with maximum exactly D the same probability.
"""
from __future__ import annotations

import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEN1 = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(GEN1))
from dyck_tasks import DYCK_CFG, N_TYPES   # noqa: E402

N_BRACKETS = 64
A2_DEPTHS = list(range(5, 33))           # 5 to 12: inside the training range (control); 13 to 32: beyond it
A2_PER_DEPTH = 200


@lru_cache(maxsize=None)                 # one table per (length, depth), shared by every string
def _counter(n_steps: int, D: int):
    @lru_cache(maxsize=None)
    def N(i: int, h: int, r: bool) -> int:
        if h < 0 or h > D or h > n_steps - i:
            return 0
        if i == n_steps:
            return int(h == 0 and r)
        return N(i + 1, h + 1, r or h + 1 == D) + N(i + 1, h - 1, r)
    return N


def sample_shape(D: int, rng: random.Random, n_steps: int = N_BRACKETS) -> list[int]:
    """A uniformly drawn path (+1 open, -1 close) of n_steps steps with maximum height exactly D."""
    N = _counter(n_steps, D)
    if N(0, 0, D == 0) == 0:
        raise ValueError(f'no path of {n_steps} steps reaches height {D}')
    steps, h, r = [], 0, False
    for i in range(n_steps):
        up = N(i + 1, h + 1, r or h + 1 == D)
        down = N(i + 1, h - 1, r)
        if rng.randrange(up + down) < up:
            steps.append(1); h += 1; r = r or h == D
        else:
            steps.append(-1); h -= 1
    assert h == 0 and r
    return steps


def make_string(D: int, rng: random.Random) -> list[int]:
    """BOS + 64 bracket tokens with maximum depth exactly D."""
    toks, stack = [DYCK_CFG.bos_id], []
    for s in sample_shape(D, rng):
        if s == 1:
            t = rng.randrange(N_TYPES)
            stack.append(t)
            toks.append(DYCK_CFG.open_id(t))
        else:
            toks.append(DYCK_CFG.close_id(stack.pop()))
    return toks


def make_a2(depths=A2_DEPTHS, per_depth=A2_PER_DEPTH):
    """x (N, 65): BOS + 64 brackets; y (N, 65): the next tokens, ending with EOS; dmax (N,) the maximum depth."""
    xs, dmax = [], []
    for D in depths:
        rng = random.Random(5000 + D)
        for _ in range(per_depth):
            xs.append(make_string(D, rng)); dmax.append(D)
    x = np.array(xs, dtype=np.int64)
    y = np.concatenate([x[:, 1:], np.full((len(x), 1), DYCK_CFG.eos_id, np.int64)], axis=1)
    return x, y, np.array(dmax, np.int64)


if __name__ == '__main__':
    x, y, dm = make_a2()
    print(x.shape, np.bincount(dm)[5:])
