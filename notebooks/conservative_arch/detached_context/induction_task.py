"""
The induction task of the transformer cut test (note: companion_notes/expressivity/The_Transformer_Cut_Test.md, §2).

A string is 64 content tokens c_0 .. c_63 drawn from 256, with one segment A of m tokens (m uniform in 8..16)
appearing twice:

  c = filler, A (starting at a), filler, A (starting at b), filler,   with b >= a + m + 1.

A's tokens are distinct and drawn first; every filler token is drawn from the other 256 - m tokens, so inside a
string each token of A occurs exactly at its two copies. The segment length and both starts are random, so the
distance between the copies varies from string to string: no fixed positional offset finds the earlier copy.

Model input  x = [BOS, c_0, ..., c_62]   (64 positions; BOS = 0, content tokens 1..256)
Targets      y = [c_0, ..., c_63]        (y_t is the token after x_t)

Scored positions: the targets c_{b+1} .. c_{b+m-1}, the second copy after its first token. There the token to
predict follows, in the first copy, the token now in the input; nothing else in the string predicts it. Chance
is about 1/(256 - 1). The first token of the second copy (c_b) is not predictable and is not scored.
"""
from __future__ import annotations

import numpy as np

N_CONTENT = 256
VOCAB = N_CONTENT + 1            # BOS = 0
T = 64
M_MIN, M_MAX = 8, 16


def make_batch(rng: np.random.Generator, n: int):
    """x (n, 64) int64, y (n, 64) int64, scored (n, 64) bool, first_copy (n, 64) bool."""
    x = np.zeros((n, T), np.int64)
    y = np.zeros((n, T), np.int64)
    scored = np.zeros((n, T), bool)
    first = np.zeros((n, T), bool)
    for i in range(n):
        m = int(rng.integers(M_MIN, M_MAX + 1))
        a = int(rng.integers(0, T - 2 * m))               # first copy at a .. a+m-1, room left for the second
        b = int(rng.integers(a + m + 1, T - m + 1))       # second copy at b .. b+m-1, at least one token between
        seg = rng.choice(N_CONTENT, size=m, replace=False) + 1
        rest = np.setdiff1d(np.arange(1, N_CONTENT + 1), seg)
        c = rng.choice(rest, size=T, replace=True)
        c[a:a + m] = seg
        c[b:b + m] = seg
        x[i, 0] = 0
        x[i, 1:] = c[:-1]
        y[i] = c
        scored[i, b + 1:b + m] = True
        first[i, a + 1:a + m] = True
    return x, y, scored, first


def make_splits():
    return dict(val=make_batch(np.random.default_rng(1001), 2000),
                test=make_batch(np.random.default_rng(3001), 2000))


if __name__ == '__main__':
    x, y, s, f = make_batch(np.random.default_rng(0), 3)
    print(x[0]); print(y[0]); print(s[0].nonzero()[0])
    # the scored targets equal the target one position after the matching place in the first copy
    for i in range(3):
        for t in s[i].nonzero()[0]:
            prev = x[i, t]                                   # the current input token, inside the second copy
            js = [j for j in range(t) if x[i, j] == prev]    # its earlier occurrences in the input
            assert len(js) == 1 and y[i, js[0]] == y[i, t], (i, t, js)
    print('ok: every scored target follows the unique earlier copy of the current token')
