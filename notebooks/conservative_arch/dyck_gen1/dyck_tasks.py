"""
Dyck-2 data, stack annotations, metrics and the counts-only ceiling for the Gen 1 Dyck test.

Note: companion_notes/expressivity/The_Dyck_Test_of_the_Gen1_SPLM.md

Strings come from the generator of `parf/dyck_data.py` (random walk with a stack; the type of every opening
bracket is drawn uniformly and independently of everything else). Token ids for two bracket types:
PAD 0, BOS 1, EOS 2, '(' 3, ')' 4, '[' 5, ']' 6. Row x = BOS + brackets, row y = brackets + EOS.

For each input position i (the token x[i], after which the model predicts x[i+1]):
  depth  d_i  : number of unclosed opening brackets after reading x[0..i]
  top    tau_i: the type of the most recent unclosed opening bracket (defined when d_i >= 1)
  lag    lam_i: i minus the position of that opening bracket
  counts      : how many of each of the four bracket tokens x[1..i] holds
  back        : when x[i] is a closing bracket, i minus the position just before the opening bracket it
                closes; that position has the same depth and the same top as i, and every position between
                is deeper (the distance a cell that copies the top from the latest position at its depth spans)

Measured positions ("memory positions"): x[i] is a closing bracket and d_i >= 1. There the top is an older
opening bracket, at lag >= 2, so the model must remember it. When x[i] is an opening bracket the top is
x[i] itself (lag 0); those positions are reported separately as a sanity check.

Top accuracy: the argmax of the model's logits over the n closing-bracket tokens is the closing bracket of
the top. Whatever comes next, a closing bracket other than that one never follows, so the right answer
among the closing brackets is fixed by the prefix at every position with d_i >= 1.
"""
from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'parf'))
from dyck_data import DyckConfig, generate_dyck_dataset, generate_depth_controlled_dataset  # noqa: E402

N_TYPES = 2
DYCK_CFG = DyckConfig(n_types=N_TYPES, max_depth=12, min_length=8, max_length=64, p_open=0.55)
VOCAB = DYCK_CFG.vocab_size                       # 7
MAX_LEN = DYCK_CFG.max_length + 2                 # 66: BOS + 64 brackets + EOS
CLOSE_IDS = [DYCK_CFG.close_id(j) for j in range(N_TYPES)]
LAG_BINS = [(2, 3), (4, 7), (8, 15), (16, 31), (32, 64)]
DEPTH_BINS = [(1, 1), (2, 2), (3, 4), (5, 6), (7, 9), (10, 12)]


def make_splits(n_train=50_000, n_val=2_000, n_test=2_000, n_deep=2_000):
    """Fixed seeds: train 0, val 1000, iid test 3000, deep test 2000 (depth 5 to 12, as in the F2 runs)."""
    xtr, ytr = generate_dyck_dataset(DYCK_CFG, n_train, seed=0)
    xva, yva = generate_dyck_dataset(DYCK_CFG, n_val, seed=1000)
    xte, yte = generate_dyck_dataset(DYCK_CFG, n_test, seed=3000)
    xdp, ydp, _ = generate_depth_controlled_dataset(DYCK_CFG, n_deep, min_depth=5, max_depth=12, seed=2000)
    return dict(train=(xtr, ytr), val=(xva, yva), test=(xte, yte), deep=(xdp, ydp))


def annotate(x: np.ndarray) -> dict:
    """Per-position stack annotations for a padded batch x (N, T)."""
    N, T = x.shape
    depth = np.zeros((N, T), np.int64)
    top = np.full((N, T), -1, np.int64)
    lag = np.full((N, T), -1, np.int64)
    kind = np.zeros((N, T), np.int64)             # 0 other, 1 open, 2 close
    back = np.full((N, T), -1, np.int64)
    counts = np.zeros((N, T, 2 * N_TYPES), np.int64)
    for r in range(N):
        stack = []                                # (type, position)
        c = np.zeros(2 * N_TYPES, np.int64)
        for i in range(T):
            t = int(x[r, i])
            if DYCK_CFG.is_open(t):
                stack.append((DYCK_CFG.bracket_type_of(t), i)); kind[r, i] = 1
                c[t - 3] += 1
            elif DYCK_CFG.is_close(t):
                _, p_open = stack.pop(); kind[r, i] = 2
                back[r, i] = i - (p_open - 1)
                c[t - 3] += 1
            depth[r, i] = len(stack)
            counts[r, i] = c
            if stack:
                top[r, i] = stack[-1][0]
                lag[r, i] = i - stack[-1][1]
    memory = (kind == 2) & (depth >= 1)
    trivial = (kind == 1)
    return dict(depth=depth, top=top, lag=lag, back=back, kind=kind, counts=counts, memory=memory,
                trivial=trivial, x=x)


def top_correct(logits: np.ndarray, ann: dict) -> np.ndarray:
    """(N, T) bool: argmax over the closing-bracket logits names the top's closing bracket."""
    pick = np.argmax(logits[..., CLOSE_IDS], axis=-1)          # index j of the chosen closing bracket
    return pick == ann['top']


def bag_bound_analytic(d: int) -> float:
    """Best expected top accuracy of a predictor that sees only the bracket counts (and the current token),
    at a memory position of depth d: the stack holds C items of type 0 and d - C of type 1, C ~ Bin(d, 1/2),
    and given the counts every order of them is equally likely, so the best guess is right max(C, d-C)/d."""
    return sum(comb(d, c) * max(c, d - c) / d for c in range(d + 1)) / 2 ** d


def bag_bound_positions(ann: dict) -> np.ndarray:
    """(N, T) float: at each position, the expected top accuracy of the best predictor that sees only the
    current token and the bracket counts. With c_j = (opening brackets of type j) - (closing brackets of
    type j) items of type j on the stack, every order of the stack items is equally likely given the counts
    (each opening bracket's type is drawn independently), so the best guess, the more frequent type, is right
    with probability max(c_0, c_1) / d. Averaged over a set of positions this is the exact ceiling of any
    counts-only model on that set, up to the randomness of the orders: on the deep test the realised accuracy of the
    best guess differs from this expectation by 0.001 overall, but by 0.022 in the smallest depth bin (10 to 12)."""
    c = ann['counts']
    held = np.stack([c[..., 2 * j] - c[..., 2 * j + 1] for j in range(N_TYPES)], axis=-1)
    d = np.maximum(ann['depth'], 1)
    return held.max(axis=-1) / d


def summarise(correct: np.ndarray, ann: dict, mask: np.ndarray) -> dict:
    """Overall, per depth bin, per lag bin and per (depth bin, lag bin) accuracy on the masked positions."""
    out = dict(n=int(mask.sum()), acc=float(np.asarray(correct, float)[mask].mean()) if mask.any() else float('nan'))
    d, l = ann['depth'], ann['lag']
    out['by_depth'] = {}
    for lo, hi in DEPTH_BINS:
        m = mask & (d >= lo) & (d <= hi)
        out['by_depth'][f'{lo}-{hi}'] = (int(m.sum()), float(np.asarray(correct, float)[m].mean()) if m.any() else None)
    out['by_lag'] = {}
    for lo, hi in LAG_BINS:
        m = mask & (l >= lo) & (l <= hi)
        out['by_lag'][f'{lo}-{hi}'] = (int(m.sum()), float(np.asarray(correct, float)[m].mean()) if m.any() else None)
    out['by_back'] = {}
    b = ann['back']
    for lo, hi in LAG_BINS:
        m = mask & (b >= lo) & (b <= hi)
        out['by_back'][f'{lo}-{hi}'] = (int(m.sum()), float(np.asarray(correct, float)[m].mean()) if m.any() else None)
    out['by_depth_lag'] = {}
    for dlo, dhi in DEPTH_BINS:
        for llo, lhi in LAG_BINS:
            m = mask & (d >= dlo) & (d <= dhi) & (l >= llo) & (l <= lhi)
            if m.sum() >= 1:
                out['by_depth_lag'][f'd{dlo}-{dhi}|l{llo}-{lhi}'] = (int(m.sum()), float(np.asarray(correct, float)[m].mean()))
    return out


if __name__ == '__main__':
    sp = make_splits(n_train=1000)
    for name in ('test', 'deep'):
        x, y = sp[name]
        ann = annotate(x)
        mem = ann['memory']
        bag = bag_bound_positions(ann)
        print(f'== {name}: strings {len(x)}, memory positions {mem.sum()}, opening-bracket positions '
              f'{ann["trivial"].sum()}')
        s = summarise(bag, ann, mem)
        print(f'  counts-only ceiling: {s["acc"]:.4f}')
        for k, (n, a) in s['by_depth'].items():
            lo, hi = map(int, k.split('-'))
            an = np.mean([bag_bound_analytic(dd) for dd in range(lo, hi + 1)])
            print(f'    depth {k:>5}: n {n:6d}  ceiling {a:.4f}  (analytic, flat over the bin: {an:.4f})')
        for k, (n, a) in s['by_lag'].items():
            print(f'    lag {k:>5}: n {n:6d}  ceiling {a:.4f}')
        for k, (n, a) in s['by_back'].items():
            print(f'    back {k:>5}: n {n:6d}  ceiling {a:.4f}')
