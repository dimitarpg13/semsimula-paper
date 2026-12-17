"""
Train one arm of stage C1 (note section 7.1) with the Gen 1 Dyck training script unchanged (dyck_gen1/train_arm.py:
same optimiser, schedule, batch of 64 strings, validation and evaluation), on the C1 strings (c1_data.py) and the C1
arms (c1_arms.py: 130 learned positions, R6.h.1 horizon 128).

    python3 train_c1.py --arm r6h1g --seed 0 --lr 3e-3 --steps 4000 --phase main

In the main phase the saved per-position correctness covers the C1 test ('test') and the Gen 1 deep test ('deep').
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'dyck_gen1'))
import c1_arms                       # noqa: E402  (sets the C1 constants before any model is built)
import train_arm                     # noqa: E402
from c1_data import make_splits_c1   # noqa: E402

train_arm.build = c1_arms.build
train_arm.SPLM_ARMS = c1_arms.SPLM_ARMS
train_arm.n_params = c1_arms.n_params
train_arm.make_splits = make_splits_c1

if __name__ == '__main__':
    if '--out' not in sys.argv:
        sys.argv += ['--out', str(HERE / 'results_c1')]
    train_arm.main()
