"""
Train one arm of stage C2 (note section 7.2) at one width, with the Gen 1 Dyck training script unchanged
(dyck_gen1/train_arm.py: same optimiser, schedule, batch of 64 strings, validation and evaluation), on the C1 strings
(c1_data.py) and the C2 arms (c2_arms.py).

    python3 train_c2.py --width 8 --arm r6h1g --seed 0 --lr 1e-2 --steps 4000 --phase main

Output in results_c2/w<width>/<phase>/. In the main phase the saved per-position correctness covers the C1 test
('test') and the Gen 1 deep test ('deep').
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'dyck_gen1'))

if '--width' not in sys.argv:
    sys.exit('train_c2.py needs --width')
_i = sys.argv.index('--width')
WIDTH = int(sys.argv[_i + 1])
del sys.argv[_i:_i + 2]

import c2_arms                       # noqa: E402
c2_arms.set_width(WIDTH)
import train_arm                     # noqa: E402
from c1_data import make_splits_c1   # noqa: E402

train_arm.build = c2_arms.build
train_arm.SPLM_ARMS = c2_arms.SPLM_ARMS
train_arm.n_params = c2_arms.n_params
train_arm.make_splits = make_splits_c1

if __name__ == '__main__':
    if '--out' not in sys.argv:
        sys.argv += ['--out', str(HERE / 'results_c2' / f'w{WIDTH}')]
    train_arm.main()
