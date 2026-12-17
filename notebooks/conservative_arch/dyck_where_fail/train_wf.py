"""
Train one arm of the test of where the v0 models fail (note section 4.2) with the Gen 1 Dyck training script
unchanged (dyck_gen1/train_arm.py: same data, optimiser, schedule, validation and evaluation), extended to the
arms of wf_arms.py.

    python3 train_wf.py --arm sarfg_g030 --seed 0 --lr 3e-3 --steps 4000 --phase main --out results
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'dyck_gen1'))
import train_arm                     # noqa: E402
import wf_arms                       # noqa: E402

train_arm.build = wf_arms.build
train_arm.SPLM_ARMS = wf_arms.SPLM_ARMS
train_arm.n_params = wf_arms.n_params

if __name__ == '__main__':
    if '--out' not in sys.argv:                      # never write into the Gen 1 test's results by default
        sys.argv += ['--out', str(HERE / 'results')]
    train_arm.main()
