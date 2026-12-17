"""
The arms of stage C1 (note section 7.1): the Gen 1 Dyck arms, built by dyck_gen1/arms.py unchanged except for the
two constants that follow the string length:

  MAX_LEN  66 -> 130   learned positions for BOS + 128 brackets + EOS (every arm with positions)
  HORIZON  64 -> 128   the longest horizon of R6.h.1's moving averages, set to the longest string as in the Gen 1
                       test (where it was 64 for strings of 64 brackets)

Arms trained: r6h1g, sarfg (scored), gpt and lstm (references). Everything else (width 64, 8 integration steps,
damping, mass, potential widths) is as in the Gen 1 test. The position table adds 64 x 64 = 4,096 parameters to
every arm with positions.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEN1 = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GEN1))
import arms as gen1                       # noqa: E402
from c1_data import C1_MAX_LEN, C1_MAX_BRACKETS   # noqa: E402

gen1.MAX_LEN = C1_MAX_LEN                 # read by build() and _r6_common() at call time
gen1.HORIZON = float(C1_MAX_BRACKETS)

C1_ARMS = ['r6h1g', 'sarfg', 'gpt', 'lstm']
SPLM_ARMS = gen1.SPLM_ARMS
build = gen1.build
n_params = gen1.n_params
write_logfreq = gen1.write_logfreq
