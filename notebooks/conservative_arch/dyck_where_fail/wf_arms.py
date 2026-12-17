"""
The arms of the test of where the v0 models fail on Dyck (note section 3): the Gen 1 Dyck arms, plus two with
the damping swapped.

Note: companion_notes/expressivity/Where_the_v0_Models_Fail_on_Dyck.md

  sarfg_g030   the SARF-faithful SPLM with the context trained (dyck_gen1 arm sarfg), with the damping fixed at
               0.30 instead of learned from 1.0. The mass stays learned, as in sarfg.
  r6h1g_g100   R6.h.1 with the context trained (dyck_gen1 arm r6h1g), with the damping fixed at 1.0 instead of
               0.30.

Everything else is the parent arm's: the same classes, widths and initial weights at the same seed (the damping
is a constant in both parents' initialisation, so the random draws do not change).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn

HERE = Path(__file__).resolve().parent
GEN1 = HERE.parent / 'dyck_gen1'
sys.path.insert(0, str(GEN1))
import arms as gen1                                                              # noqa: E402
from arms import (SPLMSARFConfig, SPLMSARFMassLNMultiXiConfig, TrainedContextSARF,  # noqa: E402
                  TrainedContextMultiXi, VOCAB, MAX_LEN, D, L_STEPS, SPLM_HIDDEN, HORIZON, _r6_common)

NEW_ARMS = {'sarfg_g030': 'sarfg', 'r6h1g_g100': 'r6h1g'}     # new arm: parent arm
SARF_FIXED_GAMMA, R6_SWAP_GAMMA = 0.30, 1.0
ARMS = gen1.ARMS + list(NEW_ARMS)
SPLM_ARMS = gen1.SPLM_ARMS | set(NEW_ARMS)


def build(arm: str, logfreq_path: Path) -> nn.Module:
    if arm == 'sarfg_g030':
        cfg = SPLMSARFConfig(vocab_size=VOCAB, d=D, max_len=MAX_LEN, v_hidden=SPLM_HIDDEN, v_depth=2, L=L_STEPS,
                             causal_force=True, init_gamma=SARF_FIXED_GAMMA)
        model = TrainedContextSARF(cfg)
        model.raw_gamma.requires_grad_(False)          # damping fixed; the mass stays learned
        return model
    if arm == 'r6h1g_g100':
        common = _r6_common(logfreq_path)
        common['fixed_gamma'] = R6_SWAP_GAMMA
        cfg = SPLMSARFMassLNMultiXiConfig(**common, xi_channels=4, xi_learnable=True,
                                          xi_alpha_init_mode='log_spaced', xi_tau_max=HORIZON)
        return TrainedContextMultiXi(cfg)
    return gen1.build(arm, logfreq_path)


n_params = gen1.n_params
write_logfreq = gen1.write_logfreq
