"""
The arms of stage C2 (note section 7.2): the C1 arms at a narrower width. Only the width of the memory changes.

  r6h1g  R6.h.1 with the context trained: state width d, so each of its four context channels has width d and the
         potential reads 5 d numbers; the potential's hidden width stays 192. Horizons (1, 5, 25, 128 at
         initialisation), 130 learned positions, damping 0.30 and the log-frequency mass are as in C1.
  lstm   embedding d and 2 d units: its state between positions (h and c) holds 4 d numbers, as many as R6.h.1's four
         context channels.
  gpt    the matched decoder at width d, 2 blocks, 4 heads (2 at d = 8, so that every head keeps 4 numbers).
  sarfg  the single-channel SARF-faithful SPLM with the context trained, reported without calls: state width d, so
         its one context channel has width d and the potential reads 2 d numbers; the potential's hidden width
         stays 256. Trained after the arms the calls are about.

At d = 64 every arm is built exactly as in C1 (check K1 of checks_c2.py), so width 64 is C1 itself.

    import c2_arms; c2_arms.set_width(8); model = c2_arms.build('r6h1g', logfreq_path)
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c1_arms                    # noqa: E402  (sets the C1 constants: 130 positions, horizon 128)

gen1 = c1_arms.gen1
C2_ARMS = ['r6h1g', 'gpt', 'lstm']
EXTRA_ARMS = ['sarfg']
ALL_ARMS = C2_ARMS + EXTRA_ARMS
WIDTHS = [8, 16, 32]
SPLM_ARMS = gen1.SPLM_ARMS
n_params = gen1.n_params
write_logfreq = gen1.write_logfreq


def set_width(d: int) -> None:
    """The width every later build() uses; dyck_gen1/arms.py reads D at call time."""
    gen1.D = int(d)


def width() -> int:
    return int(gen1.D)


def gpt_heads(d: int) -> int:
    return 4 if d >= 16 else 2


def build(arm: str, logfreq_path: Path):
    d = width()
    if arm in ('r6h1g', 'sarfg'):
        return gen1.build(arm, logfreq_path)
    if arm == 'lstm':
        return gen1.LSTMLM(emb=d, hidden=2 * d)
    if arm == 'gpt':
        return gen1.MatchedGPT(gen1.MatchedConfig(vocab_size=gen1.VOCAB, d=d, max_len=gen1.MAX_LEN, n_layer=2,
                                                  n_head=gpt_heads(d)))
    raise ValueError(arm)
