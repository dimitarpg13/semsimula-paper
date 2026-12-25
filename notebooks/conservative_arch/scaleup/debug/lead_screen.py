"""The paired lead of an arm over its reference run, and the screen at step 25,000 (2026-12-23).

For the screened 2B arms of the parity plan: L8-PMX-K16-NP-2B (companion_notes/depth_ladder/
L8_PMX_K16_NP_at_2B_and_4B.md, section 4) and SR2-mix-L8-2B (SR2_mix_L8_at_2B_and_4B.md, section 4), each read
against SR2-NP-L8-2B. The ladder's evaluations draw their batches from the training sampler, so two runs with the
same seed and batch shape are evaluated on the same windows at the same steps, and the comparison is read per
evaluation.

What it computes, from the two runs' training_log.jsonl files (the lines that carry 'val_loss'):

  lead       lambda(s) = loss_ref(s) - loss_arm(s) = ln P_ref(s) - ln P_arm(s), at every step both runs evaluated;
             positive when the arm is ahead
  windows    for each window [a, b] (both ends included): the number of evaluations, the mean lead and its spread
             (the population standard deviation, numpy's default)
  screen     Lambda = the mean lead over the eleven evaluations at steps 20,000, 20,500, ..., 25,000, with its
             standard error (sample standard deviation over the square root of eleven); the rule is
             Lambda >= factor * g*, with factor 1 for the wells and 2 for the mixture, and g* the gap
             ln(S_ref / (1.03 S_FF)) of the plan (0.0145 nats from SR2-NP-L8-2B's and FF14-2B's settled 38.90 and 37.22)
  settled    if both runs reached the same last step: ln of the ratio of their settled perplexities (the mean of the
             last three evaluations' perplexities, as on every rung of the ladder)

Usage:
  python3 lead_screen.py REF_LOG ARM_LOG [--windows a-b,a-b,...] [--factor 1] [--gstar 0.0145]

Either log may be a run's training_log.jsonl or its console log (the '>>> EVAL step ...' lines, rounded to four
decimals). On a VM whose Drive is mounted with rclone the training log can lose records (L8-PMX-K16-NP-2B's lacks the
evaluations at steps 11,000, 15,000, 20,000, 25,000 and 30,000); the console log, on the VM's own disk, has them all.

Checked on 2026-12-23: with the windows of the wells note's section 3, on SR2-NP-L8 and L8-PMX-K16-NP at 0.53B
tokens, it reproduces that table's thirteen rows (mean and spread); on SR2-NP and SR2-mix at two layers, the means
of the mixture note's section 3. Checked on 2026-12-25: L8-PMX-K16-NP-2B's console log gives its 61 evaluations to step
30,500 and the screen value -0.01483 nats; its training log, with 9 of the 11 screen evaluations, -0.01500.
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

SCREEN_STEPS = list(range(20_000, 25_001, 500))
# the settled perplexities of SR2-NP-L8-2B and FF14-2B (the mean of their last three evaluations), unrounded
S_REF, S_FF = 38.900211, 37.222004


EVAL_LINE = re.compile(r'>>> EVAL step ([\d,]+)\s+val_loss=([0-9.]+)')


def val_losses(path):
    """A run's evaluations, by step: from its training_log.jsonl (the lines with "val_loss") or from its console log
    (the lines '>>> EVAL step 25,000  val_loss=4.0715 ...', rounded to four decimals)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        m = EVAL_LINE.search(line)
        if m:
            out[int(m.group(1).replace(',', ''))] = float(m.group(2))
            continue
        if '"val_loss"' not in line:
            continue
        d = json.loads(line)
        out[int(d['step'])] = float(d['val_loss'])   # a resumed run may repeat a step: the later line wins
    return out


def settled(losses):
    last = sorted(losses)[-3:]
    return float(np.mean([math.exp(losses[s]) for s in last])), last


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('ref_log')
    ap.add_argument('arm_log')
    ap.add_argument('--windows', default='')
    ap.add_argument('--factor', type=float, default=1.0)
    ap.add_argument('--gstar', type=float, default=math.log(S_REF / (1.03 * S_FF)))
    a = ap.parse_args()

    ref, arm = val_losses(a.ref_log), val_losses(a.arm_log)
    lam = {s: ref[s] - arm[s] for s in sorted(ref) if s in arm}
    print(f'reference: {len(ref)} evaluations to step {max(ref):,}   arm: {len(arm)} to step {max(arm):,}   '
          f'shared: {len(lam)}')

    if a.windows:
        print('\nsteps              n   mean lead (nats)   spread (nats)')
        for w in a.windows.split(','):
            lo, hi = (int(x) for x in w.split('-'))
            v = np.array([lam[s] for s in lam if lo <= s <= hi])
            if len(v) == 0:
                print(f'{lo:>7,} to {hi:>7,}   0')
                continue
            print(f'{lo:>7,} to {hi:>7,}  {len(v):2d}   {v.mean():+.4f}            {v.std():.4f}')

    have = [s for s in SCREEN_STEPS if s in lam]
    print(f'\nscreen window, steps 20,000 to 25,000: {len(have)} of {len(SCREEN_STEPS)} evaluations shared')
    if have:
        v = np.array([lam[s] for s in have])
        se = v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float('nan')
        thr = a.factor * a.gstar
        print('   ' + '  '.join(f'{s / 1000:g}k {lam[s]:+.4f}' for s in have))
        print(f'   Lambda = {v.mean():+.5f} nats (standard error {se:.4f}); threshold {a.factor:g} x g* = {thr:.5f}')
        if len(have) == len(SCREEN_STEPS):
            verdict = 'PASS: continue to step 130,000' if v.mean() >= thr else 'STOP after step 25,000'
            print(f'   rule: {verdict}')
        else:
            print('   rule: not yet decided (the window is incomplete)')

    if max(ref) == max(arm):
        sr, lr_ = settled(ref)
        sa, la = settled(arm)
        print(f'\nsettled: reference {sr:.2f} (steps {lr_}), arm {sa:.2f} (steps {la}); '
              f'settled lead ln(ref/arm) = {math.log(sr / sa):+.4f} nats')


if __name__ == '__main__':
    main()
