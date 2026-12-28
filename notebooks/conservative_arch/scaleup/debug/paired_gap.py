#!/usr/bin/env python3
"""Paired gap between two arms over a range of evaluation steps, from their logs (2026-12-28).

    python3 paired_gap.py ARM_LOG TWIN_LOG [--from 10000] [--to 15000] [--stop-above -0.5]

Each log is either a training_log.jsonl (records with 'step' and 'val_ppl') or a run's printed output, a Colab
"..._output.txt" or a VM log of run_notebook_cells.py (lines '>>> EVAL step 15,000  val_loss=...  val_ppl=...').
Twins see the same evaluation batches at the same steps, so their gap at one step is free of the scatter between
evaluation windows. For every evaluation step both logs hold in the range, the gap is 100 ln(PPL_arm / PPL_twin)
(negative: the arm is better), and the reading is the mean over those steps.

--stop-above X applies a stop rule decided before a launch: every evaluation of the range must be present in both
logs (one every 500 steps), and the rule says STOP when the mean gap is above X, else CONTINUE. The rule of
SR2-NC-PFK64 (companion_notes/pair_force_without_content/02_Top_K_64_Arm.md, §6): steps 10,000 to 15,000, X = -0.5.
"""
import argparse, json, math, re


def load(path):
    out = {}
    with open(path, errors='replace') as f:
        for line in f:
            if line.lstrip().startswith('{'):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if 'step' in r and 'val_ppl' in r:
                    out[int(r['step'])] = float(r['val_ppl'])
                continue
            m = re.match(r'\s*>>> EVAL step ([\d,]+)\s+val_loss=\S+\s+val_ppl=([\d.]+)', line)
            if m:
                out[int(m.group(1).replace(',', ''))] = float(m.group(2))
    return out


ap = argparse.ArgumentParser()
ap.add_argument('arm'); ap.add_argument('twin')
ap.add_argument('--from', dest='lo', type=int, default=10000)
ap.add_argument('--to', dest='hi', type=int, default=15000)
ap.add_argument('--stop-above', type=float, default=None)
a = ap.parse_args()
A, B = load(a.arm), load(a.twin)
steps = sorted(s for s in set(A) & set(B) if a.lo <= s <= a.hi)
print(f'arm  {a.arm}\ntwin {a.twin}')
print(f'{"step":>7} {"arm":>9} {"twin":>9} {"gap %":>8}')
gaps = []
for s in steps:
    g = 100 * math.log(A[s] / B[s]); gaps.append(g)
    print(f'{s:>7,} {A[s]:9.2f} {B[s]:9.2f} {g:+8.2f}')
if not gaps:
    raise SystemExit(f'no evaluation step from {a.lo:,} to {a.hi:,} in both logs')
mean = sum(gaps) / len(gaps)
print(f'mean paired gap, steps {a.lo:,} to {a.hi:,} ({len(gaps)} evaluations): {mean:+.2f}%')
if a.stop_above is not None:
    want = list(range(a.lo, a.hi + 1, 500))
    missing = [s for s in want if s not in steps]
    if missing:
        raise SystemExit(f'rule not applied: evaluations missing in one log or both: {missing}')
    verdict = 'STOP' if mean > a.stop_above else 'CONTINUE'
    print(f'rule: stop if the mean gap is above {a.stop_above:+.2f}% -> {verdict}')
