#!/usr/bin/env python3
"""FO-b-PMX-K16-2B: the calls FK1 to FK6 and the four corners of order by wells at 2.13B tokens (2026-12-31).

    python3 debug/score_fo_b_pmx_k16_2b.py

Reads the four runs' printed training logs in results/: SR2-2B, FO-b-2B, PMX-K16-2B and FO-b-PMX-K16-2B. The runs
see the same batches and are evaluated on the same windows at the same 260 steps, so they compare step by step.

  validation loss   the '>>> EVAL step' lines;
  training loss     'ntp=' of the step lines, the mean over the 50 steps before the line;
  gradient norm     'grad=' of the step lines, the global norm before clipping.

Conventions (companion_notes/depth_ladder/FO_b_PMX_K16_at_2B_Two_Layers.md, section 4): the end of the stable phase
is the mean perplexity of the five evaluations at steps 82,500 to 84,500; the settled perplexity is the mean of the
last three (129,000, 129,500, 130,000); the decay gain is the log of their ratio. A gap is the first-order model's
loss minus the second-order model's, positive when first order is behind.
"""
import math
import re
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent / 'results'
HEAD = 'cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_'
TAIL = '_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn'
LOGS = {
    'SR2-2B': ('sr2_st130000_L2probe', 'L2_SR2-2B_OWT_130Ksteps_training_output.txt'),
    'FO-b-2B': ('sr2_fob_st130000_L2probe', 'L2_FO-b_2B_OWT_130Ksteps_output.txt'),
    'PMX-K16-2B': ('pm16_pmx16_sr2_st130000_L2probe', 'L2_PMX-K16_2B_OWT_130Ksteps_output.txt'),
    'FO-b-PMX-K16-2B': ('pm16_pmx16_sr2_fob_st130000_L2probe', 'L2_FO-b-PMX-K16_2B_OWT_130Ksteps_output.txt'),
}
WINDOWS = [(500, 5000), (5500, 10000), (10500, 20000), (20500, 32500), (33000, 45000), (45500, 49500),
           (50000, 65000), (65500, 82000), (82500, 84500), (85000, 95000), (95500, 105000), (105500, 116000),
           (116500, 130000)]


def read(name):
    tag, fname = LOGS[name]
    val, trn, grd, tim = {}, {}, {}, {}
    health = {'causal': [], 'leak': [], 'scaf': [], 'snapshots': 0}
    for line in (RES / f'{HEAD}{tag}{TAIL}' / fname).read_text(errors='replace').splitlines():
        m = re.search(r'>>> EVAL step\s+([\d,]+)\s+val_loss=([\d.]+)\s+val_ppl=([\d.]+)', line)
        if m:
            val[int(m.group(1).replace(',', ''))] = (float(m.group(2)), float(m.group(3)))
            continue
        m = re.match(r'step\s+(\d+)/\d+\s+ntp=([\d.]+).*?grad=([\d.eE+-]+|nan|inf).*?\s(\d+)s\s+\(', line)
        if m:
            s = int(m.group(1)); trn[s] = float(m.group(2)); grd[s] = float(m.group(3)); tim[s] = int(m.group(4))
            continue
        if '[causal probe] step' in line:
            health['causal'].append('[PASS]' in line)
        elif line.startswith('[trained leak probe] step') and 'honest_PPL' in line:
            health['leak'].append('[CLEAN]' in line)
        elif line.startswith('[scaf] step'):
            health['scaf'].append('verdict=CLEAN' in line)
        elif 'Snapshot saved:' in line:
            health['snapshots'] += 1
    return val, trn, grd, tim, health


R = {n: read(n) for n in LOGS}
for n in LOGS:
    assert sorted(R[n][0]) == list(range(500, 130001, 500)), (n, len(R[n][0]))
print('260 evaluations in each of the four logs, steps 500 to 130,000\n')


def levels(n):
    v = R[n][0]
    end = float(np.mean([v[s][1] for s in range(82500, 84501, 500)]))
    last = [v[s][1] for s in (129000, 129500, 130000)]
    best = min(v, key=lambda s: v[s][1])
    return end, float(np.mean(last)), last, best


print(f'{"run":<17} {"end of stable":>13} {"settled":>8} {"decay gain":>10} {"best (step)":>16} {"last":>6}   last three')
L = {}
for n in LOGS:
    end, sett, last, best = levels(n); L[n] = (end, sett)
    print(f'{n:<17} {end:13.2f} {sett:8.2f} {math.log(end / sett):10.4f} {R[n][0][best][1]:8.2f} ({best:,}) '
          f'{R[n][0][130000][1]:6.2f}   {last}')

fk_end, fk_set = L['FO-b-PMX-K16-2B']; px_end, px_set = L['PMX-K16-2B']
fb_end, fb_set = L['FO-b-2B']; sr_end, sr_set = L['SR2-2B']
g = [x for s, x in sorted(R['FO-b-PMX-K16-2B'][2].items()) if 65500 <= s <= 84500]
gmed = float(np.median(g))
dg = math.log(fk_end / fk_set)

print('\nThe calls (thresholds as confirmed on 2026-12-28)')
for name, hit, text in (
        ('FK1', fk_set <= 44.21, f'settled {fk_set:.2f}, threshold 44.21 or below (called 85%)'),
        ('FK2', fk_set < 43.34, f'settled {fk_set:.2f}, threshold below 43.34 (70%)'),
        ('FK3', fk_set < 42.49, f'settled {fk_set:.2f}, threshold below 42.49 (35%)'),
        ('FK4', fk_end < 52.23, f'end of the stable phase {fk_end:.2f}, threshold below 52.23 (70%)'),
        ('FK5', dg < 0.1865, f'decay gain {dg:.4f} nats, threshold below 0.1865 (55%)'),
        ('FK6', gmed < 0.60, f'median gradient norm over steps 65,500 to 84,500 {gmed:.3f} '
                             f'({len(g)} step lines, {100 * np.mean(np.array(g) > 1.0):.1f}% above 1.0), threshold below 0.60 (70%)')):
    print(f'  {name}: {"HIT " if hit else "MISS"} {text}')

print('\nThe four corners (nats)')
print(f'  order gap with 16 wells:   settled {math.log(fk_set / px_set):+.4f}   end of stable {math.log(fk_end / px_end):+.4f}')
print(f'  order gap without wells:   settled {math.log(fb_set / sr_set):+.4f}   end of stable {math.log(fb_end / sr_end):+.4f}')
print(f'  interaction (without less with): settled {math.log(fb_set / sr_set) - math.log(fk_set / px_set):+.4f}   '
      f'end of stable {math.log(fb_end / sr_end) - math.log(fk_end / px_end):+.4f}')
print(f'  wells\' gain in second order: settled {math.log(sr_set / px_set):+.4f}   end of stable {math.log(sr_end / px_end):+.4f}')
print(f'  wells\' gain in first order:  settled {math.log(fb_set / fk_set):+.4f}   end of stable {math.log(fb_end / fk_end):+.4f}')


def med(n, a, b):
    v = np.array([x for s, x in R[n][2].items() if a <= s <= b])
    return f'{np.median(v):.2f} ({100 * np.mean(v > 1.0):.0f}%)'


print('\nBy window: validation gap (mean; smallest to largest; evaluations with first order ahead), training gap, '
      'median gradient norm (share above 1.0)')
print(f'{"steps":>17} | {"16 wells: validation":>34} {"training":>9} | {"no wells: validation":>21} {"training":>9} | '
      f'{"FO-b-PMX-K16-2B":>15} {"PMX-K16-2B":>11} {"FO-b-2B":>10} {"SR2-2B":>10}')
for a, b in WINDOWS:
    out = []
    for fo, so in (('FO-b-PMX-K16-2B', 'PMX-K16-2B'), ('FO-b-2B', 'SR2-2B')):
        d = [R[fo][0][s][0] - R[so][0][s][0] for s in range(a, b + 1, 500)]
        t = [R[fo][1][s] - R[so][1][s] for s in sorted(R[fo][1]) if a - 450 <= s <= b and s in R[so][1]]
        out.append((float(np.mean(d)), min(d), max(d), sum(x < 0 for x in d), len(d), float(np.mean(t))))
    w, o = out
    print(f'{a:>8,}-{b:>8,} | {w[0]:+.4f} ({w[1]:+.3f} to {w[2]:+.3f}; {w[3]:>2} of {w[4]:>2}) {w[5]:+9.4f} | '
          f'{o[0]:+.4f} ({o[3]:>2} of {o[4]:>2}) {o[5]:+9.4f} | '
          f'{med("FO-b-PMX-K16-2B", a, b):>15} {med("PMX-K16-2B", a, b):>11} {med("FO-b-2B", a, b):>10} {med("SR2-2B", a, b):>10}')

d = {s: R['FO-b-PMX-K16-2B'][0][s][0] - R['PMX-K16-2B'][0][s][0] for s in range(500, 130001, 500)}
ahead = [s for s in d if d[s] < 0]
print(f'\nfirst order with wells ahead at {len(ahead)} of 260 evaluations, the last at step {max(ahead):,}; '
      f'ahead at {sum(1 for s in ahead if s <= 25000)} of the 50 to step 25,000')
tenths = [float(np.mean([d[s] for s in d if 84500 + k * 4550 < s <= 84500 + (k + 1) * 4550])) for k in range(10)]
print('gap by tenth of the decay:', ' '.join(f'{x:+.4f}' for x in tenths))

print('\nThe episode in each first-order run: training loss over 500 steps (mean of the ten step lines), both models')
for fo, so, lo, hi in (('FO-b-PMX-K16-2B', 'PMX-K16-2B', 43000, 51000), ('FO-b-2B', 'SR2-2B', 7000, 12000)):
    print(f'  {fo} against {so}')
    for a in range(lo, hi, 500):
        ks = list(range(a + 50, a + 501, 50))
        f_, s_ = np.mean([R[fo][1][s] for s in ks]), np.mean([R[so][1][s] for s in ks])
        gg = [R[fo][2][s] for s in ks]
        print(f'    {a:>7,}-{a + 500:>7,}: first order {f_:.4f}  second order {s_:.4f}  gap {f_ - s_:+.4f}   '
              f'first-order gradient norm: median {np.median(gg):.2f}, largest {max(gg):.2f}')

val, trn, grd, tim, health = R['FO-b-PMX-K16-2B']
ks = sorted(tim)
print(f'\nFO-b-PMX-K16-2B, the run: {(tim[ks[-1]] - tim[ks[0]]) / (ks[-1] - ks[0]):.3f} s per step with the evaluations '
      f'({tim[ks[-1]] / 3600:.1f} h of training); training loss at step 50 {trn[50]:.4f} (PMX-K16-2B {R["PMX-K16-2B"][1][50]:.4f})')
ga = np.array([grd[s] for s in sorted(grd)])
print(f'  gradient norm above 1.0 at {int((ga > 1.0).sum())} of {len(ga)} step lines ({100 * (ga > 1.0).mean():.1f}%), '
      f'largest {ga.max():.2f} at step {max(grd, key=grd.get):,}; non-finite: {int((~np.isfinite(ga)).sum())}')
print(f'  causal probes {sum(health["causal"])} of {len(health["causal"])} passed; leak probes on the trained model '
      f'{sum(health["leak"])} of {len(health["leak"])} clean; leak-monitor audits {sum(health["scaf"])} of {len(health["scaf"])} clean; '
      f'snapshots saved {health["snapshots"]}')
