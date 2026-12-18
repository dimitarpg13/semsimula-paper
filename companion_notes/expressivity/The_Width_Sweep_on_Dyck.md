# The Width Sweep on Dyck: Where R6.h.1 Fails as Its Memory Narrows

**What this is.** The results of stage C2 of [Where_the_v0_Models_Fail_on_Dyck.md](Where_the_v0_Models_Fail_on_Dyck.md), a CPU test. R6.h.1 with its context trained, a transformer and an LSTM, and the single-channel SARF-faithful SPLM are trained on Dyck-2 strings nested up to 32 deep at widths 8, 16 and 32, as stage C1 trained them at width 64. The question, the arms, the training and the calls WC6 to WC10 were fixed in §7.2 of that note, and the author confirmed the calls on 2026-12-17 before any run. This note does not repeat that design. It gives the definitions needed to read the numbers, then the results.

**Status 2026-12-18: all runs done: 36 main runs (four arms, three widths, three seeds) and 48 selection runs, every one finished cleanly. WC7, WC8 and WC9 hit; WC6 and WC10 miss. R6.h.1's failure does not follow its memory. From width 64 to width 32 its accuracy barely changes, and at width 8 it falls at long distances, by up to 0.08. Width 16 is better than every other width, for two of three seeds. The LSTM, a recursion with the same memory, gains steadily with width. The transformer scores at least 0.978 wherever R6.h.1 fails, at every width.**

## Contents

1. [Definitions](#1-definitions)
2. [Learning rates chosen](#2-learning-rates-chosen)
3. [The calls](#3-the-calls)
4. [R6.h.1 across widths](#4-r6h1-across-widths)
5. [The references](#5-the-references)
6. [The single-channel SARF-faithful SPLM](#6-the-single-channel-sarf-faithful-splm)
7. [What this means](#7-what-this-means)
8. [Limits](#8-limits)
9. [Files](#9-files)

## 1. Definitions

The terms of [§2.1 of the parent note](Where_the_v0_Models_Fail_on_Dyck.md#21-terms) carry over. In brief:

- **Depth** of a position: the number of unclosed opening brackets after reading the tokens up to and including it.
- **Memory position:** a position holding a closing bracket, with depth at least 1. The most recent unclosed opening bracket there, the top of the stack, was opened at least two tokens back, so the model must remember it.
- **Top accuracy:** at a memory position, whether the model ranks the closing bracket of the top above the other closing bracket. Chance is 1/2.
- **Distance back to the top:** the number of positions from the opening bracket on top of the stack to the memory position, at least 2. A long distance means the model must hold the top over many intervening brackets.
- **Failure depth:** the first depth from 1 to 31 at which the median top accuracy of the three seeds is below 0.90, among depths with at least 100 memory positions. *Pooled* means all distances together. *By distance* means only the memory positions whose distance falls in a given range: 2 to 7, 8 to 15, 16 to 31 or 32 to 63.
- **Halfway depth:** the first depth at which the median is below 0.75, halfway between perfect and chance.
- **Holds:** a reference holds at a depth when it scores at least 0.95 there.
- **Width:** the width $d$ of the state. R6.h.1 carries four context channels of width $d$ between positions, so $4d$ numbers. The LSTM has $2d$ units, so its state between positions also holds $4d$ numbers. The transformer is sized by its model width $d$, but it reads every earlier position, so its memory between positions is not fixed (parent note §7.2).

**The analytical estimate** at width $d$ and damping $\gamma$ (parent note §2.2), with resolution 100 and two bracket types:

$$
D^{\ast}(d) = \frac{d \log_2 100}{1 + d \gamma / \ln 2}.
$$

At R6.h.1's fixed damping of 0.30 it gives 11.9, 13.4, 14.3 and 14.8 at widths 8, 16, 32 and 64. It has no term for the distance, and it falls by a factor of only 0.80 from width 64 to width 8. **The information budget** of the same section, taken literally, is $3.18 d$ bits at damping 0.30: 25 bits at width 8.

## 2. Learning rates chosen

Validation loss after 1,000 steps at seed 0 (`results_c2/chosen_lr.json`). The grid is 1e-3, 3e-3 and 1e-2, and 3e-2 is tried when 1e-2 wins.

| arm | width | 1e-3 | 3e-3 | 1e-2 | 3e-2 | kept |
|---|---:|---:|---:|---:|---:|---:|
| R6.h.1, context trained | 8 | 1.232 | 1.131 | 1.077 | 1.058 | 3e-2 |
| | 16 | 1.176 | 1.083 | 1.040 | 1.054 | 1e-2 |
| | 32 | 1.106 | 1.061 | 1.039 | 1.054 | 1e-2 |
| transformer | 8 | 1.182 | 1.127 | 1.081 | 1.071 | 3e-2 |
| | 16 | 1.139 | 1.100 | 1.064 | 1.045 | 3e-2 |
| | 32 | 1.098 | 1.063 | 0.963 | 0.961 | 3e-2 |
| LSTM | 8 | 1.218 | 1.153 | 1.099 | 1.068 | 3e-2 |
| | 16 | 1.158 | 1.089 | 1.039 | 1.027 | 3e-2 |
| | 32 | 1.075 | 1.020 | 0.988 | 0.979 | 3e-2 |
| single-channel SARF-faithful SPLM, context trained | 8 | 1.359 | 1.317 | 1.129 | 1.126 | 3e-2 |
| | 16 | 1.356 | 1.190 | 1.149 | 1.102 | 3e-2 |
| | 32 | 1.286 | 1.180 | 1.117 | 1.172 | 1e-2 |

R6.h.1 at widths 16 and 32 settles inside the grid, at 1e-2, the rate it used at width 64 (C1). Both references keep the top rate, 3e-2, at every width, so their best rates may lie higher (§8).

## 3. The calls

Medians of the three seeds; the seed values are from `c2_by_seed.py` (§9).

| call | measured | outcome |
|---|---|---|
| WC6 | At width 8, distances 8 to 15, R6.h.1 first falls below 0.90 at depth 20 (seeds 20, 22 and 10). At width 64 it is 25. | miss (called: by depth 12) |
| WC7 | At width 8, distances 16 to 31, it fails at depth 3 (seeds 3, 6 and 3). At width 64 it is 6. | hit (called: by depth 3) |
| WC8 | At width 8, distances 2 to 7, it never falls below 0.90; its lowest accuracy at any depth up to 31 is 0.971. | hit |
| WC9 | The LSTM at width 8 (16 units) has its lowest accuracy, 0.814, at depth 7. | hit (called: below 0.95) |
| WC10 | Width 8: R6.h.1 fails at depth 5, and there the transformer scores 0.989. Width 32: it fails at depth 7, and there the transformer scores 0.999 and the LSTM 0.979. Width 16: R6.h.1 does not fail (lowest 0.926), which counts against the call. | miss |

**WC6 misses by the factor the estimate allows.** From width 64 to width 8 the failure depth at distances 8 to 15 falls from 25 to 20, a factor of 0.80. The call asked for at least half. **WC7 hits at its threshold:** the failure depth at distances 16 to 31 halves, from 6 to 3, which is exactly the halving the call asked for.

**WC9 hits, but not for the reason given in advance.** The call rested on a construction that needs about one LSTM unit per level of the stack, so it expected the LSTM at width 8 to fail with depth. It fails with distance instead, even with a shallow stack. At depths 1 to 2 it scores 1.000 at distances 2 to 7, 0.735 at 32 to 63 and 0.560 at 64 to 128 (§5).

**WC10 misses only at width 16, where R6.h.1 does not fail when all distances are pooled.** Scored cell by cell instead, R6.h.1 at width 16 falls below 0.90 in five cells of depth and distance, and the transformer scores at least 0.997 in each (§5). This reading by cell was made after the results.

## 4. R6.h.1 across widths

![Stage C2: R6.h.1 at three distances back to the top, and the LSTM at the longest, one line per width](../figures/expressivity/where_fail_stage_c2.png)

Figure 4. Top accuracy on the C1 test by depth range, median of three seeds, one line per width, darker for wider. Width 64 is C1. The first three panels show R6.h.1 at distances 8 to 15, 16 to 31 and 32 to 63 back to the top of the stack. The last panel shows the LSTM at distances 32 to 63. The dotted line marks the failure threshold of 0.90. Drawn by `companion_notes/figures/_make_where_fail_figs.py` from `results_c2/by_seed.json`.

**Failure depths**, median of the seeds:

| width | pooled | distance 2 to 7 | 8 to 15 | 16 to 31 | 32 to 63 | lowest pooled accuracy | estimate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 5 | none | 20 | 3 | 3 | 0.836 | 11.9 |
| 16 | none | none | none | 18 | 7 | 0.926 | 13.4 |
| 32 | 7 | none | 23 | 6 | 4 | 0.866 | 14.3 |
| 64 | 7 | none | 25 | 6 | 3 | 0.863 | 14.8 |

Seed by seed, the pooled failure depth is 4, 7 and 5 at width 8; none, none and 8 at width 16; 7, 7 and 13 at width 32; and 7, 10 and 7 at width 64. A failure depth is the crossing of a threshold, so it moves by several depths between seeds. The accuracies below move less.

**Accuracy at depths 9 to 16**, by distance and width, median of the seeds:

| distance back to the top | width 8 | width 16 | width 32 | width 64 |
|---|---:|---:|---:|---:|
| 2 to 7 | 0.994 | 0.998 | 0.998 | 0.997 |
| 8 to 15 | 0.920 | 0.985 | 0.948 | 0.944 |
| 16 to 31 | 0.790 | 0.929 | 0.826 | 0.838 |
| 32 to 63 | 0.713 | 0.867 | 0.762 | 0.765 |
| 64 to 128 | 0.688 | 0.812 | 0.725 | 0.728 |

Every depth range shows the same order (`results_c2/by_seed_output.txt`):

- **Width 64 to width 32: little change.** The two agree within 0.05 in every cell of depth and distance, and within 0.015 in 21 of 24.
- **Width 32 to width 8: a loss at long distances.** Against width 32, width 8 loses 0.01 to 0.08 at distances of 16 and more (0.04 to 0.05 at depths 9 to 16), and up to 0.04 at distances 8 to 15. At distances 2 to 7 it holds at least 0.985 in every depth range: a narrow model still reads a recent top (WC8).
- **Width 16 is the best width** in every cell of depth 3 and more and distance 8 and more. At depths 1 to 2 every width scores at least 0.958. Its two better seeds have lower test loss than any seed at widths 32 or 64: 0.953 and 0.967, against 0.979 to 0.995. The third seed, 0.987, is in their range, and it fails at depth 8 pooled, like widths 32 and 64. The advantage is therefore in the training as a whole, not only in the stack, and it rests on two of three seeds.

Test loss, median of the seeds: 1.010 at width 8, 0.967 at 16, 0.989 at 32 and 0.992 at 64. R6.h.1's loss does not fall with width beyond 16.

**Against the estimate.** The estimate's level is wrong at every width: the pooled failure depths of 5 to 7 lie at about half of 11.9 to 14.8 or below, as WC4 found at width 64. Its level shape fits widths 64 and 32, which agree. It does not fit width 16, which is better, or width 8 at distances 16 to 31, where the failure depth halves. Neither does the information budget bind. At width 8 it allows 25 levels, yet R6.h.1 fails at depth 3 when the top is 16 to 31 positions back, and holds through depth 31 when it is 2 to 7 back.

## 5. The references

**The LSTM** has the same memory as R6.h.1 at every width ($4d$ numbers between positions), and it gains steadily with width. Its accuracy at depths 9 to 16:

| distance back to the top | width 8 | width 16 | width 32 | width 64 |
|---|---:|---:|---:|---:|
| 2 to 7 | 0.998 | 1.000 | 1.000 | 1.000 |
| 8 to 15 | 0.930 | 0.989 | 0.997 | 1.000 |
| 16 to 31 | 0.778 | 0.925 | 0.969 | 0.994 |
| 32 to 63 | 0.651 | 0.764 | 0.896 | 0.977 |
| 64 to 128 | 0.576 | 0.730 | 0.873 | 0.975 |

- **The LSTM fails with distance.** At width 8 it is below 0.90 at distances of 16 and more from depths 3 to 4 on, and at distances of 32 and more even at depths 1 to 2 (0.735 and 0.560). With the top 2 to 7 positions back it holds at least 0.997 at every depth.
- **The cells where R6.h.1 fails, compared at the same memory.** R6.h.1 is the better model in 11 of its 12 failing cells at width 8 and in 4 of 5 at width 16. The LSTM is better in all 10 at width 32 and all 10 at width 64. At widths 8 and 16, however, R6.h.1 has 25 and 8 times the LSTM's parameters (46,223 against 1,839, and 54,999 against 6,743), which favours it.
- **Pooled failure depths of the LSTM:** 1 at width 8, 10 at width 16, none at widths 32 and 64.

**The transformer** scores at least 0.978 in every cell of depth and distance where R6.h.1 is below 0.90, at every width. At width 8 it has 2,856 parameters. It falls below 0.90 when all distances are pooled only at width 8, and only at depth 31 (0.846; one seed from depth 27). Its test loss is 0.953 at width 8 and 0.929 to 0.932 at the others. It is the reference for F1's first prediction, not a model of the same memory: it reads every earlier position.

**F1's first prediction, read cell by cell.** Wherever R6.h.1 fails, at every width, a transformer of that width holds. At widths 8 and 16 the LSTM fails in the same cells, by more. There the failure is shared with a recursion of the same memory, and by the reading fixed in advance (parent note §7.2, WC10) it says nothing about the SPLM's mechanism. At widths 32 and 64 the LSTM holds where R6.h.1 fails. There the shortfall belongs to how R6.h.1 is built and trained, not to its class or its memory.

## 6. The single-channel SARF-faithful SPLM

Reported without calls (parent note §7.2).

| width | pooled failure depth | per seed | halfway depth | damping at the end, per seed | estimate |
|---:|---:|---|---:|---|---:|
| 8 | 4 | 7, 4, 2 | 23 | 3.137, 3.041, 2.881 | 1.5 |
| 16 | 6 | 6, 5, 7 | 20 | 2.334, 2.181, 2.667 | 1.9 |
| 32 | 7 | 8, 7, 3 | 21 | 1.438, 1.472, 1.420 | 3.2 |
| 64 | 4 | 4, 7, 4 | 15 | 1.524, 1.616, 1.414 | 3.0 |

- **Width does not move it.** At distances 2 to 7 and depths 9 to 16 it scores 0.850, 0.830, 0.857 and 0.836 at widths 8 to 64. It falls with depth at every distance and at every width, as C1 found at width 64 (parent note §6.3).
- **It learns a larger damping at smaller widths:** about 3.0 at width 8, against about 1.5 at widths 32 and 64. The estimate falls with the damping, but the measured failure depth does not. It fails later than its estimate at every width.

## 7. What this means

- **R6.h.1 is not limited by its memory at widths 32 and 64.** Halving the memory from 64 to 32 changes its accuracy by at most 0.015 in 21 of 24 cells, while the LSTM, with the same memory, loses 0.08 at depths 9 to 16 and distances 32 to 63. A limit of memory, the reading that WC6 and WC7 hitting together would have given, is not what the sweep shows.
- **Neither reading fixed in advance applies in full.** WC6 misses and WC7 hits. The memory matters at width 8, where long distances cost up to 0.08 against width 32, but not from width 32 up.
- **What limits R6.h.1 at the larger widths is something other than how many numbers it carries.** The candidates named in advance remain:
  - the shape of the channels: four moving averages, whose decays start at horizons 1, 5, 25 and 128;
  - the precision with which a stack can be read back from such averages.

  Width 16 adds training as a third. R6.h.1's test loss is not monotone in width, and two seeds at width 16 found better models than any seed at widths 32 or 64.
- **F1's first prediction holds cell by cell at every width,** with the transformer as the reference. Against a recursion of the same memory, the shortfall is the SPLM's own at widths 32 and 64 only.
- **The estimate stays refuted.** Its level is wrong at every width. Its shape fits only from width 64 to width 32, where little changes.

**Open questions, not run.**

- Does the advantage at width 16 survive more seeds, and does it extend to widths between 16 and 32?
- Are R6.h.1 at widths 32 and 64 undertrained at 4,000 steps?
- What do the channels hold at each depth? The per-depth probe WW3 of [The_Writing_Gradient_Tests.md](The_Writing_Gradient_Tests.md) would answer this.

## 8. Limits

- **Three seeds.** Failure depths move by several depths between seeds (pooled, 7, 7 and 13 at width 32). The width-16 result rests on two of the three seeds.
- **The references kept the top learning rate** at every width, so their best rates may lie higher. For the LSTM at widths 8 and 16, whose failure with distance carries part of the reading above, a higher rate could change the numbers.
- **The parameter counts differ.** At widths 8 and 16, R6.h.1 has many more parameters than the LSTM, which favours R6.h.1 in every comparison with it (parent note §7.2).
- **4,000 steps at every width.** No arm was trained longer.
- **Added after the results:** `c2_by_seed.py` (the seed values, the cells of depth and distance, the references in R6.h.1's failing cells), figure 4, and the cell-by-cell reading of WC10 and F1. None of it is part of the calls.
- **Cost.** The queue ran from 17:28 on 2026-12-17 to 13:20 on 2026-12-18, local time: about 9.9 hours for the arms the calls are about, and 19.9 hours in all, against the 13 to 14 hours estimated. Under four jobs at a time a training step of R6.h.1 at width 32 took about 3.2 s, against 1.3 s timed alone.

## 9. Files

- Design and calls: [Where_the_v0_Models_Fail_on_Dyck.md §7.2](Where_the_v0_Models_Fail_on_Dyck.md#72-stage-c2-the-width-sweep-calls-confirmed-2026-12-17); the summary of these results is its §6.4.
- Code, in [`notebooks/conservative_arch/dyck_where_fail/`](../../notebooks/conservative_arch/dyck_where_fail/):
  - `c2_arms.py`, `train_c2.py`, `checks_c2.py` and `queue_c2.py`;
  - `score_c2.py`, which scores the calls;
  - `c2_by_seed.py`, the analysis added after the results.
- Results, in `dyck_where_fail/results_c2/`:
  - `queue.log` and `chosen_lr.json`;
  - per width, `w8/`, `w16/` and `w32/`, each with `select/`, `main/` and `logs/`;
  - `score.json` and `score_output.txt`;
  - `by_seed.json` and `by_seed_output.txt`;
  - `checks_output.txt`.

  Width 64 is read from `results_c1/`.
- Figure 4: `companion_notes/figures/expressivity/where_fail_stage_c2.png`, drawn by `companion_notes/figures/_make_where_fail_figs.py`.
