# Two Deficits Side by Side: No Content Term against Frozen Tables

**What this note is.** The gap SR2-NC shows to SR2, set beside the gap the frozen-tables arm SR2-NP-AT showed to SR2-NP ([07_The_Frozen_Tables_Arm.md](../productization/analytic_tables/07_The_Frozen_Tables_Arm.md)). Both arms take one thing from a two-layer Gen 3 model and train on the same budget. Three measures read from the training logs: the paired gap in nats, the same gap in training steps, and the gap per trained parameter given up.

**Status 2026-12-28.** Interim: SR2-NC is at step 19,500 of 32,500, in the stable phase of the learning rate. SR2-NP-AT is finished. No call of the series rests on this note.

---

## Contents

1. [The two arms](#1-the-two-arms)
2. [The measures](#2-the-measures)
3. [The readings](#3-the-readings)
4. [What the logs cannot say](#4-what-the-logs-cannot-say)
5. [Caveats](#5-caveats)
6. [Files](#6-files)

---

## 1. The two arms

| | SR2-NC | SR2-NP-AT |
| --- | --- | --- |
| twin | SR2 | SR2-NP, SR2 without the pair force |
| what the arm gives up | the content term of the context channels: the channels are moving averages ([00](00_Context_Channels_Without_the_Content_Term.md#4-the-two-context-channels), §4) | training the input table and the head: both are frozen at closed-form tables computed from next-token pair counts, each multiplied by a trained 384 by 384 map |
| trained parameters given up | 184,320 of 76,572,109: 0.24% | 38,302,464 of 76,434,306: 50.1% |
| at the start of training | the same function as its twin: the content term starts at zero | ahead of its twin: the tables hold pair statistics before any step |
| state | step 19,500 of 32,500 | finished: settled at 74.17, against 58.51 |

Both pairs share the recipe: two layers, 532,480,000 OpenWebText tokens in 32,500 steps, the learning rate warming up to step 1,625, stable to step 21,125 and decaying after, one seed, the same training batches and the same evaluation windows within a pair. The two twins differ only in the pair force, and stay within 0.01 nats of each other at every evaluation to step 19,500. So the two gaps are measured from nearly the same curve.

## 2. The measures

All three are computed by [`debug/deficit_curves.py`](../../notebooks/conservative_arch/scaleup/debug/deficit_curves.py) from the runs' logs. Its output is [`deficit_curves_nc_and_at.json`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/deficit_curves_nc_and_at.json).

**The paired gap.** At every evaluation step, the natural logarithm of the arm's validation perplexity over its twin's, in nats per token. The two runs of a pair are evaluated on the same windows at the same step, so the scatter between windows (about 2%) cancels.

**The paired training gap.** The logs print the training loss every 50 steps. An arm and its twin see the same batch at the same step, so the difference of the two losses is paired as well. It is averaged over bins of 1,000 steps: 20 paired readings per bin, with a standard error near 0.001 nats, against one reading per evaluation. It checks the validation gap without using the evaluation windows.

**The gap in training steps.** The step at which the twin had the loss the arm has now. Each run's training losses from step 3,000 to step 21,000 are fitted by least squares with

$$L(s) = a + b \ln s + c (\ln s)^2,$$

where $s$ is the step. The fit leaves a residual of 0.013 nats per logged step in all four runs. The twin's curve is then inverted at the arm's fitted loss. The measure is the twin's step as a share of the arm's step: 0.5 means the arm has needed twice the steps for that loss. It is defined only while the learning rate is constant.

**The gap per trained parameter given up.** The paired gap divided by the number of trained parameters the arm does without, in nats per million parameters.

## 3. The readings

![The two deficits over the run](../figures/pair_force_without_content/two_deficits.png)

**Figure 1.** **(a)** The paired gap in validation loss at every evaluation: SR2-NC against SR2 to step 19,500, SR2-NP-AT against SR2-NP over its whole run. **(b)** The twin's step with the same training loss, as a share of the arm's step, over the stable phase. Made by [`figures/_make_two_deficits_figs.py`](../figures/_make_two_deficits_figs.py).

| step | SR2-NC, gap in nats | SR2-NP-AT, gap in nats | SR2-NC, twin's step as a share | SR2-NP-AT, twin's step as a share |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | +0.008 | −0.086 | | |
| 4,000 | +0.024 | +0.037 | 0.94 | 0.94 |
| 6,000 | +0.047 | +0.078 | 0.85 | 0.81 |
| 8,000 | +0.072 | +0.097 | 0.78 | 0.72 |
| 10,000 | +0.105 | +0.132 | 0.71 | 0.66 |
| 12,000 | +0.136 | +0.161 | 0.66 | 0.60 |
| 14,000 | +0.153 | +0.176 | 0.61 | 0.56 |
| 16,000 | +0.176 | +0.189 | 0.56 | 0.53 |
| 18,000 | +0.185 | +0.204 | 0.53 | 0.50 |
| 19,500 | +0.205 | +0.202 | 0.50 | 0.48 |
| 21,000 | | +0.199 | | 0.46 |
| 27,000 | | +0.230 | | |
| settled | | +0.237 | | |

1. **At equal steps the two deficits are the same size.** From step 3,500 to step 19,500 the two gaps differ by at most 0.032 nats. The frozen tables cost slightly more until step 19,000, and the two are level at step 19,500: 0.205 and 0.202 nats. The arms' own perplexities are within 3% of each other over those steps: 87.23 and 87.18 at step 19,500.
2. **Both are deficits of fit.** The paired training gap agrees with the validation gap to about 0.01 nats in both pairs: 0.186 against 0.192 for SR2-NC at step 19,000, 0.201 against 0.200 for SR2-NP-AT. Neither arm generalises worse than its twin. Each fits the training text less well.
3. **Each has cost half the steps.** At step 19,500 SR2-NC has the training loss SR2 had near step 9,700, and SR2-NP-AT the loss SR2-NP had near step 9,300. The share falls throughout, from 0.94 at step 4,000. A constant share would mean an arm that learns the same things more slowly; a falling share means its curve flattens earlier.
4. **They have opposite histories.** SR2-NC begins as its twin's function and its gap opens from zero, as SR2 learns to use the content term. SR2-NP-AT begins 0.77 nats ahead at step 500, since its tables hold pair statistics from the first step. It is level with its twin at step 3,000 and behind from then on.
5. **SR2-NC's gap is now growing faster.** Over steps 15,000 to 19,500 it grows by 0.0068 nats per 1,000 steps, against 0.0051 for SR2-NP-AT over the same steps (0.0066 and 0.0044 in the training gap). Both slow down: over steps 5,000 to 19,500 the slopes were 0.0118 and 0.0106. In the binned training gap SR2-NC is still 0.015 nats below SR2-NP-AT at step 19,000, so the crossing at step 19,500 rests on one evaluation.
6. **Per trained parameter the content term is about 200 times dearer to lose.** At step 19,500 SR2-NC is 1.1 nats behind per million parameters given up, and SR2-NP-AT 0.0053: a ratio of 210. The content term is 0.24% of the trained parameters and costs as much as training half of them.
7. **The frozen tables' gap grew by a further 0.03 nats in the decay,** from 0.205 at step 21,000 to 0.237 settled (training gap). What SR2-NC's gap does in the decay is not known.

**On reading 6.** The frozen tables are not absent tables. The arm still multiplies by 38.6 million numbers, computed in closed form, so the measure prices training them, not having them. The content term's 184,320 parameters are removed outright.

## 4. What the logs cannot say

The logs give totals. Two deficits of the same total need not fall on the same tokens, and the mechanisms suggest they do not:

- **The content term** lets a channel single out one earlier token for what it holds ([00](00_Context_Channels_Without_the_Content_Term.md#45-what-the-content-term-does-in-a-trained-model), §4.5). Its loss should sit where the next token occurred earlier in the context, and grow with the distance back.
- **The frozen tables** fix the input and output vector of every token type. Their loss should depend on the type, and the open call SF4 of that arm asks whether it sits at the rarer types.

A reading per token would test this. It would take the best checkpoints of the four models on the same validation windows, and at every position the loss of each arm minus its twin's. The two difference maps would then be split by the frequency of the target type, by whether and how far back the target occurred, and by the position in the window, and correlated with each other. A correlation near zero would mean two separate deficits that happen to be equal in size. This reading has not been built. It needs SR2-NC's best checkpoint, which exists when the run ends, and SR2-NP-AT's with its tables file.

Whether the two deficits add is not known either: no arm has both.

## 5. Caveats

- **Interim.** SR2-NC has 13,000 steps to go, all but 1,600 of them in the decay.
- **One seed per run.** The spread between training seeds has not been measured for these models. The paired readings remove the evaluation scatter, not the seed.
- **Two twins.** SR2-NC is read against SR2 and SR2-NP-AT against SR2-NP. The twins are within 0.01 nats of each other to step 19,500, small against gaps of 0.2.
- **The gap in steps depends on the fit.** A different smooth form would move the shares by a few hundredths. The paired gaps do not depend on it.

## 6. Files

- [`debug/deficit_curves.py`](../../notebooks/conservative_arch/scaleup/debug/deficit_curves.py): the three measures from two logs per pair.
- [`deficit_curves_nc_and_at.json`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/deficit_curves_nc_and_at.json) and [`deficit_curves_nc_and_at_output.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/deficit_curves_nc_and_at_output.txt): every evaluation step, the binned training gaps, the slopes, the fits.
- [`figures/_make_two_deficits_figs.py`](../figures/_make_two_deficits_figs.py): Figure 1.
- [07_The_Frozen_Tables_Arm.md](../productization/analytic_tables/07_The_Frozen_Tables_Arm.md): SR2-NP-AT's setup and calls.
- [00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md), §7: SR2-NC's first readings.
