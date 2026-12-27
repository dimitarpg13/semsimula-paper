# PMX-K16 at 2B Tokens: the Wells at Two Layers

**What this note is.** The plan for PMX-K16-2B: SR2-2B, the two-layer conservative model with the pair force, with the sixteen exact Poisson-mode wells of PMX-K16 added, trained on 2.13B tokens. It sets out why the arm runs, what the 0.53B runs predict, the calls, the cost and the checks done before launch. The same model at 0.53B tokens is PMX-K16 ([First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §9). The reference is SR2-2B ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §3 and §4). The eight-layer counterpart is [L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md).

**Status 2026-12-26: training, at step 88,500 of 130,000, the decay just begun.** The wells lead SR2-2B at all 177 evaluations so far; the lead fell to 0.094 nats near step 28,000 and then rose again, to 0.148 at the end of the peak-rate phase, because SR2-2B stalled there while PMX-K16-2B did not (§3, the reading of 2026-12-26). The calls are scored on the settled values, at about 2026-12-27 17:00 UTC (noon EST). The author chose the arm on 2026-12-24: with the pair force, so that it is SR2-2B's twin. It was launched on 2026-12-25 at 16:45 UTC on the rented A100 80 GB, after L8-PMX-K16-NP-2B stopped at its screen ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md), §4). The dry run and the pre-flight on the VM gave what the CPU build gave (§6): 76,578,318 parameters, a batch of 16 with two accumulation steps, a fresh start, and the wells integrated exactly. In the first hour it led SR2-2B at both evaluations, on the same evaluation batches: 836.90 against 850.58 at step 500 (a lead of 0.0162 nats) and 423.43 against 428.60 at step 1,000 (0.0121), at about 1.30 s per step; the run should end on about 2026-12-27. **The calls WT1 to WT4 (§4) were proposed by the agent and confirmed by the author on 2026-12-24, as written, before launch; they are binding.** The settings file, its dry run and the CPU build are done (§6).

---

## Contents

1. [The arm](#1-the-arm)
2. [Why it runs](#2-why-it-runs)
3. [What the 0.53B runs say](#3-what-the-053b-runs-say)
4. [The calls](#4-the-calls)
5. [Cost and queue](#5-cost-and-queue)
6. [Before launch](#6-before-launch)
7. [How the outcomes read](#7-how-the-outcomes-read)

---

## 1. The arm

PMX-K16-2B is SR2-2B with the wells of PMX-K16 added and nothing else changed. Each token carries occupations of $K = 16$ Poisson modes, and each mode defines a quadratic well in the state space; the exact damped flow integrates the wells' quadratic together with the low-rank stiff part of $V_{\theta}$ ([Exact_Integration_of_Poisson_Mode_Wells_PMX.md](../Exact_Integration_of_Poisson_Mode_Wells_PMX.md)). Everything else is SR2-2B's:

- two layers and width 384, with untied embeddings, and the pair force $V_{\phi}$ with its live gradient;
- the damped-flow step;
- 130,000 steps of 32 sequences of 512 tokens, with warmup to step 6,500, the peak learning rate to step 84,500 and decay to the floor at step 130,000;
- seed 0, the ladder's 2B-token pool, the batch sampler and the evaluation batches, so that the two runs are evaluated on the same windows at the same steps.

At 0.53B tokens the same model settled at 54.24, 7.0% below SR2's 58.32. SR2-2B settled at 48.58.

**Why the pair force stays in.** SR2-2B, the only two-layer model trained on 2.13B tokens, has it. With the pair force in, the wells are the one difference between the arm and its reference. Without it, the gap at 2.13B would mix the wells with the pair force's removal. At 0.53B tokens the pair force left the wells' gain unchanged: 7.0% with it (PMX-K16 against SR2) and 7.35% without (PMX-K16-NP against SR2-NP). So the arm can be set against the eight-layer arm, which has no pair force.

## 2. Why it runs

At 0.53B tokens the wells gained 7.0% at two layers and 1.46% at eight ([L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md)). At eight layers their paired gain peaks at step 1,500 and is gone by step 3,000, where SR2-NP-L8 has learned the same job without them ([Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md)). The competing-mechanisms note reads this as an addition at two layers that becomes a substitute at eight ([Competing_Mechanisms_Families_Dominance_and_Substitution.md](../Competing_Mechanisms_Families_Dominance_and_Substitution.md), §6.1).

Two things can take a mechanism's gain: depth, and training itself. At two layers the wells' lead also falls within the 0.53B run, from 0.145 nats at steps 8,000 to 10,000 to 0.073 at the settled value (§3). So the eight-layer result alone cannot say how much of the gain depth took and how much the tokens took. This run separates them:

- **If the two-layer gap holds at 2.13B,** more tokens do not take the wells' gain, and the loss at eight layers is depth's.
- **If it shrinks,** the tokens take part of it as well, and the eight-layer loss is the two together.

The run is for the substitution chart of the competing mechanisms, not for the parity plan: a two-layer model at 2.13B tokens lies far from FF14-2B (SR2-2B is 48.58 against 37.22).

## 3. What the 0.53B runs say

The lead $\lambda(s)$ is the difference of the two runs' validation losses at evaluation step $s$, SR2's minus PMX-K16's, positive when the wells are ahead. Both runs trained from step 0 at seed 0, so they share their evaluation batches. From the two `training_log.jsonl` files, by `scaleup/debug/lead_screen.py`, in windows of evaluations (both ends included; the spread is the population standard deviation). At 0.53B tokens the peak learning rate runs from step 1,625 to 21,125:

| steps | phase | evaluations | mean lead (nats) | spread (nats) |
| --- | --- | ---: | ---: | ---: |
| 1,000 to 2,000 | warmup, then peak | 3 | +0.0230 | 0.0050 |
| 2,000 to 4,000 | peak | 5 | +0.0523 | 0.0171 |
| 4,000 to 6,000 | peak | 5 | +0.1065 | 0.0185 |
| 6,000 to 8,000 | peak | 5 | +0.1435 | 0.0092 |
| 8,000 to 10,000 | peak | 5 | +0.1448 | 0.0086 |
| 10,000 to 14,000 | peak | 9 | +0.1259 | 0.0077 |
| 14,000 to 18,000 | peak | 9 | +0.1142 | 0.0070 |
| 18,000 to 21,000 | peak | 7 | +0.0991 | 0.0066 |
| 21,500 to 25,000 | decay | 8 | +0.0908 | 0.0033 |
| 25,000 to 28,500 | decay | 8 | +0.0831 | 0.0046 |
| 28,500 to 32,500 | decay | 9 | +0.0753 | 0.0027 |
| settled (mean of the last three) | | | +0.0726 | |

The lead is positive at all 65 evaluations. It peaks at 0.156 nats at step 8,000, a perplexity 14% lower, and from there it falls in every window: by 0.046 nats over the rest of the peak-rate phase and by a further 0.027 over the decay. The decay gain, the mean log-perplexity of the evaluations at steps 19,000 to 21,000 minus the settled log-perplexity, is 0.165 nats for PMX-K16 against 0.193 for SR2. At eight layers there is no such fall: the wells' lead held between 0.009 and 0.016 nats from step 12,000 on, and the decay took none of it.

**Three forecasts for 2.13B tokens.** They differ in what the lead's fall follows. None is called; they are the basis of the calls' probabilities.

- **The steps, log-linearly.** A straight line in $\ln s$ through the evaluations from step 9,000 to 21,000 falls 0.053 nats per e-fold of steps. Carried to step 84,500, the end of the 2B run's peak rate, it gives a lead of 0.023 nats; keeping the 0.53B run's share through the decay, 0.73, gives a settled gap of 0.017 nats, a perplexity 1.7% lower.
- **The steps, as a power law.** A power of $s$ through the same evaluations has the exponent $-0.455$. At step 84,500 it gives 0.052 nats, and 0.038 settled, a perplexity 3.7% lower.
- **The fraction of the schedule.** If the lead follows the fraction of the run, not the steps, the 2B run repeats the 0.53B shape at four times the length and settles at the same 0.073 nats, 7.0% lower.

The two step clocks extrapolate a fit over 12,000 steps to 84,500; the fraction clock assumes that more tokens take nothing. The calls below bracket the three.

**The 2B run to step 19,000 (log of 2026-12-25).** Against SR2-2B at the same steps, from the console logs (`>>> EVAL` lines), the wells are ahead at all 38 evaluations. The lead rises through the 2B run's longer warmup, peaks at 0.140 nats at step 9,500, and falls from there: 0.131, 0.124, 0.115 and 0.106 nats in the windows of steps 7,000 to 10,000, 10,500 to 13,500, 14,000 to 16,500 and 17,000 to 19,500. At step 19,000 PMX-K16-2B reads 64.64 against 71.51, a perplexity 9.6% lower. From step 10,500 on, both runs at the peak learning rate, the lead equals the 0.53B run's at the same step to within 0.005 nats:

| steps | lead at 0.53B tokens (nats) | lead at 2.13B tokens (nats) |
| --- | ---: | ---: |
| 10,500 to 12,000 | +0.129 | +0.128 |
| 12,500 to 14,000 | +0.120 | +0.118 |
| 14,500 to 16,000 | +0.119 | +0.114 |
| 16,500 to 17,500 | +0.110 | +0.112 |
| 18,000 to 19,000 | +0.100 | +0.101 |

So far the lead follows the steps, not the fraction of the schedule: step 19,000 is 15% of the 2B run and was 58% of the 0.53B run, and under the fraction clock the lead would still be rising, to a peak near step 32,000. Refitted on the 2B evaluations from step 9,000 to 19,000, the log-linear clock falls 0.043 nats per e-fold of steps and gives 0.039 nats at step 84,500, about 0.028 settled with the 0.53B run's share of 0.73 through the decay; the power law has the exponent $-0.366$ and gives 0.060 at step 84,500, about 0.044 settled. Both extrapolate 10,000 steps of one seed and borrow the decay's share from 0.53B.

**The 2B run to step 88,500 (log of 2026-12-26).** The step clock did not hold past step 30,000. Against SR2-2B at the same steps, from the console logs, the wells are ahead at all 177 evaluations. The lead kept falling to a low of 0.094 nats over steps 25,500 to 30,000 (the lowest single evaluation is 0.084, at step 28,500), and then rose again for the rest of the peak-rate phase, to 0.146 nats over steps 80,500 to 84,500. It is still rising in the first evaluations of the decay, where the rate has fallen by 2%. Mean validation losses by window:

| steps | phase | evaluations | SR2-2B loss | PMX-K16-2B loss | mean lead (nats) | spread (nats) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 20,000 to 25,000 | peak | 11 | 4.2440 | 4.1462 | +0.0978 | 0.0032 |
| 25,500 to 30,000 | peak | 10 | 4.1972 | 4.1028 | +0.0944 | 0.0051 |
| 30,500 to 40,000 | peak | 20 | 4.1735 | 4.0761 | +0.0974 | 0.0046 |
| 40,500 to 50,000 | peak | 20 | 4.1342 | 4.0347 | +0.0995 | 0.0035 |
| 50,500 to 60,000 | peak | 20 | 4.1127 | 4.0043 | +0.1084 | 0.0060 |
| 60,500 to 70,000 | peak | 20 | 4.1150 | 3.9883 | +0.1267 | 0.0039 |
| 70,500 to 80,000 | peak | 20 | 4.1035 | 3.9711 | +0.1324 | 0.0059 |
| 80,500 to 84,500 | peak | 9 | 4.1059 | 3.9602 | +0.1457 | 0.0028 |
| 85,000 to 88,500 | decay, first steps | 8 | 4.1078 | 3.9588 | +0.1490 | 0.0033 |

- **Where the rise comes from.** From step 50,000 on, SR2-2B is close to flat at the peak rate: its window means move from 4.113 to 4.106, 0.007 nats over 34,000 steps. PMX-K16-2B goes on falling over the same steps, from 4.004 to 3.960, 0.044 nats. So the rise is SR2-2B stalling at the peak rate while the wells' model does not, not the wells gaining speed. The stall comes with the growth of SR2-2B's gradient noted in [Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §5: the median global gradient norm in its step lines is 0.43 to 0.48 up to step 55,000, 1.12 over steps 60,000 to 65,000 and 1.46 to 1.55 from 65,000 to 85,000, above the clip of 1.0 in 54% to 69% of steps. PMX-K16-2B's stays between 0.39 and 0.42 throughout, above 1.0 in at most 2% of steps. The lead's rise speeds up in the same windows: 0.100 over steps 45,500 to 50,000, 0.113 over 55,500 to 60,000, 0.127 over 60,500 to 65,000.
- **Against the forecasts.** Over steps 82,500 to 84,500 the lead is 0.148 nats (spread 0.002), a perplexity 13.7% lower (52.22 against 60.53). The step clocks refitted at step 19,000 gave 0.039 (log-linear) and 0.060 (power law) for step 84,500; the fraction clock gave the 0.53B shape, with a fall after the peak. None foresaw a lead that rises again.
- **What it means for the calls, as a projection only.** The calls are scored on the settled values. SR2-2B's decay gain is 0.220 nats. If the decay takes the 0.53B run's share of the lead (0.73 kept), the settled gap would be about 0.108 nats and the settled perplexity about 43.6: WT1, WT3 and WT4 would hit and WT2 would miss. If the decay takes none of it, about 41.9: WT1 and WT3 would hit, WT2 and WT4 would miss. WT2 hits only if PMX-K16-2B's decay gain stays below about 0.145 nats, two thirds of SR2-2B's: the decay would have to take back about the whole rise since step 30,000 and then the 0.53B share of the rest. That is possible if what the wells' model gained at the peak rate is gain that SR2-2B only collects in the decay, as the stall suggests, but at 0.53B the decay took only 27% of the lead. One seed; the decay has 41,500 steps to go.
- **A forecast, not a call.** The decay gain grew with the budget for both families that ran at both budgets: SR2 from 0.193 to 0.220 nats, GPT-2 from 0.341 to 0.368, by 0.027 each. Adding the same 0.027 to PMX-K16's 0.165 at 0.53B gives a decay gain of 0.192 and a settled perplexity of about 43.1; scaling SR2-2B's 0.220 by the 0.53B ratio of the two gains (0.165 to 0.193) gives 0.188 and about 43.3; keeping the 0.53B share of the lead gives about 43.6. One thing pulls the other way: part of SR2-2B's decay gain may be the decay undoing its gradient growth (its median gradient norm is 0.48 over the last 5,000 steps), and PMX-K16-2B has no such growth to undo, which would leave it a smaller decay gain and a higher settled perplexity. SR2-2B's own loss was no lower at step 96,000 than at the start of the decay, so the lead may still widen over the next 8,000 steps before the decay takes any of it. The estimate is about 43.5, most likely between 42.5 and 44.5, a settled gap near 0.11 nats, larger than the 0.073 at 0.53B tokens. On it WT1 and WT3 hit, WT2 misses, and WT4 is likely to hit but sits within about one and a half standard errors of the line.

## 4. The calls

Proposed on 2026-12-24 and confirmed by the author the same day, as written, before launch. The settled gap is $G = \ln(48.59 / S)$, where $S$ is PMX-K16-2B's settled perplexity (the mean of the last three evaluations' perplexities) and 48.59 is SR2-2B's. At 0.53B tokens the same gap is 0.0726 nats.

| call | prediction | threshold on PMX-K16-2B's settled perplexity | probability |
| --- | --- | --- | --- |
| WT1 | the wells are still ahead at 2.13B tokens: the gap is positive | below 48.59 | 85% |
| WT2 | the gap is smaller than at 0.53B tokens | above 45.19 | 75% |
| WT3 | the gap keeps at least half its 0.53B size | 46.86 or below | 45% |
| WT4 | the decay takes part of the lead, as at 0.53B: PMX-K16-2B's decay gain is below SR2-2B's | its decay gain below 0.220 nats | 70% |

**Reasoning.**

- **WT1.** All three forecasts of §3 leave the gap positive, the lowest at 0.017 nats. Against it: the log-linear clock carried further, and one seed.
- **WT2.** The lead fell in every window after step 10,000 at 0.53B tokens, through both the peak rate and the decay, and SR2 gained 16.7% from four times the tokens. Only the fraction clock keeps the gap whole.
- **WT3.** The power-law forecast lands just above half (0.038 against 0.036 nats), the log-linear one below it, the fraction clock above: a little under even.
- **WT4.** At 0.53B the wells lowered the decay gain by 0.028 nats. The decay gain is defined as for SR2-2B: the mean log-perplexity of the evaluations at steps 82,500 to 84,500 minus the settled log-perplexity ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §5). SR2-2B's is 0.220 nats.

**Reported, not called.** The lead curve over the whole run, with the step at which it falls below half its peak; the lead at steps 20,000 to 25,000, for comparison with the eight-layer arm's screen; the gap against both eight-layer pairs at 2.13B tokens.

## 5. Cost and queue

- **Speed.** SR2-2B ran at about 1.05 s per step with evaluations on an A100 80 GB. At eight layers the wells add about 0.15 s per layer per step on the rented A100 (3.45 s against 2.26), so about 1.35 s per step is expected: about 49 hours for 130,000 steps, about USD 77 at the rented card's rate. The first 500 steps measure it.
- **Queue (2026-12-24).** On the rented A100 80 GB: L8-PMX-K16-NP-2B to step 25,000, where it stops unless its screen value is at least 0.0165 nats, clearly above the 0.53B run's settled lead of 0.0147 (the author's amendment of 2026-12-24, before the screen; [L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md), §4); then this run; then FO-b-2B, SR2-2B's first-order twin (the author's decision of 2026-12-25, [FO_b_at_2B_Two_Layers.md](FO_b_at_2B_Two_Layers.md)); then SR2-mix-L8-2B to its screen at step 25,000. If the eight-layer run goes on, this run takes a Colab A100 instead, in about three sessions.
- **Drive.** The run has its own folder (§6). With the nine snapshots, the 7,500-step grid and a full checkpoint at every new best, as for SR2-2B, about 80 GB.

## 6. Before launch

**Done on 2026-12-24.**

- **Settings.** `scaleup/run_settings/pmx_k16_l2_2b.py`: SR2's six changes from the notebook's defaults (`REVERSE_CHANNEL = False`, `VPHI_GRAD_PATH = 'live'`, `XI_GRAD_PATH = 'live'`, `LOWRANK_DAMPED_FLOW = True`, `VPHI_ANALYTIC_FORCE = True`, `LAYER_CHECKPOINT = False`), PMX-K16's two wells settings (`POISSON_MODES = 16`, `POISSON_WELLS_EXACT = True`), SR2-2B's `LADDER_STEPS = 130_000` and nine snapshots, and `EVAL_LAYER_CHECKPOINT = True`, which recomputes the layers during evaluation only and changes no arithmetic.
- **The tag.** Executed locally, SR2-2B's six changes with its step count reproduce SR2-2B's tag exactly, and the settings file gives `…norc_vplive_xilive_pm16_pmx16_sr2_st130000_L2probe…idt4_lr0p0012_noattn`: PMX-K16's tag at 0.53B with `st130000`, a folder of its own.
- **The build.** A CPU build through the notebook's Cells 0 to 5b gives 76,578,318 parameters, PMX-K16's count at 0.53B; SR2-2B's settings built the same way give 76,572,110, its own count. One training forward and backward pass on two windows of 512 validation tokens is finite: loss 7.5149 and gradient norm 1.203, against 7.5145 and 1.067 for SR2-2B.

**At launch.**

- The batch must be 16 by 2, as in SR2-2B, or the evaluations are no longer paired: Cell 5 must print `Auto batch: 16 x accum=2`.
- At step 50 the learning rate is 9.23e-06 and the training loss near SR2-2B's 7.6356.
- The first evaluation, at step 500, near SR2-2B's 850.58: at 0.53B tokens the wells' lead was 0.006 nats there.
- The settings file must be pushed before the VM's dry run.

## 7. How the outcomes read

| outcome | settled gap at 2.13B tokens | reading for the substitution chart |
| --- | --- | --- |
| the gap holds | near 0.073 nats | more tokens do not take the wells' gain; depth took it at eight layers |
| the gap shrinks to about half | near 0.036 nats | the tokens take part of it, more slowly than depth |
| the gap closes | near zero | the tokens take it too: given time, the two-layer model learns the wells' job, as eight layers do by step 3,000 |

With one seed, a gap within about 0.01 nats of a boundary is read as a tie between the two neighbouring rows.
