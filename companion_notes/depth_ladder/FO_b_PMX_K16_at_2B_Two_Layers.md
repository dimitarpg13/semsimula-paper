# FO-b-PMX-K16 at 2B Tokens: the First-Order Twin of PMX-K16-2B

**What this note is.** The plan for FO-b-PMX-K16-2B: PMX-K16-2B, the two-layer conservative model with the pair force and sixteen exact Poisson-mode wells, trained as a true first-order gradient flow on 2.13B tokens. It sets out why the arm runs, what the runs so far say, the calls, the cost and the checks done before launch. The same pair at 0.53B tokens is PMX-K16 and FO-b-PMX-K16, the protocol's FO-b-PM16-PMX16 ([First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §9). The second-order twin at 2.13B tokens is PMX-K16-2B ([PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md)); the first-order model without wells at that budget is FO-b-2B ([FO_b_at_2B_Two_Layers.md](FO_b_at_2B_Two_Layers.md)).

**Status 2026-12-29: running.** Launched on 2026-12-29 on the rented A100 80 GB (§5), from scratch, at commit `1dbf1a14`; it should end on 2026-12-31. Its first logged step retraces PMX-K16-2B: a training loss of 7.6341 at step 50 against 7.6344, at the same learning rate, with a batch of 16 by 2 and 76,578,318 parameters. The author scheduled the run on 2026-12-28. The settings file, its dry run and the CPU build are done (§6). **The calls FK1 to FK6 (§4) were proposed by the agent and confirmed by the author on 2026-12-28, as written, before launch; they are binding.**

---

## Contents

1. [The arm](#1-the-arm)
2. [Why it runs](#2-why-it-runs)
3. [What the runs so far say](#3-what-the-runs-so-far-say)
4. [The calls](#4-the-calls)
5. [Cost and queue](#5-cost-and-queue)
6. [Before launch](#6-before-launch)
7. [How the outcomes read](#7-how-the-outcomes-read)

---

## 1. The arm

FO-b-PMX-K16-2B is PMX-K16-2B with one switch, `FIRST_ORDER_OVERDAMPED = True`, as FO-b-PMX-K16 is PMX-K16 with that switch at 0.53B tokens. The second-order layer step integrates one quadratic exactly, as a damped oscillation: the low-rank stiff modes of $V_{\theta}$ together with the wells' quadratic ([Exact_Integration_of_Poisson_Mode_Wells_PMX.md](../Exact_Integration_of_Poisson_Mode_Wells_PMX.md)). The first-order step treats the same quadratic exactly too, as an exponential relaxation over each half of the step, and between the two halves every other force $f$ takes one gradient step at the midpoint,

$$
h \leftarrow h + \frac{\Delta t^{2}}{2m} f(h) .
$$

No velocity exists: each step reads one past state, where the second-order step reads two. The step needs one force evaluation per layer, as the second-order step does; it adds no parameter, and the damping $\gamma$ is unused. The code is `_overdamped_step` in `notebooks/conservative_arch/parf/model_parf_multixi.py`; the definitions are in [Code_Set_First_vs_Second_Order.md](Code_Set_First_vs_Second_Order.md), §1.

Everything else is PMX-K16-2B's:

- two layers, $\Delta t = 4$, width 384, untied embeddings, the pair force with its live gradient, the five context channels, sixteen Poisson modes with their wells integrated exactly, no attention block; 76,578,318 parameters;
- 130,000 steps of 32 sequences of 512 tokens, 2.13B tokens, from scratch;
- the WSD schedule with a peak learning rate of $1.2 \times 10^{-3}$: warmup to step 6,500, the peak to step 84,500, a cosine decay to step 130,000;
- seed 0, the ladder's 2B-token pool and validation file, a batch of 16 with two accumulation steps, so the two runs see the same batches and are evaluated on the same windows at the same steps;
- the nine snapshots at steps 6,500, 16,500, 32,500, 48,500, 65,000, 84,500, 97,500, 113,500 and 130,000.

## 2. Why it runs

**It is the fourth corner.** The comparison crosses the order of the dynamics with the wells. At 0.53B tokens and two layers all four runs exist. At 2.13B tokens three have finished:

| | second order, no wells | first order, no wells | second order, 16 wells | first order, 16 wells |
| --- | ---: | ---: | ---: | ---: |
| 0.53B tokens | SR2: 58.32 | FO-b-OWT: 61.16 | PMX-K16: 54.24 | FO-b-PMX-K16: 53.73 |
| 2.13B tokens | SR2-2B: 48.59 | FO-b-2B: 49.84 | PMX-K16-2B: 43.34 | FO-b-PMX-K16-2B: this run |

**The first-order question is decided with wells.** At 0.53B tokens the second-order core without wells settles 4.9% below its first-order twin. With wells the first-order twins are level or slightly ahead: by 1.1% at 64 wells, 0.9% at 16 and 1.6% at 2. The series reads this as memory substitution: a second-order step reads two past states and a first-order step one, and where the wells carry at least that memory the advantage of the velocity disappears ([First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §8). The claim was registered for 2.13B tokens on 2026-10-22 as the call MS4, for the pair with 64 wells, and no pair with wells has run at that budget. FO-b-2B tested only the half of the claim without wells: it settled 2.6% above SR2-2B, against 4.9% at 0.53B tokens ([FO_b_at_2B_Two_Layers.md](FO_b_at_2B_Two_Layers.md), §8).

**The wells' lead grew with tokens in second order.** PMX-K16-2B settled 0.114 nats below SR2-2B, against 0.073 at 0.53B tokens ([PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md), §8). At 0.53B tokens the wells gained more in first order than in second: 0.130 nats against 0.073. If that holds at 2.13B tokens, the first-order model with wells is the best two-layer conservative model at that budget, and it has no velocity.

**Part of the wells' lead at 2.13B is the reference stalling.** SR2-2B is close to flat at the peak learning rate from step 50,000 on, and from step 65,000 its gradient norm is above the clip in more than half its steps; PMX-K16-2B does not stall. This run and FO-b-2B say whether that belongs to the second-order core without wells or to both orders (§3.2).

**A 0.53B result need not hold.** At eight layers the wells were 0.0147 nats ahead at 0.53B tokens and 0.0148 nats behind at the step-25,000 screen of the 2.13B run ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md), §4). The first-order lead with wells, 0.009 nats at 0.53B tokens, is smaller than that swing.

## 3. What the runs so far say

All readings are from the runs' console logs: the `>>> EVAL` lines for the validation loss, and the step lines, printed every 50 steps, for the global gradient norm before clipping. The runs of a pair share their evaluation batches. A gap is the first-order model's validation loss minus the second-order model's at the same step, positive when first order is behind; a window's value is the mean over its evaluations, both ends included.

### 3.1 The 0.53B pair with sixteen wells

FO-b-PMX-K16 against PMX-K16, 65 evaluations each. The 0.53B schedule warms up to step 1,625, holds the peak to step 21,125 and decays to step 32,500. The no-wells pair, FO-b-OWT against SR2, is beside it ([FO_b_at_2B_Two_Layers.md](FO_b_at_2B_Two_Layers.md), §3).

| steps | phase | gap with 16 wells (nats) | gap without wells (nats) |
| --- | --- | ---: | ---: |
| 500 to 2,000 | warmup and early peak | −0.013 | −0.022 |
| 2,000 to 4,000 | peak | −0.023 | −0.038 |
| 4,000 to 8,000 | peak | −0.016 | −0.047 |
| 8,000 to 12,000 | peak | −0.011 | −0.008 |
| 12,000 to 16,000 | peak | −0.011 | +0.038 |
| 16,000 to 19,000 | peak | −0.010 | +0.032 |
| 19,000 to 21,000 | end of the peak | −0.012 | +0.029 |
| 21,500 to 25,000 | decay | −0.014 | +0.025 |
| 25,000 to 28,500 | decay | −0.011 | +0.036 |
| 28,500 to 32,500 | decay | −0.009 | +0.048 |

| reading | PMX-K16 | FO-b-PMX-K16 |
| --- | ---: | ---: |
| end of the stable phase (mean perplexity, steps 19,000 to 21,000) | 63.98 | 63.23 |
| settled perplexity (mean of the last three evaluations) | 54.24 | 53.73 |
| decay gain (nats) | 0.165 | 0.163 |
| median gradient norm, steps 16,000 to 21,000 | 0.51 | 0.45 |

- **With wells the first-order model is ahead at all 65 evaluations.** Without wells it leads to step 10,500 and is behind from step 11,000 on.
- **The lead is flat.** From step 8,000 to the end it stays between 0.009 and 0.014 nats, through the peak rate and the decay. The decay takes 0.002 nats of it: the two decay gains differ by that much, which is within the evaluation noise of one window.
- **The wells' gain by order.** The settled loss without wells minus the settled loss with them is 0.073 nats in second order (SR2 to PMX-K16) and 0.130 in first order (FO-b-OWT to FO-b-PMX-K16); at the end of the stable phase, 0.100 and 0.141.

### 3.2 The three corners at 2.13B tokens

SR2-2B, PMX-K16-2B and FO-b-2B are complete (260 evaluations each); FO-b-2B's result is in its own note ([FO_b_at_2B_Two_Layers.md](FO_b_at_2B_Two_Layers.md), §8). The wells' lead is SR2-2B's loss minus PMX-K16-2B's. The schedule warms up to step 6,500, holds the peak to step 84,500 and decays to step 130,000.

| steps | phase | FO-b-2B's gap to SR2-2B (nats) | wells' lead in second order (nats) |
| --- | --- | ---: | ---: |
| 500 to 5,000 | warmup | −0.029 | +0.033 |
| 5,500 to 10,000 | warmup, then peak | −0.054 | +0.117 |
| 10,500 to 20,000 | peak | +0.052 | +0.115 |
| 20,500 to 32,500 | peak | +0.040 | +0.096 |
| 33,000 to 50,000 | peak | +0.035 | +0.099 |
| 50,500 to 65,000 | peak | +0.026 | +0.115 |
| 65,500 to 82,000 | peak | +0.031 | +0.132 |
| 82,500 to 84,500 | end of the peak | +0.029 | +0.148 |
| 85,000 to 95,000 | decay | +0.020 | +0.150 |
| 95,500 to 105,000 | decay | +0.011 | +0.153 |
| 105,500 to 116,000 | decay | +0.017 | +0.134 |
| 116,500 to 130,000 | decay | +0.023 | +0.120 |

The median gradient norm of the step lines, with the share of them above the clip of 1.0 in brackets:

| steps | SR2-2B | FO-b-2B | PMX-K16-2B |
| --- | ---: | ---: | ---: |
| 10,500 to 20,000 | 0.36 (0%) | 0.56 (10%) | 0.57 (3%) |
| 20,500 to 32,500 | 0.41 (0%) | 0.48 (1%) | 0.45 (1%) |
| 33,000 to 50,000 | 0.45 (2%) | 0.61 (13%) | 0.41 (0%) |
| 50,500 to 65,000 | 0.59 (22%) | 0.79 (35%) | 0.39 (0%) |
| 65,500 to 84,500 | 1.48 (67%) | 0.90 (40%) | 0.41 (1%) |
| 85,000 to 95,000 | 1.80 (71%) | 0.77 (28%) | 0.41 (0%) |
| 95,500 to 105,000 | 1.62 (71%) | 0.75 (28%) | 0.41 (0%) |
| 105,500 to 116,000 | 1.05 (51%) | 0.71 (20%) | 0.41 (0%) |
| 116,500 to 130,000 | 0.53 (14%) | 0.65 (12%) | 0.39 (0%) |

- **Before the decay the no-wells gap did not change with the tokens.** At the end of the stable phase FO-b-2B is 0.029 nats behind SR2-2B (62.31 against 60.54), the same 0.029 as the 0.53B pair at the end of its stable phase. FO-b-2B again leads early, to about step 10,000, and is behind from there.
- **The decay differs.** At 0.53B tokens the decay widened the no-wells gap, from 0.029 to 0.048 nats. At 2.13B tokens it did not: the gap fell to 0.011 nats over steps 95,500 to 105,000, rose again to 0.023 over the last window, and settled at 0.026 nats, 0.003 below its level at the end of the stable phase.
- **Both models without wells grow their gradient at the peak rate, the first-order one less.** Over steps 65,500 to 84,500 the median is 1.48 for SR2-2B and 0.90 for FO-b-2B, against 0.41 for PMX-K16-2B. So the growth is not the velocity's alone, and the wells remove it in second order. At 0.53B tokens no arm shows it, and FO-b-PMX-K16's gradient is at or below PMX-K16's in every window.

### 3.3 Three forecasts

The settled gap of this pair is $G = \ln(S / 43.34)$, where $S$ is FO-b-PMX-K16-2B's settled perplexity and 43.34 is PMX-K16-2B's; it is negative when first order is ahead. At 0.53B tokens it is $-0.009$ nats. None of the three forecasts is called; they are the basis of the calls' probabilities. Two of them use FO-b-2B's settled gap to SR2-2B, 0.026 nats (49.84 against 48.58). The calls of §4 were confirmed while FO-b-2B was training, on an assumed gap of 0.02 to 0.03 nats; the forecasts are stated here with the settled value.

- **The 0.53B gap carries.** $G = -0.009$ nats, a settled perplexity of about 42.9. The no-wells pair supports it before the decay, where its gap was the same at both budgets.
- **The no-wells pair's change carries.** From 0.53B to 2.13B tokens the no-wells gap moves from 0.048 to 0.026 nats, by 0.022 nats in first order's favour. The same change here gives $G = -0.031$ nats, about 42.0.
- **The wells' gain scales in first order as in second.** In second order the wells' gain grew by the factor 1.57 (from 0.073 to 0.114 nats). The same factor on first order's 0.130 gives 0.203 nats below FO-b-2B's 49.84, about 40.7, and $G = -0.063$ nats.

All three leave first order ahead. Against them stands the eight-layer reversal of §2: a lead of 0.009 nats at 0.53B tokens, at one seed, is a small base to extrapolate from.

## 4. The calls

**Proposed by the agent and confirmed by the author on 2026-12-28, as written, before launch.** Definitions, as for the other 2B runs ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §5):

- **settled perplexity** $S$: the mean of the last three evaluations' perplexities (steps 129,000, 129,500 and 130,000); PMX-K16-2B's is 43.34;
- **end of the stable phase**: the mean perplexity of the five evaluations at steps 82,500 to 84,500; PMX-K16-2B's is 52.23;
- **decay gain**: the log of the end-of-stable perplexity over the settled perplexity; PMX-K16-2B's is 0.186 nats (0.1865 to four places);
- **gradient norm**: the `grad=` value of the step lines, the global norm before clipping, printed every 50 steps.

| call | prediction | threshold | called |
| --- | --- | --- | ---: |
| FK1 | first order is not behind by more than 2% | settled 44.21 or below | 85% |
| FK2 | first order is ahead | settled below 43.34 | 70% |
| FK3 | first order is ahead by more than 2% | settled below 42.49 | 35% |
| FK4 | first order is ahead before the decay | end of the stable phase below 52.23 | 70% |
| FK5 | the decay favours second order: PMX-K16-2B's decay gain exceeds this run's | this run's decay gain below 0.1865 nats | 55% |
| FK6 | the wells keep the first-order gradient from growing | median gradient norm over steps 65,500 to 84,500 below 0.60 | 70% |

**Reasoning.**

- **FK1** is the memory-substitution claim at 2.13B tokens for sixteen wells: with wells, the model without a velocity is not worse beyond the noise. The seed spread is not measured, and 2% stands in for it, as in the series' call MS2e at 0.53B tokens. The thresholds are 43.34 times 1.02 and 43.34 divided by 1.02.
- **FK2 and FK3.** All three forecasts of §3.3 are below 43.34, and two of the three are below 42.49. Against them: one seed, a 0.53B lead of 0.009 nats, and the eight-layer reversal.
- **FK4.** At 0.53B tokens the first-order model led at every evaluation, by 0.012 nats at the end of the stable phase, and the no-wells gap at the end of the stable phase did not move with the tokens.
- **FK5.** At 0.53B tokens the second-order model gained more in the decay in the three pairs read, by 0.019 nats without wells, 0.016 with two wells and 0.002 with sixteen; at 2.13B tokens the no-wells pair's decay has so far gone the other way. A little above even.
- **FK6.** PMX-K16-2B's median over those steps is 0.41, FO-b-2B's 0.90 and SR2-2B's 1.48 (§3.2). The threshold separates a gradient like PMX-K16-2B's from one like FO-b-2B's.

**The registered calls.** MS4 (the first-order twin within the seed spread of PMX at 2B, 50%) and the second pair's halves of TL3, TL4 and TL5, with TL7 to TL10, were registered on 2026-10-22 for the pair with 64 wells, PMX-2B and FO-b-PMX-2B ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §2). This pair has 16 wells, so they stay open as registered and are not scored on it. FK1 states MS4's content for 16 wells, one-sided.

**Reported, not called.**

- The gap to PMX-K16-2B by window over the whole run, as in §3.1.
- The wells' gain in first order at 2.13B tokens, the log of FO-b-2B's settled perplexity over this run's, against the second-order 0.114 nats and the 0.53B values of 0.130 and 0.073.
- The diagnostic cells on the best checkpoint, as for PMX-K16-2B ([PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md), §9): the stiffness of the stiff modes, the step against the geodesic, the wells' tuning. At 0.53B tokens the first-order twins replaced the velocity with more pair-force coupling and a stiffer landscape at the second layer (M2 and M3 of [First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §9); the same readings say whether that holds here.
- The per-layer flow with the wells live ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md)), on the best checkpoint.

## 5. Cost and queue

- **Speed.** PMX-K16-2B ran at 1.33 s per step with evaluations on the rented A100 80 GB. At 0.53B tokens the first-order twin was 4.8% faster than PMX-K16 (42,441 s against 44,567 s at step 32,000). So 1.27 to 1.33 s per step is expected: 46 to 48 hours for 130,000 steps, about USD 71 to 75 at the rented card's rate. The first evaluations measure it.
- **Queue (2026-12-28).** On the rented A100 80 GB, after FO-b-2B, which has finished: SR2-NC-PFK64 at 0.53B tokens, which stops at its step-15,000 rule or runs to step 32,500 ([02_Top_K_64_Arm.md](../pair_force_without_content/02_Top_K_64_Arm.md)); then this run; then SR2-mix-L8-2B to its screen at step 25,000.
- **No screen.** The calls read the end of the stable phase and the settled values. The no-wells pair's gap moved by 0.02 nats inside the decay (§3.2), so no earlier reading decides them, and the run goes to step 130,000.
- **Drive.** The run has its own folder (§6). With the nine snapshots, the 7,500-step grid and a full checkpoint at every new best, as for PMX-K16-2B, about 80 GB.

## 6. Before launch

**Done on 2026-12-28.**

- **Settings.** `scaleup/run_settings/fo_b_pmx_k16_2b.py`: PMX-K16-2B's eleven settings (`scaleup/run_settings/pmx_k16_l2_2b.py`) and `FIRST_ORDER_OVERDAMPED = True`. The eleven are SR2's six changes from the notebook's defaults (`REVERSE_CHANNEL = False`, `VPHI_GRAD_PATH = 'live'`, `XI_GRAD_PATH = 'live'`, `LOWRANK_DAMPED_FLOW = True`, `VPHI_ANALYTIC_FORCE = True`, `LAYER_CHECKPOINT = False`), the two wells settings (`POISSON_MODES = 16`, `POISSON_WELLS_EXACT = True`), SR2-2B's `LADDER_STEPS = 130_000` and nine snapshots, and `EVAL_LAYER_CHECKPOINT = True`, which recomputes the layers during evaluation only and changes no arithmetic.
- **The tag.** The runner's dry run gives `…norc_vplive_xilive_pm16_pmx16_sr2_fob_st130000_L2probe…idt4_lr0p0012_noattn`: FO-b-PMX-K16's tag with `st130000`, a folder of its own, and it matches the settings file's expected tag.
- **The build.** A CPU build through the notebook's Cells 0 to 5b gives 76,578,318 parameters, PMX-K16-2B's count. One training forward and backward pass on two windows of 512 validation tokens is finite: loss 7.5149 and gradient norm 1.226, against 7.5149 and 1.203 for PMX-K16-2B. The built model has `first_order_overdamped = True`; on the same weights, switching it off changes the loss by $4.0 \times 10^{-5}$ nats, so the switch acts, and acts little at initialisation, where the forces are small.

**At launch.**

- The batch must be 16 by 2, as in PMX-K16-2B, or the evaluations are no longer paired: Cell 5 must print `Auto batch: 16 x accum=2`.
- Cell 5b must print both the Poisson-mode block with `WELLS INTEGRATED EXACTLY` and the block `FO-b -- TRUE FIRST ORDER`.
- At step 50 the learning rate is $9.23 \times 10^{-6}$, and the training loss is near PMX-K16-2B's 7.6344.
- The first evaluations near PMX-K16-2B's: 836.90, 423.43, 291.65 and 221.16 at steps 500 to 2,000. At 0.53B tokens the first-order model was 0.013 nats below PMX-K16 on average there, so values a little below these are expected.
- The settings file must be pushed before the VM's dry run.

## 7. How the outcomes read

The settled gap $G$ of §3.3, against its 0.53B value of $-0.009$ nats:

| outcome | settled perplexity | reading |
| --- | --- | --- |
| first order clearly ahead | below 42.49 | with wells and the tokens, the model without a velocity is the better one, and the best two-layer conservative model at 2.13B tokens; FK1, FK2 and FK3 hit |
| a tie | 42.49 to 44.21 | the 0.53B verdict carries: with wells the velocity is not needed; FK1 hits, FK2 by the sign of a gap inside the noise |
| first order behind | above 44.21 | the substitution seen at 0.53B tokens does not hold with more tokens: the velocity gives something the wells do not; FK1 misses |

With one seed, a value within about 1% of a boundary is read as a tie between the two neighbouring rows.

**With FO-b-2B, the four corners give an interaction.** The order gap without wells, FO-b-2B against SR2-2B, minus the order gap with wells, this run against PMX-K16-2B, is what the wells are worth to first order beyond what they are worth to second. At 0.53B tokens it is 0.057 nats (0.048 plus 0.009). At 2.13B tokens its first term is 0.026 nats. A value near that at 2.13B tokens says the substitution holds with the tokens; a value near zero says the wells help both orders alike and the first-order deficit is theirs to keep. FK4 and FK5 then say whether the pair's gap is made before the decay or in it, and FK6 whether the wells steady first-order training as they steady second-order training.
