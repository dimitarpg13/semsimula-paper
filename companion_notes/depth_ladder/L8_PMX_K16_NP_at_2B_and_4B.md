# L8-PMX-K16-NP at 2B and 4B Tokens: the Wells at Eight Layers

**What this note is.** The plan for L8-PMX-K16-NP-2B, the eight-layer conservative model SR2-NP-L8 with the sixteen exact Poisson-mode wells, trained at 2.13B tokens and continued to 4.26B. It sets out why the arm runs, its own screen at step 25,000, the calls, the cost and the queue. The parent plan is [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md). The same model at 0.53B tokens is [L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md). The companion arm with the mixture pair force is [SR2_mix_L8_at_2B_and_4B.md](SR2_mix_L8_at_2B_and_4B.md), whose definitions this note uses.

**Status 2026-12-24: running; it goes past step 25,000 only if the lead has clearly widened.** Launched on the rented A100 80 GB on 2026-12-24 at 11:32 UTC, after FF14-4B; step 25,000 falls about 26 hours later. On 2026-12-24, before the screen, the author amended the rule: the run continues to step 130,000 only if the screen value is at least 0.0165 nats, clearly above the 0.53B run's settled lead of 0.0147, and stops at step 25,000 otherwise (§4). If it stops, the two-layer wells run [PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md) takes the card next; if it goes on, that run moves to a Colab A100 beside it (§7). LW5 and LW6 are scored on the screen value as written; LW7 and LW8 only if the run goes on and finishes. The author confirmed the plan, the screen and the calls LW5 to LW8 on 2026-12-23, before the arm was set up. FF14-2B settled at 37.22, which puts the screen's threshold at 0.0145 nats. The settings file, the CPU build and the screen script are done and checked (§8).

---

## Contents

1. [The arm](#1-the-arm)
2. [Why it runs](#2-why-it-runs)
3. [What the 0.53B run says](#3-what-the-053b-run-says)
4. [The screen at step 25,000](#4-the-screen-at-step-25000)
5. [The calls](#5-the-calls)
6. [The 4B continuation](#6-the-4b-continuation)
7. [Cost and queue](#7-cost-and-queue)
8. [Before launch](#8-before-launch)
9. [How the outcomes read](#9-how-the-outcomes-read)

---

## 1. The arm

L8-PMX-K16-NP-2B is SR2-NP-L8-2B with the wells of PMX-K16-NP added and nothing else changed. Each token carries occupations of $K = 16$ Poisson modes, and each mode defines a quadratic well in the state space. The wells' quadratic at the start of each step joins the low-rank stiff part of $V_{\theta}$ in the exact damped flow, so the step integrates them exactly ([L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md), §1). The model has no pair force. Everything else is SR2-NP-L8-2B's:

- eight layers and width 384, with untied embeddings;
- the damped-flow step;
- 130,000 steps of 32 sequences of 512 tokens, with warmup to step 6,500, the peak rate to step 84,500 and decay to step 130,000;
- the ladder's 2B token pool, the batch sampler and the evaluation batches.

At 0.53B tokens the same model settled at 48.55, 1.46% below SR2-NP-L8's 49.27.

## 2. Why it runs

SR2-NP-L8-2B lacks the gain $g^{\ast} = \ln(38.90 / (1.03 \times S_{\mathrm{FF}}))$ for the parity tolerance of 1.03 against FF14-2B, where $S_{\mathrm{FF}}$ is FF14-2B's settled perplexity ([SR2_mix_L8_at_2B_and_4B.md](SR2_mix_L8_at_2B_and_4B.md), §2). FF14-2B settled at $S_{\mathrm{FF}} = 37.22$, so it is 0.0145 nats, about 1.5%.

- **A settled gain at eight layers.** The wells gave 1.46% at 0.53B tokens, about the size of $g^{\ast}$, and the gain held through the decay of the learning rate (§3). The mixture pair force has a gain at two layers only.
- **Why without the pair force.** With the wells present, the pair force is worth nothing measurable at two layers: PMX-K16-NP against PMX-K16, −0.06% ([Stage3f_PMX_K16_Without_Pair_Force.md](../productization/Stage3f_PMX_K16_Without_Pair_Force.md), §7). A model with both the wells and the mixture pair force is therefore not run. The mixture's own arm measures the pair force at depth.
- **What it does not settle.** The gain was 7.3% at two layers and 1.46% at eight, so depth took most of it. Whether more tokens take the rest is what the run measures.

## 3. What the 0.53B run says

The lead $\lambda(s)$ is defined as in [SR2_mix_L8_at_2B_and_4B.md](SR2_mix_L8_at_2B_and_4B.md), §3, here between L8-PMX-K16-NP and SR2-NP-L8 at 0.53B tokens: the difference of their validation losses at evaluation step $s$, positive when the wells are ahead. The two runs share their evaluation batches. From the two `training_log.jsonl` files, in windows of evaluations; the stable phase runs from step 1,625 to 21,125:

| steps | share of the stable phase | mean lead (nats) | spread (nats) |
| --- | ---: | ---: | ---: |
| 1,000 to 2,000 | warmup | +0.0415 | 0.0107 |
| 2,000 to 4,000 | 0.02 to 0.12 | +0.0168 | 0.0108 |
| 4,000 to 6,000 | 0.12 to 0.22 | −0.0044 | 0.0052 |
| 6,000 to 8,000 | 0.22 to 0.33 | −0.0052 | 0.0025 |
| 8,000 to 10,000 | 0.33 to 0.43 | +0.0012 | 0.0046 |
| 10,000 to 12,000 | 0.43 to 0.53 | +0.0055 | 0.0037 |
| 12,000 to 14,000 | 0.53 to 0.63 | +0.0120 | 0.0020 |
| 14,000 to 16,000 | 0.63 to 0.74 | +0.0139 | 0.0043 |
| 16,000 to 18,000 | 0.74 to 0.84 | +0.0156 | 0.0051 |
| 18,000 to 21,000 | 0.84 to 0.99 | +0.0086 | 0.0081 |
| decay, 21,500 to 25,000 | | +0.0147 | 0.0028 |
| decay, 25,000 to 28,500 | | +0.0130 | 0.0025 |
| decay, 28,500 to 32,500 | | +0.0140 | 0.0025 |
| settled (mean of the last three) | | +0.0147 | |

The early lead goes by step 4,000, the wells fall behind until step 8,000, and the lead opens again from step 10,000. From step 12,000 on it stays between 0.009 and 0.016 nats, and the decay does not take it: the settled lead, 0.0147, equals the mean over steps 12,000 to 18,000, 0.0138, within the windows' spread. This is the opposite of the mixture at two layers, whose decay took two fifths to three fifths of its lead.

**The 2B run to step 9,000 (log of 2026-12-24).** Against SR2-NP-L8-2B at the same steps (the same schedule, with warmup to step 6,500), the lead is +0.001 nats at step 500. It rises to +0.060 at steps 2,500 and 3,000, a perplexity 5.9% lower, and falls to +0.006 at the end of the warmup. It is near zero at steps 7,000 and 7,500, and negative at 8,000, 8,500 and 9,000 (−0.008, −0.013 and −0.005 nats, a perplexity 0.5% to 1.3% higher). The 0.53B run had the same shape: a lead of up to +0.057 at step 1,500, gone by step 4,500, behind from 4,500 to 8,000 by at most 0.009 nats, and ahead again from step 10,000. At two layers there is no such stretch: PMX-K16-NP led SR2-NP at all 65 evaluations of its 0.53B run, by 0.008 to 0.143 nats (most at step 9,500, a perplexity 13% lower), and settled 7.35% below it. In both eight-layer runs the early lead peaks between steps 1,500 and 3,000, the steps by which, in the 0.53B checkpoints, SR2-NP-L8 has caught up the wells' head start without them ([Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md)). So the 2B run's dip is the one the 0.53B run shows. Whether its lead opens again by steps 20,000 to 25,000 is what the screen reads (§4).

## 4. The screen at step 25,000

The screen value $\Lambda$ is the mean lead over the eleven evaluations from step 20,000 to step 25,000, against SR2-NP-L8-2B at the same evaluations, as in [SR2_mix_L8_at_2B_and_4B.md](SR2_mix_L8_at_2B_and_4B.md), §4.

**The rule.** The run continues to step 130,000 if $\Lambda \ge g^{\ast}$, and stops after the evaluation and the full checkpoint at step 25,000 otherwise.

**Amended on 2026-12-24, before the screen.** At 0.53B tokens the wells' gain at eight layers is the substitution the competing-mechanisms note describes ([Competing_Mechanisms_Families_Dominance_and_Substitution.md](../Competing_Mechanisms_Families_Dominance_and_Substitution.md), §6.1); whether more tokens take the gain as well is asked where it is large, at two layers ([PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md)). The author first decided that the run stops at step 25,000 in either case, then, the same day, that it goes on if its lead has widened against the 0.53B run, first with a bar at the 0.53B run's settled lead, 0.0147 nats, then with a bar at 0.0165. The run is worth its cost only if it shows early a clear advantage over SR2-NP-L8, one that argues against the wells' gain at eight layers shrinking further with tokens; a lead just above the 0.53B run's does not show that. The rule, in nats:

- **The run continues to step 130,000 if $\Lambda \ge 0.0165$, and stops after the evaluation and the full checkpoint at step 25,000 otherwise.**
- **Why 0.0165.** The 0.53B run's lead was 0.0125 at the same count of peak-rate steps (steps 15,500 to 20,000), 0.01456 at the same steps (20,000 to 25,000; standard error 0.0011) and 0.0147 settled. A screen value of 0.0165 is 1.32 times the first, 1.13 times the second and 1.12 times the third, and lies 0.0019 above the 0.53B run's own screen value, about 1.8 of its standard errors. At 0.53B the settled lead was 1.07 to 1.2 times the lead of the stable phase (0.0147 against 0.0138 over steps 12,000 to 18,000 and 0.0122 over steps 12,000 to 21,000); if that repeats, 0.0165 projects to a settled lead of about 0.018 to 0.020 nats, a perplexity about 1.8% to 2.0% lower.
- **In perplexity.** Over the screen window SR2-NP-L8-2B reads about 59.3 (the geometric mean of the eleven evaluations), so the threshold is a perplexity about 0.99 lower, 1.66%. The rule is read in nats, as `scaleup/debug/lead_screen.py` computes it, with `--gstar 0.0165` (the script passes a value equal to the threshold).
- **What a pass would not show.** At 0.53B tokens the wells' gain fell from 7.3% at two layers to 1.46% at eight. A pass leaves that fall standing; it argues only against the gain at eight layers shrinking further with tokens. One seed: a settled gap near 2% against 1.46% is inside the unmeasured spread between seeds (about 3%).
- **How a stop reads.** A stop is what the 0.53B run predicts, so a stop by itself adds little to the reading of the wells at eight layers as a substitute (§6.1 of the competing-mechanisms note). The test is asymmetric: a pass, which the 0.53B pattern does not predict, would weigh against a lasting substitution more than a stop weighs for it. Where $\Lambda$ lands says more, with edges uncertain by about the standard error:
  - **below about 0.008:** the lead has not come back by step 25,000, as the clock of the stable phase's share predicts: the substitution holds through a stable phase four times longer, and the 0.53B run's late return belongs to the end of that run's schedule;
  - **about 0.008 to 0.015:** the 0.53B pattern by peak-rate steps: the tokens so far neither deepen the substitution nor reverse it;
  - **0.015 to 0.0165:** a return larger than the 0.53B run's at the same steps, toward the reverse direction that note leaves open (a substitute turning back into an addition), short of the bar.
  The substitution's signature needs reliance as well as value: removing the wells from the step-25,000 checkpoint (`debug/pm_static_landscape.py`, mode `off`, as at step 25,500 at 0.53B, +156%) would show whether the 2B model still routes through them while gaining little from them.
- **The calls.** LW5 and LW6 are scored on $\Lambda$ as written, LW6 against $g^{\ast} = 0.0145$: a value between 0.0145 and 0.0165 scores LW6 as a hit and stops the run.

- **Why a factor of one.** At 0.53B tokens the settled lead equalled the lead of the late stable phase, so a lead of $g^{\ast}$ at the screen projects to a settled gain of about $g^{\ast}$. The mixture's rule asks for twice the gap because its decay took about half its lead; the wells' decay took none of it.
- **The comparable point.** At steps 20,000 to 25,000 the 2B run has had 13,500 to 18,500 steps at the peak learning rate. The 0.53B run had as many at steps 15,125 to 20,125, where its lead was 0.009 to 0.016 nats. On that pattern $\Lambda$ lands near 0.012 to 0.015, about the threshold of 0.0145 nats. This takes progress at the peak rate to depend on the steps taken there, not on the length of the warmup before them.
- **Noise.** The windows' spread at eight layers is larger than the mixture's at two: 0.002 to 0.008 nats over five evaluations. The mean of eleven has a standard error of about 0.002.
- **If PA1 hits.** If FF14-2B settles at 37.77 or above, $g^{\ast} \le 0$: the screen has no parity threshold, and whether the run continues is decided again.
- **A stop is not final.** The run saves a full checkpoint at step 25,000 (§8) and can resume from it.

## 5. The calls

Proposed and confirmed by the author on 2026-12-23, before the arm was set up. LW7 and LW8 are scored only if the run passes the screen; if it stops, they lapse unscored. LW1 to LW4 were the same model's calls at 0.53B tokens.

| call | prediction | probability |
| --- | --- | --- |
| LW5 | the wells lead SR2-NP-L8-2B over steps 20,000 to 25,000: the screen value is positive | 75% |
| LW6 | the screen passes: the screen value reaches the gap of [SR2_mix_L8_at_2B_and_4B.md](SR2_mix_L8_at_2B_and_4B.md), §2 | 45% at the threshold of 0.0145 nats |
| LW7 | L8-PMX-K16-NP-2B settles at most 1.03 times FF14-2B | 55%, given LW6 |
| LW8 | L8-PMX-K16-NP-4B settles at most 1.03 times FF14-4B | 45%, given LW6 |

**Reasoning.**

- **LW5.** At 0.53B tokens the wells led from step 10,000 on, at the same count of peak-rate steps as the screen's window. Against it, the 2B run's warmup is four times longer, and the 0.53B run was behind for 4,000 steps in its early stable phase.
- **LW6.** On the 0.53B pattern the screen value lands at about the threshold; with a spread of 0.002 to 0.008 nats per window, a little under even.
- **LW7.** The decay kept the wells' lead at 0.53B tokens, so a lead that passes projects to a settled gain at or above $g^{\ast}$.
- **LW8.** As for the mixture's ML4: SR2-NP-L8's 4B run kept its lead through the decay, and FF14-4B has not run.

The settled gain over SR2-NP-L8-2B, the lead over the rest of the stable phase, and the comparison with the mixture's screen value are reported, not called.

## 6. The 4B continuation

If the 2B run passes the screen and finishes, L8-PMX-K16-NP-4B continues it to 260,000 steps, as SR2-NP-L8-4B continued SR2-NP-L8-2B:

- from the 2B run's full checkpoint at step 82,500, which the 7,500-step grid keeps;
- at the peak learning rate to step 169,000, then decay to step 260,000;
- reading the 4B token pool after step 82,500.

FF14-4B is its reference.

## 7. Cost and queue

The wells cost 1.53 times per step at eight layers on the A100 80 GB: a median of 3.45 seconds per training step in the 0.53B run's session on that card, against SR2-NP-L8-2B's 2.26.

| run | GPU time on an A100 80 GB | basis |
| --- | --- | --- |
| L8-PMX-K16-NP-2B to the screen | about 26 h | 25,000 steps at about 3.7 s with evaluations |
| L8-PMX-K16-NP-2B, the whole run | about 134 h | 130,000 steps at about 3.7 s: SR2-NP-L8-2B's 2.42 s with evaluations, times 1.53 |
| L8-PMX-K16-NP-4B, from step 82,500 | about 174 h | 177,500 steps at about 3.5 s: SR2-NP-L8-4B's 2.30 s with evaluations, times 1.53 |

**The queue (changed 2026-12-24).** On the rented A100 80 GB, one run at a time: FF14-4B (done); L8-PMX-K16-NP-2B to step 25,000, where it stops unless $\Lambda \ge 0.0165$ (§4); PMX-K16-2B at two layers, about 49 hours ([PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md), §5); then SR2-mix-L8-2B to its screen at step 25,000. If the wells run goes on, PMX-K16-2B runs on a Colab A100 beside it instead. The queue decided on 2026-12-23 was:

1. FF14-4B;
2. L8-PMX-K16-NP-2B to its screen at step 25,000, and on to step 130,000 without a pause if it passes;
3. SR2-mix-L8-2B to its screen at step 25,000;
4. the continuations of the runs that passed: L8-PMX-K16-NP-4B from the wells run's step-82,500 checkpoint, then SR2-mix-L8-2B from its step-25,000 checkpoint to step 130,000 and on to 4.26B tokens.

The wells go first because theirs is the one gain measured at eight layers, and the likelier screen to pass (LW6 at 45%, against ML2 at 15%). A wells run that passes then needs no stop. The mixture's screen costs about 18 h wherever it runs, and the wells' 4B run starts from step 82,500, so it need not follow their 2B run at once.

Stage 1 of the no-content retrain runs beside them on a Colab A100 ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §10).

## 8. Before launch

1. **Cell 0.** SR2-NP-L8-2B's settings ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §8) with L8-PMX-K16-NP's two wells settings, `POISSON_MODES = 16` and `POISSON_WELLS_EXACT = True`. On an 80 GB card `LAYER_CHECKPOINT = False` with `EVAL_LAYER_CHECKPOINT = True`, as at 0.53B. Executing Cell 0 locally must give a variant tag of its own (the 0.53B run's wells parts with `st130000`) and the 0.53B run's parameter count, since the step count does not enter the model.
2. **The screen checkpoint.** `BRANCH_CKPT_STEPS` holds SR2-NP-L8-2B's 40,000 and 59,500 and adds 25,000, which lies on the 500-step evaluation grid, so the saves leave the batches unchanged.
3. **Paired evaluations.** The seed and the batch of 16 by 2 are SR2-NP-L8-2B's.
4. **Memory.** At 0.53B tokens the model peaked at 55.5 GB in training and 60.0 GB in the evaluations with these settings; the 2B run is the same model.
5. **The screen script.** The script of the mixture's note, run on this pair. On the two 0.53B runs it must reproduce the table of §3.
6. **The threshold.** $g^{\ast} = 0.0145$ nats, from FF14-2B's settled 37.22.
7. **A run-settings file**, `scaleup/run_settings/l8_pmx_k16_np_2b.py`.

**Done on 2026-12-23.**

- **Settings and build.** The settings file holds items 1 to 3. Executed locally, Cell 0 gives the tag `…nophi_xilive_pm16_pmx16_sr2_st130000_L8probe…`, the 0.53B run's wells parts with `st130000`. A CPU build through the notebook's Cells 0 to 5b at seed 0 gives 76,600,361 parameters, the 0.53B run's count. One training forward and backward on two windows of 512 validation tokens is finite, with loss 7.5153 and gradient norm 1.070. SR2-NP-L8 built the same way reads 7.5140; the losses of §3 of the 0.53B note were taken on windows of 256 tokens, so the numbers differ.
- **The screen script**, `scaleup/debug/lead_screen.py`. It reads the two runs' `training_log.jsonl` files and prints the lead per window (both ends included; the spread is the population standard deviation), $\Lambda$ with its standard error, the rule's outcome and, once both runs have ended, the settled lead. On SR2-NP-L8 and L8-PMX-K16-NP at 0.53B tokens it reproduces all thirteen rows of the table of §3, mean and spread, and the settled lead of 0.0147. Over steps 20,000 to 25,000 of those two runs it reads $\Lambda = 0.0146$, at the threshold: the 0.53B pattern puts the screen on its edge, as LW6's 45% says.

## 9. How the outcomes read

| outcome | reading |
| --- | --- |
| LW5 misses | at 2B tokens the wells add nothing by step 25,000; the run stops, and the wells' case at depth rests on the 0.53B result |
| LW5 hits, LW6 misses | the wells keep a gain at depth, too small for the tolerance; the run stops, and its lead is reported |
| LW6 and LW7 hit | the wells bring the conservative model within 1.03 of FF14 at 2.13B tokens |
| LW6 hits, LW7 misses | the lead shrank in the 2B decay, unlike at 0.53B |
| LW8 hits | the same holds at 4.26B tokens |
