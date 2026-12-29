# SR2-mix-L8 at 2B and 4B Tokens: the Mixture Pair Force at Eight Layers

**What this note is.** The plan for SR2-mix-L8, the eight-layer conservative model SR2-NP-L8 with the mixture pair force added, trained at 2.13B tokens and continued to 4.26B. It sets out why the arm runs, the screen at step 25,000 that decides whether the 2B run continues, the calls, the cost and the queue. The parent plan is [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md); the mixture itself is defined in [The_Mixture_Pair_Force_Arm.md](../mean_field/The_Mixture_Pair_Force_Arm.md).

**Status 2026-12-23: planned.** The author confirmed the screen and the calls ML1 to ML4 on 2026-12-23, before the arm was set up. The screen's threshold is a formula in FF14-2B's settled perplexity; FF14-2B settled at 37.22, which puts it at 0.029 nats (§4).

---

## Contents

1. [The arm](#1-the-arm)
2. [Why it runs](#2-why-it-runs)
3. [What the two-layer run says](#3-what-the-two-layer-run-says)
4. [The screen at step 25,000](#4-the-screen-at-step-25000)
5. [The calls](#5-the-calls)
6. [The 4B continuation](#6-the-4b-continuation)
7. [Cost and queue](#7-cost-and-queue)
8. [Before launch](#8-before-launch)
9. [How the outcomes read](#9-how-the-outcomes-read)

---

## 1. The arm

SR2-mix-L8 is SR2-NP-L8-2B with the pair potential put back, as the mixture field instead of the routed pair force. The mixture drops the pair force's router. In its place each head sums a mixture of three Gaussian terms over every earlier token, and each term is carried by one fixed draw of 256 random features (`cfg.vphi_field = 'mixrff'`; [The_Mixture_Pair_Force_Arm.md](../mean_field/The_Mixture_Pair_Force_Arm.md), §2). Everything else is SR2-NP-L8-2B's:

- eight layers and width 384, with untied embeddings;
- the damped-flow step;
- 130,000 steps of 32 sequences of 512 tokens, with warmup to step 6,500, the peak rate to step 84,500 and decay to step 130,000;
- the ladder's 2B token pool, the batch sampler and the evaluation batches.

At two layers the same swap is SR2-mix, which settled at 58.08, against 58.51 for SR2-NP and 58.32 for SR2.

## 2. Why it runs

SR2-NP-L8-2B settled at 38.90. Against FF14-2B, the transformer with the same width, depth and parameter count, the parity calls of the plan ask for a ratio of settled perplexities at most 1.03 (PA1). With $S_{\mathrm{FF}}$ for FF14-2B's settled perplexity, the gain in log-perplexity that SR2-NP-L8-2B lacks for that tolerance is

$$
g^{\ast} = \ln \frac{38.90}{1.03 \times S_{\mathrm{FF}}},
$$

so a model settling at $38.90 \times e^{-g}$ is within the tolerance when $g \ge g^{\ast}$. FF14-2B settled at $S_{\mathrm{FF}} = 37.22$, so $g^{\ast} = 0.0145$ nats, about 1.5%; within 1.02 it would be about 2.4%.

The mixture is a small addition that has earned a gain in the damped flow. At two layers it settled 0.73% below SR2-NP and led it at every evaluation from step 5,500 on. It costs about 7% per step there (a median of 0.73 seconds per step against SR2-NP's 0.68, two runs rather than one timing). The pair force has not been trained at eight layers in any form.

## 3. What the two-layer run says

The two-layer runs share their evaluation batches, so the comparison is read per evaluation. The lead at step $s$ is

$$
\lambda(s) = \ln P_{\mathrm{NP}}(s) - \ln P_{\mathrm{mix}}(s),
$$

the difference of the two validation losses, where $P(s)$ is a run's validation perplexity at step $s$; a positive lead means the mixture is ahead. SR2-mix against SR2-NP, from the two `training_log.jsonl` files, in windows of evaluations; the stable phase runs from step 1,625 to 21,125:

| steps | share of the stable phase | mean lead (nats) |
| --- | ---: | ---: |
| 2,000 to 4,000 | 0.02 to 0.12 | −0.0068 |
| 4,000 to 6,000 | 0.12 to 0.22 | +0.0030 |
| 6,000 to 8,000 | 0.22 to 0.33 | +0.0052 |
| 8,000 to 10,000 | 0.33 to 0.43 | +0.0101 |
| 10,000 to 12,000 | 0.43 to 0.53 | +0.0151 |
| 12,000 to 14,000 | 0.53 to 0.63 | +0.0184 |
| 14,000 to 16,000 | 0.63 to 0.74 | +0.0192 |
| 16,000 to 18,000 | 0.74 to 0.84 | +0.0115 |
| 18,000 to 21,000 | 0.84 to 0.99 | +0.0119 |
| decay, 21,500 to 27,500 | | +0.0046 to +0.0081 |
| settled (mean of the last three) | | +0.0074 |

The settled gain, $\ln(58.51 / 58.08) = 0.0074$ nats, is 0.62 of the lead at the end of the stable phase and 0.38 of its largest window. So the decay of the learning rate took between two fifths and three fifths of the stable-phase lead away.

Two readings make a larger gain at eight layers unlikely:

- **At two layers the field works almost only at layer 0.** Its learned scale at layer 1 is 0.0007, against 0.016 at layer 0 ([The_Mixture_Pair_Force_Arm.md](../mean_field/The_Mixture_Pair_Force_Arm.md), §7.2), so more layers need not give it more to do.
- **Depth took most of what the wells gave.** The sixteen exact wells gave 7.3% at two layers and 1.46% at eight ([L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md)).

## 4. The screen at step 25,000

The 2B run is read against SR2-NP-L8-2B at the same evaluations: the ladder's evaluations draw their batches from the training sampler, and both runs use its seed and batch shape. The screen value is the mean lead over the eleven evaluations from step 20,000 to step 25,000,

$$
\Lambda = \frac{1}{11} \sum_{k=0}^{10} \lambda(20000 + 500 k).
$$

**The rule.** The run continues to step 130,000 if $\Lambda \ge 2 g^{\ast}$, and stops after the evaluation at step 25,000 otherwise.

- **Why twice the gap.** At step 25,000 the 2B run has had 18,500 steps at the peak learning rate, about as many as the two-layer run had in its whole stable phase (19,500). There the settled gain was 0.4 to 0.6 of the stable-phase lead, so a lead of $2 g^{\ast}$ is the smallest that leaves a settled gain near $g^{\ast}$. With $S_{\mathrm{FF}} = 37.22$ the threshold is 0.029 nats.
- **Why step 25,000.** The 2B run is then at about 19% of its steps, about 18 hours on an A100 80 GB. On the two-layer pattern, a lead that has not opened by then will not carry a run to the tolerance.
- **Noise.** At two layers windows of five evaluations had a spread of 0.0005 to 0.004 nats, so a mean over eleven resolves a lead of a few thousandths of a nat, well under the threshold.
- **If PA1 hits.** If FF14-2B settles at 37.77 or above, $g^{\ast} \le 0$: SR2-NP-L8-2B is within the tolerance without the mixture, the screen has no parity threshold, and whether the run continues is decided again.
- **A stop is not final.** The run saves a full checkpoint at step 25,000 (§8) and can resume from it.
- **What the factor assumes.** The factor of one half is the mixture's at two layers. A mechanism whose lead grows in the decay, as the wells' did at eight layers (a mean lead of 0.4% from step 8,500 to 11,000, 1.46% settled), would be stopped wrongly by this rule. The rule is for this arm only; the wells' arm has its own ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md), §4).

## 5. The calls

Proposed and confirmed by the author on 2026-12-23, before the arm was set up. ML3 and ML4 are scored only if the run passes the screen; if it stops, they lapse unscored.

| call | prediction | probability |
| --- | --- | --- |
| ML1 | the mixture leads SR2-NP-L8-2B over steps 20,000 to 25,000: the screen value of §4 is positive | 65% |
| ML2 | the screen passes: the screen value reaches twice the gap of §2 | 15% at the threshold of 0.029 nats |
| ML3 | SR2-mix-L8-2B settles at most 1.03 times FF14-2B | 50%, given ML2 |
| ML4 | SR2-mix-L8-4B settles at most 1.03 times FF14-4B | 45%, given ML2 |

**Reasoning.**

- **ML1.** At two layers the mixture was ahead from step 5,500 on. Against it, the field acts at the first layer only, and a lead below a few thousandths of a nat would read as no lead.
- **ML2.** The threshold, 0.029 nats, is about 2.4 times the two-layer lead at the comparable point, 0.012 at the end of its stable phase.
- **ML3.** A run that passes has a lead that projects to a settled gain near $g^{\ast}$, so it lands on either side of the tolerance about equally.
- **ML4.** SR2-NP-L8-4B kept its lead over the 2B run through the decay (0.046 nats at the end of the peak-rate phase, 0.052 over the last 2%), and in the plan's fit the ratio at 4.26B follows the one at 2.13B. FF14-4B has not run, which widens the call; it is set a little below ML3.

The settled gain over SR2-NP-L8-2B, and the lead over the rest of the stable phase, are reported, not called.

## 6. The 4B continuation

If the 2B run passes the screen, SR2-mix-L8-4B continues it to 260,000 steps, as SR2-NP-L8-4B continued SR2-NP-L8-2B:

- from the 2B run's full checkpoint at step 82,500, which the 7,500-step grid keeps;
- at the peak learning rate to step 169,000, 0.65 of 260,000, then decay to step 260,000;
- reading the 4B token pool after step 82,500 (`OWT_TRAIN_TOKENS = 4_000_000_000`, tag part `pool4000M`).

FF14-4B, continued from FF14-2B at the same step, is its reference.

## 7. Cost and queue

| run | GPU time on an A100 80 GB | basis |
| --- | --- | --- |
| SR2-mix-L8-2B to the screen | about 18 h | 25,000 steps at about 2.6 s |
| SR2-mix-L8-2B, the whole run | about 94 h | 130,000 steps at about 2.6 s: SR2-NP-L8-2B's 2.42 s with evaluations, plus the mixture's 7% at two layers if it holds at eight |
| SR2-mix-L8-4B, from step 82,500 | about 122 h | 177,500 steps at about 2.5 s: SR2-NP-L8-4B's 2.30 s with evaluations, plus 7% |

**The queue now (2026-12-28).** After FO-b-2B, which ends on 2026-12-29, the card takes SR2-NC-PFK64 at 0.53B tokens ([02_Top_K_64_Arm.md](../pair_force_without_content/02_Top_K_64_Arm.md)) and then FO-b-PMX-K16-2B, PMX-K16-2B's first-order twin ([FO_b_PMX_K16_at_2B_Two_Layers.md](FO_b_PMX_K16_at_2B_Two_Layers.md)); this arm follows, to its screen at step 25,000.

**The queue of 2026-12-25.** The wells run stopped at its screen. PMX-K16-2B runs first, then FO-b-2B, SR2-2B's first-order twin ([FO_b_at_2B_Two_Layers.md](FO_b_at_2B_Two_Layers.md)), then this arm to its screen at step 25,000.

**The queue after FF14-2B (decided 2026-12-23).** On the rented A100 80 GB, one run at a time: FF14-4B; L8-PMX-K16-NP-2B, the wells arm, to its own screen at step 25,000 and on to step 130,000 if it passes ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md), §7); SR2-mix-L8-2B to its screen at step 25,000; then the continuations of the runs that passed, the wells' 4B run first, then SR2-mix-L8 from its step-25,000 checkpoint to step 130,000 and on to 4.26B tokens. Stage 1 of the no-content retrain, SR2-NP-L8-NC at 0.53B tokens ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §10), runs beside them on a Colab A100: about 22 h on an 80 GB card, or about 33 h on a 40 GB card with layer checkpointing on (two sessions).

## 8. Before launch

1. **Cell 0.** SR2-NP-L8-2B's settings ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §8) with the pair potential restored as SR2-mix had it at two layers: without `PAIR_POTENTIAL = 'none'`, with `VPHI_FIELD = 'mixrff'` and `VPHI_GRAD_PATH = 'live'`, and the field's projection and starting values as SR2-mix's. A CPU build of the eight-layer model checks the variant tag (its own folder, with `vfmix` in it), the parameter count, and that the field's settings equal SR2-mix's but for `LADDER_L = 8`.
2. **The screen checkpoint and paired evaluations.** The seed, the batch of 16 by 2 and the snapshot steps are SR2-NP-L8-2B's. `BRANCH_CKPT_STEPS` holds its 40,000 and 59,500 and adds 25,000, which lies on the 500-step evaluation grid, so the saves leave the batches unchanged. If Cell 5 prints anything but `Auto batch: 16 x accum=2`, the override cell sets the batch, as for SR2-NP-L8-2B.
3. **Memory.** SR2-NP-L8-2B peaked at 44.3 GB in training on the A100 80 GB, with layer checkpointing off and `EVAL_LAYER_CHECKPOINT = True`. The mixture's peak at eight layers is read over the first 500 steps.
4. **The screen script.** A short script reads both runs' `training_log.jsonl` and prints $\lambda(s)$ and $\Lambda$. It is checked first on the two two-layer runs, where it must reproduce the table of §3. Done on 2026-12-23: `scaleup/debug/lead_screen.py` (run with `--factor 2`) reproduces the means of the table of §3 on SR2-NP and SR2-mix, and the settled gain of 0.0074 nats.
5. **The threshold.** $2 g^{\ast} = 0.029$ nats, from FF14-2B's settled 37.22.
6. **A run-settings file**, `scaleup/run_settings/sr2_mix_l8_2b.py`, as for the other arms.

## 9. How the outcomes read

| outcome | reading |
| --- | --- |
| ML1 misses | at eight layers the mixture earns nothing by step 25,000; the run stops, and the pair force's case at depth stays open |
| ML1 hits, ML2 misses | a gain too small to reach the tolerance on the two-layer pattern; the run stops, and its lead is reported |
| ML2 and ML3 hit | the mixture brings the conservative model within 1.03 of FF14 at 2.13B tokens |
| ML2 hits, ML3 misses | the decay took more of the lead than at two layers |
| ML4 hits | the same holds at 4.26B tokens |
