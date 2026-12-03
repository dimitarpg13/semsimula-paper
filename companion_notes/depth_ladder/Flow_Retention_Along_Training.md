# Flow Retention along Training (SR2-NP-L8 at 0.53B Tokens)

**Status 2026-12-02: measured on SR2-NP-L8's checkpoints at steps 1,500, 3,000, 5,000, 22,500 and 31,000. No calls were registered; this is a reading for the flow-retention calls of the 2B plan ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.3), which are still to be proposed.** Each layer's trained step stays close to its own flow at the median layer. The stack of the [per-layer flows](The_Per_Layer_Flow_Test.md#n-per-layer-flow) does not hold its distance from the trained model: it moves away at a steady rate while the learning rate is at its peak, and further in the decay. The two-layer SR2 run at 2.13B tokens had a steep rise early in its stable phase, at 4.6 times this rate, and SR2-NP-L8 shows no such rise. After that rise, SR2's stable-phase rate was about the same as SR2-NP-L8's.

**In brief.**
- **The whole-stack penalty keeps rising at peak learning rate.** The per-layer flow at eight substeps per layer sits 0.003 nats from the trained model at step 1,500, 0.010 at 3,000, 0.027 at 5,000, 0.123 at 22,500 and 0.200 at the end (§4.1). From step 5,000 to 22,500 it grows in proportion to the steps: the penalty multiplies by 4.5 while the step count multiplies by 4.5.
- **The median per-layer gap is flat over the same stretch, and that was the wrong signal to read alone.** The median flow gap of layers 1 to 7 reads 0.043 at step 5,000 and 0.046 at 22,500. Over the same stretch layer 0's gap goes from 0.020 to 0.266 and the top three layers' from 0.08–0.11 to 0.11–0.19 (§4.2). The median of layers 1 to 7 leaves out layer 0 and sits on the quiet middle layers.
- **Layer 0 carries most of the rise.** With only some layers on their flow and the others as trained, the penalties add to within 4 per cent. Layer 0 accounts for three quarters of the growth from step 5,000 to the end, and the stack from layer 1 on is 0.061 nats from the trained model at step 31,000 (§8).
- **Against SR2 at two layers.** SR2-2B jumped from 0.079 to 0.486 nats between steps 16,500 and 32,500 (0.025 nats per 1,000 steps), all at peak learning rate. SR2-NP-L8 rose at 0.0055 per 1,000 steps over the matching part of its stable phase. Over the rest of its stable phase, SR2-2B rose at 0.004 to 0.008 per 1,000 steps, the same as SR2-NP-L8 (§4.3).
- **What it predicts for SR2-NP-L8-2B.** If the stable-phase rate holds to step 84,500 the penalty reaches about 0.46 nats, and the decay would add 0.08 to 0.13: about 0.55 to 0.6 nats at 2.13B tokens, against SR2-2B's 0.92 and 0.20 at 0.53B (§5). That is an extrapolation from two points of one run.
- **What it means for the calls.** The per-layer criterion (each layer close to its own flow) is the likelier of the two to hold at 2B. The whole-stack criterion (the flows' limit stays near the trained model) is unlikely to hold at a bound near its 0.53B value. The variable-step arm of the test, which trains against exactly this departure, carries more of the question than it did (§6).

## Contents

- [1. The question](#1-the-question)
- [2. Definitions](#2-definitions)
- [3. The test](#3-the-test)
- [4. Results](#4-results)
- [5. Analysis](#5-analysis)
- [6. What it means for the 2B arms](#6-what-it-means-for-the-2b-arms)
- [7. Limits](#7-limits)
- [8. Which layers carry the penalty](#8-which-layers-carry-the-penalty)
- [9. Files and how to rerun](#9-files-and-how-to-rerun)

## 1. The question

At 0.53B tokens each layer of SR2-NP-L8 lies close to its own flow, and the stack of those flows is a language model 0.200 nats above the trained one ([../transformer/Depth_Smoothness_GPT2_vs_Conservative.md](../transformer/Depth_Smoothness_GPT2_vs_Conservative.md), §6). Trained four times longer, the two-layer SR2-2B moved away from its flow: its [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) penalty rose from 0.104 nats at 0.53B to 0.922 at 2.13B ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md)). Most of that rise came while the learning rate was at its peak, before the decay.

The 2B run of SR2-NP-L8 (about 87 GPU hours) decides whether the eight-layer model keeps its near-flow layers. Its own 0.53B run already holds a cheaper hint: the checkpoints along the way show whether the departure from the flow grows during the stable phase, as it did at two layers, or stays put.

## 2. Definitions

- **Layer step.** SR2-NP-L8 has $L = 8$ layers. Layer $\ell$ maps its input state $h^{(\ell)}$ to $h^{(\ell+1)}$ by one step of a damped second-order integrator of time $\Delta t = 1$, followed by a LayerNorm.
- **[Per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow).** Layer $\ell$'s step cut into $k$ substeps of $\Delta t / k$, with the layer's own parameters, from the trained input $h^{(\ell)}$ (protocol §5.19). With $k = 1$ it is the trained step.
- **Flow gap.** With $h_{k}$ the endpoint after $k$ substeps, the flow gap at $k$ is the median over tokens of

$$g_{k} = \frac{\lVert h_{k} - h_{16} \rVert}{\lVert h_{16} - h^{(\ell)} \rVert}.$$

$g_{1}$ is how far the trained step lies from the flow it samples, relative to the length of that flow's displacement (`template_depth_test.py flowonly=1`; in this script the context, the low-rank quadratic and the wells are frozen at the first substep).

- **Whole-stack penalty.** Every layer is replaced by its per-layer flow at $n$ substeps, so the stack takes $N = nL$ steps of $\Delta t / n$, and

$$P_{N} = \ln \frac{\mathrm{PPL}_{N}}{\mathrm{PPL}_{L}}$$

in nats, on the same tokens. $P_{N}$ at $n = 8$ (here $N = 64$) is the like-for-like number with SR2-2B's penalty at $N = 16$ (two layers, also eight substeps each). In `refinement_flow_confirmation.py` the context and $V_\theta$'s low-rank quadratic are taken at the first substep of each layer's share, the kick uses the real force at every substep, and one LayerNorm ends the share.

- **Kick share.** The fraction of a layer step carried by the explicit force term (the kick): the step is replayed with the kick set to zero and the share is the median over tokens of $\lVert h_{\text{no kick}} - h \rVert / \lVert h - h^{(\ell)} \rVert$.
- **Map change.** How much layer $\ell + 1$'s map differs from layer $\ell$'s, applied to the same input, relative to the step's length (definition in the depth-smoothness note, §3.3).
- **Schedule.** Warmup–stable–decay at 32,500 steps: warm-up to 1,625, the peak rate $1.2 \times 10^{-3}$ to 21,125, then a cosine decay to $6 \times 10^{-5}$ at 32,500. Step 22,500 is 1,375 steps into the decay, at 97% of the peak rate. SR2-2B's schedule at 130,000 steps: warm-up to 6,500, stable to 84,500. Both runs take 16,384 tokens per step.

## 3. The test

**Checkpoints.** SR2-NP-L8 (untied, $L = 8$, 76.6M parameters, the model the book's smooth-flow claim was measured on): the best checkpoints at steps 1,500, 3,000 and 5,000, the periodic checkpoint at step 22,500, and the best checkpoint of the run (step 31,000, the lowest validation perplexity, 47.43, in the decay; read on 2026-12-01).

**Readings, per checkpoint, one at a time on the CPU.**

1. The [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) gaps, map changes and successive cosines: `template_depth_test.py flowonly=1 mapchange=1`, about 13 minutes and 15 GB each.
2. The whole-stack penalty at $n = 1, 2, 4, 8$ substeps per layer ($N = 8, 16, 32, 64$), only the per-layer flow walk: `refinement_flow_confirmation.py owt factors=1,2,4,8 walks=flow`, about 42 minutes and 35 GB peak each. Both options were added for this test so that it fits in an afternoon; the defaults are unchanged.

**Tokens.** [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s 12 batches of 4 sequences of 512 tokens (seed 20260920), the same as for the final checkpoint. Every check passed exactly at every checkpoint: the per-layer flow at $N = 8$ reproduces the trained model, at $N = 32$ it reproduces the model's own `substeps_per_layer = 4`, and each layer's replay matches the captured output, all to a logit difference of 0.

**What was fixed before the numbers.** The comparison (SR2-2B's penalty along its training), the like-for-like choice of eight substeps per layer, and the question (does the departure grow at peak learning rate) were set when the author asked for the test. No threshold or probability was registered.

## 4. Results

### 4.1 The whole-stack penalty

Penalty of the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow), in nats, against the trained model at the same step:

| step | trained PPL | 2 substeps per layer | 4 | 8 | flow PPL at 8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,500 | 207.58 | 0.003 | 0.003 | 0.003 | 208.31 |
| 3,000 | 128.11 | 0.008 | 0.010 | 0.010 | 129.43 |
| 5,000 | 94.90 | 0.022 | 0.027 | 0.027 | 97.52 |
| 22,500 | 57.30 | 0.158 | 0.124 | 0.123 | 64.81 |
| 31,000 | 47.81 | 0.312 | 0.202 | 0.200 | 58.41 |

The flow converges at every checkpoint: from four to eight substeps per layer the penalty moves by at most 0.002 nats. From step 22,500 on, two substeps per layer cost more than the limit (0.158 against 0.123); before that they cost slightly less.

![The per-layer flow's whole-stack penalty against the tokens trained: SR2-NP-L8 over its 0.53B run and SR2 at two layers over its 2.13B run, with the end of SR2's 0.53B run hollow; left the first 0.53B tokens, right all 2.13B with a dashed straight-line extrapolation](../figures/flow_retention/fr_penalty.png)

### 4.2 Layer by layer

Flow gap of the trained step, $g_{1}$, per layer:

| step | layer 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | median of 1 to 7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,500 | 0.010 | 0.005 | 0.014 | 0.018 | 0.018 | 0.018 | 0.017 | 0.019 | 0.018 |
| 3,000 | 0.014 | 0.016 | 0.030 | 0.034 | 0.030 | 0.057 | 0.064 | 0.061 | 0.034 |
| 5,000 | 0.020 | 0.015 | 0.022 | 0.043 | 0.039 | 0.080 | 0.109 | 0.112 | 0.043 |
| 22,500 | 0.266 | 0.017 | 0.031 | 0.037 | 0.046 | 0.106 | 0.177 | 0.188 | 0.046 |
| 31,000 | 0.346 | 0.018 | 0.036 | 0.092 | 0.060 | 0.112 | 0.176 | 0.255 | 0.092 |

Kick share (position, median over tokens), per layer:

| step | layer 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,500 | 0.010 | 0.016 | 0.038 | 0.052 | 0.054 | 0.053 | 0.050 | 0.051 |
| 3,000 | 0.037 | 0.051 | 0.085 | 0.093 | 0.083 | 0.148 | 0.144 | 0.114 |
| 5,000 | 0.100 | 0.119 | 0.081 | 0.125 | 0.108 | 0.193 | 0.205 | 0.188 |
| 22,500 | 0.213 | 0.134 | 0.124 | 0.187 | 0.186 | 0.237 | 0.296 | 0.263 |
| 31,000 | 0.238 | 0.143 | 0.145 | 0.231 | 0.214 | 0.253 | 0.301 | 0.307 |

The median map change of layers 1 to 6 reads 0.05, 0.18, 0.27, 0.25 and 0.30 at the five steps, and the smallest cosine of successive displacements 0.92, 0.89, 0.88, 0.83 and 0.79.

![Per layer at the five checkpoints: the flow gap of the trained step and the kick share](../figures/flow_retention/fr_layers.png)

Three things move between steps 5,000 and 22,500, the stretch at peak learning rate. Layer 0's gap goes from 0.020 to 0.266, the largest change in the table. The top three layers' gaps rise by a third to two thirds. Layers 1 to 4 move by less than 0.01. The [kick shares](The_Per_Layer_Flow_Test.md#n-kick-share) rise everywhere, most at layer 0, but stay at 0.31 or below to the end. SR2 at two layers carried 0.37 and 0.51 of its steps in the kick at 0.53B, and SR2-2B's layer 1 reached 0.86 at 2.13B.

### 4.3 Against SR2 at two layers

Rate of rise of the whole-stack penalty at eight substeps per layer, in nats per 1,000 steps (SR2-2B's values from [Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md)):

| run | stretch | phase | rate |
| --- | --- | --- | ---: |
| SR2-NP-L8 | 1,500 to 3,000 | stable | 0.0045 |
| SR2-NP-L8 | 3,000 to 5,000 | stable | 0.0085 |
| SR2-NP-L8 | 5,000 to 22,500 | stable (to 21,125), then 1,375 steps of decay | 0.0055 |
| SR2-NP-L8 | 22,500 to 31,000 | decay | 0.0091 |
| SR2-2B | 6,500 to 16,500 | stable | 0.0071 |
| SR2-2B | 16,500 to 32,500 | stable | 0.0254 |
| SR2-2B | 32,500 to 48,500 | stable | 0.0083 |
| SR2-2B | 48,500 to 65,000 | stable | 0.0044 |
| SR2-2B | 65,000 to 84,500 | stable | 0.0054 |
| SR2-2B | 84,500 to 130,000 | decay | 0.0027 |

At the end of the 0.53B runs, after the same schedule, SR2 at two layers sat 0.129 nats from its [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) on these batches (0.104 on fresh ones), and SR2-NP-L8 0.200.

## 5. Analysis

**Growth in proportion to the steps.** Between two checkpoints the log-log slope $\ln(P_{b}/P_{a}) / \ln(s_{b}/s_{a})$ reads 1.55 from step 1,500 to 3,000, 1.91 from 3,000 to 5,000, 1.00 from 5,000 to 22,500, and 1.52 over the decay. A slope of 1 is a penalty proportional to the step count. Fitting the straight line through steps 5,000 and 22,500,

$$P_{64}(s) \approx 0.123 + r (s - 22500), \qquad r = \frac{0.1231 - 0.0273}{17500} = 5.5 \times 10^{-6} \text{ nats per step}.$$

**The extrapolation to 2B.** On the 2B schedule the stable phase runs to step 84,500. Held to there, the line gives $0.123 + 62000 \cdot r = 0.46$ nats. The decay added 0.077 at 0.53B (step 22,500 to 31,000) and 0.125 for SR2-2B, so the end of SR2-NP-L8-2B would read about 0.55 to 0.6 nats. A flow model 0.55 nats above the trained one has 1.73 times its perplexity; at 0.53B the factor is 1.22. SR2-2B's rate after its jump (0.006 nats per 1,000 steps on average from 32,500 to 84,500) supports a straight line once the fast phase is over. Three things would make the number wrong: SR2-NP-L8 may still have a jump of its own later in a longer stable phase, its rate may slow as SR2-2B's did in the decay, and the 2B schedule's longer warm-up (6,500 steps against 1,625) changes the early steps.

**Why the median and the whole stack disagree.** The median gap of layers 1 to 7 stayed at 0.043 to 0.046 while the whole-stack penalty multiplied by 4.5. Three readings fit the tables:

- **layer 0.** Its gap rose thirteenfold over the stretch and is the largest at the last two checkpoints. Layer 0 is left out of the per-layer criterion (the 0.53B numbers are quoted "from layer 1 on") but its flow is part of the stack;
- **the top layers.** Layers 5 to 7 carry the next largest gaps and they rose by a third or more. The median of layers 1 to 7 sits on a middle layer (3 at step 5,000, 4 at 22,500), and the middle layers did not move;
- **sensitivity.** The same displacement of the state costs more nats in a sharper model: the trained perplexity fell from 94.9 to 57.3 over the stretch.

The tables do not separate these; the reading of §8 does, and layer 0 is most of the answer.

**Per layer against per stack.** The stack has four times as many layer maps as SR2's, so the same whole-stack penalty corresponds to a smaller departure per layer, and at 0.53B SR2-NP-L8's 0.200 over eight layers against SR2's 0.129 over two is the smaller departure per layer. The smooth-flow claim, though, is about the stack: that the [per-layer flows](The_Per_Layer_Flow_Test.md#n-per-layer-flow) together are a language model close to the trained one. The whole-stack penalty is the number that claim stands on.

## 6. What it means for the 2B arms

- **The per-layer criterion** (plan §4.3, item 1) is likelier to hold: layers 1 to 4 moved by less than 0.01 at peak learning rate, and the median gap stayed below 0.05. The top layers' and layer 0's gaps rose, so a bound on the largest gap from layer 1 on needs to leave room above 0.26.
- **The whole-stack criterion** (item 2) will probably not hold at a bound near 0.20 nats. Convergence itself held at every checkpoint, so the call should separate the two: the flow converges (likely), and its limit stays below a number (the extrapolation puts it near 0.55 to 0.6, against SR2-2B's 0.92). Read on the stack from layer 1 on, the layers the per-layer criterion covers, the limit is 0.061 at 0.53B and about 0.15 on the same trend, so a bound at 0.20 on that set could hold (§8; [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §5).
- **The variable-step arm** carries more of the question. It trains the model at $N$ drawn from $\lbrace 8, 12, 16 \rbrace$, so the loss itself penalises a departure from the flow. On code, K2-L8-R6-VS-CODE sat 0.034 nats from its [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) against its fixed-step parent's 0.059 ([SR_Series_Settling_and_Refinement.md](SR_Series_Settling_and_Refinement.md)).
- **The author's 4B rule** (plan §4.3: near-flow at 2B and a perplexity around 43) depends on how the calls write "near-flow". This reading suggests writing it as the per-layer criterion plus a whole-stack limit set from the extrapolation, not from the 0.53B value.
- **The book's red qualification stays** until the 2B arms are scored (the author's release gate of 2026-12-01). Nothing here changes a book sentence.

## 7. Limits

- One run and one seed. The penalty between steps 5,000 and 22,500 rests on two checkpoints; the straight line is the simplest curve through them, not a fit.
- Step 22,500 is 1,375 steps into the decay, at 97% of the peak rate, not inside the stable phase.
- The 0.53B and 2.13B schedules differ in warm-up and in the length of the stable phase, so step-matched comparisons with SR2-2B are approximate.
- SR2-2B's trend was read by [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md) on fresh batches; this test reads [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches. At 0.53B SR2's two readings differ by 0.025 nats (0.104 against 0.129).
- The per-layer readings (§4.2) and the whole-stack readings (§4.1) come from two scripts. Both freeze the context and the quadratic at a layer's first substep; the checks of §3 tie the second to the trained model exactly.

## 8. Which layers carry the penalty

The criteria themselves, and the analysis of why the median gap and the whole-stack penalty part, are in [Near_Flow_Criteria.md](Near_Flow_Criteria.md). Its §4.5 has the reading in full: only some layers are put on their [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) at eight substeps, the others kept as trained (`refinement_flow_confirmation.py flowlayers=…`).

| step | every layer | layer 0 | layers 1 to 4 | layers 5 to 7 |
| ---: | ---: | ---: | ---: | ---: |
| 5,000 | 0.027 | 0.0005 | 0.0015 | 0.026 |
| 22,500 | 0.123 | 0.069 | 0.0046 | 0.046 |
| 31,000 | 0.200 | 0.131 | 0.0097 | 0.055 |

The three groups add to 0.97 to 1.02 of the penalty with every layer on its flow. Layer 0 accounts for three quarters of the growth from step 5,000 to the end, layers 5 to 7 for 17 per cent, layers 1 to 4 for 5 per cent. Of the three readings in §5, layer 0 is most of the answer. The top layers are a smaller share: layers 5 and 6 cost 0.03 to 0.04 nats each at the end, layer 7 only 0.005 despite its long step. The sensitivity of layers 1 to 7 fell over the stretch (0.25 to 0.15 nats per unit of absolute defect), so a sharper model did not make their departures cost more. With layer 0 as trained, the stack from layer 1 on is 0.050 nats from the trained model at step 22,500 and 0.061 at the end; on the same straight line as §5 it reaches about 0.15 nats at the end of the 2B run.

The same readings on L8-PMX-K16-NP, the same model with 16 exact wells, are in [L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md). Up to step 5,000 it is 4 to 8 times nearer its flow than SR2-NP-L8. At the end it is twice as far. In both models the penalty follows the mean [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) along nearly the same curve.

Each checkpoint took about 95 minutes on the CPU at a peak of 32 GB, for eleven sets of layers.

## 9. Files and how to rerun

The whole-stack penalty here is the FLOW-C reading; its method is in [The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md).

Outputs in `notebooks/conservative_arch/scaleup/results/depth_smoothness/sr2np_l8_along_training/`: `flow_l8_step{1500,3000,5000,22500}.json` and `_output.txt` (per-layer readings), `refine_l8_step{1500,3000,5000,22500}.json` and `_output.txt` (whole-stack penalty and [kick shares](The_Per_Layer_Flow_Test.md#n-kick-share)), `flowlayers_l8_step{5000,22500,31000}.json` and `_output.txt` (the penalty with only some layers on their flow, §8). The final checkpoint's readings are in `../sr2np_l8/`. Figures: `companion_notes/figures/_make_flow_retention_figs.py` into `figures/flow_retention/`.

From `notebooks/conservative_arch/scaleup/debug`, one at a time, with `F` SR2-NP-L8's run folder in `~/Downloads` and `C` a checkpoint file in its `checkpoints/` (or `stepS` for the best checkpoint at step S in `template_depth_test.py`):

```bash
python3 template_depth_test.py OUT $F name=l8_stepS flowonly=1 mapchange=1 threads=6 ckpt=$C
python3 refinement_flow_confirmation.py OUT $F owt ckpt=$C name=sr2-np-l8-stepS micro=1 threads=6 factors=1,2,4,8 walks=flow
python3 refinement_flow_confirmation.py OUT $F owt ckpt=$C name=sr2-np-l8-layers-stepS micro=1 threads=6 walks=none sub=8 flowlayers=0/1-4/5-7/1-7/1/2/3/4/5/6/7
```
