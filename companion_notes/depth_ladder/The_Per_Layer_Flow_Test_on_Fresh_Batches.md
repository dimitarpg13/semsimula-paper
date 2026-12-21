# The Per-Layer Flow Test on Fresh Batches (FLOW-R)

**Status 2026-12-20: method note for FLOW-R, the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) test repeated on evaluation batches drawn with a second seed.** FLOW-R was pre-registered on 2026-10-09, after FLOW-C's convergence call missed and before any fresh batch was read, and scored the same day on SR2: all five calls hit ([Refinement_Invariance_Tests.md](Refinement_Invariance_Tests.md); the registration text is §5.19 of the ladder protocol at commit `0e3e3f2`). It has since been run on 31 models and on nine checkpoints of SR2-2B, and it is the per-layer flow reading in every arm's list of readings after its run. The measurement itself, the switches, the kinds, the checks and the options are those of FLOW-C, defined in [The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md); this note adds what FLOW-R changes and why. Since 2026-12-02 the per-layer flow takes the exactly integrated wells live, re-taking their quadratic and occupation at every substep (FLOW-C note, §3.7). The ten models with exact wells in §6 were first read with the wells frozen; all ten have been read again with them live, and the live readings replace the frozen ones (§6.1). The nine two-layer ones have also been read at finer steps, 12 and 16 per layer (§6.2).

**In brief.**
- **The problem.** FLOW-C showed SR2's per-layer flow settling at a gap from the trained model, but its convergence call had been written for a gap falling to zero and missed. A criterion written after seeing those numbers needs data that were not seen. FLOW-R draws twelve new batches and fixes the criterion in advance (§1).
- **The criterion.** The penalty must change by at most 0.01 nats from six to eight steps per layer and by at most 0.02 from four to six. For a second-order splitting in its asymptotic range this bounds the remaining distance from the limit at eight steps per layer to under 0.01 nats, and it accepts an approach from above or below (§3.2).
- **What fresh batches change.** The gap's level depends on the batch set: SR2's moved from 0.129 to 0.104 nats. Differences between step counts on the same batches are paired and far tighter, so the convergence criterion is robust to the draw and the level is not (§3.1).
- **What it found.** On SR2 all five calls hit, and the claim that SR2's layer step is a coarse sample of a convergent per-layer flow, 0.104 nats from the trained model on fresh data, was licensed. Across 31 models, 14 pass the criterion, at gaps from 0.034 to 0.92 nats: SR2 and the models that keep its fixed step and damping, at every depth and corpus, the eight-layer model with wells, F3.1-mix, F3.1's split step with a router-free mixture pair force in place of the routed one, and FO-b-PM2-CODE-NP, FO-b-PM2-CODE trained without a pair force, the one first-order model that passes. The other first-order arms, the two damping variants, the variable-step two-layer code model, F3.1, VF0 (F3.1 trained without a pair force) and the nine two-layer models with wells read on 2026-12-03 do not, nor does FO-b-PM2-CODE-mix, FO-b-PM2-CODE with the mixture (§6). Since 2026-12-02 the flow re-takes the wells' quadratic and occupation at every substep. That changed the eight-layer model's verdict: it failed with the wells frozen and converges with them live, on both batch sets, 0.400 nats from the trained model on these (§7). At two layers it changed one verdict: PMX-K16, which passed with the wells frozen, misses with them live. Three of the four second-order models with wells miss only on the change from four to six steps per layer, the coarsest one the criterion reads, where a substep is a whole unit of depth time (§6.1). Read one refinement further, the same tolerances on 8, 12 and 16 steps per layer, all four second-order models with wells settle, 0.20 to 0.75 nats from their trained models; of the five first-order ones FO-b-PMX settles, two meet the tolerances while still drifting, and FO-b-PMX-K16 and FO-b-PM2-PMX16 move further from the trained model with every refinement (§6.2).

## Contents

- [1. The problem](#1-the-problem)
- [2. Definitions](#2-definitions)
- [3. Analysis](#3-analysis)
- [4. The experiment](#4-the-experiment)
- [5. The pre-registered calls](#5-the-pre-registered-calls)
- [6. Readings across arms](#6-readings-across-arms)
- [7. The same model on both batch sets](#7-the-same-model-on-both-batch-sets)
- [8. Limits](#8-limits)
- [9. Files](#9-files)

## 1. The problem

FLOW-C read SR2's [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) on [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches and found its penalty settling at 0.129 nats from four steps per layer on. Its call C2 asked for a penalty that does not rise from four steps per layer to eight, and the penalty rose by 0.026 nats between three and four, so the call missed and the decision rule licensed no claim. A convergent flow need not approach the trained model: the trained step was optimised as a coarse step, so its flow can settle at a constant gap ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §3.3).

Two problems follow. A [convergence criterion](#n-flow-criterion) written after seeing FLOW-C's numbers would be fitted to them. And Cell 6b-7's batches had already served every [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) reading and the decisions taken on them, so a conclusion resting on them alone could be a property of that sample. The author chose to keep C2's verdict and test a criterion registered in advance on batches not yet read: FLOW-R.

## 2. Definitions

The walks, the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) $\Phi_{\ell}^{(k)}$, the penalty $P_k$ at $k$ steps per trained layer and the [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) $\kappa$ are FLOW-C's ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §2).

**The fresh batches.** Twelve batches of four sequences of 512 tokens, drawn by the same `get_batch` from the same validation stream with `numpy.random.default_rng(20261009)` in place of [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s 20260920. Each sequence starts at a uniform random position, so the two sets are independent draws from the same tokens, and $\mathcal{L}(L)$, the trained model's loss, is read on the fresh set itself.

**The walks read.** The per-layer flow at every $k$ of FLOW-C (1.5, 2, 3, 4, 6, 8); the as-trained walk at $k = 1$ and $k = 4$ only, enough to show that it still diverges.

**The gap.** $G = P_8$, the per-layer flow's penalty at eight steps per trained layer (at $L = 2$, the registered pen(16)).

<a name="n-flow-criterion"></a>

**The convergence criterion.**

$$\lvert P_8 - P_6 \rvert \le 0.01 \quad \text{and} \quad \lvert P_6 - P_4 \rvert \le 0.02 \quad \text{nats}.$$

Registered for $L = 2$ as pen(16), pen(12) and pen(8); it is read in steps per trained layer at every depth ($N$ = 32, 48 and 64 at $L = 8$).

**The replication tolerance.** The gap on fresh batches within 0.05 nats of FLOW-C's on Cell 6b-7's.

## 3. Analysis

### 3.1 The penalty as a paired average

Write $d_b(N) = \ell_b(N) - \ell_b(L)$ for batch $b$'s loss difference. The penalty is their mean over the $B = 12$ batches, and its standard error is $s_d / \sqrt{B}$, with $s_d$ the spread of the $d_b$ across batches. Two features follow.

- **Differences between step counts are tight.** $P_8 - P_6$ averages $\ell_b(8L) - \ell_b(6L)$ on the same tokens. Once the flow has converged the two walks give nearly the same loss on every token, so the per-batch differences are small and so is their spread. The criterion's two differences are read with a precision far finer than the gap's level.
- **The level moves with the draw.** Between two independent batch sets the gaps differ by a random amount of standard error $s_d \sqrt{2/B}$. SR2's gap was 0.129 on [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches and 0.104 on the fresh ones, a difference of 0.025 nats; the trained loss itself differed by 0.045 nats between the sets ($\ln(57.59/55.04)$). If the 0.025 were one standard error, $s_d$ would be about 0.06 nats per batch. The per-batch values are not saved (§8), so this is the scale the difference implies, not a measurement.

So the criterion, which bounds differences, is a statement that replicates across draws, and the gap, a level, carries an uncertainty of a few hundredths of a nat from the batch set alone. FLOW-R's call R3 allowed 0.05.

### 3.2 What the criterion bounds

In the asymptotic range the penalty of a second-order splitting is $P_k = P_{\infty} + c k^{-2}$ ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §3.3). Then

$$\lvert P_8 - P_6 \rvert = \lvert c \rvert \Big( \frac{1}{36} - \frac{1}{64} \Big) = 0.0122 \lvert c \rvert, \qquad \lvert P_6 - P_4 \rvert = \lvert c \rvert \Big( \frac{1}{16} - \frac{1}{36} \Big) = 0.0347 \lvert c \rvert .$$

The two thresholds allow $\lvert c \rvert \le 0.82$ and $\lvert c \rvert \le 0.58$ nats; the second binds. The distance of the reading at eight steps per layer from the limit is then

$$\lvert P_8 - P_{\infty} \rvert = \frac{\lvert c \rvert}{64} \le 0.009 \text{ nats},$$

so a model that passes has a gap at eight steps per layer equal to its limit within a hundredth of a nat. The ratio of the two differences is $0.0122 / 0.0347 = 0.35$, the dashed line of the figure below. For an order $p$ the same reasoning gives the ratio $(6^{-p} - 8^{-p}) / (4^{-p} - 6^{-p})$: 0.50 at $p = 1$ and 0.24 at $p = 3$. A first-order flow that passes is still within $\lvert c \rvert / 8 \le 0.03$ nats of its limit at eight steps per layer. The absolute values make the criterion indifferent to the sign of $c$: SR2-NP-L8 approaches its limit from below early in training and from above late ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.4).

The criterion bounds convergence, not closeness. A model can pass with a large gap (SR2-2B, 0.92 nats); FLOW-R's call R2 put a separate bound, 0.25 nats, on the level.

![Left, the penalty against the inverse square of the steps per layer for seven arms on the fresh batches; right, the two differences the criterion bounds for every reading, with the region where it holds and the ratio of a second-order flow](../figures/per_layer_flow_test/plf_cauchy.png)

### 3.3 Depth and the criterion

Read in steps per trained layer, the criterion asks the same of every depth: the refinement of each layer has converged by four to eight substeps. In depth time the substeps differ: at $L = 8$ a layer covers $\Delta t = 1$, so eight substeps are of length 1/8, against 1/2 at $L = 2$. The eight-layer models pass with differences of order $10^{-4}$, consistent with their trained steps already lying close to their flows ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.1: the gap of the trained step scales with the square of the layer's time step).

### 3.4 The dip at three steps per layer

In 23 of the 40 readings on either batch set the penalty at three steps per layer is lower than at two and at four, by more than 0.005 nats (SR2 on the fresh batches: 0.206, 0.084, 0.103, 0.104, 0.104 at 2, 3, 4, 6, 8). The dip appears in most second-order models at two and four layers (SR2 on both batch sets, SO-TS, SO-CODE, L4-CODE, D2, F3.1, PMX, PMX-K16, PM2-PMX16, PM2-CODE, and SR2-2B at every checkpoint from step 16,500 on), but not in SR3-crit, SR4a-CODE or PM1. It is absent from every first-order arm. Of the eight-layer models L8-PMX-K16-NP shows it clearly, on both batch sets and with the wells frozen or live ([Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s, live: 0.616, 0.401, 0.420); SR2-NP-L8 dips by 0.0054 on the fresh batches and by less than 0.005 on Cell 6b-7's, K2-L8-R6-CODE by less than 0.005, the other eight-layer models not at all. With the wells live the dip of the two-layer models with wells is deeper than with them frozen: PMX-K16 reads 1.176, 0.259 and 0.385 at 2, 3 and 4 steps per layer (frozen: 0.722, 0.298, 0.358), its value at three steps 0.09 nats below its value at eight. One candidate, not tested: with an odd number of substeps one kick falls at the layer's midpoint, where the trained step's single kick falls, so the odd refinements share the trained step's most heavily weighted force evaluation. Where the trained step is far from its flow (two layers, $\Delta t = 4$), that shared evaluation would pull the refined stack toward the trained one; where it is close (eight layers), there is little to pull. L8-PMX-K16-NP, the eight-layer model furthest from its flow, fits this reading. A test would compare three substeps with a variant whose kicks avoid the midpoint. The criterion uses only four steps per layer and more, so the dip does not affect it.

### 3.5 What fresh batches do not test

The fresh batches are a second sample of the same validation stream: they test the dependence of the reading on which tokens were drawn, not on the distribution. The TinyStories and code arms carry the test to other corpora; every one of them was read on its own corpus's validation tokens with the FLOW-R seed.

## 4. The experiment

- **Data:** the fresh batches (§2).
- **Walks:** the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) at $N = fL$, $f$ in 1, 1.5, 2, 3, 4, 6, 8; the as-trained walk at $N = L$ and $4L$.
- **Kick share:** on the first fresh batch.
- **Checks:** FLOW-C's, all of them, before any number is read ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §4.3).
- **Output:** `refinement_flow_confirmation_<name>_seed20261009.json` and `_output.txt`, the same fields as FLOW-C's.
- **Command,** from `notebooks/conservative_arch/scaleup/debug`, with `F` the run folder and the kind as in FLOW-C's §4.2:

```bash
python3 refinement_flow_confirmation.py OUT $F <kind> seed=20261009 micro=1 [ckpt=<file>] [name=<stem>]
```

For a checkpoint other than the best one, `ckpt=` names it and `name=` keeps the outputs apart (SR2-2B's nine checkpoints: `name=sr2-2b-step<S>`). The cost is that of FLOW-C less the as-trained walk at four of its seven step counts ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §4.6).

## 5. The pre-registered calls

Registered on 2026-10-09 before the fresh batches were read, scored the same day on SR2's best checkpoint. $N$ is at $L = 2$.

- **R1, called 80%:** convergence, with $P(N)$ the penalty at $N$ steps: $\lvert P(16) - P(12) \rvert \le 0.01$ and $\lvert P(12) - P(8) \rvert \le 0.02$. **Hit:** 0.0001 and 0.0012.
- **R2, called 80%:** the limit is close to the trained step, pen(16) at most 0.25 nats. **Hit:** 0.104.
- **R3, called 70%:** the gap replicates, pen(16) within 0.05 nats of [FLOW-C](The_Per_Layer_Flow_Test.md)'s 0.129. **Hit:** 0.025 away.
- **R4, called 90%:** the as-trained walk still diverges on the new batches, pen(8) at least 1.5 nats. **Hit:** 2.004.
- **R5, called 90%:** the [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) stays material, median at least 0.10 at both layers. **Hit:** 0.369 and 0.505 (velocity 0.635 and 0.598).

| call | verdict |
| --- | --- |
| R1 | hit |
| R2 | hit |
| R3 | hit |
| R4 | hit |
| R5 | hit |

**The decision rule** licensed the claim on R1, R2 and R5, with R3 and R4 descriptive: **SR2's layer step is a coarse sample of a convergent [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow), with a discretisation gap of 0.104 nats on fresh data** (0.129 on [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches). The per-layer flow takes the context and $V_\theta$'s low-rank stiffness at layer entry, integrates the damped dynamics exactly on the stiff subspace, applies the rest of the force as kicks at the current state and projects once per layer. What the claim does not cover: the as-trained walk still diverges (R4); the result was shown for SR2 only; it is a property of the trained weights at inference. The rule's next steps followed: the inference mode `substeps_per_layer`, verified bit-identical at one substep per layer, and SR2's model card with FLOW-C and FLOW-R.

## 6. Readings across arms

The ten models with exact wells are read with the wells live (L8-PMX-K16-NP, PMX, PMX-K16, PM2-PMX16, FO-b-PMX, FO-b-PMX-K16, FO-b-PMX-K16-NP, FO-b-PM2-PMX16, PM2-CODE, FO-b-PM2-CODE, all on 2026-12-03), and so are FO-b-PM2-CODE-mix and FO-b-PM2-CODE-NP (2026-12-20). Their as-trained column is unchanged: that walk does not depend on how the flow treats the wells, and it is taken from the frozen runs. §6.1 sets the two definitions side by side for the two-layer models.

Every FLOW-R reading on disk, generated from the outputs (penalties in nats; the as-trained column is the walk at four steps per layer; the [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) is the range of the per-layer medians):

| model | corpus | layers | trained perplexity | gap, 8 steps per layer | change from 6 to 8 | change from 4 to 6 | converges | as trained, 4 per layer | kick share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| SR2 | OpenWebText | 2 | 55.04 | 0.104 | +0.0001 | +0.0012 | yes | 2.004 | 0.37 to 0.51 |
| F3.1-mix | OpenWebText | 2 | 54.52 | 0.113 | +0.0001 | −0.0002 | yes | 2.163 | 0.44 to 0.50 |
| SR2-mix | OpenWebText | 2 | 54.71 | 0.175 | −0.0003 | +0.0097 | yes | 2.117 | 0.38 to 0.58 |
| VF0 | OpenWebText | 2 | 58.06 | 0.191 | +0.0437 | −0.0076 | no | 2.008 | 0.36 to 0.72 |
| SR3-crit | OpenWebText | 2 | 60.07 | 0.300 | +0.0101 | +0.0279 | no | 1.898 | 0.58 to 0.96 |
| D2 | OpenWebText | 2 | 56.17 | 0.312 | +0.0119 | +0.0158 | no | 2.086 | 0.54 to 0.63 |
| PMX-K16 | OpenWebText | 2 | 51.24 | 0.352 | −0.0033 | −0.0299 | no | 2.403 | 0.33 to 0.39 |
| PMX | OpenWebText | 2 | 52.26 | 0.417 | +0.0003 | −0.0315 | no | 2.464 | 0.29 to 0.32 |
| FO-b-PMX | OpenWebText | 2 | 50.89 | 0.427 | −0.0204 | +0.1352 | no | 1.996 | 0.30 to 0.40 |
| F3.1 | OpenWebText | 2 | 55.23 | 0.438 | −0.0105 | −0.1001 | no | 2.166 | 0.41 to 0.77 |
| PM2-PMX16 | OpenWebText | 2 | 51.72 | 0.754 | −0.0264 | −0.0474 | no | 2.401 | 0.34 |
| FO-b-OWT | OpenWebText | 2 | 57.19 | 0.904 | +0.0478 | −0.0214 | no | 1.404 | 0.97 to 0.99 |
| SR2-2B | OpenWebText | 2 | 47.29 | 0.920 | +0.0057 | −0.0050 | yes | 2.787 | 0.42 to 0.86 |
| FO-b-PMX-K16-NP | OpenWebText | 2 | 50.41 | 0.961 | −0.0653 | +0.1115 | no | 2.207 | 0.50 to 0.59 |
| FO-b-PMX-K16 | OpenWebText | 2 | 50.85 | 1.249 | +0.0411 | +0.1386 | no | 2.184 | 0.42 to 0.50 |
| FO-b-PM2-PMX16 | OpenWebText | 2 | 50.58 | 1.991 | −0.0085 | −0.0464 | no | 2.351 | 0.47 to 0.48 |
| SR2-NP-L8 | OpenWebText | 8 | 46.26 | 0.191 | −0.0006 | −0.0007 | yes | 1.948 | 0.16 to 0.33 |
| L8-PMX-K16-NP | OpenWebText | 8 | 46.11 | 0.400 | +0.0013 | +0.0025 | yes | 2.865 | 0.21 to 0.43 |
| SO-TS | TinyStories | 2 | 5.48 | 0.097 | −0.0010 | −0.0013 | yes | 1.988 | 0.39 to 0.65 |
| FO-TS | TinyStories | 2 | 5.47 | 0.279 | −0.0102 | +0.0130 | no | 2.390 | 0.67 to 0.85 |
| PM2-CODE | code | 2 | 5.53 | 0.203 | −0.0016 | −0.0214 | no | 2.730 | 0.29 to 0.40 |
| SO-CODE | code | 2 | 5.79 | 0.369 | −0.0071 | −0.0084 | yes | 2.858 | 0.41 to 0.78 |
| FO-b-PM2-CODE | code | 2 | 5.45 | 0.421 | +0.0129 | +0.0413 | no | 1.716 | 0.47 to 0.60 |
| FO-b-PM2-CODE-NP | code | 2 | 5.48 | 0.624 | −0.0023 | +0.0139 | yes | — | 0.44 to 0.61 |
| FO-b-PM2-CODE-mix | code | 2 | 5.51 | 0.654 | +0.0006 | +0.0406 | no | — | 0.51 to 0.62 |
| SR4a-CODE | code | 2 | 5.92 | 0.840 | +0.0131 | +0.0132 | no | 1.451 | 0.44 to 0.87 |
| L4-CODE | code | 4 | 5.29 | 0.306 | −0.0024 | −0.0109 | yes | 2.960 | 0.21 to 0.41 |
| K2-L8-R6-VS-CODE | code | 8 | 5.44 | 0.034 | +0.0001 | +0.0002 | yes | 0.085 | 0.10 to 0.32 |
| L8-CODE | code | 8 | 5.18 | 0.035 | +0.0001 | +0.0005 | yes | 2.695 | 0.08 to 0.39 |
| K2-L8-R6-CODE | code | 8 | 5.33 | 0.059 | +0.0003 | +0.0001 | yes | 1.772 | 0.11 to 0.50 |
| K2-L8-CODE | code | 8 | 5.47 | 0.098 | +0.0002 | +0.0006 | yes | 2.798 | 0.12 to 0.44 |

![FLOW-R on every arm: the gap at eight steps per layer, filled where the convergence criterion holds, grouped by corpus](../figures/per_layer_flow_test/plf_flowr_gaps.png)

- **Fourteen of 31 models converge.** They are SR2 and the models that keep its fixed step and damping, at every depth and corpus (SR2, SR2-mix, SR2-2B, SO-TS, SO-CODE, L4-CODE, SR2-NP-L8, the four eight-layer code models), the eight-layer model with wells, L8-PMX-K16-NP (with the wells frozen it missed both parts of the criterion and approached its limit at first order, §7), F3.1-mix, and FO-b-PM2-CODE-NP, the one first-order model and the one two-layer model with wells that converges. Every other first-order arm fails (FO-b-OWT, FO-TS, the other FO-b models with wells, FO-b-PMX-K16-NP and FO-b-PM2-CODE-mix among them), as do F3.1 and VF0, the two damping variants (SR3-crit by 0.008 nats on the change from four to six steps per layer, D2 by 0.002 on the change from six to eight), SR4a-CODE (trained at two to four steps) and the four second-order two-layer models with wells (PMX, PMX-K16, PM2-PMX16, PM2-CODE; §6.1).
- **The pair force changes F3.1's verdict.** F3.1, the split-step control of [FLOW-C](The_Per_Layer_Flow_Test.md), was read on these batches on 2026-12-20, for the comparison with F3.1-mix. It does not converge here either: its penalty still falls, by 0.100 and 0.0105 nats, on both changes the criterion reads. F3.1-mix, the same recipe with a router-free mixture over every earlier token in place of the routed top-16 pair force, converges 0.113 nats from its trained model, beside SR2's 0.104. On SR2's recipe the swap keeps the verdict: SR2-mix converges (changes of +0.0097 and −0.0003 nats), 0.175 nats from its trained model, 0.07 further than SR2 on the same batches. On code the swap changes no verdict: FO-b-PM2-CODE-mix drifts like FO-b-PM2-CODE, by the same 0.041 nats from four to six steps per layer and on at 12 and 16, 0.23 to 0.25 nats further from its trained model; its as-trained walk was not run. FO-b-PM2-CODE-NP, the code recipe trained without a pair force, does converge: its penalty changes by +0.014 and −0.002 nats, 0.624 nats from its trained model, about the mixture's distance, and at 12 and 16 steps per layer it falls by 0.007 and 0.004. So on code the two models with a pair force, routed or mixture, drift and the model without one settles. On OpenWebText, FO-b-PMX-K16-NP, FO-b-PMX-K16's twin without a pair force, does not converge, and neither does VF0 below. Each of these models is one seed. The FS test of [The_Mixture_Pair_Force_Arm.md](../mean_field/The_Mixture_Pair_Force_Arm.md), §7.3, asked why. VF0, the same recipe trained without a pair force, does not converge either: its penalty meets the first tolerance and then rises by 0.044 nats from six to eight steps per layer. Holding the routed force's selection inside F3.1's flow, with or without its router term, moves each penalty by at most 0.01 nats. So the routed force does not keep F3.1 from settling through its selection, and why the mixture makes F3.1-mix settle is open.
- **Depth closes the gap.** At eight layers the code models sit 0.034 to 0.098 nats from their flows, against 0.37 for SO-CODE at two layers and 0.31 for L4-CODE at four, on the same corpus. The eight-layer model with wells, on OpenWebText, sits 0.400 nats from its flow, twice SR2-NP-L8's 0.191 on the same batches; why is read in [L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md). With wells, depth is also where the criterion is met: at eight layers the live flow converges, at two none of the nine models does within the step counts the criterion reads. At two layers the second-order ones need finer steps, and with them they settle (§6.2).
- **Training opens it at two layers.** SR2-2B passes at eight of its nine checkpoints while its gap grows from 0.008 at step 6,500 to 0.92 at the end (table below; [Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md) sets this against SR2-NP-L8).
- **Variable-step training moves the as-trained walk, not only the flow.** K2-L8-R6-VS-CODE, trained at 8, 12 and 16 steps, is the only model whose as-trained walk at four steps per layer costs less than a tenth of a nat (0.085, against 1.772 for its fixed-step parent).

SR2-2B along its training (2.13B tokens):

| checkpoint | trained perplexity | gap, 8 steps per layer | change from 6 to 8 | change from 4 to 6 | converges | kick share |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| step 6,500 | 104.15 | 0.008 | +0.0001 | +0.0002 | yes | 0.25 to 0.36 |
| step 16,500 | 70.18 | 0.079 | +0.0000 | +0.0009 | yes | 0.34 to 0.50 |
| step 32,500 | 61.59 | 0.486 | +0.0003 | −0.0002 | yes | 0.41 to 0.62 |
| step 48,500 | 59.01 | 0.619 | −0.0028 | −0.0181 | yes | 0.44 to 0.66 |
| step 65,000 | 57.79 | 0.691 | −0.0015 | +0.0204 | no | 0.46 to 0.69 |
| step 84,500 | 56.92 | 0.797 | −0.0012 | +0.0185 | yes | 0.46 to 0.72 |
| step 97,500 | 55.95 | 0.807 | +0.0020 | +0.0195 | yes | 0.45 to 0.77 |
| step 113,500 | 50.14 | 0.879 | +0.0073 | −0.0087 | yes | 0.43 to 0.84 |
| step 130,000 | 47.04 | 0.922 | +0.0043 | −0.0041 | yes | 0.42 to 0.86 |
| best checkpoint | 47.29 | 0.920 | +0.0057 | −0.0050 | yes | 0.42 to 0.86 |

The miss at step 65,000 is by 0.0004 nats, on the change from four to six steps per layer.

### 6.1 The two-layer models with exact wells, live and frozen

The nine two-layer models with exact wells were read again on 2026-12-03 with `walks=flow detach wells=live`, on the same batches and forwards as their frozen runs. Before any number was read, every check passed, including one wells' quadratic per substep (eight at $N = 8$) and the agreement with the model's own `substeps_per_layer` path to 0.0 in the logits. The trained model's loss equals the frozen run's at every model, exactly for six and within $4 \times 10^{-8}$ nats, float32 rounding, for three. Each run took 30 to 40 minutes, at a peak of 9.5 to 11.5 GB of resident memory.

| model | order | gap, wells live | gap, wells frozen | change from 6 to 8, live | change from 4 to 6, live | converges, live | converges, frozen |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| PMX-K16 | second | 0.352 | 0.333 | −0.0033 | −0.0299 | no | yes |
| PMX | second | 0.417 | 0.387 | +0.0003 | −0.0315 | no | no |
| PM2-CODE | second | 0.203 | 0.331 | −0.0016 | −0.0214 | no | no |
| PM2-PMX16 | second | 0.754 | 0.404 | −0.0264 | −0.0474 | no | no |
| FO-b-PMX | first | 0.427 | 0.584 | −0.0204 | +0.1352 | no | no |
| FO-b-PMX-K16 | first | 1.249 | 1.414 | +0.0411 | +0.1386 | no | no |
| FO-b-PMX-K16-NP | first | 0.961 | 1.430 | −0.0653 | +0.1115 | no | no |
| FO-b-PM2-PMX16 | first | 1.991 | 2.076 | −0.0085 | −0.0464 | no | no |
| FO-b-PM2-CODE | first | 0.421 | 0.692 | +0.0129 | +0.0413 | no | no |

The four second-order models at every step count, in nats:

| model, wells | 2 per layer | 3 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PMX-K16, live | 1.176 | 0.259 | 0.385 | 0.356 | 0.352 |
| PMX-K16, frozen | 0.722 | 0.298 | 0.358 | 0.339 | 0.333 |
| PMX, live | 0.883 | 0.324 | 0.448 | 0.417 | 0.417 |
| PMX, frozen | 0.841 | 0.292 | 0.415 | 0.386 | 0.387 |
| PM2-CODE, live | 0.444 | 0.193 | 0.226 | 0.205 | 0.203 |
| PM2-CODE, frozen | 0.524 | 0.337 | 0.372 | 0.341 | 0.331 |
| PM2-PMX16, live | 1.681 | 0.510 | 0.828 | 0.781 | 0.754 |
| PM2-PMX16, frozen | 0.877 | 0.276 | 0.462 | 0.406 | 0.404 |

- **With the wells live no two-layer model with wells converges.** PMX-K16 passed with the wells frozen by 0.0004 nats on the change from four to six steps per layer, under a definition whose equation changed with the number of substeps ([FLOW-C](The_Per_Layer_Flow_Test.md) note, §3.7). With them live it misses that part by 0.010, and it leaves the list of converging models.
- **PMX, PMX-K16 and PM2-CODE miss only between four and six steps per layer.** From six to eight they change by 0.0003 to 0.0033 nats, inside the bound; from four to six by 0.021 to 0.031, outside it (PM2-CODE by 0.0014). In the asymptotic range of a second-order flow the later change is 0.35 of the earlier (§3.2); here it is, in size, 0.01 to 0.11 of it. So the reading at four steps per layer is not yet in that range. A layer at $L = 2$ covers $\Delta t = 4$, so each of four substeps is a whole unit of depth time, as long as an eight-layer model's trained step. At eight layers the live flow is also far from its limit at one to two steps per layer (L8-PMX-K16-NP: 0.598 at two, 0.397 at four, on these batches). The length alone does not explain the miss. SR2, SO-TS and SO-CODE take substeps of the same length and have settled by four steps per layer: they change by at most 0.0013 nats on OpenWebText and TinyStories and by 0.008 on code. So the length matters through the wells: the likely reading is that their force, re-taken at each substep, changes along the motion faster than substeps this long resolve. At finer steps all three have settled by eight steps per layer, as their last change suggested (§6.2). Their levels: PMX-K16 and PMX sit 0.02 and 0.03 nats above their frozen readings, PM2-CODE 0.13 below.
- **PM2-PMX16 is still moving at eight steps per layer.** Its change from six to eight, 0.026 nats, is 0.56 of its change from four to six, the ratio of a first-order approach (0.50) rather than a second-order one, and its gap, 0.754, is nearly twice its frozen 0.404. At 12 and 16 steps per layer it stops moving (§6.2).
- **The first-order models fail as before,** as every first-order arm does with or without wells. Their changes are not monotone in $k$ (FO-b-PMX: 0.313, 0.448, 0.427 at 4, 6 and 8 steps per layer) or above 0.04 nats. With the wells live their gaps are 0.09 to 0.47 nats lower.
- **At two steps per layer the live flow departs further.** PMX-K16 reads 1.176 nats against 0.722 frozen, PM2-PMX16 1.681 against 0.877. At two steps a substep spans half the layer, and the wells' quadratic taken at its start is used for two units of depth time.

So the live definition, which made the eight-layer model's flow converge, does not show the two-layer models with wells converging within the step counts the criterion reads. For three of the four second-order ones the miss sits at the coarsest of those step counts. Their convergence order with the wells frozen, about 1 between 4 and 32 substeps per layer ([First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §11), was read with the occupation frozen at a point that moves with $k$. That is the $1/k$ term which made the eight-layer flow approach its limit at first order. It has not been read with the wells live.

### 6.2 The same models at finer steps

**Why.** Three of the four second-order models above miss the criterion only on its coarsest change, and PM2-PMX16 was still moving at eight steps per layer (§6.1). Whether these flows have a limit cannot be decided from four, six and eight steps per layer alone, so the nine models were read again at 8, 12 and 16 steps per layer (2026-12-03 to 2026-12-04).

**What was run.** The live runs of §6.1, with the same script, batches and options, and `factors=1,8,12,16`: the per-layer flow at $N$ = 16, 24 and 32, against the trained model at $N = 2$. From `notebooks/conservative_arch/scaleup/debug`, with `F` the run folder and the kind as in §6.1:

```bash
python3 refinement_flow_confirmation.py OUT $F <kind> name=<stem>-wellslive-fine seed=20261009 walks=flow detach wells=live factors=1,8,12,16
```

The two code models add their `ckpt=` and `threads=6`, as in their live runs. Every check passed before a number was read. At the step counts the two runs share, the trained model's loss and the penalty at eight steps per layer equal those of §6.1 bit for bit. Each run took 34 to 60 minutes, at a peak of 9.7 to 11.7 GB of resident memory.

**How it is read.** The criterion (§2) is registered on four, six and eight steps per layer, and every verdict of §6 and §6.1 stands under it. Here the same two tolerances are applied one refinement further, as a description and not as a call:

$$\lvert P_{16} - P_{12} \rvert \le 0.01 \quad \text{and} \quad \lvert P_{12} - P_{8} \rvert \le 0.02 \quad \text{nats}.$$

The step counts are twice the registered ones, so the geometry of §3.2 carries over: for a second-order flow in its asymptotic range the reading at 16 steps per layer then lies within 0.01 nats of the limit, and the later change is 0.35 of the earlier one (0.50 for a first-order approach).

Penalties in nats, wells live; the columns at 4, 6 and 8 steps per layer are the runs of §6.1, those at 12 and 16 the new ones:

| model | order | 4 per layer | 6 | 8 | 12 | 16 | change from 8 to 12 | change from 12 to 16 | reading |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PM2-CODE | second | 0.2265 | 0.2051 | 0.2034 | 0.2032 | 0.2031 | −0.0002 | −0.0001 | settles |
| PMX-K16 | second | 0.3854 | 0.3555 | 0.3523 | 0.3500 | 0.3488 | −0.0023 | −0.0012 | settles |
| PMX | second | 0.4484 | 0.4169 | 0.4173 | 0.4177 | 0.4178 | +0.0004 | +0.0001 | settles |
| PM2-PMX16 | second | 0.8282 | 0.7807 | 0.7543 | 0.7481 | 0.7540 | −0.0062 | +0.0059 | settles, within 0.006 |
| FO-b-PMX | first | 0.3125 | 0.4478 | 0.4274 | 0.4242 | 0.4257 | −0.0032 | +0.0015 | settles |
| FO-b-PM2-CODE | first | 0.3671 | 0.4083 | 0.4212 | 0.4346 | 0.4425 | +0.0134 | +0.0079 | within the tolerances, still rising |
| FO-b-PMX-K16-NP | first | 0.9146 | 1.0261 | 0.9608 | 0.9599 | 0.9514 | −0.0009 | −0.0085 | within the tolerances, not settled |
| FO-b-PMX-K16 | first | 1.0695 | 1.2082 | 1.2493 | 1.2927 | 1.3399 | +0.0434 | +0.0472 | does not converge |
| FO-b-PM2-PMX16 | first | 2.0461 | 1.9997 | 1.9912 | 2.1347 | 2.2137 | +0.1435 | +0.0790 | does not converge |

![The nine two-layer models with exact wells, wells live, from 4 to 16 steps per layer: above, the penalty, second order left and first order right; below, the absolute change between successive step counts against the criterion's two tolerances](../figures/per_layer_flow_test/plf_fine.png)

- **All four second-order models settle.** From 8 to 16 steps per layer none moves by more than 0.006 nats per refinement, PMX and PM2-CODE by at most 0.0004. Their limits: PM2-CODE 0.203, PMX-K16 0.349, PMX 0.418, PM2-PMX16 about 0.75. The misses of §6.1 were the coarseness of four steps per layer, as the small ratio of their later to their earlier change suggested, not the absence of a limit. PMX-K16 approaches from above without turning back (0.3555, 0.3523, 0.3500, 0.3488 from 6 to 16 steps per layer). PM2-PMX16 is the one that moves both ways, down by 0.0062 and up by 0.0059, so its limit is known to within about 0.006 nats.
- **Half a unit of depth time resolves the wells.** At $L = 2$ a layer covers $\Delta t = 4$, so a substep is a whole unit of depth time at four steps per layer and half a unit at eight. §6.1 read the miss as the wells' force, re-taken at each substep, changing along the motion faster than whole-unit substeps resolve. That fits: from eight steps per layer on, every second-order model with wells changes by less than the criterion allows, as SR2, SO-TS and SO-CODE, with no wells, already do from four.
- **FO-b-PMX settles as well,** at about 0.425 nats (changes −0.0032 and +0.0015), after a start that is not monotone (0.313, 0.448 and 0.427 at four, six and eight steps per layer).
- **Two first-order models meet the tolerances without having settled.** FO-b-PMX-K16-NP's last change, −0.0085, is nine times the one before it. FO-b-PM2-CODE still rises, by 0.0134 and then 0.0079, a ratio of 0.59, near the 0.50 of a first-order approach; if that is what it is, its limit lies near 0.466 nats, 0.024 above its reading at 16 steps per layer.
- **Two first-order models do not converge.** FO-b-PMX-K16's penalty rises by 0.043 and 0.047 nats per refinement, about 0.011 per added step per layer, with no sign of slowing: the more finely its flow is resolved, the further it lies from the trained model. FO-b-PM2-PMX16 falls from four to eight steps per layer (2.046 to 1.991) and then rises by 0.144 and 0.079 nats, a ratio of 0.55. If those two changes were already a first-order approach its limit would lie near 2.45 nats, but the turn at eight steps per layer says the range is not asymptotic, so that number is a guess.

**Reading.** With the wells live, every second-order two-layer model with wells has a per-layer flow, reached once a substep is half a unit of depth time, and its trained step lies 0.20 to 0.75 nats from it: a perplexity 1.23 to 2.13 times the trained model's. That is a statement about convergence, not closeness; the level SR2's call R2 allowed, 0.25 nats, is met by PM2-CODE alone. Among the first-order models one settles, two drift within the tolerances and two have no limit in reach, the split by order that the other arms of §6 show, with one exception: FO-b-PM2-CODE-NP, first order with wells and no pair force, converges on four, six and eight steps per layer and still falls inside the tolerances at 12 and 16 (§6). What this reading leaves as it was: the registered verdicts of §6 and §6.1 (14 of 31 models converge on four, six and eight steps per layer), and the convergence orders of [First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §11, which are read on the logits' distance to a reference at twice the finest step count, not on the penalty, and have still not been read with the wells live.

## 7. The same model on both batch sets

| model | trained perplexity, [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches | trained perplexity, fresh batches | gap, Cell 6b-7's batches | gap, fresh batches |
| --- | ---: | ---: | ---: | ---: |
| SR2 | 57.59 | 55.04 | 0.129 | 0.104 |
| SR2-NP-L8 | 47.81 | 46.26 | 0.200 | 0.191 |
| L8-PMX-K16-NP, wells live | 46.90 | 46.11 | 0.424 | 0.400 |
| L8-PMX-K16-NP, wells frozen | 46.90 | 46.11 | 0.819 | 0.792 |

Three models are read on both sets. Their levels moved by 0.025 nats for SR2, 0.009 for SR2-NP-L8, and 0.024 and 0.027 for L8-PMX-K16-NP with the wells live and frozen. L8-PMX-K16-NP's differences between step counts barely moved with the draw. With the wells frozen its changes from four to six and from six to eight steps per layer are 0.032 and 0.016 nats on Cell 6b-7's batches and 0.033 and 0.016 on fresh ones, each about half the one before on both sets, a first-order approach. That approach came mostly from the flow's definition, which froze the wells' occupation at the first substep's midpoint, a point that moves with the number of substeps. With the wells' quadratic and occupation re-taken at every substep (option `wells=live`), the changes are 0.0029 and 0.0013 nats on Cell 6b-7's batches and 0.0025 and 0.0013 on fresh ones, and the criterion holds on both. The gap at eight steps per layer, 0.424 and 0.400, is about twice SR2-NP-L8's. That excess goes with the trained model ([L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md)). The live definition has been the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) for every model with exact wells since 2026-12-02, and every such row of §6 is read with it; at two layers it does not bring convergence (§6.1). SR2-NP-L8, the model the book's smooth-flow claim rests on, meets the criterion on the fresh batches as on [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s: 0.191 nats from the trained model, with changes of 0.0007 and 0.0006 nats from four to six and from six to eight steps per layer, against [FLOW-C](The_Per_Layer_Flow_Test.md)'s 0.200.

## 8. Limits

- **The per-batch losses are not saved,** so the batch-to-batch spread of the penalty, and with it the standard error of a gap, can only be inferred (§3.1). Saving them in the JSON would cost nothing.
- **One fresh draw.** The replication is one second sample; the three models read on both draws moved by 0.025, 0.009 and 0.024 nats (L8-PMX-K16-NP with the wells live), and a third seed would show whether that is typical of the difference between draws.
- **The thresholds are conventions.** 0.01 and 0.02 nats were chosen before the run, not derived; §3.2 shows what they imply for a second-order flow in its asymptotic range, and the dip at three steps per layer (§3.4) is a reminder that two and three steps per layer are outside that range.
- **Models were trained once,** and most were read only at their best checkpoint.

## 9. Files

- Code and options: as FLOW-C ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §8); FLOW-R is `seed=20261009`.
- Outputs: each model's results folder under `notebooks/conservative_arch/scaleup/results/`, as `refinement_flow_confirmation_<name>_seed20261009.json` and `_output.txt`. A model with exact wells has both readings: the frozen one under that name and the live one as `<name>-wellslive_seed20261009`. The nine two-layer ones also have the finer refinements of §6.2 as `<name>-wellslive-fine_seed20261009`.
- Figures: `companion_notes/figures/_make_per_layer_flow_test_figs.py` into `figures/per_layer_flow_test/` (`plf_flowr_gaps.png`, `plf_cauchy.png`, `plf_fine.png`). Its loader uses a model's live reading wherever it has one and adds the finer refinements to it, after checking that the step count both runs share agrees; the tables of §6 are printed from the same outputs.
