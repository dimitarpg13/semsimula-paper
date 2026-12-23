# 8. The Splitting Error

**What this file is.** The first test of the CPU queue ([file 7](07_The_CPU_Queue.md), §7.1), run on 2026-12-21. It asks which layer step lands closer to the continuous flow of the layer's own equation: the current step, or the series step of route 3. It sets out the question, the two steps and the reference, the mathematics that orders their errors, how the test was run and checked, the results, the calls and what they change. The calls SPL1–SPL3 were confirmed by the author on 2026-12-21, before the run.

## Contents

- [8.1 Summary](#81-summary)
- [8.2 Definitions](#82-definitions)
- [8.3 The question, and what the mathematics says](#83-the-question-and-what-the-mathematics-says)
- [8.4 The test](#84-the-test)
- [8.5 Checks](#85-checks)
- [8.6 Results at the trained step](#86-results-at-the-trained-step)
- [8.7 The sweep: how the error falls with the step](#87-the-sweep-how-the-error-falls-with-the-step)
- [8.8 The calls](#88-the-calls)
- [8.9 Readings](#89-readings)
- [8.10 What it changes, and what is open](#810-what-it-changes-and-what-is-open)
- [8.11 The twin trained with the series step (R3T3)](#811-the-twin-trained-with-the-series-step-r3t3)
- [8.12 Reproduce](#812-reproduce)

## 8.1 Summary

- **At the trained step the two steps are equally far from the flow.** On SR2-NP-L8 the series step's median error is within 6% of the current step's at every layer, and within 1.6% except at layer 1. The series step is closer only at layer 5, by 0.1%. SPL3 misses. Route 3's case rests on its cost.
- **Neither step is close to the flow at the trained step size.** One layer step lands between 2% (layer 1) and 37% (layer 0) of its own move away from the frozen flow, in the median. Halving the step divides the error by 4 to 8, so at $\Delta t = 1$ the error is not yet ordered by its leading term. SPL2 misses at six of the eight layers, and the reason is this regime, not a fault of the test.
- **Where the soft modes go hardly matters.** A symmetric version of the current step and the series step differ only in where the 16 softer modes and the friction off $\mathrm{span}(U)$ are integrated. Their errors agree to within 4.4% at every step size from $\Delta t$ to $\Delta t / 32$. The low-rank part's own splitting error is a small share of the step's error; the rest comes from the force left in the kick.
- **The current step is first-order accurate, as the book's corollary says.** Its friction sub-step follows the whole kick (A B O A), which is not symmetric. Under sub-stepping its error falls as $1/n$, while the series step and the palindromic order of the book's experiment SR1 fall as $1/n^{2}$. At 32 sub-steps the current step's error is up to 7.9 times theirs. At the trained step, and at two sub-steps, the difference is at most 3.6%.
- **A model trained with the series step lands closer to its flow (R3T3 hits).** On the twin SR2-NP-L8-r3, trained with the series step, the geometric mean over the layers of the median error is 0.079 in position and 0.400 in velocity, against 0.100 and 0.586 for SR2-NP-L8 with the current step: 21% and 32% lower. On the twin's weights the two steps again agree to within 2.3% at every layer, so the gain is in the trained layers, not in the step that evaluates them (§8.11). One seed of each model.

## 8.2 Definitions

- **SR2-NP-L8.** The eight-layer second-order model with SR2's exact damped flow of the stiff modes and no pair force, best checkpoint (step 31,000; the model's settled perplexity is 49.27). Its layer step is the one route 3 would replace.
- **The layer's frozen equation.** At each layer, the context $\xi$ (the channels' summary of earlier tokens), the well bank's parameters and the low-rank factor $G$ of the curvature $L = G G^{\top}$ of $V_\theta$ at the layer's input are computed once and held fixed. Each token then moves under

$$
\dot{h} = v, \qquad \dot{v} = -\gamma v + \frac{f(h)}{m},
$$

  over depth time $\Delta t = 1$, with $\gamma = 0.1$, $m$ the token's mass, and $f = f_\theta + f_\phi$ the force the layer's kick evaluates at the frozen context ([file 2](02_The_SVD_in_the_Layer_Step.md), §2.1). The LayerNorm projection after the step is not part of the equation, and every comparison here is made before it.
- **The low-rank force.** $f_L(h) = s_L - L h$, the linearisation of $V_\theta$'s low-rank part at the layer's input ($s_L = G \mu_G$). It is the same in both steps and in the reference.
- **The current step (A B O A).** The step SR2-NP-L8 was trained with. A: the exact damped flow over $\Delta t / 2$ of the drift and of the 16 stiffest modes of $L$ (the columns of $U$, from the float64 Gram solve), with their friction. B: the kick $f(h) - U U^{\top} f_L(h)$ at the midpoint, over $\Delta t$. O: the friction $e^{-\gamma \Delta t}$ on the complement of $\mathrm{span}(U)$ (applied to all of the velocity, then undone on $\mathrm{span}(U)$). A again. Applied in that order.
- **The series step (A B A).** Route 3's step. A: the exact damped flow over $\Delta t / 2$ of the drift, the whole low-rank force $f_L$ and the friction on all of $\mathbb{R}^{d}$, by its Taylor series on the factor space ([file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md)). B: the kick $f(h) - f_L(h)$. A again. No O sub-step.
- **The palindromic order (SR1).** The current step with its friction split around the kick, A, O over $\Delta t / 2$, B, O over $\Delta t / 2$, A, with the same single force evaluation: the book's `eq:gx-palindrome`, which the planned experiment SR1 would train with (book §9.8, `cor:gx-order`; SR1 in the table of planned experiments, §9). Here it is not trained; it is evaluated on SR2-NP-L8's weights as a third step. A second symmetric order, the kick split around the friction (A, half kick, O, half kick, A), was also run; it agrees with this one to four digits at every layer and step size, and is not shown.
- **The reference.** The same frozen equation in $n$ sub-steps of length $\Delta t / n$, each a full series step (A B A) with the kick at the sub-step's midpoint, at $n = 64$ and $n = 128$.
- **The errors.** For a step's output $(h_{\mathrm{out}}, v_{\mathrm{out}})$ from the input $(h_{\mathrm{in}}, v_{\mathrm{in}})$, against the reference's $(h_{\mathrm{ref}}, v_{\mathrm{ref}})$ at $n = 128$, per token:

$$
e_h = \frac{\lVert h_{\mathrm{out}} - h_{\mathrm{ref}} \rVert}{\lVert h_{\mathrm{ref}} - h_{\mathrm{in}} \rVert}, \qquad
e_v = \frac{\lVert v_{\mathrm{out}} - v_{\mathrm{ref}} \rVert}{\lVert v_{\mathrm{ref}} - v_{\mathrm{in}} \rVert}.
$$

  So $e_h$ is the position error as a share of how far the flow moves the token over the step, and $e_v$ the velocity error as a share of how much the flow changes the velocity. A value of $e_v$ above 1 means the step's velocity error is larger than the change the flow makes.
- **The half-step factor.** The median error of two steps of $\Delta t / 2$, divided by the median error of one step of $\Delta t$.
- **$\omega \tau$.** For the stiffest mode of a token's $L$, $\omega = \sqrt{\lambda_{\max} / m}$ times the half step $\tau = \Delta t / 2$: how stiff the low-rank part is on the scale of the A sub-step.

## 8.3 The question, and what the mathematics says

**The question.** Route 3 was built to remove the per-token float64 SVD. It changes the step as well: all 32 modes go into the exact flow instead of 16, and the friction moves inside the flow on the whole space. The book states that whether the whole step lands closer to the continuous flow is not measured (§30.4, `par:cfp-series-step`). File 7 registered the test.

**Splitting errors.** Write the layer's vector field as a sum of parts, each of which can be integrated on its own: $X_{\mathrm{A}}$ (what the A sub-step integrates exactly), $X_{\mathrm{B}}$ (the kick's force, which depends on position only) and, in the current step, $X_{\mathrm{O}}$ (the friction off $\mathrm{span}(U)$). A step composes the exact flows of the parts. By the Baker–Campbell–Hausdorff formula, two flows composed in sequence differ from the flow of their sum at second order:

$$
e^{\Delta t Y} e^{\Delta t X} = e^{\Delta t (X + Y) + \frac{1}{2} \Delta t^{2} [X, Y] + O(\Delta t^{3})},
$$

with the sign of the bracket fixed by the order of composition (book, proof of `cor:gx-order`), and a symmetric composition $e^{\frac{\Delta t}{2} X} e^{\Delta t Y} e^{\frac{\Delta t}{2} X}$ has no $\Delta t^{2}$ term. Its logarithm contains only odd powers of $\Delta t$; the leading error is

$$
\Delta t^{3} \left( \tfrac{1}{12} [Y, [Y, X]] - \tfrac{1}{24} [X, [X, Y]] \right) + O(\Delta t^{5}).
$$

**The three steps in these terms.**

- **The series step** is $e^{\tau X_{\mathrm{A}}'} e^{\Delta t X_{\mathrm{B}}'} e^{\tau X_{\mathrm{A}}'}$, where the primes mark the series step's own parts (all of $f_L$ and all of the friction in A, the rest in B), with $\tau = \Delta t / 2$; symmetric, so second-order accurate, with a local error of order $\Delta t^{3}$.
- **The palindromic order** is symmetric twice over (O around B, then A around the result), so second-order accurate too.
- **The current step** is $e^{\tau X_{\mathrm{A}}} e^{\Delta t X_{\mathrm{O}}} e^{\Delta t X_{\mathrm{B}}} e^{\tau X_{\mathrm{A}}}$ (right to left). It is symmetric in A but not in B and O, so its local error has the term $\frac{1}{2} \Delta t^{2} [X_{\mathrm{B}}, X_{\mathrm{O}}]$. Up to its sign the bracket is $(0, -\gamma f_{\mathrm{B}} / m)$, the kick's force per unit mass times the friction, so it is non-zero whenever $\gamma \gt 0$ and the kick's force off $\mathrm{span}(U)$ is. The step is first-order accurate in the coupling of force and friction. The book proves this (§9.8, Corollary 43, `cor:gx-order`) and proposes the palindrome as a free repair. In the exact identity of the flow gap ([depth_ladder/The_Flow_Gap_Bound.md](../../depth_ladder/The_Flow_Gap_Bound.md), §3) the effect sits in the impulse-placement term (ii) on the complement of $\mathrm{span}(U)$, where the step's response to the kick is $\frac{\tau}{2} e^{-\gamma \tau}$: the friction of the whole step applied after the impulse. The identity's term (iii), the drift–friction split of the free motion, is symmetric and of order $(\gamma \tau)^{2} / 12$.

**What the order predicts, and what it does not.**

- **Under sub-stepping** ($n$ sub-steps of $\Delta t / n$), a symmetric step's error falls as $1/n^{2}$, so doubling $n$ divides it by 4. The current step's error has a part that falls only as $1/n$, with a small constant, since it is proportional to $\gamma = 0.1$. Once that part dominates, doubling $n$ divides the error by 2.
- **For one step**, two half steps of a symmetric step give $2 \left( c_3 (\Delta t / 2)^{3} + c_5 (\Delta t / 2)^{5} \right) = \frac{1}{4} c_3 \Delta t^{3} + \frac{1}{16} c_5 \Delta t^{5}$ at leading orders. So the half-step factor is $1/4$ when the $\Delta t^{3}$ term dominates, and falls toward $1/16$ as the $\Delta t^{5}$ term takes over. A factor well below $1/4$ says the step is too long for its leading term to order the error. SPL2's band (a sixth to a third) was set to detect this.
- **Which step is closer** is not settled by the order at all. The series step removes the low-rank part's own share of the error: the current step's kick integrates the 16 softer modes as leapfrog would, and it splits the friction from the drift off $\mathrm{span}(U)$. But moving the soft modes into A changes the brackets with what stays in the kick as well: the diagonal springs and the bank's nonlinear remainder. The total can grow or shrink. That is why it was measured.

## 8.4 The test

**Data.** SR2-NP-L8's best checkpoint, rebuilt from its tag by `debug/code_arm.py` (through `eigensolve_routes.build`), in evaluation mode with layer checkpointing off. Tokens: the 16 OpenWebText validation windows of the eigensolve study's CPU reading, 4 batches of 4 windows of 512 tokens, batch seed 20261009. That gives 8,192 tokens per layer.

**States.** The float32 model runs its own forward pass on each batch. A wrapper on `_layer_step_langevin_core` records, at every layer, the step's inputs: $h$, $h_{\mathrm{prev}}$ (the velocity is $v = h - h_{\mathrm{prev}}$ at $\Delta t = 1$), the mass, the friction and the context $\xi$. Each step and the reference start from the same recorded state, so the test measures the error of one layer step, not an error carried through the stack. Layer 0 starts from rest: the stack sets $h_{\mathrm{prev}} = h$ at the embedding.

**Precision.** The measurement runs in float64, on a second build of the model converted with `.double()`, so rounding cannot blur the errors of one step. The series uses 30 terms. The friction is $\gamma = 0.1$ exactly in all three steps; the recorded float32 value is $0.1 + 1.5 \times 10^{-9}$.

**Per layer, in float64.**

1. Set the depth-conditioned bank to the layer (`V_theta.set_active_layer`), since the model's forward pass does this in a patched layer step.
2. From the recorded $\xi$ and $h$: the well parameters, $G$, $s_L$, the 16 stiffest modes by the model's own `lowrank_modes` (Gram driver, mode cap 16), and $M = G^{\top} G$.
3. The force $f$ at any state: the model's `_layer_forces` at that state, with the frozen $\xi$ and well parameters.
4. One step of each kind; two half steps of each; the reference at $n = 64$ and $n = 128$; the current step at $n = 64$.

**The sweep.** On the first window of the first batch (512 tokens), per layer: the current step, the series step and both symmetric orders of the current step at $n = 1, 2, 4, 8, 16, 32$ sub-steps, against the reference at $n = 128$. This was not in the registered design. It was run after SPL2 missed, to tell a fault of the test from the regime of the step, and then extended with the palindromic order to find the source of the current step's slow convergence.

**Cost.** About 1,060 force evaluations per layer and batch, 85 seconds per layer on 6 threads of machine A; 46 minutes in all, peak memory 14.6 GB. The sweep took 4.5 minutes.

## 8.5 Checks

All hold at every layer and batch; the largest values over the 32 layer-batch pairs:

| check | what it compares | largest relative difference |
| --- | --- | --- |
| rebuilt current step | the test's current step against the model's own layer step, same float64 input, before the projection | 7.0e-15 |
| rebuilt series step | the test's series step against the model's own step with the switch on, same number of terms | 6.9e-15 |
| float32 against float64 | the float32 model's own step in its forward pass against the float64 step | 2.4e-05 |
| series terms | the series at 30 terms against 40 | 0 |
| float64 force | in the smoke run: a finite difference of the force at 1e-7 against one at 1e-5 (in float32 the first would be noise) | 6.5e-07 |

So the test computes the model's own steps, in float64, from the model's own states.

**Against an earlier measurement.** The current step's $e_h$ is the registered per-layer flow gap $g(1)$ of [depth_ladder/Near_Flow_Criteria.md](../../depth_ladder/Near_Flow_Criteria.md), §3.2, with a different reference (the series step at 128 sub-steps here, the current step at 16 there) and different tokens. On the same checkpoint, [The_Flow_Gap_Bound.md](../../depth_ladder/The_Flow_Gap_Bound.md), §6.2, measured the median gap per layer as 0.346, 0.018, 0.036, 0.092, 0.060, 0.112, 0.176 and 0.256; this test finds 0.365, 0.020, 0.041, 0.093, 0.066, 0.116, 0.178 and 0.255. They agree to between 0% and 13%, layer by layer.

## 8.6 Results at the trained step

![Per layer, the median and 90th percentile of each step's error against the reference, for one step and two half steps, with the reference's own error and the gap between the current and series references](../../figures/route3_design/rd_split_error.png)

The medians over 8,192 tokens per layer. "Ratio" is the median over tokens of the series step's error divided by the current step's; "series closer" the share of tokens on which the series step's error is smaller.

| layer | largest omega tau | current, position | series, position | ratio | series closer | current, velocity | series, velocity | ratio | series closer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.99 | 0.3650 | 0.3692 | 1.011 | 0.1% | 0.9897 | 0.9954 | 1.006 | 0.0% |
| 1 | 1.52 | 0.0203 | 0.0215 | 1.031 | 17.7% | 0.1205 | 0.1235 | 1.008 | 24.5% |
| 2 | 1.48 | 0.0407 | 0.0413 | 1.007 | 14.4% | 0.2290 | 0.2296 | 1.000 | 49.1% |
| 3 | 1.71 | 0.0932 | 0.0937 | 1.003 | 14.9% | 0.6571 | 0.6576 | 1.001 | 31.9% |
| 4 | 1.83 | 0.0665 | 0.0672 | 1.007 | 15.1% | 0.5521 | 0.5540 | 1.000 | 43.7% |
| 5 | 1.79 | 0.1157 | 0.1156 | 0.999 | 67.7% | 0.4717 | 0.4712 | 0.999 | 90.9% |
| 6 | 1.71 | 0.1784 | 0.1785 | 1.000 | 48.9% | 0.8892 | 0.8889 | 1.000 | 65.7% |
| 7 | 1.80 | 0.2553 | 0.2553 | 1.000 | 28.6% | 3.3345 | 3.3350 | 1.000 | 32.5% |

**The reference and the regime**, per layer (medians):

| layer | reference, 64 against 128, position | current against series at 64, position | half-step factor, current, position | the same, velocity | half-step factor, series, position | the same, velocity |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.0e-05 | 9.0e-05 | 0.228 | 0.248 | 0.225 | 0.250 |
| 1 | 2.7e-06 | 5.5e-05 | 0.187 | 0.153 | 0.170 | 0.144 |
| 2 | 5.5e-06 | 3.6e-05 | 0.211 | 0.119 | 0.208 | 0.118 |
| 3 | 4.1e-06 | 5.7e-05 | 0.131 | 0.160 | 0.128 | 0.159 |
| 4 | 5.0e-06 | 4.7e-05 | 0.198 | 0.152 | 0.195 | 0.150 |
| 5 | 5.0e-06 | 3.1e-05 | 0.124 | 0.147 | 0.124 | 0.146 |
| 6 | 5.0e-06 | 7.5e-06 | 0.141 | 0.201 | 0.141 | 0.201 |
| 7 | 4.2e-06 | 2.1e-06 | 0.196 | 0.207 | 0.196 | 0.207 |

![Left: per layer, the series step's error over the current step's, token by token, with the share of tokens on which the series step is closer. Right: the half-step factor of both steps against the band of SPL2](../../figures/route3_design/rd_split_ratio.png)

**What the tables show.**

- **The two steps are nearly the same distance from the flow.** The ratio's median lies between 0.999 and 1.031 for position and between 0.999 and 1.008 for velocity. Where it differs from 1 by more than a percent (layers 0 and 1), the series step is the worse one: on layer 0 it is farther on 99.9% of tokens, by about 1%.
- **The step is far from the flow.** The current step's median position error is 37% of the move at layer 0, 2% to 9% at layers 1 to 4, and 12% to 26% at layers 5 to 7. The velocity errors are larger: at layer 7 the step's velocity error is 3.3 times the change the flow makes. Layer 0's position error is high partly because it starts from rest: the flow then moves the token only by the force's response, of order $\Delta t^{2}$, while the step's error is of order $\Delta t^{3}$, so their ratio is of order $\Delta t$ rather than $\Delta t^{2}$.
- **The step is not in the asymptotic regime.** The half-step factors lie between 0.12 and 0.25. Below a sixth (layers 1 to 6, for position or velocity or both) the $\Delta t^{5}$ term is as large as the $\Delta t^{3}$ term or larger. [Near_Flow_Criteria.md](../../depth_ladder/Near_Flow_Criteria.md), §4.1, found the same from the flow gap: the trained step "sits just outside the asymptotic range".

## 8.7 The sweep: how the error falls with the step

![Per layer, the median position error of the current step, the series step and the palindromic order at 1 to 32 sub-steps per layer step, with slopes 1/n and 1/n squared](../../figures/route3_design/rd_split_sweep.png)

One window of 512 tokens. The factor by which the median position error falls when $n$ doubles, at the finest doubling (16 to 32), and the ratio of the errors at two step sizes:

| layer | factor 16 to 32, current | factor 16 to 32, series | factor 16 to 32, palindrome | current over palindrome, n = 1 | current over palindrome, n = 32 | series over palindrome, n = 1 | series over palindrome, n = 32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.418 | 0.239 | 0.239 | 0.998 | 3.70 | 1.009 | 0.981 |
| 1 | 0.488 | 0.238 | 0.238 | 0.966 | 7.94 | 1.032 | 1.044 |
| 2 | 0.406 | 0.238 | 0.238 | 0.992 | 2.83 | 1.006 | 1.005 |
| 3 | 0.478 | 0.237 | 0.237 | 0.994 | 5.68 | 1.002 | 1.014 |
| 4 | 0.421 | 0.238 | 0.238 | 0.991 | 3.74 | 1.002 | 1.006 |
| 5 | 0.393 | 0.238 | 0.238 | 0.999 | 2.68 | 0.998 | 1.000 |
| 6 | 0.286 | 0.236 | 0.236 | 1.000 | 1.29 | 1.000 | 1.000 |
| 7 | 0.250 | 0.237 | 0.237 | 1.000 | 1.07 | 1.000 | 1.000 |

The factor of a second-order step against a reference at $n = 128$ is not exactly $1/4$: with errors $c/n^{2}$, the measured error at $n$ is $c (1/n^{2} - 1/128^{2})$, which gives $0.238$ from 16 to 32. The series step and the palindrome match it at every layer.

**What the sweep shows.**

- **The asymptotic regime starts at about four sub-steps.** The series step's factor is 0.24 to 0.25 from $n = 4$ on, at every layer; between $n = 1$ and $n = 4$ it is lower (down to 0.04 at layer 0, which starts from rest).
- **The current step converges at first order.** Its factor climbs toward 0.5 at layers 0 to 5 (0.39 to 0.49 at the finest doubling); at layers 6 and 7 the first-order part is still small at $n = 32$. The palindromic order, with the same force evaluations and only the friction moved, converges at second order. So the slow convergence comes from the order of B and O, as `cor:gx-order` predicts.
- **At the trained step the order does not matter.** At $n = 1$ the current step is within 3.4% of the palindrome, and at layer 1 it is the closer of the two. The first-order term is proportional to $\gamma \Delta t$ and is swamped by the higher-order terms at $\Delta t = 1$; it shows from about $n = 4$ to 8 on.
- **Where the soft modes go matters little at any step.** The series step and the palindrome are both symmetric, and differ in where the 16 softer modes and the off-span friction are integrated. Their errors agree to within 2% (series closer) and 4.4% (palindrome closer) at every $n$, the largest difference at layer 1.

## 8.8 The calls

Confirmed by the author on 2026-12-21, before the run; scored on the full run (16 windows).

- **SPL1 (the reference holds): HIT.** At every layer the reference's own error (64 against 128) is between 2.7e-6 and 1.0e-5 in position and between 1.1e-5 and 5.8e-5 in velocity, and the current step at $n = 64$ agrees with the series step at $n = 64$ to within 9.0e-5 and 3.2e-4. The smaller of the two steps' median errors is 0.020 in position and 0.12 in velocity at its lowest, so both are below a tenth of it by more than two orders of magnitude.
- **SPL2 (the regime): MISS.** The half-step factor lies in the band from a sixth to a third, for both steps and both measures, at layers 0 and 7 only. At layers 1 to 6 it falls below a sixth for velocity, or position, or both (lowest 0.118, layer 2, velocity).
- **SPL3 (the series step is closer): MISS.** The series step's median position and velocity errors are both below the current step's only at layer 5 (0.1157 against 0.1157 rounded; 0.4712 against 0.4717). At layer 6 the velocity error is lower and the position error higher. At layers 0 to 4 and 7 neither is lower.

**SPL2's miss and the rule in file 7.** File 7 said that if SPL1 or SPL2 misses, the test is repaired before anything is read. The sweep shows there is nothing in the test to repair. The series step converges at exactly the second-order rate against the reference from four sub-steps on, the rebuilt steps match the model's own to rounding, and the reference agrees with itself to $10^{-5}$. SPL2 misses because the trained step is outside the asymptotic regime, which is what the call was there to detect. File 7's order check anticipated that case: such layers are "outside the asymptotic regime, where 'second order' does not order the errors, and the comparison there is read as such". Read that way, SPL3 is a measured statement about the step at the size the model uses, not about the two schemes' orders. The author decided on 2026-12-22 that SPL3's reading stands.

## 8.9 Readings

- **The series step is not closer to the flow, and not farther in any way that matters.** At the trained step size its error differs from the current step's by at most a few percent per layer, in either direction. A model trained with it would integrate its equation no more precisely than SR2-NP-L8 does. Its case is its cost: the float64 SVD and the host waits gone, 1.18 to 1.33 times faster per A100 step ([file 6](06_Verification_and_Cost.md), §6.5).
- **The step's error is the kick's.** For the current step this is established: the exact identity of [The_Flow_Gap_Bound.md](../../depth_ladder/The_Flow_Gap_Bound.md) splits its gap into the kick force's change along the path (0.72 to 0.95 of the gap on this checkpoint), the kick's placement as one impulse (on the stiff modes, and on the complement, where the force–friction asymmetry sits), and the free motion's drift–friction split (one part in a thousand). This test adds that moving the 16 softer modes into the exact flow, as the series step does, changes the error by at most 4.4% at any step size: the series step leaves the dominant term where it was.
- **The layer step is a coarse integrator of its own equation.** One step of $\Delta t = 1$ lands 2% to 37% of its move away from the flow (median), with $e_v$ above 1 at some layers. This is not a fault: the trained network learns the map it is given, and the book says so (§9.8, after `cor:gx-order`). It matters wherever the step is read as physics. A statement about "the flow" of a layer is a statement about this map, which agrees with the frozen equation's flow only to that accuracy.
- **The per-layer flow inherits the first-order term.** The per-layer flow (`substeps_per_layer > 1`) runs this same layer step at $\Delta t / k$, with the context and the low-rank operator frozen from its first sub-step. With the current step its error therefore falls as $1/k$ from about $k = 8$ on, not as $1/k^{2}$. The series step, or the palindromic order, would converge at second order there; at $k = 16$ the current step's error is 1.0 to 3.9 times theirs on this model. How much this bears on the FLOW-R settling results has not been checked.
- **SR1's first prediction, at the trained step.** The book's prediction (i) for SR1 is that the palindrome's effect on the geodesic replays "should be to reduce the residual attributable to the integrator itself". On SR2-NP-L8's weights at $\Delta t = 1$, the palindrome changes one step's error by at most 3.5%, and increases it at layer 1. At the trained step size, the integrator's residual is not the first-order term. This was measured on a model trained with the current order, not on an SR1 model, so it is a reading, not a score.

## 8.10 What it changes, and what is open

**In this folder.**

- [File 7](07_The_CPU_Queue.md), §7.1: the test leaves the queue, with its outcome.
- [File 4](04_The_Scheme_and_the_Gradient.md), §4.2: the current step is not symmetric off $\mathrm{span}(U)$; it is first-order accurate in the force–friction coupling (`cor:gx-order`), and the series step is not closer to the flow at the trained step.
- [README](README.md): the file list and the design in brief.

**Open.**

- The docstring of `_layer_step_langevin` in `parf/model_parf_multixi.py` calls the order "palindromic position-first (ABOBA)". The code is A B O A, as the book's `cor:gx-order` states. Correcting the docstring would change no computation.
- The flow gap's exact identity for the series step: [The_Flow_Gap_Bound.md](../../depth_ladder/The_Flow_Gap_Bound.md) derives it for the current step; with all 32 modes and the friction in the flow, its term (iii) vanishes, and its term (ii) takes the exact damped response on the whole space, without the force–friction asymmetry.
- Whether the per-layer flow results (FLOW-R) change if the flow uses the palindromic order or the series step.
- The same test on SR2-NP-L8-2B, whose stiffest layer reaches $\omega \tau = 3.27$, with the sweep and the palindromic order. Its best checkpoint misses FL1 partly on the fitted order of the flow gap's fall, 0.9 to 1.2 at layers 1, 2 and 4 ([Eight_Layers_at_Two_Billion_Tokens.md](../../depth_ladder/Eight_Layers_at_Two_Billion_Tokens.md)), fitted over 1 to 8 substeps against 16. On SR2-NP-L8 the current step's own first-order term shows from about 4 to 8 substeps (§8.7). Whether those orders are partly the integrator's, rather than the layers' distance from their flows, is untested: a palindromic order that falls at second order where the current step falls at first would say so.

## 8.11 The twin trained with the series step (R3T3)

**What was run.** The same test, with the same tokens, batches, reference and checks, on the best checkpoint (step 31,000) of the twin SR2-NP-L8-r3: SR2-NP-L8 trained for 0.53B tokens with the series step and the operator kept live ([file 6](06_Verification_and_Cost.md), §6.6). The call R3T3, confirmed by the author on 2026-12-22 before the run, hits if the twin's series-step geometric means are both at least 10% below SR2-NP-L8's current-step means of §8.6.

**Checks.** The rebuilt current and series steps match the twin's own steps to $2.4 \times 10^{-15}$ (`val_cur`, `val_ser`), float32 against float64 at most $2.5 \times 10^{-5}$, and 30 terms against 40 agree exactly. The twin's largest $\omega \tau$ on these tokens is 2.26, at layer 2.

**Results.** The median over 8,192 tokens per layer, for each model's step: the series step on the twin, the current step on SR2-NP-L8.

| layer | position error, twin | position error, SR2-NP-L8 | velocity error, twin | velocity error, SR2-NP-L8 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.252 | 0.365 | 0.513 | 0.990 |
| 1 | 0.024 | 0.020 | 0.098 | 0.121 |
| 2 | 0.028 | 0.041 | 0.107 | 0.229 |
| 3 | 0.034 | 0.093 | 0.210 | 0.657 |
| 4 | 0.066 | 0.066 | 0.415 | 0.552 |
| 5 | 0.115 | 0.116 | 0.657 | 0.472 |
| 6 | 0.179 | 0.178 | 1.106 | 0.889 |
| 7 | 0.189 | 0.255 | 1.948 | 3.334 |
| geometric mean | 0.0786 | 0.0998 | 0.400 | 0.586 |

**R3T3 hits.** The ratios are 0.787 in position and 0.684 in velocity, both below 0.9.

**Readings.**

- **The gain is in the trained weights, not in the step.** On the twin's weights the current step's geometric means are 0.0779 and 0.399, within 1% of the series step's; per layer the two agree to within 2.3%. SPL3 misses on the twin as on SR2-NP-L8. A model trained with the series step has layers that either step follows more closely to their flows.
- **The gain is not spread evenly.** It sits at layers 0, 2, 3 and 7, in both position and velocity; layer 3's position error falls to about a third. Layer 1 is slightly worse in position (0.024 against 0.020) and better in velocity. Layers 4 to 6 are level in position, and layers 5 and 6 are worse in velocity (0.657 and 1.106 against 0.472 and 0.889). The geometric mean, chosen so that layer 7 alone cannot decide the call, also averages these out.
- **A possible link to the twin's stiffness, not tested.** The twin's Cell 6b-13 reads more stiffness at layers 1 to 5 ([file 6](06_Verification_and_Cost.md), §6.6). The error here comes from the force left in the kick (§8.9); a stiffer low-rank quadratic puts more of the force into the part both steps integrate in closed form, which would leave less in the kick. Whether that is what happens has not been measured.
- **One seed of each model.** The margin of 10% was set above the largest difference between the steps on one set of weights (6%), not above the spread between trainings, which is unknown.

## 8.12 Reproduce

From `notebooks/conservative_arch/scaleup/debug/` on machine A (the checkpoint folder in `~/Downloads`):

```bash
F=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
OUT=../results/splitting_error
THREADS=6 python3 splitting_error.py $OUT $F smoke          # 1 window of 64 tokens, layers 0 and 7: the checks, 30 s (into $OUT/smoke)
THREADS=6 python3 splitting_error.py $OUT $F                # the test: 4 batches x 4 x 512 tokens, 8 layers; 46 min, 14.6 GB
THREADS=6 python3 splitting_error.py $OUT $F sweep          # the sweep, one window; 4.5 min
python3 splitting_error.py $OUT - summary                   # the readings and the calls again, from the batch files
# R3T3, the twin (its folder name has the tag part r3; copy_split.tag_repl rebuilds it with the series step on)
T=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_r3_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
THREADS=6 python3 splitting_error.py ../results/splitting_error_r3_twin $T   # 51 min, 13.4 GB
python3 splitting_error.py ../results/splitting_error_r3_twin - r3t3 $OUT     # scores R3T3 into r3t3.json
python3 ../../../../companion_notes/figures/_make_route3_design_figs.py split
```

Script: [`debug/splitting_error.py`](../../../notebooks/conservative_arch/scaleup/debug/splitting_error.py). Outputs in [`results/splitting_error/`](../../../notebooks/conservative_arch/scaleup/results/splitting_error/): `batch0.npz` to `batch3.npz` (per-token errors per layer, and the checks), `splitting_error.json` (the summary and the calls), `splitting_error_output.txt` (the run's log), `sweep.json` and `sweep_output.txt`. The smoke run writes into the subfolder `smoke/`, so it never stands in for a batch of the run.
