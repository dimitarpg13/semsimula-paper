# The Energy Signal and the Model's Own Errors (CG8)

**What this note is.** The problem, the definitions and the analysis behind CG8, the pre-registered test of whether the energy and geometry of a token's trajectory through the layers predict the model's own next-token errors beyond what the output distribution already gives. It sets out what the per-token energy of a Gen 3 model is, what the layer step does to it, what the registered signal actually measures on these models, why it might and might not carry information, and how the test decides. Status 2026-12-04: calls confirmed on 2026-12-04 before any signal was read ([Side_Probes_CG8_DP_F0_RF_MT_BF.md](../depth_ladder/Side_Probes_CG8_DP_F0_RF_MT_BF.md), §5.12), and scored the same day: all four calls hit, and no signal adds as much as 0.01 to the entropy on either model (§7). Sensitivity checks of 2026-12-07 ([Energy_Signal_Sensitivity_Checks.md](Energy_Signal_Sensitivity_Checks.md)) show that the null is not a weakness of the test, and set out the conditions it holds under: single particles, the trained step, teacher-forced validation text, next-token errors. The hallucination question it stood in for is open; its plan is in [Hallucination_at_the_Scale_of_Semantic_Structures.md](Hallucination_at_the_Scale_of_Semantic_Structures.md).

**In brief.**
- **The question.** Book section 18d once proposed the energy a token dissipates as a native hallucination detector, something a transformer has no counterpart for because it has no energy. CG8 is its token-level stand-in: does an energy reading add to the softmax entropy in predicting a top-1 error?
- **Why Gen 3 can be asked.** Every force of SR2-NP-L8 and L8-PMX-K16-NP is the gradient of a scalar potential at fixed context, so each token has an energy within each layer, and the stiff modes are integrated exactly, so the step adds no phase noise of its own (§2).
- **What the anomaly measures.** For the exact flow the energy falls only by friction. The step departs from that through its explicit kick, so the energy anomaly is the step's departure from its own flow, read in energy, token by token: the per-token version of what the near-flow criterion bounds on average (§3.2).
- **What the registered form measures here.** The registered expected dissipation leaves out the semantic mass. On these models the mass is about 0.02 to 0.03, nearly the same for every token, so the registered expectation is 30 to 50 times the friction and the registered signal is mostly a reading of the token's speed. The mass-consistent form, reported beside it without a call, is the anomaly itself (§3.3, §6).
- **What the test decides.** A gain of at least 0.02 in AUROC over the entropy, with an interval excluding zero, would be the first evidence that the trajectory carries information the output does not; no gain of 0.01 leaves the capability claims of book section 18d unshown on this family (§4, §5).
- **The result.** No energy or geometry signal adds as much as 0.01 to the entropy on either model; the largest gain, the mass-consistent anomaly's on SR2-NP-L8, is 0.0015. The signals do track errors on their own, but only through what the entropy already holds. The top probability, a second reading of the output itself, adds 0.024 on both models. A reading from outside the model, GPT-2's probability of the model's top-1 token on the same tokens, adds 0.059, so the event leaves room for information the output does not hold, and the energy takes almost none of it. For next-token errors, read particle by particle at the trained step, the capability is unshown on Gen 3 (§7).
- **What it does not test.** Hallucination is a claim the context or the world contradicts, made in the model's own continuation and carried by a semantic structure, several particles together. CG8's event, text and scale all differ, so it leaves that question open (§8).

## Contents

- [1. The problem](#1-the-problem)
- [2. Definitions](#2-definitions)
- [3. Analysis](#3-analysis)
- [4. The test](#4-the-test)
- [5. What each outcome would mean](#5-what-each-outcome-would-mean)
- [6. Magnitudes on one batch](#6-magnitudes-on-one-batch)
- [7. Result](#7-result)
- [8. Limits](#8-limits)
- [9. Files](#9-files)

## 1. The problem

A language model that knows when it is likely to be wrong is more useful than one that does not. A transformer's only native reading of that is its output distribution: the entropy of the softmax, or its top probability. The conservative design has more state to read. Each token moves under forces that are gradients of a potential, so it carries an energy, and the way that energy changes along the token's path through the layers is a quantity a transformer does not have.

Book section 18d (Experiment G2) proposed the deviation of that energy change from its expected value as a hallucination detector: a token forced into a region the learned landscape does not support would show an energy anomaly. The proposal was written for the earlier TinyStories family, whose premise (the only non-conservative term a calibrated reverse channel) no longer applies, and it was never run. CG8, registered on 2026-10-03, is its cheaper token-level stand-in: no generation, no question-answering corpus, only the model's own next-token errors on validation text.

Stated precisely: let $y$ be the next token, $p$ the model's output distribution and $s$ a scalar computed from the token's trajectory through the layers. The question is whether $s$ predicts the event that the top-1 prediction is wrong better together with the entropy of $p$ than the entropy does alone.

## 2. Definitions

**The landscape of a token at one layer.** At layer $\ell$ the context channels give each token a context $c_{t,\ell}$, and from it the well generator builds the token's wells. The token's potential at that layer is

$$
V_{\ell}(h) = V_{\theta}(h; c_{t,\ell}) + V_{\mathrm{w}}(h),
$$

with $V_\theta$ the sum of the token's context-generated wells and, on L8-PMX-K16-NP only, $V_{\mathrm{w}}$ the exactly integrated Poisson-mode wells,

$$
V_{\mathrm{w}}(h) = -\sum_{v} \phi_v a_v \exp\big(-\kappa_v^{2} \lVert h - \mu_v \rVert^{2}\big),
$$

where $\mu_v$, $\kappa_v$ and $a_v$ are mode $v$'s centre, width and depth and $\phi_v$ its occupation, built from the earlier tokens' states. Neither model has a pair potential. "Fixed context" means $c_{t,\ell}$ and $\phi_v$ are held at their values at the layer's entry; within the layer the potential is then a fixed function of the token's own state $h$ (the book's per-token conservativity, `def:per-token-conservativity`).

**Velocity and mass.** The integrator carries the velocity implicitly, as $v = (h - h_{\mathrm{prev}}) / \tau$, with $\tau$ the step (one unit of depth time at eight layers). Each token has a semantic mass $m$, computed once from the token's identity as $m = \mathrm{softplus}(b + \alpha \sigma(x)) + 10^{-3}$, with $\sigma(x)$ the token's corpus surprisal and $b$, $\alpha$ learned (`model_parf.compute_mass`).

**The energy.** For token $t$ at layer $\ell$,

$$
E = \tfrac{1}{2} m \lVert v \rVert^{2} + V_{\ell}(h).
$$

**The layer step and where the energy changes.** The step is a palindromic splitting. Its two half steps move the token exactly along the damped flow of the potential's stiff quadratic part, taken at the layer's entry (the mode solve of [eigensolves_optimization file 3](../productization/eigensolves_optimization/03_The_Mode_Solve_in_the_Layer_Step.md)); between them a kick applies the rest of the force, the remainder, at the midpoint; friction acts on the rest of the velocity. A LayerNorm projection follows the step, and the next layer rebuilds the landscape from the new context.

```mermaid
flowchart LR
    IN["layer input: state, velocity, energy in this layer's landscape"]
    A1["A: half step, exact damped flow of the quadratic part"]
    B["B: kick with the remainder force at mid-step"]
    O["O: friction on the velocity off the stiff modes"]
    A2["A: half step, exact damped flow again"]
    OUT["step output before the projection"]
    P["LayerNorm projection: moves the position only"]
    NX["next layer: landscape rebuilt from the new context"]
    IN -->|friction only| A1
    A1 -->|source of the anomaly| B
    B --> O
    O -->|friction only| A2
    A2 --> OUT
    OUT -->|outside the step balance| P
    P -->|landscape work| NX
```

**The signals,** per token, summed over the eight layers. Write $E_{\mathrm{in}}$ for the energy at the layer's input and $E_{\mathrm{out}}$ for the energy of the step's output before the projection, both in the layer's own landscape, $\Delta E = E_{\mathrm{out}} - E_{\mathrm{in}}$, and $\gamma$ for the friction coefficient (0.1).

**The registered energy anomaly** $s_E$, with the entry velocity $v_{\mathrm{in}}$:

$$
s_E = \big\lvert \lvert \Delta E \rvert - \gamma \lVert v_{\mathrm{in}} \rVert^{2} \tau \big\rvert .
$$

**The mass-consistent anomaly** $s_{Em}$ (reported without a call), with $v_{\mathrm{out}}$ the velocity the step hands on:

$$
s_{Em} = \big\lvert \Delta E + \tfrac{1}{2} \gamma m \big( \lVert v_{\mathrm{in}} \rVert^{2} + \lVert v_{\mathrm{out}} \rVert^{2} \big) \tau \big\rvert .
$$

**The registered deflection** $s_G$: with $h_{\mathrm{f}}$ the full step's output after the projection, $h_{\mathrm{a}}$ the output of the same step without the forces beyond the damped $V_\theta$ step, and $h_{\mathrm{in}}$ the input,

$$
s_G = \frac{\lVert h_{\mathrm{f}} - h_{\mathrm{a}} \rVert}{\lVert h_{\mathrm{f}} - h_{\mathrm{in}} \rVert} .
$$

On L8-PMX-K16-NP the arm is the step with the Poisson-mode wells' depths set to zero, so $s_G$ is the wells' deflection.

**The stiffest mode** $s_K$ (reported without a call): the largest squared frequency $\kappa_{\max} / m$ of the step's exact flow, read from the mode solve.

**The boundary work** $s_W$ (reported without a call): with $h_{\mathrm{out}}$ the step's output before the projection and $h'$ the next layer's input,

$$
s_W = \big\lvert V_{\ell+1}(h') - V_{\ell}(h_{\mathrm{out}}) \big\rvert .
$$

**The reference and the event.** The softmax entropy $H = -\sum_y p(y) \log p(y)$ at each token, and, without a call, the top probability. The event is a wrong top-1 prediction; a secondary event is a loss above the model's median.

## 3. Analysis

### 3.1 The energy of the exact flow falls only by friction

At fixed context the token obeys $m \ddot{h} = -\nabla V_{\ell}(h) - \gamma m \dot{h}$. Differentiating the energy along the motion,

$$
\frac{dE}{dt} = m \dot{h}^{\top} \ddot{h} + \nabla V_{\ell}(h)^{\top} \dot{h} = -\gamma m \lVert \dot{h} \rVert^{2} \le 0 .
$$

Over one step the exact flow therefore loses exactly $\gamma m \int \lVert \dot{h} \rVert^{2} dt$, which the trapezoid $\tfrac{1}{2} \gamma m (\lVert v_{\mathrm{in}} \rVert^{2} + \lVert v_{\mathrm{out}} \rVert^{2}) \tau$ approximates. A model whose step were the exact flow of its potential would have $s_{Em}$ near zero for every token, and no energy signal at all.

### 3.2 What the step does: the anomaly is the step's departure from its flow

The two half steps are the exact damped flow of the quadratic part $V_q$ of the potential at the layer's entry, so for $V_q$ alone the energy changes only by friction, exactly. The true potential differs from $V_q$ by a remainder whose force the kick applies once, at the midpoint, as if it were constant over the step. The energy the step gains or loses beyond friction comes from that approximation: it is zero when the remainder force does not change along the step and grows with how fast it does.

The size of that error is known at leading order. For the palindromic splitting the step's position departs from the exact flow by

$$
\lVert h^{(1)} - h^{(\infty)} \rVert \approx \frac{\tau^{3}}{24 m} \lVert 2 \dot{r} + \gamma r \rVert ,
$$

with $r$ the remainder force and $\dot{r}$ its rate of change along the motion ([Near_Flow_Criteria.md](../depth_ladder/Near_Flow_Criteria.md), §4.1). The energy anomaly is the same departure read in energy rather than in position: of order $\tau^{3}$ per step, so halving the step divides it by about eight, and proportional to how fast the remainder changes. The near-flow criterion bounds this departure on average over tokens, through the penalty; $s_{Em}$ reads it token by token.

The toy below shows the mechanism in one dimension: a token in a landscape of two Gaussian wells, moved by this splitting at a step of one unit. Where the token crosses between the wells the force turns quickly, the kick misjudges it, and the energy rises above what friction would leave (centre); across many trajectories the per-step anomaly grows with the rate of change of the remainder, and the smaller step has a much smaller anomaly at the same rate (right).

![A one-dimensional token in two Gaussian wells moved by the layer step's splitting: the trajectory on the potential, the energy along it against what friction alone would leave, and the per-step anomaly against the rate of change of the remainder at steps 1 and 1/2](../figures/energy_signal/es_toy_step.png)

**What this means for the signal.** A large anomaly marks a token whose step is a coarse sample of its flow: a token in a part of its landscape where the force changes quickly, typically between wells. Whether such tokens are the ones the model gets wrong is the empirical question. The hypothesis behind G2 is that they are, because a fast-changing landscape is an ambiguous one; the alternative is that the ambiguity is already in the output distribution.

### 3.3 The registered form and the mass

The registered expected dissipation is $\gamma \lVert v_{\mathrm{in}} \rVert^{2} \tau$, without the mass. Write $\Delta E \approx -\gamma m \lVert v \rVert^{2} \tau + a$, with $a$ the anomaly of §3.2. Where the dissipation dominates, $\lvert \Delta E \rvert \approx \gamma m \lVert v \rVert^{2} \tau - a$, and

$$
s_E \approx \big\lvert \gamma (m - 1) \lVert v \rVert^{2} \tau - a \big\rvert .
$$

With $m$ near one the registered signal is the anomaly. On these models $m$ is about 0.02 (SR2-NP-L8) and 0.03 (L8-PMX-K16-NP), and nearly the same for every token (§6). Then $\gamma (m - 1) \lVert v \rVert^{2} \tau \approx -\gamma \lVert v \rVert^{2} \tau$, which is 30 to 50 times the actual friction, and $s_E$ is mostly the token's kinetic energy scaled by $1/m$: a reading of how fast the token moves, not of how far its step departs from its flow. That speed may still predict errors, and the registered calls score it as registered; but a gain in $s_E$ without a gain in $s_{Em}$ would point to speed, not to the anomaly.

### 3.4 The boundaries: projection and landscape rebuild

Between layers the energy changes by two terms that are not dissipation. The LayerNorm projection moves the position onto a sphere, changing the potential, and the next layer rebuilds the landscape from the new context, so the same state has a different potential: $V_{\ell+1}(h) - V_{\ell}(h)$, the landscape work. Both are computable, and neither is part of the step's own balance. The old G2 compared the energy against one expected dissipation curve across all layers, which assumed one landscape; under the Gen 3 design only the in-step balance has an expected value, and the boundary terms are reported separately as $s_W$.

### 3.5 The wells' deflection, and why it is zero on SR2-NP-L8

$s_G$ was registered as the deflection of the full step from the damped $V_\theta$ step, Cell 6b-12's measure of how much the other forces redirect a token. SR2-NP-L8 has no pair potential and no Poisson-mode wells, so its full step is the damped $V_\theta$ step followed by the projection, and the deflection is identically zero: a check, not a reading, and no call is set on it. On L8-PMX-K16-NP the arm replays each layer with the wells' depths set to zero, so $s_G$ is the share of each token's step that the wells account for.

### 3.6 The curvature

The old curvature proxy was the largest eigenvalue of the Hessian of $V_\theta$ divided by twice the kinetic energy. In the Gen 3 integrator the mode solve already gives each token's stiff spectrum at every layer, so the largest squared frequency $\kappa_{\max} / m$ is free. On the TinyStories models the curvature proxy was not significantly correlated with the logit entropy (the Diagnostic Battery's Arm 3, $\lvert \rho \rvert \lt 0.15$), which is why it is reported here without a call.

### 3.7 Why the signal might add nothing

The logits are a function of the final state alone, and the entropy is one summary of them. A trajectory signal can add to the entropy in two ways: by carrying information about the error that the final state does not hold, or by being a better summary of what the final state does hold. Only the first would be a property of the dynamics. The top probability, reported beside the entropy, separates them in part: a signal that gains over the entropy but not over the entropy and the top probability together is a summary of the output, not of the trajectory. On top of this, next-token errors on OpenWebText are mostly genuine ambiguity, which the entropy already reads; the registered baseline call put 60% on no gain.

## 4. The test

**Data.** 32 sequences of 512 OpenWebText validation tokens (numpy seed 20261003), the same for both models: 16,384 tokens per model.

**The score.** The AUROC of a scorer is the probability that a randomly drawn token with an error scores higher than a randomly drawn token without one. Each signal enters a logistic regression together with the entropy, as $\log(s + 10^{-12})$, standardised within the training folds, and the score is

$$
\Delta \mathrm{AUROC}(s) = \mathrm{AUROC}(H, s) - \mathrm{AUROC}(H).
$$

The folds are by sequence, five of them, because tokens of one sequence share their context and a split by token would leak it; the interval is a 1,000-sample bootstrap over sequences.

The figure shows on synthetic tokens what the score measures. A second noisy reading of the same difficulty the entropy reads still gains a little, because two noisy readings average to a better one (+0.008 here); a signal with information of its own gains more. That is why the decision rule asks for 0.02 with an interval excluding zero, not merely a positive gain.

![Synthetic tokens: ROC curves for the entropy alone and with each of two signals, and the gain in AUROC with its interval for a signal that repeats the entropy's information and one that carries its own](../figures/energy_signal/es_score_geometry.png)

**Checks before any signal is kept.** The probe leaves the logits bit for bit unchanged, and the negative gradient of $V_\ell$ at each layer's input, by autograd, equals the model's own force there to $3 \times 10^{-7}$ (relative), so $V_\ell$ is the potential the step descends. Both checks pass on both models.

```mermaid
flowchart TD
    T["32 sequences of 512 validation tokens"]
    M["forward pass with the probe: logits unchanged"]
    S["per-token signals: anomaly, deflection, stiffness, boundary work"]
    H["softmax entropy and top probability"]
    E["event: wrong top-1 prediction"]
    CV["logistic regression, five folds by sequence"]
    G["gain in AUROC over the entropy, bootstrap interval"]
    D1["0.02 or more, interval above zero: first evidence"]
    D2["below 0.01: the capability stays unshown"]
    T --> M
    M --> S
    M --> H
    S --> CV
    H --> CV
    E --> CV
    CV --> G
    G --> D1
    G --> D2
```

**Calls,** confirmed by the author on 2026-12-04 before any signal was read (gain in AUROC over the entropy, for predicting a top-1 error):

| call | model | signal | prediction | called |
| --- | --- | --- | --- | --- |
| CG8a | SR2-NP-L8 | registered energy anomaly | below 0.01 | 60% |
| CG8b | L8-PMX-K16-NP | registered energy anomaly | below 0.01 | 60% |
| CG8c | L8-PMX-K16-NP | the wells' deflection | below 0.01 | 60% |
| CG8d | both | any of the three | none reaches 0.02 with an interval excluding zero | 80% |

**Decision rule** (registered): any signal with a gain of at least 0.02 and an interval excluding zero is the first evidence that the Lagrangian geometry carries information the output distribution does not; if no signal reaches 0.01, the capability claims of book section 18d remain unshown on this family, and the book says so.

## 5. What each outcome would mean

| outcome | reading |
| --- | --- |
| no signal reaches 0.01 | the energy and geometry add nothing to the entropy at the trained step; the capability is unshown on Gen 3 |
| the registered anomaly gains, the mass-consistent one does not | the gain is the token's speed (§3.3), not the step's departure from its flow |
| the mass-consistent anomaly gains, the top probability takes it away | a better summary of the output, not information from the trajectory (§3.7) |
| the wells' deflection gains on L8-PMX-K16-NP | the Poisson-mode wells' pull marks the tokens the model gets wrong |
| a signal gains 0.02 or more, interval above zero, and survives the top probability | the first evidence that the trajectory carries information the output does not |

## 6. Magnitudes on one batch

The smoke run of each model (one batch of 4 sequences, 2,048 tokens) gives the size of each term of the energy ledger, layer by layer. Only the signals are shown, nothing about errors, so the blind reading stands.

![SR2-NP-L8 and L8-PMX-K16-NP, one batch: per layer, the median friction the step should remove, the anomaly beyond it, the work across the layer boundary, and the registered expected dissipation without the mass](../figures/energy_signal/es_smoke_ledger.png)

- **The mass is small and nearly constant:** median 0.019 on SR2-NP-L8 (10th to 90th percentile 0.017 to 0.020) and 0.034 on L8-PMX-K16-NP (0.033 to 0.035). The registered expectation (grey, dashed) is therefore 30 to 50 times the friction (green), as §3.3 derives.
- **The anomaly is as large as the friction or larger,** and at several layers the step gains energy: the trained step is a coarse sample of its flow in energy as in position. On SR2-NP-L8 it is smallest at layers 1 and 2 and grows toward the top, where the kick share is largest ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md), §6).
- **The boundary work is as large as the in-step terms,** and on L8-PMX-K16-NP several times larger: the rebuilt landscape changes a token's energy more than the step itself does (§3.4).

## 7. Result

<a name="n-cg8-result"></a>

Scored 2026-12-04, after the calls were confirmed, on the 16,384 tokens of §4 for each model. The entropy alone separates top-1 errors with an AUROC of 0.806 on both models; 65% of the tokens are top-1 errors.

![SR2-NP-L8 and L8-PMX-K16-NP: each signal's gain in AUROC over the entropy for predicting a top-1 error, with its 95% interval, beside the top probability as a reference; the dashed lines mark the decision rule's 0.01 and 0.02](../figures/energy_signal/es_cg8_gains.png)

**The gains** over the entropy for a top-1 error, with the 95% bootstrap interval over sequences:

| signal | call | SR2-NP-L8 | interval | L8-PMX-K16-NP | interval |
| --- | --- | ---: | --- | ---: | --- |
| registered energy anomaly | CG8a, CG8b | −0.0001 | −0.0002 to −0.0000 | −0.0001 | −0.0005 to 0.0003 |
| mass-consistent anomaly | none | +0.0015 | 0.0004 to 0.0026 | −0.0001 | −0.0001 to 0.0000 |
| the wells' deflection | CG8c | zero by construction | | −0.0001 | −0.0002 to 0.0000 |
| stiffest mode | none | +0.0005 | −0.0002 to 0.0010 | −0.0001 | −0.0003 to 0.0001 |
| work across the layer boundary | none | −0.0002 | −0.0004 to −0.0000 | −0.0000 | −0.0001 to 0.0001 |
| top probability (reference) | none | +0.0236 | 0.0197 to 0.0270 | +0.0247 | 0.0212 to 0.0286 |

A printed −0.0000 is a value below zero by less than 0.00005. With a token whose loss is above the median as the event instead (descriptive), every gain is at most 0.0021 on SR2-NP-L8 (the mass-consistent anomaly's) and within 0.0001 of zero on L8-PMX-K16-NP; the top probability adds nothing there (0.0000 and 0.0002), because the loss reads the probability of the actual next token, not of the top one.

**The calls:**

| call | prediction | result | verdict |
| --- | --- | --- | --- |
| CG8a | SR2-NP-L8, registered energy anomaly, gain below 0.01 | −0.0001 | **hit** |
| CG8b | L8-PMX-K16-NP, registered energy anomaly, gain below 0.01 | −0.0001 | **hit** |
| CG8c | L8-PMX-K16-NP, the wells' deflection, gain below 0.01 | −0.0001 | **hit** |
| CG8d | none of the three reaches 0.02 with an interval excluding zero | largest −0.0001 | **hit** |

**Each signal on its own** (descriptive, computed after the score; the AUROC of the signal alone for a top-1 error, and its rank correlation with the entropy):

| signal | SR2-NP-L8 alone | with the entropy | L8-PMX-K16-NP alone | with the entropy |
| --- | ---: | ---: | ---: | ---: |
| registered energy anomaly | 0.582 | +0.25 | 0.529 | −0.05 |
| mass-consistent anomaly | 0.656 | +0.37 | 0.583 | +0.21 |
| the wells' deflection | zero | | 0.445 | −0.02 |
| stiffest mode | 0.421 | −0.17 | 0.529 | +0.06 |
| work across the layer boundary | 0.407 | −0.27 | 0.469 | −0.15 |

An AUROC below 0.5 means the signal is larger on the tokens the model gets right; the logistic regression uses either direction.

**What the result says.**

- **No energy or geometry signal reaches 0.01, called or not.** The largest gain, the mass-consistent anomaly's on SR2-NP-L8, has an interval above zero but is a seventh of the lower threshold, and smaller than what a second noisy reading of the entropy's own information gains in the synthetic figure of §4 (+0.008).
- **The signals track errors, but only through what the entropy holds.** On its own the mass-consistent anomaly separates errors with an AUROC of 0.656 on SR2-NP-L8 and 0.583 on L8-PMX-K16-NP, and it rises with the entropy. Given the entropy, nothing of it is left: a token whose step departs far from its flow is a token the output already marks as uncertain.
- **The registered form is the weaker reading, as §3.3 expected.** On SR2-NP-L8 it reaches 0.582 alone against the mass-consistent form's 0.656, and the two rank-correlate at 0.72 (0.45 on L8-PMX-K16-NP): the speed term the registered form adds carries less about errors than the anomaly it dilutes.
- **The wells' deflection carries nothing about errors.** On L8-PMX-K16-NP the wells pull slightly harder on tokens the model gets right (0.445 alone), and given the entropy the gain is −0.0001.
- **The test can see a gain of 0.02.** The top probability adds 0.024 to the entropy on both models, with intervals above 0.02. That shows the pipeline registers a gain of the size the rule asks for, but the top probability is itself a reading of the output. The sensitivity checks add a reading from outside it: GPT-2 small's probability of the model's top-1 token adds 0.059 to the entropy and 0.042 to the entropy and top probability together. So the event leaves room for information the output does not hold. The intervals of the energy gains are narrow enough that a gain of 0.005 would have shown ([Energy_Signal_Sensitivity_Checks.md](Energy_Signal_Sensitivity_Checks.md), §3 and §5).

**Decision.** The registered rule's second branch applies: no signal reaches 0.01, so on this family the energy and geometry of the trajectory add nothing to the entropy at the trained step, and the capability claims of book section 18d remain unshown. What the result does not decide is in §8: next-token errors are not hallucinations, and a model trained to sit closer to its flow is a different question.

## 8. Limits

- **Errors are not hallucinations.** A wrong next token on OpenWebText is mostly ambiguity. CG8 tests whether the trajectory tracks error at all. A hallucination differs in three conditions: the event (a claim contradicted where the answer is determined), the text (the model's own continuation, not teacher-forced human text) and the scale (a semantic structure, not one particle). The plan identifies the structures first, then searches for the conditions under which the model hallucinates and detects each case. Only then does it compare the dissipation of hallucinated and faithful structures under the same conditions ([Hallucination_at_the_Scale_of_Semantic_Structures.md](Hallucination_at_the_Scale_of_Semantic_Structures.md); the structure identification, with the subspace and shape of the structures, in [Semantic_Structure_Identification.md](Semantic_Structure_Identification.md)).
- **The variations of the score.** Every per-layer reading at once, boosted trees, the whole output summary as baseline, and confident tokens only all leave the null in place. The largest gain over the output summary in any subset is 0.0035 ([Energy_Signal_Sensitivity_Checks.md](Energy_Signal_Sensitivity_Checks.md), §4).
- **One seed, two models, eight layers, 16,384 tokens per model.** The bootstrap interval covers the token sample, not training randomness.
- **The step, not the flow.** The signals are read at the trained step; a model trained to sit closer to its flow might give a different answer.
- **Landscape at entry.** The Poisson-mode occupations are held at their values at the layer's entry; the trained step recomputes them at the kick from the mid-step states, which adds to the anomaly on L8-PMX-K16-NP.

## 9. Files

- Code: `notebooks/conservative_arch/scaleup/debug/cg8_geometry_errors.py` (`signals` writes the per-token signals without a score; `score` computes the scores; `describe` gives each signal's AUROC on its own and its rank correlations).
- Outputs: `notebooks/conservative_arch/scaleup/results/cg8/` (`<model>_signals.npz` and `.json`; the smoke runs in `smoke/`; `cg8_scores.json` with the scores, `cg8_describe.json` with the readings on their own).
- Figures: `companion_notes/figures/_make_energy_signal_figs.py` into `figures/energy_signal/`.
- Sensitivity checks: `notebooks/conservative_arch/scaleup/debug/cg8_sensitivity.py`, outputs in `results/cg8/sensitivity/` ([Energy_Signal_Sensitivity_Checks.md](Energy_Signal_Sensitivity_Checks.md), §8).
