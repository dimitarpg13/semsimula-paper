# Near-Flow Criteria: Each Layer and the Whole Stack

**Status 2026-12-02: definitions and analysis for the flow-retention calls of the 2B plan ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.3). No call is set here.** The plan names two criteria for "the eight-layer model keeps its near-flow layers": each layer's trained step lies close to its own flow (the per-layer criterion), and the stack of those flows converges to a language model close to the trained one (the whole-stack criterion). This note defines both exactly, derives what each measures and how they are related, reads them on SR2-NP-L8's five checkpoints at 0.53B tokens ([Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md)) and on two transformers, and splits the whole-stack penalty between layers on three of the checkpoints.

**In brief.**
- **The per-layer criterion is a property of the integrator and the remainder force.** The layer step is a symmetric splitting whose linear part is exact, so the step departs from its flow only through the kick, the force left over after the frozen quadratic. At leading order the departure relative to the step is the [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) times how fast that remainder changes during the step. At a fixed depth time it scales as the square of the layer's time step, so eight layers sample their flows about 16 times more closely than two layers would with the same forces (§4.1).
- **The whole-stack criterion adds two factors the per-layer one cannot see.** Each layer's departure is carried by the layers above it to the readout, and the loss weighs the result. In nats the penalty is, at first order, the sum over layers of the relative gap, times the layer's step length relative to the state, times the loss's sensitivity to a displacement at that layer (§4.2). Neither criterion implies the other.
- **On SR2-NP-L8 the penalty grows with the absolute defect.** From step 1,500 to 31,000 the median relative gap of layers 1 to 7 grows 5-fold and the whole-stack penalty 57-fold. Summed over all layers, the absolute defect (gap times step length) tracks the penalty: from step 3,000 on the penalty stays at 0.18 to 0.22 nats per unit of it (§4.3).
- **Layer 0 carries two thirds of the penalty; layers 1 to 4 carry almost none.** With one layer or one group on its flow and the others as trained, the penalties add to within 4 per cent. At step 31,000 layer 0 costs 0.131 of the 0.200 nats, layers 5 to 7 cost 0.055 and layers 1 to 4 cost 0.010. Layer 0 accounts for three quarters of the growth from step 5,000. With layer 0 as trained, the stack from layer 1 on is 0.061 nats from the trained model (§4.5).
- **What the calls can use.** The per-layer criterion with a convergence order is the property the smooth-flow claim needs and is likely to hold at 2B. The whole-stack penalty is better read on the same layers as the per-layer criterion, layer 1 on, with layer 0 reported on its own. On the 0.53B trend that penalty reaches about 0.15 nats at the end of the 2B run, against 0.55 to 0.6 for the whole stack (§5).
- **Variable-step training can carry the near-flow argument, with conditions.** It puts the refinement penalty into the loss, so near-flow becomes a trained property rather than an observed one. The 4B arm would then be that recipe, and the 2B variable-step arm must itself meet both of the author's conditions. At eight layers the plan's draw $N \in \lbrace 8, 12, 16 \rbrace$ includes $N = 12$, which reshares depth time between layers rather than refining each one; drawing whole substeps per layer matches the criteria directly (§4.6).

## Contents

- [1. The question](#1-the-question)
- [2. Notation](#2-notation)
- [3. Definitions](#3-definitions)
- [4. Analysis](#4-analysis)
- [5. Conclusions for the calls](#5-conclusions-for-the-calls)
- [6. Limits](#6-limits)
- [7. Files](#7-files)

## 1. The question

The book's first claim is that the conservative model is a smooth continuous flow in depth. At 0.53B tokens SR2-NP-L8 supports it: each of its layers is a coarse sample of a convergent flow, and the stack of those flows is a language model 0.200 nats above the trained one, 25 times closer than the parameter-matched GPT-2 FF14 ([../transformer/Depth_Smoothness_GPT2_vs_Conservative.md](../transformer/Depth_Smoothness_GPT2_vs_Conservative.md)). The 2B runs test whether this survives four times more training. On SR2-NP-L8's own checkpoints the two readings already part: the median per-layer gap barely moved at peak learning rate, while the whole-stack penalty grew in proportion to the steps ([Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md)). Most of that growth is layer 0's, which the median leaves out (§4.5).

So the calls need exact criteria, and an account of why the two can disagree, before the trunk launches.

## 2. Notation

- $L$: the number of layers (8 for SR2-NP-L8), indexed $\ell = 0, \dots, L - 1$.
- $\Delta t$: the depth time of one layer; $T = L \Delta t$ the depth time of the stack. $T = 8$ in the ladder, so $\Delta t = 1$ at eight layers and $\Delta t = 4$ at two.
- $d = 384$: the width. $R = \sqrt{d} = 19.6$: the radius of the sphere on which LayerNorm puts every state from layer 1 on.
- $x = (h, v, \rho)$: the state of one token at a layer boundary: position $h \in \mathbb{R}^{d}$, velocity $v$ (carried as the previous position), and the register and context variables $\rho$.
- $x_{\ell}$: the trained state entering layer $\ell$, with position $h_{\ell}$; $x_{0}$ comes from the embedding.
- $F_{\ell}$: the trained layer map, one integrator step of length $\Delta t$ and a LayerNorm, so $x_{\ell+1} = F_{\ell}(x_{\ell})$.
- $\Phi_{\ell}^{(k)}$: layer $\ell$'s [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) at $k$ substeps (§3.1); $\Phi_{\ell}^{(1)} = F_{\ell}$ exactly, and $\Phi_{\ell}^{(\infty)}$ its limit.
- $D_{\ell}$: the flow's displacement of the position, $D_{\ell} = h_{\ell}^{(16)} - h_{\ell}$, before the LayerNorm, where $h_{\ell}^{(k)}$ is the position after $k$ substeps.
- $g_{\ell}(k)$: the relative flow gap at $k$ substeps (§3.2).
- $\kappa_{\ell}$: the [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) of the trained step (§3.2).
- $\varepsilon_{\ell}$: the absolute defect, $g_{\ell}(1) \lVert D_{\ell} \rVert / \lVert h_{\ell} \rVert$ (§3.2).
- $\mathcal{L}$: the mean next-token loss in nats over the evaluation tokens, [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s 12 batches of 4 sequences of 512 tokens.
- $S$: a set of layers; $P_{k}(S)$ the whole-stack penalty with the layers of $S$ on their flow at $k$ substeps and the others as trained; $P_{k}$ with every layer on its flow; $\pi_{\ell} = P_{8}(\lbrace \ell \rbrace)$ (§3.3).
- $N = kL$: the total number of steps, as the scripts count them.

## 3. Definitions

### 3.1 The layer step and its flow

Within layer $\ell$ the context, the low-rank quadratic of $V_{\theta}$ and (in the wells arms) the wells' quadratic are evaluated once, at the layer's input. With them fixed, the position follows the damped second-order equation

$$\dot{h} = v, \qquad m \dot{v} = -m \gamma v - K_{\ell} (h - \mu_{\ell}) + r_{\ell}(h),$$

where $m$ is the token's mass, $\gamma = 0.1$ the friction, $K_{\ell}$ and $\mu_{\ell}$ the frozen quadratic (rank at most 16) and its centre, and $r_{\ell}(h)$ the remainder: the full force at position $h$ with the frozen context, minus the frozen quadratic's force. Write $X_{\text{lin}}$ for the linear part of this vector field (drift, friction, quadratic) and $X_{\text{kick}} = (0, r_{\ell}/m)$ for the rest.

**The trained step** is the palindromic splitting

$$\Psi_{\tau} = \varphi^{\text{lin}}_{\tau/2} \circ \varphi^{\text{kick}}_{\tau} \circ \varphi^{\text{lin}}_{\tau/2}, \qquad \tau = \Delta t,$$

followed by a LayerNorm. $\varphi^{\text{lin}}$ is the exact flow of the linear part: on the span of the quadratic's modes each mode is one forced damped oscillator integrated in closed form, and on the complement the motion is free drift with exact friction (the exact damped substep of the integrator, §7). The kick map adds $\tau r_{\ell}(h)/m$ to the velocity. The complement's drift and friction are themselves split; their error is $\gamma^{2} \tau^{3} \lVert v \rVert / 12$ at leading order, about one part in a thousand of the step at $\gamma = 0.1$ and $\tau = 1$, and is neglected below.

**The [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) at $k$ substeps,** $\Phi_{\ell}^{(k)}$, applies $\Psi_{\Delta t / k}$ $k$ times with the same frozen context and quadratic, the kick at the current position, and one LayerNorm at the end. Its limit $\Phi_{\ell}^{(\infty)}$ is the exact flow of the equation above over $\Delta t$, which exists because the vector field is smooth. The model's own inference switch `substeps_per_layer = k` computes the same map; the scripts check this to a logit difference of 0.

### 3.2 The per-layer quantities

**Relative flow gap.** The median over the evaluation tokens of

$$g_{\ell}(k) = \frac{\lVert h_{\ell}^{(k)} - h_{\ell}^{(16)} \rVert}{\lVert h_{\ell}^{(16)} - h_{\ell} \rVert},$$

computed on positions before the LayerNorm, with 16 substeps standing for the limit (`template_depth_test.py flowonly=1`). $g_{\ell}(1)$ is the trained step's distance from its flow, relative to the length of the flow's displacement.

**Kick share.** The median over tokens of $\lVert h_{\text{no kick}} - h_{\ell+1} \rVert / \lVert h_{\ell+1} - h_{\ell} \rVert$, where the trained step is replayed with the kick set to zero (`refinement_flow_confirmation.py`). It measures how much of the step the remainder force carries.

**Absolute defect.** $\varepsilon_{\ell} = g_{\ell}(1) \lVert D_{\ell} \rVert / \lVert h_{\ell} \rVert$: the trained step's distance from its flow relative to the state itself rather than to the step. From layer 1 on, $\lVert h_{\ell} \rVert = R$. In this note the three factors are medians over tokens taken separately, so $\varepsilon_{\ell}$ is a product of medians, not a median of products.

### 3.3 The whole-stack quantities

For a set of layers $S$, replace $F_{\ell}$ by $\Phi_{\ell}^{(k)}$ for $\ell \in S$, keep the others, and define

$$P_{k}(S) = \mathcal{L}\big(\text{stack with } S \text{ on its flow at } k \text{ substeps}\big) - \mathcal{L}\big(\text{trained stack}\big),$$

in nats; $\ln$ of the perplexity ratio. $P_{k} = P_{k}(\lbrace 0, \dots, L-1 \rbrace)$ is the penalty of the plan's item 2 (`refinement_flow_confirmation.py`, the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) walk at $N = kL$); $\pi_{\ell} = P_{8}(\lbrace \ell \rbrace)$ is layer $\ell$'s penalty alone (the same script with `flowlayers=`, §4.5). $P_{1}(S) = 0$ for every $S$, exactly.

**Two walks, kept apart.** The per-layer flow above freezes the context and projects once per layer. The *as-trained* walk instead takes $N$ full layer steps of $T/N$, recomputing the context and projecting after every one, with layer $\min(\lfloor jL/N \rfloor, L-1)$ at step $j$ ([Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s `hold` policy). [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) and variable-step training use the as-trained walk; the near-flow criteria use the per-layer flow. On SR2-NP-L8 at 0.53B the as-trained walk costs 2.06 nats at four steps per layer, the per-layer flow 0.20.

### 3.4 The per-layer criterion

For a set of layers $\Lambda$ (the plan uses $\Lambda = \lbrace 1, \dots, L-1 \rbrace$), thresholds $\gamma_{\text{med}} \le \gamma_{\max}$ and an order $p_{\min}$, **C1 holds** at a checkpoint when

1. **every layer has a flow:** for each $\ell \in \Lambda$ the fit $g_{\ell}(k) = a_{\ell} (k^{-p_{\ell}} - 16^{-p_{\ell}})$ over $k = 1, 2, 4, 8$ gives $p_{\ell} \ge p_{\min}$;
2. **the trained steps sample it closely:** the median of $g_{\ell}(1)$ over $\Lambda$ is at most $\gamma_{\text{med}}$ and the largest at most $\gamma_{\max}$.

Part 1 separates a layer that has a flow from one that does not: a transformer block cut into substeps is a first-order scheme, $p \approx 1$, and its gaps fall slowly (FF14: 0.7 to 1.4); SR2-NP-L8's layers give 2.0 to 3.0. Part 2 is the closeness. At 0.53B SR2-NP-L8's median over layers 1 to 7 is 0.092 and its largest 0.255.

### 3.5 The whole-stack criterion

With tolerances $\epsilon_{1}, \epsilon_{2}$ and a level $\beta$, **C2 holds** when

1. **the stack of flows converges:** $\lvert P_{8} - P_{6} \rvert \le \epsilon_{1}$ and $\lvert P_{6} - P_{4} \rvert \le \epsilon_{2}$ (the volume's criterion: 0.01 and 0.02 nats);
2. **its limit is near the trained model:** $P_{8} \le \beta$.

**A comparative version, C2′,** replaces the fixed level by a ratio to a reference trained on the same tokens: $P_{8} \le \rho P_{8}^{\text{ref}}$. With FF14 as the reference, $\rho = 0.040$ at 0.53B (0.200 against 5.03). The per-layer criterion has the same comparative form: SR2-NP-L8's median $g_{\ell}(1)$ is 0.25 times FF14's.

**C2 on a set of layers** reads both parts with $P_{k}(\Lambda)$ in place of $P_{k}$: the layers of $\Lambda$ on their flow, the others as trained. With $\Lambda$ the set of C1, the two criteria then speak about the same layers. On SR2-NP-L8 the choice matters, because layer 0 carries most of the whole-stack penalty (§4.5).

## 4. Analysis

### 4.1 Why a layer step lies near its flow

![A toy layer: the flow over one layer time and the endpoints of 1, 2, 4 and 8 substeps of the splitting step; right, the gap against the number of substeps for the toy and four of SR2-NP-L8's layers, with a slope of −2](../figures/near_flow_criteria/nf_layer_flow.png)

**The error comes only from the kick.** For a palindromic splitting of $X_{\text{lin}} + X_{\text{kick}}$ with step $\tau$, the step agrees with the exact flow up to a term of order $\tau^{3}$ made of double commutators of the two vector fields, $[X_{\text{lin}}, [X_{\text{lin}}, X_{\text{kick}}]]$ and $[X_{\text{kick}}, [X_{\text{kick}}, X_{\text{lin}}]]$, with coefficients $1/24$ and $1/12$ (Hairer, Lubich and Wanner, *Geometric Numerical Integration*, §III.5). Both contain $X_{\text{kick}}$, so a layer without a remainder force, $r_{\ell} = 0$, is integrated exactly at any step. The trained step is palindromic in its A sub-steps but not in its kick and its friction: the friction on the complement of the exact modes follows the whole kick, which adds a term of order $\gamma \tau^{2}$ (the book's `cor:gx-order`, §9.8; [route3_design/08_The_Splitting_Error.md](../productization/route3_design/08_The_Splitting_Error.md), §8.3). In the exact identity of [The_Flow_Gap_Bound.md](The_Flow_Gap_Bound.md), §3, it sits in the impulse-placement term (ii) on the complement, where the step's impulse response is $\frac{\tau}{2} e^{-\gamma \tau}$. At $k = 1$ it is small: the trained step and its palindromic version differ by at most 3.4% in their median gap at every layer (route3_design/08, §8.7), so there the error does come from the kick. Working the commutators out for $X_{\text{lin}} = (v, -\gamma v - K(h - \mu)/m)$ and $X_{\text{kick}} = (0, r(h)/m)$, the second has no position component when $r$ depends on the position only, and the first has position component $-(2 \dot{r} + \gamma r)/m$, where $\dot{r} = \nabla r \cdot v$ is the rate of change of the remainder along the path. So at leading order the position error of one trained step is

$$\lVert h^{(1)} - h^{(\infty)} \rVert \approx \frac{\tau^{3}}{24 m} \lVert 2 \dot{r} + \gamma r \rVert .$$

**Relative to the [kick share](The_Per_Layer_Flow_Test.md#n-kick-share).** The kick changes the velocity by $\tau r / m$ at mid-step, which moves the position by $\tau^{2} r / (2m)$ by the end of the step, so $\kappa \approx \tau^{2} \lVert r \rVert / (2 m \lVert D \rVert)$. Dividing,

$$\frac{g(1)}{\kappa} \approx \frac{\tau}{12} \frac{\lVert 2 \dot{r} + \gamma r \rVert}{\lVert r \rVert} \approx \frac{\Omega_{r} \Delta t}{6}, \qquad \Omega_{r} = \frac{\lVert \dot{r} \rVert}{\lVert r \rVert},$$

with $\gamma$ small. $\Omega_{r}$ is the rate at which the remainder force changes along the trajectory. The gap of the trained step is its kick share times a sixth of the remainder's relative change over the step.

![SR2-NP-L8, every layer at every checkpoint: the flow gap of the trained step against the kick share, with lines of constant ratio](../figures/near_flow_criteria/nf_gap_vs_kick.png)

On SR2-NP-L8 the ratio $g_{\ell}(1) / \kappa_{\ell}$ lies between 0.12 and 0.40 in layers 1 to 4 at every checkpoint, rises from about 0.35 to 0.83 in layers 5 to 7 over training, and reaches 1.25 to 1.45 at layer 0 from step 22,500. Read through the formula, $\Omega_{r} \Delta t$ is about 0.7 to 2.4 in the lower layers and 2 to 5 in the top ones: the remainder changes by about its own size within one step, so the constants of the leading-order formula are indicative only. What the data confirm is its structure: the gap tracks the kick share, and its ratio to it is largest where the remainder changes fastest.

**Scaling with depth.** At a fixed depth time $T$, $\tau = T / L$. With $\lVert D \rVert \approx \tau \lVert v \rVert$, the kick share is proportional to $\tau$ and the gap to $\tau^{2}$:

$$\kappa \propto \frac{T}{L}, \qquad g(1) \propto \Big(\frac{T}{L}\Big)^{2}.$$

For the same forces and velocities, eight layers ($\tau = 1$) sample their flows 16 times more closely than two ($\tau = 4$). Training changes the forces, so this is not a prediction of SR2's gaps from SR2-NP-L8's; it is the mechanism by which depth favours near-flow layers in this integrator.

**The order.** Composing $k$ substeps of $\tau = \Delta t / k$ adds $k$ local errors of order $\tau^{3}$, so $g(k) \approx g(1) / k^{2}$ once the substep is small, until the force–friction term of order $\gamma \tau^{2}$ takes over and the gap falls as $1/k$; on SR2-NP-L8 that happens from about 8 substeps on ([route3_design/08](../productization/route3_design/08_The_Splitting_Error.md), §8.7). SR2-NP-L8's first halving gives $g_{\ell}(2) / g_{\ell}(1)$ between 0.07 and 0.23, faster than the asymptotic 0.25, so the trained step sits just outside the asymptotic range, in the top layers most of all.

### 4.2 From the layers to the stack

![The whole stack as a sum of propagated layer defects, drawn on a one-dimensional toy stack](../figures/near_flow_criteria/nf_stack_fan.png)

**An exact identity.** Write $G_{\ell}$ for the map layer $\ell$ applies ($\Phi_{\ell}^{(k)}$ if $\ell \in S$, else $F_{\ell}$), and $G_{m \to L} = G_{L-1} \circ \cdots \circ G_{m}$ for the modified stack from layer $m$ on. Telescoping over the layers,

$$\hat{x}_{L} - x_{L} = \sum_{\ell \in S} \Big[ G_{\ell+1 \to L}\big(\Phi_{\ell}^{(k)}(x_{\ell})\big) - G_{\ell+1 \to L}\big(F_{\ell}(x_{\ell})\big) \Big],$$

where $\hat{x}_{L}$ is the modified stack's final state. Every layer outside $S$ contributes zero. The identity is exact; it is the decomposition numerical analysis calls Lady Windermere's fan (Hairer, Nørsett and Wanner, *Solving Ordinary Differential Equations I*, §II.3): the global departure is the sum of each layer's defect, carried to the end by the layers above it.

**First order.** With the defect $\delta_{\ell} = \Phi_{\ell}^{(k)}(x_{\ell}) - F_{\ell}(x_{\ell})$ and $J_{\ell+1 \to L}$ the Jacobian of the trained tail $F_{L-1} \circ \cdots \circ F_{\ell+1}$ at $x_{\ell+1}$ (the modified tail differs from it by terms that enter only at second order),

$$\hat{x}_{L} - x_{L} = \sum_{\ell \in S} J_{\ell+1 \to L} \delta_{\ell} + O(\lVert \delta \rVert^{2}), \qquad P_{k}(S) = \mathbb{E}\Big[ \sum_{\ell \in S} \big\langle J_{\ell+1 \to L}^{\top} \nabla \mathcal{L}, \delta_{\ell} \big\rangle \Big] + O(\lVert \delta \rVert^{2}),$$

with the expectation over the evaluation tokens and $\nabla \mathcal{L}$ the gradient of the token's loss with respect to the final state. At first order the penalty is additive over layers, $P_{k}(S) \approx \sum_{\ell \in S} \pi_{\ell}$, and each layer's term is its defect weighted by its sensitivity, the component of the back-propagated loss gradient along the defect.

**In the note's quantities.** Write $\lVert \delta_{\ell} \rVert \approx g_{\ell}(1) \lVert D_{\ell} \rVert = \varepsilon_{\ell} \lVert h_{\ell} \rVert$ for $k \to \infty$, and $s_{\ell}$ for the loss change per unit of absolute defect at layer $\ell$ (nats per unit $\varepsilon$). Then

$$P_{\infty} \approx \sum_{\ell} s_{\ell} \varepsilon_{\ell} = \sum_{\ell} s_{\ell} g_{\ell}(1) \frac{\lVert D_{\ell} \rVert}{\lVert h_{\ell} \rVert} .$$

The whole-stack penalty is the per-layer gap times two factors that the gap, being relative to the step, does not contain: how long the step is compared with the state, and how much the loss cares about a displacement there. A bound follows from the Cauchy–Schwarz inequality: $\lvert P \rvert \le \sum_{\ell} \lVert J_{\ell+1 \to L}^{\top} \nabla \mathcal{L} \rVert \varepsilon_{\ell} \lVert h_{\ell} \rVert + O(\varepsilon^{2})$.

**Neither criterion implies the other.** C1 bounds $g_{\ell}(1)$; C2 bounds a weighted sum of $g_{\ell}(1)$ times the step length times the sensitivity. If the steps grow or the model sharpens, C2 can fail while C1 holds. On SR2-NP-L8 between steps 5,000 and 22,500, on the same layers 1 to 7, the median gap stayed flat while the steps and the penalty both grew 1.8-fold (§4.3, §4.5). If the defects lie along directions the loss does not see, or cancel between layers, C2 can hold while C1 fails. The first-order formula assumes the defects are small and the layers independent; §4.5 measures how far the second holds.

### 4.3 Why the whole-stack penalty grew while the per-layer gap stayed flat

Each factor of §4.2 read on SR2-NP-L8's checkpoints (data in [Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md)). The whole-stack penalty puts every layer on its flow, so it is divided by the absolute defect summed over every layer, layer 0 included; the gap and the step length are shown for layers 1 to 7, the layers of C1 and of the sphere.

| step | median relative gap, layers 1 to 7 | summed step length of layers 1 to 7, in units of the radius | absolute defect of layer 0 | summed absolute defect of layers 1 to 7 | whole-stack penalty, nats | penalty / summed absolute defect of all layers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,500 | 0.018 | 0.43 | 0.003 | 0.007 | 0.0035 | 0.34 |
| 3,000 | 0.034 | 1.06 | 0.006 | 0.052 | 0.010 | 0.18 |
| 5,000 | 0.043 | 1.43 | 0.009 | 0.112 | 0.027 | 0.22 |
| 22,500 | 0.046 | 2.54 | 0.339 | 0.299 | 0.123 | 0.19 |
| 31,000 | 0.092 | 2.82 | 0.504 | 0.411 | 0.200 | 0.22 |

The summed step length is $\sum_{\ell \ge 1} \lVert D_{\ell} \rVert / R$, and the last column is the mean sensitivity $\bar{s}$ of $P \approx \bar{s} \sum_{\ell} \varepsilon_{\ell}$ with the sum over every layer.

![Left, the growth from step 1,500 of the whole-stack penalty, the absolute defect summed over all layers, the summed step length and the median relative gap; right, the absolute defect per layer at each checkpoint](../figures/near_flow_criteria/nf_decomposition.png)

- **Over the whole run** the penalty grows 57-fold, the summed absolute defect 90-fold, the relative gap 5-fold and the step length 7-fold. The first checkpoint is the outlier: from step 3,000 on, the mean sensitivity stays between 0.18 and 0.22, and from step 5,000 to 31,000 the penalty grows 7.4-fold against 7.5-fold for the summed absolute defect. The penalty grows because the absolute defect does.
- **From step 5,000 to 22,500,** at peak learning rate, most of the absolute defect's growth is layer 0's: 36-fold (0.009 to 0.339), as its relative gap rose from 0.020 to 0.266 and its step from 0.5 to 1.3 times its input's norm. On layers 1 to 7 the median relative gap is flat (0.043 to 0.046), the step lengths grow 1.8-fold (the top layer's from 0.40 to 0.72 of the radius) and the summed absolute defect 2.7-fold. §4.5 turns this into nats.
- **The step length of layers 1 to 7 cannot keep growing at that rate.** The state lies on a sphere of radius $R$ and the top layer's displacement is already 0.82 of it at the end. Its growth slowed from 1.8-fold (5,000 to 22,500) to 1.14-fold (22,500 to 31,000). Layer 0 starts from the embedding, not from the sphere, and has no such ceiling in this table.
- **Where the defect sits.** From step 22,500 on, layer 0's absolute defect is larger than that of layers 1 to 7 together. Among layers 1 to 7 the top three carry most of it; layers 1 and 2 stay below 0.01 at every checkpoint.

![SR2-NP-L8 along training, FF14 and GPT-2 small on the plane of the per-layer criterion against the penalty, with the stack from layer 1 on as hollow points; right, with the absolute defect on the horizontal axis](../figures/near_flow_criteria/nf_criteria_map.png)

On the plane of the relative gap against the whole-stack penalty, SR2-NP-L8's path bends upward between steps 5,000 and 22,500 (a flat gap, a rising penalty). The hollow points put only layers 1 to 7 on their flow, the set the gap is taken over: on that set the path rises 1.8-fold over the stretch, not 4.5-fold. With the mean absolute defect on the horizontal axis, taken over the same layers as the penalty, the whole stack's path has a slope of 1.07 on the log scales from step 3,000 on. The path of layers 1 to 7 is shallower, about 0.6, because their sensitivity falls from 0.25 to 0.15 per unit of defect (§4.5). The two transformers sit far above SR2-NP-L8 on both planes: relative gaps of 0.35 to 0.37 and penalties of 4.6 to 5.0 nats. Their mean absolute defects, 0.97 (GPT-2 small) and 3.2 (FF14), are dominated by the first block, whose step is 11 and 29 times the norm of its input, the embedding; per unit of summed absolute defect they lose 0.39 and 0.19 nats against SR2-NP-L8's 0.22. With the first block measured against its input, the three sensitivities are alike and the transformers' penalties come from larger defects. That normalisation is the weak point: a first block that moves the state many times its own norm is far outside the first-order account of §4.2. So the plane describes the models; it does not measure their sensitivities.

### 4.4 Convergence in the substeps

For $k \ge 2$ each $\Phi_{\ell}^{(k)}$ converges to $\Phi_{\ell}^{(\infty)}$ at order 2 over the range of substeps read here, so the stack and the loss do as well. (Beyond it the step's force–friction term, of order $\gamma \tau^{2}$, makes the convergence first order: on SR2-NP-L8's layers it doubles the per-layer error at 8 substeps on some layers and dominates from 16 on; [route3_design/08](../productization/route3_design/08_The_Splitting_Error.md), §8.7.)

$$P_{k} = P_{\infty} + \frac{c}{k^{2}} + O(k^{-3}), \qquad k \ge 2 .$$

$P_{1} = 0$ is not on this curve: the trained model was optimised at $k = 1$, so $P_{\infty}$ is how much the trained step gains by being a coarse step, not a discretisation error of a fixed flow.

![The whole-stack penalty at 2, 4 and 8 substeps per layer at each checkpoint; right, as a fraction of its value at 8](../figures/near_flow_criteria/nf_convergence.png)

From 4 to 8 substeps the penalty moves by at most 0.002 nats at every checkpoint, so C2's convergence part holds throughout (read here from 4 to 8; 6 substeps was measured only at the end, 0.201). The coefficient $c$ changes sign during training: up to step 5,000 the two-substep penalty is 0.80 to 0.82 of the limit (approach from below), from step 22,500 it is 1.28 and 1.56 of it (from above). Read as sizes, $P_{2} - P_{8} = 0.035$ nats at step 22,500 against $P_{4} - P_{8} = 0.0007$, a ratio of about 50 where order 2 gives 4: at two substeps the stack is not yet in the asymptotic range.

### 4.5 Which layers carry the penalty

**The reading.** Put the layers of a set $S$ on their flow at eight substeps, keep the others as trained, and read $P_{8}(S)$ on the evaluation tokens of §2 (`refinement_flow_confirmation.py flowlayers=…`, which hands `split_stack` a schedule of layers and step lengths). At steps 22,500 and 31,000 the sets are layer 0, layers 1 to 4, layers 5 to 7, layers 1 to 7, and each of layers 1 to 7 alone; at step 5,000 the first three. Three exact checks pass at every checkpoint:

- no layer on its flow reproduces the trained model (largest logit difference 0);
- every layer on its flow reproduces the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) at $N = 64$ (0);
- where the step length changes between a flowed layer and a trained one, the velocity decoded on the two sides of the boundary agrees to a relative $1.2 \times 10^{-6}$ or better.

The last check is needed because the integrator carries the velocity as the previous position, $h - v \Delta t$, so a schedule that changes the step length between layers must re-encode it; without the re-encoding the penalties come out several times too large. At step 31,000, with layer 0 on its flow, one batched solve of the low-rank modes did not converge in the CPU SVD and was solved again matrix by matrix (§7); every other solve is the trained model's own.

**By group,** in nats:

| step | every layer | layer 0 | layers 1 to 4 | layers 5 to 7 | layers 1 to 7 | the three groups summed, as a fraction of every layer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 0.027 | 0.0005 | 0.0015 | 0.026 | | 1.02 |
| 22,500 | 0.123 | 0.069 | 0.0046 | 0.046 | 0.050 | 0.97 |
| 31,000 | 0.200 | 0.131 | 0.0097 | 0.055 | 0.061 | 0.98 |

**One layer at a time,** $\pi_{\ell}$ in nats, and the sensitivity $s_{\ell} = \pi_{\ell} / \varepsilon_{\ell}$ in nats per unit of absolute defect:

| step | reading | layer 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22,500 | penalty | 0.069 | 0.0002 | 0.0008 | 0.0006 | 0.0032 | 0.018 | 0.034 | 0.0044 |
| 22,500 | sensitivity | 0.20 | 0.067 | 0.13 | 0.068 | 0.25 | 0.48 | 0.36 | 0.032 |
| 31,000 | penalty | 0.131 | 0.0004 | 0.0016 | 0.0040 | 0.0045 | 0.030 | 0.038 | 0.0051 |
| 31,000 | sensitivity | 0.26 | 0.11 | 0.21 | 0.16 | 0.23 | 0.66 | 0.38 | 0.025 |

![Left, the penalty with one layer on its flow and the others as trained; middle, the penalties of layer 0, layers 1 to 4 and layers 5 to 7 stacked, next to the penalty with every layer on its flow; right, each layer's penalty against its absolute defect, with lines of constant sensitivity](../figures/near_flow_criteria/nf_attribution.png)

- **The penalties add.** The three groups sum to 0.97 to 1.02 of the penalty with every layer on its flow, and layer 0 plus layers 1 to 7 to 0.96. Between these groups the first-order account of §4.2 holds to within 4 per cent. Inside a group the top layers interact: the penalty of layers 1 to 4 is 0.93 to 0.96 of the sum of their single penalties, that of layers 5 to 7 only 0.74 to 0.81. The top layers' defects partly offset one another, a second-order effect.
- **Layer 0 carries the growth.** At step 5,000 layer 0 costs 0.0005 nats and layers 5 to 7 carry 95 per cent of the penalty. By step 22,500 layer 0 costs 0.069 (56 per cent), by 31,000 0.131 (65 per cent). Of the 0.173 nats of growth from step 5,000 to 31,000, layer 0 accounts for three quarters, layers 5 to 7 for 17 per cent and layers 1 to 4 for 5 per cent. Over the same stretch layer 0's absolute defect grew 54-fold, as its step grew from 0.5 to 1.5 times its input's norm (the embedding, of norm 1.6 to 3.0) and its relative gap from 0.020 to 0.35, and its sensitivity rose from 0.05 to 0.26.
- **Layers 1 to 4 are near their flows in nats as well.** Together they cost 0.005 and 0.010 nats at the last two checkpoints, 4 to 5 per cent of the total, and none of them alone more than 0.0045.
- **Layers 5 and 6 carry most of the rest; layer 7 almost none.** Layer 7 has the largest absolute defect after layer 0 (0.14 and 0.21) and costs 0.004 to 0.005 nats: 0.025 to 0.032 nats per unit of defect, against 0.36 to 0.66 for layers 5 and 6. So its defect lies mostly along directions the loss hardly weighs; this reading does not say why.
- **The sensitivity belongs to the layer, not to the model.** Between layers it spans a factor of 15 at step 22,500 and 26 at step 31,000. The steady mean sensitivity of §4.3 is an average of parts moving in opposite directions: layer 0's rose from 0.05 to 0.26, that of layers 1 to 7 fell from 0.25 to 0.15 (their absolute defect grew 3.7-fold, their penalty 2.2-fold). The summed absolute defect is a guide; the per-layer penalties are the reading.

**On the 2B trend.** The straight lines of [Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md) (§5), drawn through steps 5,000 and 22,500 for each part, give the following. Layers 1 to 7 grow at $1.3 \times 10^{-6}$ nats per step: 0.13 at step 84,500, the end of the 2B stable phase, and about 0.14 to 0.15 after the decay (which added 0.011 at 0.53B; the upper value scales it by SR2-2B's decay, as for the whole stack). Layer 0 grows at $3.9 \times 10^{-6}$: 0.31, then about 0.37 to 0.41. The parts add to 0.44 at step 84,500 against the whole-stack line's 0.46, the difference being the 4 per cent of interaction. The same caveats as for the whole stack apply: a later jump, a slower rate in the decay, the longer warm-up of the 2B schedule.

**What it says for the criteria.**

- **From layer 1 on, the near-flow claim holds at 0.53B in nats too.** The stack from layer 1 on is 0.061 nats from the trained model, and layers 1 to 4 contribute 0.0097 of it.
- **Layer 0 is where the departure grows.** It is the entry step: it starts from the embedding, a vector of norm 1.6 to 3, and moves it more than its own length before the LayerNorm puts it on the sphere. C1 already leaves it out. C2 on the same set (§3.5) leaves it out as well, and $\pi_{0}$ is then a separate number to report, not a part of the flow claim hidden in a total.
- **A whole-stack C2 at 2B would mostly test layer 0:** on the trend, layer 0 is about 0.4 of the 0.55 to 0.6 nats.
- **With exact wells the parts do not add.** On L8-PMX-K16-NP, with the wells live, layer 0, layers 1 to 4 and layers 5 to 7 sum to 0.71 of the penalty with every layer on its flow, and layers 1 to 7 cost 1.31 times their two groups ([L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md)). For such a model a criterion on a set of layers has to be read on that set directly.

### 4.6 What variable-step training changes

**The objective.** Variable-step training draws the step count $N$ uniformly from a set $\mathcal{N}$ containing $L$ at every optimiser step and walks the as-trained walk at that $N$. Its expected loss is

$$\mathbb{E}_{N}\big[\mathcal{L}_{N}\big] = \mathcal{L}_{L} + \frac{1}{\lvert \mathcal{N} \rvert} \sum_{N \in \mathcal{N}, N \ne L} Q_{N}, \qquad Q_{N} = \mathcal{L}_{N} - \mathcal{L}_{L},$$

where $Q_{N}$ is the as-trained walk's refinement penalty. The gradient therefore pushes the penalties down together with the loss: a model trained this way cannot gain by exploiting its coarse step without paying for it at the other step counts. Near-flow becomes a property the loss enforces, not one observed after training.

**What it bounds, and what it does not.** It bounds $Q_{N}$ at the sampled $N$, on the as-trained walk. The criteria of §3 are on the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow), a different map. On code the two moved together: K2-L8-R6-VS-CODE's per-layer flow sat 0.034 nats from its trained step against its fixed-step parent's 0.059, and its as-trained walk refined to within 0.006 nats from $N = 8$ to 16 ([SR_Series_Settling_and_Refinement.md](SR_Series_Settling_and_Refinement.md); one seed, and the two models differ in depth and wells).

**$N = 12$ at eight layers is not a refinement.** Under the `hold` policy step $j$ of 12 uses layer $\lfloor 8j / 12 \rfloor$, so layers 0, 2, 4 and 6 take two steps of $2/3$ and layers 1, 3, 5 and 7 one: the even layers run for $4/3$ of their trained time and the odd ones for $2/3$. The plan's draw $\lbrace 8, 12, 16 \rbrace$ trains the model to tolerate resharing depth time between layers as well as halving it. A draw matched to the criteria takes whole substeps per layer on the per-layer flow, with the model's own substep switch at $k \in \lbrace 1, 2 \rbrace$, which computes $\Phi^{(k)}$ exactly (§3.1); the switch is an inference option today, so training with it needs a Cell 0 option and a check that its gradients match the fixed-step path at $k = 1$. Its objective is the trained loss plus half of $P_{2}$, so it penalises the stack's departure from its flow directly, and since $P_{k}$ converges by $k = 4$ (§4.4) that is close to penalising $P_{\infty}$. The cost per optimiser step is about 1.5 times a fixed-step step, as for $\lbrace 8, 12, 16 \rbrace$.

**Where the substeps pay.** Because the penalties add across layers (§4.5), the draw can be made per layer. Drawn on layer 0 alone, it targets two thirds of the whole-stack penalty and three quarters of its growth at about 6 per cent more compute per optimiser step (half a layer step in eight, on average). Drawn on layers 0, 5 and 6, it covers 0.20 of the 0.22 nats of single-layer penalties at step 31,000, at about 19 per cent more.

**For the 4B rule.** The rule asks that the 2B run be near-flow and settle near 43. If near-flow is shown by the variable-step arm, the 4B run is the variable-step recipe, and that arm must meet both conditions itself, its perplexity included (on code variable-step training cost 0.020 nats at $N = 8$ against its parent). The claim then reads: the conservative stack can be trained to stay near its flow at 2B tokens, at a measured cost. That is weaker than "it stays near its flow by itself" and stronger for the book's purpose, because the property is then a design choice that survives training rather than a phase of training.

## 5. Conclusions for the calls

- **C1 is the property the smooth-flow claim needs,** because it is the statement that each layer is a sample of a flow. It depends on the integrator and on how fast the remainder force changes within a step (§4.1), not on the step's length or the loss's sharpness. Its median stayed flat at peak learning rate; its largest value rose in the top layers. Proposed form: $p_{\min} = 1.5$, $\gamma_{\text{med}}$ and $\gamma_{\max}$ set from the 0.53B end values with room for the top layers (for example 0.15 and 0.40).
- **C2 should be split, and read on the layers of C1.** Its convergence part held at every checkpoint and should stay a hard condition. Its level mixes the gap with the step length and the sensitivity (§4.2, §4.3), and on SR2-NP-L8 two thirds of it, and three quarters of its growth, is layer 0 (§4.5). Read on the whole stack, a bound at the 0.53B value of 0.20 will most likely fail at 2B (the trend gives 0.55 to 0.6) and would mostly be a test of layer 0. Read on layers 1 on, $P_{8}(\Lambda)$ is 0.061 at 0.53B and about 0.15 on the trend at 2B. A bound of 0.20 on it would then hold with a third to spare, and fail only if the layers from 1 on depart faster than they did at 0.53B. $\pi_{0}$ is reported beside it. The comparative C2′ needs the reference's penalty on the same set, which for FF14 is not measured.
- **Report the absolute defect alongside, and the per-layer penalties where they can be afforded.** Summed over all layers, $\varepsilon_{\ell}$ tracked the whole-stack penalty at 0.18 to 0.22 nats per unit from step 3,000 on and is cheap to read per layer. But the per-layer sensitivities differ 15- to 26-fold, so only the penalties say which layers cost nats (about an hour and a half per checkpoint on the CPU).
- **Variable-step training** can carry the near-flow argument for the 4B decision if the same arm meets both of the author's conditions; drawing whole substeps per layer matches the criteria better than $\lbrace 8, 12, 16 \rbrace$ at eight layers, and drawing them on layer 0 alone targets most of the penalty at a small cost (§4.6).

## 6. Limits

- One run, one seed, five checkpoints; the readings at steps 5,000 and 22,500 carry the stable phase.
- The absolute defect is a product of per-layer medians, and the sensitivity $\bar{s}$ is defined from it, so the decomposition of §4.3 is approximate; per-token products would tighten it.
- The derivation of §4.1 is leading order in $\tau$; the measured first halving shows the trained step just outside the asymptotic range, so its constants are indicative.
- The flow gap and the step length are read on positions before the layer's LayerNorm, the defect of §4.2 after it. The LayerNorm rescales the stepped state back to norm $R$ (and removes the component along it), so the two defects differ by about the ratio of $R$ to the stepped state's norm: near 1 for short steps, not for the top layers' long ones. The decomposition of §4.3 ignores this factor.
- The attribution ran on three checkpoints, with single layers on two. At step 5,000 the stack from layer 1 on is the sum of the groups 1 to 4 and 5 to 7, which at the later checkpoints overstates the measured value by 2 per cent.
- Layer 0's absolute defect is measured against its input, the embedding, whose norm is a sixth or less of the state's from layer 1 on. Its sensitivity and the comparison with the transformers in §4.3 depend on that normalisation.
- The transformers were measured once each, at their own budgets (FF14 0.53B, GPT-2 small by OpenAI).

## 7. Files

- Figures: `companion_notes/figures/_make_near_flow_criteria_figs.py` into `figures/near_flow_criteria/`. The toy layer of the first figure is computed: a damped oscillator with a nonlinear remainder, integrated by the same splitting and by a fine Runge–Kutta reference. The fan of the second is an illustration of the identity of §4.2 on a one-dimensional sketch, not a measurement.
- The method of the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) test: [The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md) (FLOW-C, on [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches, the reading used here) and [The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md) (FLOW-R).
- Data: `notebooks/conservative_arch/scaleup/results/depth_smoothness/` (SR2-NP-L8's checkpoints in `sr2np_l8_along_training/` and `sr2np_l8/`, the attribution in `sr2np_l8_along_training/flowlayers_l8_step*.json`, FF14 and GPT-2 small in `depth_smoothness_*.json`).
- Code: `debug/refinement_flow_confirmation.py` (options `factors=`, `walks=`, `flowlayers=`, `sub=`), `debug/refinement_ln_linearisation_split.py` (`split_stack(sched=…)`, a per-step schedule of layers and step lengths, re-encoding the velocity where the step length changes), `debug/template_depth_test.py` (`flowonly=1 mapchange=1`), `parf/cfc_baoab.py` (the splitting).
- The low-rank modes are solved by one batched SVD of a 32 by 32 Gram matrix per token (`cfc_baoab._gram_eigh`), with no fallback, because training recomputes it inside gradient checkpointing. The flow script, which recomputes nothing, wraps it: a batch whose SVD does not converge is solved again through `cfc_baoab._psd_eig_desc` on the same matrix, the SVD for every matrix on which it converges and `eigh` for each failing one alone. Wherever the SVD converges the result is unchanged bit for bit; the output counts the fallbacks per group (one, at step 31,000 with layer 0 on its flow).
