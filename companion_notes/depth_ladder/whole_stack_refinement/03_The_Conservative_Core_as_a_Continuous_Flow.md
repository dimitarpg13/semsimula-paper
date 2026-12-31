# 3. The Conservative Core as a Continuous Flow

**What this part holds.** The conservative model written as an equation of motion, its trained layer step as a composition of exact flows, the properties of that step that a residual block lacks, the energy and its balance, the two refinements and their two limits, and the measurements on SR2-NP-L8. Notation as in [part 1](01_The_Problem_and_the_Notation.md). Back to the [index](README.md).

## 3.1 The model as an equation of motion

SR2-NP-L8 is the conservative core at eight layers: no attention and no pair force, 76,594,057 parameters ([EXPERIMENTS.md](../../../EXPERIMENTS.md#sr2-np-l8)). Its objects are these ([route3_design/01_Definitions.md](../../productization/route3_design/01_Definitions.md), §1.1).

- **The state of a token** is a position $h_{t}$ and a velocity $v_{t}$, both of width 384. Between layers the velocity is carried as the previous position.
- **The mass** $m_{t}$ is a learned positive number per token. **The friction** is the constant $\gamma = 0.1$.
- **The context** $\xi_{t}$ of token $t$ is computed from the positions of the tokens up to $t$ by five content-addressed context channels.
- **The potential** $V_{\theta}(h; \xi, c)$ is a scalar function of a token's position. It depends on the token's context $\xi$ and on a depth code $c$. It is a bank of eight wells, generated for each token from its context by maps whose parameters are the same at every depth. The depth code is a learned vector per layer; with the registers' gate it makes up the 26,625 parameters a layer has of its own.
- **The force** on a token is minus the gradient of the potential in the token's own position, with the context held.

Put together, these define a system in continuous depth time:

$$\dot{h}_{t} = v_{t}, \qquad m_{t} \dot{v}_{t} = -m_{t} \gamma v_{t} - \nabla_{h} V_{\theta}\big(h_{t}; \xi_{t}, c(s)\big), \qquad \xi_{t} = \Xi_{t}(h_{1}, \dots, h_{t}),$$

with $c(s)$ the depth code of the layer whose interval $s$ lies in. Call it the **joint system**: every token moves at once, and each token's context follows the tokens it reads. It is a continuous flow in the sense of [part 1](01_The_Problem_and_the_Notation.md), §1.3, on the positions and velocities of the whole sequence.

The trained model is not this system. It is the walk of eight steps described next, and how far that walk lies from any continuous system is measured, in §3.7.

## 3.2 The trained step

At the input of layer $\ell$ the model reads two things and holds them for the whole step:

- the context $\xi$ of every token;
- the quadratic part of the potential around the token: the wells' stiff directions with their activations held, a stiffness matrix $K_{\ell}$ of low rank with centre $\mu_{\ell}$.

With these held, a token inside the layer obeys the **held-field equation**

$$\dot{h} = v, \qquad m \dot{v} = -m \gamma v - K_{\ell} (h - \mu_{\ell}) + r_{\ell}(h),$$

where the remainder $r_{\ell}(h)$ is the full force at position $h$ with the held context, less the held quadratic's force. The other tokens do not appear: inside a layer each token moves in a field that is fixed.

The trained step of length $\tau$ composes four sub-steps and then projects ([Near_Flow_Criteria.md](../Near_Flow_Criteria.md), §3.1):

1. **A:** the exact flow of the linear part (drift, friction and the held quadratic) over $\tau / 2$, each mode of $K_{\ell}$ solved in closed form as a damped oscillator;
2. **B, the kick:** the velocity changes by $\tau r_{\ell}(h) / m$, at the position reached;
3. **O:** exact friction on what the modes do not span;
4. **A** again over $\tau / 2$;
5. **the projection:** a LayerNorm without learned scale or shift, which removes the mean and sets the norm to $\sqrt{d} = 19.6$.

The step length is an argument of every sub-step. The family $\Psi_{\ell, \tau}$ of [part 1](01_The_Problem_and_the_Notation.md), §1.4, is therefore part of the model's definition, and the trained model is its member at $\tau = \Delta t = 1$.

## 3.3 Three properties the residual block lacks

**Every sub-step is the exact flow of a field.** A is the flow of the linear part. The kick is the flow, over $\tau$, of the field that changes the velocity at the rate $r_{\ell}(h) / m$ and leaves the position where it is; since the position does not move, that flow is exactly the kick. O is the flow of pure friction. So before the projection the step is a composition of flow maps of the position and velocity. At any step length it is invertible and preserves orientation, which a residual step is not bound to do ([part 2](02_The_Transformer_as_a_Discrete_Flow.md), §2.6). This comes from the second-order form, a position and a velocity with a force that depends on the position. It does not need the force to be a gradient.

**The linear part is integrated exactly, at any step length.** Flow maps compose ([part 1](01_The_Problem_and_the_Notation.md), §1.3), so two A sub-steps over a quarter of the step equal one over half. A layer whose remainder is zero has nothing to refine: one step and any number of smaller ones give the same state. The figure script confirms it on a toy to rounding error (check 5).

This matters most where an explicit step would fail outright. An explicit treatment of a spring of frequency $\omega$ is stable only while $\omega \Delta t$ is below 2. On SR2-NP-L8's best checkpoint the stiffest mode's $\omega \Delta t$ has a median of 3.15 at layer 0 and reaches 3.98, and from layer 1 on its 99th percentile lies between 2.4 and 3.0 ([route3_design/02_The_SVD_in_the_Layer_Step.md](../../productization/route3_design/02_The_SVD_in_the_Layer_Step.md)). The part of the field with the largest derivative, the part that dominates the vector $R_{\ell}$ of a residual step, contributes nothing to this step's defect.

**The step is of second order.** A symmetric composition of two flows agrees with the flow of their sum up to a term of third order in the step, made of nested commutators of the two fields, and every such term contains the kick ([Near_Flow_Criteria.md](../Near_Flow_Criteria.md), §4.1, with the reference to Hairer, Lubich and Wanner). The friction sub-step O sits on one side of the kick only, which adds a term of order $\gamma \tau^{2}$; at the trained step it changes the gap by at most 3.4 per cent. At leading order the position error of one trained step, and its ratio to the share of the step the kick carries, are

$$\lVert h^{(1)} - h^{(\infty)} \rVert \approx \frac{\tau^{3}}{24 m} \lVert 2 \dot{r} + \gamma r \rVert, \qquad \frac{g(1)}{\kappa} \approx \frac{\Omega_{r} \Delta t}{6}.$$

Here $h^{(1)}$ is the position after the trained step and $h^{(\infty)}$ after the held-field flow, $g(1)$ is their distance relative to the flow's displacement, $\kappa$ is the kick's share of the step, and $\Omega_{r}$ is the relative rate at which the remainder force changes along the path. The defect is the kick's share times a sixth of the remainder's change over the step.

The measurements agree in kind ([Depth_Smoothness_GPT2_vs_Conservative.md](../../transformer/Depth_Smoothness_GPT2_vs_Conservative.md), §6.2 and §6.3):

- the fitted order of each layer's substeps is 2.0 to 3.0, against the transformer's 0.7 to 1.4;
- from layer 1 on, the trained step lies a median 0.092 of the flow's displacement from its held-field flow, against the transformer's 0.373.

**A caution.** As for the transformer, the trained step is not in the range where the expansion orders the terms. $\Omega_{r} \Delta t$ is about 0.7 to 2.4 in the lower layers and 2 to 5 in the top ones, and the first halving of the step divides the gap by more than the factor of 4 that second order gives ([Near_Flow_Criteria.md](../Near_Flow_Criteria.md), §4.1). The structure of the formula is confirmed, the gap tracking the kick's share; its constants are indicative.

## 3.4 The energy and its balance

With the context and the depth code held, the potential is a fixed function of the position, and the token has an energy

$$E = \tfrac{1}{2} m \lVert v \rVert^{2} + V_{\theta}(h; \xi, c).$$

Along the held-field flow it can only fall, at the rate the friction dissipates:

$$\frac{dE}{ds} = -m \gamma \lVert v \rVert^{2} \le 0.$$

Along the joint system the context moves, and the same computation gives, inside a layer's interval,

$$\frac{dE_{t}}{ds} = -m_{t} \gamma \lVert v_{t} \rVert^{2} + \Big\langle \frac{\partial V_{\theta}}{\partial \xi}, \dot{\xi}_{t} \Big\rangle.$$

The second term is the work that the motion of the context does on the token: the rate at which the earlier tokens, by moving, raise or lower the landscape under it. At a layer boundary the energy changes by the jump of the potential with the depth code. Both identities are verified on the toy of §3.5 (checks 7 and 7b).

Two limits of the word "conservative" follow from the same equations.

- **It holds per token, with the context held.** There is no single energy for the sequence. Token $t$'s potential depends on the earlier tokens, and they feel nothing from token $t$. The interaction runs one way, so the joint system is a chain of driven dissipative systems, not one system with one energy.
- **The projection is outside it.** The potential's flow does not keep the state on the sphere; the projection puts it back once per step (§3.6).

## 3.5 Two refinements, two limits

A finer walk can treat the quantities of §3.2 that are read once per step in two ways ([Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md), §1).

**Each layer on its own flow.** The context and the quadratic are read once at the layer's input and held for $k$ substeps, and the projection acts once at the end. This integrates the held-field equation more finely. It converges, at second order, to the stack of the eight held-field flows.

**The whole stack.** Each of the $N$ steps reads everything again and projects. This is the walk of [part 1](01_The_Problem_and_the_Notation.md), §1.5, and it is what [Gate 3](../../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) and variable-step training use. If it converges, its limit is the joint system of §3.1 with the state kept on the sphere.

The two limits are different systems. In the first, a token's context stands still for a whole layer. In the second it moves with the tokens it reads.

**The whole-stack walk is of first order, whatever the order of the step.** A step that samples the context at its start and holds it treats the context the way an explicit step treats a field. Against the joint system, one step of length $\tau$ leaves the velocity off by

$$\delta v_{t} = -\frac{\tau^{2}}{2 m_{t}} \frac{\partial F_{t}}{\partial \xi} \dot{\xi}_{t} + O(\tau^{3}),$$

where $F_{t}$ is the force on token $t$: half a step's worth of the force's change through the context. The held quadratic is a different matter. With the context held, the quadratic and the remainder sum to the full force at every position, so reading the quadratic again changes how the field is split and not the field; it enters at the order of the splitting's own error. So, at leading order, $k$ steps differ from one by $1 - 1/k$ times a fixed vector, the law of [part 2](02_The_Transformer_as_a_Discrete_Flow.md), §2.4. What differs from the transformer is the vector. There it is the change of the whole field along itself. Here it is only the part of the force's change that comes through the context the step holds.

![Computed on a toy of two particles, the second reading the first: on the left the second particle's distance from the joint flow, for each layer's held-context flow and for the walk of eight steps; on the right how fast the walk that reads the context at every step and the walk that holds it inside each layer approach their limits](../../figures/whole_stack_refinement/wsr_two_refinements_toy.png)

The toy has two particles on a line. Each sits in a spring with a nonlinear remainder, and the second particle's spring is centred on the first particle's position, its context. The step is the splitting of §3.2 without the projection.

- **With the context held inside each layer,** the walk converges to its own limit at order 2.03.
- **With the context read at every step,** it converges to the joint flow at order 0.97.
- **The two limits lie 0.19 apart** in the second particle's end position. The walk of eight steps is 0.11 from the first limit and 0.09 from the second, on neither.
- **The leading defect of one step** matches the formula above to third order (check 6b).

The toy has the context and nothing else that acts once per step. The model also projects (§3.6).

## 3.6 The projection

The LayerNorm after each step has no learned parameters: it removes the mean of the 384 coordinates and rescales the result to norm $\sqrt{d}$. It is a projection onto a sphere. It is not the flow of anything and it has no step length. It acts once per step, so a walk of $N$ steps projects $N$ times; and since the velocity is carried as the previous position, each projection changes the velocity too.

The plain arm SR2-NP-L8-LN0, which projects at layer 0 only, shows how much of the whole stack's penalty the projection carries ([Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md), §2 and §6).

- With each layer on its own flow it is closer to its flows than SR2-NP-L8: 0.111, 0.071 and 0.069 nats at 2, 4 and 8 substeps per layer, against 0.312, 0.202 and 0.200.
- Over the whole stack it does not refine either: 0.528 nats at 12 steps and 0.898 at 16.
- Holding layer 0's projection lowers the penalty at 16 steps from 0.898 nats to 0.326. The rest comes from the context and the quadratic.

So the per-step operations of §3.2, and not the potential's flow, are where the whole stack's penalty comes from.

## 3.7 The measurements

SR2-NP-L8's best checkpoint at 0.53B tokens, penalties in nats on the tokens of [part 1](01_The_Problem_and_the_Notation.md), §1.6. The trained perplexity on these tokens is 47.81 ([Depth_Smoothness_GPT2_vs_Conservative.md](../../transformer/Depth_Smoothness_GPT2_vs_Conservative.md), §6.4).

| walk | 12 steps | 16 steps | 24 steps | 32 steps | 48 steps | 64 steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| the whole stack, as trained | 0.282 | 0.647 | 1.471 | 2.062 | 2.599 | 2.784 |
| each layer on its own flow | 1.108 | 0.312 | 0.197 | 0.202 | 0.201 | 0.200 |

- **Trained at one step count, the whole stack does not refine.** The penalty is still rising at 64 steps, by 0.19 nats from 48. The steps between successive counts shrink, which fits a slow approach to a limit far from the trained model. Whether there is a limit has not been established.
- **Each layer on its own flow converges, to a language model.** The penalty settles at 0.200 nats, a perplexity of 58.41 against the trained 47.81. The transformer's blocks, treated the same way, give 5.03 nats.
- **Time matters more than fineness.** At 12 steps, where the hold rule reshares depth time between layers, the per-layer flows cost 1.108 nats, against 0.312 at 16.
- **The path is smooth from layer 1 on.** Successive layers' displacements have cosines of 0.79 to 0.96, and the next layer's step from the same input differs from this layer's by 0.20 to 0.37 of a step (0.81 from layer 0 to 1).

At 2.13B tokens the picture changes in one place ([The_Variable_Step_Branch_Probe.md](../The_Variable_Step_Branch_Probe.md), §4).

| SR2-NP-L8-2B | whole stack at 12, 16, 24 steps | whole stack on its layers' flows, 8 substeps | of which layer 0 alone | layers 1 to 7 |
| --- | --- | ---: | ---: | ---: |
| step 84,500 | 0.284, 0.717, 2.288 | 1.406 | 1.311 | 0.109 |
| best checkpoint | 0.44, 0.97, 2.60 | 1.421 | 1.277 | 0.182 |

With four times the training the model trained at one step count has moved 1.4 nats from the stack of its layers' flows, and nearly all of that is layer 0. Layers 1 to 7 stay within 0.2 nats.

## 3.8 The two steps side by side

| | transformer block, as read in part 2 | conservative layer step |
| --- | --- | --- |
| how a step length enters | chosen after training: both branches scaled | an argument of the integrator, in the model's definition |
| the sub-steps | explicit steps | exact flows of parts of the field |
| the stiffest part of the field | stepped explicitly with the rest | integrated exactly at any step length |
| order of the step | first | second inside a layer, with the field held |
| read once per step and held | nothing | the context, the quadratic part, the depth code; then the projection |
| order of the whole-stack walk | first | first, in the context it holds |
| weights from layer to layer | separate, 4.7M per block | one landscape, plus 26,625 parameters per layer |
| trained step's distance from its layer's flow, median from layer 1 | 0.373 | 0.092 |
| change of the layer map from one layer to the next, median | 1.26 | 0.30 |
| the stack of the layers' flows, 0.53B tokens | no language model: 5.03 nats | a language model: 0.20 nats |
| whole stack at 16 steps, trained at one count, 0.53B tokens | 2.73 nats | 0.65 nats |
| the stack of the layers' flows, 2.13B tokens | no language model: 4.56 nats | 1.42 nats, nearly all of it in layer 0 |
| whole stack at 16 steps, trained at one count, 2.13B tokens | 3.12 nats | 0.97 nats |

The last six rows are measurements on one checkpoint of each model, one seed each.
