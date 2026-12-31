# 4. Training at Several Step Counts

**What this part holds.** The objective of variable-step training, what each drawn step count asks of the fields, why agreement at the drawn counts is not yet a flow, the two ways a penalty can vanish, what a transformer would have to change to pass, and the measurements on the conservative side. Notation as in [part 1](01_The_Problem_and_the_Notation.md). Back to the [index](README.md).

## 4.1 The objective

Variable-step training draws a step count $N$ at every optimiser step, uniformly from a set $\mathcal{N}$ that contains the layer count $L$, and takes the loss of the walk $W_{N}$ of [part 1](01_The_Problem_and_the_Notation.md), §1.5. Its expected loss is

$$\mathbb{E}_{N}\big[ \mathcal{L}(W_{N}) \big] = \mathcal{L}(W_{L}) + \frac{1}{\lvert \mathcal{N} \rvert} \sum_{N \in \mathcal{N}, N \ne L} Q_{N},$$

the trained walk's loss plus the mean of the penalties ([Near_Flow_Criteria.md](../Near_Flow_Criteria.md), §4.6). With the draw of 8, 12 and 16 used here it is the loss at 8 plus a third of $Q_{12}$ plus a third of $Q_{16}$. The model can no longer lower its loss at eight steps by a route that raises it at the other two. Evaluation stays at eight steps.

The objective names no flow. It asks three walks to predict the text well. Whether that makes the model a discretised flow is a separate question, taken up in §4.3.

## 4.2 What each drawn count asks

To first order in the size of the changes, a penalty is a sum over layers of the loss's sensitivity times the change of state ([Near_Flow_Criteria.md](../Near_Flow_Criteria.md), §4.2):

$$Q_{N} \approx \mathbb{E} \Big[ \sum_{\ell} \big\langle g_{\ell}, \delta_{\ell}^{(N)} \big\rangle \Big].$$

Here $\delta_{\ell}^{(N)}$ is the change of the state leaving layer $\ell$'s interval when that interval is walked as the walk at $N$ steps walks it, and $g_{\ell}$ is the gradient of the token's loss with respect to that state, carried back through the later layers. The expectation is over the evaluation tokens. The three counts of interest put different vectors in the place of $\delta$.

**Sixteen steps: the layer's own refinement vector.** Every layer takes two steps of half the length, and

$$\delta_{\ell}^{(16)} = \tfrac{1}{2} \tau^{2} D_{\ell} + O(\tau^{3}).$$

$D_{\ell}$ is the vector that refinement moves the layer's output along. For the transformer it is $R_{\ell}$ of [part 2](02_The_Transformer_as_a_Discrete_Flow.md), §2.4: the change of the whole field along itself, less the term for the order of the branches. For the conservative step it is the held-context vector of [part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.5, together with the effect of projecting twice. Training at 16 asks that this vector be harmless: small, or lying where the loss does not look (§4.4).

**Twelve steps: the difference between successive layers.** The even layers take two steps of two thirds and the odd layers one. The leading change is of first order, a third of the difference between an even layer's field and the next layer's ([part 2](02_The_Transformer_as_a_Discrete_Flow.md), §2.8). Training at 12 asks that successive layers can stand in for one another over a third of a unit of depth time. It is a pressure toward a field that changes smoothly with depth, the condition under which a residual network approaches a flow in Sander et al.'s bound. It is not a refinement in the sense of a finer integration, a point made already in [Near_Flow_Criteria.md](../Near_Flow_Criteria.md), §4.6.

**Twenty-four steps: not drawn.** Every layer takes three steps of a third, and at second order $\delta_{\ell}^{(24)}$ is two thirds of $\tau^{2} D_{\ell}$, four thirds of the vector at 16. A model that has made its second-order vector harmless at 16 has made it harmless at 24 too. What the reading at 24 tests is the next order.

## 4.3 Why agreement at the drawn counts is not yet a flow

Write $u = 1/k$ for one over the number of steps per layer. For a step that is consistent with a field, the distance between $k$ steps and the flow expands as

$$\Psi_{\ell, \tau/k}^{k}(x) - \varphi_{\tau}(x) = \tau^{2} c_{2}(x) u + \tau^{3} \big( c_{31}(x) u + c_{32}(x) u^{2} \big) + O(\tau^{4}).$$

At order $\tau^{p}$ the coefficient is a polynomial in $u$ of degree $p - 1$ with no constant term. The constant term is absent because at $u = 0$ the walk is the flow. The figure script confirms it for the transformer's block step on a smooth field: the second-order coefficient is linear in $u$ to four parts in a million, and the third-order coefficient needs the quadratic term, a linear fit missing it by 20 per cent (check 3).

- **At second order there is one vector per layer.** If the walks at $u = 1$ and $u = 1/2$ agree to that order, $c_{2}$ is zero and every count agrees to that order.
- **At third order there are two.** Agreement at $u = 1$ and $u = 1/2$ forces one combination of them to vanish, $c_{31}/2 + 3 c_{32}/4 = 0$. The walk at $u = 1/3$ then still differs from the trained one, by $\tau^{3} c_{32} / 9$.
- **At every further order there is one vector more.**

A flow is the case in which every coefficient vanishes. A finite set of trained counts imposes finitely many conditions and leaves the rest free. So a model can agree with itself at 8, 12 and 16 steps and be three well-fitted maps with no flow behind them. A reading at a count that was never drawn is what tells the two apart, and that is the role of 24 and 32 steps in the calls of [SR2_NP_L8_2B_VS.md](../SR2_NP_L8_2B_VS.md) and [Variable_Step_Transformer_Contrast.md](../Variable_Step_Transformer_Contrast.md).

The trained step of either family is outside the range where these orders are ordered ([part 2](02_The_Transformer_as_a_Discrete_Flow.md), §2.5; [part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.3). The expansion says what kind of test each count is. It does not predict the size of the result.

## 4.4 Two ways a penalty can vanish

The penalty is a product of a sensitivity and a change of state, so it can fall in two ways.

- **The change of state falls.** The trained step moves onto its own finer walk. The model becomes a discretised flow in its states.
- **The sensitivity turns away.** The change of state stays, and the later layers and the read-out stop depending on it. The model becomes invariant in its loss and stays a map in its states.

The branch probe shows the second at work. Layer 0's distance from its held-field flow fell by 14 per cent, from 1.10 to 0.94 of a step, while its penalty fell by 76 per cent, from 1.311 nats to 0.313 ([The_Variable_Step_Branch_Probe.md](../The_Variable_Step_Branch_Probe.md), §5). Either the read-out turned away from the defect, or the defect moved into the radial direction that the projection removes. The readings cannot tell which.

This matters for the claim in two ways. A step count that can be changed at inference needs only invariance of the loss. Readings that follow a token's trajectory, such as an energy account or a path's curvature, need the states to agree. And the second route is open to any architecture: a transformer could reach invariance of the loss by it. The loss penalty alone may therefore not separate the two families, and the readings taken on the states (the distance of each step from its flow, the order of convergence, the turning of the path) would have to.

## 4.5 What a transformer would have to change

By the accounting of §4.2, a transformer trained at 8, 12 and 16 steps must make one set of weights serve three scalings of every branch: 1, two thirds and one half.

- **At 12 steps** its successive blocks must stand in for one another over a third of a unit. They start as far apart as unrelated maps, 1.26 of a step against the conservative core's 0.30 ([part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.8).
- **At 16 steps** its refinement vector must become harmless. It starts with a step that lies 0.34 to 0.81 of a step from its own flow.

Three routes are open to it, alone or together:

1. make each block change the field less over its own step, which asks each block to do less at eight steps;
2. bring successive blocks closer together, which moves toward shared weights;
3. keep the changes of state and turn the read-out away from them (§4.4).

None is ruled out by the architecture. Each has a plausible cost at eight steps, and that cost is what the call TV1 of [Variable_Step_Transformer_Contrast.md](../Variable_Step_Transformer_Contrast.md) is about. Earlier work on residual networks for images points the same way: networks trained with a first-order step lose accuracy when the step count is changed, and networks trained with a higher-order step, or below a critical step size, do not ([part 6](06_Earlier_Work.md)). Those networks were trained at one step count.

The calls for the transformer arm give 80 per cent to refinement inside the drawn counts, 45 per cent to refinement at 24 steps, and 40 per cent to a cost at eight steps within 0.03 nats. The expectation recorded before the run is therefore that a transformer can be trained to agree with itself at the drawn counts. It is uncertain on the two points that would make the conservative result special: a flow beyond the drawn counts, and a small cost.

## 4.6 The measurements on the conservative side

Penalties in nats on the tokens of [part 1](01_The_Problem_and_the_Notation.md), §1.6 ([The_Variable_Step_Branch_Probe.md](../The_Variable_Step_Branch_Probe.md), §4).

| model | trained at | 12 steps | 16 steps | 24 steps |
| --- | --- | ---: | ---: | ---: |
| SR2-NP-L8, 0.53B tokens, best checkpoint | 8 | 0.282 | 0.647 | 1.471 |
| SR2-NP-L8-2B, step 84,500 | 8 | 0.284 | 0.717 | 2.288 |
| the branch probe, step 84,500 | 8 to step 75,000, then 8, 12 and 16 | −0.027 | −0.014 | 0.085 |

- **Inside the drawn counts the probe refines,** within the first 1,000 steps of such training. It is best at 12 steps, where its perplexity of 46.85 matches the trunk's 46.89 at eight.
- **Beyond them it is on the way.** The penalties at 24 and 32 steps fell through the whole probe, from 0.378 and 1.516 nats at step 76,000 to 0.124 and 0.476 at step 84,000 in the run's own readings, and had not levelled off when it stopped.
- **The cost at eight steps is 0.025 nats,** the mean of ten paired evaluations, each between 0.020 and 0.031.
- **Its layers' flows came closer as well.** The whole stack on its layers' flows reads 0.461 nats against the trunk's 1.406, and nearly all of the gain is in layer 0.
- **On code the same training gave the same result.** K2-L8-R6-VS-CODE, trained at 8, 12 and 16 steps from the first step, stays within 0.01 nats from 8 to 16 steps and pays 0.038 and 0.081 at 24 and 32, for 0.020 nats at eight ([Transformers_as_Dynamical_Systems.md](../../transformer/Transformers_as_Dynamical_Systems.md), §8.1; [Near_Flow_Criteria.md](../Near_Flow_Criteria.md), §4.6).
- **A fine walk as teacher gives invariance without gain.** Arm KB, trained on the plain arm with a 14-step walk as the reference for coarse ones, is within 0.005 nats of its base model at every count from 10 to 28 and no better at any ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §5.5).

Each is one seed.

## 4.7 What this training cannot show

- **That the result belongs to the family.** The same training has not been applied to a transformer.
- **That there is a limit.** No walk beyond 32 steps has been read on a model trained this way, and the penalties at 24 and 32 were still falling.
- **That finer is better.** The probe's best count is inside its draw, and arm KB's finer walks gain nothing. A stylised account in [depth_knob_theory/](../depth_knob_theory/README.md), part 4, expects exactly this of a model that can steer its discretisation error.
- **What a whole run does.** The probe is 9,500 steps on a trunk that was trained at one count for 75,000. The arm [SR2-NP-L8-2B-VS](../SR2_NP_L8_2B_VS.md) trains this way from the first step.
