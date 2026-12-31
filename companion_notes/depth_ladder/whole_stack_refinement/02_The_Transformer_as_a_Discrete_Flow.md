# 2. The Transformer as a Discrete Flow

**What this part holds.** A transformer block written as a step with a length, the expansions that say how one such step differs from the flow of its field and from several smaller steps, the reasons a trained block need not be near any flow, and the measurements on the matched transformer FF14. Notation as in [part 1](01_The_Problem_and_the_Notation.md). Back to the [index](README.md).

## 2.1 The block

FF14 is a GPT-2 with the LayerNorm in front of each branch: eight blocks, width 384, six heads, feed-forward width 5,376, 76,614,144 parameters ([FF14_Parameter_Matched_GPT2.md](../FF14_Parameter_Matched_GPT2.md)). Write, for block $\ell$,

- $a_{\ell}(x)$ for the attention branch, read through its LayerNorm, and
- $m_{\ell}(x)$ for the feed-forward branch, read through its LayerNorm.

Both take the whole sequence and return a vector for every token. The block adds the first to the state and then the second to the result:

$$y = x + a_{\ell}(x), \qquad \Phi_{\ell}(x) = y + m_{\ell}(y).$$

Nothing else acts between blocks. The eight blocks have eight separate sets of weights, 4,727,424 parameters each.

## 2.2 The block as a step with a length

The reading the literature uses (Lu et al., [part 6](06_Earlier_Work.md)) takes the field of block $\ell$ to be the sum of its two branches, written $f_{\ell}$, and the block to be two explicit steps of length 1 in sequence, one for each branch. Scaling both by a step length $\tau$ gives the family of [part 1](01_The_Problem_and_the_Notation.md), §1.4:

$$\Psi_{\ell, \tau}(x) = y + \tau m_{\ell}(y), \qquad y = x + \tau a_{\ell}(x).$$

- At $\tau = 1$ it is the trained block, bit for bit.
- It adds no parameter and changes no weight.
- In the language of numerical analysis it is a Lie–Trotter splitting of $f_{\ell}$ into its two branches, with each branch advanced by one explicit Euler step.

Other families pass through the same trained block. One of them, Sander et al.'s interpolation of successive blocks, is measured in §2.9 as well. The family above is the one used for the transformer arm of [Variable_Step_Transformer_Contrast.md](../Variable_Step_Transformer_Contrast.md), because it is the direct counterpart of what the conservative model's walk does: the same weights, a shorter step.

## 2.3 The block against the flow of its field

**A notation.** For two fields $u$ and $w$, write $u'w$ for the derivative of $u$ in the direction $w$: at a state $x$ it is the Jacobian matrix of $u$ at $x$ applied to the vector $w(x)$.

The flow of $f_{\ell}$ over a time $\tau$ and the block step expand as

$$\varphi_{\tau}(x) = x + \tau f_{\ell} + \frac{\tau^{2}}{2} f_{\ell}' f_{\ell} + O(\tau^{3}), \qquad \Psi_{\ell, \tau}(x) = x + \tau f_{\ell} + \tau^{2} m_{\ell}' a_{\ell} + O(\tau^{3}),$$

with every field evaluated at $x$. The first comes from differentiating the equation of motion once. The second comes from expanding $m_{\ell}$ around $x$ in the block's second line. Their difference is the block's local defect:

$$\Psi_{\ell, \tau}(x) - \varphi_{\tau}(x) = \frac{\tau^{2}}{2} \Big[ \big( m_{\ell}' a_{\ell} - a_{\ell}' m_{\ell} \big) - a_{\ell}' a_{\ell} - m_{\ell}' m_{\ell} \Big] + O(\tau^{3}).$$

It has three pieces.

- **The order of the branches,** $m_{\ell}' a_{\ell}$ less $a_{\ell}' m_{\ell}$: what is lost by applying attention before feed-forward instead of both at once. It vanishes when the two branches commute.
- **Attention's own explicit step,** $a_{\ell}' a_{\ell}$: the attention branch is evaluated once at the start of its step, though the state moves during it.
- **Feed-forward's own explicit step,** $m_{\ell}' m_{\ell}$, likewise.

The defect is of second order in the step, so the scheme is of first order: over a fixed depth time, with steps of length $\tau$, the error falls in proportion to $\tau$. This is Lu et al.'s Theorem 1 for the Lie–Trotter scheme. The measured orders of FF14's blocks are 0.7 to 1.4 ([Depth_Smoothness_GPT2_vs_Conservative.md](../../transformer/Depth_Smoothness_GPT2_vs_Conservative.md), §6.3).

## 2.4 One step against several

Refinement compares the block step with $k$ steps of a $k$-th of its length. Composing the expansion of §2.3 $k$ times gives

$$\Psi_{\ell, \tau/k}^{k}(x) - \Psi_{\ell, \tau}(x) = \tau^{2} \Big( 1 - \frac{1}{k} \Big) R_{\ell}(x) + O(\tau^{3}), \qquad R_{\ell} = \tfrac{1}{2} f_{\ell}' f_{\ell} - m_{\ell}' a_{\ell}.$$

$R_{\ell}$ is the vector of §2.3 with its sign reversed, as it must be: when $k$ grows the walk tends to the flow, and the difference tends to the flow less the block. For a plain explicit step, without the split into two branches, the same formula holds with $R_{\ell}$ equal to half of $f_{\ell}' f_{\ell}$.

Three things follow.

- **Every refinement moves the output along the same vector.** Two steps apply half of $R_{\ell}$, three steps two thirds, four steps three quarters, and the flow all of it.
- **The first doubling pays half the full price.** A model that is far from its flow is already far from its own walk at 16 steps.
- **The vector is the field's derivative along itself.** $f_{\ell}' f_{\ell}$ is how much the field changes when the state moves along the field. Nothing at first order enters: at first order one step and $k$ steps agree, because each adds $\tau f_{\ell}$.

## 2.5 When the expansion orders the terms

The expansion is in powers of $\tau$, and the trained step has $\tau = 1$. What makes the second-order term small beside the first is not $\tau$ but the dimensionless ratio

$$\eta_{\ell}(x) = \tau \frac{\lVert f_{\ell}' f_{\ell} \rVert}{\lVert f_{\ell} \rVert},$$

the relative change of the field over its own step. When $\eta_{\ell}$ is well below 1 the terms are ordered and the formulas of §2.3 and §2.4 are estimates. When it is near 1 they name the leading mechanism and bound nothing.

FF14 is in the second case. Its trained block step lies between 0.34 and 0.81 of the flow's own displacement away from the flow of its block, and each block moves the state by 0.24 to 0.96 of the state's norm after the first ([Depth_Smoothness_GPT2_vs_Conservative.md](../../transformer/Depth_Smoothness_GPT2_vs_Conservative.md), §6.2). For that reason the evidence about a trained transformer is the measured penalty of §2.9, and the expansions are used only to say what that penalty is made of.

## 2.6 What a map can do and a flow cannot

A residual step is a map. The flow of its field is a more restricted object. The plainest case is a linear field in one dimension, $f(x) = \lambda x$. Over one unit of depth time,

- one step multiplies the state by $1 + \lambda$,
- $k$ steps multiply it by $(1 + \lambda / k)^{k}$,
- the flow multiplies it by $e^{\lambda}$.

![Closed form, a linear field: on the left one explicit step, two and four smaller ones, and the flow in the plane; on the right the factor each applies to the state, for every rate of the field](../../figures/whole_stack_refinement/wsr_map_vs_flow.png)

At $\lambda = -2$ one step multiplies the state by $-1$: it turns it around. Two steps multiply it by 0, four by 0.06, and the flow by 0.14. A network that has learned to use the turn has learned something no refinement of the same field reproduces. Three general facts stand behind the example.

- **A flow map never reverses orientation.** The determinant of its Jacobian is the exponential of the integrated divergence of the field, which is positive. A residual step can have a negative one: in the plane, the step that turns one coordinate around and keeps the other is $x$ plus a linear field, and its determinant is $-1$.
- **Trajectories of a field do not cross.** Two different states stay different under a flow. A residual step $x + f(x)$ is certain to keep them apart only when $f$ changes more slowly than the state does, that is, when its Lipschitz constant is below 1.
- **A flow can be stopped halfway.** The state at half the time is defined and lies on the way. For a map there is no halfway state, only the one a chosen family assigns.

So the maps a residual layer can represent include maps that are not the flow of any field over that depth time. Training at one step count is free to use them. The star in the left panel is where a step that integrates a linear field exactly lands, at any step length: on the flow. That is how the conservative step treats the linear part of its field ([part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.3).

## 2.7 What training at one step count fixes

The training loss sees block $\ell$ through the states the data send into it.

- It sees $a_{\ell}$ at the trained inputs $x^{(\ell)}$.
- It sees $m_{\ell}$ at the states $x^{(\ell)} + a_{\ell}(x^{(\ell)})$, after a whole attention update.

At two steps per block the walk asks for $m_{\ell}$ after half an attention update, then for $a_{\ell}$ at a state half a block along, then for $m_{\ell}$ again. None of these inputs occurs in training. Refinement is, for each branch, an evaluation off the states it was fitted on.

In the terms of §2.4: training fixes the block map, in which $f_{\ell}$ and $R_{\ell}$ enter with fixed weights. A change of step count changes the weight of $R_{\ell}$ and leaves that of $f_{\ell}$. Since the loss never saw the two apart, it put no constraint on $R_{\ell}$ alone.

## 2.8 The change of the field from layer to layer

A stack whose layers have separate weights has a second source of distance from a flow: the field changes abruptly from one layer to the next. Sander, Ablin and Peyré bound the distance between a residual network and the flow of the field that interpolates its layers by a constant times the step, and the constant is the size of

$$\partial_{s} f + f' f,$$

the rate of change of the field in depth plus its change along itself (their Proposition 1, [part 6](06_Earlier_Work.md)). The second term is §2.4's. The first is small only if successive layers compute nearly the same field.

The hold rule exposes the first term at a step count that is not a multiple of the layer count. At 12 steps over eight layers each even layer runs a third of a unit into the next layer's interval ([part 1](01_The_Problem_and_the_Notation.md), §1.5). To first order in the size of the fields, with plain explicit steps,

$$W_{12}(x) - W_{8}(x) = \frac{1}{3} \sum_{i=0}^{3} \big( f_{2i}(x) - f_{2i+1}(x) \big).$$

At 16 steps the first-order difference is zero. So the walk at 12 tests, at first order, whether a third of each odd layer can be replaced by the layer before it, and the walk at 16 does not test that at all.

On FF14 the answer is no. From the same input, the next block's step differs from this block's by 1.16 to 1.60 of the step's own length, where two unrelated steps of equal length differ by 1.41 ([Depth_Smoothness_GPT2_vs_Conservative.md](../../transformer/Depth_Smoothness_GPT2_vs_Conservative.md), §6.2). Successive blocks compute fields as different as unrelated ones, which is what separate weights with separate initialisations allow.

## 2.9 The measurements

FF14's best checkpoint at 0.53B tokens, penalties in nats against its trained loss, on the tokens of [part 1](01_The_Problem_and_the_Notation.md), §1.6. The trained perplexity on these tokens is 42.37.

| walk | 12 steps | 16 steps | 24 steps | 32 steps | 48 steps | 64 steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| each block's weights held (the family of §2.2) | 2.124 | 2.728 | 4.369 | 4.719 | 4.938 | 5.031 |
| successive blocks interpolated | 1.822 | 3.827 | 5.373 | 6.216 | 7.236 | 7.845 |

The values from 16 steps on are printed in [Depth_Smoothness_GPT2_vs_Conservative.md](../../transformer/Depth_Smoothness_GPT2_vs_Conservative.md), §6.4. Those at 12 steps are the stored losses of the same run less the trained loss (`depth_smoothness_ff14.json`); that note leaves the 12-step point out of its table because it reshares depth time.

![The whole-stack penalty against the steps per trained layer: FF14 under both walks, SR2-NP-L8 as trained and with each layer on its own flow](../../figures/transformer/ds_refinement.png)

- **The transformer does not refine.** Two steps per block cost 2.73 nats, a perplexity 15 times the trained one.
- **Each block has a flow, and the flows together are no language model.** With a block's weights held, its substeps converge at about first order. The stack of those flows reads 5.03 nats at eight steps per block, a perplexity of 6,487, and is still changing by 0.09 nats from six steps per block to eight.
- **Interpolating the blocks does not help.** That walk is at 7.85 nats and still climbing.
- **The path turns at every block.** The cosine between successive blocks' displacements is 0.12 to 0.35. A path sampled from a smooth flow at this resolution would give values near 1.
- **A fully trained twelve-layer GPT-2 shows the same.** Its walk costs 4.03 nats at two steps per block and settles near 4.56 (§6.6 of the same note).

**At 2.13B tokens.** [FF14-2B](../../../EXPERIMENTS.md#ff14-2b)'s best checkpoint, read the same way on the same tokens (§6.7 of the same note). Its trained perplexity on them is 36.17.

| walk | 12 steps | 16 steps | 24 steps | 32 steps | 48 steps | 64 steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| each block's weights held | 1.729 | 3.116 | 3.973 | 4.346 | 4.492 | 4.555 |
| successive blocks interpolated | 1.513 | 3.573 | 4.240 | 4.429 | 4.622 | 4.681 |

Four times the training tokens leave the picture as it was. Two steps per block cost 3.12 nats. The stack of block flows reads 4.56 nats at eight steps per block, a perplexity of 3,440, and still changes by 0.06 nats from six steps per block to eight. The cosines between successive blocks' displacements are −0.10 to 0.17.

## 2.10 What this establishes and what it does not

It establishes S2 of [part 1](01_The_Problem_and_the_Notation.md), §1.8, for the transformer: a transformer trained at eight layers is a map that is far from the flow of the field read into it, and far from its own finer walks. Nothing in its training asked for anything else.

It does not establish S4. §2.4 and §2.8 say what a transformer would need in order to refine: $R_{\ell}$ small along the directions the loss is sensitive to, and successive fields close enough to stand in for one another over a third of a step. Both are conditions on trained weights, and neither is ruled out by the architecture. Whether training at several step counts produces them, and at what cost in perplexity, is the open measurement ([part 4](04_Training_at_Several_Step_Counts.md), §4.5).
