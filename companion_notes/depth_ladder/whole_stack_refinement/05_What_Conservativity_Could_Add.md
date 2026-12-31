# 5. What Conservativity Could Add

**What this part holds.** The conservative design separated into three layers of structure, the measured properties sorted by the layer each rests on, what a potential gives that the other two layers do not, what it does not give, and where its value would show if it is there. Notation as in [part 1](01_The_Problem_and_the_Notation.md). Back to the [index](README.md).

## 5.1 Three layers of structure

The conservative layer step differs from a transformer block in three ways that can be had separately.

- **(A) An equation of motion comes first.** The model is defined as the step of a system in depth time. The step length is an argument of the step, and one landscape, the wells of the potential, serves every depth; a layer's own parameters are a depth code.
- **(B) The step is a symmetric splitting of a second-order system.** The state is a position and a velocity, the force depends on the position, every sub-step is an exact flow, and the linear part of the field is integrated exactly.
- **(C) The force is the gradient of a scalar potential,** in the token's own position with its context held.

Only (C) is conservativity. A model can have (A) and (B) with a force that is not a gradient: the same step would run. A model can have (C) without (B): the first-order conservative models of the ladder do. And a transformer can be given parts of (A) and (B): weights shared across depth, a step length, a symmetric step.

```mermaid
flowchart LR
    A["Layer A<br>equation of motion first<br>explicit step length<br>one landscape for all depths"]
    B["Layer B<br>symmetric splitting<br>position and velocity<br>linear part integrated exactly"]
    C["Layer C<br>the force is the gradient<br>of a scalar potential"]
    P1["a step length exists<br>without a choice"]
    P2["successive layers compute<br>nearby fields"]
    P3["every substep is a flow<br>the step is invertible at any length"]
    P4["second order inside a layer"]
    P5["the stiff part costs nothing to refine"]
    P6["real modes in closed form<br>stable at any step length"]
    P7["an energy that falls<br>and an exact balance for the context"]
    P8["a coarse step follows<br>a nearby potential"]

    A --> P1
    A --> P2
    B --> P3
    B --> P4
    B --> P5
    C --> P6
    C --> P7
    C --> P8
    P6 -.->|keeps simple| P5
```

| measured on SR2-NP-L8 against FF14, 0.53B tokens | value | rests on |
| --- | --- | --- |
| change of the layer map from one layer to the next, median | 0.30 against 1.26 | A |
| fitted order of a layer's substeps | 2.0 to 3.0 against 0.7 to 1.4 | B |
| trained step's distance from its layer's flow, median | 0.092 against 0.373 | B, and the trained weights |
| the stack of the layers' flows | 0.20 nats against 5.03 at 0.53B tokens; 1.42 against 4.56 at 2.13B | A and B together |
| the whole stack at 16 steps, trained at one count | 0.65 nats against 2.73 at 0.53B tokens; 0.97 against 3.12 at 2.13B | A and B together |

No row rests on (C) alone, and no measurement taken so far isolates (C). The ladder holds one piece of evidence that (B) matters with (C) held fixed. Of the two-layer conservative models read with each layer on its own flow, the second-order ones settle as the substeps get finer and their first-order twins do not, within the substeps tried ([Convergence_Orders_With_the_Wells_Live.md](../Convergence_Orders_With_the_Wells_Live.md)). Both are conservative. The order of the step separates them.

## 5.2 What a potential gives

### A symmetric curvature

The derivative of a gradient force is minus the matrix of second derivatives of the potential, which is symmetric. In this model the part of the field that the step integrates exactly is built from the wells' own precision factors with their activations held: a symmetric, positive semi-definite matrix of rank at most 32 ([route3_design/01_Definitions.md](../../productization/route3_design/01_Definitions.md), §1.2). Three things follow.

**Its modes are real and orthogonal.** In the basis of its eigenvectors the linear part separates into independent damped oscillators, one per mode:

$$\ddot{z} + \gamma \dot{z} + \omega^{2} z = \alpha,$$

each with a solution in closed form ([route3_design/01_Definitions.md](../../productization/route3_design/01_Definitions.md), §1.4).

**The exact step cannot blow up.** A damped oscillator's energy does not grow, so the sub-step is stable at every step length and every stiffness. An explicit step of a linear field with rate $\lambda$ is stable only while $1 + \tau \lambda$ stays inside the unit circle.

**A general linear force has neither property.** With a stiffness matrix that is not symmetric, the exact flow still exists, as a matrix exponential, but its modes can rotate and grow, and no energy bounds them.

For refinement this means that the directions of largest curvature, the ones that dominate a residual step's refinement vector, are both exact, which is (B), and bounded, which is (C).

### An energy

With its context held a token has the energy $E$ of [part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.4, and along the layer's flow $E$ can only fall. So $E$ is a Lyapunov function of that flow.

**The flow cannot run away.** It stays in the region where the potential is below the starting energy. For a potential that is bounded below and keeps the token in a bounded region, the held-field flow exists for all time, its velocity dies away, and it approaches the set of points where the force vanishes. The limit of a layer's finer walks is thus a well-behaved object, with a readable end: the well a token would settle in.

**Refinement gets a check that does not depend on the step count.** The balance of §3.4 holds exactly on the flow. A walk's residual in it,

$$\epsilon_{E} = E_{\text{end}} - E_{\text{start}} + \int m \gamma \lVert v \rVert^{2} ds - \int \Big\langle \frac{\partial V_{\theta}}{\partial \xi}, \dot{\xi} \Big\rangle ds,$$

measures, per token and per layer, how far that walk is from the system it discretises, in one scalar with a physical meaning. A transformer has no counterpart: the only measure of its distance from a finer walk is the distance itself.

**The coupling that breaks refinement is the same one the balance books.** The leading defect of the whole-stack walk is the force's change through the moving context ([part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.5), and the balance's last term is the work of that same motion. The potential gives the defect's cause a scalar reading.

This residual has not been read on a trained model. [Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md), §3, lists the energy account among the uses of the per-layer flow.

### A coarse step that is the fine flow of another potential

Take the simplest conservative step, one explicit step down a potential, $x - \tau \nabla V(x)$. Expand the flow of the modified potential

$$\tilde{V} = V + \frac{\tau}{4} \lVert \nabla V \rVert^{2}$$

over a time $\tau$, using that the gradient of $\lVert \nabla V \rVert^{2}$ is twice the matrix of second derivatives applied to $\nabla V$:

$$x - \tau \nabla \tilde{V} + \frac{\tau^{2}}{2} \nabla^{2} V \nabla V + O(\tau^{3}) = x - \tau \nabla V - \frac{\tau^{2}}{2} \nabla^{2} V \nabla V + \frac{\tau^{2}}{2} \nabla^{2} V \nabla V + O(\tau^{3}) = x - \tau \nabla V + O(\tau^{3}).$$

So the explicit step agrees with the flow of $V$ to second order and with the flow of $\tilde{V}$ to third.

![Computed on a toy: on the left a double-well potential and its modified potential at two step lengths; on the right the distance of one explicit step from the flow of the potential and from the flow of the modified potential, against the step length](../../figures/whole_stack_refinement/wsr_modified_potential.png)

On the toy the two distances fall with orders 1.9 and 2.9 where the step is small (check 4 gives 1.97 and 2.97 in two dimensions).

- **The coarse step of a gradient system is, to the next order, a gradient system.** It has a landscape, a different one. The gradient of $\tilde{V}$ is $\nabla V$ multiplied by a matrix, so the rest points of $V$ are rest points of $\tilde{V}$: the wells stay where they are, and their shapes change.
- **For a field that is not a gradient this fails.** The modified field of an explicit step is $f - \tfrac{\tau}{2} f' f$, and when $f$ has no potential its modified field has none either (check 4b). There is a corrected field and nothing to read it as.
- **The reach of the statement is limited.** It is shown here for a first-order explicit step. For symmetric second-order steps of frictionless systems the corresponding result is in the textbooks: such a step follows a modified energy (Hairer, Lubich and Wanner, *Geometric Numerical Integration*, chapter IX). For the model's step, with friction and a projection, it has not been worked out here, and the trained step is outside the range where the orders are ordered.

What it would add is a reading. The 0.20 nats between the trained SR2-NP-L8 and the stack of its layers' flows would be the distance between two landscapes, the one the weights write down and the one a step of length 1 follows. That is a hypothesis. Nothing here tests it.

## 5.3 What a potential does not give

- **It does not make a model refine.** Trained at one step count, the conservative core pays 0.65 nats at 16 steps and 2.78 at 64.
- **It does not hold a model on its flows.** With four times the training, SR2-NP-L8-2B is 1.4 nats from the stack of its layers' flows, where SR2-NP-L8 was 0.20.
- **The whole stack's penalty comes from outside the potential's flow.** It comes from the context that is read once per step and from the projection ([part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.5 and §3.6).
- **It is not sufficient for a convergent per-layer flow.** The first-order conservative models' did not settle (§5.1).
- **It holds per token.** There is no energy of the sequence, because tokens act on later tokens and not back ([part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.4).
- **Its theorems are for small steps.** The trained step has modes with $\omega \Delta t$ up to 4 and a remainder that changes by its own size within a step.
- **A step count that can be lowered at inference is not special to it.** Transformers trained to drop layers or to exit early run at fewer layers for a small loss, and the depth knob was for that reason not claimed as an advantage of the design ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §5.5).
- **Every number is one seed.**

## 5.4 Where its value would show

If the potential adds something to refinement beyond what (A) and (B) give, these readings would show it. None has been taken.

- **The energy residual as a predictor.** If the tokens with a large residual $\epsilon_{E}$ are the tokens whose loss moves under refinement, the energy works as a diagnostic that has no counterpart in a transformer. It can be read on existing checkpoints.
- **A twin whose force is not a gradient.** The same step, the same training at several step counts, and a force with a part that no potential produces. If the twin refines as well and as cheaply, (C) is not what carries the result.
- **A transformer with a symmetric step.** Lu et al.'s second-order arrangement of the block, trained at several step counts, would say how much of the margin (B) explains on the transformer's side.
- **The plain transformer trained at several step counts.** If FF14-VS refines as cheaply as the conservative core, none of (A), (B) and (C) is needed for invariance of the loss, and what the conservative core adds has to be shown on the states ([part 4](04_Training_at_Several_Step_Counts.md), §4.4).

Only the last is designed and has calls ([Variable_Step_Transformer_Contrast.md](../Variable_Step_Transformer_Contrast.md)).
