# Two Kinds of Refinement and What Each Is For

**Status (2026-12-10).** A discussion with the author, recorded. It sets out the two ways the conservative core's trained walk can be refined and what each is good for. It also says which training scheme teaches each and why the variable-step training so far teaches the wrong thing. It is written for a book subsection after the [depth-knob screen](The_Depth_Knob_Screen.md) reports. The evidence is SR2-NP-L8-LN0's readings ([The_Plain_Arm_Readings.md](../layernorm/The_Plain_Arm_Readings.md), §2) against SR2-NP-L8's.

## Contents

1. [The two refinements](#1-the-two-refinements)
2. [What the readings show](#2-what-the-readings-show)
3. [Inside each layer: tracing a token in a frozen field](#3-inside-each-layer-tracing-a-token-in-a-frozen-field)
4. [Over the whole stack: depth as a knob, and tokens that move together](#4-over-the-whole-stack-depth-as-a-knob-and-tokens-that-move-together)
5. [How each is trained](#5-how-each-is-trained)
6. [Where the book stands](#6-where-the-book-stands)

## 1. The two refinements

The trained model walks $L = 8$ layer steps of $\Delta t = 1$ over the depth $T = 8$. Each step computes, from the states of the tokens at its start:

- the context channels $\xi$ of every token, which read the earlier tokens' states;
- the potential $V_\theta$'s low-rank quadratic at the token, whose modes the integrator solves exactly;
- the explicit kick at the rest of the force;
- the LayerNorm projection, at the layers that have one.

A finer walk over the same $T$ can treat these in two ways.

**Refinement inside each layer (the per-layer flow).** Each layer's share of $T$ is integrated with $k$ substeps. The context and the quadratic are taken once at the share's start and held, the kick is re-taken at every substep, and the projection acts once at the share's end. Inside a share the token moves in a fixed field: the other tokens do not move. As $k$ grows the walk converges to the flow of that field, one field per layer. FLOW-C and FLOW-R measure it; the model runs it as `substeps_per_layer`.

**Whole-stack refinement (Gate 3).** The walk takes $N$ full layer steps of $8/N$. Each re-takes everything, so the tokens move together and each step sees the others where they are now. Step $j$ takes the weights of layer $\lfloor 8j/N \rfloor$ (the hold mapping). If this converged, its limit would be a continuous-time system of interacting tokens. Cell 6b-7's Gate 3 measures it; the model runs it as `stack_steps`.

**What "refines" means.** A finer walk can be compared with the trained one in two ways, and they answer different questions.

- **Invariant under refinement.** The finer walk computes the trained walk's function, within a stated tolerance in nats. This is the book's sense (remark 67, *Refinement invariance is a testable precondition*): refining at fixed $T$ leaves the computed function unchanged, and the outputs form a Cauchy sequence in the number of steps. "Refines" and "does not refine", unqualified, mean this, for the kind named.
- **Gains from refinement.** The finer walk predicts better than the trained one. Invariance does not ask for it, and a walk can be invariant and gain nothing: arm KB's walks from 10 to 28 steps are within 0.005 nats of its base model's trained walk, and none is better (§5).

The per-layer flow readings report a third thing beside these: whether the finer walks level off, and how far from the trained walk their limit sits. A limit at the trained walk is invariance.

## 2. What the readings show

On SR2-NP-L8-LN0, without the projection at layers 1 to 7, the two refinements part ways.

- **Inside each layer** the walk converges: 0.111, 0.071 and 0.069 nats from the trained model at 2, 4 and 8 substeps per layer, against SR2-NP-L8's 0.312, 0.202 and 0.200. Layer 0 carries two thirds of the remainder, and layers 1 to 4 are within $10^{-3}$ nats of their flows.
- **Over the whole stack** it does not: 0.528 nats at 12 steps and 0.898 at 16, more than SR2-NP-L8's 0.282 and 0.647, and growing with the step count in both.

So the trained walk is a good discretisation of its per-layer flows. It is not a discretisation of any continuous-time joint motion: refining that motion moves the output away from the trained model. The hold mapping adds a time distortion at step counts that are not multiples of 8 (§5). At 16 steps it has none, and the penalty is still large.

## 3. Inside each layer: tracing a token in a frozen field

Refinement inside each layer gives, for each token and each layer, a trajectory that the trained step approximates and that converges as the step shrinks. The field is fixed, so the trajectory is a property of the trained weights and the context, not of the step size. That supports uses that need a trajectory one can trust to a stated accuracy.

- **An energy ledger.** In a fixed potential with friction, the energy $E = \tfrac{1}{2} m \lVert v \rVert^2 + V$ falls exactly at the rate the friction dissipates. Integrated finely, each layer's account closes to the integration error, so the work each layer does on a token can be booked, layer by layer.
- **Basin commitment.** Run on, the flow ends in one well of the layer's potential. Which well, and how close the token passes to the boundary between two basins, are readable. A token near a boundary is one whose next-token choice the model holds loosely. This is the scale at which [hallucination at the level of semantic structures](../semantic_templates/README.md) can be looked for.
- **Counterfactuals and steering.** Move a token's state, or one context channel, and integrate again in the same field. The response then measures the field, not the step size, and the same edit gives the same answer at any resolution.
- **Templates.** The semantic-template programme matches wells and paths. Paths that converge are a stable object to match against.
- **Compute per token.** The substep count at which a token's path has converged varies from token to token. A model could spend substeps where the path is still moving.

What this does not give:

- **The flow is not the trained model.** On SR2-NP-L8-LN0 it is 0.069 nats away. Readings on the flow describe the flow, and transfer to the model only to that accuracy.
- **The path is piecewise.** There is one field per layer, so the path has a kink at every layer boundary, where the context and the depth code change at once.
- **The other tokens are frozen.** Within a share the context does not move. The path is one token's motion in the field the others set up at the share's start.
- **Convergence is numerical.** The path converges to the flow of the trained field. It is certain in the sense that a finer step does not change it, not in the sense that it is correct about the text.

## 4. Over the whole stack: depth as a knob, and tokens that move together

A walk that refined over the whole stack would make the step count a knob of the trained model:

- fewer steps for cheaper inference, at a known cost;
- more steps for a better prediction, if the walk converges to something better than the trained 8.

Its limit would be a model of tokens moving together in continuous depth, each step seeing every earlier token where it is now. For that, three changes are needed.

1. **The context re-taken at every step.** This is already so in Gate 3.
2. **A depth code that varies continuously with depth.** At present each layer has its own code.
3. **No projection inside the flow.** The projection moves the state at every step it acts, so the walk changes with the number of steps. SR2-NP-L8-LN0 keeps it only at layer 0, at the entry onto the sphere.

Even then, the joint motion of all the tokens is not one conservative system. Each token's force is the gradient of a potential in its own coordinates, given the context. The context reads only earlier tokens, so token $t$ pulls nothing back on the tokens before it. The interactions are one-way and causal. There is no joint energy that the whole sequence conserves or dissipates, only one for each token in the field of its past.

## 5. How each is trained

Neither refinement holds unless the model is trained for it: the trained walk is fitted at one step size.

- **Refinement inside each layer** is taught by the targeted substeps (`LAYER_SUBSTEP_LAYERS`, the model's `layer_substeps`). Each optimizer step draws a substep count, and the listed layers take their step as the per-layer flow at that count ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.5).
- **Whole-stack refinement** has been taught by variable-step training (VS, `VARIABLE_STEP_COUNTS`, the model's `stack_steps`). Each optimizer step draws a step count and walks it with the hold mapping. Four features of VS fit the goal of a knob poorly.
  - **The hold mapping distorts time.** At 12 steps, layers 0, 2, 4 and 6 get two steps each and layers 1, 3, 5 and 7 one, so the even layers run for $4/3$ of their trained time and the odd ones for $2/3$. Below 8 steps, layers are skipped. Training at 12 then teaches robustness to that distortion, not refinement.
  - **The model changes with the step count.** With a projection after every step, a walk of 16 steps projects 16 times. The walks at different counts are different models, not finer and coarser discretisations of one.
  - **Nothing asks the walks to agree.** VS sums the language-model losses at the drawn counts. Each walk is fitted to the data separately, and no term makes the finer walk the reference the coarser one approximates.
  - **No coarse counts.** VS on SR2-NP-L8-2B drew from 8, 12 and 16, so the cheap end of the knob, below 8, was never trained.

The depth-knob screen trains the whole-stack kind with each of these addressed: a depth code interpolated in depth time, layer 0 held as its one trained step, a fine walk as the teacher of coarse ones, and coarse counts below the trained count ([The_Depth_Knob_Screen.md](The_Depth_Knob_Screen.md)). The theory behind it, and what it can and cannot guarantee, is in [depth_knob_theory/](depth_knob_theory/README.md): with the walks' losses split into a divergence and a calibration term, "nothing asks the walks to agree" becomes exact (its part 3, §3.5).

Arm KB, trained so, coarsens gracefully, and finer walks gain nothing. Of the two uses in §4, it has the first at the counts it was trained at, fewer steps at a small cost, and not the second. Over the whole stack it is invariant under refinement from 10 to 28 steps, within 0.005 nats of its base model's trained walk, but walks finer than the trained one are level with it, not better ([The_Depth_Knob_Screen.md](The_Depth_Knob_Screen.md), §5.5).

A reading not yet run would place the two kinds against each other directly: the per-layer flow with the context re-taken at every substep, the field live but the layer's depth code and quadratic held. It would show how much of the gap between §2's two numbers is the moving context alone.

## 6. Where the book stands

Pages are those of the book's build of 2026-12-19.

- **Each kind is defined.**
  - Whole-stack refinement is Gate 3, in the remark "Refinement invariance is a testable precondition" (remark 67, p. 186). There it is the test of whether the layers are samples of one trajectory.
  - The per-layer flow enters the same remark as "a second test" that separates the candidate causes. §9.9's paragraph "Refinement inside each trained layer: the per-layer flow" (p. 122) defines it fully, with its convergence criterion.
- **Each use names its kind.** The book writes "whole-stack refinement" or "refines over the whole stack" for the first kind, and "refinement inside each layer" or "the per-layer flow" for the second. It writes "of either kind" or "of both kinds" where a statement covers both. "Refines" means invariant, as in remark 67, and a comparison between models is stated as a penalty.
- **The two meanings.** §9.9's paragraph "Two kinds of refinement, and a depth knob" (p. 131) sets the pair side by side, as §1 does here.
  - The per-layer flow is each token's trajectory in a field the other tokens have fixed. An energy account kept layer by layer, the well a trajectory ends in and the response to an edited state all read that trajectory (§3).
  - Gate 3 is the refinement that would make the step count a knob (§4).
- **Training.** Variable-step training and the hold walk's unequal shares of time at 12 steps are in §9.9 (pp. 126–127). The depth knob's training and arm KB's results are in the paragraph on p. 131, which states its design:
  - layers without a projection, so that a walk is the same model at every step count;
  - a depth code interpolated in depth time;
  - a fine walk that the coarse walks learn to approximate;
  - coarse counts below the trained one.
- **The causes of the whole stack's failure.** Remark 67 lists the per-step operations: the post-step LayerNorm, the register-salience decay, the selection of the top $k$ pair sources of $V_\phi$, and the context channels and the quadratic of $V_\theta$, taken afresh at every step. The apportionment follows on p. 187, matching [The_Plain_Arm_Readings.md](../layernorm/The_Plain_Arm_Readings.md), §3.
  - On SR2-NP-L8-LN0, holding layer 0's projection lowers the penalty at 16 steps from 0.898 nats to 0.326.
  - The rest comes from the context and the quadratic, which have to be held together.
