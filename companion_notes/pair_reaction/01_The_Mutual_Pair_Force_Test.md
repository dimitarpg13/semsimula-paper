# The Mutual Pair Force Test: Does the Reaction on Earlier Tokens Matter?

**What this is.** The design of a CPU test. The trained models apply the pair force one way: a token feels the earlier tokens, and the earlier tokens feel nothing back. The pair force of the semantic simulation framework is mutual: both tokens of a pair feel it, equal and opposite. The test trains one small model under both laws, on the same data from the same starting weights, and measures what the reaction is worth for next-token prediction. It also builds the form in which Newton's third law holds exactly, and checks what that form gives at the level of structures.

**Status 2026-12-31: harness built and checked; arm names confirmed; calls proposed, not yet confirmed; no scored run has been made.** All 37 checks of §7 pass. The only training so far is timing runs of 8 to 12 steps, from which no outcome is read.

The analysis of §3 is given in full, with proofs, a further force law that lies between the one-way and the mutual one (the two-sided law), the energy balance, and the later stages of the programme, in the [technical report](tech_report/README.md).

## Contents

- [1. The question](#1-the-question)
- [2. Definitions](#2-definitions)
- [3. Analysis](#3-analysis)
- [4. The arms](#4-the-arms)
- [5. The two tasks](#5-the-two-tasks)
- [6. Method](#6-method)
- [7. Checks of the harness](#7-checks-of-the-harness)
- [8. Calls](#8-calls)
- [9. What each outcome would mean](#9-what-each-outcome-would-mean)
- [10. Limits](#10-limits)
- [11. Cost and order](#11-cost-and-order)
- [12. Files](#12-files)

## 1. The question

In every trained model of this repository the pair force is the causal reduction of the book's §20.4: the earlier tokens of a pair are held as fixed sources, and the later token alone is pushed. Measured against a twin trained without it, under the exact flow that every current model uses, that force has been worth little: 0.003 nats in SR2 against SR2-NP at 0.53B tokens, and −0.006 nats, a small loss, in the first-order model with wells ([Pair_Force_in_the_First_Order_Step.md](../depth_ladder/Pair_Force_in_the_First_Order_Step.md)). Under the split step it is worth 0.056 nats (F3.1 against VF0), and there a fixed landscape in the token's own state reproduces nearly all of what the trained model routes through it; §1.7 of the [technical report](tech_report/01_Setting_and_Definitions.md) sets the record out by step.

Two readings of that record are possible:

- **The force is redundant.** The content-addressed context channels already read the earlier tokens by content, and the pair force, with its restricted form, adds little beside them. [04_Content_Routes_Compared.md](../pair_force_without_content/04_Content_Routes_Compared.md) orders the routes to earlier tokens by measured value and puts the pair force last.
- **The force is incomplete.** The models apply half of it. With the reaction restored, earlier tokens would move in response to later ones, and the force might carry something the one-way half cannot.

No run has told the two apart, because no model has been trained with the reaction. This test trains one.

A second question does not depend on prediction. A force between structures, sets of tokens taken as wholes, is the sum of the pair forces between their tokens. Whether that sum is a well-defined interaction depends on the same choice of law (§3.5).

## 2. Definitions

**States and steps.** A sequence of tokens $x_1, \dots, x_T$ is carried by states $h_1, \dots, h_T$ of width $d$. A layer is one step of a damped second-order integrator: with $F_t$ the force on token $t$, $m$ the mass, $\gamma$ the damping and $\Delta$ the step,

$$
h_t^{+} = h_t + \frac{h_t - h_t^{-}}{1 + \gamma \Delta} + \frac{\Delta^{2}}{m (1 + \gamma \Delta)} F_t ,
$$

followed by a LayerNorm projection. Here $h_t^{-}$ is the state one layer earlier and $h_t^{+}$ the state one layer later.

**The single-particle force.** Every token feels minus the gradient, in its own state, of a learned scalar $V_\theta(\xi_t, h_t)$. The context $\xi_t$ is the mean of the states $h_1, \dots, h_t$, held fixed while the gradient is taken.

**The pair potential.** A pair of tokens $s \lt t$ has the energy

$$
w_{ts} = V_\phi(h_t, h_s) = - C \frac{\Theta(\theta_t, \theta_s) \Phi(l_t - l_s)}{\sqrt{\lVert h_t - h_s \rVert^{2} + \varepsilon^{2}}} .
$$

The later token stands in the first slot and the earlier one in the second. The type vectors $l = W_l h$ and the value vectors $\theta = W_\theta h$ are linear reads of the state. $\Phi$ is a Gaussian gate on the distance between the two type vectors. $\Theta$ is the hyperbolic tangent of a small network that reads $\theta_t$, $\theta_s$ and their difference. This is the structural pair potential of `notebooks/conservative_arch/parf/model_parf.py`, unchanged.

**Action and reaction.** Write $\partial_1$ and $\partial_2$ for the gradient of $V_\phi$ in its first and in its second slot. The pair $(t, s)$ gives two forces:

- the **action** on the later token, $- \partial_1 w_{ts}$;
- the **reaction** on the earlier token, $- \partial_2 w_{ts}$.

**The one-way law.** Each token feels the actions of the pairs in which it is the later token, and no reaction:

$$
F_t^{\text{one-way}} = - \sum_{s \lt t} \partial_1 w_{ts} .
$$

This is the causal reduction, the law of every trained model.

**The mutual law.** The tokens of a prefix $x_1, \dots, x_p$ share one pair energy,

$$
E_p(h_1, \dots, h_p) = \sum_{s \lt t \le p} w_{ts} ,
$$

and every token feels minus its gradient:

$$
F_i^{\text{mutual}} = - \nabla_{h_i} E_p = - \sum_{s \lt i} \partial_1 w_{is} - \sum_{i \lt t \le p} \partial_2 w_{ti} .
$$

The first sum is the one-way force. The second is the reaction of every later token of the prefix. The mutual law has no parameter of its own: the reaction is fixed by the potential.

**Difference-only potential.** $V_\phi$ is difference-only when it depends on its two arguments through $h_t - h_s$ alone.

**Prefix system.** The system of tokens $x_1, \dots, x_p$ alone, carried through all layers. To settle a prefix is to run that system.

**Structure.** A set $A$ of tokens of a prefix. The force of a structure $B$ on a structure $A$ is the sum of the pair forces that tokens of $B$ exert on tokens of $A$. The semantic simulation framework calls a force between structures that arises this way a SARF.

## 3. Analysis

### 3.1 A mutual force cannot be read from one pass

A model is trained on every position of a sequence at once: the state of token $p$ at the last layer predicts token $p + 1$. Under the one-way law that state depends on tokens $1$ to $p$ only, so one pass over the sequence gives every prediction.

Under the mutual law the state of token $p$ depends, after the first step, on every token that pushed back on it, token $p + 1$ included. Read from a pass over the whole sequence, the prediction of token $p + 1$ would have seen token $p + 1$.

The reaction is causal in one arrangement only: the prediction after token $p$ is read from the prefix system of tokens $1$ to $p$, in which no later token exists. Every prediction then has its own system. Nothing computed for one prefix can be kept for the next, because the new token moves every earlier state.

### 3.2 The cost

One layer of a one-way pass over $T$ tokens evaluates $T (T - 1) / 2$ pairs. The mutual law settles the $T$ prefixes apart:

$$
\sum_{p = 1}^{T} \frac{p (p - 1)}{2} = \frac{(T - 1) T (T + 1)}{6} .
$$

The ratio is $(T + 1) / 3$: 11 at 32 tokens, 342 at 1,024. In decoding, a one-way model adds $p - 1$ pairs per layer for token $p$ and keeps its earlier states; a mutual model settles the whole prefix again.

The mutual law is therefore a particle simulation of each prefix, affordable at short context only. That is why this test runs at about 32 tokens.

### 3.3 Where the reaction enters a prediction

In the system of prefix $p$ the last token has no later token, so it feels no reaction. Its prediction differs from the one-way prediction only because the earlier states differ.

At the first step every state is an embedding under both laws, so the force on the last token is the same, and so is its state after one layer. The earlier states differ after that step, and the last token reads them from the second step on. Two consequences, both checked (§7, K8):

- with one layer the two laws give the same prediction at every position;
- with more layers they agree at the first position, a prefix of one token, and nowhere else.

The reaction is an indirect effect on prediction. It changes what the reader finds, not how it reads.

### 3.4 Newton's third law needs a difference-only potential

The two forces of a pair sum to $- (\partial_1 + \partial_2) w_{ts}$. They are equal and opposite at all states exactly when $(\partial_1 + \partial_2) V_\phi = 0$ everywhere, that is, when $V_\phi$ is difference-only.

The potential as built is not. The gate $\Phi$ and the distance read the difference of the two states, but $\Theta$ reads the two value vectors one by one. Under the mutual law its two forces are action and reaction of one energy, yet not opposite: in the random model of the checks the pair forces of a prefix sum to 0.80 of the sum of their magnitudes. The figure depends on the draw of the weights: over five random models it runs from 0.01 to 0.92, with mean 0.45 (technical report, part 3).

The first layer of the network inside $\Theta$ has three weight blocks, one for $\theta_t$, one for $\theta_s$ and one for $\theta_t - \theta_s$. Holding the first two at zero leaves a function of the difference. The potential is then difference-only, and the mutual law satisfies the third law exactly: the two forces of every pair cancel, and the pair forces of a prefix sum to zero (K10).

The test carries both potentials. The potential as built gives the cleanest contrast of the two laws, since the trained models use it. The difference-only potential is the form in which the mutual force is the symmetric pair force of the framework.

### 3.5 Forces between structures

Let a prefix be split into structures. The total pair force on a structure $A$ is

$$
F_A = \sum_{i \in A} F_i = F_{A \leftarrow A} + \sum_{B \ne A} F_{A \leftarrow B} ,
$$

the forces among its own tokens plus the forces from every other structure.

**Under the mutual law with a difference-only potential:**

- the forces inside a structure cancel pair by pair, so $F_{A \leftarrow A} = 0$: a structure does not push on itself, and its motion as a whole is driven from outside;
- $F_{A \leftarrow B} = - F_{B \leftarrow A}$: the force between two structures is one interaction, felt by both.

A force between structures is then accounted for as forces between particles are, and the total momentum of the tokens is unchanged by the pair forces.

**Under the one-way law neither holds.** The forces inside a structure are the actions on its later tokens with nothing to cancel them, so the structure pushes on itself. $F_{A \leftarrow B}$ counts the pairs whose later token lies in $A$, and $F_{B \leftarrow A}$ the pairs whose later token lies in $B$: two unrelated sums. On random weights the internal forces sum to 0.60 to 0.75 of their magnitudes, and the two structure forces are out of balance by 0.86 to 0.99 (K12).

The reduction was made for prediction, where it is exact for the token being pushed. For a simulation that follows structures as bodies, the mutual law is the one that keeps the books. The accounting concerns the pair forces; the single-particle force, the damping and the LayerNorm projection act on each token by itself under either law.

### 3.6 What the reaction could add to prediction

Under the mutual law an earlier token's state is revised by what follows it, within the prefix. In a bracket string, a closing bracket can push on the bracket it closes, so that a later reader finds that bracket marked. Under the one-way law the state of an opening bracket never records that it was closed; the reader must work it out.

Transformers have been trained the same way. ENTP (Ewer, Chae, Zeng, Kim and Lee, 2024) runs an encoder without a causal mask on every prefix. It reports that small decoders fail on a counting task the encoder learns, and that on OpenWebText the encoder "slightly outperforms" the decoder: a lowest validation loss of 4.650 against 4.705, one value per model. The cost is cubic in the sequence length, as in §3.2.

An encoder is not the mutual law. Each of its tokens reads all the others, and no read has a reaction: what token $s$ receives from token $t$ is its own read of $t$, not the gradient of the energy of $t$'s read. The technical report calls this the two-sided law (part 2). ENTP is therefore evidence that revision by later tokens helps, and says nothing about the reaction itself.

That result is for attention, which reads by content. The pair force here is a radial force with a type gate. Whether its reaction is worth as much is what the test measures.

### 3.7 The mutual pair force and attention

Attention writes to token $t$ a weighted sum of mapped earlier states, $\sum_s a_{ts} V h_s$, with weights $a_{ts}$ that are a softmax over $s$ of $\beta \langle Q h_t, K h_s \rangle$. Take a pair potential with the same kernel,

$$
w_{ts} = - \frac{1}{\beta} e^{\beta \langle Q h_t, K h_s \rangle} .
$$

Its action on the later token is

$$
F_{t \leftarrow s} = - \partial_1 w_{ts} = e^{\beta \langle Q h_t, K h_s \rangle} Q^{\top} K h_s ,
$$

which summed over $s$ is attention's write with two changes: the weights are not normalised, and the value map is $Q^{\top} K$ instead of a free matrix.

For the mutual law the correspondence is a known result. Geshkovski, Letrouit, Polyanskiy and Rigollet (2023) study self-attention as a system of interacting particles in which every token interacts with every other. With the value map tied as above and $Q^{\top} K$ symmetric, the dynamics without the softmax's normalisation is the gradient flow of a pair energy, the sum over all pairs of the same exponential kernel. Softmax self-attention is a gradient flow of that same energy in a metric rescaled token by token by the normalising sum. Their main observation is that the tokens cluster.

So a mutual pair force with that kernel is an attention, of a particular kind. It differs from the attention of a language model in three ways.

- **Direction.** A decoder's attention is one-way: the token attended to is not moved. In the terms of §2 it is an action without a reaction, the causal reduction. An encoder run on every prefix (§3.6) removes the direction by letting every token read every other, with no reaction to any read. That is the two-sided law; it coincides with the mutual law only when the pair energy is symmetric in its two tokens, as in the result above (technical report, part 5).
- **A tied write.** What a force from a pair energy writes is fixed by what it matches. Attention's value map is free, so it can match on one feature and copy another.
- **The third law.** A kernel of a dot product is not difference-only. A difference-only kernel reads only how the two tokens differ. One that is radial in a learned metric, such as a Gaussian of $W (h_t - h_s)$, gives a force along the line between the two tokens in that metric: the query and key maps are equal, and the write is a displacement toward the source or away from it. Such a force draws tokens into clusters or holds them apart. It can bind tokens into structures. It cannot read a feature of the source alone and place it in the reader, which is what a free value map does.

Two properties are therefore separate. What makes a pair force useful as a read is its kernel: weights that select by content and compete, and a learned write. The one-way law already admits such a kernel; the exchange field is one, and over moving-average channels it settles at 58.78 against 58.51 for SR2-NP, where the structural pair force settles at 75.54 ([09_SR2_NP_NC_XF_Results.md](../pair_force_without_content/09_SR2_NP_NC_XF_Results.md), [06_SR2_NC_Results.md](../pair_force_without_content/06_SR2_NC_Results.md)). What the mutual law adds is something else: the revision of earlier tokens by later ones, and the accounting of §3.5.

The arms of this test carry the structural kernel under both laws. Arms with the exponential kernel of this section under both laws would test it directly; they are not in the design as proposed.

## 4. The arms

One model class and one set of parameters. A seed gives every arm the same starting weights (K11).

| arm | pair force | pair potential | how a prediction is formed |
| --- | --- | --- | --- |
| PR-NP | none | none | one pass over the sequence |
| PR-OW | one-way | as built | one pass over the sequence |
| PR-MU | mutual | as built | each prefix settled apart |
| PR-OW-D | one-way | difference-only | one pass over the sequence |
| PR-MU-D | mutual, third law exact | difference-only | each prefix settled apart |

**What is the same in every arm.**

- **Trained context and trained sources.** The loss gradient reaches the earlier states through the context mean and through the source slot of the pair potential, while each force is taken at fixed context and, in the one-way arms, at fixed sources. The large models train this way. PARFLM as shipped cuts both paths, and the Gen 1 Dyck test found that a cut context path limits the small models ([How_a_Detached_Context_Starves_the_Gen1_SPLM.md](../expressivity/How_a_Detached_Context_Starves_the_Gen1_SPLM.md)). With both paths open in every arm, PR-MU differs from PR-OW in the force alone.
- **A learned scale on each layer's pair energy,** started at 0.049, as in the large models. Without it the pair force of the first layer, where the states are raw embeddings a short distance apart, starts fifty to seventy times the single-particle force.
- **Sizes.** Width 64; $V_\theta$ with two hidden layers of 256; type vector 8, value vector 4, hidden widths 16 in the pair potential; learned mass and damping; tied embeddings.

**How the laws are told apart in code.** The step evaluates the potentials on a copy $a$ of the states and takes the gradient in $a$. What enters through another node of the graph is held fixed by that gradient and still carries the loss gradient. The source slot receives the states themselves in the one-way arms and the copy $a$ in the mutual arms (`model_pair_reaction.py`, `_layer_step`).

## 5. The two tasks

### 5.1 Dyck-2 at short length

Strings over two bracket pairs, 8 to 30 brackets, nesting depth up to 12, from the generator of `notebooks/conservative_arch/parf/dyck_data.py` with the settings of [The_Dyck_Test_of_the_Gen1_SPLM.md](../expressivity/The_Dyck_Test_of_the_Gen1_SPLM.md) except the length (64 there). The length is cut because the cost of the mutual arms grows with its cube.

- 50,000 training strings, 2,000 for validation, 2,000 for an iid test, and a deep test of 2,000 strings whose depth reaches 5 to 12.
- **Measure: top accuracy at memory positions,** as defined in that note: at a closing bracket that leaves the stack non-empty, the closing bracket the model prefers is the one that closes the top of the stack. The deep test has 18,738 such positions. A predictor that sees only how many brackets of each kind came before reaches 0.774 on them.
- Eight layers, 102,557 parameters.

This task favours the reaction by construction (§3.6). A null result here would be informative for that reason.

### 5.2 TinyStories at 32 tokens

Windows of 32 GPT-2 tokens from the 5,000,000-token training cache of `notebooks/conservative_arch/data_module.py`.

- **Measure: mean cross-entropy on 2,048 fixed validation windows,** 65,536 predictions, the same windows for every run.
- Four layers, 3,318,617 parameters, of which 3,216,448 are the embedding table.

## 6. Method

**Training.** AdamW with weight decay 0.01; 200 warm-up steps, then cosine decay to a tenth of the peak rate; gradient clipping at 1.0; 4,000 steps.

**A step.** 64 sequences are drawn, and in each, 4 target positions at random among the valid ones. The loss is the mean cross-entropy at those 256 positions. A seed fixes the sequences and the positions, so every arm of a seed trains on the same pairs of sequence and position. The one-way arms read the positions from one pass; the mutual arms settle one prefix for each.

Sampling positions is what makes the mutual arms affordable: their cost per step grows with the number of prefixes settled. At equal sizes and threads, a step of PR-MU on Dyck took 8.2 s with every position scored and 2.0 s with four positions per string. The price, paid by every arm alike, is a fifth of the targets per step.

**Learning rate.** For each arm, three peak rates are tried for 1,000 steps on seed 0: 1e-3, 3e-3 and 1e-2 on Dyck; 3e-4, 1e-3 and 3e-3 on TinyStories. The rate with the lowest validation loss is kept. The test sets are not read. If any arm keeps the highest rate of its grid, one more rate, three times higher, is run for every arm, and the pick is made again.

**Main runs.** Seeds 0, 1 and 2 for every arm at its kept rate.

**Evaluation.** The one-way arms are scored from one pass. The mutual arms are scored with every prefix settled apart: each prediction comes from a system that holds no later token.

**Scoring a difference.** Two arms of a seed share starting weights, sequences and positions, so differences are taken seed by seed. A call is scored on the mean of the three paired differences. The standard error, the standard deviation of the three differences divided by $\sqrt{3}$, is reported beside it. If the mean lies within two standard errors of the call's threshold, the call is reported as unresolved and two more seeds are run.

**Force report.** At the end of each main run, on eight held-out sequences and per layer: the mean norm of the single-particle force, of the action and of the reaction, and the momentum imbalance, the norm of the sum of a row's pair forces over the sum of their norms. For the one-way arms the reaction reported is the force the sources would feel; the model does not apply it.

## 7. Checks of the harness

`checks.py` runs on random weights in double precision. All 37 lines pass.

| check | what it establishes | measured |
| --- | --- | --- |
| K1 | the one-way law with sources and context detached is PARFLM as shipped | logits differ by 0; loss gradients by 4e-16 |
| K2 | opening the source path or the context path changes no forward value | logits differ by 0 |
| K3 | both paths carry gradient | the loss gradient changes by 0.39 and by 4.8e-4 |
| K4 | for the one-way laws, settling each prefix apart returns the whole-sequence pass | logits within 7e-15; gradients within 5e-14 |
| K5 | the mutual force is action plus reaction, and the step uses it | within 7e-17; the step within 9e-16 |
| K6 | the mutual pair force is minus the gradient of the joint pair energy | finite difference and gradient agree to 8 digits |
| K7 | per-prefix causality: changing later tokens changes no earlier prediction; a whole-sequence pass of the mutual law leaks | change of exactly 0 in every arm; the leak is 0.24 |
| K8 | the reaction reaches predictions from the second layer on | one layer: difference 0; three layers: 0 at the first position, 0.014 to 0.21 after |
| K9 | length buckets, row caps, dropped rows and scoring the sampled positions only change nothing | within 8e-15 |
| K10 | difference-only potential: the forces of a pair are equal and opposite, and stay so in training | pair sum 7e-18; prefix sum 5e-17; as built 0.80 |
| K11 | a seed gives every arm the same starting weights | difference 0 |
| K12 | structures: no self-push and opposite structure forces under the mutual difference-only law; neither under the one-way law | mutual 8e-17 and 2e-16; one-way 0.60 to 0.75 and 0.86 to 0.99 |

## 8. Calls

Proposed on 2026-12-31, before any scored run. They await the author's confirmation.

Dyck calls read the top accuracy at memory positions of the deep test; TinyStories calls read the validation loss in nats. Both are means over three seeds.

| call | statement | probability |
| --- | --- | --- |
| PR1 | on Dyck, the one-way pair force helps: PR-OW is at least 0.02 above PR-NP | 50% |
| PR2 | on Dyck, the reaction helps: PR-MU is at least 0.02 above PR-OW | 35% |
| PR3 | on Dyck, the reaction helps with the third law exact: PR-MU-D is at least 0.02 above PR-OW-D | 30% |
| PR4 | on TinyStories, the reaction helps: PR-MU is at least 0.02 nats below PR-OW | 25% |
| PR5 | on TinyStories, the reaction does no harm: PR-MU is at most 0.02 nats above PR-OW | 80% |
| PR6 | on TinyStories, the pair force matters once it is mutual: the gain of PR-MU over PR-NP is at least 0.04 nats and at least twice the gain of PR-OW over PR-NP | 12% |
| PR7 | on TinyStories, the exact third law costs little: PR-MU-D is at most 0.03 nats above PR-MU | 65% |

**Reasons.**

- **PR1.** The pair force is the only read of single earlier tokens this small model has; its context is one uniform mean. But the force is radial, and to name the top of the stack the reader needs the type of one earlier bracket. Even odds.
- **PR2, PR3.** The task favours the reaction (§3.6), and the encoder of §3.6 wins on a counting task. Against that, the reaction is the same restricted force, it acts on the reader only through other tokens, and a coupled system is harder to train. The difference-only form is more restricted still.
- **PR4, PR5.** For attention the same change was worth about 0.05 nats at a longer context. Here the context is 32 tokens and the force is weaker than attention, so a gain of 0.02 is the less likely outcome, and harm beyond 0.02 less likely again.
- **PR6.** This is the reading "the force is incomplete" of §1 in its strong form. The record of the large models points to redundancy.
- **PR7.** If the pair force is worth little on this task under either law, restricting its potential costs little.

## 9. What each outcome would mean

- **PR2, PR3 and PR4 miss; PR5 hits.** The reaction does not turn the pair force into a useful read at this scale. The reading "redundant" of §1 stands with one more piece of support, and the conservative core's omission of the pair force loses its last open objection. The mutual law keeps its place as the law of particle-level simulation (§3.5), which does not rest on prediction.
- **PR2 or PR3 hits, PR4 misses.** The reaction helps where earlier tokens must be revised by later ones, and not on language at 32 tokens. A second synthetic task would tell whether that is general.
- **PR4 or PR6 hits.** The reaction is worth something for language. The next step is the same switch beside content-addressed channels, in a small model of the Gen 3 class, to learn whether the gain survives a strong context read; then a short-context run on a GPU.
- **PR5 misses.** The coupled system trains worse. The force report and the training curves would say whether that is optimisation or the force itself.
- **PR7** bears on simulation, whatever the others show: it says what the exact third law costs a model that must also predict.

## 10. Limits

- **Small and short.** Width 64, about 32 tokens, 4,000 steps with 256 targets each. A null result does not exclude a gain at long context, which the cost puts out of reach.
- **A weak context.** One uniform mean. This favours the pair force under either law. A gain here would still have to be shown beside content-addressed channels.
- **One pair potential,** the structural form, without routing. The large models add a top-16 router, more heads and a value-transport term.
- **The mutual arms are trained and scored on prefix systems.** They cannot keep states between tokens, so no gain measured here carries to a model that decodes with cached states.
- **Learning rates are picked on seed 0** from a grid of three.
- **Timing runs were seen before the calls were written:** 8 to 12 steps per arm, with a training loss printed. At step 10 the loss of PR-MU and of PR-OW on Dyck agreed to four decimals, as they must near the start, where the pair force is close to zero.

## 11. Cost and order

On one thread a step takes about 0.5 s for PR-NP, 1.3 to 1.6 s for the one-way arms and 2.4 to 2.7 s for the mutual arms. A job holds under 3 GB, and six run side by side at low priority.

- Dyck: learning-rate selection about 1.5 hours, main runs about 6 to 7 hours.
- TinyStories: about 1 hour and about 5 to 6 hours.

The Dyck test runs first and is written up before the TinyStories test starts.

## 12. Files

| file | what it holds |
| --- | --- |
| `notebooks/conservative_arch/pair_reaction/model_pair_reaction.py` | the model: PARFLM with the switch on the force law, the difference-only switch, the per-prefix pass, the action and reaction read-outs |
| `notebooks/conservative_arch/pair_reaction/checks.py` | the checks K1 to K12 |
| `notebooks/conservative_arch/pair_reaction/train_arm.py` | one run: task, arm, seed, rate, phase |
| `notebooks/conservative_arch/pair_reaction/queue_runs.py` | selection and main runs of one task |

Nothing under `notebooks/conservative_arch/parf/` is changed.

## References

- Ewer, Chae, Zeng, Kim and Lee (2024). ENTP: Encoder-only Next Token Prediction. arXiv:2410.01600.
- Geshkovski, Letrouit, Polyanskiy and Rigollet (2023). A mathematical perspective on Transformers. arXiv:2312.10794.
