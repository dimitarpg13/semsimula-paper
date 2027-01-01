# The Routes to Earlier Tokens Compared: Pair Force, Conservative Attention, Register Path

**What this note is.** A comparison of the routes by which a token of a conservative model can read earlier tokens by content: the routed pair force, the conservative attention (Alternative A of [Context_Mixing](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#4-alternative-a-xi-routed-conservative-attention), the exchange field of the [Fock mechanism](../Fock_Mechanism_v2.1_Principle_of_Operation.md#4-the-direct-route-the-exchange-field)), the register path with its reverse channel, and, as the reference, the content-addressed context channel. It says what each computes, which contains which, and what each has been measured to be worth. Each arm of the series puts one of these routes where the content term was ([00](00_Context_Channels_Without_the_Content_Term.md#5-what-could-stand-in-for-the-content-term), §5).

**Status 2026-12-30.** No new measurement: every number comes from the notes cited. The derivations of §2 and §4 are new. Two arms of the series have since run, SR2-NP-NC-XF and SR2-NP-NC-RC; their results enter §5 to §7.

---

## Contents

1. [The short answer](#1-the-short-answer)
2. [One form for the conservative routes](#2-one-form-for-the-conservative-routes)
3. [The routes side by side](#3-the-routes-side-by-side)
4. [Which contains which](#4-which-contains-which)
5. [What each route has been measured to be worth](#5-what-each-route-has-been-measured-to-be-worth)
6. [Does the register path stand in for the others?](#6-does-the-register-path-stand-in-for-the-others)
7. [What the arms of the series add](#7-what-the-arms-of-the-series-add)
8. [Sources](#8-sources)

---

## 1. The short answer

- **The routes do not form one chain.** They differ in separate properties: how they choose sources, whether the weights compete, what they write, whether the write depends on the token's own state, and where it enters the layer (§3). No one of them contains all the others.
- **The conservative attention and the exchange field are one mechanism.** They are the same potential, the same force and the same code class (§4.1). They differ in the instance: which states the routing reads, how many heads, which slot, and above all whether the loss gradient reaches the sources. The pair-slot form (Family A) as built gets none. The starved form was measured on the exchange field itself: in a Gen 2 model it made the model worse, 80.90 against 66.98 without it, and with the gradient restored and the forward pass unchanged it made the same model better, 61.11 (§5).
- **At frozen routing the exchange field is attention.** With its routing held fixed, the force equals the output of causal multi-head attention without the self term (§2.2). Gen 2's direct attention arm and its conservative twin compute the same force up to that term: the direct arm's sum includes the token itself, the twin's does not. Beyond that only the backward pass differs.
- **The routed pair force and attention are not nested.** The pair force chooses its sources hard and adds their pushes; attention's weights compete and sum to one. The pair force's write depends on the token's own state, a landscape; attention's is a push by a learned map of the source, the same wherever the token stands. Each has what the other lacks (§4.3). Trained, the pair force acts mostly as a landscape in the token's own state ([Probe A](../mean_field/Probe_A_Field_Pair_Force.md)).
- **The exchange field has the form of the content-addressed channel.** A bilinear kernel summed with softmax weights is a linear potential of one weighted average of the sources per head (§4.2). The content-addressed channels feed weighted averages to the well bank, a curved potential, so the exchange field is that form with a linear potential in place of the wells.
- **The register path does not stand in for everything.** It is the only route outside the conservative step: its read is a displacement added after the step. It is also the only one with memory across layers, and one of two with a fixed-size state. In every trained model it sits beside the pair force, the well bank and the content-addressed channels. What it has been shown to replace is the exchange field (§6).
- **By measured value at two layers** the order is: the content term, then the register path, then the exchange field, then the pair force, with the starved field below zero (§5). This orders values on given bases. It says nothing about which mechanism contains which.

## 2. One form for the conservative routes

### 2.1 A pair potential with its weights held

Each conservative route acts as a force inside the integrator step. At each force evaluation the force on token $t$ is minus the gradient, in the token's own state, of a potential in which the weights and the earlier states are held at their current values. For the routes that act pair by pair the potential is

$$V_t(h_t) = -\sum_{s \lt t} c_{ts} \phi(h_t, h_s), \qquad f_t = -\nabla_{h_t} V_t = \sum_{s \lt t} c_{ts} \nabla_{h_t} \phi(h_t, h_s).$$

The weights $c_{ts}$ are the **read**: which sources count, and how much. The kernel $\phi$ is the **write**: what each source does to the token.

| route | the weights: the read | the kernel: the write |
| --- | --- | --- |
| routed pair force | one for each of the 16 sources a router keeps (64 in SR2-NC-PFK64), zero for the rest; the router's score also enters the potential, through a straight-through gate | four heads of the pair potential: the distance between the normalised states, a gate on 32 projected directions and a learned agreement on 16 ([01](01_Design_and_Calls.md#3-what-the-pair-force-can-read-and-write), §3) |
| mixture pair force | one for every earlier token | three Gaussian kernels of the two states, each through one fixed draw of 256 random features ([The_Mixture_Pair_Force_Arm.md](../mean_field/The_Mixture_Pair_Force_Arm.md)) |
| exchange field, and Family A with the dot kernel | per head, a softmax over the earlier tokens of query against key: they sum to one | bilinear: the token's state through one map, against the source's state through another |
| Alternative A with the spring kernel or with the pair force's kernel | as the exchange field | minus half the squared distance between the two states, a spring toward the source, or the pair potential above; neither trained |

The content-addressed channel does not act pair by pair. It averages the sources first and hands the averages to the well bank (§4.2).

### 2.2 Why a bilinear kernel gives attention

With the bilinear kernel of the exchange field, per head,

$$\phi(h_t, h_s) = \frac{(U h_t)^{\top} W_{\mathrm{v}} h_s}{\sqrt{d_{\mathrm{v}}}}, \qquad f_t = \sum_{s \lt t} c_{ts} \frac{U^{\top} W_{\mathrm{v}} h_s}{\sqrt{d_{\mathrm{v}}}}.$$

The token's own state does not appear. Two consequences:

- **Nothing of attention's output is lost by writing it as a potential.** With the routing held fixed, attention's output is a constant vector in the token's state, and a constant vector field is the gradient of a linear function. The force is causal multi-head attention without the self term: the softmax weights, the values $W_{\mathrm{v}} h_s$ and the output map $U^{\top}$ ([Fock_Mechanism_v2.1, §4.3](../Fock_Mechanism_v2.1_Principle_of_Operation.md#43-relation-to-attention)). This is why Gen 2's direct attention arm and its conservative twin, parameter-matched, compute the same force up to the self term ([Ladder_Early_Arms_Results.md, §8](../depth_ladder/Ladder_Early_Arms_Results.md#e-attnpot)): the direct arm (`DirectExchangeForce`) masks with the token itself among its sources, the twin with strictly earlier tokens only. With its weights held, the direct arm's force therefore still depends on the token's state, through that one term.
- **What the potential leaves out is the routing's own gradient.** The weights are held in the definition of the force. Whether the training gradient flows through the routing and the sources is a separate choice of the code: with `RELAX_GRAD_PATH = 'live'` the force is computed over live tensors and the loss reaches both.

Holding the weights fixed is what lets the value differ from the key. A potential with a live softmax, the log-sum-exp energy of modern Hopfield networks, has the softmax-weighted keys as its gradient ([00](00_Context_Channels_Without_the_Content_Term.md#6-discussion), §6).

### 2.3 Whether the write depends on the token's own state

The curvature of the potential in the token's state is

$$\nabla^2_{h_t} V_t = -\sum_{s \lt t} c_{ts} \nabla^2_{h_t} \phi(h_t, h_s).$$

- **Bilinear kernel: zero.** The push is the same wherever the token stands, until the routing is recomputed.
- **Spring kernel: a constant restoring stiffness,** the same for every token and every source.
- **The pair force's kernel: a landscape** with its own slopes and stiff directions, set by the two states.

A curved route changes its push as the token moves within the step, adds stiff directions the integrator must resolve, and can hold a token at an equilibrium. A flat route does none of these. On F3.1 the trained pair force acts almost entirely as such a landscape: a stand-in with no context at all and one centre recovers 94% of its removal cost ([Probe A](../mean_field/Probe_A_Field_Pair_Force.md)). Trained without it (VF0), the well bank's stiffest modes at layer 0 grow four times stiffer. Recall runs through the layer-1 context channels in F3.1, VF0, SR2 and SR2-NP alike, and F3.1's pair force carries none of it ([VF0](../depth_ladder/VF0_F31_Without_Pair_Force.md), §7).

## 3. The routes side by side

**What they read and what they write.**

| route | how it chooses its sources | weights sum to one | what it writes into the token | depends on the token's own state |
| --- | --- | --- | --- | --- |
| routed pair force | a router scores every earlier token and keeps the 16 highest | no: 16 pushes added | a pull or push along the line between the two normalised states, and learned maps of the pair through 16 and 32 directions: tied to the coupling | yes: a landscape |
| mixture pair force | every earlier token, weighted by similarity through Gaussian kernels | no | the gradient of the kernels: tied to the coupling | yes |
| exchange field (Family A) | every earlier token, softmax of query against key, 8 heads (Family A: 4 heads, keyed on the channel summaries) | yes, per head | a learned map of the source, separate from its key | no: a push |
| register path | registers choose tokens by a softmax over the prefix; the token chooses among 32 registers by a softmax | yes, at both hops | the register's value through its own map, separate from its key | no, once the read and the registers are fixed |
| content-addressed channel, into the well bank | every token up to and including itself, softmax of a distance term plus query against key, 5 channels | yes, per channel | the source's whole state into the summary; the well bank turns the summaries into a force | yes: the wells |

**Where they act and what they cost to decode.**

| route | can match on one feature and bring in another | enters the layer as | conservative | memory across layers | state to decode the next token |
| --- | --- | --- | --- | --- | --- |
| routed pair force | no: with SR2's content term cut its router still picks the right token at 3.3 times chance, and the copy is gone ([01](01_Design_and_Calls.md#5-baselines-on-sr2-and-sr2-np), §5) | a force in the integrator | per token, sources held | none | every earlier state |
| mixture pair force | not expected: its narrow terms, the only ones near a selection, switch off in training | a force | per token, sources held | none | a running sum of random features: fixed size |
| exchange field (Family A) | yes, in one hop, at any distance; beside the register path it is a copying specialist, and alone it also carries the rest ([Fock_Mechanism_v2.1, §7.4](../Fock_Mechanism_v2.1_Principle_of_Operation.md#74-the-two-routes-compared-on-the-trained-models)) | a force | per token, routing and sources held | none | every earlier key and value |
| register path | yes, through memory: at most 32 items at a time | a displacement added after the step and its normalisation | no: built as a displacement after the step, not as a gradient | yes, gated by salience | 32 registers and their running sums: fixed size |
| content-addressed channel, into the well bank | yes: it carries SR2's copy, weakly (about 9 nats on the second copy against 12.4 on the first) | through the well bank's force | per token, summaries held | none | every earlier state and key |

**On "conservative".** None of the routes is the gradient of one potential of all the states: the causal mask leaves the sources without a reaction, the maps that score $j$ for $i$ and $i$ for $j$ differ, and the weights are recomputed at every layer ([Fock_Mechanism_v2.1, §4.2](../Fock_Mechanism_v2.1_Principle_of_Operation.md#42-as-a-potential-at-frozen-routing)). The conservative routes pass a weaker test, per token: each is minus the gradient of a potential in the token's state, with the weights and the sources held. The register read would pass it too: with its read weights and the registers held, what it adds does not depend on the token's state, which is also why the flat routes pass. What sets the read apart is how it is built and where it enters. It is a mixture of register values, not a gradient, added to the positions after the integrator step and its normalisation, so a layer with registers is a damped flow under potentials followed by a displacement outside the flow ([Fock_Mechanism_v2.1, §6.5](../Fock_Mechanism_v2.1_Principle_of_Operation.md#65-why-the-read-is-not-the-gradient-of-a-potential)).

**With the routing recomputed: a third test.** The per-token test holds the weights. In the forward pass the exchange field computes its weights from the token's own state, at the state where the force is evaluated, so the force followed as that state moves is a different object. For plain dot-product routing its Jacobian in the token's state is

$$
\frac{\partial f_t}{\partial h_t} = \frac{\lambda_{\mathrm{ex}}}{\sqrt{d_{\mathrm{v}} d_{\mathrm{k}}}} \sum_c U_c^{\top} W_{\mathrm{v},c} \Sigma_{t,c} W_{\mathrm{k},c}^{\top} W_{\mathrm{q},c}, \qquad \Sigma_{t,c} = \sum_{s \lt t} a_c(t,s) \left( h_s - \bar{h}_{t,c} \right) \left( h_s - \bar{h}_{t,c} \right)^{\top},
$$

where the sum runs over the heads $c$, $a_c(t,s)$ are head $c$'s routing weights, $\bar{h}$ is the mean of the earlier states under those weights and $\Sigma$ their covariance under the same weights. The Jacobian is symmetric when the readout is tied to the query and the value to the key ($U = W_{\mathrm{q}}$ and $W_{\mathrm{v}} = W_{\mathrm{k}}$), which is the condition under which an attention head is the gradient of a Hopfield energy (§2.2). The trained maps are not tied. On trained G3′, at six positions of one validation sequence, the antisymmetric part of this Jacobian holds 0.70 to 0.71 of its Frobenius norm at both layers, the share $1/\sqrt{2}$ of a matrix with no symmetry at all. With the routing held the Jacobian is exactly zero. The trained SR2-NP-NC-XF reads the same, and so do the wells of SR2-NP once their context channels follow the token's own state, with a closed-loop work of 0.7 to 2.8% of the absolute work in both models ([09, §8](09_SR2_NP_NC_XF_Results.md#8-the-force-as-a-gradient-and-causality)).

So "conservative" names three tests, and they order the routes differently. As one potential of all the states, no route passes. Per token with the weights held, the conservative routes pass, the register read would pass, and attention's write fails by its self term alone. Per token with the weights recomputed from the token's own state, no softmax route passes unless its maps are tied. The check is [`route_form_checks.py`](../../notebooks/conservative_arch/scaleup/debug/route_form_checks.py) (parts A and B; [output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/route_form_checks_output.txt)).

## 4. Which contains which

### 4.1 One class: the conservative attention and the exchange field

Both are `XiRoutedConservativeAttention` in [`parf/model_xi_attention.py`](../../notebooks/conservative_arch/parf/model_xi_attention.py): the potential of §2.1 with the dot kernel, its weights a softmax of query against key. The instances differ:

| | Family A, in the pair slot | exchange field, in G3 and G3′ | exchange field, in SR2-NP-NC-XF |
| --- | --- | --- | --- |
| what the routing reads | the five channel summaries, 1,920 numbers per token | the token's state | the token's state |
| heads | 4 | 8 | 8 |
| beside the pair force | no: in its place | yes | no: in the empty pair slot |
| query and key normalised | optional | in G3′ only | yes |
| loss gradient into the sources and the routing | none: detached | live | live |
| trained | never; checked on the CPU in September 2026 | G3 54.21, G3′ 52.90, XRB-F 54.27 | set up |

So "the exchange field is stronger than Alternative A" is not a statement about function classes. With the routing read from the token's state, the two compute the same function. What separates the forms as built is the training signal, and the cost of starving it was measured on the exchange field itself (§5). In a model without the content term, routing from the channel summaries would also read moving averages, a coarser input than the token's state. How much coarser is open: the shortest channel's decay length is about one token.

### 4.2 Reading the sources through one average

If the kernel separates into a product of a map of the token and a map of the source, up to terms in one of the two states alone,

$$\phi(h_t, h_s) = \psi(h_t)^{\top} g(h_s), \qquad V_t = -\psi(h_t)^{\top} \sum_{s \lt t} c_{ts} g(h_s) = -\psi(h_t)^{\top} \bar{g}_t,$$

the sum over the sources can be taken first. The potential then reads the sources through one summary per head, a weighted average or sum of a map of the sources. Four cases:

- **The exchange field.** $\psi(h) = U h$ and $g(h) = W_{\mathrm{v}} h / \sqrt{d_{\mathrm{v}}}$: a potential linear in the token's state and in a softmax-weighted average of the sources' values.
- **The spring kernel.** Minus half the squared distance expands into the token's own term, a cross term and the source's own term. With softmax weights the potential is a spring toward the weighted average of the sources, with one stiffness for every token: attention with the spring kernel pulls the token toward attention's output.
- **The mixture pair force.** Random features make each Gaussian kernel a finite sum of products, so the sum over the sources becomes a running sum, of fixed size because its weights are all one ([The_Mixture_Pair_Force_Arm.md](../mean_field/The_Mixture_Pair_Force_Arm.md)): a causal linear attention.
- **The routed pair force does not separate.** Its kernel depends on the distance between the two states through $1/r$ and a gate on their difference, so the sum is taken pair by pair.

The content-addressed channel is the general form of the first case. Its summaries are softmax-weighted averages of the whole states, and the well bank is a curved function of the token's state and all five summaries, not a linear one:

$$V_t = V_\theta\left(h_t; \xi_t^{(1)}, \ldots, \xi_t^{(5)}\right), \qquad \xi_t^{(j)} = \sum_{s \le t} w_j(t,s) h_s.$$

So, as forms, the exchange field is a content-addressed read feeding a potential linear in the token and the summary. It is not literally a member of SR2's channels: those include the token itself, carry a distance prior and hold the whole states, five of them, where the field has eight heads of 48 numbers. The form explains why the field is the closest of the routes to what the content term gave: the same kind of read, a different potential on its output.

The form also says where a fixed-size state comes from. A summary of fixed size follows from a separable kernel together with weights that can be updated token by token: the moving average's recursion, or the mixture's running sum. A softmax with a content term has no such recursion ([00](00_Context_Channels_Without_the_Content_Term.md#43-the-content-addressed-channel), §4.3), and a route that does not separate is taken pair by pair, so both keep every earlier state.

### 4.3 Two independent choices: the read and the write

Placing the conservative routes by their read and by their write:

| the read | the write depends on the token's state: a landscape | the write is a push by a learned map of the source |
| --- | --- | --- |
| a hard choice of k sources, unnormalised | routed pair force (SR2, SR2-NC; k = 64 in SR2-NC-PFK64) | not built |
| every source, by similarity, unnormalised | mixture pair force (SR2-mix; SR2-mix-NC planned) | not built |
| a softmax of query against key | content-addressed channels into the well bank (every Gen 3 model); Alternative A with the spring kernel or the pair force's kernel (not trained) | exchange field, Family A (G3, G3′, XRB-F; SR2-NP-NC-XF) |

The routed pair force and the exchange field sit in opposite corners: neither is a special case of the other. The content-addressed channel shares the softmax read with the field and a curved write with the pair force. A route that contained both corners would add the two kernels under one softmax; it has not been built.

```mermaid
flowchart TB
    R["a route from earlier tokens into token t"]
    R --> P["a force inside the integrator step: minus the gradient of a potential, weights and sources held"]
    R --> D["a displacement added after the step"]
    D --> RP["register path: write, then read through the reverse channel; memory across layers; 32 slots"]
    P --> S["the potential reads the sources through summaries: one average or sum per head or channel"]
    P --> Q["the potential is a sum of two-body terms, taken pair by pair"]
    S --> S1["softmax weights, potential linear in the token and the summary: exchange field, Family A"]
    S --> S2["softmax weights, curved potential: content-addressed channels into the well bank"]
    S --> S3["weights updated token by token, a fixed-size state: moving-average channels into the well bank; mixture pair force"]
    Q --> Q1["a hard choice of k sources: routed pair force"]
    Q --> Q2["softmax weights: Alternative A with the pair force's kernel, not built"]
```

**Figure 1.** The routes by where they enter the layer and how their potential reads the sources. The tree classifies; it does not rank.

## 5. What each route has been measured to be worth

Value is what a model trained without a route loses, measured by training both (settled perplexity, the mean of the last three evaluations, two layers, 0.53B OpenWebText tokens, one seed each). The value in nats is the log of the ratio of the two perplexities.

| route | base | with it | without it | value, nats |
| --- | --- | ---: | ---: | ---: |
| routed pair force | F3.1, split stiff-mode step | 57.76 | 61.06 (VF0) | 0.056 |
| routed pair force | SR2, exact stiff-mode flow | 58.32 | 58.51 (SR2-NP) | 0.003 |
| exchange field, live | F3.1 | 54.27 (XRB-F) | 57.76 | 0.062 |
| exchange field, live | Gen 2 two-layer model, registers on | 61.11 | 66.98 | 0.092 |
| exchange field, starved | Gen 2 two-layer model, registers on | 80.90 | 66.98 | −0.189 |
| direct attention, the same force | Gen 2 two-layer model, registers on | 63.51 | 66.98 | 0.053 |
| register path | F3.1 | 53.12 (G2) | 57.76 | 0.084 |
| register path, beside the field | XRB-F | 52.90 (G3′) | 54.27 | 0.026 |
| exchange field, beside the register path | G2 | 52.90 (G3′) | 53.12 | 0.004 |
| content term of the channels | SR2 | 58.32 | 75.54 (SR2-NC) | 0.259 |

Sources: [VF0](../depth_ladder/VF0_F31_Without_Pair_Force.md) §7.2, [Fock_Mechanism_v2.1](../Fock_Mechanism_v2.1_Principle_of_Operation.md#74-the-two-routes-compared-on-the-trained-models) §7.4, [Ladder_Early_Arms_Results.md](../depth_ladder/Ladder_Early_Arms_Results.md#e-attnpot) §8, [06](06_SR2_NC_Results.md) §2. The Gen 2 rows are on a base whose pair force and channels detach their sources.

1. **The training signal mattered more than the class.** The only negative value is the starved field. Restoring its gradient, with the forward pass unchanged, moved it by 0.281 nats, and it then beat the direct attention arm with the same force by 0.038 nats.
2. **The pair force's value depends on the base.** It is worth 0.056 nats on the split step and 0.003 on the exact flow; the two do the same work, with an interaction of 0.052 nats. What they share is the landscape of §2.3.
3. **The field and the register path largely stand in for each other.** Alone they are worth 0.062 and 0.084 nats on F3.1, together 0.088: 0.058 nats of the field's 0.062 is work the register path would do. With plain dot-product routing (G3, 54.21) the field beside the register path cost 0.020 nats instead of adding 0.004.
4. **The content term is the largest value measured on any base:** 0.259 nats, settled. It is measured with the pair force present and no registers or field.
5. **The margins are small against the noise.** Settled values scatter by about ±1 in perplexity, about ±0.02 nats here, and the spread between training seeds is unmeasured. The register path's lead over the field on F3.1, 0.022 nats, is about one evaluation spread.
6. **Without the content term the order of the two routes is the other way, by a margin four times that spread.** On the base SR2-NP-NC the field ends at 58.78 (SR2-NP-NC-XF) and the register path at 64.06 (SR2-NP-NC-RC): the field's value is 0.086 nats above the register path's. Neither value alone is in the table, since the base itself has not run ([09](09_SR2_NP_NC_XF_Results.md), [10](10_SR2_NP_NC_RC_Results.md)).

**Reliance is larger than value for every route measured.** Switching a route off in a trained model costs 1.49 nats for the register path in G2, 1.32 for the field in XRB-F, 0.282 for the pair force in F3.1 and 1.8% in perplexity, about 0.018 nats, for the pair force in SR2 ([VF0](../depth_ladder/VF0_F31_Without_Pair_Force.md), §1; [Fock_Mechanism_v2.1](../Fock_Mechanism_v2.1_Principle_of_Operation.md#74-the-two-routes-compared-on-the-trained-models), §7.4). A model trained without a route finds others.

## 6. Does the register path stand in for the others?

**What it is.** The register path has two ports: the write, by which 32 registers each take a softmax-weighted summary of the prefix, and the read, the **reverse channel**, by which each token takes a softmax-weighted mixture of the registers. The reverse channel is the only port by which register content reaches a token. Without it the registers are written and never read, and cannot change a prediction ([Fock_Mechanism_v2.1, §6.3](../Fock_Mechanism_v2.1_Principle_of_Operation.md#63-the-only-read-port)).

**What it has that the conservative routes lack.**

- **Memory across layers.** A register written at one layer can be read at a later one; salience sets how long it is kept. Every other route is recomputed from the current states at each layer. A model of two layers does not use this: the first layer's write keeps the registers' starting vectors, so the registers are written once, at the second layer, and read there ([07, §4.1](07_Register_Path_Arm.md#41-the-read-off-switch-and-the-kernel)).
- **A fixed-size state that can still select.** Decoding keeps 32 registers and their running sums. The mixture pair force also has a fixed-size state, but it cannot select one source; the content-addressed channel and the exchange field can, and keep every earlier state.
- **Learned prototypes.** At the first layer the registers hold trained vectors, which the read looks up as a key-value memory. In SR2-NP-NC-RC switching this lookup off costs 0.43 to 0.48 nats, the same at recall and control positions ([10, §5](10_SR2_NP_NC_RC_Results.md#5-recall-in-ordinary-text)).

**What it lacks.**

- **It is not part of the conservative step.** Its read is a displacement after the step (§3).
- **At most 32 items at a time.** Its token-to-token kernel has rank at most 32. On a copy test with 32 to 192 random tokens it should weaken beyond about 32, where the field should not ([00](00_Context_Channels_Without_the_Content_Term.md#6-discussion), §6). In SR2-NP-NC-RC its kernel finds the token to copy at 15% of the positions with 32 random tokens and at 2.4% with 192; the field's best head finds it at 91 to 92% at every length ([10, §4](10_SR2_NP_NC_RC_Results.md#4-the-copy-test)).
- **No landscape.** Its increment does not depend on the token's own state once the read and the registers are fixed.

**What it has been shown to replace.**

| mechanism | measured with and without the register path | what was found |
| --- | --- | --- |
| exchange field | yes, live (F3.1, G2, XRB-F, G3′) | they stand in for each other (§5); beside the field the register path gives up more than half of the copying to it |
| routed pair force | not as value: the two-by-two of Gen 2 was never completed | an attribution only: the pair force's was −0.0035 in a four-layer live arm with the register path, against −0.291 in a two-layer live arm without it; substitutes, seen across a depth difference |
| content term of the channels | as two whole models, SR2-NP-NC-RC against SR2-NP; the twin without the register path has not run | it does not take the content term's place: 64.06 against 58.51, 0.091 nats behind, where the exchange field on the same base ends at 58.78 ([10](10_SR2_NP_NC_RC_Results.md)) |
| the well bank and the integrator step | no | they are the base on which every route was measured |

So it has been shown to replace the exchange field beside the content term, and perhaps the pair force. At two layers and 0.53B tokens it does not replace the content term, and the exchange field does better in that place by 0.086 nats. It has never been tried in place of the well bank or the step.

## 7. What the arms of the series add

| arm | the route where the content term was | the question |
| --- | --- | --- |
| SR2-NC | none: moving-average channels, the routed pair force beside them | what the content term is worth: 0.259 nats with the pair force present, and the pair force does not take over the reading by content ([06](06_SR2_NC_Results.md)) |
| SR2-NC-PFK64 | the routed pair force with 64 sources | whether coverage was the limit (PK1 to PK4): stopped by its rule at step 15,000, 2.27% behind SR2-NC, so more sources brought no gain in perplexity ([02, §8](02_Top_K_64_Arm.md#8-the-run-to-step-15000)); its router selects the right source more often, and it does not copy ([02, §8.5](02_Top_K_64_Arm.md#85-the-readings-at-step-15000)) |
| SR2-NP-NC | none, and no pair force | whether the pair force made up any of the gap (PF1, PF2) |
| SR2-NP-NC-XF | the exchange field, in the empty pair slot | whether a conservative attention takes over the reading by content (XF1 to XF5): it settles at 58.78 against SR2-NP's 58.51, level within one seed, so XF3 misses by 0.46%; it carries the recall (XF4 hits) and copies better than the models with the content term; the share it recovers waits for SR2-NP-NC ([09](09_SR2_NP_NC_XF_Results.md)) |
| SR2-mix-NC, planned | the mixture pair force | how much of the content term's value a field over every earlier token supplies, with a fixed-size state |
| SR2-NP-NC-RC | the register path | how much a route with memory, 32 slots and a decoding state of fixed size recovers (RC1 to RC5): it settles at 64.06, 9.5% above SR2-NP (RC3 misses) and 0.086 nats above SR2-NP-NC-XF; it carries the recall (RC4 hits, its second half within half a standard error of its bar) and hardly copies; the share it recovers waits for SR2-NP-NC ([10](10_SR2_NP_NC_RC_Results.md)) |
| SR2-NP-NC-XF-L8 | the exchange field, at eight layers | whether the field's level against the content-addressed channels holds at depth, read against SR2-NP-L8 and FF14 (XL1 to XL6): it does not. The arm settles at 55.13 against SR2-NP-L8's 49.27, 0.112 nats apart, where the two-layer pair is level; the field still carries the recall and the copy ([13](13_SR2_NP_NC_XF_L8_Results.md)) |

In the terms of §4.3: if SR2-NC-PFK64 recovers little and SR2-NP-NC-XF recovers much, the missing pieces were the softmax read and the free value, not the number of sources. The first half is now read: SR2-NC-PFK64 recovers nothing by step 15,000, and its force with 64 sources is worth less to its model than the force with 16 ([02, §8.5](02_Top_K_64_Arm.md#85-the-readings-at-step-15000)). If SR2-NP-NC-XF recovers the perplexity while the wells stay soft, the field restored the content in the token's state but not in what the well bank sees, the distinction of [00](00_Context_Channels_Without_the_Content_Term.md#6-discussion), §6, "Where the content goes".

## 8. Sources

- [00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md): the two kinds of channel, the candidates, the first readings of SR2-NC.
- [01_Design_and_Calls.md](01_Design_and_Calls.md), §3 and §5: what the pair force reads and writes; the copy baselines.
- [03_Conservative_Attention_Arm.md](03_Conservative_Attention_Arm.md): SR2-NP-NC-XF and why the exchange field, not the pair-slot module.
- [09_SR2_NP_NC_XF_Results.md](09_SR2_NP_NC_XF_Results.md) and [10_SR2_NP_NC_RC_Results.md](10_SR2_NP_NC_RC_Results.md): the two routes trained on the base without the content term.
- [Context_Mixing_Mechanisms_in_the_Conservative_Framework.md](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md), §4: Alternative A, its kernels and its conservativity proof.
- [Fock_Mechanism_v2.1_Principle_of_Operation.md](../Fock_Mechanism_v2.1_Principle_of_Operation.md), §4 to §9: the exchange field, the registers, the reverse channel, the two routes compared.
- [Ladder_Early_Arms_Results.md](../depth_ladder/Ladder_Early_Arms_Results.md), §8 and §9: the starved field, the gradient probe, the pair force against the registers in Gen 2.
- [VF0_F31_Without_Pair_Force.md](../depth_ladder/VF0_F31_Without_Pair_Force.md) and [Probe_A_Field_Pair_Force.md](../mean_field/Probe_A_Field_Pair_Force.md): the pair force's value and its landscape.
- Code: [`parf/model_xi_attention.py`](../../notebooks/conservative_arch/parf/model_xi_attention.py) (the conservative attention, both slots).
