# Context Channels Without the Content Term: Moving Averages Against Content-Addressed Pooling

**What this note is.** The overview of a series of trained arms that remove the content term from the context channels of a Gen 3 model and ask what, if anything, takes its place. It sets out the terms, the problem, the questions, the two kinds of context channel in mathematical form, the mechanisms that could stand in for the content term, and the reasoning that chose the arms. Each arm's design, readings and calls are in its own note: [01_Design_and_Calls.md](01_Design_and_Calls.md) for the factorial of the content term and the pair force, [02_Top_K_64_Arm.md](02_Top_K_64_Arm.md) for the wider router, [03_Conservative_Attention_Arm.md](03_Conservative_Attention_Arm.md) for the conservative attention.

**Status 2026-12-31.**

- SR2-NC is finished: settled 75.54, against SR2's 58.32; PF3 hits, PF4 and PF5 miss ([06_SR2_NC_Results.md](06_SR2_NC_Results.md), and §7 in short).
- SR2-NC-PFK64 ran to step 15,000 and its stop rule stops it there: 2.27% behind SR2-NC on average over steps 10,000 to 15,000, so PK4 misses ([02, §8](02_Top_K_64_Arm.md#8-the-run-to-step-15000)). On the step-15,000 checkpoints PK1 hits at layer 0 and PK2 and PK3 miss: its router selects the right source 2.4 times as often as SR2-NC's, but the model leans less on its pair force at recall, and neither model copies ([02, §8.5](02_Top_K_64_Arm.md#85-the-readings-at-step-15000)).
- SR2-NP-NC is set up and checked on CPU.
- SR2-NP-NC-XF, a conservative attention in the pair slot, is finished and published ([card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-attention-potential-rfqk-norc-nophi-xinc-sr2)): settled 58.78 against SR2-NP's 58.51, level within what one seed resolves. XF3 misses by 0.46%. XF4 hits: the field carries the recall, 1.58 nats per far recalled token, and the model copies a repeated random sequence better than SR2 and SR2-NP. XF1, XF2 and the first half of XF5 wait for SR2-NP-NC ([09_SR2_NP_NC_XF_Results.md](09_SR2_NP_NC_XF_Results.md)).
- SR2-NP-NC-RC, the register path in the content term's place, is finished and published ([card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-nophi-xinc-sr2)): settled 64.06, 9.5% above SR2-NP's 58.51, so RC3 misses, and 0.086 nats above SR2-NP-NC-XF, the exchange field on the same base. RC4 hits, its second half within half a standard error of its bar: the read carries recall, 1.40 nats per far recalled token. The model hardly copies a repeated random sequence. RC1, RC2 and RC5 wait for SR2-NP-NC ([10_SR2_NP_NC_RC_Results.md](10_SR2_NP_NC_RC_Results.md)).
- The eight-layer arm SR2-NP-NC-XF-L8 is finished and published ([card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-attention-potential-rfqk-norc-nophi-xinc-sr2)): settled 55.13 against SR2-NP-L8's 49.27, 11.9% above, where the two-layer pair is level. XL1 to XL4 miss, XL5 and XL6 hit ([13_SR2_NP_NC_XF_L8_Results.md](13_SR2_NP_NC_XF_L8_Results.md)). The plan for finding the cause, with two further eight-layer arms set up and not run, is in [12](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md). An arm with the mixture pair force is planned, not set up.
- Every arm runs at 0.53B tokens of OpenWebText. The eight-layer arm alone was to go on to 2B tokens, and only if its call XL1 hit; XL1 missed, so that run is not made.
- The calls PF1 to PF5, PK1 to PK4, XF1 to XF5, RC1 to RC5 and XL1 to XL6 were confirmed by the author before their arms ran.

## Contents

- [1. Terms and definitions](#1-terms-and-definitions)
- [2. The problem](#2-the-problem)
- [3. The questions and the arms](#3-the-questions-and-the-arms)
- [4. The two context channels](#4-the-two-context-channels)
- [5. What could stand in for the content term](#5-what-could-stand-in-for-the-content-term)
- [6. Discussion](#6-discussion)
- [7. First readings](#7-first-readings)
- [8. Notes and files](#8-notes-and-files)

## 1. Terms and definitions

**Token states and sources.** $h_t$ is the state of the token at position $t$ at the input of a layer, a vector of width $d = 384$. Positions are counted from 0. An earlier token $s \le t$ is a **source** of token $t$.

**Context channel.** A weighted average of the states up to the token, with weights that sum to one. A model has $H$ channels, indexed by $j$; the models here have $H = 5$. Channel $j$ at token $t$ gives the summary $\xi_t^{(j)}$. Older notes write $K$ for the number of channels; the book and this note write $H$, keeping $K$ for the wells.

**Decay and decay length.** Each channel has a learned decay $\alpha_j$ between 0 and 1. Its decay length is $\tau_j = -1/\ln\alpha_j$ tokens: a source $\tau_j$ steps further back has $1/e$ of the weight. The models here start from the decays 0.50, 0.75, 0.95, 0.99 and 0.995, decay lengths of about 1.4, 3.5, 19.5, 99.5 and 199.5 tokens.

**Moving-average channel.** A context channel whose weights depend on the distance $t - s$ alone (§4.2). It is the multi-channel causal exponential moving average of the first conservative models; older notes call a bank of them the K-EMA. In the ladder notebook it is `XI_CONTENT_ROUTE = False`.

**Content term.** A score of the token's query against the source's key, added to the distance term inside the softmax that sets the weights (§4.3).

**Content-addressed channel.** A context channel with the content term: Alternative E of [Context_Mixing_Mechanisms_in_the_Conservative_Framework.md, §8](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#8-alternative-e-content-addressed-xi-pooling). Every Gen 3 model has it (`XI_CONTENT_ROUTE = True`).

**Read by position, read by content.** A read of the past is by position when the weight of a source depends only on where it stands. It is by content, or addressed by content, when the weight depends on what the source holds, compared with what the token asks for.

**Hard and soft reads.** A hard read selects a few sources and leaves the rest out. A soft read weighs every source, more or less.

**Fixed-size state.** A model whose summary of the past, for predicting the next token, has a size that does not grow with the position. A model whose every read of the past has a fixed-size state is a **v0 simulator** in the sense of [The_v0_Class_Test.md](../expressivity/The_v0_Class_Test.md).

**The well bank.** $V_\theta$, the scalar potential that moves the tokens. It reads every channel at once: each well's centre, weight and stiff directions are functions of all $H$ summaries. The channels act on a token only through it.

**The pair force.** The force on a token from a pair potential $V_\phi$ between the token and some of its sources, with the sources held fixed. In the **routed** form a small network, the **router**, scores every earlier token, and the $k$ highest are kept: $k = 16$ in every model so far, `TOP_K` in the notebook. In the **mixture** form there is no router: the force sums over every earlier token, through Gaussian kernels carried by random features ([The_Mixture_Pair_Force_Arm.md](../mean_field/The_Mixture_Pair_Force_Arm.md)).

**The particle registers' routes.** Two exploratory ways for tokens to reach each other, described in [Fock_Mechanism_v2.1_Principle_of_Operation.md](../Fock_Mechanism_v2.1_Principle_of_Operation.md):

- the **register path**: 32 registers that the tokens write into and that the tokens read back through the **reverse channel**;
- the **exchange field**: causal multi-head attention, entering the step as a conservative force: minus the gradient of an attention potential, with its routing held fixed (§6).

SR2 and its relatives have neither: their reverse channel is off and they have no exchange field.

**Value and reliance.** The **value** of a mechanism is what a model trained without it loses, measured by training both. Its **reliance** is what a trained model loses when the mechanism is switched off after training. Reliance overstates value, because a model trained without a mechanism finds other routes.

**Twins and paired evaluation.** Two arms are twins when they differ in one mechanism and share the seed, the batches, the schedule and the evaluation windows. Their evaluations at the same step are then on the same text, so the gap between them is free of the scatter between evaluation windows (about 2%). The **settled** perplexity is the mean of the last three evaluations.

**The arms' names.** The suffix NC (no content) marks an arm without the content term; its tag carries `xinc`. NP marks an arm without the pair force (tag `nophi`). PFK64 marks the routed pair force with $k = 64$ (tag `topk64`).

**Gen 1 and Gen 3.** Gen 1 is the first family of conservative models: every published Gen 1 model reads its past through moving-average channels. Gen 3 is the family trained with the loss gradient reaching every force's source tokens; every Gen 3 model has content-addressed channels. An NC arm is a Gen 3 model, trained by a Gen 3 recipe, with Gen 1's kind of channel.

## 2. The problem

The first conservative models read the past through moving-average channels. A moving average weighs an earlier token by its distance alone, so it cannot pick out one earlier token for what that token holds. Their design gave that job to the pair force: the channels "cannot selectively attend to individual past tokens. This is the role of $V_\phi$" ([Context_Mixing, §3.2](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#32-multi-channel-xi-causal-ema-context)).

The Gen 3 models added the content term to the channels. It was added to a trained eight-layer checkpoint as a cheap gain: annealed against a control from the same checkpoint, it settled 2.1% lower (0.022 nats), for 0.76% more compute ([Content_Addressed_Context_Routing.md](../joint_vtheta_arm/Content_Addressed_Context_Routing.md)). It has since proved to be the pathway recall runs through. In SR2, the simplest Gen 3 model:

- removing the earlier occurrence of the predicted token from the second layer's channels costs 0.38 nats per recalled token;
- the pair force is worth 0.33% (SR2-NP, trained without it, settles at 58.51 against 58.32);
- switching the pair force off after training costs 0.029 nats per token at far recall positions;
- the router selects the earlier occurrence at 1.33 to 1.35 times chance there ([01_Design_and_Calls.md](01_Design_and_Calls.md), §1).

Beside the content term, the pair force reads little by content. Two things are therefore unknown.

1. **What the content term is worth, trained from scratch, and at what price.** The 2.1% was measured from a warm start, on a model trained without the term. Its price is a decoding state that grows with the context (§4.4).
2. **Whether the Gen 1 design claim holds.** Does the pair force, or another mechanism of the framework, take over the reading by content when the channels cannot do it?

The arms answer both on a Gen 3 recipe with Gen 1's channels, changing one mechanism at a time. Since everything else is SR2's, a difference between an NC arm and its twin belongs to the channels.

## 3. The questions and the arms

| question | arm | compared with | calls | status |
| --- | --- | --- | --- | --- |
| Q1. What is the content term worth, trained from scratch? | SR2-NP-NC, SR2-NC | SR2-NP, SR2 | PF1 | SR2-NC finished: 0.259 nats with the pair force present; SR2-NP-NC set up |
| Q2. Does the routed pair force take over the reading by content? | SR2-NC | SR2-NP-NC | PF2 to PF5 | no: PF3 hits, PF4 and PF5 miss; PF2 open |
| Q3. Does the number of sources the router keeps limit that read? | SR2-NC-PFK64 | SR2-NC | PK1 to PK4 | stopped by its rule at step 15,000: 2.27% behind SR2-NC; PK1 hits at layer 0; PK2, PK3 and PK4 miss: the router selects more, the force makes less of it |
| Q4. Does a smooth field over every earlier token, weighted by similarity, recover part of the content term's value? | SR2-mix-NC | SR2-NP-NC, SR2-mix | not written | planned |
| Q5. Does a conservative attention in the pair slot take over the reading by content? | SR2-NP-NC-XF | SR2-NP-NC, SR2-NC | XF1 to XF5 | finished: settled 58.78 against SR2-NP's 58.51, so XF3 misses by 0.46%; XF4 hits (the field carries the recall and three heads of layer 1 address the recalled token); it copies, at about 6.2 nats on the second copy against SR2-NP's 9.0; XF1, XF2 and the first half of XF5 wait for SR2-NP-NC ([09](09_SR2_NP_NC_XF_Results.md)) |
| Q6. Does the register path take over? | SR2-NP-NC-RC: SR2-NP-NC with the reverse channel on | SR2-NP-NC, SR2-NP-NC-XF | RC1 to RC5 | finished: settled 64.06 against SR2-NP's 58.51, so RC3 misses, and 0.086 nats above SR2-NP-NC-XF; RC4 hits, its second half within half a standard error of its bar; it hardly copies, at 11.2 to 11.7 nats on the second copy; RC1, RC2 and RC5 wait for SR2-NP-NC ([10](10_SR2_NP_NC_RC_Results.md)) |
| Q7. What does the content term cost? | the build checks and the decoding state | | | §4.4 |
| Q8. Does the conservative attention hold its level against the content-addressed channels at eight layers? | SR2-NP-NC-XF-L8 | SR2-NP-L8, FF14 | XL1 to XL6 | finished: no. Settled 55.13 against SR2-NP-L8's 49.27, 0.112 nats apart; XL1 to XL4 miss, XL5 and XL6 hit; not trained at 2B tokens ([13](13_SR2_NP_NC_XF_L8_Results.md)) |

The arms form a **mechanism ladder**: each differs from its neighbour by one mechanism, at the same tokenizer, corpus, batches, width and token budget. Two layers, 32,500 steps of 32 sequences of 512 tokens (0.53B tokens), seed 0; the arm of Q8 has eight layers. Every arm of the series runs at this token budget; the arm of Q8 alone was to go on to 2B tokens if its call XL1 hit, and XL1 missed.

```mermaid
flowchart LR
    SR2["SR2<br/>content term, routed pair force k = 16<br/>settled 58.32"]
    NP["SR2-NP<br/>content term, no pair force<br/>settled 58.51"]
    MIX["SR2-mix<br/>content term, mixture pair force<br/>settled 58.08"]
    NC["SR2-NC<br/>moving averages, routed pair force k = 16<br/>settled 75.54"]
    NPNC["SR2-NP-NC<br/>moving averages, no pair force<br/>set up"]
    K64["SR2-NC-PFK64<br/>moving averages, routed pair force k = 64<br/>stopped at step 15,000, 2.27% behind SR2-NC"]
    MIXNC["SR2-mix-NC<br/>moving averages, mixture pair force<br/>planned"]
    XF["SR2-NP-NC-XF<br/>moving averages, conservative attention<br/>settled 58.78"]
    RC["SR2-NP-NC-RC<br/>moving averages, the register path<br/>settled 64.06"]
    SR2 -- "pair force off" --> NP
    SR2 -- "routed to mixture" --> MIX
    SR2 -- "content term off" --> NC
    NP -- "content term off" --> NPNC
    MIX -- "content term off" --> MIXNC
    NC -- "16 to 64 sources" --> K64
    NPNC -- "conservative attention in the pair slot" --> XF
    NPNC -- "the register read on" --> RC
```

**Figure 1.** The arms. A solid arrow changes one mechanism. The dashed arrow marks arms whose base is not yet fixed.

## 4. The two context channels

### 4.1 What a channel computes

Both kinds of channel compute, for each token $t$ and channel $j$, a weighted average of the states up to the token:

$$\xi_t^{(j)} = \sum_{s \le t} w_j(t,s) h_s, \qquad w_j(t,s) = \mathrm{softmax}_{s \le t}\left[\ell_j(t,s) + c_j(t,s)\right].$$

The weights come from a softmax over the sources up to the token, so they are positive and sum to one. The logit has a **distance term** $\ell_j(t,s)$ and a **content term** $c_j(t,s)$. The two kinds of channel differ only in the content term: zero for a moving-average channel, a query against a key for a content-addressed one.

```mermaid
flowchart TB
    S["states of the earlier tokens and of the token itself"] --> W["channel weights: softmax over the sources of the distance term plus the content term"]
    W --> X["five channel summaries"]
    X --> V["the well bank reads all five summaries and the token's state"]
    V --> F["force on the token: minus the gradient of the well bank, summaries held fixed"]
    S --> R["router: scores every earlier token, keeps the k highest"]
    R --> P["pair force on the token from the kept sources"]
    F --> I["integrator step: the token's new state"]
    P --> I
```

**Figure 2.** Where the channels act in one layer step of SR2. A content-addressed channel and a moving-average channel differ only in the second box.

### 4.2 The moving-average channel

The distance term is

$$\ell_j(t,s) = (t-s)\ln\alpha_j, \qquad 0 \le s \le t,$$

and the content term is zero. Undoing the softmax,

$$w_j(t,s) = \frac{\alpha_j^{t-s}}{Z_t}, \qquad Z_t = \sum_{r \le t} \alpha_j^{t-r} = \frac{1 - \alpha_j^{t+1}}{1 - \alpha_j}.$$

Each step back multiplies a source's weight by $\alpha_j$. The logit is a penalty linear in the distance, which is ALiBi's relative-position bias with the slope $-\ln\alpha_j$, trained through $\alpha_j$ ([Context_Mixing, §8.2](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#82-the-pooling-is-already-a-softmax)). The weights do not depend on the text: every token of every sequence gets the same profile over distance, up to the normalisation near the start of the sequence.

**The recursion.** All the weights of row $t$ share the denominator $Z_t$, and row $t$ is row $t-1$ rescaled by one number with the token's own weight appended. So the summary obeys

$$\xi_t^{(j)} = \left(1 - \lambda_t\right)\xi_{t-1}^{(j)} + \lambda_t h_t, \qquad \lambda_t = \frac{1}{Z_t} = \frac{1 - \alpha_j}{1 - \alpha_j^{t+1}},$$

with $\xi_0^{(j)} = h_0$. This is the exponential moving average with its fixed gain $1 - \alpha_j$ replaced by a gain $\lambda_t$ that starts at 1 and falls to $1 - \alpha_j$ within a few decay lengths: the bias correction Adam applies to its moment estimates ([Context_Mixing, Appendix A](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#n-cm-ema-model)). To decode the next token, a channel needs only its last summary and the position: a state of fixed size.

### 4.3 The content-addressed channel

The content term is

$$c_j(t,s) = \frac{q_j(h_t)^{\top} k_j(h_s)}{\sqrt{d_k}}, \qquad q_j(h) = W^{(j)}_{\mathrm{q}} h, \qquad k_j(h) = W^{(j)}_{\mathrm{k}} h,$$

with a query map and a key map per channel, each from the width $d$ to $d_k = 48$. The distance term stays. Undoing the softmax again, a sum in the logit is a product in the weight:

$$w_j(t,s) = \frac{\alpha_j^{t-s} e^{c_j(t,s)}}{\sum_{r \le t} \alpha_j^{t-r} e^{c_j(t,r)}}.$$

Each source keeps its moving-average weight, multiplied by a content factor, and the row is normalised again. Three consequences ([Context_Mixing, §8.2 to §8.4](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#82-the-pooling-is-already-a-softmax)):

1. **The moving average is a special case.** With the query map at zero the content factor is one and the two channels are the same. Training starts there: the query map starts at zero and the key map at small random values, so a content-addressed model starts as the moving-average model with the same weights.
2. **The distance prior stays.** A source $\Delta$ steps further back than another outweighs it only if its content logit is larger by more than $\Delta/\tau_j$.
3. **There is no recursion.** The content factor depends on the token's query, so each new token reweights every earlier state. Row $t$ is not a rescaling of row $t-1$, and decoding must keep the state and key of every earlier token, as a transformer keeps its key-value cache.

### 4.4 Side by side

| property | moving-average channel | content-addressed channel |
| --- | --- | --- |
| what sets a source's weight | its distance from the token | its distance, and its key against the token's query |
| depends on the text | no | yes |
| can single out one earlier token for what it holds | no | yes, against the distance prior |
| state to decode the next token, per channel and layer | the last summary: fixed size | the state and key of every earlier token: grows with the context |
| parameters | the decays | the decays, and the query and key maps: 184,320 parameters at width 384, five channels and key width 48 |
| training compute | the full weight matrix, as the code builds it | the same, plus the projections and the scores: 0.76% more at eight layers |
| at the start of training | | the moving-average channel's function |

Both kinds keep the force conservative: the force on a token is minus the gradient of the well bank in the token's state, with the summaries held fixed, however they are computed ([Context_Mixing, §8.6](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#86-conservativity)).

### 4.5 What the content term does in a trained model

§4.3 says what a content-addressed channel can do. This section reads what SR2's channels do after training, by holding the states and the decays fixed and comparing the weights with and without the content term.

**Method.**

- **Model and data.** SR2's best checkpoint, on 16 windows of 512 tokens from the OpenWebText validation tokens the ladder evaluates on. The windows are evenly spaced over the set and offset by half a spacing: the windows of the recall pathway probe ([01_Design_and_Calls.md](01_Design_and_Calls.md), §4).
- **Recall pairs.** A position $q$ whose next token last occurred at an earlier position $p$. The pair is far when that occurrence is 17 to 256 tokens back, counted as $q + 1 - p$, and near when it is 1 to 16 back. Tokens that occur more than eight times in the window are left out. The windows give 1,507 far pairs and 317 near ones.
- **Weights.** One ordinary forward pass. At each layer the states the channels read are taken, and for every channel two weight matrices are rebuilt from them: the model's own, from the distance term and the content term, and the distance term alone, with the same trained decay. The rebuilt weights reproduce the channel summaries the model computed exactly (largest difference 0). The second set is what a moving-average channel with SR2's decays would give. It is not SR2-NC's, which trains its own decays (§7).
- **Readings.** For each pair and channel, the weight on $p$, and whether $p$ gets the largest weight of all the sources. Chance for the second is one over the number of sources, 0.5% on average over the far pairs. With the distance term alone the largest weight always falls on the token itself, so $p$ never gets it.
- **Code.** [`channel_weights_at_recall.py`](../../notebooks/conservative_arch/scaleup/debug/channel_weights_at_recall.py); numbers in [`channel_weights_sr2_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/channel_weights_sr2_owt.txt). The output holds positions and weights only, no text.

![SR2's channel weights at recall positions, content-addressed against the distance term alone](../figures/pair_force_without_content/channel_weights_sr2.png)

**Figure 3.** SR2's trained channels at recall positions: the model's own content-addressed weights against the distance term alone, with the same trained decay. (a) The whole weight row of layer 1's longest channel at one far recall pair. It is the far pair of the first window where this channel weights $p$ most, so it shows the largest effect in that window, not a typical one. (b) The weight on $p$ of the same channel over all 1,507 far recall pairs, sorted. The distance term alone is the same at both layers, since the two layers share the decays. Script: [`_make_context_channels_figs.py`](../figures/_make_context_channels_figs.py).

The far pairs, for the two longest channels:

| layer | channel and decay length | weight on p above 0.1: content-addressed | the same: distance alone | p gets the largest weight | median weight on p: content-addressed | the same: distance alone |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | longest, 206 tokens | 0.0% | 0.0% | 0.9% | 0.0047 | 0.0046 |
| 0 | second longest, 52 tokens | 0.4% | 0.0% | 1.1% | 0.0036 | 0.0053 |
| 1 | second longest, 52 tokens | 7.8% | 0.0% | 5.4% | 0.0024 | 0.0053 |
| 1 | longest, 206 tokens | 20.2% | 0.0% | 14.9% | 0.0068 | 0.0046 |

What the readings show:

1. **The content term makes hard, selective reads, in layer 1.** Layer 1's longest channel puts more than 0.1 of its weight on the earlier occurrence in 20% of the far pairs, and more than half in 7.3%. The distance term alone never gives it more than 0.046. The channel gives $p$ the largest weight of all the sources in 14.9% of the far pairs, 30 times chance. In panel (a), 0.996 of the weight falls on one token 51 tokens back. At the near pairs the same channel gives $p$ the largest weight in 21.5%, against a chance of 1.3%.
2. **It also takes weight away.** In 45% of the far pairs the same channel gives $p$ less weight than the distance term alone would. The content term moves weight between the sources; it does not add a fixed amount at recall positions.
3. **Layer 0 reads by distance.** Its weights on $p$ follow the distance term alone; in panel (b) the two curves lie on each other. Its longest channel gives no far pair more than 0.1. The reads by content happen in the second layer, on states the first layer has already moved. The recall pathway probe on SR2 agrees: removing $p$ from layer 1's channels costs 0.376 nats per far recalled token ([01_Design_and_Calls.md](01_Design_and_Calls.md), §5).
4. **The short channels cannot read far.** With decay lengths of 1.0, 1.5 and 8.4 tokens, a source 17 tokens back must beat the token itself by 2 to 17 nats of content logit (§4.3, point 2). Their median weights on a far $p$ stay below 0.0001 with or without the content term, and at most 1% of the far pairs get more than 0.1 from them.

A moving-average channel cannot make these reads, and SR2-NC gives them up. Whether another mechanism makes them instead is what the arms of §3 test.

## 5. What could stand in for the content term

Reading by content needs two things: a read that picks sources by a match on one feature, and a write that brings in another feature of the source, such as the token that followed an earlier occurrence ([Fock_Mechanism_v2.1, §7.3](../Fock_Mechanism_v2.1_Principle_of_Operation.md#73-induction-and-copy)). The content-addressed channel has both. The read is its content term; the write is the source's whole state, passed to the well bank. The candidates:

| mechanism | how it picks earlier tokens | what it writes into the token | state to decode the next token | conservative |
| --- | --- | --- | --- | --- |
| routed pair force | a router scores every earlier token and keeps the highest 16, or 64 | a force from a potential of the pair, along the line between the two normalised states and through two low-rank maps | every earlier token's state | yes |
| mixture pair force | no selection: every earlier token, weighted by Gaussian kernels of their similarity | as the routed force | a running sum of random features: fixed size | yes |
| register path | registers pick tokens with a softmax over query against key; tokens pick registers the same way | the registers' values, separate from their keys | 32 registers: fixed size | no |
| exchange field, a conservative attention | causal multi-head attention, 8 heads: a softmax over query-key cosines, held fixed in the token's state; every earlier token, weights summing to one | the sources' values, separate from their keys, through an output map | every earlier token's key and value | yes, with its routing held fixed, as the well bank with its context held fixed |

The routed pair force's write is the gradient of one function of the pair. It can make the token more or less like a source, but it cannot match on one feature and bring in another ([01_Design_and_Calls.md](01_Design_and_Calls.md), §3). The mixture has the same write and no selection. The register path and the exchange field have the read and the separate write.

## 6. Discussion

**Why the routed pair force might not take over.** In SR2 its router already points the right way, weakly. Without the content term it has nothing else to read by content, which gives training a reason to sharpen it. Against that, the router is a network with 32 hidden units trained only through a straight-through gate, and even a router that finds the right source feeds a force that cannot copy what followed it. The copy test separates the two: SR2-NC's router can select the right source (PF4) while its force fails to copy (PF5).

**Why a wider router.** If SR2-NC's router ranks the right source high but often outside the first 16, four times the slots give it up to four times the selections. SR2-NC-PFK64 tests that coverage. It is the cheap last check before concluding that the routed pair force does not take over. It cannot help if the limit is the write. Run to step 15,000, it brought no gain: the arm is 2.27% behind SR2-NC ([02, §8](02_Top_K_64_Arm.md#8-the-run-to-step-15000)). Its router selects the right source 2.4 times as often at layer 0, but each right source it selects is worth about a sixth as much to the force, the model leans less on its pair force at recall, and it does not copy ([02, §8.5](02_Top_K_64_Arm.md#85-the-readings-at-step-15000)).

**Why a much wider router would not make the pair force attention.** At 512 tokens, a router that keeps 511 sources keeps them all: the pair force over every earlier token, with no selection. Two differences from attention remain, and neither depends on $k$:

- **Attention normalises; the pair force adds.** In attention a source's weight is its exponentiated score divided by the sum over all the sources. It depends on every other source, one strong match can take nearly all the weight (0.996 in Figure 3), and the output is an average whose size does not grow with the number of sources. The pair force is a sum of two-body terms: each pair's push depends on the two states alone, and more sources add more force. Its only competition between sources is the router's choice of the top $k$, and a wider router weakens it.
- **The write.** The routed pair force can pull the token toward a source or push it away, and write learned maps of the pair through 16 and 32 directions ([01_Design_and_Calls.md](01_Design_and_Calls.md), §3). Attention writes a learned map of the source into any direction.

It would also cost about 11 times SR2-NC's training step, by a linear fit to the CPU steps measured at $k$ = 16 and 64 ([02_Top_K_64_Arm.md](02_Top_K_64_Arm.md)).

**What a conservative attention needs.** Both missing pieces fit into a potential if the routing weights are held constant in the token's state. With weights $\alpha(t,s)$ from a softmax of query against key computed from detached states, the potential and its force are

$$V_t = -\sum_{s \lt t} \alpha(t,s) \phi(h_t, h_s), \qquad f_t = \sum_{s \lt t} \alpha(t,s) \nabla_{h_t} \phi(h_t, h_s).$$

With the bilinear kernel $\phi = (U h_t)^{\top}(W h_s)$ the force is $\sum_s \alpha(t,s) U^{\top} W h_s$: weights that sum to one, and a learned map of the source, the two properties of attention. This is the conservative attention of [Context_Mixing, §4](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#4-alternative-a-xi-routed-conservative-attention). Built into the pair slot in place of the routed pair force, with its routing read from the context channels, it is Family A of [Content_Addressed_Context_Routing.md](../joint_vtheta_arm/Content_Addressed_Context_Routing.md#3-family-a-content-routed-attention-in-the-pair-slot): checked in September 2026 (the force equal to minus the finite-difference gradient to a relative error of 1.4e-9, causality exact) and never trained. The same class with its routing read from the token states is the **exchange field**, trained in G3, G3′ and XRB-F ([Fock_Mechanism_v2.1, §4](../Fock_Mechanism_v2.1_Principle_of_Operation.md#4-the-direct-route-the-exchange-field)).

Both forms stand on the footing of the other forces: the force on each token is minus the gradient of a potential with the routing and the sources held at their current values, as the well bank's is with the context held at its current value. They differ in the training signal. In the pair slot the routing and the sources are detached, so no loss gradient reaches a hidden state through the force. In that starved form a Gen 2 model with the field trained to 80.90, against 66.98 without it ([EXPERIMENTS](../../EXPERIMENTS.md#gen2-attnpot)). The exchange field writes the same force over live tensors, so the loss also reaches the routing and the sources; XRB-F, F3.1 with the field, settled at 54.27, 6.0% below F3.1. The arm of Q5 therefore puts the exchange field in the pair slot ([03_Conservative_Attention_Arm.md](03_Conservative_Attention_Arm.md)).

Holding the weights fixed is what frees the value. A potential whose softmax is live in the token's state, the log-sum-exp energy of modern Hopfield networks, has the softmax-weighted keys as its gradient, so its value is tied to its key.

**Why the mixture answers a different question.** In an NC model the mixture would be the only read of the past that depends on content. It weighs every earlier token by similarity, softly, through a running sum of fixed size, rather like linear attention. Its narrow terms, the only ones that could come near a selection, are the ones its random features carry badly, and training switched them off on both recipes it was trained on. So it is not expected to copy. What it measures is how much of the content term's value is a smooth landscape that a field over every earlier token can supply.

**Why the register path and the exchange field are a different kind of test.** Both have the read and the separate write, so they can take over the reading by content almost by construction. With the content term on, at two layers on F3.1's recipe, the exchange field alone is worth 6.0% and the register path alone 8.0%, about twenty times the pair force's 0.3% in SR2 ([Fock_Mechanism_v2.1, §7.4](../Fock_Mechanism_v2.1_Principle_of_Operation.md#74-the-two-routes-compared-on-the-trained-models)). The arms with them, SR2-NP-NC-XF and SR2-NP-NC-RC, measure how much of the content term's value each route recovers, not whether. Two details make them informative:

- **The register path has 32 slots.** On the copy test with 32, 64, 128 and 192 random tokens, the exchange field should copy at every length and the register path should weaken beyond about 32. Both arms have since run. The field's best head finds the token to copy at 91 to 92% of the positions at every length. The register path's kernel finds it at 15% of the positions with 32 random tokens and at 2.4% with 192, and its copy is weak at every length ([10, §4](10_SR2_NP_NC_RC_Results.md#4-the-copy-test)).
- **The exchange field is a conservative attention.** An NC model with it in the pair slot reads the past by content only through an attention force, and its well bank gets moving-average context. It asks whether a conservative force can carry the reading by content that the content term gave the channels.

**Where the content goes.** The content term chooses what the well bank sees, at every layer. The registers' routes put content into the token's state instead, and the well bank sees it only through the moving averages of the next layer. At two layers, the first layer's wells then see only the moving averages. A route could recover the perplexity without restoring what the content term gave the wells, and how stiff the wells become tells the two apart (§7).

**The ladder as a research tool.** The arms rest on two properties of the conservative design:

- **Each mechanism is a separate term of one equation of motion,** with its own switch. Its share of each layer step can be measured.
- **A rung can start from exactly the function of the rung below.** The content term starts at zero, so a content-addressed model begins as the moving-average model. SR2-NC-PFK64 begins from SR2-NC's own starting weights. A gap between paired runs therefore belongs to one mechanism.

In a transformer, attention picks the earlier tokens, moves their content and mixes it, all in one block. It cannot be removed piece by piece in that way.

## 7. First readings

SR2-NC is finished. Its results are in [06_SR2_NC_Results.md](06_SR2_NC_Results.md); in short:

- **It settles at 75.54, against SR2's 58.32: 29.5% higher, 0.259 nats per token.** The gap opens after step 2,000 and grows in every phase of the learning rate: 0.105 nats at step 10,000, 0.208 at step 21,000, the last evaluation of the stable phase, and 0.259 settled. SR2-NP, trained without the pair force, stays within 0.01 nats of SR2 throughout. The content term was worth 0.022 nats when added to a trained model, and the pair force is worth 0.003 in SR2.
- **The pair force does not take over the reading by content.** Switching it off costs 0.130 nats per token at far recall positions, against 0.029 in SR2 (PF3 hits), and its router selects the right earlier token about twice as often as SR2's. But the model cannot copy a repeated random sequence at all, and switching the pair force off does not change that (PF4 and PF5 miss).
- **The second layer does almost nothing.** Run with the first layer alone, SR2-NC loses 0.025 nats, where SR2 loses 0.735. Its wells at layer 1 have no stiffness left: the median of $\omega \Delta t$, the angle a layer step turns along a well's direction, is 0.003 there, against 5.46 in SR2.
- **Set beside the arm with frozen closed-form tables,** the gap is the same size at equal steps to step 26,500 and larger after: 0.259 against 0.237 nats settled, for 0.24% of the trained parameters against half of them ([05_Against_the_Frozen_Tables_Arm.md](05_Against_the_Frozen_Tables_Arm.md)).
- **The exchange field over moving averages reaches SR2-NP's level.** SR2-NP-NC-XF settles at 58.78 against SR2-NP's 58.51, 0.0046 nats apart, after leading by up to 0.152 nats at step 6,500; SR2-NP closes the gap under the constant learning rate ([09](09_SR2_NP_NC_XF_Results.md)). Its wells stay soft, as SR2-NC's do.
- **The exchange field takes over the reading by content.** Switching it off costs 1.58 nats per far recalled token, almost all of it at layer 1, where three heads give the recalled token's earlier occurrence their largest weight in 12 to 13% of the far pairs (XF4 hits). On the copy test the same heads point at the token to copy at 82 to 92% of the positions, and the second copy costs about 6.2 nats, against about 9.0 in SR2 and SR2-NP and 12.3 in SR2-NC. The second layer's step is the field's push: the wells make 5% of it ([09, §4 to §6](09_SR2_NP_NC_XF_Results.md#4-the-copy-test)).
- **On the three tests of "conservative" the arm stands where SR2-NP does.** With the read held, each force is a gradient in the token's state. With the read following the token's own state, neither model's force is, and the departure is 0.7 to 2.8% of the work around a small loop in both ([09, §8](09_SR2_NP_NC_XF_Results.md#8-the-force-as-a-gradient-and-causality)).
- **The register path over moving averages does not reach SR2-NP's level.** SR2-NP-NC-RC settles at 64.06, 0.091 nats above SR2-NP (9.5%) and 0.086 nats above SR2-NP-NC-XF, which has the exchange field on the same base. It leads SR2-NP by up to 0.035 nats until step 10,000 and falls behind under the constant learning rate. It is behind the field from the step at which its read is fully open ([10](10_SR2_NP_NC_RC_Results.md)).
- **The register path reads by content, weakly.** Switching the read off costs 1.40 nats per far recalled token, and its kernel at layer 1 gives the recalled token's earlier occurrence the largest weight in 10.4% of the far pairs (RC4 hits, its second half within half a standard error of its bar). On the copy test the kernel finds the token to copy at 15% of the positions with 32 random tokens and at 2.4% with 192, and the second copy costs 11.2 to 11.7 nats, against about 6.2 with the field ([10, §4 and §5](10_SR2_NP_NC_RC_Results.md#4-the-copy-test)).
- **The read is outside the conservative step, and it makes the second layer's step.** Its increment is added after the integrator step and is not a gradient. At layer 0 it reads only the registers' trained starting vectors: a learned map of the token's own state, which costs 0.43 to 0.48 nats when switched off, at every kind of position ([10, §5, §6 and §8](10_SR2_NP_NC_RC_Results.md#5-recall-in-ordinary-text)).
- **At eight layers the exchange field over moving averages falls behind.** SR2-NP-NC-XF-L8 settles at 55.13 against SR2-NP-L8's 49.27, 0.112 nats apart, and is behind at every evaluation from step 2,000 (XL1 to XL4 miss). Six more layers are worth 0.064 nats to it and 0.172 to the model with content-addressed channels. Its wells stay soft and it loses less under a finer walk (XL5 and XL6 hit). By the rule set with the calls it is not trained at 2B tokens ([13](13_SR2_NP_NC_XF_L8_Results.md)).
- **Its field still does at eight layers what it did at two.** Switching the field off at every layer costs 1.46 nats per far recalled token, and the part specific to recall is 0.81 nats at both depths. No single layer's field is needed: off at one layer it costs at most 0.09 nats. The second copy of a repeated random sequence costs 4.7 to 5.6 nats, against 5.9 to 6.6 at two layers and 5.2 to 5.8 in SR2-NP-L8.
- **The gap at eight layers is not a deficit of recall.** On the same validation windows the field model is behind SR2-NP-L8 by 0.15 nats per token where nothing is recalled and by 0.13 where a token is recalled from 17 to 256 positions back. The two models recall at the same layers by different routes: SR2-NP-L8's channels hand its wells the recalled token at layers 2 to 6 (0.29 nats per far recalled token over the single-layer cuts), the field model's channels do at none (0.014), and its field pushes the token into the state instead. The cause of the gap is not established; the readings are in [13, §4 to §9](13_SR2_NP_NC_XF_L8_Results.md#4-the-eight-layers) and the arms that would split it in [12](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md).
- **What is still open.** SR2-NC against SR2 measures the content term with the pair force present. How much of the gap the pair force makes up is PF1 and PF2, which need SR2-NP-NC. The same arm is the base of both routes: XF1, XF2, the first half of XF5, RC1, RC2 and RC5 wait for it.

## 8. Notes and files

- [01_Design_and_Calls.md](01_Design_and_Calls.md): the factorial of the content term and the pair force; what the pair force can read and write; the readings; baselines on SR2 and SR2-NP; the calls PF1 to PF5
- [02_Top_K_64_Arm.md](02_Top_K_64_Arm.md): SR2-NC-PFK64; the CPU build check; the calls PK1 to PK4; the stop rule at step 15,000; the run and the readings at step 15,000
- [03_Conservative_Attention_Arm.md](03_Conservative_Attention_Arm.md): SR2-NP-NC-XF, the exchange field in the pair slot; the CPU build check; the calls XF1 to XF5
- [04_Content_Routes_Compared.md](04_Content_Routes_Compared.md): the routes to earlier tokens compared: which contains which, and what each has been measured to be worth
- [05_Against_the_Frozen_Tables_Arm.md](05_Against_the_Frozen_Tables_Arm.md): SR2-NC's gap beside the frozen-tables arm's, in nats, in training steps and per trained parameter
- [06_SR2_NC_Results.md](06_SR2_NC_Results.md): SR2-NC's results: the gap over the run, the calls scored, the copy test, the recall probe, the diagnostic cells, the ablations
- [07_Register_Path_Arm.md](07_Register_Path_Arm.md): SR2-NP-NC-RC, the register path in the content term's place; the CPU build check; the read-off switch and the kernel; the calls RC1 to RC5
- [08_Conservative_Attention_at_Eight_Layers.md](08_Conservative_Attention_at_Eight_Layers.md): SR2-NP-NC-XF-L8; the CPU build check; the calls XL1 to XL6 and the rule for a 2B run
- [09_SR2_NP_NC_XF_Results.md](09_SR2_NP_NC_XF_Results.md): SR2-NP-NC-XF's results: the gap over the run, the calls scored, the copy test, the recall probe, the two layers, the three tests of "conservative"
- [10_SR2_NP_NC_RC_Results.md](10_SR2_NP_NC_RC_Results.md): SR2-NP-NC-RC's results: the gaps over the run, the calls scored, the copy test, the recall probe, the two layers, the read against the test of a gradient
- [11_The_Budget_of_a_Moving_Average_Bank.md](11_The_Budget_of_a_Moving_Average_Bank.md): what a bank of moving averages can hold of its window, beside a content-addressed read
- [12_Testing_the_Cause_of_the_Eight_Layer_Gap.md](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md): the plan for finding why the field model gains less from depth; the arms SR2-NP-XF-L8 and SR2-NP-NC-L8
- [13_SR2_NP_NC_XF_L8_Results.md](13_SR2_NP_NC_XF_L8_Results.md): SR2-NP-NC-XF-L8's results: the gap over the run, the calls scored, the eight layers, the copy test, the recall probe on both eight-layer models, the channels, the force as a gradient
- [Context_Mixing_Mechanisms_in_the_Conservative_Framework.md](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md), §3.2 and §8: the two kinds of channel as first defined, with the derivations used in §4
- [Fock_Mechanism_v2.1_Principle_of_Operation.md](../Fock_Mechanism_v2.1_Principle_of_Operation.md): the particle registers' routes
- [The_Mixture_Pair_Force_Arm.md](../mean_field/The_Mixture_Pair_Force_Arm.md): the mixture pair force
- [`channel_weights_at_recall.py`](../../notebooks/conservative_arch/scaleup/debug/channel_weights_at_recall.py) and [`_make_context_channels_figs.py`](../figures/_make_context_channels_figs.py): the readout and the figure of §4.5
- Settings: [`sr2_nc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_nc.py), [`sr2_np_nc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc.py), [`sr2_nc_pfk64.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_nc_pfk64.py), [`sr2_np_nc_xf.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_xf.py), [`sr2_np_nc_rc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_rc.py); results in [`results/pair_force_without_content/`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/)
