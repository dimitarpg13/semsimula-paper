# Testing the Cause of the Eight-Layer Gap

**What this note is.** A plan. At two layers a model with moving-average context channels and the exchange field is level with the model whose channels read by content. At eight layers it falls behind. This note states the explanations of that gap in a form that readings and trained arms can tell apart, lists the readings on the two trained models, designs the arms, and proposes calls.

**Status 2026-12-31.** SR2-NP-NC-XF-L8 has finished: it settles at 55.13 against SR2-NP-L8's 49.27, 0.112 nats apart ([13](13_SR2_NP_NC_XF_L8_Results.md)). §2 states the problem as it stood at step 19,500 of that run, from its training log; the settled figures are in 13. The readings of §5 are taken, except the content term off at one layer of SR2-NP-L8, and are in 13, §4 to §7. The arms of §6 are set up and checked on CPU; none has run. The author confirmed the calls of §9 and the names of the new arms on 2026-12-31, before any of them ran. The arm of §7 has no code yet.

**Summary.** Six more layers are worth 0.18 nats to SR2-NP and 0.02 nats to SR2-NP-NC-XF at the same training steps (§2). The explanations differ in what they say of two models that have not been trained: the eight-layer model with moving-average channels and no field, and the eight-layer model with both the content term and the field. Those two arms need no new code and decide between the explanations (§6). A third arm, which hands the field's read to the well bank, tests the mechanism and runs only if the first two call for it (§7).

## Contents

1. [Terms](#1-terms)
2. [The problem](#2-the-problem)
3. [What is established and what is not](#3-what-is-established-and-what-is-not)
4. [Four explanations](#4-four-explanations)
5. [Step 1: readings on the two trained models](#5-step-1-readings-on-the-two-trained-models)
6. [Step 2: the content term and the field, each on and off](#6-step-2-the-content-term-and-the-field-each-on-and-off)
7. [Step 3: the field's read handed to the well bank](#7-step-3-the-fields-read-handed-to-the-well-bank)
8. [Step 4: the slowest decay held](#8-step-4-the-slowest-decay-held)
9. [The calls](#9-the-calls)
10. [Order, card and time](#10-order-card-and-time)
11. [Caveats](#11-caveats)
12. [Files](#12-files)

## 1. Terms

- **Context channel.** One of the five weighted averages of the states up to a token that the well bank is handed at each layer ([00, §4](00_Context_Channels_Without_the_Content_Term.md#4-the-two-context-channels)). A **moving-average** channel has weights fixed by the distance alone, with a learned decay. A **content-addressed** channel adds a term that depends on the token's query and the source's key, the **content term**.
- **Well bank.** The potential $V_\theta$ whose gradient in the token's state, at a fixed context, is the main force of a layer. It reads the token's state and the five summaries.
- **Exchange field.** A conservative attention: 8 heads, routing weights from a softmax over query and key maps of the token states, and a force on the token that is a learned linear map of the sources it selects ([03, §1](03_Conservative_Attention_Arm.md#1-the-arm)). Its four maps are one set, used by every layer.
- **The field's read.** For a token, the 8 heads' weighted sums of the sources' value vectors, 8 times 48 numbers. The field's force is one linear map of it.
- **Gain from depth.** The log perplexity of the two-layer model minus that of the eight-layer model of the same family, in nats, at the same training step or at the settled level. The two share the seed, the batches, the schedule and the total integration time of 8.
- **Paired gap.** The log perplexity of one model minus another's at the same evaluation step, on the same evaluation batches.
- **Twin.** Two models that differ by one switch and share everything else.

The models:

| name | layers | channels | exchange field | status |
| --- | ---: | --- | --- | --- |
| [SR2-NP](../../EXPERIMENTS.md#sr2-np) | 2 | content-addressed | no | settled 58.51 |
| [SR2-NP-NC-XF](09_SR2_NP_NC_XF_Results.md) | 2 | moving averages | yes | settled 58.78 |
| [SR2-NC](06_SR2_NC_Results.md) | 2 | moving averages | no, with the routed pair force | settled 75.54 |
| SR2-NP-NC | 2 | moving averages | no | designed in [01](01_Design_and_Calls.md), not trained |
| [SR2-NP-L8](../../EXPERIMENTS.md#sr2-np-l8) | 8 | content-addressed | no | settled 49.27 |
| [SR2-NP-NC-XF-L8](08_Conservative_Attention_at_Eight_Layers.md) | 8 | moving averages | yes | settled 55.13 ([13](13_SR2_NP_NC_XF_L8_Results.md)) |
| SR2-NP-NC-L8 | 8 | moving averages | no | set up here, not trained |
| SR2-NP-XF-L8 | 8 | content-addressed | yes | set up here, not trained |

## 2. The problem

**The gap.** SR2-NP-NC-XF-L8 and SR2-NP-L8 see the same batches and the same evaluation batches. So do their two-layer versions.

| training step | SR2-NP-NC-XF-L8 | SR2-NP-L8 | paired gap, nats | SR2-NP-NC-XF, 2 layers | SR2-NP, 2 layers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 158.05 | 157.12 | +0.006 | 147.36 | 152.95 |
| 6,000 | 91.51 | 86.00 | +0.062 | 89.05 | 101.01 |
| 10,000 | 77.91 | 70.30 | +0.103 | 77.62 | 86.00 |
| 15,000 | 71.89 | 63.50 | +0.124 | 72.84 | 76.30 |
| 19,500 | 68.00 | 59.62 | +0.132 | 69.60 | 71.21 |

Means over the evaluations of three stretches of the run, in nats:

| steps | paired gap at 8 layers | paired gap at 2 layers | gain from depth, SR2-NP | gain from depth, SR2-NP-NC-XF |
| --- | ---: | ---: | ---: | ---: |
| 2,000 to 10,000 | +0.053 | −0.110 | 0.135 | −0.028 |
| 10,500 to 14,500 | +0.108 | −0.069 | 0.183 | +0.006 |
| 15,000 to 19,500 | +0.123 | −0.035 | 0.177 | +0.020 |

1. **At two layers the field model leads for most of the run and ends level.** At eight layers it never leads after step 1,500, and the gap has grown at every stretch.
2. **The field model gains almost nothing from depth.** Over steps 15,000 to 19,500 six more layers are worth 0.177 nats to SR2-NP and 0.020 to SR2-NP-NC-XF. Until step 10,000 the eight-layer field model is behind its own two-layer version. At the settled level SR2-NP's gain is 0.172 nats (58.51 to 49.27) and the field model's 0.064 (58.78 to 55.13).
3. **The gap is the missing gain.** At step 19,500 the gap at eight layers, 0.132 nats, is the two-layer gap of −0.023 nats plus the difference between the two gains from depth: 0.178 for SR2-NP and 0.023 for the field model.

So the question is not only why one eight-layer model is behind another. It is why depth pays for the model whose well banks are handed content-addressed summaries and not for the model whose well banks are handed moving averages, with a field beside them.

**An earlier reading of the same kind.** In SR2-NC, the two-layer model with moving-average channels and no field, the second layer is idle: run with its first layer alone the model loses 0.025 nats, the second layer's step is 0.135 of the state's length against 0.72 to 0.75 in the other models, and the wells of the second layer are flat ([09, §6](09_SR2_NP_NC_XF_Results.md#6-the-two-layers)). In SR2-NP-NC-XF the second layer is the field's: the wells make 5% of its step.

## 3. What is established and what is not

**Established** ([11](11_The_Budget_of_a_Moving_Average_Bank.md)):

- A bank of five moving averages holds five tokens' worth of its window for the best linear read, whatever the decays, and for Gaussian states for every read. The trained banks spend half of that on the last eight tokens.
- A content-addressed channel returns a chosen token from any distance once its logit leads by enough, and one such channel suffices on a lookup among 128 items where five moving averages return the mean.
- Changing the decays moves the budget and does not enlarge it.

**Not established:**

- **That this is why the eight-layer model falls behind.** The identity is about one bank read once. It does not bound a stack of layers, and a token's state at a later layer already holds a function of its neighbours.
- **That the field cannot stand in for the content term at depth.** SR2-NP-NC-XF-L8 has a read by content, and at two layers that read was enough.
- **The size of anything.** The identity gives the kind of the cost of moving averages, not how many nats it is in a trained model.

## 4. Four explanations

They are not exclusive; the arms give each a share.

**A. What the well bank is handed.** At every layer of SR2-NP-L8 the well bank is handed five summaries that the token's own query chose, and the choice is made again at each layer from the state the layers below produced. In SR2-NP-NC-XF-L8 it is handed five moving averages, whose weights are the same at every layer and for every token. What the field reads reaches a well bank only as a change of the token's own state, added to what the state already carries, one layer later. On this reading a well bank fed moving averages has little left to do after the first layer, as SR2-NC's idle second layer suggests, and six more layers add six such well banks.

**B. The field at depth.** The wells have parameters of their own at each layer, the depth code; the field's read and write are one set of maps for all eight layers. At two layers the field took a layer over, making 95% of its step. On this reading the field does at two layers what it can do, further layers repeat one linear write, and where it dominates a layer the well bank is passed by. The moving averages would then not be the cause: the same field beside content-addressed channels would cost as well.

**C. Training.** Two things in the run differ from SR2-NP-L8's. The slowest channel's decay has moved from 0.995 to 0.999; at step 8,400 its decay length was 1,494 tokens, about three training windows, so that channel is the mean of the window. And the field's parameters, in their own clip group, carry most of the gradient norm in the log. On this reading other settings would close the gap. By [11](11_The_Budget_of_a_Moving_Average_Bank.md) the first cannot add budget, which makes a gain from holding that decay unlikely, not impossible.

**D. One seed.** Every model here was trained once. No eight-layer pair has a second seed, and gaps below about 0.03 nats are not resolved by one. The gap is four times that.

What each says of the two models that have not been trained:

| explanation | SR2-NP-NC-L8: moving averages, no field | SR2-NP-XF-L8: content term and field |
| --- | --- | --- |
| A | gains little from depth, like the field model | at SR2-NP-L8's level or below it |
| B | gains from depth | behind SR2-NP-L8, as the field model is |
| C | no statement; step 4 tests it | no statement |
| D | no statement | no statement |

## 5. Step 1: readings on the two trained models

No training. Each reading is taken on the best checkpoint of SR2-NP-NC-XF-L8, and on SR2-NP-L8's where it had not been taken. All but one are taken and are in [13](13_SR2_NP_NC_XF_L8_Results.md); the content term off at one layer of SR2-NP-L8 needs a switch that is not written. They show a field that is used at every layer with no layer taken over, a gap that is as large at control positions as at recall positions, and channels that hand SR2-NP-L8's wells the recalled token at layers 2 to 6 where the field model's do at none ([13, §9](13_SR2_NP_NC_XF_L8_Results.md#9-reading)).

| reading | tool | what it shows |
| --- | --- | --- |
| who makes each layer's step | cell 6b-12 of the ladder notebook: the share of each layer's step the wells do not make | which of the eight layers are the field's and which the wells' |
| the length of each layer's step and the stiffness of its wells | cells 6b-9 and 6b-13 | whether later well banks are idle, as SR2-NC's second layer is |
| the field scaled down, and switched off at each layer | cell 6b-6 and the [recall pathway probe](../depth_ladder/Recall_Pathway_Probe.md) | at which layers the field is used, at recall positions and elsewhere |
| the earlier occurrence removed from the channels at each layer | the recall pathway probe, both models | at which layers SR2-NP-L8's wells are handed the recalled token |
| the copy test | [`copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py) | whether the field still finds and copies at eight layers; SR2-NP-L8 reads 5.2 to 5.8 nats |
| the paired gap by kind of position | new: the per-token loss of both models on the same validation windows, split into far recall, near recall and control positions as the probe defines them | whether the gap sits where a token is recalled or at every position |
| the content term off at one layer of SR2-NP-L8 | new: the channels of that layer computed without the content term, with their trained decays | what the trained wells lose at each layer when handed moving averages |
| flow | cell 6b-7 | R7 of [08](08_Conservative_Attention_at_Eight_Layers.md), for XL6 |

**What these can decide.** They locate the difference layer by layer. Wells that make most of the step at the seven layers before the last would speak against the second half of B. A gap that sits at control positions would say that the loss is not a failure to find or copy an earlier token. A later-layer cut of the content term that costs SR2-NP-L8 much would show that its wells use content-chosen summaries where the field model's have none.

**What they cannot decide.** A cut at inference measures how much a trained model leans on a mechanism. It does not measure what another model would have reached in training. The cause needs the arms.

No call is made on these readings.

## 6. Step 2: the content term and the field, each on and off

**The four models.** With SR2-NP-L8 and SR2-NP-NC-XF-L8, two more arms complete a square at eight layers and 0.53B tokens:

| | no field | exchange field |
| --- | --- | --- |
| **moving-average channels** | SR2-NP-NC-L8, to train | SR2-NP-NC-XF-L8, 55.13 |
| **content-addressed channels** | SR2-NP-L8, 49.27 | SR2-NP-XF-L8, to train |

Write $\ell$ for the log of a model's settled perplexity. The square gives four differences, each between twins:

$$\ell(\text{NC}) - \ell(\text{NP}), \qquad \ell(\text{NC-XF}) - \ell(\text{XF}), \qquad \ell(\text{NC}) - \ell(\text{NC-XF}), \qquad \ell(\text{NP}) - \ell(\text{XF}),$$

where NP stands for SR2-NP-L8, NC for SR2-NP-NC-L8, NC-XF for SR2-NP-NC-XF-L8 and XF for SR2-NP-XF-L8. In order: the value of the content term without the field, its value beside the field, the value of the field over moving averages, and the value of the field beside the content term. The second is the direct test of whether the moving-average channels are what SR2-NP-NC-XF-L8 lacks: the field is held fixed and only the kind of channel changes.

**SR2-NP-XF-L8.** SR2-NP-NC-XF-L8 with `XI_CONTENT_ROUTE` at its default. The field is unchanged. 77,183,889 parameters: SR2-NP-L8's 76,594,057 and the field's 589,832. Settings: [`sr2_np_xf_l8.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_xf_l8.py).

**SR2-NP-NC-L8.** SR2-NP-L8 with `XI_CONTENT_ROUTE = False`. Nothing in it reads an earlier token by content at any layer. 76,409,737 parameters. Settings: [`sr2_np_nc_l8.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_l8.py).

**The two-layer twin.** The gain from depth of the model with neither read needs SR2-NP-NC at two layers, designed in [01](01_Design_and_Calls.md) and not trained. Until it is, SR2-NC's 75.54 stands in for it; the routed pair force that separates the two is worth 0.3% in SR2. Training it also decides the calls of the series that wait for it: PF1, PF2, XF1, XF2, the first half of XF5, RC1, RC2 and RC5.

**Checks on CPU.** Both arms build through the ladder notebook's own cells at fresh initialisation.

| check | SR2-NP-L8 | SR2-NP-NC-L8 | SR2-NP-NC-XF-L8 | SR2-NP-XF-L8 |
| --- | ---: | ---: | ---: | ---: |
| parameters | 76,594,057 | 76,409,737 | 76,999,569 | 77,183,889 |
| loss at the starting weights, 2 sequences of 512 | 7.6101 | 7.6100 | 7.6081 | 7.6092 |
| memory kept for the backward without layer recompute, scaled to 16 sequences | 38.0 GiB | 37.8 GiB | 41.4 GiB | 41.6 GiB |

For SR2-NP-XF-L8 the check also finds: the content term present and starting at zero; the field acting from the first step (zeroing its readout moves the logits by up to 0.54); causality exact in evaluation and in training mode; and the same loss and gradient with layer recompute as without it. The first three columns are from the build check of [08, §3](08_Conservative_Attention_at_Eight_Layers.md#3-checks-on-cpu).

**What the outcomes would mean.** Two readings carry the decision: the gain from depth of the model with neither read, and the level of the model with both.

| SR2-NP-NC-L8 gains from depth | SR2-NP-XF-L8 reaches SR2-NP-L8's level | reading |
| --- | --- | --- |
| little | yes | A. Well banks fed moving averages cannot use depth, with or without a field; with content-addressed summaries they can. |
| as SR2-NP does | yes | The field and moving-average wells fail together: the wells can use depth alone, lose that beside the field, and keep it once the channels read by content. Step 3 says whether handing the wells the read repairs it. |
| as SR2-NP does | no | B. The field costs at depth whatever the channels. The moving averages are not the cause. |
| little | no | A and B both. |

## 7. Step 3: the field's read handed to the well bank

**When it runs.** Only if the model with both reads closes at least half of the gap (BR3 of §9). If it does not, the moving averages are not the cause and this arm has nothing to test.

**The arm.** SR2-NP-NC-XF-L8 with one addition: at each layer the well bank is handed a sixth input beside the five moving averages, the field's read at that layer. The field's force on the token stays. The same read then lands in two places, and against SR2-NP-NC-XF-L8 only the second landing site differs.

**The footing.** The well bank's force stays the gradient of $V_\theta$ in the token's state at a fixed context, as it is when the context is five content-addressed summaries. The sixth input is part of that context. The live gradient path through the summaries covers it, so the loss reaches the field's routing through the wells as well as through the force.

**Two forms of the sixth input**, to be chosen after step 1:

- **The read itself**, 8 heads of 48 numbers: exactly what the force is a linear map of.
- **The average of the earlier states under the mean of the heads' weights**: a summary of the channels' own form, with weights chosen by content.

**What changes in the code.** The well bank reads the flattened summaries through its own linear maps ([`model_structured_vtheta_multixi.py`](../../notebooks/conservative_arch/parf/model_structured_vtheta_multixi.py)), so those maps widen from five summaries to six. If the new columns start at zero the arm starts from SR2-NP-NC-XF-L8's function. Before it runs: the build, the force as a gradient at fixed context, causality in both modes, layer recompute, and the memory and time of a step.

**What the outcomes would mean.**

- **It closes the gap.** A well bank needs one content-chosen input, and where the read lands is what separated the two models.
- **It does not, and the model with both reads did.** Five content-addressed channels give the wells something one read does not: five reads at five ranges, or a choice that includes the token itself.

Its calls are proposed when its form is fixed, before it runs.

## 8. Step 4: the slowest decay held

A control for explanation C. SR2-NP-NC-XF-L8 with the decay of its slowest channel held at its starting value of 0.995, the other four learned, run to step 10,000, where the gap to SR2-NP-L8 is already 0.10 nats. It is paired with SR2-NP-NC-XF-L8 by step. It needs a switch that holds chosen decays. It has the lowest priority: [11](11_The_Budget_of_a_Moving_Average_Bank.md) says a decay moves budget and adds none.

## 9. The calls

Proposed and confirmed by the author on 2026-12-31, before the arms run. Each with the probability given when it was proposed. The settled perplexity is the mean of the last three evaluations.

| call | statement | probability |
| --- | --- | ---: |
| BR1 | SR2-NP-XF-L8 settles within 2% of SR2-NP-L8: at or below 50.26 | 65% |
| BR2 | it settles at or below SR2-NP-L8's 49.27 | 40% |
| BR3 | it closes at least half of SR2-NP-NC-XF-L8's settled gap to SR2-NP-L8, in nats | 80% |
| TN1 | SR2-NP-NC-L8 settles at least 0.10 nats above SR2-NP-NC-XF-L8 | 85% |
| TN2 | its gain from depth is below half of SR2-NP's 0.172 nats: with SR2-NC standing in for the two-layer twin, it settles at or above 69.32 | 60% |
| DH1 | with the slowest decay held, the mean paired gap to SR2-NP-NC-XF-L8 over steps 8,000 to 10,000 is within 0.02 nats of zero | 70% |

**Why these numbers.** BR1 and BR3 rest on explanation A and on the field's record beside the content term, where it added 0.062 nats at two layers on another recipe ([04, §5](04_Content_Routes_Compared.md#5-what-each-route-has-been-measured-to-be-worth)); what holds them down is that no model with the field has gained from depth. BR2 asks the field to add at eight layers, where additions have shrunk before. TN1 holds on either reading of the twin: if it gains from depth as SR2-NP does it settles near 63.6, about 0.12 nats above the field model's likely level, and if it gains little it is further off. That level is 56 to 57 if the decay phase brings the field model the 0.16 to 0.18 nats it brought the three finished models. TN2 is explanation A's own prediction, a little above even because SR2-NC's second layer is idle and the field model gains 0.02 nats from depth; a causal stack of fixed averages can still build features of its neighbourhood, which is what holds it down. DH1 follows [11](11_The_Budget_of_a_Moving_Average_Bank.md).

**The calls of [08](08_Conservative_Attention_at_Eight_Layers.md) are not scored here.** They are scored when the run ends. XL4's quantity is already complete: the mean paired gap over steps 2,000 to 10,000 is +0.053 nats, where the call needs −0.05 or lower.

## 10. Order, card and time

| step | what | training | card |
| --- | --- | --- | --- |
| 1 | readings on the two trained models | none | the session of the finished run, then CPU |
| 2a | SR2-NP-XF-L8 | about 22 hours | A100 80 GB |
| 2b | SR2-NP-NC-L8 | about 21 hours | A100 80 GB |
| 2c | SR2-NP-NC, two layers | about 6.5 hours | A100 40 GB |
| 3 | the field's read handed to the well bank, if BR3 hits | about 22 hours, after the code and its checks | A100 80 GB |
| 4 | the slowest decay held, to step 10,000 | about 7 hours | A100 80 GB |

- **The times** are SR2-NP-NC-XF-L8's 2.45 s per step for the arms with the field, and SR2-NP-L8's 2.41 s scaled by the CPU ratio 0.96 for the twin. On a 40 GB card the eight-layer arms need layer recompute and take about 1.5 times as long.
- **2a comes first** because it is the direct test and it gates step 3.
- **2c fits a smaller card** beside any of the others.

## 11. Caveats

- **One seed** for every model, trained and planned.
- **§2 reads the gap during the stable phase of the schedule.** The run has since settled: the gap is 0.112 nats and the field model's gain from depth 0.064 nats against SR2-NP's 0.172 ([13, §2](13_SR2_NP_NC_XF_L8_Results.md#2-value-the-settled-level-and-the-gap-over-the-run)). The decay phase narrowed the gap, from 0.136 nats at its first evaluation to 0.112.
- **The starts differ.** The notebook builds each model before it seeds the generator, so no two runs start from the same weights, with or without the field; all see the same batches.
- **The square has one seed in each corner,** so an interaction below about 0.03 nats is not resolved.
- **Step 3 changes the parameter count,** by the well bank's maps from the sixth input. Its reading is against a 0.13-nat gap, not a matched-parameter comparison.
- **Explanation A is stated for these models.** That a well bank fed moving averages has little to do after the first layer is a reading of SR2-NC's second layer and of the field model's gain from depth, not a result of [11](11_The_Budget_of_a_Moving_Average_Bank.md).

## 12. Files

- Settings: [`sr2_np_xf_l8.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_xf_l8.py), [`sr2_np_nc_l8.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_l8.py), and for the two-layer twin [`sr2_np_nc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc.py)
- Build check of SR2-NP-XF-L8: [`verify_np_exchange_l8_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_np_exchange_l8_build.py) and its [output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_np_exchange_l8_build_output.txt); of the other three eight-layer models: [`verify_nc_exchange_l8_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_nc_exchange_l8_build.py) and its [output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_nc_exchange_l8_build_output.txt)
- The field's code: [`parf/model_xi_attention.py`](../../notebooks/conservative_arch/parf/model_xi_attention.py); the layer step that adds its force: [`parf/model_parf_multixi.py`](../../notebooks/conservative_arch/parf/model_parf_multixi.py)
- The eight-layer arm and its calls: [08](08_Conservative_Attention_at_Eight_Layers.md); the two-layer results: [09](09_SR2_NP_NC_XF_Results.md); the budget of a bank: [11](11_The_Budget_of_a_Moving_Average_Bank.md)
- Training logs: those of SR2-NP-L8, SR2-NP-NC-XF-L8 and the two-layer models are in their results folders under [`scaleup/results/`](../../notebooks/conservative_arch/scaleup/results/)
