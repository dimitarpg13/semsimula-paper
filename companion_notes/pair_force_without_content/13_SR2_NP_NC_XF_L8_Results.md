# SR2-NP-NC-XF-L8: Results of the Training Run

**What this note is.** The result of training SR2-NP-NC-XF-L8, the eight-layer model whose only read of earlier tokens by content is the exchange field, a conservative attention, over context channels that are moving averages. It gives the settled level and the gap to SR2-NP-L8 over the run, scores the calls XL1 to XL6, and reads the best checkpoint layer by layer, beside SR2-NP-L8's on the same tokens. The design, the readings' definitions and the calls are in [08_Conservative_Attention_at_Eight_Layers.md](08_Conservative_Attention_at_Eight_Layers.md); the plan for finding the cause of the gap is in [12_Testing_the_Cause_of_the_Eight_Layer_Gap.md](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md).

**Status 2026-12-31.** Training is finished, the best checkpoint is read on CPU beside SR2-NP-L8's, and the model is published: [the model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-attention-potential-rfqk-norc-nophi-xinc-sr2), in [the collection on channels without the content term](https://huggingface.co/collections/dimitarpg13/semantic-simulation-gen-3-channels-without-content-term-6b333f885bd22c6b4909f619).

- **XL1, XL2 and XL3 miss.** The arm settles at 55.13 against SR2-NP-L8's 49.27: 0.112 nats apart, 11.9% above. At two layers the same pair of models is 0.005 nats apart.
- **XL4 misses.** There is no early lead at eight layers: over steps 2,000 to 10,000 the arm is behind by 0.053 nats on average.
- **XL5 and XL6 hit.** The wells stay softer than SR2-NP-L8's (a median stiffness of 0.82 against 1.58), and the model loses less when its layers are walked in finer steps (0.242 nats at 12 steps against 0.282).
- **The run at 2B tokens is not made,** by the rule confirmed with the calls: it depended on XL1.
- **Depth is worth 0.064 nats to this model and 0.172 to the model with content-addressed channels.** The gap at eight layers is that difference.
- **The gap is not a deficit of recall.** The arm copies a repeated random sequence better than SR2-NP-L8 (4.7 to 5.6 nats against 5.2 to 5.8), and on the same validation windows it is behind by as much where nothing is recalled (0.15 nats per token) as where a token is (0.13).
- **The two models recall at the same layers by different routes.** SR2-NP-L8's channels hand its wells the recalled token at layers 2 to 6. The arm's channels do at none, and its field pushes the token into the state at those layers.
- **The cause of the gap is not assigned.** Two mechanisms differ between the two models, and the two arms that would split it have not run (§9, §10).

## Contents

1. [The run](#1-the-run)
2. [Value: the settled level and the gap over the run](#2-value-the-settled-level-and-the-gap-over-the-run)
3. [The calls](#3-the-calls)
4. [The eight layers](#4-the-eight-layers)
5. [The copy test](#5-the-copy-test)
6. [Recall in ordinary text](#6-recall-in-ordinary-text)
7. [The channels](#7-the-channels)
8. [The force as a gradient, and causality](#8-the-force-as-a-gradient-and-causality)
9. [Reading](#9-reading)
10. [Still to read](#10-still-to-read)
11. [Caveats](#11-caveats)
12. [Files](#12-files)

## 1. The run

32,500 steps of 32 sequences of 512 tokens, 0.53B tokens of OpenWebText, with the batches, the evaluation windows and the schedule of SR2-NP-L8. 76,999,569 parameters, 405,512 more than SR2-NP-L8.

- **Two sessions.** The first ran to step 27,600 on an A100 80 GB without layer recompute in training, at 2.46 s per step with the evaluations and a peak of 47.4 GB. It was cut when the compute allowance ran out. The second resumed from the checkpoint of step 27,500 on an A100 40 GB with layer recompute, at 3.98 s per step and a peak of 19.8 GB. The resume restores the weights, the optimizer state and the batch sampler, and the first logged loss after it, 4.0921 at step 27,550, equals the first session's at that step. Layer recompute changes the time and the memory, not the arithmetic ([08, §3](08_Conservative_Attention_at_Eight_Layers.md#3-checks-on-cpu)).
- **The start is close to SR2-NP-L8's.** The first logged losses are 7.6179, 7.4655 and 7.2764 at steps 50, 100 and 150, against 7.6198, 7.4840 and 7.3189.
- **No skipped step and no watchdog trigger.**
- **The gradient of the field's parameters is large.** The log reports the norm of the whole gradient before clipping, and the group of parameters with the largest norm. The total is above 1.0 at 395 of the 650 logged steps (median 1.28, largest 3.52 at step 19,200); SR2-NP-L8's never exceeds 0.97 (median 0.35). From step 3,300 on, the largest group at every logged step is the field's, which carries 94% of the total norm in the constant-rate phase and 98% in the decay. Its norm grows through the run: a median of 0.3 over steps 1,650 to 5,000, 0.5 to step 10,000, 0.9 to step 15,000, 1.4 to step 21,100 and 1.4 to 1.6 in the decay. At two layers the same group stays at 0.2 to 0.3 and carries about 55% of the total.
- **The field's group is clipped at most steps.** The field's parameters form their own clipping group with a threshold of 0.3 (`RELAX_FIELD_CLIP = 0.3`), so from about step 5,000 their gradient is scaled down at every step, by a factor that reaches 5. AdamW divides each parameter's step by the root of the running mean of its squared gradient, so a rescaling by a constant factor leaves the update unchanged; a factor that varies from step to step changes the weight the steps have in the running means. Whether the clip costs this model anything has not been tested ([12, §4](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md#4-four-explanations), explanation C).
- **Causal throughout.** The leak monitor is clean at all seven audits (steps 5,000 to 30,000 and 32,500), with a largest change of an earlier logit of exactly 0. The causal probe and the trained leak probe at steps 10,000, 20,000 and 30,000 move no earlier logit.

## 2. Value: the settled level and the gap over the run

The settled perplexity is the mean of the last three evaluations.

| model | layers | channels | read by content | steps 31,500, 32,000, 32,500 | settled |
| --- | ---: | --- | --- | --- | ---: |
| SR2-NP-NC-XF-L8 | 8 | moving averages | the exchange field | 55.18, 55.22, 54.99 | 55.13 |
| [SR2-NP-L8](../../EXPERIMENTS.md#sr2-np-l8) | 8 | content-addressed | the channels' content term | 49.25, 49.36, 49.19 | 49.27 |
| [SR2-NP-NC-XF](09_SR2_NP_NC_XF_Results.md) | 2 | moving averages | the exchange field | 58.76, 58.94, 58.64 | 58.78 |
| [SR2-NP](../../EXPERIMENTS.md#sr2-np) | 2 | content-addressed | the channels' content term | 58.45, 58.54, 58.55 | 58.51 |
| [FF14](../../EXPERIMENTS.md#ff14) | 8 | a transformer of the same width, depth and parameter count | attention | | 44.07 |

- **The arm settles 0.112 nats above SR2-NP-L8,** a ratio of 1.119. Its best evaluation is 53.30 at step 31,000, where SR2-NP-L8 has its best too (47.43): that evaluation window reads low for every model that shares it.
- **Against FF14 it is 0.224 nats above,** twice SR2-NP-L8's 0.112.
- **Against its own two-layer version it is 0.064 nats below.** The gain from depth, the log of the two-layer model's settled perplexity less the eight-layer model's, is 0.064 nats for the model with moving-average channels and the field and 0.172 for the model with content-addressed channels. The two-layer models are 0.005 nats apart, so the gap at eight layers is the difference of the two gains.

**The gap over the run.** The two eight-layer models are evaluated on the same windows at the same steps, and so are the two two-layer models. With $L$ the validation loss, the paired gap at evaluation step $n$ is

$$g(n) = L_{\text{XF-L8}}(n) - L_{\text{SR2-NP-L8}}(n),$$

positive when the arm is behind. The figure shows it beside the same gap of the two-layer pair.

![The paired gap of the model with moving-average channels and the exchange field against the model with content-addressed channels, at eight layers and at two](../figures/pair_force_without_content/xf_l8_paired_gap.png)

| steps | learning rate | evaluations | mean gap at eight layers (nats) | mean gap at two layers (nats) |
| --- | --- | ---: | ---: | ---: |
| 500 to 1,500 | warm-up | 3 | −0.014 | −0.002 |
| 2,000 to 10,000 | constant | 17 | +0.053 | −0.110 |
| 10,500 to 21,000 | constant | 22 | +0.118 | −0.047 |
| 21,500 to 32,500 | decay | 23 | +0.125 | −0.003 |

| step | SR2-NP-L8 | SR2-NP-NC-XF-L8 | gap (nats) |
| ---: | ---: | ---: | ---: |
| 500 | 501.33 | 480.18 | −0.043 |
| 2,000 | 157.12 | 158.05 | +0.006 |
| 5,000 | 94.44 | 98.36 | +0.041 |
| 10,000 | 70.30 | 77.91 | +0.103 |
| 15,000 | 63.50 | 71.89 | +0.124 |
| 21,500 | 58.54 | 67.09 | +0.136 |
| 25,000 | 55.06 | 62.66 | +0.129 |
| 30,000 | 49.34 | 55.23 | +0.113 |
| settled | 49.27 | 55.13 | +0.112 |

1. **The arm is ahead at 2 of the 65 evaluations,** steps 500 and 1,500. At two layers the same model is ahead at 56.
2. **The gap opens under the constant learning rate.** It is 0.04 nats at step 5,000 and 0.10 at step 10,000, and it peaks at 0.136 at step 21,500, the first evaluation of the decay.
3. **The decay closes a part of it.** From the mean of the evaluations at steps 19,000 to 21,000 to the settled level the arm gains 0.200 nats and SR2-NP-L8 0.184. At two layers the order is the other way: 0.162 against 0.187.
4. **The training loss shows the same gap.** On the shared batches the arm's training loss is 0.092 nats above SR2-NP-L8's on average in the constant-rate phase and 0.126 in the decay, against 0.089 and 0.125 on validation. The arm fits its training batches less well by what it loses on validation: a loss of fit, not of generalisation.

## 3. The calls

Confirmed by the author on 2026-12-29, before the run, each with the probability given when it was proposed ([08, §5](08_Conservative_Attention_at_Eight_Layers.md#5-the-calls)).

| call | statement | probability | measured | outcome |
| --- | --- | ---: | --- | --- |
| XL1 | the arm settles within 2% of SR2-NP-L8: at or below 50.26 | 60% | 55.13, 11.9% above | MISS |
| XL2 | it settles at or below SR2-NP-L8's 49.27 | 40% | 55.13 | MISS |
| XL3 | it closes at least a quarter of SR2-NP-L8's gap to FF14: at or below 47.91 | 15% | 55.13; its gap to FF14 is twice SR2-NP-L8's | MISS |
| XL4 | it leads early as at two layers: the mean paired gap over steps 2,000 to 10,000 is −0.05 nats or lower | 65% | +0.053 nats; behind at all 17 evaluations | MISS |
| XL5 | its wells stay softer than SR2-NP-L8's: the median stiffness in the training log at step 28,000 is below 1.58 | 65% | 0.818 | HIT |
| XL6 | it is no further from its flow than SR2-NP-L8: the loss at 12 steps over the same total time, less the loss as trained, is at most 0.282 nats | 50% | 0.242 nats (68.23 against 53.57) | HIT |

- **XL1 misses its bar by 0.093 nats.** The two outcomes of [08, §6](08_Conservative_Attention_at_Eight_Layers.md#6-what-the-outcomes-would-mean) that apply are "XL1 misses": the two-layer tie does not carry to depth, and the content-addressed channels gain more from eight layers than the field does.
- **XL4 rested on a cause that is present and does not produce a lead.** The field acts from the first step, and the arm is ahead at step 500 (480.18 against 501.33). By step 1,000 the two models are level, and from step 2,000 the arm is behind at every evaluation.
- **XL5 and XL6 say the model keeps soft wells and a smaller loss under a finer walk, at a worse perplexity.** §4 gives both layer by layer.
- **The rule for the larger run.** The arm was to be trained at 2B tokens only if XL1 hit. It does not go ahead.

## 4. The eight layers

The best checkpoint (step 31,000), read by the diagnostic cells of the ladder notebook, against SR2-NP-L8's best checkpoint read by the same cells.

**What each reading is.**

- **Step length** (cell 6b-9): the length of the layer's change of a token's state divided by the length of the state entering the layer, averaged over the tokens of 3 batches.
- **Stiffness** (cell 6b-13): the median over 16,384 readings per layer of $\omega \Delta t$, where $\omega$ is the frequency of the stiffest low-rank mode of the well bank's potential at a token and $\Delta t = 1$ is the layer step. The low-rank modes are integrated exactly, so a large reading is a stiff well and not an instability.
- **The part of the step the wells do not make** (cell 6b-12): for each token, the layer's step is computed again with the well bank's force alone, followed by the layer's normalisation. The reading is the distance between that state and the layer's real output, divided by the length of the real step; the table gives the median over 16,384 tokens. It is 0 in a model whose only force is the well bank's, and it can exceed 1 when the field's push and the rest of the step point against each other.
- **Forces** ([`conservativity_test_checkpoint.py`](../../notebooks/conservative_arch/scaleup/debug/conservativity_test_checkpoint.py), §8): the length of the well bank's force and of the field's force at the layer's input, the median over 5 tokens.

| layer | step length | SR2-NP-L8's | stiffness | SR2-NP-L8's | part of the step the wells do not make | wells' force | SR2-NP-L8's | field's force |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.57 | 5.72 | 1.15 | 3.18 | 0.48 | 0.25 | 0.20 | 0.42 |
| 1 | 0.093 | 0.117 | 1.32 | 1.56 | 1.32 | 0.26 | 0.046 | 0.48 |
| 2 | 0.171 | 0.113 | 0.85 | 1.41 | 0.56 | 0.21 | 0.039 | 0.56 |
| 3 | 0.166 | 0.125 | 1.02 | 1.71 | 0.25 | 0.24 | 0.070 | 0.50 |
| 4 | 0.190 | 0.155 | 0.85 | 1.77 | 0.28 | 0.13 | 0.081 | 0.51 |
| 5 | 0.224 | 0.259 | 0.55 | 1.92 | 0.30 | 0.056 | 0.108 | 0.63 |
| 6 | 0.326 | 0.423 | 0.40 | 1.42 | 0.50 | 0.026 | 0.073 | 1.18 |
| 7 | 0.539 | 0.518 | 0.42 | 0.68 | 0.39 | 0.081 | 0.010 | 1.84 |

1. **The field acts at every layer.** Its force is larger than the wells' at each of the eight, by a factor of 1.7 to 4 at layers 0 to 4 and of 11 to 46 at layers 5 to 7. At two layers it was a third of the wells' force at the first layer and six times it at the second ([09, §6](09_SR2_NP_NC_XF_Results.md#6-the-two-layers)).
2. **It does not take a layer over.** The part of the step the wells do not make is between 0.25 and 0.56 at seven of the eight layers, against 0.95 at the second layer of the two-layer model. The exception is layer 1, which takes the shortest step of the stack and where the reading is 1.32: leaving the field out changes the step by more than the step's own length.
3. **The wells are soft at every layer and softest at the top.** The median stiffness is 0.85 to 1.32 at layers 0 to 4 and 0.40 to 0.55 at layers 5 to 7. Over all layers it is 0.84 against SR2-NP-L8's 1.63, and 0.11% of the readings are above 2 against 29%. The largest difference is at layer 0: 1.15 against 3.18.
4. **The well banks are not idle in force.** At layers 1 to 4 the wells' force is 0.13 to 0.26, above SR2-NP-L8's 0.04 to 0.08 on the same five tokens. SR2-NC's idle second layer ([06, §6](06_SR2_NC_Results.md#6-the-second-layer)) does not repeat here as a layer with no force; what differs from SR2-NP-L8 is how curved the wells are, not how hard they push. The forces are read on 5 tokens per layer.

**The stiffness over the run.** The training log's monitor reads the same quantity on one training batch every 500 steps, as a median over tokens and layers:

| step | 2,000 | 8,000 | 14,000 | 20,000 | 28,000 | 32,500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SR2-NP-NC-XF-L8 | 0.44 | 0.70 | 0.79 | 0.80 | 0.82 | 0.85 |
| SR2-NP-L8 | 0.65 | 1.38 | 1.54 | 1.57 | 1.58 | 1.62 |

SR2-NP-L8's wells stiffen to twice the arm's by step 8,000, which is also where the gap between the two models opens (§2). The share of readings above 2 never exceeds 0.26% in the arm and reaches 28% in SR2-NP-L8 by step 14,000.

**Layers removed, and the velocity.** Cell 6b-7 scores the model on 12 fixed batches (24,576 tokens), changed at inference in one way at a time. Loss above the model as trained, in nats:

| change at inference | this model | SR2-NP-L8 |
| --- | ---: | ---: |
| the first layer alone | 2.454 | 2.639 |
| the first four layers | 1.413 | 2.026 |
| the first six layers | 0.542 | 0.730 |
| the velocity set to zero at the start of every layer | 1.627 | 1.072 |
| the field's force scaled to zero (cell 6b-6) | 0.759 | (no field) |
| the field's force at half strength (cell 6b-6) | 0.139 | (no field) |

5. **The arm has more of its prediction in place after four layers than SR2-NP-L8 has,** and so gains less from the last four: stopping after layer 3 costs it 1.41 nats against 2.03.
6. **It leans more on the velocity.** With the velocity reset at every layer the arm loses 1.63 nats against 1.07. The field's push at one layer reaches the later layers through the velocity as well as through the state.
7. **Without its field the model is at a perplexity of 114.0** against 53.4 on the same batches. At two layers the same cut costs 0.81 nats.

**Refinement.** The same cell walks the total integration time of 8 in $N$ steps of $8 / N$, each layer's weights held over its share of the walk. Loss above the model as trained, at $N = 8$, in nats:

| number of steps | 4 | 6 | 12 | 16 | 24 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| this model | 3.797 | 0.458 | 0.242 | 0.518 | 0.870 | 1.077 |
| SR2-NP-L8 | 3.029 | 1.089 | 0.282 | 0.647 | 1.471 | 2.062 |

8. **Under a finer walk the arm loses less than SR2-NP-L8 at every step count,** and about half as much at 24 and 32 steps. XL6 reads the column at 12. Softer wells are resolved better by a given step, which is what the call rested on.
9. **Neither model is invariant to the step.** The loss grows on both sides of the trained step count in both, so both remain models of the trained step, as the other models trained at one step count are ([Gate 3 in Ladder_Notebook_Diagnostic_Cells.md](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md)).

## 5. The copy test

**What it reads.** Whether the model can copy: ordinary text, then $n$ random tokens, then the same $n$ tokens again, 16 sequences per $n$, the sequences of [the v0-class test](../expressivity/The_v0_Class_Test.md). Nothing in the first copy can be predicted. In the second copy every token is fixed by the first, and predicting it needs a read addressed by content: find where the current token stood in the first copy and read the token after it. [`debug/copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py) scores the second copy with the model as trained and with the field switched off at every layer. Loss in nats, with the standard error over sequences:

| random tokens | this model | this model, field off | SR2-NP-L8 | SR2-NP-NC-XF, two layers | SR2-NP, two layers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4.85 (0.24) | 12.66 (0.09) | 5.61 (0.26) | 6.16 (0.22) | 8.99 (0.23) |
| 64 | 4.92 (0.14) | 12.60 (0.05) | 5.47 (0.15) | 6.20 (0.12) | 8.97 (0.13) |
| 128 | 4.66 (0.10) | 12.56 (0.04) | 5.19 (0.10) | 5.92 (0.10) | 8.77 (0.10) |
| 192 | 5.61 (0.10) | 12.64 (0.04) | 5.81 (0.09) | 6.58 (0.11) | 9.07 (0.08) |

The arm's first copy costs 12.5 to 13.0 nats, and 12.7 to 12.9 with the field off. SR2-NP-L8's first copy costs 12.3 to 12.9 nats.

**Where the field looks.** For a position $q$ of the second copy, the token to predict stood in the first copy at $p = q - n + 1$. The table gives the share of the second copy's positions at which a head gives $p$ the largest of its weights over all earlier tokens, by layer, with 32 random tokens and, in brackets, with 192. Chance is one over the number of earlier tokens, 0.20% and 0.24%.

| layer | head 1 | head 4 | head 0 | head 5 | weights averaged over the 8 heads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0% (0%) | 0% (0%) | 0% (0%) | 0.2% (0%) | 0% (0%) |
| 1 | 12.7% (7.6%) | 0% (0%) | 0% (0%) | 0% (0%) | 0.2% (0%) |
| 2 | 88.7% (82.4%) | 5.8% (1.8%) | 0% (0%) | 0% (0%) | 41.3% (2.0%) |
| 3 | 96.0% (94.2%) | 44.4% (28.0%) | 0.2% (0%) | 1.0% (0.2%) | 19.4% (0%) |
| 4 | 90.1% (82.8%) | 86.3% (77.7%) | 9.9% (2.0%) | 23.6% (10.0%) | 38.3% (0.4%) |
| 5 | 27.0% (31.2%) | 89.3% (85.0%) | 57.9% (30.8%) | 42.3% (29.3%) | 50.2% (11.2%) |
| 6 | 7.7% (10.0%) | 77.2% (75.4%) | 50.0% (39.3%) | 44.4% (38.1%) | 33.9% (17.8%) |
| 7 | 21.4% (28.7%) | 58.3% (63.4%) | 49.4% (51.6%) | 48.6% (50.9%) | 60.7% (63.4%) |

1. **The arm copies better at eight layers than at two.** Its second copy costs 4.7 to 5.6 nats, 1.0 to 1.3 below its two-layer version. It is also below SR2-NP-L8, which copies through its content-addressed channels at 5.2 to 5.8 nats: by 0.5 to 0.8 nats with 32 to 128 random tokens and by 0.2 nats with 192. The two models are read on the same sequences, and the record keeps means and standard errors only; with the two errors combined as if independent, the differences are 2.2, 2.7, 3.7 and 1.5 standard errors. On the same sequences the matched GPT-2 W2 reaches 1.8 to 2.1 nats ([The_v0_Class_Test.md](../expressivity/The_v0_Class_Test.md)).
2. **The copy is the field's.** With the field off the second copy costs 12.6 nats at every length, 7.0 to 7.9 above the model's and as much as a first copy. SR2-NP-L8's copy is its content term's in the same way: with its channels replaced by moving averages at its trained decays, its second copy costs 11.6 to 11.8 nats.
3. **The address is found from layer 2 on, by different heads at different depths.** The field's query and key maps are one set for all eight layers, so a head is the same pair of maps at every layer and what differs is the state it reads. Head 1 gives the token to copy its largest weight at 82 to 97% of the positions at layers 2 to 4, and at 8 to 36% above them. Head 4 takes over at layers 4 to 7 (57 to 89%), and heads 0 and 5 join at layers 5 to 7 (29 to 58%). At layer 0 no head addresses that token, and at layer 1 head 1 does at 8 to 13% of the positions.
4. **The address is in place one layer later than in the two-layer model.** To find $p$, a head must match the current token against the token before $p$, so the key at $p$ has to hold its predecessor, which the layers below write. At two layers the heads address at layer 1 ([09, §4](09_SR2_NP_NC_XF_Results.md#4-the-copy-test)). Here the address is weak at layer 1 and in full at layer 2.
5. **Finding the token is not what limits the copy.** At each of layers 2 to 6 some head has the right token under its largest weight at more than 75% of the positions, and the second copy still costs about 5 nats. As at two layers, what remains is what the field's write carries of the token's identity into the state the head reads. It has not been measured separately.

Outputs: [`copy_test_sr2npncxfl8.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/copy_test_sr2npncxfl8.txt), [`copy_test_sr2npl8.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/copy_test_sr2npl8.txt).

## 6. Recall in ordinary text

**What it reads.** How much each pathway carries where a token of ordinary text is recalled. The recall pathway probe ([`debug/recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py); [Recall_Pathway_Probe.md](../depth_ladder/Recall_Pathway_Probe.md)) runs on 16 windows of 512 tokens of the ladder's OpenWebText validation file, the windows of the other models' readings. A recall position is one whose target token last occurred earlier in the window: near if 1 to 16 positions back (317 positions), far if 17 to 256 (1,507 positions). A control position is one whose target does not occur earlier (4,198 positions). Tokens that occur more than 8 times in a window are left out of the three classes. A cut's reading is the change of the per-token loss, averaged within a window and then over windows, in nats with the standard error over windows. Both eight-layer models are read on the same windows.

**The gap by kind of position.** The loss of each unmodified model at each kind of position, and the difference taken window by window:

| positions | this model | SR2-NP-L8 | difference |
| --- | ---: | ---: | ---: |
| far recall | 3.055 (0.112) | 2.927 (0.110) | +0.128 (0.028) |
| near recall | 2.951 (0.172) | 2.777 (0.168) | +0.174 (0.063) |
| control | 5.543 (0.116) | 5.395 (0.122) | +0.148 (0.014) |
| all positions | 3.958 (0.107) | 3.831 (0.109) | +0.127 (0.007) |

The error of a loss is the spread of the windows' difficulty, which the two models share; the error of the difference is taken over the 16 per-window differences and is much smaller.

1. **The gap is at every kind of position.** The arm is behind by 0.13 nats per token at far recall positions, 0.17 at near ones and 0.15 at control positions, where the token to predict has not occurred earlier in the window. The three readings lie within 0.05 nats of each other, less than the error of the near reading.
2. **It is not a deficit of recall.** Had the arm lost to SR2-NP-L8 by failing to bring back an earlier token, the gap would sit at the recall positions and be small at the control positions. It is as large at the control positions, which are 4,198 of the 6,022 classed positions, and there the arm is behind in all 16 windows (in 14 at far recall, 12 at near recall).
3. **On these windows the gap over all positions is 0.127 nats,** with the arm behind in all 16, against 0.117 between the same two checkpoints on the notebook's evaluation windows (53.30 against 47.43).

**The field, layer by layer.** The field is switched off at all eight layers, and at one layer with the other seven left on:

| cut | far recall | near recall | control | all positions |
| --- | ---: | ---: | ---: | ---: |
| the field off at all eight layers | +1.455 (0.137) | +1.378 (0.131) | +0.644 (0.052) | +0.745 (0.052) |
| the field off at layer 0 only | +0.120 (0.016) | +0.202 (0.059) | +0.109 (0.007) | +0.093 (0.007) |
| the field off at layer 1 only | +0.051 (0.011) | +0.026 (0.019) | +0.026 (0.006) | +0.023 (0.004) |
| the field off at layer 2 only | +0.013 (0.012) | +0.021 (0.016) | +0.026 (0.004) | +0.016 (0.004) |
| the field off at layer 3 only | +0.026 (0.008) | +0.041 (0.017) | −0.001 (0.003) | +0.006 (0.002) |
| the field off at layer 4 only | +0.053 (0.009) | +0.065 (0.013) | −0.004 (0.004) | +0.009 (0.003) |
| the field off at layer 5 only | +0.111 (0.014) | +0.121 (0.009) | +0.011 (0.004) | +0.028 (0.004) |
| the field off at layer 6 only | +0.105 (0.012) | +0.149 (0.019) | +0.040 (0.005) | +0.042 (0.004) |
| the field off at layer 7 only | +0.026 (0.005) | +0.039 (0.005) | +0.018 (0.002) | +0.014 (0.001) |
| the eight single-layer cuts added up | +0.506 | +0.664 | +0.223 | +0.230 |

How often a head of the field gives the earlier occurrence the largest of its weights over all earlier tokens, at the far pairs, with the standard error over windows. Chance is 0.48%:

| layer | head 1 | head 4 | head 5 | head 0 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5% (0.2) | 0.4% (0.2) | 0.5% (0.3) | 0.3% (0.2) |
| 1 | 0.7% (0.3) | 0.2% (0.1) | 0.1% (0.1) | 0.1% (0.1) |
| 2 | 7.6% (1.1) | 0.7% (0.3) | 0.2% (0.1) | 0.1% (0.1) |
| 3 | 11.0% (1.3) | 2.5% (0.5) | 0.1% (0.1) | 0.1% (0.1) |
| 4 | 10.4% (1.2) | 7.7% (1.0) | 3.0% (0.9) | 1.4% (0.3) |
| 5 | 3.4% (0.6) | 8.4% (0.8) | 5.6% (0.9) | 4.2% (0.6) |
| 6 | 0.9% (0.4) | 7.0% (0.8) | 5.4% (0.8) | 5.0% (0.7) |
| 7 | 4.7% (0.6) | 6.9% (0.7) | 7.1% (0.9) | 5.3% (0.8) |

4. **The field carries the recall, as at two layers.** Off at every layer it costs 1.46 nats per far recalled token and 0.64 at control positions, against 1.58 and 0.77 in the two-layer model. The part specific to recall, the excess over the control positions, is 0.81 nats in both.
5. **No single layer's field is needed.** Off at one layer the field costs at most 0.09 nats over all positions, and the eight single-layer cuts add up to 0.23 nats, a third of the cost of switching all eight off. With one layer's field removed, the other seven make up most of what it did. At two layers one layer carried it: off at layer 1 alone the field cost 0.70 of the 0.83 nats.
6. **Layer 0's field serves every position; the fields of layers 3 to 5 serve recall.** Off at layer 0 the cost is the same at far recall and control positions (0.12 and 0.11 nats). Off at layer 3 or 4 it costs 0.03 to 0.05 nats per far recalled token and nothing at control positions; off at layer 5, 0.11 nats against 0.01.
7. **The heads that address the recalled token are the heads that address the copy,** at the same layers (§5): head 1 at layers 2 to 4, in 8 to 11% of the far pairs, 16 to 23 times chance; head 4 at layers 4 to 7 (7 to 8%); heads 5 and 0 at layers 5 to 7 (4 to 7%). At layers 0 and 1 every head is at chance.

**The channels, layer by layer.** The probe removes the earlier occurrence of the recalled token from the sources of one layer's context channels and renormalises the weights. In this model a channel's weight on a source depends on the distance back alone. In SR2-NP-L8 it also depends on the match of the token's query against the source's key, so the cut removes a source the channels may have chosen.

| the earlier occurrence removed from the channels of | this model, far recall | this model, near recall | SR2-NP-L8, far recall | SR2-NP-L8, near recall |
| --- | ---: | ---: | ---: | ---: |
| layer 0 | +0.003 (0.000) | +0.095 (0.031) | −0.001 (0.001) | +0.123 (0.034) |
| layer 1 | +0.000 (0.000) | +0.005 (0.003) | −0.001 (0.001) | +0.002 (0.003) |
| layer 2 | +0.004 (0.000) | +0.008 (0.004) | +0.031 (0.004) | +0.055 (0.009) |
| layer 3 | +0.002 (0.000) | +0.003 (0.002) | +0.016 (0.004) | +0.032 (0.014) |
| layer 4 | +0.002 (0.000) | +0.003 (0.002) | +0.062 (0.009) | +0.085 (0.014) |
| layer 5 | +0.002 (0.000) | +0.006 (0.002) | +0.119 (0.011) | +0.171 (0.017) |
| layer 6 | +0.001 (0.000) | +0.006 (0.001) | +0.059 (0.004) | +0.097 (0.014) |
| layer 7 | +0.000 (0.000) | +0.001 (0.001) | +0.006 (0.001) | +0.016 (0.002) |
| the eight single-layer cuts added up | +0.014 | +0.129 | +0.292 | +0.580 |

A control position has no earlier occurrence to remove, so this cut is defined at recall positions only; at control positions it costs at most 0.007 nats at any layer of either model. As with the field, a cut at one layer leaves the other seven to make up for it.

8. **SR2-NP-L8's channels hand its wells the recalled token at layers 2 to 6.** Removing the earlier occurrence from the channels of one layer costs 0.03, 0.02, 0.06, 0.12 and 0.06 nats per far recalled token at layers 2 to 6. The eight cuts add up to 0.29 nats at far recall positions and 0.58 at near ones. At layers 0 and 1 the cut costs nothing at far recall positions: as for the field's heads (§5, item 4), the address has to be written by the layers below.
9. **The arm's channels hand its wells the recalled token at no layer above the first.** Its eight cuts add up to 0.014 nats at far recall positions, a twentieth of SR2-NP-L8's. At near recall positions they add up to 0.13, of which 0.095 at layer 0, where a token that stood a few positions back has weight in the short channels of either model (SR2-NP-L8: 0.12).
10. **The two models recall at the same depth by different routes.** At far recall positions SR2-NP-L8's channel cut is largest at layers 4 to 6 (0.06, 0.12 and 0.06 nats). The arm's field cut, less what the same cut costs at control positions, is largest at the same three layers and of the same size (0.06, 0.10 and 0.07). In SR2-NP-L8 the recalled token arrives as an input of the well bank, which applies that layer's potential to it. In the arm it arrives as a push added to the state, and the well bank is handed the same moving averages at every layer.

**The velocity.** With the velocity entering layer 1 set to zero the arm loses 0.43 nats per far recalled token, 0.39 per near one and 0.20 at control positions; SR2-NP-L8 loses 0.38, 0.34 and 0.25. At two layers the same cut cost the field model 0.12 nats at control positions and nothing at recall positions.

Outputs: [`recall_pathway_sr2npncxfl8_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2npncxfl8_owt.txt), [`recall_pathway_sr2npncxfl8_xilayers_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2npncxfl8_xilayers_owt.txt); SR2-NP-L8's: [`recall_pathway_sr2npl8_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2npl8_owt.txt), [`recall_pathway_sr2npl8_xilayers_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2npl8_xilayers_owt.txt).

## 7. The channels

The five decays start at 0.5, 0.75, 0.95, 0.99 and 0.995. At the best checkpoint, with the horizon $1 / (1 - \alpha)$ of a moving average of decay $\alpha$, the number of tokens it effectively spans:

| channel | this model | horizon, tokens | the two-layer model | SR2-NP-L8 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.225 | 1.3 | 0.271 | 0.396 |
| 1 | 0.615 | 2.6 | 0.627 | 0.524 |
| 2 | 0.875 | 8.0 | 0.845 | 0.864 |
| 3 | 0.974 | 39 | 0.958 | 0.984 |
| 4 | 0.9986 | 730 | 0.9955 | 0.9957 |

- **Four channels shorten and the slowest lengthens.** Channels 0 to 3 end below their starting values, as at two layers. The slowest ends with a horizon of about 730 tokens, longer than the training window of 512: it is close to the mean of all the earlier states of the window, with nearly equal weights. Over the run its horizon rose to about 1,600 tokens near step 10,000 (a decay of 0.99937) and came back to about 700 by the last step. At two layers the same channel stays at its starting value.
- **Against the two-layer model the three longest channels end longer** (0.875, 0.974 and 0.9986 against 0.845, 0.958 and 0.9955) and the shortest ends shorter.
- **In SR2-NP-L8 a decay is one of the two terms of a channel's weight,** so its values are not horizons and are given for reference only.
- **A bank of five moving averages holds five tokens' worth of its window, whatever its decays** ([11](11_The_Budget_of_a_Moving_Average_Bank.md)). Moving a decay moves where that budget is spent and does not enlarge it.

**The long channels hold less.** [`debug/mechanism_ablations.py`](../../notebooks/conservative_arch/scaleup/debug/mechanism_ablations.py) scores each best checkpoint on 16 sequences of 512 validation tokens (batch seed 20261009), once unmodified and once for each cut, as in [09, §7](09_SR2_NP_NC_XF_Results.md#7-the-wells-and-the-channels). A swap replaces a sequence's context channels by those of another sequence of its batch at the same positions. An average replaces them by their mean over the batch's sequences at each position, which keeps the position and no content. Both are applied to the three long channels (channels 2 to 4 in every model of the table) and to all five; the two short channels carry mostly the current token itself, so the cuts of all five remove the token's identity. Change in perplexity, and in brackets the same change in nats per token:

| cut | this model | SR2-NP-L8 | SR2-NP-NC-XF, two layers | SR2-NP, two layers |
| --- | ---: | ---: | ---: | ---: |
| none: perplexity of the unmodified model | 56.49 | 50.20 | 59.84 | 58.60 |
| the three long channels from another sequence | +92% (0.65) | +376% (1.56) | +120% (0.79) | +284% (1.35) |
| the three long channels averaged over sequences | +34% (0.29) | +101% (0.70) | +46% (0.38) | +94% (0.66) |
| all five channels from another sequence | +5,680% (4.06) | +6,498% (4.19) | +5,173% (3.97) | +10,228% (4.64) |
| all five channels averaged over sequences | +1,673% (2.88) | +3,237% (3.51) | +886% (2.29) | +1,322% (2.65) |
| the field off | +108% (0.73) | no field | +118% (0.78) | no field |

The spread of the arm's change over the 16 sequences is 9.6% and 6.1% for the two cuts of the long channels and 31% for the field, so the standard errors are 2.4, 1.5 and 8 points; SR2-NP-L8's spreads are 41% and 24%, standard errors of 10 and 6 points. Outputs: [`mechanism_ablations_sr2npncxfl8_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/mechanism_ablations_sr2npncxfl8_output.txt), [`mechanism_ablations_sr2npl8_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/mechanism_ablations_sr2npl8_output.txt).

- **The arm leans on its long channels less than half as much as SR2-NP-L8.** With them taken from another text it loses 0.65 nats per token against 1.56. At two layers the pair reads 0.79 against 1.35: with depth the model with content-addressed channels leans on them more, and the model with moving averages leans on its own less.
- **With no content in the long channels the arm is ahead of SR2-NP-L8:** with them averaged it scores a perplexity of 75.7 against 100.8. What the field reads by content is still there, as at two layers (87.5 against 113.7).
- **The field weighs about what the long channels do in this model:** 0.73 nats for the field, 0.65 for the content of the three long channels. At two layers the two were 0.78 and 0.79.

## 8. The force as a gradient, and causality

"Conservative" names three tests ([04, §3](04_Content_Routes_Compared.md#3-the-routes-side-by-side)): as one potential of all the states, which no route passes; per token with the read held; and per token with the read following the token's own state. [`debug/conservativity_test_checkpoint.py`](../../notebooks/conservative_arch/scaleup/debug/conservativity_test_checkpoint.py) reads the second and the third on the best checkpoint, with the two measures defined in [09, §8](09_SR2_NP_NC_XF_Results.md#8-the-force-as-a-gradient-and-causality): the asymmetry of the force's Jacobian in the token's own state, which reads float noise for a gradient and about $\sqrt{2}$ for a Jacobian with no symmetry, and the work around a small closed loop relative to the absolute work along it, which reads zero for a gradient. Both are taken on 5 tokens per layer of 256 validation tokens, with the other tokens' states held. Each cell gives the range over the eight layers, of the worst of the 5 tokens for the asymmetry and of the median for the loop work:

| model | force | what follows the token's state | asymmetry | loop work |
| --- | --- | --- | --- | --- |
| SR2-NP-NC-XF-L8 | wells | nothing: the channels are held | 3.8e-7 to 6.6e-7 | 7e-8 to 2e-7 |
| SR2-NP-NC-XF-L8 | field | nothing: the routing weights are held | the force does not change: 0 at all eight layers | 0 |
| SR2-NP-NC-XF-L8 | field | its routing weights | 1.39 to 1.72 | 0.001 to 0.013 |
| SR2-NP-NC-XF-L8 | wells | the channels | 1.27 to 1.54 | 0.003 to 0.057 |
| SR2-NP-NC-XF-L8 | wells and field | the channels and the routing weights | 1.35 to 1.66 | 0.004 to 0.012 |
| SR2-NP-L8 | wells | nothing: the channels are held | 3.4e-7 to 9.1e-7 | 5e-8 to 2.5e-7 |
| SR2-NP-L8 | wells | the channels | 1.41 to 1.73 | 0.003 to 0.13 |

For the field with its routing held the check moves the token's state by 2% of its length in 12 random directions and records the largest change of the force, which is exactly zero at every layer; the loop work of a constant force is zero.

1. **With the read held, every force of both models is a gradient in the token's state, at all eight layers.** This is the sense in which the models are called conservative: the layer step evaluates its forces once, at the layer's input, with the channels and the routing computed there.
2. **The field passes that test as a constant push,** as at two layers.
3. **With the read following the token's own state, neither model's force is a gradient, and the two fail alike.** The arm's wells with their moving-average channels following read an asymmetry of 1.27 to 1.54, and SR2-NP-L8's wells with their content-addressed channels following read 1.41 to 1.73; the arm's field with its routing following reads 1.39 to 1.72. A channel that follows the token's own state breaks the gradient whether or not it is addressed by content: the token's state is one of the states its channels average, and the force is the gradient taken with the channels held.
4. **As work the departure is a few percent.** Around a small closed loop the arm's wells do work of 0.3 to 6% of the absolute work along it (the median of the 5 tokens, by layer), its field 0.1 to 1.3%, and the two together 0.4 to 1.2%. SR2-NP-L8's wells read 0.3 to 13%, and 0.4 to 9% on a second draw of the loops (the script's row for the total force, which in a model with no field is the wells' force again). The two models' readings overlap and the draws scatter by a factor of several. At two layers the arm's wells read 1.3 to 2.0%.
5. **Depth does not change the standing of either model on the three tests.**

The worst-token loop work scatters widely between draws ([09, §8](09_SR2_NP_NC_XF_Results.md#8-the-force-as-a-gradient-and-causality)), and 5 tokens per layer is a small sample: the medians are the figures to compare.

**Causality.** The independent check on the best weights ([`causality_check_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/causality_check_output.txt)) is clean. A change of the future tokens moves no earlier logit: exactly 0 over three draws at each of five cut points (positions 31, 127, 255, 383 and 500). Batch independence is exactly 0. Scoring a position from its prefix alone, at 8 sampled positions of 3 sequences, changes a logit by at most 2.3e-5 and the loss by −4.5e-7 nats. The script's load check scores the checkpoint at a perplexity of 54.66 on 12 batches of the local validation file.

Outputs: [`conservativity_test_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/conservativity_test_output.txt) (channels held), [`conservativity_test_livectx_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/conservativity_test_livectx_output.txt) (channels following); SR2-NP-L8's: [channels held](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/conservativity_test_output.txt), [channels following](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/conservativity_test_livectx_output.txt).

## 9. Reading

What the run and the readings establish, what they say of the four explanations of [12, §4](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md#4-four-explanations), and what they leave open.

**Established.**

1. **The two-layer tie does not carry to eight layers.** The arm settles 0.112 nats above SR2-NP-L8, about four times what one seed resolves, and is ahead at 2 of the 65 evaluations, both before step 2,000.
2. **The gap is a loss of fit.** The training loss on the shared batches shows the same gap as the validation loss (§2).
3. **The gap is not a failure to find or copy an earlier token.** The arm copies a repeated random sequence better than SR2-NP-L8 (§5), its field carries the recall of ordinary text with the same recall-specific 0.81 nats as at two layers (§6), and the arm is behind by as much where nothing is recalled as where a token is (0.15 and 0.13 nats, §6).
4. **The field is used at every layer and no layer depends on its own field.** Its force is the larger one at each layer (§4), and switching it off at one layer costs at most 0.09 nats of the 0.75 that switching it off everywhere costs (§6).
5. **The arm leans on its long channels less than half as much as SR2-NP-L8,** and less than its own two-layer version does (§7).

**The four explanations.**

- **A, what the well bank is handed.** The readings agree with it in part. The arm's wells are softer than SR2-NP-L8's at every layer (§4), the arm leans less on the content of its long channels (§7), and it has more of its prediction in place after four layers, so the last four add less (§4, item 5). And the premise of A is measured at the recall positions: SR2-NP-L8's channels hand its wells the recalled token at layers 2 to 6 (0.29 nats per far recalled token over the single-layer cuts) and the arm's at none (0.014), so the later well banks of SR2-NP-L8 work on an input chosen by content that the arm's never see (§6). That cut is defined only where a token recurs; it does not measure what content-chosen summaries give at the other positions, where the gap is as large. A gap spread over every kind of position is what A expects if content-chosen summaries serve the prediction in general and not only the return of one token. The readings do not support A's strong form: the arm's well banks at layers 1 to 4 are not idle in force, and no layer repeats SR2-NC's idle second layer.
- **B, the field at depth.** Two readings bear on it, in opposite directions. The sum of the single-layer cuts is a third of the cost of the field's removal, so the layers' fields largely repeat one another's work, which is what one set of maps for eight layers would give. Against that, the heads divide the work by depth though the maps are shared (head 1 at layers 2 to 4, head 4 at layers 4 to 7), and the copy improves from two layers to eight. B's second half, that the well bank is passed by where the field dominates, is not seen at layers 0 to 4; at layers 5 to 7 the field's force is 11 to 46 times the wells' and the wells are at their softest, on 5 tokens per layer.
- **C, training.** Not tested. The slowest channel ends as the mean of the window (§7), and the field's gradient group is clipped at most steps (§1). By [11](11_The_Budget_of_a_Moving_Average_Bank.md) a decay moves the bank's budget and adds none.
- **D, one seed.** Not tested. The gap is about four times what one seed resolves, and on the probe's 16 windows the arm is behind in all 16.

**Open.** Two mechanisms differ between the arm and SR2-NP-L8: the arm lacks the content term and has the field. These readings locate the difference and cannot assign it. A cut at inference measures how much a trained model leans on a mechanism, not what a model trained without it would reach. The assignment needs the two arms of [12, §6](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md#6-step-2-the-content-term-and-the-field-each-on-and-off): SR2-NP-XF-L8, which says whether the field costs beside content-addressed channels, and SR2-NP-NC-L8, which says what the moving averages reach at depth with no field.

## 10. Still to read

- **The two eight-layer arms that split the gap** ([12, §6](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md#6-step-2-the-content-term-and-the-field-each-on-and-off)): SR2-NP-XF-L8, with the content term and the field, and SR2-NP-NC-L8, with neither. Both are set up and checked on CPU; neither has run.
- **The two-layer twin SR2-NP-NC,** which gives the gain from depth of a model with neither read.
- **The content term off at one layer of SR2-NP-L8** ([12, §5](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md#5-step-1-readings-on-the-two-trained-models)): what the trained wells lose at each layer when handed moving averages. It needs a switch that is not written.
- **What the field's write carries of a token's identity** (§5, item 5).
- **The clip of the field's gradient group** (§1): whether a threshold that is active at most steps costs this model anything.

## 11. Caveats

- **One seed** for each of the four models of §2, and the spread between seeds has not been measured for any of them. Gaps below about 0.03 nats are treated as unresolved; the gap at eight layers is four times that, and the gap at two layers is below it.
- **Two mechanisms differ between the arm and SR2-NP-L8,** not one: the arm lacks the content term and has the field. The gap compares two complete models. Which of the two changes costs at depth needs the two arms of [12, §6](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md#6-step-2-the-content-term-and-the-field-each-on-and-off), which have not run.
- **The starts differ.** The two models see the same batches and evaluation windows and start from different weights, as any two runs of the notebook do.
- **Reliance is not value.** The cost of a cut at inference says how much the trained model leans on a mechanism, not what training without it would reach.
- **The best checkpoint is one low evaluation** (53.30 at step 31,000). Every reading of §4 to §8 uses it, as the other models' readings use theirs.
- **The forces of §4 and the tests of §8 are read on 5 tokens per layer.**
- **The CPU readings use small samples:** 16 windows for the recall probe and the ablations, 16 sequences per length for the copy test. The differences between the two models by kind of position are taken window by window; the copy test's are not paired.
- **0.53B tokens of OpenWebText.**

## 12. Files

- [The model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-attention-potential-rfqk-norc-nophi-xinc-sr2), with the best checkpoint, and [the collection](https://huggingface.co/collections/dimitarpg13/semantic-simulation-gen-3-channels-without-content-term-6b333f885bd22c6b4909f619).
- [The run's results folder](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/): the run log, the training record, the leak audits, the diagnostic cells' outputs, the causality and conservativity checks and the ablations.
- The copy test and the recall probe of both eight-layer models: [`results/pair_force_without_content/`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/) (`copy_test_sr2npncxfl8`, `recall_pathway_sr2npncxfl8_owt`, `recall_pathway_sr2npncxfl8_xilayers_owt`, and the same three with `sr2npl8`).
- Training log: [`L8_SR2-NC-NP-XF_0.5B_OWT_32500steps_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/L8_SR2-NC-NP-XF_0.5B_OWT_32500steps_output.txt); its record: [`training_log.jsonl`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/training_log.jsonl)
- SR2-NP-L8's results folder: [`scaleup/results/…_nophi_xilive_sr2_L8probe_…_noattn/`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/)
- The figure and every number of §1 and §2: [`_make_xf_l8_gap_fig.py`](../figures/_make_xf_l8_gap_fig.py)
- Design and calls: [08_Conservative_Attention_at_Eight_Layers.md](08_Conservative_Attention_at_Eight_Layers.md); the plan for the cause of the gap: [12_Testing_the_Cause_of_the_Eight_Layer_Gap.md](12_Testing_the_Cause_of_the_Eight_Layer_Gap.md); settings: [`sr2_np_nc_xf_l8.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_xf_l8.py)
