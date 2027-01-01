# SR2-NP-NC-RC: Results of the Training Run

**What this note is.** The result of training SR2-NP-NC-RC, the model whose only read of earlier tokens by content is the register path: 32 registers that the tokens write and that each token reads back, over context channels that are moving averages. It gives the settled level and the gaps over the run to SR2-NP and to SR2-NP-NC-XF, scores the calls that this run decides, and reads the best checkpoint: the copy test, recall in ordinary text, the two layers, the channels, and the read against the test of a gradient. The design, the readings' definitions and the calls are in [07_Register_Path_Arm.md](07_Register_Path_Arm.md).

**Status 2026-12-30.** Training is finished, the best checkpoint is read, and the model is published: [the model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-nophi-xinc-sr2), in [the collection on context channels without the content term](https://huggingface.co/collections/dimitarpg13/semantic-simulation-gen-3-channels-without-content-term-6b333f885bd22c6b4909f619).

- **RC3 misses.** The arm settles at 64.06 against SR2-NP's 58.51, 9.5% above.
- **Of the two routes put on this base, the exchange field is the better by 0.086 nats.** SR2-NP-NC-XF settled at 58.78. The two arms share their base, so this comparison needs no third model.
- **RC4 hits, its second half within half a standard error of its bar.** Switching the read off costs 1.40 nats per far recalled token, and the register path's kernel at layer 1 gives the earlier occurrence its largest weight in 10.4% of the far pairs, against a bar of 10%.
- **The model hardly copies a repeated random sequence:** 11.2 to 11.7 nats on the second copy, against 5.9 to 6.6 for SR2-NP-NC-XF and about 9.0 for SR2-NP.
- **Part of what the read carries is not a read of earlier tokens.** The first layer's read receives nothing that a token wrote, and switching it off costs 0.43 to 0.48 nats at recall and control positions alike.
- **RC1, RC2 and RC5 need the twin SR2-NP-NC,** which has not run.

## Contents

1. [The run](#1-the-run)
2. [Value: the settled level and the gaps over the run](#2-value-the-settled-level-and-the-gaps-over-the-run)
3. [The calls](#3-the-calls)
4. [The copy test](#4-the-copy-test)
5. [Recall in ordinary text](#5-recall-in-ordinary-text)
6. [The two layers](#6-the-two-layers)
7. [The wells and the channels](#7-the-wells-and-the-channels)
8. [The read against the test of a gradient, and causality](#8-the-read-against-the-test-of-a-gradient-and-causality)
9. [Reading](#9-reading)
10. [Still to read](#10-still-to-read)
11. [Caveats](#11-caveats)
12. [Files](#12-files)

## 1. The run

One session of 6.9 hours on an A100 40 GB, at 0.76 s per step with the evaluations, peak memory 18.5 GB, batch 16 by 2: 32,500 steps, 0.53B tokens of OpenWebText. SR2-NP ran at 0.74 s per step on the same kind of card and SR2-NP-NC-XF at 0.76, so the read costs about as much as the field. The step was expected at 0.85 to 0.9 s from the CPU timing ([07, §8](07_Register_Path_Arm.md#8-card-time-and-order)).

- **The start is close to SR2-NP's.** The first logged loss is 7.6040 at step 50, against SR2-NP's 7.6010.
- **No instability.** No watchdog trigger and no skipped step. Three of the 650 logged steps have a gradient norm above 1.0, all in the warm-up (steps 300, 650 and 700; the largest is 2.05).
- **Causal throughout.** The causal probe passes at steps 10,000, 20,000 and 30,000 with no change of the logits at earlier positions, the trained leak probe is clean at the same steps, and the leak monitor is clean at all seven audits.

## 2. Value: the settled level and the gaps over the run

The settled perplexity is the mean of the last three evaluations.

| model | channels | read by content | steps 31,500, 32,000, 32,500 | settled |
| --- | --- | --- | --- | ---: |
| SR2-NP-NC-RC | moving averages | the register path | 64.00, 63.80, 64.40 | 64.06 |
| SR2-NP-NC-XF | moving averages | the exchange field | 58.76, 58.94, 58.64 | 58.78 |
| SR2-NP | content-addressed | the channels' content term | 58.45, 58.54, 58.55 | 58.51 |
| SR2-NC | moving averages | none (a routed pair force) | 75.58, 74.97, 76.06 | 75.54 |

The arm settles 0.091 nats above SR2-NP (9.5%), 0.086 nats above SR2-NP-NC-XF (9.0%), and 0.165 nats below SR2-NC. Its best evaluation is 62.58 at step 31,000, the evaluation window that reads low for every model that shares it (SR2-NP and SR2-NP-NC-XF both read 56.71 there), so the best checkpoint is not the settled level.

**The gaps over the run.** The three models are evaluated on the same windows at the same steps. With $L$ the validation loss, the paired gaps at evaluation step $n$ are

$$g_{\text{NP}}(n) = L_{\text{RC}}(n) - L_{\text{SR2-NP}}(n), \qquad g_{\text{XF}}(n) = L_{\text{RC}}(n) - L_{\text{XF}}(n),$$

negative when the arm is ahead.

![The paired gaps of SR2-NP-NC-RC against SR2-NP and against SR2-NP-NC-XF over the run, on validation](../figures/pair_force_without_content/rc_paired_gap.png)

| steps | learning rate | evaluations | mean gap to SR2-NP (nats) | mean gap to SR2-NP-NC-XF (nats) |
| --- | --- | ---: | ---: | ---: |
| 500 to 1,500 | warm-up | 3 | +0.000 | +0.002 |
| 2,000 to 4,000 | constant; the read opening | 5 | −0.023 | +0.057 |
| 4,500 to 10,000 | constant | 12 | −0.023 | +0.099 |
| 10,500 to 21,000 | constant | 22 | +0.044 | +0.091 |
| 21,500 to 26,000 | decay | 10 | +0.075 | +0.083 |
| 26,500 to 30,000 | decay | 8 | +0.089 | +0.089 |
| 30,500 to 32,500 | decay | 5 | +0.092 | +0.089 |

The read opens over the first 4,000 steps: its increment is multiplied by a warm-up factor that grows linearly from 0 to 1 ([07, §1](07_Register_Path_Arm.md#1-the-arm)).

- **Against SR2-NP the arm leads early and loses the lead by step 10,500.** It is ahead at 19 of the 65 evaluations: step 500 and every evaluation from step 1,500 to step 10,000. Its largest lead is 0.035 nats at step 6,500, 96.63 against 100.11.
- **SR2-NP then pulls away under the constant learning rate.** The gap is 0.042 nats at step 15,000 and 0.071 at step 21,000, the last evaluation before the decay begins, and between 0.085 and 0.098 from step 27,000 on.
- **Against SR2-NP-NC-XF the arm is behind at every evaluation but one** (step 1,000). The gap is 0.088 nats at step 4,000, when the read is fully open, and stays between 0.076 and 0.117 to the end of the run.
- **The decay is worth the same to the two arms without the content term.** From the mean of the evaluations at steps 19,000 to 21,000 to the settled level the arm gains 0.162 nats, SR2-NP-NC-XF 0.162 and SR2-NP 0.187.
- **The training loss tells the same story.** On the shared batches the arm's training loss passes SR2-NP's between steps 10,000 and 11,000 and is 0.091 nats above it over steps 31,000 to 32,000. Against SR2-NP-NC-XF it is 0.067 nats above over steps 3,000 to 4,000 and between 0.078 and 0.096 in every later block of 1,000 steps.
- **The gaps are many times the scatter.** A single evaluation scatters by about 0.014 nats near the end of the run (the standard deviation of the arm's last thirteen evaluations about a straight line). Over the last thirteen evaluations the paired gap to SR2-NP has a mean of 0.090 nats and a standard deviation of 0.005, and the gap to SR2-NP-NC-XF a mean of 0.089 and a standard deviation of 0.006.

## 3. The calls

| call | statement | outcome |
| --- | --- | --- |
| RC1 | the register path is worth at least 0.020 nats without the content term | waits for SR2-NP-NC |
| RC2 | it recovers at least half of the content term's value | waits for SR2-NP-NC |
| RC3 | the arm settles at or below SR2-NP, 58.51 | **miss**: 64.06, 9.5% above |
| RC4 | switching the read off costs at least 0.10 nats per far recalled token, and at layer 1 the kernel gives the earlier occurrence the largest weight in at least 10% of the far pairs | **hit**: 1.40 nats (standard error 0.11); the kernel at 10.4% (standard error 0.9 points), half a standard error above its bar (§5) |
| RC5 | with 32 random tokens the second copy's loss is at least 1 nat below SR2-NP-NC's, and with 192 the advantage is less than half of that with 32 | waits for SR2-NP-NC |

RC3 was called at 20%, below XF3's 25%, and misses by 0.091 nats, about twenty times the miss of XF3.

RC4 hits on both halves, and the two are not alike. The first holds by a wide margin: 1.40 nats against a bar of 0.10. The second reads 10.4% against a bar of 10%, with a standard error of 0.9 points over the 16 windows: half a standard error above the bar, so the reading does not separate the kernel's rate from 10%. The call was made at 55%. The kernel is the one defined in [07, §4.1](07_Register_Path_Arm.md#41-the-read-off-switch-and-the-kernel): the write weights of layer 1's registers multiplied through the read weights, with the largest weight taken over the strictly earlier tokens.

**The two routes on one base.** The difference of the two routes' values needs no baseline, since both arms are measured from SR2-NP-NC:

$$v_{X} - v_{R} = \ln \mathrm{PPL}(\text{SR2-NP-NC-RC}) - \ln \mathrm{PPL}(\text{SR2-NP-NC-XF}) = \ln \frac{64.06}{58.78} = 0.086 \text{ nats}.$$

The design reads a difference of about one evaluation spread, 0.02 nats, as no difference ([07, §4](07_Register_Path_Arm.md#4-the-readings)). This one is four times that, so of the outcomes listed in [07, §6](07_Register_Path_Arm.md#6-what-the-outcomes-would-mean) the run gives the second: the field's value is above the register path's.

**What RC1, RC2 and RC5 would need.** Their baseline is SR2-NP-NC, the same model with the read off. The nearest trained model is SR2-NC, which has the routed pair force as well and settled at 75.54 ([06](06_SR2_NC_Results.md)). If SR2-NP-NC settles near that level, the register path would be worth about 0.165 nats and the content term about 0.255, a share of 0.65. On the copy test SR2-NC's second copy costs 12.49 nats with 32 random tokens and 12.33 with 192 (§4); against those the arm's advantage would be 1.33 nats and 0.61, a ratio of 0.46 where RC5 asks for less than half. These are expectations, not scores, and the second is close to its bar.

## 4. The copy test

**What it reads.** Whether the model can predict a token by finding an earlier token and reading what followed it. The sequences are those of the v0-class test ([The_v0_Class_Test.md](../expressivity/The_v0_Class_Test.md)): ordinary text, then $n$ random tokens drawn from the 20,000 most frequent, then the same $n$ tokens again, 16 sequences for each $n$. Nothing in the first copy can be predicted. Every token of the second copy is fixed by the first. The reading is the mean loss on the second copy, for the model as trained and with the read's increment set to zero at both layers. Tool: [`debug/copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py), on the best checkpoint.

Loss on the second copy in nats, with the standard error over sequences:

| random tokens | SR2-NP-NC-RC | SR2-NP-NC-RC, read off | SR2-NP-NC-XF | SR2-NP | SR2-NC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 11.15 (0.13) | 12.92 (0.11) | 6.16 (0.22) | 8.99 (0.23) | 12.49 (0.11) |
| 64 | 11.26 (0.08) | 12.90 (0.05) | 6.20 (0.12) | 8.97 (0.13) | 12.35 (0.05) |
| 128 | 11.48 (0.06) | 12.87 (0.04) | 5.92 (0.10) | 8.77 (0.10) | 12.22 (0.04) |
| 192 | 11.72 (0.04) | 12.94 (0.04) | 6.58 (0.11) | 9.07 (0.08) | 12.33 (0.04) |

The arm's first copy costs 12.4 to 12.9 nats, and 13.0 to 13.1 with the read off.

**Where the register path looks.** For a position $q$ of the second copy, the token to predict stood in the first copy at $p = q - n + 1$. The share of the second copy's positions at which the kernel of layer 1 ([07, §4.1](07_Register_Path_Arm.md#41-the-read-off-switch-and-the-kernel)) gives $p$ the largest of its weights over all strictly earlier tokens, with the standard error over batches of four sequences, where chance is one over the number of earlier tokens:

| random tokens | the kernel of layer 1 | chance | the field of SR2-NP-NC-XF, its best head |
| ---: | ---: | ---: | ---: |
| 32 | 15.3% (1.3) | 0.20% | 91.7% |
| 64 | 10.3% (0.9) | 0.21% | 90.6% |
| 128 | 5.4% (0.3) | 0.22% | 92.0% |
| 192 | 2.4% (0.2) | 0.24% | 91.3% |

At layer 0 the kernel is zero by construction (§5).

1. **The arm copies a little.** With 32 random tokens its second copy costs 1.76 nats less than its first, 11.15 against 12.92. With 192 it costs 0.65 less, 11.72 against 12.37.
2. **What it copies is the read's.** With the read off the second copy costs 12.9 nats at every length, 1.2 to 1.8 above the model's.
3. **The copy fades with the length, as a path through 32 registers should.** The second copy's loss rises with each longer $n$, and the kernel's rate falls from 15.3% of the positions with 32 random tokens to 2.4% with 192. Under the field the rate does not fall with the length.
4. **It is far from the other two reads by content.** The second copy is 5.0 to 5.6 nats above SR2-NP-NC-XF's and 2.2 to 2.7 above SR2-NP's. It is 0.6 to 1.3 nats below SR2-NC's, whose pair force does not copy.
5. **Finding the token is the limit here.** The field puts its largest weight on the token to copy at more than 80% of the positions and is limited by what one push can carry ([09, §4](09_SR2_NP_NC_XF_Results.md#4-the-copy-test)). The register path finds that token at 15.3% of the positions at best.

Outputs: [`copy_test_sr2npncrc.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/copy_test_sr2npncrc.txt), [`copy_test_sr2npncxf.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/copy_test_sr2npncxf.txt).

## 5. Recall in ordinary text

**What it reads.** How much each pathway carries where a token of ordinary text is recalled. The recall pathway probe ([`debug/recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py); [Recall_Pathway_Probe.md](../depth_ladder/Recall_Pathway_Probe.md)) runs on 16 windows of 512 tokens of the ladder's OpenWebText validation file, the windows of the other models' own readings. A recall position is one whose target token last occurred earlier in the window: near if 1 to 16 positions back (317 positions), far if 17 to 256 (1,507 positions). A control position is one whose target does not occur earlier (4,198 positions). The reading is the change of the per-token loss when one pathway is cut, averaged within a window and then over windows.

Change of the loss in nats, with the standard error over windows:

| cut | far recall | near recall | control | all positions |
| --- | ---: | ---: | ---: | ---: |
| the read off at both layers | +1.399 (0.107) | +1.303 (0.137) | +0.873 (0.029) | +0.902 (0.034) |
| the read off at layer 1 only | +1.421 (0.098) | +1.420 (0.145) | +0.991 (0.045) | +0.904 (0.042) |
| the read off at layer 0 only | +0.434 (0.032) | +0.482 (0.053) | +0.483 (0.018) | +0.493 (0.017) |
| the earlier occurrence removed from the channels, layer 1 | +0.001 | +0.004 (0.002) | +0.000 | +0.000 |
| the earlier occurrence removed from the channels, layer 0 | +0.024 (0.002) | +0.384 (0.053) | +0.003 (0.002) | +0.021 (0.002) |
| the velocity entering layer 1 set to zero | +0.113 (0.012) | +0.128 (0.027) | +0.089 (0.008) | +0.084 (0.006) |

The same switch on the field of SR2-NP-NC-XF, on the same windows ([09, §5](09_SR2_NP_NC_XF_Results.md#5-recall-in-ordinary-text)):

| cut | far recall | near recall | control | all positions |
| --- | ---: | ---: | ---: | ---: |
| the field off at both layers | +1.579 (0.140) | +1.571 (0.156) | +0.766 (0.046) | +0.827 (0.053) |
| the field off at layer 1 only | +1.405 (0.134) | +1.340 (0.160) | +0.611 (0.042) | +0.699 (0.048) |
| the field off at layer 0 only | +0.052 (0.018) | +0.105 (0.035) | +0.101 (0.013) | +0.087 (0.008) |

How often the route gives the earlier occurrence the largest of its weights over all strictly earlier tokens, with the standard error over windows, and the mean weight on it after renormalising over those tokens:

| route | far pairs | near pairs | mean weight, far pairs |
| --- | ---: | ---: | ---: |
| the register path's kernel, layer 1 | 10.4% (0.9) | 16.4% (2.3) | 0.047 |
| the field of SR2-NP-NC-XF, layer 1, its best head | 12.9% (1.2) | 21.3% (4.2) | |
| the field of SR2-NP-NC-XF, layer 1, weights averaged over the 8 heads | 10.1% (1.1) | 15.8% (3.3) | |
| chance | 0.48% | 1.36% | 0.0048 |

The kernel is built from the scores and weights recorded in the model's own forward pass. On these windows the write's readout rebuilt from the record agrees with the model's to 1e-5, and the read's increment rebuilt from its weights agrees exactly ([07, §4.1](07_Register_Path_Arm.md#41-the-read-off-switch-and-the-kernel)).

1. **The read carries recall.** Switching it off costs 1.40 nats per far recalled token, against 0.87 at control positions. This is the first half of RC4, whose bar is 0.10.
2. **Less of its work is specific to recall than the field's.** The excess over the control positions is 0.53 nats for the read and 0.81 for the field.
3. **The read of earlier tokens is layer 1's.** Off at layer 1 alone the read costs 1.42 nats per far recalled token and 0.99 at control positions.
4. **Layer 0's read is not a read of earlier tokens.** Off at layer 0 alone it costs 0.43 nats at far recall, 0.48 at near recall and 0.48 at control positions: the same everywhere. Every register enters layer 0 at salience 1, so the write of layer 0 keeps the registers' trained starting vectors, and nothing a token writes there reaches the read ([07, §4.1](07_Register_Path_Arm.md#41-the-read-off-switch-and-the-kernel)). Cell 6b-8 confirms it on the trained weights: the bank that layer 0 reads differs from the starting vectors by exactly 0. The read weights depend on the token's own state and the values are 32 fixed vectors, so the increment at layer 0 is a learned map of the token's state, added after the integrator step. The field has no such part: off at layer 0 it costs 0.05 to 0.10 nats.
5. **The kernel addresses the recalled token** in 10.4% of the far pairs, 22 times chance, with a mean weight on it of 0.047 where chance is 0.0048: the second half of RC4, whose bar is 10%. That is the rate of the field's weights averaged over its heads (10.1%) and below its best head's (12.9%). In ordinary text the register path addresses the recalled token nearly as often as the field does; on the copy test the two are far apart (§4).
6. **The channels of layer 1 carry no recall,** as in SR2-NP-NC-XF and SR2-NC. In SR2-NP the same cut costs 0.364 nats per far recalled token.
7. **Layer 0's channels carry the near context:** removing the earlier occurrence from them costs 0.38 nats per near recalled token, against 0.22 in SR2-NP-NC-XF and 0.34 in SR2-NP.

Output: [`recall_pathway_sr2npncrc_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2npncrc_owt.txt); SR2-NP-NC-XF's: [`recall_pathway_sr2npncxf_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2npncxf_owt.txt).

## 6. The two layers

The best checkpoint read by the ladder notebook's diagnostic cells ([Ladder_Notebook_Diagnostic_Cells.md](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md)), beside the four other trained models of the series read by the same cells:

| reading | SR2-NP-NC-RC | SR2-NP-NC-XF | SR2-NP | SR2-NC | SR2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| stiffness of the wells at layer 0, median (cell 6b-13) | 2.37 | 1.99 | 7.29 | 2.56 | 8.93 |
| stiffness of the wells at layer 1, median (cell 6b-13) | 3.02 | 2.67 | 4.31 | 0.003 | 5.46 |
| length of layer 0's step relative to the state (cell 6b-9) | 6.44 | 7.31 | 5.97 | 6.79 | 5.96 |
| length of layer 1's step relative to the state (cell 6b-9) | 0.842 | 0.737 | 0.747 | 0.135 | 0.715 |
| loss of the first layer alone above the model's, nats (cell 6b-7) | 0.999 | 1.051 | 0.744 | 0.025 | 0.735 |
| velocity reset, change in perplexity (cell 6b-7) | +9.4% | +6.2% | +5.6% | +2.5% | +3.9% |
| whole stack in 3 steps over the same time, nats (cell 6b-7) | 0.520 | 0.358 | 0.404 | 0.121 | 0.405 |
| share of layer 0's step the wells do not make, median per token (cell 6b-12) | 0.462 | 0.180 | 0 | 0.145 | 0.053 |
| share of layer 1's step the wells do not make, median per token (cell 6b-12) | 1.038 | 0.951 | 0 | 0.005 | not read |

The stiffness of a well's direction is $\omega \Delta t$ (§7). The share the wells do not make is the distance between the layer's step and the step under $V_\theta$ alone with the LayerNorm, relative to the step's length; what makes it is the read here, the field in SR2-NP-NC-XF and the pair force in SR2-NC and SR2. A share above 1 means the step under the wells alone ends farther from the layer's output than the layer's input is.

Three more readings on the arm alone. Cell 6b-11 scales the read's increment by a factor at inference, on 8 batches of 4 sequences:

| factor on the read's increment | 1 (as trained) | 0.8 | 0.5 | 0.2 | 0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| perplexity | 64.76 | 67.24 | 80.29 | 113.05 | 160.77 |
| loss above the model's, nats | 0 | 0.038 | 0.215 | 0.557 | 0.909 |

Cell 6b-8 reads the read's size and what the registers hold, on 12 batches of 4 sequences:

| reading | layer 0 | layer 1 |
| --- | ---: | ---: |
| the gate, the hyperbolic tangent of its trained parameter | −0.011 | −0.023 |
| root mean square of the read's increment over that of the state, before the LayerNorm | 0.855 | 1.747 |
| largest change of a register from its starting vector | 0 | 13.6 |

Its two ablations: with the read off the perplexity goes from 61.54 to 147.77 (0.876 nats), and with the registers held at their starting vectors at both layers, the read still on, to 416.89 (1.913 nats).

1. **The second layer's step is the read's.** The step under the wells alone misses layer 1's step by more than its length, and the read's increment is 1.75 times the size of the state it is added to. In SR2-NP-NC-XF the field makes 95% of that step from inside the integrator; here the read makes it from outside.
2. **The first layer is shared.** The wells make about half of layer 0's step. The other half is the read's map of the token's own state (§5, item 4).
3. **Small gates, large increments.** The gates end at −0.011 and −0.023 and the increments at 0.86 and 1.75 of the state. The gate multiplies a read of unit root mean square and the factor $\Delta t^2 / m_{\mathrm{b}}$ ([07, §1](07_Register_Path_Arm.md#1-the-arm)), so its size alone does not say how much the read moves the token.
4. **The model needs what the registers were written with.** A read of registers that hold only their starting vectors costs twice what no read costs (1.91 nats against 0.88): layer 1's read is fitted to what the tokens write into the registers at layer 1.
5. **The model leans on its read more steeply than SR2-NP-NC-XF on its field.** At half strength it loses 0.215 nats, where SR2-NP-NC-XF loses 0.129 ([09, §6](09_SR2_NP_NC_XF_Results.md#6-the-two-layers)); without the read it is at a perplexity of 160.8, 0.91 nats above its own.
6. **Both layers are needed.** Run with the first layer alone the arm loses 1.00 nats, as SR2-NP-NC-XF does (1.05), where SR2-NC loses 0.025.
7. **The wells are soft at both layers,** 2.37 and 3.02, close to SR2-NP-NC-XF's 1.99 and 2.67 and far from SR2-NP's 7.29 and 4.31.
8. **Under the whole-stack refinement it is a map and not a flow,** as the other four are, and by the widest margin: 0.520 nats above the trained step count at 3 steps and 0.957 at 4.
9. Cell 7 finds all 32 registers active at both layers. Removing the read costs 0.928 nats on its batches (60.56 to 153.20), and removing the registers costs the same, since the read is their only way to a prediction.

## 7. The wells and the channels

**The wells stay soft.** At each token and layer the training log's resonance monitor reads the stiffness $\omega \Delta t$, with

$$\omega = \sqrt{\lambda_{\max} / m}.$$

Here $\lambda_{\max}$ is the largest eigenvalue of the low-rank part of the well bank's potential, linearised at that token, $m$ is the mass and $\Delta t = 4$ the layer step. The monitor runs on one training batch every 500 steps and reports the median over tokens and layers and the share of readings above 2. The low-rank modes are integrated exactly, so a large reading is a stiff well and not an instability. At the last step:

| model | channels | read by content | median | share above 2 |
| --- | --- | --- | ---: | ---: |
| SR2-NP | content-addressed | the content term | 6.08 | 99.8% |
| SR2-NC | moving averages | none (routed pair force) | 1.71 | 49.6% |
| SR2-NP-NC-XF | moving averages | the exchange field | 2.14 | 67.1% |
| SR2-NP-NC-RC | moving averages | the register path | 2.52 | 90.7% |

The arm's median rises steadily through the run: 1.75 at step 4,000, 2.25 at step 20,000, 2.52 at the end. SR2-NP's rises from 2.15 to 6.07 over the same steps of the constant phase. The three models without the content term keep soft wells, whatever stands in its place, which fits the reading of [09, §7](09_SR2_NP_NC_XF_Results.md#7-the-wells-and-the-channels): the stiffening goes with wells fed a context chosen by content.

**The channels shorten, less than with the field.** The five decays start at 0.5, 0.75, 0.95, 0.99 and 0.995 and end at 0.311, 0.662, 0.874, 0.968 and 0.996. SR2-NP-NC-XF's end at 0.268, 0.624, 0.844, 0.958 and 0.995, and SR2-NC's at 0.321, 0.699, 0.912, 0.981 and 0.996. On each of the four shorter channels the arm lies between the two.

**The long channels hold as little as with the field.** [`debug/mechanism_ablations.py`](../../notebooks/conservative_arch/scaleup/debug/mechanism_ablations.py) scores the best checkpoint on 16 sequences of 512 validation tokens (batch seed 20261009), the tokens of the other models' own readings, once unmodified and once for each cut. A swap replaces a sequence's context channels by those of another sequence of its batch at the same positions. An average replaces them by their mean over the batch's sequences at each position, which keeps the position and no content. Both are applied to the three long channels (channels 2 to 4) and to all five; the two short channels carry mostly the current token itself, so the cuts of all five remove the token's identity in every model. Change in perplexity, and in brackets the same change in nats per token:

| cut | SR2-NP-NC-RC | SR2-NP-NC-XF | SR2-NP | SR2-NC |
| --- | ---: | ---: | ---: | ---: |
| none: perplexity of the unmodified model | 64.41 | 59.84 | 58.60 | 73.63 |
| the three long channels from another sequence | +116% (0.77) | +120% (0.79) | +284% (1.35) | +181% (1.03) |
| the three long channels averaged over sequences | +43% (0.36) | +46% (0.38) | +94% (0.66) | +62% (0.48) |
| all five channels from another sequence | +6,305% (4.16) | +5,173% (3.97) | +10,228% (4.64) | +7,475% (4.33) |
| all five channels averaged over sequences | +1,006% (2.40) | +886% (2.29) | +1,322% (2.65) | +1,028% (2.42) |
| the read off | +139% (0.87) | no read | no read | no read |
| the field off | no field | +118% (0.78) | no field | no field |

The spread of the arm's change over the 16 sequences is 14% and 9.6% for the two cuts of the long channels and 22% for the read, so the standard errors are 3.5, 2.4 and 5.5 points. Output: [`mechanism_ablations_sr2npncrc_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/mechanism_ablations_sr2npncrc_output.txt).

- **The arm keeps in its long channels what SR2-NP-NC-XF keeps,** 0.77 nats against 0.79, and less than SR2-NC (1.03) and SR2-NP (1.35).
- **The read weighs as much in this model as the field in the other:** 0.87 nats against 0.78.
- **So the two arms lean on their routes alike and end 0.086 nats apart.** What a trained model loses when a route is switched off does not say what the route is worth.

## 8. The read against the test of a gradient, and causality

"Conservative" names three tests ([04, §3](04_Content_Routes_Compared.md#3-the-routes-side-by-side)): as one potential of all the states, which no route passes; per token with the read held; and per token with the read following the token's own state. [`debug/conservativity_test_checkpoint.py`](../../notebooks/conservative_arch/scaleup/debug/conservativity_test_checkpoint.py) reads the second and the third on the best checkpoint, with the two measures of [09, §8](09_SR2_NP_NC_XF_Results.md#8-the-force-as-a-gradient-and-causality): the asymmetry of the Jacobian in the token's own state, which reads float noise for a gradient and about $\sqrt{2}$ for a Jacobian with no symmetry, and the work around a closed loop of radius 2% of the state's length, relative to the absolute work along it. The table gives the worst of 5 tokens for the asymmetry and the median for the loop work, at layer 0 and layer 1:

| term | what follows the token's state | asymmetry | loop work |
| --- | --- | --- | --- |
| wells | nothing: the channels are held | 4.0e-7, 4.9e-7 | 1e-7, 3e-8 |
| wells | the channels | 1.59, 1.55 | 0.020, 0.019 |
| the read's increment, registers held | its read weights | 1.40, 1.72 | 0.003, 0.003 |

1. **The integrator step is a step under a potential.** With the channels held the wells' force is a gradient in the token's state, as in every model of the series, and the arm has no other force inside the step.
2. **The read is not a gradient, and is not built as one.** It is a displacement added after the step ([07, §1](07_Register_Path_Arm.md#1-the-arm)). With the registers held, its Jacobian in the token's state has no symmetry at either layer, as [Fock_Mechanism_v2.1, §6.5](../Fock_Mechanism_v2.1_Principle_of_Operation.md#65-why-the-read-is-not-the-gradient-of-a-potential) derives.
3. **This separates the arm from SR2-NP-NC-XF on the second test.** With its routing weights held the field is a constant push, the gradient of a linear potential, and it acts inside the step. The read's increment with its read weights held is likewise constant in the token's state, but it is added outside the step, where no potential accounts for it. And it makes the second layer's step (§6).
4. **With the channels following the token's own state the wells fail the third test, as in every model of the series.** The asymmetry is 1.59 and 1.55, the level of a Jacobian with no symmetry, and the closed-loop work is 2% of the absolute work. SR2-NP-NC-XF's wells read 1.72 and 1.51 and SR2-NP's 1.70 and 1.67.

**Causality.** The independent check on the best weights is clean. A change of the future tokens moves no earlier logit, exactly 0 at all 511 cut points and over three draws at five of them. Batch independence is exactly 0. Scoring each position from its prefix alone, at all 512 positions of 3 sequences, changes a logit by at most 4.6e-5 and the loss by −7.2e-9 nats. The registers that a token reads hold only tokens up to its own position; this is the check of that on the trained weights.

Outputs: [`conservativity_test_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/conservativity_test_output.txt) (channels held), [`conservativity_test_livectx_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/conservativity_test_livectx_output.txt) (channels following), [`causality_check_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/causality_check_output.txt).

## 9. Reading

- **At two layers and 0.53B tokens the register path does not take the content term's place.** The arm ends 9.5% above SR2-NP. RC3 misses, as it was called to.
- **The field is the better stand-in.** On the same base, with the same data, batches and schedule, SR2-NP-NC-XF ends 0.086 nats below the arm and level with SR2-NP. The gap between the two arms is there from the moment the read is fully open and does not close.
- **The register path does read by content, weakly.** It carries recall (§5), its kernel points at the recalled token far above chance, and with it the model keeps as little in its long channels as with the field (§7). But it finds the token to copy at 15.3% of the positions at best, where the field finds it at more than 80%, and the model hardly copies (§4).
- **Two properties of the path, both measured, go with that.** It addresses in two hops through 32 registers, and its copy and its address both fade as the sequence to copy grows past 32 (§4). And at two layers the registers are written once and read once: the write of layer 0 keeps the starting vectors, so only layer 1's write puts tokens into the registers, the states that layer 0 produced, and only layer 1's read receives them (§5).
- **Part of the read's work is a map of the token's own state.** Layer 0's read costs 0.43 to 0.48 nats when switched off, at every kind of position. Whatever SR2-NP-NC shows the register path to be worth (RC1), that value will hold this part together with the read of earlier tokens; the two are not yet separated.
- **A decoding state of fixed size costs 9.5% here.** Of the arm, SR2-NP-NC-XF and SR2-NP, the arm is the one whose decoding state does not grow with the context ([07, §2](07_Register_Path_Arm.md#2-why-this-arm)). At this scale it buys that with 0.09 nats against both models that keep every earlier token.
- **It is the one model of the series with a part outside the conservative step, and that part makes its second layer's step.** The integrator step is a step under a potential; the read's increment, added after it, is not a gradient (§6, §8).
- **Both arms without the content term lead SR2-NP early.** The field leads by up to 0.152 nats and the register path by up to 0.035, and SR2-NP catches the second by step 10,500 and the first only at the end of the run.

The model taken to eight layers is the one with the field ([08_Conservative_Attention_at_Eight_Layers.md](08_Conservative_Attention_at_Eight_Layers.md)); there it settles 0.112 nats above SR2-NP-L8 ([13_SR2_NP_NC_XF_L8_Results.md](13_SR2_NP_NC_XF_L8_Results.md)).

## 10. Still to read

- **SR2-NP-NC**, the twin of both arms: RC1, RC2 and RC5 here, and XF1, XF2 and the first half of XF5 in [09](09_SR2_NP_NC_XF_Results.md).
- **The two parts of the read.** What layer 0's map of the token's state is worth on its own, and what layer 1's read of earlier tokens is worth on its own, have been read only as reliance in the trained model.
- **The recalled token alone.** The probe switches the whole read off. A cut that removes only the earlier occurrence from what the registers are written with would read the part of the read's work addressed to that token.

## 11. Caveats

- **One seed.** The gaps of §2 are 0.09 nats, about six times the scatter of a single evaluation, but the spread between seeds has not been measured on this ladder.
- **The start is not the other models'.** The three models see the same batches and evaluation windows but start from different weights ([07, §3](07_Register_Path_Arm.md#3-checks-on-cpu)).
- **Two mechanisms differ between the arm and SR2-NP**, not one: the arm lacks the content term and has the read. Between the arm and SR2-NP-NC-XF one slot differs, the read against the field.
- **Reliance is not value** (§7). The cost of switching the read off in the trained model is not what training without it would cost; that is RC1's reading.
- **The read opens over the first 4,000 steps,** so the gaps of the first two rows of §2's table reflect the warm-up as well as the route.
- **RC4's second half is half a standard error above its bar.** With 1,507 far pairs in 16 windows the reading does not separate the kernel's rate from 10%. The differences of §4 to §7 between the arm and the other models are many times their standard errors.
- **The best checkpoint is one low evaluation** (62.58 at step 31,000). Every reading of §4 to §8 uses it, as the other models' readings use theirs.
- **Two validation files.** The copy test draws its ordinary text from the validation file of the v0-class test, and the other readings use the ladder's, as for the earlier arms.
- **0.53B tokens, two layers.** With more layers the registers are written more than once before the last read; no arm tests that.

## 12. Files

- [The model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-nophi-xinc-sr2), with the best checkpoint, and [the collection](https://huggingface.co/collections/dimitarpg13/semantic-simulation-gen-3-channels-without-content-term-6b333f885bd22c6b4909f619).
- [The run's results folder](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/): the run log, the training record, the leak audits, the diagnostic cells' outputs, the causality and conservativity checks and the ablations.
- The copy test and the recall probe: [`results/pair_force_without_content/`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/) (`copy_test_sr2npncrc`, `recall_pathway_sr2npncrc_owt`).
- Training log: [`L2_SR2-NP-NC-RC_0.5B_OWT_32500steps_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-NP-NC-RC_0.5B_OWT_32500steps_output.txt) and [`training_log.jsonl`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/training_log.jsonl)
- The figure and the gaps of §2: [`_make_rc_gap_fig.py`](../figures/_make_rc_gap_fig.py)
- Design and calls: [07_Register_Path_Arm.md](07_Register_Path_Arm.md); settings: [`sr2_np_nc_rc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_rc.py)
- The other arm on the same base: [09_SR2_NP_NC_XF_Results.md](09_SR2_NP_NC_XF_Results.md)
