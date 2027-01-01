# SR2-NP-NC-XF: Results of the Training Run

**What this note is.** The result of training SR2-NP-NC-XF, the model whose only read of earlier tokens by content is the exchange field, a conservative attention, over context channels that are moving averages. It gives the settled level and the gap to SR2-NP over the run, scores the calls that this run decides, and reads the best checkpoint: the copy test, recall in ordinary text, the two layers, the channels, and the force as a gradient. The design, the readings' definitions and the calls are in [03_Conservative_Attention_Arm.md](03_Conservative_Attention_Arm.md).

**Status 2026-12-29.** Training is finished, the best checkpoint is read, and the model is published: [the model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-attention-potential-rfqk-norc-nophi-xinc-sr2), in [the collection on context channels without the content term](https://huggingface.co/collections/dimitarpg13/semantic-simulation-gen-3-channels-without-content-term-6b333f885bd22c6b4909f619).

- **XF3 misses, by 0.46%.** The arm settles at 58.78 against SR2-NP's 58.51, level within what one seed resolves.
- **XF4 hits.** Switching the field off costs 1.58 nats per far recalled token, and three heads of layer 1 put their largest weight on the recalled token's earlier occurrence in 12 to 13% of the far pairs.
- **The arm copies a repeated random sequence better than SR2 and SR2-NP:** about 6.2 nats on the second copy against about 9.0. The second half of XF5 holds at every length.
- **XF1, XF2 and the first half of XF5 need the twin SR2-NP-NC,** which has not run.

## Contents

1. [The run](#1-the-run)
2. [Value: the settled level and the gap over the run](#2-value-the-settled-level-and-the-gap-over-the-run)
3. [The calls](#3-the-calls)
4. [The copy test](#4-the-copy-test)
5. [Recall in ordinary text](#5-recall-in-ordinary-text)
6. [The two layers](#6-the-two-layers)
7. [The wells and the channels](#7-the-wells-and-the-channels)
8. [The force as a gradient, and causality](#8-the-force-as-a-gradient-and-causality)
9. [Reading](#9-reading)
10. [Still to read](#10-still-to-read)
11. [Caveats](#11-caveats)
12. [Files](#12-files)

## 1. The run

One session of 6.9 hours on an A100 40 GB, at 0.76 s per step with the evaluations, peak memory 15.9 GB, batch 16 by 2: 32,500 steps, 0.53B tokens of OpenWebText. SR2-NP ran at 0.74 s per step on the same kind of card, 6.6 hours, so the arm's step is 4% slower than the step with the content term the field replaces.

- **The start is close to SR2-NP's.** The first logged loss is 7.6059 at step 50, against SR2-NP's 7.6010.
- **No instability.** No watchdog trigger and no skipped step; the largest logged gradient norm is 0.89, and none of the 650 logged steps is above 1.0.
- **Causal throughout.** The causal probe passes at steps 10,000, 20,000 and 30,000 with no change of the logits at earlier positions, the trained leak probe is clean at the same steps, and the leak monitor is clean at all seven audits.

## 2. Value: the settled level and the gap over the run

The settled perplexity is the mean of the last three evaluations.

| model | channels | read by content | steps 31,500, 32,000, 32,500 | settled |
| --- | --- | --- | --- | ---: |
| SR2-NP-NC-XF | moving averages | the exchange field | 58.76, 58.94, 58.64 | 58.78 |
| SR2-NP | content-addressed | the channels' content term | 58.45, 58.54, 58.55 | 58.51 |

The arm settles 0.0046 nats above SR2-NP, 0.46%. Both have their best evaluation at step 31,000 and both read 56.71 there: that evaluation window reads low for the models that share it (SR2-NC and SR2-NP-L8 have their best there too), so the best checkpoint is not the settled level.

**The gap over the run.** The two models are evaluated on the same windows at the same steps. With $L$ the validation loss, the paired gap at evaluation step $n$ is

$$g(n) = L_{\text{XF}}(n) - L_{\text{SR2-NP}}(n),$$

negative when the arm is ahead.

![The paired gap of SR2-NP-NC-XF against SR2-NP over the run, on validation and on training](../figures/pair_force_without_content/xf_paired_gap.png)

| steps | learning rate | evaluations | mean gap (nats) |
| --- | --- | ---: | ---: |
| 500 to 1,500 | warm-up | 3 | -0.002 |
| 2,000 to 10,000 | constant | 17 | -0.110 |
| 10,500 to 21,000 | constant | 22 | -0.047 |
| 21,500 to 26,000 | decay | 10 | -0.008 |
| 26,500 to 30,000 | decay | 8 | +0.000 |
| 30,500 to 32,500 | decay | 5 | +0.003 |

- **The arm is ahead at 56 of the 65 evaluations.** The nine where it is not are step 1,000 and eight of the last thirteen.
- **Its lead peaks early.** The largest is 0.152 nats at step 6,500, 85.98 against 100.11.
- **SR2-NP catches up under the constant learning rate, not in the decay.** The lead is down to 0.013 nats at step 21,000, the last evaluation before the decay begins. The decay takes the remaining hundredth.
- **The decay is worth less to the arm.** From the mean of the evaluations at steps 19,000 to 21,000 to the settled level the arm gains 0.162 nats and SR2-NP 0.187.
- **The training loss tells the same story with less scatter.** On the shared batches the arm's training loss passes SR2-NP's near step 25,500 and ends 0.006 nats above it, still rising slowly.

## 3. The calls

| call | statement | outcome |
| --- | --- | --- |
| XF1 | the field is worth at least 0.020 nats without the content term | waits for SR2-NP-NC |
| XF2 | it recovers at least half of the content term's value | waits for SR2-NP-NC |
| XF3 | the arm settles at or below SR2-NP, 58.51 | **miss**: 58.78, 0.46% above |
| XF4 | switching the field off costs at least 0.10 nats per far recalled token, and one head of layer 1 puts the largest weight on the earlier occurrence in at least 10% of the far pairs | **hit**: 1.58 nats (standard error 0.14); heads 6, 2 and 5 of layer 1 at 12.9%, 12.8% and 11.8% (§5) |
| XF5 | at every length of the copy test the second copy's loss is at least 1 nat below SR2-NP-NC's, and switching the field off raises it by at least 1 nat | open: the second half holds at every length (6.6 to 7.3 nats, §4); the first half waits for SR2-NP-NC |

XF3 was called at 25%. The miss is 0.0046 nats. A single evaluation scatters by about 0.016 nats near the end of the run (the standard deviation of SR2-NP's last thirteen evaluations about a straight line). The paired gap shares the windows and scatters less: over the last thirteen evaluations its mean is 0.0014 nats and its standard deviation 0.0035. With one seed the ladder cannot attribute a gap of this size to a mechanism.

XF4's second half is the closer of its two: head 6 clears the bar of 10% by 2.4 standard errors.

**What XF1 and XF2 would need.** Their baseline is SR2-NP-NC, the same model with neither route. The nearest trained model is SR2-NC, which has the routed pair force in the field's place and settled at 75.54 ([06](06_SR2_NC_Results.md)); what the pair force contributes there is the open call PF2. If SR2-NP-NC settles near that level, the content term would be worth about 0.255 nats and the field about 0.251, a share of 0.98. That is an expectation, not a score.

## 4. The copy test

**What it reads.** Whether the model can predict a token by finding an earlier token and reading what followed it. The sequences are those of the v0-class test ([The_v0_Class_Test.md](../expressivity/The_v0_Class_Test.md)): ordinary text, then $n$ random tokens drawn from the 20,000 most frequent, then the same $n$ tokens again, 16 sequences for each $n$. Nothing in the first copy can be predicted. Every token of the second copy is fixed by the first. The reading is the mean loss on the second copy, for the model as trained and with the field's force set to zero at both layers. Tool: [`debug/copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py), on the best checkpoint.

Loss on the second copy in nats, with the standard error over sequences:

| random tokens | SR2-NP-NC-XF | SR2-NP-NC-XF, field off | SR2-NP | SR2 | SR2-NC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 6.16 (0.22) | 13.27 (0.14) | 8.99 (0.23) | 8.99 (0.19) | 12.49 (0.11) |
| 64 | 6.20 (0.12) | 13.20 (0.05) | 8.97 (0.13) | 8.93 (0.10) | 12.35 (0.05) |
| 128 | 5.92 (0.10) | 13.18 (0.04) | 8.77 (0.10) | 8.82 (0.09) | 12.22 (0.04) |
| 192 | 6.58 (0.11) | 13.22 (0.04) | 9.07 (0.08) | 9.17 (0.09) | 12.33 (0.04) |

The arm's first copy costs 12.5 to 13.0 nats, and 13.3 to 13.5 with the field off. SR2-NP's first copy costs 12.5 to 12.9.

**Where the field looks.** For a position $q$ of the second copy, the token to predict stood in the first copy at $p = q - n + 1$. The share of the second copy's positions at which a head of layer 1 gives $p$ the largest of its weights over all earlier tokens, where chance is one over the number of earlier tokens:

| random tokens | head 2 | head 5 | head 6 | head 3 | weights averaged over the 8 heads | chance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 91.7% | 84.7% | 83.9% | 37.3% | 83.7% | 0.20% |
| 64 | 90.6% | 84.3% | 82.3% | 34.2% | 83.8% | 0.21% |
| 128 | 92.0% | 86.3% | 85.6% | 32.2% | 84.4% | 0.22% |
| 192 | 91.3% | 85.1% | 83.0% | 26.7% | 77.4% | 0.24% |

At layer 0 no head gives $p$ its largest weight at any position of any length.

1. **The arm copies, in part.** Its second copy costs about half its first: 5.9 to 6.6 nats against 12.5 to 13.0. That is 2.5 to 2.9 nats below SR2-NP and SR2, whose content term carries their copy, and 5.7 to 6.3 below SR2-NC, which has the same channels and no field.
2. **The copy is the field's.** With the field off the second copy costs 13.2 nats at every length, 6.6 to 7.3 above the model's. That is the second half of XF5. The level is above the model's own first copy because switching the field off damages every prediction, the first copy's included.
3. **Three heads of layer 1 address the token to copy,** at 82 to 92% of the positions, and the rate does not fall with the length of the copy. SR2-NC's router found that token at 22% of the positions with 32 random tokens and below chance with 192 ([06, §4](06_SR2_NC_Results.md#4-the-copy-test)).
4. **The address is found one layer late, as a copy needs.** To find $p$, a head must match the current token against the token before $p$, so the key at $p$ has to hold its predecessor. The embeddings do not hold it; layer 0 writes it, through the wells fed by the short channels. This fits the heads addressing at layer 1 and never at layer 0. It is the reading of where the heads look, not a test of what the keys hold.
5. **Finding the token is no longer the limit.** With the right token under the largest weight at more than 80% of the positions, the second copy still costs about 6 nats. On the same sequences the eight-layer matched GPT-2 W2 reaches 1.8 to 2.1 nats, the eight-layer SR2-NP-L8 5.2 to 5.8, and this model at eight layers 4.7 to 5.6 ([13, §5](13_SR2_NP_NC_XF_L8_Results.md#5-the-copy-test)). What one push of the field at the last layer can carry of the token's identity into the state the head reads is what remains; it has not been measured separately.

Outputs: [`copy_test_sr2npncxf.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/copy_test_sr2npncxf.txt), [`copy_test_sr2np.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/copy_test_sr2np.txt).

## 5. Recall in ordinary text

**What it reads.** How much each pathway carries where a token of ordinary text is recalled. The recall pathway probe ([`debug/recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py); [Recall_Pathway_Probe.md](../depth_ladder/Recall_Pathway_Probe.md)) runs on 16 windows of 512 tokens of the ladder's OpenWebText validation file, the windows of SR2-NP's and SR2-NC's own readings. A recall position is one whose target token last occurred earlier in the window: near if 1 to 16 positions back (317 positions), far if 17 to 256 (1,507 positions). A control position is one whose target does not occur earlier (4,198 positions). The reading is the change of the per-token loss when one pathway is cut, averaged within a window and then over windows.

Change of the loss in nats, with the standard error over windows:

| cut | far recall | near recall | control | all positions |
| --- | ---: | ---: | ---: | ---: |
| the field off at both layers | +1.579 (0.140) | +1.571 (0.156) | +0.766 (0.046) | +0.827 (0.053) |
| the field off at layer 1 only | +1.405 (0.134) | +1.340 (0.160) | +0.611 (0.042) | +0.699 (0.048) |
| the field off at layer 0 only | +0.052 (0.018) | +0.105 (0.035) | +0.101 (0.013) | +0.087 (0.008) |
| the earlier occurrence removed from the channels, layer 1 | +0.000 | +0.004 (0.003) | +0.000 | +0.000 |
| the earlier occurrence removed from the channels, layer 0 | +0.012 (0.003) | +0.217 (0.050) | +0.003 (0.002) | +0.012 (0.002) |
| the velocity entering layer 1 set to zero | −0.033 (0.011) | −0.065 (0.020) | +0.121 (0.010) | +0.064 (0.006) |

The same cuts of the channels and of the velocity in SR2-NP, on the same windows:

| cut | far recall | near recall | control |
| --- | ---: | ---: | ---: |
| the earlier occurrence removed from the channels, layer 1 | +0.364 (0.045) | +0.381 (0.059) | +0.000 |
| the earlier occurrence removed from the channels, layer 0 | +0.047 (0.004) | +0.343 (0.049) | +0.000 |
| the velocity entering layer 1 set to zero | +0.038 (0.008) | +0.004 (0.022) | +0.111 (0.006) |

How often a head of the field gives the earlier occurrence the largest of its weights over all earlier tokens, with the standard error over windows:

| layer and head | far pairs | near pairs |
| --- | ---: | ---: |
| layer 1, head 6 | 12.9% (1.2) | 21.3% (4.2) |
| layer 1, head 2 | 12.8% (1.3) | 15.5% (3.3) |
| layer 1, head 5 | 11.8% (1.3) | 11.7% (2.7) |
| layer 1, head 3 | 7.8% (1.1) | 7.9% (2.2) |
| layer 1, weights averaged over the 8 heads | 10.1% (1.1) | 15.8% (3.3) |
| layer 0, weights averaged over the 8 heads | 0.3% (0.2) | 0.5% (0.3) |
| chance | 0.48% | 1.36% |

1. **The field carries the recall.** Switching it off costs 1.58 nats per far recalled token, twice what it costs at control positions. This is the first half of XF4, whose bar is 0.10.
2. **It is layer 1's field.** Off at layer 1 alone it costs 1.40 nats per far recalled token; off at layer 0 alone, 0.05.
3. **The field carries much besides recall.** Off at both layers it costs 0.77 nats at positions where nothing is recalled and 0.83 over all positions. The cut removes all of the field's work, not its read of the recalled token alone, so the part specific to recall is the excess over the control positions, about 0.8 nats.
4. **Three heads of layer 1 address the recalled token,** in 12 to 13% of the far pairs, 25 to 27 times chance: the second half of XF4. They are the three heads that address the copy (§4). Layer 0's heads are at chance.
5. **The channels of layer 1 carry no recall.** Removing the earlier occurrence from them costs nothing, as in SR2-NC. In SR2-NP the same cut costs 0.364 nats per far recalled token: the content term reads the token there. The recall has moved from the channels to the field.
6. **Layer 0's channels still carry the near context:** removing the earlier occurrence from them costs 0.22 nats per near recalled token, against 0.34 in SR2-NP.

Output: [`recall_pathway_sr2npncxf_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2npncxf_owt.txt); SR2-NP's: [`recall_pathway_sr2np_owt.txt`](../../notebooks/conservative_arch/scaleup/results/recall_pathway/recall_pathway_sr2np_owt.txt).

## 6. The two layers

The best checkpoint read by the ladder notebook's diagnostic cells ([Ladder_Notebook_Diagnostic_Cells.md](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md)), beside the three other trained models of the series read by the same cells:

| reading | SR2-NP-NC-XF | SR2-NP | SR2-NC | SR2 |
| --- | ---: | ---: | ---: | ---: |
| stiffness of the wells at layer 0, median (cell 6b-13) | 1.99 | 7.29 | 2.56 | 8.93 |
| stiffness of the wells at layer 1, median (cell 6b-13) | 2.67 | 4.31 | 0.003 | 5.46 |
| length of layer 0's step relative to the state (cell 6b-9) | 7.31 | 5.97 | 6.79 | 5.96 |
| length of layer 1's step relative to the state (cell 6b-9) | 0.737 | 0.747 | 0.135 | 0.715 |
| loss of the first layer alone above the model's, nats (cell 6b-7) | 1.051 | 0.744 | 0.025 | 0.735 |
| velocity reset, change in perplexity (cell 6b-7) | +6.2% | +5.6% | +2.5% | +3.9% |
| whole stack in 3 steps over the same time, nats (cell 6b-7) | 0.358 | 0.404 | 0.121 | 0.405 |
| share of layer 0's step the wells do not make, median per token (cell 6b-12) | 0.180 | 0 | 0.145 | 0.053 |
| share of layer 1's step the wells do not make, median per token (cell 6b-12) | 0.951 | 0 | 0.005 | not read |

The stiffness of a well's direction is $\omega \Delta t$ (§7). The share the wells do not make is the distance between the layer's step and the step under $V_\theta$ alone with the LayerNorm, relative to the step's length; what makes it is the field here and the pair force in SR2-NC and SR2.

One more reading on the arm alone, from cell 6b-6, which scales the field's force by a factor at inference, on 12 batches of 4 sequences:

| factor on the field's force | 1 (as trained) | 0.5 | 0.125 | 0 |
| --- | ---: | ---: | ---: | ---: |
| perplexity | 57.19 | 65.06 | 99.91 | 128.73 |
| loss above the model's, nats | 0 | 0.129 | 0.558 | 0.811 |

1. **The second layer is the field's.** The wells make 5% of layer 1's step. On the tokens of the conservativity check (§8) the field's force at layer 1 is six times the wells', 1.34 against 0.22. Switched off at layer 1 alone, the field costs 0.70 nats per token over all positions (§5).
2. **The first layer is the wells'.** There the field's force is a third of the wells' (0.05 against 0.18), it makes 18% of the step, and switching it off costs 0.09 nats.
3. **The second layer is worth more than SR2-NP's.** Run with the first layer alone, the arm loses 1.05 nats, where SR2-NP loses 0.74 and SR2-NC 0.025. The idle second layer of SR2-NC does not repeat when the pair slot holds the field.
4. **The wells are soft at layer 0 in both models with moving-average channels,** 1.99 here and 2.56 in SR2-NC, against 7.29 and 8.93 with the content term. At layer 1 the arm's wells keep a stiffness of 2.67, below SR2-NP's 4.31, where SR2-NC's are flat.
5. **Without its field the model is at a perplexity of 128.7,** 0.81 nats above its own; at half strength it loses 0.13.
6. **Under the whole-stack refinement it is a map and not a flow,** as the other three are: 0.358 nats above the trained step count at 3 steps and 0.943 at 4.
7. Cell 7 finds the registers unused, as on every model without the reverse channel.

## 7. The wells and the channels

Two things in the training log differ from SR2-NP's by more than the perplexity does.

**The wells stay soft.** At each token and layer the training log's resonance monitor reads the stiffness $\omega \Delta t$, with

$$\omega = \sqrt{\lambda_{\max} / m}.$$

Here $\lambda_{\max}$ is the largest eigenvalue of the low-rank part of the well bank's potential, linearised at that token, $m$ is the mass and $\Delta t = 4$ the layer step. The monitor runs on one training batch every 500 steps and reports the median over tokens and layers and the share of readings above 2. The low-rank modes are integrated exactly, so a large reading is a stiff well and not an instability. At the last step:

| model | channels | read by content | median | share above 2 |
| --- | --- | --- | ---: | ---: |
| SR2-NP | content-addressed | the content term | 6.08 | 99.8% |
| SR2-NC | moving averages | none (routed pair force) | 1.71 | 49.6% |
| SR2-NP-NC-XF | moving averages | the exchange field | 2.14 | 67.1% |

SR2-NP's wells stiffen through the constant-rate phase, from 2.15 at step 4,000 to 6.07 at step 20,000. The arm's median rises from 1.67 to 1.91 over the same steps. Both models without the content term keep soft wells, with the field or with the pair force, so in these three models the stiffening goes with the content term: wells fed a context chosen by content grow much sharper than wells fed a moving average. The arm reaches SR2-NP's perplexity without sharp wells. Cell 6b-13 on the best checkpoint gives the same reading layer by layer (§6): the two models with moving-average channels differ at layer 1, where the arm's wells keep some stiffness and SR2-NC's have none.

**The channels shorten.** The five decays start at 0.5, 0.75, 0.95, 0.99 and 0.995 and end at 0.268, 0.624, 0.844, 0.958 and 0.995. SR2-NC's end at 0.321, 0.699, 0.912, 0.981 and 0.996. With the field present the four shorter channels shorten more than with the pair force, which is what would be expected if the field carries the reads of far tokens and leaves the moving averages the near context.

**The long channels hold less.** [`debug/mechanism_ablations.py`](../../notebooks/conservative_arch/scaleup/debug/mechanism_ablations.py) scores the best checkpoint on 16 sequences of 512 validation tokens (batch seed 20261009), the tokens of the other models' own readings, once unmodified and once for each cut. A swap replaces a sequence's context channels by those of another sequence of its batch at the same positions. An average replaces them by their mean over the batch's sequences at each position, which keeps the position and no content. Both are applied to the three long channels (channels 2 to 4) and to all five; the two short channels carry mostly the current token itself, so the cuts of all five remove the token's identity in every model. Change in perplexity, and in brackets the same change in nats per token:

| cut | SR2-NP-NC-XF | SR2-NP | SR2-NC | SR2 |
| --- | ---: | ---: | ---: | ---: |
| none: perplexity of the unmodified model | 59.84 | 58.60 | 73.63 | 58.93 |
| the three long channels from another sequence | +120% (0.79) | +284% (1.35) | +181% (1.03) | +290% (1.36) |
| the three long channels averaged over sequences | +46% (0.38) | +94% (0.66) | +62% (0.48) | +92% (0.65) |
| all five channels from another sequence | +5,173% (3.97) | +10,228% (4.64) | +7,475% (4.33) | +12,342% (4.82) |
| all five channels averaged over sequences | +886% (2.29) | +1,322% (2.65) | +1,028% (2.42) | +1,393% (2.70) |
| the field off | +118% (0.78) | no field | no field | no field |
| the pair force off | no pair force | no pair force | +4.0% (0.039) | +1.0% (0.010) |

The spread of the arm's change over the 16 sequences is 11% and 7.5% for the two cuts of the long channels and 35% for the field, so the standard errors are 3, 2 and 9 points. Output: [`mechanism_ablations_sr2npncxf_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/mechanism_ablations_sr2npncxf_output.txt).

- **The arm keeps the least in its long channels of the four models.** With them taken from another text it loses 0.79 nats per token, against 1.03 for SR2-NC, which has the same kind of channel, and 1.35 for SR2-NP.
- **With no content in the long channels it is well ahead of the others.** With them averaged, the arm scores a perplexity of 87.5, SR2-NP 113.7 and SR2-NC 118.9: what the field reads by content is still there.
- **The field and the long channels weigh the same in this model:** 0.78 nats for the field, 0.79 for the content of the three long channels.

## 8. The force as a gradient, and causality

"Conservative" names three tests ([04, §3](04_Content_Routes_Compared.md#3-the-routes-side-by-side)): as one potential of all the states, which no route passes; per token with the read held; and per token with the read following the token's own state. [`debug/conservativity_test_checkpoint.py`](../../notebooks/conservative_arch/scaleup/debug/conservativity_test_checkpoint.py) reads the second and the third on the best checkpoint. It captures every layer's input state on 256 validation tokens. For 5 tokens per layer it evaluates a force $F(x)$ with the token's state replaced by $x$ and the other tokens' states held, and takes two measures of how far $F$ is from a gradient in $x$.

**Asymmetry.** With $J = \partial F / \partial x$ and 12 pairs of random vectors $u$, $v$,

$$\mathrm{asym} = \frac{\mathrm{RMS}\left( u^{\top} J v - v^{\top} J u \right)}{\mathrm{RMS}\left( u^{\top} J v,\ v^{\top} J u \right)}.$$

A gradient has a symmetric Jacobian, and the measure reads float noise. A Jacobian with no symmetry at all reads about $\sqrt{2}$.

**Loop work.** The work of $F$ around a circle of radius 2% of the state's length, in a random plane through the state, divided by the sum of the absolute work along the circle. A gradient reads zero.

What a force recomputes from the token's own state is the choice the three tests differ in. The channels of both models include the token itself among their sources, and the field's query is read from the token's state. The table gives the worst of the 5 tokens for the asymmetry and the median for the loop work, at layer 0 and layer 1:

| model | force | what follows the token's state | asymmetry | loop work |
| --- | --- | --- | --- | --- |
| SR2-NP-NC-XF | wells | nothing: the channels are held | 3.7e-7, 3.4e-7 | 7e-8, 9e-8 |
| SR2-NP-NC-XF | field | nothing: the routing weights are held | the force does not change: 0, 0 | 0, 0 |
| SR2-NP-NC-XF | field | its routing weights | 1.56, 1.59 | 0.013, 0.028 |
| SR2-NP-NC-XF | wells | the channels | 1.72, 1.51 | 0.013, 0.020 |
| SR2-NP-NC-XF | wells and field | the channels and the routing weights | 1.70, 1.70 | 0.007, 0.007 |
| SR2-NP | wells | nothing: the channels are held | 2.6e-7, 2.5e-7 | 5e-8, 2e-7 |
| SR2-NP | wells | the channels | 1.70, 1.67 | 0.013, 0.025 |

For the field with its routing held the check moves the token's state by 2% of its length in 12 random directions and records the largest change of the force, which is exactly zero at both layers; the loop work of a constant force is zero.

1. **With the read held, every force of both models is a gradient in the token's state.** This is the sense in which the models are called conservative, and the layer step is a step under such a potential: it evaluates its forces once, at the layer's input, with the channels and the routing computed there.
2. **The field passes that test as a constant push.** With its routing held it does not depend on the token's state at all ([04, §2.2](04_Content_Routes_Compared.md#22-why-a-bilinear-kernel-gives-attention)).
3. **With the read following the token's own state, neither model's force is a gradient, and the two fail alike.** The asymmetry is that of a Jacobian with no symmetry for the field, for the arm's wells under moving-average channels and for SR2-NP's wells under content-addressed channels. The trained field repeats what [04, §3](04_Content_Routes_Compared.md#3-the-routes-side-by-side) measured on G3′: its maps are not tied, so its routing does not derive from an energy.
4. **As work the departure is small in both models:** around a loop of 2% of the state's length the closed work is 0.7 to 2.8% of the absolute work.
5. **So the third test does not separate the two architectures.** A conservative attention in the pair slot and content-addressed channels into the wells stand in the same place on all three tests.

The worst-token loop work scatters widely between draws: for SR2-NP's wells with the channels following, two draws of the same force at layer 1 read 0.55 and 0.07. The medians are the figures to compare, and 5 tokens per layer is a small sample.

**Causality.** The independent check on the best weights ([`causality_check_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/causality_check_output.txt)) is clean. A change of the future tokens moves no earlier logit, exactly 0 at all 511 cut points and over three draws at five of them. Batch independence is exactly 0. Scoring each position from its prefix alone, at all 512 positions of 3 sequences, changes a logit by at most 2.7e-5 and the loss by −2.3e-8 nats.

Outputs: [`conservativity_test_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/conservativity_test_output.txt) (channels held), [`conservativity_test_livectx_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/conservativity_test_livectx_output.txt) (channels following); SR2-NP's: [channels held](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/conservativity_test_output.txt), [channels following](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/conservativity_test_livectx_output.txt).

## 9. Reading

- **At two layers and 0.53B tokens the two routes end level.** A conservative attention acting as a force on the token, over channels that are plain moving averages, reaches the perplexity of channels that read by content. XF3 as stated misses; the gap is 0.46%.
- **The field takes over the reading by content, where the pair force did not.** In SR2-NC the pair force found the recalled token more often than SR2's and could not turn it into a prediction, and the model did not copy ([06, §8](06_SR2_NC_Results.md#8-reading)). The field writes a learned map of the source, separate from the key it is found by. With it the model recalls through the field (§5), copies better than the models with the content term (§4), and keeps less in its long channels (§7).
- **The two models reach the same level by different divisions of work.** In SR2-NP the content term chooses what the wells see, the wells grow stiff, and they make the whole step at both layers. In the arm the wells stay soft and make the first layer's step; the second layer's step is the field's push.
- **The limit expected at two layers did not bind.** The field moves the token's state and the wells see that only at the next layer, which is why XF3 was called low. The trained model does not route the field's read through the wells: its field acts at the last layer and writes into the state the head reads (§6).
- **The field learns its read faster.** It leads by a tenth of a nat through the first third of the run. A cause consistent with that: the field's four maps start random and it acts from the first step, while the content term's query map starts at zero and has to grow. This has not been tested.
- **SR2-NP is still gaining at the end.** It closes the gap under the constant learning rate, gains more from the decay, and its training loss is ahead by 0.006 nats and widening slowly when the run stops. Whether the order turns with more tokens is not something this run can say.
- **The model is not leaner than SR2-NP.** Its decoding state grows with the context as SR2-NP's does ([03, §6](03_Conservative_Attention_Arm.md#6-what-the-outcomes-would-mean)), and its step is 4% slower.
- **It is conservative in the sense SR2-NP is,** on each of the three tests (§8).
- **Of the two routes tried in the content term's place, the field is the better.** The register path on the same base, SR2-NP-NC-RC, settles at 64.06, 0.086 nats above this arm. It carries the recall and hardly copies, and its read acts outside the conservative step ([10_SR2_NP_NC_RC_Results.md](10_SR2_NP_NC_RC_Results.md)).

The same model at eight layers is designed in [08_Conservative_Attention_at_Eight_Layers.md](08_Conservative_Attention_at_Eight_Layers.md). There the question of this section's fourth item returns in another form: with eight layers the field's read can pass through later wells, and whether the model then uses them is read by the same cells. The results are in [13_SR2_NP_NC_XF_L8_Results.md](13_SR2_NP_NC_XF_L8_Results.md): at eight layers the model settles 0.112 nats above SR2-NP-L8, and its field acts at every layer without taking one over.

## 10. Still to read

- **SR2-NP-NC**, the twin: XF1, XF2 and the first half of XF5, and the stiffness, the decays and the second layer of a model with neither route.
- **The recalled token alone.** The probe switches the whole field off. A cut that removes only the earlier occurrence from the field's sources, as the channel cuts do, would read the part of the field's work that is addressed to that token.
- **What the field's write carries of a token's identity** (§4, item 5).

## 11. Caveats

- **One seed**, and a gap of 0.46% is below what one seed resolves. The differences of §4 to §7 between the arm and the other models are many times their standard errors; XF4's second half is not (2.4).
- **The start is not SR2-NP's.** The two models see the same batches and evaluation windows but start from different weights ([03, §3](03_Conservative_Attention_Arm.md#3-checks-on-cpu)).
- **Two mechanisms differ between the two models**, not one: the arm lacks the content term and has the field. The gap compares two complete models; the split needs SR2-NP-NC.
- **Reliance is not value.** The cost of switching the field off in the trained model, 0.8 nats, is not what training without it would cost; that is XF1's reading.
- **The best checkpoint is one low evaluation** (56.71 at step 31,000, where SR2-NP also reads 56.71). Every reading of §4 to §8 uses it, as the other models' readings use theirs.
- **Two validation files.** The copy test draws its ordinary text from the validation file of the v0-class test, and the other readings use the ladder's, as for the earlier arms.
- **0.53B tokens, two layers.**

## 12. Files

- [The model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-attention-potential-rfqk-norc-nophi-xinc-sr2), with the best checkpoint, and [the collection](https://huggingface.co/collections/dimitarpg13/semantic-simulation-gen-3-channels-without-content-term-6b333f885bd22c6b4909f619).
- [The run's results folder](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/): the run log, the training record, the leak audits, the diagnostic cells' outputs, the causality and conservativity checks and the ablations.
- The copy test and the recall probe: [`results/pair_force_without_content/`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/) (`copy_test_sr2npncxf`, `recall_pathway_sr2npncxf_owt`).

- Training log: [`L2_SR2-NP-NC-XF_0.5B_OWT_32500steps_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/L2_SR2-NP-NC-XF_0.5B_OWT_32500steps_output.txt)
- SR2-NP's training log: [`training_log.jsonl`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/training_log.jsonl)
- The figure and the gaps of §2: [`_make_xf_gap_fig.py`](../figures/_make_xf_gap_fig.py)
- Design and calls: [03_Conservative_Attention_Arm.md](03_Conservative_Attention_Arm.md); settings: [`sr2_np_nc_xf.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_xf.py)
