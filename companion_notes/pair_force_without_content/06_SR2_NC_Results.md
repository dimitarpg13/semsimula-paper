# SR2-NC: A Gen 3 Model Trained Without the Content Term

**What this note is.** The result of SR2-NC, the first trained arm of the series: SR2 with context channels that are moving averages, so that the routed pair force is the model's only read of earlier tokens addressed by content. It gives the settled level and the gap to SR2 over the run, scores the calls that can be scored, and reports the readings on the best checkpoint: the copy test, the recall probe, the diagnostic cells and the ablations. The design, the readings' definitions and the calls are in [01_Design_and_Calls.md](01_Design_and_Calls.md); the terms and the two kinds of channel are in [00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md).

**Status 2026-12-29.** SR2-NC is finished and published: [the model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-xinc-sr2), in [the collection on context channels without the content term](https://huggingface.co/collections/dimitarpg13/semantic-simulation-gen-3-channels-without-content-term-6b333f885bd22c6b4909f619), beside SR2 and SR2-NP. PF3 hits; PF4 and PF5 miss. PF1 and PF2 need SR2-NP-NC, which has not run. One seed.

---

## Contents

1. [The arm](#1-the-arm)
2. [Value: the settled level and the gap over the run](#2-value-the-settled-level-and-the-gap-over-the-run)
3. [The calls](#3-the-calls)
4. [The copy test](#4-the-copy-test)
5. [Recall in ordinary text](#5-recall-in-ordinary-text)
6. [The second layer](#6-the-second-layer)
7. [Where the content is kept](#7-where-the-content-is-kept)
8. [Reading](#8-reading)
9. [Caveats](#9-caveats)
10. [Files](#10-files)

---

## 1. The arm

**The content term.** In SR2 each of the five context channels is a weighted average of the earlier states, the token's own included. The weight that channel $j$ gives at position $t$ to the state at position $s \le t$ is a softmax over $s$ of two terms: a distance term $(t - s) \ln \alpha_j$, with a trained decay $\alpha_j$, and a content term, a learned match between a query read from the state at $t$ and a key read from the state at $s$ ([00](00_Context_Channels_Without_the_Content_Term.md#4-the-two-context-channels), §4).

**SR2-NC** keeps the distance term alone (`XI_CONTENT_ROUTE = False`). The weight of the state at $s$ is then proportional to $\alpha_j^{t-s}$ whatever the states hold: each channel is a moving average, the channel of the first conservative models. The query and key maps are absent, 184,320 parameters of SR2's 76,572,110. Everything else is SR2's: two layers, the exact damped flow, the well bank, the routed pair force with its score head keeping 16 earlier tokens, 532,480,000 OpenWebText tokens in 32,500 steps, the same seed, training batches and evaluation windows.

**The run.** One session of 12.0 hours on an A100 40 GB, at a median 1.29 s per step, with the pair force recomputed in the backward pass (`VPHI_FORCE_CHECKPOINT = True`: the same arithmetic and the same tag). Batch 16 by 2, as for SR2. No watchdog trigger, no skipped step, and 2 of 650 logged steps with a gradient norm above 1.0. The first logged losses retrace SR2's: 7.6018 against 7.6064 at step 50, and 7.4450 against 7.4470 at step 100. The leak monitor is clean at all seven audits. An independent check on the best weights ([`causality_check_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/causality_check_output.txt)) is clean too: a change to the future tokens moves no earlier logit, exactly 0 at each of the 511 cut positions, and scoring every prefix alone gives a leak tax of $-6.0 \times 10^{-6}$ nats.

## 2. Value: the settled level and the gap over the run

| model | context channels | pair force | settled perplexity | SR2-NC against it |
| --- | --- | --- | ---: | ---: |
| **SR2-NC** | moving averages | routed, 16 sources | **75.54** | |
| SR2 | with the content term | routed, 16 sources | 58.32 | +29.5% |
| SR2-NP | with the content term | none | 58.51 | +29.1% |
| SR2-L1, one layer | with the content term | routed, 16 sources | 69.15 | +9.2% |

The settled level is the mean of the last three evaluations: 75.58, 74.97 and 76.06 at steps 31,500, 32,000 and 32,500. The best evaluation is 74.19 at step 31,000, one low evaluation at a step where SR2 dipped too.

The gap to SR2 is 0.259 nats per token. The two runs see the same batches and are evaluated on the same windows, so the difference at one step is paired:

| step | phase of the learning rate | SR2 | SR2-NC | gap in nats | twin's step with the same training loss, as a share |
| ---: | --- | ---: | ---: | ---: | ---: |
| 500 | warm-up | 461.81 | 462.73 | +0.002 | |
| 2,000 | stable | 152.73 | 154.02 | +0.008 | |
| 5,000 | stable | 108.37 | 112.22 | +0.035 | 0.89 |
| 10,000 | stable | 85.96 | 95.45 | +0.105 | 0.71 |
| 15,000 | stable | 76.83 | 90.56 | +0.164 | 0.58 |
| 21,000 | stable, its last evaluation | 70.94 | 87.35 | +0.208 | 0.47 |
| 25,000 | decay | 65.92 | 82.50 | +0.224 | |
| 30,000 | decay | 58.07 | 75.13 | +0.258 | |
| settled | | 58.32 | 75.54 | +0.259 | |

The measures are those of [05_Against_the_Frozen_Tables_Arm.md](05_Against_the_Frozen_Tables_Arm.md), §2, computed by [`debug/deficit_curves.py`](../../notebooks/conservative_arch/scaleup/debug/deficit_curves.py) from the two logs.

1. **SR2-NC is behind at all 65 evaluations, and the gap grows in every phase.** Averaged over the evaluations of a phase it is 0.004 nats in the warm-up, 0.118 in the stable phase and 0.238 in the decay.
2. **The decay of the learning rate does not close the gap.** From step 21,000 to the settled level SR2 gains 0.196 nats and SR2-NC 0.145. Over steps 21,500 to 32,500 the gap grows by 0.0058 nats per 1,000 steps, after 0.0069 over steps 15,000 to 21,000.
3. **It has cost half the steps.** At step 21,000 SR2-NC has the training loss SR2 had near step 9,970.
4. **It is a deficit of fit.** The training loss on the same batches, in bins of 1,000 steps, is 0.195 nats above SR2's at step 21,000 and 0.248 at step 32,000, against 0.208 and 0.250 in validation.
5. **A second layer without the content term is worth less than the content term in one layer.** SR2-L1, SR2 with one layer, settles at 69.15, 0.088 nats below SR2-NC with its two layers.

## 3. The calls

Confirmed by the author on 2026-12-28, before the run ([01](01_Design_and_Calls.md#6-the-calls), §6):

| call | prediction | measured | outcome |
| --- | --- | --- | --- |
| PF1 | the content term is worth at least 2% without the pair force: SR2-NP-NC settles at 59.68 or above | SR2-NP-NC has not run | open |
| PF2 | the pair force is worth at least 0.010 nats without the content term | SR2-NP-NC has not run | open |
| PF3 | switching the pair force off costs at least 0.10 nats per token at far recall positions | 0.130 (standard error 0.021) | **hit** |
| PF4 | on the copy test with 32 random tokens the router selects the first copy's next token for at least 30% of the second copy's positions, at one layer at least | 22.2% at layer 0, 4.6% at layer 1 | **miss** |
| PF5 | with 32 and 64 random tokens the second copy is at least 1.0 nat below SR2-NP-NC's, and switching the pair force off raises it by at least 1.0 nat | switching the pair force off changes the second copy by −0.03 and −0.02 nats | **miss** |

PF5 needs both halves, and the second fails, so it misses whatever SR2-NP-NC gives.

## 4. The copy test

**What it reads.** Whether the model can predict a token by finding an earlier token and reading what followed it. The sequences are those of the v0-class test ([The_v0_Class_Test.md](../expressivity/The_v0_Class_Test.md)): ordinary text, then $n$ random tokens drawn from the 20,000 most frequent, then the same $n$ tokens again, 16 sequences for each $n$. Nothing in the first copy can be predicted. Every token of the second copy is fixed by the first. The reading is the mean loss on the second copy, for the model as trained and with its pair force switched off at both layers. Tool: [`debug/copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py), on the best checkpoint.

Loss on the second copy in nats, with the standard error over sequences. The first copy costs 12.4 to 12.6 nats in every column:

| random tokens | SR2-NC | SR2-NC, pair force off | SR2 | SR2, pair force off | SR2, content term cut after training |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 12.49 (0.11) | 12.46 (0.11) | 8.99 (0.19) | 9.39 (0.19) | 12.48 (0.11) |
| 64 | 12.35 (0.05) | 12.33 (0.05) | 8.93 (0.10) | 9.28 (0.10) | 12.28 (0.05) |
| 128 | 12.22 (0.04) | 12.20 (0.04) | 8.82 (0.09) | 9.09 (0.08) | 12.03 (0.04) |
| 192 | 12.33 (0.04) | 12.30 (0.04) | 9.17 (0.09) | 9.39 (0.09) | 11.96 (0.04) |

How often the first copy's next token is among the 16 sources the router selects for a position of the second copy, at layer 0, with the chance rate, 16 over the number of sources the position can select:

| random tokens | SR2-NC | SR2 | chance |
| ---: | ---: | ---: | ---: |
| 32 | 22.2% | 11.7% | 3.2% |
| 64 | 14.2% | 8.8% | 3.3% |
| 128 | 6.1% | 6.4% | 3.6% |
| 192 | 2.5% | 5.2% | 3.9% |

1. **SR2-NC does not copy.** Its second copy costs what its first costs. SR2 brings the second copy down to about 9 nats and loses all of that when its content term is cut after training. Trained without the content term, the model has found no other way to copy.
2. **The pair force adds nothing to the copy.** Switched off, the second copy changes by −0.02 to −0.03 nats.
3. **The router addresses better than SR2's at short range, and not at long range.** At 32 tokens it selects the right source 6.9 times as often as chance, against 3.6 times in SR2. At 192 tokens it selects it less often than chance.
4. **Finding the token does not help.** At 32 tokens the right source is among the 16 selected at 22% of the positions, and the second copy is no cheaper for it. What limits the copy is what the force can write, not what the router can find: the force moves a token's state toward or away from a source's state in some measure of distance, and it cannot carry what the source holds into another direction of the state ([01](01_Design_and_Calls.md#3-what-the-pair-force-can-read-and-write), §3).

## 5. Recall in ordinary text

**What it reads.** How much each pathway carries where a token of ordinary text is recalled. The recall pathway probe ([`debug/recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py); [Recall_Pathway_Probe.md](../depth_ladder/Recall_Pathway_Probe.md)) runs on 16 windows of 512 tokens of the ladder's OpenWebText validation file, the windows of SR2's own reading. A recall position is a position whose target token last occurred earlier in the window: near if 1 to 16 positions back (317 positions), far if 17 to 256 (1,507 positions). A control position is one whose target does not occur earlier (4,198 positions). Tokens that occur more than 8 times in a window are left out. The reading is the change of the per-token loss when one pathway is cut, averaged within a window and then over windows.

Change of the loss in nats, with the standard error over windows:

| cut | SR2-NC, far recall | SR2-NC, near recall | SR2-NC, control | SR2, far recall | SR2, near recall | SR2, control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| the pair force off at both layers | +0.130 (0.021) | +0.074 (0.023) | +0.018 (0.006) | +0.029 (0.006) | +0.044 (0.022) | +0.006 (0.004) |
| the pair force off at layer 1 only | +0.000 | +0.000 | −0.000 | −0.000 | +0.000 | +0.000 |
| the earlier occurrence removed from the pair force's sources, layer 0 | +0.032 (0.003) | +0.029 (0.004) | +0.000 | +0.002 (0.000) | +0.003 (0.001) | −0.000 |
| the earlier occurrence removed from the channels, layer 1 | −0.000 | −0.000 | −0.000 | +0.376 (0.045) | +0.388 (0.061) | +0.000 |
| the earlier occurrence removed from the channels and the pair force's sources, layer 0 | +0.155 (0.009) | +0.699 (0.040) | +0.000 | +0.041 (0.003) | +0.342 (0.051) | +0.001 |
| the velocity entering layer 1 set to zero | +0.033 (0.005) | +0.028 (0.015) | +0.031 (0.003) | +0.008 (0.009) | +0.002 (0.019) | +0.064 (0.006) |

In a model without a content term, removing a token from the channels removes it from the moving averages and renormalises the rest.

1. **SR2-NC leans on its pair force at recall 4.5 times as hard as SR2.** Switching it off costs 0.130 nats per token at far recall positions, against 0.029, and three times SR2's cost at control positions. All of it is layer 0's pair force.
2. **Part of that work is addressed to the recalled token.** Removing only the earlier occurrence from the pair force's sources at layer 0 costs 0.032 nats at far recall positions, against 0.002 in SR2.
3. **The router selects the earlier occurrence** for 15.5% of the far recall positions at layer 0, 2.0 times chance, against 1.35 times in SR2, and for 22.8% of the near ones, 1.4 times chance, against 0.96.
4. **Layer 1's channels carry no recall.** In SR2, removing the earlier occurrence from a token's channels at layer 1 costs 0.376 nats per far recalled token: the content term reads it there. In SR2-NC the same cut costs nothing.
5. **Over all positions, switching the pair force off costs 0.043 nats per token, against 0.013 in SR2.** This is reliance in a trained model. What training without the pair force would cost is PF2's reading.

## 6. The second layer

The best checkpoint read by the ladder notebook's diagnostic cells ([Ladder_Notebook_Diagnostic_Cells.md](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md)), beside SR2 and SR2-NP read by the same cells:

| reading | SR2-NC | SR2 | SR2-NP |
| --- | ---: | ---: | ---: |
| stiffness of the wells at layer 0, median (cell 6b-13) | 2.56 | 8.93 | 7.29 |
| stiffness of the wells at layer 1, median (cell 6b-13) | 0.003 | 5.46 | 4.31 |
| length of layer 0's step relative to the state (cell 6b-9) | 6.79 | 5.96 | 5.97 |
| length of layer 1's step relative to the state (cell 6b-9) | 0.135 | 0.715 | 0.747 |
| loss of the first layer alone above the model's, nats (cell 6b-7) | 0.025 | 0.735 | 0.744 |
| velocity reset, change in perplexity (cell 6b-7) | +2.5% | +3.9% | +5.6% |
| whole stack in 3 steps over the same time, nats (cell 6b-7) | 0.121 | 0.405 | 0.404 |
| pair force's share of layer 0's step per token, median (cell 6b-12) | 0.145 | 0.053 | 0 |

The stiffness of a well's direction is $\omega \Delta t$, the angle a layer step turns along it. The pair force's share is the distance between the layer's step and the step under $V_\theta$ alone with the LayerNorm, relative to the step's length.

1. **The second layer does almost nothing.** Its step is 0.135 of the state's length, against 0.715 in SR2. Its wells have no stiffness left. Run with the first layer alone, the model loses 0.025 nats, where SR2 and SR2-NP lose 0.74.
2. **What the second layer adds is the velocity it carries over from the first.** With the velocity reset, the model scores a perplexity of 80.68, the perplexity of the first layer alone on the same batches.
3. **The first layer's wells are softer too,** and the pair force does 2.7 times as much of its step as in SR2.
4. **Under the whole-stack refinement it is a map and not a flow,** as SR2 and SR2-NP are, with a smaller penalty at each step count.

## 7. Where the content is kept

**What it reads.** How much of the model's prediction rests on the content of each path. [`debug/mechanism_ablations.py`](../../notebooks/conservative_arch/scaleup/debug/mechanism_ablations.py) runs the best checkpoint on 16 sequences of 512 tokens of the ladder's OpenWebText validation file (4 batches of 4, batch seed 20261009), the tokens of SR2's and SR2-NP's own readings. It scores them once with the model unmodified and once for each cut. A cut changes one path at inference:

- **swap:** a sequence's context channels are replaced by those of another sequence of its batch, at the same positions. The channels then hold the content of another text.
- **average:** the channels are replaced by their mean over the batch's sequences at each position. They then hold the position and no content.
- **pair force off:** the pair force is set to zero at both layers.

The swap and the average are applied to the three long channels alone (channels 2 to 4, with trained decays 0.912, 0.981 and 0.996 in SR2-NC), and to all five. The two short channels carry mostly the current token itself, so the cuts of all five remove the token's identity and cost thousands of percent in every model. The cuts of the three long channels are the ones that compare how much two models keep in context. The reading is the change of the perplexity against the unmodified model on the same tokens. Its spread is the standard deviation of that change over the 16 sequences, and the standard error is a quarter of it.

Change in perplexity, and in brackets the same change in nats per token:

| cut | SR2-NC | SR2 | SR2-NP |
| --- | ---: | ---: | ---: |
| none: perplexity of the unmodified model | 73.63 | 58.93 | 58.60 |
| the three long channels from another sequence | +181% (1.03) | +290% (1.36) | +284% (1.35) |
| the three long channels averaged over sequences | +62% (0.48) | +92% (0.65) | +94% (0.66) |
| all five channels from another sequence | +7,475% (4.33) | +12,342% (4.82) | +10,228% (4.64) |
| all five channels averaged over sequences | +1,028% (2.42) | +1,393% (2.70) | +1,322% (2.65) |
| the pair force off | +4.0% (0.039) | +1.0% (0.010) | none |

The spreads of SR2-NC's two cuts of the long channels are 29% and 19% (SR2: 43% and 30%), and that of its pair force 1.4% (SR2: 0.7%). Output: [`mechanism_ablations_sr2nc_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/mechanism_ablations_sr2nc_output.txt).

1. **The moving averages carry about three quarters of what the content-addressed channels carry.** With its three long channels taken from another text SR2-NC loses 1.03 nats per token, against 1.36 for SR2 and 1.35 for SR2-NP. With them averaged it loses 0.48, against 0.65 and 0.66. The differences are several times the standard errors (7 points on SR2-NC's 181%, 11 on SR2's 290%).
2. **The pair force carries four times what it carries in SR2, and it stays small.** Switching it off costs 0.039 nats per token, against 0.010, where the two models are 0.259 nats apart. The recall probe reads the same on other tokens (§5, item 5: 0.043 against 0.013).
3. **With no content in the long channels the two models are nearly level.** With the long channels averaged, SR2-NC scores a perplexity of 118.9 and SR2 113.4: 0.05 nats apart, against 0.22 between the unmodified models on these tokens. With the channels of another text SR2-NC is the better of the two, 206.7 against 229.8. On these tokens, then, most of the gap between the two models is what the content-addressed long channels deliver beyond a moving average. This is a reading of reliance in two trained models (§9).

## 8. Reading

**The pair force does not take over the reading by content.** Training without the content term makes the model lean on its pair force where a token is recalled, and makes the router point at the right token more often. It does not give the model a read that a copy can use: on the copy test the model is where SR2 is with its content term cut after training. The sentence the series tests, that reading individual past tokens "is the role of $V_\phi$" ([Context_Mixing_Mechanisms_in_the_Conservative_Framework.md, §3.2](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#32-multi-channel-xi-causal-ema-context)), does not hold for this pair force in this model.

**The limit is the write, not the read.** The router's selection rate at 32 tokens is twice SR2's, and the positions where the right source is selected are no better predicted. A router that keeps more sources addresses the same force. So the wider router of SR2-NC-PFK64 ([02_Top_K_64_Arm.md](02_Top_K_64_Arm.md)) can raise the selection rate, and by this reading it cannot make the model copy. Run to step 15,000, that arm is 2.27% behind SR2-NC and was stopped by its rule ([02, §8](02_Top_K_64_Arm.md#8-the-run-to-step-15000)). On its step-15,000 checkpoint the router selects the right source 2.4 times as often as SR2-NC's at layer 0, and the model does not copy ([02, §8.5](02_Top_K_64_Arm.md#85-the-readings-at-step-15000)).

**The content term is what the second layer works with.** In SR2 the channels of layer 1 read the recalled token by content, and the layer is worth 0.735 nats. In SR2-NC the channels of layer 1 are moving averages of layer 0's output, the layer's wells are flat, and the layer is worth 0.025 nats. One seed cannot say whether the idle second layer is a consequence of the missing content term or a separate failure of this run that adds to its gap. SR2-NP-NC, which has the same channels, will show whether it repeats.

**What stays open.** How much of the 0.259 nats the pair force recovers (PF1, PF2) needs SR2-NP-NC. Whether a conservative attention in the pair slot, which writes a value separate from its key, takes over where the pair force does not is the question of SR2-NP-NC-XF ([03_Conservative_Attention_Arm.md](03_Conservative_Attention_Arm.md)).

## 9. Caveats

- **One seed.** The gap of 0.259 nats is far above any plausible seed spread; the smaller differences in this note are not.
- **Three corners of four.** SR2-NP-NC has not run.
- **Reliance is not value.** The cost of switching a mechanism off in a trained model does not predict what training without it would cost.
- **The training file.** SR2 read the OpenWebText training file before it was rebuilt on 2026-11-12, and SR2-NC the rebuilt file, with evidence that the draws are the same ([Well_Screen_and_Precision.md](../depth_ladder/Well_Screen_and_Precision.md)). The first logged losses of the two runs agree to 0.005 nats.
- **Two layers, OpenWebText, 0.53B tokens.**
- **The best checkpoint is one low evaluation.** Every reading of §4 to §7 uses it, as SR2's and SR2-NP's readings use theirs.

## 10. Files

- [`run_settings/sr2_nc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_nc.py): the arm's Cell 0 settings.
- [The run's results folder](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/): the run log, the training record, the leak audits, the diagnostic cells' outputs, the causality check and the ablations.
- [`copy_test_sr2nc.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/copy_test_sr2nc.txt) and [`recall_pathway_sr2nc_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2nc_owt.txt): the readings of §4 and §5, with their records beside them.
- [`deficit_curves_nc_and_at_output.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/deficit_curves_nc_and_at_output.txt): the gap over the run.
- [The model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-xinc-sr2), with the best checkpoint, and [the collection](https://huggingface.co/collections/dimitarpg13/semantic-simulation-gen-3-channels-without-content-term-6b333f885bd22c6b4909f619) that holds it beside SR2 and SR2-NP.
