# SR2-NC-PFK64: Does Coverage Limit the Pair Force's Read?

**Status 2026-12-29.** The arm ran to step 15,000 and its stop rule (§6) stops it there: over the 11 evaluations from step 10,000 to step 15,000 it is 2.27% behind SR2-NC on average, and behind at every one (§8). PK4 is a miss by the rule. On the step-15,000 checkpoints of both arms PK1 hits, at layer 0, and PK2 and PK3 miss (§8.5): the router with 64 slots selects the right source more often, but the model leans less on its pair force, and neither model copies. The calls PK1 to PK4 (§4) were confirmed by the author on 2026-12-28, before the arm ran, and so was the stop rule. One seed. The step-15,000 checkpoint, the logs, the readings of §8.5 and the code are on the Hub ([model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-xinc-topk64-sr2)).

The series this arm belongs to, its terms and the two kinds of context channel are set out in [00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md).

## Contents

- [1. The arm](#1-the-arm)
- [2. Why it runs](#2-why-it-runs)
- [3. Checks on CPU](#3-checks-on-cpu)
- [4. The calls](#4-the-calls)
- [5. What the outcomes would mean](#5-what-the-outcomes-would-mean)
- [6. A stop rule at step 15,000](#6-a-stop-rule-at-step-15000)
- [7. Card, time and launch checks](#7-card-time-and-launch-checks)
- [8. The run to step 15,000](#8-the-run-to-step-15000)
- [9. Files](#9-files)

## 1. The arm

SR2-NC-PFK64 is SR2-NC with one more change: the pair force's router keeps the 64 highest-scoring earlier tokens of each token instead of 16 (`TOP_K = 64`). SR2-NC is SR2 with no content term in the context channels ([01_Design_and_Calls.md](01_Design_and_Calls.md), §2), so the routed pair force is its only read of earlier tokens addressed by content.

The number of sources kept is not the shape of any parameter. The arm has SR2-NC's 76,387,790 parameters, and a build at one generator seed gives SR2-NC's starting weights exactly: the change adds no random draw of its own. The trained runs do not start from the same weights, since the notebook builds the model before it seeds the generator and each run starts from its own random draw. The two arms see the same batches. They differ only in how many earlier tokens each token's pair force sums over: up to 64 instead of up to 16, and fewer for the first tokens of a window.

## 2. Why it runs

SR2's router points the right way, but weakly. On the copy test with 32 random tokens, it selects the token after the earlier occurrence for 11.7% of the second copy's positions at layer 0, 3.6 times chance ([01_Design_and_Calls.md](01_Design_and_Calls.md), §5). If SR2-NC's router behaves the same way, its read may be limited by coverage: the right earlier token often ranks high, but not among the first 16.

For the same scores, the 64 highest contain the 16 highest. Four times the slots then give at least as many selections and up to four times as many. The arm asks whether a pair force that can sum over 64 sources takes over reading by content where 16 do not.

It cannot help with a limit on the other side. The pair force writes along the line between two normalised states and through two low-rank maps (01, §3). If the router finds the right token and the force cannot turn it into a copy, more slots change nothing.

## 3. Checks on CPU

[`verify_topk64_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_topk64_build.py) builds both arms through the ladder notebook's own Cells 0 to 5b. Both are built with the pair-force checkpoint on, as SR2-NC runs. Output: [`verify_topk64_build_output.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_topk64_build_output.txt).

| check | SR2-NC | SR2-NC-PFK64 |
| --- | ---: | ---: |
| tag part | `topk16` | `topk64` |
| parameters | 76,387,790 | 76,387,790 |
| sources kept by the router at every call | 16 | 64 |
| CPU time of one forward and backward, 2 sequences of 512 | 8.18 s | 16.03 s |
| memory saved for the backward, micro-batch 16, pair-force checkpoint on | 10.3 GiB | 10.3 GiB |
| the same, checkpoint off | 26.9 GiB | 54.6 GiB |

- **Starting weights:** identical, tensor by tensor, when the two are built at one generator seed.
- **Loss on the same batch, same weights:** higher by $6.4 \times 10^{-5}$ in the new arm.
- **Gradient into earlier tokens:** above zero at both layers, as in SR2-NC.

The memory saved for the backward is counted from autograd's saved tensors, with the parameters left out and each storage counted once. With the checkpoint on, the pair force's intermediates are not kept; they are rebuilt one layer at a time in the backward pass. During that rebuild one layer's intermediates are held: about 8 GiB at 16 sources and about 22 GiB at 64, from the rows with the checkpoint off.

## 4. The calls

Proposed 2026-12-28 and confirmed by the author the same day, before the arm runs and before SR2-NC's readings. They are read on the same readings as PF3 to PF5 ([01_Design_and_Calls.md](01_Design_and_Calls.md), §4), on the best checkpoint.

| call | prediction | probability |
| --- | --- | --- |
| PK1 | coverage: on the copy test with 32 random tokens, at one layer at least, the router selects the first copy's next token for at least twice SR2-NC's share of the second copy's positions, or for at least 60% of them | 60% |
| PK2 | reliance at recall: switching the pair force off costs at least 0.10 nats per token at far recall positions, the bar of PF3 | 50% |
| PK3 | copying: with 32 and 64 random tokens the second copy is at least 1.0 nat below SR2-NP-NC's, and switching the pair force off raises it by at least 1.0 nat, the bar of PF5 | 35% |
| PK4 | value: SR2-NC-PFK64 settles at least 1% below SR2-NC | 35% |

**Why these numbers.**

- **PK1.** For the same scores the share can only grow with the slots, so the call fails only if training with 64 slots makes the router rank less sharply. A router with four times the slots is under less pressure to put the right token first.
- **PK2, PK3.** Each needs the force to use what the router selects. PK2 is a little likelier than PF3 because the right token is selected more often. PK3 is scarcely likelier than PF5, because the write is unchanged (§2).
- **PK4.** The 0.3% the pair force was worth in SR2 is no guide here: without the content term it has more to do. A 1% gap is half the evaluation scatter, so PK4 is read on the paired gap by phase as well, and with one seed it counts as supporting evidence.

## 5. What the outcomes would mean

| outcome | reading |
| --- | --- |
| PK1 hits, PK3 misses | more slots widen the read, but the force cannot turn it into a copy: the limit is what the pair force can write |
| PK1 misses | the limit is how the router ranks earlier tokens, not how many it keeps |
| PK1 and PK3 hit, and PF5 misses on SR2-NC | coverage was the limit: given enough slots, the routed pair force copies |
| PK3 misses, and PF5 misses on SR2-NC | the routed pair force does not copy with 16 slots or with 64 |

## 6. A stop rule at step 15,000

Decided by the author on 2026-12-28, before the arm runs.

- **The rule.** At step 15,000, the paired gap of SR2-NC-PFK64 against SR2-NC, 100 times the logarithm of the ratio of their perplexities, is averaged over the 11 evaluations from step 10,000 to step 15,000. If SR2-NC-PFK64 is not at least 0.5% better, a mean gap above −0.5%, the run stops after its evaluation and checkpoint at step 15,000. Otherwise it runs to the end.
- **If it stops.** PK4 is recorded as a miss by the rule, with the gap. PK1 to PK3 are read on the step-15,000 checkpoints of both arms, paired at the same step, instead of on the best checkpoints: SR2-NC's is `…_step15000.pt`, at perplexity 90.56. Those readings then describe the stable phase of the schedule, not a settled model.
- **The tool.** [`paired_gap.py`](../../notebooks/conservative_arch/scaleup/debug/paired_gap.py), given the two logs and `--stop-above -0.5`, prints the gaps, their mean and STOP or CONTINUE. It reads a printed log or a `training_log.jsonl`, and refuses the rule if an evaluation of the range is missing.
- **What it saves.** 17,500 of the 32,500 steps: about 10 to 13 hours of the rented card at the estimate of §7.

**Why the bar is −0.5%.** PK4 asks for a settled gap of −1%. On ten earlier pairs of arms of this ladder ([EXPERIMENTS](../../EXPERIMENTS.md)), each against the arm it changes one thing in, with the same seed and the same evaluation batches, the decay of the learning rate moved the gap from its mean over steps 10,000 to 15,000 to its settled value as follows:

| arm, against | mean gap, steps 10,000 to 15,000 | settled gap | move in the decay |
| --- | ---: | ---: | ---: |
| SR2-NP, against SR2 | −0.46% | +0.33% | +0.79 |
| SR2-mix, against SR2 | −2.22% | −0.41% | +1.80 |
| SR2-T, against SR2 | +4.15% | +4.94% | +0.79 |
| SR2-NP-T, against SR2-NP | −1.45% | +1.42% | +2.88 |
| PMX-K16-NP, against SR2-NP | −11.61% | −7.64% | +3.96 |
| FO-b-PMX-K16-NP, against PMX-K16-NP | −2.09% | −1.51% | +0.58 |
| Twin PB, against SR2-NP | +4.66% | +7.63% | +2.97 |
| SR2-NP-L8-LN0, against SR2-NP-L8 | +1.97% | +1.66% | −0.32 |
| SR2-NP-L8-R3, against SR2-NP-L8 | −0.26% | +0.78% | +1.05 |
| L8-PMX-K16-NP, against SR2-NP-L8 | −0.93% | −1.47% | −0.54 |

The settled gap is taken between the means of the last three evaluations. In eight of the ten pairs the decay moved the gap against the arm, and its largest move in an arm's favour was 0.54 points. An arm that is not 0.5% ahead by step 15,000 would need a larger gain in the decay than any of the ten pairs showed.

## 7. Card, time and launch checks

- **Card.** An A100 80 GB, the rented machine. SR2-NC peaked at 20.8 GB at batch 16 on a 40 GB card with the pair-force checkpoint on. With 64 sources, holding one layer's rebuilt pair force adds up to about 14 GiB, so the peak could reach about 35 GB. That is over the 33.9 GB a 40 GB card allows the batch probe, which would then choose 8 sequences by 4 instead of 16 by 2 and break the pairing with SR2-NC.
- **The checkpoint stays on, on the 80 GB card too.** Without it, the saved memory alone is 54.6 GiB at batch 16, near the probe's budget on that card.
- **Time, estimated.** SR2-NC ran at 1.33 s per step with evaluations on its card. At the CPU's ratio of 1.96 that is about 2.6 s per step, about 23 hours. On the 80 GB card, faster by an amount not measured for this pair force: about 18 to 24 hours.
- **Launch checks.**
  - Cell 0 prints `top_k=64` and the tag of [`sr2_nc_pfk64.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_nc_pfk64.py).
  - Cell 5 prints `params: 76,387,790` and `Auto batch: 16 x accum=2`.
  - Cell 5b prints the `NO CONTENT TERM` block.
  - At steps 50 and 100 the loss is near SR2-NC's 7.6018 and 7.4450. The starting losses differ by $6.4 \times 10^{-5}$, so a difference above 0.02 at step 50 means something else differs.
  - Eval 500 is near SR2-NC's 462.73.

## 8. The run to step 15,000

**The run.** SR2-NC-PFK64 trained from scratch on the A100 80 GB on 2026-12-29, with SR2-NC's seed and SR2-NC's batch of 16 sequences by 2. It therefore saw SR2-NC's batches and was evaluated on SR2-NC's windows at the same steps. The stop rule of §6 was applied at step 15,000, and it stops the run. Training was interrupted at step 15,740; the last evaluation, at step 15,500, reads 95.07 against SR2-NC's 92.91, a paired gap of +2.30%.

### 8.1 The launch checks

The checks of §7 all held.

| check | expected | read |
| --- | --- | --- |
| parameters | 76,387,790 | 76,387,790 |
| batch | 16 by 2 | 16 by 2 |
| training loss at step 50 | within 0.02 of 7.6018 | 7.6123 |
| training loss at step 100 | near 7.4450 | 7.4490 |
| evaluation at step 500 | near 462.73 | 465.65 |
| evaluation at step 1,000 | near 243.23 | 242.50 |

- **Memory.** The batch probe's peak at 16 sequences was 36.3 GB (5.0, 9.5 and 18.5 GB at 2, 4 and 8 sequences), and the training peak 35.5 GB, against SR2-NC's 20.8 GB. The estimate of §7, about 35 GB, held. A 40 GB card allows the probe 33.9 GB less a reserve of 0.8 GB for the optimiser, so the arm does not fit one at this batch.
- **Speed.** 1.94 s per step with evaluations. SR2-NC ran at 1.32 s on a 40 GB card of another host, so the ratio of the two is not a clean cost of the wider router.
- **Causality.** The training-time leak monitor reads clean at steps 5,000, 10,000 and 15,000, with a future perturbation of exactly zero.

### 8.2 The stop rule

The paired gap at an evaluation step is $100 \ln(P_{64} / P_{16})$, with $P_{64}$ the validation perplexity of SR2-NC-PFK64 at that step and $P_{16}$ that of SR2-NC. It is the difference of the two validation losses in hundredths of a nat per token, and it is positive when SR2-NC-PFK64 is worse. Both perplexities are read from the runs' printed logs by [`paired_gap.py`](../../notebooks/conservative_arch/scaleup/debug/paired_gap.py); output: [`stop_rule_step15000_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk64_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/stop_rule_step15000_output.txt).

| step | SR2-NC-PFK64 | SR2-NC | paired gap |
| ---: | ---: | ---: | ---: |
| 10,000 | 97.42 | 95.45 | +2.04% |
| 10,500 | 96.00 | 93.71 | +2.41% |
| 11,000 | 97.61 | 95.52 | +2.16% |
| 11,500 | 97.86 | 95.69 | +2.24% |
| 12,000 | 96.33 | 94.00 | +2.45% |
| 12,500 | 97.86 | 95.61 | +2.33% |
| 13,000 | 95.31 | 93.31 | +2.12% |
| 13,500 | 90.34 | 88.39 | +2.18% |
| 14,000 | 94.35 | 91.86 | +2.67% |
| 14,500 | 94.29 | 92.46 | +1.96% |
| 15,000 | 92.74 | 90.56 | +2.38% |

The mean paired gap is +2.27%. The rule asks for a mean below −0.5%. With 64 sources the model is not ahead of the model with 16: it is behind at each of the 11 evaluations, by between 1.96% and 2.67%. The run stops, and **PK4 is recorded as a miss by the rule**.

### 8.3 How the gap opened

![The paired gap of SR2-NC-PFK64 against SR2-NC over the run, on validation and on training](../figures/pair_force_without_content/pfk64_paired_gap.png)

*Figure: the loss of SR2-NC-PFK64 above SR2-NC's, in hundredths of a nat per token, to step 15,000. Blue: the paired gap on validation at each evaluation. Amber: the same difference on the logged training losses, averaged over the ten logged steps of each block of 500 steps; the two arms see the same batches. The shaded band is the window of the stop rule, and the dotted line its bar. Script: [`_make_pfk64_gap_fig.py`](../figures/_make_pfk64_gap_fig.py).*

| steps | validation gap, mean | training gap, mean |
| --- | ---: | ---: |
| 500 to 2,500 | −0.07 | −0.26 |
| 3,000 to 5,000 | +0.41 | +0.38 |
| 5,500 to 9,500 | +1.43 | +1.45 |
| 10,000 to 15,000 | +2.27 | +2.27 |

Both columns are in hundredths of a nat per token. The training gap of a row is the mean difference of the two logs' training losses over the logged steps (one in 50) up to the row's last step and after the row before.

- **The arms start level.** Over the first 2,500 steps SR2-NC-PFK64 is level with SR2-NC or slightly ahead, by up to 0.45 on training near step 1,000.
- **The gap then grows at an even rate.** From about step 1,500 to step 10,000 it rises by about 0.3 per 1,000 steps, and from step 10,000 it holds near 2.3. The learning rate is at its peak from step 1,625 to step 21,125, so all of this is in the stable phase.
- **The training gap equals the validation gap.** In each phase from step 3,000 the two agree within 0.03. The model with 64 sources fits its own training batches less well by the amount it loses on validation: what it loses is fit, and its generalisation is unchanged.

### 8.4 What the result says, and what it leaves open

**Coverage did not limit the perplexity.** Four times the sources gave no gain at any evaluation after step 2,500. On SR2-NC's best checkpoint the router already selected the right source at twice SR2's rate while the model failed to copy ([06_SR2_NC_Results.md](06_SR2_NC_Results.md), §4), which placed the limit in what the pair force can write. A wider read that brings no gain agrees with that reading.

**The wider router widened the read at layer 0, and the force made less of it.** The perplexity does not select a row of §5's table; the readings of §8.5 do. At layer 0 the router selects the right source 2.4 times as often as SR2-NC's (PK1 hits), the force makes no copy of it (PK3 misses), and the model leans less on its pair force at recall (PK2 misses).

**Why the arm is behind, and not level, is not known.** Two candidates, neither tested:

1. **More terms in an unnormalised sum.** The pair force on a token is a sum over the sources its router keeps, with no normalisation over them ([04_Content_Routes_Compared.md](04_Content_Routes_Compared.md), §4.3). The 48 further sources rank below the first 16 by the router's own score, and each adds a term to the force on the token.
2. **A router under less pressure.** With four times the slots the router can keep the right source without ranking it first, so its scores may sharpen less (the reason given for PK1 in §4).

The readings of §8.5 bear on both and separate neither: the force with 64 sources is worth less to its model, and each right source it selects is worth about a sixth as much.

**One seed.** The gap is paired: same seed, same batches, same evaluation windows, and the same sign at 26 of the 30 evaluations to step 15,000. It is still one training run of each arm. The rule needs only that the arm is not ahead by 0.5%, which holds by a margin of 2.8 points.

### 8.5 The readings at step 15,000

**What is read, and on what.** The three readings of SR2-NC's results note, with the same tools, data and settings, on the step-15,000 checkpoint of each arm: SR2-NC's at validation perplexity 90.56 and SR2-NC-PFK64's at 92.74. Both checkpoints are from the stable phase of the schedule, at the peak learning rate; they are not settled models. Each tool builds the model from its run's tag, so SR2-NC-PFK64 is read with 64 sources.

- **The copy test** ([06_SR2_NC_Results.md](06_SR2_NC_Results.md), §4): the v0-class test's sequences, ordinary text followed by $n$ random tokens and the same $n$ tokens again, 16 sequences for each $n$. It gives the loss on the second copy with the pair force as trained and with it switched off at both layers. It also gives how often the first copy's next token is among the sources the router selects for a position of the second copy, at each layer, against the chance rate: the number of slots (16 or 64) over the number of sources the position can select. Tool: [`debug/copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py).
- **The recall pathway probe** (06, §5): 16 windows of 512 tokens of the ladder's OpenWebText validation file, the same windows and positions in both arms (317 near recall, 1,507 far recall and 4,198 control positions). Tool: [`debug/recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py).
- **The mechanism ablations** (06, §7): 16 sequences of 512 tokens of the same file, in 4 batches of 4 with batch seed 20261009. Tool: [`debug/mechanism_ablations.py`](../../notebooks/conservative_arch/scaleup/debug/mechanism_ablations.py).

**The router selects the right source more often at layer 0.** Copy test with 32 random tokens, the reading of PK1: the share of the second copy's positions at which the first copy's next token is selected, with its standard error over batches of four sequences in percentage points:

| layer | SR2-NC, 16 slots | chance | SR2-NC-PFK64, 64 slots | chance |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 18.1% (3.0) | 3.2% | 43.3% (2.0) | 12.9% |
| 1 | 6.9% (2.3) | 3.2% | 12.1% (1.1) | 12.9% |

- **At layer 0 the share is 2.4 times SR2-NC's,** where PK1 asks for twice. Moving SR2-NC's share by one standard error either way puts the ratio between 2.05 and 2.87. With 64 random tokens it is 36.4% against 12.8%, 2.8 times.
- **The slots grew four times and the share 2.4 times.** For the same scores the share can only grow with the slots, so a share 2.4 times as high fits a router that ranks as sharply as SR2-NC's and one that ranks less sharply. The two would be told apart by the rank of the right source among the router's scores, which was not read.
- **At layer 1 the router with 64 slots selects the right source at the chance rate** (0.94 times chance), where SR2-NC's selects it at 2.1 times.

**Selecting the right source does not make a copy.** Loss on the second copy in nats, with the standard error over sequences:

| random tokens | SR2-NC | SR2-NC, pair force off | SR2-NC-PFK64 | SR2-NC-PFK64, pair force off |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 12.55 (0.11) | 12.52 (0.11) | 12.58 (0.11) | 12.59 (0.12) |
| 64 | 12.41 (0.05) | 12.40 (0.05) | 12.43 (0.07) | 12.45 (0.07) |

Neither model copies: with 192 random tokens the first copy costs 12.59 and 12.63 nats, and the second copy costs as much. Switching the pair force off raises SR2-NC-PFK64's second copy by 0.01 and 0.02 nats, where PK3 asks for 1.0.

**Recall in ordinary text.** Change of the loss in nats when a path is cut, with the standard error over windows:

| cut | SR2-NC, far recall | SR2-NC, near recall | SR2-NC, control | SR2-NC-PFK64, far recall | SR2-NC-PFK64, near recall | SR2-NC-PFK64, control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| the pair force off at both layers | +0.100 (0.016) | +0.059 (0.021) | +0.001 (0.005) | +0.064 (0.014) | +0.029 (0.018) | +0.009 (0.004) |
| the pair force off at layer 1 only | +0.000 | +0.000 | −0.000 | +0.018 (0.005) | +0.018 (0.008) | +0.008 (0.002) |
| the earlier occurrence removed from the pair force's sources, layer 0 | +0.024 (0.002) | +0.024 (0.004) | −0.000 | +0.010 (0.001) | +0.008 (0.001) | +0.000 |
| the earlier occurrence removed from the channels and the pair force's sources, layer 0 | +0.134 (0.008) | +0.628 (0.034) | −0.000 | +0.124 (0.007) | +0.650 (0.045) | −0.000 |
| the velocity entering layer 1 set to zero | +0.026 (0.005) | +0.035 (0.013) | +0.018 (0.003) | +0.018 (0.005) | +0.027 (0.016) | +0.019 (0.002) |

At far recall positions the router selects the earlier occurrence for 13.9% of them at layer 0 in SR2-NC (chance 7.7%) and for 34.0% in SR2-NC-PFK64 (chance 28.7%); at layer 1 for 12.6% and 31.4%.

1. **The wider model leans less on its pair force at recall.** Switching it off costs 0.064 nats per token at far recall positions, below PK2's bar of 0.10. SR2-NC at the same step reads 0.100, on the bar; at its best checkpoint it read 0.130 (06, §5).
2. **Each selected earlier occurrence is worth less to the force.** Removing a source the router does not select changes nothing, so the cost of removing the earlier occurrence is its selected share times what it is worth where it is selected. At layer 0 and far recall that is 0.010 / 0.340, about 0.03 nats, in SR2-NC-PFK64, against 0.024 / 0.139, about 0.17 nats, in SR2-NC: about a sixth.
3. **The second layer's pair force does some work in SR2-NC-PFK64.** Switched off at layer 1 alone, it costs 0.018 nats at recall positions and 0.008 at control positions (0.005 over all positions), where in SR2-NC it costs nothing.
4. **Over all positions the force is worth less.** Switching it off costs 0.022 nats per token in SR2-NC-PFK64 against 0.030 on the probe's windows, and on the ablations' 16 sequences +2.4% against +3.0% in perplexity (0.024 against 0.030 nats per token).

**The channels carry the same in both.** On the ablations' sequences, taking the three long channels from another sequence costs +151.8% in SR2-NC-PFK64 and +152.4% in SR2-NC, and averaging them over the sequences +48.8% and +50.6%. The unmodified models read 90.92 and 89.10 on these sequences.

**The two candidates of §8.4.** The readings do not separate them. The force with 64 sources is worth less to its model, overall and at recall, and each right source it selects is worth about a sixth as much as in SR2-NC. In the first the force sums four times as many terms, and a model that keeps the force in range must weight each one less. In the second the router feeds the force more sources unrelated to the target. Both lead to these readings. The router's share at layer 0 cannot say whether it ranks less sharply; only at layer 1, where its selection is at chance, does it plainly rank worse than SR2-NC's.

Outputs: [`copy_test_sr2nc_step15000.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/copy_test_sr2nc_step15000.txt), [`copy_test_sr2ncpfk64_step15000.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/copy_test_sr2ncpfk64_step15000.txt), [`recall_pathway_sr2nc_step15000_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2nc_step15000_owt.txt), [`recall_pathway_sr2ncpfk64_step15000_owt.txt`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/recall_pathway_sr2ncpfk64_step15000_owt.txt), each with a `.json` of the same name; [`mechanism_ablations_sr2nc_step15000_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/mechanism_ablations_sr2nc_step15000_output.txt) and [`mechanism_ablations_sr2ncpfk64_step15000_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk64_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/mechanism_ablations_sr2ncpfk64_step15000_output.txt), in the runs' folders.

### 8.6 Calls

| call | outcome | read at step 15,000 |
| --- | --- | --- |
| PK1 | **hit** | at layer 0 the router selects the first copy's next token for 43.3% of the second copy's positions, against twice SR2-NC's 18.1%, 36.2%; at layer 1 it does not (12.1% against 13.8%) |
| PK2 | **miss** | switching the pair force off costs 0.064 nats (standard error 0.014) per token at far recall positions |
| PK3 | **miss** | switching the pair force off changes the second copy by +0.01 and +0.02 nats; PK3 needs both halves, so it misses whatever SR2-NP-NC gives |
| PK4 | **miss** by the stop rule | mean paired gap +2.27% over steps 10,000 to 15,000 |

PK1 hits and PK3 misses, the first row of §5: more slots widen the read at layer 0, but the force cannot turn it into a copy, and the limit is what the pair force can write. With PF5's miss on SR2-NC ([06](06_SR2_NC_Results.md), §3), the last row holds too: the routed pair force does not copy with 16 slots or with 64. These readings describe the stable phase, at step 15,000, and one seed of each arm.

## 9. Files

- [`run_settings/sr2_nc_pfk64.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_nc_pfk64.py): Cell 0 settings and the expected tag
- [`debug/verify_topk64_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_topk64_build.py): the build check of §3
- [`debug/paired_gap.py`](../../notebooks/conservative_arch/scaleup/debug/paired_gap.py): the paired gap over a range of evaluations and the stop rule of §6
- [`debug/copy_split.py`](../../notebooks/conservative_arch/scaleup/debug/copy_split.py): its tag rebuild now reads `topk<k>`, so the copy test and the recall probe build this arm with 64 sources
- [the run's folder](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk64_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/): the printed training log, to the interrupt at step 15,740, and the stop rule's output
- [`figures/_make_pfk64_gap_fig.py`](../figures/_make_pfk64_gap_fig.py): the figure of §8.3, from the two printed logs
- [`results/pair_force_without_content/`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/): the copy tests and recall probes of §8.5 on both step-15,000 checkpoints (`*_step15000*`); the ablations are in the two runs' folders
