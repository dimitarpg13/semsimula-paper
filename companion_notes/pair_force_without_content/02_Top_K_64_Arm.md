# SR2-NC-PFK64: Does Coverage Limit the Pair Force's Read?

**Status.** Design, 2026-12-28. The arm is set up and checked on CPU, not run. Its calls PK1 to PK4 (§4) were confirmed by the author on 2026-12-28, before it runs. It runs first on the rented A100 80 GB, beside SR2-NP-NC (decided 2026-12-28). It stops at step 15,000 unless it is at least 0.5% ahead of SR2-NC by then (§6, decided 2026-12-28).

The series this arm belongs to, its terms and the two kinds of context channel are set out in [00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md).

## Contents

- [1. The arm](#1-the-arm)
- [2. Why it runs](#2-why-it-runs)
- [3. Checks on CPU](#3-checks-on-cpu)
- [4. The calls](#4-the-calls)
- [5. What the outcomes would mean](#5-what-the-outcomes-would-mean)
- [6. A stop rule at step 15,000](#6-a-stop-rule-at-step-15000)
- [7. Card, time and launch checks](#7-card-time-and-launch-checks)
- [8. Files](#8-files)

## 1. The arm

SR2-NC-PFK64 is SR2-NC with one more change: the pair force's router keeps the 64 highest-scoring earlier tokens of each token instead of 16 (`TOP_K = 64`). SR2-NC is SR2 with no content term in the context channels ([01_Design_and_Calls.md](01_Design_and_Calls.md), §2), so the routed pair force is its only read of earlier tokens addressed by content.

The number of sources kept is not the shape of any parameter. The arm has SR2-NC's 76,387,790 parameters and, with the same seed, starts from SR2-NC's starting weights exactly. The two arms see the same batches. They differ only in how many earlier tokens each token's pair force sums over: up to 64 instead of up to 16, and fewer for the first tokens of a window.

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

- **Starting weights:** identical, tensor by tensor.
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

## 8. Files

- [`run_settings/sr2_nc_pfk64.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_nc_pfk64.py): Cell 0 settings and the expected tag
- [`debug/verify_topk64_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_topk64_build.py): the build check of §3
- [`debug/paired_gap.py`](../../notebooks/conservative_arch/scaleup/debug/paired_gap.py): the paired gap over a range of evaluations and the stop rule of §6
- [`debug/copy_split.py`](../../notebooks/conservative_arch/scaleup/debug/copy_split.py): its tag rebuild now reads `topk<k>`, so the copy test and the recall probe build this arm with 64 sources
