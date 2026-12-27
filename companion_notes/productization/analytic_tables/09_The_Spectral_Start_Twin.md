# 9. The Spectral-Start Twin: Setup and Draft Calls

Part of [the analytic-tables readings](README.md).

**What this part is.** The setup of the arm that the decision rule of [part 7](07_The_Frozen_Tables_Arm.md), §7.8, proposes when SF3 hits: [SR2-NP](../Stage3_SR2_Without_Pair_Force.md) as it is, with both tables trained, whose input table and head **start** at the spectral tables instead of at random. Nothing is frozen. It fixes the form and the comparison, reports the design readings behind them (CPU, nothing trained beyond a zero-layer probe), proposes the switch in the notebook, and drafts calls for the author to set. Written 2026-12-26.

**Status.** Drafted, not built, not run. SF3 hit on 2026-12-26 (part 7, §7.7), which by the confirmed rule proposes this arm. The calls of §9.6 and the rule of §9.7 are the note writer's draft: the author sets the probabilities and confirms them before any training. The arm has no name yet; this part calls it **the spectral-start twin**. **It is not run: the author stopped the programme on 2026-12-26** (part 7, §7.8), and the draft calls of §9.6 were never confirmed.

---

## Contents

1. [The question, and what the twin competes with](#91-the-question-and-what-the-twin-competes-with)
2. [The form](#92-the-form)
3. [The start against SR2-NP's](#93-the-start-against-sr2-nps)
4. [Does the optimizer keep the start?](#94-does-the-optimizer-keep-the-start)
5. [The switch in the notebook, as proposed](#95-the-switch-in-the-notebook-as-proposed)
6. [Draft calls](#96-draft-calls)
7. [Draft decision rule](#97-draft-decision-rule)
8. [Readings after training, and cost](#98-readings-after-training-and-cost)
9. [Caveats](#99-caveats)

---

## 9.1 The question, and what the twin competes with

**The question.** SR2-NP-AT, with its tables frozen at the spectral tables, reached a validation loss of 4.944 at step 2,000, where SR2-NP stood at 5.030. By step 4,000 that lead was gone: 4.811 against 4.774 (part 7, §7.7). Does a closed-form start save training tokens in a model that keeps its tables trained, and so can leave the start when it stops helping? The twin is SR2-NP with one change, the starting values of the two tables.

**What it competes with.** Not with the trained tables: it has them, all 38,597,376 numbers, and the same 76,434,307 parameters as SR2-NP. It competes with SR2-NP's random start. The three runs then answer three different questions:

| run | tables | parameters | what it can show |
| --- | --- | ---: | --- |
| SR2-NP | trained, random start | 76,434,307 | the reference |
| SR2-NP-AT | frozen at the spectral tables, two trained maps | 38,131,843 | whether trained tables are needed: a saving in trained parameters |
| the spectral-start twin | trained, spectral start | 76,434,307 | whether a closed-form start saves training steps, or lowers the settled loss |

Only SR2-NP-AT can replace the trained tables. The twin can at best reach SR2-NP's losses sooner, or settle lower. Because training can take it anywhere SR2-NP can go, it should not settle worse by more than the spread between seeds; SR2-NP-AT can, since its logits are held to the 384 directions of its output table.

## 9.2 The form

- **The input table** starts at the spectral input rows as they are in the arm's file, $E^{(0)}$, whose median row length is 2.50, the length SR2-NP's training arrives at (part 7, §7.3).
- **The head** starts at the spectral output rows times the output scale, $0.18 \cdot W^{(0)}$, as stored in the same file (part 7, §7.4).
- **Everything else as in SR2-NP:** Cell 0's settings, the output bias started at the log unigram frequency, the position table, the seed, the schedule, the clip groups (the input table in the per-microbatch group `E`, clipped at 0.3; the head in `lm_head`), the weight decay of 0.01 on both tables.
- **At step 0 the twin computes the same function as SR2-NP-AT**, whose maps start at the identity: $E^{(0)} I = E^{(0)}$ and $0.18 \cdot W^{(0)} I$. The two runs part from the first step on, where the twin moves each of 38.6M table entries and SR2-NP-AT moves 294,912 map entries.

## 9.3 The start against SR2-NP's

Read by the `init` stage on the CPU. An untrained SR2-NP is built as the notebook's cells build it, with its output bias at the log unigram frequency. It is read once with its own random tables and once with the two arrays of the arm's file copied into `E.weight` and `lm_head.weight`. The loss is taken on 16 windows of 512 tokens from the held-out tail of the training pool (8,192 targets), the gradient norms from one backward pass on four of those windows. Row lengths here are raw, with the table's mean row left in, so they differ a little from those of part 7, §7.3.

| reading | random start (SR2-NP) | spectral start |
| --- | ---: | ---: |
| loss before any step, nats | 7.715 | 6.184 |
| input rows, median length | 0.39 | 2.66 |
| head rows, median length | 0.39 | 0.83 |
| input table, median size of an entry | 0.013 | 0.080 |
| head, median size of an entry | 0.013 | 0.022 |
| peak learning rate over that size, input table | 0.089 | 0.015 |
| peak learning rate over that size, head | 0.089 | 0.054 |
| gradient norm, input table | 0.444 | 0.110 |
| gradient norm, head | 0.540 | 0.572 |
| gradient norm, position table | 0.307 | 0.085 |
| gradient norm, all parameters | 0.765 | 0.600 |

- **The twin would start 1.53 nats below SR2-NP,** at the loss of SR2-NP-AT's start (6.184 in both builds; they differ by under 0.001 because the notebook does not seed the other parameters' start).
- **The optimizer's step is small against the input table and not against the head.** AdamW moves an entry by about the learning rate per step whatever the size of its gradient. At the peak rate of 0.0012 that is 1.5% of a typical entry of the spectral input table per step and 5.4% of a typical entry of the head, against 8.9% for SR2-NP's random tables.
- **The input table's gradient is four times smaller than at the random start** (0.110 against 0.444) and well under the per-microbatch clip of 0.3. In SR2-NP-AT the input map collects the gradient of every token and starts at 0.425; a trained table spreads it over the rows of the types that occur.

Code: `stage_init` in [`debug/analytic_tables.py`](../../../notebooks/conservative_arch/scaleup/debug/analytic_tables.py).

## 9.4 Does the optimizer keep the start?

**The probe.** The zero-layer model of part 7, §7.5: the input row of the current token, the model's LayerNorm, the head, the output bias. Here the two tables themselves are trained, from the spectral start and from SR2-NP's random start, for 400 steps of 2,048 token pairs drawn from the training pool, with AdamW at the run's settings (peak rate 0.0012 after 50 warm-up steps, weight decay 0.01 on the tables). The loss is read on 8,192 held-out pairs. Beside it stands part 7's probe, in which the tables are frozen and the two maps are trained.

| step | frozen tables, trained maps | trained tables, spectral start | trained tables, random start |
| ---: | ---: | ---: | ---: |
| 0 | 6.014 | 6.014 | 7.595 |
| 50 | 5.852 | 5.971 | 6.982 |
| 100 | 5.813 | 5.986 | 6.722 |
| 200 | 5.790 | 5.995 | 6.527 |
| 400 | 5.776 | 5.999 | 6.385 |

How much of each start is left, as the change of a table over its starting size (Frobenius norms) and as the median cosine between a row and its start over the 1,000 most frequent types:

| after 400 steps | input table, spectral start | head, spectral start | input table, random start | head, random start |
| --- | ---: | ---: | ---: | ---: |
| change of the whole table | 0.08 | 0.99 | 0.59 | 1.35 |
| change of the 1,000 most frequent rows | 0.11 | 0.47 | 1.26 | 1.19 |
| median cosine with the start, 1,000 most frequent rows | 0.995 | 0.901 | 0.574 | 0.595 |

- **The input table keeps its start.** After 400 steps the rows of the frequent types still point where the factorisation put them (cosine 0.995). A row of the input table receives a gradient only when its type occurs.
- **The head does not.** The table has changed by as much as its own size (0.99), and by 0.47 on the 1,000 most frequent rows. Every head row receives a gradient at every step, through the softmax, and AdamW turns even a small one into a step of about the learning rate: 400 such steps can move an entry by up to 0.48, against a typical entry of 0.022. The rows of rare types are rewritten first.
- **In this probe the trained tables do not improve on their spectral start.** The held-out loss falls for 50 steps, to 5.971, then drifts back to 5.999, while the two maps over frozen tables reach 5.776. The probe sees 0.8M token pairs. The 38.6M table entries fit them, and what they add on held-out pairs is offset by what the steps write into the rows of rare types. The maps, with 294,912 numbers shared by all types, cannot write that.
- **From the random start** the same 400 steps reach 6.385, still above where the spectral start begins.

What this says for the twin: the start is a real head start (1.5 nats, some 450 steps of SR2-NP's training), the input side would keep it, and the head side would lose much of it within a few hundred steps. The probe does not say whether what replaces it is better: a run sees 16,384 tokens per step and has layers, and neither is in the probe.

## 9.5 The switch in the notebook, as proposed

Not built; it would be built once the calls are confirmed.

- **Cell 0:** a third value of the switch, `ANALYTIC_TABLES = 'spectral_start'`, with the same tables file and checksums as SR2-NP-AT. The tag piece `atstart` takes the place of `untied`, so the twin has its own folder. The same refusals as for `'spectral'`.
- **Cell 5:** after the model is built and its output bias is set, the file is loaded and checked as for SR2-NP-AT, and the two arrays are copied into `E.weight` and `lm_head.weight`. Nothing is replaced, so the model, its parameter names, its parameter count and its checkpoints are SR2-NP's.
- **Cell 6:** the clip report of part 7, §7.6, is on, as for every value of the switch other than `'none'`. It prints the `[clip]` lines and no `[maps]` line. It would give the per-microbatch norms of a trained input table, the reference that SR2-NP-AT's report lacks.
- **The CPU tools:** a checkpoint of the twin loads into SR2-NP's model as it is, so `tag_repl` only has to read `atstart` as an untied SR2-NP.
- **Checks on the CPU,** in the verify script of SR2-NP-AT: the tag; the parameter names and count equal SR2-NP's; at step 0 the logits equal those of SR2-NP-AT with its maps at the identity; off, nothing changes.

## 9.6 Draft calls

For the author to set and confirm. The probabilities are the note writer's. Validation losses are those of the notebook's evaluation, on the same batches for every run. Settled perplexity is defined as for every OpenWebText arm: the mean of the last three evaluations once the trend has flattened; SR2-NP's is 58.51.

The draft is a **screen of 6,000 steps**, about 1.2 hours on an A100, and a full run only if the screen shows a lead. SR2-NP-AT's lead was gone by step 4,000, so the evaluations at steps 4,000 and 6,000 are the informative ones. SR2-NP's validation losses there are 5.030 (step 2,000), 4.774 (4,000) and 4.615 (6,000).

| call | statement | probability |
| --- | --- | ---: |
| SS1 | at step 2,000 the twin's validation loss is at or below 5.000, at least 0.03 under SR2-NP's | 50% |
| SS2 | at step 2,000 it is at or below SR2-NP-AT's 4.944: trained tables from this start do at least as well as frozen ones | 40% |
| SS3 | at step 4,000 it is at or below 4.754, at least 0.02 under SR2-NP's | 30% |
| SS4 | at step 6,000 it is at or below 4.595, at least 0.02 under SR2-NP's | 25% |

**Why these probabilities.**

- **SS1.** The twin starts where SR2-NP-AT starts, and SR2-NP-AT held 0.086 nats of lead at step 2,000. The twin has every trained number SR2-NP has, so it should not fall behind SR2-NP; whether it holds a lead of 0.03 depends on how much of the start survives the first hundreds of steps (§9.4).
- **SS2.** Against: in the probe, trained tables from the spectral start generalise worse than frozen tables with maps over the first 400 steps. For: by step 2,000 the run has seen 33M tokens, and SR2-NP-AT's own lead is shrinking by then.
- **SS3 and SS4.** SR2-NP-AT's history says the closed form's content is something SR2-NP learns by itself within about 3,000 steps (part 7, §7.1). A twin that keeps its tables free would then meet SR2-NP's curve, not stay under it. A lasting lead would need the start to place the model in a better region, which nothing measured so far suggests.

## 9.7 Draft decision rule

- **SS4 hits.** The run would continue to step 32,500, and its settled perplexity would be read against SR2-NP's 58.51. With one seed per arm a difference under about 1% would not be established.
- **SS4 misses with the twin within 0.02 of SR2-NP at step 6,000.** The screen would stop there. The reading would be that a closed-form start saves a few hundred steps of 32,500 and changes nothing after: not worth a switch in later arms.
- **The twin is behind SR2-NP by more than 0.02 at step 6,000.** The screen would stop. The start would then cost, and the place to look would be the head (§9.4): the same screen with only the input table started at the spectral rows would separate the two sides.
- **SS2, in every case,** says whether freezing was costing SR2-NP-AT anything by step 2,000.

## 9.8 Readings after training, and cost

**Readings**, on the best checkpoint unless said otherwise:

- The validation loss at every evaluation against SR2-NP's and SR2-NP-AT's, as a lead in steps: the step at which SR2-NP reached the same loss.
- How far the tables moved from their start: the relative change of each table, over all types and over the 1,000 most frequent, and the share of the trained rows that the spectral rows predict, as in part 4 (0.38 of SR2-NP's input rows and 0.35 of its head rows for the 1,000 most frequent types).
- The frequency fifths, as for SF4: where the start's gain, if any, sits.
- The diagnostic cells run for SR2-NP and SR2-NP-AT (part 7, §7.9).

**Cost.** The screen of 6,000 steps is about 1.2 hours on an A100 at SR2-NP's 0.74 s per step; a full run of 32,500 steps about 6.6 hours. It would follow the arm with the trained gain (part 10).

## 9.9 Caveats

- **One seed.** The spread between training seeds has not been measured for these models. A difference in settled perplexity under about 1% would not be established by one run of each (§9.7).
- **The comparison carries the start alone.** The twin and SR2-NP differ only in the starting values of the two tables. Every other parameter starts as the notebook's cells start it.
- **The probe of §9.4 is a zero-layer model** over 400 steps. It says how fast the optimizer moves the tables away from each start, not where they end.
