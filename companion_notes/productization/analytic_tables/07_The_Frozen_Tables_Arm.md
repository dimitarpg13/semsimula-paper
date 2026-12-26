# 7. The Frozen-Tables Arm: Setup and Proposed Calls

Part of [the analytic-tables readings](README.md).

**What this part is.** The proposal for the arm that the rule of [part 2](02_Expectations.md) recommends: [SR2-NP](../Stage3_SR2_Without_Pair_Force.md) trained from scratch with the two spectral tables frozen in place of its input embedding and its output head, and two trained maps of 384 by 384. It fixes the form, the tables, the start and the comparison, reports the design readings behind those choices (CPU, an untrained model), and proposes calls. Written 2026-12-26.

**Status.** A proposal. No model is trained and the ladder notebook is not changed. The calls of §7.7, the decision rule of §7.8, the arm's name and the choices listed in §7.10 await the author. The working name in this part is **SR2-NP-SF** (spectral tables, frozen).

---

## Contents

1. [The question](#71-the-question)
2. [The form](#72-the-form)
3. [The tables and the length of their rows](#73-the-tables-and-the-length-of-their-rows)
4. [The scale of the output table](#74-the-scale-of-the-output-table)
5. [The arm at step 0](#75-the-arm-at-step-0)
6. [What stays as in SR2-NP, and what the notebook would need](#76-what-stays-as-in-sr2-np-and-what-the-notebook-would-need)
7. [Calls, proposed](#77-calls-proposed)
8. [Decision rule, proposed](#78-decision-rule-proposed)
9. [Readings after training, and cost](#79-readings-after-training-and-cost)
10. [Choices left to the author](#710-choices-left-to-the-author)
11. [Caveats](#711-caveats)

---

## 7.1 The question

SR2-NP trains 38,597,376 numbers in two tables, half of its 76,434,307 parameters. Tying the two tables removed one of them and cost 1.44% in perplexity ([SR2-NP-T](../Stage3b_SR2_NP_Tied_Embeddings.md), 59.35 against 58.51). This arm would train neither. Each table would be a fixed table computed from pair counts, times a trained square matrix.

**What it would decide.** Whether the trained content of the tables is needed at this scale, or whether a model whose layers and two small maps are trained around closed-form tables reaches the same perplexity. Parts 3 to 5 cannot say: they show that the closed form carries three quarters of a bigram model and resembles the trained tables in part, and that a model trained with other tables cannot take it afterwards.

**What it would not decide.** The time of a training step, which the tables barely enter (part 1, §1.2).

## 7.2 The form

**Definitions.** $E^{(0)}$ is the table of spectral input rows and $W^{(0)}$ the table of spectral output rows (part 1, §1.6), each 50,257 by 384. $A$ and $B$ are 384 by 384 matrices, the **input map** and the **head map**. $s$ is one fixed number, the **output scale** (§7.4). The arm's two tables would be

$$E = E^{(0)} A, \qquad W = s W^{(0)} B .$$

The starting position of a token of type $x$ is row $x$ of $E$ plus the position vector, as now. The logit of type $y$ at a state $h$ is $h \cdot W_y$ plus the output bias, as now. $E^{(0)}$ and $s W^{(0)}$ are fixed; $A$ and $B$ are trained and start at the identity, so the arm starts with the spectral tables themselves.

**Why full matrices.** The factorisation fixes the two tables only up to an invertible linear map (part 1, §1.7), so no choice of coordinates in the stored tables is the right one, and the model must be free to choose.

**Why no offsets.** A vector added to every input row would duplicate the position table, which is trained and added to every token. A vector added to every head row shifts all the logits of a position equally and receives no gradient.

**Why the scale sits in the stored table.** AdamW moves each entry of a matrix by up to about the learning rate at each step. The identity has Frobenius norm 19.6; a head map started at $s$ times the identity, with $s = 0.18$, would have norm 3.5, and the same step would change it 5.6 times as much in proportion. With $s$ in the stored table the two maps start alike, and a step changes each by about what it changes the model's other square matrices.

**Parameters** (the notebook's own cells build SR2-NP on the CPU; `install_spectral_tables` then replaces the two tables):

| | SR2-NP | the arm |
| --- | ---: | ---: |
| trained parameters | 76,434,307 | 38,131,843 |
| of which the two tables, or the two maps | 38,597,376 | 294,912 |
| stored and not trained | none | 38,597,376 |

The tables would remain in memory and in one file shared by every run. A checkpoint would hold the two maps and not the tables.

**Code.** [`spectral_tables.py`](../../../notebooks/conservative_arch/scaleup/spectral_tables.py): `SpectralEmbedding`, `SpectralHead`, `install_spectral_tables`. The trained parameters are named `E.map` and `lm_head.map`, so the training loop's gradient-clip groups, keyed by the first part of a name, stay `E` and `lm_head`.

## 7.3 The tables and the length of their rows

**Which tables.** The frequency-weighted factorisation at rank 384, from the counts of part 1, §1.5: 989,999,999 pairs, over tokens that should be the first half of the pool the arm would draw its windows from. It is the weighting with the lowest zero-layer loss on the held-out slice (part 3).

**The rows need no rescaling.** The length of a row is taken after removing the table's mean row, as in part 4. Medians over all types and by frequency fifth:

| table | all types | Q0 rarest | Q1 | Q2 | Q3 | Q4 most frequent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spectral input rows | 2.50 | 2.18 | 2.33 | 2.44 | 2.60 | 3.09 |
| SR2-NP's trained input rows | 2.52 | 1.87 | 2.32 | 2.52 | 2.73 | 2.96 |
| spectral output rows | 4.52 | 4.79 | 4.83 | 4.68 | 4.43 | 4.23 |
| spectral output rows times 0.18 | 0.81 | 0.86 | 0.87 | 0.84 | 0.80 | 0.76 |
| SR2-NP's trained head rows | 1.21 | 0.79 | 1.02 | 1.19 | 1.33 | 1.43 |

- **The spectral input rows have the lengths SR2-NP's training arrives at,** fifth by fifth, with nothing fitted to the trained model: 2.50 against 2.52 over all types, and both grow with frequency. They would serve as starting positions as they are.
- **The spectral output rows are longer than the trained head rows by a factor near 4, and nearly flat in frequency.** One fixed scale brings them to the trained rows' range (§7.4). The trained head rows grow with frequency by a factor of 1.8 from the rarest fifth to the most frequent; the spectral ones do not.
- **No row is extreme.** From the 5th to the 95th percentile the spectral input rows run from 1.8 to 3.7 and the output rows from 2.8 to 5.7.

Code: `stage_arm`, reading (a), in [`debug/analytic_tables.py`](../../../notebooks/conservative_arch/scaleup/debug/analytic_tables.py).

## 7.4 The scale of the output table

**The problem.** In the model the state that reaches the head has passed a LayerNorm without gain, so its length is $\sqrt{384} = 19.6$ whatever the input row was. The factorisation of part 1 assumes the product $e_x \cdot w_y$ with the rows at their own lengths. The question is what the two tables give when a normalisation stands between them, and at which scale.

**The reading.** The zero-layer model with a normalised state has the logit

$$\log p(y) + s \cdot \mathrm{LN}(e_x) \cdot w_y ,$$

with $\mathrm{LN}$ the model's LayerNorm applied to the input row. Its loss is read on 2,000,000 of the held-out pairs and on the 65,536 validation targets. The scale $s$ is chosen on 150,000 of the held-out pairs over ten values from 0.08 to 0.32.

| zero-layer model | scale | held-out pairs | validation |
| --- | ---: | ---: | ---: |
| as factorised, bias with the column offset (part 3) | none | 6.009 | 6.060 |
| as factorised, bias at the log unigram frequency | none | 6.032 | 6.087 |
| state normalised, bias at the log unigram frequency | 0.18 | 6.072 | 6.124 |
| state normalised, bias with the column offset | 0.20 | 6.065 | 6.117 |
| state normalised, output rows scaled to unit length | 0.60 | 6.193 | 6.251 |

- **The normalisation costs 0.04 nats.** With one scale for all types the two tables keep their bigram content: 6.072 against 6.032 at the same bias. The lengths of the input rows carry little of it.
- **The output rows must keep their lengths.** Scaled to unit length they cost a further 0.12 nats.
- **The column offset is worth 0.007 nats once the state is normalised,** so the output bias would start as in SR2-NP, at the log unigram frequency, with no change to that part of the notebook.
- **The proposal is $s = 0.18$.** It is the one number of the arm's tables chosen on text, on pairs held out from the counts and not on the validation set.

Code: `stage_arm`, reading (b).

## 7.5 The arm at step 0

**Method.** The notebook's own cells build SR2-NP on the CPU with the parameters as they are initialised, and the output bias at the log unigram frequency of the counts. The loss is read on 16 windows of 512 tokens spaced evenly over the held-out slice (8,192 targets), with the model's two layers and with the layers skipped (the starting positions normalised and sent to the head). Then `install_spectral_tables` puts in the two tables and the same readings are taken. Gradient norms are from one backward pass on the first four windows. Nothing is trained in these readings.

**Loss before any step.**

| untrained model, or reference | loss, nats |
| --- | ---: |
| unigram prior | 7.635 |
| SR2-NP | 7.710 |
| the arm, maps at the identity | 6.184 |
| the arm with its two layers skipped | 6.183 |
| smoothed bigram model (part 3) | 5.606 |

- **The arm would start 1.53 nats below SR2-NP.** For scale, SR2-NP's validation loss is 6.138 at its first evaluation, step 500, and 5.484 at step 1,000.
- **An untrained model's layers pass the state almost unchanged.** The loss with and without the two layers differs by 0.001, in SR2-NP too (7.710 and 7.709). So the tables' bigram content reaches the head at step 0, the condition named in part 6, §6.2.
- **The loss is 0.11 nats above the zero-layer reading of §7.4** (6.184 against 6.072). The targets differ, and the position vectors, random at the start, are added to the input rows.

**Other starts.** The same reading with the two maps at multiples of the identity. The input scale 0.147 gives input rows the length SR2-NP's rows start with, 0.39.

| input scale | output scale 0.05 | 0.10 | 0.14 | 0.18 | 0.23 | 0.30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (rows as factorised) | 6.864 | 6.401 | 6.220 | 6.184 | 6.314 | 6.753 |
| 0.147 | 6.988 | 6.559 | 6.358 | 6.263 | 6.278 | 6.518 |

The scale chosen on the held-out pairs is also the lowest of this grid, and at that scale the rows as factorised start lower than shortened rows (6.184 against 6.263).

![Left: median row length by frequency fifth for the spectral and the trained tables. Right: loss of the untrained arm against the scale of its output table, with reference lines](../../figures/analytic_tables/at_arm_start.png)

Figure 7.1. Left: median length of a row by frequency fifth, mean row removed, for the two spectral tables (solid; the output table times 0.18) and SR2-NP's trained tables (dashed). Right: loss of the untrained arm on the held-out windows against the scale of its output table, for input rows as factorised and for input rows shortened to the length SR2-NP's rows start with. The circle marks the proposed start. Grey lines: the untrained SR2-NP, the unigram prior and the smoothed bigram model on the same windows.

**Gradient norms at step 0.**

| parameter group | SR2-NP | the arm |
| --- | ---: | ---: |
| input table, or input map | 0.44 | 0.43 |
| head, or head map | 0.54 | 0.44 |
| position table | 0.31 | 0.09 |
| all parameters | 0.77 | 0.63 |

Each map receives a gradient of the size the table it replaces receives. The thresholds of the two clip groups (0.3 per microbatch for `E`, 1.0 for `lm_head`) would therefore act on the maps about as they act on SR2-NP's tables, at step 0. With the scale left in the head map and not in the stored table, the head map's gradient norm reads 2.4.

**Do the two maps train stably at the run's learning rate?** A probe on the zero-layer model with a normalised state, the only trained numbers being the two maps and the output bias. AdamW with the run's settings (peak learning rate 0.0012, betas 0.9 and 0.95, weight decay 0.01 on the maps), a linear warm-up over 50 steps, 400 steps of 2,048 token positions drawn from the counted tokens, and the loss read every 25 steps on 8,192 held-out pairs.

- **The loss falls throughout.** From 6.014 before the first step to 5.852 at step 50, where the learning rate reaches its peak, 5.790 at step 200 and 5.776 at step 400. The only rise between two readings is 0.00001 nats.
- **The maps move and stay well conditioned.** After 400 steps the singular values of the input map run from 0.44 to 1.91 (median 1.03) and those of the head map from 0.40 to 2.37 (median 1.12). About a third of each map's norm is off the diagonal.
- **The closed form is a start for the maps, not their optimum.** With no layer, training the two maps and the bias on 819,200 token positions takes 0.24 nats off the loss of the closed form on these pairs. The factorisation minimises a sum of squares on the logits, not the loss (part 1, §1.6), and the maps recover part of the difference.

Code: `stage_arm`, readings (c) and (d). Results under `arm` in the [results file](../../../notebooks/conservative_arch/scaleup/results/analytic_tables/analytic_tables.json).

## 7.6 What stays as in SR2-NP, and what the notebook would need

**Unchanged.** Every setting of SR2-NP's Cell 0, including the five that differ from the notebook's defaults (`REVERSE_CHANNEL = False`, `XI_GRAD_PATH = 'live'`, `LOWRANK_DAMPED_FLOW = True`, `LAYER_CHECKPOINT = False`, `PAIR_POTENTIAL = 'none'`); 32,500 steps on the same schedule and learning rate; the token pool and the validation set; the mass model; the output bias and its start; the position table; the seed. The two maps are matrices, so the optimizer's rule gives them the weight decay it gives the tables now (0.01).

**The changes it would need.** None is made.

1. **A switch in Cell 0** with its own piece of the run tag in place of `untied`, defaults unchanged, so that the arm gets its own folder.
2. **In Cell 5, after the model is built and before the optimizer:** load the tables file, compare the two SHA-256 sums with the ones recorded in the results file, and call `install_spectral_tables`.
3. **`tag_repl` in `debug/copy_split.py`** would read the new tag piece, so that the CPU tools rebuild the arm.
4. **The tables file** (155 MB, both tables in float32, the output table already times 0.18) is written by the `arm` stage and would be copied to the run's data folder. It holds statistics of the corpus and no text.

**Checks at launch.**

- Cell 5 reports 38,131,843 parameters.
- The first logged training loss is near 6.2, not 7.6.
- At step 50 the log's largest clip group is read. A group pinned at its threshold (0.6 for `E`, twice the per-microbatch 0.3, as in the first launch of SR2-NP-T) would mean the clip acts on a map as it never acted on the table, and the run would be stopped there for a decision.
- The loss at steps 500 and 1,000 is below the loss at step 0. If it is not, the maps are being driven away from the tables faster than the layers can follow, and the run would be stopped.

## 7.7 Calls, proposed

The probabilities are the note writer's and are there to be changed. Settled perplexity is defined as for every OpenWebText arm: the mean of the last three evaluations once the trend has flattened. SR2-NP's is 58.51 (58.45, 58.54, 58.55).

| call | statement | probability |
| --- | --- | ---: |
| SF1 | the arm settles within 1% of SR2-NP: at or below 59.10 | 10% |
| SF2 | the arm settles within 5% of SR2-NP: at or below 61.44 | 35% |
| SF3 | at step 2,000, the first evaluation after the warm-up ends, the arm's validation loss is below SR2-NP's 5.030 | 50% |
| SF4 | weighted by their shares of the targets, the four rarer frequency fifths lose more nats against SR2-NP than the most frequent fifth | 55% |

**How SF4 would be read.** `debug/frequency_quintile_loss.py` on the best checkpoint, 128 validation windows, the targets and the fifths of the SR2-NP-T reading. SR2-NP's mean losses there are 11.473, 10.056, 8.375, 7.137 and 3.611 nats from the rarest fifth to the most frequent, on 0.9%, 1.6%, 2.6%, 5.7% and 89.2% of the targets. For each fifth the arm's mean loss minus SR2-NP's is multiplied by the fifth's share; SF4 compares the sum over the four rarer fifths with the term of the most frequent. SF4 is void if the arm's loss on these windows is not above SR2-NP's 4.109.

**Why these probabilities.**

- **Against parity.** With the tables frozen, the logits can only move in the 384 directions of logit space that the spectral output table spans, and the starting positions only in the 384 token features the input table spans. The trained tables lie mostly outside both: the spectral rows reproduce 0.37 and 0.40 of them, weighted by frequency (part 5). Parity would need a second solution, as good, inside the spans.
- **For a bounded cost.** Two trained siblings share only about half of their rows (part 4), so good solutions are many; the spectral rows reach about 70% of that sibling level; their lengths are already the trained ones (§7.3); and SR2-NP keeps almost no bigram knowledge in its tables (part 5, §5.2), which suggests it uses them as coordinates more than as content.
- **SF3.** The arm would start at the loss SR2-NP's training reaches between steps 450 and 500 (6.24 and 6.12 in its log). Whether that lead lasts to step 2,000, when both models live on context and not on pairs, is open.
- **SF4.** The maps are shared by all types and the frequent types supply most of their gradient, so the frequent types can adapt through the maps and the rare ones cannot. Against that, the rarer fifths hold 10.8% of the targets: to carry more than half of the difference their loss must rise 8.3 times as much per target as the most frequent fifth's.

## 7.8 Decision rule, proposed

- **SF1 hits.** Frozen spectral tables would become an option for later arms: SR2-NP at 38.1M trained parameters. Before the result is used, a control with frozen random tables and the same two maps would be run (§7.10), to credit the closed form and not the maps alone. The same arm at 2B tokens would be the next question.
- **SF1 misses and SF2 hits.** The trained tables stay in the core, and the arm prices them: 38.3M trained parameters for the measured cost, beside the tied arm's 19.3M for 1.44%. SF4 says where the cost sits.
- **SF2 misses.** Closed-form tables are not a replacement for trained ones at this width. No further arm with frozen tables.
- **SF3, in every case.** A hit would be the one sign that the closed form saves training tokens, and the arm to follow it would start trained tables at the spectral tables (§7.10). A miss closes that question too.

## 7.9 Readings after training, and cost

**Readings**, each on the best checkpoint unless said otherwise, none with a call beyond §7.7:

- Settled perplexity, and the validation loss at steps 500, 1,000 and 2,000 against SR2-NP's 6.138, 5.484 and 5.030.
- The frequency fifths (SF4), with the matched GPT-2 beside them.
- The two maps: their singular values and how far each has moved from the identity. A map that stays near a multiple of the identity would mean the factorisation's own coordinates were kept.
- The causality check and the diagnostic cells run for SR2-NP and SR2-NP-T (flow or maps, the damped geodesic step, sparse forcing, $\omega \Delta t$ at the endpoint, the well screen).

**Cost.** One run of 32,500 steps: about 6.6 hours on an A100 at SR2-NP's 0.74 s per step. The optimizer would hold 38.3M fewer parameters and their moments, so a step should be no slower.

## 7.10 Choices left to the author

1. **The name.** SR2-NP-SF is a working name.
2. **Rank 768 with rectangular maps.** The frozen tables could be 768 wide and the maps 768 by 384: 589,824 trained numbers, and a zero-layer loss of 5.957 against 6.060 (part 3). The proposal is 384, the width at which every reading of parts 3 to 5 was taken and at which the stored tables are no larger than the trained ones.
3. **The control with frozen random tables.** Proposed only if SF1 hits, since a miss needs no attribution. It would cost a second run.
4. **The twin that starts trained tables at the spectral tables.** Nothing frozen, 76.4M trained parameters, the loss at fixed early steps against SR2-NP's. Proposed only if SF3 hits.
5. **The clip of the input map.** The proposal keeps the notebook's rule: `E.map` falls in the group `E`, clipped per microbatch at 0.3. That clip was introduced for outlier microbatches in a table whose rows are each touched by few tokens; a map touched by every token may not need it. The alternative is to clip it as an ordinary group, summed and then clipped at 1.0.

## 7.11 Caveats

- **One seed.** The spread between training seeds has not been measured for these models. A result within a few tenths of a percent of SF1's threshold, on either side, would leave SF1 undecided; SF2's threshold is wide enough for one seed.
- **The comparison is at equal training steps, not at equal information.** The tables come from one pass over 990M tokens, about a minute of CPU. SR2-NP's 32,500 steps read 0.53B tokens, drawn as windows from the whole 2B pool. SR2-NP itself already takes two quantities from counts over its whole pool, the mass and the start of the output bias.
- **The step-0 readings say nothing about the settled loss.** They show that the arm would start with the tables' bigram content in place and with gradients of an ordinary size. Part 5 showed that a trained model cannot take these tables; whether a model trained with them matches SR2-NP is the open outcome the arm is for.
- **The probe of §7.5 is a zero-layer model.** It shows that the two maps do not destabilise each other under the run's optimizer. The layers between them are not in it.
- **The file and the pool.** The counted tokens should be the first half of the arm's pool but were not checked against it token for token (part 1, §1.5).
