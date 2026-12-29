# 7. The Frozen-Tables Arm, SR2-NP-AT: Setup and Calls

Part of [the analytic-tables readings](README.md).

**What this part is.** The setup of the arm that the rule of [part 2](02_Expectations.md) recommends, **SR2-NP-AT** (analytic tables): [SR2-NP](../Stage3_SR2_Without_Pair_Force.md) trained from scratch with the two spectral tables frozen in place of its input embedding and its output head, and two trained maps of 384 by 384. It fixes the form, the tables, the start and the comparison, reports the design readings behind those choices (CPU, an untrained model), describes the switch in the ladder notebook and its checks, and states the calls. Written 2026-12-26.

**Status.** Trained on Colab from 2026-12-26, finished on 2026-12-27, with the clip report of §7.6 in its log. The calls of §7.7 and the decision rule of §7.8 were confirmed by the author on 2026-12-26, before any training; the calls carry the labels SF1 to SF4 (spectral tables, frozen). **The arm settles at 74.17, against SR2-NP's 58.51: 0.237 nats behind, 26.8% in perplexity. SF3 hits; SF1 and SF2 miss** (§7.7). SF4 is not scored: it needs the best checkpoint on the CPU. **The author stopped the programme on 2026-12-26** (§7.8): after this arm, no further arm with frozen or closed-form tables is run. SR2-NP-AT-G ([part 10](10_A_Trained_Gain_On_The_Output_Side.md)), the spectral-start twin ([part 9](09_The_Spectral_Start_Twin.md)) and a GPT-2 twin ([part 8](08_A_GPT2_Twin_Design_Readings.md)) are not run, and the choices of §7.10 are closed. The switch is in the ladder notebook, off by default, and checked on the CPU (§7.6).

---

## Contents

1. [The question](#71-the-question)
2. [The form](#72-the-form)
3. [The tables and the length of their rows](#73-the-tables-and-the-length-of-their-rows)
4. [The scale of the output table](#74-the-scale-of-the-output-table)
5. [The arm at step 0](#75-the-arm-at-step-0)
6. [What stays as in SR2-NP, and the switch in the notebook](#76-what-stays-as-in-sr2-np-and-the-switch-in-the-notebook)
7. [Calls](#77-calls)
8. [Decision rule](#78-decision-rule)
9. [Readings after training, and cost](#79-readings-after-training-and-cost)
10. [Open choices](#710-open-choices)
11. [Caveats](#711-caveats)

---

## 7.1 The question

SR2-NP trains 38,597,376 numbers in two tables, half of its 76,434,307 parameters. Tying the two tables removed one of them and cost 1.44% in perplexity ([SR2-NP-T](../Stage3b_SR2_NP_Tied_Embeddings.md), 59.35 against 58.51). This arm would train neither. Each table would be a fixed table computed from pair counts, times a trained square matrix.

**What it would decide.** Whether the trained content of the tables is needed at this scale, or whether a model whose layers and two small maps are trained around closed-form tables reaches the same perplexity. Parts 3 to 5 cannot say: they show that the closed form carries three quarters of a bigram model and resembles the trained tables in part, and that a model trained with other tables cannot take it afterwards.

**What it would not decide.** The time of a training step, which the tables barely enter (part 1, §1.2).

**Where it sits among the competing mechanisms.** In the terms of [the competing-mechanisms note](../../Competing_Mechanisms_Families_Dominance_and_Substitution.md#3-two-measures-of-influence) the arm measures a **value**, the cost of training without trained tables, and so fills one cell of its substitution matrix: whether the core's other mechanisms can stand in for what training puts into the tables. The two sides differ.

- **The input side can be substituted.** Each frozen input row is distinct, and everything after it is trained: the input map, the potential and its wells, the context channels, the depth code, the position table. SR2-NP itself keeps almost no pair knowledge in its tables (part 5, §5.2); its layers do that work.
- **The frequency prior is already carried elsewhere,** by the output bias, started at the log unigram frequency, and by the mass from the counts. A transformer without an output bias spends the main direction of its head on it (part 4, §4.2).
- **The output side cannot be substituted.** Nothing follows the head: the logits are the head's output plus the output bias. Whatever the layers do, the logits stay in the 384 directions that the frozen output table spans, plus one number per type that does not depend on the context. A cost of the arm, if there is one, should sit there; SF4 asks where by frequency.
- **The substitution can also run the other way.** The closed-form tables hold pair statistics that SR2-NP's layers learn by themselves, and the note's signature of such a substitute is a paired gain that is largest early and falls toward zero once the host has learned the same job ([§6.1 there](../../Competing_Mechanisms_Families_Dominance_and_Substitution.md#61-when-an-addition-turns-into-a-substitute)). The lead of §7.7 has that shape: largest at the first evaluations, gone at step 3,000, about 50M tokens, when SR2-NP has learned the pair statistics itself. After that the frozen tables cost, and the cost grows with training.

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
| parameters, as the notebook counts them | 76,434,307 | 38,131,843 |
| of which the two tables, or the two maps | 38,597,376 | 294,912 |
| stored and not trained | none | 38,597,376 |

The notebook's count includes one scalar that is not trained in either model, the damping constant. The tables would remain in memory and in one file shared by every run. A checkpoint would hold the two maps and not the tables.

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

## 7.6 What stays as in SR2-NP, and the switch in the notebook

**Unchanged.** Every setting of SR2-NP's Cell 0, including the five that differ from the notebook's defaults (`REVERSE_CHANNEL = False`, `XI_GRAD_PATH = 'live'`, `LOWRANK_DAMPED_FLOW = True`, `LAYER_CHECKPOINT = False`, `PAIR_POTENTIAL = 'none'`); 32,500 steps on the same schedule and learning rate; the token pool and the validation set; the mass model; the output bias and its start; the position table; the seed. The two maps are matrices, so the optimizer's rule gives them the weight decay it gives the tables now (0.01). Decay multiplies a map by the factor it would multiply the table by, so the product $E^{(0)} A$ shrinks exactly as a trained table would.

**The switch.** `ANALYTIC_TABLES` in Cell 0 of the [ladder notebook](../../../notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), `'none'` by default. SR2-NP-AT is SR2-NP's Cell 0 plus `ANALYTIC_TABLES = 'spectral'`; the settings are in [`run_settings/sr2_np_at.py`](../../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_at.py).

1. **Cell 0** holds the switch, the name of the tables file and the SHA-256 of each table. The run tag carries `atspec` in place of `untied`, so the arm has its own folder. Tied embeddings, a corpus other than OpenWebText and any other value of the switch are refused.
2. **Cell 5**, after the model is built and its output bias is set, and before the batch-size probe and the optimizer of Cell 6: it loads the file, compares the two SHA-256 sums with Cell 0's, stops on a difference or a missing file, and calls `install_spectral_tables`.
3. **`tag_repl` in [`debug/copy_split.py`](../../../notebooks/conservative_arch/scaleup/debug/copy_split.py)** reads `atspec`, so the CPU tools rebuild the arm from its folder name.
4. **The tables file** (155 MB, both tables in float32, the output table already times 0.18) is written by the `arm` stage and is not in the repository. It has to be copied into the notebook's data folder, beside the token pool. A rebuild on another machine need not give the same bytes and Cell 5 refuses other tables, so the run needs this file. It holds statistics of the corpus and no text.

**Checks on the CPU.** [`debug/verify_analytic_tables_switch.py`](../../../notebooks/conservative_arch/scaleup/debug/verify_analytic_tables_switch.py) builds the models through the notebook's own Cells 0 to 5b, with the parameters as the cells initialise them. All 20 checks pass.

- **Off, nothing changes.** Cell 0 gives the tags of SR2-NP's and SR2-NP-T's run folders, and SR2-NP builds with trained tables and 76,434,307 parameters. In a separate comparison over the 73 ladder run folders held locally, Cell 0 before and after the change sets every value alike and prints the same text. In Cell 6 one existing line changed: the per-microbatch clip now keeps the norm it returns.
- **On, the model is the arm.** The tag is SR2-NP's with `atspec` for `untied`. The model has 38,131,843 parameters. Against SR2-NP the only parameter names that change are `E.weight` and `lm_head.weight`, replaced by `E.map` and `lm_head.map`. The tables are the file's arrays, are stored as buffers and are not in the state dict.
- **The function is the one of §7.2.** With every other parameter copied over, the arm's logits equal those of SR2-NP with its two tables set to $E^{(0)} A$ and $W^{(0)} B$: exactly with the maps at the identity, and within $3 \times 10^{-5}$ at random maps.
- **Training reaches the maps as it reaches the tables.** One backward pass gives both maps a gradient. Under Cell 6's rules they fall in the clip groups `E` and `lm_head`, and as matrices they get the tables' weight decay.
- **A checkpoint restores the arm.** A saved state dict loads strictly into a second arm model and gives the same logits. It is 153 MB; the tables are not in it.
- **Refusals.** Cell 5 stops on a table with another checksum and on a missing file. Cell 0 stops on tied embeddings and on an unknown value.

On eight validation windows (4,096 targets) the untrained arm reads 5.90 nats and the untrained SR2-NP about 7.5 (7.49 to 7.51 over three builds: its start is not seeded), a difference of 1.6 nats beside the 1.53 of §7.5 on other windows.

**The clip report.** The log of a run said little about the clips: the per-microbatch clip of the groups `E` and `P` discarded the norm it measured, and the step line names one group, the largest, once every 50 steps. With `CLIP_REPORT` on (Cell 0; on by default when `ANALYTIC_TABLES` is not `'none'`, off for every other arm), Cell 6 prints two more lines every 50 steps and writes the same numbers to the training log as `clip_report` and `maps`. It changes no arithmetic.

- **`[clip]`, per microbatch,** for the groups `E` and `P`: over the interval's microbatches, the mean and the largest gradient norm before the clip at 0.3, the share of microbatches clipped, and `kept`, the mean of the factor $\min(1, 0.3 / \text{norm})$ that multiplied a microbatch's gradient.
- **`[clip]`, per step,** for `E`, `lm_head` and `P`: the norm of the group's accumulated gradient before its clip at 1.0, with the same four numbers. For `E` and `P` this is the sum of the already clipped microbatch gradients.
- **`[maps]`,** for each of the two maps $A$: `moved`, the Frobenius norm of $A - I$ over that of $I$; `step`, the same for the change since the last report; the smallest, median and largest singular value and their ratio `cond`; `offdiag`, the share of the map's norm off its diagonal.

**How to read it.**

- **`clipped` near 0% for `E` per microbatch:** the threshold does not act. Leave it.
- **`clipped` for most microbatches with `kept` well below 1, over hundreds of steps, while the training loss lags SR2-NP's at the same step:** the clip is holding the input map back. The remedies are a higher threshold, or taking `E` out of the per-microbatch groups so that it is summed and then clipped at 1.0.
- **`cond` growing without limit, or `step` jumping beside a spike of the loss:** the opposite case, a map that needs a tighter clip or a lower learning rate. `moved` and `offdiag` growing steadily are expected: in the probe of §7.5 the off-diagonal share reached 0.32 in 400 steps.
- **A high clipped share alone is not a sign of trouble.** The CPU check ran three optimizer steps in Cell 6's order on untrained models, with microbatches of two windows of 128 tokens, 32 times fewer tokens than the run's. The clip at 0.3 acted on every microbatch for the arm's input map (mean norm 0.44, `kept` 0.69) and equally on SR2-NP's trained input table (0.50, `kept` 0.60). With so few tokens the gradient is noisier and its norm larger than it would be in the run, so these numbers say how the report reads, not what the run will show. No run of SR2-NP recorded these norms, so the arm's report has no reference from a trained-table run.

**Checks at launch.**

- Cell 0 prints its `[tables]` line. Cell 5 prints `[tables] FROZEN spectral tables` and `76,434,307 -> 38,131,843 parameters`.
- Cell 5 prints `batch=16 x accum=2 (eff=32)`, as it did for SR2-NP. The arm holds 38.3M fewer parameters, so the batch-size probe has more room. If it chooses another split, the batch is set to 16 by 2 before Cell 6: the per-microbatch clip and the pairing of the evaluations with SR2-NP's depend on it.
- Cell 6 prints `[clip-report] on`.
- The first logged training loss is near 6.2, not 7.6.
- At step 50 and after, the `[clip]` and `[maps]` lines are read as above. If the report shows the clip holding the input map back, the run would be stopped for a decision. A rule changed in mid-run would leave the scored run with two rules, so a restart from step 0 with the new rule is the cleaner course; the early steps are where it would show.
- The loss at steps 500 and 1,000 is below the loss at step 0. If it is not, the maps are being driven away from the tables faster than the layers can follow, and the run would be stopped.

## 7.7 Calls

Confirmed by the author on 2026-12-26, before any training, with these probabilities. Settled perplexity is defined as for every OpenWebText arm: the mean of the last three evaluations once the trend has flattened. SR2-NP's is 58.51 (58.45, 58.54, 58.55).

| call | statement | probability |
| --- | --- | ---: |
| SF1 | the arm settles within 1% of SR2-NP: at or below 59.10 | 10% |
| SF2 | the arm settles within 5% of SR2-NP: at or below 61.44 | 35% |
| SF3 | at step 2,000, the first evaluation after the warm-up ends, the arm's validation loss is below SR2-NP's 5.030 | 50% |
| SF4 | weighted by their shares of the targets, the four rarer frequency fifths lose more nats against SR2-NP than the most frequent fifth | 55% |

**Scored during the run.** Validation loss on the notebook's evaluation batches, the same for both runs:

| step | SR2-NP | SR2-NP-AT | difference |
| ---: | ---: | ---: | ---: |
| 500 | 6.138 | 5.364 | −0.774 |
| 1,000 | 5.484 | 5.126 | −0.358 |
| 1,500 | 5.193 | 5.034 | −0.159 |
| 2,000 | 5.030 | 4.944 | −0.086 |
| 2,500 | 4.909 | 4.872 | −0.037 |
| 3,000 | 4.861 | 4.864 | +0.003 |
| 3,500 | 4.796 | 4.817 | +0.021 |
| 4,000 | 4.774 | 4.811 | +0.037 |
| 5,000 | 4.683 | 4.741 | +0.058 |
| 6,000 | 4.615 | 4.693 | +0.078 |
| 7,000 | 4.559 | 4.650 | +0.091 |
| 8,000 | 4.526 | 4.624 | +0.097 |
| 8,500 | 4.484 | 4.592 | +0.108 |
| 10,000 | 4.454 | 4.586 | +0.132 |
| 12,000 | 4.401 | 4.563 | +0.161 |
| 14,000 | 4.360 | 4.536 | +0.176 |
| 16,000 | 4.291 | 4.480 | +0.189 |
| 18,000 | 4.284 | 4.487 | +0.204 |
| 20,000 | 4.254 | 4.460 | +0.206 |
| 22,000 | 4.263 | 4.473 | +0.210 |
| 24,000 | 4.221 | 4.440 | +0.219 |
| 26,000 | 4.146 | 4.367 | +0.221 |
| 27,000 | 4.130 | 4.360 | +0.230 |
| 28,000 | 4.107 | 4.340 | +0.233 |
| 30,000 | 4.065 | 4.305 | +0.240 |
| 31,000 | 4.038 | 4.276 | +0.238 |
| 32,000 | 4.070 | 4.308 | +0.238 |
| 32,500 | 4.070 | 4.307 | +0.237 |

- **SF3 hits:** 4.944 at step 2,000, below SR2-NP's 5.030.
- **The lead is gone at step 3,000, and the deficit has grown since.** Read as the step at which SR2-NP reached the same loss (linear between its evaluations), the arm is about 700 steps ahead at steps 500 and 1,000, 490 at step 1,500, 350 at step 2,000 and level at step 3,000. It is then about 620 steps behind at step 4,000, 1,380 at step 6,000 and 1,850 at step 8,500, where its loss matches SR2-NP's near step 6,650. In perplexity the gap is 3.8% at step 4,000 and 11.4% at step 8,500. The training loss trails by about as much (4.77 against 4.75 at step 4,000), so the gap is one of fit, not of generalisation.
- **The deficit kept growing to step 27,000, through the decay.** The decay of the learning rate starts at step 21,125. The gap is 0.206 nats at step 20,000 and 0.230 at step 27,000, 25.8% in perplexity; at step 27,000 the arm's loss matches SR2-NP's near step 13,200, about 13,800 steps behind.
- **The two maps keep spreading, the head's more.** At step 27,050 the head map's singular values run from 0.01 to 9.5, a ratio between about 750 and 1,300 in the last reports, and the input map's from 0.04 to 3.3, a ratio between 73 and 87. At step 8,700 the head map's singular values run from 0.08 to 6.6, a ratio near 80; the input map's from 0.10 to 2.9, a ratio near 30. At step 4,000 the ratios were 29 and 16. The head map is amplifying a few directions of the frozen table and all but switching off others. The clips stay inert: under 2% of the microbatches are clipped for the input map.
- **SF1 and SF2 miss.** The last three evaluations read 74.03, 74.29 and 74.20, so the arm settles at 74.17, above SF1's 59.10 and SF2's 61.44. Against SR2-NP's 58.51 that is 0.237 nats, 26.8% in perplexity; SF2 allowed 5%, 0.049 nats. Both runs have their best evaluation at step 31,000: 71.93 against 56.71. The gap stopped growing near step 29,500 and held at 0.24 nats to the end.
- **Beside the arm without the content term.** SR2-NC, which gives up the 184,320 parameters of the context channels' content term, trails its twin by the same amount at equal steps to step 19,500 ([05_Against_the_Frozen_Tables_Arm.md](../../pair_force_without_content/05_Against_the_Frozen_Tables_Arm.md)).

**How SF4 would be read.** `debug/frequency_quintile_loss.py` on the best checkpoint, 128 validation windows, the targets and the fifths of the SR2-NP-T reading. SR2-NP's mean losses there are 11.473, 10.056, 8.375, 7.137 and 3.611 nats from the rarest fifth to the most frequent, on 0.9%, 1.6%, 2.6%, 5.7% and 89.2% of the targets. For each fifth the arm's mean loss minus SR2-NP's is multiplied by the fifth's share; SF4 compares the sum over the four rarer fifths with the term of the most frequent. SF4 is void if the arm's loss on these windows is not above SR2-NP's 4.109.

**Why these probabilities.**

- **Against parity.** With the tables frozen, the logits can only move in the 384 directions of logit space that the spectral output table spans, and the starting positions only in the 384 token features the input table spans. The trained tables lie mostly outside both: the spectral rows reproduce 0.37 and 0.40 of them, weighted by frequency (part 5). Parity would need a second solution, as good, inside the spans.
- **For a bounded cost.** Two trained siblings share only about half of their rows (part 4), so good solutions are many; the spectral rows reach about 70% of that sibling level; their lengths are already the trained ones (§7.3); and SR2-NP keeps almost no bigram knowledge in its tables (part 5, §5.2), which suggests it uses them as coordinates more than as content.
- **SF3.** The arm would start at the loss SR2-NP's training reaches between steps 450 and 500 (6.24 and 6.12 in its log). Whether that lead lasts to step 2,000, when both models live on context and not on pairs, is open.
- **SF4.** The maps are shared by all types and the frequent types supply most of their gradient, so the frequent types can adapt through the maps and the rare ones cannot. Against that, the rarer fifths hold 10.8% of the targets: to carry more than half of the difference their loss must rise 8.3 times as much per target as the most frequent fifth's.

## 7.8 Decision rule

Confirmed with the calls.

- **SF1 hits.** Frozen spectral tables would become an option for later arms: SR2-NP at 38.1M trained parameters. Before the result is used, a control with frozen random tables and the same two maps would be run (§7.10), to credit the closed form and not the maps alone. The same arm at 2B tokens would be the next question.
- **SF1 misses and SF2 hits.** The trained tables stay in the core, and the arm prices them: 38.3M trained parameters for the measured cost, beside the tied arm's 19.3M for 1.44%. SF4 says where the cost sits.
- **SF2 misses.** Closed-form tables are not a replacement for trained ones at this width. No further arm with frozen tables. **Amended by the author on 2026-12-26, before SF2 is scored:** the arm with a trained gain on the head, SR2-NP-AT-G ([part 10](10_A_Trained_Gain_On_The_Output_Side.md)), runs whatever SF2 shows. The worse SR2-NP-AT settles, the more there is for a trained part on the output side to recover.
- **SF3, in every case.** A hit would be the one sign that the closed form saves training tokens, and the arm to follow it would start trained tables at the spectral tables (§7.10). A miss closes that question too.

**Stopped by the author on 2026-12-26, with this arm at step 27,000 and SF2 not yet scored.** With the arm 0.23 nats behind and the reading of part 11 finding no cheap trained addition on the output side, no further arm of this programme is run once SR2-NP-AT finishes: not SR2-NP-AT-G, whose calls TG1 to TG4 lapse unscored, not the spectral-start twin, not a GPT-2 twin, and not the richer hosts. The amendment above lapses with it. The author also weighed a host with the Poisson wells, PMX-K16-NP-AT-G, in case the wells, acting as a memory of the context, could make up for the frozen head, and judged that it does not make much sense either; it is not set up (§7.10). SR2-NP-AT itself is finished and scored: SF1, SF2 and SF4 on its settled run. By the author's decision of the same day it is not published on Hugging Face: the result is in this note and in EXPERIMENTS.md, and the best checkpoint is kept on Drive with the tables file it needs to load (the tables are buffers, not stored in the checkpoint). The tables can be rebuilt from the counts by `debug/analytic_tables.py` and checked against the SHA-256 of §7.6.

## 7.9 Readings after training, and cost

**Readings**, each on the best checkpoint unless said otherwise, none with a call beyond §7.7:

- Settled perplexity, and the validation loss at steps 500, 1,000 and 2,000 against SR2-NP's 6.138, 5.484 and 5.030.
- The frequency fifths (SF4), with the matched GPT-2 beside them.
- The two maps: their singular values and how far each has moved from the identity. A map that stays near a multiple of the identity would mean the factorisation's own coordinates were kept.
- The diagnostic cells of the notebook run for SR2-NP and SR2-NP-T, on Colab after Cell 6: 6b-7 (flow or maps), 6b-9 (the step against the damped geodesic), 6b-12 (is the forcing sparse), 6b-13 ($\omega \Delta t$ at the endpoint), 7 (component diagnostics) and 8 (the training curve). Cells 6b-8, 6b-10 and 6b-11 were not run for either reference and are not run here.
- **Which mechanism stands in.** The reliance readings below, set beside SR2-NP's: a mechanism that took over work of the trained tables should carry more of the model's loss in the arm than in SR2-NP.
- The local readings run for both references, on the CPU after the run folder is downloaded: the causality check (`debug/causality_check_checkpoint.py` with `bytag`) and the well screen (`debug/vtheta_well_probe.py`, `debug/keep_k_curves.py`). Like the frequency fifths of SF4, all of them rebuild the arm from its folder name through `tag_repl`.

**Cost.** One run of 32,500 steps: about 6.6 hours on an A100 at SR2-NP's 0.74 s per step. The optimizer would hold 38.3M fewer parameters and their moments, so a step should be no slower.

## 7.10 Open choices

**Closed by the author's decision of 2026-12-26 (§7.8).** None of the choices below is run; they stay as the record of what was weighed.

The arm of this part is fixed: rank 384, square maps, the notebook's clip rule. The choices below concern what could follow it.

### Rank 768 with rectangular maps

The frozen tables would be 768 wide and the two maps 768 by 384: 589,824 trained numbers, the model still 384 wide.

- **What it would add.** With square maps the model can only re-mix the 384 stored columns. Which features of a token type it can use, and in which directions of logit space it can write, are then fixed by the tables. With 768 columns each map would choose 384 combinations out of 768, so training would have a say in which features enter.
- **What it would not add.** A better start. The first 384 columns are the best 384 by the factorisation's own measure, so the maps would start by selecting them and the arm would start at the same loss. The zero-layer loss of 5.957 at rank 768 (part 3) needs a model 768 wide.
- **The evidence.** Columns 385 to 768 do not hold what training puts into the tables. Read on the 1,000 most frequent types, rank 768 predicts SR2-NP's trained input rows no better than rank 384 (0.374 of their variance against 0.376) and the head rows a little better (0.386 against 0.351), where a sibling model predicts 0.53 and 0.51 (part 4). The later columns are finer pair statistics; what the trained tables hold beyond the first 384 columns is something else.
- **The cost.** The stored tables would be twice the size of the trained tables they replace (77.2M numbers), so the arm would no longer be SR2-NP with its tables frozen at the same shape. The readings of parts 3 to 5 were all taken at 384, and the factorisation is less accurate in its last columns (part 3).
- **The effect on SF1.** A few points at most in the note writer's estimate, from 10% to about 12%. It would be the informative follow-up if the arm lands between SF1 and SF2: it would say whether the cost comes from the narrow span of the tables.

### The control with frozen random tables

The same arm with the two spectral tables replaced by tables of random directions with the same row lengths, frozen, under the same two trained maps. It would cost a second run of 6.6 hours.

- **What it is for.** It is the floor of the scale. Trained tables are one end (SR2-NP, 58.51), tables that carry nothing about the tokens are the other, and SR2-NP-AT lies between them. Without the floor, a result of SR2-NP-AT cannot be credited: a model with any fixed tables still has its layers, its maps and its output bias to adapt, and some of the perplexity would be reached with tables that say nothing.
- **What it would separate.** The difference between the control and SR2-NP-AT is what the closed-form content is worth to a trained model. The difference between SR2-NP-AT and SR2-NP is what training the tables adds beyond it.
- **What to expect of it.** A clear loss, mostly from the head. Random output rows share nothing between similar types, so the model could raise single types but not a class of types in one direction of its state. Random input rows only have to tell the types apart, which they do, so the input side should cost less. This is an expectation, not a reading.
- **When to run it.** If SF1 hits it is required before the result is used (§7.8). If SF1 misses and SF2 hits it turns the measured cost into a share of the distance from the floor to trained tables, and a screen of a few thousand steps may be enough if the control is far behind by then. If SF2 misses it is not needed.
- **What it would need.** A second tables file and a second value of the switch with its own tag piece. Neither is built.

### The twin that starts trained tables at the spectral tables

Nothing frozen, 76.4M trained parameters, the loss at fixed early steps against SR2-NP's. Proposed only if SF3 hits. SF3 hit (§7.7); the setup, the design readings and draft calls are in [part 9](09_The_Spectral_Start_Twin.md).

### A trained part on the output side

The frozen head is the one place where no other mechanism can stand in (§7.1). If the arm's cost sits there, the remedy would be to train something on the output side while the table stays frozen. Three forms, from the smallest:

| form | trained numbers added | what it would free |
| --- | ---: | --- |
| a gain per type | 50,257 | the length of each head row |
| a few trained columns beside the 384 frozen ones, 16 for instance | about 0.81M | that many new directions of logit space, each with a weight that depends on the state |
| a trained head, with the input table still frozen | 19.3M | the whole output side |

- **The gain per type.** The logit of type $y$ would be $g_y$ times the frozen head's output plus the output bias $b_y$, with $g_y$ trained and started at 1: a trained affine map per type after the head, of which the bias is already there. In matrix form $W = G \cdot s W^{(0)} B$ with $G$ diagonal. The factorisation fixes its tables up to a mixing of the 384 columns, which the map $B$ trains, and up to a weighting of the types, which was fixed by frequency (part 1, §1.6); the gain would train the second. It addresses a known mismatch: SR2-NP's trained head rows grow by a factor of 1.8 from the rarest fifth to the most frequent, and the spectral rows are flat (§7.3). It cannot change which types rise together.
- **Trained columns.** The output bias is one trained column whose weight is always 1. More trained columns with weights computed from the state would let the model write in directions outside the span of the frozen table. Started at zero, they leave the arm's start unchanged.
- **A trained head with a frozen input table** is the upper bound of any remedy on the output side, and the direct test of whether the cost sits there at all: 57.3M parameters, the mirror of the tied arm's saving.

**The gain is built** as a third value of the switch, `ANALYTIC_TABLES = 'spectral_gain'`, and checked on the CPU; it is the arm **SR2-NP-AT-G**, and its setup and calls are in [part 10](10_A_Trained_Gain_On_The_Output_Side.md). By the author's order of 2026-12-26 it is the next arm on the GPU, ahead of any GPT-2 twin. The other two forms are not built. How much of a trained head each form can reproduce from the spectral table, and the loss with each fitted head in the trained model, is read on the CPU in [part 11](11_Sizing_the_Output_Side.md). Whether the arm's cost sits on the output side is not yet known; the head map's spread during the run hints at it (largest singular value 5.0 and smallest 0.17 at step 4,000; 6.6 and 0.08 at step 8,700), and SF4 and the readings after the run are the evidence.

### A host with the Poisson wells

The author weighed PMX-K16-NP-AT-G: the frozen tables, the maps and the gain in [PMX-K16-NP](../../../EXPERIMENTS.md#pmx-k16-np), the two-layer model with sixteen Poisson wells, in case the wells, acting as a memory of the context, could make up for the frozen tables. The note writer's reading agrees with the author's doubt.

- **On the output side they cannot.** The wells act on the state before the head. Whatever the state, the logits of a frozen head with its map and gain are combinations of the 384 columns of the table, plus the output bias: no mechanism before the head can add a direction to that span. The wells could only place the state better inside it, which SR2-NP-AT's layers already do.
- **On the input side they might, in principle.** A memory of the context could stand in for part of what a trained input table holds. Where SR2-NP-AT's cost sits, input or output side, has not been read; SF4, scored after the run, says in part.
- **Even if their gain simply added,** the wells gain 0.076 nats over SR2-NP at 0.53B tokens (54.21 against 58.51), against an arm 0.23 nats behind: such a host would still trail SR2-NP by about 0.15 nats, at the cost of a second run.

### The clip of the input map

The arm keeps the notebook's rule: `E.map` falls in the group `E`, clipped per microbatch at 0.3. That clip was introduced for outlier microbatches in a table whose rows are each touched by few tokens; a map touched by every token may not need it. The alternative is to clip it as an ordinary group, summed and then clipped at 1.0. The author's decision (2026-12-26) is to run with the rule as it is, watch the clip report of §7.6 during the run, and change the threshold only if the report shows the clip holding the map back. To step 2,200 it does not: per microbatch the gradient norm of `E` averages 0.13 to 0.16, 0% to 4% of the microbatches are clipped, and `kept` stays at 0.98 or above. No step-level group reaches its cap of 1.0. The rule stays.

## 7.11 Caveats

- **One seed.** The spread between training seeds has not been measured for these models. A result within a few tenths of a percent of SF1's threshold, on either side, would leave SF1 undecided; SF2's threshold is wide enough for one seed.
- **The comparison is at equal training steps, not at equal information.** The tables come from one pass over 990M tokens, about a minute of CPU. SR2-NP's 32,500 steps read 0.53B tokens, drawn as windows from the whole 2B pool. SR2-NP itself already takes two quantities from counts over its whole pool, the mass and the start of the output bias.
- **The step-0 readings say nothing about the settled loss.** They show that the arm would start with the tables' bigram content in place and with gradients of an ordinary size. Part 5 showed that a trained model cannot take these tables; whether a model trained with them matches SR2-NP is the open outcome the arm is for.
- **The probe of §7.5 is a zero-layer model.** It shows that the two maps do not destabilise each other under the run's optimizer. The layers between them are not in it.
- **The file and the pool.** The counted tokens should be the first half of the arm's pool but were not checked against it token for token (part 1, §1.5).
