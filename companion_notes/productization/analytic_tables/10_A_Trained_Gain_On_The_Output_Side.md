# 10. A Trained Gain on the Output Side, SR2-NP-AT-G: Setup and Calls

Part of [the analytic-tables readings](README.md).

**What this part is.** The setup of the arm **SR2-NP-AT-G**, which adds one trained number per token type to the head of [SR2-NP-AT](07_The_Frozen_Tables_Arm.md): a gain, started at 1, that multiplies the type's logit before the output bias is added. The tables stay frozen. The part gives the reason, the form, the switch in the notebook with its checks on the CPU, the calls and a draft decision rule. Written 2026-12-26.

**Status.** Built and checked on the CPU, **not run: the author stopped the programme on 2026-12-26** (part 7, §7.8), with SR2-NP-AT 0.23 nats behind SR2-NP at step 27,000 and the reading of [part 11](11_Sizing_the_Output_Side.md) finding no cheap trained addition on the output side. The calls of §10.5, TG1 to TG4 (trained gain), were confirmed by the author on 2026-12-26 before any training; they lapse unscored. The rule of §10.6 was the note writer's draft and was never confirmed. The switch `ANALYTIC_TABLES = 'spectral_gain'` stays in the notebook, off by default, and this part records its form and its checks.

---

## Contents

1. [Why the output side](#101-why-the-output-side)
2. [The form](#102-the-form)
3. [What the gain can and cannot do](#103-what-the-gain-can-and-cannot-do)
4. [The switch in the notebook, and the checks](#104-the-switch-in-the-notebook-and-the-checks)
5. [Calls](#105-calls)
6. [Draft decision rule](#106-draft-decision-rule)
7. [Checks at launch, readings after training, cost](#107-checks-at-launch-readings-after-training-cost)
8. [Caveats](#108-caveats)

---

## 10.1 Why the output side

SR2-NP-AT led SR2-NP to step 2,500, was level with it at step 3,000 and has trailed it since by a growing margin: 0.037 nats at step 4,000 and 0.108 at step 8,500 (part 7, §7.7). The model has many mechanisms that can stand in for a trained input table: everything after the frozen input row is trained. Nothing stands in for a trained head. The readout is the head applied to the final state plus the output bias, and no mechanism acts after it (part 7, §7.1). With the head frozen up to a map,

$$\text{logit}_y = s \cdot (h B^\top) \cdot w_y^{(0)} + b_y ,$$

every logit is a combination of the 384 columns of the frozen output table $W^{(0)}$, whatever the layers compute. Here $h$ is the final state, $B$ the trained 384 by 384 map, $w_y^{(0)}$ the row of type $y$ in the output table, $s = 0.18$ its fixed scale and $b_y$ the trained output bias. The only trained number that acts on a single token type is $b_y$.

Three trained additions on the output side were listed in part 7, §7.10: a gain per type, a few trained columns beside the frozen ones, and a trained head. This arm takes the smallest. [Part 11](11_Sizing_the_Output_Side.md) reads on the CPU how much of a trained head each of them can reproduce.

## 10.2 The form

One trained number per token type, $g_y$, started at 1:

$$\text{logit}_y = g_y z_y + b_y , \qquad z_y = s \cdot (h B^\top) \cdot w_y^{(0)} .$$

In matrix form the head is $W = G \cdot s W^{(0)} B$ with $G$ the diagonal matrix of the gains. Beside SR2-NP-AT:

| | SR2-NP | SR2-NP-AT | SR2-NP-AT-G |
| --- | ---: | ---: | ---: |
| input table | trained | frozen, times a trained map | frozen, times a trained map |
| head | trained | frozen, times a trained map | frozen, times a trained map and a trained gain per type |
| output bias | trained | trained | trained |
| parameters | 76,434,307 | 38,131,843 | 38,182,100 |

- **It adds 50,257 parameters,** a vector the size of the output bias.
- **At $g = 1$ the model is SR2-NP-AT.** The two runs start as the same function, bit for bit (§10.4), and part from the first optimizer step.
- **With the bias it makes a trained affine map per type after the head:** $z_y \mapsto g_y z_y + b_y$. The bias was already there.
- **Everything else is SR2-NP-AT's:** the tables file and its checksums, the two maps at the identity, SR2-NP's Cell 0, the seed, the schedule, the token pool and the evaluation batches. The three runs compare paired by step.

**The gain in the optimizer.** The parameter is named `lm_head.gain`, so it falls in the clip group `lm_head`, with the head's map and under the same threshold of 1.0. It is a vector, and Cell 6 decays only matrices, so it is left out of weight decay. That is needed, not a convenience: decay pulls a parameter towards 0, and the gain's neutral value is 1. It trains at the run's learning rate.

Code: `SpectralHead(table, width, gain=True)` and `install_spectral_tables(..., output_gain=True)` in [`spectral_tables.py`](../../../notebooks/conservative_arch/scaleup/spectral_tables.py). Without the gain the module has no such parameter and its saved state has no such entry, so SR2-NP-AT and its checkpoints are untouched.

## 10.3 What the gain can and cannot do

- **What it frees.** The length of each head row. The factorisation fixes its tables up to a mixing of the 384 columns and up to a weighting of the token types. The map $B$ trains the first; the second was fixed by frequency when the tables were built (part 1, §1.6). The gain trains it.
- **The mismatch it addresses.** SR2-NP's trained head rows grow by a factor of 1.8 from the rarest fifth of the types to the most frequent; the spectral output rows are nearly flat (part 7, §7.3). With the gain, a type whose logit should swing more with the state, or less, can have that.
- **What it cannot do.** It cannot change which types rise together. Two types whose rows in the frozen table point the same way still move together with the state; only by how much each moves is free. New directions of logit space would need trained columns.
- **What the CPU sizing says of it.** Fitted by least squares to SR2-NP's trained head, the gain adds 1.5 points to the share the map alone reproduces and does not lower the loss with the fitted head (0.99 nats above the trained head's, against 0.96 for the map alone); trained columns lower it in proportion to their number, 16 columns by 0.10 nats ([part 11](11_Sizing_the_Output_Side.md), §11.4). That reading asks how well each form can imitate a head that was trained with its own body. An arm trains the body and the gain together and need not imitate anything, so the reading lowers the expectation for the arm without deciding it.

## 10.4 The switch in the notebook, and the checks

**The switch.** A third value of `ANALYTIC_TABLES` in Cell 0 of the [ladder notebook](../../../notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb): `'spectral_gain'`. The arm is SR2-NP's Cell 0 plus that one line; the settings are in [`run_settings/sr2_np_at_gain.py`](../../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_at_gain.py).

1. **Cell 0.** The run tag carries `atgain` in place of `untied`, so the arm has its own folder. The refusals are those of `'spectral'`: tied embeddings, a corpus other than OpenWebText, an unknown value.
2. **Cell 5.** As for SR2-NP-AT: the tables file is loaded and both SHA-256 sums are compared with Cell 0's. `install_spectral_tables` is then called with the gain on, and the cell prints the gain's shape and the count `76,434,307 -> 38,182,100 parameters`.
3. **Cell 6.** The clip report of part 7, §7.6, gains a third line every 50 steps, `[gain]`, written to the training log as `gain`:
    - `moved`: the root mean square of $g - 1$ over the types.
    - `step`: the size of the change since the last report over the size of $g$.
    - the smallest value, the 5% point, the median, the 95% point and the largest value of $g$.
    - `corr(out_bias)`: the correlation over the types between the gain and the output bias. The bias starts at the log unigram frequency and stays close to it, so a value above 0 says that frequent types have longer head rows.
4. **`tag_repl` in [`debug/copy_split.py`](../../../notebooks/conservative_arch/scaleup/debug/copy_split.py)** reads `atgain`, so the CPU tools rebuild the arm from its folder name.

**Checks on the CPU.** [`debug/verify_analytic_tables_switch.py`](../../../notebooks/conservative_arch/scaleup/debug/verify_analytic_tables_switch.py) builds the models through the notebook's own Cells 0 to 5b. All 27 checks pass: the 20 of SR2-NP-AT, unchanged in what they test, and seven for the gain.

- **SR2-NP-AT is untouched.** Its tag, its 38,131,843 parameters, its parameter names and its state dict are as before; its head has no gain and its printed lines do not mention one. Cell 0 before and after the change sets every value alike and prints the same text for all 73 ladder run folders held locally.
- **The model is the arm plus the gain.** The tag is SR2-NP's with `atgain` for `untied`. The model has 38,182,100 parameters: SR2-NP-AT's, with every name and shape kept, and `lm_head.gain`, a vector of 50,257 ones that is saved with the model.
- **The function is the one of §10.2.** With SR2-NP-AT's parameters copied over and the gain at 1, the logits equal SR2-NP-AT's bit for bit. At random gains and maps they equal $g_y (z_y - b_y) + b_y$ computed from SR2-NP-AT's logits $z_y$ (taken with its bias) within $4 \times 10^{-6}$, and those of SR2-NP with its head set to $G \cdot s W^{(0)} B$ within $3 \times 10^{-5}$.
- **Training reaches the gain.** One backward pass on two windows gives every one of the 50,257 entries a gradient, of norm 0.18 beside the head map's 0.50. The group `lm_head` stays under its threshold of 1.0. Cell 6's own rule, cut from the notebook, puts the gain out of weight decay and leaves both maps in.
- **Checkpoints cannot be confused.** A saved state restores the model. SR2-NP-AT's state does not load strictly into it, nor its state into SR2-NP-AT: the one key `lm_head.gain` is missing or unexpected.
- **The `[gain]` line reads as it should.** Before any step it reports a gain of 1 everywhere. After three optimizer steps `moved` is 0.0036, three steps of the learning rate, as AdamW's first steps are all of one size.

## 10.5 Calls

Confirmed by the author on 2026-12-26, before any training, with these probabilities. Validation losses are those of the notebook's evaluation, on the same batches for every run. Settled perplexity is defined as for every OpenWebText arm: the mean of the last three evaluations once the trend has flattened. SR2-NP's is 58.51; SR2-NP-AT's will be known before this arm can start, since both use the same GPU.

| call | statement | probability |
| --- | --- | ---: |
| TG1 | the arm settles at least 0.5% below SR2-NP-AT in perplexity | 50% |
| TG2 | it closes at least half of the settled gap in validation loss between SR2-NP-AT and SR2-NP; void if SR2-NP-AT settles within 1% of SR2-NP | 20% |
| TG3 | at step 4,000 its validation loss is at or below 4.801, at least 0.01 under SR2-NP-AT's 4.811 | 40% |
| TG4 | at the best checkpoint the median gain of the most frequent fifth of the types is above the median gain of the rarest fifth | 70% |

**Why these probabilities.**

- **TG1.** The gain cannot make the fit worse: at $g = 1$ the arm is SR2-NP-AT, and training moves $g$ only where the loss falls. A per-type range for the logits is a real freedom, the one SR2-NP's training uses when it makes its head rows 1.8 times longer for frequent types. Against that, 0.5% in perplexity is 0.005 nats and one seed per arm does not establish a difference much smaller, and the CPU sizing finds little for the gain to reproduce (§10.3).
- **TG2.** The settled gap is not known. It was 0.037 nats at step 4,000 and 0.108 at step 8,500, the last evaluation seen when the calls were confirmed, so half of it may be 0.05 nats or more. The gain leaves the 384 directions of the logits as they are, and the sizing suggests that what the trained head holds beyond the frozen table is spread over many directions, not over row lengths.
- **TG3.** SR2-NP-AT's deficit appears between steps 2,000 and 4,000. If row lengths are part of it, the gain has had 4,000 steps at the full learning rate by then, enough to move any entry by several units.
- **TG4.** The fitted gain of the sizing grows with frequency, from a median of 0.31 over the rarest fifth to 0.61 over the most frequent, and so do SR2-NP's trained row lengths. A row of a rare type is the table's least reliable, and a small gain mutes it.

## 10.6 Draft decision rule

- **TG2 hits.** The gain would go into every later arm with frozen tables, at 50,257 parameters. What follows is then decided by where the arm stands against SR2-NP, by the rule of part 7, §7.8, read on this arm.
- **TG1 hits and TG2 misses.** The gain would be kept, as it costs almost nothing. The output side would need directions and not only lengths: the next form would be trained columns beside the frozen ones, with the gain, at a width chosen from part 11.
- **TG1 misses.** Row lengths are not what limits the frozen head. Before any columns are built, the direct test of the output side would come first: a trained head over the frozen input table, the upper bound of any remedy there (part 7, §7.10), or its reading on the CPU from SR2-NP-AT's own final states (part 11, §11.6).
- **TG4, in every case,** says whether the gain did what the row lengths of the trained head suggest it should.

## 10.7 Checks at launch, readings after training, cost

**Checks at launch.**

- Cell 0 prints `[tables] ANALYTIC_TABLES='spectral_gain'` and a line naming `lm_head.gain`. Cell 5 prints `[tables] FROZEN spectral tables`, `76,434,307 -> 38,182,100 parameters` and the gain's shape, `(50257,)`.
- Cell 5 prints `batch=16 x accum=2 (eff=32)`, as for SR2-NP and SR2-NP-AT. If it chooses another split, the batch is set to 16 by 2 before Cell 6.
- Cell 6 prints `[clip-report] on`, and every 50 steps a `[gain]` line under `[clip]` and `[maps]`.
- The first logged training loss is near 6.2, as for SR2-NP-AT.
- In the first hundreds of steps `moved` grows by about the learning rate per step. A smallest value near 0 or below, or a largest value that keeps growing beside a spike of the loss, would be a reason to stop for a decision.
- The loss at steps 500 and 1,000 is below the loss at step 0.

**Readings after training.** Those of SR2-NP-AT (part 7, §7.9), each beside SR2-NP-AT's, and:

- The gain at the best checkpoint: its quantiles, its median by frequency fifth (TG4), its correlation with the log frequency and with the output bias, and the types at both ends.
- The head map against SR2-NP-AT's. At step 4,000 SR2-NP-AT's head map had singular values from 0.17 to 5.0. A narrower spread with the gain would say that the map had been stretching to do the gain's work.
- The frequency fifths, as for SF4: in which fifth the gain's benefit, if any, sits.

**Cost.** One run of 32,500 steps, about 5.7 hours on an A100 at SR2-NP-AT's 0.63 s per step. The gain adds one multiplication of the logits.

## 10.8 Caveats

- **One seed.** The spread between training seeds has not been measured for these models. TG1's 0.5% is about the smallest difference one run of each can suggest, and it does not establish it.
- **The reference is still training.** SR2-NP-AT's settled perplexity is not known as this is written. TG1 and TG2 are stated against it and are fixed once it settles, before this arm starts.
- **The gain and the map share a clip group.** On the CPU the group's gradient norm stayed under its threshold with the gain added. The run's clip report would show if that changes.
- **A gain per type is not the only reading of "trained output side".** It was chosen as the smallest of three forms. A miss of TG1 would speak about row lengths, not about the output side as a whole.
