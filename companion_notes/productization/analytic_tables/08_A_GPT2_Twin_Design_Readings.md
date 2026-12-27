# 8. A GPT-2 Twin of FF14 with the Frozen Tables: Design Readings

Part of [the analytic-tables readings](README.md).

**What this part is.** The design readings of [part 7](07_The_Frozen_Tables_Arm.md), §7.3 to §7.5, taken again for the parameter-matched transformer FF14: what a twin of FF14 with the same frozen spectral tables and two trained maps would have to fix, and where it differs from the conservative arm. CPU only; FF14's trained checkpoint is read, an untrained FF14 is built, and nothing is trained beyond a zero-layer probe. Written 2026-12-26.

**Status.** Readings only. No arm is set up and nothing in the GPT-2 notebook is changed. By the decision rule of part 7, §7.8, a GPT-2 twin would come up only if SR2-NP-AT's call SF2 hits; the pair would then be this twin and the same arm at eight layers. This part calls the twin **FF14-AT**, a working name. **It is not run: the author stopped the programme on 2026-12-26** (part 7, §7.8).

---

## Contents

1. [Why FF14 is a different case](#81-why-ff14-is-a-different-case)
2. [The frequency prior without an output bias](#82-the-frequency-prior-without-an-output-bias)
3. [The rows and the residual stream](#83-the-rows-and-the-residual-stream)
4. [The untrained twin at step 0](#84-the-untrained-twin-at-step-0)
5. [Gradient norms and the clip](#85-gradient-norms-and-the-clip)
6. [The maps under FF14's optimiser settings](#86-the-maps-under-ff14s-optimiser-settings)
7. [What a twin would fix](#87-what-a-twin-would-fix)
8. [Caveats](#88-caveats)

---

## 8.1 Why FF14 is a different case

FF14 is the GPT-2 with SR2-NP-L8's width, depth and parameter count: 384 wide, 8 blocks, 6 heads, feed-forward width 5,376, untied tables, 76,614,144 parameters, settled perplexity 44.07 at 0.5B tokens. Four things separate it from SR2-NP where the tables are concerned.

| | SR2-NP | FF14 |
| --- | --- | --- |
| output bias | one trained number per type, started at the log unigram frequency | none |
| state that reaches the head | LayerNorm without gain or bias | LayerNorm `ln_f` with a trained gain and a trained bias |
| between the tables | two layers of the conservative step; untrained, they pass the state almost unchanged | eight blocks that each add to a residual stream |
| gradient clip and weight decay | clip per parameter group; decay 0.01 on the tables | one clip on the whole gradient at norm 1.0; decay 0.1 on every matrix, the tables included |

**Data of every reading below.** The 16 windows of 512 tokens of part 7, §7.5, spaced evenly over the held-out slice of the pool (8,192 targets). The unigram distribution $p$ is the add-one smoothed next-token frequency of the counts of part 1, §1.5. FF14 is its best checkpoint, step 32,500; on the 16 windows it reads 3.977 nats. The untrained FF14 is built by the GPT-2 notebook's own model cell with seed 0. Code: `stage_ff14` in [`debug/analytic_tables.py`](../../../notebooks/conservative_arch/scaleup/debug/analytic_tables.py); results under `ff14` in the [results file](../../../notebooks/conservative_arch/scaleup/results/analytic_tables/analytic_tables.json).

## 8.2 The frequency prior without an output bias

**The problem.** The spectral tables were built with the frequency outside them: the logits of the zero-layer model are the log unigram frequency plus the product of the two rows (part 1, §1.6). SR2-NP has an output bias that holds the frequency. FF14 has none, so in a twin the frequency would have to pass through the frozen head.

**What a head can carry.** Let $T$ be a head table, 50,257 by 384. The logits at a state $h$ are $T h$, so every vector of logits the model can produce lies in the span of the 384 columns of $T$. With the maps trained, the span is still that of the frozen table. The best unigram model in a span is

$$\min_{v} H\big(p, \mathrm{softmax}(T v)\big), \qquad H(p, q) = -\sum_y p(y) \log q(y),$$

a convex problem in the 384 numbers $v$, solved by L-BFGS. Its floor is the entropy of $p$.

**How FF14 carries it.** In FF14 the state is $h = \gamma \odot n + \beta$, with $n$ the normalised stream and $\gamma$, $\beta$ the gain and bias of `ln_f`. The part of the logits that does not depend on the state is $T \beta$.

| logits | cross-entropy with the unigram distribution, nats | above the entropy |
| --- | ---: | ---: |
| the unigram distribution itself (its entropy) | 7.565 | 0 |
| best in the span of FF14's trained head | 7.638 | 0.073 |
| best in the span of the spectral output table, 768 columns | 7.819 | 0.254 |
| best in the span of the spectral output table, 384 columns | 7.930 | 0.365 |
| FF14's head times its final state averaged over the windows | 8.415 | 0.850 |
| FF14's head times the bias of `ln_f` | 10.048 | 2.483 |
| uniform | 10.825 | 3.260 |

- **FF14 does not keep its prior in a bias.** The term $T \beta$ is close to uniform. The prior travels in the state: the head applied to the average final state gives 8.415, and the rest comes from how the state varies with the position.
- **FF14's head could hold the prior almost exactly:** 0.073 nats above the entropy. Training placed the frequency in the head's largest direction (part 4, §4.2).
- **The spectral output table cannot.** The best unigram model in its span is 0.365 nats above the entropy. The error is by frequency: averaged over the types of a fifth, it gives the rarest fifth $e^{1.62} = 5.1$ times their frequency and the most frequent fifth $e^{-0.48} = 0.62$ times theirs. Twice the columns recover 30% of the gap.
- **The consequence for a twin.** Without an output bias, every prediction of the twin would be made inside a span that misses the frequency by this much. A twin needs an output bias, 50,257 trained numbers started at the log unigram frequency (§8.7).

Code: reading (a).

## 8.3 The rows and the residual stream

**Lengths of the rows,** with the mean row kept, as the model adds them to its stream. Medians over all types and by frequency fifth:

| table | all types | Q0 rarest | Q1 | Q2 | Q3 | Q4 most frequent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spectral input rows | 2.66 | 2.39 | 2.53 | 2.61 | 2.74 | 3.16 |
| FF14's trained input rows | 0.99 | 0.66 | 0.87 | 0.99 | 1.12 | 1.30 |
| spectral output rows times 0.18 | 0.83 | 0.89 | 0.90 | 0.87 | 0.82 | 0.77 |
| FF14's trained head rows | 1.05 | 1.21 | 1.12 | 1.04 | 0.96 | 0.83 |

For SR2-NP the spectral input rows already had the trained lengths (part 7, §7.3). For FF14 they are 2.7 times too long, and the reason is in the stream.

**The stream.** Median length over the 8,192 token positions of the token row, the position row, the stream after each block, and what each block adds:

| | token row | position row | added by block 1 | stream after block 8 | cosine of the stream after block 8 with its start |
| --- | ---: | ---: | ---: | ---: | ---: |
| FF14 trained | 1.37 | 0.30 | 42.0 | 138.4 | 0.03 |
| FF14 untrained | 0.39 | 0.39 | 1.56 | 4.48 | 0.12 |
| twin untrained, input rows at FF14's trained length | 1.31 | 0.39 | 1.58 | 4.65 | 0.29 |
| twin untrained, input rows as factorised | 3.54 | 0.39 | 1.58 | 5.67 | 0.63 |
| twin untrained, input rows times 4 | 14.14 | 0.39 | 1.58 | 14.84 | 0.96 |

- **In the trained FF14 the input row is an address, not a content.** Block 1 adds a vector 30 times as long as the token row, and the stream that reaches `ln_f` has almost no direction in common with its start. What the head reads was written by the blocks.
- **An untrained block adds 1.58 whatever the input,** because it reads its input through a LayerNorm. Eight untrained blocks leave a stream of length 4.5 on top of the start. This is the difference from the conservative model, whose untrained layers pass the state almost unchanged.
- **So in a GPT-2 the length of the input rows decides how much of the tables reaches the head at step 0.** The cosine of the stream after the last block with its start is 0.29 at FF14's trained length, 0.63 with the rows as factorised and 0.96 with rows four times longer.

Code: reading (b). The token rows of the table are medians over positions, where frequent types weigh more, so 3.54 exceeds the 2.66 over types.

## 8.4 The untrained twin at step 0

**Method.** In the untrained FF14 the input table is replaced by the spectral input table times an input scale and the head by the spectral output table times an output scale, each with its map at the identity (the modules of `spectral_tables.py`). The loss is read on the 16 windows with the eight blocks and with the blocks skipped. Three forms of the head are read:

1. an **output bias** started at the log unigram frequency, as in SR2-NP;
2. **no output bias**, FF14's own form;
3. **no output bias, the bias of `ln_f` started at the best prior in the span** of §8.2, which keeps FF14's form and places the prior where FF14's form can hold one.

**With an output bias.** Loss before any step, by input scale (rows) and output scale (columns). The input scale 0.147 gives the length FF14's rows start with, 0.372 the length they end with.

| input scale | 0.10 | 0.14 | 0.18 | 0.23 | 0.30 | blocks skipped, at 0.18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.147 | 7.524 | 7.527 | 7.560 | 7.645 | 7.851 | 6.268 |
| 0.372 | 7.233 | 7.136 | 7.080 | 7.067 | 7.157 | 6.190 |
| 1 (as factorised) | 6.754 | 6.562 | 6.451 | 6.413 | 6.533 | 6.184 |
| 2 | 6.526 | 6.327 | 6.242 | 6.281 | 6.563 | 6.184 |
| 4 | 6.434 | 6.246 | 6.195 | 6.298 | 6.693 | 6.183 |

For reference, on the same windows: the untrained FF14 reads 10.897, the unigram prior 7.635, the smoothed bigram model 5.606, and the untrained SR2-NP-AT 6.184.

- **The twin would start 4.4 nats below FF14,** 6.451 against 10.897 with the rows as factorised. Most of that is the output bias: FF14 starts near the uniform distribution.
- **The untrained blocks cost the start 0.27 nats** at the rows as factorised (6.451 against 6.184 with the blocks skipped), and 0.9 to 1.3 nats at shorter rows. With rows four times longer the cost is 0.01.
- **The output scale of 0.18 holds.** It is the lowest of the grid at input scales 2 and 4 and within 0.04 of the lowest at scale 1.

**The three forms of the head,** at output scale 0.18:

| form of the head | input rows as factorised | input rows times 4 | blocks skipped |
| --- | ---: | ---: | ---: |
| output bias at the log unigram frequency | 6.451 | 6.195 | 6.184 |
| no output bias | 9.613 | 9.025 | 8.952 |
| no output bias, bias of `ln_f` at the prior in the span | 6.810 | 6.521 | 6.506 |

Without a bias the twin starts 3.2 nats higher. With the prior placed in the bias of `ln_f` it starts 0.32 to 0.36 nats above the output-bias form, about the gap of §8.2.

![Left: loss of the untrained twin against the output scale, one line per input scale, with reference lines. Right: held-out loss of the zero-layer probe against the step for three forms of the head](../../figures/analytic_tables/at_ff14_twin.png)

Figure 8.1. Left: loss of the untrained twin on the held-out windows against the scale of its output table, with an output bias at the log unigram frequency; one line per input scale, darker for longer input rows. Grey lines: the unigram prior, the twin with its blocks skipped at its best scales, and the smoothed bigram model. The untrained FF14, at 10.90, is off the chart. Right: the zero-layer probe of §8.6, loss on 8,192 held-out pairs against the step, for the three forms of the head under FF14's optimiser settings, and for the output-bias form under SR2-NP-AT's settings (part 7, §7.5).

Code: reading (c).

## 8.5 Gradient norms and the clip

One backward pass on the first four windows (2,048 targets), output scale 0.18, output bias at the log unigram frequency:

| parameter group | FF14 untrained | twin, input scale 0.372 | twin, input scale 1 | twin, input scale 4 |
| --- | ---: | ---: | ---: | ---: |
| input table, or input map | 0.47 | 1.74 | 0.47 | 0.11 |
| head, or head map | 0.92 | 0.68 | 0.50 | 0.44 |
| position table | 0.35 | 0.24 | 0.09 | 0.02 |
| the eight blocks | 6.40 | 10.42 | 5.30 | 1.72 |
| all parameters | 6.49 | 10.59 | 5.34 | 1.78 |
| factor of the clip at 1.0 | 0.15 | 0.09 | 0.19 | 0.56 |

- **The blocks hold almost all of the gradient at step 0,** in FF14 and in the twin. The clip at norm 1.0 therefore scales the first steps down, by 0.15 in FF14 and by 0.19 in the twin at the rows as factorised. AdamW divides each parameter's step by the size of its recent gradients, so a common factor changes the steps little; the clip matters when the norm jumps from one step to the next.
- **At the rows as factorised each map receives the gradient the table it replaces receives in FF14,** 0.47 for the input side and 0.50 against 0.92 for the head.
- **Without an output bias the gradient at step 0 is 2.4 times larger** (12.65 at input scale 1), and with the prior in the bias of `ln_f` the head map alone receives 2.6, because that bias is then a vector of length 53.5 beside a state of length 19.6.

Code: reading (c), `grad_norms`.

## 8.6 The maps under FF14's optimiser settings

**Method.** The zero-layer probe of part 7, §7.5, with FF14's settings in place of SR2-NP's: the state is the input row times the input map, normalised, with the gain and the bias of the normalisation trained as in `ln_f`; AdamW with betas 0.9 and 0.95, peak learning rate 0.0012 after 50 warm-up steps; weight decay 0.1 on the two maps and none on the one-dimensional parameters; the whole gradient clipped at norm 1.0. 400 steps of 2,048 token positions from the counted tokens; the loss is read every 25 steps on the 8,192 held-out pairs of part 7.

| form of the head | step 0 | step 50 | step 100 | step 200 | step 400 | steps clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| output bias | 6.014 | 5.849 | 5.806 | 5.781 | 5.769 | 0% |
| no output bias | 8.870 | 7.748 | 6.348 | 5.981 | 5.906 | 5% |
| no output bias, bias of `ln_f` at the prior in the span | 6.339 | 6.087 | 5.997 | 5.950 | 5.913 | 95% |
| output bias, SR2-NP-AT's settings (part 7) | 6.014 | 5.852 | 5.813 | 5.790 | 5.776 | no clip |

- **With an output bias the maps train as they did under SR2-NP-AT's settings.** The decay of 0.1 and the clip change nothing over 400 steps: 5.769 against 5.776. The gradient norm stays between 0.41 and 0.46, and the maps stay well conditioned (singular values 0.43 to 1.77 for the input map, 0.34 to 2.26 for the head map).
- **Without an output bias the model finds the prior within about 200 steps and stays 0.14 nats behind.** It pays with its maps: one direction of the input map falls to a singular value of 0.03 and one of the head map rises to 6.3.
- **Starting the bias of `ln_f` at the prior does not help.** It ends where the form without it ends, and the clip acts on 95% of the steps.

**The decay over a whole run.** AdamW multiplies a matrix by one minus the learning rate times the decay at every step. Over FF14's schedule the learning rates sum to 31.5, so a matrix that no gradient holds would end at 4% of its start under the decay of 0.1, and at 73% under a decay of 0.01, SR2-NP's value, on the same schedule. The maps of a GPT-2 twin would not keep their starting size; like FF14's own tables, their size would be set by the balance of gradient and decay.

Code: readings (d) and (e).

## 8.7 What a twin would fix

In the conditional: none of this is built.

1. **The tables.** The file of SR2-NP-AT as it is: the input rows as factorised, the output rows times 0.18. No second scale would be chosen for the GPT-2.
2. **An output bias,** trained, started at the log unigram frequency. It is the one addition to FF14's form, 50,257 numbers, and §8.2, §8.4 and §8.6 each give a reason: without it the frozen head misses the frequency by 0.365 nats, the twin starts 3.2 nats higher, and the zero-layer model stays 0.14 nats behind with strained maps.
3. **How to read a twin that has a bias FF14 lacks.** The bias can only help the twin. If the twin still settled above FF14, the difference would price the frozen tables from the safe side. If it matched FF14, a control would be needed before the result is credited to the tables: FF14 with trained tables and the same output bias, one run of 3.9 hours.
4. **The input rows as factorised, and FF14's own initialisation.** Longer rows would start lower (6.195 at four times the length against 6.451), but SR2-NP-AT's run shows that a lower start is spent within about 3,000 steps (part 7, §7.7), and the trained FF14 keeps its input rows 30 times shorter than what block 1 writes. The start is not what a twin should be tuned for.
5. **FF14's clip and decay,** unchanged: the maps are matrices and would get the decay of 0.1.
6. **Parameters.** 38,361,937 with the output bias, against FF14's 76,614,144: the two tables' 38,597,376 numbers removed, 294,912 in the two maps and 50,257 in the bias added.
7. **The comparison.** FF14's settled 44.07, beside the same arm at eight layers against SR2-NP-L8.
8. **Code.** `install_spectral_tables` addresses the ladder model's names; the GPT-2 names its input table `tok_emb` and has no bias to add to. The matched notebook would need the switch, the tag piece and the bias, with a CPU check like the ladder's.

**What the readings suggest about the outcome.** The input side should cost a GPT-2 little: the trained FF14 overwrites its input rows in the first block. The output side is where a cost would sit, as for the conservative arm (part 7, §7.1), and more so here, because FF14 has no other place for the frequency.

## 8.8 Caveats

- **Untrained and zero-layer readings.** They say how a twin would start and that its maps would train stably. They say nothing about its settled loss; SR2-NP-AT led at step 2,000 and trailed at step 4,000.
- **One initialisation** of FF14 (seed 0) and 16 windows.
- **The span reading of §8.2 is about the unigram distribution.** It bounds how well a frozen head without a bias can state a frequency prior, not the loss of a trained twin, whose predictions depend on the context.
- **The stream reading of §8.3 is in medians of lengths.** It shows that the blocks overwrite the start in length and direction; it does not show that no information from the input row survives, since the blocks compute what they write from it.
