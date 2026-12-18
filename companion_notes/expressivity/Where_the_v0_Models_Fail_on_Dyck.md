# Where the v0 Models Fail on Dyck: Damping, Position and the Analytical Estimate

**Status 2026-12-18: calls WF1 to WF6 confirmed by the author before any run; checks pass (§4.4). Stage A done (§6.1): WF1 and WF2 miss, WF3 hits. Going beyond the trained depth breaks every model, the transformer included, so extrapolation in depth cannot locate a limit of the v0 class. Stage B done (§6.2): WF4 and WF6 hit, WF5 misses. The damping decides how deep the single-channel SARF-faithful SPLM holds the stack, but not R6.h.1, which holds through depth 11 at damping 1.0, where the estimate puts its failure at 4.6. The single-channel SARF-faithful SPLM's agreement with the estimate in stage A came from a learning rate that was too low: at 1e-2 it fails at depth 10 against an estimate of 3.0. Stage C1 done (§6.3): trained on strings nested up to 32 deep and up to 128 brackets long, WC1, WC2, WC3 and WC5 hit and WC4 misses. R6.h.1 fails at depth 7 against an estimate of 14.8, and only when a deep stack is held over a long distance: when the top was opened 2 to 7 positions back it scores at least 0.967 at every depth up to 31. The transformer and the LSTM hold at depth 7, so F1's first prediction holds at width 64. Stage C2 done (§6.4, written up in [The_Width_Sweep_on_Dyck.md](The_Width_Sweep_on_Dyck.md)): trained at widths 8, 16 and 32, WC7, WC8 and WC9 hit and WC6 and WC10 miss. R6.h.1's failure does not follow its memory. From width 64 to width 32 its accuracy barely changes, at width 8 it loses up to 0.08 at long distances, and width 16 is the best width. The LSTM, with the same memory, gains steadily with width, and the transformer holds wherever R6.h.1 fails, at every width.**

## Contents

1. [The question](#1-the-question)
2. [Definitions and the analytical estimate](#2-definitions-and-the-analytical-estimate)
3. [The arms](#3-the-arms)
4. [The test](#4-the-test)
5. [Calls](#5-calls)
6. [Results](#6-results)
7. [Stage C: deeper training, then width](#7-stage-c-deeper-training-then-width)
8. [Files](#8-files)

---

## 1. The question

The Dyck test of the Gen 1 SPLM ([The_Dyck_Test_of_the_Gen1_SPLM.md](The_Dyck_Test_of_the_Gen1_SPLM.md), [DY1–DY11](../../EXPERIMENTS.md#dyck-gen1)) trained v0 models of width 64 on Dyck-2 strings nested at most 12 deep. Two of them had the training path between positions restored:

- [R6.h.1](../../EXPERIMENTS.md#r6h1) with its context trained scores 0.974 at depths 10 to 12, close to the transformer and the LSTM (1.000), and it stays level with depth;
- the single-channel SARF-faithful SPLM with its context trained falls with depth, to 0.751 at depths 10 to 12.

Both models are SARF-faithful SPLMs. Each recomputes its context from the current states at every integration step, the form introduced in the book's §15 as the SARF-faithful ablation. R6.h.1 adds three things to that model:

- a mass per token, computed from the token's frequency in training;
- a LayerNorm after each integration step;
- four context channels in place of one.

The first model is therefore called the single-channel SARF-faithful SPLM. The confirmed calls (§5, §7.1) keep the shorter name "the SARF-faithful SPLM" for it.

The analytical estimate of [../Expressivity_Bounds_For_v0_Simulator.md](../Expressivity_Bounds_For_v0_Simulator.md) §7 put the collapse of a v0 simulator of this width at nesting depth 4 to 6. This does not contradict the class. A v0 simulator is at most a finite automaton, and Dyck-2 nested at most 12 deep is a regular language. What failed is the estimate. This test asks where these two models do fail, and why one of them falls with depth while the other does not. Three explanations are open:

- **Damping.** The estimate subtracts a large damping cost, which assumes a damping near 1. The single-channel SARF-faithful SPLM learns its damping from 1.0 and ends at 0.92 to 1.03. R6.h.1 runs at a fixed damping of 0.30.
- **Position.** The context of the single-channel SARF-faithful SPLM is the uniform mean of all earlier states, so the share of any one position shrinks as the string grows (§2.3). Deep positions tend to come late in a string.
- **Training.** Every arm of the Gen 1 test chose the largest learning rate of its grid, 3e-3, and the single-channel SARF-faithful SPLMs were still improving there.

The two models also differ in their context, in a LayerNorm after each integration step, in their mass and in the width of their potential (§2.4). The test swaps only the damping. It therefore asks whether the damping alone moves the depth at which a model fails, not whether the damping is the only difference.

## 2. Definitions and the analytical estimate

### 2.1 Terms

The strings, the stack annotations and the score are those of the Gen 1 Dyck test, §2.1 and §2.2 of its note:

- **Depth** of a position: the number of unclosed opening brackets after reading the tokens up to and including it.
- **Memory position:** a position holding a closing bracket, with depth at least 1. There the most recent unclosed opening bracket, the top of the stack, was opened at least two tokens back, so the model must remember it.
- **Top accuracy:** at a memory position, whether the model ranks the closing bracket of the top above the other closing bracket. Chance is 1/2.
- **Position** in the string: the index of the token in the input row, with the start token at 0 and the brackets at 1 to 64.
- **Fails:** a range of depths fails when the median of the three seeds' top accuracies there is below 0.90.
- **Failure depth** $D_{\mathrm{fail}}$ of a model: the first depth, counting from 1, at which its median top accuracy on the extrapolation strings (§4.1) is below 0.90.
- **Halfway depth** $D_{\mathrm{half}}$: the first depth at which it is below 0.75, halfway between perfect (1) and chance (1/2).

### 2.2 The analytical estimate, model by model

§7 of the bounds note starts from the information budget of a v0 simulator after $L$ damped integration steps (its eq. 7.1). With the memory width $d$, the resolution $L_M/\delta$ and the damping $\gamma$, the budget is

$$
B = d \log_2 \frac{L_M}{\delta} - \frac{L d \gamma}{\ln 2}.
$$

The note takes $d = 64$, $L = 8$ and $L_M/\delta = 100$, which gives $B = 425 - 739 \gamma$ bits. It then places the collapse depth at

$$
D^{\ast} \approx \frac{d \log_2 (L_M/\delta)}{\log_2 n + d \gamma / \ln 2},
$$

with $n = 2$ bracket types, which gives 4.6 at $\gamma = 1$: the "4 to 6" of the note.

The width cancels for any but the smallest widths. For large $d$ the estimate tends to

$$
D^{\ast} \to \frac{\ln (L_M/\delta)}{\gamma} = \frac{\ln 100}{\gamma} \approx \frac{4.6}{\gamma}.
$$

Read this way, the estimate says that each level of nesting costs one unit of damped time. The information about a bracket decays as $e^{-\gamma D}$ and is lost when it falls below the resolution $\delta / L_M$. An SPLM does not spend integration time per level of nesting: every position runs the same 8 integration steps, whatever its depth. The step from the budget to the estimate is therefore a heuristic, not a consequence of the budget. The test checks its numbers anyway, because they are sharp and they differ by a factor of three between the two models.

| model | damping | estimate of the failure depth |
|---|---|---:|
| Single-channel SARF-faithful SPLM, context trained, seeds 0, 1, 2 | learned: 0.924, 1.009, 0.977 | 4.92, 4.52, 4.66 |
| Single-channel SARF-faithful SPLM as built, seeds 0, 1, 2 | learned: 0.958, 1.035, 0.988 | 4.75, 4.40, 4.61 |
| R6.h.1, as built and context trained | fixed 0.30 | 14.82 |
| Single-channel SARF-faithful SPLM, context trained, damping fixed (new, stage B) | fixed 0.30 | 14.82 |
| R6.h.1, context trained, damping fixed (new, stage B) | fixed 1.0 | 4.56 |

Taken literally, the budget itself says something different. At damping 0.30 it is 204 bits, enough for a stack of 204 levels at one bit each: no failure within depth 32. Above damping 0.575 it is negative, which would forbid even depth 1. The Gen 1 test already refutes that literal reading: the single-channel SARF-faithful SPLM, at damping near 1, scores 0.998 at depth 1. The estimate under test is therefore the second display above.

**Reading rule, fixed before the results (not a call).** The estimate agrees with a model when the model's failure depth lies within a factor of 1.5 of its estimate, that is between $D^{\ast}/1.5$ and $1.5 D^{\ast}$. That band is 3.0 to 6.8 at damping 1.0 and 9.9 to 22.2 at damping 0.30. The bounds note's own band of confirmation was 3 to 8.

**What is already known.** On the Gen 1 deep test, the first depth range at which the single-channel SARF-faithful SPLM with its context trained falls below 0.90 is depths 5 to 6 (0.859). That is inside the band, so for this model the comparison is not blind. Stage B shows that this agreement came from a learning rate that was too low (§6.2). The comparisons that are new are R6.h.1 beyond depth 12 (stage A2) and both models with the damping swapped (stage B).

### 2.3 The competing explanation: each position's shrinking share

The single-channel SARF-faithful SPLM reads, at position $t$ and every integration step, the uniform mean of the current states of positions 0 to $t$:

$$
\xi_t = \frac{1}{t+1} \sum_{s=0}^{t} h_s .
$$

The weight of any one earlier position in this mean is $1/(t+1)$. It falls from 1/2 at position 1 to 1/65 at position 64. If the model reads the context with a fixed precision, a bracket opened early is harder to recover late in the string, whatever the depth. R6.h.1 reads four normalised moving averages with decays initialised at horizons 1, 4, 16 and 64 tokens (and then learned). The three faster channels weight the latest positions the same at every position. Only the slowest one behaves like a uniform mean over strings of 64 brackets. If the shrinking share is what limits the single-channel SARF-faithful SPLM, its accuracy at a fixed depth falls with position (WF1).

At a fixed depth, later positions also tend to have the top opened further back, so a fall with position could be a fall with that distance in disguise. For the single-channel SARF-faithful SPLM with its context trained it is not: on the Gen 1 deep test its accuracy is flat in the distance to the top, 0.907 when the top was opened 2 to 3 tokens back and 0.903 when it was opened 32 to 64 tokens back. R6.h.1 with its context trained is not flat in it: 0.999 and 0.919 (`dyck_gen1/results/analysis_output.txt`).

### 2.4 How the two models differ

| | Single-channel SARF-faithful SPLM, context trained | R6.h.1, context trained |
|---|---|---|
| context channels | one: the uniform mean of the states of all positions up to the current one | four normalised moving averages, horizons 1, 4, 16 and 64 tokens at initialisation and about 1, 3, 16 and 80 after training; the horizon-1 channel is the current state itself |
| input of the potential | the context channel and the state: 128 numbers | the four channels and the state: 320 numbers |
| damping | learned from 1.0; ends at 0.92 to 1.03 | fixed at 0.30 |
| LayerNorm after each integration step | no | yes |
| mass | one learned number | per token, from the token's log-frequency |
| hidden width of the potential | 256 | 192 |
| parameters | 103,747 | 103,559 |

## 3. The arms

From the Gen 1 test, as saved after training (no new training):

- `sarfg`: the single-channel SARF-faithful SPLM with its context trained. Scored.
- `r6h1g`: R6.h.1 with its context trained. Scored.
- `sarf` and `r6h1`: the same two models as built, with the context computed from detached states. Reported only: training never shapes what their earlier positions pass forward, so their failure mixes the class and the training.
- `gpt` and `lstm`: the matched transformer and the LSTM. Reported only, as references.

New, trained in stage B (`wf_arms.py`):

- `sarfg_g030`: `sarfg` with the damping fixed at 0.30 instead of learned from 1.0. The mass stays learned.
- `r6h1g_g100`: `r6h1g` with the damping fixed at 1.0 instead of 0.30.

Each new arm starts from exactly the weights of its parent at the same seed, because the damping enters the initialisation as a constant (check W4).

## 4. The test

### 4.1 Data

- **Deep test** of the Gen 1 test: 2,000 strings of 8 to 64 brackets whose deepest nesting is 5 to 12, with 35,486 memory positions. It is used for WF1, WF4, WF5 and WF6.
- **Extrapolation strings** (stage A2, `wf_strings.py`): for each maximum depth $D$ from 5 to 32, 200 strings of exactly 64 brackets whose deepest nesting is exactly $D$. The bracket shapes are drawn uniformly from all such shapes, by counting the ways to finish a path from each step. The type of every opening bracket is drawn uniformly and independently, as in training. That makes 5,600 strings and 168,712 memory positions, with at least 200 at every depth from 1 to 31. The 200 at depth 31 come only from the strings of depth 32, which are fully nested: 32 opening brackets, then 32 closing ones.

Two properties of the extrapolation strings matter for reading them:

- **The maximum depths 5 to 12 are a control** inside the training range. They are a different family of strings from the deep test, of fixed length 64 with uniformly drawn shapes, while the deep test comes from a random walk with lengths 8 to 64. A model that scores differently on the two families at the same depth reacts to the shape, not to the depth.
- **The shape changes with depth.** As $D$ approaches 32, the shapes are forced towards full nesting. Testing longer strings, which would keep the shapes free, needs retraining, because every model has learned positions only up to 66.

### 4.2 Training (stage B)

The training script of the Gen 1 test runs unchanged (`train_wf.py` only adds the two new arms to it): batches of 64 strings drawn from the 50,000 training strings, AdamW with weight decay 0.01, 200 warm-up steps and cosine decay to 0.1 of the peak rate, gradient clipping at 1.0, 4,000 steps, three seeds.

The learning rate is chosen as in the Gen 1 test, on 1,000-step runs at seed 0, by the lowest validation loss; the test sets are not looked at.

- **New arms:** the grid is 3e-4, 1e-3, 3e-3 and 1e-2.
- **Parents:** one extra selection run each at 1e-2, compared with their Gen 1 selection runs at the three smaller rates (same data, seed and script). If `sarfg` keeps 1e-2, it gets three main runs at 1e-2 (WF6); otherwise WF6 is void. Whether `r6h1g` would keep 1e-2 is reported only.

If a swapped arm keeps a different learning rate from its parent, WF4 or WF5 compares two changes at once. The results report the rates next to the scores.

### 4.3 Scoring

Every number is the median over the three seeds of a per-seed top accuracy, with the memory positions pooled within the range.

- **WF1** (stage A1, deep test, `sarfg`): in the depth range 5 to 6, and separately in 7 to 9, the top accuracy in the position ranges 1 to 16, 17 to 32, 33 to 48 and 49 to 64. Among the position ranges with at least 200 memory positions, take the first and the last. Hit when the accuracy falls from the first to the last by at least 0.10 in both depth ranges. The same breakdown for `r6h1g` is reported for comparison.
- **WF2** (stage A2, `r6h1g`): the top accuracy at depths 13 to 16. Hit when it is at least 0.90.
- **WF3** (stage A2, `r6h1g`): the top accuracy at depths 25 to 32 (memory positions reach depth 31). Hit when it is below 0.90.
- **WF4** (stage B, deep test, `sarfg_g030`): the top accuracy at depths 10 to 12. Hit when it is at least 0.90.
- **WF5** (stage B, deep test, `r6h1g_g100`): the top accuracy at depths 10 to 12. Hit when it is below 0.90.
- **WF6** (stage B, deep test, `sarfg` at 1e-2, only if 1e-2 is kept): hit when the top accuracy at depths 10 to 12 exceeds 0.751 by at least 0.10.
- **Failure and halfway depths** (§2.1) of every arm on the extrapolation strings, against the estimate of §2.2. The stage B arms are evaluated on the extrapolation strings once trained.

### 4.4 Checks (run 2026-12-16, all pass)

`checks_wf.py`, output in `results/checks_output.txt`:

- **W1 causality:** changing the tokens after a position leaves every logit up to it unchanged, for both new arms, in training and evaluation mode, as built and with random weights of ordinary size (largest change 0).
- **W2 the training path between positions:** the gradient of the loss at the last position with respect to the position embedding of position 1 is nonzero for both new arms ($2.1 \times 10^{-3}$ and $6.9 \times 10^{-5}$ with random weights).
- **W3 the damping stays fixed:** after 5 training steps at 1e-2, the damping is still 0.300000 and 1.000000. The mass of `sarfg_g030` moves (1.0010 to 0.9887), so it stays learned.
- **W4 only the damping differs:** at the same seed every parameter equals the parent's, except the damping's raw parameter of `sarfg_g030`. With the parent's damping set to the new value, the logits agree exactly.
- **W5 the extrapolation strings:** all 5,600 are valid, 64 brackets long, with their maximum depth as drawn.
- **W6 the deep test:** the deep test regenerated here has exactly the memory positions saved by the Gen 1 runs of `sarfg` and `r6h1g`, all seeds.

A training run of 30 steps of each new arm went through the training script and its evaluation before stage B started.

### 4.5 Code and cost

Folder [`notebooks/conservative_arch/dyck_where_fail/`](../../notebooks/conservative_arch/dyck_where_fail/), importing the Gen 1 test's code from `dyck_gen1/`:

- `wf_strings.py`: the extrapolation strings;
- `wf_arms.py`: the two new arms;
- `train_wf.py`: the Gen 1 training script with the new arms;
- `checks_wf.py`: the checks of §4.4;
- `stage_a.py`: stage A and the calls WF1 to WF3;
- `stage_a_split.py`: the split of the extrapolation strings in §6.1, an analysis added after the results;
- `queue_wf.py`: stage B;
- `score_b.py`: the calls WF4 to WF6 and the failure depths of the stage B arms;
- `stage_b_split.py`: the stage B models inside the trained depth in §6.2 (deep test and control strings, with each model's damping), an analysis added after the results.

Stage A takes minutes. Stage B is 10 selection runs and 6 main runs, or 9 if WF6 is active, four jobs at a time with 2 threads each and about 1.2 GB per job at its peak: about 6 to 8 hours of CPU.

## 5. Calls

Confirmed by the author on 2026-12-16, before any run. A range of depths fails when the median top accuracy there is below 0.90.

| call | prediction | probability |
|---|---|---:|
| WF1 | The SARF-faithful SPLM, context trained, at a fixed depth (5 to 6, and 7 to 9): accuracy falls by at least 0.10 from the first to the last position range (the shrinking share of §2.3) | 0.50 |
| WF2 | R6.h.1, context trained, holds at least 0.90 at depths 13 to 16, beyond its training | 0.45 |
| WF3 | R6.h.1, context trained, falls below 0.90 by depths 25 to 32 | 0.65 |
| WF4 | The SARF-faithful SPLM, context trained, with the damping fixed at 0.30 reaches at least 0.90 at depths 10 to 12 (with learned damping: 0.751) | 0.35 |
| WF5 | R6.h.1, context trained, with the damping fixed at 1.0 falls below 0.90 at depths 10 to 12 (at 0.30: 0.974) | 0.35 |
| WF6 | If 1e-2 is chosen, the SARF-faithful SPLM, context trained, at depths 10 to 12 rises by at least 0.10 (training, not class) | 0.30 |

How to read the outcomes:

- **WF4 and WF5 both hit:** the damping decides where these v0 models fail. The estimate had the right mechanism, and applying a damping of 1.0 to every v0 model was what made it wrong for R6.h.1.
- **Both miss:** the damping is not the cause, and the shrinking share (WF1) or the training (WF6) takes over.
- **Stage C** then gives the failure depth at each width.

What the estimate itself predicts, for comparison with the calls:

- **WF4 and WF5:** both hit. The estimates are 14.8 for the single-channel SARF-faithful SPLM at damping 0.30 and 4.6 for R6.h.1 at damping 1.0.
- **WF2:** on the edge. The estimate puts R6.h.1's failure at about depth 15, inside the range 13 to 16.
- **WF3:** hit.

## 6. Results

### 6.1 Stage A (done 2026-12-16)

Output in `results/stage_a_output.txt` and, for the split below, `results/stage_a_split_output.txt`.

![Stage A: accuracy at every depth on the extrapolation strings, and by position on the deep test](../figures/expressivity/where_fail_stage_a.png)

*Figure 1. Left: top accuracy at every depth on the extrapolation strings, median of three seeds. At depths 1 to 11 the solid lines are positions in strings never nested deeper than 12, and the dotted lines are positions after the stack has gone deeper than 12 earlier in the same string. From depth 12 on (shaded) every position follows a stack deeper than any in training. The dashed verticals mark the analytical estimate of §2.2 for each damping. Middle and right: the Gen 1 deep test by position in the string, one line per depth range, darker for deeper. Drawn by `companion_notes/figures/_make_where_fail_figs.py`.*

**The calls.**

- **WF1 misses.** At depths 5 to 6 the single-channel SARF-faithful SPLM falls from 0.921 at positions 1 to 16 to 0.776 at positions 49 to 64, a drop of 0.145. At depths 7 to 9 it is flat: 0.803 at positions 1 to 16 and 0.790 at positions 49 to 64, a drop of 0.013. The call needed a drop of at least 0.10 in both depth ranges.
- **WF2 misses.** R6.h.1 scores 0.744 at depths 13 to 16, not the 0.90 called.
- **WF3 hits.** R6.h.1 scores 0.737 at depths 25 to 32.

**The failure depth as defined in §2.1 does not measure what it was meant to.** By that definition, the first depth at which the median accuracy on the extrapolation strings is below 0.90, the single-channel SARF-faithful SPLM fails at depth 1 and R6.h.1 at depth 3. Both lie outside the bands of the reading rule (3.1 to 7.0 and 9.9 to 22.2), so by the rule fixed in advance the estimate disagrees with both models. These failure depths come from a property of the strings that the design did not foresee. On the extrapolation strings, a position at a shallow depth often comes after the stack has gone deeper than 12, beyond anything in training. The split below, an analysis added after the results, separates three groups of memory positions at depths 1 to 11:

- **control:** positions in strings never nested deeper than 12;
- **before:** positions in deeper strings, before the stack first exceeds 12;
- **after:** positions in deeper strings, after the stack has exceeded 12.

A memory position at depth $d$ follows a stack of $d + 1$, so in training memory positions reach depth 11 at most, and every position at depth 12 or more lies beyond training.

| model | deep test, depths 1 to 11 | control, depths 1 to 11 | after, depths 1 to 11 | depths 13 to 16 |
|---|---|---|---|---:|
| Single-channel SARF-faithful SPLM, context trained | 0.998 at depth 1, falling to 0.744 at depth 10 | 0.984 at depth 1, falling to 0.739 at depth 10 | 0.663 to 0.722 | 0.633 |
| R6.h.1, context trained | 0.951 to 0.999 | 0.966 to 0.986 | 0.727 to 0.796 | 0.744 |
| transformer | 0.999 to 1.000 | 1.000 | 0.942 to 1.000 | 0.686 |
| LSTM | 0.999 to 1.000 | 0.999 to 1.000 | 0.810 to 0.925 | 0.811 |

Three readings follow:

- **The control strings reproduce the deep test.** Inside the trained depth, the family of strings does not matter: fixed length 64 with uniformly drawn shapes gives the same accuracies as the random walk of the deep test.
- **Going beyond the trained depth damages every model for the rest of the string.** After such an excursion the LSTM scores 0.810 to 0.925 at shallow depths, R6.h.1 0.727 to 0.796, and the transformer, least affected, 0.942 to 1.000. Pooled over all positions, the accuracy at a shallow depth therefore measures how a model recovers from an excursion, not how deep a stack it holds.
- **Beyond the trained depth all four models fail, and the transformer worst.** At depths 13 to 16 the transformer scores 0.686, below R6.h.1 (0.744), and it collapses from depth 14 on (0.672). The LSTM scores 0.811. Extrapolation in depth measures generalisation beyond the trained depth, which none of these models has. It does not locate a limit of the v0 class. The miss of WF2 and the hit of WF3 are therefore not evidence about the class: the transformer fails in the same range.

**The comparison with the analytical estimate, where it can be made.**

- **Single-channel SARF-faithful SPLM, context trained** (estimate 4.7, band 3.1 to 7.0). Inside the trained depth it first falls below 0.90 at depth 4 on the control strings and at depth 5 on the deep test. Both lie within the band. As §2.2 notes, this comparison is not blind.
- **R6.h.1, context trained** (estimate 14.8, band 9.9 to 22.2). It holds at least 0.95 at every depth up to 11 on both families of strings, so its failure depth inside the trained range is above 11, which the estimate allows. At depth 12 it falls to 0.789, the first depth beyond training, where the transformer also falls (0.818). That failure is set by the training range, not by the model, so stage A cannot test the estimate for R6.h.1.

**Position.** The fall of the single-channel SARF-faithful SPLM with position is strongest at shallow depths. At depth 2 it falls from 1.000 to 0.847, and at depths 3 to 4 from 0.995 to 0.832, while at depths 7 to 9 it is flat. R6.h.1 falls less with position, at shallow depths too (to 0.938 at depth 2, positions 49 to 64). A shrinking share of each position would lower accuracy at every depth. The flat range at depths 7 to 9 therefore argues against it as the main cause of the fall with depth. A shallow position late in a deep-test string usually follows a deep stretch earlier in the string. Whether that is the same damage as after an excursion beyond training, at a smaller scale, is not settled here.

**What this means for the rest of the test.**

- **Stage B stays as designed.** WF4 and WF5 are scored on the deep test, inside the trained depth, where the estimate's two predictions for the swapped models can be told apart: R6.h.1 at damping 1.0 should fall below 0.90 at about depth 5, and the single-channel SARF-faithful SPLM at damping 0.30 should hold through depth 11.
- **R6.h.1's own failure depth needs deeper training.** To find where R6.h.1 fails, and to test its estimate of 14.8, the models must be trained on strings nested deeper than the depth to be measured, which needs longer strings and learned positions beyond 66. The author agreed to this change on 2026-12-16: it is stage C1 (§7.1).

### 6.2 Stage B (done 2026-12-17)

Output in `results/stage_b_output.txt`. The reading inside the trained depth below is in `results/stage_b_split_output.txt`, from `stage_b_split.py`, an analysis added after the results and not part of the calls.

![Stage B: accuracy at every depth inside the trained range, for each damping](../figures/expressivity/where_fail_stage_b.png)

*Figure 2. Top accuracy on the Gen 1 deep test at every depth inside the trained range, median of three seeds. Left: the single-channel SARF-faithful SPLM with its context trained, as trained in the Gen 1 test (learning rate 3e-3), the same model trained at 1e-2, and the model at 1e-2 with its damping fixed at 0.30. Right: R6.h.1 with its context trained, at its Gen 1 damping of 0.30 and with the damping fixed at 1.0. A dashed vertical marks the analytical estimate of §2.2 for a model's damping when it falls inside the axis; the legend gives every model's damping and estimate. Drawn by `companion_notes/figures/_make_where_fail_figs.py`.*

**Learning rates.** Each model's rate was chosen as in §4.2, by the validation loss after 1,000 steps at seed 0. For the parents, the three smaller rates are from their Gen 1 selection runs.

| model | 3e-4 | 1e-3 | 3e-3 | 1e-2 | kept |
|---|---:|---:|---:|---:|---:|
| Single-channel SARF-faithful SPLM, damping fixed at 0.30 | 1.342 | 1.307 | 1.107 | 1.042 | 1e-2 |
| R6.h.1, damping fixed at 1.0 | 1.120 | 1.021 | 0.984 | 0.986 | 3e-3 |
| Single-channel SARF-faithful SPLM, damping learned (parent) | 1.389 | 1.305 | 1.099 | 1.035 | 1e-2 |
| R6.h.1, damping 0.30 (parent) | 1.108 | 1.012 | 0.986 | 0.982 | 1e-2 |

- **R6.h.1 with damping 1.0** keeps its parent's rate of 3e-3, so WF5 compares one change.
- **The single-channel SARF-faithful SPLM with damping 0.30** keeps 1e-2, not its parent's 3e-3, so WF4 compares two changes at once. The parent also keeps 1e-2. That makes WF6 active: the parent was trained again at 1e-2, three seeds, and that run separates the two changes.
- **R6.h.1 at damping 0.30** would also keep 1e-2, by 0.004 in validation loss. The calls did not need its main runs at 1e-2, so they were not run.

**The calls.** Each is scored on the deep test at depths 10 to 12. Per-seed values are for seeds 0, 1 and 2.

| call | model | rate | per seed | median | outcome |
|---|---|---|---|---:|---|
| WF4 | Single-channel SARF-faithful SPLM, damping fixed at 0.30 | 1e-2 | 0.989, 0.982, 0.995 | 0.989 | hit (called at least 0.90) |
| WF5 | R6.h.1, damping fixed at 1.0 | 3e-3 | 0.983, 0.983, 0.973 | 0.983 | miss (called below 0.90) |
| WF6 | Single-channel SARF-faithful SPLM, damping learned | 1e-2 | 0.910, 0.868, 0.846 | 0.868 | hit (0.117 above 0.751; called at least 0.10) |

Over all depths of the deep test, the single-channel SARF-faithful SPLM scores:

- 0.908 as trained in Gen 1;
- 0.972 at rate 1e-2;
- 0.997 at rate 1e-2 with damping 0.30.

R6.h.1 scores 0.979 at damping 0.30 and 0.987 at damping 1.0.

**Reading of the calls.** The outcome is neither of the two foreseen in §5. The damping decides how deep the single-channel SARF-faithful SPLM holds the stack, but it does not do so for R6.h.1.

- **The single-channel SARF-faithful SPLM.** At depths 10 to 12 it rises from 0.751 to 0.989. The higher learning rate gives 0.117 of that rise (to 0.868, WF6). Fixing the damping at 0.30, at the same rate, gives the other 0.121 (WF4).
- **R6.h.1.** Raising its damping from 0.30 to 1.0, more than threefold, changes nothing that matters. At depths 10 to 12 it scores 0.983, against 0.974 at damping 0.30. At every depth from 1 to 11 it scores at least 0.966.

**The learned damping rises with the learning rate.** At rate 3e-3 the single-channel SARF-faithful SPLM ends with damping 0.924, 1.009 and 0.977 (seeds 0, 1, 2). At 1e-2 it ends with 1.541, 1.540 and 1.680. It holds the stack deeper at the higher rate, even though its damping is higher.

**Against the analytical estimate.** On the extrapolation strings, by the definition of §2.1, the failure depths are:

- 4 for the single-channel SARF-faithful SPLM at damping 0.30;
- 1 for R6.h.1 at damping 1.0;
- 4 for the single-channel SARF-faithful SPLM at rate 1e-2 with its damping learned.

These carry the confound found in stage A (§6.1). A shallow position there can follow an excursion beyond the trained depth, so the comparison is made inside the trained depth instead. It uses the deep test and the control strings, which are never nested deeper than 12. A model fails at the first depth at which its median falls below 0.90. The band is the reading rule of §2.2.

| model | damping (median of seeds) | estimate | band of agreement | fails on the deep test at depth | fails on the control strings at depth | the estimate |
|---|---|---:|---|---|---|---|
| Single-channel SARF-faithful SPLM, Gen 1, rate 3e-3 | learned, 0.98 | 4.7 | 3.1 to 7.0 | 5 | 4 | agrees |
| Single-channel SARF-faithful SPLM, rate 1e-2 | learned, 1.54 | 3.0 | 2.0 to 4.5 | 10 | 10 | disagrees |
| Single-channel SARF-faithful SPLM, rate 1e-2 | fixed, 0.30 | 14.8 | 9.9 to 22.2 | above 11 | above 11 | not tested beyond depth 11 |
| R6.h.1, Gen 1 | fixed, 0.30 | 14.8 | 9.9 to 22.2 | above 11 | above 11 | not tested beyond depth 11 |
| R6.h.1 | fixed, 1.0 | 4.6 | 3.0 to 6.8 | above 11 | above 11 | disagrees |

Three readings follow:

- **The one agreement came from a learning rate that was too low.** Stage A found that the Gen 1 single-channel SARF-faithful SPLM fails at depth 4 to 5, inside its band (§6.1). Its selection now prefers 1e-2, the rate added above the Gen 1 grid. At that rate the same model fails at depth 10, more than three times the estimate of 3.0 for the damping it ends with. The agreement in stage A therefore does not stand.
- **Where the estimate could be tested, it is refuted, and in the same direction each time.** Two models hold the stack well past the end of their bands: R6.h.1 at damping 1.0 through depth 11 against a band ending at 6.8, and the single-channel SARF-faithful SPLM at rate 1e-2 through depth 9 against a band ending at 4.5. The other two models are not tested, because their estimates lie beyond the trained depth.
- **Why the damping matters to one model and not to the other is not measured here.** The estimate counts the information that survives the damping. R6.h.1 holds the stack whether its damping is 0.30 or 1.0, so its memory does not depend on the damping in the way the estimate assumes. Of the differences of §2.4, the mass can be ruled out on this task, for two reasons:
  - **The damping enters both models in the same way.** Both update the velocity as $v \leftarrow (v + \Delta t \cdot f/m) / (1 + \Delta t \cdot \gamma)$ with $\Delta t = 1$, so the mass $m$ scales only the force $f$. It does not change how fast the velocity decays (`sarf_variant/model_sarf.py`, `energetic_minima/model_ln.py`).
  - **On Dyck-2, R6.h.1's mass is in effect one number.** Its mass is computed from each token's log-frequency, and the four bracket tokens are equally frequent in training. Every bracket position therefore gets the same mass, 0.96 to 1.02 at damping 0.30 and 0.90 to 1.00 at damping 1.0, and only the start token a heavier one, about 2. The single-channel SARF-faithful SPLM's single learned mass is 0.87 to 0.93 at rate 3e-3, 1.29 to 1.33 at rate 1e-2, and 1.65 to 1.87 with damping 0.30.

  Two candidates remain. One is the context. The single-channel SARF-faithful SPLM's one context channel is a uniform mean, in which each earlier position's weight shrinks along the string. R6.h.1 has four channels, moving averages with fixed horizons. One of them is the current state itself, so three carry information from other positions. The context therefore differs in two ways at once: the number of channels and their shape. The other is the LayerNorm after each integration step, which R6.h.1 has and the single-channel SARF-faithful SPLM does not.

**Beyond the trained depth.** On the extrapolation strings the models with the swapped damping fail as their parents did. At depths 13 to 16 the scores are:

- 0.688 for the single-channel SARF-faithful SPLM at damping 0.30;
- 0.680 for it at rate 1e-2 with damping learned (Gen 1: 0.633);
- 0.714 for R6.h.1 at damping 1.0 (at 0.30: 0.744).

At depths 25 to 32 they are 0.529, 0.599 (Gen 1: 0.523) and 0.676 (at 0.30: 0.737). Stage B therefore leaves unchanged stage A's finding that every model fails to extrapolate in depth.

**What this means for stage C1.**

- **R6.h.1's own failure depth is still open.** Stage C1 measures it (WC3, WC4).
- **The single-channel SARF-faithful SPLM in stage C1 must be read with its learning rate in mind.** Its estimate there is computed from the damping it ends with (WC5). Stage B shows that its failure depth moves with the learning rate more than with its estimate, so a C1 result for this model says as much about its training as about its class (§7.1, learning rates).

### 6.3 Stage C1 (done 2026-12-17)

Output in `results_c1/score_output.txt`. The breakdown by distance and by position below is in `results_c1/by_distance_output.txt`, from `c1_by_distance.py`, an analysis added after the results and not part of the calls. The design, the strings and the learning rates are in §7.1.

![Stage C1: accuracy at every depth to 31, and by distance back to the top of the stack](../figures/expressivity/where_fail_stage_c1.png)

*Figure 3. Left: top accuracy on the C1 test at every depth from 1 to 31, median of three seeds, for models trained on strings nested up to 32 deep and up to 128 brackets long. The dashed curve is the counts-only ceiling of the Gen 1 test ([its §2.4](The_Dyck_Test_of_the_Gen1_SPLM.md#24-the-original-splm-sees-only-counts-an-exact-ceiling)): the best accuracy possible from knowing only how many brackets of each type are on the stack. The dashed verticals mark the analytical estimate of §2.2 for the damping each SPLM ends with. Middle and right: the two SPLMs by depth range, one line per range of the distance back to the top of the stack, darker for further back. Drawn by `companion_notes/figures/_make_where_fail_figs.py`.*

**The calls.** Medians of the three seeds at every depth from 1 to 31.

| call | measured | outcome |
|---|---|---|
| WC1 | the LSTM's lowest accuracy at any depth is 0.975, at depth 17 | hit (called at least 0.95) |
| WC2 | the transformer's lowest accuracy at any depth is 0.996, at depth 23 | hit (called at least 0.95) |
| WC3 | R6.h.1 first falls below 0.90 at depth 7 | hit (called: at some depth up to 31) |
| WC4 | R6.h.1's failure depth is 7, against a band of 9.9 to 22.2 | miss |
| WC5 | the single-channel SARF-faithful SPLM's failure depth is 4, against a band of 2.0 to 4.5 | hit |

The single-channel SARF-faithful SPLM ends with damping 1.524, 1.616 and 1.414 (seeds 0, 1, 2). The median, 1.524, gives an estimate of 3.0, so the band of WC5 is 2.0 to 4.5, not the 3.1 to 7.0 the call gave for a damping near 0.98. Its halfway depth is 15. R6.h.1 never falls below 0.75, so it has no halfway depth.

**F1's first prediction holds at width 64, by the reading fixed in advance.** At depth 7, where R6.h.1 fails, the transformer scores 1.000 and the LSTM 0.998.

**Neither SPLM collapses at some depth.**

- **R6.h.1** falls from 0.999 at depth 1 to 0.893 at depth 7. From depth 7 to depth 24 it stays between 0.863 and 0.902, and it rises again to 0.970 at depth 31.
- **The single-channel SARF-faithful SPLM** falls steadily: below 0.90 from depth 4 on, and first below 0.75 at depth 15. From there on it stays between 0.718 and 0.754.
- Both stay well above the counts-only ceiling, which falls from 0.756 at depth 2 to 0.573 at depth 31.

**Where R6.h.1 fails: a deep stack held over a long distance.** The C1 strings run to 128 brackets, so the top of the stack can have been opened long before the memory position. The *distance back to the top* is the number of positions from the opening bracket on top of the stack to the memory position, at least 2. R6.h.1's top accuracy, median of three seeds:

| depth | distance 2 to 7 | 8 to 15 | 16 to 31 | 32 to 63 | 64 to 128 |
|---|---:|---:|---:|---:|---:|
| 1 to 2 | 1.000 | 0.995 | 0.984 | 0.980 | 0.976 |
| 3 to 4 | 0.999 | 0.985 | 0.953 | 0.880 | 0.836 |
| 5 to 8 | 0.999 | 0.966 | 0.879 | 0.816 | 0.782 |
| 9 to 16 | 0.997 | 0.944 | 0.838 | 0.765 | 0.728 |
| 17 to 31 | 0.987 | 0.910 | 0.802 | 0.751 | too few positions (43) |

- **Depth alone does not make R6.h.1 fail.** When the top was opened 2 to 7 positions back, it scores at least 0.967 at every depth up to 31, and at least 0.987 in every range of depths in the table above.
- **Distance alone does not either.** With a stack of one or two levels it scores at least 0.976 at every distance up to 128.
- **It fails when both are large.** At distances 32 to 63 it is below 0.90 from depths 3 to 4 on. At distances 8 to 15 it stays above 0.90 through depths 17 to 31.
- **It is the distance, not the position in the string.** A long distance can occur only late in a string, so the two go together. With the distance held at 2 to 7, R6.h.1 scores at least 0.984 in every depth range and every position range, from positions 1 to 32 to positions 97 to 128. Its fall along the string at a fixed depth, for example from 0.981 at positions 1 to 32 to 0.788 at positions 97 to 128 at depths 9 to 16, therefore comes from the longer distances late in the string.
- **The recovery at depths 25 to 31 comes from the strings.** A memory position at depth 31 follows a stack of 32, which strings of at most 128 brackets reach only by nesting almost all the way. The share of memory positions with a distance of 2 to 7 is 0.34 to 0.38 at depths 7 to 18. It is 0.48 at depth 26, 0.80 at depth 29 and 1.00 at depth 31. The median distance falls from 16 to 18 at depths 7 to 17 to 2 at depth 31. R6.h.1 holds short distances at every depth, so its accuracy rises as they take over.
- **On the Gen 1 deep test the same models hold.** Its strings are at most 64 brackets long. R6.h.1 trained on the C1 strings scores 0.968 to 0.999 in every depth range there, and 0.994 at depths 10 to 12, where on the C1 test it scores about 0.88. Its failure depth as defined in §2.1, which pools all distances at a depth, is therefore set by how far back the test strings put the top, not by the model alone.

**The single-channel SARF-faithful SPLM fails with depth and with position.** Its top accuracy by depth and distance:

| depth | distance 2 to 7 | 8 to 15 | 16 to 31 | 32 to 63 | 64 to 128 |
|---|---:|---:|---:|---:|---:|
| 1 to 2 | 0.989 | 0.990 | 0.985 | 0.975 | 0.966 |
| 3 to 4 | 0.954 | 0.941 | 0.914 | 0.877 | 0.829 |
| 5 to 8 | 0.894 | 0.854 | 0.841 | 0.817 | 0.791 |
| 9 to 16 | 0.836 | 0.798 | 0.766 | 0.745 | 0.745 |
| 17 to 31 | 0.777 | 0.755 | 0.719 | 0.703 | too few positions (43) |

- **It falls with depth at every distance.** At distances 2 to 7 it falls from 0.989 at depths 1 to 2 to 0.777 at depths 17 to 31.
- **It also falls with position when the distance is held at 2 to 7.** From positions 1 to 32 to positions 97 to 128 it falls from 0.991 to 0.845 at depths 3 to 4, from 0.967 to 0.802 at depths 5 to 8, and from 0.892 to 0.778 at depths 9 to 16. This is what the shrinking share of §2.3 predicts: the weight of each earlier position in the one context channel falls as $1/(t+1)$. WF1 looked for it in stage A on strings of 64 brackets and found it at depths 5 to 6 but not at depths 7 to 9. On strings of up to 128 brackets it shows at every depth from 3 to 16.

The two failures therefore differ in kind. R6.h.1 fails only when the stack is deep and its top far back. The single-channel SARF-faithful SPLM fails with depth even when the top is near, and with position even when both depth and distance are fixed.

**The references.** The transformer scores at least 0.996 in every cell of depth and distance. The LSTM scores 1.000 at distances 2 to 7 everywhere. It loses accuracy only where R6.h.1 loses most, down to 0.929 at depths 17 to 31 and distances 32 to 63. The LSTM is itself a recursion of fixed size, a v0 simulator by the same definition as the SPLMs ([Gen 1 note, §2.8](The_Dyck_Test_of_the_Gen1_SPLM.md#28-the-baselines)). It scores at least 0.975 at every depth up to 31 on strings of up to 128 brackets, so a model of this class and size can hold such a stack. The shortfall of the SPLMs lies in how their recursion is built and trained, not in the class.

**Against the analytical estimate.**

- **R6.h.1.** The estimate of 14.8 misses (WC4). It is computed from the width, the 8 integration steps, the damping and the resolution (§2.2), and it has no term for the distance back to the top. The measured failure depends on that distance. R6.h.1 does not fail by depth 31 when the top is 2 to 7 positions back, and it fails from depths 3 to 4 when the top is 32 to 63 back. No single failure depth describes it.
- **The single-channel SARF-faithful SPLM.** WC5 hits: it fails at depth 4, inside the band 2.0 to 4.5. In stage B the same model, at the same learning rate and a similar damping (median 1.54), held through depth 9 on the Gen 1 deep test (§6.2). The model trained here also holds further on the Gen 1 deep test than on the C1 test: it first falls below 0.90 in the range 7 to 9 (0.888). The hit therefore depends on the test strings, and with stage B it does not show that the estimate predicts this model's failure from its damping.

**What this means for stage C2.** The failure depth of §2.1 pools all distances, so it changes with the test strings. A width sweep scored by it alone would mix the width with the distances in the strings. C2 therefore scores the failure depth separately at short and at long distances (§7.2).

### 6.4 Stage C2 (done 2026-12-18)

The full results are in [The_Width_Sweep_on_Dyck.md](The_Width_Sweep_on_Dyck.md), with figure 4. The design and the calls are in §7.2. Output in `results_c2/score_output.txt`. The values seed by seed, and by depth and distance, are in `results_c2/by_seed_output.txt`, from `c2_by_seed.py`, an analysis added after the results.

| call | measured | outcome |
|---|---|---|
| WC6 | R6.h.1 at width 8 fails at distances 8 to 15 at depth 20 (width 64: 25) | miss (called: by depth 12) |
| WC7 | at distances 16 to 31 at depth 3 (width 64: 6) | hit |
| WC8 | at distances 2 to 7 no failure up to depth 31; lowest 0.971 | hit |
| WC9 | the LSTM at width 8: lowest 0.814 | hit |
| WC10 | the transformer holds at R6.h.1's failure depth at widths 8 and 32; at width 16 R6.h.1 does not fail pooled (lowest 0.926) | miss |

- **R6.h.1's long-distance accuracy does not follow its memory.** Widths 64 and 32 agree within 0.015 in 21 of 24 cells of depth and distance. Width 8 loses up to 0.08 at distances of 16 and more. Width 16 is the best width, for two of three seeds, and in test loss as well.
- **The LSTM, with the same memory of $4d$ numbers, gains steadily with width.** At depths 9 to 16 and distances 32 to 63 it scores 0.651, 0.764, 0.896 and 0.977 at widths 8 to 64. At widths 8 and 16 it fails in the same cells as R6.h.1, by more. At widths 32 and 64 it holds where R6.h.1 fails.
- **The transformer scores at least 0.978 wherever R6.h.1 fails,** at every width, so F1's first prediction holds cell by cell. This reading by cell was made after the results.
- **The single-channel SARF-faithful SPLM does not move with width.** Its failure depths are 4, 6, 7 and 4 at widths 8 to 64, and it learns a larger damping at smaller widths (about 3.0 at width 8).
- **The estimate stays refuted.** It is two to two and a half times the measured failure depth at widths 8, 32 and 64. Its level shape fits only from width 64 to width 32.

## 7. Stage C: deeper training, then width

Stage A showed that a failure depth can be read only inside the trained depth, because every model, the transformer included, fails just beyond it. The author agreed on 2026-12-16 to change stage C accordingly. Stage C1 trains the models on strings nested up to 32 deep. Stage C2, the width sweep, follows B and C1 and uses the same deeper training.

### 7.1 Stage C1: training on strings nested up to 32 deep

**The questions.**

- Where does R6.h.1 with its context trained fail when its training covers the depths to be measured, and does that depth match its estimate of 14.8?
- Does the single-channel SARF-faithful SPLM with its context trained still fail near its estimate, about 4.7?
- Do a transformer and an LSTM of the same size still hold at the depth where R6.h.1 fails? That is the first prediction of F1.

**Strings** (`c1_data.py`). Each string is drawn in three steps:

- a maximum depth $D$, uniformly from 2 to 32;
- a length, uniformly from the even numbers between the larger of 8 and $2D$ and 128 brackets;
- a bracket shape, uniformly from all shapes of that length whose deepest nesting is exactly $D$, with the type of every opening bracket drawn uniformly and independently.

Strings never nested deeper than 1 are left out, because they have no memory position. The splits:

- **training:** 50,000 strings, 81 brackets long on average, with between 1,843 (depth 31) and 194,954 (depth 1) memory positions at each depth;
- **validation:** 2,000 strings;
- **test:** 200 strings for each $D$ from 2 to 32, 6,200 in all, with at least 234 memory positions at every depth from 1 to 31;
- **the Gen 1 deep test**, evaluated as well, to compare the models trained here with those of stages A and B.

Every test position lies inside the trained depth, so no position follows an excursion beyond training.

**Arms** (`c1_arms.py`). `r6h1g` and `sarfg` are scored; `gpt` and `lstm` are the references. All four are built by the Gen 1 code with two constants changed to follow the string length:

- 130 learned positions instead of 66;
- R6.h.1's longest horizon 128 instead of 64. The Gen 1 test set it to the longest string, and this keeps that rule. Its four moving averages start at horizons 1, 5, 25 and 128.

The width (64), the 8 integration steps, the damping, the mass and the widths of the potentials are unchanged. The parameter counts are 107,655 for R6.h.1, 107,843 for the single-channel SARF-faithful SPLM, 108,864 for the transformer and 100,679 for the LSTM.

**Training** (`train_c1.py`, `queue_c1.py`). The Gen 1 training script runs unchanged: batches of 64 strings, AdamW with weight decay 0.01, 200 warm-up steps and cosine decay to 0.1 of the peak rate, gradient clipping at 1.0, 4,000 steps, three seeds. Each arm's learning rate is chosen from 1e-3, 3e-3 and 1e-2 on 1,000-step runs at seed 0, by the lowest validation loss. The grid sits one step above the Gen 1 grid, because every Gen 1 arm chose the top rate of its grid.

**Learning rates chosen** (selection runs 2026-12-17, `results_c1/chosen_lr.json`). Validation loss after 1,000 steps at seed 0:

| arm | 1e-3 | 3e-3 | 1e-2 | 3e-2 | kept |
|---|---:|---:|---:|---:|---:|
| R6.h.1, context trained | 1.083 | 1.061 | 1.052 | not run | 1e-2 |
| Single-channel SARF-faithful SPLM, context trained | 1.316 | 1.232 | 1.112 | 1.161 | 1e-2 |
| transformer | 1.063 | 0.983 | 0.960 | not run | 1e-2 |
| LSTM | 1.034 | 0.994 | 0.965 | not run | 1e-2 |

- **The selection run of R6.h.1 at 1e-3 failed at its start.** The parallel runs all rewrite one small file of token frequencies, and this run read it while another run was rewriting it. A half-written file stops a run rather than giving it wrong values. The file is the same for every run, and the one the other runs read equals a fresh computation. The writer now writes a private copy and then swaps it in (`write_logfreq` in `dyck_gen1/arms.py`). The repeated run reached 1.083, above the 1.052 of 1e-2, so the choice stands.
- **Every arm again keeps the top rate of its grid.** For the single-channel SARF-faithful SPLM, the step from 3e-3 to 1e-2 still lowers the loss by 0.12. For the other arms it lowers it by 0.009 to 0.029. The single-channel SARF-faithful SPLM's best rate might therefore have lain above 1e-2, and stage B showed that this model's failure depth moves with the learning rate (§6.2). A selection run at 3e-2 settles it: its loss, 1.161, is above the 1.112 of 1e-2, so 1e-2 is the best of the four rates for this model and no main run changes (`queue_c1_extra.py`).

**Scoring** (`score_c1.py`). The top accuracy at every depth from 1 to 31 on the C1 test, as the median of the three seeds, and from it the failure depth and the halfway depth of §2.1. R6.h.1's estimate is 14.8 (damping fixed at 0.30). The single-channel SARF-faithful SPLM's estimate is computed from the damping it ends with, the median over seeds: 4.7 if it ends near 0.98, as in the Gen 1 runs. At rate 1e-2 in stage B it ended near 1.54, which gives 3.0 (§6.2).

**Checks** (`checks_c1.py`, run 2026-12-16, all pass; output in `results_c1/checks_output.txt`):

- **K1 the strings:** every string of every split is valid, its length even and in the drawn range, and its deepest nesting the depth it was drawn for.
- **K2 the constants:** 130 learned positions in every arm that has them; R6.h.1's decays start at 0, 0.802, 0.961 and 0.992.
- **K3 causality** at full length, 129 inputs, for all four arms, in training and evaluation mode (largest change 0).
- **K4 the training path between positions** is nonzero for both SPLM arms.
- A 10-step training run of R6.h.1 and of the transformer went through the training script and its evaluation.

**Cost.** Under the load of stage B, a training step costs 3.3 s for R6.h.1, 2.4 s for the single-channel SARF-faithful SPLM, 0.25 s for the transformer and 0.12 s for the LSTM. The selection then takes about 2 hours and the main runs about 8, four jobs at a time at about 2.5 GB each. The queue waits until stage B has finished, so that only one heavy job runs at a time.

**Calls, confirmed by the author on 2026-12-16 before any C1 run.** Scored in §6.3: WC1, WC2, WC3 and WC5 hit, WC4 misses. A depth fails when the median top accuracy there is below 0.90; a reference holds when it scores at least 0.95.

| call | prediction | probability |
|---|---|---:|
| WC1 | The LSTM holds at least 0.95 at every depth from 1 to 31 | 0.55 |
| WC2 | The transformer holds at least 0.95 at every depth from 1 to 31 | 0.45 |
| WC3 | R6.h.1, context trained, falls below 0.90 at some depth from 1 to 31 | 0.65 |
| WC4 | R6.h.1's failure depth lies within a factor of 1.5 of its estimate: between 9.9 and 22.2 | 0.40 |
| WC5 | The SARF-faithful SPLM's failure depth lies within a factor of 1.5 of its estimate, computed from the damping it ends with (between 3.1 and 7.0 if it ends near 0.98) | 0.55 |

How to read the outcomes:

- **F1's first prediction** is read at R6.h.1's failure depth. It holds at width 64 if a reference of the same size still scores at least 0.95 there. If neither reference does, the failure is shared with the baselines and says nothing about the class.
- **WC4 and WC5 both hit,** together with WF4 and WF5 of stage B: the estimate predicts where both models fail from their damping alone.
- **WC3 misses,** so R6.h.1 holds through depth 31: the estimate is refuted for R6.h.1, and at width 64 the limit of the class for Dyck-2 lies deeper than 31. Stage C2 then narrows the width to find it.

Stage B settled part of this before C1 was scored: WF5 missed (§6.2), so the second reading above could not occur in full. C1 then found R6.h.1 failing at depth 7, below its band, and failing only when a deep stack is held over a long distance (§6.3).

### 7.2 Stage C2: the width sweep (calls confirmed 2026-12-17)

**The question.** Does the depth at which R6.h.1 fails shrink with its width, as a limit of memory would, or stay nearly level, as the estimate of §2.2 says? Stage C1 found that R6.h.1 fails only when a deep stack is held over a long distance (§6.3). A stack has to be stored only in that case. When the top was opened a few positions back, the model can read it from the recent tokens. C2 therefore measures the failure depth separately for each range of the distance back to the top.

**The two analyses predict different shapes.**

- **The estimate** has no term for the distance, and it barely changes with width. At damping 0.30 it gives 11.9, 13.4, 14.3 and 14.8 for widths 8, 16, 32 and 64: from width 64 to width 8 it falls by a factor of 0.80.
- **The information budget** of §2.2, taken literally, grows linearly with width. At damping 0.30 it is $3.18 \cdot d$ bits for width $d$: 25, 51, 102 and 204 bits. At one bit per level of a two-type stack, it caps the stack a model can hold at 25 levels at width 8. That cap falls inside the tested depths only at width 8.

**Widths.** 8, 16 and 32, trained and scored as in C1 on the same strings. Width 64 is C1 itself.

**What changes with the width.** Only the width $d$ of the state, and with it the four context channels, which carry $4d$ numbers between positions at each integration step. The hidden width of the potential stays at 192, so the potential's capacity is the same at every width, and the sweep varies the memory alone. The references are sized by the same memory:

| arm | how the width enters | parameters at widths 8, 16, 32 and 64 |
|---|---|---|
| R6.h.1, context trained | the width of the state and of each of the four channels; horizons 1, 5, 25 and 128 at initialisation; the potential's hidden width stays 192 | 46,223; 54,999; 72,551; 107,655 |
| LSTM | the embedding has the width, and the units number twice the width, so its state between positions holds four times the width in numbers, as many as R6.h.1's channels | 1,839; 6,743; 25,767; 100,679 |
| transformer | the width of the model; 2 blocks, 4 heads (2 at width 8, to keep 4 numbers per head) | 2,856; 8,784; 29,856; 108,864 |

At the smaller widths R6.h.1 has many more parameters than the references. That favours R6.h.1 in every comparison with them: a reference that still holds is the stronger result for F1.

**The single-channel SARF-faithful SPLM is reported without calls.** Its failure depth moves with its learning rate (§6.2), and C1 found it failing with depth and with position even at short distances (§6.3), so its width sweep mixes those effects and carries no call. It is trained at the same widths after the arms the calls are about, with its one context channel of width $d$ and its potential's hidden width kept at 256: 71,499, 76,691, 87,075 and 107,843 parameters at widths 8, 16, 32 and 64.

**Training.** As in C1: the C1 strings, 4,000 steps, three seeds, the learning rate chosen per arm and width from 1e-3, 3e-3 and 1e-2 on 1,000-step runs at seed 0. If 1e-2 wins, 3e-2 is tried as well and kept if its loss is lower.

**Scoring.** On the C1 test, at every depth from 1 to 31, the median top accuracy of the three seeds:

- pooled over all distances, as in C1, which gives the failure depth of §2.1;
- separately in the distance ranges 2 to 7, 8 to 15 and 16 to 31, each with its own failure depth: the first depth with at least 100 memory positions in that range at which the median is below 0.90.

At width 64 these failure depths are 7 pooled and, by distance, none, 25 and 6 (C1; the split by distance is from `c1_by_distance.py`, an analysis added after the C1 results).

**Calls, confirmed by the author on 2026-12-17 before any C2 run.** Scored in §6.4: WC7, WC8 and WC9 hit, WC6 and WC10 miss. A depth fails when the median top accuracy there is below 0.90; a reference holds when it scores at least 0.95.

| call | prediction | probability |
|---|---|---:|
| WC6 | R6.h.1 at width 8 fails at distances 8 to 15 by depth 12, at most half its failure depth at width 64 (25) | 0.60 |
| WC7 | R6.h.1 at width 8 fails at distances 16 to 31 by depth 3, at most half its failure depth at width 64 (6) | 0.50 |
| WC8 | R6.h.1 at width 8 holds at least 0.90 at distances 2 to 7 at every depth up to 31 | 0.50 |
| WC9 | The LSTM at width 8 (16 units) falls below 0.95 at some depth from 1 to 31 | 0.60 |
| WC10 | At each of the widths 8, 16 and 32, at R6.h.1's pooled failure depth, the transformer or the LSTM of that width holds; a width at which R6.h.1 does not fail counts against the call | 0.45 |

How to read the outcomes:

- **WC6 and WC7 both hit:** the depth at which R6.h.1 fails over a distance shrinks with its memory, at least by half from width 64 to width 8, where the estimate allows a factor of 0.80. The estimate's level shape is refuted, and a limit of memory is the reading that remains.
- **Both miss:** at these widths the memory is not what limits R6.h.1. The candidates left are the shape of the channels and the precision with which a stack can be read back from a moving average.
- **WC8 with WC6 and WC7:** a narrow model still reads a recent top but loses what it must hold, which separates reading from storing.
- **WC9:** a construction for the LSTM needs about one unit per level of a two-type stack (Hewitt et al. 2020, [Gen 1 note, §2.8](The_Dyck_Test_of_the_Gen1_SPLM.md#28-the-baselines)): 32 units for depth 32, against 16 at width 8.
- **WC10** extends F1's first prediction to the smaller widths. Where it misses, the failure there is shared with a baseline of the same memory and says nothing about the SPLM's mechanism.

The estimate itself predicts misses for WC6 and WC7. Widths 16 and 32 give the shape of the dependence and are reported without calls.

**Checks** (`checks_c2.py`, run 2026-12-17, all pass; output in `results_c2/checks_output.txt`):

- **K1 width 64 is C1:** at width 64 every arm has exactly the parameters and initial values of its C1 arm at the same seed.
- **K2 the widths:** at widths 8, 16 and 32, R6.h.1's potential reads 40, 80 and 160 numbers into its hidden width of 192, with the decays of C1 at initialisation (0, 0.802, 0.961 and 0.992); the LSTM has 16, 32 and 64 units; the transformer keeps at least 4 numbers per head.
- **K3 causality** at full length, 129 inputs, for every arm at every width, in training and evaluation mode (largest change 0).
- **K4 the training path between positions** is nonzero for both SPLMs at every width.
- A 10-step training run of R6.h.1 and of the transformer at width 8 went through the training script and its evaluation.

**Code.** `c2_arms.py` (the arms at a width), `train_c2.py` (the Gen 1 training script with the C2 arms), `checks_c2.py`, `queue_c2.py` and `score_c2.py` (the calls, and every failure depth by distance at each width, width 64 read from C1). Results in `dyck_where_fail/results_c2/`, one folder per width.

**Cost.** Timed by the checks, a training step of R6.h.1 costs 0.9 s at width 8, 1.0 s at 16 and 1.3 s at 32, and of the single-channel SARF-faithful SPLM 0.9 to 1.0 s. Under the load of four jobs C1 ran 1.8 times slower. The arms the calls are about take about 28 hours of CPU, and the single-channel SARF-faithful SPLM about 23 more. Four jobs at a time at about 2.5 GB each, that is about 7 to 8 hours for the calls and 13 to 14 hours in all.

## 8. Files

- Code: [`notebooks/conservative_arch/dyck_where_fail/`](../../notebooks/conservative_arch/dyck_where_fail/), listed in §4.5.
- Results: `dyck_where_fail/results/`: `checks_output.txt`; `stage_a.json`, `stage_a_output.txt`, `stage_a_split.json` and `stage_a_split_output.txt` (stage A); `select/`, `main/`, `chosen_lr.json`, `queue.log`, `stage_b.json`, `stage_b_output.txt`, `stage_b_split.json` and `stage_b_split_output.txt` (stage B; the last two from `stage_b_split.py`).
- Stage C1: code `c1_data.py`, `c1_arms.py`, `train_c1.py`, `checks_c1.py`, `queue_c1.py`, `queue_c1_extra.py` (the selection runs at 3e-2 and the repeated run of §7.1), `score_c1.py` (the calls), `c1_by_distance.py` (the split by distance and by position in §6.3, an analysis added after the results); results in `dyck_where_fail/results_c1/` (`data.npz`, `checks_output.txt`, `select/`, `main/`, `chosen_lr.json`, `queue.log`, `queue_extra.log`, `score.json`, `score_output.txt`, `by_distance.json`, `by_distance_output.txt`).
- Stage C2: code `c2_arms.py`, `train_c2.py`, `checks_c2.py`, `queue_c2.py`, `score_c2.py` (the calls) and `c2_by_seed.py` (the values seed by seed and by depth and distance, an analysis added after the results); results in `dyck_where_fail/results_c2/` (`checks_output.txt`, `chosen_lr.json`, `queue.log`, `w8/`, `w16/` and `w32/` with `select/`, `main/` and `logs/`, `score.json`, `score_output.txt`, `by_seed.json`, `by_seed_output.txt`); written up in [The_Width_Sweep_on_Dyck.md](The_Width_Sweep_on_Dyck.md).
- Figures 1, 2, 3 and 4: `companion_notes/figures/expressivity/where_fail_stage_a.png`, `where_fail_stage_b.png`, `where_fail_stage_c1.png` and `where_fail_stage_c2.png`, drawn by `companion_notes/figures/_make_where_fail_figs.py`.
- The Gen 1 test this builds on: [The_Dyck_Test_of_the_Gen1_SPLM.md](The_Dyck_Test_of_the_Gen1_SPLM.md), code in [`notebooks/conservative_arch/dyck_gen1/`](../../notebooks/conservative_arch/dyck_gen1/).
- The estimate: [../Expressivity_Bounds_For_v0_Simulator.md](../Expressivity_Bounds_For_v0_Simulator.md) §7.
