# The Writing Gradient: Four Tests of the Detached Context on the Trained Dyck Models

**What this is.** Four CPU tests on the models trained in the Gen 1 Dyck test ([The_Dyck_Test_of_the_Gen1_SPLM.md](The_Dyck_Test_of_the_Gen1_SPLM.md)). They follow up [How_a_Detached_Context_Starves_the_Gen1_SPLM.md](How_a_Detached_Context_Starves_the_Gen1_SPLM.md), which splits the exact training gradient of a Gen 1 SPLM into a *reading* term, which the detached context keeps, and a *writing* term, which it drops. The tests measure four things:

1. how much gradient the detached context throws away at the end of training;
2. how far back the exact gradient reaches, for each kind of context;
3. what the context holds, as built and with the context trained;
4. what happens when the missing gradient is switched on in the middle of training.

**Status 2026-12-16: all four tests done; five of the eleven calls hit (§7).** The writing term is large and systematic in every as-built arm, but a model trained with it ends with a term of the same size, so its size alone is not the verdict. Test 4 gives the verdict: from where as-built training ended, its own gradient has almost nothing left to give, while the exact gradient lowers the loss at once and keeps lowering it. In 1,000 steps it recovers about half the gap to the context-trained R6.h.1, and about a fifth for the SARF-faithful SPLM. The exact gradient reaches the whole string in every arm. With the context trained, R6.h.1's context holds the bracket below the top. Check WG0 passes on all 21 trained checkpoints (§1.2).

## Contents

- [1. Definitions](#1-definitions)
- [2. Test 1: how much gradient the detached context throws away](#2-test-1-how-much-gradient-the-detached-context-throws-away)
- [3. Test 2: how far back the gradient reaches](#3-test-2-how-far-back-the-gradient-reaches)
- [4. Test 3: what the context holds](#4-test-3-what-the-context-holds)
- [5. Test 4: switching the writing on in the middle of training](#5-test-4-switching-the-writing-on-in-the-middle-of-training)
- [6. Calls](#6-calls)
- [7. Results](#7-results)
- [8. What the outcomes would mean](#8-what-the-outcomes-would-mean)
- [9. Order, cost and files](#9-order-cost-and-files)

## 1. Definitions

### 1.1 The models

The tests use the models of the Dyck test's main runs: 4,000 steps at peak rate 3e-3, seeds 0, 1 and 2, saved in `dyck_gen1/results/main/`.

| group | arms |
| --- | --- |
| as built (context detached) | the original SPLM (the book's SPLM with fixed context), the SARF-faithful SPLM, R6.h.1, R6.e, R6.i |
| context trained | the SARF-faithful SPLM and R6.h.1, trained with the gradient through the context |
| baselines | the matched transformer, the LSTM |

The context-trained arms are separate models: same architecture and training, but trained with the gradient through the context from the start.

The three R6 arms are cells of the book's R6 ladder (§15), which replaces the single running mean of the SARF-faithful SPLM with a bank of $H = 4$ causal context channels. All three use LayerNorm after each step, a per-token mass set from log token frequency, and damping fixed at 0.30, with 8 steps at width 64.

- **R6.h.1:** four exponential moving averages of the states, with learnable decays. The decays start log-spaced, so the channels' horizons start at 1, 4, 16 and 64 tokens (decays 0, 0.75, 0.94 and 0.98). In the book the longest horizon is 100 tokens; here it is 64, the length of a Dyck string. It is the principled-initialisation counterpart of R6.h.0, whose decays are hand-picked.
- **R6.e:** four HiPPO-LegT channels, a Legendre-polynomial memory of the last 64 tokens, with a learnable step size.
- **R6.i:** four S4D channels, initialised from LegT, with a learnable diagonal complex state matrix, input matrix and step size.

### 1.2 The live twin

Every as-built model has a *live twin*: the same weights, the same forward pass, and the exact gradient. The twin builds its context from the live states and takes the force with respect to a copy of the state, so the force is still the partial derivative at fixed context (§2.3 of the detached-context note). Its forward pass is that of the as-built model, value for value; its gradient is the exact gradient of the same loss.

- **SARF-faithful SPLM:** the twin's step is that of the context-trained arm (`TrainedContextSARF`).
- **R6.h.1, R6.e and R6.i:** the three classes share one integration loop and differ only in their context module. The twin's step is that of the context-trained R6.h.1 (`TrainedContextMultiXi`), which calls each model's own context module.
- **Original SPLM:** the mean of the live embeddings, with the force taken with respect to a copy of the state.

**Check WG0** (before any measurement), on every trained checkpoint and on the weights at initialisation:

- **WG0a:** the as-built model and its twin give the same logits on 16 training strings, in training mode and in evaluation mode. The largest difference must be exactly 0.
- **WG0b:** the gradient of the loss at position $t$ with respect to the input embedding at any later position is exactly 0 in both models, so the twin stays causal. With respect to earlier positions it is exactly 0 in the as-built model and not 0 in the twin.
- **WG0c:** the twin's gradient is the exact gradient. In float64, along the direction of the writing term (where the two gradients differ by the whole of it), the central finite difference of the loss must agree with the twin at least 1,000 times more closely than with the as-built model.

On the weights at initialisation, all 15 as-built models pass. Along the writing direction the twin's error is below $3 \times 10^{-10}$, while the as-built model's error is the whole writing term: about $3 \times 10^{-6}$ for the original and SARF-faithful SPLMs, about $3 \times 10^{-4}$ for R6.h.1, and in between for R6.e and R6.i.

On the 21 trained checkpoints (the five as-built arms and the two trained-context arms, three seeds each), all pass (`results/wg/wg0_output.txt`). On the check strings the writing term has norm 0.14 to 2.2. The twin's finite-difference error is at most $9.2 \times 10^{-5}$, more than 20,000 times smaller than the as-built model's, and below $10^{-6}$ outside the S4D cell, whose kernel is computed in float32.

### 1.3 Reading, writing, and the two gradients

For one batch of strings and the training loss $\mathcal{L}$ on it:

- $g_{\text{det}}$ is the gradient of $\mathcal{L}$ with respect to all parameters, as the as-built model computes it. It is the *reading* term of §3.1 of the detached-context note.
- $g_{\text{ex}}$ is the same gradient computed by the live twin: the exact gradient.
- $w = g_{\text{ex}} - g_{\text{det}}$ is the *writing* term. It is how the parameters change what earlier positions hold, weighted by how much later losses care about their contexts.

At the end of as-built training, $g_{\text{det}}$ is the direction training follows, and $w$ is the part of the true loss's downhill direction that training ignores.

## 2. Test 1: how much gradient the detached context throws away

**Data.** 50 batches of 64 training strings, drawn with a fixed generator (seed 4242) independent of the training batches.

**Measurement.** On each as-built model, in training mode, for each batch $b$: $g_{\text{det}}$ and $g_{\text{ex}}$, and their difference $w_{b}$. Over the 50 batches, the means are written with a bar ($\bar{g}$, $\bar{w}$). The standard error of $\bar{w}$ is the norm of the vector of per-coordinate standard errors (the spread of $w_{b}$ over batches, divided by $\sqrt{50}$).

**Reported:** the norms of the three means, the cosine between the two gradients' means, and the writing share,

$$
\lVert \bar{w} \rVert, \qquad \lVert \bar{g}_{\text{det}} \rVert, \qquad \lVert \bar{g}_{\text{ex}} \rVert, \qquad \cos(\bar{g}_{\text{det}}, \bar{g}_{\text{ex}}), \qquad \frac{\lVert \bar{w} \rVert}{\lVert \bar{g}_{\text{ex}} \rVert},
$$

over all parameters and per parameter group: the potential, the embeddings, the positions, mass and damping, and the context kernel (the R6 decays and steps).

The context-trained arms are measured too, as a reference: how large the writing term is in a model trained with it. So are the weights at initialisation.

**Why the mean over batches.** At the end of training the gradient of a single batch is mostly noise. The mean over 50 batches estimates the systematic part, and the standard error says whether $\bar{w}$ is more than noise.

**Structural check, not a call.** For the original SPLM, $\bar{w}$ must be zero outside the embedding and position tables: its context is the mean of the embeddings, so the embeddings are all it writes.

**What it answers.** Whether as-built training stops where each position's own loss is satisfied, given what the others wrote, while the true loss still has a clear way down.

## 3. Test 2: how far back the gradient reaches

**Data.** 100 strings of the deep test (depth 5 to 12) and, in each, 8 memory positions $t$ drawn with a fixed generator.

**Measurement.** For each string and each chosen $t$, one backward pass gives the gradient of the loss at $t$ with respect to every input embedding $e_{s}$, $s \lt t$. The pass is taken on the live twin for the as-built models, and on the model itself for the others. The ratio

$$
r(t, s) = \frac{\lVert \partial \ell_{t} / \partial e_{s} \rVert}{\lVert \partial \ell_{t} / \partial e_{t-1} \rVert}
$$

compares the reach to input $s$ with the reach to the input just before $t$. The profile is the median of $r$ over strings and positions, in lag bins of $t - s$: 2 to 3, 4 to 7, 8 to 15, 16 to 31, 32 to 63. The **horizon** is the first bin whose median falls below 0.1, or "beyond 63" if none does.

The learned decays of R6.h.1's four moving averages are read from the checkpoints as well, as built and with the context trained.

**Why this profile.** For a live model the gradient *is* the true dependence (§5 of the detached-context note). So this one profile measures two things at once: how far the forward pass carries an input, and how far back the writing gradient can reach to teach that input what to carry. A moving average with decay $\alpha$ carries both as $\alpha$ to the power of the lag. So if training settles on fast decays, to copy the top by recency as §2.7 of the Dyck note describes, it also shortens the reach of the gradient that could teach long-range writing.

## 4. Test 3: what the context holds

**Data.** The memory positions of the deep test with depth at least 2. Strings 0 to 999 train the probes; strings 1,000 to 1,999 test them.

**Input.** The context the potential reads at the last integration step:

- for the SARF-faithful SPLM, the 64-dimensional causal mean;
- for R6.h.1, its four channels concatenated (256 dimensions).

**Targets:**

- (a) the type of the bracket on top of the stack;
- (b) the type of the bracket just below the top.

**Probe.** Logistic regression with L2 regularisation of strength 1, on standardised inputs. Reported: test accuracy for (a) and (b), and for (b) by the number of closed pairs between the bracket below the top and position $t$.

**Reference.** A context that holds only the bracket counts already gets about 0.7 on both targets. Given the counts, every order of the stack is equally likely, so the best guess for any one slot is the more frequent type, right with probability $\max(c_{0}, c_{1}) / d$ (§2.4 of the Dyck note). Averaged over the test positions this counts-only ceiling is 0.689, and at initialisation the probe sits on it. The probe is read against this ceiling, not against the majority type (0.50).

**Why the bracket below the top.** The next token needs only the top. The bracket below the top is needed only later, after the next closing bracket. Its type can sit in the context only if earlier positions wrote it there in a form that survives the closed pairs written after it. In the construction of §2.5 of the Dyck note, the closed pairs cancel. That writing is what the detached context never asks for.

## 5. Test 4: switching the writing on in the middle of training

**Start.** Each as-built SARF-faithful SPLM and R6.h.1 model, seeds 0, 1 and 2.

**Two continuations of 1,000 steps each:**

- **as built**, the control;
- **with the live twin**, so that training receives the exact gradient.

Both start from the same function, since the twin's forward pass is the as-built one.

**Training:**

- the same batches for both continuations (generator seed 100 plus the model's seed);
- a fresh AdamW (the checkpoints do not keep the optimiser state) with weight decay 0.01;
- 50 warm-up steps, then a constant rate of 3e-4, the rate at the end of the original schedule;
- gradient clipping at 1.0.

**Measured:** the change, over the 1,000 steps, in the validation loss (all 2,000 strings) and in the top accuracy on the deep test.

**What it answers.** Whether the missing gradient is usable from where as-built training ended, separately from where training started. Test 1 says how large the missing gradient is; test 4 says whether following it pays.

## 6. Calls

Proposed on 2026-12-16, before any measurement. "Median" is over the three seeds.

| id | call | probability |
| --- | --- | ---: |
| WS1 | for the as-built SARF-faithful SPLM and R6.h.1, the norm of the mean writing term is at least 5 times its standard error, in every seed | 85% |
| WS2 | for the as-built SARF-faithful SPLM, the mean writing term is at least as large as the mean gradient training follows (median) | 60% |
| WS3 | the writing share is larger for the as-built SARF-faithful SPLM than for the as-built R6.h.1 (median) | 55% |
| CH1 | the as-built R6.h.1's profile falls below 0.1 by the 8 to 15 bin (median) | 55% |
| CH2 | the as-built SARF-faithful SPLM's profile stays above 0.1 through the 32 to 63 bin (median) | 75% |
| CH3 | R6.h.1 trained with the context has a later horizon than as built, in at least 2 of 3 seeds | 50% |
| WW1 | for the SARF-faithful SPLM, the probe accuracy for the bracket below the top is at least 0.10 higher with the context trained than as built (median) | 55% |
| WW2 | the same for R6.h.1 | 50% |
| SW1 | for the SARF-faithful SPLM, continuing with the live twin lowers the validation loss more than continuing as built, in all 3 seeds | 75% |
| SW2 | for the SARF-faithful SPLM, continuing with the live twin raises the deep-test top accuracy by at least 0.03 more than continuing as built (median) | 45% |
| SW3 | for R6.h.1, as SW1 | 65% |

**Reasons for the probabilities:**

- **WS1:** the writing term has a definite sign wherever later positions could use what earlier ones hold. Noise alone would put it near its standard error.
- **WS2:** as-built training has run down the gradient it follows, and nothing has run down the writing term. But the cosine schedule ends at a tenth of the peak rate, not at zero, so the followed gradient need not be small.
- **WS3:** a uniform mean lets the writing term reach every earlier position; a moving average lets it reach only those within its decay.
- **CH1 and CH3:** the as-built R6 cells are expected to copy the top by recency (§2.7 of the Dyck note), which favours fast decays. Whether training the context keeps them slower is open.
- **CH2:** the uniform mean gives every earlier position the same weight, so it should keep far inputs in reach. The dynamics could still shrink them.
- **WW1 and WW2:** they need the context-trained arms to have learned writing that survives closed pairs. That is DY10 and DY11 of the Dyck test, which are themselves uncertain.
- **SW1 to SW3:** a usable downhill direction should lower the loss once followed. Accuracy needs more than 1,000 steps at a low rate to move far.

## 7. Results

Tests 1 to 3 ran on 2026-12-16 (16:15 to 16:47), after check WG0 had passed on every trained checkpoint (§1.2), and test 4 from 16:47 to 18:37. The numbers are from `results/wg/summary.txt`, `results/switch/summary.txt` and the per-model files beside them.

**Calls:** five of eleven hit (WS2, CH2, WW2, SW1, SW3).

| call | result | measured |
| --- | --- | --- |
| WS1 | miss | mean writing term over its standard error: SARF-faithful SPLM 6.6, 4.8, 18.4; R6.h.1 7.6, 4.6, 7.9 (two seeds below 5) |
| WS2 | hit | SARF-faithful SPLM: writing term over the gradient followed 1.01, 1.71, 1.58 (median 1.58) |
| WS3 | miss | writing share: SARF-faithful SPLM 0.76, R6.h.1 0.96 (medians) |
| CH1 | miss | R6.h.1's profile at lags 8 to 15 is 0.37 (median); no bin falls below 0.1 |
| CH2 | hit | the SARF-faithful SPLM's profile at lags 32 to 63 is 0.68 (median) |
| CH3 | miss | every R6.h.1 horizon, as built and with the context trained, is "beyond 63": no seed has a later horizon |
| WW1 | miss | bracket below the top, SARF-faithful SPLM: 0.686 with the context trained, 0.674 as built (+0.012) |
| WW2 | hit | the same for R6.h.1: 0.829 against 0.698 (+0.131) |
| SW1 | hit | SARF-faithful SPLM, change in validation loss, live twin against as built: −0.0114 against −0.0019, −0.0064 against −0.0012, −0.0116 against −0.0049 |
| SW2 | miss | SARF-faithful SPLM, deep-test top accuracy gained with the live twin beyond the control: 0.024, 0.030, 0.036 (median 0.0297, short of 0.03 by 0.0003) |
| SW3 | hit | R6.h.1, as SW1: −0.0392 against −0.0061, −0.0400 against −0.0060, −0.0543 against +0.0169 |

![Tests 1 to 3 on the trained Gen 1 Dyck models](../figures/expressivity/writing_gradient_tests_1_3.png)

*Figure 1. Left, test 1: the norm of the mean writing term over that of the mean gradient training follows, one dot per seed, on a log scale; hollow dots are the same models at initialisation. Middle, test 2: the median reach ratio of §3 by lag bin, median over seeds, with the spread over seeds as a band. Right, test 3: probe accuracy for the bracket below the top, by the number of closed pairs between it and the scored position, with the counts-only ceiling on the same positions. Drawn by `companion_notes/figures/_make_writing_gradient_figs.py`.*

### 7.1 Test 1: the writing term is as large as the gradient followed, or larger

Over all parameters, mean over the 50 batches, trained models:

| arm | writing term over gradient followed, per seed | writing share, median | mean over standard error, per seed |
| --- | --- | ---: | --- |
| SPLM (original) | 0.91, 0.69, 1.01 | 0.66 | 3.5, 3.3, 8.0 |
| SARF-faithful SPLM | 1.01, 1.71, 1.58 | 0.76 | 6.6, 4.8, 18.4 |
| R6.h.1 (K-EMA) | 4.50, 3.82, 4.76 | 0.96 | 7.6, 4.6, 7.9 |
| R6.e (LegT) | 2.28, 1.97, 1.97 | 0.76 | 5.9, 5.9, 6.4 |
| R6.i (S4D) | 1.57, 3.18, 2.91 | 0.84 | 3.3, 19.5, 9.0 |
| SARF-faithful SPLM, context trained (reference) | 1.93, 2.05, 1.11 | 0.88 | 13.6, 20.9, 5.8 |
| R6.h.1, context trained (reference) | 13.67, 11.65, 2.62 | 0.99 | 22.2, 18.8, 2.7 |

- **At initialisation the writing term is negligible:** between $2 \times 10^{-5}$ and $1.5 \times 10^{-4}$ of the gradient followed, in every arm. After training it is 0.7 to 4.8 times that gradient in the as-built models. The cosine between the gradient followed and the exact gradient is 0.29 to 0.82.
- **It is systematic, but not in every seed by the margin called.** The mean writing term is 3.3 to 19.5 times its standard error. WS1 misses on two seeds, at 4.8 and 4.6 against the threshold of 5.
- **R6.h.1 leaves the most:** its writing term is about 4 times the gradient it follows (WS3 misses). The reason given for WS3, that a moving average limits how far back the writing term reaches, does not hold here: test 2 shows that R6.h.1's slowest channel reaches past the whole string.
- **By parameter group** (median writing share), the writing term dominates in the embeddings (0.78 to 0.97) and the positions (0.94 to 0.99). In the R6 cells' context kernels it is 0.33 (R6.e) to 0.70 (R6.h.1). In mass and damping it exceeds 1 for the SARF-faithful SPLM (2.3) and R6.e (2.1): there the two terms point in nearly opposite directions, and the exact gradient is smaller than either.
- **The structural check passes.** In the original SPLM the writing term is exactly 0 outside the embedding and position tables, and 0.12 to 0.22 inside them (largest entry).

**What the size does not show.** The two context-trained arms, trained with the exact gradient, also end with a writing term larger than their reading term: 1.1 to 13.7 times. Their mean exact gradient, 0.21 to 3.26, is no smaller than the as-built arms' 0.22 to 1.66. At the end of a schedule that stops at a tenth of the peak rate, a mean gradient of this size is ordinary, even for a model trained on the exact loss. So test 1 shows that the dropped term is real, systematic and large. It does not by itself show that as-built training stopped far from where training on the exact loss would have gone. Test 4 asks that directly.

### 7.2 Test 2: the exact gradient reaches the whole string in every arm

Median over seeds of the median ratio $r(t, s)$, by lag bin:

| arm | lag 2–3 | lag 4–7 | lag 8–15 | lag 16–31 | lag 32–63 | horizon |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SPLM (original) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | beyond 63 |
| SARF-faithful SPLM | 0.972 | 0.914 | 0.827 | 0.724 | 0.679 | beyond 63 |
| R6.h.1 (K-EMA) | 0.734 | 0.500 | 0.368 | 0.297 | 0.279 | beyond 63 |
| R6.e (LegT) | 0.886 | 0.732 | 0.586 | 0.468 | 0.445 | beyond 63 |
| R6.i (S4D) | 0.827 | 0.620 | 0.455 | 0.359 | 0.319 | beyond 63 |
| SARF-faithful SPLM, context trained | 0.959 | 0.903 | 0.830 | 0.743 | 0.786 | beyond 63 |
| R6.h.1, context trained | 0.804 | 0.585 | 0.406 | 0.278 | 0.218 | beyond 63 |

- **The original SPLM's ratio is exactly 1 at every lag.** Every earlier input reaches position $t$ only through the uniform mean of the embeddings, with the same weight, which also checks the measurement. In every model the gradient into positions after $t$ is exactly 0.
- **No profile falls below 0.1**, so every horizon is "beyond 63". CH1 misses. CH3 misses for the same reason: the profile never reaches the threshold, so the horizons tie at the cap. CH2 hits.
- **One seed of the SARF-faithful SPLM (seed 2) reaches further back than near:** its ratio grows with lag, to 1.70 at lags 32 to 63.

**R6.h.1 does not shorten its own reach.** Its decays start log-spaced, with horizons of 1, 4, 16 and 64 tokens (horizon $1/(1-\alpha)$). Training moves them as follows:

| R6.h.1 | channel 1 | channel 2 | channel 3 | channel 4 |
| --- | --- | --- | --- | --- |
| at initialisation | 1 | 4 | 16 | 64 |
| trained as built | 1 | 2.5 to 2.7 | 20 to 23 | 106 to 136 |
| trained with the context | 1 | 2.7 to 3.0 | 14 to 16 | 77 to 88 |

As built, training makes the fast channel faster, which suits copying the top from the latest positions (§2.7 of the Dyck note). It also makes the slowest channel slower, so the gradient's reach grows. With the context trained, the two slow channels end *faster* than as built. "A moving-average context closes its own door" (§8) is therefore not what happens: as built, the door stays open through the slowest channel.

### 7.3 Test 3: with the context trained, R6.h.1's context holds the bracket below the top

Probe test accuracy, median over seeds (counts-only ceiling 0.689 on these positions):

| arm | top | bracket below the top |
| --- | ---: | ---: |
| SARF-faithful SPLM | 0.721 | 0.674 |
| SARF-faithful SPLM, context trained | 0.807 | 0.686 |
| R6.h.1 (K-EMA) | 0.820 | 0.698 |
| R6.h.1, context trained | 0.979 | 0.829 |

By the number of closed pairs between the bracket below the top and $t$ (the pair closed at $t$ included), R6.h.1 with the context trained reads the bracket below the top as follows:

| closed pairs | 1 | 2 | 3–4 | 5–8 | 9–64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| accuracy | 0.916 | 0.901 | 0.864 | 0.805 | 0.734 |
| counts-only ceiling | 0.684 | 0.683 | 0.686 | 0.687 | 0.701 |

As built, R6.h.1 reads it at 0.747 after one closed pair and 0.663 after 9 or more, which is below the ceiling.

- **WW2 hits.** With the context trained, earlier positions write the bracket below the top in a form R6.h.1's later context keeps. The probe reads it at 0.83, against 0.70 as built and 0.69 for the counts. It fades as closed pairs pile up after it, as a moving average predicts: the bracket's own entry decays with distance, and each closed pair leaves a small residue (§2.5 of the Dyck note).
- **WW1 misses.** The SARF-faithful SPLM's last-step mean holds the top better with the context trained (0.81 against 0.72), but the bracket below the top stays at the counts-only ceiling. For the bracket below the top both arms sit at the ceiling: medians 0.674 and 0.686 against 0.689, no seed above 0.693.

**A limitation of the probe, seen only now.** A single linear probe fitted across all depths reads a slot only if the context stores it in directions that do not change with the depth. The construction of §2.5 of the Dyck note stores slot $d$ along its own directions, so the slot below the top moves with the depth. A fixed linear readout cannot read it exactly: at depths 2 and 3 alone, it would have to weigh slot 1 more than slot 2, and slot 2 more than slot 1. So WW1's miss shows that the trained-context SARF-faithful SPLM does not hold the bracket below the top in a form that is the same at every depth. It does not rule out a form indexed by depth. One probe per depth would close that gap; it has not been run. R6.h.1's channels weigh recent positions more, which gives a form that changes less with depth, and this may be why one probe reads it.

### 7.4 Test 4: the dropped gradient is usable from where as-built training ended

Both continuations of each model start from exactly the same validation loss (difference 0 in all six pairs), which checks once more that the twin's forward pass is the as-built one. Change over the 1,000 steps, validation loss on all 2,000 strings and top accuracy on the deep test:

| arm | seed | validation loss, as built | validation loss, live twin | deep-test accuracy, as built | deep-test accuracy, live twin |
| --- | ---: | ---: | ---: | ---: | ---: |
| SARF-faithful SPLM | 0 | −0.0019 | −0.0114 | +0.003 | +0.027 |
| SARF-faithful SPLM | 1 | −0.0012 | −0.0064 | +0.003 | +0.032 |
| SARF-faithful SPLM | 2 | −0.0049 | −0.0116 | +0.025 | +0.061 |
| R6.h.1 | 0 | −0.0061 | −0.0392 | +0.010 | +0.064 |
| R6.h.1 | 1 | −0.0060 | −0.0400 | +0.003 | +0.074 |
| R6.h.1 | 2 | +0.0169 | −0.0543 | −0.030 | +0.087 |

![Test 4: the validation loss after switching the writing gradient on](../figures/expressivity/writing_gradient_test_4.png)

*Figure 2. Change in validation loss on the first 500 validation strings over the 1,000 steps of test 4, one line per seed. Solid lines in the arm's colour: continued with the live twin; dashed grey lines: continued as built. The dotted line is the median context-trained model of the Dyck test, measured from the median as-built model on the same strings. Drawn by `companion_notes/figures/_make_writing_gradient_figs.py`.*

- **SW1 and SW3 hit.** In every seed of both arms, the exact gradient lowers the validation loss more than the as-built one: by 0.005 to 0.010 more for the SARF-faithful SPLM, and by 0.033 to 0.071 more for R6.h.1.
- **SW2 misses by 0.0003.** For the SARF-faithful SPLM, the live twin raises the deep-test top accuracy by 0.024, 0.030 and 0.036 more than the control, and the median, 0.0297, falls just short of 0.03. For R6.h.1, which no call covers, the margin is 0.054 to 0.117. The typical test moves the same way: top accuracy +0.031 to +0.090 with the live twin, −0.031 to +0.020 as built.
- **The control barely moves.** Continued as built, the validation loss falls by only 0.001 to 0.006 in five of the six runs. In R6.h.1 seed 2 it rises, by 0.017, and the deep-test accuracy falls by 0.030. The as-built gradient is not the gradient of the loss being measured, so a step down it need not lower that loss.
- **The live twin gains more than the original training did at its end.** On the first 500 validation strings, the original training gained 0.005 to 0.007 (SARF-faithful SPLM) and 0.002 to 0.010 (R6.h.1) over its last 1,000 steps, at a rate falling from about 7e-4 to 3e-4. At 3e-4, the live twin gains 1.1 to 2.6 times as much for the SARF-faithful SPLM, and 4 to 19 times as much for R6.h.1.
- **The way down is still open at step 1,000.** In all six live runs the loss is still falling over the last 250 steps, by 0.0004 to 0.011 (Figure 2). Over the 1,000 steps, R6.h.1's median validation loss falls by 0.040, about half of the 0.087 between the median as-built and context-trained models. The SARF-faithful SPLM's falls by 0.011, about a fifth of its gap of 0.055. The deep-test top accuracy moves the same way: R6.h.1 from 0.833 to 0.897 (context trained 0.979), the SARF-faithful SPLM from 0.783 to 0.815 (context trained 0.908), medians over seeds.
- **The exact gradient steepens as it is followed.** In R6.h.1 its norm rises from 0.7 to 1.7 in the first 200 steps to 0.9 to 2.1 in the last 200, so the clipping at 1.0 is often active. As built, the norm stays at 0.26 to 0.46.

**What test 4 settles.** Test 1 left open whether as-built training stopped short of where training on the exact loss goes (§7.1). It did. From the end of as-built training, its own gradient has almost nothing left to give at the final rate. The exact gradient lowers the loss at once and keeps lowering it, and in R6.h.1 it recovers about half the gap to the context-trained model in a quarter of the original training length. The dropped term is not just large: it is usable from where as-built training ended. Of the readings in §8, the first holds in substance: WS2, SW1 and SW3 hit, and WS1 misses only on its margin (two seeds at 4.8 and 4.6 standard errors, against 5). Why the SARF-faithful SPLM recovers a smaller share of its gap is open; whether continuing with the live twin would reach the context-trained models is not measured.

## 8. What the outcomes would mean

- **WS1, WS2 and SW1 hit.** As-built training ends far from a stationary point of the true loss. The detached context does not just slow learning down: it stops training where the positions are satisfied with what the others wrote, and the missing gradient is usable from there.
- **WS1 hits, SW1 misses.** The writing term is real but does not pay over 1,000 steps from these points. The as-built models may sit where the writing gradient needs a different start (test 2 asks whether fast decays block it).
- **CH1 hits and CH3 misses.** A moving-average context closes its own door: as built, it learns fast decays, and fast decays shorten the gradient's reach too. That would favour a uniform channel, or decays held slow, when the context is trained.
- **WW1 or WW2 hits.** Training the context makes earlier positions write the stack below the top in a form the later context keeps. That is the writing the detached context never asks for, seen directly.

## 9. Order, cost and files

The tests run after the Dyck queue and after the transformer cut test ([The_Transformer_Cut_Test.md](The_Transformer_Cut_Test.md)), one heavy job at a time:

- **Tests 1 to 3:** a few minutes per model; about 45 minutes in all. Measured: 32 minutes, after 22 s for check WG0.
- **Test 4:** 12 runs of 1,000 steps, about 1.5 hours on 4 workers. Measured: 1 hour 49 minutes, 29 to 40 minutes per run.

The code is in `notebooks/conservative_arch/detached_context/`:

- `live_twins.py`: the twins and check WG0;
- `writing_gradient.py`: tests 1 to 3 and the scoring of their calls (`all` runs WG0 first and stops if it fails);
- `switch_on.py`: test 4 and the scoring of its calls.

Results go to `results/wg/` and `results/switch/`. Figures 1 and 2 are drawn by `companion_notes/figures/_make_writing_gradient_figs.py` into `companion_notes/figures/expressivity/writing_gradient_tests_1_3.png` and `writing_gradient_test_4.png`.
