# The Writing Gradient: Four Tests of the Detached Context on the Trained Dyck Models

**What this is.** Four CPU tests on the models trained in the Gen 1 Dyck test ([The_Dyck_Test_of_the_Gen1_SPLM.md](The_Dyck_Test_of_the_Gen1_SPLM.md)). They follow up [How_a_Detached_Context_Starves_the_Gen1_SPLM.md](How_a_Detached_Context_Starves_the_Gen1_SPLM.md), which splits the exact training gradient of a Gen 1 SPLM into a *reading* term, which the detached context keeps, and a *writing* term, which it drops. The tests measure four things:

1. how much gradient the detached context throws away at the end of training;
2. how far back the exact gradient reaches, for each kind of context;
3. what the context holds, as built and with the context trained;
4. what happens when the missing gradient is switched on in the middle of training.

**Status 2026-12-16: calls confirmed by the author (§6). Nothing has been measured; the models the tests use are still training.**

## Contents

- [1. Definitions](#1-definitions)
- [2. Test 1: how much gradient the detached context throws away](#2-test-1-how-much-gradient-the-detached-context-throws-away)
- [3. Test 2: how far back the gradient reaches](#3-test-2-how-far-back-the-gradient-reaches)
- [4. Test 3: what the context holds](#4-test-3-what-the-context-holds)
- [5. Test 4: switching the writing on in the middle of training](#5-test-4-switching-the-writing-on-in-the-middle-of-training)
- [6. Calls](#6-calls)
- [7. What the outcomes would mean](#7-what-the-outcomes-would-mean)
- [8. Order, cost and files](#8-order-cost-and-files)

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

**Check WG0** (before any measurement): on every trained checkpoint, the as-built model and its twin give the same logits on a training batch. The largest difference must be exactly 0.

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

## 7. What the outcomes would mean

- **WS1, WS2 and SW1 hit.** As-built training ends far from a stationary point of the true loss. The detached context does not just slow learning down: it stops training where the positions are satisfied with what the others wrote, and the missing gradient is usable from there.
- **WS1 hits, SW1 misses.** The writing term is real but does not pay over 1,000 steps from these points. The as-built models may sit where the writing gradient needs a different start (test 2 asks whether fast decays block it).
- **CH1 hits and CH3 misses.** A moving-average context closes its own door: as built, it learns fast decays, and fast decays shorten the gradient's reach too. That would favour a uniform channel, or decays held slow, when the context is trained.
- **WW1 or WW2 hits.** Training the context makes earlier positions write the stack below the top in a form the later context keeps. That is the writing the detached context never asks for, seen directly.

## 8. Order, cost and files

The tests run after the Dyck queue and after the transformer cut test ([The_Transformer_Cut_Test.md](The_Transformer_Cut_Test.md)), one heavy job at a time:

- **Tests 1 to 3:** a few minutes per model; about 45 minutes in all.
- **Test 4:** 12 runs of 1,000 steps, about 1.5 hours on 4 workers.

The code, to be written in `notebooks/conservative_arch/detached_context/` once the calls are confirmed:

- `live_twins.py`: the twins and check WG0;
- `writing_gradient.py`: tests 1 to 3;
- `switch_on.py`: test 4.
