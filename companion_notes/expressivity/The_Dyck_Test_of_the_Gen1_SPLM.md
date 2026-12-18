# The Dyck Test of the Gen 1 SPLM: Can a Fixed-Size Context Recursion Hold a Stack?

**What this is.** A CPU test of whether the first-generation SPLM models learn the bracket language Dyck-2 to nesting depth 12, against a transformer and an LSTM of the same size. Their only path between positions is a recursion of fixed size: a running mean, a few exponential moving averages, or the state of a linear state-space system. So they are v0 simulators by construction, in the class of the book's Theorem 61 (§11.3), whose ceiling is a finite automaton. This is the per-depth Dyck test that [../Expressivity_Bounds_For_v0_Simulator.md](../Expressivity_Bounds_For_v0_Simulator.md) (§6, §7) proposed for that class. It has never been run per depth before.

**Status 2026-12-16: all runs done; calls scored: 9 of 11 hit (§6.2).** DY1 misses on the sampling spread of the smallest depth bin. DY4 misses because R6.e as built comes within 0.091 of the baselines, by copying the top from recent positions. With the training path restored, R6.h.1 reaches 0.979 (DY10, DY11 hit).

## Contents

- [1. The question](#1-the-question)
- [2. Definitions and analysis](#2-definitions-and-analysis)
- [3. The arms](#3-the-arms)
- [4. The test](#4-the-test)
- [5. Calls](#5-calls)
- [6. Results](#6-results)
- [7. What each outcome means](#7-what-each-outcome-means)
- [8. Files](#8-files)

## 1. The question

A Gen 1 SPLM is a v0 simulator because of its architecture (§2.3), so no test is needed to place it in that class. What a test can settle is what the class allows at a given size, and what training reaches inside it.

Dyck-2 with a depth bound is a regular language, so a finite automaton can recognise it: at depth 12 it needs $2^{13} - 1$ stack contents, 13 bits. Theorem 61 alone therefore does not forbid depth 12. Three questions remain:

- **Representation.** Can a model of width 64 whose context is a mean or a decaying average hold a 12-deep stack at all?
- **Training.** Do the Gen 1 models learn it, as they are built?
- **Where they fail.** If they fail, does accuracy collapse with depth, as the refined estimate $D^{\ast} \approx 4$ to $6$ of [../Expressivity_Bounds_For_v0_Simulator.md](../Expressivity_Bounds_For_v0_Simulator.md) §7 predicts, or with the distance back to the bracket that must be remembered?

The analysis of §2 answers the first question and sharpens the other two:

- **The original SPLM cannot hold the stack.** It sees only how many brackets of each kind came before, and that puts an exact ceiling on its accuracy at every depth (§2.4).
- **The later Gen 1 cells can, in principle.** Their context is computed again at every integration step, and a uniform mean of suitable per-position features holds the whole stack exactly (§2.5).
- **As built, nothing in training asks for it.** The context is computed from detached states, so the loss at one position never shapes what an earlier position passes forward (§2.6).

The test measures all three, with two diagnostic arms that restore the training path.

## 2. Definitions and analysis

### 2.1 The language and the strings

Dyck-2 is the set of strings over two bracket pairs, `(` `)` and `[` `]`, in which every closing bracket closes the most recent unclosed opening bracket and has the same type. The strings come from the generator of `notebooks/conservative_arch/parf/dyck_data.py`, the one the earlier Fock runs used:

- **Length.** Draw $T$ uniformly from 8 to 64 brackets, rounded up to an even number.
- **Forced moves.** At depth 0, open. At depth 12, close. When the brackets still to come equal the depth, close.
- **Free moves.** Otherwise open with probability 0.55, else close the top.
- **Types.** Every opening bracket's type is drawn uniformly and independently of everything else.

Every string therefore nests at most 12 deep. The model reads `BOS` followed by the brackets and, at each position, predicts the next token: a bracket or `EOS`.

At input position $i$ (position 0 is `BOS`), after reading $x_{0}, \dots, x_{i}$:

- the **depth** $d_{i}$ is the number of unclosed opening brackets;
- the **top** $\tau_{i} \in \lbrace 0, 1 \rbrace$ is the type of the most recent unclosed opening bracket, defined when $d_{i} \ge 1$;
- the **lag** $\lambda_{i} = i - o_{i}$, where $o_{i}$ is the position of that opening bracket;
- when $x_{i}$ is a closing bracket, the **back distance** $\beta_{i} = i - (p_{i} - 1)$, where $p_{i}$ is the position of the opening bracket that $x_{i}$ closes. Position $p_{i} - 1$ has the same depth and the same top as position $i$, and every position between them is deeper.

### 2.2 The score

After position $i$ the next token is an opening bracket, the closing bracket of type $\tau_{i}$ (when $d_{i} \ge 1$), or `EOS` (when $d_{i} = 0$). Among the two closing brackets, only one can ever come next, and the prefix fixes which.

**Top accuracy.** Let $z(i, j)$ be the model's logit at position $i$ for the closing bracket of type $j$. The model names as the top the type whose closing bracket has the larger logit, $\arg\max_{j} z(i, j)$, and is right when that is the top. Chance is 1/2.

**Memory positions.** The score is taken where $x_{i}$ is a closing bracket and $d_{i} \ge 1$. There the top is an older opening bracket ($\lambda_{i} \ge 2$), so the model has to remember it. Where $x_{i}$ is an opening bracket, the top is $x_{i}$ itself; those positions are reported separately as a sanity check.

**Why not next-token accuracy.** The earlier Dyck-2 runs scored next-token accuracy over every position. Opening brackets are random, which compresses the scale. On that runs' own test set:

| predictor | next-token accuracy |
| --- | ---: |
| tracks the depth but not the types | 28.3% |
| holds the stack exactly, does not know the length | 52.6% |
| holds the stack and knows the length (the best possible) | 54.9% |

A perfect model and a model that has lost the types differ by about 25 points, and a gap of a few points from one seed carries no information. Top accuracy at memory positions runs from 1/2 to 1, and only the top matters.

### 2.3 The path between positions, and what the capacity bound allows

In every Gen 1 SPLM, position $t$ evolves for $L = 8$ integration steps under the force $-\partial V_{\theta}(\xi_{t}, h_{t}) / \partial h_{t}$, where $V_{\theta}$ is a learned scalar potential (an MLP) and $\xi_{t}$ is the context. The context is the only path from earlier positions to $t$:

- **The original SPLM** (`model.py`; in the book, §15, the SPLM with fixed $\xi$): $\xi_{t}$ is the causal mean of the embeddings $E(x_{s}) + P_{s}$, $s \le t$, computed once and held fixed over the 8 steps.
- **The SARF-faithful SPLM** (`sarf_variant/model_sarf.py`; book §15): $\xi_{t}$ is the causal mean of the current states $h_{s}$, $s \le t$, computed again at every step. SARF itself is not a model: it is the attractive and repulsive force between structures that the PARF force induces. This model is named for recomputing its context along the trajectory, as that force's reinforcement field evolves.
- **The R6 cells** (`multixi/`): at every step, four channels of the current states. R6.h.1 uses four normalised exponential moving averages with decays $\alpha_{k}$. R6.e uses the four HiPPO-LegT Legendre coefficients over a window. R6.i uses four learned complex diagonal state-space modes. Each is a linear recursion in $s$ whose kernel does not depend on the tokens.

Each of these needs a state of fixed size per step to continue: 64 running sums for the original SPLM, $8 \times 64$ for the SARF-faithful SPLM, and $8 \times 4 \times 64$ for the R6 cells at the width used here. Holding a 12-deep stack needs 13 bits.

The capacity count of the book's eq. (120) puts the depth reachable at float32 far beyond 12 for states of these sizes. The refined estimate $D^{\ast} \approx 4$ to $6$ adds a cost for the damping along the integration steps. Whether the trained models show that collapse is call DY9. The construction of §2.5 holds at every depth up to 12 at this width.

### 2.4 The original SPLM sees only counts: an exact ceiling

Let $n_{v}(i)$ be the number of times token $v$ occurs among $x_{0}, \dots, x_{i}$. The original SPLM's context is

$$
\xi_{i} = \frac{1}{i+1} \sum_{s=0}^{i} \big( E(x_{s}) + P_{s} \big)
= \frac{1}{i+1} \Big( \sum_{v} n_{v}(i) E(v) + \sum_{s=0}^{i} P_{s} \Big),
$$

and $i + 1 = \sum_{v} n_{v}(i)$. So $\xi_{i}$ depends on the counts alone. The flow at $i$ starts from $E(x_{i}) + P_{i}$ and sees only $\xi_{i}$. **Its logits at position $i$ are therefore a function of the current token and the counts**, whatever the weights. Check C2 confirms this numerically (§4.4).

The counts fix how many items of each type are on the stack: $c_{j}$, the number of opening brackets of type $j$ minus the number of closing brackets of type $j$, with $c_{0} + c_{1} = d_{i}$. They do not fix the order.

Under the generator, every string with a given pattern of openings and closings has the same probability, whatever its types: each opening bracket contributes a factor 1/2 for its type, and the open/close choices do not depend on types. Given the counts, every arrangement of the types over the stack slots is therefore equally likely. So

$$
P(\tau_{i} = j \mid x_{i}, n) = \frac{c_{j}}{d_{i}},
$$

and the best guess, the more frequent type on the stack, is right with probability $\max_{j} c_{j} / d_{i}$. With the types independent and uniform, $c_{0}$ is binomial with $d$ trials and probability 1/2, so the **counts-only ceiling** at depth $d$ is

$$
A(d) = 2^{-d} \sum_{c=0}^{d} \binom{d}{c} \frac{\max(c, d - c)}{d}.
$$

It is 1 at depth 1, 3/4 at depths 2 and 3, 11/16 at depth 4, and falls towards $\tfrac{1}{2} + 1/\sqrt{2 \pi d}$: never to chance, but never above $A(d)$.

Averaged over the memory positions of the deep test set (§4.1), using each position's own stack composition, the ceiling is:

| depth | 1 | 2 | 3–4 | 5–6 | 7–9 | 10–12 | all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| memory positions | 5,781 | 5,435 | 9,809 | 6,604 | 5,561 | 2,296 | 35,486 |
| counts-only ceiling | 1.000 | 0.750 | 0.721 | 0.674 | 0.644 | 0.621 | 0.743 |

By lag the ceiling is 0.73 at lags 2 to 15 and rises to 0.81 at lags 32 to 64, where shallow stacks are more common. A model at the ceiling therefore gets *better* with lag, never worse.

### 2.5 A uniform mean of suitable features holds the whole stack

Suppose an integration step writes at each position $s$ the feature

$$
f(s) = \begin{cases} +u_{j,d} & \text{if } x_{s} \text{ opens a bracket of type } j \text{ to depth } d, \cr -u_{j,d} & \text{if } x_{s} \text{ closes a bracket of type } j \text{ from depth } d, \cr 0 & \text{otherwise,} \end{cases}
$$

with $u_{j,d}$ for $j \in \lbrace 0, 1 \rbrace$ and $1 \le d \le 12$ being 24 orthonormal directions in the 64-dimensional state. The feature is local: it needs only the token $x_{s}$, which carries its own type, and the depth at $s$, which is a difference of counts and so readable from the first step's mean.

Under the uniform mean of the next step, every closed pair cancels: its opening adds $u_{j,d}$ and its closing subtracts the same vector. What remains is

$$
(t + 1) \xi_{t} \cdot u_{j,d} = \begin{cases} 1 & \text{if stack slot } d \text{ holds type } j, \cr 0 & \text{otherwise.} \end{cases}
$$

The potential then compares the components along $u_{0,d_{t}}$ and $u_{1,d_{t}}$: the top, exactly, at every depth up to 12 and every lag, with a margin of $1/(t+1) \ge 1/65$.

So **the SARF-faithful SPLM can represent the whole stack with its uniform mean**, as can any cell that recomputes its context from the current states and has a uniform channel. At this width and depth, the limit is not the class or the capacity.

With a decay the cancellation is only approximate. A pair opened at $a$ and closed at $b$ leaves $-(\alpha^{t-b} - \alpha^{t-a})$ along its direction under an exponential moving average with decay $\alpha$. For $\alpha$ close to 1 that residue is about $(1 - \alpha)(b - a)$, small for short pairs:

- R6.h.1's slowest channel starts at $\alpha = 1 - 1/64$.
- R6.e's lowest Legendre coefficient is close to the uniform mean over a window of 64 positions, the whole string.
- R6.i starts from the same LegT modes.

Every R6 cell can therefore carry the construction approximately.

### 2.6 As built, training never shapes what a position passes forward

The construction asks each position to write a feature for the benefit of *later* positions. In the Gen 1 models as built, the context is computed from detached states (`causal_force = True`, the fix of a leak through the force). Gradients still reach $V_{\theta}$ through the way it reads $\xi_{t}$. But the loss at a later position has exactly zero gradient into anything an earlier position computes; check C4 confirms this (§4.4). An earlier position's state is shaped only by its own next-token loss.

Its own prediction needs its own top, not a feature signed and tagged by depth. At an opening bracket the top is the bracket itself; at a closing bracket it is the new top. So the construction of §2.5 is within reach of the architecture, but nothing in its training asks for it. The mechanism, its derivation and a measurement on one string are in [How_a_Detached_Context_Starves_the_Gen1_SPLM.md](How_a_Detached_Context_Starves_the_Gen1_SPLM.md).

Two diagnostic arms put the training path back while keeping the force causal:

- **SARF-faithful SPLM, context trained** and **R6.h.1, context trained**: the context is computed from the states *with* their gradient, and the force on $h_{t}$ is taken at fixed context. The force is $-\partial V_{\theta}(\xi_{t}, h_{t}) / \partial h_{t}$ with $\xi_{t}$ held as an input, so it never passes through the context and stays causal. The context carries its gradient for training only.

### 2.7 What the as-built cells can still do: copy the top by recency

Each position's state comes to hold its own top. At a memory position $t$, the latest earlier position at the same depth is $p_{t} - 1$, at back distance $\beta_{t}$, and its top is the top at $t$. A cell with a recency kernel can copy it from there.

For an exponential moving average with decay $\alpha$ over features that mark each position's depth and top, the most recent position at depth $d$ must outweigh every older position at that depth. Two positions at the same depth are at least two apart, so their total weight is at most

$$
\frac{\alpha^{\beta + 2}}{1 - \alpha^{2}} \quad \text{against} \quad \alpha^{\beta}.
$$

The latest wins whatever came before when $\alpha^{2} \lt 1/2$, that is $\alpha \lt 1/\sqrt{2} \approx 0.71$. The readout must also resolve a weight of about $(1 - \alpha) \alpha^{\beta}$. At a resolution $r$, the reach is

$$
\beta \le \frac{\ln \big( (1 - \alpha) / r \big)}{\ln (1 / \alpha)}.
$$

At $\alpha = 0.7$ that is about 9 positions for $r = 10^{-2}$ and 16 for $r = 10^{-3}$.

The as-built cells should therefore be right when the position to copy from is near and fall off with distance:

- **R6.h.1 and R6.i** have learnable fast decays: the clearest lag profile.
- **R6.e** has a recency kernel that is a polynomial of degree 3 over 64 positions, which this analysis judged too coarse to single out one position. The runs contradict this: R6.e has the most accurate lag profile of the three (§6.2).
- **The SARF-faithful SPLM** weighs every earlier position equally, so it has no recency at all.

### 2.8 The baselines

- **The LSTM** has gates that depend on the input, so it can push and pop directly. A stack of depth $m$ over $k$ types needs about $m \log_{2} k$ units (J. Hewitt, M. Hahn, S. Ganguli, P. Liang and C. D. Manning, *RNNs Can Generate Bounded Hierarchical Languages with Optimal Memory*, EMNLP 2020), 12 here, against its 128. The LSTM is itself a fixed-size recursion, a v0 simulator by the same definition. So the comparison is between mechanisms inside the class, not between classes.
- **The transformer** can attend to the latest earlier position at the same depth at any distance within its length (S. Yao, B. Peng, C. H. Papadimitriou and K. Narasimhan, *Self-Attention Networks Can Process Bounded Hierarchical Languages*, ACL 2021).

Both are expected to be close to perfect at these sizes on strings like their training strings.

## 3. The arms

Every arm has about 100,000 parameters; vocabulary 7, maximum length 66. Every SPLM arm: width 64, $L = 8$ integration steps, step 1, a potential MLP of depth 2.

| arm | model class | path between positions | configuration | parameters |
| --- | --- | --- | --- | ---: |
| SPLM (original) | `model.ScalarPotentialLM` | causal mean of the embeddings, once, detached (see note) | potential width 256, learned mass and damping | 103,747 |
| SARF-faithful SPLM | `sarf_variant.ScalarPotentialLMSARF` | causal mean of the current states at each step, detached | potential width 256, learned mass and damping | 103,747 |
| R6.h.1 (K-EMA) | `multixi.ScalarPotentialLMSARFMassLNMultiXi` | 4 exponential moving averages at each step, detached | log-spaced decays, longest horizon 64; LayerNorm after each step; log-frequency mass; damping fixed at 0.30; potential width 192 | 103,559 |
| R6.e (LegT) | `multixi.ScalarPotentialLMSARFMassLNMultiHiPPO` | 4 Legendre coefficients at each step, detached | window 64, learnable step; as R6.h.1 otherwise | 103,556 |
| R6.i (S4D) | `multixi.ScalarPotentialLMSARFMassLNMultiS4D` | 4 complex diagonal modes at each step, detached | LegT initialisation, window 64, learnable step; as R6.h.1 otherwise | 103,568 |
| SARF-faithful SPLM, context trained | as above | as above, with the gradient; force at fixed context | as above | 103,747 |
| R6.h.1, context trained | as R6.h.1 | as R6.h.1, with the gradient; force at fixed context | as R6.h.1 | 103,559 |
| transformer | `matched_baseline_model.MatchedGPT` | causal attention | width 64, 2 blocks, 4 heads, learned positions | 104,768 |
| LSTM | one `torch.nn.LSTM` layer | gated recurrence | embedding 64, 128 units, linear readout | 100,679 |

**Notes on the arms.**

- **The original SPLM's context is detached.** As written in `model.py`, its first integration step took the force through the context mean, so the force at a position depended on later tokens. Here the mean is computed from the detached embeddings, the same fix the later Gen 1 models carry. The counts-only ceiling holds either way.
- **Horizons.** The R6 cells' longest horizon (100 on TinyStories) and their LegT window (200) are set to 64, the longest string.
- **Mass.** The log-frequency mass is computed from the training strings, as on TinyStories.
- **Code.** The arms are built in `notebooks/conservative_arch/dyck_gen1/arms.py` from the repository's own classes. Only the two trained-context arms and the detached original SPLM override a method.

## 4. The test

### 4.1 Data

Fixed seeds; the same strings for every arm:

- **training:** 50,000 strings;
- **validation:** 2,000;
- **typical test:** 2,000 strings from the same generator;
- **deep test:** 2,000 strings whose maximum depth is 5 to 12, the set the earlier runs used. It has 35,486 memory positions; every depth bin has at least 2,296 and every lag bin at least 3,195.

The depths and lengths of the test strings are those of training: the test measures what the models learn on the training distribution, not generalisation beyond it.

### 4.2 Training

Every arm is trained the same way:

- batches of 64 training strings drawn with replacement;
- AdamW with weight decay 0.01;
- 200 warm-up steps, then cosine decay to a tenth of the peak rate;
- gradient clipping at 1.0.

**Learning rate.** For each arm, three peak rates (3e-4, 1e-3, 3e-3) are tried for 1,000 steps on seed 0. The rate with the lowest validation loss is kept; the test sets are not looked at.

**Main runs.** Each arm then trains for 4,000 steps at that rate on seeds 0, 1 and 2, about 5 passes over the training strings. A run whose loss becomes non-finite is recorded as failed.

### 4.3 Scoring

**Reported for every run**, on both test sets:

- top accuracy at memory positions, overall and by depth bin (1, 2, 3–4, 5–6, 7–9, 10–12), by lag bin (2–3, 4–7, 8–15, 16–31, 32–64), by back-distance bin (the same) and by depth and lag together;
- the same score at the memory positions where the next token is a closing bracket, the variant of [../Expressivity_Bounds_For_v0_Simulator.md](../Expressivity_Bounds_For_v0_Simulator.md) §6 restricted to memory positions;
- top accuracy at opening-bracket positions, the sanity check;
- next-token accuracy over all positions, for comparison with the earlier runs;
- the validation loss.

**For the calls**, statistics are medians over the three seeds. The counts-only ceiling is computed on the same positions.

### 4.4 Checks (run 2026-12-16, all pass)

The checks ran before any training, on the models as built and with random weights of ordinary size (every matrix drawn with variance one over its input width).

- **C1, causality.** Changing every token after position $k$ ($k$ = 5, 20, 40) leaves every logit at positions up to $k$ unchanged, in training and evaluation mode. Every arm passes: the largest change is exactly 0.
- **C2, counts only.** Pairs of prefixes with the same counts and the same last token in different orders, under random weights:
  - the original SPLM gives the same logits to within float rounding (largest difference $1.2 \times 10^{-7}$);
  - every other SPLM arm gives different logits: the SARF-faithful SPLM by $5 \times 10^{-4}$ to $7 \times 10^{-4}$, the R6 cells by $2 \times 10^{-3}$ to $6 \times 10^{-2}$, against a threshold of 100 times the rounding level.
- **C3, parameter counts:** as in §3.
- **C4, the training path between positions.** The gradient of the loss at the last position with respect to the position embedding of position 1:
  - exactly 0 for the five arms as built;
  - nonzero for the two trained-context arms ($8.7 \times 10^{-4}$, $1.6 \times 10^{-4}$) and the transformer ($0.14$).

### 4.5 Code and cost

The code is in `notebooks/conservative_arch/dyck_gen1/`:

- `dyck_tasks.py`: data, stack annotations, the score and the counts-only ceiling;
- `arms.py`: the arms;
- `checks.py`: C1 to C4;
- `train_arm.py`: one run;
- `queue_runs.py`: the whole test;
- `analyse.py`: tables and the scoring of the calls, with the thresholds of §5.

**Cost on machine A's CPU.** A training step of batch 64 takes:
- an SPLM arm: 0.55 s on 4 threads, 0.86 s on 2;
- the transformer: 0.07 s;
- the LSTM: 0.05 s.

The whole test is 21 selection runs and 27 main runs, about 105,000 SPLM steps. It ran as four jobs of 2 threads each, on 8 of the 16 logical cores, at 1.2 to 1.8 GB per job. The estimate was 6 to 7 hours. It took 14 hours (01:51 to 15:57 on 2026-12-16): with four jobs running, an SPLM step took 1.4 to 2.4 s.

## 5. Calls

**Confirmed by the author on 2026-12-16, before any training run.** Unless stated otherwise, accuracies are top accuracies at memory positions on the deep test, medians over the three seeds. "The counts-only ceiling" is computed on the same positions as the accuracy it is compared with.

| call | prediction | probability |
| --- | --- | ---: |
| DY1 | the original SPLM is never above the counts-only ceiling by more than 0.01, overall or in any depth bin with at least 500 positions, on any seed | 99% |
| DY2 | the original SPLM learns the counts: within 0.05 of the ceiling overall (at least 0.693) | 75% |
| DY3 | the transformer and the LSTM both reach at least 0.97 overall, and at least 0.95 in every depth bin and every lag bin | 85% |
| DY4 | every Gen 1 arm as built (the original SPLM, the SARF-faithful SPLM, R6.h.1, R6.e, R6.i) is at least 0.10 below the weaker of the two baselines | 85% |
| DY5 | the SARF-faithful SPLM as built is at most 0.10 above the counts-only ceiling overall | 65% |
| DY6 | R6.h.1 as built falls with distance: its accuracy at lags 2–3 exceeds its accuracy at lags 16–64 by at least 0.10 | 70% |
| DY7 | R6.h.1 as built fails by distance, not depth: at lags 4–7, its accuracy at depths 7–12 is within 0.10 of its accuracy at depths 3–4 | 60% |
| DY8 | R6.h.1 as built uses the order: at lags 2–7 it is at least 0.10 above the counts-only ceiling | 60% |
| DY9 | no Gen 1 arm as built shows the depth collapse of eq. (120): none is both at least 0.90 at depths 1–4 and at most 0.60 at depths 7–12 | 80% |
| DY10 | training the context lifts R6.h.1 by at least 0.10 overall | 65% |
| DY11 | the SARF-faithful SPLM with the context trained reaches at least 0.90 overall | 50% |

**Why these calls.**

- **DY1** is the theorem of §2.4; a breach would mean a leak or a bug.
- **DY2** asks whether training finds the best use of the counts: a comparison of two differences of counts, easy for the potential.
- **DY3** follows the literature of §2.8 at these sizes.
- **DY4 and DY5** follow from §2.6: as built, nothing asks earlier positions to write the stack. The SARF-faithful SPLM also lacks the recency of §2.7.
- **DY6 to DY8** are the recency picture of §2.7 for the K-EMA cell:
  - above the ceiling where the position to copy from is near;
  - falling with distance;
  - with depth mattering much less than distance.
- **DY9** sets the analysis against the depth-collapse estimate.
- **DY10 and DY11** test §2.5 and §2.6 together: with the training path restored, the construction becomes reachable. The SARF-faithful SPLM's uniform mean is its exact case, so it gets the bolder threshold.

## 6. Results

### 6.1 Learning-rate selection (stage 1, done 2026-12-16)

Validation loss after 1,000 steps on seed 0, from `results/select/*.json`:

| arm | 3e-4 | 1e-3 | 3e-3 |
| --- | ---: | ---: | ---: |
| SPLM (original) | 1.381 | 1.286 | **1.129** |
| SARF-faithful SPLM | 1.390 | 1.247 | **1.145** |
| R6.h.1 (K-EMA) | 1.108 | 1.062 | **1.057** |
| R6.e (LegT) | 1.122 | 1.067 | **1.036** |
| R6.i (S4D) | 1.138 | 1.083 | **1.057** |
| SARF-faithful SPLM, context trained | 1.389 | 1.305 | **1.099** |
| R6.h.1, context trained | 1.108 | 1.012 | **0.986** |
| transformer | 1.046 | 0.960 | **0.941** |
| LSTM | 1.043 | 0.971 | **0.943** |

Every arm picks the highest rate of the grid, so the main runs all train at 3e-3.

**Caveat: the pick sits at the edge of the grid.** For the original SPLM and the SARF-faithful SPLM, as built and with a trained context, the step from 1e-3 to 3e-3 still lowers the loss by 0.10 to 0.21. Their best rate may lie above 3e-3. If those arms fail, a run at a higher rate is needed to tell a failure of the arm from a learning rate that is too low. For the SARF-faithful SPLM with a trained context, such a run was made in stage B of [Where_the_v0_Models_Fail_on_Dyck.md](Where_the_v0_Models_Fail_on_Dyck.md#62-stage-b-done-2026-12-17). Its selection prefers 1e-2, and at that rate it scores 0.972 on the deep test instead of 0.908, and 0.868 at depths 10 to 12 instead of 0.751.

These losses come from one seed at 1,000 steps, and validation loss is not the score. They are not a result.

### 6.2 Main runs (done 2026-12-16)

All 27 main runs finished; none failed. The numbers are from `results/analysis_output.txt` and `results/summary.json`: top accuracy at memory positions, median over the three seeds.

| arm | deep test | lowest seed | highest seed | typical test | validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| SPLM (original) | 0.739 | 0.738 | 0.742 | 0.760 | 1.056 |
| SARF-faithful SPLM | 0.783 | 0.688 | 0.795 | 0.793 | 1.039 |
| R6.h.1 (K-EMA) | 0.833 | 0.787 | 0.833 | 0.845 | 1.027 |
| R6.e (LegT) | 0.909 | 0.902 | 0.911 | 0.916 | 0.982 |
| R6.i (S4D) | 0.882 | 0.881 | 0.903 | 0.895 | 0.996 |
| SARF-faithful SPLM, context trained | 0.908 | 0.884 | 0.925 | 0.917 | 0.984 |
| R6.h.1, context trained | 0.979 | 0.972 | 0.983 | 0.983 | 0.940 |
| transformer | 1.000 | 1.000 | 1.000 | 1.000 | 0.923 |
| LSTM | 1.000 | 0.999 | 1.000 | 1.000 | 0.927 |
| counts-only ceiling | 0.743 | | | | |

The sanity check holds: at opening-bracket positions every run names the top correctly at least 99.7% of the time.

**By depth** (deep test, median over seeds):

| arm | depth 1 | depth 2 | depth 3–4 | depth 5–6 | depth 7–9 | depth 10–12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SPLM (original) | 1.000 | 0.750 | 0.716 | 0.668 | 0.639 | 0.631 |
| SARF-faithful SPLM | 1.000 | 0.831 | 0.771 | 0.706 | 0.673 | 0.657 |
| R6.h.1 (K-EMA) | 0.898 | 0.837 | 0.816 | 0.806 | 0.801 | 0.834 |
| R6.e (LegT) | 0.977 | 0.900 | 0.894 | 0.893 | 0.885 | 0.924 |
| R6.i (S4D) | 0.947 | 0.887 | 0.878 | 0.870 | 0.856 | 0.892 |
| SARF-faithful SPLM, context trained | 0.998 | 0.973 | 0.946 | 0.859 | 0.803 | 0.751 |
| R6.h.1, context trained | 0.999 | 0.991 | 0.981 | 0.974 | 0.955 | 0.974 |
| transformer | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| LSTM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| counts-only ceiling | 1.000 | 0.750 | 0.720 | 0.674 | 0.643 | 0.621 |

**By lag** (deep test, median over seeds):

| arm | lag 2–3 | lag 4–7 | lag 8–15 | lag 16–31 | lag 32–64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SPLM (original) | 0.727 | 0.726 | 0.734 | 0.759 | 0.797 |
| SARF-faithful SPLM | 0.782 | 0.776 | 0.773 | 0.788 | 0.814 |
| R6.h.1 (K-EMA) | 0.960 | 0.848 | 0.764 | 0.724 | 0.700 |
| R6.e (LegT) | 0.977 | 0.952 | 0.881 | 0.821 | 0.781 |
| R6.i (S4D) | 0.979 | 0.937 | 0.841 | 0.788 | 0.731 |
| SARF-faithful SPLM, context trained | 0.907 | 0.907 | 0.910 | 0.908 | 0.903 |
| R6.h.1, context trained | 0.999 | 0.996 | 0.977 | 0.955 | 0.919 |
| transformer | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| LSTM | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 |
| counts-only ceiling | 0.731 | 0.729 | 0.735 | 0.760 | 0.808 |

![Top accuracy at memory positions on the deep test: by depth, by back distance, and overall](../figures/expressivity/dyck_gen1.png)

*Figure 1. Left: by depth. Middle: by back distance, the distance to the latest earlier position with the same depth and the same top (§2.1). Lines are medians over the three seeds, and bands span the lowest to the highest seed. Right: overall, with each seed as a dot and the median as a bar; the trained-context arms are hatched. The dashed black line is the counts-only ceiling of §2.4. Drawn by `companion_notes/figures/_make_dyck_gen1_figs.py`.*

**Calls.** Nine of the eleven hit.

| call | result | measured |
| --- | --- | --- |
| DY1 | miss | largest excess of the original SPLM over the ceiling: +0.012 (depth 10–12, seed 2) |
| DY2 | hit | original SPLM 0.739 against the ceiling 0.743 |
| DY3 | hit | transformer 1.000, LSTM 1.000; lowest depth or lag bin 0.998 |
| DY4 | miss | gaps to the weaker baseline: original SPLM 0.260, SARF-faithful SPLM 0.217, R6.h.1 0.167, R6.i 0.117, R6.e 0.091 |
| DY5 | hit | SARF-faithful SPLM 0.783, 0.039 above the ceiling |
| DY6 | hit | R6.h.1 falls by 0.230 from lags 2–3 to lags 16–64 |
| DY7 | hit | R6.h.1 at lags 4–7: depths 7–12 differ from depths 3–4 by 0.029 |
| DY8 | hit | R6.h.1 at lags 2–7: 0.178 above the ceiling |
| DY9 | hit | no arm both at least 0.90 at depths 1–4 and at most 0.60 at depths 7–12; the lowest at depths 7–12 is the original SPLM's 0.637, which sits on the ceiling |
| DY10 | hit | training the context lifts R6.h.1 by 0.147 |
| DY11 | hit | SARF-faithful SPLM with the context trained 0.908 |

**The original SPLM sits on the counts-only ceiling** (DY2), in every depth bin and in its lag profile. Like the ceiling, it does better at long lags, where shallow stacks are more common.

DY1 misses because the ceiling is an expected value. It is the probability that the best guess from the counts is right, averaged over the positions. On a finite set of positions, the realised accuracy of that guess spreads around its expectation:

- The excess lies in the smallest depth bin, depths 10–12 (2,296 positions), on all three seeds: +0.004, +0.010 and +0.012.
- On these positions, guessing the more frequent type on the stack (ties counted as one half) is right 0.643 of the time, 0.022 above the expected 0.621. All three seeds lie below that: 0.625, 0.631 and 0.633.
- Over the whole deep test, the realised and expected accuracies of the guess differ by 0.001 (0.7426 and 0.7434). The spread of "below 0.005" assumed when the threshold was set holds for the whole set, not for its smallest bin.

So the miss reflects a threshold tighter than the sampling spread of one bin, not information beyond the counts. Checks C1 and C2 stand. The call remains a miss, because its threshold was fixed before the runs.

**The as-built R6 cells copy the top by recency.** All three fall with distance and hold roughly level with depth:

- R6.h.1 drops from 0.960 at lags 2–3 to 0.700 at lags 32–64, which is below the ceiling there (DY6).
- Depth matters little at a fixed lag (DY7).
- No arm shows the depth collapse of eq. (120) (DY9).

This is the recency picture of §2.7, and it fails by distance, not depth. It pays well on this test because short back distances dominate: 48% of the memory positions (17,013 of 35,486) have a back distance of 2 or 3.

**R6.e comes within 0.091 of the baselines, and DY4 misses.** §2.7 expected R6.e's degree-3 polynomial kernel to be too coarse to single out one position. The runs contradict this: R6.e has the most accurate lag profile of the three cells, falling from 0.977 at lags 2–3 to 0.781 at lags 32–64. A shorter learned window does not explain it. The learned step grew from $1/64 \approx 0.016$ to between 0.021 and 0.024 over the three seeds, which shortens the window only from 64 to about 45 positions. How the four Legendre coefficients pick out the latest position at the same depth is not measured here.

**The SARF-faithful SPLM as built is the counts plus a little.** It is 0.039 above the ceiling (DY5). Its profiles by depth and by lag run parallel to the ceiling's. One seed (0.688) stays below the ceiling: that run did not learn even the counts fully.

**Restoring the training path is the largest lever.** The two trained-context arms show it:

- **R6.h.1 with the context trained** reaches 0.979, a lift of 0.147 (DY10). It holds level with depth (0.955 to 0.999). With distance it falls only from 0.999 to 0.919, against 0.960 to 0.700 as built. On longer strings it no longer holds level. Trained on strings nested up to 32 deep and up to 128 brackets long, it still scores at least 0.967 at every depth when the top was opened 2 to 7 positions back. It fails when a deep stack must be held over a long distance, and pooled over distances it first falls below 0.90 at depth 7 (§6.3 of [Where_the_v0_Models_Fail_on_Dyck.md](Where_the_v0_Models_Fail_on_Dyck.md#63-stage-c1-done-2026-12-17)).
- **The SARF-faithful SPLM with the context trained** reaches 0.908 (DY11). Its profile is the reverse of the recency cells': level with distance (0.90 to 0.92 in every lag and back-distance bin) but falling with depth, from 0.998 at depth 1 to 0.751 at depths 10–12. No recency, a uniform mean whose reach does not depend on distance, is what §2.5 describes. Why it falls with depth is not measured here. Much of the fall is the learning rate: at 1e-2 the same model holds at least 0.90 through depth 9 (§6.2 of [Where_the_v0_Models_Fail_on_Dyck.md](Where_the_v0_Models_Fail_on_Dyck.md#62-stage-b-done-2026-12-17)).

**What the outcome means (§7).** DY4 misses and DY10 and DY11 hit. The miss does not mean that an as-built cell holds the stack. R6.e copies the top from the latest position at the same depth, and it loses about 0.2 between short and long distances, where the baselines lose nothing. So the claim of §2.6 stands: nothing in as-built training asks earlier positions to write the stack. What the miss shows is that the cost of that limit on this test is smaller than DY4 assumed for the best recency kernel, because half the memory positions sit 2 or 3 tokens from the position to copy. The restored training path lifts R6.h.1 to within 0.02 of the baselines and closes most of the long-distance gap.

**Next-token accuracy**, for comparison with §2.2: 54.4% for the transformer and the LSTM, 47.3% for the original SPLM, 51.5% for R6.e. The 0.26 gap in top accuracy between the transformer and the original SPLM is about 7 points of next-token accuracy.

**Learning-rate caveat (§6.1).** The original SPLM reaches its ceiling, so for it the edge-of-grid pick does not matter. For the two SARF-faithful arms it might: a higher rate could lift both. Neither call on them depends on it (DY5 and DY11 both hit), and no run at a higher rate has been made.

**What follows.** The writing-gradient tests measure, on these checkpoints, the gradient that the detach drops and how far back it reaches ([The_Writing_Gradient_Tests.md](The_Writing_Gradient_Tests.md)). The transformer cut test asks whether a transformer starves the same way under the same cut ([The_Transformer_Cut_Test.md](The_Transformer_Cut_Test.md)).

## 7. What each outcome means

- **If DY4 hits and DY10 or DY11 hits:** the Gen 1 models as built fail Dyck-2. The reason is the detached context, not the v0 class or the width: the same recursions with the training path restored reach depth 12.
- **If DY4 hits and DY10 and DY11 both miss:**
  - the Gen 1 recursions fail Dyck-2 even with the training path. The construction of §2.5 exists but training does not find it in 4,000 steps at this size;
  - then a longer run of the trained-context SARF-faithful SPLM is the next step.
- **If DY4 misses:** a Gen 1 arm as built comes within 0.10 of the baselines. The as-built cells then hold a stack through what each position's own prediction requires, and §2.6 overstates the limit.
- **DY6 to DY9 together** say where a failing cell fails:
  - by distance (DY6, DY7 hit), the recency picture of §2.7;
  - by depth (DY7 and DY9 miss), the picture of eq. (120).
- **DY1 and DY2** stand apart: they test the counts-only ceiling. The original SPLM is the one Gen 1 model whose limit is exact and known in advance.

## 8. Files

- Code: `notebooks/conservative_arch/dyck_gen1/` (§4.5).
- Outputs: `notebooks/conservative_arch/dyck_gen1/results/`:
  - `checks_output.txt`;
  - `select/` and `main/` (one `.json` per run, with weights and per-position correctness for the main runs);
  - `chosen_lr.json`;
  - `analysis_output.txt` and `summary.json`.
- Figure 1: `companion_notes/figures/expressivity/dyck_gen1.png`, drawn by `companion_notes/figures/_make_dyck_gen1_figs.py`.
- The generator: `notebooks/conservative_arch/parf/dyck_data.py`.
- The v0 bound and its Dyck proposal: [../Expressivity_Bounds_For_v0_Simulator.md](../Expressivity_Bounds_For_v0_Simulator.md).
- The test of the trained Gen 3 models against the v0 class: [The_v0_Class_Test.md](The_v0_Class_Test.md).
