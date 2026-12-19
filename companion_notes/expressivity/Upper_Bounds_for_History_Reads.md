# Upper Bounds for History Reads: Where the Gen 3 Models Sit

**What this is.** Desk work T3 of the [investigation plan](History_Reads_and_the_v0_Class_Investigation_Plan.md) (§4.1). The trained Gen 3 and PARF models read their whole history through two mechanisms: the content-addressed context channels (family E) and the top-k pair force. T3 maps both onto the known upper bounds for attention transformers, checks each assumption of those bounds against the code, and states one bound per mechanism. One short measurement (§6) puts numbers on the one place where the channels differ from attention.

**Status 2026-12-18: done.** Three results:

1. **Both mechanisms meet the assumptions of the transformer bound.** A model whose only paths between positions are these two, with a fixed number of layer steps, solves only problems in uniform $\mathrm{TC}^0$ when its numbers carry a number of bits of the order of the logarithm of the input length (§4). That is the bound for transformers. The pair force on its own is of the hard-attention kind, inside $\mathrm{AC}^0$ for each layer step (§4.3).
2. **The channels differ from attention in their reach.** Each channel has a fixed decay below 1, and its content term is bounded. So the weight a channel puts on a position $\Delta$ back is at most the decay to the power $\Delta$ times a fixed factor, and the read reaches only a bounded distance back as inputs grow (§5). Measured at the relative precision of float32, the reach of one layer step is about 10,400 positions for SR2-NP-L8 and 16,500 for SR2-NP-L8-2B. Both are far beyond the 512-token context (§6). The pair force has no such limit.
3. **The two bounds are not nested.** The bound of the v0 class comes from counting the states of a fixed-size state at a fixed precision. The bound of history reads comes from the depth of a circuit. Each admits languages the other excludes, and the same holds for the context-free and mildly context-sensitive classes higher in the book's staging v0 to v3. Reading the stored history in a fixed number of layer steps is a second way past the v0 class, outside the staging (§7).

**The proofs are on paper.** The arguments of this note are written out by hand and checked against the literature and the code; none has been checked by a proof assistant. They will be revisited, together with the book's other claims about classes of computation (the v0 class, the bound on the collapse depth, the staging v0 to v3), and formalised in Lean 4 where that can be done; the plan, with the inventory of claims, is [Formalising_the_Computation_Claims_in_Lean_4.md](Formalising_the_Computation_Claims_in_Lean_4.md).

## Contents

1. [The question](#1-the-question)
2. [Definitions](#2-definitions)
3. [The two mechanisms as computations over positions](#3-the-two-mechanisms-as-computations-over-positions)
4. [The bounds and their assumptions](#4-the-bounds-and-their-assumptions)
5. [Where the channels differ from attention: the decay](#5-where-the-channels-differ-from-attention-the-decay)
6. [The measured reach](#6-the-measured-reach)
7. [Two ceilings: the staging and the history read](#7-two-ceilings-the-staging-and-the-history-read)
8. [Limits](#8-limits)
9. [Files](#9-files)
10. [References](#10-references)

## 1. The question

The plan's T3 reads: map the two mechanisms onto known results on what attention transformers can express, then check which assumptions they meet (the top-k selection, the distance bias, LayerNorm, the fixed depth, the closed-form integration inside each layer). Its output is one upper-bound statement per mechanism, with its assumptions listed.

**What "class" means here.** One trained network run on inputs of at most 512 tokens is a finite automaton in a trivial sense, since its inputs are finitely many ([The_v0_Class_Test.md](The_v0_Class_Test.md), §1). The question here is about the **architecture as a family**: the same per-position maps and the same weights, run on inputs of length $n$, as $n$ grows. Every statement is an upper bound. None says that a model reaches the class it is bounded by.

## 2. Definitions

- **Precision.** *Fixed precision:* every number carries $p$ bits, with $p$ independent of $n$. This is the regime of the book's Theorem 61 (the resolution $\epsilon$) and of float32 ($p = 24$ bits of relative precision). *Log precision:* every number carries $c \log_2 n$ bits for some constant $c$. This is the regime of the transformer results. It is the least precision at which a model can still tell positions apart and represent an average over $n$ positions.
- **Circuit classes.** A family of circuits has one circuit per input length $n$, of size polynomial in $n$.
  - $\mathrm{AC}^0$: constant depth, with AND, OR and NOT gates of unbounded fan-in.
  - $\mathrm{TC}^0$: the same, with threshold gates added, such as majority, which outputs 1 when more than half of its inputs are 1.
  - $\mathrm{NC}^1$: depth growing as $\log n$, with gates of fan-in 2.

  $\mathrm{AC}^0 \subsetneq \mathrm{TC}^0 \subseteq \mathrm{NC}^1$. Whether the last inclusion is strict is open; it is widely believed to be. A family is **uniform** when a simple algorithm, here one working in logarithmic space, writes out the circuit for each $n$.
- **The word problem of $S_5$.** The input is a sequence of permutations of five objects. Accept when their product is the identity. It is a regular language: a finite automaton with one state for each of the 120 permutations recognises it. It is complete for $\mathrm{NC}^1$ (Barrington 1989), so it lies outside $\mathrm{TC}^0$ unless $\mathrm{TC}^0 = \mathrm{NC}^1$.
- **Majority and the copy language.** *Majority:* the strings over 0 and 1 with more ones than zeros. *Copy language:* the strings made of a string, a separator symbol, and the same string again. Neither is regular, and both lie in uniform $\mathrm{TC}^0$.
- **$\mathrm{Dyck}_{n}$** in the usual one-sided sense: every closing bracket closes the most recent unclosed opening bracket and has its type. It lies in uniform $\mathrm{TC}^0$ (Barrington and Corbett 1989).

## 3. The two mechanisms as computations over positions

### 3.1 The context channels (family E)

At each layer step, channel $j$ ($j = 1, \dots, K$) of position $t$ is a weighted mean of the layer's states $h_{s}$ at positions $s \le t$:

$$
\xi_{t,j} = \sum_{s \le t} w_{j}(t, s) h_{s},
\qquad
w_{j}(t, s) = \mathrm{softmax}_{s \le t}\Big[ (t - s) \log \alpha_{j} + c_{j}(t, s) \Big],
\qquad
c_{j}(t, s) = \frac{q_{j}(h_{t}) \cdot k_{j}(h_{s})}{\sqrt{d_{k}}}.
$$

$\alpha_{j} \in (0, 1)$ is the channel's learned decay, and $q_{j}$ and $k_{j}$ are learned linear maps of width $d_{k}$. The first term in the bracket is the **distance term**; the second, $c_{j}(t, s)$, is the **content term**. The code is `MultiChannelXi.forward` in `notebooks/conservative_arch/multixi/model_multixi.py`. The decays are $\alpha_{j} = \sigma(r_{j})$, the logistic function of a learned number, clamped to $[10^{-6}, 1 - 10^{-6}]$, so every decay is strictly below 1.

In SR2-NP-L8, $K = 5$ and $d_{k} = 48$, and the channels are the model's only path between positions:

- **No other read.** It has no pair force and no reverse channel, so its Fock registers exert no force on the tokens.
- **Checked by experiment.** Check 4 of the v0-class test: with every channel restricted to its own position, a changed token changes no other position's logits.
- **The layer steps.** There are 8, with one channel read in each (counted in §6). Each read is followed by a per-position update: the force $-\nabla V_{\theta}$ of a learned potential (a GELU network over the channels and the state), the damped integration with the stiff modes integrated exactly as damped oscillators, and the readout at the end.

Structurally, a layer step is a transformer layer with five heads whose value maps are the identity and whose scores carry an additive bias linear in the distance, as in ALiBi (Press et al. 2022). Appendix C.10 of the book calls it "five-head attention with a distance bias".

### 3.2 The top-k pair force

At each layer step, a score head gives every earlier position $s \lt t$ a score $\pi(t, s)$, a GELU network of the two states. The force on position $t$ sums a pair force over the $k$ earlier positions with the highest scores:

$$
f_{t} = - s_{\ell} \sum_{s \in \mathcal{K}(t)} \nabla_{h_{t}} V_{\phi}(h_{t}, h_{s}),
\qquad
\mathcal{K}(t) = \text{the } k \text{ positions } s \lt t \text{ with the largest } \pi(t, s).
$$

Here $k = 16$ and $s_{\ell}$ is a learned per-layer scale. In the forward pass, the straight-through gate equals 1 on the selected sources and 0 elsewhere. The soft weights enter only the gradient. The mask is every earlier position (`_pair_mask_for`, `parf/model_parf.py`), with no window and no distance term. The code is `_sparse_topk_indices` in `parf/model_parf_sparse.py` and `_pair_force_analytic` in `parf/model_parf_multixi.py`.

## 4. The bounds and their assumptions

### 4.1 The transformer results used

- **Merrill and Sabharwal (2023).** Transformers at log precision can be simulated by uniform constant-depth threshold circuits, so they solve only problems in uniform $\mathrm{TC}^0$. They assume a fixed number of layers, softmax attention computed at log precision, and feedforward maps computable in space linear in their input.
- **Merrill and Sabharwal (2025).** With averaging hard attention and polynomially many padding tokens, transformers recognise exactly uniform $\mathrm{TC}^0$. Without padding, the 2023 result is an upper bound only.
- **Hao, Angluin and Frank (2022).** Transformers with unique hard attention, where each head reads the one position with the highest score, lie in $\mathrm{AC}^0$.
- **Hahn (2020).** With bounded scores, changing one input position changes the output of soft attention by an amount that shrinks as $1/n$. So soft attention cannot single out one position with a fixed margin as $n$ grows.
- **Merrill, Petty and Sabharwal (2024).** State-space models with linear recursions and a fixed number of layers lie in uniform $\mathrm{TC}^0$, so they cannot track the word problem of $S_5$, which recurrent networks with a nonlinear update can.

### 4.2 The context channels

| assumption of the transformer bound | in the channels | holds? |
| --- | --- | --- |
| a fixed number of layers | 8 layer steps, one read each, and a fixed integration within each | yes |
| attention is a softmax-weighted mean at log precision | a softmax-weighted mean; the distance term is an integer below the input length times a fixed constant | yes |
| the per-position maps are computable in space linear in their input | linear maps, a GELU network and its gradient, normalisations, and the integrator's fixed maps, all at log precision | yes |
| a position input for every length | a learned table of 512 rows | only for a family that extends the table; the bound holds for any extension computable in logarithmic space |
| sums computed exactly, then rounded | float32 in practice | the same idealisation as the transformer results |

**Statement.** At log precision, a model whose only path between positions is the context channels, with a fixed number of layer steps, solves only problems in uniform $\mathrm{TC}^0$. SR2-NP-L8 is such a model.

### 4.3 The top-k pair force

Position $s$ is among the $k$ selected sources for $t$ exactly when fewer than $k$ earlier positions score higher, with ties broken by position. For a fixed $k$, this is a count up to a constant, which constant-depth circuits without threshold gates compute, since comparing two numbers of $O(\log n)$ bits is in $\mathrm{AC}^0$. The force then sums $k$ terms, each a fixed function of two states. Every assumption of the hard-attention bound holds, with $k$ selected positions in place of one.

**Statement.** At log precision, one layer step of the top-k pair force is computed in $\mathrm{AC}^0$. A model that also has the context channels, or any softmax-weighted mean, is in uniform $\mathrm{TC}^0$. That covers SR2, the PMX arms and PARFLM; the Fock models with a working reverse channel to their registers are not covered here.

### 4.4 What the bounds say, and the first-generation SPLMs

Unless $\mathrm{TC}^0 = \mathrm{NC}^1$, none of these models recognises the word problem of $S_5$ at every length, however wide or well trained.

The first-generation SPLMs fall under the same kind of bound. Their reads are fixed-weight means: a causal mean, exponential moving averages, or a linear state-space recursion. Each layer's read is computed by iterated addition and division, and the nonlinearity enters only within each position. This is the argument of Merrill, Petty and Sabharwal (2024) for linear state-space models. These models are therefore under both bounds: the finite automaton at fixed precision (Theorem 61) and $\mathrm{TC}^0$ at log precision.

## 5. Where the channels differ from attention: the decay

### 5.1 The weight bound

The normaliser of the softmax is at least its own term at $s = t$, whose distance term is zero. Hence, for every input,

$$
w_{j}(t, s) \le \alpha_{j}^{\,t-s} \exp\big( c_{j}(t, s) - c_{j}(t, t) \big).
$$

The content term can raise a position's weight only by the factor $\exp(c_{j}(t, s) - c_{j}(t, t))$, which we call the **content spread**. The decay lowers it geometrically with the distance.

### 5.2 The content term is bounded

Three facts give a bound that does not depend on $n$:

- The inputs (token embeddings and rows of the position table) lie in a bounded set.
- Each per-position map sends bounded sets to bounded sets.
- A weighted mean of points in a bounded set stays in their convex hull.

By induction over the layer steps, every state $h_{s}$ lies in a bounded set $H$ that depends on the weights but not on $n$. So $|c_{j}(t, s)| \le C_{j}$ for a constant $C_{j}$, and the content spread is at most $2 C_{j}$. Write $S_{j}$ for the largest content spread over all inputs, with $S_{j} \le 2 C_{j}$.

### 5.3 The reach at a fixed precision

Summing the bound of §5.1 over all positions at least $\Delta$ back:

$$
\sum_{s \le t - \Delta} w_{j}(t, s) \le \frac{e^{S_{j}} \alpha_{j}^{\Delta}}{1 - \alpha_{j}}.
$$

The total weight of the positions further back than

$$
R_{j}(p) = \frac{S_{j} + p \ln 2 + \ln \frac{1}{1 - \alpha_{j}}}{- \ln \alpha_{j}}
$$

is below $2^{-p}$, the relative precision of $p$-bit arithmetic. Call $R_{j}(p)$ the **reach** of channel $j$. At a fixed precision it is a constant. At log precision, $p = c \log_2 n$, it grows as $\log n$.

### 5.4 Through the layer steps

Suppose the tokens more than $\Delta$ positions back are changed arbitrarily. The change they cause in the state at position $t$ after $L$ layer steps can be bounded by induction over the layer steps. Two things are needed:

- the bound of §5.1, for the weights;
- that the per-position maps, the content term and the softmax are Lipschitz on the bounded set $H$, which holds for the smooth maps of SR2-NP (GELU networks, linear maps, the exact damped integrator).

The bound is $A \Delta^{L-1} \alpha_{\max}^{\Delta}$, where $\alpha_{\max}$ is the largest decay and $A$ a constant set by the weights. It falls geometrically with $\Delta$. Two consequences follow:

- **With a fixed margin.** A decision taken with a fixed margin depends only on the last $W$ tokens, for a $W$ set by the margin and the weights, and on the position.
- **At a fixed precision.** The model family is a machine with a finite window: what it computes at a position depends on the last $W$ tokens and on its position input. If the extended position input settles into a periodic or constant pattern, the family is a finite automaton with an enormous number of states. It then falls under the regular ceiling after all, by a route other than Theorem 61. Its window is of order $L$ times the largest reach, far longer than the context it was trained on.

The predicted collapse depth (120) of the book is derived from the capacity of a fixed-size state, not from a window, so it does not carry over.

### 5.5 The contrast with attention and with the pair force

- **A transformer with learned absolute positions,** such as GPT-2, has no distance term, so §5.3 gives it no reach limit. Its limit as $n$ grows is Hahn's dilution: with bounded scores, the weight on any one position is at most of order $1/n$.
- **The pair force selects its sources by hard top-k,** so neither decay nor dilution applies. It can single out one source however far back.

## 6. The measured reach

**Method.** `notebooks/conservative_arch/scaleup/debug/reach_probe.py`, on the harness of the v0-class test, on CPU. The models are SR2-NP-L8 and SR2-NP-L8-2B at their best checkpoints. The data are 8 windows of 512 tokens of the OpenWebText validation set. At every layer step and for every channel, the probe records:

- the content spread $c_{j}(t, s) - c_{j}(t, t)$ over all $s \lt t$: its maximum, which is a lower estimate of $S_{j}$, and its 99.99th percentile;
- the weight the channel as trained puts on positions $\Delta$ or more back, at positions 448 to 511, against the decay alone.

It then computes the reach $R_{j}(24)$ from the measured maximum. Each model took about 40 s on 6 threads, at a peak resident set of 12.7 GB.

| channel | SR2-NP-L8 decay | largest spread (nats) | reach at float32 | SR2-NP-L8-2B decay | largest spread (nats) | reach at float32 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.3963 | 6.0 | 25 | 0.9973 | 21.8 | 16,525 |
| 2 | 0.5240 | 22.8 | 62 | 0.4605 | 24.5 | 54 |
| 3 | 0.8639 | 19.3 | 259 | 0.8634 | 21.2 | 271 |
| 4 | 0.9836 | 19.8 | 2,449 | 0.9950 | 45.7 | 13,568 |
| 5 | 0.9957 | 22.2 | 10,366 | 0.9852 | 44.2 | 4,366 |

Reach is in positions, per layer step. With the content spread set to zero, the decay alone gives a reach of 5,169 positions for SR2-NP-L8's longest channel and 8,396 for SR2-NP-L8-2B's.

**Findings.**

- **Within the context, the content term reaches far.** SR2-NP-L8's channel 5 puts on average 0.21 of its weight on positions 384 or more back, against 0.075 for its decay alone, and up to 0.90 at some positions. SR2-NP-L8-2B's channel 4 puts 0.42 there, against 0.062, and up to 0.999. This is the read the v0-class test found, which no window up to 256 positions reproduces.
- **The reach is finite and far beyond the context.** The longest channel of one layer step reaches about 10,400 positions in SR2-NP-L8 and 16,500 in SR2-NP-L8-2B. With 8 layer steps, the whole model's window is at most about 83,000 and 132,000 positions. These are 160 and 260 times the 512 positions it was trained on.
- **Longer training lengthens the reach.** The longest decay is 0.9957 at 0.5B tokens and 0.9973 at 2B. In the 4B run's log it is 0.998 at step 109,300 of 260,000.
- **The content spread is a few tens of nats.** The largest spread is 6 to 23 nats at 0.5B and 21 to 46 at 2B. The largest absolute content score, 383 nats in SR2-NP-L8-2B's channel 1, is mostly shared by all sources and cancels in the softmax.

## 7. Two ceilings: the staging and the history read

**Names.** The book calls v0 to v3 "the staging" (§11). The other way past the v0 class is called here "the history read".

**The staging.** The book's staging v0, v1, v1.5, v2, v3 orders simulators by what they keep from one token to the next, and by what they can do with it. Every stage computes serially: each token's step starts from the state the previous step left.

- A state of fixed size at a fixed precision takes finitely many values, so v0, and v0 with v1 or v1.5, is at most a finite automaton.
- A cast that grows (v2) is at most context-free.
- Operators (v3) reach the mildly context-sensitive languages.

The bound comes from counting states.

**The history read.** It changes how a step reaches the earlier positions: through the carried state only, or by reading the stored states of all earlier positions at each of a fixed number of layer steps. Its bound comes from circuit depth: $\mathrm{TC}^0$ at log precision (§4), whatever is stored.

**The two bounds are not nested.**

- Majority and the copy language lie inside $\mathrm{TC}^0$ and are not regular.
- The word problem of $S_5$ is regular and lies outside $\mathrm{TC}^0$ unless $\mathrm{TC}^0 = \mathrm{NC}^1$.

The classes higher in the staging relate to $\mathrm{TC}^0$ the same way.

- The word problem of $S_5$ is regular, so it is context-free and mildly context-sensitive too.
- The strings of one letter whose length is a perfect square lie inside uniform $\mathrm{TC}^0$: threshold circuits of constant depth count the input and multiply numbers of logarithmic length (Hesse, Allender and Barrington 2002), so a circuit can compare the count with the square of every candidate at once. They lie in no mildly context-sensitive class. Such a class has the constant-growth property: its string lengths, in increasing order, differ by bounded steps (Joshi 1985), and the gaps between squares grow without bound.

A model can therefore leave the v0 class outside the staging, by the history read. It gains a read that grows with the history. It gains no serial state tracking.

**Where the models sit.** For each: what it keeps, how its steps reach the past, and what bounds it.

- **The transformer (GPT-2).** Keeps every earlier state and reads them by attention in a fixed number of layers. Bounded by $\mathrm{TC}^0$; as inputs grow, its weight on any one position dilutes.
- **SR2-NP-L8.** Keeps every earlier state and reads them through its content-addressed channels at 8 layer steps. Bounded by $\mathrm{TC}^0$, with a finite reach from the decay.
- **SR2, the PMX arms, PARFLM.** As SR2-NP-L8, with the top-k pair force added. Bounded by $\mathrm{TC}^0$.
- **The first-generation SPLMs.** Keep a state of fixed size and read it by fixed-weight means in a fixed number of layers. Under both bounds: a finite automaton at fixed precision, $\mathrm{TC}^0$ at log precision.
- **The LSTM.** Keeps a state of fixed size, updated serially by a nonlinear map. A finite automaton at most, and it can carry the state of any finite automaton, that of the word problem of $S_5$ included.
- **The composite design.** Keeps a cast that grows (v2) and acts on it with operators (v3), serially. Context-free with v2, mildly context-sensitive with v3. It is not built.
- **The transformer with chain-of-thought.** Keeps every earlier state and its own emitted tokens; each emitted token adds one serial step. It rises above $\mathrm{TC}^0$ (book §11.9.2).

**For F1 and the Dyck predictions.**

- **The collapse depth (120) applies only within the staging,** to models with a fixed-size state.
- **For the history read, the circuit bound does not exclude $\mathrm{Dyck}_{2}$,** which lies in uniform $\mathrm{TC}^0$. F1, as designed, compares v0 with v2 within the staging. A v2 model that passes it would show that v2 is enough within the staging, not that it is the only way past v0.
- **Fixed-weight soft reads fade,** by dilution or by the decay. So no fixed network that reads its history is expected to hold arbitrarily deep stacks over arbitrarily long strings. The transformer of the where-fail test, trained to depth 12, holds to depth 11 and scores 0.672 at depth 14 ([Where_the_v0_Models_Fail_on_Dyck.md](Where_the_v0_Models_Fail_on_Dyck.md), stage A).

**For the templates claim.** The trained Gen 3 models already read their history, under attention's ceiling. What the templates would add is serial work on a memory that grows from token to token, the staging's way past v0. Since neither ceiling contains the other, a claim that templates lift expressivity beyond attention is measured against $\mathrm{TC}^0$ and the fading of fixed-weight reads, not against the regular languages (plan §5, outcome H-A).

## 8. Limits

- **Upper bounds only.** Nothing here shows that SR2-NP-L8 or any trained model reaches $\mathrm{TC}^0$, or recognises majority, the copy language or $\mathrm{Dyck}_{2}$ at any length beyond its context. That is T4 of the plan (lower bounds by construction), not done.
- **The family, not the network.** The trained network on 512 tokens is answered operationally by the v0-class test. These bounds are about the same architecture as $n$ grows, which needs the position table extended.
- **Arithmetic idealised.** Sums are taken exact and then rounded, as in the transformer results. Floating-point summation order is not modelled.
- **The measured spread is a lower estimate** of the largest spread over all inputs. The reach numbers are estimates; that the reach is finite is the result of §5.
- **The Fock models with a working reverse channel,** whose tokens read a register pool that itself reads the tokens, are not covered.
- **T1 and T2 of the plan** (the computation model of each mechanism, and v0 as a family indexed by the summary) are covered here only as far as T3 needs them.

## 9. Files

- Plan: [History_Reads_and_the_v0_Class_Investigation_Plan.md](History_Reads_and_the_v0_Class_Investigation_Plan.md) (T3 in §4.1).
- The operational test on the trained weights: [The_v0_Class_Test.md](The_v0_Class_Test.md).
- Probe: `notebooks/conservative_arch/scaleup/debug/reach_probe.py`. Outputs: `notebooks/conservative_arch/scaleup/results/v0_class/reach_sr2_np_l8.txt` and `.json`, and `reach_sr2_np_l8_2b.txt` and `.json`.
- Code read: `multixi/model_multixi.py` (`MultiChannelXi`), `parf/model_parf_sparse.py` (`_sparse_topk_indices`), `parf/model_parf_multixi.py` (`_pair_force_analytic`), `parf/model_parf.py` (`_pair_mask_for`), `scaleup/fock_ostep_setup.py` (the decay presets).

## 10. References

- Barrington, D. A. M. (1989). Bounded-width polynomial-size branching programs recognize exactly those languages in $\mathrm{NC}^1$. *Journal of Computer and System Sciences* 38(1), 150–164.
- Barrington, D. A. M., and Corbett, J. (1989). On the relative complexity of some languages in $\mathrm{NC}^1$. *Information Processing Letters* 32(5), 251–256.
- Hahn, M. (2020). Theoretical limitations of self-attention in neural sequence models. *TACL* 8, 156–171.
- Hesse, W., Allender, E., and Barrington, D. A. M. (2002). Uniform constant-depth threshold circuits for division and iterated multiplication. *Journal of Computer and System Sciences* 65(4), 695–716; corrigendum 80(2), 496–497 (2014).
- Hao, Y., Angluin, D., and Frank, R. (2022). Formal language recognition by hard attention transformers: perspectives from circuit complexity. *TACL* 10, 800–810.
- Joshi, A. K. (1985). Tree adjoining grammars: how much context-sensitivity is required to provide reasonable structural descriptions? In Dowty, Karttunen and Zwicky (eds.), *Natural Language Parsing*, Cambridge University Press, 206–250.
- Merrill, W., and Sabharwal, A. (2023). The parallelism tradeoff: limitations of log-precision transformers. *TACL* 11, 531–545.
- Merrill, W., Petty, J., and Sabharwal, A. (2024). The illusion of state in state-space models. *ICML 2024*, PMLR 235.
- Merrill, W., and Sabharwal, A. (2025). Exact expressive power of transformers with padding. *NeurIPS 2025*; arXiv:2505.18948.
- Press, O., Smith, N. A., and Lewis, M. (2022). Train short, test long: attention with linear biases enables input length extrapolation. *ICLR 2022*.
