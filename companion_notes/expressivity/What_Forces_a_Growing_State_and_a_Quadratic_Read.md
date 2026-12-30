# What Forces a Growing State and a Quadratic Read

**What this is.** Desk work on two costs that the transformer and most of the conservative models share: a decoding state that grows with the context (for a transformer, the stored keys and values of every earlier token, its KV cache), and a read of the history whose work grows with the square of the context length. The question is whether either cost can be proved necessary for a model to reach the class $\mathrm{TC}^0$, the ceiling of fixed-depth attention ([Upper_Bounds_for_History_Reads.md](Upper_Bounds_for_History_Reads.md), §4).

**Status 2026-12-29: desk work, proofs on paper.** Three results:

1. **Neither cost follows from $\mathrm{TC}^0$.** The class is a ceiling, and it holds tasks at every level of both costs: parity needs one bit of carried state, copying needs a state that grows linearly, and both lie inside it. A task that needs seven bits of state and linear time, the word problem of $S_5$, lies outside it unless $\mathrm{TC}^0 = \mathrm{NC}^1$ (§3, §5).
2. **A growing state is provably necessary for recall.** Counting distinguishable prefixes gives a lower bound on the state of any model that decodes left to right, with no unproved assumption (§3). The tasks that force a growing state, copying and lookup, lie in $\mathrm{AC}^0$, at the bottom of $\mathrm{TC}^0$.
3. **A quadratic read is not provably necessary, and for recall it is not necessary at all.** Exact recall runs in linear time by hashing. For matching by similarity, quadratic time is necessary only under the Strong Exponential Time Hypothesis, by published reductions, and only when the key width grows with the logarithm of the context length (§4).

## Contents

1. [The question](#1-the-question)
2. [Definitions](#2-definitions)
3. [The state: a counting bound](#3-the-state-a-counting-bound)
4. [The work: what is known about quadratic time](#4-the-work-what-is-known-about-quadratic-time)
5. [Three separate resources](#5-three-separate-resources)
6. [Where the models sit](#6-where-the-models-sit)
7. [Limits](#7-limits)
8. [References](#8-references)

## 1. The question

Four models of similar size are compared in the series on the pair force without the content term ([pair_force_without_content](../pair_force_without_content/README.md)): the transformer baseline, SR2-NP, SR2-NP-NC-XF and SR2-NP-NC-RC. Three of them keep something for every earlier token while decoding, and score every pair of positions at each layer. It is natural to ask whether that is the price of the expressivity class these models share, so that any model reaching $\mathrm{TC}^0$ would have to pay it.

The answer is no, and the reason is that three different resources are in play. The circuit class bounds the depth of the computation. The decoding state is what is carried from one token to the next. The work is the number of operations over a sequence. Each has its own bounds, and no one of them fixes another.

## 2. Definitions

**The circuit classes.** $\mathrm{AC}^0$: circuits of fixed depth and polynomial size with AND, OR and NOT gates of any fan-in. $\mathrm{TC}^0$: the same with threshold gates, which fire when at least a set number of their inputs are on. $\mathrm{NC}^1$: circuits of logarithmic depth with gates of fan-in two. $\mathrm{AC}^0 \subsetneq \mathrm{TC}^0 \subseteq \mathrm{NC}^1$, and whether the second inclusion is strict is open.

**The model.** Tokens come from an alphabet of $V$ symbols. A causal model gives an output at every position $t$, a function of the first $t$ tokens $x_{1}, \dots, x_{t}$. A task prescribes the output for every prefix up to a length $T$.

**Decoding with a state.** The model decodes with a state of $s(t)$ bits when there is a string $z_{t}$ of $s(t)$ bits such that $z_{t}$ is a function of $z_{t-1}$ and $x_{t}$, and the output at position $t$ is a function of $z_{t}$. Everything the later positions use of the first $t$ tokens passes through $z_{t}$. A transformer's KV cache is such a state. So is a fixed set of running sums. A state of $m$ numbers at $b$ bits each has $s = m b$ bits.

**Distinguishable prefixes.** Two prefixes $u$ and $u'$ of length $t$ are distinguishable for a task when some continuation $w$, with $t + |w| \le T$, makes the task prescribe different outputs at the last position of $uw$ and of $u'w$. $D(t)$ is the largest size of a set of prefixes of length $t$ that are pairwise distinguishable.

**Work.** The number of arithmetic operations to produce the outputs at all $T$ positions.

## 3. The state: a counting bound

**Proposition 1.** A model that computes a task up to length $T$ and decodes with a state of $s(t)$ bits satisfies

$$s(t) \ge \log_{2} D(t) \qquad \text{for every } t \le T.$$

**Proof.** Take a set of $D(t)$ pairwise distinguishable prefixes. For a continuation $w$, the state after $uw$ is a function of the state after $u$ and of $w$, by applying the update once per token of $w$, and the output there is a function of that state. If two prefixes $u$ and $u'$ of the set left the same state $z_{t}$, the model would give the same output after $uw$ and after $u'w$ for every $w$, against their being distinguishable. So the map from the set to the states is one to one, and there are at most $2^{s(t)}$ states. $\blacksquare$

This is the Myhill–Nerode count, used at one length. Read as an upper bound on what a state of fixed size can do, it is the finite-automaton ceiling of the v0 class ([Expressivity_Bounds_For_v0_Simulator.md](../Expressivity_Bounds_For_v0_Simulator.md)). Read as a lower bound on the state, it gives the following.

- **Parity** of the bits read so far. Two prefixes of different parity already have different outputs, and two of the same parity have the same output after every continuation. So $D(t) = 2$, and one bit is needed and enough. Parity lies in $\mathrm{TC}^0$ and outside $\mathrm{AC}^0$ (Furst, Saxe and Sipser 1984).
- **Majority:** whether more than half of the bits read so far are ones. Two prefixes with the same count of ones have the same output after every continuation. Two prefixes with counts $a \lt a'$ are distinguishable: append $j = \max(0, t - 2a)$ ones and then $m = 2a + j - t$ zeros. The continuation has at most $t$ bits. After it the first string has $a + j$ ones among $2(a + j)$ bits, exactly half, and the second has more than half. So with $T \ge 2t$, $D(t) = t + 1$ and the state needs $\log_{2}(t + 1)$ bits. A counter meets the bound. Majority lies in $\mathrm{TC}^0$ and outside $\mathrm{AC}^0$.
- **The word problem of $S_5$,** the product of a sequence of permutations of five objects, each token one of the 120 permutations. The output is the product so far. Two prefixes with different products already have different outputs, and two with the same product have the same output after every continuation. So $D(t) = 120$, and seven bits are needed and enough at every length. It lies outside $\mathrm{TC}^0$ unless $\mathrm{TC}^0 = \mathrm{NC}^1$ (Barrington 1989).
- **Copying.** After $n$ tokens and a separator, the task is to give the $n$ tokens again. Any two different strings of $n$ tokens are distinguishable: continue with the copy up to the first place where they differ. So $D(n) = V^{n}$ and the state needs $n \log_{2} V$ bits.
- **Lookup.** After $n$ pairs of a key and a value, with the keys fixed and distinct, a key is given and the task is to give its value. Two prefixes with different values under some key are distinguishable by asking for that key. Again the state needs $n \log_{2} V$ bits.

**What this settles.** A state that grows in proportion to the context is necessary for copying and for lookup, with no assumption beyond a finite number of bits per number. Published forms of the same bound: a model with a latent state of fixed size cannot copy strings holding more bits than the state (Jelassi et al. 2024), and a recurrent network needs a hidden state of linear size for index lookup, where a transformer of one layer and logarithmic width is enough (Bhattamishra et al. 2024). The bound survives a fixed rate of errors: the one-way communication cost of the index problem stays linear for randomised protocols with bounded error (Kremer, Nisan and Ron 1999).

**What it does not settle.** Copying and lookup need no threshold gate. Copying compares positions at a fixed offset, and lookup compares the given key with each stored key and selects the value of the match, in fixed depth with AND and OR gates. Both lie in $\mathrm{AC}^0$. The tasks that separate $\mathrm{TC}^0$ from $\mathrm{AC}^0$, parity and majority, need one bit and a counter. So the growing state is forced by recall, and it is not forced by reaching $\mathrm{TC}^0$.

**The role of precision.** The proposition counts bits. With numbers of unbounded precision, one number can hold any finite string, and the bound says nothing. With $m$ fixed and $b$ fixed, the state is constant and the model is at most a finite automaton. With $b$ of the order of $\log_{2} T$, the precision assumed in the transformer bounds, a fixed $m$ gives a state of the order of $\log_{2} T$ bits: enough for counters, too little for copying.

## 4. The work: what is known about quadratic time

**Where the quadratic count comes from.** Attention, the content-addressed context channels and the exchange field each compute a score for every pair of an earlier and a later position, $T(T-1)/2$ scores per head and layer. The top-k pair force scores every earlier token before it selects.

**Recall does not need it.** Copying and lookup with exact keys run in expected time linear in $T$: store each key in a hash table as it arrives, and answer each query with one probe. The tasks of §3 that force a linear state are therefore computed with linear work. A linear state does not imply a quadratic read.

**No unconditional proof is available.** A proof that some task of this kind needs quadratic time on every algorithm would be a superlinear lower bound on time on random-access machines. None is known there, apart from problems built by diagonalisation for the time hierarchy theorem. The results below are therefore conditional.

**Conditional results.** They rest on the Strong Exponential Time Hypothesis (Impagliazzo and Paturi 2001): for every $\varepsilon \gt 0$ there is a $k$ such that satisfiability of formulas with clauses of $k$ literals on $n$ variables cannot be decided in time $2^{(1-\varepsilon)n}$. The hypothesis implies that the orthogonal vectors problem has no algorithm of time $n^{2-\varepsilon}$ once the width of the vectors grows faster than $\log n$ (Williams 2005): given two sets of $n$ binary vectors, decide whether some pair, one from each set, has inner product zero.

- **Computing attention.** Under the hypothesis, self-attention cannot be computed in time $T^{2-\varepsilon}$, exactly or within an approximation, by a reduction from orthogonal vectors (Duman Keles, Wijewardena and Hegde 2023).
- **The role of the size of the scores.** With keys of width of the order of $\log T$, attention can be approximated in time $T^{1+o(1)}$ when the entries of the key and query matrices stay below the order of $\sqrt{\log T}$, and under the hypothesis it cannot be approximated in time $T^{2-\varepsilon}$ when they reach that order (Alman and Song 2023).
- **Any faster model.** Finding the most similar pair among many documents is a task a transformer performs, and under the hypothesis no algorithm of time $T^{2-\varepsilon}$ performs it, whatever its architecture (Alman and Yu 2025).

**What these cover.** They concern matching by similarity over all pairs, with keys wide against $\log T$ and scores that are allowed to grow with $T$. With a fixed key width and a fixed precision there are finitely many different keys, and grouping the positions by key gives work linear in $T$, with a constant that is exponential in the width. So no statement about growing $T$ binds a model of fixed width. At the trained sizes the keys are 48 wide against $\log_{2} 512 = 9$, so the context is far shorter than the number of possible keys, and grouping by key gains nothing there. That is a remark about the regime of the hard cases, not a bound at length 512.

**The class again.** The orthogonal vectors problem lies in $\mathrm{AC}^0$: an OR over the pairs of an AND over the coordinates. The quadratic cost, where it is necessary, comes from comparing all pairs by similarity, and that too is not a matter of threshold gates.

## 5. Three separate resources

The four tasks below show that depth, state and work are set independently. The classes and the states are those of §3 and §4; the state of the third row is at least that of lookup, which is the special case of matching a key exactly. The work is that of the best algorithm known.

| task | circuit class | state to decode | work |
| --- | --- | --- | --- |
| parity | in TC0, outside AC0 | one bit | linear |
| copying, lookup with exact keys | in AC0 | linear in the context | linear, by hashing |
| most similar pair, wide keys | in AC0 for orthogonal vectors | linear in the context | quadratic, under the hypothesis of §4 |
| the word problem of the permutations of five objects | outside TC0 unless TC0 equals NC1 | seven bits | linear, token by token |

**The statement that holds.** A model that computes everything fixed-depth attention computes must, as the context grows, decode with a state that grows linearly (Proposition 1, since attention of two layers copies: Jelassi et al. 2024), and must take time $T^{2-o(1)}$ unless the hypothesis of §4 fails (Alman and Yu 2025). What forces both is recall and matching by content over the whole history. Neither is forced by the circuit class.

**The converse.** Paying both costs does not lift a model above $\mathrm{TC}^0$. The last row needs a constant state and linear work, and it is out of reach of every model that reads its history in a fixed number of layer steps, unless $\mathrm{TC}^0 = \mathrm{NC}^1$ ([Upper_Bounds_for_History_Reads.md](Upper_Bounds_for_History_Reads.md), §7).

## 6. Where the models sit

The four models of §1, and SR2-NP-NC, the base of the two new arms. The state is counted per layer, as the numbers kept about earlier tokens ([03_Conservative_Attention_Arm.md](../pair_force_without_content/03_Conservative_Attention_Arm.md), §6).

| model | state carried between tokens, per layer | work over a sequence | ceiling |
| --- | --- | --- | --- |
| the transformer | keys and values of every earlier token | quadratic | TC0 at log precision (Merrill and Sabharwal 2023) |
| SR2-NP | 624 numbers per earlier token | quadratic | TC0 at log precision (history-reads note, §4.2) |
| SR2-NP-NC-XF | 768 numbers per earlier token, and five sums | quadratic | TC0 by the statement for softmax-weighted means (history-reads note, §4.3); not written out for the field |
| SR2-NP-NC-RC | 32 registers and five sums, about 14,200 numbers | linear: 32 registers per token | a finite automaton at fixed precision, by the count of §3; no circuit bound written out |
| SR2-NP-NC | five sums, 1,920 numbers | linear as a recurrence | a finite automaton at fixed precision; TC0 at log precision by the argument for fixed-weight means (history-reads note, §4.4) |

**Two of the five have neither cost.** SR2-NP-NC and SR2-NP-NC-RC keep a state of fixed size. The register path writes each register by a running softmax, kept as prefix sums, and each token reads the 32 registers ([07_Register_Path_Arm.md](../pair_force_without_content/07_Register_Path_Arm.md)). The code computes the moving averages of all the arms as a matrix of weights over all pairs of positions (`causal_ema_weights` in [`model_multixi.py`](../../notebooks/conservative_arch/multixi/model_multixi.py)), which suits a GPU; the function is a recurrence over positions and needs neither the matrix nor the stored states.

**What the two give up.** By Proposition 1, a model with a fixed state cannot recall without limit as the context grows, and by §4 it cannot match by similarity over all pairs unless the hypothesis fails. That is the price of the fixed state and the linear work.

**At the sizes trained, the count does not bind.** The register path's state over two layers is about 28,400 numbers, 909,000 bits in float32. Copying $n$ tokens of a vocabulary of 50,257 needs 15.6 bits per token, so the bound excludes copying only beyond about 58,000 tokens, far above the context of 512. The usable precision of a trained state is well below 32 bits per number, so the true limit is lower, and it is not known. What limits recall at these sizes is the form of the write, 32 registers each holding one weighted mean, and that is measured by the copy test of the arm (call RC5), not derived. The trained arm copies weakly at every length, and less as the sequence grows: its second copy costs 11.15 nats with 32 random tokens and 11.72 with 192, against 12.4 to 12.9 on the first copy, where SR2-NP-NC-XF's second copy costs about 6.2 ([10, §4](../pair_force_without_content/10_SR2_NP_NC_RC_Results.md#4-the-copy-test)). RC5 itself is scored against SR2-NP-NC, which has not run.

## 7. Limits

- **Proposition 1 is proved on paper.** It is elementary and has not been checked by a proof assistant. It belongs with the claims listed for formalisation ([Formalising_the_Computation_Claims_in_Lean_4.md](Formalising_the_Computation_Claims_in_Lean_4.md)), where the Myhill–Nerode theorem it rests on is available.
- **The conditional results are quoted, not rederived.** They are given as their papers state them. Their exact ranges of key width, score size and error should be read from the papers before any of them is used as a premise.
- **The ceilings of two models are not proved.** No circuit bound is written out for the exchange field or for the register path.
- **All statements are about growing contexts.** At a context of 512 they exclude nothing by themselves, as §6 shows for the state.
- **Exact computation is assumed in §3.** The bounded-error form is quoted for the index problem only.

## 8. References

- Alman, J., and Song, Z. (2023). Fast attention requires bounded entries. *NeurIPS 2023*; arXiv:2302.13214.
- Alman, J., and Yu, H. (2025). Fundamental limitations on subquadratic alternatives to transformers. *ICLR 2025*; arXiv:2410.04271.
- Barrington, D. A. M. (1989). Bounded-width polynomial-size branching programs recognize exactly those languages in $\mathrm{NC}^1$. *Journal of Computer and System Sciences* 38(1), 150–164.
- Bhattamishra, S., Hahn, M., Blunsom, P., and Kanade, V. (2024). Separations in the representational capabilities of transformers and recurrent architectures. *NeurIPS 2024*; arXiv:2406.09347.
- Duman Keles, F., Wijewardena, P. M., and Hegde, C. (2023). On the computational complexity of self-attention. *ALT 2023*, PMLR 201; arXiv:2209.04881.
- Furst, M., Saxe, J. B., and Sipser, M. (1984). Parity, circuits, and the polynomial-time hierarchy. *Mathematical Systems Theory* 17, 13–27.
- Impagliazzo, R., and Paturi, R. (2001). On the complexity of k-SAT. *Journal of Computer and System Sciences* 62(2), 367–375.
- Jelassi, S., Brandfonbrener, D., Kakade, S. M., and Malach, E. (2024). Repeat after me: transformers are better than state space models at copying. *ICML 2024*; arXiv:2402.01032.
- Kremer, I., Nisan, N., and Ron, D. (1999). On randomized one-round communication complexity. *Computational Complexity* 8(1), 21–49.
- Merrill, W., and Sabharwal, A. (2023). The parallelism tradeoff: limitations of log-precision transformers. *TACL* 11, 531–545.
- Williams, R. (2005). A new algorithm for optimal 2-constraint satisfaction and its implications. *Theoretical Computer Science* 348(2–3), 357–365.
