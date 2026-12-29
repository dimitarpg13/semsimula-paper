# Formalising the Book's Claims about Automata and Computation in Lean 4: Inventory and Plan

**What this is.** This note plans how to check, in the Lean 4 proof assistant, the claims that the book and its companion notes make about automata, formal languages and circuit complexity. It lists every such claim, sorts the claims by what a proof in Lean would need, records the faults that a careful reading already finds in their present proofs, and sets out the next steps.

**Status 2026-12-18: plan only.** No claim has been formalised. Every argument the claims rest on is written by hand. Some cite published results, and some are sketches.

## Contents

- [1. Why formalise, and what a proof assistant settles](#1-why-formalise-and-what-a-proof-assistant-settles)
- [2. What Lean 4 already provides](#2-what-lean-4-already-provides)
- [3. The inventory](#3-the-inventory)
- [4. What a careful reading already finds](#4-what-a-careful-reading-already-finds)
- [5. Choices to make before the first proof](#5-choices-to-make-before-the-first-proof)
- [6. The plan in stages](#6-the-plan-in-stages)
- [7. Next steps](#7-next-steps)
- [8. Limits](#8-limits)
- [9. References](#9-references)

## 1. Why formalise, and what a proof assistant settles

Proofs about computational classes fail in characteristic ways. The commonest ways are:

- a model is defined loosely, so that the step from the model to the class is not a step;
- a quantifier is swapped ("for every input length there is a circuit" against "there is a circuit for every input length");
- a uniformity condition is dropped;
- an "exactly" is claimed where only an "at most" is shown;
- a result from the literature is cited under assumptions it does not have.

A proof assistant does not let any of these through. Every definition is explicit, every step is checked by the kernel, and every assumption has to be stated.

Lean settles less than that might suggest, for three reasons.

- **It checks the proof, not the statement.** A theorem about a Lean definition of "a v0 simulator" says nothing about the trained network unless the definition captures the network. The definition is the part a reader has to check by eye. In this programme it is the hard part.
- **It does not touch the empirical claims.** That SR2-NP-L8 is not a v0 simulator in effect, or that R6.h.1 falls short at depth 7, are measurements. They stay measurements.
- **The results we cite are someone else's proofs.** The circuit bounds for transformers, Barrington's theorem and the semilinearity of LCFRS languages are long. For each, the choice is between proving it and stating it as an explicit hypothesis of our theorems (§5).

Each claim below is sorted into one of four kinds by what Lean needs:

- **(a) Pure mathematics.** A fact about languages, automata, groups or real numbers, with nothing to model. It can be proved now.
- **(b) A statement about an idealised model.** It can be proved once the model (a simulator, a read over the history, a register pool) is defined in Lean, with its arithmetic.
- **(c) Resting on a deep published result.** It can be proved from that result, stated as a hypothesis, long before the result itself is formalised, if it ever is.
- **(d) Not yet a statement.** It has to be made precise before anything can be proved. Often the act of making it precise shows what it really claims.

The effort marks are guesses for one person who knows Lean:

- **S:** days.
- **M:** weeks.
- **L:** months.
- **R:** a research project in its own right.

## 2. What Lean 4 already provides

The libraries were checked on 2026-12-18 by reading their source files: Mathlib's master branch, CSLib, and the external repositories named below. Nothing was built, and "exists" means that the declaration was found in the source.

| area | status | where |
| --- | --- | --- |
| finite automata, regular expressions, languages | exists | Mathlib `Computability/` (`DFA`, `NFA`, `EpsilonNFA`, `RegularExpressions`, `Language`) |
| regular languages, Myhill–Nerode, pumping lemma | exists | Mathlib: `Language.IsRegular`, `Language.isRegular_iff_finite_range_leftQuotient`, `DFA.pumping_lemma` |
| closure of regular languages under concatenation and star, and Kleene's theorem | exists in CSLib, not in Mathlib | CSLib `Computability/Languages` (`IsRegular.iff_regex`, the minimal automaton, the syntactic monoid) |
| context-free grammars | exists, thin | Mathlib `Computability/ContextFreeGrammar.lean` (`Language.IsContextFree`; the only closure result is reversal) |
| pumping lemma for context-free languages, normal forms, pushdown automata | exists, external | langlib (`Language.IsContextFree.pumping`, Ogden's lemma, Chomsky and Greibach normal forms, the equivalence of grammars and pushdown automata) |
| the strings of n letters a, then n letters b, then n letters c, are not context-free | exists, external | langlib (`notCF_lang_eq_eq`); the copy language is not there |
| the strings of n letters a then n letters b are not regular | exists, external | langlib (`anbn_not_isRegular`) |
| majority, or a bracket language, not regular | absent | Mathlib's `DyckWord` is combinatorics only |
| tree-adjoining grammars, LCFRS, MCFG, constant growth | absent | none found in any proof assistant |
| semilinear sets of natural numbers, ultimately periodic | exists | Mathlib `ModelTheory/Arithmetic/Presburger/Semilinear/` (`Nat.isSemilinearSet_iff_ultimately_periodic`) |
| Parikh's theorem | exists, external | `focs-lab/parikh-theorem` |
| Turing machines, partial recursion, halting, polynomial time | exists | Mathlib `Computability/` (`TuringMachine/`, `Partrec`, `Halting`, `TM2ComputableInPolyTime`); CSLib has multi-tape machines with time and space bounds |
| Boolean circuits, depth, size bounds | exists | CSLib `Computability/Circuit/` (no AC0 or TC0, no uniformity) |
| nonuniform AC0, parity not in AC0, NC classes, Barrington's group programs | exists, external | `Timeroot/CircuitComp` (`AC₀_not_parity`, `NC1_subset_BPClass_five`); `formalcs/circuit-complexity` (switching lemma, Razborov–Smolensky) |
| threshold circuits, TC0, DLOGTIME uniformity, NC1-completeness of the five-object word problem | absent | — |
| expressivity of transformers, RNNs or state-space models | absent | no Lean, Coq or Isabelle proof found |
| floating point | exists, partial | Lean core models `Float` over 64-bit words; FloatSpec ports the Flocq library |
| the symmetric group on five objects is not solvable; alternating groups are simple from five objects | exists | Mathlib `Equiv.Perm.not_isSolvable_fin_5`, `alternatingGroup.isSimpleGroup` |
| geometric series | exists | Mathlib `tsum_geometric_of_lt_one`, `hasSum_geometric_of_lt_one` |
| free groups: reduction and decidable equality | exists | Mathlib `FreeGroup.reduce`, and `DecidableEq` on `FreeGroup` |

What follows for the plan:

- **The facts about regular languages are ready.** Myhill–Nerode in Mathlib is enough for FC6, FC7, FC12 and FC14, and CSLib adds the closure properties.
- **The facts about context-free languages exist, outside Mathlib.** The non-context-free languages of FC32 are one theorem away in langlib.
- **Nothing exists on the mildly context-sensitive class.** LCFRS and constant growth would be new, so FC17 (its second half) and FC33 carry the cost of building them.
- **Circuits exist in part.** Nonuniform AC0 and a group-program form of Barrington's theorem exist; threshold gates and uniformity do not. FC13 needs threshold circuits defined first; FC23 can start from CircuitComp's nonuniform AC0; uniformity is a project of its own.
- **No neural model's expressivity has been formalised.** The definitions of stage 2 would be the first of their kind, which is a reason to keep them simple.
- **The libraries move.** Mathlib, CSLib, langlib and the circuit repositories each pin their own Lean release. A project that uses several of them has to pin one release and port what it takes from the others.

## 3. The inventory

The claims are numbered FC1 to FC36. Book sites are given by section, with the number of the theorem or equation in the current build where there is one. Claims that come from the literature and that the book only quotes are in §3.6. Where a claim has a fault, its row says "see §4", and §4 gives the fault and the corrected statement.

### 3.1 The v0 class and its ceiling (§11.2 and §11.3)

| id | claim, in words | site | kind | effort |
| --- | --- | --- | --- | --- |
| FC1 | At precision epsilon, a set of diameter L in a space of dimension n holds at most about (L/epsilon) to the n distinguishable points (phase-space capacity) | Lemma 57 | a | S–M |
| FC2 | The damped flow contracts phase-space volume at a fixed exponential rate, and the information about the initial state falls by a fixed number of bits per step (see §4) | Lemma 58 | b, d | M |
| FC3 | The local Lyapunov exponents are bounded, and their sum is negative, so the flow is not chaotic (see §4) | Lemma 59 | b, d | L |
| FC4 | The Siegelmann–Sontag construction does not apply to v0 (see §4) | Remark 60 | b | S once FC5 is done |
| FC5 | A v0 simulator at finite precision is a deterministic finite automaton, so it accepts exactly the regular languages (see §4) | Theorem 61 | b | S–M |
| FC6 | The collapse depth: a v0 simulator holds a bracket stack of depth at most the bound (120) (see §4) | eq. (120) | a for the first term, d for the second | S for the first term |
| FC7 | Bracket strings of two types nested at most 12 deep form a regular language | §11.3 | a | S |
| FC8 | A uniform mean of signed features, one direction per bracket type and depth, cancels every closed pair and keeps exactly the open brackets | §11.3; Dyck note §2.5 | a | S–M |
| FC9 | The original SPLM sees only token counts, so its accuracy on the type of the top bracket is at most the counts-only ceiling, with the values 1, 3/4, 3/4 and 11/16 at depths 1 to 4 | Dyck note §2.4 | a (formula and values), b (that the model sees only counts) | S–M |
| FC10 | Salience capped in a bounded interval leaves v0 regular, with decay (v1.5) or without (v1) | §11.5.1 | b | S once FC5 is done |
| FC11 | Unbounded salience is a counter, and two unbounded counters are already as powerful as a Turing machine | §11.5.1 | c (Minsky) | M to prove |

### 3.2 The two ceilings (§11.3, the paragraph on two ceilings; T3 note §7)

| id | claim, in words | site | kind | effort |
| --- | --- | --- | --- | --- |
| FC12 | Majority is not regular | §11.3 | a | S (Mathlib's Myhill–Nerode) |
| FC13 | Majority is in uniform TC0 | §11.3 | b (circuits) | M once threshold circuits are defined |
| FC14 | The word problem of the permutations of five objects is regular, with one state per permutation | §11.3 | a | S |
| FC15 | That word problem is complete for NC1, so it lies outside TC0 unless TC0 equals NC1 | §11.3 | c (Barrington) | R to prove (one half exists in CircuitComp); S as a hypothesis |
| FC16 | Unary strings of perfect-square length are in uniform TC0 | §11.3 | c (iterated multiplication in uniform TC0) | R to prove |
| FC17 | Unary strings of perfect-square length are in no mildly context-sensitive class, because such classes have constant growth and the gaps between squares grow | §11.3 | a for the gaps; c for constant growth of LCFRS | S for the gaps (Mathlib's semilinear sets), L for LCFRS |
| FC18 | The two ceilings are not nested: each admits a language the other excludes | §11.3 | follows from FC12 to FC16 | S once those are stated |
| FC19 | The fixed-weight means of the first-generation SPLMs (causal mean, exponential moving averages) equal fixed-weight sums over the stored states | §11.3; T3 note §4.4 | a | S |
| FC20 | The first-generation SPLMs are under both ceilings | §11.3; T3 note §4.4 | c (linear state-space models in TC0) | S as a hypothesis |
| FC21 | A recurrent network with a saturating nonlinear update, an LSTM among them, can carry the state of any finite automaton | §11.3 | b | M |

### 3.3 Reads over the history (T3 note §4 and §5; §20.7)

| id | claim, in words | site | kind | effort |
| --- | --- | --- | --- | --- |
| FC22 | At log precision, a model whose only path between positions is the context channels, in a fixed number of layer steps, is in uniform TC0 | T3 note §4.2 | c (Merrill and Sabharwal 2023) | S as a hypothesis, R to prove |
| FC23 | One layer step of the top-k pair force is in AC0 | T3 note §4.3 | b (circuits) | M–L |
| FC24 | The weight a decaying channel puts on a position is at most the decay to the power of the distance, times the content spread | T3 note §5.1 | a | S |
| FC25 | The content term is bounded independently of the input length | T3 note §5.2 | b | S–M |
| FC26 | The total weight beyond the reach is below the precision | T3 note §5.3 | a | S |
| FC27 | A change to tokens more than a distance back moves the state after the layer steps by at most a bound that falls geometrically with the distance | T3 note §5.4 | b | M |
| FC28 | With a fixed margin, a decision depends only on a window of the last tokens; if the position input is periodic, the model is then a finite automaton | T3 note §5.4 | b | S–M |
| FC29 | A pair force whose partners lie within a fixed window keeps the v0 premise, so the model is at most a finite automaton | §20.7 | b | S once FC5 is done |
| FC35 | A model that decodes left to right with a state of a given number of bits keeps apart at most two to that power of prefixes, so a task with a set of pairwise distinguishable prefixes of one length needs at least the base-2 logarithm of the set's size in bits | §11.3; [state-and-work note](What_Forces_a_Growing_State_and_a_Quadratic_Read.md) §3 | a | S (pigeonhole; Mathlib's Myhill–Nerode for the regular case) |
| FC36 | Copying a string of tokens, and lookup among as many pairs, need a state of the string's length times the bits per token; parity needs one bit, and majority the logarithm of the length | §11.3; [state-and-work note](What_Forces_a_Growing_State_and_a_Quadratic_Read.md) §3 | a | S once FC35 is stated |

### 3.4 The staging above v0 (§11.4 to §11.6)

| id | claim, in words | site | kind | effort |
| --- | --- | --- | --- | --- |
| FC30 | A growing cast (v2) with a stack discipline lifts the simulator above the regular languages, to at least the deterministic context-free | §11.5.2; F1 | d | M once stated |
| FC31 | v0 with creation and destruction alone (v2, no operators) is at most context-free, because its creation events form a branching process whose yields a context-free grammar generates (see §4) | §11.6.1 | d | L |
| FC32 | The staircase: the v0 languages lie in the regular ones, which lie strictly inside the v0+v2 languages, which lie in the context-free ones, which lie strictly inside the composite's languages, which equal MCS | eq. (135) | a for the language facts, d for the model inclusions | S–M for the language facts (langlib), L overall |

The last row rests on two facts of category (a) that every textbook proves: the strings $a^{n} b^{n} c^{n}$, and the strings $ww$ over two letters, are not context-free. Both follow from the pumping lemma for context-free languages; langlib proves the first, and the second is a short use of its pumping lemma.

### 3.5 The composite and the mildly context-sensitive class (§11.7)

| id | claim, in words | site | kind | effort |
| --- | --- | --- | --- | --- |
| FC33 | Under the boundedness assumptions B1 to B3, the composite simulator generates exactly the languages of bounded linear context-free rewriting systems (completeness and soundness) (see §4) | Theorem 65; §11.7.3 | d, then b | L–R |
| FC34 | Loosening any of B1 to B3 takes the class above MCS, and tightening any drops it below (see §4) | §11.7.1 | d | L |

Three consequences of FC33 are stated in §11.7.4 and §11.9: constant growth, parsing in polynomial time, and that chain of thought in the composite keeps the class at MCS. Each follows from FC33 by results on LCFRS (Vijay-Shanker, Weir and Joshi 1987; Seki and others 1991), so each is category (c) once FC33 is proved. The construction of $a^{n} b^{n} c^{n}$ from one particle of fan-out 2 (§11.7.4) is category (b), and it needs only the completeness half.

### 3.6 Results the book quotes from the literature

These are other authors' theorems. The book's use of each is to be checked against the paper, not proved:

- transformers at log precision are in uniform TC0 (Merrill and Sabharwal 2023);
- with padding, they recognise exactly uniform TC0 (Merrill and Sabharwal 2025);
- unique hard attention is in AC0 (Hao, Angluin and Frank 2022);
- soft attention dilutes as the input grows (Hahn 2020);
- linear state-space models are in TC0 (Merrill, Petty and Sabharwal 2024);
- the classes reached by chain of thought of each length (Merrill and Sabharwal 2024; Feng and others 2023);
- the one-sided bracket languages are in TC0 (Barrington and Corbett 1989);
- bounded LCFRS and MCFG are equivalent (Vijay-Shanker, Weir and Joshi 1987; Seki and others 1991);
- quoted in the [state-and-work note](What_Forces_a_Growing_State_and_a_Quadratic_Read.md), not in the book, with the references there: a state of fixed size cannot copy beyond its bits, and a recurrent network needs a state of linear size for index lookup (Jelassi and others 2024; Bhattamishra and others 2024); under the Strong Exponential Time Hypothesis, attention and matching by similarity over all pairs need quadratic time (Duman Keles and others 2023; Alman and Song 2023; Alman and Yu 2025).

The statements in §11.9.2 about chain of thought (that linear-length chain of thought "captures NL") are the first to recheck against the paper.

### 3.7 Neighbouring claims outside this plan

The book has about 45 further theorems, lemmas and propositions, almost all on dynamics and geometry. Two of them are close enough to these claims to formalise in the same project if wanted:

- **The conservative obstruction (Theorem 87, §21).** Its first lemma, that a gradient field has a symmetric Jacobian, is Schwarz's theorem, which Mathlib proves. Its third lemma (the total force grows as the square root of the number of tokens "for generic configurations") is probabilistic and would need restating first.
- **The $K \ne V$ obstruction (§17, Theorem 76).** It says when the force of one attention head is the gradient of a scalar, which is a statement about when a vector field is a gradient.

## 4. What a careful reading already finds

Writing the inventory meant reading each proof with the care a formalisation demands. That reading found these faults. Several do not change the conclusion they support, and each is given with the statement that survives.

1. **The divergence in Lemma 58 has no Hessian term.** The state of a second-order flow is a position and a velocity. For the equation of motion of §11.2, the derivative of the position's rate with respect to the position is zero, and the derivative of the velocity's rate with respect to the velocity is minus the damping divided by the mass, in each coordinate. The Hessian of $V$ sits in the off-diagonal block of the Jacobian, so it does not enter the trace. The divergence is therefore exactly minus the dimension times the damping over the mass, and the volume contraction of Lemma 58 holds exactly, with no correction term. The same holds for the trace of the Jacobian in the proof of Lemma 59.
2. **Volume contraction does not bound the information kept** in the form of the bound (117). Damping contracts the velocities. A flow that contracts volume can still keep the positions apart at the resolution of the readout. So the subtraction of a fixed number of bits per step does not follow. The where-fail note (§2.2) shows the consequence: at a resolution of 100 and eight integration steps, the right side of (120) is negative for every damping above $\ln(100)/8 \approx 0.58$, yet the single-channel SARF-faithful SPLM holds depths 1 to 3 at learned dampings of 1 to 3.
3. **A negative sum of Lyapunov exponents does not exclude chaos.** The Lorenz system contracts volume everywhere and is chaotic. Lemma 59 therefore does not show that the flow is not chaotic. Neither it nor Lemma 58 is needed for the ceiling (item 5).
4. **Remark 60 describes the Siegelmann–Sontag networks wrongly.** They run in discrete time, and what they need is unbounded precision, which lets rational states with growing denominators carry an unbounded stack; they do not need chaotic dynamics. The remark's conclusion stands, for the simpler reason that v0 runs at a finite precision.
5. **Theorem 61 shows "at most", not "exactly".** That every regular language is accepted by some v0 simulator is a separate claim, which would need a construction. It is not obvious for a damped flow: under common kinds of noise, analog networks cannot recognise every regular language (Maass and Sontag 1999). The step from a covering number to a finite automaton also needs the arithmetic to be fixed: either the state is rounded to a finite set after every step, or the dynamics is robust to small perturbations (Casey 1996; Maass and Orponen 1998). With rounding, the theorem is short: a deterministic map on a finite set of states is a finite automaton. The language it accepts is regular by definition, so the step needs no appeal to Kleene's theorem.
6. **Only the first term of (120) is a theorem.** For bracket strings of $n$ types nested at most $D$ deep, the stacks of length at most $D$ are pairwise distinguishable by their continuations (Myhill–Nerode), so a finite automaton for them needs at least $1 + n + \dots + n^{D}$ states. Hence $D \log_{2} n$ is at most the base-2 logarithm of the number of states. With Lemma 57's bound on that number, this gives the first term. The second term rests on item 2.
7. **The word problem of a finitely generated free group is decidable**, by free reduction. §11.7.1 and §11.7.4 call it undecidable, and use this in the arguments that B3 is needed and that the composite stays below the context-sensitive languages. Those arguments have to be rebuilt. Groups with an undecidable word problem do exist, among finitely presented groups (Novikov 1955; Boone 1958). If the intended claim is about such groups, it has to say so.
8. **The branching-process argument for FC31 lets creation depend on the local field**, which depends on other particles. A context-free grammar's rule may depend only on the parent's symbol. The argument holds if the field enters only through a finite set of types computed from the parent alone. Without that restriction, the claim is not shown.
9. **The soundness half of Theorem 65 needs a lemma it does not have.** The design point takes the operator group to be SU(N), which has uncountably many elements. The claim that the orbit of a state "admits only finitely many distinct string-actions up to equivalence" is what makes the rule set finite, and it is asserted without proof. The paragraph "Below context-sensitive" argues by contradiction from the reduction it is meant to check, so it adds nothing to it.
10. **Semilinearity does not follow from a finite rule set alone** (the "Constant growth" paragraph of §11.7.4). It is a theorem about LCFRS, and it applies once soundness is proved.
11. **The comparison in §11.9.1 gives a transformer a state set.** "$D \approx \log_{n} |Q|$" is the collapse depth of a finite automaton with $Q$ states. A transformer has no such set, and the where-fail tests found that the transformer holds to the depth it was trained on.
12. **§11.1 says v1.5 is necessary to escape the v0 ceiling, while §11.5.1 says it changes the class by nothing.** Only v2 and v3 are necessary in the sense of the class.

Items 1 to 6 change no conclusion that the book's later text uses, except the collapse depth, which keeps its first term only. Items 7 to 10 leave the reduction to LCFRS unproved in its soundness half until they are repaired.

## 5. Choices to make before the first proof

1. **Where the project lives, and what it depends on.** The proposal is a `lean/` folder in this repository: a Lake project pinned to one Mathlib release, with continuous integration that builds it, and CSLib as a second dependency if its release matches. Results needed from langlib or the circuit repositories would be ported into the project rather than depended on (§2). A separate repository is the alternative, if the project grows beyond the book.
2. **How the literature enters.** The proposal is that a published result we do not prove becomes a named `Prop`, passed as an explicit hypothesis to every theorem that uses it, and never an `axiom`. Then `#print axioms` on any theorem shows only Lean's standard axioms, and the statement itself shows what it rests on. Uses of `native_decide`, which trusts the compiler, are avoided or listed.
3. **The arithmetic of the models.** Three semantics are in use in the book and the notes, and each claim must say which it means:
   - **rounding:** states in a finite set, as in float32;
   - **robust real arithmetic:** real states, and behaviour that does not change under perturbations below a margin;
   - **log precision:** a number of bits that grows as the logarithm of the input length.

   Rounding makes FC5, FC10 and FC29 short. Robustness needs more work and is closer to what a trained network does. Log precision is the semantics of the circuit bounds.
4. **A blueprint.** A blueprint (Massot's `leanblueprint`, as used by the large Lean projects) is a LaTeX document that states each claim, links it to its Lean declaration, and draws the dependency graph with each node coloured by status. It would carry the book's numbering, so a reader can go from Theorem 61 to its proof.
5. **What counts as done.** A claim is done when its Lean statement has been read against the book's statement, and the proof has no `sorry` and only explicit hypotheses. A claim whose statement had to change is done only when the book's text has changed to match.

## 6. The plan in stages

**Stage 0, set-up.** The Lake project and its continuous integration; the blueprint with FC1 to FC36 as nodes and their dependencies; a file of named hypotheses for §3.6.

**Stage 1, the claims that need no model** (kind a). These include the facts the book leans on most:

- FC7, the regularity of bounded-depth bracket strings;
- FC12, majority not regular;
- FC14, the word problem of five-object permutations as a finite automaton;
- the first term of FC6, the Myhill–Nerode count for bounded-depth bracket strings;
- FC8, the cancellation in the uniform mean;
- FC9's counts-only ceiling and its values;
- FC19, the closed form of an exponential moving average;
- FC24 and FC26, the weight bound and the reach;
- the gap argument of FC17;
- the decidability of the free group's word problem (item 7 of §4).

These are the quick wins. They also exercise the library for languages and automata before anything is built on it.

**Stage 2, the models.** Define a serial simulator over a finite alphabet, with each of the three semantics of §5, and prove:

- FC5 in its corrected form, and FC10 and FC29 from it;
- FC4, as the statement that a rounding simulator cannot recognise a non-regular language;
- FC21, the construction of any finite automaton in a recurrent network with saturating units;
- FC25, FC27 and FC28 for an abstract history read with a decay;
- the "sees only counts" half of FC9.

This stage carries the main risk, which is that the definitions do not say what the book means. Each definition is to be reviewed against the book before proofs are built on it.

**Stage 3, the grammars.** The pumping lemma for context-free languages, taken from langlib, then $a^{n} b^{n} c^{n}$ and $ww$ not context-free. Then a definition of LCFRS and the semilinearity of their languages, and with it FC17. FC31 and FC33 can only start after their statements are repaired (items 8 to 10 of §4), and that repair is mathematics on paper first.

**Stage 4, the circuits.** Boolean and threshold circuits with uniformity. Then FC13, majority in TC0, which is one threshold gate per length, and FC23, top-k in AC0. FC15, FC16 and FC22 stay hypotheses unless the project grows. Barrington's theorem and the transformer bounds are each a research formalisation in its own right.

Stages 1 and 2 are about two months of work at the marks given; stage 3 is months; stage 4 is open-ended.

## 7. Next steps

1. **Decide the five choices of §5.** The recommended defaults are given there.
2. **Repair on paper what §4 found.** Items 1 to 6 and 11 to 12 need wording only, and the corrected statements are given. Items 7 to 10 need new arguments for the soundness half of Theorem 65 and for the claim of FC31, or a weaker claim.
3. **Set up stage 0,** and formalise FC14 and FC12 first: one positive and one negative fact about regular languages, which test the library and the conventions end to end.
4. **Do the rest of stage 1,** then write the definitions of stage 2 and review them against the book before proving anything about them.
5. **Decide on stages 3 and 4 after stage 2,** in the light of what stage 2 costs.

## 8. Limits

- **The modelling gap is not closed by Lean.** Every theorem of stage 2 is about a definition, and whether the definition fits the trained models is argued in prose, as now.
- **Float32 fits the semantics only in part.** Its values form a finite set, so a float32 model falls under the rounding semantics. But its sums are rounded after every addition, in an order the hardware chooses, while the circuit bounds assume sums computed exactly and rounded once.
- **Hypotheses stay hypotheses.** A theorem that takes Barrington's theorem as a hypothesis is only as good as the reading of that paper. The list of §3.6 should be checked against the papers before it is used.
- **The inventory is of claims stated in the book and in the expressivity notes up to 2026-12-18.** Claims added later need to be added to it.

## 9. References

- Barrington, D. A. M. (1989). Bounded-width polynomial-size branching programs recognize exactly those languages in NC1. *Journal of Computer and System Sciences* 38(1), 150–164.
- Barrington, D. A. M. and Corbett, J. (1989). On the relative complexity of some languages in NC1. *Information Processing Letters* 32(5), 251–256.
- Boone, W. W. (1958). The word problem. *Proceedings of the National Academy of Sciences* 44(10), 1061–1065.
- Casey, M. (1996). The dynamics of discrete-time computation, with application to recurrent neural networks and finite state machine extraction. *Neural Computation* 8(6), 1135–1178.
- Feng, G., Zhang, B., Gu, Y., Ye, H., He, D. and Wang, L. (2023). Towards revealing the mystery behind chain of thought: a theoretical perspective. *NeurIPS 2023*.
- Hahn, M. (2020). Theoretical limitations of self-attention in neural sequence models. *Transactions of the ACL* 8, 156–171.
- Hao, Y., Angluin, D. and Frank, R. (2022). Formal language recognition by hard attention transformers: perspectives from circuit complexity. *Transactions of the ACL* 10, 800–810.
- Joshi, A. K. (1985). Tree adjoining grammars: how much context-sensitivity is required to provide reasonable structural descriptions? In *Natural Language Parsing*, Cambridge University Press, 206–250.
- Maass, W. and Orponen, P. (1998). On the effect of analog noise in discrete-time analog computations. *Neural Computation* 10(5), 1071–1095.
- Maass, W. and Sontag, E. D. (1999). Analog neural nets with Gaussian or other common noise distributions cannot recognize arbitrary regular languages. *Neural Computation* 11(3), 771–782.
- Merrill, W. and Sabharwal, A. (2023). The parallelism tradeoff: limitations of log-precision transformers. *Transactions of the ACL* 11, 531–545.
- Merrill, W. and Sabharwal, A. (2024). The expressive power of transformers with chain of thought. *ICLR 2024*.
- Merrill, W. and Sabharwal, A. (2025). Exact expressive power of transformers with padding. *NeurIPS 2025*, arXiv:2505.18948.
- Merrill, W., Petty, J. and Sabharwal, A. (2024). The illusion of state in state-space models. *ICML 2024*.
- Minsky, M. L. (1967). *Computation: Finite and Infinite Machines*. Prentice-Hall.
- Novikov, P. S. (1955). On the algorithmic unsolvability of the word problem in group theory. *Trudy Matematicheskogo Instituta imeni V. A. Steklova* 44.
- Seki, H., Matsumura, T., Fujii, M. and Kasami, T. (1991). On multiple context-free grammars. *Theoretical Computer Science* 88(2), 191–229.
- Siegelmann, H. T. and Sontag, E. D. (1995). On the computational power of neural nets. *Journal of Computer and System Sciences* 50(1), 132–150.
- Vijay-Shanker, K., Weir, D. J. and Joshi, A. K. (1987). Characterizing structural descriptions produced by various grammatical formalisms. *ACL 1987*, 104–111.

Libraries and tools (source read on 2026-12-18):

- Mathlib: <https://github.com/leanprover-community/mathlib4>
- CSLib: <https://github.com/leanprover/cslib>
- langlib: <https://github.com/nielstron/langlib>
- CircuitComp: <https://github.com/Timeroot/CircuitComp>
- circuit-complexity: <https://github.com/formalcs/circuit-complexity>
- Parikh's theorem: <https://github.com/focs-lab/parikh-theorem>
- FloatSpec: <https://github.com/Beneficial-AI-Foundation/FloatSpec>
- leanblueprint: <https://github.com/PatrickMassot/leanblueprint>
