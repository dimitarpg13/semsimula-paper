# Native Chain-of-Thought, Read Again

**What this note is.** A reading of the book's native chain-of-thought argument (§11.9.5, `subsubsec:native-cot`) against what the trained models and the reduction itself say. It adds no measurement. It records three points, settled with the author on 2026-12-13: the argument describes a design that no trained model implements; its correspondence with the dynamic programs of chain-of-thought holds only in part; and holding the class at MCS is a trade-off, not an advantage in itself.

**Status.** Decided and applied to the book on 2026-12-13, for v6.3. The book keeps §11.9.5 as the design rationale for v3, now titled "Chain-of-thought in the composite design", and restates it as a property of the design, in the conditional throughout, with the two corrections below.

**Relates to:** [MCS_Reduction_For_v3_Composite.md](../MCS_Reduction_For_v3_Composite.md) (the reduction and its linearity), [Chain_of_Thought_Substrate_in_Lagrangian_Models.md](../Chain_of_Thought_Substrate_in_Lagrangian_Models.md) (what the trained mechanisms supply), [The_Particle_Store_Making_Allocation_Real.md](../The_Particle_Store_Making_Allocation_Real.md) (why neither register kind allocates), [Template_Programme_Status_and_Plan.md](../semantic_templates/Template_Programme_Status_and_Plan.md) (templates rank, do not fire).

## Contents

1. [What the book claims](#1-what-the-book-claims)
2. [A design, not a trained model](#2-a-design-not-a-trained-model)
3. [The correspondence with dynamic programs holds in part](#3-the-correspondence-with-dynamic-programs-holds-in-part)
4. [Holding the class at MCS is a trade-off](#4-holding-the-class-at-mcs-is-a-trade-off)
5. [What changes in the book](#5-what-changes-in-the-book)

## 1. What the book claims

§11.9.5 maps transformer chain-of-thought onto the composite v0+v1.5+v2+v3 simulator: intermediate tokens become non-terminal v2-particles, each forward pass a v3-operator event, the chain the LCFRS derivation tree of one inference. From the map it draws three structural differences (a tree, typed steps, steps kept apart from the answer), a statement that the class stays at MCS however long the derivation, an interface that would log the derivation, and a take-away: "the framework gets CoT for free, with more structure, at the right expressivity class". The same claim is repeated in the chapter's roadmap, in §11.6, in the chapter summary, in the introduction and in three places of the conclusion.

## 2. A design, not a trained model

The argument is about the composite, and the composite is not built.

- **Creation.** A derivation writes new particles. The Fock register pool has a fixed number of slots, rewritten in place, and the Poisson-mode registers deepen wells at fixed centres, so neither creates a particle whose state is set at birth ([The_Particle_Store_Making_Allocation_Real.md](../The_Particle_Store_Making_Allocation_Real.md), §1). The particle store that does is built and has had one short CPU run; the arm without decay, the one the class argument needs, was not used by the model.
- **Operators.** No trained mechanism composes in an order-dependent way: the registers' and the pair potential's contributions add, and among PMX-PARFLM's mode transitions no ordered pair is asymmetric, against 20 called for ([Community_of_Semantic_Templates_for_Native_CoT.md](../Community_of_Semantic_Templates_for_Native_CoT.md), test MT-d; [Chain_of_Thought_Substrate_in_Lagrangian_Models.md](../Chain_of_Thought_Substrate_in_Lagrangian_Models.md)).
- **Templates.** The first templates rank logical forms where the words cannot decide but do not fire ([Template_Programme_Status_and_Plan.md](../semantic_templates/Template_Programme_Status_and_Plan.md)).

So the book's sentence "the trained models have the v2 half of native chain-of-thought" overstates. What they have is a memory that intermediate steps could be written into and read back from (the Poisson-mode occupations), not the creation that grows the state.

## 3. The correspondence with dynamic programs holds in part

The book says the translation is exact against the dynamic programs that Feng et al. (2023) prove chain-of-thought can run, with the derivation tree as the program's graph. Their transitions have the form

$$
\mathrm{dp}(i) = f\big(n, i, s_{g(n,i)}, \mathrm{dp}(h(n,i))\big),
$$

where $\mathrm{dp}(i)$ is the state of subproblem $i$, $n$ the input length, $s$ the input tokens, and $g$ and $h$ pick a bounded number of input positions and earlier subproblems. The subproblems form a directed acyclic graph.

- **What holds.** One transition reads a bounded number of earlier states, as a v3-operator event of rank $r$ reads $r$ particles.
- **What does not.** The graph reuses subproblems. In edit distance the cell $(i, j)$ is read by the three cells $(i+1, j)$, $(i, j+1)$ and $(i+1, j+1)$. An LCFRS derivation is a tree, and the linearity condition of the reduction reads each particle exactly once ([MCS_Reduction_For_v3_Composite.md](../MCS_Reduction_For_v3_Composite.md), §3, "Linearity").
- **The consequence.** A tree can use a shared subresult only by deriving it again for each use. Unfolding edit distance's graph into a tree gives one leaf per path through the grid, a central Delannoy number, which grows as about $5.8^{n}$ (the base is $3 + 2\sqrt{2}$). The correspondence is exact for dynamic programs whose subresults are each used once; for the others the tree pays in size.

## 4. Holding the class at MCS is a trade-off

The book calls it "the right outcome" that more thinking steps keep the class at MCS, because MCS is the class established for human language and transformer chain-of-thought "overshoots" to P.

- **What is right about it.** MCS is the class the evidence assigns to the syntax of human languages. A model held there generates no construction outside it, so its derivations stay well formed.
- **What it leaves out.** MCS bounds the languages a grammar generates, not the computation reasoning needs. Multi-step arithmetic, search and planning need the serial depth that lifts transformer chain-of-thought to P (Feng et al. 2023; Merrill and Sabharwal 2024), and a chain held at MCS does not reach all of it. §11.6 of the book says as much for the CFL tier: without v3 the "thoughts" are stack pushes and pops, "strictly weaker than transformer chain-of-thought, which lifts to NL or P". MCS sits below P as well.
- **Reading.** Which side matters depends on the task. None of it is measured.

## 5. What changes in the book

The v6.3 edition makes these changes:

- §11.9.5 opens by saying it describes the composite, which no trained model implements, and its claims are stated in the conditional.
- "Two consequences" says the trained registers do not create particles, instead of "the v2 half without the v3 half"; §11.9.6 and the conclusion's Q10 say the same.
- The correspondence with dynamic programs is restated as in §3, the class as a trade-off as in §4, and the thought-trace paragraph and the take-away are shortened.
- The roadmap, §11.6, the chapter summary, the introduction and the conclusion carry the same scope.
