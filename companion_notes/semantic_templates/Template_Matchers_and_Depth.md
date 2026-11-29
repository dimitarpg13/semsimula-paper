# Template Matchers and Depth

**What this note is.** The pre-registration of the depth arms of the template-matcher test: the same premises and the same matchers on models that differ in the number of layers. It tests the author's conjecture that at eight layers a layer is close to its own flow, so the path a particle takes means more, and that more layers give a matcher a longer path to read. Written 2026-11-25, after the SR2-2B run was reported ([Template_Matchers_on_the_Dynamics_SR2_2B.md](Template_Matchers_on_the_Dynamics_SR2_2B.md)) and before any result of a depth arm was read.

**Status.** Calls TL1 to TL6 **confirmed by the author on 2026-11-25, as written; binding.** The extraction for G2 (prose, two layers, 0.5B tokens) was started on 2026-11-25, before the confirmation, and its files were not read before it. **G2 is reported** ([Template_Matchers_and_Depth_G2.md](Template_Matchers_and_Depth_G2.md)); its numbers make TL5 unreachable (§6 there). **Scored on 2026-11-25 with the four-layer model ([Template_Matchers_and_Depth_L4.md](Template_Matchers_and_Depth_L4.md)): TL4 and TL6 hit; TL1, TL2, TL3 and TL5 miss.** The flow gap was first computed with a replay bug, found while scoring and fixed before TL1 was scored (§1 of the L4 report).

---

## Contents

1. [The question](#1-the-question)
2. [The models](#2-the-models)
3. [What changes from the first run, and why](#3-what-changes-from-the-first-run-and-why)
4. [The readings](#4-the-readings)
5. [Calls, proposed](#5-calls-proposed)
6. [What the results would decide](#6-what-the-results-would-decide)
7. [Caveats](#7-caveats)
8. [Reproduce](#8-reproduce)

---

## The test at a glance

**What an item looks like.** The items are those of the dynamics test ([Template_Matchers_on_the_Dynamics.md](Template_Matchers_on_the_Dynamics.md)): 48 tokens of ordinary text, a blank line, and a premise that ends with "Therefore", built from 60 development and 60 test clauses. What matters most here is the wording. Each valid form comes in six conditional or six disjunctive wordings, and the hard score R1 reads each wording only after leaving it out of fitting. One development pair, "the road is closed" (clause 1) and "the mayor lies to voters" (clause 2), in seven of the twelve wordings:

```text
If the road is closed, then the mayor lies to voters. The road is closed. Therefore                        if-then, MP
The mayor lies to voters if the road is closed. The road is closed. Therefore                              q-if-p, MP
Provided that the road is closed, the mayor lies to voters. The road is closed. Therefore                  provided, MP
Either the road is closed or the mayor lies to voters. The road is not closed. Therefore                   either-or, DS1
The road is closed, or else the mayor lies to voters. The road is not closed. Therefore                    or-else, DS1
At least one is true: the road is closed or the mayor lies to voters. The road is not closed. Therefore    at-least-one, DS1
Unless the road is closed, the mayor lies to voters. The road is not closed. Therefore                     unless, DS1
```

The last line has the layout of the conditional wordings ("Provided that P, Q") but is filed with the disjunctions, since "unless P, Q" means "P or Q". The primary reading leaves it out of fitting and scoring (§3), so eleven wordings remain.

**What is read.** The models of the clean comparison are G2, with two layers, and L4, with four: both trained on prose for 0.5B tokens, with the same settings except the depth and, with it, the step (§2). The eight-layer prose model, SR2-NP-L8, gets calls of its own, written before its results land (§2). For every particle of a premise, the extraction keeps:
- **the states:** the state $h_{\ell}$ that enters each layer $\ell$, from the embedding $h^{(0)}$ on, and the state that leaves the last layer (after the reverse channel, where the model has one);
- **the displacement of each layer:** the state the layer's step produces before the layer-end LayerNorm, minus the state that entered;
- **the well-frame vector of each layer:** the particle's position among the layer's eight wells, as defined in [Template_Matchers_on_the_Dynamics.md](Template_Matchers_on_the_Dynamics.md), §3.

Each single vector feeds the same geometry matcher. Three joint readings put all layers side by side: **path** (the displacements), **wells** (the well frames) and **states** (the states after every layer). Each is compared with the embedding of the same model.

**The flow gap, step by step.** It asks how far a layer's one trained step lands from where the layer's own forces would carry the particle if the step were cut fine.
1. During the forward pass, keep what each layer's step received: the entry state, the previous position (which carries the velocity), the mass, the damping and the time step $\Delta t$.
2. Replay the step as $k$ substeps of length $\Delta t / k$, for $k$ = 1, 2, 4, 8 and 16. The context, the wells and the low-rank stiff part are held at their values at the first substep. The velocity is re-encoded for the shorter substep. The LayerNorm is applied once, at the end, and the displacement is read before it.
3. With $k = 1$ the replay reproduces the trained step (checked to within $10^{-4}$). With $k = 16$ it gives the reference, the layer's own flow. The reference has converged: on both models 8 substeps land within 0.004 of 16.
4. The gap $g_{\ell}$ of §1 is the distance from the trained step's end point to the 16-substep end point, divided by the length of the 16-substep displacement, median over tokens. It is read on 2,048 tokens of ordinary text and on the particles of one batch of 32 premise items.

On ordinary text, G2's layers have gaps of 0.236 and 0.045 (mean 0.140). L4's have 0.789, 0.019, 0.083 and 0.133 (mean 0.256). In L4's layer 0 the trained step points almost exactly along the flow (cosine 0.998) but ends 79% of the flow's displacement away from the flow's end point ([Template_Matchers_and_Depth_L4.md](Template_Matchers_and_Depth_L4.md), §2; [Template_Matchers_and_Depth_G2.md](Template_Matchers_and_Depth_G2.md), §2).

**What a result would show.** The conjecture is that a layer close to its flow moves each particle along the path its forces define, so that its displacement sums up that path, and that more layers give a matcher a longer path to read.
- **The gap falls with depth (TL1).** The four-layer step is half the two-layer one, so its mean gap should be lower.
- **The path closes in on the embedding on unseen wordings (TL2, TL3).** This is the reading in which the path fell short on SR2-2B.
- **Paraphrases at a fixed rate of near misses (TL4, TL6).** The 1% rule's threshold sits at a different operating point for each matcher, so paraphrases are also compared at the threshold at which 1% of near misses fire. Two matchers are then compared on how they rank premises, not on where their rule happens to cut.
- **Between models.** The clauses are the same at every depth, so the differences to the embedding are compared clause by clause.

**How this test connects to the others.** It extends the two-layer run on SR2-2B ([Template_Matchers_on_the_Dynamics.md](Template_Matchers_on_the_Dynamics.md)) along depth, with the same premises and matcher. The scored arms are reported in [Template_Matchers_and_Depth_G2.md](Template_Matchers_and_Depth_G2.md) and [Template_Matchers_and_Depth_L4.md](Template_Matchers_and_Depth_L4.md). The same premises, extracted again with every particle's state vector kept, are the data of task A ([Summary_State_Test.md](Summary_State_Test.md)), whose reader at "Therefore" is then used in B-logic.

## 1. The question

On SR2-2B, two layers, no reading of the evolution identified the logical forms better than the embedding. Layer 1, where the step is long and the particles leave the wells, read worst. Does the gap close with depth?

A layer's displacement is a better summary of a flow when the step is short. Let $\Delta_{\ell}$ be the trained displacement and $\Delta_{\ell}^{(16)}$ the one obtained by cutting the same step into 16 substeps with the context frozen. The wells are built from the context alone, so they are frozen with it. The low-rank stiff part, which the integrator moves exactly, is also held at its value at the first substep. That only splits the force: each substep still applies the full force at the current state, the frozen part exactly and the rest through the kick, so the substeps converge to the layer's own flow (on the models measured, 8 substeps land within 0.004 of 16). The velocity that enters the step is re-encoded for the shorter substep. The **flow gap** of a layer is

$$
g_{\ell} = \mathrm{median} \ \frac{\lVert \Delta_{\ell} - \Delta_{\ell}^{(16)} \rVert}{\lVert \Delta_{\ell}^{(16)} \rVert} ,
$$

zero when the layer moves its particles along its own flow. The conjecture says that $g_{\ell}$ falls with depth and that the readings of the path improve with it.

## 2. The models

| model | layers | tokens | text | role |
| --- | ---: | ---: | --- | --- |
| G2 | 2 | 0.5B | prose | the two-layer end of the clean comparison |
| L4 (prose) | 4 | 0.5B | prose | the four-layer end; the same settings except depth and, with it, the step |
| SO-CODE | 2 | code | code | weaker: English premises are outside the training text |
| L4-CODE, L8-CODE | 4, 8 | code | code | weaker, as above |

The prose pair has the live gradient path, the pair force and the reverse channel on. They are not SR2-2B's settings, so the depth question is read within the pair only. No eight-layer model was trained on this recipe; the eight-layer prose model is SR2-NP-L8, on the SR2 recipe without the pair force (below).

**Decided on 2026-11-25 (author).** The depth series is completed on the SR2 recipe **without the pair force**, at 0.5B tokens: SR2-NP-L8 first, then SR2-NP-L4 (SR2-NP's Cell 0 with only the number of layers changed, so the step is 1 and 2 at the same total time). The two-layer reference is the existing SR2-NP, which the agent extracts before they land. A pair-force twin at eight layers was first left until the eight-layer path is read; **the author asked the same day to settle the pair force's part sooner.** Two steps: on the CPU now, SR2 (with it) against SR2-NP (without it) at two layers, both 0.5B, both existing; on the GPU, SR2-L8 with the pair force trained right after SR2-NP-L8, as its twin. No 2B-token runs: the readings so far show no difference between 0.5B and 2B tokens that would justify the time (the logic figures, and the geometry matcher, where SR2-2B is not clearly ahead of SR2). The dynamics matchers have not yet been compared across tokens; the agent will extract SR2 at 0.5B to check it directly. These runs get their own calls, written before they land. SR2-NP-L8 was launched on 2026-11-27 on an A100 with 80 GB, alongside twin PB, ahead of PMX-K16-NP. Cell 0 is SR2-NP's with `LADDER_L = 8`. The first session trained with layer checkpointing on; the second, from step 23,365, with it off, which changes the speed only. CPU build check: tag `…xilive_sr2_L8probe_ob_untied_…_baoab_cfc_lowrank_lr0p0012_noattn` (no `idt` token at dt = 1), 76,594,057 parameters, 32,500 steps; one forward and backward 3.79 times SR2-NP's on the CPU. Its calls are written before results land.

## 3. What changes from the first run, and why

Two choices were made from the SR2-2B report, before any depth result.

1. **"Unless" is left out of fitting and scoring for the primary reading.** On SR2-2B it filled the hard set (§5.4 of the report). The twelve-wording numbers stay as a secondary reading with the same number of particles and the same dimension. Whether "unless" should be a form of its own is the author's ruling. **Discussion of 2026-11-25:** the author proposed filing it as a form of its own. The drawbacks, as the agent sees them: (a) it is not a new logical form, since "unless P, Q" is "if not P, then Q" and also "P or Q", so its templates would recognise a wording, not a form; (b) it would need two valid templates (the premise "not P" and the premise "not Q") and two fallacy kinds; (c) with one wording in its family, it can never be tested on an unseen wording, which is the test that matters, unless more wordings of the same form are added ("Q unless P", "except if", "if not P, then Q"); (d) its clouds rest on one wording instead of six. Leaving the confirmed calls as they are, it can be added as a further secondary reading. **Done the same day** as the third reading of the scoring script, before any depth result was read. Measured on SR2-2B it breaks the conditional templates on unseen wordings ([Connectives_With_a_Hidden_Negation.md](Connectives_With_a_Hidden_Negation.md)); it is kept only to follow the effect with depth.
2. **Paraphrases are also read at a fixed rate of near-miss fires** (1%), because the rule's threshold is a different operating point for each matcher (§5.5).

Everything else is unchanged: the same 60 development and 60 test clauses, the same search over the particles (1 to 8) and the dimension (6, 10, 15, 20, 25, 31).

## 4. The readings

Per model and per matcher: R1 (unseen wordings) without "unless" and with it, the paraphrases caught at the rule's threshold and at 1% near misses, and the threshold-free score. The matchers are the embedding (reference), every single layer's state, displacement and well-frame vector, and three joint ones:

- **path:** the displacements of all layers, concatenated;
- **wells:** the well-frame vectors of all layers;
- **states:** the states after all layers.

All differences are to the embedding **of the same model** and paired over the test clauses, with 95% intervals from 4,000 resamples. Between two models the differences are compared clause by clause, since the clauses are the same. The flow gap is read for every layer, on ordinary text and on premises.

## 5. Calls

Proposed and confirmed on 2026-11-25. A call hits when the point difference reaches the mark and, where an interval is named, its lower end is above zero. All are for the prose pair; the code arms have no calls yet.

| id | prediction | called |
| --- | --- | ---: |
| TL1 | the flow gap, averaged over the layers, on ordinary text is lower at four layers than at two | 85% |
| TL2 | the gap of **path** to the embedding on R1 is larger (more positive) at four layers than at two by at least 0.02, interval above zero | 30% |
| TL3 | at four layers **path** is at or above the embedding on R1 (point difference at or above zero) | 25% |
| TL4 | at four layers **path** beats the embedding on paraphrases at 1% near misses by at least 0.05, interval above zero | 20% |
| TL5 | the worst single displacement of layers 1 to 3 at four layers has R1 at least 0.10 above the displacement of layer 1 at two | 45% |
| TL6 | at four layers **states** beats the embedding on paraphrases at 1% near misses by at least 0.05, interval above zero | 40% |

**Reasoning.** TL1: the four-layer step is half the two-layer one at the same total time; the code models already show the fall. TL2 and TL3: on SR2-2B the gap was 0.036 below (path A, without "unless"). A shorter step moves the displacement of layer 1 closer to a flow, but the linear part of a displacement cannot change the matcher (§3.1 of the report), so the gap may not close. TL4: the displacement matcher ranked paraphrases as the embedding did on SR2-2B. TL5: the layer-1 reading breaks where the particles leave the wells; shorter steps may break it less. TL6: on SR2-2B the states beat the embedding at 1% near misses by 0.053, interval just above zero, and that was one of many readings.

**Not a call.** The wells matcher (it read worst on SR2-2B), the code models, and the flow gap on premises.

### Outcome (2026-11-25)

| id | measured | outcome |
| --- | --- | --- |
| TL1 | mean flow gap 0.256 at four layers, 0.140 at two | miss |
| TL2 | -0.084 (-0.095 to -0.073) | miss |
| TL3 | -0.089 | miss |
| TL4 | +0.121 (+0.072 to +0.173) | hit |
| TL5 | layer 3, 0.628, against 0.915 | miss |
| TL6 | +0.156 (+0.111 to +0.206) | hit |

The flow gap sits in layer 0 in both models; the later layers are already close to their flow at two layers. The paraphrase hits are bounded by a weaker embedding at four layers (§4 of the L4 report).

## 6. What the results would decide

- **TL1 hits and TL2 hits.** The conjecture is supported in the form tested here: a layer closer to its flow gives a path that reads better. The author would then train an eight-layer model on OpenWebText at 0.5B tokens, and not at 2B, since the readings of the dynamic landscape did not differ between 0.5B and 2B tokens (author, 2026-11-25).
- **TL1 hits and TL2 misses.** Depth brings the layer close to its flow without improving the signature, at four layers. The path would then need another reading (angles between successive displacements, time inside a well, the velocity).
- **TL1 misses.** The pair does not differ enough in step to test the conjecture.
- **TL6 hits.** The states carry paraphrase information beyond the words, with depth. It confirms or not the one post-hoc gain of SR2-2B.

## 7. Caveats

- One pair, one seed each, 0.5B tokens. The two models differ in the step and in depth at once, which the conjecture does not separate.
- The clauses were drafted by the agent and await the author's check.
- At four layers the path has twice the coordinates of SR2-2B's; the search may pick fewer particles for it.
- The differences between the two models are paired over clauses and do not include the training-seed spread.
- The reverse channel acts after the conservative stack. The states after the last layer include it, the displacements do not.

## 8. Reproduce

```text
debug/template_depth_test.py OUT FOLDER name=g2        # extraction, any depth
debug/template_depth_analysis.py OUT OUT g2            # scoring; checked on SR2-2B: reproduces the stored R1, R2 and
                                                       # fixed-rate paraphrases of matchers h0 and A exactly
debug/template_depth_analysis.py OUT OUT g2,l4         # with the comparison between depths
```
