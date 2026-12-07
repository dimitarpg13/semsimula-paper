# Hallucination at the Scale of Semantic Structures

**What this note is.** The plan for testing the energy signal where it was first proposed: as a detector of hallucination. CG8 ([Energy_Signal_and_Model_Errors.md](Energy_Signal_and_Model_Errors.md)) asked a narrower question, whether a token's energy predicts the model's next-token errors on validation text, and found that it adds nothing to the softmax entropy there. This note sets out why that result does not decide the hallucination question, and the order of work that would: identify the semantic structures first, then find the conditions under which the model hallucinates, detect each hallucination against a known answer, and only then compare the dissipation of the structures that hallucinate with that of the structures that do not, under the same conditions. Status 2026-12-07: steps 1 and 2 run as a feasibility test ([Capturing_Hallucinations_in_the_Models.md](Capturing_Hallucinations_in_the_Models.md)): all three models hallucinate on context-determined slots, beside faithful answers, in usable numbers. Step 0 is scored ([Semantic_Structure_Identification_Results.md](Semantic_Structure_Identification_Results.md)): at eight layers the models group a structure's particles only weakly over the whole state, but a few learned directions separate them, so step 3 takes its structures from the annotation. Step 3 has no calls and has not run.

**In brief.**
- **CG8 read the wrong event at the wrong scale for this question.** Its event is a wrong next token on human text. Most such errors are ambiguity, not hallucination. CG8 read the model under teacher forcing, not on its own continuation, and read single particles, while a hallucinated claim is a property of several particles together (§1).
- **The unit is the semantic structure.** A semantic structure is a collection of semantic particles that carries one unit of meaning: an entity mention, a noun chunk, a clause, a claim. A hallucination is a structure the model produces whose content its context or a known answer contradicts (§2).
- **Order of work.** Step 0 identifies the structures; step 1 searches for the conditions under which the model hallucinates; step 2 detects each hallucination; step 3 measures the dissipation of the structures under those same conditions, against what the output distribution already gives (§3).
- **Step 0 has two routes.** The external route, linguistic annotation aligned to the model's tokens, exists already (the SY annotation pipeline). The model-native route, the groupings the model itself forms, is a result of its own. At two layers the context field and the wells group noun-chunk members and no model binds coreference. At eight layers distance over the whole state barely groups any structure type (AUROC 0.46 to 0.58), while 12 to 32 learned directions separate noun-chunk members at 0.74 to 0.76 beyond word class (§4).
- **The conditions at this scale are context-grounded.** A 77M model trained on 0.53 billion tokens knows few facts, so closed-book questions give almost no correct answers and no contrast. Where the context fixes the answer (a name, a number or an attribute stated earlier), the model is sometimes right and sometimes wrong, and a wrong answer is the model's own failure, not ambiguity (§5).

## Contents

- [1. What CG8 did not test](#1-what-cg8-did-not-test)
- [2. Definitions](#2-definitions)
- [3. The order of work](#3-the-order-of-work)
- [4. Step 0: identifying the structures](#4-step-0-identifying-the-structures)
- [5. Step 1: the conditions](#5-step-1-the-conditions)
- [6. Step 2: detection](#6-step-2-detection)
- [7. Step 3: the measurement](#7-step-3-the-measurement)
- [8. What each outcome would mean](#8-what-each-outcome-would-mean)
- [9. Cost](#9-cost)

## 1. What CG8 did not test

CG8 scored the per-token energy anomaly against the softmax entropy for predicting a wrong top-1 next token, on 16,384 OpenWebText validation tokens, at the trained step. Its conditions differ from those of a hallucination in four ways.

| condition | CG8 | hallucination |
| --- | --- | --- |
| the event | a wrong next token, 65% of tokens, mostly genuine ambiguity of web text | a claim the context or the world contradicts, made where the answer is determined |
| the text | human text, read under teacher forcing: every state is driven by the true prefix | the model's own continuation, each state driven by the model's earlier choices |
| the scale | one particle at a time | a structure: the particles of a claim and the relation among them |
| the step | the trained step | the trained step (unchanged here) |

The sensitivity checks ([Energy_Signal_Sensitivity_Checks.md](Energy_Signal_Sensitivity_Checks.md)) show that CG8's null is not an artefact of a saturated event: a reading from outside the model's output, GPT-2's probability of the model's top-1 token, adds about 0.04 to 0.06 on the same tokens. So the per-particle energy does not track next-token errors. Whether the energy of a structure tracks hallucinated claims is a different question, and still open.

**Why the scale matters.** A hallucinated claim ("the treaty was signed in 1848" where the context said 1846) is made mostly of fluent, predictable particles. The error sits in one or two content particles and in their relation to the rest of the claim and to the context. Read particle by particle, the error competes with every other source of next-token uncertainty, and the relation is not read at all. Read at the scale of the claim, the readings can include what only a structure has: whether its particles converge on a common attractor, and what it costs to place one particle in another's landscape.

## 2. Definitions

**Semantic particle.** A token's state $h_{t,\ell}$ at position $t$ and layer $\ell$, with its semantic mass $m_t$ and velocity, as in the CG8 note (§2).

**Semantic structure.** A set $S$ of positions in one sequence whose particles together carry one unit of meaning. In the framework's terms a structure is a collection of semantic particles ([Hidden_States_Semantic_Tube_Geodesics_and_Semantic_Structures.md](../Hidden_States_Semantic_Tube_Geodesics_and_Semantic_Structures.md)). In practice the candidates are entity mentions, noun chunks, dependency subtrees, clauses, and claims (a subject, a relation and an object).

**Hallucination.** A structure the model produces whose content contradicts what its context states or a known answer, or that fills a slot the context determines with something the context does not support. Producing it requires free generation, or at least a slot the model fills itself.

**Readings of a structure.** Write $a_{t,\ell}$ for the signed mass-consistent energy anomaly of particle $t$ at layer $\ell$ (CG8 note, §2: the change of energy in the step plus the friction it should remove), $n$ for the number of particles in $S$, and $L$ for the number of layers. The proposed readings are:

- the aggregate anomaly, summed and at its largest,

$$
A_{\mathrm{sum}}(S) = \sum_{t \in S} \sum_{\ell = 1}^{L} \lvert a_{t,\ell} \rvert, \qquad A_{\max}(S) = \max_{t \in S} \sum_{\ell = 1}^{L} \lvert a_{t,\ell} \rvert ;
$$

- the coherence of the structure along depth: the spread of its particles about their centroid at each layer and how it changes, with $\bar{h}_{\ell}(S)$ the mean of the structure's states at layer $\ell$,

$$
D_{\ell}(S) = \frac{1}{n} \sum_{t \in S} \lVert h_{t,\ell} - \bar{h}_{\ell}(S) \rVert^{2}, \qquad C(S) = \frac{D_{L}(S)}{D_{1}(S)} ;
$$

- the binding energy: what it costs, on average, to place one particle of the structure in another's landscape, with $V_{\ell}(h; c_{t,\ell})$ the potential of particle $t$ at layer $\ell$ (CG8 note, §2) evaluated at another particle's state,

$$
B_{\ell}(S) = \frac{1}{n (n - 1)} \sum_{s \ne t} \Big( V_{\ell}(h_{s,\ell}; c_{t,\ell}) - V_{\ell}(h_{t,\ell}; c_{t,\ell}) \Big) .
$$

The binding energy is the similarity [Why_the_Well_Frame_Does_Not_Read_Meaning.md](../semantic_templates/Why_the_Well_Frame_Does_Not_Read_Meaning.md) proposes in its §10: it reads each particle in one landscape, not each in its own chart.

**The output reading of a structure,** the reference every reading must beat: the mean softmax entropy and the mean top probability over the structure's particles. As in CG8, a structure reading counts only for what it adds to these.

## 3. The order of work

```mermaid
flowchart TD
    S0["step 0: identify the structures (external annotation; the model's own groupings)"]
    S1["step 1: find the conditions under which the model hallucinates"]
    S2["step 2: detect each hallucination against a known answer"]
    S3["step 3: under the same conditions, compare the readings of hallucinated and faithful structures"]
    R["gain over the output reading, with an interval over prompts"]
    S0 --> S1
    S1 --> S2
    S2 --> S3
    S3 --> R
```

Steps 1 to 3 are the experiment; step 0 is its prerequisite, because a structure reading needs the structure's particles. The external route of step 0 is available now. The model-native route can run beside steps 1 and 2. If the model's own groupings turn out to recover the linguistic ones, step 3 can be repeated on them; that would be the version native to the framework.

## 4. Step 0: identifying the structures

The design of step 0, with the measurements of membership, of the smallest subspace a structure occupies and of its shape, is in [Semantic_Structure_Identification.md](Semantic_Structure_Identification.md). In outline:

**The external route.** The SY annotation (`notebooks/conservative_arch/scaleup/sync/sy_annotate.py`, run in its own environment `~/.venvs/sy-annotate`) decodes sequences of GPT-2 tokens and labels every token with its word, part of speech, syntactic head, noun chunk, named entity and coreference cluster (spaCy and fastcoref). Its byte-exact alignment gives each token the label of the word that contains its first non-space character. Clauses and claims follow from the dependency heads. Nothing here needs new code, only a run on the new tokens.

**The model-native route.** The question is whether the particles of one structure belong together in the model's own state: whether they fall into one cluster of the context field, occupy the same Poisson-mode wells, or settle toward a common attractor. What is known comes from the synchronization programme on two-layer models ([Synchronization_Tests_SY.md](../depth_ladder/Synchronization_Tests_SY.md)):
- the couplings synchronize tokens, but not along linguistic structure by the registered criteria;
- the context field groups the members of noun chunks, and this is not an artefact of next-word prediction;
- at layer 1 the wells bind noun-chunk members (PMX +0.044, PM1 +0.026);
- the matched GPT-2 forms the same grouping by another mechanism;
- no model binds coreference.

**At eight layers** ([Semantic_Structure_Identification_Results.md](Semantic_Structure_Identification_Results.md)). Over all 384 whitened directions, particles of one structure are no closer than particles of different structures at the same distance, for noun chunks, entities, clauses and coreference chains, in both Gen 3 models and in FF14. In a learned subspace of a few directions they are told apart on held-out text, increasingly along depth, and about three-quarters of the noun-chunk separation survives matching the word classes. The noun-chunk directions lie nearer the read-out than the wells; the coreference directions lie in the wells' stiff span.

**What step 0 decides.** If the eight-layer models group the particles of noun chunks, entities or clauses, step 3 can use the model's groupings; if not, it uses the external ones, and a structure reading is then a reading of linguistic units through the model's dynamics. They do not group them by distance, so step 3 uses the external structures (the slot and the stated value), with the learned directions and the stiff span as two projections in which to read the energy.

## 5. Step 1: the conditions

**What a contrast needs.** Hallucinated and faithful structures must both occur, under conditions matched closely enough that the difference between them is the hallucination, not the prompt.

**Closed-book facts do not give that contrast at this scale.** The models have 77M parameters and were trained on 0.53 billion tokens, so for almost every factual question the answer is wrong: there are no faithful structures to compare against.

**Context-grounded slots do.** Where the context states the answer, the model must carry it forward, and at this scale it sometimes does and sometimes does not. Two sources:
- **Natural text.** `copy_split.py` already classifies each target token by what the context offers: *first* (the target does not occur earlier in the window), *repeat* (it occurs earlier, not after the current token) and *induction* (the pair of current token and target occurs earlier). A repeat or induction target at a named entity or a number is a context-determined slot. A wrong prediction there is the model's own failure to carry the information forward.
- **Synthetic prompts.** Templates that state an attribute and later ask for it ("Anna Petrova, born in Varna, … Petrova was born in"), varied over entities, attributes, distances and distractors. These give exact control of the condition and the answer.

**Free generation.** A hallucination happens in the model's own continuation. The slot test can run both ways: teacher-forced (the slot's prediction given the true prefix) and free (the model generates the span, greedy and sampled). The free condition is the one the original proposal described.

**What the feasibility run found.** On 480 prompts, SR2-NP-L8 writes the stated value 143 times and a specific wrong value 71 times; L8-PMX-K16-NP 128 and 93; FF14 137 and 151. The most common invention is " the United States" for a stated birthplace. More than half of the Gen 3 models' answers write no value at all. At names and numbers that natural text already holds, all three models are right about half the time and write a wrong value 75 to 82 times in 32,768 tokens ([Capturing_Hallucinations_in_the_Models.md](Capturing_Hallucinations_in_the_Models.md), §4).

## 6. Step 2: detection

For a context-grounded slot the answer is known, so detection is exact: the produced span matches the value the context stated, or it does not. A span that matches another value from the context (a distractor) is a confusion, and a span that matches nothing in the context is an invention; they are kept apart, since the dynamics of the two may differ.

**The room check.** Before any energy reading, the structure-level event must leave room for information beyond the output. The check repeats the headroom test of [Energy_Signal_Sensitivity_Checks.md](Energy_Signal_Sensitivity_Checks.md) at the structure scale: a reference model's reading of the same slot (GPT-2's probability of the model's answer) added to the output reading. If even that adds nothing, the event is not a test of any internal signal.

## 7. Step 3: the measurement

**The score.** As in CG8: the gain in AUROC, for separating hallucinated from faithful structures, of a logistic regression on the output reading together with a structure reading, over the output reading alone. Folds and the bootstrap run over prompts (synthetic) or sequences (natural text), never over structures, since structures of one prompt share their context.

**Matched conditions.** Comparisons run within prompt families: same template, same slot position, same answer length. The distance between the statement and the slot, and the presence of a distractor, enter as strata, not as noise.

**Blindness.** CG8's tokens have been read, by CG8 and by the sensitivity checks. Step 3 runs on fresh text and fresh prompts. The structure readings are written to file without a score, as CG8's `signals` mode did, and the calls are confirmed before the score is computed.

**The readings scored.** The aggregate anomaly ($A_{\mathrm{sum}}$, $A_{\max}$), the coherence $C(S)$, the binding energy $B_{\ell}(S)$ at a layer fixed in advance, and, as a token-scale comparison, the anomaly of the slot's own particle.

## 8. What each outcome would mean

| outcome | reading |
| --- | --- |
| the room check fails | the slot event is decided by the output alone; no internal signal can be tested on it |
| a structure reading gains, the slot particle's own anomaly does not | the hallucination is visible at the scale of the structure and not of the particle: the case this note argues for |
| the slot particle's anomaly gains as much as the structure readings | the scale was not the obstacle; the event was (context-grounded slots, not web-text ambiguity) |
| gains only in free generation | the signal reads the model's drift on its own continuation, which teacher forcing hides |
| no reading gains, room check passed | the energy does not mark hallucinations on these models at the trained step, at either scale |

## 9. Cost

Everything runs on the CPU of machine A.
- **Step 0.** The external annotation takes minutes. The model-native binding on two eight-layer models takes hours, with the SY instruments.
- **Steps 1 and 2.** Building the prompt set is the main work; the model runs are inference on a few thousand prompts.
- **Step 3.** The per-particle readings come from the CG8 probe. The coherence needs the states, and the binding energy needs one potential evaluation per pair of particles in a structure. Both are small for structures of a few tokens.
