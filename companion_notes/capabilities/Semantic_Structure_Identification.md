# Semantic Structure Identification: Membership, Shape and Subspace

**What this note is.** The design of step 0 of [Hallucination_at_the_Scale_of_Semantic_Structures.md](Hallucination_at_the_Scale_of_Semantic_Structures.md). The question is which semantic particles belong to the same semantic structure in a trained conservative model, and what geometry the structure has there: how close its particles are, what shape they form, and the smallest subspace of the state space in which the structure still holds together. It defines the measurements, the data, the controls and what each answer would decide. Status 2026-12-07: calls SI1 to SI6 confirmed and scored on SR2-NP-L8, L8-PMX-K16-NP and FF14 (SI2, SI3, SI5 hit; SI1, SI4, SI6 miss); the results, with a part-of-speech control added after scoring, are in [Semantic_Structure_Identification_Results.md](Semantic_Structure_Identification_Results.md).

**In brief.**
- **Three questions, in order.** Membership: are the particles of one linguistic structure (noun chunk, entity, clause) closer in the model's state than distance-matched particles of different structures? Subspace: what is the smallest number of directions that keeps them apart? Shape: inside that subspace, does a structure form a ball, a line or a hub around its head, and how does that change along depth (§2 to §4)?
- **The minimum subspace, defined operationally.** The directions are ranked by how much more they separate unrelated pairs than related ones, learned on some sequences and tested on others. The minimum dimension is the smallest number of leading directions whose held-out separation comes within 0.01 in AUROC of the best over all subspace sizes (§3).
- **Whose subspace.** Principal angles compare the structure's subspace with three of the model's own: the stiff directions of the wells, the context field, and the read-out (prediction geometry). Small angles to the wells would mean the structures live where the landscape has curvature (§5).
- **Data in hand.** The 200 SY sequences of 512 tokens are already annotated: 21,132 noun chunks (13,352 of two or more tokens), 7,350 named entities (4,240 of two or more tokens), dependency heads and coreference clusters, aligned to the GPT-2 tokens (§6).
- **What is known.** At two layers the context field and the wells group noun-chunk members, the matched GPT-2 does too, and no model binds coreference ([Synchronization_Tests_SY.md](../depth_ladder/Synchronization_Tests_SY.md), §5). Nothing is measured at eight layers, and nothing about subspace or shape anywhere.

## Contents

- [1. Definitions](#1-definitions)
- [2. Membership](#2-membership)
- [3. The minimum subspace](#3-the-minimum-subspace)
- [4. Shape](#4-shape)
- [5. Alignment with the model's own subspaces](#5-alignment-with-the-models-own-subspaces)
- [6. Data, models and controls](#6-data-models-and-controls)
- [7. What each answer would decide](#7-what-each-answer-would-decide)
- [8. Calls](#8-calls)
- [9. Cost](#9-cost)

## 1. Definitions

**States.** $h_{t,\ell}$ is the state of the particle at position $t$ after layer $\ell$ (layer 0 is the embedding), in a model of width $d = 384$.

**Centred and whitened states.** LayerNorm puts the states on a sphere and leaves a direction shared by all tokens. As in the SY programme (design note, §3.1), each state is normalised and the sequence mean of the normalised states is subtracted, giving $x_{t,\ell}$. The residual streams of language models are also strongly anisotropic, with a few directions of large variance that would dominate any ranking of directions. So the centred states are whitened by the covariance $\Sigma_{\ell}$ of $x_{t,\ell}$ over all tokens of the training sequences:

$$
z_{t,\ell} = \Sigma_{\ell}^{-1/2} x_{t,\ell} .
$$

**Structures.** A structure $S$ is a set of positions in one sequence that the annotation puts in one unit: a noun chunk, a named entity, a clause (a verb with its dependency subtree), or a coreference chain. A structure *type* is one of these kinds.

**Related and unrelated pairs.** A related pair $(s, t)$ is two positions of one structure belonging to different words, so that the pieces of a single word split by the tokenizer do not count as a structure. For each related pair, an unrelated pair is drawn from the same sequence at the same token distance $\lvert s - t \rvert$, with its two positions in different structures of the same type. Nearby tokens are both more often related and more often similar, so the distance match is what makes the comparison fair, as in SY. Pairs of identical tokens are excluded, since SY's one coreference hit was the same word repeated. The largest distance considered is 16 tokens for noun chunks and entities, 32 for clauses and 511 for coreference chains, and at most 40,000 related pairs are kept per type (a uniform subsample).

**Pair difference.** $\Delta_{st} = z_{s,\ell} - z_{t,\ell}$.

## 2. Membership

The membership test asks whether related particles are closer than unrelated ones at the same distance. Its score is the AUROC of the negative pair distance $-\lVert \Delta_{st} \rVert$ for telling related pairs from unrelated ones. A score of 0.5 means no grouping. It is computed per structure type and per layer, from the embedding to the last layer, so the grouping the dynamics add can be separated from what the embedding already holds.

The SY binding contrast measured something narrower: the part of the grouping the coupling makes, against a replay with the coupling replaced by its mean. Here the question is whether the grouping exists in the state at all, whatever made it. The coupling attribution can follow for the structure types that pass.

## 3. The minimum subspace

**The directions.** With $M_{R}$ and $M_{U}$ the mean of $\Delta \Delta^{\top}$ over related and over unrelated pairs of the training sequences, the directions that separate the two kinds best are the solutions of the generalised eigenproblem

$$
M_{U} v = \lambda M_{R} v ,
$$

ordered by $\lambda$ from the largest. Along a direction with large $\lambda$, unrelated pairs are spread far apart while related pairs stay close. $P_k$ is the projection onto the first $k$ directions.

**The held-out score.** On the held-out sequences, $\mathrm{AUROC}(k)$ is the membership score of section 2 computed with $\lVert P_k \Delta_{st} \rVert$ in place of $\lVert \Delta_{st} \rVert$. Learning the directions on one set of sequences and scoring on another keeps the score from rewarding directions fitted to noise. Folds run by sequence, five of them, as in CG8.

**The minimum dimension** of a structure type at layer $\ell$ is

$$
k^{\ast} = \min \lbrace k : \mathrm{AUROC}(k) \ge \max_{j} \mathrm{AUROC}(j) - 0.01 \rbrace .
$$

It is reported with a bootstrap interval over sequences, beside the full-width score. Two checks go with it. The first is the participation ratio of $M_R$, $(\mathrm{tr} M_R)^{2} / \mathrm{tr}(M_R^{2})$, the number of directions the within-structure spread occupies. The second is the score of $k^{\ast}$ random directions, the baseline a small $k^{\ast}$ must beat.

**Why this definition.** A structure "exists" in a subspace if its particles can still be told together from unrelated particles there. Variance alone would not do: the directions in which a structure's particles vary most are not the ones that hold it together.

## 4. Shape

The shape is read in the subspace $P_{k^{\ast}}$, for structures of three or more particles from different words.

- **Spread spectrum.** With $\lambda_1 \ge \lambda_2 \ge \dots$ the eigenvalues of the structure's own covariance in $P_{k^{\ast}}$, the linearity $\lambda_1 / \sum_i \lambda_i$ separates a line (near 1) from a ball (near $1/(n-1)$ for $n$ particles). The pooled distribution over structures of each size is reported against shuffled structures of the same size.
- **Order.** The Spearman correlation between a particle's position within the structure and its coordinate on the structure's first direction. If it is high, the structure is a path: its particles are laid out in reading order, like a short trajectory.
- **The head.** The head's distance to the structure's centroid divided by the mean distance of the other particles. Below 1 the head is a hub at the centre; above 1 it stands apart.
- **Along depth.** Each of these per layer, plus the contraction $D_{\ell}(S) / D_{0}(S)$ of the structure's spread (the coherence of the hallucination plan, §2). This shows whether the dynamics draw structures together, stretch them into paths, or leave them as the embedding placed them.

## 5. Alignment with the model's own subspaces

The principal angles between $P_{k^{\ast}}$ and three subspaces of the model say where the structure lives. Each is compared with the angles a random subspace of the same size would have, for which the mean squared cosine is $k^{\ast} / d$.

- **The wells' stiff directions.** The mode solve gives, at each layer and for each particle, the low-rank stiff part of its landscape (the directions the exact damped flow integrates). Their span is pooled over the structure's particles. Small angles mean the structures live where the landscape has curvature, which is what the framework expects of meaning carried by wells.
- **The context field.** The leading eigenvectors of the covariance of the context channels' states over tokens and channels, through which SY found the noun-chunk grouping at two layers.
- **The read-out.** The leading right singular directions of the output head, with its rows centred first, since a shift common to every logit leaves the softmax unchanged. Small angles here would mean the grouping is prediction geometry: particles that predict similar continuations, as SY found for head–dependent pairs.

## 6. Data, models and controls

**Data.** The 200 SY sequences of 512 OpenWebText tokens (`notebooks/conservative_arch/scaleup/sync/sy_cache/`: the tokens in `sy_tokens.npz`, the annotation in `sy_annotation.npz`). They were read before only by two- and four-layer models and the matched GPT-2. Clauses are built from the dependency heads; nothing needs re-annotating.

**Models.** SR2-NP-L8 and L8-PMX-K16-NP (Gen 3, eight layers), and FF14, the matched GPT-2 at the same width, read at its residual stream after each block. FF14 says whether the subspace and the shape are particular to the conservative dynamics or common to language models of this size.

**Controls.**
- **Shuffled structures:** random spans with the size and position distribution of the real ones. They must give a score of 0.5 and no shape.
- **Layer 0:** the embedding, where particles of one structure may already be close because of what the words are. The dynamics' contribution is the change from layer 0.
- **Lexical identity:** pairs of the same token type are excluded or reported apart, since SY's one coreference hit turned out to be the same word repeated.

**Memory.** The states of 102,400 tokens at nine layers and width 384 take 1.4 GB in float32 per model. They are processed one layer at a time.

## 7. What each answer would decide

| answer | meaning for the energy question |
| --- | --- |
| membership at chance at eight layers, for every structure type | the model does not group the particles of structures; a structure reading in the hallucination test must use the external annotation |
| membership holds, with a small minimum dimension aligned with the wells' stiff directions | structures live in the landscape's curvature; the structure's energy and binding energy are read in their natural subspace, and the hallucination test can use the model's own groupings |
| membership holds, aligned with the read-out | the grouping is prediction geometry; the energy readings add little beyond the output reading by construction |
| membership holds in FF14 with the same minimum dimension and shape | the geometry is common to language models of this size; the conservative design adds the energy that can be read on it, not the structures |

The shapes are descriptive in every case. They are what the semantic templates programme needs: a template matched to a structure needs to know whether the structure is a point, a path or a hub.

## 8. Calls

Proposed and confirmed 2026-12-07, before any score was computed. The states and pairs are written by the `states` and `pairs` modes of `debug/structure_geometry.py` without a score; the `score` mode runs only after confirmation. "The last layer" is layer 8 of the Gen 3 models and the input of FF14's final LayerNorm. An interval is the 95% bootstrap interval over sequences.

| call | models | prediction | called |
| --- | --- | --- | --- |
| SI1 | SR2-NP-L8, L8-PMX-K16-NP | noun-chunk membership at the last layer: AUROC at least 0.55, interval above 0.5 | 75% |
| SI2 | SR2-NP-L8, L8-PMX-K16-NP | coreference membership (identical tokens excluded): AUROC below 0.55 at every layer | 70% |
| SI3 | SR2-NP-L8, L8-PMX-K16-NP | the minimum subspace of noun chunks at the last layer has at most 48 of the 384 directions | 60% |
| SI4 | SR2-NP-L8 | at layers 1 to 7 the noun-chunk subspace is closer to the wells' stiff span than to the read-out (higher mean squared cosine), and closer than random | 40% |
| SI5 | FF14 against SR2-NP-L8 | noun-chunk membership at the last layer within 0.02 of each other | 55% |
| SI6 | SR2-NP-L8, L8-PMX-K16-NP | noun-chunk membership rises by at least 0.02 from layer 0 to the last layer | 60% |

Scored 2026-12-07 ([Semantic_Structure_Identification_Results.md](Semantic_Structure_Identification_Results.md), §2): SI2, SI3 and SI5 hit; SI1, SI4 and SI6 miss.

The priors come from the synchronization programme (noun-chunk grouping in every two-layer arm and in GPT-2, no coreference binding) and from the smoke run's spectra (the pooled stiff span occupies about 35 to 45 directions), which say nothing about membership. The shapes are descriptive and carry no call.

## 9. Cost

Inference on the CPU of machine A: one forward pass per model over the 200 sequences, keeping the states and the stiff directions per layer. Then generalised eigenproblems of size 384, one per structure type, layer and fold. A few hours per model in all, one model at a time, with the peak memory estimated before the run.
