# Semantic Structure Identification: Results at Eight Layers

**What this note is.** The results of step 0 of [Hallucination_at_the_Scale_of_Semantic_Structures.md](Hallucination_at_the_Scale_of_Semantic_Structures.md), measured as designed in [Semantic_Structure_Identification.md](Semantic_Structure_Identification.md). The question is whether the particles of one semantic structure (a noun chunk, a named entity, a clause, a coreference chain) belong together in a trained model's state, in which subspace, and with what shape. The calls SI1 to SI6 were proposed and confirmed on 2026-12-07 before any score was computed. One control was added after they were scored, and is reported as such (§5). Status 2026-12-07: scored on SR2-NP-L8, L8-PMX-K16-NP and FF14, the matched GPT-2.

**In brief.**
- **Three of the six calls hit.** SI2 (coreference stays below 0.55; SR2-NP-L8 by 0.0001), SI3 (12 directions suffice for noun chunks at the last layer) and SI5 (FF14 within 0.005 of SR2-NP-L8) hit. SI1 (noun chunks 0.517 and 0.504, not 0.55), SI4 (the stiff span beats the read-out at four of seven layers) and SI6 (L8-PMX-K16-NP rises 0.017) miss (§2).
- **Distance over the whole state barely groups a structure.** Over all 384 whitened directions, particles of one structure are no closer than particles of different structures at the same distance: AUROC 0.46 to 0.58 for every structure type, layer and model. Noun chunks and clauses fall below 0.5 at middle layers, because a structure joins different kinds of words (§3).
- **A few directions do.** Learned on four-fifths of the sequences and tested on the rest, 4 to 16 of the 384 directions, most often 6, separate related from unrelated pairs. Their AUROC rises along depth: for noun chunks from 0.61 at the embedding to 0.85 at layer 7 in both Gen 3 models, for entities to 0.77, clauses to 0.70 and coreference to 0.66. The same number of random directions gives 0.48 to 0.55 (§4).
- **Part of it is word class, most of it is not.** With the unrelated pairs matched on the parts of speech of both tokens, the full-width reading of noun chunks rises above chance (0.52 to 0.55 from layer 1). The few-direction reading falls to 0.74 to 0.76 at layer 7 and needs 12 to 32 directions, most often 16 to 24. About three-quarters of its margin over chance survives, 70 to 76% (§5).
- **The structures are held together in a few directions, not confined to them.** The spread within a structure fills about 300 of the 384 whitened directions. A structure differs from unrelated tokens in a small subspace and varies freely in the rest (§4).
- **No shape beyond what random spans have.** In that subspace a structure's particles form no more of a line, and no more of a hub around the head, than random spans of the same length do. Along depth the noun chunks contract by a fifth, from wider than random spans at the embedding to exactly as wide at the last layer (§6).
- **Where the subspace lies.** The noun-chunk directions overlap the wells' stiff span at about ten times chance in both Gen 3 models, but that overlap is the word-class part: under the control it falls to 1.1 to 3.2 times, below the read-out's 2.3 to 5.3. The coreference directions stay in the stiff span under the control, at 5 to 39 times chance (§7).
- **The transformer is the same or stronger.** FF14 separates noun chunks at 0.93 at layer 6 (0.88 under the control) and loses part of it in its last two layers. The Gen 3 models grow steadily to layer 7 (§4).
- **For the hallucination test.** Structures can't be read off the state by distance. A structure-level energy reading has to take its structures from the annotation, or from a learned projection, whose word-class share is now measured (§8).

## Contents

- [1. What was run](#1-what-was-run)
- [2. The calls](#2-the-calls)
- [3. Membership over the whole state](#3-membership-over-the-whole-state)
- [4. The minimum subspace](#4-the-minimum-subspace)
- [5. The part-of-speech control](#5-the-part-of-speech-control)
- [6. Shape](#6-shape)
- [7. Alignment with the model's own subspaces](#7-alignment-with-the-models-own-subspaces)
- [8. What it means](#8-what-it-means)
- [9. Limits](#9-limits)
- [10. Files](#10-files)

## 1. What was run

**Data.** The 200 SY sequences of 512 OpenWebText tokens and their annotation (spaCy noun chunks, entities, parts of speech and dependency heads, fastcoref chains), as in the design note §6. The pairs follow its §1. A related pair is two tokens of one structure from different words, with different token ids; coreference pairs come from different mentions. Each related pair has an unrelated partner from the same sequence at the same token distance, with its two tokens in different structures of the same type.

| structure type | structures (two or more words) | of three or more words | related pairs | median distance (tokens) |
| --- | ---: | ---: | ---: | ---: |
| noun chunk | 12,157 | 6,300 | 39,248 | 2 |
| named entity | 2,891 | 1,924 | 8,591 | 3 |
| clause | 10,346 | 9,299 | 40,000 (subsample) | 6 |
| coreference chain | 2,159 | 1,843 | 40,000 (subsample) | 86 |

**States.** For each model, each token's state at layer 0 (the embedding) and after each of the eight layers, divided by its norm, with the sequence mean subtracted. For FF14 these are the residual stream at the input of each block and of the final LayerNorm. On every model the capture left the logits bit for bit unchanged. On the Gen 3 models the head applied to the captured last state reproduces them exactly.

**Readings.** All as defined in the design note:
- the membership AUROC of the negative whitened pair distance over all 384 directions (§2 there);
- the held-out AUROC of the $k$ leading generalised eigenvectors of the unrelated against the related pair scatter, the minimum dimension $k^{\ast}$, and its bootstrap interval (§3 there);
- the shape readings (§4 there) and the principal angles to the model's subspaces (§5 there).

Directions are learned on four folds of sequences and scored on the fifth, and intervals come from 200 bootstrap resamples of the sequences. The AUROC of the unwhitened distance is reported beside the registered one, as a descriptive reading.

**Changes made after the confirmation, before the first score.** Shapes are read on structures of three or more words (the code had counted tokens). The random baseline of the alignment is $k^{\ast}/d$, as the design note states. The contraction of a structure's spread along depth, promised in the design note §4, was added. The bootstrap uses an exact weighted AUROC, identical to scikit-learn's to $10^{-16}$ including ties and about twenty times faster.

**Cost.** About ten minutes per model on machine A's CPU, peak memory 3.9 GB.

## 2. The calls

"The last layer" is layer 8 of the Gen 3 models and the input of FF14's final LayerNorm. Membership is the registered full-width reading.

| call | prediction | measured | outcome |
| --- | --- | --- | --- |
| SI1 | noun-chunk membership at the last layer at least 0.55, interval above 0.5, both Gen 3 models | SR2-NP-L8 0.517 (0.504 to 0.531), L8-PMX-K16-NP 0.504 (0.487 to 0.519) | miss |
| SI2 | coreference membership below 0.55 at every layer, both Gen 3 models | largest 0.5499 (SR2-NP-L8, layer 4) and 0.5491 (L8-PMX-K16-NP, layer 8) | hit, narrowly |
| SI3 | noun chunks' minimum subspace at the last layer at most 48 directions, both Gen 3 models | 12 (interval 8 to 16) and 12 (12 to 16) | hit |
| SI4 | SR2-NP-L8, layers 1 to 7: the noun-chunk subspace closer to the stiff span than to the read-out, and closer than random | closer than random at every layer; closer to the stiff span than to the read-out at layers 2 to 5 only, not at 1, 6 and 7 | miss |
| SI5 | FF14 and SR2-NP-L8 within 0.02 on noun-chunk membership at the last layer | 0.512 against 0.517 | hit |
| SI6 | noun-chunk membership rises at least 0.02 from layer 0 to the last layer, both Gen 3 models | SR2-NP-L8 from 0.488 to 0.517 (a rise of 0.029), L8-PMX-K16-NP from 0.488 to 0.504 (0.017) | miss |

SI2's hit is by the letter: coreference membership is above 0.5 at every layer, with intervals that exclude 0.5 and reach 0.56. Coreference chains are grouped weakly, not absent, at about the size the call's threshold sat at.

## 3. Membership over the whole state

![Membership along depth for the four structure types and three models: the registered full-width reading (top) and the held-out reading in the k* separating directions (bottom); dashed, the part-of-speech-matched control of §5](../figures/structure_geometry/sg_membership.png)

**The registered reading is near chance everywhere** (top row). Noun chunks range from 0.469 to 0.517 in the Gen 3 models and from 0.493 to 0.535 in FF14. Entities range from 0.52 to 0.58, clauses from 0.46 to 0.52 and coreference chains from 0.52 to 0.56. Without whitening the readings differ by up to 0.08 and range from 0.48 to 0.63, the same story.

**Below chance means mixed word classes.** Clauses lie below 0.5 at every layer of both Gen 3 models, with intervals below 0.5, and so do SR2-NP-L8's noun chunks at layers 5 and 6 (0.470 and 0.469): their particles are further apart than unrelated particles at the same distance. A noun chunk joins a determiner or an adjective to a noun. The unrelated pairs at the same distance more often join two nouns, or a noun to the next chunk's determiner, and particles of the same word class sit closer. Section 5 confirms this.

## 4. The minimum subspace

![Noun chunks: held-out AUROC of the k leading separating directions at the last layer, k* circled (left), and k* along depth (right); dashed, the part-of-speech-matched control](../figures/structure_geometry/sg_subspace.png)

**The separation sits in a few directions.** At the last layer the held-out AUROC of noun chunks rises from 0.62 to 0.64 with one direction to 0.79 to 0.82 with 12 to 16. It then falls back to the full-width value at 384 (left panel). The few separating directions are diluted by the hundreds in which related and unrelated pairs look alike, which is why the full-width reading of §3 sees almost nothing.

**The minimum dimension falls after the embedding** (right panel). At the embedding $k^{\ast}$ is 64 for noun chunks in all three models. From layer 1 on it lies between 4 and 16 in both Gen 3 models for every structure type, most often 6.

**The held-out AUROC in the $k^{\ast}$ directions rises along depth** (bottom row of the membership figure):

| model | noun chunks: embedding, peak, last layer | entities | clauses | coreference |
| --- | --- | --- | --- | --- |
| SR2-NP-L8 | 0.615, 0.847 (layer 7), 0.817 | 0.606, 0.765 (5), 0.718 | 0.627, 0.699 (7), 0.693 | 0.580, 0.660 (6), 0.650 |
| L8-PMX-K16-NP | 0.610, 0.843 (7), 0.808 | 0.606, 0.776 (6), 0.729 | 0.627, 0.697 (8), 0.697 | 0.579, 0.646 (7), 0.645 |
| FF14 | 0.605, 0.927 (6), 0.786 | 0.601, 0.864 (6), 0.704 | 0.629, 0.760 (6), 0.687 | 0.578, 0.690 (6), 0.648 |

The same number of random directions gives 0.48 to 0.55 at every layer, so the separation belongs to the learned directions.

**The two Gen 3 models are nearly identical.** L8-PMX-K16-NP's pair-mode wells change none of these readings by more than 0.04.

**FF14 differs in its course.** It does little in its first two blocks (noun chunks 0.61 at layers 0 to 2). It jumps at its third block, to 0.82 with a single direction (layers 2 and 3 have $k^{\ast} = 1$). It peaks above the Gen 3 models at layers 4 to 6, then loses a third of its margin in the last two blocks, ending below them on noun chunks and entities.

**The structure is not confined to the subspace.** The participation ratio of the related pairs' scatter, the number of whitened directions the spread within a structure occupies, is about 300 of 384 for noun chunks, 230 for entities, 350 for clauses and 210 to 260 for coreference chains. Particles of one structure vary in nearly every direction, as unrelated particles do. What sets them apart is a small number of directions in which they agree.

## 5. The part-of-speech control

**Why.** Sections 3 and 4 compare related pairs with unrelated pairs at the same distance, but not with the same word classes. If within-chunk pairs are mostly determiner and noun while cross-chunk pairs are mostly noun and noun, a distance or a learned projection can separate them by word class alone. That would say nothing about grouping.

**What.** Each related pair is matched by an unrelated pair at the same token distance whose two tokens carry the same universal part-of-speech tags in the same order. The partner comes from any sequence of the same fold, so the held-out scoring stays clean. A related pair with no such partner is dropped. The code is the `pairs_pos` mode of `structure_geometry.py`. The control was added after the calls were scored and decides no call.

**The confound is real for noun chunks.** 43% of their related pairs have no partner: a determiner followed by a noun at distance one, the commonest pair inside a chunk, rarely crosses a chunk boundary. For clauses and coreference fewer than 7% are dropped, for entities 40%. The kept pairs are biased toward word-class pairs that occur both inside and across structures, such as noun compounds and adjective–noun pairs at distance two or more.

**What survives** (dashed lines in the membership figure):

| model | noun chunks, full width, layer 8 | noun chunks, minimum subspace, layer 7 | clauses, minimum subspace, layer 8 | coreference, minimum subspace, layer 8 |
| --- | --- | --- | --- | --- |
| SR2-NP-L8 | 0.517, matched 0.554 | 0.847, matched 0.763 | 0.693, matched 0.649 | 0.650, matched 0.675 |
| L8-PMX-K16-NP | 0.504, matched 0.539 | 0.843, matched 0.740 | 0.697, matched 0.650 | 0.645, matched 0.668 |
| FF14 | 0.512, matched 0.552 | 0.865, matched 0.796 | 0.687, matched 0.634 | 0.648, matched 0.672 |

- **Full width.** With word class matched, the registered reading of noun chunks and clauses moves above 0.5 at every layer, clauses barely (0.50 to 0.52). Noun chunks reach 0.52 to 0.55 from layer 1 in the Gen 3 models, with intervals above 0.5 from layer 1 or 2. It rises along depth: SR2-NP-L8 from 0.513 to 0.554 and L8-PMX-K16-NP from 0.515 to 0.539. The below-chance values of §3 were word class.
- **The $k^{\ast}$ directions.** The noun-chunk margin over chance shrinks by a quarter to a third (SR2-NP-L8 from 0.347 to 0.263 at layer 7, L8-PMX-K16-NP from 0.343 to 0.240), and $k^{\ast}$ grows from 6 to 12 to between 12 and 32, most often 16 to 24. Clauses lose a quarter of their margin at the last layer and more at the embedding. Coreference gains slightly, with fewer directions (3 to 6 at layers 1 to 5).
- **The transformer keeps more.** FF14 keeps 0.875 at layer 6, 88% of its margin.

## 6. Shape

The shape is read in each structure's held-out $k^{\ast}$ directions, on structures of three or more words, against random contiguous spans of the same length in the same sequence.

- **Linearity.** The share of a structure's spread along its first direction equals that of random spans within 0.03 at every layer of the Gen 3 models, for noun chunks and entities (noun chunks 0.70 to 0.71 against 0.72 to 0.73 at layers 3 to 7). FF14's noun chunks are up to 0.05 less elongated than random spans. Clauses exceed random spans by up to 0.05. No structure type is measurably more of a line than a random span of its length.
- **The head.** The head's distance from the centroid divided by the other particles' mean distance is 1.15 to 1.17 at the embedding for noun chunks, falling to 1.01 to 1.08 by the last layers. The head starts slightly apart and ends as one particle among the others; it is never a hub at the centre.
- **Order.** The order reading is not informative here. Most noun chunks of three or more words have three tokens, for which the absolute Spearman correlation takes only the values 0.5 and 1, and its median is 0.50 in every model and layer. No shuffled baseline was computed for it.
- **Contraction.** Measured over all 384 whitened directions, the median spread of a noun chunk falls to 0.81 of its embedding value by the last layer in both Gen 3 models (FF14 0.82). Entities and clauses fall to 0.89, coreference chains to 0.96. Random spans contract too, less (in SR2-NP-L8 their median spread falls from 16.6 to 14.8). At the embedding a noun chunk is wider than a random span of its length (median 18.3 against 16.6), the mixed word classes again. By the last layer the two are equal (14.8 against 14.8). The dynamics remove the embedding's spread between word classes; they don't draw a chunk tighter than its surroundings.

## 7. Alignment with the model's own subspaces

![Overlap of the k* structure subspace with the wells' stiff span, the context field and the read-out, as a multiple of a random subspace's, for noun chunks (top) and coreference chains (bottom) in the two Gen 3 models; dashed, the part-of-speech-matched control](../figures/structure_geometry/sg_alignment.png)

The overlap is the mean squared cosine of the principal angles between the structure's $k^{\ast}$ directions and the leading $k^{\ast}$ directions of each model subspace, in whitened coordinates, divided by $k^{\ast}/d$, its expected value for a random subspace. The stiff span at layer $\ell$ is that of the step that reads state $\ell$, pooled over the tokens of multi-word noun chunks (for noun chunks) or over all tokens (for coreference).

**Noun chunks, registered pairs.** In L8-PMX-K16-NP the overlap with the stiff span is 6.5 to 11 times chance at layers 1 to 7, above the read-out (4.8 to 8.2) at every layer. In SR2-NP-L8 it is 3.0 to 11 times chance, above the read-out only at layers 2 to 5; hence SI4's miss. The context field stays at 0.8 to 3.5 times.

**Noun chunks, under the control.** The stiff-span overlap collapses to 1.1 to 3.2 times chance, while the read-out stays at 2.3 to 5.3 and the context field at 1.0 to 2.3. The stiff directions shared with the noun-chunk subspace were the word-class directions. Once word class is matched, the directions that hold a chunk together are closer to the read-out than to the wells.

**Coreference chains.** Here the stiff span dominates and stays: 3 to 20 times chance on the registered pairs, and 5 to 39 under the control, with the largest overlaps at layers 1 and 2, against 3 to 10 for the read-out. The coreference subspace is small ($k^{\ast}$ of 3 to 12), so these ratios rest on few directions and are noisy. In both models, though, the directions that tell a chain's mentions from other mentions lie in the span where the wells' landscape is stiff.

## 8. What it means

**Against the design note's decision table** (§7 there):
- The registered membership is near chance at eight layers for every structure type, the first row of the table. A structure reading in the hallucination test can't take its structures from the state by distance; it has to use the annotation.
- But membership holds in a learned subspace of 12 to 32 directions for noun chunks, about three-quarters of it beyond word class. That is a middle case the table did not foresee. The model groups a structure's particles weakly and in few directions, and the grouping grows with depth.
- For noun chunks those directions sit nearer the read-out than the wells once word class is controlled. That is the table's third row, prediction geometry, for the part beyond word class. For coreference they sit in the stiff span, the second row, on a weak grouping.
- FF14 has the same geometry, stronger at its middle layers and weaker at its last: the fourth row. The conservative design does not add the structures. What it adds is the energy that can be read on them, which is what step 3 tests.

**For step 3, the energy test.** The structures come from the annotation: the slot and the stated value, as in [Capturing_Hallucinations_in_the_Models.md](Capturing_Hallucinations_in_the_Models.md). The energy readings can then be read over all directions, and also projected on the structure's learned $k^{\ast}$ directions and on the stiff span. Section 7 says these are different places for noun chunks and the same place for coreference. A hallucination that confuses two stated values is a coreference-like error, binding a slot to the wrong antecedent, so the stiff-span reading is the natural one to try there.

**For shapes and the templates programme.** At this resolution a structure is not a path or a hub in the state; it is a cloud no more elongated than a random span of its length, agreeing with its members along a handful of directions. A template matched to a structure should look for that agreement, not for a geometric figure.

## 9. Limits

- **One trained checkpoint per model, one seed, 200 sequences.** The bootstrap covers the sequences, not the training run.
- **The annotation is automatic.** Errors in spaCy's chunks and fastcoref's chains dilute every reading toward 0.5.
- **The subspace reading is a supervised probe.** $k^{\ast}$ and its AUROC say what a learned quadratic distance can separate on new text, not what the model itself uses. $k^{\ast}$ is chosen on the held-out scores among 17 sizes, a selection worth at most a few thousandths of AUROC.
- **The control matches word class only.** It keeps 57% of the noun-chunk pairs, biased toward word-class pairs that occur across chunks. Frequency, specific words and position in the sentence are not matched.
- **The shape baselines are contiguous spans.** For coreference chains, which are not contiguous and spread over a whole sequence, such a span is not a fair baseline, so no shape is claimed for them. The order statistic is degenerate for three-token structures (§6).
- **Alignment uses one fold's basis and one layer's pooled stiff span.** The stiff span is the sum of each token's stiff projector at the layer's first substep. With $k^{\ast}$ of 2 to 4 the ratios to chance are noisy.

## 10. Files

- Code: `notebooks/conservative_arch/scaleup/debug/structure_geometry.py`. The `states` mode captures the states and the model subspaces, `pairs` builds the registered pairs, `pairs_pos` the part-of-speech-matched control, and `score` computes every reading (`pairs=pairs_pos.npz` for the control).
- Outputs: `notebooks/conservative_arch/scaleup/results/structure_geometry/`: `pairs.json`, `pairs_pos.json`, `<model>_states.json`, `<model>_subspaces.npz` (stiff, context and read-out matrices), `<model>_structure_scores.json` and `<model>_structure_scores_pos.json`, with the run scripts and logs. The states themselves (708 MB per model) are in `~/Downloads/semsimula_structure_geometry/`, outside the repository.
- Figures: `companion_notes/figures/_make_structure_geometry_figs.py` into `figures/structure_geometry/`.
