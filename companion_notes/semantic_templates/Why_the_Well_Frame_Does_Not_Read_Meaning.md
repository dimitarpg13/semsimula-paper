# Why the Well Frame Does Not Read Meaning

**Status (2026-11-29).** Descriptive analysis, no calls; the calls for the constructions of §10 are proposed and not yet confirmed. Data: the template battery's verbatim test and the well-frame diagnostics on four conservative models (SR2-NP, SR2, SR2-2B, SR2-NP-L8), plus three tests added here (`debug/well_frame_alignment.py`). Figures: `figures/well_frame/`, made by `figures/_make_well_frame_figs.py`. Terminology as in [README.md](README.md).

**In brief.**
- **The question.** The well frame of a layer describes where a token sits in the landscape of wells its context has built: which wells hold it, how deep, and its coordinates along the wells' stiff directions. Read as a template matcher, it is at chance on unseen wordings in every model and at every layer after the embedding (R1 0.46 to 0.61), while the state $h_1$ it is computed from reads 0.91 to 0.96.
- **Where it fails.** The matcher decides on one coordinate: the second smallest of the best cosines of the second sentence's particles to clause 1 (the smallest is the capitalised first word). It is close to 1 only when every particle of the second sentence but that one has a near-identical twin in clause 1 (defined in [The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md), §4; shown to decide in §8; the premises and near misses in [Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md), §1 and §4). Across 98 readings of the four models, how well that coordinate separates modus ponens from its near misses predicts R1 with correlation 0.94 (Figure 1). The frame's twins sit at a cosine of about 0.6, so a restated clause cannot be told from a clause with one word replaced.
- **Where the information goes.** Taking the frame apart, the state's own part inside the wells' window reads like the state (SR2-NP-L8, layer 1: R1 0.94), the same part through the context's stiff map still separates the twins (AUROC 0.97), and the coordinates measured from the wells' centres lose it (0.68). Subtracting the context-dependent centre is the main loss.
- **Why.** Each token's frame is written in its own chart: an origin (the centres) and axes (the stiff maps) that the token's context sets. Two copies of a word sit in two charts, and the difference of their frame coordinates is dominated by the difference of the charts' origins. The centres also follow the particle (correlation of the two parts of the coordinate 0.43 to 0.91), so the frame keeps the residual: the displacement from the attractor, which the step exists to remove. What a token means sits in where it is and where its attractor is, not in that residual.
- **What would work.** Read every particle of a premise in one common chart, read the attractors instead of the displacements, or measure similarity as the energy of placing one particle in another's landscape (§10). The first two satisfy the matcher's conditions by construction; whether they add anything beyond the state is the open question, and calls are proposed.

---

## Contents

1. [The question](#1-the-question)
2. [What the well frame is](#2-what-the-well-frame-is)
3. [Data and tests](#3-data-and-tests)
4. [The result: the frame reads at chance](#4-the-result-the-frame-reads-at-chance)
5. [Where in the matcher it fails](#5-where-in-the-matcher-it-fails)
6. [Where the information goes](#6-where-the-information-goes)
7. [Why: one chart per token, and centres that follow the particle](#7-why-one-chart-per-token-and-centres-that-follow-the-particle)
8. [Depth: SR2-NP-L8 layer by layer](#8-depth-sr2-np-l8-layer-by-layer)
9. [The theory, stated](#9-the-theory-stated)
10. [How the well frame can read meaning](#10-how-the-well-frame-can-read-meaning)
11. [Caveats](#11-caveats)
12. [Reproduce and files](#12-reproduce-and-files)
13. [Appendix: the diagnostics](#13-appendix-the-diagnostics)
14. [Appendix: affine charts, and why the frame uses one](#14-appendix-affine-charts-and-why-the-frame-uses-one)
15. [Appendix: charts in an attention-based transformer](#15-appendix-charts-in-an-attention-based-transformer)

---

## 1. The question

The semantic-template programme asks whether a logical form (modus ponens, modus tollens, the two disjunctive syllogisms) can be read from a conservative model's internal quantities. The states read well (the geometry matcher; [The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md)). The well frame is the quantity the conservative architecture adds: a description of the token relative to the landscape the model builds. If the landscape organises meaning, the frame should read at least as well as the state. It reads at chance. This note finds where, and why, and what kind of frame-based reading could work.

## 2. What the well frame is

**The landscape.** The potential $V_{\theta}$ is a joint bank of $K = 8$ anisotropic Gaussian wells. At layer $\ell$ and token $t$, a linear readout of the token's context summary $\xi_t$ (the five context channels) gives every well its parameters (`model_aniso_gaussian_vtheta.py`, `_components`):

- the centre $\mu_k(\xi_t) \in \mathbb{R}^{384}$;
- a diagonal precision $a_k(\xi_t) \in \mathbb{R}^{384}$, positive;
- a weight $w_k(\xi_t)$, a softmax over the wells;
- a stiff factor $B_k(\xi_t) \in \mathbb{R}^{384 \times 4}$, whose four columns span the well's stiff directions and set their stiffness (its norm is bounded; it is not an orthonormal basis).

All four are functions of the context: a different context gives every token a different landscape. The centre and the stiff factor together act as a local coordinate system for the well, an affine chart, defined in §14.

**The wells' window.** At layer $\ell$ and token $t$ the eight stiff factors have 32 columns together, the stiff directions of every well in that token's landscape. Their span, a subspace of at most 32 of the 384 dimensions, is the *wells' window*: the directions in which some well's quadratic has more than its diagonal part, and the subspace in which the low-rank part of every well's force lies. It is built per token by stacking the columns into $M = [B_{1} \cdots B_{8}] \in \mathbb{R}^{384 \times 32}$ and taking an orthonormal basis $Q$ of its range from the singular value decomposition $M = U \Sigma V^{\top}$: the columns of $U$ whose singular values exceed 384 times $\epsilon$ times the largest, with $\epsilon$ the float32 machine epsilon. Their number is the window's numerical rank, 32 when the columns are independent. The state's part inside the window is the orthogonal projection $S = Q Q^{\top} h$, and the part outside it is $C = h - S$ (`debug/well_frame_diagnostics.py`, which reports the rank per layer and warns when it falls below 32). The results below were computed with a QR decomposition of $M$, which gives the same projection when the 32 columns are independent and a wrong one when they are not; on the 12,288 ordinary-text tokens, at every layer reported for the four models, every token's window has full rank 32, and the smallest ratio of the smallest to the largest singular value is 0.038 (SR2-NP-L8, layer 1), about 800 times the cutoff, so the results stand. The premise particles were not part of that check. The window follows the context, so it moves from token to token and, through the depth code, from layer to layer.

**The frame of a state.** For the state $h$ entering layer $\ell$, write $d_k = h - \mu_k$. The well's coordinates and quadratic are

$$
u_k = B_k^{\top} d_k \in \mathbb{R}^{4}, \qquad q_k = \sum_i a_{k,i} d_{k,i}^2 + \lVert u_k \rVert^2 .
$$

The share of well $k$ and its radius are

$$
s_k = \mathrm{softmax}_k \big( \log w_k - q_k / 2 \big), \qquad r_k = \sqrt{q_k} .
$$

The same is computed at the state after the layer's step, before the LayerNorm projection. The **well frame** $W_\ell$ is the 88 numbers

$$
W_\ell = \big( \log s, r, \Delta r, u, \Delta u \big) \quad (8 + 8 + 8 + 32 + 32),
$$

where $\Delta$ is the change over the step (`template_depth_test.py`, `vecs`). Layers are numbered as in the code, $0$ to $L - 1$; $h_\ell$ is the state entering layer $\ell$, so $h_1$ is the state after the first step, and $W_1$ is the frame of $h_1$ in layer 1's landscape.

**The parts read separately** (`debug/well_frame_diagnostics.py`), each a vector for every token:

| code | what | why it is read |
| --- | --- | --- |
| `S` | the state projected onto the span of all 32 stiff directions, in the model's coordinates | what the wells' window sees, without the frame's own coordinates |
| `C` | the rest of the state | what the window does not see |
| `Uh` | the stiff map applied to the state alone, all wells | the frame's coordinates without the centres |
| `U` | the stiff coordinates measured from the centres, all wells | the frame's coordinates as used |
| `Wu` | the coordinates and their change over the step | the frame's coordinate blocks |
| `Wr` | log shares, radii and their change | the frame's well-membership blocks |

The chain `S`, `Uh`, `U` changes one thing at a time: `S` to `Uh` reads the same state through the context's stiff map instead of the model's own axes; `Uh` to `U` moves the origin to the context's centres.

## 3. Data and tests

**Models.** Four conservative models trained on OpenWebText, without the reverse channel: SR2-NP (two layers, no pair force, 0.53B tokens), SR2 (two layers, with the pair force), SR2-2B (SR2 at 2.13B tokens) and SR2-NP-L8 (eight layers, no pair force). Best checkpoints. SR2-NP-L8's frame is read at layers 0, 1, 2, 4 and 7 for the parts and at every layer for the whole frame.

**Premises.** The verbatim battery: 60 development and 60 test clause pairs, each in 12 wordings of the connective (six conditional, six disjunctive), every kind of premise (valid forms, fallacies, near misses, paraphrases, other subjects, unrelated clauses); the kinds, the wordings and the procedure are defined in [Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md) ("The test at a glance", §1, §4). Each premise is read after 48 ordinary OpenWebText tokens and a blank line.

**How a reading becomes a matcher.** Every kind of vector is whitened by its own statistics on 12,288 ordinary-text tokens, with a ridge of 0.1 of the mean eigenvalue ([The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md), §2). The matcher sees a premise only through the cosines $G_{ij}$ between its particles and their whitened lengths. From $G$ it builds 91 relational coordinates; the one that decides is the second smallest of the second sentence's best matches to clause 1 (the smallest is the capitalised first word). It is high only when every word but one repeats clause 1. That note defines the coordinate with a worked premise in §4, shows in §8 that it alone decides modus ponens (replacing it with the near miss's value moves the log odds by −40, no other coordinate by more than 3), and explains in §9 why a paraphrase falls with the near misses.

**R1** is the share right on the hard set of unseen wordings: half the detection of the four valid forms, half the silence on the five fallacy kinds, each wording left out of fitting in turn, "unless" left out (it is misfiled). A matcher that never fires scores 0.5. **Paraphrases at 1% near misses** is the share of paraphrases caught at the threshold that lets 1% of near misses fire. Both are defined with formulas, the items and worked examples in [Template_Battery_Scores.md](Template_Battery_Scores.md) (R1 in §4 and §5, the paraphrase score in §7).

**Three tests added here** (`debug/well_frame_alignment.py`, on the stored cosine matrices, no new model runs):

- **The twin test.** In the 720 modus-ponens premises of the conditional frame, the second sentence repeats clause 1 token for token. Leaving out the capitalised first word, each particle $j$ of the second sentence has a twin, particle $j$ of clause 1, at another position and under another context. *Twin found first* is the share of second-sentence particles whose largest cosine among the particles of both clauses is their twin (chance 0.127, one over the number of candidates).
- **The completeness test.** On the conditional frame: the AUROC of the deciding coordinate for modus ponens against its near misses, the premises whose second sentence replaces clause 1's predicate ("The road is long" for "The road is closed") or its subject ("The player is closed").
- **The connective test.** The matcher's connective position projects the connective's mean whitened vector on the axis between the conditional and the disjunctive centroids of the wordings. Each wording is held out in turn and the score is the share of its premises on the side of their own frame. "Unless" is filed with the disjunctive wordings, as in the matcher, so 11 of 12 is the ceiling (0.92).

## 4. The result: the frame reads at chance

| reading | code | SR2-NP | SR2 | SR2-2B | SR2-NP-L8 |
| --- | --- | ---: | ---: | ---: | ---: |
| embedding | `h0` | 0.95 | 0.97 | 0.95 | 0.97 |
| state entering layer 1 (after the first step) | `h1` | 0.91 | 0.94 | 0.96 | 0.95 |
| state entering layer 2 (the output in the two-layer models) | `h2` | 0.81 | 0.86 | 0.78 | 0.96 |
| well frame of the embedding, layer 0 | `W0` | 0.71 | 0.77 | 0.93 | 0.89 |
| state inside the window of the embedding, layer 0 | `S0` | 0.95 | 0.97 | 0.92 | 0.92 |
| state outside the window of the embedding, layer 0 | `C0` | 0.93 | 0.95 | 0.90 | 0.93 |
| stiff coordinates of the state alone of the embedding, layer 0 | `Uh0` | 0.93 | 0.95 | 0.87 | 0.89 |
| stiff coordinates from the centres of the embedding, layer 0 | `U0` | 0.59 | 0.67 | 0.68 | 0.80 |
| frame block: coordinates and their change of the embedding, layer 0 | `Wu0` | 0.66 | 0.76 | 0.91 | 0.87 |
| frame block: shares and radii of the embedding, layer 0 | `Wr0` | 0.64 | 0.63 | 0.61 | 0.62 |
| well frame of the state `h1`, layer 1 | `W1` | 0.50 | 0.54 | 0.61 | 0.55 |
| state inside the window of the state `h1`, layer 1 | `S1` | 0.68 | 0.73 | 0.79 | 0.94 |
| state outside the window of the state `h1`, layer 1 | `C1` | 0.83 | 0.89 | 0.93 | 0.94 |
| stiff coordinates of the state alone of the state `h1`, layer 1 | `Uh1` | 0.66 | 0.62 | 0.59 | 0.70 |
| stiff coordinates from the centres of the state `h1`, layer 1 | `U1` | 0.54 | 0.49 | 0.55 | 0.55 |
| frame block: coordinates and their change of the state `h1`, layer 1 | `Wu1` | 0.53 | 0.55 | 0.61 | 0.58 |
| frame block: shares and radii of the state `h1`, layer 1 | `Wr1` | 0.46 | 0.47 | 0.51 | 0.50 |
| all layers' frames joined | `wells` | 0.73 | 0.78 | 0.91 | 0.69 |
| all states joined | `states` | 0.91 | 0.93 | 0.95 | 0.88 |

| reading | code | SR2-NP | SR2 | SR2-2B | SR2-NP-L8 |
| --- | --- | ---: | ---: | ---: | ---: |
| embedding | `h0` | 0.298 | 0.224 | 0.302 | 0.214 |
| state entering layer 1 (after the first step) | `h1` | 0.280 | 0.178 | 0.397 | 0.308 |
| state entering layer 2 (the output in the two-layer models) | `h2` | 0.200 | 0.236 | 0.242 | 0.222 |
| well frame of the embedding, layer 0 | `W0` | 0.075 | 0.081 | 0.089 | 0.063 |
| state inside the window of the embedding, layer 0 | `S0` | 0.164 | 0.122 | 0.248 | 0.064 |
| state outside the window of the embedding, layer 0 | `C0` | 0.153 | 0.184 | 0.275 | 0.117 |
| stiff coordinates of the state alone of the embedding, layer 0 | `Uh0` | 0.105 | 0.066 | 0.050 | 0.053 |
| stiff coordinates from the centres of the embedding, layer 0 | `U0` | 0.056 | 0.070 | 0.130 | 0.075 |
| frame block: coordinates and their change of the embedding, layer 0 | `Wu0` | 0.073 | 0.102 | 0.112 | 0.051 |
| frame block: shares and radii of the embedding, layer 0 | `Wr0` | 0.061 | 0.030 | 0.084 | 0.040 |
| well frame of the state `h1`, layer 1 | `W1` | 0.022 | 0.036 | 0.109 | 0.045 |
| state inside the window of the state `h1`, layer 1 | `S1` | 0.142 | 0.081 | 0.200 | 0.145 |
| state outside the window of the state `h1`, layer 1 | `C1` | 0.273 | 0.280 | 0.377 | 0.239 |
| stiff coordinates of the state alone of the state `h1`, layer 1 | `Uh1` | 0.074 | 0.051 | 0.073 | 0.081 |
| stiff coordinates from the centres of the state `h1`, layer 1 | `U1` | 0.057 | 0.039 | 0.085 | 0.028 |
| frame block: coordinates and their change of the state `h1`, layer 1 | `Wu1` | 0.036 | 0.042 | 0.105 | 0.049 |
| frame block: shares and radii of the state `h1`, layer 1 | `Wr1` | 0.023 | 0.016 | 0.031 | 0.008 |
| all layers' frames joined | `wells` | 0.074 | 0.098 | 0.125 | 0.169 |
| all states joined | `states` | 0.185 | 0.296 | 0.350 | 0.197 |

- **From layer 1 on, the frame and its coordinates are at chance** in every model (R1 0.46 to 0.61), and they catch almost no paraphrases (0.008 to 0.109).
- **The state's parts read like the state:** inside the window (`S`) and outside it (`C`) both reach R1 0.94 in SR2-NP-L8 at layer 1. The window sees the information.
- **At layer 0 the frame reads in SR2-2B and SR2-NP-L8** (0.93, 0.89). Its change block $\Delta u = B^{\top} (p - h)$ is the step's displacement through the stiff map, in which the centre cancels, and at layer 0 the displacement carries the word (in SR2-NP-L8 the displacement itself reads R1 0.94).

## 5. Where in the matcher it fails

![The deciding coordinate against R1](../figures/well_frame/wf_decision.png)

**Figure 1.** Every reading of the four models: the AUROC of the matcher's deciding coordinate for modus ponens against its near misses (across) and R1 on unseen wordings (up). Colour: the family of reading; shape: the model.

| reading | code | SR2-NP | SR2 | SR2-2B | SR2-NP-L8 |
| --- | --- | ---: | ---: | ---: | ---: |
| embedding | `h0` | 1.00 | 1.00 | 1.00 | 1.00 |
| state entering layer 1 (after the first step) | `h1` | 0.95 | 1.00 | 1.00 | 1.00 |
| state entering layer 2 (the output in the two-layer models) | `h2` | 0.86 | 0.89 | 0.87 | 1.00 |
| well frame of the embedding, layer 0 | `W0` | 0.86 | 0.86 | 0.99 | 1.00 |
| state inside the window of the embedding, layer 0 | `S0` | 1.00 | 1.00 | 1.00 | 1.00 |
| state outside the window of the embedding, layer 0 | `C0` | 1.00 | 1.00 | 1.00 | 1.00 |
| stiff coordinates of the state alone of the embedding, layer 0 | `Uh0` | 1.00 | 1.00 | 1.00 | 1.00 |
| stiff coordinates from the centres of the embedding, layer 0 | `U0` | 0.85 | 0.83 | 0.95 | 0.98 |
| frame block: coordinates and their change of the embedding, layer 0 | `Wu0` | 0.83 | 0.83 | 1.00 | 1.00 |
| frame block: shares and radii of the embedding, layer 0 | `Wr0` | 0.80 | 0.86 | 0.87 | 0.98 |
| well frame of the state `h1`, layer 1 | `W1` | 0.67 | 0.68 | 0.82 | 0.66 |
| state inside the window of the state `h1`, layer 1 | `S1` | 0.87 | 0.85 | 0.90 | 1.00 |
| state outside the window of the state `h1`, layer 1 | `C1` | 0.88 | 0.96 | 1.00 | 1.00 |
| stiff coordinates of the state alone of the state `h1`, layer 1 | `Uh1` | 0.81 | 0.84 | 0.79 | 0.97 |
| stiff coordinates from the centres of the state `h1`, layer 1 | `U1` | 0.67 | 0.68 | 0.79 | 0.68 |
| frame block: coordinates and their change of the state `h1`, layer 1 | `Wu1` | 0.69 | 0.68 | 0.83 | 0.71 |
| frame block: shares and radii of the state `h1`, layer 1 | `Wr1` | 0.58 | 0.57 | 0.66 | 0.63 |

| reading | code | SR2-NP | SR2 | SR2-2B | SR2-NP-L8 |
| --- | --- | ---: | ---: | ---: | ---: |
| embedding | `h0` | 0.96 | 0.90 | 0.99 | 0.97 |
| state entering layer 1 (after the first step) | `h1` | 0.94 | 0.96 | 0.97 | 0.99 |
| state entering layer 2 (the output in the two-layer models) | `h2` | 0.89 | 0.88 | 0.87 | 0.99 |
| well frame of the embedding, layer 0 | `W0` | 0.87 | 0.87 | 0.88 | 0.91 |
| state inside the window of the embedding, layer 0 | `S0` | 0.98 | 0.99 | 0.99 | 1.00 |
| state outside the window of the embedding, layer 0 | `C0` | 0.97 | 0.99 | 0.99 | 1.00 |
| stiff coordinates of the state alone of the embedding, layer 0 | `Uh0` | 0.94 | 0.93 | 0.89 | 0.96 |
| stiff coordinates from the centres of the embedding, layer 0 | `U0` | 0.85 | 0.87 | 0.87 | 0.92 |
| frame block: coordinates and their change of the embedding, layer 0 | `Wu0` | 0.86 | 0.86 | 0.88 | 0.91 |
| frame block: shares and radii of the embedding, layer 0 | `Wr0` | 0.87 | 0.88 | 0.85 | 0.93 |
| well frame of the state `h1`, layer 1 | `W1` | 0.65 | 0.63 | 0.85 | 0.81 |
| state inside the window of the state `h1`, layer 1 | `S1` | 0.87 | 0.87 | 0.89 | 0.91 |
| state outside the window of the state `h1`, layer 1 | `C1` | 0.87 | 0.89 | 0.91 | 0.99 |
| stiff coordinates of the state alone of the state `h1`, layer 1 | `Uh1` | 0.88 | 0.88 | 0.89 | 0.86 |
| stiff coordinates from the centres of the state `h1`, layer 1 | `U1` | 0.67 | 0.63 | 0.83 | 0.85 |
| frame block: coordinates and their change of the state `h1`, layer 1 | `Wu1` | 0.70 | 0.66 | 0.87 | 0.87 |
| frame block: shares and radii of the state `h1`, layer 1 | `Wr1` | 0.42 | 0.42 | 0.65 | 0.67 |

| reading | code | SR2-NP | SR2 | SR2-2B | SR2-NP-L8 |
| --- | --- | ---: | ---: | ---: | ---: |
| embedding | `h0` | 0.92 | 0.92 | 0.92 | 0.92 |
| state entering layer 1 (after the first step) | `h1` | 0.90 | 0.92 | 0.92 | 0.92 |
| state entering layer 2 (the output in the two-layer models) | `h2` | 0.85 | 0.91 | 0.79 | 0.92 |
| well frame of the embedding, layer 0 | `W0` | 0.79 | 0.91 | 0.90 | 0.92 |
| state inside the window of the embedding, layer 0 | `S0` | 0.92 | 0.92 | 0.83 | 0.83 |
| state outside the window of the embedding, layer 0 | `C0` | 0.92 | 0.92 | 0.83 | 0.92 |
| stiff coordinates of the state alone of the embedding, layer 0 | `Uh0` | 0.92 | 0.83 | 0.83 | 0.91 |
| stiff coordinates from the centres of the embedding, layer 0 | `U0` | 0.73 | 0.90 | 0.83 | 0.91 |
| frame block: coordinates and their change of the embedding, layer 0 | `Wu0` | 0.79 | 0.89 | 0.91 | 0.91 |
| frame block: shares and radii of the embedding, layer 0 | `Wr0` | 0.80 | 0.78 | 0.85 | 0.73 |
| well frame of the state `h1`, layer 1 | `W1` | 0.68 | 0.82 | 0.82 | 0.84 |
| state inside the window of the state `h1`, layer 1 | `S1` | 0.83 | 0.87 | 0.83 | 0.92 |
| state outside the window of the state `h1`, layer 1 | `C1` | 0.73 | 0.89 | 0.91 | 0.92 |
| stiff coordinates of the state alone of the state `h1`, layer 1 | `Uh1` | 0.91 | 0.83 | 0.72 | 0.91 |
| stiff coordinates from the centres of the state `h1`, layer 1 | `U1` | 0.71 | 0.80 | 0.63 | 0.82 |
| frame block: coordinates and their change of the state `h1`, layer 1 | `Wu1` | 0.72 | 0.80 | 0.78 | 0.82 |
| frame block: shares and radii of the state `h1`, layer 1 | `Wr1` | 0.40 | 0.80 | 0.59 | 0.83 |

- **The frame is not blind to the word.** At layer 1 it finds the twin first 63 to 85% of the time, against 13% chance and 94 to 99% for the state; per wording it holds between 0.73 and 0.89 in SR2-NP-L8 (in the json).
- **The connective survives too:** 0.68 to 0.84 at layer 1, against the ceiling of 0.92.
- **What fails is resolution.** The deciding coordinate needs a twin's cosine close to 1 and a replaced word's clearly lower. The frame's twins sit at a mean cosine of 0.49 to 0.64 at layer 1 (the state's at 0.86 to 0.96), so the second-worst match of a restated clause and of a clause with one word replaced overlap: AUROC 0.66 to 0.82. To keep false fires on the development near misses at 1%, the decision threshold then silences the templates, and R1 falls to 0.5.
- **Figure 1 shows one law for all readings:** correlation 0.94 over 98 readings. All 30 readings with an AUROC below 0.75 read R1 0.60 or less; all 33 at 0.99 or more read 0.87 or more. Between 0.95 and 0.99, R1 spans 0.62 to 0.89: SR2-NP-L8's `Uh1` reaches 0.97 and reads 0.70. A high AUROC is necessary, not sufficient; the other coordinates count once the twins are resolved.

## 6. Where the information goes

![The layer-1 frame taken apart](../figures/well_frame/wf_chain.png)

**Figure 2.** The chain of §2 at layer 1, one change at a time: the state, its part inside the wells' window, that part through the context's stiff map, the coordinates measured from the centres, and the frame's blocks. Left R1, right the AUROC of the deciding coordinate.

| layer | inside the window | outside the window | state alone, rotating basis | from the centres | frame block: coordinates | frame block: shares, radii |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.94 / 1.00 | 0.94 / 1.00 | 0.70 / 0.97 | 0.55 / 0.68 | 0.58 / 0.71 | 0.50 / 0.63 |
| 2 | 0.96 / 1.00 | 0.98 / 1.00 | 0.63 / 0.81 | 0.59 / 0.68 | 0.60 / 0.69 | 0.48 / 0.65 |
| 4 | 0.85 / 0.98 | 0.98 / 1.00 | 0.56 / 0.71 | 0.55 / 0.70 | 0.55 / 0.72 | 0.48 / 0.62 |
| 7 | 0.58 / 0.80 | 0.82 / 0.88 | 0.51 / 0.75 | 0.49 / 0.71 | 0.50 / 0.71 | 0.47 / 0.64 |

- **SR2-NP-L8 loses the information at one step:** inside the window AUROC 1.00, through the stiff map 0.97, from the centres 0.68. Subtracting the context's centres removes what separates a restated clause from a near miss.
- **In the two-layer models it leaks at every step,** already inside the window (0.85 to 0.90): their window carries less of the word than SR2-NP-L8's.
- **The well-membership block (shares, radii) is the weakest** (AUROC 0.57 to 0.66): eight shares and eight radii are a coarse code (§8).

## 7. Why: one chart per token, and centres that follow the particle

![Charts](../figures/well_frame/wf_charts.png)

**Figure 3.** Schematic, not data. Left: two copies of "cold" are close in the model's own coordinates, but each sits in the well its own context built. Middle: in each token's own chart their coordinates differ, and a different word can land next to one of them. Right: read in one common chart, the twins coincide.

**The algebra of a twin.** For particles $i$ and $j$ with charts $(\mu_i, B_i)$ and $(\mu_j, B_j)$ (one well, the index $k$ dropped), the difference of their frame coordinates is

$$
u_i - u_j = B_i^{\top} (h_i - h_j) + (B_i - B_j)^{\top} (h_j - \mu_j) - B_i^{\top} (\mu_i - \mu_j) .
$$

The first term is the difference of the states read through one map: zero for exact twins. The second is the mismatch of the two maps, the third the mismatch of the two origins. For twins only the mismatches remain, so the frame tells twins apart by how their contexts differ, not by what they are.

**The size of the origin term.** Write the frame coordinate as $u = B^{\top} h - B^{\top} \mu$, a state part minus a centre part. Their total variances, relative to that of $u$, and the correlation they imply,

$$
\rho = \frac{V_h + V_\mu - V_u}{2 \sqrt{V_h V_\mu}},
$$

(with $V$ the trace of the covariance over the 12,288 ordinary-text tokens) are:

![The centres follow the particle](../figures/well_frame/wf_centres.png)

**Figure 4.** Left: the variance of the centre part (solid) and of the state part (dotted) over the variance of the frame coordinate itself, per layer. Right: the correlation of the two parts.

- **In the two-layer models $u$ is mostly the centre:** at layer 0 the state part carries 6 to 19% of $u$'s variance and the centre part 116 to 170%. The frame records where the context put the wells.
- **In SR2-NP-L8 the centre follows the particle:** at layers 1 to 6 the centre part is 3.0 to 4.8 times $u$'s variance and the state part 1.4 to 2.6 times, and through layers 0 to 6 they correlate at 0.83 to 0.91. $u$ is the small residual of two large terms that track each other.
- **Either way the residual is not the word.** When the centre is set by the context, $u$ mixes the token with its context's origin; when the centre tracks the token, $u$ removes the part of the token the centre predicts. The token-identity share of the variance says the same: 0.75 for `Uh` and 0.40 for `U` in SR2-NP-L8 at layer 1 (§13).

**What the residual is, physically.** The layer step integrates the stiff modes exactly toward the centres: $u$ is the displacement from the attractor that the step relaxes. A well that follows its particle makes that displacement the part of the state the dynamics treats as transient. Meaning, if the landscape carries it, is in which attractor holds the token and where that attractor is: the shares and the centres in the model's own coordinates. The frame as defined discards the second and keeps only a coarse version of the first.

## 8. Depth: SR2-NP-L8 layer by layer

![SR2-NP-L8 by layer](../figures/well_frame/wf_depth.png)

**Figure 5.** SR2-NP-L8, the state entering each layer and that layer's frame. Left: R1. Middle: the twin test. Right: how many wells are in use (entropy of the dominant well's distribution), and how much the dominant well says about the word and about the kind of premise.

| layer | state R1 | frame R1 | state: AUROC of the deciding coordinate | frame: AUROC | state: twin found first | frame: twin found first | frame: paraphrases at 1% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.97 | 0.89 | 1.00 | 1.00 | 0.97 | 0.91 | 0.063 |
| 1 | 0.95 | 0.55 | 1.00 | 0.66 | 0.99 | 0.81 | 0.045 |
| 2 | 0.96 | 0.57 | 1.00 | 0.74 | 0.99 | 0.83 | 0.035 |
| 3 | 0.96 | 0.57 | 1.00 | 0.72 | 0.97 | 0.84 | 0.048 |
| 4 | 0.95 | 0.53 | 1.00 | 0.71 | 0.94 | 0.79 | 0.052 |
| 5 | 0.94 | 0.53 | 1.00 | 0.67 | 0.91 | 0.77 | 0.015 |
| 6 | 0.88 | 0.50 | 0.95 | 0.71 | 0.90 | 0.75 | 0.041 |
| 7 | 0.78 | 0.50 | 0.90 | 0.72 | 0.88 | 0.66 | 0.029 |

- **The frame is at chance at every layer after the embedding,** while the state reads 0.94 to 0.97 through layer 5.
- **Depth spreads the tokens over more wells** (1.3 to 1.6 bits at layers 1 to 6, where SR2-NP's layer 1 uses one well for every token) and the dominant well follows the word (0.94 bits at layer 1, falling to 0.14 at layer 7). It never follows the form: 0.00 to 0.06 bits with the kind of premise at every layer, also at "Therefore".
- **More wells in use do not make a finer code:** eight shares and eight radii, with about three wells effectively in use, cannot separate "cold" from "long".

## 9. The theory, stated

**The frame is a chart.** The pair $(\mu_k(\xi_t), B_k(\xi_t))$ is an affine chart (§14) attached to token $t$ by its context; the frame is the token's coordinates in its own chart, plus the shares and radii. Comparing two tokens' frames compares coordinates in two charts. In differential geometry, vectors at two points can be compared only after transporting one to the other; here nothing transports, and the matcher compares raw coordinates.

**Three conditions** follow for any reading a matcher of this kind can use, each measured above:

1. **A common chart.** Particles at different positions must be expressed in the same coordinates, or their differences mix content with context. The own-chart frame violates it by construction.
2. **Resolution of the word.** A repeated word must give a cosine near 1 and a replaced word a clearly lower one, since the matcher decides on the second-worst match. The own-chart frame violates it as a consequence of condition 1 (AUROC 0.66 to 0.82 at layer 1).
3. **Invariance across wordings.** The connective must keep its side for a wording never seen. The frame mostly satisfies it.

**This is structural, not a matter of training.** It holds at two layers and at eight, with and without the pair force, and at 0.53B and 2.13B tokens. SR2-2B's frame is the best of the four (R1 0.61, AUROC 0.82 at layer 1) and still silent. A better-trained model makes the charts more regular; it does not make two charts one.

**What the frame is good for, then.** It is the right object for questions about the dynamics: which wells hold a token, how far it is from their centres, and how the step moves it (the per-layer refinement and well-occupancy readings use it). For questions about what a token is, or what a premise says, it is the wrong object, because the dynamics is built to erase exactly what it measures.

## 10. How the well frame can read meaning

Four constructions keep what is specific to the landscape and meet conditions 1 and 2. Each is a new vector per particle (or, for D, a new similarity matrix), whitened and read by the unchanged matcher.

**A. One common chart per premise.** Read every particle $j$ of a premise in the landscape of one reference token $T$, the "Therefore" particle (on ordinary text: the last token of the window):

$$
u_k^{(T)}(h_j) = B_k(\xi_T)^{\top} \big( h_j - \mu_k(\xi_T) \big), \qquad s_k^{(T)}(h_j) = \mathrm{softmax}_k \big( \log w_k(\xi_T) - q_k^{(T)}(h_j) / 2 \big) .
$$

Differences between particles are then $B(\xi_T)^{\top} (h_i - h_j)$: twins coincide, and the coordinates are those of `Uh` in one chart. The semantic content is new: the shares $s^{(T)}(h_j)$ say under which wells of the conclusion's landscape each word of the premise falls, a direct reading of how the context at "Therefore" is organised around the premise. Expected: R1 near `S` (SR2-NP-L8, layer 1: 0.94).

**B. The attractor.** Read the share-weighted centre in the model's own coordinates,

$$
m_t = \sum_k s_k(h_t) \mu_k(\xi_t) \in \mathbb{R}^{384} ,
$$

which is where the landscape pulls the token: what the context predicts the token should be. One chart for all tokens (the model's), and the centres follow the particle (§7), so twins should stay close. At "Therefore" it is the premise's prediction of the conclusion, a candidate for task A and the B-logic control, which read a single state.

**C. The centre-free frame,** the control: the stiff map's view of the state and of the step mapped back to the model's coordinates, $\sum_k s_k B_k B_k^{\top} h$ and $\sum_k s_k B_k B_k^{\top} (p - h)$. They remove the context's axes but keep one chart; `Uh` and $\Delta u$ suggest they read, and that the remaining loss is the axes.

**D. Energy as similarity.** Replace the cosine by the cost of placing one particle in another's landscape:

$$
E_{ij} = V_{\theta}(h_j; \xi_i) - V_{\theta}(h_i; \xi_i) ,
$$

the work to move from particle $i$ to particle $j$ in $i$'s landscape. A twin of $i$ costs nearly nothing; a near miss has to climb out of the well around $i$. The matcher would read $-E$, symmetrised and scaled, in place of $G$. This is the most physical relational reading: two words are similar when the landscape around one holds the other.

**Proposed calls** (not confirmed; the matcher, premises and scoring unchanged; SR2-NP-L8 at layer 1 and SR2-NP at layer 1):

| id | prediction | proposed |
| --- | --- | ---: |
| WF1 | A (common chart at "Therefore"): R1 at least 0.85 on SR2-NP-L8 at layer 1 (own chart 0.55) | 65% |
| WF2 | A: AUROC of the deciding coordinate at least 0.95 on SR2-NP-L8 at layer 1 (own chart 0.66) | 70% |
| WF3 | B (the attractor): R1 at least 0.85 on SR2-NP-L8 at layer 1 | 50% |
| WF4 | D (energy as similarity): R1 at least 0.80 on SR2-NP-L8 at layer 1 | 35% |
| WF5 | none of A, B, D exceeds the state's R1 at the same layer (0.95) by 0.02 or more: on the verbatim test the landscape adds nothing beyond the state | 80% |

**Reasoning.** WF1, WF2: A is an affine map of the state restricted to a 32-dimensional window in one chart, which `S` shows carries the word in SR2-NP-L8. WF3: the centres follow the particle at about 0.9, but the shares are coarse and the centres also carry the context. WF4: the energy mixes the precision and the shares, and the matcher's coordinates were designed for cosines. WF5: every construction is a function of the state and its context, and the verbatim test is mostly the word; the landscape's case, if any, is at "Therefore" (task A, B-logic) and in Part 2 of the programme, where templates fire.

**Cost.** A and C need the components at the reference token, B the shares and centres, all captured already in `template_depth_test.py`; D needs the potential evaluated for every pair of particles, 16 to 20 per premise. One run per model of `well_frame_diagnostics.py` with the new kinds: about 45 minutes for a two-layer model and 2 to 3 hours for SR2-NP-L8 at two layers, then the analysis, on the CPU, one job at a time.

## 11. Caveats

- **The twin and completeness tests use the conditional frame's modus ponens and near misses only;** the other kinds enter R1 but not these tests.
- **The correlation of Figure 1 is across readings, not a causal test.** The completeness test is built from the matcher's own deciding coordinate, so its link to R1 is expected; the finding is that one coordinate accounts for nearly all of the frame's failure.
- **The variance decomposition uses total variances** (traces) on ordinary text; $\rho$ is a summary over all wells and coordinates, not a per-coordinate correlation.
- **The parts were read at selected layers** in SR2-NP-L8 (0, 1, 2, 4, 7).
- **The schematic of Figure 3 is two-dimensional** and illustrates the algebra of §7; it is not a projection of data.

## 12. Reproduce and files

```bash
cd notebooks/conservative_arch/scaleup
python3 debug/well_frame_diagnostics.py $OUT <run folder> name=l8 layers=0,1,2,4,7      # extraction and diagnostics (D2, D3, D5, identity)
python3 debug/template_depth_analysis.py $OUT results/well_frame_diagnostics l8          # the verbatim test's scores per reading
python3 debug/well_frame_alignment.py results/well_frame_diagnostics name=l8:$OUT/depth_l8.pkl   # twin, connective, completeness
python3 ../../../companion_notes/figures/_make_well_frame_figs.py                         # the five figures
```

- Scores per reading: `results/well_frame_diagnostics/template_depth_{np,sr2,sr2_2b,l8}.json`.
- Diagnostics: `results/well_frame_diagnostics/diag_{np,sr2,sr2_2b,l8}.json`.
- Twin, connective and completeness tests: `results/well_frame_diagnostics/well_frame_alignment.json`.
- Related notes: [The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md) (the matcher), [SR2_NP_L8_Template_Battery_Results.md](SR2_NP_L8_Template_Battery_Results.md) (§4.4), [Template_Programme_Status_and_Plan.md](Template_Programme_Status_and_Plan.md).

## 13. Appendix: the diagnostics

On the 12,288 ordinary-text tokens (the premises for the columns on kind and "Therefore"). *Wells in use*: entropy in bits of the distribution of the dominant well (3 would be all eight equally often). *Dominant well and word*, *and kind*: plug-in mutual information minus the mean of 20 shuffles. *Participation ratio*: of the frame's correlation matrix, out of 88 coordinates. *Radii correlation*: mean absolute correlation between the eight radii.

| model | layer | wells in use (bits) | median largest share | dominant well and word (bits) | dominant well and kind (bits) | same, at "Therefore" (bits) | participation ratio of the frame (of 88) | radii correlation | median radius, dominant well | centre part over frame variance | state part over frame variance | implied correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SR2-NP | 0 | 0.00 | 0.78 | 0.00 | 0.000 | 0.000 | 14.2 | 0.14 | 0.20 | 1.16 | 0.06 | 0.43 |
| SR2-NP | 1 | 0.00 | 1.00 | 0.00 | 0.000 | 0.000 | 31.6 | 0.11 | 1.96 | 1.25 | 0.36 | 0.45 |
| SR2 | 0 | 0.00 | 0.81 | 0.00 | 0.000 | 0.000 | 14.5 | 0.14 | 0.16 | 1.21 | 0.06 | 0.49 |
| SR2 | 1 | 0.52 | 0.91 | 0.08 | 0.001 | 0.000 | 25.4 | 0.13 | 1.89 | 1.49 | 0.49 | 0.57 |
| SR2-2B | 0 | 0.04 | 0.68 | 0.02 | 0.000 | 0.000 | 13.3 | 0.18 | 0.26 | 1.70 | 0.19 | 0.78 |
| SR2-2B | 1 | 0.81 | 0.68 | 0.13 | 0.001 | 0.016 | 24.2 | 0.06 | 1.95 | 2.00 | 1.43 | 0.72 |
| SR2-NP-L8 | 0 | 0.00 | 0.47 | 0.00 | 0.000 | 0.000 | 10.7 | 0.18 | 0.60 | 2.00 | 0.29 | 0.85 |
| SR2-NP-L8 | 1 | 1.30 | 0.64 | 0.94 | 0.005 | 0.000 | 9.5 | 0.16 | 2.04 | 4.08 | 1.81 | 0.90 |
| SR2-NP-L8 | 2 | 1.62 | 0.52 | 0.82 | 0.007 | 0.000 | 10.8 | 0.22 | 2.14 | 4.63 | 2.33 | 0.91 |
| SR2-NP-L8 | 3 | 1.49 | 0.57 | 0.74 | 0.003 | 0.023 | 10.5 | 0.22 | 1.81 | 4.82 | 2.55 | 0.91 |
| SR2-NP-L8 | 4 | 1.45 | 0.57 | 0.54 | 0.003 | 0.019 | 10.7 | 0.20 | 1.69 | 4.39 | 2.32 | 0.89 |
| SR2-NP-L8 | 5 | 1.34 | 0.57 | 0.44 | 0.004 | 0.057 | 11.6 | 0.22 | 1.49 | 3.81 | 2.00 | 0.87 |
| SR2-NP-L8 | 6 | 1.32 | 0.60 | 0.27 | 0.002 | 0.000 | 15.8 | 0.24 | 1.79 | 3.01 | 1.43 | 0.83 |
| SR2-NP-L8 | 7 | 0.77 | 0.85 | 0.14 | 0.001 | 0.009 | 14.3 | 0.31 | 2.34 | 1.89 | 0.61 | 0.70 |

**Token identity.** The share of each reading's whitened variance explained by the identity of the token (tokens seen at least five times, adjusted for the number of groups):

| model | `h0` | `h1` | `h2` | `W0` | `W1` | `S1` | `C1` | `Uh1` | `U1` | `Wu1` | `Wr1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SR2-NP | 0.99 | 0.36 | 0.23 | 0.42 | 0.18 | 0.19 | 0.28 | 0.48 | 0.22 | 0.21 | 0.16 |
| SR2 | 0.99 | 0.35 | 0.23 | 0.43 | 0.17 | 0.19 | 0.28 | 0.48 | 0.20 | 0.20 | 0.14 |
| SR2-2B | 0.99 | 0.39 | 0.20 | 0.52 | 0.26 | 0.20 | 0.29 | 0.46 | 0.29 | 0.29 | 0.28 |
| SR2-NP-L8 | 0.99 | 0.77 | 0.68 | 0.52 | 0.35 | 0.45 | 0.73 | 0.75 | 0.40 | 0.40 | 0.38 |

## 14. Appendix: affine charts, and why the frame uses one

The note says that each token's frame is written "in its own chart". This appendix defines the term, says what the chart of a well is, and gives the reasons for describing the wells in local coordinates at all. The chart is a choice of description made for convenience and accounting: the model computes the same potential, force and step in any coordinates.

### 14.1 Points, vectors and charts

The states live in $\mathbb{R}^{d}$, $d = 384$, read as an affine space: a state $h$ is a point, and the difference of two states, $h - h'$, is a vector. The coordinates of a point depend on a choice of origin and axes; the difference of two points does not depend on the origin.

**Definition (affine chart).** An affine chart of $\mathbb{R}^{d}$ is a map

$$
\varphi(h) = A (h - c),
$$

given by an origin $c \in \mathbb{R}^{d}$ and an invertible matrix $A \in \mathbb{R}^{d \times d}$, whose rows are the chart's axes. It sends the origin to $0$ and can be inverted: $h = c + A^{-1} \varphi(h)$.

**Change of chart.** For two charts $(c_1, A_1)$ and $(c_2, A_2)$, the coordinates of the same point are related by the transition map

$$
\varphi_2 \big( \varphi_1^{-1}(u) \big) = A_2 A_1^{-1} u + A_2 (c_1 - c_2),
$$

an affine map: a linear part from the two sets of axes and a shift from the two origins. Coordinates taken in two different charts can be compared only after one of them is carried into the other chart by this map.

**The model's own chart** is the one with $c = 0$ and $A = I$: the coordinates the model computes in, the same for every token.

**Background.** On a curved manifold, charts cover only part of the space, transitions between them are nonlinear, and comparing vectors at two points needs parallel transport along a path between them. Here the space is flat: every affine chart covers all of $\mathbb{R}^{d}$ and the transition between any two is the closed-form map above. When §9 says that "nothing transports", it means that the matcher does not apply the transition, not that none exists; reading every token in one chart is all that the comparison needs.

### 14.2 The chart of a well

At layer $\ell$ and token $t$, well $k$ has the centre $\mu_k$, the diagonal precision $a_k$, the weight $w_k$ and the stiff factor $B_k$ of §2, all read out of $\xi_t$. Its precision matrix and its Gaussian bump are

$$
P_k = \mathrm{diag}(a_k) + B_k B_k^{\top}, \qquad g_k(h) = w_k \exp \Big( -\tfrac{1}{2} (h - \mu_k)^{\top} P_k (h - \mu_k) \Big),
$$

and the potential is $V_{\theta}(h) = -\sum_k g_k(h)$ (`model_aniso_gaussian_vtheta.py`). $P_k$ is symmetric and positive definite, since every entry of $a_k$ is positive.

**The well's natural chart** has the well's centre as origin and the square root of its precision as axes:

$$
z_k = P_k^{1/2} (h - \mu_k), \qquad (h - \mu_k)^{\top} P_k (h - \mu_k) = \lVert z_k \rVert^2 = q_k .
$$

In these coordinates the bump is a round Gaussian, $g_k = w_k \exp(-\lVert z_k \rVert^2 / 2)$: centre at $0$, spherical contours, and the radius $r_k = \lVert z_k \rVert$ is the distance from the centre in units of the well's own width (the Mahalanobis distance). This is the change of coordinates called whitening in statistics.

**What the frame keeps of it.** The frame does not store $z_k$, which is 384 numbers per well. It stores the radius, the share, and four coordinates along the stiff factor:

$$
u_k = B_k^{\top} (h - \mu_k) \in \mathbb{R}^{4}, \qquad q_k = \sum_{i=1}^{d} a_{k,i} d_{k,i}^{2} + \lVert u_k \rVert^{2}, \qquad d_k = h - \mu_k .
$$

$u_k$ is the displacement from the well's centre measured along the four columns of $B_k$. It is not a full chart: it maps $\mathbb{R}^{384}$ to $\mathbb{R}^{4}$, so many states share the same $u_k$. Since the columns of $B_k$ are not orthonormal, the coordinates carry the stiffness: $\lVert u_k \rVert^{2}$ is exactly the low-rank part of $q_k$. The share of §2 is $s_k = g_k(h) / \sum_j g_j(h)$, the fraction of the potential's depth at $h$ that well $k$ supplies. The pair $(\mu_k(\xi_t), B_k(\xi_t))$, the origin and the stiff axes, is what the note calls the chart of token $t$.

Two tokens $t$ and $t'$ carry two charts, $(\mu_k(\xi_t), B_k(\xi_t))$ and $(\mu_k(\xi_{t'}), B_k(\xi_{t'}))$. The twin algebra of §7 is the transition between them written out: the term with $B_i - B_j$ is the change of axes, the term with $\mu_i - \mu_j$ the change of origin.

### 14.3 Why describe a well in its own chart

The chart changes nothing the model computes. $q_k$ is a number, the same in every chart once the coordinates are transformed, and $V_{\theta}$, its force and the layer step are the same functions of $h$ whatever coordinates they are written in. The local chart is introduced to describe and account for what each well does:

1. **The potential is simplest there.** In model coordinates the force of the bank is

$$
-\nabla_h V_{\theta} = -\sum_k g_k(h) P_k (h - \mu_k),
$$

each well pulling toward its centre with stiffness $P_k$, weighted by how much of it the state feels. In the well's chart a bump is a round unit Gaussian, and the gradient of $\tfrac{1}{2} \lVert z_k \rVert^{2}$ is $z_k$ itself: the coordinates are the displacement the force acts on.

2. **The dynamics separates there.** Near the centre of a well that holds the token alone ($g_j \approx 0$ for $j \ne k$, and $g_k \approx w_k$), the force is linear, $-w_k P_k (h - \mu_k)$. The damped second-order step then follows

$$
m \ddot{h} + m \gamma \dot{h} = -w_k P_k (h - \mu_k).
$$

Write $P_k = Q \Lambda Q^{\top}$ with $Q$ orthogonal and $\Lambda$ the eigenvalues $\lambda_i$, and $y = Q^{\top} (h - \mu_k)$. The equation splits into $d$ independent damped oscillators,

$$
\ddot{y}_i + \gamma \dot{y}_i + \omega_i^{2} y_i = 0, \qquad \omega_i^{2} = w_k \lambda_i / m ,
$$

each relaxing toward the centre. This per-mode picture is what the layer step uses: SR2 integrates the stiffest modes of $V_{\theta}$'s curvature exactly as damped oscillators, and the stability accounting reads $\omega \Delta t$ mode by mode. In the chart the coordinates are the displacement from the attractor, and the step's work is to shrink them.

3. **Accounting per well, in the well's own units.** The frame's blocks answer bookkeeping questions: which well holds the token (the share $s_k$), how deep (the radius $r_k$, in units of that well's width), where in the stiff window ($u_k$), and how the step moved it ($\Delta r_k$, $\Delta u_k$). The same well's numbers can be followed through the layers for one token, and wells of different widths and stiffness are compared on one scale.

4. **The stiff directions are where a well acts.** Along directions with large eigenvalues of $P_k$ the well pulls hard; along the soft ones the state is nearly free. Keeping only the coordinates along $B_k$ compresses each well to the four directions where it constrains the state: 32 numbers for eight wells, instead of $8 \times 384$.

### 14.4 What the chart is not

The chart's origin and axes are set by the token's context, not by the token itself. Coordinates in it describe a token relative to where its context put the wells. That is the right object for questions about the dynamics (§9), and the wrong one for comparing two tokens: their charts differ, and the matcher does not apply the transition between them (§14.1). Reading every token in one chart removes the problem, either the model's own ($c = 0$, $A = I$) or the chart of one reference token, as in construction A of §10. §15 asks whether such charts exist in an attention-based transformer.

## 15. Appendix: charts in an attention-based transformer

The chart of §14.2 needs a potential with wells: its origin is a well's centre and its axes come from the well's precision. An attention-based transformer has neither, so it has no counterpart of this chart and no well frame. What carries over is the general point of §14.1, that coordinates are a choice and readings in two charts cannot be compared directly. It appears in three known ways.

1. **The residual stream's coordinates are a choice.** The residual stream has no privileged basis: an invertible change of its coordinates can be absorbed into the weights that write to it and read from it, giving the same model (Elhage et al., 2021, "A Mathematical Framework for Transformer Circuits"). The residual stream is the transformer's common chart, and every block adds its update in it.
2. **Pre-LN normalises each token by itself, which is not a chart.** Each sub-block reads $g \odot (h - m(h) \mathbf{1}) / s(h) + b$, where $m(h)$ and $s(h)$ are the mean and the spread of the token's own entries. They are set by the token, not by its context, and the map discards the mean and the length, so it cannot be inverted. The centring is the same projection for every token and the rescaling one number per token, so two normalised tokens differ only by a scale, which the query–key product tolerates. The well frame changes both the origin and the axes with the context.
3. **The charts differ by layer.** The tuned lens learns one affine map per layer that carries that layer's residual state into the coordinates of the final layer, where the output head reads it (Belrose et al., 2023, "Eliciting Latent Predictions from Transformers with the Tuned Lens"): a transition map between charts in the sense of §14.1, one per layer rather than one per token.

The GPT-2 template readings use the residual states, the common chart, so the failure of §7 cannot arise there. In Semantic Simulation models the states are in the model's common chart too, which is why the state readings work (0.94 to 0.97 in §8); only the well frame moves each token into a chart of its own.
