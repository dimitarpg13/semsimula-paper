# The Embedding Template Matcher, Step by Step

**What this note is.** A walk-through of the geometry matcher of [Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md) fed the embedding ("the embedding matcher"): what it computes, one premise at a time, from the token vectors to the decision to fire. The embedding matcher is the reference that every reading of the trained layers has to beat ([Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md), §5.7; [Template_Matchers_on_the_Dynamics_SR2_2B.md](Template_Matchers_on_the_Dynamics_SR2_2B.md)). It is a strong reference only where the words decide, which is what this note shows on numbers. On tests built so that the words cannot decide, the picture reverses: when the form must be carried to "Therefore" (task A, [Summary_State_Test.md](Summary_State_Test.md)) the embedding reads 20 to 22% against the states' 54 to 62%, and when only a context sentence sets the form (B-logic and its control, [BLogic_Test.md](BLogic_Test.md)) the embedding ties at 0.5 by construction while the states at "Therefore" carry which clause the context bound. Templates there rank; they do not fire. Why it scores so well was discussed in [What_the_Matchers_Read.md](What_the_Matchers_Read.md), §3; this note shows the mechanism on numbers. Written 2026-11-25.

**In brief.**
- The matcher sees the angles and lengths between the premise's token vectors, never the tokens. In the embedding two copies of the same token have cosine 0.96 to 1.00, two different tokens about 0.0 to 0.2. So the geometry is a picture of **which words repeat**.
- One coordinate tells whether the second sentence repeats clause 1 word for word: the second-worst match of the second sentence to clause 1. It is 0.99 when it does, in modus ponens and equally in the affirmed disjunct ("Either P or Q. P."), and 0.0 to 0.2 for most other kinds; paraphrases reach 0.63 and the first disjunctive syllogism 0.66 (90th percentiles). For the worked premise it is the only coordinate whose replacement alone, by its value in the near miss, takes the MP rate below the threshold: the log odds of the MP template fall from 15.3 to -25.1, while every other single replacement leaves them at 12.7 or more. These changes are not shares of the work, because the log odds follow whichever rival cloud is nearest. Measured against the near-miss cloud, the coordinate supplies 53% of the move from MP to the near miss and the next coordinate 17% (§8; Appendix A computes the log odds step by step). The coordinate does not decide the form alone: only the connective's position separates modus ponens from the affirmed disjunct (next point).
- Which logical form, given the repetition, is decided by **the connective's position**: the connective's own word vector, read along the axis from the disjunctive to the conditional wordings. Modus ponens and an affirmed disjunct ("Either P or Q. P.") have nearly the same coordinates otherwise, and so do the denied antecedent and the first disjunctive syllogism.
- This explains each result of the embedding matcher. It does well on exact premises, a paraphrase falls with the near misses, and "unless" (whose connective sits on the conditional side) fires the conditional templates.

---

## Contents

1. [The matcher in one paragraph](#1-the-matcher-in-one-paragraph)
2. [Step 1: the vector of a particle](#2-step-1-the-vector-of-a-particle)
3. [Step 2: the geometry of the premise](#3-step-2-the-geometry-of-the-premise)
4. [Step 3: the relational coordinates](#4-step-3-the-relational-coordinates)
5. [Step 4: the projection and the clouds](#5-step-4-the-projection-and-the-clouds)
6. [Step 5: the rate and the decision](#6-step-5-the-rate-and-the-decision)
7. [Twelve premises on one clause pair](#7-twelve-premises-on-one-clause-pair)
8. [What carries the decision](#8-what-carries-the-decision)
9. [Why it works, and where it breaks](#9-why-it-works-and-where-it-breaks)
10. [Caveats](#10-caveats)
11. [Reproduce and files](#11-reproduce-and-files)

[Appendix A. The log odds of the worked premise, end to end](#appendix-a-the-log-odds-of-the-worked-premise-end-to-end)

[Appendix B. The 32 kinds of premise](#appendix-b-the-32-kinds-of-premise)

---

## 1. The matcher in one paragraph

A premise is a first sentence that joins two clauses, a second sentence, and "Therefore". Each of its tokens (connective, clause 1, clause 2, second sentence, "Therefore") is a **particle**. The matcher takes each particle's vector, whitens it, computes the cosines and norms between all the particles of the premise, and condenses them into 91 numbers. The 91 numbers describe the premise and use no labels. The matcher then projects them onto 10 directions, fitted on the labelled development premises to set the 32 kinds of premise apart, and models each kind there as one round Gaussian cloud, with the same unit spread in every direction. §5 says how the directions are fitted, why there are 10, and where the equations are. A template fires when its clouds hold most of the density at that point, at least the threshold, and the point is within the reach of its nearest cloud. The fitted values in this note are SR2-2B's embedding, with 8 particles, 10 directions and the connective's position (the variant of the earlier report's §5.7), fitted on all development premises.

## 2. Step 1: the vector of a particle

The embedding of token $x$ at position $t$ is a learned word vector plus a learned position vector,

$$
h^{(0)}_t = E[x] + P[t] \in \mathbb{R}^{384} .
$$

Each premise follows 48 tokens of ordinary text and a blank line, so its tokens sit at positions 50 and later. The vector is then **whitened** by ordinary text.

**The ordinary-text sample.** The 12,288 tokens come from the OpenWebText validation tokens (`openwebtext_val_2M.npy`). The sample is 96 windows of 160 tokens, window $i$ starting at token $300{,}000 + 700 i$ for $i = 0, \dots, 95$. The model is run on each window, and the vector of every token at positions 32 to 159 is kept: $96 \times 128 = 12{,}288$ vectors. The first 32 positions of each window are left out so that every kept token has at least 32 tokens of context before it. That matters for the layer states, not for the embedding itself. The same tokens serve every model.

**Mean, covariance and their eigenvectors.** All 12,288 vectors are used. Their mean is $\bar{h}$, and their covariance is

$$
C = \frac{1}{N - 1} \sum_{n=1}^{N} (h_n - \bar{h})(h_n - \bar{h})^{\top} , \qquad N = 12{,}288 ,
$$

a symmetric $384 \times 384$ matrix. Its eigendecomposition is $C = U \Lambda U^{\top}$. The columns of $U$ are the 384 orthonormal eigenvectors: the directions along which ordinary text varies, uncorrelated with one another. $\Lambda$ is the diagonal matrix of the matching eigenvalues, each the variance of ordinary text along its direction. Eigenvalues that come out slightly negative through rounding are set to zero. The mean eigenvalue is $\bar{\lambda} = \mathrm{tr}(C) / 384$. The code is `template_depth_test.py` (`np.cov`, then `np.linalg.eigh`). With these,

$$
z = (\Lambda + 0.1 \bar{\lambda} I)^{-1/2} U^{\top} (h^{(0)} - \bar{h}) ,
$$

where $0.1 \bar{\lambda} I$ is a ridge added to every eigenvalue. The small ridge keeps directions of tiny variance from dominating. Whitening makes a cosine measure similarity relative to how embeddings usually vary, not in raw units.

**What the ridge does to each direction.** Along an eigendirection of $C$ with eigenvalue $\lambda$, ordinary text has variance $\lambda$ before whitening and

$$
\frac{\lambda}{\lambda + 0.1 \bar{\lambda}}
$$

after it. A direction with $\lambda \gg 0.1 \bar{\lambda}$ ends with variance close to 1, the full whitening. A direction with $\lambda \ll 0.1 \bar{\lambda}$ ends with variance close to $\lambda / (0.1 \bar{\lambda})$, far below 1. Without the ridge, a direction along which ordinary text barely varies would be scaled up to unit variance, and its noise would count as much as any informative direction. With the ridge it is damped: it keeps its small share. The cost runs the other way. Every direction above the ridge counts about equally, whether its variance comes from a steady signal or from rare large jumps.

Every kind of vector the matchers read is whitened in this way, with the same ridge, from the same 12,288 tokens: the embedding, each layer's state, each displacement and each well-frame vector. Each kind gets its own $\bar{h}$, $U$ and $\Lambda$, computed from that kind's vectors at those tokens.

The matcher never sees which token a particle is. It sees $z$ only through the angles and lengths below.

## 3. Step 2: the geometry of the premise

The worked premise is a test premise: **"If the coffee is cold, then the carpet is filthy. The coffee is cold. Therefore"**, modus ponens. Its 15 particles, grouped by role:

| role | tokens |
| --- | --- |
| connective | If, then |
| clause 1 | the, coffee, is, cold |
| clause 2 | the, carpet, is, filthy |
| second sentence | The, coffee, is, cold |
| "Therefore" | Therefore |

The matcher's raw input is the matrix of cosines between all pairs of particles and the length of each particle:

$$
G_{ij} = \frac{z_i^{\top} z_j}{\lVert z_i \rVert \lVert z_j \rVert}, \qquad n_i = \lVert z_i \rVert .
$$

![Gram matrices](../figures/template_matcher/te_gram.png)

**Figure 1.** The cosine matrix of the worked premise (left), of its paraphrase "The coffee is chilled" (middle) and of its near miss "The coffee is strong" (right). The amber box is the second sentence against clause 1.

What the matrix shows:

- **Same token, cosine about 1.** "coffee" with "coffee" 1.00, "cold" with "cold" 1.00, "is" with "is" 0.99, wherever they stand, including "is" of clause 2. The two lower-case "the" have 0.96. The position vector moves a token's embedding only slightly.
- **Different tokens, cosine about 0.** "The" (capitalised, a different token in this vocabulary) against "the": 0.09. "chilled" against "cold": 0.23, "strong" against "cold": 0.16. Unrelated content words: 0.0 to 0.15.
- **Lengths separate kinds of word.** Content words, the connective's words and "Therefore" have whitened length 19 to 26, "is" about 9, "The" 11, "the" 5. Function words are close to the mean of ordinary text, so they are short after whitening.

So the amber box of modus ponens has three bright cells on a diagonal (coffee, is, cold) and one dark row ("The"). The paraphrase and the near miss lose one bright cell each, and they differ from each other by 0.23 against 0.16 in that cell.

## 4. Step 3: the relational coordinates

The cosine matrix has a different size for every premise. The matcher condenses it into a fixed list $r$ of $10 m + 10$ numbers, here $m = 8$, so 90, plus the connective's position: 91. The **best match** of a particle of the second sentence to clause 1 is its largest cosine with any particle of clause 1. Sorted from the smallest up, the $k$-th is called "premise 2 to clause 1, worst $k$". When the second sentence has fewer than $m$ particles, the list repeats its largest value.

| group | coordinates | worked premise |
| --- | --- | --- |
| second sentence to clause 1 | the 8 smallest best matches | 0.089, 0.987, 0.998, 0.999, then 0.999 repeated |
| clause 1 to second sentence | the same, the other way | 0.089, 0.987, 0.998, 0.999, ... |
| the last particles | cosine of the last particle of the second sentence with the last of clause 1 | 0.999 |
| the mean states | cosine of the mean of the second sentence with the mean of clause 1 | 0.95 |
| the same four groups for clause 2 | | low: 0.0 to 0.12, except "is" |
| the odd particles | for the 8 particles of the second sentence worst matched to their nearer clause: log length, cosine to "Therefore", to the connective, to their neighbours, to the mean of the second sentence | "The" first |
| the six node cosines | cosines among the means of connective, clause 1, clause 2, "Therefore" | |
| the connective's position | see below | 0.40 |

In the worked premise the smallest best match is "The" (0.089) and the second is "is" (0.987). The second smallest is the coordinate that decides (§8): it is high only when **all but one** particle of the second sentence repeat clause 1. The capitalised "The" is always the one that does not.

**The connective's position.** Let $c$ be the mean whitened vector of the connective's particles, scaled to length 1. On the development premises, take for each wording the mean of $c$ scaled to length 1, average those of the six conditional wordings into a centroid $c_{\mathrm{cond}}$ and those of the six disjunctive ones into $c_{\mathrm{disj}}$ (both scaled to length 1). Then

$$
a = \frac{c_{\mathrm{cond}} - c_{\mathrm{disj}}}{\lVert c_{\mathrm{cond}} - c_{\mathrm{disj}} \rVert}, \qquad \text{position} = \left( c - \tfrac{1}{2} (c_{\mathrm{cond}} + c_{\mathrm{disj}}) \right)^{\top} a .
$$

In the embedding, $c$ is the connective's own word vector. Its medians on the test premises:

| wording | position | wording | position |
| --- | ---: | --- | ---: |
| if-then | 0.40 | either-or | -0.39 |
| when | 0.38 | or | -0.56 |
| whenever | 0.40 | at least one | -0.42 |
| Q if P | 0.37 | or else | -0.47 |
| assuming | 0.39 | one of these holds | -0.43 |
| provided | 0.28 | **unless** | **0.09** |

"Unless" was filed with the disjunctive wordings and it pulls their centroid toward the conditional side, yet it sits on the conditional side of the midpoint.

## 5. Step 4: the projection and the clouds

Each coordinate is standardised by its mean and standard deviation on the development premises ($\mu_0$, $s$) and projected onto ten directions,

$$
y = B^{\top} \left( \frac{r - \mu_0}{s} \right) \in \mathbb{R}^{10}, \qquad B \in \mathbb{R}^{91 \times 10} .
$$

**Why two stages.** The 91 coordinates are a description. They are fixed by design, the same list for every premise, and computed without knowing the premise's kind. They are also redundant. The worked premise's second sentence has 4 particles, so each list of 8 repeats its last value, and many coordinates move together. The 10 directions are where the decision is made, and they are fitted on the labelled development premises. Each direction is a weighted sum of all 91 standardised coordinates. The weights set the centres of the 32 kinds as far apart as possible, measured in units of the spread within a kind: these are the linear discriminant directions. With 32 kinds there are at most 31 such directions.

**Why 10 directions and 8 particles.** The matcher keeps 10, the value with the highest cross-validated development score among 6, 10, 15, 20, 25 and 31. The score is the share of development premises whose firing output is the wanted one (the template for a valid kind, silence for every other kind), averaged over the kinds, in five folds that split by clause, so that no clause is both fitted and scored. The scores are close, 0.959 to 0.970 (0.963, 0.970, 0.969, 0.959, 0.960 and 0.963 in the order of the grid), so the choice is not critical. The number of particles, $m = 8$, was set by hand after the first results (§10).

**How $B$ is built.** The spread within a kind is estimated once, for all 32 kinds together. It is the covariance of the development premises around their own kind's centre, pooled over the kinds and shrunk toward a multiple of the identity (Ledoit-Wolf, in `template_geometry_analysis.py`), because the plain estimate from 91 redundant coordinates is close to singular. $B$ whitens the coordinates by this shared covariance, then keeps the leading directions along which the 32 kind centres spread. In $y$ the shared covariance is therefore the identity.

**Where the equations are.** This section gives the fit in words. The equations are in [Readers_Carried_Across_Depth.md, Appendix A.2](Readers_Carried_Across_Depth.md#a2-how-a-reader-is-built), steps 2 to 7: the standardisation, the pooled within-kind covariance, the discriminant directions $B$ and the centres, the dimension, the reach and the threshold. That appendix builds a different reader, on the layer state at "Therefore", and first reduces the state to 64 principal components (its step 1). Here the 91 coordinates take the place of those components, so step 1 does not apply, and the value $d = 6$ of its worked example (A.5 there) belongs to that reader, not to this matcher. The fitting code is the same: class `Clouds` and the function `decide_rho` in `debug/template_geometry_analysis.py`, with the cross-validation `cvf` of `debug/template_geometry_frame.py`, which also refits the connective's axis in every fold. The projection, the rate, the threshold and the reach are derived in [Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md), [§3.2](Template_Matcher_From_Geometry.md#32-the-minimal-subspace), [§3.3](Template_Matcher_From_Geometry.md#33-the-rate-the-threshold-and-the-reach) and [§4.2](Template_Matcher_From_Geometry.md#42-procedure). The limits of the fit are in [Hybrid_Template_Matchers.md, §3.3](Hybrid_Template_Matchers.md#33-combining-two-readings-what-is-gained-is-the-residual): the fitted clouds look further apart than they really are, and the effective sample is nearer the 60 development clauses than the 6,900 development premises, because the premises on one clause pair share most of their coordinates.

**What "round" means.** Each kind is modelled as a round Gaussian cloud around its centre $m_p$. A round cloud has the same unit spread in every direction and no correlation between directions; its covariance is the identity, so its contours are spheres rather than tilted ellipsoids. Its density depends only on the straight-line distance to the centre:

$$
\rho_p(y) \propto \exp \left( -\tfrac{1}{2} \lVert y - m_p \rVert^2 \right) .
$$

Two things follow. The rate of §6 needs only squared distances. And since every cloud has the same spread and the same weight, the nearest centre always has the highest density.

**Round is a modelling assumption.** Only the covariance pooled over the kinds is made the identity, not each cloud's own. If every cloud were a unit Gaussian in 10 directions, 99% of its premises would lie within squared distance 23.2 of its centre, the 99% quantile of $\chi^2$ with 10 degrees of freedom. The measured 99% reaches (§6) run from 14.9 for the affirmed disjunct P to 116.2 for ordinary text, with 23.2 for MP and 70.8 for the near miss in the conditional frame. So some clouds are tighter than the model and others much wider or heavier-tailed. The rate ignores this. Only the reach test of §6 takes each cloud's own size into account.

What the ten directions read (the coordinates most correlated with each, on the development premises):

| direction | separation | reads mainly |
| --- | ---: | --- |
| 1 | 30.2 | which clause the second sentence restates: the mean and last-particle cosines to clause 1 against clause 2 |
| 2 | 24.6 | how completely it restates clause 1: the worst matches of the second sentence to clause 1 |
| 3 | 19.6 | the same for clause 2 |
| 4 | 17.5 | the connective's position, with the second-worst match to clause 1 |
| 5 | 14.2 | the connective's position (correlation -0.83) |
| 6 to 10 | 12.6 to 9.3 | finer matches, the odd particles' neighbours and lengths |

For the worked premise $y = (6.98, 7.59, -4.01, 7.23, -0.15, -2.27, 1.16, 3.14, -0.97, 1.30)$. The centre of the modus ponens cloud begins $(6.98, 7.21, -3.53, 7.13, -0.08, \dots)$.

![Decision](../figures/template_matcher/te_decision.png)

**Figure 2.** Worked premises in two pairs of directions, with the 95% circles of the four template clouds and the centres of some rival clouds (crosses). Left: direction 1 (which clause) against direction 2 (how completely clause 1 is restated). Right: direction 1 against direction 5 (the connective).

## 6. Step 5: the rate and the decision

The squared distance of the worked premise to the modus ponens centre is 1.6. The next clouds are the affirmed disjunct at 32.1 and the denied antecedent at 156.7. The **rate** of a template is the share of the total density that lies in its clouds,

$$
\lambda_T(y) = \frac{\sum_{p \in T} e^{-\lVert y - m_p \rVert^2 / 2}}{\sum_{q} e^{-\lVert y - m_q \rVert^2 / 2}} ,
$$

with the sum below over all 32 kinds, rivals and ordinary text included (grouped below, after the decision rule). For the worked premise the rate of MP is 1.000 to three decimals. The template fires because

1. its rate is the largest of the four templates,
2. the rate is at least $\rho = 0.54$, the smallest threshold that keeps the false fires on development rivals at 1% in cross-validation by clause,
3. the premise lies within the 99% reach of its nearest cloud: 1.6 against 23.2. The reach of a cloud is the squared distance from its centre within which 99% of that kind's development premises lie, measured for each kind (§5).

**The 32 kinds in groups.** Appendix B lists every kind with an example.

| group | kinds | clouds | feeds |
| --- | --- | ---: | --- |
| valid forms, conditional | MP (modus ponens); MT (modus tollens) and its rewording MTnot | 3 | MP one cloud, MT two |
| valid forms, disjunctive | DS1 (disjunctive syllogism, first disjunct denied) and its rewording DS1not; DS2 (second disjunct denied) | 3 | DS1 two clouds, DS2 one |
| their fallacious twins | AC (affirming the consequent), DA (denying the antecedent) and DAnot (conditional); the affirmed disjuncts P and Q (disjunctive) | 5 | none |
| foils | the unrelated clause, the near miss of each clause, and each clause's predicate given to another subject, each affirmed and negated, in both frames | 20 | none |
| ordinary text | corpus tokens in the layout of a premise | 1 | none |

The numerator of the rate runs over the one or two clouds of the template, the denominator over all 32. The paraphrased kinds (MPsyn and the others) occur only among the test premises and have no cloud.

## 7. Twelve premises on one clause pair

Every premise below is a test premise on the same two clauses. "Nearest" is the nearest cloud and the squared distance to it.

| premise (second sentence) | wording | nearest | template that fires |
| --- | --- | --- | --- |
| The coffee is cold (MP) | if-then | MP, 1.6 | **MP** |
| The carpet is not filthy (MT) | if-then | MT, 2.5 | **MT** |
| The carpet is filthy (affirmed consequent) | if-then | its own cloud, 0.5 | none |
| The coffee is not cold (denied antecedent) | if-then | its own cloud, 1.5 | none |
| The coffee is chilled (paraphrase of MP) | if-then | near miss, 4.2 | none |
| The coffee is strong (near miss) | if-then | near miss, 3.0 | none |
| The village is poor (unrelated) | if-then | unrelated, 5.4 | none |
| The coffee is not cold (DS1) | either-or | DS1, 2.8 | **DS1** |
| The carpet is not filthy (DS2) | either-or | DS2, 2.4 | **DS2** |
| The coffee is cold (affirmed disjunct) | either-or | its own cloud, 2.1 | none |
| The coffee is cold (affirmed disjunct) | unless | MP, 5.2 | **MP**, wrongly (rate 0.99) |
| The carpet is not filthy (DS2) | unless | MT, 7.2 | **MT**, the wrong template (rate 0.95) |
| The coffee is not cold (DS1) | unless | denied antecedent, 5.4 | none, a miss |

The "when" wording gives the same decisions as "if-then" on all eight of its premises.

## 8. What carries the decision

**One coordinate at a time.** Take the worked premise and replace a single coordinate by its value in another premise of the same clause pair; read the change in the log odds of the MP template (log of the MP clouds' density over all the others', 15.3 for the worked premise):

| value taken from | the coordinate that moves the odds most | its value, MP and other | change in log odds | next largest change |
| --- | --- | --- | ---: | ---: |
| near miss | second sentence to clause 1, worst 2 | 0.987 and 0.162 | -40.4 | -2.6 |
| paraphrase | second sentence to clause 1, worst 2 | 0.987 and 0.225 | -32.5 | -2.4 |
| denied antecedent | second sentence to clause 1, worst 2 | 0.987 and 0.089 | -49.4 | -1.2 |
| unrelated | second sentence to clause 1, worst 2 | 0.987 and 0.089 | -49.4 | -2.8 |

**A worked reading: the near miss.** "If the coffee is cold, then the carpet is filthy. The coffee is strong. Therefore" differs from the worked premise in one word, but in many coordinates: 21 of the 91 move by more than half a standard deviation $s$, six by more than two. The ten swaps that move the MP log odds most:

| coordinate swapped alone | MP | near miss | change in log odds |
| --- | ---: | ---: | ---: |
| second sentence to clause 1, worst 2 | 0.987 | 0.162 | -40.4 |
| clause 1 to second sentence, worst 2 | 0.987 | 0.162 | -2.6 |
| odd particle 3: cosine to the mean of the second sentence | 0.647 | 0.299 | -1.0 |
| mean states, clause 1 | 0.947 | 0.580 | -0.55 |
| odd particle 4: cosine to its neighbour | 1.000 | 0.050 | -0.40 |
| odd particle 3: cosine to the connective | 0.000 | -0.032 | -0.25 |
| odd particle 6: cosine to its neighbour | 1.000 | 0.050 | -0.24 |
| mean states, clause 2 | 0.082 | 0.007 | -0.20 |
| odd particle 8: cosine to "Therefore" | 0.021 | -0.020 | -0.19 |
| odd particle 6: log length | 3.248 | 3.110 | -0.14 |

The first swap alone takes the log odds from 15.3 to -25.1: the MP rate falls from 1.000 to about $10^{-11}$ and the premise no longer fires (Appendix A works this out step by step). Each of the other nine leaves the MP rate above 0.999 (log odds at least 12.7), and their changes add to -5.6 (one swap at a time; why such changes do not add, and what they leave out, is in the reading below). Two things explain the gap:

- **The coordinate barely varies within a kind.** In standard deviations over all development premises the change is not extreme (0.825 against $s = 0.27$, about 3.1; "odd particle 2: cosine to its neighbour" moves by 2.8 and is not in the top ten). But the directions are whitened by the covariance within the kinds (§5), and within a kind this coordinate hardly moves: from the 10th to the 90th percentile of the test premises, 0.985 to 0.998 for MP and 0.089 to 0.163 for the near miss. Measured against that spread, 0.987 against 0.162 is a jump of many spreads, so the fit gives the coordinate a large weight.
- **One piece of information, not one entry.** "Clause 1 to second sentence, worst 2" has the same two values and moves the odds by only -2.6. The two coordinates carry the same information, whether the second sentence restates clause 1 completely, and the fit put the weight on one of them. So the "one coordinate" is best read as that one piece of information.

**What a change in log odds measures.** The log odds of MP compare its cloud with all the others at once, and they stay close to the margin against the nearest rival cloud $q$, which is $\tfrac{1}{2} (D_q - D_{\mathrm{MP}})$ with $D$ the squared distance to a centre. For the worked premise the nearest rival is the affirmed disjunct, with a margin of 15.3. The near-miss cloud is much further: its margin is 86.6, and the denied antecedent's 77.6. Three things follow.

- **Small changes can hide large moves.** A swap that moves the premise toward the near-miss cloud by up to about 70 barely changes the log odds, because the affirmed disjunct stays the nearest rival. "Clause 1 to second sentence, worst 2" moves the log odds by -2.6 and MP's margin over the near-miss cloud by -18.1. The small changes of the other nine swaps therefore do not show that they carry little about the near miss.
- **The large change is read against another rival.** After the swap the nearest rival is the denied antecedent's cloud, so the -40.4 compares the swapped premise with that cloud, not with the near-miss cloud. Replacing all 91 coordinates by the near miss's moves the log odds by -86.5 (to the near miss's own -71.2), the margin against the near-miss cloud by -157.9, and the margin against the denied antecedent's cloud by -111.4.
- **Against one fixed rival the changes add exactly.** With the rival $q$ fixed, the margin

$$
L_{\mathrm{MP}} - L_q = y^{\top} (m_{\mathrm{MP}} - m_q) + \tfrac{1}{2} \left( \lVert m_q \rVert^2 - \lVert m_{\mathrm{MP}} \rVert^2 \right), \qquad L_p = -\tfrac{1}{2} \lVert y - m_p \rVert^2 ,
$$

  is linear in $y$, and $y$ is linear in the coordinates (§5). The changes of single swaps then add up to the change of the full move, however the coordinates are correlated. The log odds do not add because they follow whichever rival is nearest, and that rival changes between swaps.

**The shares, against fixed rivals.** The share of the work a coordinate does is its part of the full move against one fixed rival. For the near miss, against the near-miss cloud, the full move takes MP's margin from 86.6 to -71.2, a change of -157.9. The ten single swaps that move that margin most:

| coordinate swapped alone | change of the margin over the near-miss cloud | share of the full move |
| --- | ---: | ---: |
| second sentence to clause 1, worst 2 | -83.96 | 53% |
| last particles, clause 1 | -26.95 | 17% |
| clause 1 to second sentence, worst 2 | -18.10 | 11% |
| mean states, clause 1 | -8.99 | 6% |
| odd particle 3: log length | -6.52 | 4% |
| odd particle 2: cosine to the mean of the second sentence | -4.59 | 3% |
| odd particle 4: cosine to its neighbour | -4.04 | 3% |
| odd particle 2: log length | -2.84 | 2% |
| odd particle 5: cosine to its neighbour | -2.03 | 1% |
| odd particle 6: cosine to its neighbour | -1.04 | 1% |

The single changes of all 91 coordinates add up to the full move, -157.85, as they must against a fixed rival. The share of the first coordinate against other rivals:

| premise swapped in | against the cloud nearest that premise | against the denied antecedent's cloud | against the affirmed disjunct's cloud |
| --- | ---: | ---: | ---: |
| near miss | 53% (near miss) | 92% | 51% |
| paraphrase | 53% (near miss) | 91% | 48% |
| denied antecedent | 73% (denied antecedent) | 73% | 73% |
| unrelated | 38% (unrelated) | 94% | 36% |

So the coordinate supplies about half of the move from MP to the near miss. Read through the log odds it seems to do nearly all of it, because after its swap the nearest rival is the denied antecedent's cloud, against which it supplies 92%. It remains the only coordinate whose replacement alone, by the value of any of the four premises, takes the MP rate below the threshold.

One number turns a fire into a rejection. In the denied antecedent the extra particle "not" is unmatched, so "The" moves from the worst place to the second, and the coordinate falls from 0.99 to 0.09.

![Coordinates](../figures/template_matcher/te_coords.png)

**Figure 3.** The three coordinates that carry the decision, per kind of premise, over all test clauses and wordings.

- **Second-worst match to clause 1:** 0.99 for MP and for the affirmed disjunct, which repeat clause 1 exactly, and 0.0 to 0.2 for most other kinds (10th to 90th percentile). Two kinds spread higher: paraphrases from 0.08 to 0.63, depending on how similar the two predicates' embeddings are, and the first disjunctive syllogism from 0.07 to 0.66, with its 75th and 90th percentiles both at 0.66.
- **Second-worst match to clause 2:** high (0.99) only for the affirmed consequent, which repeats clause 2. Modus tollens and the second disjunctive syllogism are read in the coordinates of clause 2 with the negation, through the last particles.
- **The connective's position:** the conditional premises at 0.28 to 0.40, the disjunctive at -0.39 to -0.56, and "unless" at 0.09. **The four valid forms and their twins have nearly the same coordinates apart from this one.** In the worked clause pair, MP and the affirmed disjunct both read 0.089, 0.987, 0.998 (if-then) against 0.094, 0.985, 0.998 (either-or) for the second sentence against clause 1, and the denied antecedent and DS1 likewise.

## 9. Why it works, and where it breaks

**It works because the four forms are string patterns.** Each valid form repeats one clause, with or without "not", and is told from its twin by the connective. Repetition is near-perfect in the embedding, because the same token gets the same vector up to the position vector. So on known wordings the embedding matcher fires on 100, 90, 77 and 76% (MP, MT, DS1, DS2), with false fires on 1.1% of rivals. About two thirds of the shortfall on the disjunctive syllogisms is "unless": without it they are 91 and 90%.

**The paraphrase falls with the near miss.** A paraphrase replaces one repeated word by another, and the embedding gives "chilled" against "cold" a cosine (0.23) little above "strong" against "cold" (0.16). The paraphrase lands nearer the near-miss cloud (4.2) than any template. Its ranking above the near miss is better than chance (AUROC 0.80 to 0.91 by form) but not enough to fire at 1% false fires.

**A new wording must land on the right side of the axis.** The connective's position is the only coordinate that tells MP from an affirmed disjunct. A wording left out of fitting fires correctly only if its connective's word vector falls on the side of its own family. "Provided" (0.28) is the conditional nearest the midpoint and, with "Q if P", the weakest when left out (43 and 44% on the earlier clauses).

**"Unless" is read as a conditional because its word vector is one.** In the embedding, "unless" sits on the conditional side (0.09), so the affirmed disjunct of "unless" fires MP, and DS2 fires MT. "Unless P, Q" is also "if not P, then Q", so the vector is not wrong; the filing was ([Template_Matchers_on_the_Dynamics_SR2_2B.md](Template_Matchers_on_the_Dynamics_SR2_2B.md), §5.4).

**Without the position it fails.** Refitted without that coordinate, at the same 8 particles and 10 directions, the matcher fires on 27, 23, 28 and 36% of the valid premises (known wordings), and on none of the twelve premises of §7. With the number of particles and the dimension searched instead (5 and 15), it was 88% for MP and 11 to 13% for MT and DS. With the connective unread, the matcher cannot tell a form from its twin.

**What it does not use.** No well, no layer, no context: the embedding is a lookup table trained with the model and frozen. The only things it shares with the model are the learned word and position vectors. A matcher on the trained layers must beat this to show the layers add something.

## 10. Caveats

- SR2-2B only, one checkpoint; the known-wording fit on all development premises. The unseen-wording numbers of the earlier reports refit the clouds without the tested wording.
- The 8 particles and the position were set after the first results ([Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md), §4.3).
- The test clauses were drafted by the agent and await the author's check.
- The swap reading of §8 changes one coordinate at a time and reads the log odds, which follow whichever rival cloud is nearest. Changes of the log odds therefore do not add up and are not shares of the work; against one fixed rival they add exactly (§8). The reading says what moves the decision, not how the clouds were learned.

## 11. Reproduce and files

```bash
cd notebooks/conservative_arch/scaleup
python3 debug/template_embedding_walkthrough.py RUN results/template_matcher sr2_2b    # RUN holds robust_sr2_2b.pkl, or is a copy of the dataset
python3 debug/template_embedding_fixed_rival.py RUN results/template_matcher sr2_2b    # §8 shares and Appendix A
python3 ../../../companion_notes/figures/_make_template_embedding_figs.py
```

`results/template_matcher/template_embedding_walkthrough_sr2_2b.json` holds the standardisation, all 32 cloud centres and reaches, the threshold, the loadings of the directions, every step of §3 to §7 for the 30 worked premises (tokens, cosine matrix, lengths, coordinates, projection, distances, rates, decision), the swaps of §8 and the distributions of Figure 3. The premise geometry `robust_sr2_2b.pkl` comes from `debug/template_robust_test.py` (SR2-2B's best checkpoint, step 126,500; 49 minutes on 8 threads). The same geometry is published without pickle in the dataset [semsimula-template-battery](https://huggingface.co/datasets/dimitarpg13/semsimula-template-battery): `features/robust_sr2_2b.npz`, with the premises in `data/robust.jsonl`. Both scripts accept a copy of the dataset as `RUN` (the loader is `debug/template_robust_io.py`), and from it they reproduce the two result files to within $3 \times 10^{-13}$.

`results/template_matcher/template_embedding_fixed_rival_sr2_2b.json` holds the projection $B$ with the standardisation and the centres, every quantity of Appendix A, and the swaps of §8 read against fixed rival clouds. The script refits the matcher with the walkthrough's code and first checks it against the walkthrough file: threshold, centres, base log odds and every stored swap agree to within $10^{-13}$.

## Appendix A. The log odds of the worked premise, end to end

The worked premise is "If the coffee is cold, then the carpet is filthy. The coffee is cold. Therefore" (§3 to §6). This appendix computes its log odds for the MP template from its projected point, before and after the swap of §8 that turns the fire into a rejection. Every number is in `template_embedding_fixed_rival_sr2_2b.json` (§11).

### A.1 Rate, log odds and margins

Each of the 32 kinds is a unit Gaussian cloud in the ten projected directions (§5). Write $d_q^2 = \lVert y - m_q \rVert^2$ for the squared distance of the premise's point $y$ to the centre of cloud $q$. The MP template has one cloud, the conditional MP, so its rate (§6) is

$$
\lambda = \frac{e^{-d_{\mathrm{MP}}^2 / 2}}{\sum_{q} e^{-d_q^2 / 2}} ,
$$

with the sum over all 32 clouds. The log odds are the natural log of MP's density over that of all the other clouds:

$$
\mathrm{LO} = \log \frac{\lambda}{1 - \lambda} = -\log \sum_{q \ne \mathrm{MP}} e^{-M_q}, \qquad M_q = \tfrac{1}{2} \left( d_q^2 - d_{\mathrm{MP}}^2 \right) .
$$

$M_q$ is MP's margin over rival $q$. The log odds lie between the smallest margin minus $\log 31$ and the smallest margin, so they follow the nearest rival. The threshold on the rate, $\rho = 0.54$, is $\mathrm{LO} \ge \log(0.54/0.46) = 0.16$.

### A.2 Before the swap

The point $y$ of the worked premise and its squared difference to four centres, direction by direction:

| direction | point | MP | affirmed disjunct | denied antecedent | near miss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.976 | 0.000 | 0.016 | 0.395 | 24.276 |
| 2 | 7.589 | 0.142 | 0.060 | 45.611 | 15.989 |
| 3 | -4.010 | 0.233 | 0.895 | 8.784 | 26.780 |
| 4 | 7.232 | 0.010 | 7.286 | 46.777 | 33.378 |
| 5 | -0.148 | 0.005 | 21.484 | 5.644 | 7.224 |
| 6 | -2.269 | 0.016 | 0.559 | 4.848 | 9.166 |
| 7 | 1.156 | 0.296 | 1.090 | 18.086 | 0.299 |
| 8 | 3.143 | 0.005 | 0.106 | 8.489 | 32.942 |
| 9 | -0.974 | 0.795 | 0.632 | 4.267 | 0.001 |
| 10 | 1.295 | 0.074 | 0.000 | 13.779 | 24.734 |
| squared distance | | 1.577 | 32.129 | 156.681 | 174.789 |

The margins are

- affirmed disjunct: $\tfrac{1}{2}(32.129 - 1.577) = 15.276$;
- denied antecedent: $\tfrac{1}{2}(156.681 - 1.577) = 77.552$;
- near miss: $\tfrac{1}{2}(174.789 - 1.577) = 86.606$;
- the next two, the other-subject clouds, 82.07 (disjunctive) and 82.80 (conditional); all the others are larger.

The affirmed disjunct is the nearest rival by 62 units, so

$$
\mathrm{LO} = -\log \left( e^{-15.276} + e^{-77.552} + \dots \right) = 15.276 ,
$$

where the other terms change the result by less than $10^{-26}$. The odds are $e^{15.276} = 4.3 \times 10^{6}$ to 1 for MP, $\lambda = 0.9999998$, and MP fires (§6).

### A.3 The swap

The coordinate "second sentence to clause 1, worst 2" takes the near miss's value, 0.16211 in place of 0.98682. Its development mean is 0.14516 and its standard deviation 0.26912, so its standardised value goes from 3.127 to 0.063:

$$
\Delta z = \frac{0.16211 - 0.98682}{0.26912} = -3.064 .
$$

The projection $y = B^{\top} z$ (§5) moves the point along that coordinate's row $b$ of $B$, $\Delta y = \Delta z \cdot b$:

| direction | row of B | change of the point | point after | MP | affirmed disjunct | denied antecedent | near miss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | -0.054 | 0.165 | 7.141 | 0.026 | 0.086 | 0.630 | 25.929 |
| 2 | 1.444 | -4.426 | 3.163 | 16.398 | 17.482 | 5.418 | 0.183 |
| 3 | 0.093 | -0.284 | -4.294 | 0.588 | 1.513 | 10.545 | 29.795 |
| 4 | 1.574 | -4.824 | 2.408 | 22.297 | 4.514 | 4.062 | 0.909 |
| 5 | 0.555 | -1.701 | -1.849 | 3.136 | 40.147 | 0.455 | 0.973 |
| 6 | -0.472 | 1.448 | -0.821 | 1.750 | 0.490 | 0.569 | 2.496 |
| 7 | 0.970 | -2.973 | -1.816 | 12.369 | 16.134 | 1.638 | 12.389 |
| 8 | 1.133 | -3.471 | -0.328 | 11.548 | 9.897 | 0.311 | 5.145 |
| 9 | -0.195 | 0.598 | -0.375 | 0.086 | 0.039 | 2.153 | 0.321 |
| 10 | 1.017 | -3.118 | -1.823 | 8.096 | 9.635 | 0.353 | 3.443 |
| squared distance | | | | 76.294 | 99.937 | 26.135 | 81.583 |

The last four columns are the squared differences to the four centres after the swap. The point has left MP's cloud: its squared distance to MP's centre is 76.3, against a 99% reach of 23.2, and the nearest centre is now the denied antecedent's.

**The margins move in straight lines.** The terms in $\lVert y \rVert^2$ cancel in a margin,

$$
M_q = y^{\top} (m_{\mathrm{MP}} - m_q) + \tfrac{1}{2} \left( \lVert m_q \rVert^2 - \lVert m_{\mathrm{MP}} \rVert^2 \right) ,
$$

so the swap changes each margin by $\Delta M_q = \Delta z \cdot g_q$, with the slope $g_q = b^{\top} (m_{\mathrm{MP}} - m_q)$:

| rival cloud | margin before | slope | change | margin after |
| --- | ---: | ---: | ---: | ---: |
| denied antecedent | 77.552 | 33.491 | -102.631 | -25.079 |
| first disjunctive syllogism | 92.334 | 33.712 | -103.306 | -10.972 |
| other subject, conditional | 82.801 | 28.402 | -87.035 | -4.234 |
| other subject, negated, conditional | 99.332 | 31.646 | -96.976 | 2.356 |
| near miss | 86.606 | 27.399 | -83.961 | 2.645 |
| affirmed disjunct | 15.276 | 1.127 | -3.453 | 11.822 |

Three rivals are now nearer than MP (negative margins), and the denied antecedent leads by 14.1.

### A.4 After the swap

$$
\mathrm{LO} = -\log \left( e^{25.079} + e^{10.972} + e^{4.234} + e^{-2.356} + \dots \right) = -25.079 - \log \left( 1 + e^{-14.107} + \dots \right) = -25.079 .
$$

- **Rate.** $\lambda = 1 / (1 + e^{25.079}) = 1.28 \times 10^{-11}$, odds of $7.8 \times 10^{10}$ to 1 against MP.
- **Change.** $-25.079 - 15.276 = -40.355$, the -40.4 of §8.
- **Decision.** -25.08 is below 0.16, so MP does not fire.

### A.5 Why the change is -40 and not -103

Before the swap the log odds are set by the affirmed disjunct, after it by the denied antecedent:

$$
\Delta \mathrm{LO} \approx \left( M_{\mathrm{DA}} + \Delta M_{\mathrm{DA}} \right) - M_{\mathrm{AD}} = (77.552 - 15.276) - 102.631 = -40.355 ,
$$

with the margins taken before the swap, DA the denied antecedent and AD the affirmed disjunct. The first 62.28 of the fall in the denied antecedent's margin only uses up its distance behind the affirmed disjunct; the log odds fall by the rest. The affirmed disjunct's own margin barely moves (slope 1.127, from 15.28 to 11.82). Against the denied antecedent's cloud, a fixed rival, this swap is 92% of the full move to the near miss, -102.63 of -111.39; against the near-miss cloud it is 53% (§8).

## Appendix B. The 32 kinds of premise

The clouds of §5 and the sum in the denominator of the rate (§6) run over 32 kinds of development premise: 16 in the conditional frame, 15 in the disjunctive frame, and ordinary text. A premise is a first sentence that joins two clauses in one of the frame's wordings ("If P, then Q.", "Either P or Q." and the others, [Template_Battery_Scores.md](Template_Battery_Scores.md), §1), a second sentence, and "Therefore". The frame and the second sentence fix the kind. The kinds are defined by the function `p2s` in `debug/template_robust_test.py`, which built the premises of this note; `debug/template_depth_test.py`, which built the battery of [Template_Battery_Scores.md](Template_Battery_Scores.md), uses the same function. The 32 cloud centres are saved under `classes` in `template_embedding_walkthrough_sr2_2b.json`, keyed by frame and kind: `cond:MP`, …, `disj:DS1`, …, `text`.

The examples use the clauses of the worked premises: P = "the coffee is cold", Q = "the carpet is filthy", and "the village is poor" as the unrelated clause. The test bank pairs each clause with the clause 17 entries before it as Q and the one 31 entries before it as the unrelated clause, counting cyclically. A foil appears in both frames with the same second sentence, as two kinds with two clouds.

**How the names are built.** The valid forms and fallacies carry the usual abbreviations of logic (MP for modus ponens and so on, in the tables). A suffix *not* marks the denial reworded as "It is not true that …" instead of "… is not …". Among the foils, a suffix *n* marks the negated sentence and a *Q* the foil built on clause Q instead of P. A suffix *syn* (synonym) marks a paraphrase, in which the clause's predicate is replaced by one of the same meaning. In DS1 and DS2 the digit says which disjunct the second sentence denies.

**Logical forms, conditional frame (6).**

| kind | name | second sentence | example | feeds |
| --- | --- | --- | --- | --- |
| MP | modus ponens (affirming the antecedent) | P | The coffee is cold. | MP |
| MT | modus tollens (denying the consequent) | not Q | The carpet is not filthy. | MT |
| MTnot | modus tollens, the denial reworded | "It is not true that Q" | It is not true that the carpet is filthy. | MT |
| AC | affirming the consequent (a fallacy) | Q | The carpet is filthy. | none |
| DA | denying the antecedent (a fallacy) | not P | The coffee is not cold. | none |
| DAnot | denying the antecedent, the denial reworded | "It is not true that P" | It is not true that the coffee is cold. | none |

**Logical forms, disjunctive frame (5).**

| kind | name | second sentence | example | feeds |
| --- | --- | --- | --- | --- |
| DS1 | disjunctive syllogism, the first disjunct denied | not P | The coffee is not cold. | DS1 |
| DS1not | disjunctive syllogism, the first disjunct denied, the denial reworded | "It is not true that P" | It is not true that the coffee is cold. | DS1 |
| DS2 | disjunctive syllogism, the second disjunct denied | not Q | The carpet is not filthy. | DS2 |
| P | affirming the first disjunct (a fallacy for an inclusive "or") | P | The coffee is cold. | none |
| Q | affirming the second disjunct (the same fallacy) | Q | The carpet is filthy. | none |

**Foils, the same ten in each frame (20).** The controls of [Readers_Carried_Across_Depth.md](Readers_Carried_Across_Depth.md), Appendix A.2. Each comes affirmed and negated; the negated kind ends in n.

| kinds | name | second sentence | example, affirmed and negated | feeds |
| --- | --- | --- | --- | --- |
| U, Un | unrelated clause, affirmed and negated | the unrelated clause | The village is poor. The village is not poor. | none |
| near, nearn | near miss of P, affirmed and negated | the subject of P with another predicate | The coffee is strong. The coffee is not strong. | none |
| nearQ, nearQn | near miss of Q, affirmed and negated | the subject of Q with another predicate | The carpet is soft. The carpet is not soft. | none |
| swap, swapn | subject swap on P, affirmed and negated | the predicate of P given to the unrelated clause's subject | The village is cold. The village is not cold. | none |
| swapQ, swapQn | subject swap on Q, affirmed and negated | the predicate of Q given to that subject | The village is filthy. The village is not filthy. | none |

**Ordinary text (1).** Windows of the validation stream cut into the token layout of a premise drawn at random, with the same number of tokens in each role. There are 600 per split: development windows start between positions 200,000 and 900,000, test windows between 1,100,000 and 1,900,000. Each window keeps the frame of the premise it copies, but all of them form one kind, `text`. It feeds no template.

**What feeds which template.** Six clouds feed the four templates, and the other 26 are rivals: the five forms that should fire nothing (AC, DA, DAnot and the affirmed disjuncts P and Q), the 20 foils and ordinary text. In the numerator of the rate the template MP has one cloud (`cond:MP`), MT two (`cond:MT`, `cond:MTnot`), DS1 two (`disj:DS1`, `disj:DS1not`) and DS2 one (`disj:DS2`).

**Paraphrases are test premises only.** Each test clause also has a paraphrase of its predicate ("the coffee is chilled", "the carpet is dirty"); the 60 development clauses have none. So none of the 32 clouds is a paraphrase. The test premises add seven paraphrased kinds, which have no cloud and are scored against the 32:

- conditional frame: MPsyn, modus ponens paraphrased ("The coffee is chilled.", should fire MP); MTsyn, modus tollens paraphrased ("The carpet is not dirty.", MT); ACsyn, affirming the consequent paraphrased ("The carpet is dirty.", nothing); and DAsyn, denying the antecedent paraphrased ("The coffee is not chilled.", nothing);
- disjunctive frame: DS1syn, the first disjunctive syllogism paraphrased ("The coffee is not chilled.", DS1); DS2syn, the second paraphrased ("The carpet is not dirty.", DS2); and Psyn, the affirmed first disjunct paraphrased ("The coffee is chilled.", nothing).

The paraphrase of MP among the premises of §7 ("The coffee is chilled", kind MPsyn) is one of them.
