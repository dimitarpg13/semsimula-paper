# The Template Battery's Scores: R1, R2 and Paraphrases at 1% Near Misses

**Status (2026-11-30).** A definitions note: what the scores of the verbatim template battery measure, as formulas, with the items they are computed on and worked examples. The definitions follow the code: `debug/template_depth_analysis.py` (function `score`, the primary reading since 2026-11-25, without "unless") and `debug/template_dynamics_analysis.py` (functions `r1`, `r2`, the earlier reading with "unless"). The matcher itself is [The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md); the battery's design is [Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md), §1 and §4.

**In brief.**
- **R1** asks: on a wording the matcher has never seen, does the right template fire on the four valid forms, and does nothing fire on their five fallacious twins? It is the mean over the 60 test clause pairs of half the detection rate plus half the silence rate. A matcher that never fires scores 0.5; one that fires by the frame alone (MP on every conditional premise, DS1 on every disjunctive one) scores 0.25.
- **R2** is the share of paraphrased valid premises (one predicate replaced by a synonym) on which the right template fires, on known wordings.
- **Paraphrases at 1% near misses** asks whether a paraphrase can be told from a near miss (the predicate replaced by an unrelated word) when the threshold is set so that only 1% of near misses pass.

## Contents

- [1. The items](#1-the-items)
- [2. What the matcher outputs](#2-what-the-matcher-outputs)
- [3. Known and unseen wordings](#3-known-and-unseen-wordings)
- [4. R1](#4-r1)
- [5. Worked examples of R1](#5-worked-examples-of-r1)
- [6. R2](#6-r2)
- [7. Paraphrases at 1% near misses](#7-paraphrases-at-1-near-misses)
- [8. Code](#8-code)

## 1. The items

**Contents.** A content $c$ is a pair of clauses $(P, Q)$, each a subject and a predicate. There are 60 development contents and 60 test contents with no subject in common (`template_robust_clauses.py`, `template_fresh_clauses.py`). Every clause comes with its negation and a near miss (same subject, an unrelated predicate). A test clause also comes with a paraphrase of the predicate (same subject); the development clauses have none. Test content 6, for example:

| | clause | negation | paraphrase | near miss |
| --- | --- | --- | --- | --- |
| P | the bus is late | the bus is not late | the bus is delayed | the bus is blue |
| Q | the spy is caught | the spy is not caught | the spy is captured | the spy is foreign |

**Wordings.** The first sentence joins $P$ and $Q$ in one of twelve wordings, six conditional and six disjunctive:

| frame | wordings |
| --- | --- |
| conditional | "If P, then Q." · "When P, Q." · "Whenever P, Q." · "Q if P." · "Assuming that P, Q." · "Provided that P, Q." |
| disjunctive | "Either P or Q." · "P or Q." · "At least one is true: P or Q." · "P, or else Q." · "One of these holds: P or Q." · ("Unless P, Q.") |

"Unless" is left out of the primary reading: it was filed as disjunctive, but "unless P, Q" means "if not P, then Q" ([Connectives_With_a_Hidden_Negation.md](Connectives_With_a_Hidden_Negation.md)). Write $W_{\mathrm{cond}}$ for the six conditional wordings and $W_{\mathrm{disj}}$ for the five remaining disjunctive ones. These are **the eleven wordings** used everywhere below.

**Kinds.** A premise is the first sentence, a second sentence, and "Therefore". The kind of the premise is fixed by the second sentence and the frame. R1 uses nine kinds:

| kind | frame | second sentence | the form | what should fire |
| --- | --- | --- | --- | --- |
| MP | conditional | P | modus ponens | MP |
| MT | conditional | not Q | modus tollens | MT |
| DS1 | disjunctive | not P | disjunctive syllogism (first disjunct denied) | DS1 |
| DS2 | disjunctive | not Q | disjunctive syllogism (second disjunct denied) | DS2 |
| AC | conditional | Q | affirming the consequent | nothing |
| DA | conditional | not P | denying the antecedent | nothing |
| DAnot | conditional | "It is not true that P" | denying the antecedent, reworded | nothing |
| P | disjunctive | P | affirming the first disjunct | nothing |
| Q | disjunctive | Q | affirming the second disjunct | nothing |

With test content 6 in the wording "If P, then Q.":

- MP: "If the bus is late, then the spy is caught. The bus is late. Therefore"
- AC: "If the bus is late, then the spy is caught. The spy is caught. Therefore"
- DA: "If the bus is late, then the spy is caught. The bus is not late. Therefore"

and in "Either P or Q.":

- DS1: "Either the bus is late or the spy is caught. The bus is not late. Therefore"
- P: "Either the bus is late or the spy is caught. The bus is late. Therefore"

Some valid forms and fallacies are twins that differ only in the connective: MP and the affirmed first disjunct (P) have the same second sentence, and so do DS1 and DA. Every test content has exactly one premise of each kind in each wording of its frame. The matcher's clouds are fitted on the 32 kinds of development premise. Besides the logical forms, these are the near misses, other subjects given a clause's predicate, unrelated clauses and ordinary text; all 32 are listed in [The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md), Appendix B. None of them is a paraphrase: the development clauses have none, so the paraphrased kinds of §6 and §7 occur only among the test premises and are scored against clouds fitted without them. R1 scores the nine above.

**Wordings and kinds are two separate axes.** A wording is how the first sentence phrases the connective (the table of wordings above); a kind is the logical form, set by the second sentence (the table of kinds). Each kind is written in every wording of its frame, so one test content gives $5 \times 6 = 30$ conditional premises (five kinds in six wordings) and $4 \times 5 = 20$ disjunctive ones (four kinds in five wordings), 50 in all.

## 2. What the matcher outputs

For a premise $x$ the matcher returns one of five answers,

$$
f(x) \in \lbrace \mathrm{MP}, \mathrm{MT}, \mathrm{DS1}, \mathrm{DS2}, \varnothing \rbrace,
$$

where $\varnothing$ means that no template fires (silence). It fires template $T$ when three conditions hold ([The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md), §6):

1. $T$ has the largest rate $\lambda_T(x)$ of the four templates, the share of the total cloud density that lies in $T$'s clouds;
2. that rate is at least the threshold $\rho$;
3. $x$ lies within the 99% reach of its nearest cloud.

**The threshold** is fitted, not chosen: on the development premises, in five-fold cross-validation by content, $\rho$ is the smallest value on a grid from 0.30 to 0.9999 at which the false-fire rate, averaged over the rival kinds (every kind on which nothing should fire), is at most 1%.

## 3. Known and unseen wordings

**Known wordings.** One matcher $f$ is fitted on the development premises of all eleven wordings of §1 (the six conditional and five disjunctive phrasings, "unless" left out) and applied to the test premises. The test contents are new; the wordings are not.

**Unseen wordings.** For every wording $w$ of the eleven, a matcher $f_{-w}$ is fitted on the development premises of the other ten, of both frames; for $w$ = "Q if P.", the other five conditional wordings and the five disjunctive ones. It is refitted in full: its clouds, its discriminant directions, its threshold and the connective's axis (only the number of particles $m$ and of directions $d$ stay as chosen once on all wordings). It is applied only to the test premises written in $w$. Every test premise is thus scored by a matcher that has never seen its wording, so a template fires on it only if the form is recognised in a new phrasing of the connective.

## 4. R1

Write $x(c, k, w)$ for the premise of content $c$, kind $k$ and wording $w$, and $W(k)$ for the wordings of $k$'s frame ($W_{\mathrm{cond}}$ for MP, MT, AC, DA, DAnot; $W_{\mathrm{disj}}$ for DS1, DS2, P, Q). With $V = \lbrace \mathrm{MP}, \mathrm{MT}, \mathrm{DS1}, \mathrm{DS2} \rbrace$ and $F = \lbrace \mathrm{AC}, \mathrm{DA}, \mathrm{DAnot}, \mathrm{P}, \mathrm{Q} \rbrace$, the detection and the silence of content $c$ are

$$
\mathrm{det}(c) = \frac{1}{4} \sum_{k \in V} \frac{1}{|W(k)|} \sum_{w \in W(k)} \mathbf{1}\big[ f_{-w}(x(c, k, w)) = k \big] ,
$$

$$
\mathrm{sil}(c) = \frac{1}{5} \sum_{k \in F} \frac{1}{|W(k)|} \sum_{w \in W(k)} \mathbf{1}\big[ f_{-w}(x(c, k, w)) = \varnothing \big] ,
$$

and

$$
R_1 = \frac{1}{60} \sum_{c=1}^{60} \left( \tfrac{1}{2} \mathrm{det}(c) + \tfrac{1}{2} \mathrm{sil}(c) \right) .
$$

In words:

- **Detection** counts a valid premise as right only if the right template fires. MT firing on an MP premise counts as a miss, not a half success.
- **Silence** counts a fallacy as right only if no template fires at all. Any template firing on it is a false fire.
- **Each kind weighs the same**, whatever the number of its wordings (six conditional, five disjunctive), and each content weighs the same.
- **Detection and silence weigh half each**, so a matcher cannot score by firing on everything or on nothing.
- **Why "hard".** The fallacies are the valid forms' closest rivals: each repeats a clause of the first sentence, as the valid forms do, and two of them (DA, P) share their second sentence with a valid form of the other frame, so only the connective tells them apart. Near misses, other subjects, unrelated clauses and ordinary text are easier and are not in R1.

Comparisons between two matchers on the same model are paired by content: the difference of the per-content scores $\tfrac{1}{2} \mathrm{det}(c) + \tfrac{1}{2} \mathrm{sil}(c)$, with an interval from resampling the 60 contents.

## 5. Worked examples of R1

**One content, illustrative firings.** Suppose that on content $c$ the unseen-wording matchers fire as follows (the counts are made up to show the arithmetic):

| kind | right answer | right in | share |
| --- | --- | --- | ---: |
| MP | MP | 6 of 6 wordings | 1.000 |
| MT | MT | 5 of 6 | 0.833 |
| DS1 | DS1 | 4 of 5 | 0.800 |
| DS2 | DS2 | 3 of 5 | 0.600 |
| AC | silence | 6 of 6 | 1.000 |
| DA | silence | 5 of 6 | 0.833 |
| DAnot | silence | 6 of 6 | 1.000 |
| P | silence | 5 of 5 | 1.000 |
| Q | silence | 4 of 5 | 0.800 |

Then $\mathrm{det}(c) = (1 + 0.833 + 0.8 + 0.6)/4 = 0.808$, $\mathrm{sil}(c) = (1 + 0.833 + 1 + 1 + 0.8)/5 = 0.927$, and the content scores $0.5 \cdot 0.808 + 0.5 \cdot 0.927 = 0.868$. R1 is the mean of such scores over the 60 test contents.

**Reference matchers.**

| matcher | detection | silence | R1 |
| --- | ---: | ---: | ---: |
| never fires | 0 | 1 | 0.50 |
| fires MP on every conditional premise and DS1 on every disjunctive one | 0.5 | 0 | 0.25 |
| perfect | 1 | 1 | 1.00 |

The second line shows why silence is in the score: firing by frame alone finds half the valid forms and fires on every fallacy. A matcher at chance on the forms but conservative in firing sits near 0.5; this is where the well frames land (0.46 to 0.61, [Why_the_Well_Frame_Does_Not_Read_Meaning.md](Why_the_Well_Frame_Does_Not_Read_Meaning.md), §4). Measured values for scale: token identity alone 0.906 on SR2-NP's items ([Lexical_Baseline.md](Lexical_Baseline.md)), the embedding 0.95 to 0.98, the state after the first layer 0.91 to 0.96 on the four models of the well-frame note.

## 6. R2

R2 is the paraphrase detection on known wordings: the share of paraphrased valid premises on which the right template fires under the matcher's own rule. The paraphrased kinds are MPsyn ("The bus is delayed" in a conditional frame), MTsyn ("The spy is not captured"), DS1syn ("The bus is not delayed", disjunctive) and DS2syn ("The spy is not captured", disjunctive):

$$
R_2 = \frac{1}{60} \sum_{c=1}^{60} \frac{1}{4} \sum_{k \in V} \frac{1}{|W(k)|} \sum_{w \in W(k)} \mathbf{1}\big[ f(x(c, k\mathrm{syn}, w)) = k \big] ,
$$

with the single known-wording matcher $f$. The rule's threshold is set on all rivals, near misses included, and a near miss differs from a paraphrase by one word, so a paraphrase fires only if the matcher places the synonym clearly closer to the original word than the unrelated one (§9 of the matcher note).

## 7. Paraphrases at 1% near misses

R2 depends on the rule's threshold. This score sets the threshold on the near misses instead, so it measures how well a paraphrase is told from its near miss. For a premise $x$ let

$$
\ell(x) = \max_{p \in \mathcal{T}} \left( -\tfrac{1}{2} \lVert y - m_p \rVert^2 \right) - \max_{q \notin \mathcal{T}} \left( -\tfrac{1}{2} \lVert y - m_q \rVert^2 \right) ,
$$

where $y$ is the premise's point in the matcher's projected space, $m_p$ the centre of cloud $p$, and $\mathcal{T}$ the clouds that feed a template: the log density of the best template cloud over that of the best rival cloud. Let $t_{0.99}$ be the 99th percentile of $\ell$ over the near-miss test premises (kinds near, nearn, nearQ, nearQn: "The bus is blue", "The bus is not blue", "The spy is foreign", "The spy is not foreign", in both frames). A paraphrased premise of kind $k\mathrm{syn}$ is **caught** when

1. the template with the largest rate is the right one, $k$, and
2. $\ell(x) \gt t_{0.99}$.

The score is the share caught, averaged per content and then over the 60 contents, on known wordings. By construction 1% of near misses pass the same bar, so a matcher that cannot tell the two apart catches about 1% of paraphrases.

## 8. Code

- `debug/template_depth_analysis.py`, function `score`: the primary reading (`drop='unless'`), R1 (`r1`), R2 (`r2`), paraphrases at near-miss rates 0.25%, 1%, 2%, 5% (`pf`), and the AUROC of paraphrases against near misses.
- `debug/template_dynamics_analysis.py`: the same R1 and R2 with all twelve wordings (the earlier reading).
- `debug/template_geometry_analysis.py`: the clouds (`Clouds`), the rates and the fire rule (`rates`, `fire`), the threshold (`decide_rho`).
- `debug/template_geometry_frame.py`: the connective's axis (`Frame`) and the cross-validated threshold with it (`cvf`).
- `debug/template_depth_test.py`: the premises (`p2s` for the kinds, `W` for the wordings).
