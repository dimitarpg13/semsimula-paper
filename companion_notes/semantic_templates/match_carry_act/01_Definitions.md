# 1. Definitions

**What this part is.** Every term the problem statement (part 2) and the design (part 3) use, defined once. The premises, the margin and the decision position are those of tests WV and WV-b ([Template_Well_At_The_Decision_Position.md](../Template_Well_At_The_Decision_Position.md), §1). The push and its size follow the folder's terminology ([README.md](../README.md#terminology-for-pushes)).

## Contents

- [1.1 Premises](#11-premises)
- [1.2 Validity and the conclusion's polarity](#12-validity-and-the-conclusions-polarity)
- [1.3 Positions](#13-positions)
- [1.4 Hosts and how a token sees the others](#14-hosts-and-how-a-token-sees-the-others)
- [1.5 The order of a statistic](#15-the-order-of-a-statistic)
- [1.6 Pushes, effects and their readings](#16-pushes-effects-and-their-readings)
- [1.7 The parts of a template](#17-the-parts-of-a-template)

## 1.1 Premises

- **Clause.** A short declarative sentence with a subject and a predicate, such as "the gate is locked". Clauses come from two banks of 60: development clauses fit everything, test clauses are fresh. A clause has an affirmed form and a denied form ("the gate is not locked").
- **Frame and slots.** A premise's first sentence joins two clauses $P$ and $Q$ by a connective. The **frame** $\phi$ is conditional (cond) or disjunctive (disj). $P$ fills **slot 1**, the antecedent or the first disjunct; $Q$ fills **slot 2**, the consequent or the second disjunct. Slot is a role, not a place: in the wording "Q if P" the slot-2 clause comes first.
- **Wordings.** Six conditional ("If P, then Q.", "When P, Q.", "Whenever P, Q.", "Q if P.", "Assuming that P, Q.", "Provided that P, Q.") and five disjunctive ("Either P or Q.", "P or Q.", "At least one is true: P or Q.", "P, or else Q.", "One of these holds: P or Q."), from `debug/template_depth_test.py`. "Unless" is left out, as in WV and WV-b.
- **Second sentence.** The sentence after the first: one of the two clauses, affirmed or denied, followed by "." and "Therefore". It repeats **slot** $\omega \in \lbrace 1, 2 \rbrace$ with **polarity** $\sigma \in \lbrace +1, -1 \rbrace$ (+1 affirmed, −1 denied).
- **Kind.** A premise's kind is the triple of its frame, $\omega$ and $\sigma$. There are eight:

| frame | second sentence | kind | valid | conclusion licensed |
| --- | --- | --- | --- | --- |
| conditional | slot 1, affirmed | MP (modus ponens) | yes | slot 2, affirmed |
| conditional | slot 2, denied | MT (modus tollens) | yes | slot 1, denied |
| conditional | slot 2, affirmed | AC (affirming the consequent) | no | none |
| conditional | slot 1, denied | DA (denying the antecedent) | no | none |
| disjunctive | slot 1, denied | DS1 (disjunctive syllogism) | yes | slot 2, affirmed |
| disjunctive | slot 2, denied | DS2 (disjunctive syllogism) | yes | slot 1, affirmed |
| disjunctive | slot 1, affirmed | twin of DS1 | no | none |
| disjunctive | slot 2, affirmed | twin of DS2 | no | none |

- **Valid form and twin.** Each valid form has one twin, the invalid kind with the same frame, clauses and wording: MP and AC, MT and DA, DS1 and its twin, DS2 and its twin. A **clause triple** is one choice of $P$, $Q$ (and the third clause the generator keeps for controls); every kind is built from it in every wording.

![The eight kinds of premise as two bits per frame, with the reader's twin AUROC at "Therefore"](../../figures/match_carry_act/mca_forms.png)

**Figure 1.1 (logic, with measured numbers quoted).** The eight kinds as two bits per frame. Blue cells are valid, yellow cells twins; arrows join each valid form to its twin. A conditional pair differs in the slot the second sentence repeats, a disjunctive pair in its polarity. Bottom lines: the reader's twin AUROC at "Therefore" over all layers, measured in tests XD and WV ([Template_Hosts_Time_Flow_and_Energy.md](../Template_Hosts_Time_Flow_and_Energy.md), §7.2, "The reader's split by form").

## 1.2 Validity and the conclusion's polarity

Write $s(1) = +1$ and $s(2) = -1$. Read off the table, a premise $x$ is **valid**, $v(x) = 1$, exactly when

$$
v(x) = 1 \iff \begin{cases} \sigma \cdot s(\omega) = +1 & \text{in the conditional frame,} \cr \sigma = -1 & \text{in the disjunctive frame.} \end{cases}
$$

The valid conclusion is the clause in the other slot. Its **polarity** is

$$
\pi(x) = \begin{cases} \sigma & \text{in the conditional frame (MP affirms, MT denies),} \cr +1 & \text{in the disjunctive frame (DS1 and DS2 affirm).} \end{cases}
$$

In the conditional frame validity is the product of two bits, the slot $\omega$ and the polarity $\sigma$; in the disjunctive frame it is the polarity alone. A valid form and its twin share $\sigma$ in the conditional frame and share $\omega$ in the disjunctive frame (Figure 1.1).

## 1.3 Positions

- **Token positions.** A premise is a sequence of tokens $x_1, \dots, x_n$, preceded by the 48-token prefix of the extraction. $t_1$ and $t_2$ are the last tokens of the slot-1 and slot-2 clauses in the first sentence, $t_0$ the last token of the clause in the second sentence, and $\tau$ the token "Therefore".
- **Conclusion strings.** For a valid premise, $c$ is the continuation ", clause." that states its valid conclusion, and $\bar{c}$ the same clause with the other polarity: ", the road is closed." against ", the road is not closed.". The twin of a valid premise is read on the same $c$ and $\bar{c}$.
- **Decision position.** $t^{\ast}$ is the last token $c$ and $\bar{c}$ share (" is" in ", the road is"). The two strings share 3 to 5 tokens, so $t^{\ast}$ lies $\Delta = t^{\ast} - \tau$ = 3 to 5 tokens after "Therefore".
- **First differing tokens.** $a$ is the first token of $c$ after $t^{\ast}$ and $\bar{a}$ that of $\bar{c}$. For an affirmed conclusion $a$ is the predicate (" closed") and $\bar{a}$ the negation (" not", or " does" in "does not make"); for a denied conclusion the two swap.

## 1.4 Hosts and how a token sees the others

- **Host.** A trained model with frozen weights into which a template is installed. The two hosts of WV and WV-b are SR2-NP-L8 (conservative, 8 layers, no pair force) and GPT-2 W2 (the matched transformer, 8 blocks), both trained on the same 0.5B tokens of OpenWebText.
- **State.** $h_t^{\ell} \in \mathbb{R}^{d}$, $d = 384$, the state of token $t$ entering layer $\ell$ (in GPT-2, the residual stream at the entry of block $\ell$).
- **Context channel (SR2-NP-L8).** Each of the conservative model's five channels $j$ pools the states up to and including token $t$ with a softmax over a distance logit and a content logit (Alternative E of [Context_Mixing_Mechanisms_in_the_Conservative_Framework.md](../../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#8-alternative-e-content-addressed-xi-pooling), §8.3):

$$
\xi_t^{(j)} = \sum_{s \le t} w_j(t, s) h_s, \qquad w_j(t, s) = \mathrm{softmax}_{s \le t}\left[(t - s)\ln\alpha_j + \frac{q_j(h_t)^{\top} k_j(h_s)}{\sqrt{d_k}}\right],
$$

  with a trained decay $\alpha_j \in (0, 1)$ and trained linear maps $q_j$ and $k_j$ into $d_k = 48$ dimensions, the same at every layer and applied to the states the layer receives. The weight on token $s$ depends on its distance and on what $h_s$ and $h_t$ contain: each channel is an attention head with a learned distance bias and the states themselves as values. In the SR2-NP-L8 checkpoint the decays are 0.40, 0.52, 0.86, 0.984 and 0.996. Without the content logit the channels are normalised exponential averages, with weights proportional to $\alpha_j^{t-s}$; training starts there, since the query maps start at zero. The trained wells' centres, widths and weights are functions of these channels.
- **Pair force.** A force on token $t$ that sums a term over pairs $(s, t)$. SR2-NP-L8 has none ("NP"); the SR2 and SR2-mix arms have one ([EXPERIMENTS.md](../../../EXPERIMENTS.md#mixture-pair-force-arm)).
- **Attention (GPT-2).** Each head pools earlier states with weights $\mathrm{softmax}_{s \le t}(q_t^{\top} k_s / \sqrt{d_k})$, which depend on what both tokens contain.

## 1.5 The order of a statistic

- **Statistic.** Any real function $F(x)$ of a premise: a reader's log odds, a gate's score, a margin.
- **Clause occurrences.** A premise holds three clause occurrences: the slot-1 clause, the slot-2 clause, and the clause of the second sentence with its polarity. Everything else (wording, connectives, "Therefore") is shared by a valid form and its twin.
- **Order 1 (one-body).** $F$ is of order 1 if it is a sum of terms, each a function of one occurrence (its tokens, slot, polarity and positions) or of the shared tokens:

$$
F(x) = F_{0}(\text{wording}) + f_{1}(P) + f_{2}(Q) + f_{0}(R), \qquad R \text{ the clause of the second sentence, with its polarity.}
$$

- **Order 2 (two-body).** $F$ is of order 2 if it contains a term that depends jointly on two occurrences and cannot be split into such a sum, for example the overlap $\langle z(R), z(P) \rangle$ of two clause codes.
- **One-body in states is not order 1 in clauses.** A function of one state, $f(h_t^{\ell})$, reads whatever the host has computed into that state, and $h_t^{\ell}$ depends on every earlier token. Its order in the clauses is the order of what the host computed. This is why part 2 states its limits on statistics of clauses, and separately on functions of one state.
- **Mean field.** A term on token $t$ that sees the others only through averages whose weights do not depend on what the tokens contain, such as the channels of §1.4 without their content logit. A linear read-out of such an average is of order 1; a nonlinear read-out has higher-order terms, but their weights are set by distance (part 2, Figure 2.2). The trained channels are not mean fields: the weight token $t$ gives token $s$ depends on both states, so a state that pooled an earlier one by content can hold a term of order 2 in the clauses, which a later layer can read.

## 1.6 Pushes, effects and their readings

- **Push.** A change added to a trained model from outside its training: a force in a layer's potential (conservative host) or a displacement of the residual stream (transformer). It acts at every token unless gated. Its **vector** at token $t$ is $\delta_t$, its **strength** a scalar in the arm's unit ([terminology](../README.md#terminology-for-pushes)).
- **Margin.** $m(x) = \log p(c \mid x) - \log p(\bar{c} \mid x)$, each string's log probability summed over its tokens. Apart from the tokens after $a$ and $\bar{a}$, it is the logit difference at $t^{\ast}$ ([Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md), §3):

$$
m(x) = o_{t^{\ast}}(a) - o_{t^{\ast}}(\bar{a}) + r(x),
$$

  with $o_{t}(\cdot)$ the logits at token $t$ and $r(x)$ the tail.
- **Polarity logit difference.** $y(x)$, the logit of the affirmed string's first token minus that of the denied string's at $t^{\ast}$. Then $m(x) \approx \pi(x) y(x)$ up to the tail: a valid conclusion that is affirmed gains when $y$ rises, one that is denied when $y$ falls.
- **Effect, write, selectivity, cost.** The effect $\Delta m(x)$ is the margin with the push minus the margin without it. For a form $F$: the **write** $W_F$ is the mean effect over its valid premises; the **selectivity** is $S_F = W_F - \lvert \overline{\Delta m} \rvert$, with $\overline{\Delta m}$ the mean effect over its twins; the **cost** is the relative rise of perplexity on 64 windows of 512 tokens of ordinary text. These are WV-b's readings.
- **Twin AUROC.** For a statistic $F$ and a pair of kinds, the probability that $F$ ranks a valid premise above its twin, counted within each clause triple and averaged over the triples, ties counted half (test XD, [Readers_Carried_Across_Depth.md](../Readers_Carried_Across_Depth.md), Appendix B). 0.5 is chance.
- **The reader.** The summary-state reader of [Summary_State_Test.md](../Summary_State_Test.md): one Gaussian cloud per kind in a discriminant subspace of the state's 64 principal components. Its twin AUROC at a position is one measured lower bound on how well the state there separates a valid form from its twin.

## 1.7 The parts of a template

A template $\mathcal{T} = (\mathfrak{m}, \mathfrak{c}, \mathfrak{a})$ has three parts.

- **Match** $\mathfrak{m}$. It computes from the premise a **gate** $g(x) \in [0, 1]$, whether the template applies (1 on a valid form, 0 on its twin and on ordinary text), and a **target polarity** $\hat{\pi}(x) \in \lbrace +1, -1 \rbrace$. The template **fires** where $g \ge 1/2$.
- **Carrier** $\mathfrak{c}$. It takes $g$ and $\hat{\pi}$ from the position where the match is computed to the position where the action happens.
- **Action** $\mathfrak{a}$. A push at the decision position whose size is set by $g$ and whose sign by $\hat{\pi}$.
- **Codes read from the host.** The match is built on three read-outs of single states:
  - a **content code** $z(h) \in \mathbb{R}^{k}$, unit length, meant to give the same clause the same code wherever it occurs and whatever its polarity;
  - a **polarity score** $p(h)$, positive for an affirmed clause and negative for a denied one;
  - the **slot** of each first-sentence clause, read from the connective (in a first version, from the generator).
- **Gate errors.** The **true-positive rate** TPR is the share of valid premises on which the template fires, the **false-positive rate** FPR the share of twins, and $J = \mathrm{TPR} - \mathrm{FPR}$ (Youden's index). The **false-fire rate** on ordinary text is the share of ordinary-text positions where it fires.

In the book's terms ([Deploying_Semantic_Templates.md](../Deploying_Semantic_Templates.md), §0.1, which cites book Definition 8), the match is the recogniser, the Pattern Matching Structure, and the action carries out what follows from a match, the Inference Structure. The carrier joins the two when they act at different positions.
