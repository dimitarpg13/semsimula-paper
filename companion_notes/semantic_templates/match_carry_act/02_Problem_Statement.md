# 2. The Problem

**What this part is.** What a template has to compute to write the valid conclusion of a logical form selectively, stated in the terms of part 1, and what the frozen hosts supply toward it. Three propositions fix the order of the computation: no statistic of order 1 tells a conditional form from its twin (§2.2), one term of order 2 is enough (§2.3), and a push or gate that reads one state is capped by how well that state separates the two (§2.4). §2.5 gives what was measured in the hosts, §2.6 the problem.

## Contents

- [2.1 What must be computed](#21-what-must-be-computed)
- [2.2 Order 1 cannot tell a conditional form from its twin](#22-order-1-cannot-tell-a-conditional-form-from-its-twin)
- [2.3 One term of order 2 is enough](#23-one-term-of-order-2-is-enough)
- [2.4 A push that reads one state is capped by that state](#24-a-push-that-reads-one-state-is-capped-by-that-state)
- [2.5 What the hosts supply](#25-what-the-hosts-supply)
- [2.6 The problem](#26-the-problem)

## 2.1 What must be computed

To raise the valid margin on a valid premise and leave its twin alone, a template must know two things about the premise (§1.2):

- **whether it is valid**, $v(x)$, which decides whether to act;
- **the conclusion's polarity**, $\pi(x)$, which decides the sign of the action.

The clause of the conclusion is not needed: both strings $c$ and $\bar{c}$ are given, and they differ only from $t^{\ast}$ on. What the action must change at $t^{\ast}$ is one bit, the polarity of the next token, through $y(x)$.

The bits these quantities rest on are not alike. $\pi$ rests on $\sigma$ and the frame. $v$ rests on $\sigma$ alone in the disjunctive frame and on the product $\sigma \cdot s(\omega)$ in the conditional frame. The slot $\omega$ is not written anywhere in the premise: it is the fact that the clause in the second sentence is the same clause as the one in slot 1, or the one in slot 2. That fact relates two places.

![An MP premise and its AC twin, the order-2 match, the carrier and the action](../../figures/match_carry_act/mca_premise.png)

**Figure 2.1 (schematic).** An MP premise and its AC twin. They share every token except the second sentence. What makes the first valid and the second not is which first-sentence clause the second sentence repeats (orange arcs), a relation between two places. The design of part 3 reads that relation (the match), takes the result to the decision position $t^{\ast}$ (the carrier) and sets the polarity there (the action).

## 2.2 Order 1 cannot tell a conditional form from its twin

**Exchangeable clauses.** Fix a frame and a wording. The slot clauses $(P, Q)$ of a clause triple are **exchangeable** if $(P, Q)$ and $(Q, P)$ have the same distribution over the clause bank. A bank of short declarative clauses drawn without regard to role is close to this; a bank where antecedents read as causes and consequents as effects is not.

**Proposition 1.** Let $(P, Q)$ be exchangeable and $F$ a statistic of order 1 (§1.5). Then the expected twin AUROC of $F$ is exactly 0.5 for MP against AC and for MT against DA. For DS1 or DS2 against its twin, some statistic of order 1 reaches 1.

**Proof.** An MP premise and its AC twin share the wording, $P$ in slot 1 and $Q$ in slot 2. Their second sentences are $P$ and $Q$, both affirmed. Every term of an order-1 statistic other than $f_{0}$ takes the same value on both, so

$$
F(x_{\mathrm{MP}}) - F(x_{\mathrm{AC}}) = f_{0}(P) - f_{0}(Q).
$$

The term $f_{0}$ may depend on the positions of the second sentence's tokens and of the tokens after it. Those positions are set by the first sentence, which both share, and by the clause itself, which $f_{0}$ already reads. Exchanging $P$ and $Q$ changes the sign of the difference and, by exchangeability, not its distribution. So the difference is symmetric about zero, $F$ ranks MP above AC as often as below it, and the AUROC, ties counted half, is 0.5 in expectation. For MT against DA the second sentences are "not $Q$" and "not $P$", and the same argument applies to $f_{0}(\neg Q) - f_{0}(\neg P)$. A disjunctive pair shares the clause and differs in polarity: DS1's second sentence is "not $P$", its twin's "$P$". The count of " not" tokens in the second sentence is of order 1 and separates them on every premise. ∎

**What it says.** Whatever separates a conditional form from its twin couples the second sentence with the first: a term of order 2 at least. It can be computed by the host and stored in a state, or computed by the template. It cannot be a sum of things each read from one clause occurrence.

**Departures.** A bank that is not exchangeable lets an order-1 statistic use a prior on which clause reads as a cause; the measured twin AUROCs of 0.46 to 0.53 (§2.5) put any such prior near zero for these banks.

## 2.3 One term of order 2 is enough

**Proposition 2.** Suppose a content code $z$ with $\langle z(R), z(R') \rangle = 1$ when $R$ and $R'$ are occurrences of the same clause, whatever their polarity, and $\langle z(R), z(R') \rangle \le \varepsilon \lt 1$ for different clauses. Let $z_{1}$, $z_{2}$ and $z_{0}$ be the codes of the slot-1 clause, the slot-2 clause and the second sentence's clause, and

$$
M(x) = \langle z_{0}, z_{1} \rangle - \langle z_{0}, z_{2} \rangle .
$$

Then $\mathrm{sign}(M(x)) = s(\omega)$, and with the polarity $\sigma$ and the frame, $v(x)$ and $\pi(x)$ follow exactly:

$$
v(x) = \begin{cases} \mathbb{1}\left[ \sigma \cdot \mathrm{sign}(M(x)) = +1 \right] & \text{conditional,} \cr \mathbb{1}\left[ \sigma = -1 \right] & \text{disjunctive,} \end{cases} \qquad \pi(x) = \begin{cases} \sigma & \text{conditional,} \cr +1 & \text{disjunctive.} \end{cases}
$$

**Proof.** If the second sentence repeats slot 1, $M = 1 - \langle z_{1}, z_{2} \rangle \ge 1 - \varepsilon \gt 0$. If it repeats slot 2, $M = \langle z_{2}, z_{1} \rangle - 1 \le \varepsilon - 1 \lt 0$. The rest is §1.2. ∎

**What it says.** $M$ is a product of codes from two occurrences, a term of order 2, and nothing of higher order is needed. The codes themselves are read from single states (order 1 in states, whatever order in clauses the host has put into them). With a noisy code the sign of $M$ errs where the noise outweighs the gap between "same clause" and "different clause". Figure 2.2(b) shows how the twin AUROC of $M$ falls with that noise on random codes, faster in fewer dimensions.

![Synthetic: what statistics of order 1, a mean-field read-out and the order-2 match separate](../../figures/match_carry_act/mca_order_toy.png)

**Figure 2.2 (synthetic: random clause vectors, no trained model).** Clause vectors are random unit vectors in 32 dimensions; each occurrence carries its clause vector plus a slot or second-sentence tag of length 0.5; connectives and "Therefore" are fixed vectors. 3,000 premises per kind for fitting and 3,000 with fresh clauses for the AUROC. (a) The twin AUROC, MP against AC, of a linear read-out of the three occurrences (order 1), of a quadratic read-out of a distance-only average of the tokens at "Therefore" ($\alpha = 0.8$, the mean field), and of the order-2 match $M$. (b) The twin AUROC of $M$ when each occurrence's code carries independent noise, against the noise's length relative to the clause's, for three code dimensions. Script: `figures/_make_match_carry_act_figs.py`.

The toy shows Propositions 1 and 2 at work: order 1 stays at 0.50 to 0.52, the order-2 match reaches 1.00. The mean field sits between: 0.59 and 0.56 when fitted and read on one word order, 0.50 on both orders mixed. Its only signal of a repetition is that a repeated clause weighs more in the average, by an amount set by how far back its first occurrence lies. That depends on the word order, not on the slot: the squared length of the average ranks MP above AC with AUROC 0.35 when the slot-1 clause comes first and 0.64 when it comes second (printed by the same script).

## 2.4 A push that reads one state is capped by that state

**Proposition 3.** Let a push's vector at token $t$ be a fixed function of the state there, $\delta_t = f(h_t^{\ell})$: a well push, $f = \eta F$, or a uniform push, $f$ constant. If the states at $t$ of a valid form's premises and of its twins have the same distribution, so do the pushes. Likewise, a gate that is a function of $h_t^{\ell}$ cannot have a twin AUROC above the best twin AUROC of any function of $h_t^{\ell}$.

**Proof.** A function of a random variable has the distribution its argument fixes. ∎

**What it says.** A well's own selectivity, the part that does not come from how the rest of the host responds to the same push, is capped by how well the states at the tokens where the well is felt separate a valid form from its twin. A well gates and acts in one term ([terminology](../README.md#terminology-for-pushes)): its Gaussian factor is its gate and depends on that state only. In WV-b, at layer 3 of SR2-NP-L8, the DA twins sat almost as deep in the well as the MT premises (median Gaussian factor 0.33 against 0.43), and the well raised them more ([Template_Well_At_The_Decision_Position.md](../Template_Well_At_The_Decision_Position.md), §4). The tilt, an identical push for both, was selective (+0.67) only because the host responded differently to it.

**The cap in numbers.** Figure 2.3 turns a gate's twin AUROC into the largest $J$ it allows, for scores that are Gaussian with equal variance in both kinds. A gated action's selectivity is about $J$ times the effect of one firing (part 3, §3.5), so $J$ is the share of a firing's effect that survives as selectivity.

![The largest J a gate can reach at a given AUROC, with the one-body separations measured](../../figures/match_carry_act/mca_gate.png)

**Figure 2.3 (analytic, with measured AUROCs).** The largest $J = \mathrm{TPR} - \mathrm{FPR}$ against the gate's twin AUROC, for equal-variance Gaussian scores at the best threshold: $\mathrm{AUROC} = \Phi(d'/\sqrt{2})$ and $J = 2\Phi(d'/2) - 1$, with $\Phi$ the standard normal distribution function. Points: the reader's twin AUROCs of §2.5.

## 2.5 What the hosts supply

The reader's twin AUROCs, measured in tests XD and WV on test premises (at "Therefore") and in WV-b on development premises, five-fold by clause (at $t^{\ast}$):

| position | pair | SR2-NP-L8 | GPT-2 W2 |
| --- | --- | --- | --- |
| "Therefore", every layer | MP against AC, MT against DA | 0.46 to 0.53 | 0.35 to 0.61 |
| "Therefore" (GPT-2 W2 from block 3) | DS1 and DS2 against their twins | 0.90 to 1.00 | 0.97 to 1.00 |
| decision position, best layer | MP against AC, MT against DA | at most 0.83 (MP 0.83, MT 0.82, layer 3) | MT 0.95 (block 6) |

Sources: [Template_Hosts_Time_Flow_and_Energy.md](../Template_Hosts_Time_Flow_and_Energy.md) §7.2 ("The reader's split by form"); [decision_well_analysis/05_Selectivity_and_Cost.md](../decision_well_analysis/05_Selectivity_and_Cost.md).

- **At "Therefore" neither host's state separates a conditional form from its twin,** as the reader reads it, at any layer. The disjunctive pairs, which differ in polarity (order 1, Proposition 1), are separated almost perfectly. The twin AUROC of about 0.75 that XD reported is the average of these two.
- **At the decision position the conditional pairs separate partly.** By then the second sentence has been followed by the conclusion's subject, and in the twin that subject is the clause the second sentence just stated. What the state carries there is not known; at 0.83, Figure 2.3 allows $J$ of about 0.5.
- **How a token sees the others.** SR2-NP-L8 has no pair force, but its context channels are content-addressed (part 1, §1.4): the weight a token gives an earlier one depends on both states, so two layers can write a term of order 2 into a state, as two attention layers can. GPT-2 has attention, whose weights also depend on the content of both tokens. Both hosts could compute a match; neither, as trained, writes the slot into the state at "Therefore" where the reader can see it.

## 2.6 The problem

**Given** a frozen host, the development premises (60 clause triples in every wording but "unless"), the test premises (60 fresh triples) and the ordinary-text windows.

**Find** a template $\mathcal{T} = (\mathfrak{m}, \mathfrak{c}, \mathfrak{a})$, with every parameter fitted on development premises and ordinary text alone, such that on the test premises, for each form $F \in \lbrace \mathrm{MP}, \mathrm{MT}, \mathrm{DS1}, \mathrm{DS2} \rbrace$:

- **(P1) it writes:** $W_F \ge w_{0}$;
- **(P2) it is selective:** $S_F \ge s_{0}$;
- **(P3) it is cheap:** the cost on ordinary text is at most $c_{0}$;
- **(P4) it is free of the clauses:** no parameter refers to a test clause.

The bars $w_{0}$, $s_{0}$ and $c_{0}$ are not set here; WV-b's call WB1 asked for a write of 0.25 nats on three forms of four.

**What the propositions require of any solution.**
1. By Proposition 1, the host and the template together must compute a term of order 2 that couples the second sentence with the slot clauses. §2.5 says the frozen hosts do not supply it at "Therefore", and supply it in part at $t^{\ast}$.
2. By Proposition 3, a template whose gate reads one state, a well included, is capped by that state's separation: at chance at "Therefore", and at $J$ of about 0.5 at $t^{\ast}$ in SR2-NP-L8.
3. The action must change $y$ at $t^{\ast}$ (§2.1), several tokens after the premise has been read.

So the template must supply the order-2 term itself (**the match**), bring its result to $t^{\ast}$ (**the carrier**) and change one bit there (**the action**). Part 3 sets out one such design.
