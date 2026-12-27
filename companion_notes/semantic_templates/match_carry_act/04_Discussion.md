# 4. Discussion

**What this part is.** What the design changes against the causes of WV-b's miss (§4.1), where the difficulty moves (§4.2), what it means for the comparison of hosts (§4.3) and for the restated hypothesis (§4.4), the readings that would test it, none of them called (§4.5), and its limits (§4.6).

## Contents

- [4.1 Against the causes of WV-b's miss](#41-against-the-causes-of-wv-bs-miss)
- [4.2 Where the difficulty moves](#42-where-the-difficulty-moves)
- [4.3 One-body and two-body in each host](#43-one-body-and-two-body-in-each-host)
- [4.4 The restated hypothesis](#44-the-restated-hypothesis)
- [4.5 Readings that would test the design](#45-readings-that-would-test-the-design)
- [4.6 Limits](#46-limits)

## 4.1 Against the causes of WV-b's miss

The analysis of WV-b traced its miss to a chain of causes ([decision_well_analysis/06](../decision_well_analysis/06_What_It_Means.md), §6.1). Each is a property of the template well, a push that gates and acts in one term at one position. The design takes each apart:

| cause in WV-b | where it came from | what the design does instead |
| --- | --- | --- |
| the margin coordinate is a clause direction | a direction fitted to how the margin varies between clauses | the action's direction is the gradient of the polarity logit, fitted to the effect of a push and shared by the clauses |
| the push lands on the reader's narrow directions | the gradient of a quadratic in the cloud's metric, taken in the space of states | the action is one direction; no quadratic, no metric |
| the well pulls each premise along its own deviation, past the centre | a pull toward a centre from wherever the premise sits | the action's size is set by the strength and the gate, not by the distance to a centre |
| the response follows the conclusion's polarity | a push that moves the polarity as a side effect | the polarity is the action itself, with its sign set per premise by the target polarity |
| SR2-NP-L8's well is saturated at unit depth | the well's columns in the exact integrator | a displacement or a gated tilt of fitted strength, read against its lever first |
| the twins sit as deep in the well as the valid premises | the gate was the state at the decision position | the gate is the order-2 match, read where the premise states its clauses |
| cost is set by where ordinary text lies | the well's reach | cost is set by the gate's false-fire rate |

The last two rows are the point of the separation. A well can only be as selective as the state where it acts (Proposition 3); the gated action is as selective as its gate ($S \approx \alpha \bar{\lambda} J$, part 3, §3.5), and the gate reads the premise where its clauses are.

## 4.2 Where the difficulty moves

The action is now the simple part: one direction, one bit, at a token the template knows. Two things in WV-b suggest it can work. On MT every arm wrote, the tilt 0.71 nats with selectivity +0.67. And both wells left ordinary text alone. Neither shows that a gradient direction writes on MP, DS1 and DS2, where every WV-b arm failed; that is requirement R4, read first (§4.5, reading A0).

The difficulty moves to the match, and inside it to the content code (R1).
- **Polarity in the code.** The code has to give "the road is closed" and "the road is not closed" the same direction. At the clause's last token the negation may dominate what the state holds about the clause. Fitting with both polarities in one class (part 3, §3.2) is meant to remove it, but on fresh clauses that is a measurement, not a guarantee.
- **The clause in one state.** In SR2-NP-L8 a clause's last state sees the clause's earlier tokens only through the context channels and the wells that read them. Whether one state holds enough of the clause to tell it from another is R1's measurement. The mean over the clause's tokens is the fallback.
- **The cue at the decision position.** At $t^{\ast}$ the conditional pairs separate in part (0.83 in SR2-NP-L8, part 2, §2.5): in the twin, the conclusion's subject repeats the clause the second sentence just stated. A template could use that cue as a second, one-body gate. It would be a cue of this test's layout, not of the form, and the design does not rely on it.
- **The slots.** With the generator's segmentation the slots are given. A deployed template has to read them, and "Q if P" puts slot 2 first, so word order cannot stand in for the slot. Figure 2.2(a) shows what goes wrong when it does: the mean field's signal flips with the word order.

## 4.3 One-body and two-body in each host

With the match in the template and an external carrier, the host supplies only codes and a lever. The design is then the same in both hosts, and comparing them asks which host's states carry the cleaner codes (R1, R3) and the larger, more shared lever (R4). That is a comparison of representations, as XD was for readers.

The native forms differ:
- **GPT-2 W2** has an order-2 term over tokens, attention, whose weights depend on what both tokens contain. A trained-in version of the match could live in a head.
- **SR2-NP-L8** has no pair force, but its context channels are content-addressed (part 1, §1.4): each is an attention head with a learned distance bias and the states as values, shared by the layers. A trained-in version of the match could live in a channel, with the slot carried in the pooled state. By distance alone a carried value keeps under a tenth of a channel over the 3 to 5 tokens the premises need; the content logit can lift that (Figure 3.2). The SR2 and SR2-mix arms add a pair force ([EXPERIMENTS.md](../../../EXPERIMENTS.md#mixture-pair-force-arm)).

This bears on the host question of [Template_Hosts_Time_Flow_and_Energy.md](../Template_Hosts_Time_Flow_and_Energy.md) (§7.1). Both hosts have content-dependent order-2 terms, and in both, as trained, the conditional pairs stay at chance at "Therefore" (part 2, §2.5). The host question is then what training makes these terms compute, not whether the host has them. What the conservative host may add sits elsewhere: in an action that is a term of the potential with a bounded interference (the deployment note's I.4), and in the particle store as a carrier.

## 4.4 The restated hypothesis

The hypothesis, restated after XD, WV and WV-b, asked for a template that relates tokens (two-body, not one-body), separates the match from the action with something carrying the result from where the form is read to where the conclusion is decided, and is fitted or trained into a host that has a two-body mechanism. In the terms of part 1:

- **"Relates tokens"** is the order-2 match $M$ (Propositions 1 and 2). It is needed only for the conditional frame; in the disjunctive frame validity is of order 1.
- **"Separates the match from the action"** is the gate $g$ and target $\hat{\pi}$ computed at "Therefore", and the push at $t^{\ast}$; **"something carrying the result"** is the carrier.
- **"A host that has a two-body mechanism"** is a host with a content-dependent order-2 term (§4.3).

The design adds one precision: the action, for the margin as read in WV-b, is of order 1 and free of the clauses. All the relational work is in the match.

## 4.5 Readings that would test the design

All on CPU, on the frozen hosts and the files of WV and WV-b, with the development and test premises as before. None is called; each would need its calls confirmed before it runs.

| reading | what it reads | what it decides |
| --- | --- | --- |
| A0, the oracle-gated action | the action of §3.5 with the true gate and polarity, at each layer, on valid premises and twins and ordinary text | whether one shared direction writes on all four forms, and at what cost (R4); a miss here ends the design before the match is built |
| A1, the content code | the twin AUROC of the match score, MP against AC and MT against DA, on test clauses, per layer | whether the frozen states carry the order-2 relation's inputs (R1) |
| A2, the polarity score | its AUROC on the second sentence, test premises | R3 |
| A3, the full template | the gate of A1 and A2, an external register, the action of A0: write, selectivity and cost per form | the problem of part 2, §2.6, against WV-b's four arms |
| A4, a channel as carrier | A3 with the carried vector added to the state at "Therefore" (SR2-NP-L8), and the trained channels' weights from the decision position onto "Therefore" | how much of the gate the host's own channels carry, by distance and by content |

Order: A0 first, since without a lever nothing else matters; then A1 and A2, which are reads of saved states; A3 only if both pass. A trained-in template (match as a content-addressed channel, the particle store as carrier) would come after, on a GPU.

## 4.6 Limits

- **The margin is a choice between two given strings.** The action sets one bit because the clause of the conclusion is given. A template that generates its conclusion would also have to copy the other slot's clause, a second relation of order 2 that the hosts largely do already: the tail of the margin, the tokens after the negation, is nearly certain once the clause has been copied ([Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md), §3).
- **The segmentation is an oracle.** The first version knows from the generator where each clause ends and which slot it fills. On ordinary text the match would need a detector of premises, and its false-fire rate there is unknown.
- **The estimates are first order.** The write, selectivity and cost of §3.5 assume a linear response to the push and a cost that adds over the tokens pushed. WV-b found responses that saturate (SR2-NP-L8's well) and grow faster than the push (GPT-2's kick); A0 reads the response as it is.
- **Figure 2.3 assumes Gaussian scores.** The cap of Proposition 3 holds for any distribution; the numbers on the curve hold for equal-variance Gaussian scores at the best threshold.
- **The reader is one read-out.** The twin AUROCs of part 2, §2.5 are those of a Gaussian reader in a discriminant subspace. Another function of the same state could separate more, so they are measured lower bounds on what each state holds.
- **Figure 2.2 is synthetic.** Its clauses are random vectors, which makes them exchangeable and their codes exact up to the noise added. Real codes overlap where clauses resemble each other.
