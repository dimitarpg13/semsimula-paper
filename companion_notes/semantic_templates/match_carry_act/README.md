# Match, Carry, Act: What a Template for the Logical Forms Must Compute, and a Design

**What this is.** A design note in four parts, 2026-12-27. It states as mathematics the problem that tests XD, WV and WV-b left. A template that writes the valid conclusion of a logical form, and leaves the fallacy's alone, has to relate the premise's clauses to one another, and a push that reads one state cannot do that. The note then sets out a template in three parts that would: a **match** of order 2 that reads the relation where the premise states it, a **carrier** that takes the result to the token where the conclusion is decided, and an **action** of order 1 there. No model is run and no call is made. The figures are schematic, analytic or synthetic, marked as such; the measured numbers are quoted from the notes of XD, WV and WV-b.

**Where it starts.** After XD, WV and WV-b the hypothesis was restated: if the conservative host is better for templates, the advantage is in the law, not the state. A fair test needs a template that
- relates tokens (two-body, not one-body);
- separates the match from the action, with something carrying the result from where the form is read to where the conclusion is decided;
- is fitted or trained in, in a host that has a two-body mechanism.

This note makes the three conditions exact (part 4, §4.4).

## The answer in brief

- **The kinds as bits.** A premise's kind is its frame and two bits: which slot the second sentence repeats, and its polarity. In the conditional frame validity is the product of the two bits; in the disjunctive frame it is the polarity alone. A conditional form and its twin differ only in the slot bit. [Part 1.](01_Definitions.md)
- **Order 1 cannot tell a conditional form from its twin** (Proposition 1). For any statistic that is a sum of terms each read from one clause occurrence, the twin AUROC of MP against AC, and of MT against DA, is exactly 0.5 in expectation when the clauses are exchangeable. A disjunctive pair is separated by order 1, the " not" of the second sentence. The readers measured at "Therefore" show exactly this split: 0.46 to 0.53 on the conditional pairs, 0.90 to 1.00 on the disjunctive ones. [Part 2.](02_Problem_Statement.md)
- **One term of order 2 is enough** (Proposition 2). The overlap of the second sentence's clause code with slot 1's, minus its overlap with slot 2's, gives the slot bit; with the polarity it gives validity and the conclusion's polarity exactly. [Part 2.](02_Problem_Statement.md)
- **A push that reads one state is capped by that state** (Proposition 3). A well gates and acts in one term, so its selectivity is capped by how well the state where it acts separates the valid form from its twin: at chance at "Therefore", 0.83 at most at the decision position of SR2-NP-L8. [Part 2.](02_Problem_Statement.md)
- **The design.** Codes read from single states of the frozen host (a clause code that ignores polarity, a polarity score); a match of order 2 that gives a gate and a target polarity at "Therefore"; a carrier to the decision position; there, one push along the gradient of the polarity logit, sized by the gate and signed by the target. To first order its selectivity is the gate's TPR minus FPR times the effect of one firing, and its cost the false-fire rate times that of the ungated push. [Part 3.](03_The_Design.md)
- **What it changes, and what it leaves.** Each cause of WV-b's miss belongs to a push that gates and acts in one term at one position; the design takes them apart. The difficulty moves to the match, and in it to a clause code that matches fresh clauses whatever their polarity. By distance alone a context channel carries under a tenth of one token over the 3 to 5 tokens needed; SR2-NP-L8's channels also weigh by content, so the match and the carrier could live in them, if trained to. Five readings would test the design, the oracle-gated action first; none is called. [Part 4.](04_Discussion.md)

## The parts

| part | what it answers |
| --- | --- |
| [1. Definitions](01_Definitions.md) | premises, frames, slots, kinds; validity and the conclusion's polarity; positions; hosts and how a token sees the others; the order of a statistic; pushes, effects and readings; the parts of a template |
| [2. The problem](02_Problem_Statement.md) | what must be computed; Propositions 1 to 3 with proofs; what the hosts supply, measured; the problem stated |
| [3. The design](03_The_Design.md) | the codes, the match, the carrier, the action, each with what it is fitted to, how and why; first-order write, selectivity and cost; the native form in a conservative host; requirements R1 to R6 |
| [4. Discussion](04_Discussion.md) | against WV-b's causes; where the difficulty moves; one-body and two-body in each host; the restated hypothesis; readings A0 to A4; limits |

## Figures

In `figures/match_carry_act/`, written by `figures/_make_match_carry_act_figs.py` (deterministic; it also prints the toy's numbers):

- `mca_forms.png` (part 1): the eight kinds as two bits per frame, with the reader's twin AUROCs at "Therefore" quoted from XD and WV.
- `mca_premise.png` (part 2): an MP premise and its AC twin, the order-2 match, the carrier and the action (schematic).
- `mca_order_toy.png` (part 2): synthetic; what an order-1 statistic, a mean-field read-out and the order-2 match separate, and the match against the code's noise.
- `mca_gate.png` (part 2): analytic; the largest TPR minus FPR a gate reaches at a given AUROC, with the measured one-body separations.
- `mca_carrier.png` (part 3): analytic; the weight a context channel keeps of one token by distance alone, and with a content-logit advantage.

## Related notes

- The tests: [Readers_Carried_Across_Depth.md](../Readers_Carried_Across_Depth.md) (XD), [Template_Well_Against_Steering.md](../Template_Well_Against_Steering.md) (WV), [Template_Well_At_The_Decision_Position.md](../Template_Well_At_The_Decision_Position.md) (WV-b), and their design in [Template_Hosts_Time_Flow_and_Energy.md](../Template_Hosts_Time_Flow_and_Energy.md), §7.
- Why WV-b misses: [decision_well_analysis/](../decision_well_analysis/README.md).
- Pushes, wells and basins: the folder's [terminology](../README.md#terminology-for-pushes).
- Firing, creating state and the deployment routes: [Deploying_Semantic_Templates.md](../Deploying_Semantic_Templates.md), [Template_Firing_Mechanisms.md](../Template_Firing_Mechanisms.md).
- A content-addressed context channel: [Context_Mixing_Mechanisms_in_the_Conservative_Framework.md](../../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#n-cm-content-xi), §8.
