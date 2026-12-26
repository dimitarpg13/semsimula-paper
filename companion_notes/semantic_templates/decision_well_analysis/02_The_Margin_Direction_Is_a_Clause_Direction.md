# 2. The Margin Direction Is a Clause Direction

**What this part shows.** The margin coordinate, the one direction of the well fitted to the conclusion, encodes which conclusion is being written, not whether it follows. The room for a write that the design computed before the run is room between clauses. In GPT-2 W2, where a push's displacement is known exactly, a push that moves the margin coordinate half of the way to the centre leaves the MP margin unchanged.

## Contents

- [2.1 What the state at the decision position carries](#21-what-the-state-at-the-decision-position-carries)
- [2.2 The variance between clauses](#22-the-variance-between-clauses)
- [2.3 The confident third is a set of clauses](#23-the-confident-third-is-a-set-of-clauses)
- [2.4 What this does to the room for a write](#24-what-this-does-to-the-room-for-a-write)
- [2.5 Moving the margin coordinate does not move the margin](#25-moving-the-margin-coordinate-does-not-move-the-margin)

## 2.1 What the state at the decision position carries

At the decision position the last tokens are the conclusion's own beginning: ", the road is". Every clause triple has one conclusion, read for the valid premise and its twin alike, and the six (conditional) or five (disjunctive) wordings of a form differ only in the first sentence, before the second sentence and "Therefore". The state at the decision position is therefore dominated by the conclusion's subject, and two premises about the same clause reach it through nearly the same last tokens.

The margin follows the same split. How strongly a model prefers "the road is closed" to "the road is not closed" depends first on the clause pair itself: on how plausible each string is after this context. [Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) §5.3 measured this before the run: 87% to 98% of the valid margins' variance lies between clauses, and in SR2-NP-L8 at most 3.4% between wordings.

## 2.2 The variance between clauses

**Data and method.** The development states at the chosen layer (block) and the valid margins without a push, from the capture of WV-b (`cap_<stem>.npz`), and the clause of every premise from the extraction's metadata. For the margin and for each of the seven coordinates, the share of the variance between clauses: replace each premise's value by the mean of its clause, take the variance of the result and divide by the total variance (premises weighted equally). Script: `debug/template_well_decision_analysis.py`, reading 2. It tells whether a coordinate varies with the clause (share near 1) or with the wording and form (share near 0).

| form | margin, SR2-NP-L8 | margin coordinate, SR2-NP-L8 | reader's coordinates, SR2-NP-L8 | margin, GPT-2 W2 | margin coordinate, GPT-2 W2 | reader's coordinates, GPT-2 W2 |
| --- | --- | --- | --- | --- | --- | --- |
| MP | 0.949 | 0.9995 | 0.95 to 1.00 | 0.871 | 0.992 | 0.50 to 0.98 |
| MT | 0.975 | 0.9998 | 0.94 to 1.00 | 0.983 | 0.999 | 0.76 to 0.99 |
| DS1 | 0.984 | 0.9998 | 0.92 to 1.00 | 0.974 | 0.994 | 0.61 to 0.98 |
| DS2 | 0.962 | 0.9997 | 0.92 to 1.00 | 0.969 | 0.999 | 0.59 to 0.98 |

- **The margin coordinate does not vary within a clause.** In SR2-NP-L8 at least 99.95% of its variance lies between clauses, in GPT-2 W2 at least 99.2%. The six wordings of a clause sit at the same value of it.
- **It tracks the margin closely across premises.** Its correlation with the valid margin is 0.90 to 0.94 in SR2-NP-L8 and 0.81 to 0.98 in GPT-2 W2, in sample.
- **The reader's coordinates vary mostly with the clause too** in SR2-NP-L8 (92% to 100%), less in GPT-2 W2, where two of them carry a larger share of form and wording (down to 50%).

## 2.3 The confident third is a set of clauses

The well's centre is the mean of the top third of the valid development premises by margin. Because the margin varies with the clause, the top third is made of whole clauses.

| form | clauses touched by the top third, SR2-NP-L8 (of 60) | its members in clauses with at least half their wordings in it, SR2-NP-L8 | clauses touched, GPT-2 W2 | members in such clauses, GPT-2 W2 |
| --- | --- | --- | --- | --- |
| MP | 26 | 94% | 25 | 98% |
| MT | 27 | 91% | 25 | 97% |
| DS1 | 26 | 92% | 24 | 94% |
| DS2 | 29 | 84% | 26 | 91% |

The centre is thus the average state of 24 to 29 clauses whose conclusions the model already prefers. A pull toward it asks a premise about one clause to look like the average premise about those other clauses.

## 2.4 What this does to the room for a write

The design bounded the mean write of a well centred on the confident third by the alignment times the explained share times the gap, $\rho R^{2} \Delta$ ([Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) §5.1). With the cross-validated $R^{2}$ of layer 3 and the measured gaps, the full-alignment ceiling was 0.96 (MP), 0.91 (MT), 0.94 (DS1) and 0.54 (DS2) nats, well above WB1's 0.25.

That ceiling counts how well the state at the decision position predicts the margin of a clause the regression did not see. The cross-validated $R^{2}$, with folds by clause, measures exactly that, and it was 0.19 to 0.34 in SR2-NP-L8. What it measures is a feature of the conclusion's identity that carries from clause to clause, for example how readily the model negates a given kind of predicate. A push at one position in one premise does not change which clause the premise is about: the context's other tokens still name it. The room was real as a statement about the clouds and not about the effect of a push. It is the miss that [Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) §9 (Figure 8) names "the margin direction is a clause direction that does not carry", and its consequence, "the direction predicts but does not cause".

## 2.5 Moving the margin coordinate does not move the margin

In GPT-2 W2 a push is a displacement of the state at the entry of block 6, so how far it moves every coordinate is known exactly. Steering at unit strength moves the valid mean state along the kick's direction by the length of the smallest displacement that brings it to the centre.

**Data and method.** For each form: the displacement $\alpha u$ of steering at its unit, mapped to the coordinates by $A$ and divided by the cloud's standard deviation per coordinate; the share of the centre's offset on the margin coordinate that it covers; the change it predicts through the in-sample least-squares regression of the valid margins on the seven coordinates (the read the well's centre is built on), in total and through the margin coordinate alone; and the measured change at unit strength (the pilot). Script: reading 4.

| form | margin coordinate moved, share of its gap | total move (cloud standard deviations) | predicted by the in-sample read (nats) | predicted through the margin coordinate alone | measured at unit (nats) |
| --- | --- | --- | --- | --- | --- |
| MP | 49% | 3.0 | +1.93 | +1.09 | −0.05 |
| MT | 29% | 2.8 | +2.21 | +0.41 | +0.21 |
| DS1 | 62% | 3.8 | +1.17 | +1.66 | +0.41 |
| DS2 | 40% | 4.1 | +3.35 | +0.72 | −0.26 |

- **On MP, half of the way along the margin coordinate gives nothing.** The read expects about a nat from the margin coordinate alone; the margin falls by 0.05.
- **On DS2 the margin falls.** The read expects +3.35 nats; the measured change is −0.26.
- **Only DS1 and MT respond in the predicted direction,** with a third or less of the predicted size.

The in-sample read overstates any prediction, since the margin coordinate was fitted to the same premises. Its cross-validated counterpart explains a third of the variance or less, which would scale the predictions down by a factor of about 3 (MP, DS1) to 13 (DS2), still positive on every form. The measured changes are not merely smaller: on MP and DS2 they have the other sign.

The basin kick at unit strength gives the same picture with smaller numbers. The read predicts +0.53 to +0.84 nats (0.15 to 0.78 through the margin coordinate alone), and the measured changes are −0.12 (MP), +0.20 (MT), −0.01 (DS1) and −0.56 (DS2).

**What this settles and what it does not.** In GPT-2 W2 the margin coordinate is not a direction the model uses to decide MP or DS2: moved by up to half the gap, it leaves MP unchanged and lowers DS2. For SR2-NP-L8 a push is a force inside the layer step, so its displacement is known only on MT, where the state entering the next layer was saved (part 3, §3.5). The gradient reading that would measure directly whether the model's own lever lies along the margin coordinate ([Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) §5.4) was not made (part 6).
