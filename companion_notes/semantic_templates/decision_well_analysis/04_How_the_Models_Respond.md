# 4. How the Models Respond

**What this part shows.** The four arms differ in how their effect grows with strength. The uniform pushes respond in proportion where they write. GPT-2's basin kick harms faster than it grows, as a push with no useful first-order part would. SR2-NP-L8's well has already done what it does at unit depth. The sign of the well's effect follows the polarity of the conclusion, not the form's confidence alone. On MT, where per-premise displacements are known, the margin change of the well arms follows how far the reader's coordinates moved, not the margin coordinate.

## Contents

- [4.1 How the change grows with strength](#41-how-the-change-grows-with-strength)
- [4.2 SR2-NP-L8's well acts at once](#42-sr2-np-l8s-well-acts-at-once)
- [4.3 The sign pattern](#43-the-sign-pattern)
- [4.4 What the margin change follows](#44-what-the-margin-change-follows)

## 4.1 How the change grows with strength

**Data and method.** The development pilot of every arm and form (`dev_<stem>.json`): the mean change of the valid margin on every fifth premise at the unit ($k = 0$), at twice it ($k = 2$) and at four times it ($k = 4$). The doubling ratios $\Delta m(2) / \Delta m(1)$ and $\Delta m(4) / \Delta m(2)$ classify the response without a model of it: a response in proportion to the strength gives 2, one in proportion to its square gives 4, a saturated one gives 1. Script: `debug/template_well_decision_analysis.py`, reading 5.

![The change of the valid margin at twice the unit over the change at the unit, per arm and form](../../figures/template_hosts/wvb_doubling.png)

**Figure 4.1 (measured, development pilot).** The doubling ratio per arm and form: SR2-NP-L8's well (filled circles) and tilt (open circles), GPT-2 W2's kick (filled squares) and steering (open squares). Dotted lines mark a saturated (1), proportional (2) and quadratic (4) response. Two values above 25 are drawn at 25 and labelled; both start from a change near zero at the unit.

| form | template well | tilt | basin kick | steering |
| --- | --- | --- | --- | --- |
| MP | 0.97, then 1.29 | 48, then 5.9 | 3.5, then 3.3 | 2.4, then 3.1 |
| MT | 1.36, then 1.46 | 2.2, then 2.2 | 3.2 | 2.0, then 2.0 |
| DS1 | 0.99, then 1.78 | 1.9, then 1.7 | 19, then 3.6 | 2.0 |
| DS2 | 0.91, then 1.58 | 1.1, then 0.24 | 2.6, then 2.1 | 2.4, then 2.6 |

Each entry gives the first doubling ratio, then the second where the pilot read four times the unit.

- **Where the uniform pushes write, they respond in proportion.** The tilt and steering on MT and DS1 give first doubling ratios of 1.9 to 2.2: a first-order response along the push's direction.
- **The tilt on MP has no first-order response at all.** Its changes are −0.0024, −0.0046 and −0.0093 nats at 0.71, 1 and 1.41 units, and −0.011, −0.067 and −0.27 at 2, 4 and 8: they quadruple with each doubling. Along this direction the MP margin is flat to first order and bends down.
- **GPT-2's kick changes the margin faster than its strength grows** (2.1 to 3.5 on MP, MT and DS2; 19 on DS1, from a change near zero). A second-order effect dominates: the kick throws premises past the centre on the narrow coordinates (part 3, §3.5), and the harm grows with the square of those moves.
- **SR2-NP-L8's well is saturated at unit depth** on MP, DS1 and DS2 (0.91 to 0.99): twice the depth changes the margin no more than the unit does. Its −0.54 to −0.75 nats at unit are not the small start of a proportional response.

## 4.2 SR2-NP-L8's well acts at once

Four readings, all measured, point the same way.

- **Saturation** (§4.1). On MP the well's change is −0.75 at unit depth, −0.73 at twice it, −0.94, −1.03 and −1.32 at 4, 8 and 16 times. Depths below the unit were not tried.
- **It moves far more than its force suggests.** On MT, at the state entering layer 4, the well at 2.8 units moves coordinate 1 by 5.7 cloud standard deviations on average, the tilt at 4 units by 2.6 (part 3, §3.6). Per unit of strength that is 2.0 against 0.65 standard deviations: 3.1 times as far. Yet the mean of the well's force over the premises is about half the tilt's (0.47 of the force at the valid mean), so per unit of mean force the well moves coordinate 1 about 6.6 times as far.
- **It overshoots.** On coordinate 1 the well removes 2.6 times each premise's deviation: it carries the premises past the centre (part 3, Figure 3.2b).
- **It works against the layer's own motion.** Without a push, layer 3's step moves the MT premises by −0.70 standard deviations along coordinate 1 on average. The well moves them by +5.7, eight times as far the other way.

**How the well enters the layer step.** The well is written into the bank of layer 3's potential through the bank's own entry points (`debug/template_well_decision.py`, `Host._install_well`). Its force joins the analytical gradient. Its quadratic joins the low-rank harmonic part: seven columns $\sqrt{D e^{-q/2}} B$ are appended to the factor $G$ of the low-rank operator $G G^{\top}$. The SR2 integrator integrates the 16 stiffest modes of $G G^{\top}$ exactly, as forced damped oscillators, and leaves the softer modes to the explicit kick (`lowrank_damped_flow` in `parf/model_parf_multixi.py`). The well's columns are stiffest along the reader's narrow directions (part 3, §3.2). A stiff mode integrated exactly can carry the state to its centre, and past it, within one step, and once a mode is that stiff, more depth changes little.

That is a candidate account of the saturation, the large move and the overshoot. The readings do not isolate it. They do not separate the exact integration of the well's columns from the force alone, nor from the competition of those columns with the trained wells' modes for the 16 kept. Part 6 names the readings that would.

**GPT-2's kick has no integrator.** Its unit kick also overshoots the narrow coordinates (part 3, §3.5), but its harm grows smoothly with strength and is smaller at unit: −0.12 on MP and −0.01 on DS1, against the well's −0.75 and −0.57. On DS2 the two are alike (−0.56 and −0.54).

## 4.3 The sign pattern

**The facts.** Both models prefer the valid conclusion by about 5 nats on MP, DS1 and DS2 and the wrong one by about 4 nats on MT. On MT all four arms raise the valid margin and reach 0.5 nats at 2 to 4 units. On MP, DS1 and DS2, three of the twelve arm-form pairs reach 0.5 nats: the tilt on DS1 and DS2 at 11.3 units and steering on DS1 at 1.4. The well arms lower the margin on these three forms, or leave it near zero. On MT the well raises the DA twins' margin too (+0.59), from a baseline of +1.22.

Two accounts fit part of this.

- **A displacement that degrades the decision moves each margin toward zero.** Large moves along discriminant directions make a premise less like its own form, and a less recognisable premise gets a less decided conclusion. This fits MT's valid premises (from −3.6 upward) and the losses on the confident forms. It does not fit the well's twins on MT, which move away from zero (+1.22 to +1.81).
- **A displacement that makes " not" likelier at the decision position.** The margin compares the valid conclusion with its other polarity. On MP, DS1 and DS2 the valid conclusion is affirmed and its rival carries " not"; on MT it is denied ("not P"), and the twins are read on the same denied string. A push that favours " not" after ", the road is" lowers the margin on MP, DS1 and DS2 and raises it on MT, for valid premises and twins alike. This fits every sign of the well, including the twins' gain. It also fits most of the kick: MP and DS2 fall, MT's valid premises rise, and the DA twins, which lie far from the centre of the kick's well (part 5), change little (−0.16). DS1, where the kick's change is near zero (−0.01), fits less well. It does not fit the uniform arms' small gains on DS1 and DS2 (tilt) and steering's +0.41 on DS1.

[Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) §6 worked out what such a polarity push scores in WV-b's reading: zero selectivity on MP and the disjunctive forms, minus twice the shift on MT. The well's MT selectivity, −0.22 with both kinds raised, is of that kind.

The saved readings do not decide between the two accounts: the test kept margins, not the log probabilities of the separate tokens. A reading of the log probability of " not" at the decision position, with and without each push, would decide it (part 6).

## 4.4 What the margin change follows

On MT the test stage kept every premise's state entering the next layer, so the margin change can be set against the displacement premise by premise.

**Data and method.** Per well arm and premise kind, the least-squares fit of the margin change $\Delta m$ on the move $\Delta Y$ of the seven coordinates of the state entering the next layer: its $R^{2}$, and the $R^{2}$ and slope on the margin coordinate's move alone. For the uniform arms the fit says nothing, since every premise moves alike (common share 98% to 99.9%). Script: reading 6.

| arm and premises | variance of the margin change explained by the seven coordinates' move | by the margin coordinate's move alone | slope on the margin coordinate |
| --- | --- | --- | --- |
| template well, valid (MT) | 37% | 0.6% | negative |
| template well, twins (DA) | 60% | 1.8% | positive |
| basin kick, valid (MT) | 50% | 18% | negative |
| basin kick, twins (DA) | 88% | 66% | negative |

- **Premise by premise, the well arms' effect follows the reader's coordinates.** The seven coordinates' move explains 37% to 88% of the variance of the margin change; the margin coordinate alone explains 0.6% to 1.8% for the well.
- **Where the margin coordinate does explain something, the sign is wrong.** For the kick, premises whose margin coordinate moved up lost margin (slope negative, 18% and 66%).

Together with part 3 (the well moves the margin coordinate by 10% of its gap) and part 2 (in GPT-2 a large move of it does nothing on MP), this places the write on MT outside the mechanism the design intended. The well does not raise MT's margin by moving premises toward the confident third along the margin direction. It raises it as a side effect of moving the reader's coordinates, an effect that has the other sign on the three affirmed forms.
