# 3. Where the Push Goes

**What this part shows.** The centre lies almost entirely along the margin coordinate, but the push the design derives from the well lands almost entirely on the reader's six directions. A well also pulls each premise along its own deviation from the centre, so at the same strength it moves the typical premise several times as far as the push at the valid mean suggests. In GPT-2 W2, at unit strength, the basin kick throws premises past the centre on the reader's directions while barely moving them along the margin coordinate. In SR2-NP-L8 on MT the well does the same on the state entering the next layer.

## Contents

- [3.1 The pull in the well's coordinates](#31-the-pull-in-the-wells-coordinates)
- [3.2 The margin coordinate is the softest direction](#32-the-margin-coordinate-is-the-softest-direction)
- [3.3 Where the gap lies and where the push goes](#33-where-the-gap-lies-and-where-the-push-goes)
- [3.4 Equal at the mean is not equal on the premises](#34-equal-at-the-mean-is-not-equal-on-the-premises)
- [3.5 The kick throws premises past the centre](#35-the-kick-throws-premises-past-the-centre)
- [3.6 What moved on MT](#36-what-moved-on-mt)

## 3.1 The pull in the well's coordinates

**Notation.** States are row vectors of dimension 384. The well's coordinates are $Y = h A$, where $A$ has seven columns $a_1, \dots, a_7$: the state-space vectors whose inner products with the state give the six reader coordinates and the margin coordinate (the seventh, written M in the figures). Over the valid development premises of a form, $\bar{y}$ is the mean of $Y$, $C$ its covariance and $s_j$ the cloud's standard deviation along coordinate $j$; $c$ is the centre, $\mu$ the mean state of the top third and $\bar{h}$ the mean state of all valid premises. The quadratic is

$$
q(h) = \tfrac{1}{4} (Y - c) C^{-1} (Y - c)^{\top} = \lVert (h - \mu) B \rVert^{2}, \qquad B = \tfrac{1}{2} A C^{-1/2} .
$$

**The pull field.** Both well arms use the same field,

$$
P(h) = e^{-q/2} (\mu - h) B B^{\top} = \tfrac{1}{4} e^{-q/2} (c - Y) C^{-1} A^{\top} .
$$

The well's force at depth $D$ is $D P(h)$, the gradient of $-U$ in the state space. The basin kick moves the state by $\kappa P(h)$. The uniform arms use the field at the valid mean: the tilt is the constant force $D P(\bar{h})$, and steering moves every state along $P(\bar{h})$. This is what makes the units equal at the valid mean.

**Match and action in one term.** The factor $e^{-q/2}$ decides how strongly the field acts on a state, the match, and $(c - Y) C^{-1} A^{\top}$ where it moves it, the action ([terminology](../README.md#terminology-for-pushes)). Both well arms act at every token, and the factor makes them felt only where a token's state lies near the centre. A well arm therefore acts only on the states it matches, and only toward the centre it was fitted to. The rest of this part is about where that action goes.

**What the field does to the coordinates.** A move $\delta$ of the state moves the coordinates by $\delta A$, so

$$
P(h) A = \tfrac{1}{4} e^{-q/2} (c - Y) C^{-1} A^{\top} A .
$$

Counted in the cloud's standard deviations, with $S$ the diagonal matrix of the $s_j$, $\Omega = S^{-1} C S^{-1}$ the coordinates' correlation matrix and $\hat{G} = S^{-1} A^{\top} A S^{-1}$:

$$
P(h) A S^{-1} = \tfrac{1}{4} e^{-q/2} \left[ (c - Y) S^{-1} \right] \Omega^{-1} \hat{G} .
$$

The bracket is the premise's gap to the centre in standard deviations. The field moves the coordinates straight toward the centre only if $\Omega^{-1} \hat{G}$ is a multiple of the identity. Nothing in the design makes it so. The force is a gradient in the space of states, where the length of a move is the Euclidean length of $\delta$. The quadratic measures distance in the cloud's own metric, $C^{-1}$. The two agree only when the seven coordinate vectors, scaled by the cloud's spreads, are orthonormal.

## 3.2 The margin coordinate is the softest direction

**Data and method.** From `cap_<stem>.npz`: $A$ and the valid development states at the chosen layer, from which $C$. Per coordinate, the stiffness ratio $\hat{G}\_{jj} = \lVert a_j \rVert^{2} / s_j^{2}$, divided by its mean over the seven. A state-space push of unit length along $a_j$ moves coordinate $j$ by $\sqrt{\hat{G}\_{jj}}$ of its cloud standard deviations. The well's field, being a gradient, does more: if $\hat{G}$ and $\Omega$ were diagonal, it would move coordinate $j$ by the premise's gap on it, in standard deviations, times $\hat{G}\_{jj}$ itself. A ratio of 100 between two coordinates then means that the field moves one a hundred times as many of its standard deviations, per standard deviation of gap, as the other. Script: `debug/template_well_decision_analysis.py`, reading 3.

| form | margin coordinate, SR2-NP-L8 | stiffest reader coordinate, SR2-NP-L8 | ratio of the two, SR2-NP-L8 | margin coordinate, GPT-2 W2 | stiffest reader coordinate, GPT-2 W2 | ratio of the two, GPT-2 W2 |
| --- | --- | --- | --- | --- | --- | --- |
| MP | 0.030 | 3.73 (coordinate 1) | 124 | 0.111 | 2.41 (coordinate 3) | 22 |
| MT | 0.031 | 3.08 (coordinate 1) | 99 | 0.036 | 2.56 (coordinate 3) | 71 |
| DS1 | 0.034 | 3.48 (coordinate 1) | 102 | 0.119 | 3.00 (coordinate 3) | 25 |
| DS2 | 0.031 | 3.06 (coordinate 1) | 99 | 0.041 | 2.99 (coordinate 3) | 73 |

**Why the margin coordinate is soft.** It is the direction along which the premises spread most relative to the length of its vector: it spans the clause-to-clause variation of the margin (part 2). The reader's coordinates are discriminant directions, chosen to set the nine kinds apart relative to their spread, so each form's cloud is narrow along them. A push of fixed length moves a narrow coordinate by many of its standard deviations and a wide one by few. This holds whichever model hosts the well: it is a property of the coordinates and the clouds, computed before any push.

## 3.3 Where the gap lies and where the push goes

**Data and method.** Two shares per form, both in squared cloud standard deviations. The share of the centre's offset $c - \bar{y}$ that lies on the margin coordinate, $(c - \bar{y})\_{7}^{2} / s_7^{2}$ over the sum of $(c - \bar{y})\_{j}^{2} / s_j^{2}$. And the same share for the push at the valid mean, $P(\bar{h}) A$. The first says where the room is; the second, where the push the arms share goes. Script: reading 3.

![Per model and form: the share of the centre's offset on the margin coordinate against the share of the push at the valid mean on it](../../figures/template_hosts/wvb_push_share.png)

**Figure 3.1 (computed from the development states).** Per form, the share of the centre's offset from the valid mean that lies on the margin coordinate (solid) and the share of the push at the valid mean that lands on it (hatched), in squared cloud standard deviations. (a) SR2-NP-L8 at layer 3, (b) GPT-2 W2 at block 6.

- **The room is on the margin coordinate.** 79% to 87% of the centre's offset lies on it in SR2-NP-L8, 61% to 85% in GPT-2 W2. This follows from the centre's construction: the top third by margin is selected along the direction that predicts the margin.
- **The push is not.** 0.1% to 4.7% of the push at the valid mean lands on the margin coordinate in SR2-NP-L8, 0.4% to 2.8% in GPT-2 W2. Most of it lands on one reader coordinate: coordinate 1 in SR2-NP-L8 (67% to 94% of the push on MP, MT and DS2), coordinate 3 in GPT-2 W2 (70% to 80% on MP, DS1 and DS2).
- **The push at the mean is poorly aimed at the centre.** The cosine between the push and the offset, in the cloud's metric, is 0.19 to 0.36 in SR2-NP-L8 and 0.27 to 0.58 in GPT-2 W2.

The two uniform arms, the tilt and steering, use exactly this push. To move the margin coordinate a given number of its standard deviations, they move the reader's narrow coordinates many more: steering at unit strength in GPT-2 W2 moves the margin coordinate by 29% to 62% of its gap and the state by 2.8 to 4.1 cloud standard deviations in all (part 2, §2.5).

## 3.4 Equal at the mean is not equal on the premises

At unit strength a well arm and its uniform arm push the valid mean state identically. No premise sits at the valid mean.

**Data and method.** For every valid development premise, the field $P(h)$ and its move of the coordinates $P(h) A$. Per form: the median Mahalanobis distance of the premises from the centre, $\lVert (Y - c) S^{-1} \rVert$ in the metric $\Omega^{-1}$; the distance of the centre from the mean; the common share, the squared length of the mean move over the mean squared length of the moves (1 if every premise moved alike, near 0 if the moves were each premise's own); the root mean square of the move over the move at the valid mean, both in the cloud's metric; the share of premises pulled down on the margin coordinate. Script: reading 1 and reading 3.

| form | premises from the centre, SR2-NP-L8 | centre from the mean, SR2-NP-L8 | common share, SR2-NP-L8 | typical premise over the mean state, SR2-NP-L8 | premises from the centre, GPT-2 W2 | centre from the mean, GPT-2 W2 | common share, GPT-2 W2 | typical premise over the mean state, GPT-2 W2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MP | 2.67 | 0.97 | 1.3% | 5.3 | 2.71 | 1.06 | 0.8% | 3.2 |
| MT | 2.60 | 0.79 | 1.1% | 5.7 | 2.58 | 0.79 | 1.2% | 5.0 |
| DS1 | 2.66 | 0.95 | 0.1% | 11.8 | 2.78 | 1.10 | 1.8% | 2.9 |
| DS2 | 2.61 | 0.97 | 4.1% | 1.7 | 2.67 | 0.95 | 1.0% | 3.1 |

- **Each premise is far from the centre compared with the centre's distance from the mean.** In seven dimensions a premise sits about $\sqrt{7} \approx 2.6$ standard deviations from its cloud's mean, while the centre is 0.8 to 1.1 from it. The gap that the field pulls on is mostly the premise's own deviation.
- **The moves are each premise's own.** The common share is 0.1% to 4.1%: almost none of the well's move is the shared push the uniform arm applies. The design note expected the opposite, "most premises feel a nearly linear pull with a common component" ([Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) §5.1). That held at the cloud's mean ($q$ of 0.16 to 0.30 there), not at the premises ($q$ of 1.7 to 1.9).
- **At the same strength the well moves the typical premise 1.7 to 11.8 times as far** as it moves the valid mean state, in SR2-NP-L8's field, and 2.9 to 5.0 times in GPT-2 W2. The mean of the moves is about half the move at the mean (0.34 to 0.48 of its length), in nearly the same direction.
- **A well pulls some premises back.** 9% to 33% of the premises lie above the centre on the margin coordinate, and 11% to 29% are pulled down along it.

So "equal at the valid mean" compares a well that moves every premise by several cloud standard deviations, mostly on the narrow reader coordinates and toward the centre from wherever it sits, with a uniform push that moves every premise by the same smaller amount in one direction.

## 3.5 The kick throws premises past the centre

GPT-2 W2's kick is a displacement at the entry of block 6, so its effect on the coordinates there is exact.

**Data and method.** For every valid development premise, the kick at unit strength, $\kappa_{0} P(h)$, mapped to the coordinates. Per coordinate $j$, the narrowing $\pi_j = -\mathrm{cov}(\Delta Y_j, Y_j) / \mathrm{var}(Y_j)$: the share of a premise's deviation along $j$ that the kick removes. A uniform shift gives 0; a move that brings every premise to the centre gives 1; above 1 the premise is thrown past the centre, to the other side. Script: reading 3 (`kick_unit_narrowing_exact`).

![The share of each premise's deviation from the centre removed, per coordinate: GPT-2 W2's kick at unit strength, and SR2-NP-L8's well and tilt on the MT test premises](../../figures/template_hosts/wvb_narrowing.png)

**Figure 3.2.** (a) Computed exactly, GPT-2 W2's basin kick at unit strength at its own block, development premises: the share of each premise's deviation from the centre that the kick removes, per coordinate and form; log scale, the dashed line at 1 marks full removal. (b) Measured, MT test premises, SR2-NP-L8: the same share on the state entering layer 4, for the well at 2.8 units and the tilt at 4 units (a calibrated proxy, §3.6).

- **On the reader's coordinates the unit kick removes 93% to 990% of the deviation:** on most of them it throws the premise past the centre, by up to ten times its deviation (DS2, coordinate 3).
- **On the margin coordinate it removes 5% to 22%.** Its mean move there is 11% to 28% of the gap.

At the strength the design calls its unit, the kick already overshoots every narrow coordinate. To move the margin coordinate meaningfully it must throw the premises several cloud standard deviations past the centre on the reader's directions.

## 3.6 What moved on MT

On MT the test stage kept, for every premise, the state entering the next layer (layer 4 of SR2-NP-L8, block 7 of GPT-2 W2) with and without each push. It is the only place where SR2-NP-L8's displacement can be measured.

**Data and method.** Per premise, $\Delta Y = (h_{\mathrm{push}} - h_{\mathrm{none}}) A$ on the state entering the next layer, in cloud standard deviations of the development premises at the chosen layer. Per arm: the mean move per coordinate, valid premises and twins apart; the margin coordinate's mean move over the centre's offset on it; the share of the move's squared length that lies in the span of $A$; the common share. For SR2-NP-L8 also the narrowing per coordinate, with the state without push entering layer 4 standing in for the premise's position at layer 3. The stand-in is calibrated on the development premises by $\mathrm{cov}(Y_3, Y_4) / \mathrm{var}(Y_4)$, per coordinate. Its correlations with the layer-3 coordinates are 0.55 (coordinate 1), 0.80 and 0.81 (coordinates 2 and 3), and 0.93 to 0.998 for the others, so coordinate 1's narrowing is the least certain. Script: reading 6.

![The mean move of every coordinate of the state entering the next layer, valid premises and twins, for the four arms on MT](../../figures/template_hosts/wvb_mt_shift.png)

**Figure 3.3 (measured, MT test premises).** The mean move of each coordinate of the state entering the next layer, in cloud standard deviations, for the valid premises (solid) and the DA twins (hatched). (a) The template well at 2.8 units and (b) the tilt at 4 units, SR2-NP-L8, state entering layer 4. (c) The basin kick at 2 units and (d) steering at 2.8 units, GPT-2 W2, state entering block 7. Each panel's title gives the arm's margin change.

| arm | margin coordinate's mean move, share of its gap | move in the span of the coordinates | common share |
| --- | --- | --- | --- |
| template well | 10% | 97% | 55% |
| tilt | 32% | 99% | 99.9% |
| basin kick | −3% | 66% | 3% |
| steering | 72% | 29% | 98% |

- **The well moves coordinate 1 by 5.7 standard deviations and the margin coordinate by 0.07** (10% of its gap). On the reader's coordinates it removes half to all of each premise's deviation (0.50 to 0.98 on coordinates 2 to 6) and overshoots coordinate 1 (2.6); on the margin coordinate it removes nothing ($-0.02$).
- **The tilt moves every premise alike** (common share 99.9%), 2.6 standard deviations on coordinate 1 and 0.24 on the margin coordinate.
- **GPT-2's kick does not move the margin coordinate at all on average** (−3% of its gap) and changes the reader's coordinates by up to 1.7 standard deviations, after block 6 has processed it (two thirds of the move is still in the coordinates' span).
- **Steering moves the margin coordinate 72% of its gap,** and three of the reader's coordinates by 3.2 to 4.2 standard deviations. It acts at every position, so block 6 sees a shifted context too; 71% of its move at the next block lies outside the coordinates' span.

On MT, the one form where the well writes, its write therefore does not come from the margin coordinate. Part 4 asks what the margin change does follow.
