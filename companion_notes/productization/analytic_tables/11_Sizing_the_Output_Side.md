# 11. Sizing a Trained Part on the Output Side

Part of [the analytic-tables readings](README.md).

**What this part is.** A reading on the CPU of how much of a trained head each form of a partly trained output side can reproduce from the frozen spectral output table: a trained map alone, as in [SR2-NP-AT](07_The_Frozen_Tables_Arm.md); the map with a gain per token type, as in the arm of [part 10](10_A_Trained_Gain_On_The_Output_Side.md); the map with a few trained columns; all three; and trained columns with no table. It is taken on three trained models, two conservative and one transformer. Nothing is trained. Written 2026-12-26.

**Status.** Taken. It was run to choose how far up the list of part 7, §7.10, an arm should go, and no call rests on it. It carries no expectation written beforehand. In brief: the map over the frozen table costs about a nat when it imitates a trained head; the gain does not lower that cost, and trained columns lower it only in proportion to their number, alike in the conservative models and the transformer (§11.4 to §11.7).

---

## Contents

1. [The question](#111-the-question)
2. [What a wrong head row costs](#112-what-a-wrong-head-row-costs)
3. [The forms and their fits](#113-the-forms-and-their-fits)
4. [Results](#114-results)
5. [The fitted gain](#115-the-fitted-gain)
6. [What the reading says, and the reading it cannot replace](#116-what-the-reading-says-and-the-reading-it-cannot-replace)
7. [Trained columns in a conservative model and in a transformer](#117-trained-columns-in-a-conservative-model-and-in-a-transformer)
8. [Caveats](#118-caveats)

---

## 11.1 The question

A model with the frozen output table $W^{(0)}$ and a trained map $B$ has the head $W^{(0)} B$: whatever its layers compute, every logit is a combination of the 384 columns of $W^{(0)}$, plus the output bias. A trained head $W$ is not of that form. Part 5 measured how far it is: the spectral rows reproduce about 0.4 of SR2-NP's trained head rows, weighted by frequency.

Three trained additions were listed in part 7, §7.10. The question here is how much of the trained head each can reach, and what the model loses when its head is replaced by the best head of each form. Two measures answer it:

- **The share reproduced:** how much of the head, in the terms in which a wrong head row costs loss (§11.2), the form's best fit accounts for.
- **The loss with the fitted head:** the model's loss on validation windows when its trained head is replaced by that fit and nothing else changes.

Both are taken for SR2-NP (2 layers, 0.5B tokens), for SR2-NP-L8 (8 layers, 0.5B tokens) and for the transformer FF14 (8 blocks, 0.5B tokens).

## 11.2 What a wrong head row costs

**Definitions.** For one position, $h$ is the state that reaches the head, after the readout's normalisation, a vector of 384 numbers. The logit of type $y$ is $h \cdot w_y + b_y$, with $w_y$ the head's row for $y$ and $b_y$ the output bias (zero in FF14, which has none). Over positions $h$ has mean $m$ and covariance $S$. The unigram frequency of type $y$ is $p_y$.

**A fitted head.** Replace each row $w_y$ by a fitted row $\hat{w_y}$, and let the output bias take up the change at the mean state: $\hat{b_y} = b_y + m \cdot (w_y - \hat{w_y})$. Every form compared here has a trained output bias, so this costs it nothing. The logit of type $y$ then changes by

$$\delta_y(h) = (h - m) \cdot (\hat{w_y} - w_y) .$$

**The cost to second order.** For a trained head the loss is stationary in the head's rows, so the first-order change vanishes, and the loss rises by half the variance of $\delta_y(h)$ over the types, taken under the model's own next-token distribution and averaged over positions. With that distribution replaced by the unigram frequencies, the rise is one half of

$$C(\hat{W}) = \sum_y p_y \cdot (d_y - \bar{d}) S (d_y - \bar{d})^\top , \qquad d_y = \hat{w_y} - w_y , \quad \bar{d} = \sum_y p_y d_y .$$

The mean $\bar{d}$ drops out because a vector added to every head row shifts all the logits of a position by the same amount, which the softmax ignores.

**So the fits are weighted least squares in the metric of the states.** With $S = Q \Lambda Q^\top$, the rows are taken as $w'_y = \Lambda^{1/2} Q^\top w_y$, and a form is fitted to them by least squares with weights $p_y$ and a free common row. The **share reproduced** is $1 - C(\hat{W}) / C(0)$, where $C(0)$ is the cost of a head with no state-dependent part.

**Why this metric.** A plain least-squares fit of the rows, as in parts 4 and 5, counts an error in a direction the states never visit as much as one in a direction they vary along most. Here an error counts by how much it moves the logits.

**What the approximation leaves out.** The model's next-token distribution at a position is far from the unigram frequencies, and the changes are not small. So the share reproduced is a guide, and the loss with the fitted head is read directly (§11.4).

**The data.** $m$ and $S$ come from the states on 64 windows of 512 tokens from the held-out tail of the training pool (32,768 positions). The losses are on the 128 validation windows of part 5 (65,536 targets), computed from the model's own final states there: in the coordinates above the state is $h' = \Lambda^{-1/2} Q^\top (h - m)$ and the logit is the product of $h'$ with the fitted row in the same coordinates, plus the trained model's logit at the mean state. The frequencies $p_y$ are the runs' own training frequencies. The logits rebuilt from the stored states equal the model's.

Code: `stage_head` and `head_states` in [`debug/analytic_tables.py`](../../../notebooks/conservative_arch/scaleup/debug/analytic_tables.py).

## 11.3 The forms and their fits

In each form $W^{(0)}$ is the stored spectral output table, 50,257 by 384, and everything else is free. A row common to all types is free in every form.

- **Map.** $\hat{W} = W^{(0)} B$, with $B$ a 384 by 384 matrix: SR2-NP-AT's head. Fitted by weighted least squares.
- **Map and gain.** $\hat{W} = G W^{(0)} B$, with $G$ the diagonal matrix of one gain $g_y$ per type: the head of part 10. Fitted by alternating two exact steps: $B$ by weighted least squares given the gains, then each $g_y$ by least squares on its own row given $B$. 80 rounds.
- **Map and $r$ columns.** $\hat{W} = W^{(0)} B + C U^\top$, with $C$ of 50,257 by $r$ and $U$ of 384 by $r$: $r$ trained columns beside the frozen ones, each read from the state through a trained direction. The best fit is the map's fit plus the best part of rank $r$ of what it leaves, which is the joint optimum because that remainder is orthogonal to the table's columns under the weights. For $r$ = 1, 4, 16, 64, 128.
- **Map, gain and $r$ columns.** $\hat{W} = G W^{(0)} B + C U^\top$, fitted by alternating over the three parts.
- **$r$ columns alone.** $\hat{W} = C U^\top$: the best head of rank $r$ with no table, for $r$ up to 256. It says what the frozen table is worth beside columns trained from nothing.
- **The two ends.** The trained head itself, and a head with no state-dependent part, whose logits are the trained model's at the mean state.

The numbers of trained parameters: the map 147,456; the gain 50,257; $r$ columns 50,641 for each column, so 0.81M at $r = 16$ and 6.5M at $r = 128$; a trained head 19.3M.

## 11.4 Results

The trained models' own losses on the 128 validation windows are 4.109 nats for SR2-NP, 3.943 for SR2-NP-L8 and 3.825 for FF14. Table 11.1 gives the loss with each fitted head minus the trained head's. The standard error of each entry, over the 128 windows, is between 0.012 and 0.060 nats; differences between two forms on the same model are paired and have smaller errors. The parameters are counted as stored; the output bias and the common row, free in every form, are not counted.

**Table 11.1.** Loss with the fitted head minus the trained head's, in nats.

| form | trained parameters | SR2-NP | SR2-NP-L8 | FF14 |
| --- | ---: | ---: | ---: | ---: |
| no state-dependent part | 0 | +3.77 | +3.94 | +4.62 |
| map | 147,456 | +0.96 | +1.02 | +1.12 |
| map and gain | 197,713 | +0.99 | +1.07 | +1.10 |
| map and 1 column | 198,097 | +0.94 | +1.00 | +1.03 |
| map and 4 columns | 350,020 | +0.92 | +0.98 | +1.02 |
| map and 16 columns | 957,712 | +0.86 | +0.92 | +0.92 |
| map and 64 columns | 3,388,480 | +0.65 | +0.70 | +0.72 |
| map and 128 columns | 6,629,504 | +0.43 | +0.47 | +0.48 |
| map, gain and 16 columns | 1,007,969 | +0.91 | +0.98 | +0.98 |
| map, gain and 128 columns | 6,679,761 | +0.45 | +0.50 | +0.51 |
| 16 columns alone | 810,256 | +2.19 | +2.33 | +2.42 |
| 64 columns alone | 3,241,024 | +1.32 | +1.40 | +1.41 |
| 128 columns alone | 6,482,048 | +0.82 | +0.87 | +0.86 |
| 256 columns alone | 12,964,096 | +0.25 | +0.26 | +0.26 |
| trained head | 19,298,688 | 0 | 0 | 0 |

**Table 11.2.** Share of the map's loss gap that the columns close: one minus the loss gap with the map and the columns over the loss gap with the map alone.

| columns | SR2-NP | SR2-NP-L8 | FF14 |
| ---: | ---: | ---: | ---: |
| 1 | 2.5% | 2.1% | 7.7% |
| 4 | 3.9% | 3.6% | 8.9% |
| 16 | 10.7% | 9.7% | 17.3% |
| 64 | 32.7% | 31.0% | 35.7% |
| 128 | 55.8% | 54.0% | 56.7% |

**Table 11.3.** Share reproduced (§11.2).

| form | SR2-NP | SR2-NP-L8 | FF14 |
| --- | ---: | ---: | ---: |
| map | 0.858 | 0.855 | 0.903 |
| map and gain | 0.873 | 0.872 | 0.922 |
| map and 16 columns | 0.885 | 0.883 | 0.936 |
| map and 128 columns | 0.947 | 0.946 | 0.971 |
| 16 columns alone | 0.712 | 0.712 | 0.835 |
| 128 columns alone | 0.914 | 0.914 | 0.956 |

![Figure 11.1](../../figures/analytic_tables/at_head_forms.png)

*Figure 11.1. The loss with each fitted head minus the trained head's, against the number of trained columns, for the three models. Blue: the frozen table with its map and the columns; green: the same with a gain per type; amber: the columns alone, with no table (the points for 1, 4 and 16 columns lie above the panel and are given in it).*

- **The map over the frozen table costs about a nat in every model:** 0.96, 1.02 and 1.12 nats, though it reproduces 0.86 to 0.90 of the head in the metric of §11.2. In that metric part 5's 0.4 becomes 0.86, because most of what the spectral rows miss lies in directions the states seldom take; what is left still costs a nat.
- **The gain does not lower the loss of either conservative model.** It adds 1.5 to 2 points to the share reproduced and 0.029 and 0.047 nats to the loss of SR2-NP and SR2-NP-L8, within about one standard error; for FF14 it lowers the loss by 0.020. With columns added it does the same: every form with the gain lies above the same form without it in the conservative models.
- **The columns help in proportion to their number.** One column closes 2.5% of SR2-NP's gap, 16 close 10.7% (0.10 nats), 64 close a third and 128 a little over half. To close half, a column arm would train about 6.6M numbers, a third of the head the tables replace.
- **The frozen table is worth about a hundred trained columns.** The map alone, 147,456 numbers, loses as much as about 105 columns with no table in the two conservative models (5.3M numbers) and about 92 in FF14.
- **The two conservative models agree.** SR2-NP-L8's loss gaps are a little larger than SR2-NP's, form by form (by 0.02 to 0.17 nats), and the shares of the map's gap that the columns close differ by 2 points or less.

## 11.5 The fitted gain

The overall scale of the gain is shared with the map: multiplying every gain by a number and dividing the map by it leaves the head unchanged. Only the gains' ratios carry information.

| frequency fifth | SR2-NP | SR2-NP-L8 | FF14 |
| --- | ---: | ---: | ---: |
| rarest | 0.31 | 0.29 | 0.46 |
| second | 0.33 | 0.31 | 0.41 |
| third | 0.37 | 0.35 | 0.39 |
| fourth | 0.46 | 0.43 | 0.38 |
| most frequent | 0.61 | 0.58 | 0.46 |
| the 1,000 most frequent types | 0.85 | 0.83 | 0.71 |

The table gives the median fitted gain in each fifth of the types by training frequency.

- **In the conservative models the gain doubles from the rarest fifth to the most frequent and rises further among the most frequent types.** Its correlation with the log frequency is 0.26 and 0.27 over all types and 0.67 and 0.70 inside the most frequent fifth. In FF14 it is flat over the fifths (correlation $-0.10$) and rises only among the most frequent types (0.61 inside that fifth).
- **It is not the output bias again.** Its correlation with SR2-NP's output bias is 0.18, with SR2-NP-L8's 0.19.
- **The rows' lengths point the same way.** The spectral table's rows shorten from the rarest fifth to the most frequent (median length 0.89 to 0.77). SR2-NP's trained rows lengthen a little (4.06 to 4.26) and FF14's shorten (1.21 to 0.83). So in a conservative model the head wants the frequent types' rows longer than the table makes them, relative to the rare types', and in FF14 it does not.
- **Spread.** Half of SR2-NP's gains lie between 0.31 and 0.58 and nine in ten between 0.17 and 0.85; 9 types in 50,257 have a negative gain, and the largest is 4.4.

The pattern is the one the confirmed call TG4 predicts for the arm, the most frequent fifth's median above the rarest fifth's. These are gains fitted to SR2-NP's trained head, not the arm's; TG4 is scored on the arm.

## 11.6 What the reading says, and the reading it cannot replace

- **On this reading the gain does not reach the missing part of the head.** A head with the gain, fitted to the trained head, does no better on the loss than the map alone. SR2-NP-AT-G differs from the reading in that its body trains with the gain from the start, and the body may use the gain where an imitation cannot. Its calls TG1 to TG4 stand as confirmed, and the arm is their test; the reading makes TG1 and TG2 look less likely than called.
- **There is no cheap trained addition.** What the map leaves is spread over many directions. In both conservative models the largest direction of the remainder holds 2.1% and 2.2% of its cost, 16 directions hold 19%, and 128 hold 62%. A few columns cannot reach it; 128 columns reach about half of it, at a cost of 6.5M trained numbers.
- **The frozen table does most of the work a trained head does with few numbers.** It stands in for about a hundred columns trained from nothing, at 3% of their numbers.

**The reading it cannot replace.** The fits imitate a head that was trained with its own body, and SR2-NP-AT shows how far that is from an arm: with its body trained against the frozen table, it trails SR2-NP by 0.108 nats at step 8,500 (part 7, §7.7), while SR2-NP with the map's fitted head loses 0.96. A reading closer to an arm would start from SR2-NP-AT's best checkpoint once it is local: hold the body fixed, keep the arm's map, and fit each addition (the gain, or $r$ columns) by cross-entropy on the arm's own final states. That would size each addition against a body trained with the frozen table, and would still be a lower bound on what training them together gives. It has not been run.

## 11.7 Trained columns in a conservative model and in a transformer

**The conjecture.** The author's conjecture (2026-12-26): trained columns beside the frozen table, $r$ new logit directions read from the state through trained directions, would suit SemSimula models much better than transformers. The output bias is the special case of one column with a constant weight, and SR2-NP has one, which FF14 lacks.

**What this reading shows.** It measures one side of the conjecture: how much of each family's trained head $r$ columns can reproduce beside the map. On that side it finds no advantage for the conservative models (Table 11.2). From 64 columns on, the three models agree within 5 points. At 1 to 16 columns the columns close more of FF14's gap, 7.7% to 17.3% against 2.5% to 10.7% for SR2-NP, because FF14's remainder after the map has one strong direction, holding 13% of its cost against 2% in the conservative models, and one column takes it. What that direction is was not read; it may be the frequency prior that FF14, with no output bias, carries in its head (part 8), which every fit here hands to a free bias at the mean state but not along the states' spread. The two conservative models agree within 2 points at every $r$, so the difference is the family's, not the depth's.

**What it cannot show.** The conjecture is about a model trained with the columns, whose body would learn to use them. In a conservative model the state that reaches the head is the end of a flow in a learned potential, and trained columns would give that flow $r$ directions of its own along which to move the logits. Whether the flow would use them more than a transformer's residual stream uses its own is a question for trained arms: a pair with and without columns in each family. The conjecture is untested; this reading gives it no support.

## 11.8 Caveats

- **The fits imitate a head that was trained with its own body.** A body trained together with a restricted head adapts to it. SR2-NP-AT shows by how much: at step 4,000 it trails SR2-NP by 0.037 nats (part 7, §7.7), while SR2-NP with its head replaced by the best map over the frozen table loses about a nat. The reading ranks the forms by what they can express. It does not predict an arm.
- **Least squares is not the loss.** The fits minimise the second-order cost of §11.2 with the unigram frequencies in place of the model's distribution. A form can gain on that measure and lose on the loss, and the gain does (§11.5).
- **The alternating fits are stopped at 80 rounds.** Each round lowers the cost, so the shares reproduced with a gain are lower bounds for those forms.
- **FF14 has no output bias.** Every fitted head here takes up its change at the mean state in a free output bias (§11.2), so FF14's fitted heads have one freedom its trained head lacks. It enters every form of FF14 alike, the map's included.
- **One checkpoint per model, one seed.**
