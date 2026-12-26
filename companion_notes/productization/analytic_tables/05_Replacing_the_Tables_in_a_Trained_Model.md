# 5. Replacing the Tables in a Trained Model

Part of [the analytic-tables readings](README.md). The spectral rows are defined in [part 1](01_The_Question_and_the_Construction.md); how well they predict the trained rows is in [part 4](04_The_Trained_Tables.md).

**The question of this part.** SR2-NP was trained with its own tables. If they are replaced, with nothing retrained, how much does its loss rise: when the replacement comes from the spectral rows, when it is the trained table at a lower rank, and when only the rare types' rows are narrowed?

**What the reading can and cannot say.** The layers of SR2-NP were fitted around the rows it has. A replacement moves every token's starting position and every type's read-out direction, and the layers were never trained for that. So the loss after a replacement is an upper bound on the loss of a model trained with the replacement from the start, and usually a loose one. The reading measures how much the trained model depends on each part of its tables. It does not predict an arm.

## Contents

1. [Data and method](#51-data-and-method)
2. [The scale: floors and the tables without layers](#52-the-scale-floors-and-the-tables-without-layers)
3. [The spectral replacements](#53-the-spectral-replacements)
4. [The trained tables at a lower rank](#54-the-trained-tables-at-a-lower-rank)
5. [Narrower rows for the rare types](#55-narrower-rows-for-the-rare-types)
6. [What this part establishes](#56-what-this-part-establishes)

---

## 5.1 Data and method

**Model and targets.** SR2-NP from its best checkpoint (step 31,000), rebuilt on the CPU through the ladder notebook's own cells. The 128 validation windows of 512 tokens of the frequency-fifth readings, 65,536 targets, all of them for every variant. Each variant overwrites the input table, the head, or both, and reads the loss; the output bias, the positions and every other parameter stay as trained. Differences from the trained model are paired by window, with the standard error over the 128 windows. Code: `stage_plug` in [`debug/analytic_tables.py`](../../../notebooks/conservative_arch/scaleup/debug/analytic_tables.py).

**The spectral replacement.** The trained table $Y$ is replaced by its prediction from the spectral rows: $\hat{Y} = X A + \mathbf{1} a_0^{\top}$, with $X$ the standardised spectral rows of the same role at rank 384 and $(A, a_0)$ the least-squares map fitted on all of the 10,051 most frequent types and applied to every type (`linear_fit`). This is the model an arm with frozen spectral tables would be at the map that best reproduces the trained rows, without its layers having adapted. The fit is in-sample for the frequent types: with 385 predictors per output and 10,051 rows it is the generous choice, and the held-out figures of part 4 say how much of it is fit.

**The rank-r truncation.** The trained table keeps its frequency-weighted mean row; the rest of each row is projected on the top $r$ right singular directions of the table with each row weighted by its type's training frequency (`weighted_truncation`). This is the best table of rank $r$ for the squared error of the row a token meets.

**Narrower rare rows.** The same truncation applied to the 40,206 types outside the most frequent fifth only, with the directions taken from those rows; the frequent types' rows stay as trained.

**How close a replacement is to the trained table.** For each replacement the tables below give the share of the trained table's variance it reproduces, with each type weighted by its training frequency: $1 - \sum_x \pi_x \lVert Y_x - \hat{Y}\_x \rVert^{2} / \sum_x \pi_x \lVert Y_x - \bar{Y} \rVert^{2}$, with $\pi_x$ the frequency and $\bar{Y}$ the weighted mean row.

![Validation loss of SR2-NP with its tables replaced, nothing retrained: as trained, with narrower rows for the rare types, at lower rank, from the spectral rows, and with all rows equal](../../figures/analytic_tables/at_plug.png)

Figure 5.1. Validation loss of SR2-NP after each replacement, nothing retrained. Dashed lines: the smoothed bigram model and the unigram prior on the same targets.

## 5.2 The scale: floors and the tables without layers

| variant | loss, nats | above the trained model (standard error) |
| --- | ---: | ---: |
| as trained | 4.109 | 0 |
| every input row equal to the mean row (no token identity at the input) | 8.663 | 4.554 (0.049) |
| every head row equal to the mean row (the output bias alone) | 7.912 | 3.803 (0.057) |
| the trained tables with no layer between them | 7.538 | 3.429 (0.057) |
| smoothed bigram model, for reference | 5.543 | 1.434 |
| unigram prior, for reference | 7.620 | 3.511 |

- **Without token identity at the input the model is worse than the unigram prior** (8.663 against 7.620): the layers act on starting positions they never saw.
- **The trained tables are not a bigram model.** With no layer between them the trained input table and head score 7.538, 0.08 nats below the unigram prior. The spectral tables with no layer score 6.060 (part 3). What SR2-NP knows about the next token, including the bigram part, is in its layers; its tables are the starting positions and the read-out directions those layers use, not a statement of which type follows which.

## 5.3 The spectral replacements

| what is replaced | share of the trained table reproduced | loss | above the trained model (standard error) |
| --- | --- | ---: | ---: |
| input table, from the spectral input rows | 0.37 | 5.304 | 1.194 (0.035) |
| head, from the spectral output rows | 0.40 | 5.299 | 1.190 (0.038) |
| both | 0.37 and 0.40 | 5.794 | 1.685 (0.043) |
| input table, the most frequent fifth's rows only | 0.44 | 5.025 | 0.915 (0.026) |
| head, the most frequent fifth's rows only | 0.48 | 5.050 | 0.941 (0.031) |
| both, the most frequent fifth's rows only | 0.44 and 0.48 | 5.563 | 1.454 (0.035) |
| both, with the map fitted on all types | 0.19 and 0.28 | 6.292 | 2.183 (0.040) |

- **The trained layers do not survive the swap.** With both tables replaced the loss is 5.794, 1.685 nats above the trained model and 0.251 above the bigram model: the model with spectral tables and its old layers does worse than counting pairs. A model that is to use closed-form tables has to be trained with them.
- **Each table alone costs the same, and three quarters of the input table's work is kept.** Replacing the input table alone or the head alone costs 1.19 nats. Between the trained model and the floors of §5.2, the spectral input rows keep 74% of what the input table gives the model, and the spectral output rows 69% of what the head gives.
- **The frequent rows carry the cost.** Replacing only the most frequent fifth's rows costs 1.454 of the 1.685 nats.
- **The map matters.** Fitted on all types, where the rare types' long spectral rows take the fit, the replacement reproduces less of the table a token meets and costs 2.183 nats.

**Shrunk maps do worse in the model.** These variants were added after the readings of part 4 were seen; they are not part of the expectations. The ridge maps of part 4, at the strengths the held-out types chose, shrink every predicted row towards the mean row:

| what is replaced | share of the trained table reproduced | loss | above the trained model (standard error) |
| --- | --- | ---: | ---: |
| both, ridge map | 0.42 and 0.32 | 6.531 | 2.422 (0.041) |
| both, ridge map from unit-length spectral rows | 0.40 and 0.35 | 6.301 | 2.192 (0.040) |
| input table, ridge map from unit-length rows | 0.40 | 5.582 | 1.472 (0.030) |
| head, ridge map from unit-length rows | 0.35 | 5.749 | 1.639 (0.036) |

The loss is 0.3 to 0.7 nats worse than with the least-squares map. For the input table that is so although the ridge map predicts held-out rows better (0.376 against 0.296 for the 1,000 most frequent types) and reproduces more of the table a token meets (0.40 against 0.37). A reading, not a measurement: a shrunk row has the right direction and too little length, and the trained layers depend on the length. The held-out $R^2$ of part 4 and the loss after a replacement measure different things, and neither is the loss of a trained arm.

## 5.4 The trained tables at a lower rank

| rank | what is truncated | share of the trained table reproduced | loss | above the trained model (standard error) |
| ---: | --- | --- | ---: | ---: |
| 288 | both | 0.91 and 0.94 | 4.605 | 0.495 (0.023) |
| 192 | input table | 0.79 | 4.469 | 0.360 (0.026) |
| 192 | head | 0.83 | 4.948 | 0.839 (0.027) |
| 192 | both | 0.79 and 0.83 | 5.206 | 1.097 (0.046) |
| 96 | input table | 0.59 | 5.127 | 1.017 (0.048) |
| 96 | head | 0.67 | 5.550 | 1.441 (0.045) |
| 96 | both | 0.59 and 0.67 | 5.936 | 1.827 (0.061) |
| 48 | both | 0.44 and 0.53 | 6.566 | 2.456 (0.065) |

- **The trained model uses nearly the whole width of both tables.** Removing the last quarter of the directions, which hold 9% and 6% of the frequency-weighted variance, costs 0.495 nats. At half the width the cost is 1.097 nats, fifty times the 0.02 nats that tying costs on these windows. The spread of the spectrum over all 384 directions (part 4, §4.2) is used, not idle.
- **The head is the more sensitive table.** At rank 192 the head alone costs 0.839 nats and the input table alone 0.360, although the truncated head reproduces more of its table.
- **A spectral replacement harms less than a truncation that reproduces more.** The spectral replacement of both tables reproduces 0.37 and 0.40 of them and costs 1.685 nats. Rank 96 reproduces 0.59 and 0.67 and costs 1.827; rank 48 reproduces 0.44 and 0.53 and costs 2.456. For the head alone the spectral rows (0.40, 1.190 nats) do better than rank 96 (0.67, 1.441 nats). The part of the trained rows that the closed form reproduces is worth more to the model than its share of the variance says: it is the part tied to what follows and precedes each type.

## 5.5 Narrower rows for the rare types

The rows of the 40,206 types outside the most frequent fifth, 10.8% of the tokens, projected on fewer directions; the frequent types' rows as trained. The last two columns give the loss on the targets of the most frequent fifth (89.2% of the targets) and on the others.

| directions kept | which table | loss | above the trained model (standard error) | loss on the frequent fifth's targets | loss on the rarer fifths' targets |
| ---: | --- | ---: | ---: | ---: | ---: |
| all (as trained) | | 4.109 | 0 | 3.611 | 8.217 |
| 192 | both | 4.364 | 0.255 (0.010) | 3.608 | 10.598 |
| 96 | input table | 4.224 | 0.115 (0.005) | 3.692 | 8.614 |
| 96 | head | 4.441 | 0.332 (0.013) | 3.575 | 11.574 |
| 96 | both | 4.528 | 0.418 (0.016) | 3.658 | 11.699 |
| 48 | both | 4.637 | 0.528 (0.021) | 3.717 | 12.228 |

- **The cost is on the rare types themselves.** With 96 directions in both tables the loss on the frequent fifth's targets moves from 3.611 to 3.658, and the loss on the rarer fifths' targets from 8.217 to 11.699. The model stops predicting the rare types; it goes on predicting the frequent ones.
- **It is the head rows that cost.** Narrowing the rare types' head rows alone costs 0.332 nats and their input rows alone 0.115. A rare type's head row is trained at every step, its input row only when the type occurs ([Embedding_Head_Alignment_Test.md](../Embedding_Head_Alignment_Test.md), §7), and the reading agrees: the model depends on the rare head rows across the whole width, and much less on the rare input rows.
- **The reading does not say a narrower table could not be trained.** The directions here are the best 96 for rows that were trained free to use 384. A table trained at width 96 for the rare types would place them within the 96. What the reading rules out is cutting the width of a trained model's rare rows after the fact.

## 5.6 What this part establishes

- Swapped into the trained model, the closed-form tables leave it worse than a bigram count (5.794 against 5.543). The reading says the layers and the tables of a trained model belong together. It says nothing against a model trained with the closed-form tables.
- The trained SR2-NP uses the full width of both tables: no rank below 384 is free, and none below about 288 is cheap.
- The rare types' rows cannot be narrowed after training at the tie's price. The head rows are the reason.
- At equal or smaller share of the table reproduced, the spectral replacement harms less than a truncation. The closed form reproduces the useful part of the trained rows first.
