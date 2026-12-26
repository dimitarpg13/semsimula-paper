# 4. The Trained Tables: Their Spectrum, and How Well the Spectral Rows Predict Them

Part of [the analytic-tables readings](README.md). The construction is in [part 1](01_The_Question_and_the_Construction.md).

**The questions of this part.** Are the trained tables of low rank, so that a narrower table would hold them? And do the spectral rows span the trained rows: is a trained row, up to one linear map shared by all types, a function of the closed-form row?

Both readings use the tables alone. No model is run.

## Contents

1. [The models](#41-the-models)
2. [The spectrum of the trained tables](#42-the-spectrum-of-the-trained-tables)
3. [Predicting trained rows from spectral rows](#43-predicting-trained-rows-from-spectral-rows)
4. [The other models](#44-the-other-models)
5. [What this part establishes](#45-what-this-part-establishes)

---

## 4.1 The models

Six trained models, each from its best checkpoint. All have width 384, an input table and a separate head.

| model | what it is | training tokens |
| --- | --- | --- |
| SR2-NP | two-layer conservative model without the pair force | 0.5B |
| SR2-NP-L8 | the same at eight layers | 0.5B |
| SR2-NP-L8-2B | SR2-NP-L8 trained on 2B tokens | 2B |
| SR2-NP-L8-4B | SR2-NP-L8 trained on 4B tokens | 4B |
| FF14 | the GPT-2 with SR2-NP-L8's width, depth and parameter count; it has no output bias | 0.5B |
| FF14-4B | FF14 trained on 4B tokens | 4B |

SR2-NP is the model of the tied-embedding arms and the one a first arm would twin, so it is the main target. Frequencies, fifths and bands are those of the runs' own table of training surprisals (`run_frequencies` in [`debug/analytic_tables.py`](../../../notebooks/conservative_arch/scaleup/debug/analytic_tables.py)).

## 4.2 The spectrum of the trained tables

**Data and method.** For a table $X$ of 50,257 rows, subtract the mean row and take the singular values $\sigma_i$ of the result. The share of the rows' variance held by the first $r$ directions is $\sum_{i \le r} \sigma_i^{2} / \sum_i \sigma_i^{2}$. The **participation ratio** is $\left(\sum_i \sigma_i^{2}\right)^{2} / \sum_i \sigma_i^{4}$: it equals $n$ when $n$ directions hold equal variance and nothing else does, so it reads as an effective number of directions. Two versions are computed: every type counted once, and every row weighted by its type's training frequency (mean row weighted likewise), which is the spectrum as the tokens of a text meet it. Code: `spectrum`.

![Cumulative share of the rows' variance against the number of directions kept, for the input table and the head of six trained models, with types counted once and weighted by frequency](../../figures/analytic_tables/at_spectrum.png)

Figure 4.1. Share of the rows' variance held by the first directions, for each model's input table (left) and head (right). Top: every type counted once. Bottom: types weighted by training frequency. Colour gives the model family, the line style the training tokens.

Every type counted once:

| model | table | participation ratio | directions for 90% | directions for 99% | share in 96 directions | share in 192 directions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SR2-NP | input | 231 | 310 | 376 | 47% | 70% |
| SR2-NP-L8, 0.5B | input | 234 | 300 | 373 | 48% | 71% |
| SR2-NP-L8, 2B | input | 232 | 302 | 374 | 46% | 70% |
| SR2-NP-L8, 4B | input | 222 | 305 | 374 | 46% | 70% |
| FF14, 0.5B | input | 164 | 214 | 360 | 67% | 88% |
| FF14, 4B | input | 249 | 287 | 371 | 49% | 75% |
| SR2-NP | head | 17 | 302 | 370 | 51% | 71% |
| SR2-NP-L8, 0.5B | head | 13 | 296 | 370 | 53% | 73% |
| SR2-NP-L8, 2B | head | 1 | 120 | 339 | 89% | 94% |
| SR2-NP-L8, 4B | head | 1 | 6 | 314 | 93% | 96% |
| FF14, 0.5B | head | 5 | 239 | 356 | 74% | 85% |
| FF14, 4B | head | 1 | 2 | 290 | 95% | 97% |

**The readings.**

- **The input tables fill the width.** In every conservative model the input table's participation ratio is 222 to 234 of 384, and 90% of the variance needs about 300 directions. More training does not change it: the figures at 0.5B, 2B and 4B agree within a few directions. Weighted by frequency the participation ratio is lower (140 for SR2-NP, 50 at 4B) because the few most frequent types have the longest rows, but 90% still needs 256 to 277 directions.
- **The heads have one large direction, and it grows with training.** At 0.5B the conservative heads' largest direction holds 24% and 27% of the variance; at 2B it holds 82% and at 4B 90%. Past it the head is as spread out as the input table: 99% of the variance needs 314 to 370 directions.
- **In the conservative model that direction is not the frequency.** Its coordinate has correlation $-0.02$ and $-0.00$ with the training surprisal at 2B and 4B, and the row's length follows its absolute value (correlation 0.99 at 4B). The types at one end are capitalised words without a leading space, of the kind that open a line ("Considering", "Sadly", "Nonetheless"). In FF14, which has no output bias, the largest direction of the head holds 41% of the variance at 0.5B and 87% at 4B, and it is the frequency: its correlation with the surprisal is 0.69 and 0.76. The transformer spends the head's main direction on the prior that the conservative models' output bias carries in closed form (part 1, §1.4).
- **Variance is not information.** A row that stayed near its random initialisation spreads evenly over every direction and raises these counts without carrying anything. The rare types' input rows are of that kind ([Embedding_Head_Alignment_Test.md](../Embedding_Head_Alignment_Test.md), §7), and they are four fifths of the rows. So the spectrum cannot say whether a narrower table would cost perplexity. [Part 5](05_Replacing_the_Tables_in_a_Trained_Model.md) reads that on the model.

## 4.3 Predicting trained rows from spectral rows

**The question, precisely.** A model with frozen spectral tables would be free to apply one linear map to them (part 1, §1.7). So the spectral rows can stand in for the trained rows to the extent that a trained row is a linear function of its type's spectral row, the same function for every type.

**Data and method.**

- **Target.** A trained table $Y$ (50,257 rows of 384), with its mean row over all types subtracted.
- **Source.** A table $X$ with one row per type: the spectral input rows or output rows at rank 384, another trained table, or a control.
- **The fit.** A linear map with an intercept from the source row to the target row, fitted on a set of types. The predictors are standardised on the fitted types. Two fits are computed: **least squares**, as the expectations of [part 2](02_Expectations.md) specify, and **ridge**, which adds a penalty $\lambda n \lVert A \rVert^{2}$ on the map $A$ for $n$ fitted types. Seven strengths $\lambda$ from 0 to 1 are computed from one singular value decomposition of the predictors, and the strength reported is the one with the highest held-out $R^2$ over the fitted types, one choice per source and target. The ridge was added after the least-squares readings were seen: least squares is unstable for the 100 most frequent types, where a few rows of very large norm take the fit.
- **Held-out types.** The types are split into five folds with a fixed seed. Each fold's rows are predicted by a map fitted without them.
- **Which types are fitted.** The 10,051 most frequent types (the most frequent fifth, 89% of the tokens) in the tables below; a fit on all types is used for the rest of the vocabulary.
- **The measure.** $R^2 = 1 - \sum \lVert y - \hat{y} \rVert^{2} / \sum \lVert y \rVert^{2}$, summed over the held-out rows of a frequency band: the share of the band's row variance that the source predicts.
- **Yardsticks.** The same fit from another trained model's table of the same role (how much of a trained table a second training reproduces), from the model's own other table, and from the spectral rows shuffled over the types (which must give zero).

Code: `cv_r2`, `stage_tables`.

![Held-out share of row variance predicted for SR2-NP's input table and head, by frequency band, from the spectral rows, from another trained model and from the model's own other table](../../figures/analytic_tables/at_row_prediction.png)

Figure 4.2. Share of the variance of SR2-NP's trained rows predicted on held-out types, ridge fit, for three frequency bands. Left: the input table. Right: the head.

**SR2-NP's input table.** Held-out $R^2$, ridge fit by band, then the 1,000 most frequent types pooled, ridge and least squares:

| source | 100 most frequent | ranks 100 to 1,000 | ranks 1,000 to 10,051 | 1,000 most frequent, ridge | 1,000 most frequent, least squares |
| --- | ---: | ---: | ---: | ---: | ---: |
| spectral input rows | 0.31 | 0.38 | 0.33 | 0.376 | 0.296 |
| spectral input rows, scaled to unit length | 0.30 | 0.40 | 0.33 | 0.395 | 0.377 |
| spectral input and output rows together | 0.36 | 0.43 | 0.36 | 0.426 | 0.340 |
| spectral input rows at rank 768 | 0.33 | 0.38 | 0.36 | 0.374 | 0.198 |
| spectral input rows, in-between weighting | 0.00 | 0.35 | 0.35 | 0.312 | 0.088 |
| spectral input rows, uniform weighting | 0.20 | 0.34 | 0.32 | 0.324 | 0.275 |
| spectral output rows (the other role) | 0.16 | 0.25 | 0.21 | 0.245 | 0.237 |
| SR2-NP-L8's input table (yardstick) | 0.53 | 0.53 | 0.46 | 0.528 | 0.537 |
| FF14's input table | 0.28 | 0.36 | 0.33 | 0.353 | 0.353 |
| SR2-NP's own head | 0.28 | 0.39 | 0.36 | 0.380 | 0.384 |
| spectral rows shuffled over the types | 0.02 | 0.02 | 0.00 | 0.019 | −0.018 |

**SR2-NP's head.**

| source | 100 most frequent | ranks 100 to 1,000 | ranks 1,000 to 10,051 | 1,000 most frequent, ridge | 1,000 most frequent, least squares |
| --- | ---: | ---: | ---: | ---: | ---: |
| spectral output rows | 0.33 | 0.35 | 0.25 | 0.351 | 0.361 |
| spectral output rows, scaled to unit length | 0.35 | 0.35 | 0.25 | 0.352 | 0.359 |
| spectral input and output rows together | 0.32 | 0.37 | 0.28 | 0.367 | 0.295 |
| spectral output rows at rank 768 | 0.34 | 0.39 | 0.27 | 0.386 | 0.383 |
| spectral output rows, in-between weighting | 0.39 | 0.38 | 0.28 | 0.386 | 0.366 |
| spectral output rows, uniform weighting | 0.33 | 0.36 | 0.29 | 0.353 | 0.349 |
| spectral input rows (the other role) | 0.13 | 0.21 | 0.16 | 0.200 | 0.086 |
| SR2-NP-L8's head (yardstick) | 0.58 | 0.50 | 0.39 | 0.511 | 0.512 |
| FF14's head | 0.55 | 0.47 | 0.33 | 0.480 | 0.478 |
| SR2-NP's own input table | 0.28 | 0.36 | 0.29 | 0.349 | 0.347 |
| spectral rows shuffled over the types | −0.01 | 0.00 | 0.00 | −0.004 | −0.045 |

**The readings.**

- **The spectral rows predict a third to two fifths of a trained row.** For the 1,000 most frequent types (66% of the tokens) the spectral input rows predict 0.376 of the variance of SR2-NP's input rows, and the spectral output rows 0.351 of its head rows. Scaling the rows to unit length, or giving the map both spectral tables, raises the input figure to 0.395 and 0.426.
- **A second training reproduces only half.** SR2-NP-L8, the same model at eight layers trained on the same tokens, predicts 0.528 of SR2-NP's input rows and 0.511 of its head rows. Half of a trained table's row variance is therefore not shared even between sibling models, up to a linear map. Against that yardstick the closed-form rows reach 71% for the input table (81% with both spectral tables) and 69% for the head.
- **For the input table the closed form is as close as a trained transformer.** FF14's input table predicts 0.353 of SR2-NP's input rows, the spectral input rows 0.376. For the head the transformer's is closer (0.480 against 0.351).
- **The two roles are the right way round.** The spectral input rows predict the trained input table better than the spectral output rows do (0.376 against 0.245), and the spectral output rows predict the head better than the input rows do (0.351 against 0.200). The same order holds over all of the most frequent fifth, by least squares (0.328 against 0.210, and 0.255 against 0.150).
- **The closed-form input row is as informative about the trained input row as the model's own head is.** SR2-NP's head predicts 0.380 of its input rows; the spectral input rows 0.376.
- **Wider spectral tables do not help.** Rank 768 predicts the trained input rows no better than rank 384 (0.374 against 0.376), and the head a little better (0.386 against 0.351).
- **The weighting matters less here than for the loss.** For the head the three weightings are within 0.035 of each other. For the input table the frequency weighting is the best and the in-between one fails on the 100 most frequent types.
- **The rest of the vocabulary.** For the 40,206 rarer types, with the map fitted on all types, the spectral input rows predict 0.23 of the trained input rows (SR2-NP-L8's table: 0.37) and the spectral output rows 0.26 of the head rows (SR2-NP-L8's head: 0.38).

## 4.4 The other models

The same readings for every model: the 1,000 most frequent types, ridge fit on the most frequent fifth, held-out types. The yardstick is the best other trained table of the same role.

| target model | input rows from spectral input rows | input rows from both spectral tables | input rows from the best other model | head rows from spectral output rows | head rows from both spectral tables | head rows from the best other model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SR2-NP | 0.38 | 0.43 | 0.53 (SR2-NP-L8) | 0.35 | 0.37 | 0.51 (SR2-NP-L8) |
| SR2-NP-L8, 0.5B | 0.38 | 0.44 | 0.56 (SR2-NP) | 0.35 | 0.36 | 0.51 (SR2-NP) |
| SR2-NP-L8, 2B | 0.38 | 0.44 | 0.88 (the 4B model) | 0.41 | 0.42 | 0.85 (the 4B model) |
| SR2-NP-L8, 4B | 0.38 | 0.45 | 0.89 (the 2B model) | 0.32 | 0.27 | 0.81 (the 2B model) |
| FF14, 0.5B | 0.38 | 0.43 | 0.51 (SR2-NP-L8) | 0.70 | 0.72 | 0.80 (FF14, 4B) |
| FF14, 4B | 0.28 | 0.33 | 0.39 (SR2-NP-L8, 4B) | 0.83 | 0.85 | 0.91 (FF14) |

- **The input table's figure does not depend on the model or on the training tokens.** The spectral input rows predict 0.38 of the frequent input rows of every conservative model, at 0.5B, 2B and 4B, and of FF14 at 0.5B. More training does not bring the trained input rows closer to the closed form, nor further from it.
- **The 2B and 4B models are not independent.** Their tables predict each other at 0.81 to 0.89 because the 4B run continues the 2B run. Between them and the 0.5B models the figure is the sibling value, about 0.5.
- **FF14's head is the frequency direction.** Its head is predicted at 0.63 to 0.91 by every source, the spectral input rows included (0.63 and 0.81), because most of its row variance is the frequency direction of §4.2, which every source carries. The figure says nothing about the rest of that head.

## 4.5 What this part establishes

- The trained input tables are not of low rank by their spectrum, at any training length, and the heads are not either once their one large direction is set aside. The spectrum cannot tell information from untrained spread, so it does not settle whether narrower tables would cost perplexity.
- The closed-form rows carry a real part of the trained rows of the frequent types, with the two roles the right way round: about 0.38 of the input rows and 0.35 of the head rows, where a sibling model's tables carry about 0.5.
- The reading is of rows, not of the loss. A row predicted to 0.4 of its variance is 0.6 wrong, and the model was trained on the row as it is. [Part 5](05_Replacing_the_Tables_in_a_Trained_Model.md) puts the predicted rows into the trained model.
