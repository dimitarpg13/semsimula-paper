# 3. The Zero-Layer Model: How Much the Closed-Form Tables Carry

Part of [the analytic-tables readings](README.md). The construction is in [part 1](01_The_Question_and_the_Construction.md).

**The question of this part.** With no layer between them, how much of the next-token loss do the spectral tables remove, against the unigram prior the models start from and against the exact bigram model the tables approximate?

## 3.1 The bigram model

**Data and method.** The counts of part 1, §1.5. The loss of the smoothed bigram model is read on two sets: the 10,000,000 held-out pairs at the end of the counted file, and the 65,536 validation targets (128 windows of 512, each target with its preceding token). The weight $\kappa_x$ of the prior is compared over eleven settings on the held-out pairs: six multiples of the number $T_x$ of distinct followers, and five constants. Code: `stage_bigram` in [`debug/analytic_tables.py`](../../../notebooks/conservative_arch/scaleup/debug/analytic_tables.py).

| weight of the prior | held-out loss | validation loss |
| --- | ---: | ---: |
| one eighth of the distinct followers | 5.533 | 5.583 |
| one quarter | 5.516 | 5.566 |
| one half | 5.502 | 5.552 |
| **the distinct followers (Witten–Bell)** | **5.493** | **5.543** |
| twice | 5.495 | 5.545 |
| four times | 5.515 | 5.565 |
| constant 1 | 5.679 | 5.729 |
| constant 10 | 5.613 | 5.663 |
| constant 100 | 5.550 | 5.600 |
| constant 1,000 | 5.510 | 5.560 |
| constant 10,000 | 5.574 | 5.625 |

The held-out pairs choose Witten–Bell smoothing as it stands, the setting with no fitted number. Of the held-out pairs 2.9% were never seen in the counted tokens, and the same share of the validation pairs.

**The reading.** On the validation targets:

| model | loss, nats | perplexity | gain over the unigram prior |
| --- | ---: | ---: | ---: |
| unigram prior | 7.620 | 2,038 | 0 |
| smoothed bigram model | 5.543 | 255.5 | 2.076 |
| SR2-NP as trained (two layers, 0.5B tokens) | 4.109 | 60.9 | 3.511 |

The unigram prior's loss equals the one the frequency-fifth readings give for the runs' own frequency table (7.620, [Stage3b_SR2_NP_Tied_Embeddings.md](../Stage3b_SR2_NP_Tied_Embeddings.md), §5), which checks the counts. SR2-NP's loss is the one of that note on the same windows.

Knowing the previous token alone removes 2.076 nats of the unigram prior's 7.620. That is 59% of everything SR2-NP gains over the prior with its two layers and its context channels.

## 3.2 The spectral tables with no layer

**Data and method.** For each of the three weightings and each rank $r$ in 48, 96, 192, 384 and 768, the zero-layer model of part 1, §1.6: logits $\log p(y) + g_y + e_x \cdot w_y$ from the first $r$ columns of the tables. Its loss is read on the 65,536 validation targets and on 2,000,000 of the held-out pairs (drawn once, fixed seed). The share of the bigram model's gain is the model's gain divided by 2.076. Standard errors are over the 128 windows, on the paired difference from the bigram model. Code: `stage_zero`, `zero_layer_loss`.

![Zero-layer loss of the spectral tables against rank, for three weightings, with the unigram prior, the bigram model and SR2-NP as reference lines](../../figures/analytic_tables/at_zero_layer.png)

Figure 3.1. Validation loss of the zero-layer model built from the spectral tables, against the tables' width, for the three weightings. Grey lines: the unigram prior, the exact smoothed bigram model the tables approximate, and SR2-NP as trained.

| weighting | rank | validation loss | share of the bigram model's gain | above the bigram model (standard error) |
| --- | ---: | ---: | ---: | ---: |
| uniform | 48 | 7.222 | 19% | 1.679 (0.037) |
| uniform | 96 | 6.908 | 34% | 1.365 (0.028) |
| uniform | 192 | 6.663 | 46% | 1.120 (0.027) |
| uniform | 384 | 6.484 | 55% | 0.941 (0.026) |
| uniform | 768 | 6.328 | 62% | 0.784 (0.024) |
| in between | 48 | 6.520 | 53% | 0.977 (0.036) |
| in between | 96 | 6.331 | 62% | 0.788 (0.031) |
| in between | 192 | 6.195 | 69% | 0.652 (0.029) |
| in between | 384 | 6.085 | 74% | 0.542 (0.027) |
| in between | 768 | 5.979 | 79% | 0.436 (0.022) |
| frequency | 48 | 6.420 | 58% | 0.877 (0.044) |
| frequency | 96 | 6.289 | 64% | 0.746 (0.043) |
| frequency | 192 | 6.170 | 70% | 0.627 (0.038) |
| **frequency** | **384** | **6.060** | **75%** | **0.517 (0.032)** |
| frequency | 768 | 5.957 | 80% | 0.414 (0.025) |

**The readings.**

- **At the models' width the closed-form tables carry three quarters of the bigram model.** With frequency weights and 384 columns the zero-layer loss is 6.060: 1.559 nats below the unigram prior, 75% of the bigram model's gain, and 44% of SR2-NP's whole gain over the prior.
- **The weighting matters at small ranks and less at large ones.** Uniform weights spend the columns on the many pairs of rare types and reach 55% at rank 384. Frequency weights reach more than that, 58%, with 48 columns. The in-between weighting is within 0.025 nats of the frequency weighting at rank 384. On the held-out pairs the order is the same (6.009, 6.042 and 6.439 at rank 384), so by the rule of part 2 the frequency weighting is the one the other readings use.
- **Width buys little beyond the first columns.** Each doubling of the rank removes 0.10 to 0.13 nats with frequency weights, from 48 to 768. Doubling the models' width to 768 would raise the share from 75% to 80%.
- **A quarter of the bigram information does not fit.** The rank-384 tables stay 0.517 nats above the exact bigram model, although the factorisation captures 95.8% of the weighted sum of squares of the logit matrix. The remaining 4.2% of the sum of squares is a quarter of the gain: what a product of two 384-wide vectors leaves out is small in the squared error and large in the loss.

**Limits.**

- The factorisation minimises a weighted sum of squares, not the loss. A zero-layer model of width 384 trained on the loss would do at least as well; it was not trained here.
- The decomposition is approximate towards its last columns. The residual $\lVert M v_i - \sigma_i u_i \rVert / \sigma_i$ of the frequency-weighted factorisation is $7 \times 10^{-8}$ at the 48th singular vector, $5 \times 10^{-4}$ at the 192nd, 0.012 at the 384th and 0.12 at the 768th. Its subspace at rank 384 is accurate; at rank 768 an exact decomposition could only do better. The other two weightings have flatter spectra and larger residuals at the 384th vector (0.043 in between, 0.087 uniform), so their losses are upper bounds too. The bound is tight: the uniform weighting recomputed with twelve power iterations, residual 0.005 at the 384th vector, gives 6.483 at rank 384 against 6.484, so its distance from the frequency weighting does not come from the approximation.
- The trained models are not zero-layer models. What this part shows is how much next-token information the closed form puts into the tables before any layer acts, not how a model would use it.
