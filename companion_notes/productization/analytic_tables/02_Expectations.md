# 2. Expectations Stated Before the Readings

Part of [the analytic-tables readings](README.md). Written on 2026-12-26, before the bigram counts were taken and before any reading was computed. These are the note writer's expectations with their probabilities. They are not calls confirmed by the author, and no decision is bound to them: the author decides whether a GPU arm follows.

The terms are defined in [part 1](01_The_Question_and_the_Construction.md). In brief: the **spectral tables** are the closed-form input and output tables built from next-token counts; the **zero-layer model** scores the next token from the current token's input row, the output table and the output bias, with no layer in between; the **gain** of a zero-layer model is the unigram prior's loss minus its loss, in nats, on the validation targets.

## 2.1 The expectations

| label | expectation | probability |
| --- | --- | --- |
| AT1 | At rank 384 with frequency weights, the spectral zero-layer model recovers at least 60% of the exact smoothed bigram model's gain. | 0.50 |
| AT2 | At rank 384, frequency weights give a lower zero-layer loss than uniform weights. | 0.85 |
| AT3 | For the 1,000 most frequent types, the spectral input rows predict SR2-NP's trained input rows, on held-out types, with at least half of the yardstick's R². The yardstick is another trained model's input rows (SR2-NP-L8's) predicting the same rows the same way. | 0.50 |
| AT4 | Over the 10,051 most frequent types, the spectral input factors predict the trained input table better than the spectral output factors do, and the spectral output factors predict the trained head better than the input factors do. Both must hold. | 0.70 |
| AT5 | With both trained tables replaced by their spectral predictions and nothing retrained, SR2-NP's loss is above the exact smoothed bigram model's loss. | 0.65 |
| AT6 | Truncating both trained tables of SR2-NP to rank 192 raises its loss by more than 0.02 nats, the measured cost of tying on these windows. | 0.70 |
| AT7 | Projecting the rows of the four rarer frequency fifths on 96 directions, in both tables, and keeping the most frequent fifth at full width, raises SR2-NP's loss by less than 0.02 nats. | 0.50 |

## 2.2 Choices fixed in advance

- **Which weighting is "the best".** Three weightings of the factorisation are computed (part 1, §1.5). Where a reading uses one weighting only, it uses the one with the lowest zero-layer loss at rank 384 on the held-out slice of the training pool, not on the validation tokens.
- **Smoothing.** The bigram model's smoothing is chosen on the same held-out slice of the training pool.
- **Validation targets.** The 128 windows of 512 validation tokens that the frequency-fifth readings use ([`debug/frequency_quintile_loss.py`](../../../notebooks/conservative_arch/scaleup/debug/frequency_quintile_loss.py)), so the losses compare with those of [Stage3b_SR2_NP_Tied_Embeddings.md](../Stage3b_SR2_NP_Tied_Embeddings.md), §5. Readings that run a model use the first 64 of them if the full set takes too long on the CPU; the note says which.
- **Held-out types.** Every R² of one table predicted from another is computed on types left out of the fit (five folds over the types, fixed seed).
- **The fit behind AT3 and AT4.** A linear map with an intercept, fitted by least squares on the 10,051 most frequent types only, from the spectral rows at rank 384 as the construction gives them (not rescaled row by row). The yardstick of AT3 is fitted and read the same way.
- **The replacement behind AT5.** The same kind of map, fitted on all of the 10,051 most frequent types and applied to every type.
- **The truncations behind AT6 and AT7.** A table's rank-r truncation keeps its frequency-weighted mean row and projects the rest on the top r right singular directions of the table with each row weighted by its type's training frequency. For AT7 the directions come from the rare rows alone, weighted the same way.

## 2.3 The recommendation rule

The readings do not decide a GPU arm; the author does. The recommendation that goes with the results follows this rule, fixed here:

- **Frozen spectral tables with two trained maps** are recommended for a 0.5B twin of SR2-NP only if AT1 and AT3 both hold.
- If AT1 holds and AT3 does not, the recommendation is the weaker arm: the spectral tables as the **initialisation** of trained tables.
- If AT7 holds, **narrower rows for the rare types** are recommended as a separate parameter cut, whatever the other readings say.
- If neither AT1 nor AT7 holds, no arm is recommended.
