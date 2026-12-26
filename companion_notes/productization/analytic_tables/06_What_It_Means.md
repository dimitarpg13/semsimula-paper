# 6. What It Means

Part of [the analytic-tables readings](README.md).

## Contents

1. [The expectations against the readings](#61-the-expectations-against-the-readings)
2. [The answer to the question](#62-the-answer-to-the-question)
3. [The recommendation, by the rule of part 2](#63-the-recommendation-by-the-rule-of-part-2)
4. [What an arm would have to fix](#64-what-an-arm-would-have-to-fix)
5. [Limits](#65-limits)

---

## 6.1 The expectations against the readings

The expectations of [part 2](02_Expectations.md) were written before any reading was taken. They are the note writer's, not calls confirmed by the author.

| label | expectation, in brief | probability given | reading | outcome |
| --- | --- | ---: | --- | --- |
| AT1 | frequency-weighted spectral tables at rank 384 recover at least 60% of the bigram model's gain | 0.50 | 75% (loss 6.060; bigram 5.543; unigram 7.620) | holds |
| AT2 | frequency weights beat uniform weights at rank 384 | 0.85 | 6.060 against 6.484 | holds |
| AT3 | spectral input rows predict the frequent trained input rows at half the yardstick or more | 0.50 | 0.296 against a yardstick of 0.537, 55% (ridge: 0.376 against 0.528, 71%) | holds |
| AT4 | each spectral table predicts the trained table of its own role better than the other's | 0.70 | input table: 0.328 against 0.210; head: 0.255 against 0.150 | holds |
| AT5 | both tables swapped, nothing retrained: loss above the bigram model's | 0.65 | 5.794 against 5.543 | holds |
| AT6 | both trained tables at rank 192 cost more than 0.02 nats | 0.70 | 1.097 nats (0.046) | holds |
| AT7 | rare types' rows at 96 directions in both tables cost less than 0.02 nats | 0.50 | 0.418 nats (0.016) | fails |

AT3 holds by a narrow margin in the form it was stated, by least squares; with the ridge fit added afterwards the margin is wide. AT6 and AT7 are far from their bars in opposite senses: the trained model depends on the width of its tables much more than the bar assumed.

## 6.2 The answer to the question

*Can the embedding and unembedding tables be replaced by simpler analytical models that do the same?*

- **A closed form exists, and it carries real information.** From pair counts alone, with no gradient step, two tables of width 384 give a model with no layers that removes 1.559 of the unigram prior's 7.620 nats: three quarters of what an exact bigram model removes, and 44% of what the trained two-layer SR2-NP removes. The two tables differ, one per role, as the tied-embedding arms require.
- **It is not the same as the trained tables.** The spectral rows predict 0.38 of the trained input rows of the frequent types and 0.35 of the head rows, where a sibling model's tables predict about 0.5. The trained tables with no layer between them are no bigram model at all (7.538 against the prior's 7.620). The trained model keeps its knowledge of what follows what in its layers and uses its tables as coordinates; the closed form puts the pair statistics into the tables themselves. These are two different divisions of labour between tables and layers, and the readings cannot say which trains to the lower loss.
- **The trained model cannot be given the closed-form tables after the fact.** Its loss rises to 5.794, above the bigram model's. That was expected and it is not evidence against an arm: the layers were fitted around other rows.
- **The time question has a different answer.** The tables take about 3% of a training step, so no replacement shortens the step. What a closed form could save is trained parameters, 38.3M of SR2-NP's 76.4M if both tables are frozen, and perhaps training tokens: a model that starts with the pair statistics already in its tables starts 1.53 nats below SR2-NP's own start, since an untrained model's layers pass the state almost unchanged (6.184 against 7.710 on held-out windows; [part 7](07_The_Frozen_Tables_Arm.md), §7.5). Whether that head start survives training is not known from these readings.
- **Smaller trained tables are not supported.** The trained SR2-NP uses the whole width of both tables, and the rare types' head rows across the whole width. Neither a low-rank factorisation nor narrower rows for rare types can be had by cutting a trained model, and the readings give no sign that training one would be free.

## 6.3 The recommendation, by the rule of part 2

The rule fixed in part 2, §2.3, gives:

- **AT1 and AT3 both hold**, so the recommendation is a 0.5B twin of SR2-NP with **frozen spectral tables and two trained maps**.
- **AT7 fails**, so narrower rows for the rare types are **not recommended** on this evidence.

The recommendation is the rule's, and the author decides. Two things qualify it. AT3 passed narrowly in its stated form. And the readings bound nothing about the arm's perplexity: the one reading that touches the model (part 5) is uninformative about a model trained with the tables, by construction. The arm would be a test with an open outcome, not a confirmation.

## 6.4 What an arm would have to fix

The arm is set up as SR2-NP-AT and not run. [Part 7](07_The_Frozen_Tables_Arm.md) gives the design readings behind each choice, the switch in the notebook and the calls, which the author confirmed on 2026-12-26. In brief:

1. **The form.** $E = E^{(0)} A$ and $W = s W^{(0)} B$, with the spectral tables as fixed buffers and 294,912 trained numbers; the output bias as now.
2. **The length of the rows.** The spectral input rows already have the lengths of SR2-NP's trained input rows (medians 2.50 against 2.52), so they need no rescaling. The output rows need one fixed scale, $s = 0.18$, chosen on held-out pairs with the state normalised as the model normalises it.
3. **How the maps start.** At the identity, so that nothing from a trained model enters. The untrained arm then reads 6.184 nats against SR2-NP's 7.710.
4. **The comparison.** SR2-NP's settled 58.51, and the tied arm SR2-NP-T as the reference for a parameter cut: 59.35, 1.44% worse for 19.3M fewer parameters. The spectral arm would train 38.3M fewer. The parameter-matched GPT-2 would need the same tables for its comparison to stay matched.
5. **The second question, if wanted.** A twin that starts its trained tables at the spectral tables, with nothing frozen, would test the saving in training tokens alone: its loss at fixed early steps against SR2-NP's.

## 6.5 Limits

- **One model, one seed, one corpus.** The model readings are on SR2-NP's best checkpoint. The table readings cover six models, all trained with one seed each.
- **The factorisation is not the best zero-layer model.** It minimises a weighted sum of squares on the logits. A zero-layer model of width 384 trained on the loss was not fitted, so the distance of the closed form from the best such model is unknown.
- **The decomposition is approximate at high ranks** (part 3, §3.2): the rank-768 figures are upper bounds on the loss.
- **Held-out $R^2$ depends on the fit.** For the spectral input rows, least squares and ridge differ by 0.08 on the frequent types, and by more for some other sources; for the 100 most frequent types least squares fails for several. The comparison of sources within one fit is firmer than any single value.
- **Counts from 990M tokens.** That is about half of the 2B pool the 0.5B and 2B models drew their windows from, and a quarter of the 4B pool. The conservative models' input tables at 2B and 4B are predicted as well as at 0.5B (0.38, part 4, §4.4), so the counts are not the limit there, but the spectral tables themselves were not rebuilt from more text.
- **Pairs only.** The construction uses the next token alone. Counts at longer range would give further closed-form tables; none was built.
