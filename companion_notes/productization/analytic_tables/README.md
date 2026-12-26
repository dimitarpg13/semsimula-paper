# Analytic Embedding Tables: Readings on Closed-Form Input and Output Tables

**What this is.** The input embedding and the output head of a Gen 3 model hold 38.6M of its 76.6M parameters. This folder asks whether they can be built in closed form from corpus counts instead of trained, and takes four readings on existing checkpoints, on the CPU, with no training anywhere. Written 2026-12-26.

**Status.** The four readings are taken and scored against expectations written beforehand ([part 2](02_Expectations.md)). The expectations are the note writer's, not calls confirmed by the author. No model with closed-form tables has been trained. [Part 7](07_The_Frozen_Tables_Arm.md) sets up the arm the readings recommend, SR2-NP-AT, with its design readings; its calls SF1 to SF4 were confirmed by the author on 2026-12-26, and the switch is in the ladder notebook and checked on the CPU.

## The answer in brief

- **A closed form exists.** From the counts of which type follows which, a sparse matrix of log-ratios reproduces the smoothed bigram model exactly, as the log unigram prior plus that matrix inside a softmax. A weighted singular value decomposition of the matrix gives an input table and an output table of any width: the **spectral tables** ([part 1](01_The_Question_and_the_Construction.md)).
- **With no layer between them, the spectral tables at width 384 carry three quarters of the bigram model.** Loss 6.060 nats against 5.543 for the exact bigram model and 7.620 for the unigram prior; the bigram model itself is 59% of everything the trained SR2-NP gains over the prior ([part 3](03_The_Zero_Layer_Model.md)).
- **They resemble the trained tables in part, with the roles the right way round.** For the 1,000 most frequent types the spectral input rows predict 0.38 of the trained input rows and the spectral output rows 0.35 of the head rows, on held-out types; a sibling model's tables predict about 0.5 ([part 4](04_The_Trained_Tables.md)).
- **The trained tables are not low-rank, and the trained model cannot take other tables unretrained.** Both tables at half rank cost 1.10 nats; the rare types' rows at a quarter of the width cost 0.42; the spectral tables swapped in leave the model at 5.794, above the bigram model ([part 5](05_Replacing_the_Tables_in_a_Trained_Model.md)).
- **No replacement shortens the training step.** The tables take about 3% of it. A closed form could save trained parameters, and possibly training tokens.
- **By the rule fixed beforehand, the readings recommend one arm:** a 0.5B twin of SR2-NP with frozen spectral tables and two trained maps of 384 by 384, 294,912 trained numbers in place of 38.6M. They do not recommend narrower rows for rare types ([part 6](06_What_It_Means.md)).
- **The arm, SR2-NP-AT, is set up and not run.** The spectral input rows already have the lengths of SR2-NP's trained rows; the output rows need one fixed scale; with the tables installed and the two maps at the identity the untrained model has 38,131,843 parameters and reads 6.18 nats, against 7.71 for the untrained SR2-NP. Four calls are confirmed, and the notebook switch (`ANALYTIC_TABLES = 'spectral'`) is checked on the CPU ([part 7](07_The_Frozen_Tables_Arm.md)).

## Parts

| part | what it covers |
| --- | --- |
| [01_The_Question_and_the_Construction.md](01_The_Question_and_the_Construction.md) | definitions; what the tables cost in parameters, time and data; what the tied-embedding arms require of a replacement; the bigram identity; the spectral tables and their weightings; what an arm would train |
| [02_Expectations.md](02_Expectations.md) | the seven expectations AT1 to AT7 with their probabilities, the choices fixed in advance, and the rule that turns the readings into a recommendation; written before any reading |
| [03_The_Zero_Layer_Model.md](03_The_Zero_Layer_Model.md) | the smoothed bigram model and its loss; the loss of the spectral tables with no layer, by weighting and rank |
| [04_The_Trained_Tables.md](04_The_Trained_Tables.md) | the spectrum of the trained tables of six models; how well the spectral rows predict the trained rows on held-out types, against a sibling model, a transformer and the model's own other table |
| [05_Replacing_the_Tables_in_a_Trained_Model.md](05_Replacing_the_Tables_in_a_Trained_Model.md) | SR2-NP's loss with its tables replaced and nothing retrained: by spectral predictions, by lower-rank versions of themselves, by narrower rows for rare types |
| [06_What_It_Means.md](06_What_It_Means.md) | the expectations scored; the answer to the question; the recommendation; what an arm note would have to fix; limits |
| [07_The_Frozen_Tables_Arm.md](07_The_Frozen_Tables_Arm.md) | the arm SR2-NP-AT, frozen spectral tables with two trained maps: its form, the lengths of the rows, the scale of the output table, the untrained arm at step 0, the switch in the notebook with its checks and the clip report, the calls SF1 to SF4 and the decision rule, open choices (rank 768, a control with random tables) |

## Figures

| figure | file |
| --- | --- |
| 3.1 the spectral tables with no layer, loss against width | `figures/analytic_tables/at_zero_layer.png` |
| 4.1 the spectrum of the trained tables | `figures/analytic_tables/at_spectrum.png` |
| 4.2 trained rows predicted from spectral rows | `figures/analytic_tables/at_row_prediction.png` |
| 5.1 SR2-NP's loss with its tables replaced | `figures/analytic_tables/at_plug.png` |
| 7.1 the rows' lengths, and the untrained arm against the scale of its output table | `figures/analytic_tables/at_arm_start.png` |

## Files and reproduction

- **Script:** [`debug/analytic_tables.py`](../../../notebooks/conservative_arch/scaleup/debug/analytic_tables.py), stages `count`, `bigram`, `svd`, `zero`, `tables`, `plug`, `arm`, `report`, run in that order as `python3 debug/analytic_tables.py WORK OUT <stage>`. Each stage writes its files in `WORK` and the last writes the results file. On an 8-core CPU: count 75 s, bigram 2 min, the three decompositions 11 min, zero-layer losses 3 min, table readings 38 min, model readings 65 min, the arm's design readings 12 min. Peak memory about 17 GB.
- **Module for the arm:** [`spectral_tables.py`](../../../notebooks/conservative_arch/scaleup/spectral_tables.py), the frozen tables with their trained maps; used by the `arm` stage and by Cell 5 of the ladder notebook when `ANALYTIC_TABLES = 'spectral'`.
- **The arm's settings and the check of the switch:** [`run_settings/sr2_np_at.py`](../../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_at.py); [`debug/verify_analytic_tables_switch.py`](../../../notebooks/conservative_arch/scaleup/debug/verify_analytic_tables_switch.py), about five minutes on a CPU, as `python3 debug/verify_analytic_tables_switch.py OUT`.
- **Inputs:** a 1,000M-token file of OpenWebText training tokens (part 1, §1.5), the runs' 2M-token validation file, and the best checkpoints of the six models of part 4. Only counts leave the script; no text does.
- **Results:** [`results/analytic_tables/analytic_tables.json`](../../../notebooks/conservative_arch/scaleup/results/analytic_tables/analytic_tables.json).
- **Figures:** [`figures/_make_analytic_tables_figs.py`](../../figures/_make_analytic_tables_figs.py), from the results file.

## Related notes

- [Stage3b_SR2_NP_Tied_Embeddings.md](../Stage3b_SR2_NP_Tied_Embeddings.md) and [Stage3d_SR2_Tied_With_Pair_Force.md](../Stage3d_SR2_Tied_With_Pair_Force.md): the tied-embedding arms.
- [Embedding_Head_Alignment_Test.md](../Embedding_Head_Alignment_Test.md): why the two roles want different rows, and why rare input rows are under-trained.
- [eigensolves_optimization/02_Where_the_Training_Step_Goes.md](../eigensolves_optimization/02_Where_the_Training_Step_Goes.md): the time of the head and the embedding in a training step.
