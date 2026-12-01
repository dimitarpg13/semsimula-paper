# SR2-NP-L8 Read by the Template Tests

**Status (2026-11-29).** Scored on 2026-11-29 against the calls the author confirmed on 2026-11-27 ([Depth_and_Architecture_Battery.md](Depth_and_Architecture_Battery.md)): **DL4 and GA3 hit; DL1, DL2, DL3 and DL5 miss.** GA3 hits by 0.010, far inside the noise. The matched GPT-2's readings, and its calls GA1, GA2 and GA4, are in [GPT2_Template_Battery_Results.md](GPT2_Template_Battery_Results.md). Task B is read here without calls. Readings without a call are reported as leads.

**In brief.**
- **The model.** SR2-NP-L8: SR2-NP with eight layers instead of two and nothing else changed (step 1 instead of 4, the same total time). 76,594,057 parameters, 0.53B tokens of OpenWebText, settled perplexity 49.27 against SR2-NP's 58.51. Read at its best checkpoint (step 31,000) with every test unchanged.
- **Depth on a clean recipe does not sharpen what the templates read.** Task A: the best state ranks the right template first on 0.584 of premises against SR2-NP's 0.621 (DL1 misses). The B-logic control: the best twin reading, averaged over the two word orders, is 0.760 against SR2-NP's 0.769 (DL2 misses).
- **GA3 hits, as a tie.** SR2-NP-L8's best averaged twin reading, 0.760, is at least GPT-2's 0.750, but the difference is a tenth of the interval width. On this test the conservative model at eight layers and the transformer at eight blocks are level, and both are level with SR2-NP at two layers.
- **DL4 hits.** The states after layers 1 and 4 catch 0.095 and 0.098 more paraphrases than the embedding at 1% near misses, both intervals above zero; SR2-NP's states caught none more.
- **Lead: the deep layers lose the binding against the foil.** In the control, averaged over the two word orders, the state at "Therefore" ranks the version the context makes valid above its foil 0.80 to 0.87 of the time after layers 1 to 5, and 0.55 to 0.72 after layers 6 to 8. Task A's rank meanwhile keeps rising to the output. GPT-2's averaged foil reading stays at 0.78 or above from its third block to the output.

---

## Contents

1. [What was run](#1-what-was-run)
2. [The calls, scored](#2-the-calls-scored)
3. [Results, test by test](#3-results-test-by-test)
4. [Leads (no call)](#4-leads-no-call)
5. [What this means](#5-what-this-means)
6. [How it was run, and the files](#6-how-it-was-run-and-the-files)

---

## 1. What was run

- **Model.** `~/Downloads/semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn`, checkpoint `…_best.pt`: step 31,000, validation perplexity 47.43 on that step's evaluation batch (an easy batch for every ladder run; the settled value is 49.27). The loader is `copy_split.ladder_model`, which builds the model through the ladder notebook's own cells with the folder tag's switches and takes the single `_best.pt` that is not a step file.
- **States read.** Nine states per particle, as for GPT-2: $h^{(0)}$, the embedding, and $h^{(\ell)}$, the state after layer $\ell$ for $\ell = 1, \dots, 8$. The conservative step also gives each layer's displacement (kinds D0 to D7) and well frame (W0 to W7); they are scored by the verbatim test and test 2 and reported, not called.
- **Tests.** Every test unchanged, with the same items, development sets, whitening and scorers as for SR2-NP and GPT-2:
  - the verbatim depth premises, read by the geometry matcher and by token identity;
  - test 2, the analogy and in-context premises ([Analogy_Test_Results.md](Analogy_Test_Results.md));
  - task A, the form read at "Therefore" ([Summary_State_Test.md](Summary_State_Test.md));
  - task B-logic and its control, read both ways ([BLogic_Test.md](BLogic_Test.md));
  - task B, meaning set by context, without calls on this model ([Task_B_Meaning_Set_by_Context.md](Task_B_Meaning_Set_by_Context.md)).
- **Extraction.** 48 tokens of ordinary text before each premise; every particle's state kept; each kind whitened by 12,288 ordinary-text tokens (the whitening of [The_Embedding_Template_Matcher.md](The_Embedding_Template_Matcher.md), §2).
- **Gates, all passed.**
  - The check premises of the four test extractions agree with the depth extraction to float16 rounding: largest absolute cosine difference $2.4 \times 10^{-4}$, as for every earlier model.
  - Token identity ties at exactly 0.5 on B-logic, its control and task B.
  - The embedding and the premise length tie at exactly 0.5 at "Therefore" on both B-logic sets and on task B, by construction.
  - Task B's gate TG1 passes.

**The readings scored.** Each is a share in $[0, 1]$, with a 95% bootstrap interval over premises.
- **Rank (task A):** the share of valid premises in unseen wordings whose right template, among the four valid forms, scores highest when the state at "Therefore" is read by the summary-position reader; chance 0.25.
- **Foil and twin readings (B-logic, control, task B):** the share of item pairs in which the version the context makes valid scores above the alternative. The foil is the version with the other clause restated; the twin differs only in what the context bound the signal to. Chance 0.5.
- **The control's averaged twin reading:** $\bar{t} = \frac{1}{2}(t_a + t_b)$, where $t_a$ is the twin reading when the bound clause is named first in the context sentence and $t_b$ when it is named last. Averaging removes a preference for whichever clause is named first (mention).
- **Paraphrases at 1% near misses (verbatim test):** the share of paraphrased premises the geometry matcher catches when its threshold lets through 1% of near misses. The difference from the embedding is paired by premise and bootstrapped (`template_depth_analysis.py`, key `minus h0`).
- **S3 (test 2):** a state's gain over the embedding against the foil on the analogy levels, minus its gain on levels L0 and L1, where the words alone suffice. A positive value means the state adds most where the words cannot help.

A call with an interval hits when the point estimate reaches the mark and the interval's lower end is on the same side. GA3 has no interval and is scored on point estimates.

## 2. The calls, scored

| id | call | probability | result | verdict |
| --- | --- | ---: | --- | --- |
| DL1 | task A: SR2-NP-L8's best state ranks the right template first on at least 0.67 of valid premises in unseen wordings (SR2-NP 0.62) | 45% | 0.584 (0.553 to 0.614), the state after layer 8 | **miss** |
| DL2 | B-logic control: SR2-NP-L8's best state at "Therefore" has an averaged twin reading of at least 0.82 (SR2-NP 0.77) | 45% | 0.760, the state after layer 1 (0.775 and 0.746 in the two orders) | **miss** |
| DL3 | task A: within SR2-NP-L8 the rank peaks at a middle state, not after the first layer or after the last | 55% | the peak is after the last layer (0.584); after layers 5 and 7, 0.570 and 0.575 | **miss** |
| DL4 | paraphrases at 1% near misses: SR2-NP-L8's best layer state is above its own embedding by at least 0.05, interval above zero | 50% | after layer 4: +0.098 (0.052 to 0.145); after layer 1: +0.095 (0.052 to 0.140) | **hit** |
| DL5 | test 2: the early state's gain on the analogy levels exceeds its gain on L0 and L1 (S3), interval above zero | 30% | after layer 1: −0.043 (−0.085 to −0.001) | **miss** |
| GA3 | B-logic control: SR2-NP-L8's best averaged twin reading at "Therefore" is at least as high as GPT-2's | 45% | 0.760 against 0.750 (GPT-2, all states read together) | **hit** |

**DL3, how "middle" is read.** The call names the states after layers 1 to 6 as middle and excludes "after layer 0" and "after the last layer". In the ladder's code the first layer is layer 0, so the excluded states are $h^{(1)}$ and $h^{(8)}$ and the middle ones $h^{(2)}$ to $h^{(7)}$. Read with the first layer numbered 1 instead, the middle states are $h^{(1)}$ to $h^{(6)}$. Either way the peak is at $h^{(8)}$, the output, so the call misses on both readings. The rank after layers 5, 7 and 8 differs by less than the interval half-width (about 0.03), so the peak's location is itself not firm.

**GA3, how close.** The intervals of the two orders are about $\pm 0.09$ each (0.683 to 0.867 and 0.658 to 0.833 after layer 1), so a difference of 0.010 says the two models are level. Both are also level with SR2-NP (0.769). The call hits on its letter.

**DL4, selection.** "Best layer state" picks one of eight states after the fact. Two of them, after layers 1 and 4, clear the mark with intervals above zero independently, and the state after layer 5 is above zero too (+0.058, 0.011 to 0.106), so the gain is not one lucky state.

## 3. Results, test by test

### 3.1 Verbatim premises

| reading | unseen wordings (R1) | paraphrases caught at 1% near misses | gain over the embedding | AUROC, paraphrase against near miss |
| --- | ---: | ---: | --- | ---: |
| token identity | 0.906 | 0.033 | | 0.618 |
| embedding | 0.972 | 0.214 | | 0.758 |
| state after layer 1 | 0.954 | 0.308 | +0.095 (0.052 to 0.140) | 0.745 |
| state after layer 2 | 0.962 | 0.222 | +0.008 (−0.023 to 0.041) | 0.770 |
| state after layer 4 | 0.949 | 0.311 | +0.098 (0.052 to 0.145) | 0.790 |
| state after layer 5 | 0.936 | 0.272 | +0.058 (0.011 to 0.106) | 0.795 |
| state after layer 6 | 0.878 | 0.215 | +0.002 (−0.045 to 0.049) | 0.795 |
| output (after layer 8) | 0.713 | 0.126 | −0.088 (−0.142 to −0.036) | 0.781 |
| all states | 0.879 | 0.197 | −0.017 (−0.054 to 0.019) | 0.747 |

As on every model, the verbatim test is mostly string matching (token identity 0.906), and the embedding's lead over it is word similarity. Identifying the form in a new wording gets worse toward the output, as in GPT-2 and L4. The displacements and well frames are scored too (`sr2np_l8/depth.txt`; kinds named by the code's layer index, 0 to 7): the displacements D0 to D2 reach 0.92 to 0.94 on unseen wordings, below the states; the well frames W1 to W7 are at chance (0.50 to 0.57) and catch almost no paraphrases (0.015 to 0.052).

### 3.2 Task A: the form at "Therefore"

| state at "Therefore" | SR2-NP-L8: rank | SR2-NP-L8: twin AUROC | SR2-NP: rank | GPT-2: rank |
| --- | --- | --- | --- | --- |
| embedding | 0.194 | 0.522 | 0.202 | 0.303 |
| after layer or block 1 | 0.455 (0.429 to 0.482) | 0.731 | 0.620 | 0.288 |
| after 2 | 0.493 | 0.734 | 0.606 | 0.274 |
| after 3 | 0.516 | 0.728 | | 0.552 |
| after 4 | 0.546 | 0.733 | | 0.611 |
| after 5 | 0.570 | 0.740 | | 0.573 |
| after 6 | 0.539 | 0.752 | | 0.567 |
| after 7 | 0.575 | 0.746 | | 0.653 |
| output (after 8) | 0.584 (0.553 to 0.614) | 0.750 | | 0.601 |
| all states | 0.560 | 0.743 | 0.621 | 0.553 |

The length of the premise alone ranks 0.412. SR2-NP-L8's state after its first layer carries less of the form than SR2-NP's (0.455 against 0.620): each of its layers takes a quarter of SR2-NP's step. The rank then climbs layer by layer to 0.58 at the output and does not reach SR2-NP's 0.62. The twin AUROC is flat at 0.73 to 0.75 from the first layer on, the level of every model. As for every model, the 1% rule fires on almost nothing with a single vector (at most 5.7% of fallacies): templates rank here, they do not fire.

### 3.3 Task B-logic and its control

Read at "Therefore", valid version against foil and against twin, chance 0.5:

| reading at "Therefore" | B-logic, explicit: foil / twin | B-logic, natural: foil / twin | control, bound clause first: foil / twin | control, bound clause last: foil / twin |
| --- | --- | --- | --- | --- |
| SR2-NP-L8, after layer 1 | 0.72 / 0.75 | 0.78 / 0.74 | 0.82 / 0.78 | 0.79 / 0.75 |
| SR2-NP-L8, after layer 4 | 0.74 / 0.71 | 0.74 / 0.70 | 0.90 / 0.81 | 0.85 / 0.68 |
| SR2-NP-L8, after layer 6 | 0.70 / 0.71 | 0.64 / 0.72 | 0.53 / 0.69 | 0.57 / 0.63 |
| SR2-NP-L8, output | 0.96 / 0.75 | 0.95 / 0.77 | 0.64 / 0.66 | 0.80 / 0.75 |
| SR2-NP-L8, all states | 0.84 / 0.74 | 0.77 / 0.72 | 0.73 / 0.73 | 0.68 / 0.69 |
| SR2-NP, after layer 2 | 0.85 / 0.78 | 0.83 / 0.79 | 0.90 / 0.70 | 0.92 / 0.84 |
| GPT-2, all states | 0.97 / 0.74 | 0.96 / 0.76 | 0.86 / 0.73 | 0.92 / 0.77 |

The control's averaged twin reading by state: 0.760, 0.756, 0.750, 0.746, 0.733 after layers 1 to 5, then 0.660, 0.713, 0.704 after layers 6 to 8, and 0.710 with all states read together.

Read by the geometry matcher from the particles' coordinates, SR2-NP-L8 is at or below chance on both sets with all states read together (B-logic 0.44 against the foil in both versions; control 0.45 and 0.41). On B-logic, where the bound clause is the one the context mentions, the two-layer SR2-NP's coordinates read the mention (0.60 and 0.64) and GPT-2's more so (0.80 and 0.65); SR2-NP-L8's do not. The particle coordinates of the deeper model carry less of which clause was mentioned. The binding at "Therefore" is unaffected.

### 3.4 Test 2

| reading | S3 against the foil |
| --- | --- |
| SR2-NP-L8, state after layer 1 | −0.043 (−0.085 to −0.001) |
| SR2-NP-L8, output (after layer 8) | +0.005 (−0.047 to 0.054) |
| SR2-NP, state after layer 1 | −0.019 (−0.073 to 0.035) |
| GPT-2, state after block 1 | +0.053 (0.008 to 0.098) |
| L4, state after layer 1 | +0.036 (−0.012 to 0.089) |

The rest of test 2 is as on the other ladder models: the embedding stays above chance on most analogy levels (word similarity), and C1 (meaning in context) is at chance or below against the foil for every state (0.39 to 0.53). Per-level readings: `results/template_matcher/sr2np_l8/score_t2.txt`.

### 3.5 Task B (no calls on this model)

Scored as for the other four models by `debug/template_bcontext_calls.py`; the calls TB1 to TB5 were made for SR2-NP, G2, L4 and GPT-2 and are not extended to SR2-NP-L8. Its reader is the best single state, $h^{(1)}$ to $h^{(8)}$.

| level | SR2-NP-L8's best state and reading | interval | passes (point and lower end above 0.5) |
| --- | --- | --- | --- |
| PX, foil (the pronoun names the person, explicit) | after layer 6: 0.567 | 0.475 to 0.662 | no |
| PCa and PCb, twin (pronoun, context names both people) | after layer 7: 0.567 and 0.567 | 0.492 to 0.650; 0.467 to 0.658 | no |
| SN, twin (word sense, natural) | after layer 1: 0.575 | 0.417 to 0.733 | no |
| SCa and SCb, twin (word sense, both senses named) | after layer 2: 0.575 and 0.475 | 0.408 to 0.733; 0.317 to 0.633 | no |

SR2-NP-L8 passes none of task B's called readings, like SR2-NP and G2. GPT-2 passes TB1 (who was named reaches "Therefore": PX against the foil 0.896 after block 7) and L4 passes it narrowly (0.625). On the natural pronoun level PN, which no call covers because mention and binding coincide there, SR2-NP-L8's states after layers 7 and 8 rank the valid version above its foil 0.796 and 0.838 of the time, as GPT-2's after block 7 does (0.808). On PCa, where the context names the bound person first, the same states prefer the foil (0.242 and 0.217; GPT-2 after block 7, 0.258): in both deep models the last states follow which person was named, not which the pronoun refers to. The finding of [Task_B_Results.md](Task_B_Results.md) stands: the meaning of a phrase, as against the whole second sentence, does not reach "Therefore" in any model read so far.

![SR2-NP-L8 against SR2-NP and GPT-2 along depth](../figures/template_matcher/l8_depth.png)

**Figure 1.** Left: task A's rank at "Therefore" for each state, with 95% intervals. Middle: the B-logic control's twin reading at "Therefore", averaged over the two word orders. Right: SR2-NP-L8's control in each order, against the twin (solid) and against the foil (dotted). State $\ell$ is after $\ell$ layers (the ladder models) or blocks (GPT-2).

## 4. Leads (no call)

### 4.1 The deep layers keep the form and lose the binding against the foil

After layers 1 to 5 the state at "Therefore" ranks the valid version of the control above its foil 0.74 to 0.90 of the time in each order (0.80 to 0.87 averaged); after layer 6 it falls to 0.53 and 0.57, and recovers only partly by the output (0.64 and 0.80). Against the twin it falls less (0.69 and 0.63 after layer 6). Task A's rank, read at the same position, keeps rising through these layers. In GPT-2 the foil reading stays at 0.71 or above in every block from the third to the output. One reading, not tested: SR2-NP-L8's last layers move the state at "Therefore" toward what predicts the next token, which the restated words dominate, and away from what the context sentence set. The B-logic set, where the context mentions only the bound clause, rises at the output instead (0.96 and 0.95 against the foil), which fits a state that tracks the mentioned words. A per-layer probe of the context channels' contribution at "Therefore" would test it.

### 4.2 Depth spreads what two layers do in one step

SR2-NP reaches its task A rank (0.62) and its control twin reading (0.73 to 0.77) after its first layer. SR2-NP-L8 reaches the same control reading after its first layer (0.76) but the form only gradually (0.46 after layer 1 to 0.58 at the output). With the same total time cut into eight steps of a quarter the length, the form that SR2-NP assembles in one step of size 4 takes several of size 1, and it does not end higher.

### 4.3 The readings plateau across models

The best averaged twin reading of the control: SR2-NP 0.769, SR2-NP-L8 0.760, L4 0.760, GPT-2 0.750, SR2 0.748, G2 0.719. The best task A rank: SR2 0.660, GPT-2 0.653, SR2-NP 0.621, L4 0.604, SR2-NP-L8 0.584, G2 0.573. Six models that differ by 20% in perplexity, in depth from two to eight and in architecture, land within a few points of each other, with intervals of $\pm 0.03$ (task A) and about $\pm 0.09$ per order (control). Either these readings are near what a linear reader of one state at "Therefore" can extract from these items, or what the models carry there does not improve with perplexity at this scale. The firing test and task C are the next readings that could separate them.

### 4.4 The well frame at depth

From `debug/well_frame_diagnostics.py` (file `results/well_frame_diagnostics/diag_l8.json`; descriptive, no calls). Layers are numbered as in the code, 0 to 7; the well frame of layer $\ell$ is read on the state entering it, measured on the 12,288 ordinary-text tokens of the whitening:
- **More wells in use at depth.** The dominant well of a token is the well with the largest share of it. In SR2-NP's layer 1 one well dominates every token (entropy of the dominant well's distribution 0 bits, median largest share 1.00). In SR2-NP-L8, layers 1 to 6 spread the tokens over their wells: 1.3 to 1.6 bits (3 would be all eight equally often) and a median largest share of 0.52 to 0.64. Layer 7 concentrates again (0.77 bits, share 0.85). At layer 0 the same well dominates every token in both models.
- **The dominant well tracks the word, less with depth, and never the form.** Its mutual information with the token's identity is 0.94 bits at layer 1, falling to 0.14 bits at layer 7 (plug-in estimate minus the mean of 20 shuffles). With the kind of premise or the frame (conditional or disjunctive) it is 0.00 to 0.06 bits at every layer, also at "Therefore".
- **The frame as a matcher input is at chance** on unseen wordings from layer 1 on (W1 to W7: 0.50 to 0.57), as on every model; the state's part inside the wells' window (S, the span of all wells' stiff directions, defined in [Why_the_Well_Frame_Does_Not_Read_Meaning.md](Why_the_Well_Frame_Does_Not_Read_Meaning.md), §2) and outside it (C) read as well as the state itself. Why, on four models, and what could read meaning instead: [Why_the_Well_Frame_Does_Not_Read_Meaning.md](Why_the_Well_Frame_Does_Not_Read_Meaning.md).

### 4.5 The eight-layer path is smooth

The flow gap of a layer is the median distance between the trained step's endpoint and the endpoint of the same step refined into 16 sub-steps, relative to the refined displacement's length (`template_depth_test.py`, `flow_rows`; 2,048 ordinary-text tokens). It is 0.35 at layer 0 and 0.02 to 0.26 at layers 1 to 7 (code numbering), against SR2-NP's 0.29 and 0.57 for steps four times as long. Successive displacements point the same way (median cosine 0.79 to 0.96 between consecutive layers, against −0.09 in SR2-NP) and grow with depth (median length 4.5 at layer 0 to 16.6 at layer 7). SR2-NP-L8's eight layers trace one smooth trajectory; SR2-NP's two layers take two large steps that turn.

## 5. What this means

- **On a clean recipe, depth does not sharpen what the templates read.** SR2-NP-L8 is 15.8% better than SR2-NP in perplexity, yet its form and binding at "Therefore" are no better (DL1, DL2 miss). The earlier depth gain, G2 against L4 on the control's foil reading (0.57 to 0.97), was on a recipe that changed more than depth and started low; SR2-NP already starts at 0.91 against the foil.
- **The architecture comparison is a tie.** GA3 hits by 0.010; SR2-NP-L8, GPT-2 and SR2-NP are level on the control. The templates read the same information from a transformer and from a conservative model, at equal depth and at two layers. The architecture's distinct claims stay where they were: interpretability, and installing a template as a well ([../transformer/Transformers_as_Dynamical_Systems.md](../transformer/Transformers_as_Dynamical_Systems.md), §4 and §8).
- **What depth does change** is where the information sits: the paraphrase gain of the middle states (DL4), the binding held in layers 1 to 5 and released after, and the form built up gradually. The deep layers of SR2-NP-L8 behave like GPT-2's late blocks on the verbatim test (identification falls toward the output) and differently on the binding (GPT-2 keeps it, SR2-NP-L8 lets it go against the foil).
- **For the pair-force twin SR2-L8** ([SR2_L8_Pair_Force_Twin.md](SR2_L8_Pair_Force_Twin.md)): its calls PT4, PT5 and PT7 compare with the values here. SR2-NP-L8's best averaged twin reading is 0.760 (PT4's mark: 0.790), its best task A rank 0.584 (PT5: within 0.05 either way), and the pair force's effect at two layers on the averaged twin reading is SR2's 0.748 minus SR2-NP's 0.769, $-0.021$ (PT7 asks whether SR2-L8 minus 0.760 exceeds it).

## 6. How it was run, and the files

Run from `notebooks/conservative_arch/scaleup` on machine A, one job at a time, from 21:02 on 2026-11-28 to 04:29 on 2026-11-29, 7.5 hours (the five extractions about 5 hours, the verbatim analysis 1.4 hours, scoring the rest). The queue is `results/template_matcher/sr2np_l8/queue.sh`:

```
G=semsimula_fock_cfc_..._norc_nophi_xilive_sr2_L8probe_..._lowrank_lr0p0012_noattn; R=results/template_matcher
python3 debug/template_vectors_extract.py SP/vec $G name=l8                       # depth premises, every state kept
python3 debug/template_depth_analysis.py SP/vec $R l8                             # verbatim premises
python3 debug/template_depth_positions.py SP/vec $R l8                            # per-wording positions
python3 debug/template_lexical_baseline.py SP/vec $R l8                           # token identity
python3 debug/template_analogy_test.py SP/t2 $G name=l8 vec=1                     # test 2 premises
python3 debug/template_analogy_test.py SP/bl $G name=l8 vec=1 bank=blogic         # B-logic
python3 debug/template_analogy_test.py SP/bc $G name=l8 vec=1 bank=blogic_control # the control
python3 debug/template_analogy_test.py SP/bx $G name=l8 vec=1 bank=bcontext       # task B
python3 debug/template_analogy_analysis.py SP/vec SP/t2 $R l8 gates               # gates, then the same for bl, bc and bx
python3 debug/template_summary_state.py SP/vec $R l8 analogy=SP/t2                # task A
python3 debug/template_summary_state.py SP/vec $R l8 analogy=SP/bl items=template_blogic_items tag=blogic
python3 debug/template_summary_state.py SP/vec $R l8 analogy=SP/bc items=template_blogic_control_items tag=blogic_control
python3 debug/template_summary_state.py SP/vec $R l8 analogy=SP/bx items=template_bcontext_items tag=bcontext
python3 debug/template_analogy_analysis.py SP/vec SP/t2 $R l8                     # test 2, then the same for bl, bc and bx
python3 debug/template_bcontext_calls.py $R np,g2,l4,w2,l8                        # task B, 2026-11-29; the four earlier models unchanged
```

**Files** (`notebooks/conservative_arch/scaleup/results/template_matcher/`):
- `template_depth_l8.json`, `template_lexical_l8.json`, `template_depth_positions_l8.json`: the verbatim premises.
- `template_summary_state_l8.json`: task A.
- `template_analogy_l8.json`: test 2.
- `template_blogic_l8.json`, `template_blogic_control_l8.json`, `template_bcontext_l8.json`: the geometry matcher.
- `template_summary_state_blogic_l8.json`, `template_summary_state_blogic_control_l8.json`, `template_summary_state_bcontext_l8.json`: the reading at "Therefore".
- `template_bcontext_calls.json` and `.txt`: task B's gate and calls, now with SR2-NP-L8's readings.
- The gate files `template_*_gates_l8.json`.
- `sr2np_l8/`: every printed table, the queue and its log.
- Well-frame diagnostics: `results/well_frame_diagnostics/diag_l8.json`, `template_depth_l8.json`.
- Figure: `companion_notes/figures/_make_l8_battery_figs.py`.
