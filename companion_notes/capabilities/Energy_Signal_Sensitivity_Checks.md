# How Sensitive Was CG8? Checks on the Energy Signal's Null

**What this note is.** CG8 ([Energy_Signal_and_Model_Errors.md](Energy_Signal_and_Model_Errors.md)) found that no energy or geometry signal adds as much as 0.01 to the softmax entropy in predicting a Gen 3 model's next-token errors. A null result is only as strong as the test's ability to show a gain when there is one. This note asks whether CG8's null belongs to the signals or to the test, under what conditions it holds, and what it leaves open. The checks re-read data CG8 had already scored, so they are descriptive and decide no call. Status 2026-12-07: run on both models.

**In brief.**
- **The statistics were not the limit.** The 95% intervals of the registered gains are 0.0001 to 0.004 wide on each side, so a gain of about 0.005 would have shown with an interval clear of zero. The 0.01 of the decision rule is a threshold on the size of the gain, not the smallest gain the test could detect (§3).
- **The null survives four variations of the score.** It survives giving the regression every per-layer reading at once, using boosted trees in place of a logistic regression, scoring against the entropy and the top probability together, and keeping only confident tokens. No variation brings a gain above 0.0043, and against the whole output summary none above 0.0035 (§4).
- **The event leaves room.** GPT-2 small, read on the same 512-token windows, is 0.7 nats better on these tokens. Its probability of the model's top-1 token adds 0.059 to the entropy and 0.042 to the entropy and top probability together, on both models. So information the model's output does not hold can be seen by this test, at about ten times the size of the energy signals' largest gain (§5).
- **The conditions.** The null holds for single particles, at the trained step, on human text read under teacher forcing, for the event of a wrong next token. It says nothing yet about hallucination, which is an event of semantic structures in the model's own continuation ([Hallucination_at_the_Scale_of_Semantic_Structures.md](Hallucination_at_the_Scale_of_Semantic_Structures.md)) (§6).

## Contents

- [1. The question](#1-the-question)
- [2. Definitions](#2-definitions)
- [3. Statistical sensitivity](#3-statistical-sensitivity)
- [4. Four variations of the score](#4-four-variations-of-the-score)
- [5. The room the event leaves](#5-the-room-the-event-leaves)
- [6. The conditions of the null](#6-the-conditions-of-the-null)
- [7. What is still open](#7-what-is-still-open)
- [8. Files](#8-files)

## 1. The question

A signal can fail to add to the entropy for three reasons:
- it carries no information about the event beyond the output;
- the test is too noisy to see what it carries;
- the event leaves nothing beyond the output for any signal to carry.

Only the first is a finding about the energy. CG8's positive control, the top probability, rules out a broken pipeline: it adds 0.024. But it is itself a reading of the output. So it cannot tell the first reason from the third. This note separates the three.

## 2. Definitions

**The gain.** As in CG8 (§4 of its note), with $y$ the event (a wrong top-1 prediction), $H$ the softmax entropy and $s$ a signal,

$$
\Delta \mathrm{AUROC}(s) = \mathrm{AUROC}(H, s) - \mathrm{AUROC}(H) ,
$$

where $\mathrm{AUROC}(H, s)$ is the area under the ROC curve of a logistic regression on $H$ and $\log s$, fitted in five folds by sequence. The interval is a bootstrap over sequences (1,000 samples).

**The output summary.** The entropy and the top probability $p_{\max}$ together. A gain over the output summary replaces $\mathrm{AUROC}(H)$ by $\mathrm{AUROC}(H, p_{\max})$ and adds $p_{\max}$ to both regressions.

**An outside reading.** A quantity computed without the model, from another model reading the same tokens. It carries information about the model's errors that the model's output does not hold, so its gain measures how much room the event leaves for such information. The reference here is GPT-2 small (124M parameters, the same BPE), on the same 512-token windows. Its readings are its probability of the model's top-1 token, $q(\hat{y})$, and its own entropy. If $q(\hat{y})$ is low, a stronger model doubts the model's top choice.

**Confident tokens.** Tokens whose top probability is above a cut (0.3, 0.5 or 0.7). On them the output says the model is fairly sure, so an error there is closest to being confidently wrong.

## 3. Statistical sensitivity

The half-width of each registered gain's 95% interval is:
- 0.0001 for the registered anomaly on SR2-NP-L8, and 0.0004 on L8-PMX-K16-NP;
- 0.0011 for the mass-consistent anomaly on SR2-NP-L8;
- 0.0006 for the stiffest mode;
- 0.0037 for the top probability.

A signal with a real gain has a wider interval than one with none, as the top probability shows. Taking its width as the worst case, a gain of 0.005 would have an interval of about 0.0013 to 0.0087, clear of zero: it would have been seen. The gain of 0.0015, the largest of any energy reading, was in fact detected: its interval excludes zero. So the null is not a failure to detect. The energy signals' gains are real and small.

## 4. Four variations of the score

Every row is a gain in AUROC with its 95% interval. "Every per-layer reading" gives the regression, for each of the eight layers, the log size and the sign of the mass-consistent anomaly, the log squared speed, the log stiffest squared frequency and the boundary work, plus the wells' deflection per layer on L8-PMX-K16-NP: 39 features on SR2-NP-L8, 47 on L8-PMX-K16-NP. The boosted trees are compared with boosted trees on the output summary alone (AUROC 0.829 on both models).

| reading | over | SR2-NP-L8 | interval | L8-PMX-K16-NP | interval |
| --- | --- | ---: | --- | ---: | --- |
| mass-consistent anomaly | entropy (CG8) | +0.0015 | 0.0003 to 0.0026 | −0.0001 | −0.0001 to 0.0000 |
| mass-consistent anomaly | output summary | +0.0007 | −0.0003 to 0.0017 | −0.0000 | −0.0002 to 0.0001 |
| every per-layer reading, logistic | entropy | +0.0043 | 0.0017 to 0.0073 | +0.0003 | −0.0016 to 0.0024 |
| every per-layer reading, logistic | output summary | −0.0001 | −0.0021 to 0.0019 | −0.0029 | −0.0043 to −0.0014 |
| every per-layer reading, boosted trees | output summary | +0.0012 | −0.0007 to 0.0031 | −0.0007 | −0.0021 to 0.0005 |

The per-layer readings together add 0.0043 to the entropy on SR2-NP-L8, three times the best single signal, and nothing once the top probability is in the regression. What they add is output information the entropy alone misses, not information of their own.

**Confident tokens.** The gain over the output summary, for each signal, on tokens whose top probability is above the cut:

| cut | tokens (errors), SR2-NP-L8 | largest gain, SR2-NP-L8 | tokens (errors), L8-PMX-K16-NP | largest gain, L8-PMX-K16-NP |
| --- | --- | --- | --- | --- |
| 0.3 | 7,023 (2,757) | +0.0035, mass-consistent anomaly (0.0015 to 0.0055) | 7,040 (2,756) | +0.0003, stiffest mode (−0.0010 to 0.0014) |
| 0.5 | 4,107 (964) | +0.0012, mass-consistent anomaly (−0.0019 to 0.0045) | 4,074 (926) | +0.0008, mass-consistent anomaly (−0.0010 to 0.0027) |
| 0.7 | 2,556 (279) | −0.0004, registered anomaly (−0.0019 to 0.0011) | 2,596 (298) | +0.0012, mass-consistent anomaly (−0.0024 to 0.0048) |

No gain reaches 0.004. Above a top probability of 0.7 fewer than 300 errors remain, and the intervals widen to about ±0.006. That subset is the one where the test is weakest.

**At fixed entropy.** Within each decile of the entropy, the mass-consistent anomaly on its own separates errors at an AUROC between 0.48 and 0.58 in the middle eight deciles. In the lowest decile, where only 4% to 5% of tokens are errors, it reaches 0.62 (SR2-NP-L8) and 0.65 (L8-PMX-K16-NP). In that decile the entropy itself still varies, and the confident-token rows above show no gain once it is in the regression.

## 5. The room the event leaves

![SR2-NP-L8 and L8-PMX-K16-NP: gain in AUROC over the entropy for a top-1 error, with 95% intervals, for the registered and mass-consistent anomalies, every per-layer reading at once, the top probability, and two readings from GPT-2 small on the same tokens](../figures/energy_signal/es_cg8_room.png)

| reading | SR2-NP-L8, over the entropy | over the output summary | L8-PMX-K16-NP, over the entropy | over the output summary |
| --- | ---: | ---: | ---: | ---: |
| GPT-2's probability of the model's top-1 token | +0.0587 (0.0477 to 0.0691) | +0.0417 (0.0326 to 0.0504) | +0.0583 (0.0463 to 0.0690) | +0.0419 (0.0313 to 0.0517) |
| GPT-2's entropy | +0.0240 (0.0190 to 0.0291) | +0.0149 (0.0107 to 0.0195) | +0.0242 (0.0193 to 0.0290) | +0.0159 (0.0122 to 0.0192) |
| top probability | +0.0236 (0.0197 to 0.0270) | | +0.0247 (0.0210 to 0.0286) | |
| mass-consistent anomaly | +0.0015 (0.0003 to 0.0026) | +0.0007 (−0.0003 to 0.0016) | −0.0001 (−0.0001 to 0.0000) | −0.0000 (−0.0002 to 0.0001) |

On confident tokens (top probability above 0.5) GPT-2's probability of the model's top-1 token adds 0.031 (SR2-NP-L8) and 0.028 (L8-PMX-K16-NP) to the output summary, with intervals above 0.014.

**What it means.** GPT-2 reads these tokens at 3.17 nats against the models' 3.90 and 3.88. Where it doubts the model's top choice, the model is more often wrong, beyond anything the model's own output says. So the event does leave room for information from outside the output, about 0.04 in AUROC over the whole output summary. That is a reference for what "information the output does not hold" looks like on this event. On all tokens the energy readings take at most 0.0012 of that room on SR2-NP-L8 (boosted trees on every per-layer reading) and none on L8-PMX-K16-NP.

The room is a lower bound. A stronger reference than GPT-2 small would see more of where the model goes wrong.

## 6. The conditions of the null

CG8's statement "no energy or geometry signal adds as much as 0.01 to the entropy" holds under these conditions, and only these have been tested:

| condition | as tested |
| --- | --- |
| models | SR2-NP-L8 and L8-PMX-K16-NP: eight layers, 0.53 billion tokens, one seed each |
| step | the trained step, one per layer, with each layer's landscape held at its entry |
| text | 16,384 OpenWebText validation tokens (32 windows of 512), read under teacher forcing |
| event | a wrong top-1 next token, 65% of tokens, mostly ambiguity of web text |
| scale | single particles: each signal summed over the layers, or all per-layer readings together |
| reading | logistic regression and boosted trees, against the entropy and against the whole output summary, on all tokens and on confident tokens |

Under them the result is firm. The test had the statistical power to see a gain of 0.005. The event leaves room of about 0.04 for information beyond the output. The energy readings' gains are real but small: at most 0.0043 against the entropy (every per-layer reading together; 0.0015 for a single signal) and at most 0.0035 against the whole output summary, in any subset.

## 7. What is still open

- **Hallucination.** A hallucination is a claim the context or the world contradicts, made in the model's own continuation and carried by several particles together. CG8's event, text and scale all differ. The plan to test it, with the structures identified first, is in [Hallucination_at_the_Scale_of_Semantic_Structures.md](Hallucination_at_the_Scale_of_Semantic_Structures.md).
- **The trajectory's own ceiling.** The outside reading measures the room in the event, not whether the model's trajectory holds any of it. A probe on each layer's states, cross-fitted by sequence and scored against the output summary, would measure how much of the room the trajectory holds in any form. The energy readings could then be judged as a share of that, and FF14 read the same way would say whether the conservative trajectory holds more than a transformer's.
- **Another step, another scale, another seed.** The step and the model size are fixed here, and the interval covers the token sample, not training randomness.

## 8. Files

- Code: `notebooks/conservative_arch/scaleup/debug/cg8_sensitivity.py`. Its `checks` mode runs the variations of §4 on CG8's saved signals. Its `reference` mode rebuilds CG8's tokens, checks that the model reproduces the stored entropy and correctness exactly (both checks pass), and reads GPT-2 small. Its `headroom` mode scores GPT-2's readings with CG8's protocol.
- Outputs: `notebooks/conservative_arch/scaleup/results/cg8/sensitivity/`: `cg8_sensitivity_checks.json` and `cg8_headroom.json`; `<model>_reference.npz` with the tokens, the model's top-1 token and GPT-2's readings; `<model>_reference.json` with the checks.
- Figure: `companion_notes/figures/_make_energy_signal_figs.py` into `figures/energy_signal/es_cg8_room.png`.
