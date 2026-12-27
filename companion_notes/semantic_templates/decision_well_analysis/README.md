# Why the Template Well at the Decision Position Misses: an Analysis of Test WV-b

**What this is.** A detailed analysis of test WV-b, whose results are recorded in [Template_Well_At_The_Decision_Position.md](../Template_Well_At_The_Decision_Position.md). The test asked whether a template well written into the potential of SR2-NP-L8, fitted to the states at the decision position (the last token the two conclusion strings share), writes the valid conclusion of a logical form, and whether it does so more cheaply and selectively than pushes without a basin and than the same well in GPT-2 W2. All four calls missed. This analysis explains why. Its readings are descriptive: they were made after the score, from the files the run saved, with no model run and no call. The design and the calls are in [Template_Hosts_Time_Flow_and_Energy.md](../Template_Hosts_Time_Flow_and_Energy.md) §7.5, and the mathematics the design rests on in [Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md).

## The answer in brief

- **The direction the well was meant to move is a clause direction.** At the decision position the state carries the conclusion's own beginning. The margin coordinate, the well's one direction fitted to the conclusion, varies at least 99.2% between clauses: it encodes which conclusion is being written, not whether it follows. In GPT-2 W2, moving it half of the way to the centre leaves the MP margin unchanged. [Part 2.](02_The_Margin_Direction_Is_a_Clause_Direction.md)
- **The push barely moves that direction.** The well's force is the gradient of a quadratic measured in the cloud's own metric, taken in the space of states. It moves each coordinate in proportion to how narrow the cloud is along it. The reader's discriminant directions are narrow by construction and the margin coordinate is the widest. 61% to 87% of the way to the centre lies along the margin coordinate, but 0.1% to 4.7% of the push lands on it, in both models. [Part 3.](03_Where_the_Push_Goes.md)
- **A well pulls each premise along its own deviation.** Premises sit 2.6 cloud standard deviations from the centre, the centre only 0.8 to 1.1 from their mean. At the strength that equals the uniform push at the valid mean, the well moves the typical premise 2 to 12 times as far. It throws premises past the centre on the reader's directions, by up to ten times their deviation in GPT-2's kick at unit strength. [Part 3.](03_Where_the_Push_Goes.md)
- **The response follows the conclusion's polarity.** The wells lower the margin on the three forms whose valid conclusion is affirmed (MP, DS1, DS2) and raise it on MT, whose valid conclusion is denied, for its twins too. On MT the margin change follows the reader's coordinates, not the margin coordinate. In SR2-NP-L8 the well acts at full force already at unit depth: its effect is saturated there, and it overshoots the centre. [Part 4.](04_How_the_Models_Respond.md)
- **Selectivity and cost are set by where things lie relative to the well.** At SR2-NP-L8's layer 3 the twins sit as deep in the well as the valid premises, so the well raises them more than the valid premises on MT. GPT-2's block 6 holds the DA twins far outside, and its kick is selective. Neither well reaches ordinary text, so both cost nothing measurable, in either host. [Part 5.](05_Selectivity_and_Cost.md)
- **For the hypothesis.** Most of the miss lies upstream of the host: in what the margin coordinate encodes and in how the gradient of the well's quadratic moves its coordinates. The parts specific to the conservative host weigh against it here. The hypothesis is not supported by WV-b, and not refuted in general: a well whose push moves a direction the model uses has not been tried. [Part 6.](06_What_It_Means.md)

## The parts

| part | what it answers |
| --- | --- |
| [1. The test and its outcome](01_The_Test_and_Its_Outcome.md) | what was tested, the design, the calls and every result the analysis starts from |
| [2. The margin direction is a clause direction](02_The_Margin_Direction_Is_a_Clause_Direction.md) | what the margin coordinate encodes, what the room computed before the run meant, and what moving it does in GPT-2 W2 |
| [3. Where the push goes](03_Where_the_Push_Goes.md) | how the well's force moves its coordinates, why the margin coordinate gets almost none of it, what equal units at the valid mean do to the premises, and what moved on MT |
| [4. How the models respond](04_How_the_Models_Respond.md) | how each arm's effect grows with strength, why SR2-NP-L8's well acts at once, the sign pattern, and what the margin change follows |
| [5. Selectivity and cost](05_Selectivity_and_Cost.md) | why the well raises the twins, why the tilt is selective, why GPT-2's kick is, and why both wells are free |
| [6. What it means](06_What_It_Means.md) | the chain of causes, the design's expectations against the findings, host against construction, the hypothesis, what a next well would need, and what is not settled |

## Figures

New in this analysis, in `figures/template_hosts/`, written by `figures/_make_well_decision_analysis_figs.py`:

- `wvb_push_share.png` (part 3): the share of the centre's offset and of the push on the margin coordinate, per model and form.
- `wvb_narrowing.png` (part 3): the share of each premise's deviation from the centre removed, per coordinate: GPT-2's kick at unit strength (exact) and SR2-NP-L8's well and tilt on MT (measured).
- `wvb_doubling.png` (part 4): how each arm's effect grows when its strength doubles.
- `wvb_mt_shift.png` (part 3): the mean move of every coordinate on MT, valid premises and twins, for the four arms.

Part 1 reuses `wvb_search.png` and `wvb_mt.png` from the results note.

## Files and reproduction

From `notebooks/conservative_arch/scaleup`, with a Python that has numpy (and matplotlib for the figures). WORK is the working folder of `debug/template_well_decision.py` after its test stage; it holds the capture (`cap_<stem>.npz` and `.json`: the wells, the coordinate maps and the development states entering every layer at the decision position), the development searches (`dev_<stem>.json`) and the MT test readings (`test_<stem>/`). The clause of every premise comes from the extraction's metadata in the capture's source folder. The analysis runs in about a second.

```bash
python3 debug/template_well_decision_analysis.py WORK results/template_matcher
python3 ../../../companion_notes/figures/_make_well_decision_analysis_figs.py
```

- **Results.** `results/template_matcher/template_well_decision_analysis.json`, per model and form: the geometry of the well (reading 1), the clause shares (2), the pull field (3), the linear read (4), the response to strength (5) and, on MT, the measured displacements (6). The script's docstring defines every reading.
- **Related notes.** [Template_Well_At_The_Decision_Position.md](../Template_Well_At_The_Decision_Position.md) (the results), [Template_Hosts_Time_Flow_and_Energy.md](../Template_Hosts_Time_Flow_and_Energy.md) (the hypothesis, the design and the calls), [Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) (the design's mathematics), [Template_Well_Against_Steering.md](../Template_Well_Against_Steering.md) (test WV), [Summary_State_Test.md](../Summary_State_Test.md) (the reader).
