# 6. What It Means

**What this part is.** The causes of parts 2 to 5 in order, set against what the design expected. It then separates what belongs to the conservative host from what does not, says what the outcome means for the hypothesis, and lists what a next template well would need. It ends with what is settled, what is not, and the readings that would settle the rest. None of those readings is called.

## Contents

- [6.1 The chain of causes](#61-the-chain-of-causes)
- [6.2 What the design expected and what was found](#62-what-the-design-expected-and-what-was-found)
- [6.3 What belongs to the host and what does not](#63-what-belongs-to-the-host-and-what-does-not)
- [6.4 For the hypothesis](#64-for-the-hypothesis)
- [6.5 What a next template well would need](#65-what-a-next-template-well-would-need)
- [6.6 What is settled and what is not](#66-what-is-settled-and-what-is-not)

## 6.1 The chain of causes

1. **The margin direction is a clause direction** (part 2). At the decision position the state carries the conclusion's own beginning, and the margin varies mostly between clauses. The margin coordinate varies at least 99.2% between clauses in both models, and the confident third is a set of 24 to 29 clauses. The room the design computed, about 0.9 nats on three forms, is room between clauses. In GPT-2 W2, moving the margin coordinate half of the way to the centre leaves the MP margin unchanged and lowers DS2's.
2. **The push lands on the reader's narrow directions** (part 3, §3.2 and §3.3). The well's force is the gradient of a quadratic measured in the cloud's metric, taken in the space of states. It moves each coordinate in proportion to how narrow the cloud is along it relative to the length of its vector. The reader's discriminant directions are narrow by construction; the margin coordinate is the widest. 61% to 87% of the centre's offset lies on the margin coordinate, but 0.1% to 4.7% of the push lands there.
3. **The well moves each premise along its own deviation** (part 3, §3.4 and §3.5). Premises sit 2.6 standard deviations from the centre and the centre 0.8 to 1.1 from their mean, so the pull is almost all the premise's own deviation (common share 0.1% to 4.1%). At equal strength at the valid mean, the well moves the typical premise 1.7 to 11.8 times as far. GPT-2's kick at unit strength throws premises past the centre on the reader's directions, by up to ten times their deviation, and removes 5% to 22% of their deviation on the margin coordinate.
4. **The models answer that displacement with a change whose sign follows the conclusion's polarity** (part 4, §4.3). The wells lower the margin where the valid conclusion is affirmed (MP, DS1, DS2) and raise it where it is denied (MT), for MT's twins too when they lie as deep in the well. Whether the push makes " not" likelier or degrades the decision is not settled by the saved readings. On MT the margin change follows the reader's coordinates, not the margin coordinate (§4.4).
5. **In SR2-NP-L8 the well acts at full force at unit depth** (part 4, §4.2). Its change on MP, DS1 and DS2 is saturated at the unit, and on MT it moves coordinate 1 three times as far per unit of strength as the tilt and carries it past the centre. The well's columns join the modes the SR2 integrator treats exactly, which is a candidate cause.
6. **The twins sit as deep in SR2-NP-L8's well as the valid premises** (part 5). At layer 3 their Gaussian factor is 0.33 to 0.43, against 0.41 to 0.43 for the valid premises, so the well moves them alike, and on MT they gain more. GPT-2's block 6 puts the DA twins 5.5 standard deviations away (factor 0.001), and its kick is selective.
7. **Cost is set by where ordinary text lies** (part 5, §5.5). Neither well touches ordinary text. The uniform pushes, which act at every token, cost several per cent.

```mermaid
flowchart TB
    A["Margin varies between clauses,<br>margin coordinate encodes the conclusion"]
    B["Gradient of the well quadratic<br>in the space of states"]
    C["Push lands on the narrow<br>reader directions"]
    D["Well pulls each premise along<br>its own deviation, past the centre"]
    E["Change follows the polarity<br>of the conclusion: MP, DS1, DS2 fall, MT rises"]
    F["SR2: exact stiff modes,<br>saturated at unit depth"]
    G["SR2 layer 3: twins as deep<br>in the well"]
    H["WB1 misses: one form of four"]
    I["MT: twins gain more,<br>selectivity below zero"]
    J["WB2 to WB4 miss by rule:<br>one form kept"]
    A --> H
    B --> C
    C --> D
    D --> E
    F --> E
    E --> H
    G --> I
    H --> J
```

**Figure 6.1 (diagram).** The causes of parts 2 to 5 and the misses they lead to. The margin coordinate's nature (top left) means that even a push that moved it would not have moved the margin on MP; the metric and the well's shape mean the push barely moved it; the polarity of the response decided the sign on each form.

## 6.2 What the design expected and what was found

The expectations come from [Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md), written before the run.

| expectation | where | found |
| --- | --- | --- |
| "Most premises feel a nearly linear pull with a common component" | §5.1 | true at the cloud's mean only; the premises sit outside the basin, beyond the inflection radius (median quadratic 1.7 to 1.9) and the common share of the pull is 0.1% to 4.1% |
| "The force at the cloud's mean points along the regression direction" | §5.1 | true in the space of states, by construction; in the well's coordinates 0.1% to 4.7% of it lands on the margin coordinate, at a cosine of 0.19 to 0.58 with the centre's offset |
| "A deep, damped well moves the states to the centre" | §5.1 | on the narrow coordinates, already at unit depth and past the centre; on the margin coordinate 10% of the gap on MT, and more depth does not help on MP, DS1 and DS2 |
| "The main reason for caution is the clause share" | §9 | confirmed, and sharper: the margin coordinate itself is a clause direction |
| the tilt's selectivity is "about zero" | §6 | +0.67: the same push for valid premises and twins, a twentyfold different response |
| conditional twins as deep in the well as the valid premises, disjunctive twins far out (as at "Therefore") | §6 | at the decision position every form's twins are as deep in SR2-NP-L8 (factor 0.33 to 0.43) |
| "The integrator is not the obstacle: WV showed that the well moves the state" | §9 | it moves the state, by 6.8% of its length on MT, but onto the reader's directions and past the centre |

## 6.3 What belongs to the host and what does not

| cause | SR2-NP-L8 | GPT-2 W2 |
| --- | --- | --- |
| margin coordinate varies between clauses | at least 99.95% | at least 99.2% |
| share of the push at the valid mean on the margin coordinate | 0.1% to 4.7% | 0.4% to 2.8% |
| common share of the well's pull | 0.1% to 4.1% | 0.8% to 1.8% |
| well arm at unit strength on MP, DS1, DS2 (nats) | −0.75, −0.57, −0.54 | −0.12, −0.01, −0.56 |
| growth with strength on MP, DS1, DS2 | saturated (doubling ratio 0.91 to 0.99) | faster than the strength (2.6 to 19) |
| MT twins' Gaussian factor | 0.33 | 0.001 |
| well's cost on MT | 0.018% | 0 |

The first three rows, and the last, hold in both models: they come from the well's construction and the clouds at the decision position. What is specific to SR2-NP-L8 is that its well acts at full force at unit depth and that its decision-position states keep the twins inside. Both work against it here.

## 6.4 For the hypothesis

The hypothesis of [Template_Hosts_Time_Flow_and_Energy.md](../Template_Hosts_Time_Flow_and_Energy.md) §7.1 is that the conservative family is the better host for the native route. A template installed as a well would write more selectively and more cheaply than the matched push in a transformer. WV-b does not support it.

The analysis adds why this test, with this well, could not have shown it. Most of the miss lies upstream of the host: in what the margin coordinate encodes (part 2) and in how the gradient of the well's quadratic moves the well's own coordinates (part 3). Both act in the transformer alike. The parts specific to the conservative host weigh against it in this test. Its well acts at full force at unit depth and costs more margin on MP and DS1 than the transformer's kick. Its decision-position states do not keep the conditional twins far from the well's centre. The low cost that WB2 and WB4 were about is real, but it belongs to any well that ordinary text does not reach, in either host.

The hypothesis is not refuted in general. A well whose push moves a direction the model uses, without throwing the premises along the reader's narrow directions, has not been tried.

## 6.5 What a next template well would need

These are design requirements read off the analysis; no such well has been built or called.

1. **A write direction the model uses.** It would be fitted to the effect of a push, as the gradient reading of [Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) §5.4 or the gradient fit of WV-c (host note §7.5) would give it. Variation within a clause would also do, but not the margin across clauses, which part 2 shows to be a clause direction.
2. **A push that moves the coordinates where the room is.** The smallest state-space move that changes the coordinates by $\Delta Y$ is $\delta = \Delta Y G^{-1} A^{\top}$, with $G = A^{\top} A$. A pull built on it, $\delta \propto (c - Y) G^{-1} A^{\top}$, would move every coordinate straight toward the centre. A well on fewer coordinates, or with coordinates rescaled so that $\hat{G}$ matches $\Omega$, would do the same.
3. **Units equal over the premises.** The mean or the root mean square move over the development premises would serve, not the move at the valid mean.
4. **A check before the run of where the push goes.** The shares of §3.3, the narrowing of §3.5 and the ratio of §3.4 take seconds to compute from the development states (`debug/template_well_decision_analysis.py`, readings 1 to 3). They would have shown WV-b's 0.1% to 4.7% before any push was read.
5. **A place where the valid form and its twin lie apart in the well's coordinates.** SR2-NP-L8's decision position does not give it on the conditional forms (twin AUROC at most 0.83 at any layer).
6. **In SR2-NP-L8, depths below the binding unit,** since the well is saturated there.
7. **A match apart from the action.** In a well the Gaussian factor is the match and the pull toward the centre the action, in one term ([terminology](../README.md#terminology-for-pushes)): the well can act only where it matches, and only toward the place it was fitted to. On the conditional forms the valid premise and its twin differ in which clause the second sentence repeats (host note §7.5), and the state at the decision position does not keep them apart (item 5). A template that read that difference where the premises state it and acted at the decision position would need the match and the action apart, with something that carries the match's result to the decision position. No such template has been built.

## 6.6 What is settled and what is not

**Settled, by exact computation or by measurement:**

- the margin coordinate varies with the clause, not with the wording (part 2);
- in GPT-2 W2, moving it by half its gap leaves the MP margin unchanged and lowers DS2's (part 2);
- the push of all four arms lands on the reader's directions, 0.1% to 4.7% on the margin coordinate (part 3);
- the well moves premises along their own deviations, and equal units at the valid mean leave the typical premise moved 1.7 to 11.8 times as far (part 3);
- SR2-NP-L8's well is saturated at unit depth on MP, DS1 and DS2 and, on MT, moves the margin coordinate by 10% of its gap (parts 3 and 4);
- on MT the well arms' margin change follows the reader's coordinates, not the margin coordinate (part 4);
- SR2-NP-L8's twins sit as deep in its wells as the valid premises; the tilt pushes valid premises and twins alike and only the valid premises respond (part 5);
- cost is set by where ordinary text lies relative to the well (part 5).

**Not settled:**

- which account of the sign pattern holds: a push toward " not" at the decision position, or a degraded decision (part 4, §4.3);
- whether SR2-NP-L8's saturation and overshoot come from the exact integration of the well's columns, from the force alone, or from those columns displacing trained modes from the 16 kept (part 4, §4.2);
- whether a weaker SR2-NP-L8 well, below the unit, writes on the affirmed forms;
- where the model's own lever at the decision position lies in SR2-NP-L8: along the margin coordinate, the reader's directions, or neither.

**Readings that would settle them.** Options, none called. The costs are estimates for one CPU, from WV-b's timings: a development reading of SR2-NP-L8 takes about a minute per setting on the pilot premises.

| reading | what it settles | cost |
| --- | --- | --- |
| the log probability of " not" and of the affirmed word at the decision position, with and without each arm at unit strength, pilot premises of every form | the polarity account against the degraded decision | about 10 min for SR2-NP-L8, under a minute for GPT-2 W2 |
| SR2-NP-L8's well at depths from a sixteenth of its unit to 0.71 of it (grid steps k from −8 to −1), pilot premises of MP and DS1 | whether the harm grows from zero in proportion to depth or switches on | about 20 min |
| a force-only well: the well's force through the explicit kick, without its columns in the low-rank part, at unit depth, pilot | the share of the exact integration in the saturation and overshoot | about 10 min |
| the alignment reading: the gradient of the margin with respect to the state at the chosen layer, development premises | where the model's lever lies | minutes for GPT-2 W2, an hour or two for SR2-NP-L8 |
| a well with the pull of §6.5, item 2, and units over the premises | whether a well that moves the margin coordinate writes | a new test with its own calls; WV-b's stages took about 3.5 h for SR2-NP-L8 |
