# 5. Selectivity and Cost

**What this part shows.** At SR2-NP-L8's layer 3 the twins sit about as deep in the well as the valid premises, so the well moves them alike and they gain more. The tilt moves valid premises and twins identically, and only the valid premises respond: its selectivity comes from the model, not from the push. GPT-2's block 6 puts the DA twins far from the centre of the kick's well, which is why the kick is selective. Both wells leave ordinary text untouched, so their cost is set by where ordinary text lies relative to the well, not by the host.

## Contents

- [5.1 The twins sit deep in SR2-NP-L8's well](#51-the-twins-sit-deep-in-sr2-np-l8s-well)
- [5.2 The well moves the twins as it moves the valid premises](#52-the-well-moves-the-twins-as-it-moves-the-valid-premises)
- [5.3 The tilt moves both alike, and only the valid premises respond](#53-the-tilt-moves-both-alike-and-only-the-valid-premises-respond)
- [5.4 Why GPT-2's kick is selective](#54-why-gpt-2s-kick-is-selective)
- [5.5 Cost is set by where ordinary text lies](#55-cost-is-set-by-where-ordinary-text-lies)

## 5.1 The twins sit deep in SR2-NP-L8's well

**Data and method.** From the capture: the development states of the twins at the chosen layer, in each form's well coordinates. Per form: the median Gaussian factor $e^{-q/2}$ of valid premises and twins (from the score), the median Mahalanobis distance of each from the centre, and the twins' mean offset from the centre in cloud standard deviations. Script: `debug/template_well_decision_analysis.py`, reading 1.

| form | factor, valid, SR2-NP-L8 | factor, twins, SR2-NP-L8 | distance, valid, SR2-NP-L8 | distance, twins, SR2-NP-L8 | factor, valid, GPT-2 W2 | factor, twins, GPT-2 W2 | distance, valid, GPT-2 W2 | distance, twins, GPT-2 W2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MP | 0.41 | 0.36 | 2.67 | 2.88 | 0.40 | 0.24 | 2.71 | 3.36 |
| MT | 0.43 | 0.33 | 2.60 | 2.98 | 0.43 | 0.001 | 2.58 | 7.29 |
| DS1 | 0.41 | 0.38 | 2.66 | 2.77 | 0.38 | 0.31 | 2.78 | 3.07 |
| DS2 | 0.43 | 0.43 | 2.61 | 2.61 | 0.41 | 0.27 | 2.67 | 3.24 |

- **In SR2-NP-L8 every form's twins sit almost as deep as its valid premises.** Their median distance from the centre exceeds the valid premises' by 0 to 0.4 standard deviations. On MT their largest mean offset is 1.6 standard deviations, on coordinate 2.
- **In GPT-2 W2 the MT twins lie far out.** Their median distance is 7.3 against 2.6, and their mean offset on coordinate 1 is 5.5 standard deviations. On the other forms GPT-2's twins lie nearly as deep as the valid premises.

## 5.2 The well moves the twins as it moves the valid premises

On MT, at the state entering layer 4 (part 3, Figure 3.3a):

- **The twins are moved at least as far.** Coordinate 1 moves by 6.0 standard deviations for the twins against 5.7 for the valid premises, coordinate 2 by 1.5 against 0.3, and the margin coordinate by 0.07 for both.
- **They gain more:** +0.59 nats against +0.37, and more than the valid premises in 63% of the test clauses.

A well pulls whatever lies near its centre. [Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) §6 stated the condition for selectivity before the run: the twins' factor much smaller than the valid premises'. At layer 3 of SR2-NP-L8 it is 0.33 against 0.43. The twins' larger gain fits the polarity account of part 4, §4.3: both kinds are read on "not P", and a push that favours " not" raises both.

## 5.3 The tilt moves both alike, and only the valid premises respond

The tilt was expected to have selectivity near zero: "a constant force changes every premise by about $\alpha g^{\top} u$, valid premise or twin alike" ([Where_a_Template_Well_Can_Write.md](../Where_a_Template_Well_Can_Write.md) §6). It has the largest of the four (+0.67).

- **The push is the same for both kinds.** At the state entering layer 4, the common share of the tilt's move is 99.9% for valid premises and twins alike, and every coordinate's mean move agrees between the two kinds to within 4% (Figure 3.3b).
- **The response is not.** The valid premises gain +0.71 nats, the twins +0.03. Per standard deviation of the margin coordinate's move that is 3.0 nats against 0.15.

The expectation assumed that the model's lever $g$, the sensitivity of the margin to the state, is the same for both kinds. Along the tilt's direction it differs about twentyfold. A plausible reason, not tested here: a DA premise states "Not P." in its second sentence, so its preference for "not P" (+1.22 without a push) rests on the stated sentence, and a push at the decision position does not move it. A valid MT premise states "Not Q.", and its preference between "P" and "not P" has to be computed. Among the valid premises, those with the lowest margin gain the most (slope of the change on the baseline margin −0.12).

So the tilt's selectivity comes from the model's response, not from a well. It is the opposite of what a template well is meant to provide: selectivity from where the push acts.

## 5.4 Why GPT-2's kick is selective

- **The well misses the twins.** At block 6 the DA twins lie 5.5 cloud standard deviations from the MT centre on coordinate 1 (median factor 0.001). The kick barely touches them: at block 7 their mean moves on coordinates 2 to 4 are a seventh to a third of the valid premises' (Figure 3.3c), and their margin changes by −0.16.
- **The layer puts them there.** The reader's twin AUROC at the decision position measures how well a layer separates a valid form from its twin. On MT it is 0.95 at GPT-2's block 6 and 0.96 at block 7. In SR2-NP-L8 it is 0.82 at the chosen layer 3, and 0.64 to 0.71 at layers 1, 2 and 4 to 7. On the conditional forms no layer of SR2-NP-L8 exceeds 0.83.

WV-b chose the layer by the margin regression's $R^{2}$ alone. In GPT-2 W2 that choice happened to fall on a block that separates MT from DA well. In SR2-NP-L8 the chosen layer already separates the conditional twins best (0.83 on MP, 0.82 on MT), and that is not enough to keep them far from the well's centre. A choice by separation would not have helped there: the decision position of SR2-NP-L8 does not carry the form apart from the twin as GPT-2's block 6 does.

## 5.5 Cost is set by where ordinary text lies

- **Both wells leave ordinary text alone.** The median Gaussian factor of ordinary-text states is below $10^{-43}$ in every well of both models, and no ordinary-text state has a factor above 0.5 in any well (the basin of radius 1.18).
- **The costs on MT follow from that.** The well costs 0.018% (−0.001% to 0.04% over resamples of the windows), the kick changed no window. The uniform arms act at every token: the tilt costs 11.2% and steering 5.6%.

WB2 asked whether the well is at most half as costly as the tilt, and WB4 whether it is at most half as costly as the kick. On MT the first held by a factor of about 600, but WB2 needed two forms; the second could not hold, since the kick cost nothing. A well's cost is set by where ordinary text lies relative to it, in both hosts. The conservative host does not make it cheaper.
