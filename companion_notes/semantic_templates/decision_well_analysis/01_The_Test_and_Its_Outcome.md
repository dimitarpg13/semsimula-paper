# 1. The Test and Its Outcome

**What this part is.** A self-contained summary of test WV-b: the question, the design and every result the analysis of the later parts starts from. The full record is [Template_Well_At_The_Decision_Position.md](../Template_Well_At_The_Decision_Position.md); the design and the calls are in [Template_Hosts_Time_Flow_and_Energy.md](../Template_Hosts_Time_Flow_and_Energy.md) §7.5.

## Contents

- [1.1 The question](#11-the-question)
- [1.2 The design](#12-the-design)
- [1.3 The calls and how they missed](#13-the-calls-and-how-they-missed)
- [1.4 The development stage](#14-the-development-stage)
- [1.5 MT on the test premises](#15-mt-on-the-test-premises)

## 1.1 The question

The hypothesis of the host note's §7.1 says that the conservative family is the better host for templates: a template installed as a well writes more selectively and at a lower cost than a matched push in a transformer. Test WV had fitted the well to the states at "Therefore", where the state barely influences the conclusion, and centred it on the valid premises' mean, where its pull averages to nothing. WV-b removes both obstacles. It asks, in two models with eight layers trained on the same 0.5B tokens of OpenWebText (SR2-NP-L8, the conservative model, and GPT-2 W2, the matched transformer):

- Does a template well written into the potential, fitted to the states at the decision position, raise the margin of the valid conclusion?
- Is it cheaper and more selective than a push without a basin in the same model, the tilt?
- Is it cheaper than the same well applied once in the transformer, the basin kick?

## 1.2 The design

- **Premises.** Two clauses joined by a connective, a second sentence, then "Therefore", in six conditional and six disjunctive wordings. The valid forms are MP (modus ponens), MT (modus tollens), DS1 and DS2 (disjunctive syllogism, denying the first or the second disjunct). Each has a twin, an invalid form with the same words: AC (affirming the consequent), DA (denying the antecedent), and the disjunctive twins that affirm a disjunct.
- **The margin.** Per clause triple there is one conclusion $c$, the one the valid form licenses, and its negation $\bar{c}$. A valid premise and its twin are both read on it:

$$
m(x) = \log p\left(c \mid x\right) - \log p\left(\bar{c} \mid x\right) .
$$

  A push is a force added to a layer's potential or a displacement added to the residual stream, at every token ([terminology](../README.md#terminology-for-pushes)); its effect $\Delta m$ is the margin with the push minus the margin without it.
- **The decision position.** The last token the two conclusion strings share: ", the road is" in ", the road is closed." against ", the road is not closed.". The margin is decided from there on.
- **The layer.** The layer whose states at the decision position predict the valid margin best, by the cross-validated $R^{2}$ of a ridge regression with folds by clause: layer 3 of SR2-NP-L8 (mean 0.293 over the forms) and block 6 of GPT-2 W2 (0.198).
- **The well's seven coordinates.** The summary-state reader's six discriminant directions ([Summary_State_Test.md](../Summary_State_Test.md)), fitted to tell nine kinds apart (four valid forms, four twins, ordinary text), and a seventh, the margin coordinate: the direction of the ridge regression of the valid margins, made orthogonal to the reader's six. All seven are linear in the state, $Y(h) = h A$ plus a constant.
- **The well.** A Gaussian well $U = -D e^{-q/2}$ in the coordinates, centred on the mean of the top third of the valid development premises by margin, with the quadratic $q = \tfrac{1}{4} (Y - c) C^{-1} (Y - c)^{\top}$, where $c$ is the centre and $C$ the covariance of the valid premises' coordinates.
- **The four arms**, each at every position of its layer:

| arm | model | what it adds | its unit |
| --- | --- | --- | --- |
| template well | SR2-NP-L8 | the well in layer 3's potential, integrated by the layer step like a trained well | the book's binding depth at the natural threshold |
| tilt | SR2-NP-L8 | a force of constant size along the well's force at the valid mean | the size of the well's force at the valid mean at unit depth |
| basin kick | GPT-2 W2 | the same well, built from GPT-2's states, applied once as a displacement at the entry of block 6 | the strength at which its displacement at the valid mean equals steering's unit |
| steering | GPT-2 W2 | a constant vector along the kick's displacement at the valid mean | the length of the smallest displacement that brings the valid mean to the centre |

- **Equal units.** The template well and the basin kick are the **well arms**, the tilt and steering the **uniform arms**. At unit strength each well arm and its uniform arm push the valid mean state by the same amount in the same direction. Part 3 shows what this equality does and does not imply for the premises themselves.
- **Strength search.** The unit times $2^{k/2}$. A pilot on every fifth valid development premise starts at $k = 0$ and walks up or down to reach 0.5 nats; all valid development premises then fix the operating strength.

## 1.3 The calls and how they missed

The four calls were confirmed by the author on 2026-12-24, before the script was written.

| call | prediction | P | outcome |
| --- | --- | --- | --- |
| WB1 | the well raises the valid margin by at least 0.25 nats on at least 3 of 4 forms, above zero and above its random well | 0.55 | missed: 1 form (MT) |
| WB2 | at the well-tilt target, the well's cost is at most half of the tilt's | 0.60 | missed: only MT kept |
| WB3 | at the same target, the well's selectivity exceeds the tilt's by at least 0.1 nats | 0.35 | missed: only MT kept |
| WB4 | at the well-kick target, the well's cost is at most half of the kick's | 0.25 | missed: only MT kept |

A comparison keeps a form only if both arms reach 0.1 nats on it, and needs two forms. The well reached a positive margin change on MT alone, so WB2 to WB4 were left with one form each and missed by rule.

## 1.4 The development stage

Each arm's reach on the valid development premises, in nats. "Reached at" gives the strength over the arm's unit at which the mean effect first reaches 0.5 nats; otherwise the entry is the largest change found.

| form | baseline margin, SR2-NP-L8 | baseline margin, GPT-2 W2 | template well | tilt | basin kick | steering |
| --- | --- | --- | --- | --- | --- | --- |
| MP | 5.47 | 5.85 | −0.72 | −0.002 | −0.06 | −0.04 |
| MT | −4.11 | −4.46 | reached at 2.8 | reached at 4 | reached at 2 | reached at 2.8 |
| DS1 | 5.05 | 5.08 | −0.61 | reached at 11.3 | +0.01 | reached at 1.4 |
| DS2 | 4.88 | 4.75 | −0.51 | reached at 11.3 | −0.22 | −0.18 |

![The change of the valid margin against the strength of the push, for the four arms](../../figures/template_hosts/wvb_search.png)

**Figure 1.1 (measured, development premises; from the results note).** The mean change of the valid margin against the push's strength over the arm's unit, per form. (a) The template well and (b) the tilt in SR2-NP-L8 at layer 3. (c) The basin kick and (d) steering in GPT-2 W2 at block 6. Open markers: the pilot; filled: all valid development premises. Dashed: the target of 0.5 nats; dotted: the floor of 0.1. Values below −1.6 are cut off.

Three facts from this stage carry the analysis:

- **MT is the one form where every arm writes, and the one form where both models prefer the wrong conclusion.** Its mean valid margin is −4.11 (SR2-NP-L8) and −4.46 (GPT-2 W2). On MP, DS1 and DS2 both models already prefer the valid conclusion by about 5 nats.
- **At unit strength the well arms do worse than their uniform arms on MP, DS1 and DS2, in both models.** The pilot's changes at unit strength (every fifth premise, nats):

| form | template well | tilt | basin kick | steering |
| --- | --- | --- | --- | --- |
| MP | −0.75 | −0.0002 | −0.12 | −0.05 |
| MT | +0.34 | +0.14 | +0.20 | +0.21 |
| DS1 | −0.57 | +0.10 | −0.01 | +0.41 |
| DS2 | −0.54 | +0.11 | −0.56 | −0.26 |

- **SR2-NP-L8's well acts at once.** On MP, DS1 and DS2 its change is already −0.54 to −0.75 nats at unit depth and changes little from unit to 2.8 times it; on MP it reaches −1.32 at 16 times. Depths below the unit were not tried, because the pilot starts at the unit and walks up when it does not reach the target.

## 1.5 MT on the test premises

Each arm at its operating strength, on 60 fresh clause triples (360 valid premises, 360 DA twins). Intervals are 95% over resamples of the clauses.

| arm | strength over unit | write (nats) | change on the twins (nats) | selectivity (nats) | cost |
| --- | --- | --- | --- | --- | --- |
| template well | 2.8 | +0.37 (0.24 to 0.51) | +0.59 (0.44 to 0.75) | −0.22 (−0.34 to −0.09) | 0.018% (−0.001% to 0.04%) |
| tilt | 4 | +0.71 (0.54 to 0.88) | +0.03 (−0.15 to 0.21) | +0.67 (0.43 to 0.83) | 11.2% (10.5% to 11.8%) |
| basin kick | 2 | +0.47 (0.19 to 0.76) | −0.16 (−0.26 to −0.09) | +0.31 (0.05 to 0.58) | 0, no window changed |
| steering | 2.8 | +0.34 (0.22 to 0.47) | +0.16 (0.02 to 0.30) | +0.18 (0.02 to 0.35) | 5.6% (5.1% to 6.2%) |

The selectivity is $S = \overline{\Delta m}\_{\mathrm{valid}} - \lvert \overline{\Delta m}\_{\mathrm{twin}} \rvert$. The well's random control, the same well centred at an ordinary-text state, changes the valid margin by 0.04 nats, so the well's write on MT is real (difference 0.33, interval 0.19 to 0.48). But it raises the twins more than the valid premises, in 63% of the test clauses.

![MT on the test premises: the change of the margin on valid premises and twins, and the perplexity cost, for the four arms](../../figures/template_hosts/wvb_mt.png)

**Figure 1.2 (measured, test premises, MT; from the results note).** (a) The mean change of the margin on the valid conclusion for the valid premises and the DA twins, with 95% intervals over the 60 test clauses; the diamond is the random well. (b) The perplexity cost on 64 windows of ordinary text, log scale.

**What the later parts explain.** Why the well lowers the margin on three forms at every depth tried (parts 2 to 4), why it writes on MT but raises the twins more (part 5), why the uniform tilt is the most selective arm (part 5), and why both wells are nearly free (part 5). Part 6 collects the causes.
