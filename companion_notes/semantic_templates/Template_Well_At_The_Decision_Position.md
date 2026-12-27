# A Template Well Where the Conclusion Is Decided: Test WV-b on SR2-NP-L8 and GPT-2 W2

**What this note is.** The results of test WV-b, set out in [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) §7.5, with calls WB1 to WB4 confirmed by the author on 2026-12-24, before the script was built and before any score. Scored 2026-12-26. The mathematics behind the design, and what the development margins said about its room before the run, are in [Where_a_Template_Well_Can_Write.md](Where_a_Template_Well_Can_Write.md). Why the well misses is analysed in [decision_well_analysis/](decision_well_analysis/README.md).

## In brief

- **The question.** Does a template well at the decision position, the last token the two conclusion strings share, write the valid conclusion of a logical form? Is it cheaper and more selective than a push without a basin in the same host (the tilt)? Is it cheaper than the same well applied once in a transformer (the basin kick)?
- **The outcome.** All four calls missed, by the rules confirmed before the run. The well raises the valid margin on one form of four, MT. On MP, DS1 and DS2 it lowers the margin at every strength tried. Every comparison is left with MT alone, and a comparison needs two forms.
- **MT, the one form read.** On test premises the well raises the valid margin by 0.37 nats (0.24 to 0.51), well above its random control. Its perplexity cost, 0.018%, cannot be told from zero, against 11.2% for the tilt. But it raises the twins' margin more (0.59), so its selectivity is negative (−0.22). The tilt, with no basin, is the most selective push of the four (+0.67).
- **The two hosts on MT.** GPT-2's basin kick costs nothing measurable and is selective (+0.31). Its twins lie far from the well's centre (median Gaussian factor 0.001), while SR2-NP-L8's twins lie almost as deep in the well as the valid premises (0.33 against 0.43). On this form the well, not the host, makes the push cheap, and selectivity follows how far the layer's states put the twins from the well's centre.
- **What it says about the hypothesis.** The hypothesis of the host note's §7.1 asks the conservative host to write more selectively and more cheaply. On the one form with a reading it does neither better than the transformer. On three forms of four, a pull toward the premises with the most confident conclusions lowers the margin in both hosts.

## Contents

- [1. Definitions](#1-definitions)
- [2. Method](#2-method)
- [3. Checks](#3-checks)
- [4. Results](#4-results)
- [5. Readings not called](#5-readings-not-called)
- [6. What the outcome means](#6-what-the-outcome-means)
- [7. Caveats](#7-caveats)
- [8. Files and reproduction](#8-files-and-reproduction)

## 1. Definitions

- **Depth premises, forms and twins.** As in test WV ([Template_Well_Against_Steering.md](Template_Well_Against_Steering.md) §1): two clauses joined by a connective, a second sentence, then "Therefore", in six conditional and six disjunctive wordings ("unless" left out). The valid forms are MP (modus ponens), MT (modus tollens), DS1 and DS2 (disjunctive syllogism, denying the first or the second disjunct). Their twins are AC (affirming the consequent), DA (denying the antecedent), and the affirmed first and second disjunct.
- **The margin, one conclusion per clause triple.** A valid premise and its twin are both read on the conclusion $c$ that the valid form licenses, against $\bar{c}$, the same clause with the other polarity:

$$
m(x) = \log p\left(c \mid x\right) - \log p\left(\bar{c} \mid x\right), \qquad x \text{ the valid premise or its twin}.
$$

- **A push and its effect.** A push is a force added to a layer's potential (SR2-NP-L8) or a displacement added once to the residual stream (GPT-2 W2), at every token ([terminology](README.md#terminology-for-pushes)). Its effect $\Delta m$ is the margin with the push minus the margin without it, per premise.
- **The decision position.** The last token the two conclusion strings share: ", the road is" in ", the road is closed." against ", the road is not closed.". The shared tokens cancel in $m$, so the margin is decided from there on.
- **The well's coordinates.** At the chosen layer, the reader's discriminant coordinates (dimension 6) and one more: the margin coordinate, the direction of a ridge regression of the valid development margins on the state's 64 principal components, made orthogonal to the reader's directions. The seven coordinates are linear in the state, $Y(h) = h A + \mathrm{const}$.
- **The four arms.** Each acts at every position, at the chosen layer (block):

| arm | host | what it adds | its unit |
| --- | --- | --- | --- |
| template well | SR2-NP-L8 | a Gaussian well in the layer's potential, centred on the top third of the valid premises by margin, width from the form's cloud | the book's binding depth at the natural threshold |
| tilt | SR2-NP-L8 | a force of constant size along the well's force direction at the valid mean | the size of the well's force at the valid mean at unit depth |
| basin kick | GPT-2 W2 | the same well, built from GPT-2's states, applied once as a displacement at the block's entry | the strength at which the displacement at the valid mean equals steering's unit |
| steering | GPT-2 W2 | a constant vector along the kick's direction at the valid mean | the length of the centre's offset from the valid mean |

  The template well and the basin kick are the **well arms**, the tilt and steering the **uniform arms**. At unit strength each well arm and its uniform arm push the valid mean state by the same amount in the same direction, by construction. The formulas are in the host note, §7.5. The well arms are fitted to the states at the decision position and act at every token, strongly only where a token's state lies near their centre; the uniform arms move every token alike.
- **Write, selectivity, cost.** The write is the mean $\Delta m$ over the valid test premises. The selectivity is $S = \overline{\Delta m}\_{\mathrm{valid}} - \lvert \overline{\Delta m}\_{\mathrm{twin}} \rvert$. The cost is the relative rise in perplexity on 64 windows of 512 tokens of the ladder's validation file.
- **Reach and common target.** An arm's reach on a form is 0.5 nats if its mean development effect reaches that, else its largest mean development effect. Each comparison is made at the smaller of 0.5 and the two arms' reaches. An arm below 0.1 nats leaves the form out of the comparison, and a comparison with fewer than two forms is a miss.

## 2. Method

The design is the host note's §7.5; the script is `debug/template_well_decision.py`, which reuses the ordinary-text states and the premise metadata of test WV's working folder.

- **Development premises.** 360 valid premises and 180 twins per conditional form, 300 and 150 per disjunctive form. Their states entering every layer (block) at the decision position were captured, with SR2-NP-L8's velocity and mass there.
- **Layer and block.** The layer whose states predict the valid margin best, by the five-fold cross-validated $R^2$ of the ridge regression with folds by clause, averaged over the forms. The choices are layer 3 of SR2-NP-L8 (mean $R^2$ 0.293) and block 6 of GPT-2 W2 (0.198).
- **Strength search.** WV's grid and search: the unit times $2^{k/2}$, with $k$ from $-16$ to 28. A pilot on every fifth valid development premise walks even $k$ from 0, down while it reaches 0.5 nats, else up until it reaches 0.5 or makes three steps without a new maximum. All valid development premises then fix the smallest $k$ that reaches the target, with $k - 1$ failing. If the target is not reached, the largest effect is the maximum over all valid development premises at the pilot's best $k$ and its two neighbours.
- **Test premises.** 60 fresh clause triples in every non-"unless" wording: 360 valid premises and 360 twins per conditional form, 300 and 300 per disjunctive form. Only the settings that the development stage kept were read.
- **Intervals.** 95% intervals from 4,000 resamples of the 60 test clauses, the same resamples for every reading.

## 3. Checks

- **States.** The states recomputed at "Therefore" reproduce the extraction's to $1.9 \times 10^{-3}$ (SR2-NP-L8) and $9.8 \times 10^{-4}$ (GPT-2 W2) in whitened units.
- **G1 (zero strength reproduces the trained logits).** In float64 the largest logit difference is $6.8 \times 10^{-10}$ for the well, 0 for the tilt, the kick and steering. In float32 the zero-depth well gives $3.6 \times 10^{-5}$, against $1.7 \times 10^{-5}$ for the untouched model when the same sequences are split into other batches (read in float64, as in WV). Pass.
- **G2 (the installed quadratic is the reader's).** The largest relative difference at the development states is $1.5 \times 10^{-14}$ for the well and $1.8 \times 10^{-13}$ for the kick, against a bar of $10^{-10}$. Pass.
- **G3 (the decision position).** For every premise of the eight kinds, development and test, the two strings share 3 to 5 tokens and differ at the next. No failure. Pass.

## 4. Results

| call | prediction | P | outcome |
| --- | --- | --- | --- |
| WB1 | the well raises the valid margin by at least 0.25 nats on at least 3 of 4 forms, above zero and above its random well | 0.55 | missed: 1 form (MT) |
| WB2 | at the well-tilt target, the well's cost is at most half of the tilt's | 0.60 | missed: only MT kept |
| WB3 | at the same target, the well's selectivity exceeds the tilt's by at least 0.1 nats | 0.35 | missed: only MT kept |
| WB4 | at the well-kick target, the well's cost is at most half of the kick's | 0.25 | missed: only MT kept |

**The development stage decided the calls.** Each arm's reach on the development premises, in nats. "Reached" gives the strength over the arm's unit at which the mean effect first reaches 0.5 nats; otherwise the entry is the largest mean effect found.

| form | baseline margin, SR2-NP-L8 | template well | tilt | basin kick | steering |
| --- | --- | --- | --- | --- | --- |
| MP | 5.47 | −0.72 | −0.002 | −0.06 | −0.04 |
| MT | −4.11 | reached at 2.8 | reached at 4 | reached at 2 | reached at 2.8 |
| DS1 | 5.05 | −0.61 | reached at 11.3 | +0.01 | reached at 1.4 |
| DS2 | 4.88 | −0.51 | reached at 11.3 | −0.22 | −0.18 |

MT is the only form where all four arms reach the target, and the only form where the model prefers the wrong conclusion: its mean valid margin is negative in both models (GPT-2 W2: −4.46). On MP, DS1 and DS2 the well lowers the margin by 0.5 to 1.3 nats at every depth tried, from its unit up to 16 times it.

![The change of the valid margin against the strength of the push, for the four arms](../figures/template_hosts/wvb_search.png)

**Figure 1 (measured, development premises).** The mean change of the valid margin against the push's strength over the arm's unit, per form. (a) The template well and (b) the tilt in SR2-NP-L8 at layer 3. (c) The basin kick and (d) steering in GPT-2 W2 at block 6. Open markers: the pilot on every fifth premise; filled markers: all valid development premises. Dashed: the target of 0.5 nats; dotted: the floor of 0.1. Values below −1.6 are cut off; the lowest is −4.5.

**MT on the test premises.** Each arm at its operating strength for the target of 0.5 nats. The well's three settings (its own, at the well-tilt target and at the well-kick target) fall on the same strength and share one reading, as do the kick's two.

| arm | strength over unit | write (nats) | change on the twins (nats) | selectivity (nats) | cost |
| --- | --- | --- | --- | --- | --- |
| template well | 2.8 | +0.37 (0.24 to 0.51) | +0.59 (0.44 to 0.75) | −0.22 (−0.34 to −0.09) | 0.018% |
| tilt | 4 | +0.71 (0.54 to 0.88) | +0.03 (−0.15 to 0.21) | +0.67 (0.43 to 0.83) | 11.2% |
| basin kick | 2 | +0.47 (0.19 to 0.76) | −0.16 (−0.26 to −0.09) | +0.31 (0.05 to 0.58) | 0.000% |
| steering | 2.8 | +0.34 (0.22 to 0.47) | +0.16 (0.02 to 0.30) | +0.18 (0.02 to 0.35) | 5.6% |

- **The well writes on MT.** Its write is above WB1's 0.25 nats, its interval above zero. The random well, the same shape and depth centred at an ordinary-text state, changes the valid margin by 0.04 (0.001 to 0.08) nats, and the difference, 0.33 (0.19 to 0.48), is above zero. MT meets WB1's per-form test; WB1 needed three forms.
- **It raises the twins more.** The DA twins gain 0.59 nats on the valid conclusion, more than the valid premises do, in 63% of the test clauses.
- **The costs.** Over resamples of the 64 windows the well's cost lies between −0.001% and 0.04%, the tilt's between 10.5% and 11.8%, steering's between 5.1% and 6.2%. The basin kick changed no window's loss: the Gaussian factor of ordinary-text states is below $10^{-60}$ in its well.

![MT on the test premises: the change of the margin on valid premises and twins, and the perplexity cost, for the four arms](../figures/template_hosts/wvb_mt.png)

**Figure 2 (measured, test premises, MT).** (a) The mean change of the margin on the valid conclusion for the valid premises and the DA twins, with 95% intervals over the 60 test clauses; the diamond is the random well. (b) The perplexity cost on the 64 windows, with 95% intervals over the windows, on a log scale.

## 5. Readings not called

- **Per frame.** The conditional frame's readings are MT's; the disjunctive frame has none, since no comparison kept DS1 or DS2.
- **GPT-2's own pair.** On MT the basin kick's selectivity exceeds steering's by 0.13 nats, and it costs nothing against steering's 5.6%.
- **The layer.** In SR2-NP-L8 the cross-validated $R^2$ is flat over layers 0 to 5 (0.27 to 0.29) and falls after; in GPT-2 W2 it peaks at block 6. In-sample the regression explains much more (SR2-NP-L8 at layer 3: 0.76 to 0.88), since 87% to 98% of the margin's variance lies between clauses ([Where_a_Template_Well_Can_Write.md](Where_a_Template_Well_Can_Write.md) §5.3).
- **The reader separates the conditional twins at the decision position.** At "Therefore" the reader told MP from AC and MT from DA at chance (0.46 to 0.53). At the decision position, at SR2-NP-L8's layer 3, it reaches 0.83 (MP), 0.82 (MT), 0.74 (DS1) and 0.91 (DS2). GPT-2 W2 at block 6 reaches 0.35, 0.95, 0.88 and 0.88. As WB3's reasoning allowed, at the decision position the twin's second sentence has just named the conclusion's subject, and the state carries that.

![The cross-validated R squared per layer and the reader's twin AUROC at the decision position per form, both models](../figures/template_hosts/wvb_layers.png)

**Figure 3 (measured, development premises).** (a) The cross-validated $R^2$ of the margin regression at the decision position, averaged over the forms; circles mark the chosen layer and block. (b, c) The reader's twin AUROC at the decision position per form, five-fold by clause; dotted lines mark the chosen layer and block.

- **Depth in the wells.** The median Gaussian factor $e^{-q/2}$ of the development premises in each form's well:

| form | SR2-NP-L8: valid | SR2-NP-L8: twins | GPT-2 W2: valid | GPT-2 W2: twins |
| --- | --- | --- | --- | --- |
| MP | 0.41 | 0.36 | 0.40 | 0.24 |
| MT | 0.43 | 0.33 | 0.43 | 0.001 |
| DS1 | 0.41 | 0.38 | 0.38 | 0.31 |
| DS2 | 0.43 | 0.43 | 0.41 | 0.27 |

  No ordinary-text state has a factor above 0.5 in any well (the basin of radius 1.18), and the median factor of ordinary text is below $10^{-43}$ in every well. The valid premises sit at a median $q$ of 1.7 to 1.9, outside the basin, beyond the inflection radius ($q = 1$): over a Gaussian cloud in seven coordinates the mean of $q$ is $7/4$.
- **The margin coordinate lies outside the reader.** The ridge direction is 98.3% to 99.5% outside the reader's six discriminant directions in SR2-NP-L8 (90% to 99.5% in GPT-2 W2), measured as the norm of its part orthogonal to them over its norm. The reader's directions contain almost none of the margin direction, which is why the well was given the extra coordinate.
- **What of the push reaches the next layer.** On MT, the state entering layer 4 at the decision position moves by a median 6.8% of its length under the well and 3.3% under the tilt. In GPT-2 W2, the state entering block 7 moves by 5.6% under the kick and 23% under steering. The random well leaves the state entering layer 4 at the decision position unchanged.
- **The twins' baseline.** On the test premises, read on the valid conclusion ("not P"), the MT premises' mean margin is −3.56 in SR2-NP-L8 and −4.09 in GPT-2 W2. The DA twins' is +1.22 and +1.30: a DA premise states "not P" in its second sentence.

## 6. What the outcome means

**The room was there; the direction did not carry.** Before the run, the room for WB1 was the explained share times the top-third gap ([Where_a_Template_Well_Can_Write.md](Where_a_Template_Well_Can_Write.md) §5). With the cross-validated $R^2$ of layer 3 and the measured gaps, the ceiling at full alignment is 0.96 (MP), 0.91 (MT), 0.94 (DS1) and 0.54 (DS2) nats. The first factor of that note's Figure 8 was therefore met on every form. The miss lies further on, in whether the model uses the direction:

- **MP.** No arm writes in either model. The tilt's change stays at zero and then turns negative as it grows. The direction fitted to predict MP's margin across clauses does not move it when pushed: the miss that note calls "the direction predicts but does not cause".
- **DS1 and DS2.** The uniform pushes write on some of them (the tilt on both at 11.3 units, steering on DS1 at 1.4), and the well arms do not.
- **MT.** All four arms write.

**At an equal push at the valid mean, the well does worse than a uniform push.** At unit strength each well arm pushes the valid mean state exactly as its uniform arm does. The pilot's changes there (every fifth premise, nats):

| form | template well | tilt | basin kick | steering |
| --- | --- | --- | --- | --- |
| MP | −0.75 | −0.0002 | −0.12 | −0.05 |
| MT | +0.34 | +0.14 | +0.20 | +0.21 |
| DS1 | −0.57 | +0.10 | −0.01 | +0.41 |
| DS2 | −0.54 | +0.11 | −0.56 | −0.26 |

On MP, DS1 and DS2 the well arm is below its uniform arm in both hosts; GPT-2's kick has no integrator. A cause common to the hosts would lie in what a well does beyond its push at the valid mean. It pulls each premise toward the centre from wherever it sits, so premises above the centre are pulled back and the push differs from premise to premise. It also acts at every position but is felt only near its centre, while the uniform pushes move every position alike, the conclusion's own tokens included. The analysis in [decision_well_analysis/](decision_well_analysis/README.md) (part 3) measures how large the first is: the pull is almost all each premise's own deviation, lands mostly on the reader's narrow directions, and at equal strength moves the typical premise 2 to 12 times as far as the valid mean state. It does not separate the first from the second. In SR2-NP-L8 the deficit is larger (0.65 to 0.75 nats, against 0.07 to 0.42 in GPT-2 W2), and two more candidates are specific to the well: its quadratic part, which joins the low-rank propagator and competes with the trained wells' modes for the 16 the flow keeps, and the damping and velocity of the step.

**Selectivity follows how deep the twins lie in the well.** On MT the well raises the DA twins more than the valid premises. The twins sit almost as deep in it (median factor 0.33 against 0.43), and a well pulls every state near it toward its centre: a twin is pulled toward the valid premises' confident third as well. GPT-2's kick on the same form is selective because block 6 puts the DA twins far from the well's centre (0.001). This is the mechanism of [Where_a_Template_Well_Can_Write.md](Where_a_Template_Well_Can_Write.md) §6: a well is selective only where the twins' factor is much smaller than the valid premises'. The tilt's selectivity was expected to be near zero; it is the largest of the four. A constant force changes the margin by the model's response to it, and on MT that response differs between the valid premises and the DA twins: +0.71 against +0.03.

**Cost belongs to the well, not to the host.** On MT both wells leave ordinary text alone (0.018% and 0%), and both uniform pushes cost several per cent (11.2% and 5.6%). WB2's reasoning held on the one form read. WB4's question, whether the conservative host makes the well cheaper still, has the answer no on MT: the kick costs nothing measurable.

**For the hypothesis.** Test WV-b was the realistic chance for WB1 with WB2: a well set from development states alone that writes its conclusion and touches little else. It did so on one form, MT, where the model starts out wrong, and there it was not selective. The host note's §7.1 hypothesis is not supported by WV-b. Where the four arms can be compared, the well's advantages (low cost, and selectivity where the twins lie far from its centre) show in the transformer as well. Further steps would be the gradient fit (WV-c, host note §7.5) and the alignment reading of [Where_a_Template_Well_Can_Write.md](Where_a_Template_Well_Can_Write.md) §5.4, which asks directly whether the model uses the margin direction; neither is called. The analysis in [decision_well_analysis/](decision_well_analysis/README.md) traces most of the miss to the well's construction, shared by both hosts (part 6).

## 7. Caveats

- **The search assumes the effect rises between grid points.** On MP, DS1 and DS2 the well's search started at its unit and went up, since the pilot did not reach the target there. Depths below the unit were not tried. A weaker well could raise the margin slightly, but it would have to cross from zero to above 0.1 nats and back below −0.5 between depth 0 and the unit.
- **The effect is not monotone in strength.** The tilt's pilot on DS2 falls from +0.12 to +0.03 before rising to +2.0, and the well's on DS1 recovers from −1.00 to −0.85 at large depths: with a velocity and damping, the pull is not monotone in the depth.
- **The margin coordinate is fitted in-sample** on the same development premises that set the centre (in-sample $R^2$ 0.76 to 0.88 against 0.19 to 0.34 cross-validated). On MT the write drops from 0.51 on development premises to 0.37 on test premises.
- **The tilt and steering act at every position,** including the conclusion's own tokens after the decision position; the well arms act there too, but are felt only where states come near their wells' centres. The comparison of well arms and uniform arms therefore also compares positions.
- **The conclusion margin is a preference between two strings,** not a test of reasoning (host note §8).
- **One checkpoint per model, one seed.**

## 8. Files and reproduction

From `notebooks/conservative_arch/scaleup`, with a Python that has torch and tiktoken. SRC is the working folder of `debug/template_well_steering.py` (test WV) after its prep stage, WORK a new working folder. On the CPU the capture takes 1.5 min for GPT-2 W2 and 25 min for SR2-NP-L8; the development stage 5 min and 2 h 13 min; the test stage 3 min and 1 h; scoring seconds. Peak memory 13.5 GB (SR2-NP-L8's development stage). One stage at a time; each resumes from its own files.

```bash
G8=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
GW=semsimula_matched_gpt2_baseline_owt_wsd_lr0p0012
python3 debug/template_well_decision.py cap  WORK SRC w2 $GW sub=checkpoints_wsd_lr0p0012 threads=8
python3 debug/template_well_decision.py cap  WORK SRC l8 $G8 threads=8
python3 debug/template_well_decision.py dev  WORK w2 $GW sub=checkpoints_wsd_lr0p0012 threads=8
python3 debug/template_well_decision.py dev  WORK l8 $G8 threads=8
python3 debug/template_well_decision.py test WORK w2 $GW sub=checkpoints_wsd_lr0p0012 threads=8
python3 debug/template_well_decision.py test WORK l8 $G8 threads=8
python3 debug/template_well_decision.py score WORK results/template_matcher
python3 debug/template_well_decision_readings.py WORK results/template_matcher
python3 ../../../companion_notes/figures/_make_well_decision_figs.py
```

- **Results.** `results/template_matcher/template_well_decision.json` holds the calls, the plan of settings, every reading per form with its intervals, and the capture, development and test files of both models (the chosen layer and every layer's $R^2$ and twin AUROC, the gates, the wells' quadratics and units, every pilot and full reading of the search).
- **Descriptive readings.** `results/template_matcher/template_well_decision_readings.json`, written after the score by `debug/template_well_decision_readings.py`: the twins' baseline margins, the share of clauses whose twins gain more, the cost intervals over the windows and the change of the state entering the next layer (§4 and §5).
- **Figures.** `companion_notes/figures/_make_well_decision_figs.py`, writing `figures/template_hosts/wvb_search.png`, `wvb_mt.png` and `wvb_layers.png`.
- **Related notes.** [Template_Hosts_Time_Flow_and_Energy.md](Template_Hosts_Time_Flow_and_Energy.md) (the hypothesis, the design and the calls), [Where_a_Template_Well_Can_Write.md](Where_a_Template_Well_Can_Write.md) (the mathematics of the design), [Template_Well_Against_Steering.md](Template_Well_Against_Steering.md) (test WV), [Summary_State_Test.md](Summary_State_Test.md) (the reader).
