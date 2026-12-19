# Part 9. The Check on Arm KB

**What this is.** Part 7's check, run on arm KB at its best checkpoint, step 31,000. Arm KB is the depth-knob screen's relaunch on the corrected walk: SR2-NP-L8-LN0 trained from step 22,500 to 32,500 with the fine walk at 14 steps teaching coarse walks at 4 and 5 ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §3). The comparison is part 7's reading of SR2-NP-L8-LN0 at its own best checkpoint, also step 31,000: the same model at the same step, never trained on the walk. Part 9 tests the theory's statements across counts on a model the objective has shaped.

**Date.** 2026-12-13.

## Contents

- [9.1 The reading](#91-the-reading)
- [9.2 The walks across counts](#92-the-walks-across-counts)
- [9.3 The gap and its calibration term](#93-the-gap-and-its-calibration-term)
- [9.4 Corollary 3a on the trained arm](#94-corollary-3a-on-the-trained-arm)
- [9.5 Where the hole sits](#95-where-the-hole-sits)
- [9.6 What it means for the theory](#96-what-it-means-for-the-theory)
- [9.7 Files](#97-files)

## 9.1 The reading

The check is `depth_knob_theory_check.py`, as in part 7 (§7.1): the velocity rebuilt after layer 0 (`reencode=1`), the counts 4, 5, 7, 10, 14, 21, 28 and 56, the references 7, 14 and 56, and Cell 6b-7's 12 batches of 4 sequences of 512 tokens. Every quantity is the one part 7 defines, so the two parts' numbers compare directly.

The checks pass:

- the walk at 7 steps equals the model's own forward, bit for bit;
- the cross-entropy computed from the logits equals the model's loss;
- the kinetic energy computed from the states equals the model's own (relative difference $1.1 \times 10^{-7}$ at 4 steps), its split into the endpoint term and the excess holds to $2 \times 10^{-7}$, and Proposition 7's inequality holds on every token;
- Proposition 1 holds on Cell 6's own coarse loss (relative difference $3.3 \times 10^{-8}$);
- Proposition 2 holds on every token of every pair (largest difference $6.0 \times 10^{-7}$ nats).

It took 60 minutes on the CPU, at a peak of 9.9 GB. Two shorter readings with `refinement_flow_confirmation.py` add the counts the check does not run: the screen's seven counts (the screen note, §5.5) and 6, 8, 9 and 12 steps (§9.5).

## 9.2 The walks across counts

| steps | 4 | 5 | 7 | 10 | 14 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| arm KB, perplexity | 49.37 | 48.96 | 49.63 | 48.68 | 48.67 | 48.75 | 48.81 | 49.00 |
| plain arm, perplexity | 66.70 | 53.42 | 48.58 | 50.27 | 51.02 | 51.40 | 52.35 | 53.74 |
| arm KB, kinetic energy | 0.610 | 0.627 | 0.617 | 0.712 | 0.716 | 0.677 | 0.660 | 0.617 |
| arm KB, endpoint term | 0.281 | 0.283 | 0.255 | 0.300 | 0.304 | 0.291 | 0.289 | 0.278 |
| plain arm, endpoint term | 0.204 | 0.312 | 0.343 | 0.396 | 0.398 | 0.373 | 0.363 | 0.342 |

- **The best counts are the fine count and 10.** At 10 and 14 steps the arm is level, 0.0002 nats apart, with a standard error of 0.0003 over the 12 batches. Above 14 the loss rises slowly: 0.002 nats at 21 steps, 0.003 at 28, 0.007 at 56.
- **The worst count but one is 7.** The trained count of the base model is 0.013 nats worse than 5 steps and 0.019 worse than 14.
- **The endpoint term barely depends on the count.** It lies between 0.255 and 0.304 at every count, against 0.204 to 0.398 on the plain arm. The endpoint term depends only on where a walk ends (§5.1), so this says the arm's walks end close to one another. §9.3 measures how close.

## 9.3 The gap and its calibration term

Against the 14-step walk, the fine count, with the standard errors over the 12 batches. KL is the divergence of the walk at $N$ steps from the 14-step walk, CAL the calibration term, and $D$ the relative end-state distance (§1.7). The plain arm's divergence and distance are in the last two columns.

| steps | gap, nats | KL, arm KB | CAL, arm KB | D, arm KB | KL, plain arm | D, plain arm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.0142 ± 0.0012 | 0.0151 | −0.0009 | 0.169 | 0.3151 | 0.554 |
| 5 | 0.0060 ± 0.0009 | 0.0080 | −0.0020 | 0.126 | 0.0922 | 0.340 |
| 7 | 0.0194 ± 0.0015 | 0.0193 | 0.0001 | 0.170 | 0.0473 | 0.247 |
| 10 | 0.0002 ± 0.0003 | 0.0010 | −0.0008 | 0.041 | 0.0049 | 0.084 |
| 21 | 0.0016 ± 0.0003 | 0.0011 | 0.0005 | 0.045 | 0.0046 | 0.082 |
| 28 | 0.0029 ± 0.0003 | 0.0020 | 0.0009 | 0.060 | 0.0120 | 0.128 |
| 56 | 0.0067 ± 0.0006 | 0.0050 | 0.0017 | 0.095 | 0.0318 | 0.201 |

- **Against the fine walk the gap is the divergence.** The calibration term is within 0.002 nats of zero at every count, so the arm is in the regime of Corollary 2a: each walk is worse than the fine one by its divergence from it. On the plain arm the calibration terms against 14 steps were negative on the trained count's side, down to −0.096 at 7 (§7.4).
- **Training shrank every divergence, least at 7.** From the plain arm to arm KB the divergence from the fine walk fell by a factor of 21 at 4 steps and 12 at 5, the counts the objective trains, and by 4 to 6 at 10, 21, 28 and 56. At 7 it fell by 2.5.
- **The 7-step walk is the least calibrated.** Against the 7-step walk the calibration term is between −0.027 and −0.038 nats at every other count: each walk is better than its divergence from the 7-step walk alone would say. The top-1 calibration error is 0.018 at 7 steps and 0.010 to 0.015 at the others. On the plain arm 7 steps had the lowest, 0.010.

## 9.4 Corollary 3a on the trained arm

Corollary 3a says that, to leading order, training the divergence down at the coarse counts bounds it at every count between them and the fine count. With the error scale $u_{N} = 7 / N$ at order 1, the divergence at $N$ steps is predicted as a fraction of the divergence at 5 steps (or at 4), the fraction being the squared ratio of the distances in the error scale (§4.2). The prediction from 5 steps, and from 4, against the measurement:

| steps | error scale, order 1 | predicted from 5 steps, order 1 | predicted from 4 steps, order 1 | predicted from 5 steps, order 2 | measured |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 | 1.0 | 0.0025 | 0.0024 | 0.0015 | 0.0193 ± 0.0003 |
| 10 | 0.7 | 0.0004 | 0.0004 | 0.0002 | 0.0010 |

- **At 7 steps the corollary fails.** The divergence is 0.0193 nats, eight times the order-1 prediction and thirteen times the order-2 one. It also exceeds the corollary's bound, the divergence at the coarse counts: 0.0151 at 4 steps and 0.0080 at 5.
- **The end states say the same.** Corollary 3b makes the end-state distance proportional to the distance in the error scale. From 5 steps it predicts 0.070 at 7 steps at order 1. The measured distance is 0.170, as large as at 4 steps (0.169).
- **At 10 steps the order of magnitude holds.** The divergence there is 0.0010 against a prediction of 0.0004.

The interpolation that part 4 offered as "the reason two coarse counts and one fine count can stand for the whole range" does not hold on the trained arm at the count where it was needed most.

## 9.5 Where the hole sits

The screen's seven counts leave open whether the hole is at 7 steps alone or spans the counts between the coarse draw and 10. A second knob reading at 6, 8, 9 and 12 steps fills it in, with `refinement_flow_confirmation.py` (`knob=6,7,8,9,12`) at the same checkpoint on the same batches (20 minutes, 13.8 GB). The step length is in layers.

| steps | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 14 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| step length | 1.75 | 1.4 | 1.17 | 1.0 | 0.88 | 0.78 | 0.7 | 0.58 | 0.5 |
| perplexity | 49.37 | 48.96 | 49.21 | 49.63 | 48.84 | 48.75 | 48.68 | 48.69 | 48.67 |
| gap to 14 steps, nats | 0.0142 | 0.0060 | 0.0110 | 0.0194 | 0.0035 | 0.0016 | 0.0002 | 0.0003 | 0 |

![Two panels. Left: the divergence from the 14-step walk against the step count, for the plain arm and arm KB, with Corollary 3a's order-1 line from 5 steps; arm KB's point at 7 steps lies eight times above the line. Right: the perplexity against the step count for both; the plain arm has a sharp minimum at 7, arm KB is flat except for a bump at 6 and 7 steps](../../figures/depth_knob_theory/kt_kb_interpolation.png)

The divergence from the fine walk (left) and the perplexity (right) against the step count, arm KB and the plain arm, both at step 31,000. Filled markers on arm KB: the counts the objective trains. Script: `figures/_make_depth_knob_theory_figs.py`.

- **The hole is narrow.** It rises from 5 steps through 6 to its peak at 7, and is nearly gone at 8. From 9 steps up every count is within 0.002 nats of the fine walk.
- **It sits at step lengths near one layer.** The trained step lengths are 1.75 and 1.4 layers (the coarse walks) and 0.5 (the fine walk). The hole spans 1.17 and 1.0, and 0.88 is already close. One layer is the base model's own step length.
- **Seven steps is also the one walk that takes every layer's code alone.** Each of its steps covers one layer and sits at that layer's midpoint, so it takes that layer's depth code with no interpolation (§2 of the screen note). The trained walks take the codes of layers 2 to 6 alone only once, layer 4's at 5 steps; every other step mixes two neighbouring codes. The 6-step walk mixes too and is also behind, so the alignment alone does not account for the hole. Which property of the walk near one layer sets it apart is not identified.

## 9.6 What it means for the theory

- **The arm coarsens gracefully; finer walks gain nothing.** Its coarse walks stay close to the fine one at the counts training draws, and the walks finer than the trained one buy nothing: from 10 to 14 steps the loss is level, and above 14 it rises a little. The walk is invariant under refinement, in the book's sense, without gaining from it. The objective asks for the first; nothing in it asks for the second (part 4, §4.3).
- **Assumption A1 fails between the trained counts, by a route §4.6 does not list.** The divergences are small, about 0.02 nats, so this is not the large-error case. Seven steps is not the coarsest count, where stiffness and switches would act first. The divergence from the fine walk is not monotone in the step: 0.015 nats at 4 steps, 0.008 at 5, 0.019 at 7, 0.001 at 10. Proposition 3 and its corollaries describe a model whose error at every count comes from one expansion with one coefficient. Training at chosen counts drives the error down where it is drawn; nothing in the objective makes the error between the draws follow the same expansion.
- **The exact statements hold.** Propositions 1 and 2 hold to float precision on the trained arm (§9.1), as on the plain arm.
- **Interpolation is not to be relied on.** A count the knob is to serve has to be drawn in training. Proposition 12 handles the hole as the arm stands: 7 steps is off the lower convex hull of cost against loss, so a budget of eight layer steps is served by mixing 5 and 10 steps, at 48.85 on these batches against 49.63 at 7.
- **Above the fine count the loss is flat to rising, as part 4 says.** Nothing in the objective makes the slope along the error positive, and the loss rises from 14 to 56 steps by 0.007 nats.
- **The stylised model's warning is not sharply tested.** Proposition 5 puts the knob's best count below the fine count. The arm's 10 and 14 steps are level within their standard error.

## 9.7 Files

- The check's outputs: `depth_knob_theory_sr2-np-l8-ln0-kb-vr-best-reenc` (`.json`, `_output.txt`) in `notebooks/conservative_arch/scaleup/results/<arm KB tag>/depth_knob/`, where the arm KB tag is the relaunch's, with the token `kb14c4-5w0p3b1r1000vr`.
- The knob readings: `refinement_flow_confirmation_sr2-np-l8-ln0-kb-vr-best-knob` and `-knob-band` (`.json`, `_output.txt`) in the same folder.
- The plain arm's reading: `depth_knob_theory_sr2-np-l8-ln0-best-reenc` in `results/<SR2-NP-L8-LN0 tag>/depth_knob/` (part 7, §7.12).
- The figure: `figures/depth_knob_theory/kt_kb_interpolation.png`, made by `figures/_make_depth_knob_theory_figs.py`.
