# Part 10. The Check on Arm KB-KE

**What this is.** Part 7's check, run on arm KB-KE at its best checkpoint, step 31,000, and read against [part 9](09_The_Check_on_Arm_KB.md)'s reading of arm KB at the same step. Arm KB-KE is arm KB with one change: the fine walk's kinetic energy, $E$ of §1.4, is added to its loss with weight $\lambda = 0.025$ ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §3 and §5.2). The two arms branch from the same checkpoint with the same batch sampler and differ in nothing else. [Part 5](05_The_Kinetic_Penalty.md) says what the penalty should do: lower the excess of the kinetic energy, which bounds how far a coarse walk ends from the fine one (Proposition 8), and lower the endpoint term, which buys nothing for the knob and competes with the language-model loss (§5.4). Part 10 measures both.

**Date.** 2026-12-14.

## Contents

- [10.1 The reading](#101-the-reading)
- [10.2 What the penalty cut](#102-what-the-penalty-cut)
- [10.3 The coarse walks came closer to the fine one](#103-the-coarse-walks-came-closer-to-the-fine-one)
- [10.4 The fine walk they follow is worse](#104-the-fine-walk-they-follow-is-worse)
- [10.5 What it means for the theory](#105-what-it-means-for-the-theory)
- [10.6 Files](#106-files)

## 10.1 The reading

The check is `depth_knob_theory_check.py` with the settings of part 9 (§9.1): the velocity rebuilt after layer 0 (`reencode=1`), the counts 4, 5, 7, 10, 14, 21, 28 and 56, the references 7, 14 and 56, and Cell 6b-7's 12 batches of 4 sequences of 512 tokens. They are the batches part 9 read, so every difference between the arms below is paired: it is computed batch by batch and its standard error is over the 12 batches.

The checks pass:

- the walk at 7 steps equals the model's own forward, bit for bit;
- the cross-entropy computed from the logits equals the model's loss;
- the kinetic energy computed from the states equals the model's own (relative difference $7.5 \times 10^{-8}$ at 4 steps), its split into the endpoint term and the excess holds to $2 \times 10^{-7}$, and Proposition 7's inequality holds on every token;
- Proposition 1 holds on Cell 6's own coarse loss (relative difference $3.6 \times 10^{-7}$);
- Proposition 2 holds on every token of every pair (largest difference $7.2 \times 10^{-7}$ nats).

It took 61 minutes on the CPU, at a peak of 9.7 GB. Two shorter readings with `refinement_flow_confirmation.py` give the screen's seven counts and 6, 7, 8, 9 and 12 steps (the screen note, §5.7).

## 10.2 What the penalty cut

Proposition 6 splits the kinetic energy of a walk into the endpoint term, $\lVert h_{N} - h_{0} \rVert^{2} / (d S)$ for a walk that moves a token from $h_{0}$ to $h_{N}$ over the span $S = 7$ layers, and the excess, the rest. The endpoint term is the same at every count for given end states; the excess is what a coarse step can get wrong. Means over the tokens of the 12 batches:

| steps | KB-KE, kinetic energy | KB-KE, endpoint | KB-KE, excess | KB, kinetic energy | KB, endpoint | KB, excess | excess, KB-KE over KB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.441 | 0.224 | 0.217 | 0.610 | 0.281 | 0.329 | 0.66 |
| 5 | 0.452 | 0.226 | 0.226 | 0.627 | 0.283 | 0.344 | 0.66 |
| 7 | 0.425 | 0.201 | 0.223 | 0.617 | 0.255 | 0.362 | 0.62 |
| 10 | 0.468 | 0.228 | 0.240 | 0.712 | 0.300 | 0.412 | 0.58 |
| 14 | 0.463 | 0.229 | 0.234 | 0.716 | 0.304 | 0.412 | 0.57 |
| 21 | 0.439 | 0.221 | 0.218 | 0.677 | 0.291 | 0.386 | 0.57 |
| 28 | 0.432 | 0.221 | 0.212 | 0.660 | 0.289 | 0.370 | 0.57 |
| 56 | 0.414 | 0.215 | 0.198 | 0.617 | 0.278 | 0.340 | 0.58 |

- **The penalty cut the excess most.** At 14 steps, the walk it acts on, the excess fell 43%, from 0.412 to 0.234; at the coarse counts 4 and 5, which it does not act on, 34%.
- **It cut the endpoint term too, by a quarter.** At 14 steps, from 0.304 to 0.229. The endpoint term is a token's net move over layers 1 to 7, squared, so the root-mean-square move is 13% shorter: the penalty shortened what the walk does, not only how it does it.
- **The walk is straighter.** The endpoint term's share of the kinetic energy, 1 for a straight walk at constant speed, rose from 0.43 to 0.49 at 14 steps and from 0.41 to 0.47 at 7, the least straight count in both arms.

## 10.3 The coarse walks came closer to the fine one

Against each arm's own 14-step walk (KL the divergence, CAL the calibration term, D the relative distance of the end states; the gap is KL plus CAL exactly, by Proposition 2):

| steps | KB-KE, gap | KB-KE, KL | KB-KE, CAL | KB-KE, D | KB, gap | KB, KL | KB, D | gap, KB-KE minus KB, paired |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.0130 ± 0.0010 | 0.0128 | +0.0002 | 0.153 | 0.0142 | 0.0151 | 0.169 | −0.0012 ± 0.0005 |
| 5 | 0.0052 ± 0.0008 | 0.0063 | −0.0012 | 0.105 | 0.0060 | 0.0080 | 0.126 | −0.0008 ± 0.0002 |
| 7 | 0.0164 ± 0.0015 | 0.0154 | +0.0010 | 0.146 | 0.0194 | 0.0193 | 0.170 | −0.0031 ± 0.0003 |
| 10 | 0.0001 ± 0.0002 | 0.0007 | −0.0007 | 0.034 | 0.0002 | 0.0010 | 0.041 | −0.0002 ± 0.0002 |
| 21 | 0.0018 ± 0.0003 | 0.0009 | +0.0009 | 0.041 | 0.0016 | 0.0011 | 0.045 | +0.0002 ± 0.0001 |
| 28 | 0.0029 ± 0.0003 | 0.0015 | +0.0014 | 0.051 | 0.0029 | 0.0020 | 0.060 | +0.0001 ± 0.0002 |
| 56 | 0.0062 ± 0.0005 | 0.0036 | +0.0025 | 0.079 | 0.0067 | 0.0050 | 0.095 | −0.0006 ± 0.0003 |

- **The divergence fell at every count,** by 15% at 4 steps, 21% at 5, 20% at 7 and 28% at 56, and the end states came closer, by 10 to 17%. The calibration term stays within 0.003 nats of zero, so each walk is still worse than the fine one by its divergence.
- **Most at 7 steps, where Proposition 8 applies exactly.** Seven divides 14 with merge ratio $m = 2$ (§5.3). There the gap narrowed by 0.0031 nats, ten standard errors; the divergence fell 20% and the end-state distance 14%. Proposition 8 bounds the distance by a multiple of $\sqrt{E_{\mathrm{exc}}}$ and the divergence by a multiple of $E_{\mathrm{exc}}$; the excess fell to 0.57 of arm KB's, its square root to 0.75. The measured falls go the way the bound does and are smaller, as a bound allows.
- **At the trained coarse counts the gap narrowed by 0.0012 and 0.0008 nats,** 2.4 and 3.7 standard errors. This is KE2's margin at 4 steps (the screen note, §6).
- **The walks converge faster in the count.** Fitted against the 56-step walk over 7 to 28 steps, the order of convergence of the end-state distance rose from 0.57 to 0.75, and that of the square root of the divergence from 0.73 to 0.85, with the same fit residuals. A straighter walk is closer to the line a coarse step follows, which is the reason Finlay et al. give for the penalty.
- **Calibration improved at the fine counts.** The top-1 expected calibration error at 14 steps is 0.011, against arm KB's 0.015.

## 10.4 The fine walk they follow is worse

The loss of arm KB-KE minus arm KB at each count, paired over the 12 batches, in nats:

| steps | 4 | 5 | 7 | 10 | 14 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KB-KE minus KB | +0.0022 | +0.0026 | +0.0004 | +0.0033 | +0.0034 | +0.0036 | +0.0035 | +0.0028 |
| standard error | 0.0006 | 0.0005 | 0.0005 | 0.0005 | 0.0004 | 0.0004 | 0.0004 | 0.0005 |

- **The fine walk lost 0.0034 nats.** It is the walk the penalty acts on, and the one the coarse walks are trained toward.
- **The coarse walks are closer to it but lost too,** 0.0022 nats at 4 steps and 0.0026 at 5: each lost the fine walk's 0.0034 less what its gap gained (§10.3).
- **Only 7 steps did not lose.** Its gap gained 0.0031 nats, almost all the fine walk lost, so arm KB-KE at 7 steps is level with arm KB.
- **On the validation batches the same.** The paired evaluations at 14 steps put the arm 0.0028 nats behind arm KB on average over twenty evaluations (the screen note, §5.6).

![Three panels comparing arm KB and arm KB-KE at step 31,000 across step counts 4 to 56. Left: the kinetic energy split into the excess and the endpoint term; both of arm KB-KE's curves lie below arm KB's, the excess more so. Middle: the divergence from each arm's own 14-step walk, on a log scale; arm KB-KE's curve lies below arm KB's at every count, most at 7. Right: the perplexity at each count, with the base model's trained walk as a dotted line; arm KB-KE lies above arm KB at every count except 7, where the two coincide](../../figures/depth_knob_theory/kt_kbke.png)

**Figure 10.1.** Arm KB-KE (green) against arm KB (orange), both at step 31,000, on Cell 6b-7's 12 batches. Left: the excess (solid) and the endpoint term (dashed). Middle and right: filled points are the counts the objective trains (4, 5 and 14), open points counts it never trains; the right panel includes the readings at 6, 8, 9 and 12 steps. Script: `figures/_make_depth_knob_theory_figs.py` (`fig_kbke`).

## 10.5 What it means for the theory

- **Part 5's mechanism is borne out.** Lowering the fine walk's excess brought every coarse walk closer to the fine one, most where Proposition 8 applies exactly, and raised the order at which the walks converge in the count.
- **So is part 5's warning.** The penalty also lowered the endpoint term, by a quarter, and the fine walk lost 0.0034 nats of language-model loss. The coarse walks inherit the loss through the teacher, so the walks sit closer together and are all a little worse, and no count is better than arm KB's. The theory does not say how the cost divides between the two terms; one arm with the whole kinetic energy penalised cannot say it either.
- **The excess-only variant is what the reading suggests next** (§5.4): it keeps the pressure on the part that tightens the gap and leaves the endpoint term alone. Whether it keeps the 0.0012 to 0.0031 nats of tightening without the fine walk's loss is untested.
- **Corollary 3a still fails at 7 steps.** The divergence there, 0.0154 nats, is above the divergence at either trained coarse count (0.0128 and 0.0063), as on arm KB (§9.4). The penalty narrows the hole but does not close it; a count the knob is to serve still has to be drawn in training.
- **Proposition 12's mix is worse.** On the lower convex hull of cost against loss, a budget of eight layer steps is served by 5 steps on three inputs in five and 10 on the other two, at 48.99 on these batches, against arm KB's 48.85 and the base model's trained walk at 48.58.
- **The exact statements hold.** Propositions 1 and 2 hold to float precision (§10.1), as on the plain arm and on arm KB.

## 10.6 Files

- The check's outputs: `depth_knob_theory_sr2-np-l8-ln0-kb-ke-best-reenc` (`.json`, `_output.txt`) in `notebooks/conservative_arch/scaleup/results/<arm KB-KE tag>/depth_knob/`, where the tag carries the token `kb14c4-5w0p3b1r1000ke0p025vr`.
- The knob readings: `refinement_flow_confirmation_sr2-np-l8-ln0-kb-ke-best-knob` and `-knob-band` (`.json`, `_output.txt`) in the same folder.
- Arm KB's reading: `depth_knob_theory_sr2-np-l8-ln0-kb-vr-best-reenc` in `results/<arm KB tag>/depth_knob/` (part 9, §9.7).
- The figure: `figures/depth_knob_theory/kt_kbke.png`, made by `figures/_make_depth_knob_theory_figs.py`.
