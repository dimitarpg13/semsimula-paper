# The Plain Arm: SR2-NP-L8 With the Projection at Layer 0 Only, Trained From Scratch

**Status (2026-12-10).** Run completed on 2026-12-10, before the remaining 2B experiments (§6). All calls scored (§5): LP1, LP2, LP3 and LP5 hit, LP4 missed; of the refinement calls, LR3 hit and LR1 and LR2 missed. The arm's walk is close to its per-layer flow, but refined as trained it does not refine. The readings after the run are in [The_Plain_Arm_Readings.md](The_Plain_Arm_Readings.md). Code and CPU checks done (§3); calls LP1 to LP5 confirmed by the author on 2026-12-09, before the launch; refinement calls LR1 to LR3 proposed and confirmed by the author on 2026-12-10, before the run ended (§5). The author named the arm SR2-NP-L8-LN0.

## Contents

1. [What the arm asks](#1-what-the-arm-asks)
2. [The configuration](#2-the-configuration)
3. [The code and its checks](#3-the-code-and-its-checks)
4. [The readings](#4-the-readings)
5. [Calls](#5-calls)
6. [The training run](#6-the-training-run)
7. [What follows](#7-what-follows)
8. [Cost](#8-cost)

## 1. What the arm asks

SR2 ends every layer step with a LayerNorm projection of the state $h$ onto the centred sphere of radius $\sqrt{d}$; the velocity is not projected ([README.md](README.md)). The fine-tunes of this folder remove the projection from a model trained with it. Their weights were fitted on the sphere, so they measure the cost of taking the projection away from a model that relied on it. They do not tell whether a model trained without it from the start needs it.

This arm trains SR2-NP-L8 from scratch with the projection after layer 0's step only. The projection at layer 0 stays because it normalises the embedding: on the trained SR2-NP-L8 (0.53B tokens), removing it there alone costs 1.62 nats, against at most 0.13 for any single later layer (`no_layernorm_sr2-np-l8-0p5b-best.json`, 8 windows). Layers 1 to 7 move off the sphere. A LayerNorm before the read-out head gives the head the same normalised input it has in SR2-NP-L8. The friction stays fixed at $\gamma = 0.1$, as in SR2-NP-L8. Nothing replaces the projection at layers 1 to 7: the arm shows the side effects of its absence in training, at the cost of one 0.53B run. If the state's norm drifts, the confinement arm follows (§7).

## 2. The configuration

SR2-NP-L8's Cell 0 with two lines changed:

```python
LN_AFTER_STEP_LAYERS      = (0,)
LN_READOUT                = True
```

- **Everything else is SR2-NP-L8's.** That includes the seed, the 32,500 steps (0.53B tokens), the WSD schedule at peak $1.2 \times 10^{-3}$, batch $16 \times 2$ of 512 tokens, $\gamma = 0.1$, and the float64 low-rank mode solve.
- **Paired evaluations.** The training and evaluation batches come from the same generator in the same order. Every evaluation therefore pairs with SR2-NP-L8's at the same step.
- **Layer checkpointing off** (`LAYER_CHECKPOINT = False`) on an A100 80 GB, as SR2-NP-L8 ran after its resume: the same arithmetic, about 2.4 s per step against 3.55 with it on, so the 32,500 steps fit one session of about 22 hours. With it `EVAL_LAYER_CHECKPOINT = True`, as on the 2B trunk: the evaluation of an arm without the pair force runs without a graph, but its one-time check of the old path at the first evaluation builds one, and checkpointing keeps that check near the training peak.
- **Tag and folder.** The tag gains the parts `ln0` and `ro` after `sr2` (`..._xilive_sr2_ln0_ro_L8probe_...`), so the run writes to its own folder.
- **Arm label.** SR2-NP-L8-LN0.

## 3. The code and its checks

**The model switch.** `cfg.ln_after_step_layers` (`parf/model_parf.py`) lists the layers whose step ends with the projection; `None`, the default, means every layer. The helper `_projects_after_step(layer_idx)` replaces the test of `cfg.ln_after_step` at the six places a layer step projects (`model_parf.py`, `model_parf_sparse.py`, `model_parf_multixi.py` three times, `model_fock_parf_multixi.py`). `cfg.ln_readout` applies the same LayerNorm, without gain or bias, to the final state inside `compute_logits`, so every caller that turns states into logits gets it. Neither adds a parameter.

**The notebook.**

- **Cell 0.** Adds the two options. Its asserts refuse three combinations:
  - a list with every layer, which is the default and should be written `None`;
  - a last layer left unprojected without `LN_READOUT`;
  - a combination with variable steps, targeted substeps, the first-order arms or the reverse channel.
- **Cell 5.** Passes both options into the config. It refuses a kernel whose imported model predates the switch.
- **Cell 6.** When either option is set, it logs per-layer state norms after every evaluation, on its own fixed batch (one line `>>> LN norms`). The line gives the median and the 90th percentile over tokens of $\lVert h - \bar{h} \rVert / \sqrt{d}$ at the end of each layer step, where $\bar{h}$ is the mean of $h$'s coordinates. It ends with the running count of eigensolve retries.
- **`debug/copy_split.py`.** Maps the tag parts back to the options, so the CPU readings rebuild the arm from its folder.

**The eigensolve retry.** A fine-tune without the projection raised in the low-rank modes' eigensolve ([The_Eigensolve_Off_the_Sphere.md](The_Eigensolve_Off_the_Sphere.md)). `cfc_baoab._gram_svd_desc` now retries a batched SVD that raises, first on the same matrices divided by their largest diagonal entry, then by the symmetric eigensolve. A batch the SVD solves keeps its bits.

**CPU checks on SR2-NP-L8's best checkpoint.** For the retry, the operator error compares the operator rebuilt from the returned modes, $U \mathrm{diag}(S^{2}) U^{\top}$, with $G G^{\top}$ formed in float64, relative to its largest entry ([The_Eigensolve_Off_the_Sphere.md](The_Eigensolve_Off_the_Sphere.md), §6).

| check | script | result |
| --- | --- | --- |
| the retry on the saved failing input: the as-coded SVD raises, the retry returns; the operator error | `debug/gram_fallback_check.py` | raised, solved by the first retry; operator error at most 1.8e-7, median 5.6e-8 |
| the retry where the SVD converges: logits on 4 windows and the gradient of one window, against the solve without the retry | same | bit-identical; no retry |
| defaults against HEAD: Cell 6's training loss, logits and the 51 gradients, through the seven methods the switch touches as they are at HEAD | `debug/projection_layers_check.py` (1) | bit-identical |
| every layer listed | same (2) | bit-identical to the default |
| `ln_readout` on a fully projected stack | same (3) | logits within 3.3e-6 relative, loss 5e-7 nats |
| the arm's configuration in eval mode, against the earlier patched ablation (projection removed at layers 1 to 7 by patching, LayerNorm before the head by hand; 8 windows) | same (4) | 5.881929874420166 nats, bit-equal |
| the arm's configuration in training mode | same (5) | loss and gradients finite; the same parameters receive gradients |
| layer checkpointing on against off, the arm's configuration | same (6) | gradients bit-identical |
| from scratch: the notebook's own Cells 0 to 5b build the arm, 30 steps at the peak learning rate, against the projected control from the same initial weights and batches; Cell 6's norm probe run once | `debug/projection_layers_smoke.py` | all steps finite, no eigensolve retry; losses within 0.0021 of the control's at every step (7.376 to 7.079 against 7.376 to 7.078); norms 0.97 to 1.00 at every layer, since at initialisation the forces and velocities are too small to move the radius; the probe printed its line and restored the layer step |

## 4. The readings

During the run, from Cell 6's log:

- the validation perplexity, paired with SR2-NP-L8's at every evaluation;
- the `LN norms` line: the state norm at each layer along training, and the retry count;
- the SCAF leak audits.

After the run, on the GPU, the standard cells as for SR2-NP-L8, each on the best checkpoint: 6b-7 (with layer checkpointing on, since it walks up to 32 steps with gradients), 6b-9, 6b-10, 6b-12, 6b-13, 7 and 8. Cells 6b-9 and 6b-12 replay the model's own layer step, so at layers 1 to 7 their projection share is zero by construction. Cell 6b-10 applies the projection to its forecasts only at the layers that have it.

After the run, on the CPU, on the best checkpoint:

1. **Settled perplexity**, the mean of the last three evaluations, against SR2-NP-L8's 49.27; the paired mean log ratio over the evaluations of the decay phase.
2. **The conservativity test** at all eight layers ([Causality_and_Conservativity_Checks.md](../depth_ladder/Causality_and_Conservativity_Checks.md#n-conservativity-test)). The forces are gradients whether or not the state is projected, so this is a check, not a call.
3. **The whole stack's per-layer flow** at $k = 2, 4, 8$ substeps per layer with the wells live (FLOW-C, on Cell 6b-7's 12 batches; `refinement_flow_confirmation.py ... factors=1,2,4,8 walks=flow`), against SR2-NP-L8's $P_4 = 0.20$ nats. In SR2-NP-L8 the projection ends every layer's step, so a flow through it is continuous only within a layer. In this arm the walk from layer 1 to layer 7 is a flow without interruption. Layer 0 keeps its projection, and in SR2-NP-L8 it carries most of $P_4$: with only layer 0 on its flow the penalty is 0.131 of the 0.200 nats, and with layer 0 as trained the stack from layer 1 on is 0.061 nats from the trained model ([Near_Flow_Criteria.md](../depth_ladder/Near_Flow_Criteria.md), §4.5). So $P_4$ falls below 0.10 only if layer 0's part shrinks too. The same script with `walks=none sub=8 flowlayers=0/1-7` separates the two parts, and is reported beside reading 3.
4. **The radial velocity and the norm per layer**, with `debug/no_layernorm_check.py`'s records, set against the trained SR2-NP-L8's.
5. **Refinement as trained** (Gate 3): the penalty $\Delta_{N}$, the log of the perplexity at $N$ steps over the perplexity at 8, of the walk refined to $N$ steps over the same depth, each step a full layer step with the context recomputed, at $N = 12, 16, 24$ (`refinement_flow_confirmation.py ... factors=1,1.5,2,3 walks=trained micro=1 detach`, on Cell 6b-7's 12 batches of $4 \times 512$ tokens), on this arm's best checkpoint and on SR2-NP-L8's, read the same way. Why: refined, SR2-NP-L8's walk projects after every one of its $N$ steps; this arm's projects only within layer 0's share. On the two-layer SR2, projecting once per layer's share instead of after every step halved the penalty at 4 and 8 steps ([The_Per_Layer_Flow_Test.md](../depth_ladder/The_Per_Layer_Flow_Test.md), §3.2). SR2-NP-L8's Cell 6b-7 gives 0.282, 0.647 and 1.471 nats at $N = 12, 16, 24$, and the CPU reading the same three numbers (run on 2026-12-10, `refinement_flow_confirmation_sr2-np-l8-0p5b-best-g3.json` in its results folder's `layernorm/`), so LR1's bound is 0.323 nats. At 0.53B it does not refine, although its layers 1 to 7 are close to their per-layer flows (median gap 0.092, orders 2.0 to 3.0; [Near_Flow_Criteria.md](../depth_ladder/Near_Flow_Criteria.md)).

**How the flow scripts treat the projection.** `refinement_flow_confirmation.py` replays the layer steps through the model's own `_fock_layer_step`, which calls the projection only at the layers in `ln_after_step_layers`. The script decides when a called projection acts (at the end of a layer's share under the per-layer flow), and the LayerNorm before the head goes through the same projection. So reading 3 and its split follow this arm's switch as they stand; this is read from the code and is checked on the arm's first checkpoint before the readings. `template_depth_test.py`, the per-layer gaps and fitted orders on the trunk's card, expects one projection per layer and measures each layer's step on the state just before it. On this arm it stops at its assertion. For the unprojected layers it has to take the step's output as that state before its per-layer table can be read.

## 5. Calls

**Proposed and confirmed by the author on 2026-12-09, before the launch.** The state norm is $\lVert h - \bar{h} \rVert / \sqrt{d}$ as Cell 6's `LN norms` line gives it (1 on the sphere). $P_4$ is the penalty in nats of the whole stack walked as the per-layer flow at 4 substeps per layer, against the trained walk (§4, reading 3).

| call | prediction | probability |
| --- | --- | ---: |
| LP1 | the run completes its 32,500 steps without a step skipped for a non-finite loss or gradient | 75% |
| LP2 | from step 2,500 on, at every evaluation, the median state norm at every layer lies between 0.5 and 2 | 75% |
| LP3 | settled perplexity at most 3% above SR2-NP-L8's, so at most 50.75 | 45% |
| LP4 | settled perplexity below SR2-NP-L8's 49.27 | 20% |
| LP5 | the flow penalty at 4 substeps per layer is at most half SR2-NP-L8's: at most 0.10 nats | 45% |

**LP1 to LP4 scored on 2026-12-10 from the training log (§6), LP5 from reading 3.** LP1 hit: all 32,500 steps ran, none was skipped, the watchdog never fired, and the largest gradient norm logged is 0.64. LP2 hit: from step 2,500 on, the median norm at every layer and evaluation lies between 0.78 (layer 5, step 32,000) and 1.82 (layer 7, step 6,500). LP3 hit: the settled perplexity is 50.09, 1.67% above SR2-NP-L8's 49.27 and within the bound of 50.75. LP4 missed: the arm is behind SR2-NP-L8 at every evaluation from step 2,500 on. LP5 hit: walked as the per-layer flow, the stack's penalty is 0.111, 0.071 and 0.069 nats at 2, 4 and 8 substeps per layer, against SR2-NP-L8's 0.312, 0.202 and 0.200; $P_4 = 0.071$ is 35% of SR2-NP-L8's.

**Refinement calls, proposed and confirmed by the author on 2026-12-10.** Written and confirmed before the run ended and before any of its checkpoints was read, but after its training log up to step 27,650 had been read (the paired perplexity and the kick's stability readings, §6). Readings 3 and 5 (§4), with both models read the same way on the same batches.

| call | prediction | probability |
| --- | --- | ---: |
| LR1 | the arm refines better: its Gate 3 penalty at N = 16 is at most half SR2-NP-L8's | 40% |
| LR2 | it refines outright one step up: its Gate 3 penalty at N = 12 is at most 0.10 nats | 25% |
| LR3 | layer 0 remains the main site: with only layer 0 on its per-layer flow (the split of reading 3) the penalty is at least 60% of the whole stack's at the same substep count | 65% |

For LR1: the projection is gone from seven of the eight layers' refined walk. Against it: layer 0 keeps it, and there the step moves farthest; the context and the quadratic are still re-taken at every refined step, and on the two-layer SR2 only the three switches together brought the penalty near zero (§3.2 of the note above); and from step 14,000 on the explicit kick runs past its stability limit, $\omega \Delta t \gt 2$, in more token-layer pairs than in SR2-NP-L8 (36 to 42 per cent against 27 to 30), so more of the trained step is a map that a finer step does not reproduce.

**LR1 to LR3 scored on 2026-12-10 (readings 3 and 5 on the best checkpoint, step 31,000).** The CPU's Gate 3 gives the same numbers as Cell 6b-7 for this arm too. The table gives the penalty $\Delta_{N}$ in nats.

| step count | 12 | 16 | 24 |
| --- | ---: | ---: | ---: |
| this arm | 0.528 | 0.898 | 1.379 |
| SR2-NP-L8 | 0.282 | 0.647 | 1.471 |

LR1 missed: the penalty at $N = 16$ is 0.898 nats, larger than SR2-NP-L8's 0.647, not at most half of it (0.323). LR2 missed: 0.528 nats at $N = 12$. LR3 hit: at 8 substeps, layer 0 alone on its flow costs 0.0461 nats, 66% of the whole stack's 0.0695; layers 1 to 7 together cost 0.0184 (layers 1 to 4 0.0009, layers 5 to 7 0.0183), against SR2-NP-L8's 0.061.

So within each layer the arm is three times closer to its flow than SR2-NP-L8, while the walk refined as trained, with the context and the modes re-taken at every step, is further from the trained model at 12 and 16 steps. Refined as trained, the walk also changes which layer covers which time: at 12 steps the even layers get $4/3$ of a layer's time and the odd ones $2/3$. [The_Plain_Arm_Readings.md](The_Plain_Arm_Readings.md) reads the gap between the two refinements.

## 6. The training run

The run went from 2026-12-09 to 2026-12-10 on an A100 80 GB: 32,500 steps in 74,312 seconds, 2.29 s per step with the evaluations, in one session without a resume. Its log, `L8_SR2-NP-0.5B_OWT_layernorm_on_layer0_32500steps_output.txt`, is in the arm's results folder (`..._xilive_sr2_ln0_ro_L8probe_...` under `notebooks/conservative_arch/scaleup/results/`).

**Perplexity, paired.** The gap is the log of the arm's perplexity over SR2-NP-L8's at the same step, on the same evaluation batches (§2).

| step | plain arm | SR2-NP-L8 | gap (nats) |
| ---: | ---: | ---: | ---: |
| 5,000 | 96.01 | 94.44 | +0.017 |
| 10,000 | 71.74 | 70.30 | +0.020 |
| 15,000 | 65.10 | 63.50 | +0.025 |
| 20,000 | 60.16 | 58.76 | +0.023 |
| 25,000 | 56.36 | 55.06 | +0.023 |
| 30,000 | 50.07 | 49.34 | +0.015 |
| 31,000 | 48.23 | 47.43 | +0.017 |
| 31,500 | 50.06 | 49.25 | +0.016 |
| 32,000 | 50.23 | 49.36 | +0.017 |
| 32,500 | 49.98 | 49.19 | +0.016 |

- The gap opened over the first 5,000 steps and stayed between 0.015 and 0.026 nats after that. Over the evaluations from step 2,500 on, its mean is 0.019 nats (standard deviation 0.005, 61 evaluations). Over the decay phase, where the learning rate falls after step 21,125, it is 0.020 nats (the 22 evaluations from step 22,000). The decay narrowed it, from about 0.025 at its start to 0.016 at the end.
- The settled perplexity, the mean of the last three evaluations, is 50.09, against SR2-NP-L8's 49.27: 1.67% higher, 0.017 nats.
- The best checkpoint is step 31,000's, at 48.23. SR2-NP-L8's best is at the same step, at 47.43. The dip is in both logs, so it comes from that evaluation's batches; the settled values are the comparison.

**State norms.** The median over the probe's tokens of $\lVert h - \bar{h} \rVert / \sqrt{d}$ at the end of each layer's step (Cell 6's `LN norms` line). Layer 0 is projected, so it reads 1.

| step | layer 0 | layer 1 | layer 2 | layer 3 | layer 4 | layer 5 | layer 6 | layer 7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,500 | 1.00 | 1.01 | 1.02 | 1.04 | 1.07 | 1.13 | 1.22 | 1.34 |
| 7,500 | 1.00 | 1.02 | 1.04 | 1.06 | 1.10 | 1.20 | 1.42 | 1.80 |
| 15,000 | 1.00 | 1.02 | 1.03 | 1.04 | 1.04 | 1.09 | 1.28 | 1.69 |
| 22,500 | 1.00 | 1.00 | 0.97 | 0.93 | 0.90 | 0.89 | 1.03 | 1.43 |
| 32,500 | 1.00 | 1.00 | 0.95 | 0.88 | 0.82 | 0.79 | 0.92 | 1.35 |

- In the stable phase the norm grows with depth, most at the last two layers. Layer 7's median peaked at 1.82 at step 6,500, and its 90th percentile at 2.21 at step 12,000.
- In the decay, layers 2 to 6 contracted below 1, so the middle of the stack ends inside the sphere: layer 5 lowest, at 0.79. Layer 7 stays outside it, at 1.35.
- No eigensolve retry was needed: the count is 0 at every evaluation.

**The kick's stability.** The share of token-layer pairs where the explicit low-rank kick's $\omega \Delta t$ exceeds 2, its stability limit (Cell 6's `[resonance]` line).

| step | plain arm | SR2-NP-L8 |
| ---: | ---: | ---: |
| 10,000 | 23.9% | 26.0% |
| 15,000 | 33.1% | 30.9% |
| 20,000 | 37.6% | 28.1% |
| 25,000 | 37.5% | 26.0% |
| 30,000 | 42.6% | 29.1% |
| 32,500 | 42.8% | 27.8% |

Up to step 13,000 the plain arm has no more pairs past the limit than SR2-NP-L8. From step 14,000 on it has more, 31 to 44 per cent against 24 to 31, and its share kept rising through the decay while SR2-NP-L8's stayed level. The median $\omega \Delta t$ ends at 1.89, against 1.63.

**SCAF audits.** All seven audits, every 5,000 steps and at step 32,500, gave CLEAN. At the six that report a leak tax, its size is at most $5 \times 10^{-7}$ nats. The audit at step 32,500 reports no perplexity (`nan`), as SR2-NP-L8's final audit does; its controls passed and its geometry tiers are clean.

## 7. What follows

The scenarios were written before the run. LP1 and LP3 hit, so the first holds.

- **LP1 and LP3 hit.** At 0.53B the projection at layers 1 to 7 is not needed for the perplexity: the arm pays 1.67% for removing it. The book's design section can say where the projection is needed: at layer 0, as the embedding's normaliser. The question then moves to 2B, and the confinement arm becomes optional.
- **LP5 hit, LR1 and LR2 missed.** Removing the projection brings each layer's walk close to its flow. The trained walk refined over the whole stack does not follow. The reading with one operation held at a time ([The_Plain_Arm_Readings.md](The_Plain_Arm_Readings.md), §3) finds three causes.
  - Layer 0's projection, repeated at each of its refined steps: held once, the penalty at 16 steps falls from 0.898 to 0.326 nats.
  - The context and the modes, re-taken at every step: with the projection held, they leave 1.247 nats at 24 steps. They must be held together; either alone is worse.
  - The layer that covers each step follows the hold mapping, which gives the layers unequal times at 12 steps.
- **Variable steps on this arm.** As written before the run, the arm was a candidate base for the 2B variable-step model if LR1 hit. LR1 missed, so it is not a candidate on those terms. The author approved instead a screen that removes the hold mapping's time distortion and trains the walk to agree with itself across step counts. That screen is two branches of this arm from step 22,500: [The_Depth_Knob_Screen.md](../depth_ladder/The_Depth_Knob_Screen.md). The three-probe screen sketched here before the run (variable steps on SR2-NP-L8 and on this arm, targeted substeps on layer 0) is set aside until that screen reports.

## 8. Cost

SR2-NP-L8 ran at 2.42 s per step on an 80 GB A100 without layer checkpointing, evaluations included, so 32,500 steps take about 22 hours: one Colab session. The arm ran at 2.29 s per step, 20.6 hours. The arm adds only one forward of $4 \times 512$ tokens per evaluation. On a 40 GB card with layer checkpointing (3.58 s per step) it takes about 32 hours, two sessions.
