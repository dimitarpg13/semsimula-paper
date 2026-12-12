# The Velocity Across a Change of Step Length

**Status (2026-12-12).** A fault in the model's depth-knob walk, found by the depth-knob theory check ([depth_knob_theory/](depth_knob_theory/README.md), part 7) and confirmed on the CPU. The fix is applied (§6), and arm KB, stopped at about step 27,000, is to be relaunched from step 22,500 on the corrected walk (§7). The fault was in the walk arm KB trained on and arm KB-KE would have trained on, and in the targeted per-layer substeps of the 2B plan's next probe. It was never in any trained model's own walk, in variable-step training, in the per-layer flow at a uniform substep count, or in the CPU flow readings.

## Contents

1. [Definitions](#1-definitions)
2. [The problem](#2-the-problem)
3. [Where it acts](#3-where-it-acts)
4. [The check](#4-the-check)
5. [Results](#5-results)
6. [The fix](#6-the-fix)
7. [What it means](#7-what-it-means)
8. [Files](#8-files)

## 1. Definitions

The trained integrator carries each token's velocity $v$ from one step to the next implicitly, as a shifted position (`parf/cfc_baoab.py`, `encode_velocity` and `decode_velocity`):

$$h_{\mathrm{prev}} = h - \Delta t v \quad \text{(encode)}, \qquad v = \frac{h - h_{\mathrm{prev}}}{\Delta t} \quad \text{(decode)} .$$

A step decodes the velocity it receives with its own step length $\Delta t$ (`parf/model_parf_multixi.py`, `_layer_step_langevin_core`) and encodes the velocity it hands on with the same length. When consecutive steps have the same length, the velocity passes unchanged.

## 2. The problem

When the step length changes from $\Delta t_{\mathrm{old}}$ to $\Delta t_{\mathrm{new}}$ between two steps and $h_{\mathrm{prev}}$ is handed on unchanged, the second step decodes

$$\frac{h - h_{\mathrm{prev}}}{\Delta t_{\mathrm{new}}} = \frac{\Delta t_{\mathrm{old}}}{\Delta t_{\mathrm{new}}} v ,$$

the velocity scaled by the ratio of the lengths. To carry the velocity unchanged, $h_{\mathrm{prev}}$ must be re-encoded for the new length:

$$h_{\mathrm{prev}} \leftarrow h - (h - h_{\mathrm{prev}}) \frac{\Delta t_{\mathrm{new}}}{\Delta t_{\mathrm{old}}} .$$

`split_stack` (`scaleup/debug/refinement_ln_linearisation_split.py`), the walk the CPU flow readings run, does exactly this, and `refinement_flow_confirmation.py` checks that the velocity across the change is the same to $10^{-5}$. The model's own loop in `_stack_forward` (`parf/model_fock_parf_multixi.py`) does not, and neither does `_flow_layer`.

## 3. Where it acts

| walk | step lengths | affected |
| --- | --- | --- |
| every trained model's own walk | all equal | no |
| variable-step training and Gate 3 (`stack_steps`) | all equal, layer 0's included; the walk starts at rest | no |
| the per-layer flow at one substep count for every layer (`substeps_per_layer`, FLOW-C) | all equal | no |
| the CPU flow readings on some of the layers (`flowlayers=`, `split_stack`) | change between layers, re-encoded | no |
| the depth-knob walk (`depth_walk`): arms KB and KB-KE, Cell 6, the knob probe, `knob=` readings | layer 0 at the trained length, then N steps of 7/N times it | yes: the walk's first step reads the velocity divided by 7/N |
| the targeted per-layer substeps (`layer_substeps`, `_flow_layer`) on some of the layers | a substepped layer's k substeps of 1/k the length, between trained steps | yes: k times the velocity entering the layer, 1/k times leaving it |

For the depth-knob walk the factor is $N / 7$: 0.571 at 4 steps, 0.714 at 5, 1 at 7, 2 at 14, 3 at 21, 4 at 28 and 8 at 56. The trained count is the one count the fault leaves alone, which is why the check that the walk at 7 is the trained model bit for bit ([The_Depth_Knob_Screen.md](The_Depth_Knob_Screen.md), §4, check 1) passed. No check compared the velocity across layer 0 and the walk.

## 4. The check

**What.** Two readings on SR2-NP-L8-LN0 at step 22,500, the branch point of arms KB and KB-KE:

1. the velocity layer 0 hands on, decoded with layer 0's length, against the velocity the walk's first step decodes with its own, at 4, 5, 14, 28 and 56 steps;
2. the walks as the model runs them and with $h_{\mathrm{prev}}$ re-encoded, at 4, 5, 7, 14, 28, 56 and 112 steps: the cross-entropy, and the relative end-state distance between successive doublings, $D(N, 2N)$ ([depth_knob_theory/01_Definitions_and_Notation.md](depth_knob_theory/01_Definitions_and_Notation.md), §1.7). For a family of walks of order $p$ it falls by a factor $2^{p}$ from one doubling to the next; for a family that does not converge it does not fall.

**From which data.** The first of Cell 6b-7's batches (seed 20260920), its first two sequences cut to 256 tokens: 512 tokens. This is a diagnosis. The theory check's readings on all 24,576 tokens of the 12 batches, with and without the re-encode, are in [depth_knob_theory/07_The_Check_on_the_Plain_Arm.md](depth_knob_theory/07_The_Check_on_the_Plain_Arm.md).

**How.** A wrapper on the model's `_fock_layer_step` records each step's length, its input state and $h_{\mathrm{prev}}$, and its outputs. In the re-encoded runs it re-encodes $h_{\mathrm{prev}}$ by §2's formula wherever the length changes. The walks run under `no_grad` through `_stack_forward` with `model.depth_walk = N`. At 7 steps every step has the trained length, so the two runs must agree bit for bit.

**Why.** Reading 1 confirms the scaling of §2 on the model's own code. Reading 2 measures how much of the walks' failure to converge the fault explains.

## 5. Results

**The check.** At 7 steps the two runs agree bit for bit (largest difference 0).

**Reading 1.** The velocity the walk's first step reads, divided by the velocity layer 0 hands on:

| steps | 4 | 5 | 14 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: |
| as the model runs it | 0.5714 | 0.7143 | 2.0000 | 4.0000 | 8.0000 |
| re-encoded | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

The fault is exactly the factor $N / 7$ of §3.

**Reading 2.** Cross-entropy in nats on the 512 tokens:

| steps | 4 | 5 | 7 | 14 | 28 | 56 | 112 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| as the model runs it | 4.879 | 4.725 | 4.530 | 4.951 | 7.094 | 7.859 | 8.146 |
| re-encoded | 4.776 | 4.670 | 4.530 | 4.587 | 4.594 | 4.606 | 4.616 |

The end states between successive doublings:

| doubling | 7 to 14 | 14 to 28 | 28 to 56 | 56 to 112 |
| --- | ---: | ---: | ---: | ---: |
| D, as the model runs it | 0.544 | 0.885 | 0.532 | 0.499 |
| D, re-encoded | 0.205 | 0.087 | 0.056 | 0.033 |

**Reading 3, on more tokens.** The theory check ([depth_knob_theory/07_The_Check_on_the_Plain_Arm.md](depth_knob_theory/07_The_Check_on_the_Plain_Arm.md), §7.1) reads both walks on Cell 6b-7's 12 batches, 24,576 tokens. The penalty against the trained walk, in nats:

| steps | 4 | 5 | 10 | 14 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| as the model runs it | 0.367 | 0.091 | 0.060 | 0.350 | 1.635 | 2.365 | 3.094 |
| re-encoded | 0.265 | 0.067 | 0.021 | 0.029 | 0.033 | 0.043 | 0.055 |

The standard errors over the 12 batches are 0.002 to 0.016 re-encoded and 0.004 to 0.086 as the model runs it.

- **As the model runs it, the walks do not converge.** $D$ stays between 0.5 and 0.9 over four doublings and the loss climbs to 8.1 nats, the perplexity from 93 at 7 steps to about 3,450 at 112.
- **Re-encoded, they converge, at an order of about 1 or a little below.** On reading 2's tokens $D$ falls by 2.4, 1.5 and 1.7 per doubling, and the loss settles: 4.587 at 14 steps, 4.616 at 112. On reading 3's, the order is 1.1 from 7 to 14 steps and 0.7 from 14 to 28 (part 7, §7.7). The family has a limit, the flow of §1.2 of the theory's part 1.
- **Re-encoded, the plain arm is already close to a knob at the coarse end.** Before any training on the walk, 4 and 5 steps cost 0.265 and 0.067 nats and 14 steps 0.029, on reading 3's tokens. As the model runs it, 14 steps cost 0.350. The loss rises slowly with the count above 7, toward the flow: the trained count is the best, as Corollary 5a of the theory's part 4 says of a model trained at one count.

So the walks' failure to converge on the plain arm ([depth_knob_theory/07_The_Check_on_the_Plain_Arm.md](depth_knob_theory/07_The_Check_on_the_Plain_Arm.md)) is the fault, not the dynamics. The long, straight paths of the walks at 28 and 56 steps (the endpoint term 93 and 96 per cent of the kinetic energy) are tokens leaving layer 0 four and eight times too fast.

## 6. The fix

Applied on 2026-12-12. In `parf/model_fock_parf_multixi.py`:

1. In `_stack_forward`'s loop, remember the previous step's length and, where the length changes, re-encode $h_{\mathrm{prev}}$ by §2's formula before the step.
2. In `_flow_layer`, re-encode on entering the substepped layer (length $\Delta t$ to $\Delta t / k$) and on leaving it ($\Delta t / k$ to $\Delta t$).
3. A switch `model.reencode_velocity`, on by default. Off reproduces the walks as they ran before the fix, which a reading of arm KB's checkpoint as trained needs.

The re-encode is outside the step, so layer checkpointing is unaffected, and at the trained count, and in every walk of §3 marked "no", it never acts: those runs stay bit for bit as they are.

**The notebook.** Cell 0's `KNOB_REENCODE_VELOCITY`, True by default, sets the switch in Cell 6 and adds `vr` to the end of the knob's tag token. The relaunch of arm KB is `kb14c4-5w0p3b1r1000vr`, a folder of its own, into which Cell 1d stages SR2-NP-L8-LN0's step-22,500 checkpoint afresh. False gives arm KB's old token, `kb14c4-5w0p3b1r1000`, and its folder. Cell 6 has no default for the name, so a Cell 0 from before the fix stops there instead of resuming arm KB's folder with the fix on.

**The scripts.** `depth_knob_theory_check.py` and `depth_walk_velocity_check.py` set the model's switch (`reencode=1`, now the default, or `reencode=0`), and fall back to their wrapper on an older model file. `refinement_flow_confirmation.py` takes `reencode=0` with `knob=` for the walk as it ran before.

**Checked on 2026-12-12** with `depth_walk_velocity_check.py` on SR2-NP-L8-LN0's step-22,500 checkpoint, through the model's switch. With the switch off, every number of §5's readings 1 and 2 comes back unchanged. With it on, the walk at 7 steps is the trained model bit for bit, and at 4, 5, 14 and 56 steps the model's re-encode agrees bit for bit with the wrapper that part 7 of the theory used (its section 3). The fix therefore changes no reading of part 7.

## 7. What it means

- **Arm KB is training on the faulty walk.** Its fine walk at 14 steps starts every token at twice its velocity after layer 0, and its coarse walks at 4 and 5 steps at 0.57 and 0.71 times it. The factors differ by count and layer 0 is shared by all of them, so the only way the weights can undo the fault for every count at once is to bring the tokens out of layer 0 nearly at rest, which changes the model's dynamics in its own right. The walks KB trains are not discretisations of one system, which the knob's premise and the theory's asymptotic results need (part 4 of the theory). KB's calls were written for this walk; whatever KB scores, it scores a different scheme from the one designed.
- **The screen's baseline and its design decisions rest on the faulty walk.** The baseline of [The_Depth_Knob_Screen.md](The_Depth_Knob_Screen.md), §5.1 (0.350 nats at 14 steps, 1.635 at 21), the choice of 14 as the fine count to avoid the 21-step walk's 1.6 nats, the ramp on the KL weight for a teacher 0.35 nats behind, and $\lambda$ for arm KB-KE set from the faulty walk's kinetic energy. Re-encoded, the 14-step walk is 0.029 nats behind and the 21-step walk 0.033 (reading 3).
- **The targeted-substep probe** of [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.5, has the same fault on entering and leaving each substepped layer. As designed it substeps layer 0, which starts at rest, so the entry is unaffected and the fault is at the exit: layer 1 would receive a half and a quarter of layer 0's velocity at 2 and 4 substeps. It has not run.
- **What it does not touch:** every trained model, variable-step training and its probe, FLOW-C and FLOW-R, and every `flowlayers=` reading, including the per-layer attributions of [Near_Flow_Criteria.md](Near_Flow_Criteria.md) and of the variable-step probe.

**The options for arm KB, for the author.**

1. **Stop KB, apply the fix, and relaunch from step 22,500** after a fresh look, on the corrected baseline (reading 3, and part 7 of the theory), at the fine count, the ramp and $\lambda$. The 10,000 steps cost about 25 A100 hours again.
2. **Let KB finish** as a screen of the faulty walk, read its checkpoint both as trained and re-encoded, and apply the fix before KB-KE. The run says little about the designed scheme.

Option 1 is the recommendation. The corrected baseline already shows the plain arm near a knob at the coarse end, which makes the designed screen both cheaper to read and more informative than the faulty one.

**Decided by the author on 2026-12-12: option 1.** Arm KB was stopped at about step 27,000. What it did on the faulty walk is recorded in [The_Depth_Knob_Screen.md](The_Depth_Knob_Screen.md), §5.3: the coarse walks levelled with the 7-step walk within 1,500 steps, while the 14-step walk stayed behind and 21 and 28 steps still diverged. The relaunch keeps the confirmed settings, with the calls' probabilities revised for the corrected walk (same note, §6).

## 8. Files

- The check: `notebooks/conservative_arch/scaleup/debug/depth_walk_velocity_check.py` (two threads, 2.6 GB, about 9 minutes on the CPU beside another job).
- Its output: `notebooks/conservative_arch/scaleup/results/<SR2-NP-L8-LN0 tag>/depth_knob/depth_walk_velocity_check_output.txt`.
- The theory check, re-encoded by default (`reencode=0` for the walk as it ran before the fix): `scaleup/debug/depth_knob_theory_check.py`.
