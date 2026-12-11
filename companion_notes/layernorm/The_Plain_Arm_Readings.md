# SR2-NP-L8-LN0 After the Run: The Readings

**Status (2026-12-10).** All readings are on the best checkpoint (step 31,000) of [SR2-NP-L8-LN0](The_Plain_Arm_From_Scratch.md), against SR2-NP-L8's best checkpoint (also step 31,000). The calls they score (LP5, LR1 to LR3) are scored in that note's §5.

## Contents

1. [What was read](#1-what-was-read)
2. [Two refinements of the same walk](#2-two-refinements-of-the-same-walk)
3. [Which re-taken operation costs the refinement](#3-which-re-taken-operation-costs-the-refinement)
4. [Stiffness and the kick](#4-stiffness-and-the-kick)
5. [Forecastability and the velocity](#5-forecastability-and-the-velocity)
6. [The step and the projection](#6-the-step-and-the-projection)
7. [Checks](#7-checks)
8. [What the readings say](#8-what-the-readings-say)

## 1. What was read

**On the GPU,** in a diagnostics-only session on an A100 40 GB (Cell 6 skipped), the standard cells on the best checkpoint: 6b-7, 6b-9, 6b-10, 6b-12, 6b-13 and 7. Their outputs are in the arm's results folder, `notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_..._sr2_ln0_ro_..._noattn/`, beside SR2-NP-L8's in its own folder.

**On the CPU,** with `debug/refinement_flow_confirmation.py` on Cell 6b-7's 12 fixed validation batches of $4 \times 512$ tokens (seed 20260920), the outputs in the results folder's `layernorm/`:

- the walk refined as trained (`walks=trained factors=1,1.5,2,3 micro=1 detach`, stem `sr2-np-l8-ln0-best-g3`);
- the per-layer flow at 2, 4 and 8 substeps per layer (`walks=flow factors=1,2,4,8`, stem `-flow`);
- the per-layer flow on groups of layers at 8 substeps, the other layers as trained (`walks=none sub=8 flowlayers=0/1-4/5-7/1-7`, stem `-split`).
- the walk refined as trained with one per-step operation held per layer share, on both models (`walks=lnonce,quadfrozen,xifrozen`, stem `-switches`; §3).

The penalty $\Delta_{N}$ is the log of a ratio of two perplexities on those batches, in nats: the walk's at $N$ steps over the trained depth $T = 8$, over the trained walk's. The trained walk's perplexity there is 48.58 for SR2-NP-L8-LN0 and 47.81 for SR2-NP-L8.

**The projection** is the LayerNorm without gain or bias that ends a layer's step at the layers that have one (`_project` in `parf/model_parf.py`, `F.layer_norm` over the $d$ coordinates). It subtracts the mean of the state's coordinates and rescales the result to norm $\sqrt{d}$, so the state lands on the centred sphere of radius $\sqrt{d}$. The velocity is not projected. In SR2-NP-L8 every layer's step ends with it; in SR2-NP-L8-LN0 only layer 0's does, and the same LayerNorm is applied once more to the final state before the read-out head. Applied twice in a row it changes nothing. In a refined walk it acts after each step, also between two steps of the same layer, and the next step then starts from the moved state with the velocity unchanged.

**Also on the CPU,** `debug/no_layernorm_check.py ... windows=8` on 8 validation windows of 512 tokens, as it was run on SR2-NP-L8: what the projection does at each layer, the velocity's direction, and the cost of removing the projection at each layer (§6; `no_layernorm_sr2-np-l8-ln0-best.json` in `layernorm/`). Then the causality and conservativity checks (§7).

## 2. Two refinements of the same walk

The two readings refine the same trained walk in two ways.

**Refined as trained (Gate 3).** The walk takes $N$ full layer steps of $\Delta t = 8/N$. Each step re-takes everything the trained step computes: the context channels $\xi$, $V_\theta$'s low-rank quadratic (the modes the integrator solves exactly), the explicit kick at the remaining force, and the projection where the layer has one. Step $j$ uses the weights of layer $\lfloor 8j/N \rfloor$, the hold mapping of Cell 6b-7 (`_fom_policy_index`) and of the model's own `stack_steps`.

**Per-layer flow.** Each layer's share of $T$ is integrated with $k$ substeps of $1/k$. The context and the quadratic are taken once, at the share's first substep, the kick is re-taken at every substep, and the projection acts once, at the share's end. It is the model's own `substeps_per_layer` mode.

| step count | 4 | 6 | 12 | 16 | 24 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SR2-NP-L8-LN0 | 2.342 | 0.633 | 0.528 | 0.898 | 1.379 | 1.717 |
| SR2-NP-L8 | 3.029 | 1.089 | 0.282 | 0.647 | 1.471 | 2.062 |

Refined as trained, the penalty $\Delta_{N}$ in nats. Cell 6b-7 on the GPU; the CPU reading gives the same numbers at 12, 16 and 24 steps for both models.

| substeps per layer | 2 | 4 | 8 |
| --- | ---: | ---: | ---: |
| SR2-NP-L8-LN0 | 0.111 | 0.071 | 0.069 |
| SR2-NP-L8 | 0.312 | 0.202 | 0.200 |

The per-layer flow, the penalty in nats at $N = 16, 32, 64$. SR2-NP-L8's row is from [Flow_Retention_Along_Training.md](../depth_ladder/Flow_Retention_Along_Training.md), step 31,000.

![Gate 3 and the per-layer flow, both models](../figures/layernorm/plain_refinement.png)

The penalty against the step count, log scales. Solid: refined as trained; it is 0 at the trained $N = 8$, off the log axis, so each curve is drawn in two pieces. Dashed: the per-layer flow, at $N = 8k$. Blue SR2-NP-L8-LN0, orange SR2-NP-L8. Script: `figures/_make_plain_arm_figs.py`.

**The per-layer flow.** Without the projection at layers 1 to 7, the walk is three times closer to its per-layer flow: 0.069 nats at 8 substeps against 0.200. Both models have converged by 4 substeps, so 0.069 is the distance between the trained walk and the flow it discretises. The split at 8 substeps places it:

| layers on their flow | SR2-NP-L8-LN0 | SR2-NP-L8 |
| --- | ---: | ---: |
| layer 0 | 0.0461 | 0.131 |
| layers 1 to 4 | 0.0009 | 0.0097 |
| layers 5 to 7 | 0.0183 | 0.055 |
| layers 1 to 7 | 0.0184 | 0.061 |
| all eight | 0.0695 | 0.200 |

The penalty in nats, the other layers one trained step each. SR2-NP-L8's rows from [Near_Flow_Criteria.md](../depth_ladder/Near_Flow_Criteria.md), §4.5.

Layer 0, which keeps its projection, carries two thirds of the total (LR3). Layers 1 to 4 are on their flow to within $10^{-3}$ nats. What remains of layers 1 to 7 sits in layers 5 to 7, where the steps are largest (§6) and the stiffest modes are past the explicit limit (§4).

**Refined as trained.** Here SR2-NP-L8-LN0 is worse at 12 and 16 steps and better at every other count. At 4 and 6 steps, coarser than trained, its penalty is 0.69 and 0.46 nats lower. At 24 and 32 steps it is 0.09 and 0.35 nats lower. In both models the penalty grows with $N$ above 12: refined as trained, neither walk refines.

The two readings differ in what they re-take. The per-layer flow holds the context and the quadratic over a layer's share, and the walk then converges. The refined walk re-takes both at every step, and it also changes which time each layer covers. At $N = 12$ the hold mapping gives layers 0, 2, 4 and 6 two steps each and layers 1, 3, 5 and 7 one, so the even layers run for $4/3$ of their trained time and the odd ones for $2/3$. At $N = 16$ every layer gets two steps and its trained time, so the distortion is absent there, yet the penalty is larger (0.898 against 0.528). Re-taking the context and the quadratic is then the larger cost, and the comparison with SR2-NP-L8 says it is larger without the projection. §3 separates the operations.

**Gate 1, the velocity reset.** Reset to zero at every layer boundary, the velocity costs 1.505 nats (perplexity 48.58 to 218.63), against 1.071 in SR2-NP-L8 (47.81 to 139.59). Without the projection, more of the trained computation is carried by the velocity from layer to layer.

## 3. Which re-taken operation costs the refinement

The walk refined as trained re-takes at every step three operations that the per-layer flow takes once per layer share. Each was held alone, with the other two re-taken at every step, on both models at 12, 16 and 24 steps (`walks=lnonce,quadfrozen,xifrozen factors=1,1.5,2,3 micro=1 detach` on the batches of §1, stems `sr2-np-l8-ln0-best-switches` and `sr2-np-l8-0p5b-best-switches` in each model's `layernorm/`):

- the projection, applied once at the share's end (in SR2-NP-L8-LN0 only layer 0 has one);
- $V_\theta$'s low-rank quadratic, its operator and its expansion point taken at the share's first step;
- the context channels $\xi$, taken at the share's first step.

All three held together are the per-layer flow. At $N = 8$ each share is one step, so every walk is the trained model; the script checks this bit for bit. At 16 and 24 steps every layer gets the same number of steps. At 12 the hold mapping gives the even layers two steps and the odd layers one (§2).

| held per layer share | model | 12 steps | 16 steps | 24 steps |
| --- | --- | ---: | ---: | ---: |
| nothing (as trained) | SR2-NP-L8-LN0 | 0.528 | 0.898 | 1.379 |
| | SR2-NP-L8 | 0.282 | 0.647 | 1.471 |
| the projection | SR2-NP-L8-LN0 | 0.533 | 0.326 | 1.247 |
| | SR2-NP-L8 | 0.255 | 0.295 | 0.654 |
| the quadratic | SR2-NP-L8-LN0 | 3.348 | 1.063 | 1.162 |
| | SR2-NP-L8 | 2.567 | 1.200 | 1.907 |
| the context | SR2-NP-L8-LN0 | 1.839 | 2.040 | 1.989 |
| | SR2-NP-L8 | 0.532 | 0.814 | 2.012 |
| all three (the per-layer flow) | SR2-NP-L8-LN0 | | 0.111 | |
| | SR2-NP-L8 | | 0.312 | |

The penalty $\Delta_{N}$ in nats. All three held at 16 steps is the per-layer flow at 2 substeps per layer (§2).

![The walk with one operation held, both models](../figures/layernorm/plain_switches.png)

One panel per walk, the penalty against the step count on a log scale. The last panel is the per-layer flow at 2, 4 and 8 substeps per layer. Blue SR2-NP-L8-LN0, orange SR2-NP-L8. Script: `figures/_make_plain_arm_figs.py`.

- **The projection is the only operation whose repetition costs on its own.**
  - In SR2-NP-L8, projecting once per share instead of after every step lowers the penalty from 0.647 to 0.295 nats at 16 steps and from 1.471 to 0.654 at 24. At 12 it barely moves (0.282 to 0.255): there the hold mapping's unequal times dominate.
  - In SR2-NP-L8-LN0, holding layer 0's projection lowers the penalty at 16 steps from 0.898 to 0.326, and at 12 and 24 by at most 0.13.
- **With the projection held, SR2-NP-L8 refines at least as well as SR2-NP-L8-LN0:** 0.295 against 0.326 nats at 16 steps, 0.255 against 0.533 at 12, and 0.654 against 1.247 at 24. For the whole-stack refinement, training without the projection at layers 1 to 7 gained nothing that holding SR2-NP-L8's projection once per share does not give without retraining. At 24 steps, with the context and the quadratic re-taken at every step, SR2-NP-L8-LN0's walk is further from its trained model.
- **The quadratic and the context have to be held together.** Each held alone makes the walk worse than re-taking both, in both models: holding the quadratic costs 2.6 to 3.3 nats at 12 steps, holding the context up to 2.0. Held together with the projection they give the per-layer flow, which converges (§2). The two-layer SR2 showed the same pattern ([The_Per_Layer_Flow_Test.md](../depth_ladder/The_Per_Layer_Flow_Test.md), §3.2).
- **Why the held quadratic fails.** The kick is the full force at the current state minus the held quadratic's force there (`_layer_step_langevin`, `model_parf_multixi.py`), so the force at each step is still exact. What changes is the split between the exact flow and the explicit kick.
  - The difference between the current stiff curvature and the held one moves from the exact flow into the kick, including the change the re-taken context makes to that curvature. Many of these modes are past the explicit bound (§4).
  - On the two-layer SR2 the failure was read as the projection moving the state out of the held quadratic's range. SR2-NP-L8-LN0 has no projection at layers 1 to 7 and fails as badly, so the stiff difference carried by the explicit kick is the likelier cause.
  - With the context held as well, the held quadratic belongs to the same force the kick sees, and only the state's move within the share separates them.
- **For the depth-knob screen.** The screen's walk keeps layer 0 as its one trained step and refines layers 1 to 7 only ([The_Depth_Knob_Screen.md](../depth_ladder/The_Depth_Knob_Screen.md)). On SR2-NP-L8-LN0 it therefore re-projects nowhere: the cost that holding the projection removes here is absent from it by design. What remains for it is the context and the quadratic re-taken at every step. With layer 0's projection held, SR2-NP-L8-LN0's walk still costs 0.326 nats at 16 steps and 1.247 at 24, against SR2-NP-L8's 0.295 and 0.654.

## 4. Stiffness and the kick

Cell 6b-13 reads $\omega \Delta t$ for every token, coordinate and layer at the trained step, where $\omega$ is the frequency of a mode of $V_\theta$'s quadratic. Past 2, an explicit integrator would amplify the mode; the low-rank integrator solves those modes exactly, so the reading measures stiffness, not instability. The kick share is the median over tokens of $\lVert h_{\mathrm{nk}} - h \rVert / \lVert h - h_{\mathrm{in}} \rVert$, where $h$ is the step's output and $h_{\mathrm{nk}}$ the same step's output with the explicit kick at the remaining force set to zero: how much of the step the kick carries.

![Stiffness and the kick share by layer](../figures/layernorm/plain_layers.png)

Left: the share of readings with $\omega \Delta t \gt 2$, by layer (Cell 6b-13; 131,072 readings). Right: the kick share at the trained step, by layer (`refinement_flow_confirmation.py`, first batch). Blue SR2-NP-L8-LN0, orange SR2-NP-L8.

Overall, 42.2% of SR2-NP-L8-LN0's readings are past 2, against 29.0%. The median $\omega \Delta t$ is 1.88 against 1.63. Layer 0 is past 2 everywhere in both. Without the projection, layers 3 to 7 are stiffer: 48 to 66% past 2 at layers 3 to 5 against 26 to 42%, and 21% against 2.4% at layer 7. The modes the integrator solves exactly carry more of the step, so the kick carries less: its share is lower at six of the eight layers (0.12 to 0.26 against 0.14 to 0.31), and at layer 0 it falls from 0.24 to 0.14.

## 5. Forecastability and the velocity

Cell 6b-10 compares the trajectory with a matched GPT-2 (same width, 8 blocks) on 3 batches of $4 \times 512$ tokens.

| reading | SR2-NP-L8-LN0 | SR2-NP-L8 | GPT-2 |
| --- | ---: | ---: | ---: |
| tangential direction coherence, layers 1 to 7 | 0.751 | 0.833 | 0.195 |
| forecast error from the true velocity | 0.383 | 0.430 | |
| forecast error, finite difference, layers 2 to 7 | 0.507 | 0.542 | |
| inertial fraction | 0.86 | 1.77 | |
| perturbation growth per step | 0.997 | 0.955 | 0.979 |

The forecast error at a layer compares the next state $h'$ with the forecast $h + v \Delta t$, where $h$ is the state, $v$ the model's velocity or its finite difference, and $s = h' - h$ the step taken. It is $\lVert h' - h - v \Delta t \rVert / \lVert s \rVert$. 0 means the velocity predicts the step, and 1 means it does no better than standing still. The inertial fraction is $\lVert v \Delta t \rVert / \lVert s \rVert$.

- **The velocity forecasts better.** The true velocity predicts the next step to 0.383 of its size, against 0.430. The finite-difference forecast agrees from layer 2 on (0.507 against 0.542).
  - The cell's mean over all layers, 1.601, includes layer 1 at 8.16. There the finite difference is the embedding's step onto the sphere, which the unprojected layer 1 does not repeat. It is an artefact of the reading at the one projected layer.
- **The steps are less inertial.** The inertial fraction falls from 1.77 to 0.86. In SR2-NP-L8 the velocity carries the state further than the step it takes, and the projection pulls it back. Here the velocity is close to the step's own size.
- **Perturbations are no longer damped.** A small perturbation of the embedding keeps its relative size through the stack: 0.997 per step, against 0.955 in SR2-NP-L8 and 0.979 in GPT-2. The cell's registration asks the Fock model to be at or below GPT-2. SR2-NP-L8 is; SR2-NP-L8-LN0 is not.
  - The projection contracts radial perturbations at every layer, and that contraction is gone at layers 1 to 7.
- **Direction coherence stays high but falls.** Successive steps point the same way: tangential coherence 0.751 against 0.833, both far above GPT-2's 0.195.

## 6. The step and the projection

Cell 6b-9 replays every layer step and compares it with the damped geodesic step of $V_\theta$ alone. In SR2-NP-L8 the deflection from that step, as a fraction of the step, is 1.77 to 2.20 at layers 1 to 4: the projection moves the state about twice as far as the step itself. In SR2-NP-L8-LN0 the deflection is 0 at layers 1 to 7, because there is no projection there and no pair force; at layer 0 it is 0.88, against 0.77. Cell 6b-12, the per-token deflection, reads the same zeros by construction.

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SR2-NP-L8-LN0 | 5.07 | 0.111 | 0.135 | 0.170 | 0.213 | 0.333 | 0.572 | 0.671 |
| SR2-NP-L8 | 5.72 | 0.117 | 0.113 | 0.125 | 0.155 | 0.259 | 0.423 | 0.518 |

The step relative to the state per layer: the median over tokens of the step's norm over the norm of the state it starts from (Cell 6b-9).

Layer 0's step is the embedding's move onto the sphere, five times the embedding's own size in both models. From layer 2 on, SR2-NP-L8-LN0's steps are 19 to 37% larger relative to the state. They grow with depth in both models and are largest at layers 5 to 7, where the per-layer flow's remainder sits (§2).

**The velocity's direction.** `no_layernorm_check.py` reads, at each layer, the velocity $v$ the next layer receives against the state $h$ the layer hands on. Its radial cosine is $\lvert v \cdot h \rvert / (\lVert v \rVert \lVert h \rVert)$: 1 for a velocity that points out of or into the sphere, 0 for one that moves along it.

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SR2-NP-L8-LN0 | 0.30 | 0.25 | 0.39 | 0.37 | 0.28 | 0.11 | 0.52 | 0.78 |
| SR2-NP-L8 | 0.77 | 0.81 | 0.80 | 0.88 | 0.83 | 0.66 | 0.58 | 0.68 |

The radial cosine of the velocity by layer, the median over tokens.

In SR2-NP-L8 the velocity points mostly out of the sphere, and the projection cancels the radial move it makes at every layer. That is the inertia §5 reads: the velocity carries the state further than the step, and the projection pulls it back. Trained without the projection at layers 1 to 7, the model's velocity moves along the sphere at layers 1 to 5 (cosine 0.11 to 0.39). Only at layers 6 and 7, where the state's norm grows again (the state-norm table of [The_Plain_Arm_From_Scratch.md](The_Plain_Arm_From_Scratch.md), §6), does it turn outward.

**Removing the one projection.** The same script removes the projection at one layer at a time and reads the penalty $\ln(\mathrm{PPL}/\mathrm{PPL}_{\mathrm{trained}})$ in nats. In SR2-NP-L8-LN0, removing it at layer 0 costs 3.88 nats, against 1.62 in SR2-NP-L8. At layers 1 to 7 the cost is 0 by construction, since nothing is projected there; in SR2-NP-L8, removing all seven costs 1.87 nats. A LayerNorm on the embedding in place of layer 0's projection costs 2.08 nats. The model now leans on its one projection more than SR2-NP-L8 leaned on the same one.

## 7. Checks

- **Causality** (`debug/causality_check_checkpoint.py ... sr2 nophi L8 ln0ro`, the option added for this arm): future perturbation 0 at every cut, batch independence 0, prefix-only scoring within $3 \times 10^{-5}$ of the full forward (leak tax $-6 \times 10^{-7}$ nats). Clean. Validation perplexity on the local cache 49.66. Output: `causality_check_output.txt` in the results folder.
- **Conservativity** (`debug/conservativity_test_checkpoint.py ... sr2 nophi L8 ln0ro`), per token at fixed context, 5 tokens per layer: every force term is conservative at all eight layers. The Jacobian asymmetry is at most $9.1 \times 10^{-7}$ and the closed-loop work at most $7.8 \times 10^{-7}$, for $V_\theta$ and for the total force, against SR2-NP-L8's $9.1 \times 10^{-7}$ and $4.6 \times 10^{-7}$. With no pair force, $V_\theta$ is the whole force. Output: `conservativity_test_output.txt` and `.json` in the results folder.
- **Cell 7:** perplexity 46.89 on its batches (SR2-NP-L8 45.79). Removing the registers changes nothing, as in every arm without the reverse channel.

## 8. What the readings say

- **Without the projection, the layers integrate a flow, and the walk stays close to it.** Within each layer's share the walk is three times closer to its flow, and layers 1 to 4 are on it.
- **The cost moves to the whole-stack refinement.** Refined as trained, with everything re-taken at every step, SR2-NP-L8-LN0 refines no better than SR2-NP-L8, and worse at 12 and 16 steps.
- **Re-projecting at every step is the only repeated operation that costs on its own** (§3). Held once per layer share, it more than halves SR2-NP-L8's penalty at 16 and 24 steps (0.295 and 0.654 nats). SR2-NP-L8 then refines at least as well as SR2-NP-L8-LN0. The context and the quadratic must be held together or re-taken together. Removing the hold mapping's time distortion is part of the depth-knob screen ([The_Depth_Knob_Screen.md](../depth_ladder/The_Depth_Knob_Screen.md)).
- **The dynamics are stiffer and less damped.** More modes are past the explicit limit, the integrator's exact part carries more of the step, and a perturbation keeps its size through the stack. The projection did two jobs at layers 1 to 7: it bounded the radius, and it contracted the perturbations. The radius stays bounded without it (LP2). The contraction does not survive.
- **The velocity is a better forecast and less inertial.** With nothing to undo after the step, the velocity and the step agree more closely. It moves along the sphere at layers 1 to 5 instead of out of it (§6).
- **The one projection that remains matters more.** Removing it at layer 0 costs 3.88 nats, against 1.62 in SR2-NP-L8.
