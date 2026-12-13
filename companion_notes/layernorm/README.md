# The Per-Step LayerNorm: Index

**What this folder is.** Notes on the LayerNorm projection that the second-order conservative models apply after every layer step: what it does in a trained model, what removing it costs, what its absence breaks, what can replace it, and at which layers it is needed. One question per note. The investigation started on 2026-12-09 with the question whether SR2 can do without the projection and handle the side effects of its absence. It precedes the remaining experiments of the 2B plan ([Conservative_Parity_at_2B_Plan.md](../depth_ladder/Conservative_Parity_at_2B_Plan.md)), because its answer can change their design.

**The projection.** In SR2 (`parf/model_parf.py`, `_project`, switched by `cfg.ln_after_step`) each layer step ends with a LayerNorm without gain or bias: the state is centred and rescaled to norm $\sqrt{d}$, the sphere on which the wells' widths are calibrated. The velocity the step carries to the next layer is left as it is. Nothing else in the model confines the state: $V_\theta$ is a sum of bounded Gaussian wells.

## Notes in this folder

| note | what it covers |
| --- | --- |
| What_the_Projection_Does.md (to be written) | in a trained SR2 model, per layer: how far the step leaves the sphere, how much of the step the projection removes, how much of the velocity is radial; and what the radial velocity does when the projection keeps cancelling its displacement |
| Removing_the_Projection.md (to be written) | the cost of removing it at inference: per layer, at layers 1 to 7, everywhere, and at subsets of layers; the drift of the state's norm; why non-adjacent removals add and adjacent ones compound |
| Recovery_and_the_Tangent_Velocity_Candidate.md (to be written) | short fine-tunes without the projection; the candidate with the projection at layer 0 only and the velocity kept tangent; the confinement potential as an alternative |
| The_Friction_Without_the_Projection.md (to be written) | the friction freed in the fine-tune, with and without the projection: where it goes and why |
| [The_Eigensolve_Off_the_Sphere.md](The_Eigensolve_Off_the_Sphere.md) | the low-rank modes' eigensolve failure of a fine-tune without the projection: LAPACK's divide-and-conquer SVD does not converge on one Gram matrix that every other solver handles; the retry that fixes it, bit-identical wherever the SVD converges |
| [The_Plain_Arm_From_Scratch.md](The_Plain_Arm_From_Scratch.md) | the GPU arm: SR2-NP-L8 trained from scratch with the projection at layer 0 only and a LayerNorm before the head; the model switch, its CPU checks, the readings, calls LP1 to LP5 and the refinement calls LR1 to LR3 (confirmed 2026-12-10), the training run (completed 2026-12-10: settled perplexity 50.09 against 49.27); scores: LP1, LP2, LP3 and LP5 hit, LP4 missed; LR3 hit, LR1 and LR2 missed. The author named the arm SR2-NP-L8-LN0 |
| [The_Plain_Arm_Readings.md](The_Plain_Arm_Readings.md) | SR2-NP-L8-LN0's readings after the run, against SR2-NP-L8: two refinements of the same walk (as trained and the per-layer flow, three times closer to its flow, layer 0 two thirds of the rest), stiffness and the kick, forecastability (perturbations no longer damped), the step and the projection, the checks |
| [Earlier_Readings_Reconciled.md](Earlier_Readings_Reconciled.md) | the earlier effective-damping reading of the original SPLM ("the projection absorbs about 85% of the dissipation") split into friction, the forces and the projection, on that model and on SR2-NP-L8 and SR2-NP-L8-LN0: the projection never acts on the velocity; the forces put back 95% of friction's removal in the original SPLM and more than all of it in the Gen 3 models, with or without the projection; the projection removes most of each step's displacement, along the radius |

## Calls (proposed 2026-12-09, before the runs)

The calls of the from-scratch arm, LP1 to LP5 (confirmed by the author on 2026-12-09), are in [The_Plain_Arm_From_Scratch.md](The_Plain_Arm_From_Scratch.md), §5, with their scores and those of LR1 to LR3. The fine-tunes' calls follow.

Registered before the three fine-tunes below were started. Each fine-tune is `debug/no_layernorm_finetune.py` with the recipe of the earlier ones: 100 steps of 2 windows of 512 OpenWebText validation tokens (the scoring windows excluded), AdamW at $1.2 \times 10^{-4}$ after 10 warmup steps, friction fixed at 0.1, scored on the same 8 windows. The penalty is $\ln(\mathrm{PPL} / \mathrm{PPL}_{\mathrm{trained}})$ in nats; "net" subtracts the same fine-tune of the model with its projection (the control), at the same step.

On SR2-NP-L8-2B's best checkpoint (step 126,500), variant `vtan+off1-7` (projection at layer 0 only, velocity made tangent after every step), with its own control. Its penalty before training is 3.40 nats; on SR2-NP-L8 (0.53B) the same variant went from 0.42 to 0.086 net, 80% recovered.

| call | prediction | probability |
| --- | --- | ---: |
| NL1 | the net penalty at step 100 is at most 20% of the starting penalty (at most 0.68 nats) | 50% |
| NL2 | the median state norm stays at most 1.5 times $\sqrt{d}$ at every layer at every evaluation | 80% |

**Scored on 2026-12-09; the author confirmed the calls on 2026-12-10, after the scores.** NL1 hit, by 0.009 nats. At step 100 the net penalty is 0.670 nats, 19.7% of the starting 3.396 (the candidate 0.691, the control 0.021). It was still falling, by 28% over the last 25 steps. The fraction recovered matches the 0.53B model's (80%), but the cost left is eight times larger: 0.670 against 0.086 nats. NL2 hit: the largest median norm at any layer and evaluation is 1.29 times $\sqrt{d}$, at layer 6 before training; at step 100 the largest is 1.20, at layer 7. The control needed no eigensolve retry. The candidate ran on the code from before the retry and did not fail.

On SR2-NP-L8 (0.53B best), variant `conf+off1-7`: the projection at layer 0 only, and at layers 1 to 7 a radial confinement in its place. The confinement is the potential $m \phi_c(h)$ with $\phi_c(h) = \tfrac{1}{2} \omega_c^{2} (\lVert h_c \rVert - \sqrt{d})^{2}$, where $h_c$ is the centred state and $m$ the token's mass, applied as two half kicks around each layer step; $\omega_c$ is one learned scalar started at 1 per unit of layer time. The radial velocity is kept.

| call | prediction | probability |
| --- | --- | ---: |
| NL3 | before training, the penalty is below that of the projection simply removed at layers 1 to 7 (1.87 nats) | 70% |
| NL4 | at step 100 the median state norm lies between 0.8 and 1.3 times $\sqrt{d}$ at every layer | 65% |
| NL5 | at step 100 the net penalty is at most the tangent-velocity candidate's, 0.086 nats | 40% |

**Scored on 2026-12-09; the author confirmed the calls on 2026-12-10, after the scores.** NL3 hit: before training the penalty is 0.622 nats, against 1.87 for the projection simply removed at layers 1 to 7. It is still above the tangent-velocity candidate's 0.425. NL4 missed, at layer 7 only. At step 100 the median norms at layers 1 to 6 lie between 0.94 and 1.15 times $\sqrt{d}$, but layer 7's is 1.32, and it rose through training (1.25 before). NL5 missed, by 0.003 nats. At step 100 the net penalty is 0.0885 nats (the candidate 0.1187, the control 0.0302), against the tangent-velocity candidate's 0.0858. A difference that small is within what separates two 100-step fine-tunes, so at this budget the two replacements recover equally. The confinement's stiffness $\omega_c$ moved little: from 1 to 1.11 by step 75, and 1.10 at step 100. No eigensolve retry was needed.

## Where the code is

`notebooks/conservative_arch/scaleup/debug/no_layernorm_check.py` (the inference ablations: per layer, subsets, tangent velocity, the separation of the radial velocity's two effects) and `no_layernorm_finetune.py` (the fine-tunes, the freed friction, the diagnostic mode for linear-algebra failures). Both patch a loaded model on the instance and leave the model code unchanged.

For the from-scratch arm the model has a switch: `cfg.ln_after_step_layers` lists the layers whose step ends with the projection (`None`, the default, is every layer) and `cfg.ln_readout` puts the LayerNorm before the head (`parf/model_parf.py`; the ladder notebook's Cell 0 options `LN_AFTER_STEP_LAYERS` and `LN_READOUT`). The low-rank eigensolve retries a batched SVD that does not converge (`parf/cfc_baoab.py`, `_gram_svd_desc`). Their checks: `debug/gram_fallback_check.py`, `debug/projection_layers_check.py` and `debug/projection_layers_smoke.py`. The outputs of all these scripts are in the `layernorm/` subfolder of each model's results folder under `notebooks/conservative_arch/scaleup/results/`.
