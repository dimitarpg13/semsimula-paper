# Route 3: Design of the Low-Rank Flow Without the SVD

**What this folder is.** The design document of route 3 as implemented in the model and the ladder notebook (commit `f04c142`, 2026-12-05). It sets out what the per-token batched SVD does in the training forward pass of the SR2 arms, and how route 3 replaces it with a convergent Taylor series in time on the 32-dimensional factor space of the well bank's curvature. It covers the mathematics (with proofs), the change of scheme and of the gradient it implies, the implementation, and what has been checked and measured. The analysis that chose route 3 among three candidates is in [eigensolves_optimization/](../eigensolves_optimization/README.md); the plan it belongs to is [Training_Step_Optimization_Roadmap.md](../Training_Step_Optimization_Roadmap.md).

## The design in brief

- **What the SVD is for.** Each layer integrates the stiff, low-rank part of the well bank's force exactly, because its stiffest modes exceed the stability wall of an explicit step ($\omega \Delta t$ up to 3.98 against a wall of 2). The current scheme does this mode by mode, so it needs, for every token at every layer, the eigenvectors and eigenvalues of $L = G G^{\top}$. It gets them from the $32 \times 32$ Gram matrix $M = G^{\top} G$ by one batched float64 Jacobi SVD per layer and micro-batch, 16 per optimizer step, each with two host synchronisations ([file 2](02_The_SVD_in_the_Layer_Step.md)).
- **The replacement.** The exact flow of a linear system with constant coefficients is an entire function of its operator. Its Taylor series in time converges for every step length, and every term is a combination of the velocity $v$, the force $a$ and the columns of $G$: two scalar coefficients that are the same for every token, and a coefficient vector $c_n \in \mathbb{R}^{32}$ for $G$. So the whole series runs in the factor space, one $32 \times 32$ matrix-vector product per term, with no eigendecomposition, no float64 and no synchronisation; 20 terms reach float32 rounding up to $\omega \tau$ of about 3, and pieces extend it ([file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md)).
- **The scheme it implies.** Without modes, all 32 modes are integrated exactly, the kick subtracts the whole low-rank force, and friction moves inside the flow, with no O-step. It is a consistent second-order splitting of the same equation, at least as stable as the current one, and it moves a model trained with the current scheme by 0.086% in perplexity ([file 4](04_The_Scheme_and_the_Gradient.md)). It is not closer to the layer's flow at the trained step: both steps land 2% to 37% of the move away, within a few percent of each other; under sub-stepping it converges at second order and the current step, whose friction follows the whole kick, at first ([file 8](08_The_Splitting_Error.md)).
- **The gradient.** With the operator live, autograd differentiates the series and gives the exact gradient of the route-3 forward pass. It is also the variant closest to the current scheme's gradient (cosine 0.969, against 0.935 detached and 0.866 for the CPU prototype, whose detached projection leaves an uncancelled term) ([file 4](04_The_Scheme_and_the_Gradient.md)).
- **In the code.** `cfc_baoab.lowrank_series_damped_substep`, the switch `lowrank_series_flow` (off by default, bit-identical), Cell 0's `LOWRANK_SERIES_FLOW` with tag `r3` (live operator) or `r3d`, a per-layer convergence statistic on Cell 6's log line, and a resonance-monitor hook ([file 5](05_Implementation.md)).
- **Checked and measured.** Exact against the float64 eigendecomposition to float32 rounding; bit-identical with layer checkpointing; on the G4, 6.9 times faster than the current solve and substeps on the part it replaces, about half the step; on the A100, 1.43 times faster on the whole forward and backward pass with the operator detached and 1.23 times with it live, about 1.33 and 1.18 times on the step ([file 6](06_Verification_and_Cost.md)).

## Files

| file | what it covers |
| --- | --- |
| [01_Definitions.md](01_Definitions.md) | every term and quantity: the layer step, the well bank and its low-rank operator, the factor space, the batched SVD, the exact flow, the series, numerics, training mechanics |
| [02_The_SVD_in_the_Layer_Step.md](02_The_SVD_in_the_Layer_Step.md) | why the stiff part needs its modes, the Gram route (Lemma 1), the batched SVD and how many there are, where the modes are used, what it costs, what a replacement must deliver |
| [03_The_Flow_as_a_Series_on_the_Factor_Space.md](03_The_Flow_as_a_Series_on_the_Factor_Space.md) | the solution as functions of the operator, the Taylor recurrence, the reduction to the factor space (Lemma 2), equality with the eigendecomposition, the truncation bound (Theorem 4), rounding, pieces, operation count |
| [04_The_Scheme_and_the_Gradient.md](04_The_Scheme_and_the_Gradient.md) | the step route 3 computes, its consistency, order and stability, how far it moves a trained model, the detached and live operator, the projection in the kick (Lemma 6), the gradients measured |
| [05_Implementation.md](05_Implementation.md) | the series function, the model's switch and the four places it changes, the notebook settings and tag, the convergence check, the resonance monitor, determinism and checkpointing |
| [06_Verification_and_Cost.md](06_Verification_and_Cost.md) | the checks on the trained model, the series against the eigendecomposition, an independent check on a random factor, the end-to-end change, the GPU timing, what is open |
| [07_The_CPU_Queue.md](07_The_CPU_Queue.md) | the CPU tests waiting to run, in order, with their registered designs and calls; the first (the splitting error) has run; two candidates |
| [08_The_Splitting_Error.md](08_The_Splitting_Error.md) | which step lands closer to the layer's frozen flow, against a fine-step reference in float64 (SPL1 hit, SPL2 and SPL3 missed): at the trained step neither, both 2% to 37% of the move away; the current step is first-order in the force–friction coupling, the series step second-order |

Figures: [`figures/route3_design/`](../../figures/route3_design/), made by [`figures/_make_route3_design_figs.py`](../../figures/_make_route3_design_figs.py), which also runs the independent check of file 6, §6.3.

## Reproduce

From `notebooks/conservative_arch/scaleup/debug/` on machine A (the checkpoint folder in `~/Downloads`):

```bash
F=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
THREADS=6 python3 route3_switch_check.py ../results/route3_switch $F windows=1      # file 4 section 4.7, file 6 section 6.1; about 12 min, 8 GB
python3 ../../../../companion_notes/figures/_make_route3_design_figs.py             # the figures and the check of file 6 section 6.3
THREADS=6 python3 splitting_error.py ../results/splitting_error $F                  # file 8; 46 min, 14.6 GB; then 'sweep' (4.5 min)
```

Outputs: [`results/route3_switch/`](../../../notebooks/conservative_arch/scaleup/results/route3_switch/) (`route3_switch.json`, `route3_switch_output.txt`). The readings of file 6, §6.2 and §6.4 are the eigensolve study's (`eigensolve_routes.py`, mode `routes`), the G4 and A100 timings are in `results/eigensolve_routes/gpu_g4_sr2np_l8_2b_session2_output.txt` and `gpu_a100_sr2np_l8_2b_session3_output.txt`, and the A100 switch timing in `results/route3_switch/gpu_a100_sr2np_l8_2b_session3_output.txt`. On Colab, before Cell 6: `R3.gpu_switch_timing(model)` (file 6, §6.5).

## Related notes

- [eigensolves_optimization/](../eigensolves_optimization/README.md): the step's budget, the solve's internals, the three routes and the CPU and GPU readings that chose route 3.
- [Training_Step_Optimization_Roadmap.md](../Training_Step_Optimization_Roadmap.md): where route 3 sits among the levers, and the order of work.
- [deep_dives/layer_step_and_micro_batching/](../../deep_dives/layer_step_and_micro_batching/README.md): the layer step and the micro-batch loop of SR2-NP-L8 at the code level.
- [Mode_Solves_Without_Float64.md](../Mode_Solves_Without_Float64.md): the float32 alternatives to the float64 solves, which route 3 makes unnecessary for the well bank.
