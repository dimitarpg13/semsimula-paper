# The Diagnostic Cells of the Ladder Notebook

**Status 2026-12-03: reference note.** One entry for each diagnostic cell of the ladder notebook, `notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`: what the cell measures, how, what it needs, where its output goes, and which experiment and note read it. The model cards and the companion notes link the first mention of a cell in each section to its entry here. Each entry summarises the cell's own header comment; the cell's code is the full statement of its method.

**In brief.**
- **The cells read a trained checkpoint.** Cells 0 to 5b configure and build the model and Cell 6 trains it; the diagnostic cells come after. Unless an entry says otherwise a cell changes no weight, and most run in seconds to minutes.
- **The outputs** are saved in the run's results folder as `Cell-<cell>_<topic>_<run>_output.txt`; the folders under `notebooks/conservative_arch/scaleup/results/` keep copies.
- **What every arm reports.** [Cell 6b-7](#n-cell-6b-7) (the Gates), [Cell 6b-9](#n-cell-6b-9) (one-step replay), [Cell 6b-13](#n-cell-6b-13) (stiffness at the end of training), Cell 7 (component diagnostics) and Cell 8 (the training curve); [Cells 6b-10](#n-cell-6b-10), 6b-12 and 6b-15 where an arm calls for them.

## Contents

- [1. How the cells are run](#1-how-the-cells-are-run)
- [2. Stiffness](#2-stiffness)
- [3. Flow, maps and geometry](#3-flow-maps-and-geometry)
- [4. Mechanisms](#4-mechanisms)
- [5. Profiling and forensics](#5-profiling-and-forensics)
- [6. Cells 7 and 8](#6-cells-7-and-8)
- [7. Files](#7-files)

## 1. How the cells are run

Cell 0 holds the configuration, Cells 1 to 5 set up the environment, the data and the model, and Cell 5b guards against training from scratch by mistake. A session that only reads a checkpoint runs Cells 0 to 5b on the best checkpoint and then the diagnostic cells, with Cell 6 skipped. There is no Cell 6b-14.

## 2. Stiffness

<a name="n-cell-6b"></a>

### Cell 6b: how much the CfC step saves

The explicit (Verlet) layer step is stable only while $\omega \Delta t \lt 2$, where $\omega = \sqrt{K/m}$ is the local curvature of $V_{\theta}$ seen by one coordinate of one token. The cell measures the distribution of $\omega \Delta t$ over a real batch, from the diagonal harmonic model. Mass above 2 is a coordinate the Verlet step would amplify and the CfC propagator rotates instead. It can run on any arm.

<a name="n-cell-6b-2"></a>

### Cell 6b-2: the low-rank curvature

The anisotropic low-rank part of each well's precision, $B_k B_k^{\top}$, is what the CfC step still applies as an explicit kick. The cell measures its raw size, $\sigma_{\max}(B_k)^2$, per well, per context channel and per layer, before it is weighted or gated. The reading brackets the cap `PRECISION_LR_MAX`.

<a name="n-cell-6b-3"></a>

### Cell 6b-3: the cap, healthy against a spike

Runs [Cell 6b-2](#n-cell-6b-2)'s reading on each captured spike bundle (`_spikebatch.pt`, the weights replayed by [Cell 6d](#n-cell-6d)) and on the healthy best checkpoint, one at a time, restoring the live weights afterwards. It needs Cell 6b-2 to have run once.

<a name="n-cell-6b-4"></a>

### Cell 6b-4: the singular-value spectrum of each B_k

[Cell 6b-2](#n-cell-6b-2) keeps only the largest singular value of each $B_k$. This cell keeps the whole spectrum, which decides whether the low-rank part uses its rank (`ANISO_RANK`) when its Frobenius norm is capped.

<a name="n-cell-6b-13"></a>

### Cell 6b-13: stiffness at the end of training, across arms

[Cell 6b](#n-cell-6b) reads the diagonal curvature only. This cell runs the resonance monitor of `semsimula_diag` on a checkpoint: the largest eigenvalue of the low-rank operator, expressed as $\omega \Delta t$, on a token set fixed across arms. It separates exact curvature compensation from other explanations when a rung changes depth or step size. Experiment [CG7](../../EXPERIMENTS.md#cg7) (note label D2). Output: `Cell-6b-13_omega_dt_at_endpoint_cross-arm_comp_<run>_output.txt` and `omega_dt_endpoint.jsonl`.

## 3. Flow, maps and geometry

<a name="n-cell-6b-7"></a>

### Cell 6b-7: flow or maps?

Whether the layer stack is a sequence of learned maps, with $L$ an architectural constant, or one discretisation of a continuous flow with $N = L$ steps of $\Delta t = T/L$. Training never distinguishes the two, since the loss sees one pair $(L, \Delta t)$. The cell reads the trained weights through four Gates ([the table that defines them](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates)): Gate 0 reproduces the trained walk, Gate 1 zeroes the velocity between layers, Gate 2 adds steps at the trained $\Delta t$, and Gate 3 takes more, smaller steps over the same integration time. Experiment [CG2](../../EXPERIMENTS.md#cg2); the derivation is [Composing_Single_Layer_Inferences_Flow_or_Maps.md](../Composing_Single_Layer_Inferences_Flow_or_Maps.md). Output: `Cell-6b-7_flow_or_maps_<run>_output.txt`. The [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) tests refine inside each layer instead, on CPU ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md)).

<a name="n-cell-6b-9"></a>

### Cell 6b-9: one-step replay against the damped geodesic

At the trained $(L, \Delta t)$, does each layer step follow the damped geodesic of the Jacobi metric of $V_{\theta}$? By Jacobi's theorem that geodesic is the damped Newtonian flow, so the geodesic step from a given state is the model's own integrator run with $V_{\theta}$ as the only force. The cell replays each layer on the captured state with the other terms switched off ($V_{\phi}$, the reverse channel, LayerNorm) and reports the deflection of the trained step from the geodesic step and each term's share of it. Experiment [CG1](../../EXPERIMENTS.md#cg1) (note label E1); [CG4](../../EXPERIMENTS.md#cg4) is read from its LayerNorm-off arm. Output: `Cell-6b-9_layer_step_damped_V_theta_geodesic_<run>_output.txt`.

<a name="n-cell-6b-10"></a>

### Cell 6b-10: forecastability against the matched GPT-2

Whether a second-order state makes the layer-by-layer evolution more forecastable than a stack of learned maps. Three predictability metrics are computed per token on the same validation batches, for the model and the matched GPT-2 side by side; the first is the direction coherence of successive steps, the cosine between one layer's displacement and the next. Experiment [CG3](../../EXPERIMENTS.md#cg3) (note label E3); the master document is [Geodesic_Experiments_with_CfC_BAOAB.md](../Geodesic_Experiments_with_CfC_BAOAB.md), §6. Output: `Cell-6b-10_is_trajectory_more_forecastable_than_transformer_<run>_output.txt`.

<a name="n-cell-6b-11"></a>

### Cell 6b-11: the reverse-channel slider

Scales the reverse channel by $\lambda$ from 1 down to 0 on the trained model and reads, at each $\lambda$ and on the same batches: perplexity, each layer's deflection from the damped geodesic step, the absolute contribution of $V_{\phi}$, and the direction coherence. It shows what perplexity costs as geodesicity is bought. Experiment [CG5](../../EXPERIMENTS.md#cg5) (note label E5); [Geodesic_Experiments_with_CfC_BAOAB.md](../Geodesic_Experiments_with_CfC_BAOAB.md), §4.8 and §11.

<a name="n-cell-6b-12"></a>

### Cell 6b-12: is the forcing sparse?

[Cell 6b-9](#n-cell-6b-9) reports the deflection averaged over tokens. An average is consistent with every token being forced alike or with most tokens following the geodesic and a few being strongly redirected. This cell computes the per-token distribution: for each token and layer, the distance between the trained step and the replayed arm's step, divided by the length of the trained step, with the arm replayed on the same captured state. Experiment [CG6](../../EXPERIMENTS.md#cg6) (note label F1); [Forced_Lagrangian_Reformulation.md](../Forced_Lagrangian_Reformulation.md), §3. Output: `Cell-6b-12_sparse_forcing_<run>_output.txt`.

## 4. Mechanisms

<a name="n-cell-6b-5"></a>

### Cell 6b-5: the rank of the generator of V_θ

The generator of $V_{\theta}$ maps the context to the well bank through three dense maps. The cell truncates their trained weights in place and re-evaluates, to find how many of the context's input directions the generator needs. No training. [Fock_Inference_Productionization_Plan.md](../productization/Fock_Inference_Productionization_Plan.md), §6.

<a name="n-cell-6b-6"></a>

### Cell 6b-6: is the planted attention doing anything?

Two tests without training on an arm that carries a planted attention field, the first of which sets the field's strength $\lambda$ to 0 and re-evaluates. Together they separate a field that costs nothing from one that never had the chance to pay off.

<a name="n-cell-6b-8"></a>

### Cell 6b-8: the register-to-token path

How much the reverse channel, the one route from the registers to the tokens, carries in the trained model. The cell reads the channel's gate first: `reverse_channel_scale` and the warm-up factor are both zero on a freshly built model, so a fresh model shows registers contributing nothing. On an arm built without the reverse channel (`norc` in the tag) the cell stops at once: nothing reads the registers there, so there is no path to measure.

<a name="n-cell-6b-15"></a>

### Cell 6b-15: what limits the Poisson modes

The fingerprints, in a checkpoint, of the knobs that set how the Poisson-mode parameters train: the step size (the consistency of Adam's moments), weight decay, the occupation scale and the placement of the modes. [Poisson_Mode_Registers_PM1.md](../Poisson_Mode_Registers_PM1.md), §6 and §7. Output: `Cell-6b-15_<arm>_tuning_what_limits_Poisson_modes_<run>_output.txt` and `pm_tuning_diagnostics.jsonl`.

## 5. Profiling and forensics

<a name="n-cell-6b-16"></a>

### Cell 6b-16: where the GPU time of a PMX step goes

The wall time of plain training steps, PMX against the same model with explicit wells, and one profiled step of each with the suspected components labelled. Run after Cell 6 has stopped; it changes no weight and does not touch the optimizer.

<a name="n-cell-6b-17"></a>

### Cell 6b-17: speed levers

GPU time and peak memory of the analytic $V_{\phi}$ force against the autograd one, of selective bf16, and of switching layer checkpointing off, with the equivalence of the logits checked on the GPU first.

<a name="n-cell-6c"></a>

### Cell 6c: the bottleneck

Whether a training step is limited by GPU arithmetic or by the overhead of launching many small kernels, by three measurements: batch scaling, overlap with large side-stream matrix products, and the GPU's utilisation. It leaves weights and gradients as it found them.

<a name="n-cell-6d"></a>

### Cell 6d: gradient-spike replay

Given a spike bundle captured when the gradient norm crossed its hard trigger (the weights before the optimizer step, the exact microbatches and the random state), the cell replays that one step deterministically, with per-parameter gradient norms, gradient attribution at each layer boundary, and the activation extremes at the numerically risky operations.

## 6. Cells 7 and 8

<a name="n-cell-7"></a>

**Cell 7: component diagnostics.** The structural health of the register bank, and an attribution of perplexity with components removed at inference from the trained weights. Output: `Cell-7_<arm>_diagnostics_<run>_output.txt`.

<a name="n-cell-8"></a>

**Cell 8: the training curve.** Plots the validation perplexity recorded in `training_log.jsonl`. It runs in a session that only reads a checkpoint as well.

## 7. Files

- The notebook: `notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`; the cells' modules in `notebooks/conservative_arch/scaleup/debug/` where a cell imports one ([Cell 6c](#n-cell-6c): `cfc_step_bottleneck_profile.py`).
- The experiment codes CG1 to CG8: [EXPERIMENTS.md](../../EXPERIMENTS.md).
- The [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) tests and the final-weights checks, which run on CPU outside the notebook: [The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), [Causality_and_Conservativity_Checks.md](Causality_and_Conservativity_Checks.md).
