# 7. The CPU Reading

**What this file is.** The measurement that decides between the three routes of files 4 to 6: its data, each reading's definition, how it was computed and why, the full results, and the decision. Status 2026-12-04: done on the SR2-NP-L8 best checkpoint.

## 7.1 Data and run

- **Model.** SR2-NP-L8 (the 0.5B-token twin of the running SR2-NP-L8-2B: same shapes, same solve), best checkpoint, rebuilt from its tag by `debug/code_arm.py`; evaluation mode, layer checkpointing off.
- **Tokens.** The 16 validation windows of the mechanism ablations: 4 batches of 4 windows of 512 OpenWebText validation tokens, batch seed 20261009, the same windows as [Mode_Solves_Without_Float64.md](../Mode_Solves_Without_Float64.md). Perplexity of the trained model on them: 50.20.
- **Script.** [`debug/eigensolve_routes.py`](../../../notebooks/conservative_arch/scaleup/debug/eigensolve_routes.py), mode `routes`. The readings hook the model's own calls: `lowrank_modes` hands over each layer's factor $G$, and the first `lowrank_damped_substep` of the layer hands over the mass $m$, the friction, the half step and the substep's actual $h$, $v$ and $f_L$. Readings 1 to 4 are taken in float64 from $G$, never from the trained solve's output, so they do not depend on the precision of the trained path.
- **Commands** (machine A, 6 threads):

  ```bash
  THREADS=6 python3 eigensolve_routes.py ../results/eigensolve_routes FOLDER routes
  THREADS=6 python3 eigensolve_routes.py ../results/eigensolve_routes FOLDER routes nodiag variants=m32,iso32,r3,dom2x0,dom3x0
  THREADS=6 python3 eigensolve_routes.py ../results/eigensolve_routes FOLDER routes nodiag variants=dom1x0,dom4x0 name=routes_extra2
  ```

  The first run: 11 minutes, peak resident memory 14.5 GB. Outputs: `routes.json`, `routes_output.txt`, `routes_extra.json`, `routes_extra_output.txt` in `scaleup/results/eigensolve_routes/`.

## 7.2 The readings

**Reading 1, stiffness.** For every token at every layer, the eigenvalues $\lambda_i$ of $M = G^{\top} G$ (float64, `torch.linalg.eigh`, LAPACK on the CPU) and the token's mass $m$ give each mode's phase per layer step,

$$
\omega_i \Delta t = \sqrt{\lambda_i / m} \Delta t, \qquad \Delta t = 1.
$$

Counted: the modes above 0.25, 0.5, 1 and 2, and the largest $\omega \Delta t$ of each token. Why: an explicit step is unstable above $\omega \Delta t = 2$ and inaccurate well before; the count says how many modes need the exact flow, against the 16 the solve keeps.

**Reading 2, the dominant wells.** Well $k$'s share of the curvature is the sum of the squared entries of its four columns of $G$,

$$
t_k = g_k \lVert B_k \rVert_F^{2}, \qquad \sum_k t_k = \mathrm{tr}(M),
$$

and the wells are ranked by it per token. For $m = 1$ to 4: the largest $\omega \Delta t$ of the remaining wells' factor $G_R$ (largest eigenvalue of $G_R^{\top} G_R$), which the explicit kick would have to carry, and the error of the strongest wells' own eigenvalues against the exact largest $4m$ (relative to the largest eigenvalue). Why: route 2 solves only the strongest wells and leaves the rest to the kick ([file 5](05_Route_2_Dominant_Wells.md)).

**Reading 3, layer-to-layer continuity.** From the previous layer's $M$ and eigenbasis: the drift of $M$, the rotation of its four stiffest eigenvectors, and the error of one and two Ogita–Aishima refinement steps against the exact eigenbasis ([file 4](04_Route_1_Warm_Start_Along_the_Flow.md), with the definitions and the table).

**Reading 4, the flow without eigenvectors.** At the first A substep of every layer: the route-3 flow in float32 at 12, 20, 30 and 40 terms against the same flow from the full float64 eigendecomposition ([file 6](06_Route_3_The_Flow_Without_Eigenvectors.md), with the definition and the table).

**Reading 5, end to end.** The model's logits on the same tokens with the solve replaced, against the trained solve. The perplexity change is $\exp$ of the mean, over the 16 windows, of the difference of the windows' mean token losses, minus one; also the largest change of a single window, and the largest absolute logit difference relative to the largest absolute logit. Variants:

| variant | what replaces the trained solve |
| --- | --- |
| k8, k4 | the exact solve, keeping only the 8 or 4 stiffest modes (the rest go to the kick, as the dropped 16 do now) |
| m32 | the exact solve, keeping all 32 modes |
| dom1 to dom4 | the modes of the 1 to 4 strongest wells only, at every layer |
| dom2x0, dom3x0 | the same with 2 or 3 wells, but the exact solve at layer 0 |
| warm1, warm2 | layer 0 exact, then one or two refinement steps from the previous layer's basis |
| iso32 | the exact flow of all 32 modes with friction on all of the space and no O-step (PMX's arrangement), by the eigendecomposition |
| r3 | route 3: the same flow by the 20-term series, no eigensolve in the flow; the kick subtracts the whole low-rank force |

## 7.3 Results

**Reading 1.** Modes per token with $\omega \Delta t$ above each threshold (mean over tokens, and the 99th percentile for the two highest thresholds), and the largest $\omega \Delta t$ per token:

| layer | above 0.25 | above 0.5 | above 1 | above 2 | above 1, 99th percentile | above 2, 99th percentile | largest, median | largest, 99th percentile | largest, maximum |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 27.1 | 13.9 | 5.20 | 2.00 | 7 | 2 | 3.15 | 3.69 | 3.98 |
| 1 | 9.3 | 5.4 | 2.06 | 0.10 | 4 | 1 | 1.55 | 2.44 | 3.05 |
| 2 | 9.4 | 5.0 | 1.84 | 0.06 | 5 | 1 | 1.40 | 2.38 | 2.96 |
| 3 | 10.4 | 7.1 | 2.93 | 0.24 | 6 | 1 | 1.69 | 2.78 | 3.42 |
| 4 | 11.0 | 8.1 | 3.48 | 0.32 | 7 | 2 | 1.74 | 3.00 | 3.65 |
| 5 | 11.3 | 8.8 | 4.38 | 0.50 | 8 | 2 | 1.91 | 2.95 | 3.57 |
| 6 | 9.6 | 6.3 | 2.39 | 0.17 | 6 | 2 | 1.44 | 2.56 | 3.41 |
| 7 | 4.2 | 2.0 | 0.47 | 0.05 | 3 | 2 | 0.70 | 2.45 | 3.59 |

![How many of the 32 modes are stiff, layer by layer](../../figures/eigensolves_optimization/eo_stiff_modes.png)

**Reading 2.** The strongest wells' share of the curvature (median over tokens), the largest $\omega \Delta t$ left to the kick once the strongest $m$ wells are solved (99th percentile), and the share of tokens for which it is above the wall of 2:

| layer | strongest well | two strongest | left after 1 well | after 2 | after 3 | after 4 | over the wall after 1 well | after 2 | after 3 | after 4 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.46 | 0.59 | 2.69 | 2.53 | 2.40 | 2.18 | 92.75% | 74.44% | 46.70% | 10.84% |
| 1 | 0.63 | 0.90 | 1.68 | 1.28 | 0.01 | 0.00 | 0.02% | 0% | 0% | 0% |
| 2 | 0.53 | 0.80 | 1.66 | 1.38 | 1.09 | 0.06 | 0.05% | 0% | 0% | 0% |
| 3 | 0.56 | 0.88 | 1.95 | 1.56 | 0.86 | 0.02 | 0.73% | 0% | 0% | 0% |
| 4 | 0.56 | 0.88 | 2.14 | 1.59 | 0.96 | 0.02 | 2.22% | 0.02% | 0% | 0% |
| 5 | 0.58 | 0.89 | 2.20 | 1.66 | 0.88 | 0.03 | 3.88% | 0.07% | 0% | 0% |
| 6 | 0.60 | 0.90 | 1.82 | 1.35 | 0.46 | 0.07 | 0.20% | 0% | 0% | 0% |
| 7 | 0.83 | 0.98 | 1.11 | 0.71 | 0.14 | 0.04 | 0% | 0% | 0% | 0% |

The error of the strongest wells' own eigenvalues against the exact largest ones, relative to the largest eigenvalue (median and 99th percentile):

| layer | 1 well, median | 99th percentile | 2 wells, median | 99th percentile | 3 wells, median | 99th percentile | 4 wells, median | 99th percentile |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.435 | 0.716 | 0.366 | 0.604 | 0.309 | 0.509 | 0.246 | 0.418 |
| 1 | 0.212 | 0.596 | 0.045 | 0.335 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2 | 0.341 | 0.648 | 0.119 | 0.384 | 0.023 | 0.248 | 0.000 | 0.001 |
| 3 | 0.264 | 0.579 | 0.060 | 0.313 | 0.004 | 0.102 | 0.000 | 0.000 |
| 4 | 0.244 | 0.558 | 0.054 | 0.290 | 0.007 | 0.130 | 0.000 | 0.000 |
| 5 | 0.211 | 0.527 | 0.037 | 0.240 | 0.009 | 0.091 | 0.000 | 0.000 |
| 6 | 0.211 | 0.487 | 0.056 | 0.279 | 0.004 | 0.063 | 0.000 | 0.001 |
| 7 | 0.104 | 0.569 | 0.013 | 0.309 | 0.000 | 0.030 | 0.000 | 0.002 |

![The strongest wells' share of the curvature, and the stiffness they leave to the kick](../../figures/eigensolves_optimization/eo_dominant_wells.png)

**Readings 3 and 4**: in [file 4, §4.2](04_Route_1_Warm_Start_Along_the_Flow.md) and [file 6, §6.5](06_Route_3_The_Flow_Without_Eigenvectors.md).

## 7.4 End to end

Against the trained solve on the same 16 windows (perplexity 50.20):

| variant | route | perplexity change | largest change of one window | largest logit difference, relative |
| --- | --- | ---: | ---: | ---: |
| k8 | fewer exact modes | +0.004% | 0.19% | 0.023 |
| k4 | fewer exact modes | +0.173% | 0.50% | 0.10 |
| m32 | all modes exact | +0.041% | 0.23% | 0.018 |
| dom1 | 2, every layer | +39.6% | 41.6% | 0.81 |
| dom2 | 2, every layer | +21.1% | 24.0% | 0.65 |
| dom3 | 2, every layer | +12.5% | 15.1% | 0.52 |
| dom4 | 2, every layer | +6.72% | 10.1% | 0.33 |
| dom1x0 | 2, layer 0 exact | +0.593% | 1.49% | 0.40 |
| dom2x0 | 2, layer 0 exact | +0.063% | 0.47% | 0.14 |
| dom3x0 | 2, layer 0 exact | +0.020% | 0.19% | 0.13 |
| dom4x0 | 2, layer 0 exact | −0.001% | 0.006% | 0.004 |
| warm1 | 1 | +310% | 169% | 1.33 |
| warm2 | 1 | +310% | 169% | 1.33 |
| iso32 | 3, by the eigendecomposition | +0.086% | 0.38% | 0.029 |
| r3 | 3 | +0.086% | 0.38% | 0.029 |

No variant produced a non-finite logit or a solver failure. The third command of §7.1 ran `variants=dom1x0,dom4x0 name=routes_extra2` (output `routes_extra2.json`, 3 minutes).

## 7.5 Decision

- **Route 1 is closed.** The curvature changes too much between layers for any correction of the previous layer's modes ([file 4](04_Route_1_Warm_Start_Along_the_Flow.md)).
- **Route 2 works with the exact solve at layer 0**: the 4 strongest wells reproduce the trained model, the 3 strongest change the perplexity by 0.02%. It saves an estimated 1.1 to 1.15 times on the step ([file 5](05_Route_2_Dominant_Wells.md)).
- **Route 3 is the candidate.** It is exact to float32 rounding, changes the trained model by 0.086% through the scheme change alone, and removes the solve, its float64 work, its synchronisations and the oscillator series: an estimated 1.33 times on the step ([file 6](06_Route_3_The_Flow_Without_Eigenvectors.md)).
- **Next, on the GPU** (start of the next SR2-NP-L8-2B session, before Cell 6, after `debug/eigensolve_routes.py` is pushed): `ER.gpu_profile(model)` measures the budget of [file 2](02_Where_the_Training_Step_Goes.md), and `ER.gpu_route_timing(model)` times, at one layer and the training batch, the Gram matrix and SVD alone (the budget's one unmeasured number), the current solve with the two A substeps, the same with route 2's 3-well block, and route 3's two substeps, each forward and backward. Both restore everything they touch (checked on the CPU, including the model's own instance-level `_fock_layer_step`, which the depth routing installs). If route 3 is as fast as estimated, it goes into the model behind a switch that defaults to the current solve, and a twin of a trained SR2 arm with the same Cell 0 and seed tests it in training.
