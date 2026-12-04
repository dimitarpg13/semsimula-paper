# 4. Route 1: Warm Start Along the Flow

**What this file is.** The first of the three physics routes to a cheaper mode solve: reuse the previous layer's eigenbasis and correct it, instead of decomposing every token's curvature from scratch at every layer. The idea, its cost, what the CPU reading measured, and the verdict. Status 2026-12-04: **closed** for the layer-to-layer case; the curvature is not continuous from one layer to the next.

## 4.1 The idea

The conservative models are built to move each token along a smooth trajectory, and the eight layer steps are eight steps of that trajectory. If the token moves little from one layer to the next, so does its curvature: $M_{\ell+1} = M_{\ell} + \delta M$ with $\delta M$ small, in the same 32 coordinates (column $k r + j$ of $G$ is always the factor column $j$ of well slot $k$). First-order perturbation theory then gives the new eigenpairs from the old ones,

$$
\lambda_i' = \lambda_i + v_i^{\top} \delta M v_i, \qquad v_i' = v_i + \sum_{j \neq i} \frac{v_j^{\top} \delta M v_i}{\lambda_i - \lambda_j} v_j,
$$

valid while $\lVert \delta M \rVert$ is small against the gaps $\lvert \lambda_i - \lambda_j \rvert$. A refinement step does the same without forming the sum, and squares the error instead of leaving it first order: the Ogita–Aishima step already in the repository (`_oa_refine` in [`debug/solve_precision.py`](../../../notebooks/conservative_arch/scaleup/debug/solve_precision.py), defined in [Mode_Solves_Without_Float64.md §3](../Mode_Solves_Without_Float64.md)). Given an approximate basis $V$ and $M$, with $N = I - V^{\top} V$ and $S = V^{\top} M V$, it sets the eigenvalues to $S_{ii} / (1 - N_{ii})$ and corrects $V \leftarrow V (I + E)$, where

$$
E_{ij} = \frac{S_{ij} + \lambda_j N_{ij}}{\lambda_j - \lambda_i}
$$

for pairs whose eigenvalues are farther apart than a threshold $\delta$, and $E_{ij} = N_{ij} / 2$ inside a cluster. The threshold is $\delta = 2 \left( \lVert S - \mathrm{diag}(\lambda) \rVert + \lVert M \rVert \lVert N \rVert \right)$.

**The scheme.** Layer 0: the exact solve, as now. Layers 1 to 7: one or two refinement steps from the previous layer's basis, then the eigenvectors of $L$ from those of $M$ as now ([file 3, §3.3](03_The_Mode_Solve_in_the_Layer_Step.md)).

**What it would save.** A refinement step is about four batched $32 \times 32$ products in float64 and a few elementwise operations, about 2 GFLOP per call on 8,192 tokens, a fraction of a millisecond on the A100's float64 tensor cores. It would replace seven of the eight SVD calls per micro-batch and fourteen of the sixteen host synchronisations. In the budget of [file 2](02_Where_the_Training_Step_Goes.md) that is up to seven eighths of the SVD's 80 to 240 ms per micro-batch.

## 4.2 What was measured

On the SR2-NP-L8 best checkpoint, 16 validation windows, every token at every layer ([file 7](07_The_CPU_Reading.md), reading 3), against the exact float64 eigendecomposition of each layer's $M$:

- **The drift of the curvature**, the relative change of $M$ from the previous layer (defined below the list);
- **the rotation of the stiff subspace**, the sine of the largest principal angle between the four stiffest eigenvectors of $M_{\ell}$ and of $M_{\ell-1}$ (0: the same subspace, 1: a direction orthogonal to all of the old ones);
- **the error after one and two refinement steps** from the previous layer's basis: of the 16 largest stiffnesses (sorted, relative to the largest) and of the retained operator, the sum over the 16 stiffest modes of $\kappa_i u_i u_i^{\top}$ (Frobenius norm, relative to that of the exact one);
- **end to end**: the model with the warm start in place of the solve at layers 1 to 7, against the trained solve on the same tokens.

The drift is the Frobenius norm of the change, relative to the new matrix:

$$
\frac{\lVert M_{\ell} - M_{\ell-1} \rVert_F}{\lVert M_{\ell} \rVert_F}.
$$

| layer | drift, median | drift, 99th percentile | rotation, median | stiffness error after one step, 99th percentile | after two steps | operator error after one step, 99th percentile | after two steps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.31 | 14.6 | 0.97 | 0.555 | 0.555 | 0.115 | 0.115 |
| 2 | 0.675 | 2.36 | 0.88 | 0.435 | 0.435 | 0.038 | 0.038 |
| 3 | 0.539 | 3.31 | 0.72 | 0.348 | 0.348 | 0.021 | 0.009 |
| 4 | 0.328 | 0.95 | 0.48 | 0.319 | 0.319 | 0.023 | 0.021 |
| 5 | 0.423 | 2.35 | 0.63 | 0.298 | 0.298 | 0.025 | 0.020 |
| 6 | 1.06 | 13.0 | 0.78 | 0.457 | 0.457 | 0.019 | 0.016 |
| 7 | 3.46 | 75.3 | 0.98 | 0.506 | 0.506 | 0.023 | 0.018 |

End to end, the perplexity on the 16 windows rises by 310% with one step and by 310% with two (logits off by up to 1.33 of their largest value).

![How far the curvature moves per layer, and the warm start's error](../../figures/eigensolves_optimization/eo_warm_start.png)

## 4.3 Reading

- **The curvature is not continuous from one layer to the next.** Even in the middle of the stack the median token's $M$ changes by a third to two thirds of its norm per layer, and its four stiffest directions turn by a large angle (median sine 0.48 to 0.88). Into and out of the stack it changes by a factor: $M$ at layer 0 is about four times larger than at layer 1 (the median top $\omega \Delta t$ is 3.15 at layer 0 and 1.55 at layer 1), and four times smaller at layer 7 than at layer 6 (0.70 against 1.44).
- **Why.** Three things change between two layers, and none of them is small. The well bank is regenerated at every layer from the live context and that layer's depth code, so a slot $k$ holds a different well at the next layer. The token itself moves by order one per layer: the stiff modes turn by $\omega \Delta t$, one to three radians, per step. And the weights $g_k$ are Gaussian in the distance to each well, so a moderate move changes them by factors. The smoothness the platform establishes is that of the flow *within* a layer step under refinement of the step ([Near_Flow_Criteria.md](../../depth_ladder/Near_Flow_Criteria.md)), not that of the curvature *across* layer steps.
- **The refinement cannot help from such a start.** When the starting basis is far from the eigenbasis, the residual $\lVert S - \mathrm{diag}(\lambda) \rVert$ is large, the cluster threshold $\delta$ covers every pair, and the step corrects only the orthonormality. The stiffnesses are then the Rayleigh quotients of the old basis, which is why one and two steps give the same stiffness errors, 30 to 56% of the largest stiffness.
- **The one place a warm start fits is already used.** Within a layer step the linearisation is frozen at the step's start and both A substeps share its modes; in the per-layer flow probes (`substeps_per_layer > 1`) all substeps of a layer share it too (`flow_ctx["lr"]` in `_layer_step_langevin_core`).

**Verdict.** Closed for the layer-to-layer case. It would come back only for a model whose wells do not change with depth and whose layer step is small against the stiff periods, which is not the design of the SR2 arms.
