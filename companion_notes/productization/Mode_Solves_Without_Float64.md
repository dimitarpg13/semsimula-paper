# The Mode Solves Without Float64

**What this note is.** The integrator of the conservative models (`baoab_cfc_lowrank`, with SR2's exact damped flow and PMX's exactly integrated Poisson-mode wells) solves two small eigenproblems per token at every layer step, in float64. On the G4 card (NVIDIA RTX PRO 6000 Blackwell) these solves take 70% of a training step of L8-PMX-K16-NP. This note defines the solves, says why they were put in float64, measures what each loses in float32, and gives a replacement for the one solve that cannot simply be cast down. Status 2026-12-02: accuracy measured on the CPU at two and at eight layers; speed measured on an A100 80 GB (the replacement saves 23.5% of a forward and backward there); nothing changed in the training code.

## 1. The problem

The GPU timing of PR1 on the G4 (session 2 of L8-PMX-K16-NP, [arm note](../depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md), §4; one forward and backward of 16 windows of 512 tokens, eight layers, median of three):

| solves in float32 | seconds | against all in float64 |
| --- | ---: | ---: |
| none (as trained) | 2.787 | 1.000 |
| the wells' solve | 1.877 | 0.674 |
| all three | 0.825 | 0.296 |

A training step is two such batches plus the optimizer, so the first row is the measured 5.9 s per step, and the remaining 19,340 steps of the arm take about 32 hours. The first-row cost is specific to the card: SR2-NP-L8, which has the $V_{\theta}$ solve but not the wells', ran at 2.4 to 3.7 s per step on A100s, whose float64 throughput is a much larger fraction of their float32 throughput than the G4's. The arm itself finishes in float64; this note is for the arms after it.

## 2. The three solves

All three take detached inputs (no gradient flows through them), run in float64 and return float32. Code in [`cfc_baoab.py`](../../notebooks/conservative_arch/parf/cfc_baoab.py); the model calls them in `model_parf_multixi._layer_step_langevin` (the PMX branch).

**$V_{\theta}$'s stiff modes** (`lowrank_modes` with the `'gram'` driver, which calls `_gram_eigh`). Per token, the curvature of the well bank $V_{\theta}$ restricted to its low-rank part is $L = G G^{\top}$, with $G \in \mathbb{R}^{d \times P}$, $d = 384$, $P = 32$. The integrator needs the eigenvectors $U$ (columns $u_{i}$) and eigenvalues $\kappa_{i}$ of $L$, of which the 16 stiffest go into the exact damped flow and the rest into the explicit kick. `_gram_eigh` forms the $P \times P$ Gram matrix
$$
M = G^{\top} G,
$$
adds a deterministic diagonal ramp of $10^{-12}$ of its largest diagonal entry (to split exactly repeated eigenvalues), decomposes it, $M = V \Lambda V^{\top}$, by a Jacobi SVD, and returns $\kappa_{i} = \lambda_{i}$ and $u_{i} = G v_{i} / \sqrt{\lambda_{i}}$. One iterative $32 \times 32$ solve per token.

**The wells' modes** (`indefinite_lowrank_modes_chol`, with its basis `_cholqr_basis`). With PMX the 16 strongest Poisson-mode wells add a rank-16 indefinite term $-R \mathrm{diag}(\delta W) R^{\top}$ to the curvature. The routine builds an orthonormal basis $Q = [U_{0}, Q_{r}]$ of the span of $V_{\theta}$'s 16 retained modes $U_{0}$ and the wells' directions $R$ (the part of $R$ outside $U_{0}$ orthonormalised by two passes of Cholesky QR), restricts the combined operator to it, an $n \times n$ symmetric matrix with $n = 32$, shifts it to be positive semidefinite and decomposes it by a Jacobi SVD (`_psd_eig_desc`). A second iterative $32 \times 32$ solve per token, on a matrix whose shift keeps its condition number small (the wells' directions have condition numbers of at most 8.71, `debug/verify_pmx_fast.py`).

**The damped-oscillator coefficients** (`damped_mode_coefficients`): elementwise functions of $\kappa_{i}$, $\gamma$ and the step (cosines, sines and exponentials, with a series near critical damping). No solve.

**Why float64.** On 2026-09-17 the first version of `_gram_eigh` ran in float32 and failed on real $G$ at the first training step (`_LinAlgError: ... ill-conditioned or has too many repeated eigenvalues`). Forming $M = G^{\top} G$ squares the condition number: if $G$'s singular values span a ratio $c$, $M$'s span $c^{2}$. On the trained PMX-K16-NP, $G$'s condition number (singular values above $10^{-6}$ of the largest) has median 70 and reaches the cutoff, $10^{6}$, at the 99th percentile, so $M$'s reaches $10^{12}$, beyond float32's resolution of about $6 \times 10^{-8}$. The other two solves were put in float64 with it.

## 3. The variants

`debug/solve_precision.py` replaces the solves by rebinding the functions; `cfc_baoab.py` is not edited. A float32 copy is the function's source with float64 replaced by float32, the tie-breaking ramp raised from $10^{-12}$ to $10^{-6}$ of the scale ($10^{-12}$ is below float32's resolution) and the $10^{-300}$ clamps raised to $10^{-30}$.

| variant | what changes |
| --- | --- |
| `wells32` | the wells' solve and its basis in float32 |
| `vt32` | the well bank's Gram solve in float32 |
| `osc32` | the oscillator coefficients in float32 |
| `all32` | all three in float32 |
| `vtchol` | the well bank's modes by the Cholesky route below, without refinement |
| `vtcholr` | the Cholesky route with one float64 refinement step |
| `fast` | `wells32` and `vtcholr` together; the oscillator coefficients stay in float64 |

**The Cholesky route** (`_gram_chol_svd32`). The squaring is harmless as long as no iterative solve sees the squared matrix in float32. So:

1. Form $M = G^{\top} G$ in float64 (a matrix product), symmetrise it, and add the same ramp as `_gram_eigh` plus a floor of the same size, $10^{-12}$ of the largest diagonal entry. $M$ is then positive definite.
2. Factor $M = R^{\top} R$ by Cholesky in float64. This is a fixed number of operations, about $P^{3}/3$ per token, with no iteration (`torch.linalg.cholesky_ex`, which reports failures instead of raising; none occur after the floor).
3. Decompose $R = W \Sigma V^{\top}$ by a Jacobi SVD in float32. Since $R^{\top} R = M$, $R$'s right singular vectors are $M$'s eigenvectors and its singular values are $G$'s, perturbed by the floor and the ramp (at most $2 \times 10^{-12}$ of the top in the squared values, the size of the ramp `_gram_eigh` already adds). $R$ has $G$'s condition number, not its square, so float32 resolves it: a singular value $\sigma_{i}$ comes out with an absolute error of about $6 \times 10^{-8} \sigma_{1}$, which is a relative error of $6 \times 10^{-8} \sigma_{1}/\sigma_{i}$ instead of the Gram solve's $6 \times 10^{-8} (\sigma_{1}/\sigma_{i})^{2}$.
4. Form $\kappa_{i} = \sigma_{i}^{2}$ and $u_{i} = G v_{i} / \sigma_{i}$ in float64, as `_gram_eigh` does.

**The refinement step** (`_oa_refine`, Ogita and Aishima, *Japan J. Indust. Appl. Math.* 35 (2018), Algorithm 1). Given the approximate eigenvectors $V$ of step 3 and $M$ in float64, with
$$
N = I - V^{\top} V, \qquad S = V^{\top} M V, \qquad \lambda_{i} = \frac{S_{ii}}{1 - N_{ii}},
$$
the corrected basis is $V (I + E)$ with $E_{ii} = N_{ii}/2$ and, for $i \neq j$,
$$
E_{ij} = \frac{S_{ij} + \lambda_{j} N_{ij}}{\lambda_{j} - \lambda_{i}}
$$
where $\lvert \lambda_{j} - \lambda_{i} \rvert \gt \delta$, and $E_{ij} = N_{ij}/2$ otherwise. The threshold $\delta = 2(\lVert S - \mathrm{diag}(\lambda) \rVert + \lVert M \rVert \lVert N \rVert)$ (maximum row sums) is the paper's. Inside a cluster of eigenvalues closer than $\delta$ only the orthonormality is corrected, which is enough because any orthonormal basis of a cluster gives the same operator. Matrix products and elementwise operations only, all in float64; the step squares the error of well-separated eigenpairs. The refined $\lambda_{i}$ replace $\sigma_{i}^{2}$ in step 4.

**Cost on a GPU, by count.** The current solve is one float64 Jacobi SVD of $32 \times 32$ per token. The Cholesky route does a float64 Cholesky of the same size (non-iterative), a float32 Jacobi SVD, and about six float64 batched $32 \times 32$ products for the refinement, besides the two float64 products $G^{\top} G$ and $G V$ the current solve also does. Whether that is cheap on the G4 is the open measurement (§6).

## 4. Results

**Synthetic check** (`G` built with singular values spaced logarithmically over the stated condition number, 2,000 tokens, $d = 384$, $P = 32$; against `_gram_eigh` in float64; all errors relative to the largest stiffness; the operator is $\sum_{i \le 16} \kappa_{i} u_{i} u_{i}^{\top}$; the orthonormality error is the largest entry of $U^{\top} U - I$ over the 16 stiff columns):

| condition number of G | variant | stiffness error | operator error | orthonormality error |
| ---: | --- | ---: | ---: | ---: |
| 1e2 | vt32 | 9.5e-7 | 5.6e-8 | 2.4e-5 |
| 1e2 | vtchol | 2.0e-6 | 5.2e-8 | 2.5e-6 |
| 1e2 | vtcholr | 1.2e-7 | 1.1e-8 | 3.6e-7 |
| 1e4 | vt32 | 7.2e-7 | 4.1e-8 | 1.9e-3 |
| 1e4 | vtchol | 1.4e-6 | 4.8e-8 | 1.2e-5 |
| 1e4 | vtcholr | 6.0e-8 | 7.5e-9 | 3.6e-7 |
| 1e6 | vt32 | 4.8e-7 | 5.2e-8 | 2.8e-1 |
| 1e6 | vtchol | 1.2e-6 | 3.4e-8 | 2.7e-4 |
| 1e6 | vtcholr | 8.9e-8 | 7.5e-9 | 9.0e-5 |

The float32 Gram solve gets the stiffnesses right but not the directions of the softer retained modes: at condition $10^{6}$ the columns of $U$ are off orthonormal by 0.28. The Cholesky route keeps them within $3 \times 10^{-4}$, and the refinement within $10^{-4}$. At condition $10^{6}$ the refinement gains less than the squaring promises, because the soft eigenvalues fall inside its cluster threshold, where it corrects only the orthonormality. A zero $G$, a $G$ of rank 3 and a $G$ with four-fold repeated singular values all give finite results.

**The trained model.** PMX-K16-NP (two layers, step 4, best checkpoint, perplexity 55.24 on these windows), the 16 validation windows of the mechanism ablations (4 batches of 4 × 512 tokens, batch seed 20261009), each variant against float64 on the same tokens. The stiffness columns compare each token's stiffnesses sorted in descending order, relative to the largest in the batch:

| variant | perplexity change | logits, largest relative difference | V_theta stiffnesses | wells' stiffnesses | solver failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| wells32 | +0.00001% | 3.2e-6 | 2.6e-6 | 5.6e-6 | 0 |
| osc32 | +0.00002% | 2.9e-5 | 5.1e-5 | 5.1e-5 | 0 |
| vt32 | +0.0163% | 2.0e-2 | 5.5e-6 | 9.1e-3 | 0 |
| vtchol | +0.0013% | 1.9e-3 | 2.5e-6 | 1.6e-4 | 0 |
| vtcholr | −0.00004% | 1.3e-4 | 2.3e-6 | 7.0e-5 | 0 |
| fast | −0.00003% | 1.3e-4 | 1.9e-6 | 7.0e-5 | 0 |

The wells' stiffnesses for `vt32`, `vtchol`, `vtcholr` and `fast` come from two of the four batches (8,192 token-layer pairs), rerun with the sorted comparison; the other columns are from all four. With `vt32`, 513 of the 8,192 have a wells' stiffness off by more than $10^{-3}$; with every other variant, none. Compared position by position instead of sorted, the wells' stiffnesses of the last four variants differ by up to 0.5 to 1.0 of the largest: a $V_{\theta}$ mode near the inert floor ($\kappa \le 10^{-10}$) is kept in one precision and dropped in the other, which shifts every later index by one. The sorted comparison removes that artefact.

**At eight layers.** L8-PMX-K16-NP at step 25,500 (the running best of its session 2; perplexity 56.54 on the same windows). Its $G$ is far worse conditioned than at two layers: median condition number $6.0 \times 10^{4}$, the reading's cutoff $10^{6}$ at the 99th percentile. All four batches, 65,536 token-layer pairs, the stiffnesses compared sorted for every variant:

| variant | perplexity change | logits, largest relative difference | V_theta stiffnesses | wells' stiffnesses | solver failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| wells32 | +0.00000% | 7.7e-6 | 4.8e-6 | 4.7e-6 | 0 |
| osc32 | +0.00002% | 3.6e-5 | 7.7e-5 | 7.7e-5 | 0 |
| vt32 | −0.0011% | 2.9e-2 | 8.4e-2 | 8.4e-2 | 0 |
| vtchol | +0.00000% | 6.0e-5 | 8.5e-5 | 8.5e-5 | 0 |
| vtcholr | +0.00001% | 1.2e-5 | 8.5e-6 | 8.5e-6 | 0 |
| fast | +0.00001% | 1.3e-5 | 1.1e-5 | 9.3e-6 | 0 |

With `vt32`, 1,775 of the 65,536 have a wells' stiffness off by more than $10^{-3}$; with every other variant, none. Depth does not compound the error of the Cholesky route: `fast` keeps the logits within $1.3 \times 10^{-5}$, ten times closer than at two layers. Peak memory 18.3 GB, 11.5 minutes on 6 threads (output: `scaleup/results/wells_at_depth/solve_precision_l8pmx_step25500_output.txt`).

**Speed on an A100 80 GB** (L8-PMX-K16-NP, session 3, before Cell 6, `LAYER_CHECKPOINT = False`; one forward and backward of 16 × 512 tokens, median of three):

| solves in float32 | seconds | against all in float64 |
| --- | ---: | ---: |
| none (as trained) | 1.474 | 1.000 |
| the wells' solve (`wells32`) | 1.204 | 0.817 |
| all three (`all32`) | 1.053 | 0.714 |
| `vtchol` | 1.358 | 0.921 |
| `vtcholr` | 1.386 | 0.940 |
| `fast` | 1.128 | 0.765 |

The A100 runs the float64 solves 1.9 times faster than the G4, and they take 29% of the forward and backward instead of 70%. `fast` recovers 82% of what `all32` would save (0.346 of 0.421 s), at the accuracy of the table above. On the G4 `fast` was not timed; `wells32` alone saved 33% there.

## 5. Reading

- **The wells' solve can go to float32 as it is.** The model is unchanged to float32 rounding: logits within $3.2 \times 10^{-6}$, no token's stiffnesses off by more than $10^{-5}$.
- **The oscillator coefficients are not the problem.** In float32 they move the logits by $3 \times 10^{-5}$. They cost little on any card, being elementwise, so they can stay in float64.
- **The whole error of `all32` is $V_{\theta}$'s Gram solve**, through the directions of its softer modes, which then enter the wells' solve as its starting basis $U_{0}$.
- **The Cholesky route with refinement removes most of it.** The perplexity is unchanged to $4 \times 10^{-7}$ and the logits to $1.3 \times 10^{-4}$, 150 times closer than `vt32`. That residual is below the rounding the GPU runs already accept: the notebooks enable TF32 for float32 matrix products (`allow_tf32 = True`), which rounds their inputs to 10-bit mantissas, a unit roundoff of $2^{-11} \approx 4.9 \times 10^{-4}$. It is not float32 rounding, so a model trained with it is a new model in the strict sense, though not a different one in any measurable sense.

## 6. Plan

1. **Measure the speed on the G4.** Done on an A100 80 GB instead (session 3 ran there), §4: `fast` 0.765 of float64; the G4 number for `fast` is still open. At the start of the next session of L8-PMX-K16-NP, before Cell 6, as in session 2 (the updated `debug/solve_precision.py` must be on GitHub, fetched with `git checkout origin/main -- notebooks/conservative_arch/scaleup/debug/solve_precision.py`):

   ```python
   SP.gpu_timing(model, variants=('f64', 'wells32', 'fast', 'all32'))
   ```

   `fast` should land between `all32` (0.296) and `wells32` (0.674); where it lands decides whether the Cholesky route is worth its code. On an A100 the gain would be smaller; one timing there, when an A100 session comes, gives the second number.
2. **Measure the accuracy at eight layers.** Done at step 25,500, §4: `fast` within $1.3 \times 10^{-5}$ in the logits, no solver failures. PR1 on the finished L8-PMX-K16-NP checkpoint with `variants=wells32,vt32,osc32,vtchol,vtcholr,fast` (the arm note's CPU queue, §8.8). Deeper models compound the per-layer differences, so the two-layer reading does not settle it.
3. **Then, if both hold, put it in the training code behind switches that default to the current solves**, so that every trained run and checkpoint is unchanged:
   - `lowrank_driver = 'gram_chol'`, a third value beside `'svd'` and `'gram'` in `lowrank_modes`, which already takes the driver from the model config (Cell 0's `LADDER_LOWRANK_DRIVER`, checked in Cell 5). It applies to every arm with SR2's exact flow, with or without wells.
   - A precision switch for the wells' solve (`indefinite_lowrank_modes_chol` and `_cholqr_basis`), used only with PMX.
   - A unit test in `cfc_baoab._self_test` against `_gram_eigh` on the synthetic set of §4, and the build check of the first arm that uses them.
4. **The tag: one token, `ms32` (mode solves in float32), decided 2026-11-30.** The CPU checks cover a few batches on a finished model; they do not show what the change does to perplexity over a whole run, where the differences feed back through training. Measuring that needs arms trained with the switch, kept apart from the float64 arms by their tag. The bf16 switch is the precedent: it changes the training numerics, so it is a different arm, tag `bf16`. The token:
   - covers both switches, the wells' solve in float32 and the Cholesky route. If an arm's curve departs from its float64 reference, PR1 on its checkpoints separates the two parts on the CPU;
   - is added to `_variant_parts` only when the switch is on, so every existing tag is unchanged, and Cell 11 asserts it as it does `pmx`;
   - also stops a run from being resumed across the change, since the Drive folder and checkpoint prefix carry the tag;
   - should stay after the verification. Dropping it later would give the new runs the names of the float64 runs.
5. **Verify on trained arms.** Twins of float64 arms already trained, with the same Cell 0, seed and token budget, plus `ms32`:
   - SR2-NP, which has no wells, so its twin tests the Cholesky route alone;
   - PMX-K16-NP, which adds the wells' solve;
   - L8-PMX-K16-NP, which tests depth.

   GPU runs are not bitwise reproducible, so a twin will differ from its reference even if the switch did nothing. The yardstick is how far a float64 arm moves when rerun with the same seed; the calls for the twins are set against that spread before the first twin runs.

## 7. Files

- Script: [`debug/solve_precision.py`](../../notebooks/conservative_arch/scaleup/debug/solve_precision.py): the CPU check (`THREADS=6 python3 solve_precision.py OUT_DIR FOLDER [variants=...] [batches=4]`, peak 7.6 GB at two layers) and `gpu_timing(model, variants=...)` for a Colab session.
- The solves: [`parf/cfc_baoab.py`](../../notebooks/conservative_arch/parf/cfc_baoab.py), `_gram_eigh`, `lowrank_modes`, `_cholqr_basis`, `indefinite_lowrank_modes_chol`, `_psd_eig_desc`, `damped_mode_coefficients`.
- Related: [Stage1_CPU_Levers.md](Stage1_CPU_Levers.md), lever N5 (the same Gram matrix by a float64 symmetric eigensolver for CPU inference); [L8_PMX_K16_NP_Wells_at_Depth.md](../depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md), §4 (the timing and the first accuracy check).
