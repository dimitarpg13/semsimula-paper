# The Eigensolve Off the Sphere

**Status (2026-12-09).** A CPU fine-tune of SR2-NP-L8 without the per-step projection stopped at step 41 with a linear-algebra error in the low-rank modes' eigensolve. Cause: LAPACK's divide-and-conquer SVD does not converge on one particular $32 \times 32$ matrix, which every other solver tried handles. Fixed by a retry that runs only when the SVD raises, so every solve that converges keeps its bits. Checked on the saved failing input and on SR2-NP-L8's best checkpoint (§6).

## Contents

1. [The eigensolve](#1-the-eigensolve)
2. [The failure](#2-the-failure)
3. [The input](#3-the-input)
4. [Why only inside the batch](#4-why-only-inside-the-batch)
5. [The fix](#5-the-fix)
6. [Checks](#6-checks)
7. [On the GPU](#7-on-the-gpu)

## 1. The eigensolve

**What it computes.** SR2 integrates the stiff part of $V_\theta$'s force exactly. At the state $h$ of a token, the anisotropic Gaussian wells give a low-rank factor

$$
G = \left[ \sqrt{g_1} B_1, \ldots, \sqrt{g_K} B_K \right] \in \mathbb{R}^{d \times P}, \qquad P = K r,
$$

where $K = 8$ is the number of wells, $r = 4$ each well's rank, $B_k$ ($d \times r$) well $k$'s low-rank precision factor, and $g_k = w_k \exp(-\tfrac{1}{2} q_k(h))$ its activation at $h$: its weight $w_k$ times a Gaussian in its quadratic distance $q_k(h)$ from its centre. So $P = 32$, and a well far from the state contributes four columns scaled by a small $\sqrt{g_k}$. The operator $L = G G^{\top}$ ($d \times d$, symmetric, positive semidefinite) is the curvature the A substeps integrate on its eigenmodes (`lowrank_cfc_substep`). Code: `parf/model_aniso_gaussian_vtheta.py`, `harmonic_terms_lowrank`.

**How.** The nonzero eigenvalues of $L$ are those of the $P \times P$ Gram matrix $M = G^{\top} G$. If $M v = \lambda v$ with $\lambda \gt 0$, then $u = G v / \sqrt{\lambda}$ is a unit eigenvector of $L$ with the same eigenvalue. `cfc_baoab._gram_eigh` forms $M$ as the float32 product of $G^{\top}$ and $G$ for every token at once, symmetrises it as $\tfrac{1}{2}(M + M^{\top})$, converts it to float64 and adds a diagonal ramp:

$$
M \leftarrow M + s \mathrm{diag}(0, 1, \ldots, P - 1) \cdot \frac{10^{-12}}{P}, \qquad s = \max_i M_{ii}.
$$

The ramp separates exactly repeated eigenvalues. A degenerate block may be represented by any orthonormal basis without changing $L$, so the ramp fixes one choice deterministically. The batched `torch.linalg.svd` then gives the eigenvectors $V$ and eigenvalues in descending order; on the CPU it calls LAPACK's divide-and-conquer driver (gesdd). `lowrank_modes` drops every mode with eigenvalue at most $10^{-10}$.

**Why this way.** One $32 \times 32$ solve per token replaces an SVD of the $384 \times 32$ factor. On an A100 that made the solve about 240 times faster than the randomised route it replaced (the function's docstring).

## 2. The failure

**The run.** `debug/no_layernorm_finetune.py variant=off_all learn_gamma=1` on SR2-NP-L8's best checkpoint (0.53B tokens). It ran without the projection at every layer, with the friction freed, 2 sequences of 512 tokens per step. At step 41 it stopped with

```text
_LinAlgError: linalg.svd: (Batch element 246): The algorithm failed to converge because the input matrix is ill-conditioned or has too many repeated singular values (error code: 1).
```

**Deterministic.** Rerun with `diag=1`, it failed at the same step, at layer 5, on the same element: token 246 of the first sequence. The diagnostic mode saved the call's input $G$ for all 1,024 tokens. The same fine-tune with the friction fixed, the tangent-velocity variant and the controls with the projection ran their 100 steps without raising.

## 3. The input

![The factor G and the Gram spectrum of the failing token](../figures/layernorm/eig_failure.png)

- **No NaN, infinity or subnormal number anywhere.** $G$ is finite and contains no subnormal entry (none below float32's smallest normal number, $1.2 \times 10^{-38}$).
- **The wells span 13 decades.** The column norms come in blocks of four, one block per well (left panel). Well 7's columns are about 0.3, well 2's about $3 \times 10^{-14}$: at this token's state, well 2 is all but inactive.
- **The spectrum.** Well 2 gives four exact eigenvalues of $G^{\top} G$ of $5$ to $8 \times 10^{-28}$; in the solved matrix the ramp replaces them by $3.4$ to $4.7 \times 10^{-14}$, below the floor, so they are dropped as intended.
- **The float32 forming error.** The solved matrix differs from the exact Gram by up to $8.2 \times 10^{-9}$ per entry. Eight eigenvalues lie between the floor and that error. They are kept although rounding sets their size. Their curvature is below $10^{-8}$, so they do nothing in the step.

## 4. Why only inside the batch

- **The two products differ.** Formed on its own, token 246's Gram converges. The batched float32 product forms it up to $7.5 \times 10^{-9}$ away from the single-matrix product: the products are summed in a different order.
- **The fault follows the matrix.** gesdd fails on the batched matrix and converges on the single one. The batched matrix fails alone too, at 1, 2, 4 and 6 threads, and inside any sub-batch that contains it. Of the 1,024 batched matrices it is the only one that fails.
- **Every other route converges on it.** Each gives the same operator $U \mathrm{diag}(\lambda) U^{\top}$ as the converging single matrix, to $5.5 \times 10^{-8}$ relative. That is the size of the difference between the two matrices.

| solver on the failing matrix | result |
| --- | --- |
| `torch.linalg.svd(M)` (gesdd, as coded) | does not converge |
| `torch.linalg.svd` of the transposed matrix | does not converge |
| `torch.linalg.eigh(M)`, eigenvalue magnitudes in descending order | converges |
| `torch.linalg.svd(M / s)`, values multiplied back by the scale | converges |
| SciPy's gesdd (a different LAPACK build) | converges |
| SciPy's gesvd (QR iteration) | converges |
| the ramp at 1e-11 or 1e-10 of the scale instead of 1e-12 | converges |

**Reading.** This is a convergence failure of one LAPACK routine on one matrix. Nothing about the state's numbers is wrong, and the matrix carries no difficulty that the other solvers see.

- **Wide spectra are common in this run.** At step 0 a token at each of layers 4 to 7 already has a well block that is exactly zero (the activation underflowed in float32).
- **Subnormal columns are not the cause.** In the failing batch, another token at layer 5 has a column of norm about $4 \times 10^{-40}$, in float32's subnormal range. Its SVD converges.
- **One failure in the whole run.** Rerun with the fix, the same fine-tune raised in one batched call over its 100 steps, training and evaluations together. It fell between the evaluations at steps 25 and 50, the stretch in which the original run stopped at step 41, and the rescaled SVD solved it. The evaluations at steps 0, 10 and 25 equal the crashed run's to the last digit.
- **Not yet shown.** The diagnostic records give the solve's input only for the failing step, so neither a spread of column norms nor a particular kind of inactive well is known to raise the failure rate.

**Reproducer.** `notebooks/conservative_arch/scaleup/results/<SR2-NP-L8 0.53B tag>/layernorm/gram_failure_step41_layer5_element246.npz` stores the token's $G$ (float32), the matrix as the batch formed it (`M_batched`, on which `torch.linalg.svd` raises) and as the single product formed it (`M_single`).

## 5. The fix

`cfc_baoab._gram_svd_desc(M, s)`, called by `_gram_eigh` in place of the bare SVD:

1. **The SVD as coded.** `torch.linalg.svd(M)`. When it returns, its output is used as it is.
2. **If it raises: the same decomposition, rescaled.** The SVD of the whole batch with each matrix divided by its $s$. If $M / s = U \Sigma V^{\top}$, then $M = U (s \Sigma) V^{\top}$, so the vectors are $U$ and the values $s \Sigma$. The input's bits differ, the decomposition is the same.
3. **If that raises too: the symmetric eigensolve.** For a symmetric $M = Q \Lambda Q^{\top}$ the singular values are $\lvert \lambda_i \rvert$ and the left singular vectors are the eigenvectors up to sign; the eigenvalues' magnitudes are sorted in descending order. The operator $U \mathrm{diag}(\lambda) U^{\top}$ does not see the signs.

**Properties.**

- **Bits.** A batch the SVD solves never reaches the retry, so its bits are those of the code before the fix.
- **Determinism.** Which path runs depends only on $M$'s bits. A gradient-checkpoint recompute, which forms the same $M$, takes the same path as the forward it repeats.
- **Gradients.** The rescaled SVD is the same function of $M$ as the SVD, so its gradient is the same.
- **Count.** `cfc_baoab.GRAM_SVD_FALLBACKS` counts the batched calls that raised and which retry solved them. A warning is printed. The fine-tunes record the count at each evaluation. In the ladder notebook, Cell 6's `LN norms` line logs it for the arms without the projection ([The_Plain_Arm_From_Scratch.md](The_Plain_Arm_From_Scratch.md)).

## 6. Checks

`debug/gram_fallback_check.py`, on the saved input and on SR2-NP-L8's best checkpoint. The operator error compares the operator rebuilt from the returned modes, $U \mathrm{diag}(S^{2}) U^{\top}$, with $G G^{\top}$ formed in float64, as the largest entry difference relative to the largest entry, per token:

| check | result |
| --- | --- |
| the as-coded SVD on the saved batch | raises |
| `_gram_eigh` with the retry on the saved batch | returns; one call raised and the rescaled SVD solved it; output finite |
| the operator error over the 1,024 tokens | at most 1.8e-7, median 5.6e-8 (float32 output) |
| logits on 4 windows and every gradient of one window on the trained model, against the solve without the retry | bit-identical; no retry |
| the same computation run twice | bit-identical |
| the crashed fine-tune rerun with the retry (100 steps, friction learned) | completes; one call raised and the rescaled SVD solved it; the evaluations before the failure equal the crashed run's |

Outputs: `gram_fallback_check_sr2-np-l8-0p5b-best.json` and the rerun's `no_layernorm_finetune_sr2-np-l8-0p5b-best-fix_off_all_learngamma.json` in the same `layernorm/` folder.

## 7. On the GPU

On CUDA, `torch.linalg.svd` calls cuSOLVER, a different driver. Its behaviour off the sphere is not tested yet. If it raises, the same retry applies. The from-scratch arm without the projection is the first GPU run that can meet such inputs, and its log reports the retry count after every evaluation.
