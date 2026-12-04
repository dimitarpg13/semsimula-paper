# 3. The Mode Solve in the Layer Step

**What this file is.** A walk through the code path of the per-token mode solve in the layer step of the SR2 arms (`integrator = 'baoab_cfc_lowrank'` with `LOWRANK_DAMPED_FLOW = True`, the `sr2` in the tag), as SR2-NP-L8 and SR2-NP-L8-2B run it: what each line computes, with which shapes and dtypes, which PyTorch operations it becomes, and what those do on the A100 and on the CPU. The PyTorch internals were read in the PyTorch source at tag v2.9.0 and checked against `main` (2026-12-04); the cited files are in `pytorch/pytorch`. Section 8 lists what any replacement of the solve has to deliver.

**Sizes used throughout.** Width $d = 384$; $K = 8$ wells in one joint bank (`V_THETA_COUPLING = 'joint'`, `V_THETA_WELLS_PER_HEAD = 8`); rank $r = 4$ per well (`ANISO_RANK = 4`); so $P = K r = 32$ columns in the curvature factor. A training micro-batch is 16 windows of 512 tokens, 8,192 tokens, and every per-token tensor below has those 8,192 rows. Layer step $\Delta t = 1$ (`cfg.dt`), half step $\tau = \Delta t / 2$, friction $\gamma = 0.1$ (`FIXED_GAMMA`), 16 retained modes (`LOWRANK_MAX_MODES = 16`), driver `'gram'` (`LADDER_LOWRANK_DRIVER`).

## 3.1 Where the solve sits

One layer step is a palindromic A–B–O–A sequence: an exact half step of the stiff low-rank part of the well bank (A), one kick with every other force (B), exact friction (O), and the exact half step again (A). The solve runs once per layer step, before the first A, and both A substeps reuse its modes.

```mermaid
flowchart TD
    H["token state h, previous state h_prev"] --> XI["context channels: xi = xi_module(h)<br/>five causal T x T mixtures"]
    XI --> WG["well generator: context_components(xi)<br/>centres, precisions, factors B_k, weights, per token"]
    WG --> HG["harmonic_terms_lowrank(xi, h)<br/>curvature factor G, d x 32"]
    HG --> MS["lowrank_modes(G): THE MODE SOLVE<br/>M = G^T G, SVD in float64, U = G V / sigma<br/>16 modes U, stiffnesses kappa"]
    MS --> A1["A: lowrank_damped_substep over tau<br/>exact damped flow on span(U)"]
    A1 --> B["B: forces at h_mid, kick over dt<br/>minus the part the flow carries, P_U f_L"]
    B --> O["O: ou_step, exact friction<br/>undone on span(U)"]
    O --> A2["A: lowrank_damped_substep over tau<br/>same U, kappa, force at h_mid"]
    A2 --> LN["LayerNorm projection, encode velocity"]
    MS -. "U, kappa reused" .-> A2
    style MS fill:#fde7dc,stroke:#eb6834,stroke-width:2px
```

In the code ([`model_parf_multixi.py`](../../../notebooks/conservative_arch/parf/model_parf_multixi.py)): `_layer_step_langevin` (line 1896) computes the context `xis` (line 1952) and the well parameters `vtheta_comps` (line 1970) and calls `_layer_step_langevin_core` (line 1985). There: the velocity is decoded (line 1994), the curvature factor is built (line 2036), the solve runs (line 2085), the low-rank force at the step's start is formed (lines 2091 and 2092), the first A substep runs (line 2133), the kick (from line 2155), the O-step and its undo on the modes (lines 2183 to 2195), the second A substep (from line 2197, the force recomputed at the midpoint on line 2199, the substep on line 2206) and the LayerNorm projection (line 2221).

## 3.2 The curvature factor G

The well bank is a mixture of anisotropic Gaussians. Well $k$ has a centre $\mu_k$, a diagonal precision $a_k$, a factor $B_k \in \mathbb{R}^{d \times r}$ and a weight $w_k$, all generated per token from the concatenated context (§3.7 of this file). Its precision is $\mathrm{diag}(a_k) + B_k B_k^{\top}$, and its weight at the token state $h$ is

$$
g_k = w_k \exp\left(-\tfrac{1}{2} q_k\right), \qquad q_k = (h - \mu_k)^{\top} \mathrm{diag}(a_k) (h - \mu_k) + \lVert B_k^{\top} (h - \mu_k) \rVert^{2}.
$$

`harmonic_terms_lowrank` ([`model_aniso_gaussian_vtheta.py`](../../../notebooks/conservative_arch/parf/model_aniso_gaussian_vtheta.py), line 357) splits the frozen force at $h$ into a diagonal spring and a low-rank part with the operator

$$
L = G G^{\top}, \qquad G = \left[ \sqrt{g_1} B_1, \dots, \sqrt{g_K} B_K \right] \in \mathbb{R}^{d \times P}.
$$

Column $k r + j$ of $G$ is column $j$ of well $k$'s factor scaled by $\sqrt{g_k}$ (the reshape at the end of the function, `Gk.movedim(-3, -2).reshape(..., d, K * rank)`). The low-rank force at a point $h'$ near $h$ is $f_L(h') = s_L - L h'$ with $s_L = G \mu_G$, where $\mu_G \in \mathbb{R}^{P}$ (returned as `Gmu`) holds, for each well $k$, the entries of $B_k^{\top} \mu_k$ scaled by $\sqrt{g_k}$. The model never forms the $d \times d$ operator: every product with $L$ is two thin products, $G (G^{\top} x)$ (`_lowrank_matvec`, line 2263).

PyTorch: `proj_wells` (an `einsum`, `'...kd,...kdr->...kr'`) for $B_k^{\top}(h - \mu_k)$, elementwise `exp`, `mul` and `sum` for $g_k$ and the diagonal spring, and a view plus one copy for the reshape of $G$. One detail matters for gradients: $\sqrt{g_k}$ is computed as $\sqrt{w_k} \exp(-q_k / 4)$, not as `g.sqrt()`, because a well far from $h$ underflows to $g_k = 0$, where the derivative of the square root is infinite and autograd would form $\infty \times 0$. All of this is float32, under autograd, with $8{,}192 \times 8 \times 384$ elements per tensor: memory-bound elementwise work, about 81 ms per micro-batch in the accounting of [file 2](02_Where_the_Training_Step_Goes.md).

## 3.3 The solve: lowrank_modes and _gram_eigh

`lowrank_modes` ([`cfc_baoab.py`](../../../notebooks/conservative_arch/parf/cfc_baoab.py), line 476) returns the eigenvectors $u_i$ and eigenvalues $\kappa_i$ of $L$, the 16 largest. With the `'gram'` driver it calls `_gram_eigh` (line 401), which works on the $P \times P$ Gram matrix instead of the $d \times P$ factor. The nonzero eigenvalues of $L = G G^{\top}$ and of $M = G^{\top} G$ coincide, and if $v_i$ is an eigenvector of $M$ with eigenvalue $\lambda_i$, then

$$
u_i = \frac{G v_i}{\sqrt{\lambda_i}}
$$

is the unit eigenvector of $L$ with the same eigenvalue. The steps, each with what PyTorch does:

```mermaid
flowchart LR
    G0["G, float32<br/>8192 x 384 x 32"] -->|"detach()"| G1["Gd"]
    G1 -->|"Gd^T @ Gd: aten::bmm, float32<br/>TF32 tensor cores on the A100"| M0["M, 8192 x 32 x 32"]
    M0 -->|"symmetrise, .double(),<br/>diagonal ramp 1e-12"| M1["M, float64"]
    M1 -->|"torch.linalg.svd<br/>cuSOLVER gesvdjBatched<br/>2 host syncs"| VL["V, lambda (descending)"]
    VL -->|"Gd.double() @ V: aten::bmm float64<br/>times rsqrt(lambda)"| U0["U, float64 -> float32"]
    U0 -->|"first 16 columns<br/>floor 1e-10, where, nan_to_num"| U1["U 384 x 16, kappa 16"]
```

1. **Detach.** `Gd = G.detach()` (line 541). No gradient flows through the solve: the modes and stiffnesses are constants of the step for autograd, and the gradient reaches the model through the force and the state, which the substeps take as inputs. So the solve costs nothing in the backward pass, and any replacement that keeps the outputs detached keeps this property.
2. **The Gram matrix.** `M = Gd.transpose(-1, -2) @ Gd` (line 443). On a tensor of shape $(B, T, d, P)$ the `@` operator (`aten::matmul`) folds the leading dimensions into one batch dimension and calls `aten::bmm`: one batched matrix product, $8{,}192$ products of $32 \times 384$ by $384 \times 32$, in **float32**. On the GPU the ladder notebook sets `torch.backends.cuda.matmul.allow_tf32 = True` in its setup cell, so cuBLAS runs this product on the TF32 tensor cores, which round the inputs to a 10-bit mantissa (unit roundoff $2^{-11} \approx 4.9 \times 10^{-4}$) and accumulate in float32. The float64 decomposition in the next step therefore works on a matrix whose entries carry TF32 rounding. That bounds the relative accuracy of the stiff eigenvalues at about $10^{-3}$ on the GPU, whatever the precision of the decomposition, and it is benign for the dynamics: the modes whose directions the rounding scrambles are the soft ones, whose flow is nearly a free drift in any direction (§3.8). On the CPU (the readings of this folder and of [Mode_Solves_Without_Float64.md](../Mode_Solves_Without_Float64.md)) the product is plain float32.
3. **Symmetrise, cast, split ties.** `M = (0.5 * (M + M.transpose(-1, -2))).double()`, then a diagonal ramp of $10^{-12}$ of the largest diagonal entry times $i / P$ (`amax`, `arange`, `diag_embed`, `add`). The ramp splits exactly repeated eigenvalues, on which the solver can fail to converge; within a degenerate block any orthonormal basis gives the same operator, so the choice does not change the dynamics. Each of these is one elementwise kernel over $8{,}192 \times 32 \times 32$ elements.
4. **The decomposition.** `V, lam, _ = torch.linalg.svd(M)` (line 465). For a symmetric positive semidefinite matrix the SVD and the eigendecomposition coincide, and the code uses the SVD because the Jacobi SVD driver proved steadier than the symmetric eigensolver on repeated spectra (the 2026-09-17 failure in the function's docstring). What PyTorch does with it:
   - **On CUDA** (`aten/src/ATen/native/cuda/linalg/BatchLinearAlgebraLib.cpp`, `svd_cusolver`): with `driver=None` the default is `'gesvdj'`, and for matrices with both sides at most 32 PyTorch calls `svd_cusolver_gesvdjBatched`, which is **one** `cusolverDnDgesvdjBatched` call for all 8,192 matrices (a batched one-sided Jacobi SVD; cuSOLVER limits it to matrices of at most $32 \times 32$, so $P = 32$ is exactly at the limit). Before the call the input is copied into a batched column-major layout (`cloneBatchedColumnMajor`). PyTorch sets the tolerance to the machine epsilon of the dtype, at most 400 sweeps (`cusolver_gesvdj_max_sweeps`, against cuSOLVER's default of 100), and sorted output.
   - **Two device-to-host synchronisations per call.** After the solve, `_check_gesvdj_convergence` copies the `info` array to the host (`infos.cpu()`, commented in the source as "This function will cause a device-host sync") and reruns every matrix that did not converge with cuSOLVER `gesvd`, one matrix at a time in a host loop, with a one-time warning. Then `linalg_svd` calls `_linalg_check_errors`, which evaluates `infos.any().item()`, a second synchronisation (`aten/src/ATen/native/BatchLinearAlgebra.cpp`). The CPU waits for the GPU at each, so the launch queue drains and the next kernels start only after the CPU has launched them again. Eight calls per micro-batch make at least 16 synchronisations per micro-batch and 32 per optimizer step. The documentation of `torch.linalg.svd` does not mention this; that of `torch.linalg.eigh` does ("this function synchronizes that device with the CPU"). The GPU's 94 to 100% utilisation during training ([plan note §8](../../depth_ladder/Conservative_Parity_at_2B_Plan.md)) says the bubbles are short.
   - **The non-converged fallback** is a latent cost: a micro-batch in which some matrices exhaust 400 sweeps pays a host loop of `gesvd` calls for them. Its frequency in training is not logged; a one-time warning ("... gesvdj ... did not converge ...") in a session's output would show it.
   - **On the CPU** (`aten/src/ATen/native/BatchLinearAlgebraKernel.cpp`): LAPACK `dgesdd` in a serial C++ loop over the batch, which is why the CPU readings spend relatively more time in the solves than the GPU does.
   - **Cost on the A100.** No measurement of this call alone exists. A Jacobi sweep over a $32 \times 32$ matrix visits its 496 index pairs, each a rotation of two vectors of length 32 in the matrix and in the accumulated singular vectors, about $10^{5}$ floating-point operations, and a converged solve takes several sweeps; the A100 runs float64 at 9.7 TFLOPS (19.5 with its float64 tensor cores, which a Jacobi kernel does not use), and the batched kernel is limited by latency and shared memory more than by arithmetic. The accounting therefore carries the call as a range, 10 to 30 ms per call at 8,192 tokens ([file 2](02_Where_the_Training_Step_Goes.md)). The docstring's 14.1 ms for "GRAM+EIGH (32x32)" was measured on the first version of the function, a float32 `eigh`, before the move to the float64 SVD.
5. **The eigenvectors of L.** `lam.clamp(min=0.0)`; `inv_sqrt = torch.where(lam > 0, lam.clamp(min=1e-300).rsqrt(), 0)`; `U = (Gd.double() @ V) * inv_sqrt.unsqueeze(-2)` (line 472): a cast of $G$ to float64 (`aten::_to_copy`, $8{,}192 \times 384 \times 32$ elements, 805 MB in float64) and a float64 `aten::bmm`, $8{,}192$ products of $384 \times 32$ by $32 \times 32$ (51.5 GFLOP per micro-batch, on the float64 tensor cores of the A100), then the cast back to float32. The square root of a vanishing eigenvalue would blow the column up, so those columns are zeroed here.
6. **Truncation and masking** in `lowrank_modes`: the first 16 columns and values (`S[..., :q] ** 2`, `U_full[..., :, :q]`); `keep = torch.isfinite(lam) & (lam > floor)` with `floor = 1e-10`; `torch.where(keep, U, 0)` and `torch.nan_to_num(U)`, because a fully degenerate token can make the GPU solver return NaN without raising and `NaN * 0` would poison the gradient. Output: $U \in \mathbb{R}^{d \times 16}$ (float32, orthonormal columns, zero columns inert) and $\kappa \in \mathbb{R}^{16}$.

Per micro-batch the solve launches 288 kernels (8 calls), moves about 70 GB, 41 GB of it float64, and does 51.5 GFLOP of float32 and 51.5 GFLOP of float64 matrix products besides the 8 SVD calls (accounting, [file 2](02_Where_the_Training_Step_Goes.md)).

```mermaid
sequenceDiagram
    participant CPU as Python and the CUDA launch queue
    participant GPU as A100
    CPU->>GPU: launch the kernels of the layer step up to the Gram matrix
    CPU->>GPU: cusolverDnDgesvdjBatched (8,192 matrices)
    CPU->>GPU: copy info to the host
    GPU-->>CPU: info (sync 1: the CPU waits for all queued work)
    Note over CPU: rerun non-converged matrices with gesvd, if any
    CPU->>GPU: infos.any()
    GPU-->>CPU: .item() (sync 2)
    CPU->>GPU: launch U = G V / sigma, the substeps, the kick ...
    Note over GPU: idle until the first new kernel arrives
```

## 3.4 The oscillator coefficients

With the modes in hand, each retained mode $i$ follows, over the half step $\tau$, the forced damped oscillator

$$
\ddot{z} + \gamma \dot{z} + \omega_i^{2} z = \alpha_i, \qquad \omega_i^{2} = \kappa_i / m,
$$

with $z(0) = 0$ (coordinates relative to the substep's start), $\dot{z}(0)$ the mode's velocity and $\alpha_i$ the mode's component of the frozen low-rank force divided by the mass. Its exact solution is linear in the two inputs, $z(\tau) = E_{12} \dot{z}(0) + Q \alpha_i$ and $\dot{z}(\tau) = E_{22} \dot{z}(0) + P \alpha_i$, and `damped_mode_coefficients` (line 712) evaluates the four coefficients per mode, in float64, for every damping regime: under-damped (cosine and sine of the damped frequency), over-damped (hyperbolic functions) and the limit $\omega_i \to 0$, without dividing by a vanishing $\omega_i^{2}$. The position response to the forcing, $Q = (1 - E_{11}) / \omega_i^{2}$, cancels catastrophically when $\omega_i \tau$ is small, so there it is summed from its Taylor recurrence in time,

$$
T_{n+2} = -\frac{\gamma \tau (n+1) T_{n+1} + \omega_i^{2} \tau^{2} T_n}{(n+2)(n+1)}, \qquad T_1 = 0, \quad T_2 = \tau^{2}/2,
$$

with 40 terms.

PyTorch: the recurrence is a Python `for` loop of 40 iterations, each a handful of elementwise float64 kernels (`mul`, `add`, `div`, `neg`) on a tensor of $8{,}192 \times 16$ elements, 1 MB. In training both switches that would shorten it are off (`SERIES_TERMS_AUTO = False`, `SERIES_ONLY_WHERE_USED = False`), so all 40 terms are computed for every mode, and `torch.where` then discards them wherever the closed form is used. The coefficients are evaluated twice per layer step (once per A substep). And they are **in the autograd graph**: $\omega_i^{2} = \kappa_i / m$, and the mass $m$ is learned (`compute_mass`, [`model_parf.py`](../../../notebooks/conservative_arch/parf/model_parf.py) line 1043: a global mass or a softplus of the token's log-frequency surprisal with learned parameters), so the backward pass runs the derivative of every term with respect to $m$. The result is 14,939 kernels per micro-batch, 74% of all kernels the step launches, each moving about a megabyte: launch-bound work, about 60 ms per micro-batch at a floor of 4 µs per kernel.

## 3.5 The exact substep

`lowrank_damped_substep` (line 775):

```python
z = proj_modes(U, h);  wz = proj_modes(U, v);  fz = proj_modes(U, f_lr)      # U^T h, U^T v, U^T f
E12, E22, P, Q = damped_mode_coefficients(kappa / m, gamma, dt, n_terms)
a = fz / m
z_new = z + E12 * wz + Q * a;  wz_new = E22 * wz + P * a
h_new = h + dt * v + lift_modes(U, z_new - z - dt * wz)                         # free drift off span(U)
v_new = v + lift_modes(U, wz_new - wz)
```

`proj_modes` and `lift_modes` are `einsum` calls (`'...dq,...d->...q'` and `'...dq,...q->...d'`). With two operands `torch.einsum` does not use `opt_einsum` (`torch/functional.py`, which reserves the path optimisation for three or more operands); the C++ `einsum` (`aten/src/ATen/native/Linear.cpp`, `sumproduct_pair`) permutes and reshapes the operands and calls `aten::bmm`, here $8{,}192$ products of $16 \times 384$ by $384 \times 1$: matrix-vector products, memory-bound, float32 (TF32 on the A100). Off the span of the modes the substep is a free drift, $h + \tau v$; on it, the exact damped flow.

## 3.6 How the kick and the O-step stay consistent with the flow

The split is exact only if the force the A substeps integrate is removed from the kick, and only that force. The kick at the midpoint subtracts the projection of the low-rank force on the retained modes (line 2177),

$$
f_{\mathrm{kick}} = f_{\theta}(h_{\mathrm{mid}}) - U U^{\top} f_L(h_{\mathrm{mid}}),
$$

so the 16 soft modes that were not retained stay in the explicit kick, where they are stable only while their $\omega \Delta t$ stays under 2 (the stability wall of an explicit step). Friction: the O-step applies $e^{-\gamma \Delta t}$ to the whole velocity (`ou_step`, line 1131), and since the A substeps already integrate friction on the span of $U$, the code undoes the O-step there (line 2195): `v_mid + lift_modes(lr_U, proj_modes(lr_U, _v_pre_o - v_mid))`. Both lines need $U$ itself, not only functions of $L$, which matters for route 3 ([file 6](06_Route_3_The_Flow_Without_Eigenvectors.md)).

## 3.7 The well generator, for scale

The solve's input comes from the most expensive part of the step. Per token and layer the joint bank maps the concatenated context of the five channels, $5 \times 384 = 1{,}920$ numbers plus the layer's depth code, through four dense maps (`_components`, [`model_aniso_gaussian_vtheta.py`](../../../notebooks/conservative_arch/parf/model_aniso_gaussian_vtheta.py) line 210): the centres (`mu_proj`, $8 \times 384$ outputs), the diagonal precisions (`a_proj`, $8 \times 384$, through a softplus), the factors (`B_proj`, $8 \times 384 \times 4 = 12{,}288$ outputs) and the weights (`w_proj`, 8, through a softmax): 18,440 outputs, $1{,}920 \times 18{,}440$ weights, 35.4 of the model's 76.6 million parameters. That is 70.8 MFLOP per token and layer in the forward pass, against about 10 MFLOP for a whole layer of FF14, the GPT-2 baseline of the same width. Per micro-batch, forward and backward, 13.9 TFLOP, the largest item of the step ([file 2](02_Where_the_Training_Step_Goes.md)).

## 3.8 What a replacement of the solve has to deliver

1. **Stability.** Every mode whose $\omega \Delta t$ approaches 2 must be in the exact flow; the explicit kick may keep only modes well under the wall.
2. **Consistency of the split.** Whatever the flow integrates, the kick must not also carry, and the friction must be applied once. Today both are done with $U$ (§3.6).
3. **Accuracy where it matters.** The stiff modes' frequencies and directions set the flow; the soft modes' directions barely matter, because their flow over $\tau$ is close to a free drift in any direction. The current path already lives with TF32 rounding of the Gram matrix on the GPU (§3.3, step 2), which scrambles the softest directions.
4. **Determinism and fixed shapes.** No data-dependent branch or shape and no CPU fallback, so that a gradient-checkpointed recompute takes the same path as the forward pass (the reason `_randomised_svd_det` and `_gram_eigh` are branch-free).
5. **Finite at degenerate tokens.** A token far from every well has $G \approx 0$; the output must be zeros, not NaN.
6. **Detached outputs**, as now (§3.3, step 1), unless a route has a reason to differentiate through the modes.
