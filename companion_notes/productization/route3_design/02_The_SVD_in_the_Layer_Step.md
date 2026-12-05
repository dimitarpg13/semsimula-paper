# 2. The Batched SVD in the Layer Step

**What this file is.** Why the training forward pass of the SR2 arms computes a per-token eigendecomposition at every layer, how it computes it (one batched float64 SVD per layer and micro-batch), where its outputs are used, and what it costs. This is the computation route 3 replaces. Symbols are defined in [file 1](01_Definitions.md); the solve's PyTorch and cuSOLVER internals are in [eigensolves_optimization/03](../eigensolves_optimization/03_The_Mode_Solve_in_the_Layer_Step.md), which this file condenses where it overlaps.

## 2.1 The equation one layer integrates

Within a layer the context $\xi$, and with it the well bank, is frozen. Each token then moves under

$$
\dot{h} = v, \qquad m \dot{v} = -m \gamma v + f(h),
$$

for a depth time $\Delta t = 1$, followed by a LayerNorm projection. The force of the well bank is a sum of springs with state-dependent coefficients ([file 1](01_Definitions.md), §1.2). Frozen at the layer's input $h$, its coefficients give the model

$$
f(h') \approx f_a(h') + f_L(h'), \qquad f_L(h') = s_L - L h', \qquad L = G G^{\top},
$$

exact at $h' = h$. The low-rank part $f_L$ carries the anisotropic, stiff part of each well; its operator $L$ has rank at most $P = 32$.

## 2.2 Why the stiff part needs its modes

An explicit step treats a spring $\ddot{x} = -\omega^{2} x$ by kicks of length $\Delta t$; the leapfrog (Störmer–Verlet) step is stable only while $\omega \Delta t \lt 2$. The modes of $L / m$ exceed that: on SR2-NP-L8's best checkpoint the stiffest mode's $\omega \Delta t$ has median 3.15 at layer 0 and reaches 3.98, and from layer 1 on its 99th percentile lies between 2.4 and 3.0 ([file 6, figure 1](06_Verification_and_Cost.md)). So the stiff modes must be integrated exactly. For a linear system with constant coefficients that is possible in closed form, mode by mode: in an orthonormal eigenbasis of $L$, with eigenvectors $u_i$ and eigenvalues $\kappa_i$, each coordinate $z_i = u_i^{\top} x$ is an independent damped oscillator, $\ddot{z} + \gamma \dot{z} + \omega_i^{2} z = \alpha_i$, whose solution over $\tau$ is given by the coefficients $E_{12}$, $E_{22}$, $P$, $Q$ of [file 1](01_Definitions.md), §1.4. The current scheme therefore needs the eigenvectors $u_i$ and eigenvalues $\kappa_i$ of $L$ for every token, at every layer.

## 2.3 How the modes are computed: the Gram route

$L$ is $384 \times 384$ but has rank at most 32. The solve works in the factor space instead, on the $32 \times 32$ Gram matrix.

**Lemma 1 (the Gram route).** Let $G \in \mathbb{R}^{d \times P}$, $M = G^{\top} G$ and $L = G G^{\top}$. If $M v = \lambda v$ with $\lVert v \rVert = 1$ and $\lambda \gt 0$, then $u = G v / \sqrt{\lambda}$ is a unit eigenvector of $L$ with eigenvalue $\lambda$. Every nonzero eigenvalue of $L$ arises this way, and $L$ vanishes on the orthogonal complement of $\mathrm{col}(G)$.

*Proof.* $L u = G G^{\top} G v / \sqrt{\lambda} = G M v / \sqrt{\lambda} = \lambda G v / \sqrt{\lambda} = \lambda u$, and $\lVert u \rVert^{2} = v^{\top} G^{\top} G v / \lambda = v^{\top} M v / \lambda = 1$. Conversely, if $L u = \lambda u$ with $\lambda \gt 0$, then $v = G^{\top} u$ satisfies $M v = G^{\top} G G^{\top} u = \lambda v$ and $v \ne 0$. If $y \perp \mathrm{col}(G)$, then $G^{\top} y = 0$ and $L y = 0$. $\square$

The code (`_gram_eigh`, [`cfc_baoab.py`](../../../notebooks/conservative_arch/parf/cfc_baoab.py), line 401, condensed):

```python
Gd = G.detach()                                    # (B, T, d, P): no gradient through the solve
M = Gd.transpose(-1, -2) @ Gd                      # (B, T, P, P), float32 (TF32 on the A100)
M = (0.5 * (M + M.transpose(-1, -2))).double()     # symmetrise, to float64
M = M + ramp                                       # 1e-12 diagonal ramp, splits exact ties
V, lam, _ = torch.linalg.svd(M)                    # THE BATCHED SVD: one cuSOLVER gesvdjBatched call
inv_sqrt = torch.where(lam > 0, lam.clamp(min=1e-300).rsqrt(), 0)
U = (Gd.double() @ V) * inv_sqrt.unsqueeze(-2)     # u_i = G v_i / sqrt(lambda_i), float64
```

and `lowrank_modes` (line 476) keeps the 16 stiffest columns, zeroes those with $\kappa_i \le 10^{-10}$ and scrubs NaN, which the GPU solver can return without raising on a fully degenerate token.

**The batched SVD.** `torch.linalg.svd` receives a float64 tensor of shape $(8{,}192, 32, 32)$, every token's Gram matrix of the micro-batch, and on the GPU sends it to one `cusolverDnDgesvdjBatched` call: a batched one-sided Jacobi SVD, which cuSOLVER limits to matrices of at most $32 \times 32$, so $P = 32$ sits exactly at its limit. After the call PyTorch copies the convergence flags to the host twice (once to rerun any matrix that did not converge with a slower solver, once to raise on errors): two host synchronisations per call. The SVD is used rather than the symmetric eigensolver because the Jacobi driver proved steadier on repeated eigenvalues.

**How many.** One batched SVD per layer and micro-batch:

| setting | batched SVD calls per optimizer step | host synchronisations from them |
| --- | ---: | ---: |
| layer checkpointing off (A100 80 GB, G4) | 16 | 32 |
| layer checkpointing on (the backward pass recomputes each layer) | 32 | 64 |
| an evaluation (40 batches, with `EVAL_LAYER_CHECKPOINT`) | 640 | 1,280 |

## 2.4 Where the modes are used

The step uses $U$ and $\kappa$ in three places (`_layer_step_langevin_core`, [`model_parf_multixi.py`](../../../notebooks/conservative_arch/parf/model_parf_multixi.py), from line 2022):

```mermaid
flowchart TD
    G["curvature factor G (d x 32), per token"] --> SVD["batched SVD of M = G^T G<br/>float64, 2 host syncs<br/>U (d x 16), kappa (16)"]
    SVD --> A1["A: exact damped flow on span(U) over tau<br/>free drift off span(U)"]
    A1 --> B["B: kick over dt with f(h_mid) - U U^T f_L(h_mid)"]
    B --> O["O: friction exp(-gamma dt) on the velocity,<br/>undone on span(U)"]
    O --> A2["A: exact damped flow on span(U) over tau"]
    A2 --> LN["LayerNorm projection"]
    SVD -. "U, kappa" .-> B
    SVD -. "U" .-> O
    SVD -. "U, kappa" .-> A2
    style SVD fill:#fde7dc,stroke:#eb6834,stroke-width:2px
```

1. **The A substeps** (`lowrank_damped_substep`, line 775): project the state, velocity and force on the modes, advance each mode as a damped oscillator, lift back; off $\mathrm{span}(U)$ the motion is a free drift $h + \tau v$, without friction.

```python
z, wz, fz = proj_modes(U, h), proj_modes(U, v), proj_modes(U, f_lr)      # U^T h, U^T v, U^T f
E12, E22, P, Q = damped_mode_coefficients(kappa / m, gamma, dt, n_terms)  # float64, 40-term series inside
z_new = z + E12 * wz + Q * fz / m;  wz_new = E22 * wz + P * fz / m
h_new = h + dt * v + lift_modes(U, z_new - z - dt * wz)                   # free drift off span(U)
v_new = v + lift_modes(U, wz_new - wz)
```

2. **The kick** subtracts exactly the part of the low-rank force the A substeps carry, its projection on the retained modes; the 16 soft modes stay in the kick, where they are stable because their $\omega \Delta t$ is small:

$$
f_{\mathrm{kick}} = f(h_{\mathrm{mid}}) - U U^{\top} f_L(h_{\mathrm{mid}}).
$$

3. **The O-step** applies $e^{-\gamma \Delta t}$ to the whole velocity, then undoes it on $\mathrm{span}(U)$, where the A substeps already integrate friction: `v_mid + lift_modes(U, proj_modes(U, v_pre_o - v_mid))`.

The kick and the O-step need $U$ itself, not only functions of $L$: they decide which part of the force and of the friction belongs to the exact flow. That is why a replacement of the solve changes the scheme (file 4).

## 2.5 What it costs

- **On the G4** (measured, SR2-NP-L8-2B's second session): the Gram matrices and the batched SVDs take 1.068 s of a micro-batch's 1.648 s forward and backward pass, 65%; the solve with the two A substeps takes 1,135 ms per micro-batch ([eigensolves_optimization/08](../eigensolves_optimization/08_The_GPU_Reading.md)). The G4 has little float64 hardware.
- **On the A100** (estimated): about 205 ms per micro-batch, 23% of the estimated compute, with the SVD at 10 to 30 ms per call ([eigensolves_optimization/02](../eigensolves_optimization/02_Where_the_Training_Step_Goes.md)).
- **Around it**: 41 GB of float64 traffic per micro-batch, the float64 product $U = G V \Lambda^{-1/2}$, and the oscillator coefficients' 40-term float64 series, evaluated twice per layer and differentiated with respect to the learned mass: 14,939 of the step's 20,074 kernels.

## 2.6 What a replacement must deliver

From [eigensolves_optimization/03](../eigensolves_optimization/03_The_Mode_Solve_in_the_Layer_Step.md), §3.8:

1. **Stability**: every mode near the wall $\omega \Delta t = 2$ in the exact flow.
2. **A consistent split**: whatever the flow integrates, the kick must not carry again, and friction applied once.
3. **Accuracy where it matters**: the stiff modes' frequencies and directions.
4. **Determinism and fixed shapes**: no data-dependent branch or shape, so that a checkpoint recompute takes the forward pass's path.
5. **Finite at degenerate tokens**: zeros, not NaN, where $G \approx 0$.
6. **Gradients** as intended: detached as now, unless there is a reason to differentiate (file 4, §4.4).
