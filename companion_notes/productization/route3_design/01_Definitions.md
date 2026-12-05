# 1. Definitions

**What this file is.** Every term and quantity the design uses, defined once, with its symbol, its size in SR2-NP-L8 and SR2-NP-L8-2B, and where it lives in the code. Later files refer back here. Symbols are listed in the order the argument needs them: the model and its layer step (§1.1), the well bank and its low-rank operator (§1.2), the mode solve and its batched SVD (§1.3), the exact flow (§1.4), route 3 (§1.5), numerics (§1.6) and training mechanics (§1.7).

## 1.1 The model and its layer step

- **Token state** $h \in \mathbb{R}^{d}$: the position of one token at a layer boundary, a vector of width $d = 384$. A training micro-batch holds $B T = 16 \times 512 = 8{,}192$ of them per layer.
- **Velocity** $v \in \mathbb{R}^{d}$: the token's velocity. Between layers it is carried as the previous position $h_{\mathrm{prev}}$ and decoded as $v = (h - h_{\mathrm{prev}}) / \Delta t$ (`decode_velocity`, `encode_velocity` in `cfc_baoab.py`).
- **Mass** $m \gt 0$: a per-token scalar, learned, from the token's unigram surprisal (`compute_mass`, `model_parf.py`). It enters the dynamics as $f / m$, so it is in the autograd graph.
- **Friction** $\gamma$: a constant, $\gamma = 0.1$ (`FIXED_GAMMA`, `cfg.fixed_gamma`).
- **Layer step** $\Delta t$: the depth time one layer integrates, $\Delta t = 1$ at eight layers (`cfg.dt`). **Half step** $\tau = \Delta t / 2 = 0.5$.
- **Layer step map**: one integrator step of length $\Delta t$ followed by a LayerNorm projection without affine parameters (`_layer_step_langevin_core`, `model_parf_multixi.py`, line 2022).
- **Context** $\xi$: the five context channels' causal mixtures of the token states, computed once at the layer's input and frozen for the step (`xi_module`).
- **Force** $f(h)$: minus the gradient of the context potential $V_{\theta}$ at the frozen context, $f = f_{\theta}$ in the arms without a pair force (SR2-NP); in general $f = f_{\theta} + f_{\varphi}$ (`_layer_forces`).
- **Equation of motion within a layer**: $\dot{h} = v$, $m \dot{v} = -m \gamma v + f(h)$.
- **Splitting**: writing the vector field as a sum of parts whose flows are known, and composing those flows. **A substep**: the exact flow of the low-rank linear part (§1.4) over $\tau$. **B substep** (kick): $v \leftarrow v + (\Delta t / m) f_{\mathrm{kick}}$, with whatever force the A substeps do not carry. **O substep**: exact friction, $v \leftarrow e^{-\gamma \Delta t} v$ (`ou_step`). The trained step is the palindromic sequence A, B, O, A; route 3's is A, B, A.
- **Palindromic (symmetric) splitting**: a composition that reads the same backwards, such as A, B, A; it is time-reversible in structure and second-order accurate (Strang splitting).

## 1.2 The well bank and its low-rank operator

- **Well bank**: the context potential $V_{\theta}$ of SR2-NP-L8, one joint bank of $K = 8$ anisotropic Gaussian wells generated per token and layer from the context (`AnisotropicGaussianVTheta`, `model_aniso_gaussian_vtheta.py`).
- **Well $k$**: a centre $\mu_k \in \mathbb{R}^{d}$, a diagonal precision $a_k \in \mathbb{R}^{d}$, a factor $B_k \in \mathbb{R}^{d \times r}$ of **rank** $r = 4$, and a weight $w_k$. Its precision $P_k$ and its **activation** $g_k$ at the token state $h$, how strongly it acts there, are

$$
P_k = \mathrm{diag}(a_k) + B_k B_k^{\top}, \qquad g_k = w_k \exp(-q_k / 2), \qquad q_k = (h - \mu_k)^{\top} P_k (h - \mu_k),
$$

  and the bank's force is

$$
f(h) = -\sum_k g_k P_k (h - \mu_k).
$$

- **Well generator**: the four dense maps from the 1,920-wide context to the wells' centres, precisions, factors and weights (`_components`), the largest item of the step on the A100.
- **Frozen-coefficient model**: the force near $h$ with the activations held at their values at $h$, exact at $h' = h$ (`harmonic_terms_lowrank`, line 357):

$$
f(h') \approx \sum_k g_k P_k (\mu_k - h').
$$

- **$P$**: the number of columns of the curvature factor, $P = K r = 32$.
- **Curvature factor** $G \in \mathbb{R}^{d \times P}$, one per token and layer, float32; column $k r + j$ is column $j$ of $B_k$ scaled by $\sqrt{g_k}$:

$$
G = \left[ \sqrt{g_1} B_1, \dots, \sqrt{g_K} B_K \right].
$$

- **Low-rank operator** $L = G G^{\top} \in \mathbb{R}^{d \times d}$: symmetric positive semidefinite, of rank at most 32. Never formed; every product is $G (G^{\top} x)$ (`_lowrank_matvec`).
- **Factor space** $\mathbb{R}^{P} = \mathbb{R}^{32}$: the space of coefficient vectors $c$ that $G$ maps into the state space, $c \mapsto G c$. The *32-dimensional factor space* of this design.
- **Column space** $\mathrm{col}(G) = \lbrace G c : c \in \mathbb{R}^{P} \rbrace \subset \mathbb{R}^{d}$: the at most 32-dimensional subspace of the state space on which $L$ acts; $L$ is zero on its orthogonal complement.
- **Gram matrix** $M = G^{\top} G \in \mathbb{R}^{P \times P}$: symmetric positive semidefinite, 32 by 32. $L$ restricted to $\mathrm{col}(G)$ is represented in the factor space by $M$: $L G c = G (M c)$.
- **Low-rank force** $f_L(h') = s_L - L h'$, with $s_L = G \mu_G$, where $\mu_G \in \mathbb{R}^{P}$ (`Gmu`) holds, for each well $k$, the $r$ entries of $B_k^{\top} \mu_k$ scaled by $\sqrt{g_k}$. Since $f_L(h') = G (\mu_G - G^{\top} h')$, the low-rank force always lies in $\mathrm{col}(G)$.
- **Diagonal spring** $f_a$: the rest of the frozen-coefficient model, with $\odot$ the elementwise product. The SR2 arms do not integrate it separately; it stays in the kick through $f_{\theta}$.

$$
f_a(h') = \sum_k g_k a_k \odot (\mu_k - h').
$$

- **Kick force** $f_{\mathrm{kick}}$: the force the B substep applies, $f(h_{\mathrm{mid}})$ minus the part the A substeps carry.

## 1.3 The mode solve and its batched SVD

- **Mode** $(u_i, \kappa_i)$: an eigenvector $u_i \in \mathbb{R}^{d}$ (unit length) and eigenvalue $\kappa_i \ge 0$ of $L$, the **stiffness** of mode $i$. **Frequency** $\omega_i = \sqrt{\kappa_i / m}$.
- **Stiffest mode**: the mode with the largest $\kappa_i$, frequency $\omega_{\max}$.
- **$\omega \tau$, $\omega \Delta t$**: a mode's frequency times the half step or the layer step. **Stability wall**: an explicit (kick) treatment of a spring is stable only while $\omega \Delta t \lt 2$; a mode beyond it must be integrated exactly.
- **Retained modes** $U \in \mathbb{R}^{d \times q}$, $\kappa \in \mathbb{R}^{q}$: the $q = 16$ stiffest modes (`LOWRANK_MAX_MODES`), integrated exactly by the current scheme. **Soft modes**: the other 16, left in the kick.
- **Projection on the retained modes** $P_U = U U^{\top}$: used by the current scheme in the kick and the O-step's undo.
- **Mode solve**: the computation of $(U, \kappa)$ from $G$ for every token (`lowrank_modes`, `cfc_baoab.py`, line 476, driver `'gram'`).
- **Gram route** (`_gram_eigh`, line 401): the solve through $M$: decompose $M = V \Lambda V^{\top}$, then take $u_i$ as $G v_i / \sqrt{\lambda_i}$ and $\kappa_i$ as $\lambda_i$.
- **Batched SVD** (the request's *SVD micro-batches*): one call of `torch.linalg.svd` on a float64 tensor of shape $(8{,}192, 32, 32)$, all the micro-batch's Gram matrices at once, which PyTorch sends to one `cusolverDnDgesvdjBatched` call on the GPU. There is **one such call per layer per micro-batch**: 8 per micro-batch's forward pass, 16 per optimizer step, and twice that with layer checkpointing, whose backward pass recomputes each layer.
- **Jacobi SVD**: an iterative decomposition by plane rotations; one **sweep** visits all $P (P - 1) / 2 = 496$ index pairs; a solve takes several sweeps (PyTorch allows 400).
- **Host synchronisation**: a point where the Python thread waits until the GPU has finished all queued work, here to read the solver's convergence flags. Each batched SVD call makes two.

## 1.4 The exact flow

- **Linear low-rank system** of one A substep, in the displacement $x$ from the substep's start $h$: $\ddot{x} = a - \gamma \dot{x} - \Omega^{2} x$, $x(0) = 0$, $\dot{x}(0) = v$, where $a = f_L(h) / m$ is the frozen low-rank force per unit mass and $\Omega^{2} = L / m$ the **frequency operator**.
- **Exact flow**: the solution $(x(\tau), \dot{x}(\tau))$ of that system.
- **Damped oscillator coefficients** $E_{11}$, $E_{12}$, $E_{22}$, $P$, $Q$ of one mode: for $\ddot{z} + \gamma \dot{z} + \omega^{2} z = \alpha$ with $z(0) = 0$ and initial velocity $w$, the solution is $z(\tau) = E_{12} w + Q \alpha$ and $\dot{z}(\tau) = E_{22} w + P \alpha$ (`damped_mode_coefficients`, line 712). With the damped frequency $\omega_d = \sqrt{\omega^{2} - \gamma^{2} / 4}$ (imaginary for an over-damped mode, where the functions below become hyperbolic):

$$
E_{12} = P = e^{-\gamma \tau / 2} \frac{\sin \omega_d \tau}{\omega_d}, \qquad E_{11} = e^{-\gamma \tau / 2} \left( \cos \omega_d \tau + \frac{\gamma}{2} \frac{\sin \omega_d \tau}{\omega_d} \right), \qquad E_{22} = e^{-\gamma \tau / 2} \left( \cos \omega_d \tau - \frac{\gamma}{2} \frac{\sin \omega_d \tau}{\omega_d} \right), \qquad Q = \frac{1 - E_{11}}{\omega^{2}}.
$$

- **Damped free particle**: the same system with $\omega = 0$: $x(\tau) = A v + B a$, $\dot{x}(\tau) = A' v + B' a$ with $A = (1 - e^{-\gamma \tau}) / \gamma$, $B = (\gamma \tau - 1 + e^{-\gamma \tau}) / \gamma^{2}$, $A' = e^{-\gamma \tau}$, $B' = A$. At $\gamma = 0.1$, $\tau = 0.5$: $A = 0.48771$, $B = 0.12294$, $A' = 0.95123$.

## 1.5 Route 3

- **Route 3**: the exact flow of the whole low-rank system computed as a Taylor series in time on the factor space, with no modes (`lowrank_series_damped_substep`, `cfc_baoab.py`, line 1128; switch `cfg.lowrank_series_flow`). Routes 1 and 2 are the other routes the eigensolve study weighed: a warm start from the previous layer's modes (closed) and a solve on the dominant wells only.
- **Taylor series in time**: $x(\tau) = \sum_{n \ge 0} T_n$ with the **term** $T_n = x^{(n)}(0) \tau^{n} / n!$, the $n$-th derivative at the substep's start times $\tau^{n} / n!$.
- **Coefficient triple** of term $n$: the scalars $\alpha_n$, $\beta_n$ and the factor-space vector $c_n \in \mathbb{R}^{P}$ with (file 3, Lemma 2)

$$
T_n = \alpha_n v + \beta_n a + G c_n.
$$

- **Sources** $s_v = G^{\top} v$ and $s_a = G^{\top} a$: the velocity and the force seen from the factor space.
- **Sums** $A = \sum \alpha_n$, $B = \sum \beta_n$, $C = \sum c_n$ and the velocity sums $A' = \sum n \alpha_n / \tau$, $B' = \sum n \beta_n / \tau$, $C' = \sum n c_n / \tau$. Then $x(\tau) = A v + B a + G C$ and $\dot{x}(\tau) = A' v + B' a + G C'$.
- **Number of terms** $N$ (`lowrank_series_terms`, default 20) and **pieces** $s$ (`lowrank_series_pieces`, default 1): the series is applied $s$ times over $\tau / s$, each with $N$ terms.
- **Majorant ratio** $\rho = \tau (\gamma / 2 + \sqrt{\gamma^{2} / 4 + \omega_{\max}^{2}})$, about $\omega_{\max} \tau$: the rate at which the terms can grow before they decay (file 3, Theorem 4).
- **Tail ratio**: the largest, over tokens, of $\lVert c_{N-1} \rVert / \lVert C \rVert$ in the last piece: the size of the last term relative to the sum, a conservative estimate of the truncation error (`model.series_tail`, Cell 6's `r3tail`).
- **Scheme**: which splitting a step computes. Route 3's scheme integrates all 32 modes exactly, puts friction on all of $\mathbb{R}^{d}$ inside the flow and has no O-step; the eigensolve study's variant `iso32` is the same scheme computed by the eigendecomposition, and `m32` is the current scheme with all 32 modes exact.
- **Detached operator** and **live operator**: whether the autograd graph carries the dependence of the flow's operator ($G$ in $M$, in the sources and in the lift) on the model's parameters (`lowrank_series_live_operator`). Detached matches the current scheme's detached modes; live gives the exact gradient of the route-3 forward pass.

## 1.6 Numerics

- **float32, float64**: IEEE single and double precision. **Unit roundoff** $u$: $2^{-24} \approx 6.0 \times 10^{-8}$ in float32, $2^{-53} \approx 1.1 \times 10^{-16}$ in float64.
- **TF32**: the A100's tensor-core format for float32 matrix products, a 10-bit mantissa; the ladder notebook enables it for `matmul`.
- **Kernel**: one GPU operation launch. **Launch-bound**: a stretch of work whose time is set by the number of kernels rather than their arithmetic.
- **Multiply–accumulate (MAC)**: one multiplication and one addition, two floating-point operations.

## 1.7 Training mechanics

- **Window**: 512 consecutive tokens. **Micro-batch**: 16 windows, one forward and backward pass. **Optimizer step**: two micro-batches whose gradients are accumulated, then one AdamW update ([deep dive, file 2](../../deep_dives/layer_step_and_micro_batching/02_Micro_Batches_and_Accumulation.md)).
- **Layer checkpointing**: the forward pass keeps only each layer's inputs and the backward pass recomputes the layer (`LAYER_CHECKPOINT`); the recompute must take exactly the forward pass's path, so the step must have no data-dependent branch.
- **Detach**: `tensor.detach()`, a value with no autograd history; gradients do not flow through it.
- **Twin**: a run identical to a trained arm in Cell 0 and seed except for one change, used to measure that change in training.
- **Tag token**: a short code appended to a run's folder name for each non-default setting; route 3 adds `r3` (live operator) or `r3d` (detached), Cell 0 of the ladder notebook.
- **SR2**: the arms with SR2's exact damped flow (`LOWRANK_DAMPED_FLOW = True`, tag `sr2`). **SR2-NP-L8**: SR2 without the pair force at eight layers, the arm this design is measured on; SR2-NP-L8-2B is the same arm trained on 2.13 billion tokens.
