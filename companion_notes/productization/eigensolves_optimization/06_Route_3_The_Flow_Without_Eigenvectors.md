# 6. Route 3: The Flow Without Eigenvectors

**What this file is.** The third physics route: integrate the stiff low-rank part of the well bank exactly without computing its modes at all. The exact flow of a linear oscillator is an analytic function of its stiffness operator, and the layer step only needs that function applied to two vectors, so a series in time evaluated with matrix-vector products on the 32-dimensional factor space replaces the eigendecomposition. The idea, the algorithm, what it removes from the step, the scheme change it implies, and what the CPU reading measured. Status 2026-12-04: the flow agrees with the eigendecomposition to float32 rounding (§6.5) and moves the trained model's perplexity by 0.086%, all of it from the scheme change it implies (§6.6); its GPU timing is open.

## 6.1 The idea

Over a half step $\tau$ the A substep integrates, from the token's state $h$ and velocity $v$, the frozen low-rank force and its friction:

$$
\ddot{x} = a - \gamma \dot{x} - \frac{L}{m} x, \qquad x(0) = 0, \quad \dot{x}(0) = v, \qquad L = G G^{\top},
$$

with $x$ the displacement from $h$ and $a = f_L(h) / m$ the frozen force per unit mass. The solution is linear in $v$ and $a$, $x(\tau) = E_{12}(L/m) v + Q(L/m) a$, where $E_{12}$ and $Q$ are the same coefficient functions `damped_mode_coefficients` evaluates per mode, now applied to the operator. Both are entire functions of $L/m$: the propagator of a linear differential equation with constant coefficients is a convergent power series in its coefficient matrix. The eigendecomposition is one way to apply them: diagonalise $L$, apply the scalar function to each eigenvalue, transform back. It is not the only way. Nothing in the substep needs the modes themselves; it needs $x(\tau)$ and $\dot{x}(\tau)$.

## 6.2 The algorithm

Write the solution as its Taylor series in time, $x(\tau) = \sum_{n \ge 0} T_n$ with $T_n$ the term of order $n$ in $\tau$. Inserting it into the equation gives the recurrence

$$
T_{n+2} = \frac{a \tau^{2} \delta_{n0} - \gamma \tau (n+1) T_{n+1} - \tau^{2} (L/m) T_n}{(n+2)(n+1)}, \qquad T_0 = 0, \quad T_1 = \tau v,
$$

the vector form of the recurrence the code already sums elementwise for $Q$ ([file 3, §3.4](03_The_Mode_Solve_in_the_Layer_Step.md)). The velocity is $\dot{x}(\tau) = \sum_n n T_n / \tau$.

**Keeping it in 32 dimensions.** $L$ applied to anything lands in the column space of $G$, so every term is a combination of $v$, $a$ and the columns of $G$:

$$
T_n = \alpha_n v + \beta_n a + G c_n, \qquad c_n \in \mathbb{R}^{P}.
$$

Since $L T_n = G \left( \alpha_n G^{\top} v + \beta_n G^{\top} a + M c_n \right)$ with $M = G^{\top} G$, the recurrence splits into two scalar recurrences and one in $\mathbb{R}^{32}$:

$$
\alpha_{n+2} = -\frac{\gamma \tau (n+1) \alpha_{n+1}}{(n+2)(n+1)}, \qquad \beta_{n+2} = \frac{\tau^{2} \delta_{n0} - \gamma \tau (n+1) \beta_{n+1}}{(n+2)(n+1)},
$$

$$
c_{n+2} = -\frac{\gamma \tau (n+1) c_{n+1} + (\tau^{2} / m) \left( \alpha_n s_v + \beta_n s_a + M c_n \right)}{(n+2)(n+1)},
$$

with $s_v = G^{\top} v$ and $s_a = G^{\top} a$, and the start values $\alpha_1 = \tau$, all others of order 0 and 1 zero. The scalars $\alpha_n$ and $\beta_n$ are the series of the damped free particle; they are the same for every token (up to the mass) and could be replaced by their closed forms. Summing,

$$
x(\tau) = A v + B a + G C, \qquad \dot{x}(\tau) = A' v + B' a + G C',
$$

with $A = \sum_n \alpha_n$, $A' = \sum_n n \alpha_n / \tau$ and likewise for $B$, $B'$, $C$ and $C'$.

**Per token and substep** this costs two projections on $G$ ($s_v$, $s_a$: $d \times P$ each), one $P \times P$ matrix-vector product per term, and two lifts by $G$ at the end. At $P = 32$ and 20 terms, about 70,000 floating-point operations against the roughly $10^{6}$ of an iterative $32 \times 32$ decomposition, and all of it in float32: $M$ is formed and multiplied, never inverted or decomposed, so forming it does not square any condition number that matters.

**Convergence.** The terms behave like $(\omega \tau)^{n} / n!$ for the stiffest mode, $\omega^{2}$ the largest eigenvalue of $L/m$. The series converges for every $\tau$; the number of terms needed for float32 accuracy grows with $\omega \tau$, about 20 at $\omega \tau = 2$. Should a model reach larger $\omega \tau$, the half step can be split into $s$ pieces and the series applied $s$ times (the start of each piece then has a nonzero displacement, which stays in the same representation, $\alpha v + \beta a + G c$, so nothing else changes).

```mermaid
flowchart LR
    G["G (d x 32), float32, detached"] --> M["M = G^T G<br/>one batched product"]
    V["v, a = f_L / m"] --> S["s_v = G^T v, s_a = G^T a"]
    M --> R["20 terms: c_n+2 from c_n+1, c_n<br/>one 32 x 32 matrix-vector product each"]
    S --> R
    R --> X["x = A v + B a + G C<br/>v_new = A' v + B' a + G C'"]
    style R fill:#dbe8f9,stroke:#2a78d6,stroke-width:2px
```

## 6.3 The scheme it implies

Applying the functions of $L$ to whole vectors integrates the *whole* column space of $G$ exactly, all 32 modes, and treats the complement as $L$ does, as a free particle *with* friction. The current SR2 scheme differs in two places, both of which use the modes themselves ([file 3, §3.6](03_The_Mode_Solve_in_the_Layer_Step.md)):

1. **Which modes are exact.** Now the 16 stiffest; the other 16 go into the kick, which subtracts only their complement, $U U^{\top} f_L$. With route 3 the flow carries all of $f_L$, so the kick subtracts all of it, the whole low-rank force at the midpoint, which needs no modes.
2. **Where the friction is.** Now the A substeps damp the span of the 16 modes exactly, the complement drifts freely, and the O-step applies $e^{-\gamma \Delta t}$ to the complement (it is undone on the modes). With route 3 the A substeps damp everything exactly and there is no O-step. This is the arrangement of the PMX arms, whose `lowrank_iso_damped_substep` integrates friction exactly on all of $\mathbb{R}^{d}$ and applies no O-step, and it is more exact than the split: the drift–friction–drift splitting of the complement goes away.

So route 3 is a different integrator in the strict sense, and a model trained with it is a new arm (its own tag, as `ms32` is planned for the float32 solves). The end-to-end reading of §6.5 measures how far the change moves a model trained with the current scheme.

## 6.4 What it removes from the step

| item, per micro-batch | now | with route 3 |
| --- | --- | --- |
| SVD calls | 8 | 0 |
| host synchronisations from the solve | 16 or more | 0 |
| float64 traffic of the solve and the coefficients | 75.6 GB | 0 |
| kernels of the oscillator coefficients, forward and backward | 14,939 | 0 (the series is the flow) |
| new work | none | 20 terms of a batched 32 by 32 matrix-vector product per substep, forward and backward |

In the roofline budget of [file 2](02_Where_the_Training_Step_Goes.md) the mode solve and the oscillator coefficients take 265 ms of the 879 ms per micro-batch (185 to 345 ms over the SVD's range). The series adds, per substep, 20 reads of $M$ (33.5 MB per read at 8,192 tokens) and a few vector operations, about 11 GB of traffic per micro-batch in the forward pass, so of the order of 10 to 20 ms, two to three times that with the backward pass. The net saving would be about 200 to 230 ms per micro-batch, a step about 1.3 times faster in the estimate. Only a GPU timing of the route settles this: the estimate assumes the series' small kernels run near the bandwidth, and 20 terms per substep means about 2,000 kernels per micro-batch in the forward pass alone, unless they are fused.

## 6.5 What was measured

**The flow against the eigendecomposition** ([file 7](07_The_CPU_Reading.md), reading 4). At the first A substep of every layer, for every token of the 16 validation windows, with the substep's actual $h$, $v$ and $f_L$: the route-3 flow in float32 against the same flow computed from the full float64 eigendecomposition of $L$ (every nonzero mode with the code's own `damped_mode_coefficients`, the complement as a damped free particle). Relative error of the displacement $x(\tau)$ and of the velocity $\dot{x}(\tau)$, worst layer:

| terms | displacement, 99th percentile | displacement, largest | velocity, 99th percentile | velocity, largest |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 1.4e-7 | 2.1e-7 | 6.8e-7 | 1.5e-6 |
| 20 | 1.2e-7 | 1.6e-7 | 1.6e-7 | 2.8e-7 |
| 30 | 1.2e-7 | 1.6e-7 | 1.6e-7 | 2.8e-7 |
| 40 | 1.2e-7 | 1.6e-7 | 1.6e-7 | 2.8e-7 |

The largest $\omega \tau$ over all tokens and layers is 1.99 (layer 0). From 20 terms on, the two computations agree to float32 rounding, $1.2 \times 10^{-7}$, at every layer.

![The flow without eigenvectors against the eigendecomposition, by number of terms](../../figures/eigensolves_optimization/eo_route3_terms.png)

## 6.6 End to end

The trained SR2-NP-L8 with its layer step changed in three successive ways, against the trained step on the same 16 windows ([file 7](07_The_CPU_Reading.md), reading 5):

| variant | what changes | perplexity change | largest change of one window | largest logit difference, relative |
| --- | --- | ---: | ---: | ---: |
| m32 | all 32 modes in the exact flow instead of 16 (eigendecomposition, the current friction split) | +0.041% | 0.23% | 1.8e-2 |
| iso32 | also friction exact on all of the space inside the flow, no O-step (eigendecomposition) | +0.086% | 0.38% | 2.9e-2 |
| r3 | the same flow by the 20-term series in float32, no eigensolve in the flow | +0.086% | 0.38% | 2.9e-2 |

- **The series adds nothing measurable.** `r3` and `iso32` agree to the fourth digit of the perplexity change and of the logit difference: the whole difference from the trained step is the scheme change of §6.3, not the arithmetic of route 3.
- **The scheme change is small for a model trained with the other scheme**: 0.04% from treating all 32 modes exactly, another 0.04% from moving the friction into the flow. A model trained with route 3 from the start would not carry even that, since it would learn under the step it is evaluated with.
- **What is not measured here**: the GPU time. The CPU forward pass takes about as long with `r3` as with the trained solve (1.06 times), which says nothing about the A100, where the SVD and its synchronisations are the expensive part and the series is a chain of small kernels.

**Verdict.** Route 3 is exact to float32 rounding and changes the model by less than a tenth of a percent before any retraining. It removes the solve, its float64 work, its host synchronisations and the oscillator series from the step. It is a new integrator, so it needs its own arm: a GPU timing of one forward and backward with the route in place (§6.4's estimate is 1.3 times faster), then a twin of a trained SR2 arm with the same Cell 0 and seed, under its own tag.
