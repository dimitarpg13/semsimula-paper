# 3. The Flow as a Series on the Factor Space

**What this file is.** The mathematics of route 3: the problem one A substep solves (§3.1), its solution as functions of the operator (§3.2), the Taylor series in time (§3.3), the reduction of that series to the 32-dimensional factor space (§3.4), its equality with what the eigendecomposition computes (§3.5), the truncation bound (§3.6), rounding (§3.7), pieces (§3.8) and the operation count (§3.9). Symbols are defined in [file 1](01_Definitions.md). The proofs use the eigenbasis of $L$; the algorithm never forms it.

## 3.1 The problem one A substep solves

Fix one token and one A substep, starting at position $h$ with velocity $v$. Measure the motion by the displacement $x(t)$ from $h$. The frozen low-rank force is affine: $f_L(h + x)$ equals $s_L - L (h + x)$, which is $f_L(h) - L x$. So the motion under it and the friction obeys

$$
\ddot{x} = a - \gamma \dot{x} - \Omega^{2} x, \qquad x(0) = 0, \qquad \dot{x}(0) = v, \qquad a = \frac{f_L(h)}{m}, \qquad \Omega^{2} = \frac{L}{m},
$$

over $0 \le t \le \tau$. Here $a$ is constant over the substep, $\Omega^{2}$ is symmetric positive semidefinite with rank at most 32, and the friction acts on all of $\mathbb{R}^{d}$. The A substep returns $h + x(\tau)$ and $\dot{x}(\tau)$.

## 3.2 The solution as functions of the operator

**Proposition 1.** Let $\Omega^{2}$ have orthonormal eigenvectors $u_i$ and eigenvalues $\nu_i \ge 0$, with $\nu_i = 0$ on the orthogonal complement of $\mathrm{col}(G)$. The unique solution of §3.1 is

$$
x(\tau) = E_{12}(\Omega^{2}) v + Q(\Omega^{2}) a, \qquad \dot{x}(\tau) = E_{22}(\Omega^{2}) v + P(\Omega^{2}) a,
$$

where $E_{12}$, $E_{22}$, $P$, $Q$ are the damped oscillator coefficients of [file 1](01_Definitions.md), §1.4, as functions of $\omega^{2}$, applied to the operator by

$$
\phi(\Omega^{2}) = \sum_i \phi(\nu_i) u_i u_i^{\top}.
$$

At $\omega^{2} = 0$ they are the damped free particle's: $E_{12}(0) = A$, $Q(0) = B$, $E_{22}(0) = A'$, $P(0) = B'$.

*Proof.* The coordinates $z_i = u_i^{\top} x$ decouple: $\ddot{z} + \gamma \dot{z} + \nu_i z = u_i^{\top} a$, with $z(0) = 0$ and $\dot{z}(0) = u_i^{\top} v$. Each is the scalar forced damped oscillator, whose solution is given by the coefficients; summing $u_i z_i(\tau)$ gives the formula. A linear system with constant coefficients has a unique solution. $\square$

The coefficient functions are entire in $\omega^{2}$: $E_{12}$ is $e^{-\gamma \tau / 2}$ times $\sin(\omega_d \tau) / \omega_d$, an even entire function of $\omega_d$, hence entire in $\omega_d^{2} = \omega^{2} - \gamma^{2} / 4$, and likewise the others. This is what makes a series in $\Omega^{2}$, with no eigendecomposition, possible.

## 3.3 The Taylor series in time

Because the system is linear with constant coefficients, $x(t)$ is an entire function of $t$ and equals its Taylor series at $t = 0$ for every $t$.

**Lemma 1 (the recurrence).** With $T_n = x^{(n)}(0) \tau^{n} / n!$,

$$
x(\tau) = \sum_{n \ge 0} T_n, \qquad \dot{x}(\tau) = \sum_{n \ge 1} \frac{n T_n}{\tau}, \qquad T_0 = 0, \qquad T_1 = \tau v,
$$

$$
T_{n+2} = \frac{\tau^{2} a \delta_{n0} - \gamma \tau (n+1) T_{n+1} - \tau^{2} \Omega^{2} T_n}{(n+2)(n+1)}, \qquad n \ge 0,
$$

where $\delta_{n0}$ is 1 for $n = 0$ and 0 otherwise.

*Proof.* Differentiating the equation $n$ times and setting $t = 0$ gives $x^{(n+2)}(0) = a \delta_{n0} - \gamma x^{(n+1)}(0) - \Omega^{2} x^{(n)}(0)$, since $a$ is constant. Multiply by $\tau^{n+2} / (n+2)!$ and use $x^{(k)}(0) = k! T_k / \tau^{k}$: the friction term becomes $\gamma \tau (n+1)! T_{n+1} / (n+2)! = \gamma \tau (n+1) T_{n+1} / ((n+2)(n+1))$ and the spring term $\tau^{2} n! \Omega^{2} T_n / (n+2)!$. The velocity is the term-wise derivative, $\sum_n x^{(n)}(0) \tau^{n-1} / (n-1)!$. $\square$

As written, each term is a vector in $\mathbb{R}^{d}$ and each step multiplies by the $d \times d$ operator $\Omega^{2}$. The next lemma moves all of that work into $\mathbb{R}^{32}$.

## 3.4 The reduction to the factor space

**Lemma 2 (the factor-space form).** Define scalars $\alpha_n$, $\beta_n$ and vectors $c_n \in \mathbb{R}^{P}$ by $\alpha_0 = 0$, $\alpha_1 = \tau$, $\beta_0 = \beta_1 = 0$, $c_0 = c_1 = 0$ and, for $n \ge 0$,

$$
\alpha_{n+2} = -\frac{\gamma \tau (n+1) \alpha_{n+1}}{(n+2)(n+1)}, \qquad \beta_{n+2} = \frac{\tau^{2} \delta_{n0} - \gamma \tau (n+1) \beta_{n+1}}{(n+2)(n+1)},
$$

$$
c_{n+2} = -\frac{\gamma \tau (n+1) c_{n+1} + \frac{\tau^{2}}{m} \left( \alpha_n s_v + \beta_n s_a + M c_n \right)}{(n+2)(n+1)},
$$

with the sources $s_v = G^{\top} v$, $s_a = G^{\top} a$ and the Gram matrix $M = G^{\top} G$. Then for every $n$

$$
T_n = \alpha_n v + \beta_n a + G c_n.
$$

*Proof.* By induction on $n$. It holds for $n = 0, 1$. Suppose it holds for $n$ and $n + 1$. The operator acts on the representation through the factor space:

$$
\Omega^{2} T_n = \frac{1}{m} G G^{\top} \left( \alpha_n v + \beta_n a + G c_n \right) = \frac{1}{m} G \left( \alpha_n s_v + \beta_n s_a + M c_n \right).
$$

Substitute this and the representations of $T_n$ and $T_{n+1}$ into Lemma 1. The coefficient of $v$ collects $-\gamma \tau (n+1) \alpha_{n+1} / ((n+2)(n+1))$, which is $\alpha_{n+2}$; the coefficient of $a$ collects $\tau^{2} \delta_{n0}$ and the friction term, which is $\beta_{n+2}$; everything else is $G$ times a vector of $\mathbb{R}^{P}$, which is $G c_{n+2}$. $\square$

**Corollary.** With the sums $A = \sum \alpha_n$, $B = \sum \beta_n$, $C = \sum c_n$ and $A' = \sum n \alpha_n / \tau$, $B' = \sum n \beta_n / \tau$, $C' = \sum n c_n / \tau$,

$$
x(\tau) = A v + B a + G C, \qquad \dot{x}(\tau) = A' v + B' a + G C'.
$$

**What lives where.** The scalars $\alpha_n$ and $\beta_n$ obey the recurrence of Lemma 1 with $\Omega^{2} = 0$, so they are the Taylor terms of the damped free particle, the same for every token, and their sums are $A$, $B$, $A'$, $B'$ of [file 1](01_Definitions.md), §1.4. Everything the stiff operator does to the trajectory is carried by two vectors of the factor space, $C$ and $C' \in \mathbb{R}^{32}$, lifted to the state space once, at the end, by $G$. The per-term work is one $32 \times 32$ matrix-vector product, $M c_n$, and a few vector operations of length 32.

```mermaid
flowchart LR
    G["G (d x 32)<br/>detached or live"] --> M["M = G^T G<br/>one batched product per layer,<br/>shared by both A substeps"]
    V["v, a = f_L(h) / m<br/>(d each)"] --> S["sources: s_v = G^T v, s_a = G^T a<br/>(32 each)"]
    M --> R["N - 1 steps of the recurrence:<br/>c_n+2 from c_n+1, c_n, s_v, s_a<br/>one 32 x 32 matrix-vector product each"]
    S --> R
    R --> SUM["running sums C, C' (32 each)<br/>and the scalars A, B, A', B'"]
    SUM --> X["x = A v + B a + G C<br/>v_new = A' v + B' a + G C'"]
    style R fill:#dbe8f9,stroke:#2a78d6,stroke-width:2px
```

## 3.5 Equality with the eigendecomposition

**Theorem 3.** For every $\tau$ the series of Lemma 2 converges, and its sums equal the solution of Proposition 1: route 3 computes, up to truncation and rounding, exactly what an eigendecomposition of all 32 modes computes, with friction on all of $\mathbb{R}^{d}$.

*Proof.* $x(t)$ is entire, so its Taylor series converges for every $t$ (§3.3); Lemma 2 rewrites each term without changing it; the solution is unique (Proposition 1). $\square$

What the theorem does not say is that route 3 equals the *current* scheme: the current scheme integrates only 16 modes exactly and splits the friction differently. That difference is the subject of [file 4](04_The_Scheme_and_the_Gradient.md).

## 3.6 Truncation

The algorithm stops after $N$ terms. To bound what it leaves out, look at one mode. In the eigenbasis, the component $z_n$ of $T_n$ along $u_i$ obeys the scalar form of Lemma 1, with frequency $\omega = \omega_{(i)}$, mode velocity $w = u_i^{\top} v$ and mode force $\alpha = u_i^{\top} a$:

$$
z_0 = 0, \qquad z_1 = \tau w, \qquad z_2 = \frac{\tau^{2}}{2} (\alpha - \gamma w), \qquad z_{n+2} = -\frac{\gamma \tau (n+1) z_{n+1} + \omega^{2} \tau^{2} z_n}{(n+2)(n+1)}, \quad n \ge 1.
$$

**Theorem 4 (the majorant).** Let $\rho$ be the positive root of $\rho^{2} = \gamma \tau \rho + \omega^{2} \tau^{2}$,

$$
\rho = \tau \left( \frac{\gamma}{2} + \sqrt{\frac{\gamma^{2}}{4} + \omega^{2}} \right),
$$

and $C = \max(\lvert z_1 \rvert / \rho, 2 \lvert z_2 \rvert / \rho^{2})$. Then for every $n \ge 1$

$$
\lvert z_n \rvert \le C \frac{\rho^{n}}{n!},
$$

and the error of the displacement and of the velocity after $N$ terms is at most

$$
\left\lvert \sum_{n \ge N} z_n \right\rvert \le C \frac{\rho^{N} e^{\rho}}{N!}, \qquad \left\lvert \sum_{n \ge N} \frac{n z_n}{\tau} \right\rvert \le \frac{C \rho}{\tau} \frac{\rho^{N-1} e^{\rho}}{(N-1)!}.
$$

*Proof.* For $n = 1, 2$ the bound holds by the choice of $C$. Suppose it holds for $n$ and $n + 1$, with $n \ge 1$. Then

$$
\lvert z_{n+2} \rvert \le \frac{\gamma \tau (n+1) C \rho^{n+1} / (n+1)! + \omega^{2} \tau^{2} C \rho^{n} / n!}{(n+2)(n+1)} = C \frac{\rho^{n}}{n!} \frac{\gamma \tau \rho + \omega^{2} \tau^{2}}{(n+2)(n+1)} = C \frac{\rho^{n+2}}{(n+2)!},
$$

using $\gamma \tau \rho + \omega^{2} \tau^{2} = \rho^{2}$. For the tails, $\sum_{n \ge N} \rho^{n} / n! = (\rho^{N} / N!) \sum_{k \ge 0} \rho^{k} N! / (N+k)! \le (\rho^{N} / N!) e^{\rho}$, and $\sum_{n \ge N} n \rho^{n} / n! = \rho \sum_{n \ge N} \rho^{n-1} / (n-1)!$. $\square$

$C$ is the mode's natural scale, the size of its first terms. The bound grows with $\rho$, so the stiffest mode, $\omega = \omega_{\max}$, sets the number of terms for the whole token; the complement and the soft modes, with $\rho$ near $\gamma \tau = 0.05$, converge after a few terms.

**What it gives for SR2-NP-L8.** The largest $\omega \tau$ over all tokens and layers of the best checkpoint is 1.99, at layer 0, so $\rho = 2.015$. After 20 terms the relative bound is $\rho^{20} e^{\rho} / 20! = 3.8 \times 10^{-12}$, and 16 terms already reach the float32 unit roundoff. Inverting the bound, $N$ terms meet float32 up to:

| terms per piece | largest omega times tau the bound covers |
| ---: | ---: |
| 12 | 1.17 |
| 16 | 2.08 |
| 20 | 3.07 |
| 24 | 4.10 |
| 30 | 5.69 |
| 40 | 8.40 |

![The majorant of the series' terms, and the number of terms the bound asks for](../../figures/route3_design/rd_series_bound.png)

**Figure 1.** Left: the majorant of the $n$-th term relative to the mode's scale, for five values of $\rho$, against float32's unit roundoff. Right: the terms the bound asks for, with one piece and with two, and SR2-NP-L8's largest $\rho$.

The bound is conservative: in the independent check of [file 6](06_Verification_and_Cost.md) (figure 2), 20 terms already reach the float32 floor at $\omega \tau = 4$, where the bound asks for 24.

## 3.7 Rounding

In float32 each term is computed and added with a relative error of about the unit roundoff $u = 2^{-24}$. Recursive summation of the terms of one mode therefore errs by at most about $N u \sum_n \lvert z_n \rvert$, and by Theorem 4, $\sum_n \lvert z_n \rvert \le C (e^{\rho} - 1)$. Relative to the mode's scale the rounding error is of order $N u e^{\rho}$: the terms grow to about $e^{\rho}$ times $C$ before they decay, and their cancellation leaves that much rounding behind. At $\rho = 2.015$, $e^{\rho} = 7.5$. In the stiffest mode of the independent check the floor is $6 \times 10^{-7}$ at $\omega \tau = 0.5$, about $4 \times 10^{-6}$ at $\omega \tau = 2$ and 4, and $8 \times 10^{-5}$ at $\omega \tau = 8$ ([file 6](06_Verification_and_Cost.md), figure 2). On the trained model the series and a float64 eigendecomposition agree to $1.6 \times 10^{-7}$ in the displacement and $2.8 \times 10^{-7}$ in the velocity, relative to the whole vector ([file 6](06_Verification_and_Cost.md), §6.2).

## 3.8 Pieces

If a model ever grows stiffer than 20 terms can follow, the half step can be cut into $s$ pieces of $\tau / s$.

**Lemma 5 (restarting the series).** After piece $k$, the displacement $X$ and the velocity $Y$ have the form

$$
X = A_k v + B_k a + G C_k, \qquad Y = A'_k v + B'_k a + G C'_k.
$$

The next piece is Lemma 2 with step $\tau / s$, the same forcing $a$, and the start values

$$
(\alpha_0, \beta_0, c_0) = (A_k, B_k, C_k), \qquad (\alpha_1, \beta_1, c_1) = \frac{\tau}{s} (A'_k, B'_k, C'_k),
$$

and its sums are the representation after piece $k + 1$.

*Proof.* The system of §3.1 is autonomous with constant forcing, so the motion from time $k \tau / s$ on is the same system started at $X$ with velocity $Y$. Lemma 1 holds with $T_0 = X$ and $T_1 = (\tau / s) Y$, and the induction of Lemma 2 goes through unchanged, since $\Omega^{2}$ maps the representation into itself. $\square$

Each piece has $\rho / s$, so $N$ terms per piece cover $s$ times the stiffness, and the rounding factor falls from $e^{\rho}$ to about $s e^{\rho / s}$. At $\omega \tau = 8$, four pieces of 20 terms reach $6.5 \times 10^{-6}$ in the check, against $7.8 \times 10^{-5}$ for one piece of 30 terms.

## 3.9 Operation count

Per token, in multiply–accumulates (MACs), at $d = 384$, $P = 32$, 16 retained modes and $N = 20$:

| work | current scheme | route 3 |
| --- | --- | --- |
| Gram matrix, once per layer | 393,216 (float32) | 393,216 (float32) |
| decomposition, once per layer | Jacobi SVD of 32 by 32 in float64, several sweeps of about 100,000 operations, two host synchronisations | none |
| eigenvectors, once per layer | 393,216 (float64) | none |
| projections and lifts, per substep | 30,720 (five on 16 modes) | 49,152 (two sources, two lifts) |
| oscillator coefficients or series, per substep | 40-term float64 series on 16 modes, differentiated in the mass | 19,456 (19 matrix-vector products of 32 by 32), float32 |
| friction | O-step and its undo on the modes | inside the flow |

Route 3 keeps the Gram matrix, a batched float32 product that the GPU's tensor cores do well, and removes everything float64, iterative or synchronising. It adds about 20,000 MACs per substep of float32 matrix-vector work, in about 120 small kernels per substep's forward pass; whether those run near the memory bandwidth is what the GPU timing settles ([file 6](06_Verification_and_Cost.md), §6.5).
