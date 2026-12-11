# The Flow Gap of a Layer Step: an Exact Identity and a Bound

**Status 2026-12-09: derivation done and checked against the code; the readings on SR2-NP-L8 at 0.53B and at 2B tokens are in §6. Predictions for the two branch probes of the 2B plan are proposed in §7, not confirmed.** A trained layer step of the conservative model departs from the continuous flow of the same layer by its flow gap $g(1)$ ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §3.2). That note derived the gap at leading order in the time step and found its constants "indicative only" at the stiffness the models have. This note replaces the expansion by an exact identity that holds at any step size, bounds each of its terms by quantities measured on the trained model, and reads both on SR2-NP-L8 at 0.53B and at 2B tokens. The identity and the bound say what training at several step sizes, whole-stack or per layer, has to change.

**In brief.**
- **The gap is exactly three terms (§3).** The step and its flow integrate the same frozen linear system exactly, so they differ only in how the remaining force, the kick, enters. (i) The force changes along the true path while the step evaluates it once. (ii) The step applies it as one impulse at mid-step, where the flow applies it continuously, and on a stiff mode the two move the state differently even for a constant force. (iii) The friction and the drift on the complement of the exactly integrated modes are split, a term of order $(\gamma \tau)^{2} / 12$, one part in a thousand of the step here. On SR2-NP-L8 at 0.53B and at 2B tokens the three terms reproduce the measured gap to float32 rounding at every layer, and term (i) is 0.72 to 0.95 of it (§6.1, §6.2).
- **Each term is bounded by measured factors (§4).** The position response of a damped mode with non-negative stiffness to a velocity impulse never exceeds the elapsed time, so the gap obeys $g(1) \le \kappa_{0} (\delta_{r} + \rho  \sigma_{U}) + \varepsilon_{\perp}$. Here $\kappa_{0}$ is the kick share in free drift, $\delta_{r}$ the kick force's largest relative change along the step, $\sigma_{U}$ its share on the exactly integrated modes, $\rho \le 0.265$ the impulse-placement factor of the stiffest mode, and $\varepsilon_{\perp}$ the small complement terms. The bound holds on every token at every layer of both checkpoints, and its path-weighted form is within a factor of 1.2 to 2.2 of the gap.
- **The leading-order formula misses the gap where it is large (§5, §6.3).** The kick force starts the step near zero and matches the step's force near mid-step. At layers 0 and 7 of the 2B model it then reverses, so its change from the start of the step to the end is small, and the expansion, which sees only that change, predicts 7 to 8 per cent of the gap there. The step applies for the whole step a force that the flow applies for part of it and then undoes. The remainder's $\omega_{r} \tau$ is past the explicit kick's stability limit of 2 at those layers (2.8 and 4.6). $(\omega_{r} \tau)^{2} / 8$ gives the gap's order of magnitude between layers but does not order the tokens within one (§6.4).
- **From 0.53B to 2B tokens (§6.5).** The gaps of layers 0, 3 and 7 grew with the kick share, a stronger remainder. Layer 1's grew five-fold at an unchanged kick share, through a force that varies more along the step. The two failures of FL1 on the 2B model, layer 7's gap and the low orders of layers 1, 2 and 4, are of these two kinds.
- **What training at several step sizes has to change (§7).** At half the step the gap falls four- to seven-fold at layers 0, 3, 6 and 7 of the 2B model and less than two-fold at layers 1, 2 and 4, which make up for it at a quarter step (§6.4). A model trained to give the same loss at $k$ = 1, 2 and 4 substeps must lower the kick share, smooth the remainder along the step, soften the modes the kick force lies on, or make the readout insensitive to the gap's direction. The branch checkpoints of the two probes say which.

## Contents

- [1. The question](#1-the-question)
- [2. The step and its flow](#2-the-step-and-its-flow)
- [3. The exact identity](#3-the-exact-identity)
- [4. The bound](#4-the-bound)
- [5. The stiff remainder](#5-the-stiff-remainder)
- [6. The readings](#6-the-readings)
- [7. What training at several step sizes has to change](#7-what-training-at-several-step-sizes-has-to-change)
- [8. Limits](#8-limits)
- [9. Files](#9-files)

## 1. The question

[Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.1, expands the layer step in powers of the time step $\tau$. The splitting's error is a double commutator of the linear vector field with the kick, and at leading order the gap relative to the [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) $\kappa$ is

$$\frac{g(1)}{\kappa} \approx \frac{\Omega_{r} \tau}{6}, \qquad \Omega_{r} = \frac{\lVert \dot{r} \rVert}{\lVert r \rVert},$$

with $\dot{r}$ the rate of change of the remainder force along the path. On SR2-NP-L8 at 0.53B the measured ratio implied $\Omega_{r} \tau$ between 0.7 and 5. At that size an expansion in $\tau$ has no reason to hold, and the note took only its structure from the data. Three questions remain:

1. **Is there an exact statement,** valid at the trained step, that splits the gap into parts the code can compute?
2. **Can each part be bounded** by quantities measured on the trained model, so that the bound can be checked token by token?
3. **What does it say about training at several step sizes:** what must the model change for its layers to agree with their flows, and how far can that go?

## 2. The step and its flow

Within layer $\ell$ the context, the low-rank quadratic of $V_{\theta}$ and its modes are evaluated once, at the layer's input $h_{\text{in}}$ ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §3.1). With them fixed, each token's position $h$ and velocity $v$ follow

$$\dot{h} = v, \qquad m \dot{v} = -m \gamma v - K (h - \mu) + r(h).$$

- $m$ is the token's mass (per token, from its frequency) and $\gamma$ the friction (0.1).
- $K = U \mathrm{diag}(\kappa_{i}) U^{\top}$ is the frozen low-rank quadratic. The columns of $U$ are the 16 stiffest orthonormal modes of $G G^{\top}$ (`lowrank_max_modes = 16`), with $G$ the bank's low-rank factor (`harmonic_terms_lowrank` in `parf/model_aniso_gaussian_vtheta.py`); softer modes stay in the kick. $\kappa_{i} \ge 0$ because $G G^{\top}$ is positive semi-definite. Each mode has frequency $\omega_{i}$ with $\omega_{i}^{2} = \kappa_{i} / m$.
- $r(h)$ is the kick force: the full force at $h$ with the frozen context, $f_{\theta}(h) + f_{\phi}(h)$, minus the frozen quadratic's force on the modes, $P_{U} f_{L}(h)$. Here $P_{U} = U U^{\top}$ and $f_{L}(h) = G G^{\top} (\mu - h)$.

**The trained step** (`_layer_step_langevin_core` in `parf/model_parf_multixi.py`, integrator `baoab_cfc_lowrank` with `lowrank_damped_flow`) does the following:

1. A half step $\tau / 2$ of the exact damped flow of the linear part on the span of $U$ (`lowrank_damped_substep` in `parf/cfc_baoab.py`), with free drift on the complement.
2. A kick $v \leftarrow v + (\tau / m)  r(h_{\text{mid}})$, at the position $h_{\text{mid}}$ the half step reached.
3. Exact friction $e^{-\gamma \tau}$ on the complement only.
4. The half step again.
5. The LayerNorm projection. Every gap in this note is read before it.

**The per-layer flow at $k$ substeps** applies the same step $k$ times with $\tau / k$. The context and quadratic stay frozen, the kick is evaluated at each substep's own midpoint $h_{j}$ at time $s_{j} = (j + \tfrac12) \tau / k$, and one projection comes at the end (`substeps_per_layer`, or `layer_substeps` for chosen layers). As $k$ grows it converges to the exact solution of the equation above over $\tau$. The registered gap is

$$g(1) = \frac{\lVert h^{(1)} - h^{(16)} \rVert}{\lVert h^{(16)} - h_{\text{in}} \rVert},$$

the median over 2,048 tokens of `template_depth_test.py`'s ordinary-text batch, with 16 substeps standing for the flow.

**Two response functions.** For mode $i$ let $S_{i}(t)$ be the position at time $t$ of the damped oscillator $\ddot{x} + \gamma \dot{x} + \omega_{i}^{2} x = 0$ started at $x = 0$ with unit velocity, and $Q_{i}(t) = \int_{0}^{t} S_{i}(u)  du$ its position under a unit constant acceleration from rest. They are the coefficients `E12` and `Q` of `damped_mode_coefficients` in `parf/cfc_baoab.py`, which the integrator uses. On the complement, the drift / friction / drift recursion of the step gives the analogous numbers. $a_{k}$ is the position reached from unit velocity after $k$ substeps. $b_{j}^{(k)}$ is the position response to a unit velocity impulse given at substep $j$. For the trained step

$$a_{1} = \frac{\tau}{2} \big( 1 + e^{-\gamma \tau} \big), \qquad b^{(1)} = \frac{\tau}{2} e^{-\gamma \tau}.$$

## 3. The exact identity

**On the span of the modes,** every piece of the step except the kick is the exact flow of one linear system, and exact flows of a linear system compose exactly. The step's mode coordinates are therefore the free linear flow over $\tau$ plus the response to one impulse $(\tau / m)  r(h_{\text{mid}})$ given at $\tau / 2$. The flow's are the same free flow plus the responses to $k$ impulses $(\tau / km)  r(h_{j})$ given at $s_{j}$. A velocity impulse $w$ given at time $s$ moves mode $i$ by $S_{i}(\tau - s)  u_{i}^{\top} w$ by the end of the step. **On the complement** the drift and the friction are split, so the free parts of the step and the flow differ by $(a_{1} - a_{k})$ times the velocity's complement component $v_{\perp}$. Subtracting, and adding and subtracting $r(h_{\text{mid}})$ in the flow's sum:

$$h^{(1)} - h^{(k)} = \underbrace{-\frac{\tau}{km} \sum_{j} \mathcal{S}(\tau - s_{j}) \big[ r(h_{j}) - r(h_{\text{mid}}) \big]}_{\text{(i) force variation}} + \underbrace{\frac{\tau}{m} \Big[ \mathcal{S}\big(\tfrac{\tau}{2}\big) - \frac{1}{k} \sum_{j} \mathcal{S}(\tau - s_{j}) \Big] r(h_{\text{mid}})}_{\text{(ii) impulse placement}} + \underbrace{(a_{1} - a_{k})  v_{\perp}}_{\text{(iii) friction splitting}}$$

The operator $\mathcal{S}(t)$ acts on a force as follows. On the span of $U$ it multiplies each mode coordinate by $S_{i}(t)$. On the complement it multiplies by the response coefficient of the composition in question: $b^{(1)}$ for the step's impulse, $b_{j}^{(k)}$ for the flow's $j$-th. The identity is exact for every $k$, with no expansion in $\tau$. As $k \to \infty$, the average $\frac{1}{k} \sum_{j} S_{i}(\tau - s_{j})$ tends to $Q_{i}(\tau) / \tau$ and the sums become integrals along the true path $h(s)$.

**What each term is.**
- **(i)** is the cost of evaluating the kick force once instead of along the path.
- **(ii)** is present even for a constant force. Free drift ($S = t$) moves the state by the same amount whether a constant force is applied continuously or as one impulse at mid-step: $\int_{0}^{\tau} (\tau - s)  ds = \tau \cdot \tau / 2$. A stiff mode does not. A constant force moves it by $Q_{i}(\tau)$, an impulse at mid-step by $\tau S_{i}(\tau / 2)$, and these differ once $\omega_{i} \tau$ is of order one.
- **(iii)** is the complement's drift–friction splitting. At $\gamma \tau = 0.1$ it is $0.079$ per cent of $\tau \lVert v_{\perp} \rVert$, the value [Near_Flow_Criteria.md](Near_Flow_Criteria.md) §3.1 neglects.

**The leading-order formula is the first term's limit.** Suppose every mode is soft ($\mathcal{S}(t) \approx t$) and the force changes linearly along the path, $r(h(s)) \approx r(h_{\text{mid}}) + (s - \tau/2) \dot{r}$. Then (i) is $(1/m) \dot{r} \int_{0}^{\tau} (\tau - s)(s - \tau/2)  ds$ in magnitude, and the integral is $\tau^{3} / 12$. Divided by the displacement this is $\kappa_{0} \Omega_{r} \tau / 6$, Near_Flow_Criteria.md's formula with $\kappa_{0}$ defined below. Where the force does not change linearly over the step, or the modes are stiff, the expansion and the identity part.

**The check against the code.** `debug/flow_gap_bound_check.py` replays each layer's step from its captured inputs with the projection off, at $k = 1$, 16 and 64. It records every kick's position and force, rebuilds the three terms from the same $U$, $\kappa_{i}$, $m$ and $\gamma$ with `damped_mode_coefficients`, and compares their sum with the measured difference of the replays. The residual is the identity's test (§6.1).

## 4. The bound

**A lemma.** For $\kappa_{i} \ge 0$ and $\gamma \ge 0$, $\lvert S_{i}(t) \rvert \le t$.
- Underdamped modes give $S_{i}(t) = e^{-\gamma t / 2} \sin(\omega_{d} t) / \omega_{d}$ with $\lvert \sin x \rvert \le x$.
- A critical mode gives $t e^{-\gamma t / 2}$.
- An overdamped mode gives $e^{-\gamma t / 2} \sinh(\mu t) / \mu$ with $\mu = \sqrt{\gamma^{2}/4 - \omega_{i}^{2}} \le \gamma / 2$. Since $\sinh x \le x e^{x}$, this is at most $t e^{(\mu - \gamma/2) t} \le t$.

On the complement $b_{j}^{(k)} \le \tau - s_{j}$, since each friction factor is at most one and the drift after the impulse lasts $\tau - s_{j}$. So the response operator never exceeds the elapsed time, $\lVert \mathcal{S}(\tau - s) \rVert \le \tau - s$: the exact linear propagation does not amplify an impulse's displacement. This fails for a mode with negative stiffness (§8).

**Term (i).** With the lemma and the triangle inequality,

$$\lVert \text{(i)} \rVert \le \frac{\tau}{km} \sum_{j} (\tau - s_{j})  \lVert r(h_{j}) - r(h_{\text{mid}}) \rVert \le \frac{\tau^{2}}{2m} \max_{j} \lVert r(h_{j}) - r(h_{\text{mid}}) \rVert ,$$

the first form weighted along the path, the second using $\frac{\tau}{k} \sum_{j} (\tau - s_{j}) = \tau^{2} / 2$.

**Term (ii).** In the limit, mode $i$'s coefficient is $\tau S_{i}(\tau/2) - Q_{i}(\tau)$, a fraction

$$\rho_{i} = \frac{\lvert \tau S_{i}(\tau/2) - Q_{i}(\tau) \rvert}{\tau^{2} / 2}$$

of the free-drift displacement $\tau^{2} / 2$. Without friction, with $\theta = \omega_{i} \tau / 2$,

$$\rho(\theta) = \frac{\lvert \sin\theta  (\theta - \sin\theta) \rvert}{\theta^{2}} \approx \frac{\theta^{2}}{6} \quad (\theta \ll 1).$$

It is 0.133 at $\omega \tau = 2$ and 0.248 at $\omega \tau = 4$, dips to 0.045 at $\omega \tau = 6$, and never exceeds 0.265, its value at $\omega \tau \approx 9$. With $\rho = \max_{i} \rho_{i}$, the span part of (ii) is at most $\frac{\tau^{2}}{2m} \rho \lVert P_{U} r(h_{\text{mid}}) \rVert$. The complement part of (ii) is $O(\gamma \tau)$ times the complement force and is computed exactly, like (iii).

**The bound in measured factors.** Write $D = h^{(16)} - h_{\text{in}}$ for the flow's displacement and define, per token:

- the **free-drift kick share** $\kappa_{0} = \tau^{2} \lVert r(h_{\text{mid}}) \rVert / (2 m \lVert D \rVert)$, the displacement the kick would cause in free drift, relative to the step. The model's kick share $\kappa$ (the step replayed with the kick clamped to zero) is the same impulse propagated through the real modes. It equals $\lVert \mathcal{S}(\tau/2)  \tau  r(h_{\text{mid}}) \rVert / (m \lVert h^{(1)} - h_{\text{in}} \rVert)$, smaller than $\kappa_{0}$ when the force lies on stiff modes;
- the **force variation** $\delta_{r} = \max_{j} \lVert r(h_{j}) - r(h_{\text{mid}}) \rVert / \lVert r(h_{\text{mid}}) \rVert$;
- the **stiff share** $\sigma_{U} = \lVert P_{U} r(h_{\text{mid}}) \rVert / \lVert r(h_{\text{mid}}) \rVert$;
- the **complement remainder** $\varepsilon_{\perp}$: the norm of the complement part of (ii) plus that of (iii), over $\lVert D \rVert$.

Then

$$g(1) \le \kappa_{0} \big( \delta_{r} + \rho  \sigma_{U} \big) + \varepsilon_{\perp}.$$

The gap is at most the kick share times the sum of the kick force's relative change over the step and the placement factor of the modes it lies on. Section 6.2 checks it token by token, with the path-weighted form of (i) as a sharper version.

## 5. The stiff remainder

**Where the kick force comes from.** The bank's low-rank split reproduces the exact force at the layer's input: the diagonal spring $f_{a}(h) = s_{a} - k_{a} h$ plus $f_{L}(h)$ equals $-\nabla V_{\theta}$ at $h = h_{\text{in}}$ (`harmonic_terms_lowrank`, docstring). The integrator carries $P_{U} f_{L}$ exactly and leaves the rest in the kick. So

$$r(h) = f_{a}(h) + (I - P_{U}) f_{L}(h) + N(h), \qquad N(h_{\text{in}}) = 0,$$

where the first two terms are the soft part of the frozen quadratic (the diagonal spring and the low-rank modes beyond the 16 kept), and $N$ is the error of freezing the wells' Gaussian weights and centres at the input (plus $f_{\phi}$ in arms with a pair force, absent here). $N$ vanishes at the input by construction; how large the soft part is there is measured (§6.3). As the token moves, its weights over the wells change, and $N$ grows with the distance travelled.

**A stiff force carried explicitly.** If $N$ were linear along the path, $N(h) \approx C (h - h_{\text{in}})$, the step would be a splitting of a linear system: $K$ integrated exactly, $C$ by an explicit mid-step kick. An explicit kick follows its flow only when $\omega_{r} \tau$, with $\omega_{r}^{2} = \lVert C \rVert / m$ along the kick's direction, is well below 1, and the leapfrog part is stable only below 2. A secant along the kick measures the remainder's stiffness number: between the flow's own mid-step state $h_{c}$ and the step's midpoint $h_{\text{mid}}$,

$$(\omega_{r} \tau)^{2} = \frac{\tau^{2}}{m} \frac{\lVert r(h_{c}) - r(h_{\text{mid}}) \rVert}{\lVert h_{c} - h_{\text{mid}} \rVert}.$$

Suppose the force deviation grows as $\lambda \lvert s - \tau/2 \rvert \lVert D \rVert / \tau$ along a path of length $\lVert D \rVert$. Then (i) is about $\frac{\lambda}{m \tau} \lVert D \rVert \int_{0}^{\tau} (\tau - s) \lvert s - \tau/2 \rvert  ds = \frac{\lambda \tau^{2}}{8 m} \lVert D \rVert$, which gives the estimate

$$g(1) \approx \frac{(\omega_{r} \tau)^{2}}{8} + \kappa_{0}  \rho  \sigma_{U}.$$

It is an order-of-magnitude law, not a bound: the secant is one direction at one point. It explains two things the expansion does not. **The gap scales as $\tau^{2}$ at a fixed remainder stiffness,** so halving the step divides it by about four, once the substep is short compared with the scale on which the force changes. On SR2-NP-L8-2B the measured $g(2)/g(1)$ is 0.21 to 0.23 at layers 0, 3 and 7. At layers 1, 2 and 4 it is 0.52 to 0.64, and the second halving makes up for it (§6.4). **The gap is large wherever the remainder is as stiff as the exactly integrated modes,** whatever the kick share.

## 6. The readings

**What was read.** SR2-NP-L8-2B's best checkpoint (step 126,500) and SR2-NP-L8's best at 0.53B tokens, each on the 2,048 tokens of §2 at every layer: 16,384 token-layers per checkpoint. The command, from `scaleup/debug`, is `THREADS=6 python3 flow_gap_bound_check.py OUT_DIR <checkpoint folder> name=<name> ks=16,64`; one checkpoint takes about 20 minutes on 6 CPU threads. Every number below is a median over the layer's tokens unless stated.

### 6.1 The identity

The test is the relative residual $\lVert \Delta - \text{(i)} - \text{(ii)} - \text{(iii)} \rVert / \lVert \Delta \rVert$, with $\Delta = h^{(1)} - h^{(k)}$ the measured difference of the two replays.

- **At $k = 16$** its median is $8 \times 10^{-7}$ to $2.4 \times 10^{-4}$ per layer, and its largest value over all tokens is $5.3 \times 10^{-3}$.
- **At $k = 64$** the median is $6 \times 10^{-6}$ to $1.8 \times 10^{-3}$, and the largest value $7.7 \times 10^{-2}$ (layer 2 at 0.53B). The replays run in float32 and the terms in float64, so a residual that grows with the number of substeps is what accumulated rounding gives.
- **The reference.** $g(1)$ measured against the flow at 64 substeps differs from the registered value at 16 by at most $4.4 \times 10^{-4}$ at any layer. Sixteen substeps stand for the limit.

### 6.2 The bound, token by token

The bound holds on every one of the 16,384 token-layers at both checkpoints, in all three forms: the simple form of §4, the path-weighted form of term (i), and a mode-aware form that uses each mode's own $\lvert S_{i} \rvert$ in (i) and the computed (ii).

![Both forms of the bound against the measured gap, 400 tokens per layer of SR2-NP-L8-2B, every token below the line](../figures/flow_gap_bound/fgb_bound.png)

**SR2-NP-L8 at 0.53B tokens.** Term shares are the median term over the median gap. The tightness is the median of the gap over the path-weighted bound.

| layer | gap | free-drift kick share | kick share | force variation | stiff share | placement factor | term (i) share | term (ii) share | tightness |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.346 | 0.653 | 0.383 | 1.72 | 0.963 | 0.230 | 0.72 | 0.31 | 0.60 |
| 1 | 0.018 | 0.110 | 0.101 | 0.78 | 0.584 | 0.088 | 0.92 | 0.32 | 0.45 |
| 2 | 0.036 | 0.115 | 0.106 | 1.54 | 0.869 | 0.074 | 0.91 | 0.14 | 0.50 |
| 3 | 0.092 | 0.222 | 0.192 | 1.70 | 0.918 | 0.102 | 0.90 | 0.13 | 0.62 |
| 4 | 0.060 | 0.159 | 0.145 | 1.59 | 0.837 | 0.106 | 0.93 | 0.14 | 0.49 |
| 5 | 0.112 | 0.249 | 0.216 | 1.56 | 0.979 | 0.125 | 0.88 | 0.13 | 0.60 |
| 6 | 0.176 | 0.366 | 0.302 | 1.77 | 0.999 | 0.084 | 0.87 | 0.12 | 0.71 |
| 7 | 0.256 | 0.392 | 0.320 | 1.96 | 1.000 | 0.028 | 0.95 | 0.04 | 0.85 |

**SR2-NP-L8-2B.**

| layer | gap | free-drift kick share | kick share | force variation | stiff share | placement factor | term (i) share | term (ii) share | tightness |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.173 | 1.819 | 0.641 | 1.87 | 0.996 | 0.172 | 0.74 | 0.26 | 0.68 |
| 1 | 0.091 | 0.112 | 0.115 | 2.31 | 0.928 | 0.062 | 0.88 | 0.04 | 0.62 |
| 2 | 0.078 | 0.156 | 0.144 | 2.67 | 0.886 | 0.110 | 0.94 | 0.15 | 0.52 |
| 3 | 0.226 | 0.432 | 0.313 | 1.72 | 0.946 | 0.121 | 0.83 | 0.20 | 0.69 |
| 4 | 0.111 | 0.299 | 0.250 | 1.34 | 0.963 | 0.120 | 0.80 | 0.22 | 0.50 |
| 5 | 0.098 | 0.226 | 0.195 | 1.50 | 0.947 | 0.140 | 0.86 | 0.18 | 0.56 |
| 6 | 0.134 | 0.300 | 0.238 | 1.87 | 0.998 | 0.167 | 0.77 | 0.22 | 0.54 |
| 7 | 0.725 | 0.974 | 0.564 | 2.03 | 1.000 | 0.119 | 0.84 | 0.15 | 0.77 |

![Per layer, both checkpoints: the free-drift kick share, the force variation, the stiff share, the placement factor and the remainder's stiffness number](../figures/flow_gap_bound/fgb_factors.png)

**What the tables say.**
- **The bound is within a small factor of the gap.** The simple form's tightness is 0.18 to 0.35 and the path-weighted form's 0.45 to 0.85, so the path form overstates the gap by a factor of 1.2 to 2.2. The simple form charges the force's largest change to the whole step. That change mostly comes late in the step (§6.3), where the path form's weight $\tau - s$ is small.
- **It orders the tokens.** Within a layer, the Spearman correlation of the path-weighted bound with the gap is 0.93 to 0.99 at 0.53B and 0.71 to 0.98 at 2B, lowest at layers 1 and 2. The free-drift kick share alone does nearly as well where the gaps are largest (0.88 to 0.98 at layers 0, 3, 6 and 7 of both checkpoints) and poorly at layers 1 and 2 of the 2B model (0.55 and 0.14).
- **The kick force lies on the exactly integrated modes.** Its stiff share is 0.84 to 1.00 at every layer except layer 1 at 0.53B (0.58). The integrator removes $P_{U} f_{L}$ from the kick, so what the kick carries on the modes is $P_{U} (f_{a} + N)$: a correction to the force along the very modes the step integrates exactly (§5).
- **The modes are moderately stiff.** The placement factor of a token's stiffest mode is 0.03 to 0.23; the stiffest mode turns by a median $\omega \tau$ of 0.7 to 3.2 per step, and most modes by less than 2 ([fgb_rho.png](../figures/flow_gap_bound/fgb_rho.png)).
- **Term (i) carries the gap.** It is 0.72 to 0.95 of the gap at every layer of both checkpoints, term (ii) 0.04 to 0.32. Term (iii) is at most $5 \times 10^{-4}$ of the displacement, at most 2.2 per cent of the gap (layer 1 at 0.53B, the smallest gap). Terms (i) and (ii) point the same way at layers 0, 6 and 7 (cosine 0.86 to 1.00) and are nearly orthogonal at layers 1 and 2 (0.02 to 0.39).

![The three terms against the gap per layer, both checkpoints](../figures/flow_gap_bound/fgb_terms.png)

### 6.3 The kick force along the step

`flow_gap_bound_check.py` records the kick force $r(h_{j})$ at each of the 64 substeps of the flow and compares it with the step's $r(h_{\text{mid}})$. The figure shows the 2B model; the profile is the median over tokens at each time, so it shows the typical shape, not any one token's.

![SR2-NP-L8-2B, per layer: the kick force along the flow's path relative to the step's kick force, its distance (left) and its cosine (right), against the time within the step](../figures/flow_gap_bound/fgb_profile.png)

- **At the start of the step the kick force is small.** $\lVert r(h_{0}) \rVert / \lVert r(h_{\text{mid}}) \rVert$ is 0.01 to 0.04 at layers 6 and 7 of both checkpoints and at layer 0 of the 2B model. It is 0.11 to 0.35 at the other layers, and 0.67 at layer 1 of 0.53B. Since $N(h_{\text{in}}) = 0$, this is the soft part of the frozen quadratic at the input (§5). Where the gaps are largest the kick force is almost entirely what develops as the token moves.
- **Near mid-step it matches the step's.** The force on the flow's path comes closest to $r(h_{\text{mid}})$ at $s / \tau$ = 0.40 to 0.49, within 0.5 to 7.5 per cent of it.
- **In the second half it parts, in two ways.** At layers 0 and 7 of the 2B model the median cosine with the step's force falls from above +0.9 to below −0.8 soon after mid-step, by $s / \tau$ = 0.62 at layer 0 and 0.55 at layer 7, and ends at −0.93 and −0.99: the force reverses. Layers 3 and 6 reverse more slowly (down to −0.76 and −0.62), and layer 3 swings back toward zero by the end. At layers 1, 2, 4 and 5 it keeps part of its direction (cosine 0.10 to 0.80 at the end) and grows to 1.1 to 3.2 times the step's force by the end of the step. At 0.53B layers 0 and 7 also end reversed (−0.80 and −0.87), but turn over the second half: the cosine passes −0.8 only after $s / \tau$ = 0.80.

**What this means for the step.** The step applies the force at its midpoint for the whole step. The flow applies a force that starts near zero, reaches that value near mid-step and, at layers 0 and 7, reverses. The step over-applies a force the flow applies for part of the step and then undoes, and term (i) is that difference. The loss sees the kick force only at the points the trained steps visit, one per token and layer. Between those points the force is shaped only through the parameters it shares, and the flow samples all of it. Training at several step sizes adds evaluation points along the path (§7).

**Why the leading-order formula misses.** It takes $\Omega_{r}$ from the change of the force between the first and the last kick. Where the force reverses, the two ends are close ($\Omega_{r} \tau$ = 0.28 and 0.34 at layers 0 and 7 of the 2B model), and the formula predicts 7 and 8 per cent of the gap. Everywhere else, at both checkpoints, it predicts 16 to 105 per cent. Across the 2B model's layers its predictions (medians over tokens) lie between 0.027 and 0.085 while the gaps run from 0.078 to 1.17. Within a layer its Spearman correlation with the gap is −0.15 to 0.56 at 2B.

### 6.4 The remainder's stiffness and the step-size law

The stiffness number of §5 against the stiffest exactly integrated mode, the law of §5 against the measured gap, and the gap at two and four substeps against one. The stiffness columns give $\omega_{r} \tau$ and the stiffest mode's $\omega \tau$ (median over tokens of each token's stiffest mode). The ratios of the last two columns, measured on the 2B model only, come from the per-layer flow test's file `flow_l8_2b_step126500.json`. A $\tau^{2}$ law gives about 0.25 for both (0.247 and 0.238 against the 16-substep reference).

| layer | remainder 0.53B | remainder 2B | stiffest mode 0.53B | stiffest mode 2B | law over gap 0.53B | law over gap 2B | g(2) over g(1), 2B | g(4) over g(2), 2B |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.54 | 2.77 | 3.23 | 2.40 | 1.30 | 1.13 | 0.22 | 0.25 |
| 1 | 0.48 | 1.29 | 1.52 | 1.23 | 2.03 | 2.67 | 0.60 | 0.08 |
| 2 | 0.72 | 1.29 | 1.36 | 1.75 | 2.01 | 2.89 | 0.64 | 0.15 |
| 3 | 1.01 | 1.96 | 1.67 | 1.87 | 1.57 | 2.50 | 0.21 | 0.08 |
| 4 | 1.21 | 1.57 | 1.71 | 1.85 | 3.00 | 2.97 | 0.52 | 0.10 |
| 5 | 1.26 | 1.44 | 1.91 | 2.07 | 2.12 | 2.88 | 0.30 | 0.12 |
| 6 | 1.45 | 1.54 | 1.47 | 2.35 | 1.70 | 2.49 | 0.14 | 0.14 |
| 7 | 2.32 | 4.56 | 0.73 | 1.84 | 2.79 | 3.70 | 0.23 | 0.41 |

- **The remainder is past the explicit kick's limit at the largest gaps.** Its $\omega_{r} \tau$ exceeds 2, the leapfrog stability limit, at layer 7 of both checkpoints and at layer 0 of the 2B model. At layer 7 it is 2.5 to 3.2 times the stiffest exactly integrated mode's. The stiffest part of layer 7's force is the part the step does not integrate exactly.
- **The law is an order of magnitude between layers, not a predictor per token.** It overstates the gap by a factor of 1.13 to 1.30 at layer 0 and 1.6 to 3.7 elsewhere. It is within a factor of two of the gap on 87 to 90 per cent of layer 0's tokens and on 17 to 62 per cent elsewhere. Within a layer its Spearman correlation with the gap is 0.30 to 0.89 at 0.53B and 0.03 to 0.60 at 2B. The bound is the statement that holds.
- **The $\tau^{2}$ rate starts at different step sizes.** At layers 0, 3 and 7 the first halving gives 0.21 to 0.23, near the law, and at layers 5 and 6 0.30 and 0.14. At layers 1, 2 and 4 the first halving gains less than two-fold (0.52 to 0.64), and the second makes up for it (0.08 to 0.15). Over both halvings every layer falls by 0.016 to 0.094, against 0.059 for the law with the 16-substep reference. A splitting error follows $\tau^{2}$ only once the substep is short compared with the scale on which the force changes. The profile shows such structure at those layers: at layer 1 a bump in the first half, largest at $s / \tau \approx 0.26$, next to the first of two substeps' evaluation points at 0.25; at layers 2 and 4 a force that keeps growing to the end of the step, to 3.2 and 1.8 times the step's. This is consistent with the ratios, not shown token by token. Layer 7 departs the other way: its second halving gains only 2.4-fold, consistent with its remainder still above the limit at half the step ($\omega_{r} \tau / 2 \approx 2.3$).

### 6.5 From 0.53B to 2B tokens

Writing the gap as the free-drift kick share times the gap per unit of kick share separates two causes of its growth: a stronger remainder relative to the step, or a remainder that is worse per unit of strength. Each column is the 2B median over the 0.53B median, so the two factors multiply to the gap's growth only approximately.

| layer | gap | free-drift kick share | gap per unit of kick share |
| ---: | ---: | ---: | ---: |
| 0 | 3.4 | 2.78 | 1.21 |
| 1 | 5.1 | 1.02 | 4.37 |
| 2 | 2.2 | 1.36 | 1.28 |
| 3 | 2.5 | 1.95 | 1.26 |
| 4 | 1.8 | 1.88 | 0.85 |
| 5 | 0.9 | 0.91 | 0.95 |
| 6 | 0.8 | 0.82 | 0.93 |
| 7 | 2.8 | 2.48 | 1.13 |

- **Layers 0, 3, 4 and 7: the remainder grew relative to the step.** Their kick shares grew 1.9 to 2.8 times, and the gap per unit changed by 0.85 to 1.26.
- **Layer 1: the remainder got rougher at the same strength.** The kick share did not change, and the gap grew five-fold through the gap per unit. The force variation rose from 0.78 to 2.31, the remainder's $\omega_{r} \tau$ from 0.48 to 1.29, and the stiff share from 0.58 to 0.93.
- **Layer 2 moved on both, moderately; layers 5 and 6 fell slightly,** with their kick shares.

**Against FL1.** FL1 missed on this checkpoint on layer 7's gap (0.725 against 0.40) and on the fitted orders of layers 1, 2 and 4 (0.9 to 1.2 against 1.5) (plan §4.3). The bound separates the two failures. Layer 7 has a large kick share (0.97) and the stiffest remainder ($\omega_{r} \tau$ 4.56). Layers 1, 2 and 4 have small kick shares (0.11 to 0.30), a force that varies most along the step (1.3 to 2.7), and the delayed $\tau^{2}$ rate of §6.4, which is consistent with their low fitted orders.

## 7. What training at several step sizes has to change

**The objective.** Training with layer $\ell$ at $k$ substeps drawn from $\lbrace 1, 2, 4 \rbrace$ (the targeted scheme, plan §4.5) makes the loss of $\Phi_{\ell}^{(1)}$, $\Phi_{\ell}^{(2)}$ and $\Phi_{\ell}^{(4)}$ part of the objective. Their difference is the identity of §3 at step sizes $\tau$, $\tau/2$ and $\tau/4$. Variable-step training with $N \in \lbrace 8, 12, 16 \rbrace$ does the same for the as-trained walk, which adds the per-step refresh of the context and the projection (Near_Flow_Criteria.md, §3.3). In nats, at first order, a layer's penalty is its defect weighted by the readout's sensitivity along it (Near_Flow_Criteria.md, §4.2). The bound therefore leaves the optimiser four ways to make the loss agree across step sizes:

1. **Lower the kick share** $\kappa_{0}$: a weaker remainder relative to the step. This could come from a smaller diagonal spring, or wells whose weights change less over a step.
2. **Smooth the remainder** along the step, lowering $\delta_{r}$ and $(\omega_{r} \tau)^{2}$: wells whose weights the token does not cross within one step.
3. **Soften the modes the kick force lies on,** lowering $\rho  \sigma_{U}$.
4. **Leave the gap and turn the readout away from it,** so that the defect costs nothing in nats.

The first three move the trained step toward its flow; the fourth does not. Read on the probes' branch checkpoints at step 84,500 against the trunk's own step-84,500 snapshot, which shares the same batches, the factors say which happened.

**What the readings add (§6).**
- **Most of the gap is in routes 1 and 2.** Term (i), the force's variation along the step, is 72 to 95 per cent of the gap at every layer. Route 3 can remove at most term (ii), 4 to 32 per cent.
- **The layers need different draws.** At layers 0 and 7 of the 2B model the kick share is large (1.82 and 0.97) and the remainder is past the explicit kick's stability limit ($\omega_{r} \tau$ 2.8 and 4.6). At half the step layer 7's is about 2.3, still past it, and at a quarter about 1.1. A targeted draw for layer 7 therefore needs four substeps, as plan §4.5's draw of 1, 2 and 4 has.
- **Layers 1, 2 and 4 need the quarter step.** Their kick shares are small and their force varies most along the step. Their gap falls slowly at half the step and fast at a quarter (§6.4). By the triangle inequality the states at one and two substeps differ by at least 0.36 to 0.48 of the gap, and those at one and four by at least 0.91 to 0.96. If the two defects point the same way, as an ordinary splitting error's do (not measured here), a draw of 1 and 2 alone shows the optimiser less than half of these layers' gap.
- **The cost.** A draw of 1, 2 and 4 averages 7/3 evaluations of the layer per step, against 3/2 for a draw of 1 and 2; whole-stack variable steps from 8, 12 and 16 average 3/2.

**Predictions to be registered before the probe checkpoints are read** (proposed, not confirmed; the plan's §4.4–4.5 carry the registered versions):
- **BG1.** On the targeted-substep branch, layer 0's $g(1)$ at 84,500 is at most 0.7 times the trunk's at 84,500.
- **BG2.** On that branch, the fall in layer 0's bound $\kappa_{0} (\delta_{r} + \rho  \sigma_{U})$ comes more from the bracket than from $\kappa_{0}$ (route 2 or 3 rather than 1).
- **BG3.** On the variable-step branch, the median $g(1)$ over layers 1 to 7 at 84,500 is at most 0.8 times the trunk's.
- **BG4.** On both branches, the ratio of each targeted layer's penalty $\pi_{\ell}$ to its gap falls by less than its gap does. The gain is carried by the defect, routes 1 to 3, not by the readout, route 4.

**BG3 on the variable-step probe, read on 2026-12-09 before the predictions were confirmed:** the median $g(1)$ over layers 1 to 7 is 0.162 against the trunk's 0.147, 1.10 times it, against at most 0.8 ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md), §4.5). BG4 at layer 0, the one layer whose penalty $\pi_{0}$ was read alone, also reads as a miss there: its gap fell by 14 per cent and its ratio of penalty to gap by 72 per cent. The other layers' $\pi_{\ell}$ need `flowlayers=1/2/3/4/5/6/7`.

**How far it can go.** At a fixed remainder, running a layer at half its step removes about three quarters of its departure from its flow, once the half step resolves the force (§6.4). The trained step itself, at one substep, comes closer to its flow only if the model changes: a weaker or smoother remainder (routes 1 and 2) or softer modes under the kick force (route 3). Training at several step sizes rewards those changes but does not force them, since route 4 also lowers the loss. A different lever acts on the step itself rather than on the model. The kick carries the error of freezing the wells' weights at the layer's input (§5), so re-evaluating the low-rank quadratic at mid-step would shrink $r$ without changing the flow the step samples. It would be a new integrator and a new arm.

## 8. Limits

- **Non-negative stiffness.** The lemma needs $\kappa_{i} \ge 0$. The exact wells of the PMX arms add $-W$ to the quadratic, and a mode with negative stiffness has $S_{i}(t) = \sinh(\lvert \omega_{i} \rvert t) / \lvert \omega_{i} \rvert$, which exceeds $t$. The identity still holds there; the bound needs that factor in place of $t$. The check script refuses those arms.
- **The per-layer flow, not the as-trained walk.** The identity compares a step with its own flow at a frozen context. The as-trained walk at $N \gt L$ also refreshes the context and projects after every step. Those operations are outside this note and are measured by the whole-stack penalty.
- **Before the projection.** $g(1)$ is read before the LayerNorm, as registered. The penalty sees states after it, and the projection is far from the identity. On SR2-NP-L8 its correction $\lVert \mathrm{LN}(h) - h \rVert$ is 0.57 to 0.87 of the step's displacement at layers 1 to 7 at 0.53B tokens, and 0.27 to 0.95 at 2B (0.86 to 0.95 at layers 1 to 5). At layer 0 it is 2.97 and 0.94. The velocity the next layer receives, which the projection leaves alone, is mostly radial (median share 0.50 to 0.94) (`debug/no_layernorm_check.py`, 2,048 tokens each). The steps push the state outward and the projection takes it back, so the displacement $D$ in the gap's denominator, and the gap itself, include radial motion the projection discards. A gap read after the projection, on what survives it, is the one the penalty sees; it is not read here.
- **The velocity.** The identity is written for the position. The same construction with the velocity responses gives the velocity's gap, which enters the next layer and the stack's fan of defects; it is not read here.
- **The law of §5** rests on a secant stiffness at one point along one direction. It is an estimate; the identity and the bound are not.
- **One batch, two checkpoints,** one seed each.

## 9. Files

- `notebooks/conservative_arch/scaleup/debug/flow_gap_bound_check.py`: the replays, the identity's three terms, the bound's factors, the kick force's profile along the step. Command in its docstring.
- Results: `notebooks/conservative_arch/scaleup/results/<run tag>/flow_gap_bound_<name>.json` and `.npz`, for SR2-NP-L8-2B and SR2-NP-L8.
- Figures: `companion_notes/figures/flow_gap_bound/`, made by `companion_notes/figures/_make_flow_gap_bound_figs.py`.
- Integrator: `parf/model_parf_multixi.py` (`_layer_step_langevin_core`), `parf/cfc_baoab.py` (`lowrank_damped_substep`, `damped_mode_coefficients`, `ou_step`), `parf/model_aniso_gaussian_vtheta.py` (`harmonic_terms_lowrank`).
