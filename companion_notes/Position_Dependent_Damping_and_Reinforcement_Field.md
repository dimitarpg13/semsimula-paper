# Position-Dependent Damping $\gamma(h)$ and the Reinforcement Field

> **Status.** Draft, **August 6, 2026**, by Dimitar Gueorguiev with Claude.
> Explores the theoretical and implementation implications of promoting
> the constant damping coefficient $\gamma$ to a position-dependent
> function $\gamma(h)$ and connecting it to the reinforcement field
> $\mathfrak{F}$ of Section 6.2 of the paper.
>
> **Companion documents:**
> - **Damping calibration:** [`Determining_optimal_gamma_for_Fock-PARFLM.md`](Determining_optimal_gamma_for_Fock-PARFLM.md)
> - **SPLM gamma framework:** [`Determining_optimal_gamma_for_SPLM.md`](Determining_optimal_gamma_for_SPLM.md)
> - **Fock mechanism engagement:** [`Fock_Mechanism_Engagement_MLP_vs_Gaussian_VTheta.md`](Fock_Mechanism_Engagement_MLP_vs_Gaussian_VTheta.md)
> - **The well-gap / order-gap analysis and the three optimal dampings:** [`Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md`](Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md) (§13 and §9.5 below)
> - **The gradient-cascade instability:** [`training_instabilities/README.md`](training_instabilities/README.md)
> - **Model code:** [`notebooks/conservative_arch/parf/model_parf.py`](../notebooks/conservative_arch/parf/model_parf.py)

> **Superseded for the CfC/BAOAB models, 2026-10-21.** The theory, implementation and results of position-dependent damping in the CfC/BAOAB models are now in the technical report [`Tech_Report_Position_Dependent_Damping_CfC_BAOAB.md`](Tech_Report_Position_Dependent_Damping_CfC_BAOAB.md). This note is kept unchanged as the record the protocol's pre-registrations cite: §1–§10 concern the Gen 1 models and their damped velocity-Verlet integrator; §11–§12 are the first CfC/BAOAB material, which the report restates and extends.

> **Update, 2026-10-21.** Three damping arms have now trained on SR2's base: FO-b (the gradient flow), SR3-crit (critical damping, 8.5% behind SR2) and a learned per-token damping ratio, which kept the oscillation, damped it to a median ζ of 0.56 (layer 0) and 0.36 (layer 1), and settled at 59.29, 1.7% behind SR2, after leading it through the stable phase of training (protocol §5.13). §12 sets out the theory of the next step, a damping ratio per stiff mode, with the inference-time damping dial, the constant-ζ control, and how position-dependent damping carries over to the Fock mechanism and the Poisson-mode wells. It also scopes the 2026-09-27 correction below: scalar damping cannot steer, but a damping tensor can.

> **Update, 2026-10-11.** No arm has trained $\gamma(h)$ yet, but the SR2, PM1, PM1-cap and PMX arms changed what it is for. §11 records three findings: refinement readiness did not need it; the place where damping matters is the memory wells, and PMX now carries the mode basis that makes mode-resolved damping free; and LayerNorm is a constraint, not the damping. The roadmap of §10 is superseded by §11.4.


> ### ⚠️ Correction — 2026-09-27: the $\gamma_{\text{geo}} \approx 0.9$ gap is a diagnostic artefact
>
> Several arguments below — §9.1, §9.5's "three targets a damping value can
> serve", and the framing of §8.2's perplexity/geodesic split — lean on a
> recovered intrinsic damping $\gamma_{\text{geo}}$ "pinned near 0.96–0.98
> by LayerNorm regardless of the dial", and read the gap to the explicit
> $\gamma = 0.10$ as evidence of implicit position-dependent damping.
>
> **That reading is withdrawn.** The residual diagnostic was calibrated on a
> *known* geodesic — exact damped Newtonian dynamics in a bounded potential.
> At one step per layer with ω·Δt ≈ 1, the same least-squares fit returns
> $\gamma_{\text{geo}} = 0.93 / 0.82 / 0.75$ for trajectories whose true
> damping is $0.05 / 0.10 / 0.30$. The recovered value is nearly independent
> of the truth: the residual omits the reparametrisation term Jacobi
> geodesics carry in layer time, and that term lies along $v$, exactly where
> a fitted γ absorbs it. See
> [`Geodesic_Preservation_Experiment.md`](Geodesic_Preservation_Experiment.md)
> §3.2 and the calibration script it names.
>
> **What this does and does not touch.** The *motivation* for γ(h) survives
> on its other grounds — the five-channel energy budget, the curvature
> dependence of the local harmonic frequency, and the per-token degree of
> freedom a scalar dial lacks. What does not survive is any inference from
> the γ_geo gap, and any claim that γ(h) moves the trajectory toward or away
> from the conservative flow.
>
> **A second correction, to §4.3.** Damping is *tangential at every
> position*: $-\gamma(h)\dot{h}$ is parallel to the velocity, so its normal
> component is zero and it changes speed along an unchanged path, never the
> path. γ(h) is a throttle, not a steering wheel. The Fock-channel-derived
> parameterisation therefore cannot "compensate" for reverse-channel
> injection geometrically — and in fact moves the geometry the wrong way:
> the reverse-channel increment carries no $v$ while the conservative
> displacement does, so damping harder raises the channel's share of the
> step. Measured on a replayed layer step: share
> $0.915 \to 0.931 \to 0.941 \to 0.952$ for $\gamma = 0.10, 0.20, 0.30, 0.50$, with the increment
> itself constant to four decimals. Paper v6 §7a carries both corrections.

---

## Table of Contents

1. [Motivation](#1-motivation)
2. [Theoretical grounding in the Lagrangian framework](#2-theoretical-grounding-in-the-lagrangian-framework)
3. [The reinforcement field connection](#3-the-reinforcement-field-connection)
4. [Concrete parameterisations for gamma of h](#4-concrete-parameterisations-for-gamma-of-h)
5. [Interaction with the five energy channels](#5-interaction-with-the-five-energy-channels)
6. [Implementation sketch](#6-implementation-sketch)
7. [Training considerations](#7-training-considerations)
8. [Impact on the two-regime formula](#8-impact-on-the-two-regime-formula)
9. [Caveats and open questions](#9-caveats-and-open-questions)
10. [Summary and next steps](#10-summary-and-next-steps)
11. [What the October 2026 arms changed (2026-10-11)](#11-what-the-october-2026-arms-changed-2026-10-11)
12. [Per-mode damping ζᵢ(h): theory, and what the October 2026 damping arms set up (2026-10-21)](#12-per-mode-damping-ζᵢh-theory-and-what-the-october-2026-damping-arms-set-up-2026-10-21)

---

## 1. Motivation

All SemSimula models (SPLM, PARFLM, Fock-PARFLM) currently treat the
damping coefficient $\gamma$ as a **global scalar** -- a single number
shared across all layers, tokens, and hidden-state positions. This
scalar is either fixed via `fixed_gamma` or learned through a softplus
reparameterization:

$$\gamma = \text{softplus}(\gamma_{\text{raw}})$$

The empirical evidence from gamma sweeps reveals that the optimal
$\gamma$ depends strongly on the model's hidden dimension $d$, with a
qualitative regime transition between $d \le 384$ (overdamped optimal)
and $d \ge 768$ (underdamped optimal). This dimension dependence is
currently handled by the two-regime formula with different calibration
constants $\rho_{\text{lo}}$ and $\rho_{\text{hi}}$.

However, the framework's own Lagrangian (paper Section 7) **already
admits position-dependent damping**. The Rayleigh dissipation function
(equation 7.9 in the paper) is:

$$\mathcal{R}(\dot{\vec{x}}_i) = \tfrac{1}{2} \eta_i(\vec{x}_i) \lVert \dot{\vec{x}}_i \rVert^2$$

where the friction coefficient is explicitly a function of position:

$$\eta_i(\vec{x}_i) = \eta_0 (1 - H_i(\vec{x}_i))$$

with $H_i$ being the tanh damping factor. This means the theory already
distinguishes between bound-state regions (where $H_i \to 0$ and
friction is maximal) and free-particle regions (where $H_i \to 1$ and
friction vanishes). The constant $\gamma$ in the implementation is a
**simplification** of this richer structure.

The question this note explores: **can we promote $\gamma$ to
$\gamma(h)$, and if so, should the spatial dependence be connected to
the reinforcement field $\mathfrak{F}$ ?**

![Position-dependent damping landscape](figures/position_dependent_gamma_landscape.png)

**Figure 1.** Conceptual illustration of position-dependent damping in
semantic space. Near the attractor basin (potential well center), damping
is low, allowing momentum-driven oscillation and fine-grained settling.
Far from the attractor, damping is high, guiding particles efficiently
toward their bound states. The arrows indicate particle trajectories
with thickness proportional to the local damping strength.

---

## 2. Theoretical grounding in the Lagrangian framework

### 2.1 From the Rayleigh dissipation to the integrator

The full dissipation-adjusted Euler-Lagrange equation (paper eq. 7.6)
reads:

$$\frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot{\vec{x}}_i} - \frac{\partial \mathcal{L}}{\partial \vec{x}_i} + \frac{\partial \mathcal{R}}{\partial \dot{\vec{x}}_i} = 0$$

Expanding the Rayleigh term for the tanh damping model:

$$\frac{\partial \mathcal{R}}{\partial \dot{\vec{x}}_i} = \eta_i(\vec{x}_i) \dot{\vec{x}}_i$$

This gives the equation of motion:

$$m_i \ddot{h}_i = -\nabla_{h_i} V_\theta(\xi_i, h_i) + \sum_{j \neq i} F_{ij}^{\text{PARF}} + Q_i - \eta_i(h_i) \dot{h}_i$$

The current implementation **collapses** $\eta_i(h_i)$ to a global
scalar $m_i \gamma$, which is then discretised via the damped
velocity-Verlet update:

$$h_i^{(\ell+1)} = h_i^{(\ell)} + \frac{\Delta t}{1 + \gamma \Delta t} \delta_i^{(\ell)} + \frac{(\Delta t)^2}{(1 + \gamma \Delta t) m_i} f_i^{(\ell)}$$

Promoting $\gamma$ to $\gamma(h)$ makes the denominator
position-dependent:

$$h_i^{(\ell+1)} = h_i^{(\ell)} + \frac{\Delta t}{1 + \gamma(h_i^{(\ell)}) \Delta t} \delta_i^{(\ell)} + \frac{(\Delta t)^2}{(1 + \gamma(h_i^{(\ell)}) \Delta t) m_i} f_i^{(\ell)}$$

### 2.2 What changes mechanically

With constant $\gamma$, the denominator $1 + \gamma \Delta t$ is a
**fixed scalar** computed once per forward pass. With $\gamma(h)$, it
becomes a per-token, per-layer tensor that depends on the current hidden
state. This has three consequences:

1. **Different tokens at the same layer experience different damping.**
   A token deep inside an attractor basin (near its well center) could
   have lower damping than one far from any attractor.

2. **The same token experiences different damping at different layers.**
   As $h_i^{(\ell)}$ evolves layer-by-layer, $\gamma(h_i^{(\ell)})$
   changes, creating an adaptive damping schedule that responds to the
   particle's trajectory.

3. **Gradients flow through $\gamma(h)$.** If $\gamma$ is a
   differentiable function of $h$, the NTP loss can directly shape the
   damping landscape via backpropagation.

```mermaid
flowchart TD
    HiddenState["h at layer l"]
    GammaNet["Gamma network"]
    GammaVal["gamma of h"]
    Force["Force: F from grad V theta + V phi + Q"]
    Denom["Denominator: 1 + gamma dt"]
    VerletStep["Damped Verlet update"]
    NextState["h at layer l+1"]

    HiddenState --> GammaNet
    GammaNet --> GammaVal
    GammaVal --> Denom
    HiddenState --> Force
    Force --> VerletStep
    Denom --> VerletStep
    HiddenState --> VerletStep
    VerletStep --> NextState
```

**Figure 2.** Data flow for one layer step with position-dependent
damping. The hidden state $h^{(\ell)}$ feeds both the force computation
and the gamma network. The gamma network produces the per-token damping
that enters the Verlet denominator.

---

## 3. The reinforcement field connection

### 3.1 The reinforcement field in the paper

Section 6.2 of the paper defines the reinforcement field
$\mathfrak{F}$ as a **time-dependent, vector-valued force field** at
each point $(\vec{r}, t)$ in semantic space:

$$\vec{f}(\vec{r}, t) \in \mathbb{R}^L$$

This field absorbs the cumulative effect of all existing semantic
structures together with the implicit reinforcement schedule imposed by
ongoing parsing. Each newly formed structure both responds to
$\mathfrak{F}$ and modifies it through the attractive-repulsive
contributions of its constituent properties.

### 3.2 Why $\gamma(h)$ and $\mathfrak{F}$ are naturally linked

The reinforcement field encodes the **local semantic environment** at
each point in the hidden space. A position where $\mathfrak{F}$ is
strong indicates a region rich in semantic structure -- many attractors,
well-established basins, and active interactions. A position where
$\mathfrak{F}$ is weak indicates a sparse or unstructured region.

The physical intuition is that **damping should be environment-aware**:

- In a **structure-rich region** (strong $\mathfrak{F}$), the particle
  has many attractors competing for it. High damping helps it settle
  into the nearest basin rather than oscillating between multiple wells.

- In a **structure-sparse region** (weak $\mathfrak{F}$), the particle
  needs to travel far to find an attractor. Low damping preserves
  momentum, allowing efficient ballistic transport toward a distant
  basin.

This is exactly the behavior the Rayleigh dissipation function
-- with $\eta_i$ equal to $\eta_0 (1 - H_i)$ -- was designed to
produce: friction increases as the particle approaches the bound
state. But $H_i$ depends only on the distance to the **ensemble
centroid**, which is a single-body quantity. Tying $\gamma(h)$ to
$\mathfrak{F}$ makes the damping aware of the **full many-body
environment** rather than just the one-body distance to the centroid.

### 3.3 The connection through $V_\theta$

The most direct bridge between $\gamma(h)$ and the reinforcement field
is through $V_\theta$, the scalar potential. The potential landscape
defines the local curvature of the energy surface, which in turn
determines how quickly a particle should settle. This leads to the
following parameterisation proposals (detailed in Section 4).

```mermaid
flowchart LR
    RF["Reinforcement field F"]
    VTheta["Scalar potential V theta"]
    PairF["Pair forces V phi"]
    QForce["Fock reverse channel Q"]
    GammaH["Position dependent gamma"]

    RF --> VTheta
    RF --> PairF
    RF --> QForce
    VTheta -.->|"potential curvature"| GammaH
    PairF -.->|"crowding signal"| GammaH
    QForce -.->|"exchange signal"| GammaH
```

**Figure 3.** The reinforcement field $\mathfrak{F}$ manifests through
three force channels. Each channel provides a different signal for
computing position-dependent damping. The potential curvature gives a
single-body signal; the pair forces give a many-body crowding signal;
the Fock reverse channel gives a non-conservative exchange signal.

---

## 4. Concrete parameterisations for $\gamma(h)$

### 4.1 Potential-derived damping

The simplest option uses the scalar potential itself:

$$\gamma(h) = \gamma_0 \cdot g(V_\theta(h))$$

where $g: \mathbb{R} \to \mathbb{R}^+$ is a monotone link function.
The idea is that $V_\theta(h)$ is low near attractor centers (where the
particle is bound) and high far from them, so a monotone function of
$V_\theta$ directly encodes the local semantic environment.

For the Gaussian $V_\theta$, the potential value ranges from 0 at the
well center to 1 far away:

$$V_\theta(h) \propto 1 - e^{-\kappa^2 \lVert h - h_c \rVert^2}$$

A natural choice for the damping function is:

$$\gamma(h) = \gamma_{\min} + (\gamma_{\max} - \gamma_{\min}) \cdot \sigma(\beta \cdot V_\theta(h))$$

where $\sigma$ is the sigmoid function and $\beta$ controls the
sharpness of the transition. This gives low damping near attractors
and high damping far from them -- matching the physics of the Rayleigh
function.

**Advantages:**

- Zero additional parameters (if $\gamma_{\min}$, $\gamma_{\max}$,
  $\beta$ are fixed or shared).
- Analytical gradient available when V_theta is Gaussian
  (no additional autograd overhead).
- Preserves the conservative-by-construction guarantee because $\gamma$
  is computed from, but does not modify, the potential.

**Disadvantages:**

- Ties the damping landscape rigidly to the potential landscape. If the
  optimal damping map differs qualitatively from $V_\theta$, this
  parameterisation cannot express it.

### 4.2 Learned MLP damping

A small MLP maps the hidden state to a per-token scalar:

$$\gamma(h) = \gamma_{\min} + (\gamma_{\max} - \gamma_{\min}) \cdot \sigma(\text{MLP}_\phi(h))$$

where $\text{MLP}_\phi: \mathbb{R}^d \to \mathbb{R}$ is a lightweight
network (e.g. two layers with hidden dimension $d/4$).

**Advantages:**

- Maximum expressivity: the damping landscape is unconstrained by
  $V_\theta$.
- Can learn dimension-dependent and corpus-dependent damping patterns
  from data.
- Could absorb the two-regime formula entirely, eliminating the need
  for manual gamma calibration.

**Disadvantages:**

- Adds parameters and compute.
- Breaks the analytical tractability of the Jacobi metric
  (see Section 9).
- Gradient flow through $\gamma(h)$ creates a two-way coupling between
  damping and the NTP loss that may destabilise training.

### 4.3 Fock-channel-derived damping

For Fock-PARFLM specifically, the reverse channel provides a natural
"exchange pressure" signal:

$$\gamma(h) = \gamma_0 + \gamma_Q \cdot r_Q(h)$$

where $r_Q(h)$ is a normalised measure of the local reverse-channel
activity -- e.g. the ratio of the Fock exchange force magnitude to the
total force magnitude, aggregated over nearby registers. This makes
damping sensitive to the non-conservative energy injection channel.

**Advantages:**

- Directly addresses the five-channel energy balance: regions with
  strong reverse-channel injection get higher damping to compensate.
- Uses information already computed in the forward pass (zero
  additional parameters).

**Disadvantages:**

- Only applicable to Fock-PARFLM, not SPLM or PARFLM.
- The reverse-channel signal is noisy early in training (when Fock
  coupling is weak).

### 4.4 Comparison of parameterisations

| Parameterisation | Extra params | Analytical gradient | Fock-specific | Expressivity |
|:---|:---:|:---:|:---:|:---:|
| 4.1 Potential-derived | 2-3 scalars | Yes (Gaussian V theta) | No | Low |
| 4.2 Learned MLP | ~d/2 | No | No | High |
| 4.3 Fock-channel | 1 scalar | Partial | Yes | Medium |
| Hybrid 4.1 + 4.3 | 3-4 scalars | Partial | Yes | Medium-high |
| SR3-crit, built (§4.5) | none | Yes (closed form per mode) | No | Low (fixed ratio) |
| Learned ζ(h), built (§4.5) | 24,705 at d = 384 | No | No | High per token; spread over modes fixed by ωᵢ |

A **recommended starting point** for experiments is the hybrid of 4.1
and 4.3:

$$\gamma(h) = \gamma_{\min} + \Delta\gamma_V \cdot \sigma(\beta V_\theta(h)) + \gamma_Q \cdot r_Q(h)$$

This has four learnable scalars and uses only quantities already
computed in the forward pass.

### 4.5 What was implemented (2026-10-21)

None of §4.1–§4.3 has been trained. The two damping arms that did train (protocol §5.13) took a different form from all three, set by the integrator they run in: SR2's exact damped flow of V_θ's retained stiff modes (§11.2). That flow already computes, per token, each stiff mode's stiffness κᵢ and frequency ωᵢ (the square root of κᵢ over the token's mass), so the damping is set **per mode** and measured against ωᵢ.

| arm | damping rate of stiff mode i | what is learned | extra parameters |
| --- | --- | --- | --- |
| SR2 (the base) | γ₀ = 0.1 | nothing | 0 |
| SR3-crit | γ₀ + 2ωᵢ: the critical rate 2ωᵢ on top of the floor (total ratio about 1.03 on a typical token's stiffest mode) | nothing | 0 |
| learned γ(h) | γ₀ + 2ζ(h)ωᵢ | a damping ratio ζ(h) per token and layer | 24,705 |

The directions outside the retained modes keep γ₀ in both arms. The learned arm relates to the proposals above as follows.

- **It is a learned MLP, as in §4.2,** but the network outputs a *damping ratio* ζ, the damping rate measured against the mode's own frequency, not the damping rate γ itself. The stiffness spectrum, not the network, decides how the damping is spread over the modes.
- **Bounds by parameterisation, not by a sigmoid.** ζ(h) is 0.005 times the exponential of the network's output, capped at 10. The added rate is never negative, so the damping never falls below SR2's.
- **Curvature-keyed, as §4.1 intended,** but through each mode's frequency ωᵢ, not through the value of V_θ.
- **Not in the O-step.** §6.2 and §9.7 place γ(h) in BAOAB's O-step. On the retained modes the friction is integrated inside the exact damped flow of the A sub-steps instead (the O-step is undone there), so the new rate goes in the same place.

The full definition and its consequences are in §12.1.

---

## 5. Interaction with the five energy channels

The five per-layer energy channels enumerated in
[`Determining_optimal_gamma_for_Fock-PARFLM.md`](Determining_optimal_gamma_for_Fock-PARFLM.md)
are:

1. **Explicit Rayleigh friction** -- dissipates kinetic energy.
2. **LayerNorm counter-damping** -- injects energy by renormalising
   velocities.
3. **PARF pair-force stiffness** -- increases effective landscape
   curvature.
4. **Fock reverse-channel injection** -- non-conservative energy
   input.
5. **Register creation/destruction** -- non-Hamiltonian state resets.

With constant $\gamma$, channel 1 operates uniformly and the
two-regime formula compensates for the dimension-dependent interplay
of channels 2-5 by adjusting a single scalar. With $\gamma(h)$,
channel 1 becomes **spatially adaptive**, which changes the energy
balance differently in different regions of the hidden space:

```mermaid
flowchart TD
    subgraph ChannelBalance [Per layer energy balance]
        Ch1["Ch 1: Friction gamma of h"]
        Ch2["Ch 2: LayerNorm injection"]
        Ch3["Ch 3: PARF pair forces"]
        Ch4["Ch 4: Fock reverse channel"]
        Ch5["Ch 5: Register resets"]
    end

    subgraph RegionA [Near attractor basin]
        LowGamma["gamma low"]
        MomPreserved["Momentum preserved"]
        FineSettling["Fine grained settling"]
    end

    subgraph RegionB [Far from attractor]
        HighGamma["gamma high"]
        RapidDamp["Rapid damping"]
        BallisticCapture["Ballistic capture"]
    end

    Ch1 --> LowGamma
    Ch1 --> HighGamma
    LowGamma --> MomPreserved
    MomPreserved --> FineSettling
    HighGamma --> RapidDamp
    RapidDamp --> BallisticCapture
```

**Figure 4.** How position-dependent damping interacts with the five
energy channels. The friction channel (1) adapts its strength spatially,
creating distinct dynamical regimes near attractors versus far from them.

The key insight is that **position-dependent $\gamma(h)$ could unify
the two regimes** currently handled by the two-regime formula. Instead
of a global trade-off between overdamped (low $d$) and underdamped
(high $d$), the model could be overdamped in some regions and
underdamped in others -- simultaneously, within the same forward pass.

---

## 6. Implementation sketch

### 6.1 Current implementation: global scalar gamma

The current code in `model_parf.py` stores gamma as a global scalar:

```python
# From model_parf.py, lines 974-984
if cfg.fixed_gamma is not None:
    self.raw_gamma = nn.Parameter(
        torch.tensor(0.0), requires_grad=False,
    )
    self._gamma_value: Optional[float] = float(cfg.fixed_gamma)
else:
    self.raw_gamma = nn.Parameter(
        torch.tensor(_raw_from_positive(cfg.init_gamma)),
        requires_grad=cfg.learn_mgamma,
    )
    self._gamma_value = None
```

The property returns a scalar tensor:

```python
# From model_parf.py, lines 1030-1037
@property
def gamma(self) -> torch.Tensor:
    if self._gamma_value is not None:
        return torch.full(
            (), self._gamma_value,
            device=self.raw_gamma.device, dtype=self.raw_gamma.dtype,
        )
    return F.softplus(self.raw_gamma)
```

And the layer step uses it in the denominator:

```python
# From model_parf.py, lines 1225-1226
denom = 1.0 + dt * gamma
h_new = h_in + delta / denom + (dt * dt / (m_b * denom)) * f
```

### 6.2 Proposed modification: position-dependent gamma

The minimal change replaces the scalar gamma with a callable that maps
hidden states to per-token damping values.

**Step 1: Define a gamma network module.**

```python
class PositionDependentGamma(nn.Module):
    """Compute per-token damping from the hidden state."""
    def __init__(self, d_model: int, gamma_min: float = 0.01,
                 gamma_max: float = 1.0, mode: str = "potential"):
        super().__init__()
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.mode = mode

        if mode == "mlp":
            self.net = nn.Sequential(
                nn.Linear(d_model, d_model // 4),
                nn.GELU(),
                nn.Linear(d_model // 4, 1),
            )
        elif mode == "potential":
            self.beta = nn.Parameter(torch.tensor(1.0))
        elif mode == "hybrid":
            self.beta = nn.Parameter(torch.tensor(1.0))
            self.gamma_Q = nn.Parameter(torch.tensor(0.01))

    def forward(self, h: torch.Tensor,
                v_theta_val: torch.Tensor = None,
                r_Q: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            h: hidden states (B, T, d)
            v_theta_val: V_theta(h) per token (B, T)
            r_Q: normalised reverse-channel ratio (B, T)
        Returns:
            gamma: per-token damping (B, T, 1)
        """
        delta = self.gamma_max - self.gamma_min

        if self.mode == "mlp":
            logit = self.net(h)           # (B, T, 1)
            gamma = self.gamma_min + delta * torch.sigmoid(logit)

        elif self.mode == "potential":
            assert v_theta_val is not None
            v = v_theta_val.unsqueeze(-1)  # (B, T, 1)
            gamma = self.gamma_min + delta * torch.sigmoid(
                self.beta * v
            )

        elif self.mode == "hybrid":
            assert v_theta_val is not None
            v = v_theta_val.unsqueeze(-1)
            base = self.gamma_min + delta * torch.sigmoid(
                self.beta * v
            )
            if r_Q is not None:
                base = base + self.gamma_Q * r_Q.unsqueeze(-1)
            gamma = base

        return gamma
```

**Step 2: Modify `_layer_step` to accept per-token gamma.**

```python
# Modified layer step (sketch)
def _layer_step(self, h_in, h_prev, m_b, gamma_fn, dt, layer_idx):
    delta = h_in - h_prev
    # ... force computation unchanged ...

    # Compute per-token gamma from current hidden state
    v_theta_val = self.V_theta(xi_now, h_in)  # already computed
    gamma = gamma_fn(h_in, v_theta_val=v_theta_val)  # (B, T, 1)

    denom = 1.0 + dt * gamma       # (B, T, 1) -- broadcasts
    h_new = h_in + delta / denom + (dt * dt / (m_b * denom)) * f
    return h_new
```

**Step 3: Modify `_stack_forward` to pass the gamma function.**

```python
def _stack_forward(self, h0, x, return_trajectory=False):
    cfg = self.cfg
    dt = cfg.dt
    m_b = self.compute_mass(x)

    h = h0
    h_prev = h0

    for ell in range(cfg.L):
        h_new = self._layer_step(
            h, h_prev, m_b, self.gamma_network, dt, ell
        )
        h_prev = h
        h = h_new
    return h, None
```

### 6.3 Broadcasting and shape considerations

The key change is that `gamma` goes from shape `()` (scalar) to shape
`(B, T, 1)` (per-token). The denominator computation
`1.0 + dt * gamma` is already compatible with broadcasting because `dt`
is a scalar and `delta` has shape `(B, T, d)`. The division
`delta / denom` broadcasts correctly because `denom` has trailing
dimension 1.

![Position-dependent gamma architecture](figures/position_dependent_gamma_architecture.png)

**Figure 5.** Architecture diagram showing position-dependent gamma
integrated into the velocity-Verlet layer stack. Each velocity-Verlet
integrator step nests the gamma network, the three force terms
(conservative, pair, damping), the summation, and the velocity/position
updates. The state $(h^{(\ell)}, v^{(\ell)})$ passed between steps is a
plain label, not a separate functional block. Each integrator step
consumes
$(h^{(\ell)}, v^{(\ell)})$ and produces $(h^{(\ell+1)}, v^{(\ell+1)})$.

---

## 7. Training considerations

### 7.1 Gradient flow through gamma

With position-dependent $\gamma(h)$, the NTP loss gradient flows
through the damping coefficient:

$$\frac{\partial \mathcal{L}_{\text{NTP}}}{\partial \gamma_{\text{params}}} = \sum_{\ell=0}^{L-1} \frac{\partial \mathcal{L}_{\text{NTP}}}{\partial h^{(\ell+1)}} \cdot \frac{\partial h^{(\ell+1)}}{\partial \gamma(h^{(\ell)})} \cdot \frac{\partial \gamma(h^{(\ell)})}{\partial \gamma_{\text{params}}}$$

The middle term is:

$$\frac{\partial h^{(\ell+1)}}{\partial \gamma(h^{(\ell)})} = -\frac{\Delta t^2}{(1 + \gamma \Delta t)^2} \left( \delta^{(\ell)} + \frac{\Delta t}{m_i} f^{(\ell)} \right)$$

This gradient has the physically sensible sign: increasing $\gamma$
reduces the update magnitude (more damping means less movement), and the
NTP loss can push $\gamma$ up or down to optimise the trajectory.

### 7.2 Stability concerns

Two potential instabilities arise:

1. **Runaway damping:** If the NTP loss benefits from very high damping
   at certain positions, $\gamma(h)$ could saturate at $\gamma_{\max}$
   in large regions, effectively freezing those tokens. The sigmoid
   parameterisation with bounded $\gamma_{\max}$ prevents this.

2. **Gamma oscillation:** If $\gamma(h)$ changes rapidly between
   layers, the integrator may become unstable. A regulariser on the
   spatial gradient of $\gamma$ could help:

$$\mathcal{L}_{\text{smooth}} = \lambda_{\text{smooth}} \sum_{\ell} \lVert \gamma(h^{(\ell+1)}) - \gamma(h^{(\ell)}) \rVert^2$$

### 7.3 Per-group gradient clipping

The gamma network's parameters should be included in the per-group
gradient clipping scheme. Since the gamma network is small, it could
share a clip group with the mass parameters or have its own group with a
conservative clip value (e.g. `gamma_net: 0.5`).

---

## 8. Impact on the two-regime formula

### 8.1 The current two-regime formula

The current predictor for the optimal explicit $\gamma$ (from
[`Determining_optimal_gamma_for_Fock-PARFLM.md`](Determining_optimal_gamma_for_Fock-PARFLM.md),
Section 7) is:

$$\gamma^{\ast} = \frac{\bar{m}}{L \Delta t} \ln(1 / \rho_d)$$

where the retention factor $\rho_d$ depends on the dimension regime:

$$\rho_d = \begin{cases} \rho_{\text{lo}} \approx 0.06 & d \le 384 \text{ -- overdamped, heavy friction to offset LayerNorm injection} \\\\ \rho_{\text{hi}} \approx 0.565 & d \ge 768 \text{ -- underdamped, SPLM anchor} \end{cases}$$

### 8.2 How position-dependent gamma could eliminate the two regimes

The two-regime formula exists because a single scalar $\gamma$ must
balance competing energy channels whose relative strengths change with
dimension. With $\gamma(h)$, this trade-off can be resolved
**locally**:

- In high-curvature regions of $V_\theta$ (typically near
  well centers), the model can learn the "overdamped" regime locally.
- In flat regions of $V_\theta$ (typically between wells), the model can
  learn the "underdamped" regime locally.
- The dimension-dependent LayerNorm injection is compensated
  position-by-position rather than in aggregate.

If this works empirically, the two-regime formula becomes a
**diagnostic** (to verify that the learned $\gamma(h)$ averages to
roughly the predicted constant $\gamma^{\ast}$) rather than a
**prescriptive** rule.

### 8.3 Expected relationship between $\gamma(h)$ and $\gamma^{\ast}$

Under the hypothesis that position-dependent damping subsumes the
two-regime formula, the spatial average of $\gamma(h)$ should satisfy:

$$\mathbb{E}_{h \sim p_{\text{data}}}[\gamma(h)] \approx \gamma^{\ast}_{\text{two-regime}}$$

This provides a **sanity check** for the learned damping landscape.

---

## 9. Caveats and open questions

### 9.1 Jacobi metric and Riemannian geometry

Paper Section 18 constructs a Jacobi metric from the Lagrangian and
analyses hidden-state trajectories as geodesics. The Jacobi metric
depends on the total energy $E - V$, and the geodesic analysis assumes a
**fixed** conformal factor relating the Jacobi metric to the flat
Euclidean metric.

With position-dependent $\gamma(h)$, the conformal factor itself
becomes position-dependent through $\gamma$. This does not invalidate
the Jacobi metric construction, but it makes the geodesic equations more
complex. Specifically:

- The geodesic residual $R_\ell$ would need to account for the varying
  damping, making $\gamma_{\text{geo}}$ a function of position rather
  than a global fit parameter.
- The clean separation between "explicit $\gamma$" and "effective
  $\gamma_{\text{eff}}$" becomes harder to maintain.

### 9.2 Analytical tractability for BAOAB and Langevin integrators

One motivation for Gaussian $V_\theta$ is the closed-form gradient
needed by BAOAB and Langevin O-Step integrators. If $\gamma$ depends on
$V_\theta$ (parameterisation 4.1), the analytical gradient of the
denominator involves:

$$\nabla_h \frac{1}{1 + \gamma(h) \Delta t} = -\frac{\Delta t}{(1 + \gamma(h) \Delta t)^2} \nabla_h \gamma(h)$$

For the potential-derived parameterisation, $\nabla_h \gamma(h)$ is
proportional to $\nabla_h V_\theta(h)$, which is already computed
analytically. So **the analytical gradient property is preserved** for
parameterisation 4.1 with Gaussian $V_\theta$.

For the MLP parameterisation (4.2), the analytical gradient is lost, and
the integrator falls back to autograd.

### 9.3 Interaction with learned gamma

The current codebase supports `cfg.learn_mgamma = True`, which learns
$\gamma$ as a global scalar via gradient descent. With $\gamma(h)$, the
global scalar is replaced by a function, and the `learn_mgamma` flag
would control whether the gamma network's parameters are trainable.

The two modes are not mutually exclusive: one could initialise
$\gamma(h) \approx \gamma_0$ (constant) and let the network learn
deviations from the constant, with a regulariser penalising large
deviations:

$$\mathcal{L}_{\text{anchor}} = \lambda_{\text{anchor}} \lVert \gamma(h) - \gamma_0 \rVert^2$$

### 9.4 Computational cost

| Parameterisation | FLOPs per layer | Memory per layer |
|:---|:---|:---|
| Constant gamma | 0 | 0 |
| 4.1 Potential-derived | about 3 ops per token | about B × T × 1 |
| 4.2 Learned MLP | about d/2 ops per token | about B × T × d/4 activations |
| 4.3 Fock-channel | about 2 ops per token | about B × T × 1 |
| 4.1 + 4.3 Hybrid | about 5 ops per token | about B × T × 1 |

The overhead of parameterisations 4.1, 4.3, and the hybrid is negligible
compared to the attention computation (which is $O(T^2 d)$ per layer).
The MLP parameterisation adds $O(T d^2 / 4)$ per layer, which is
non-trivial at large $d$ but still much smaller than attention.

### 9.5 Interaction with training-time stability: a spatially concentrated cascade risk

Sections 9.1-9.4 above examine how $\gamma(h)$ interacts with the Jacobi
metric, the learned-gamma flag, and compute -- but not with training-time
stability, which is a separate axis developed after this note was
drafted, in
[`Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md`](Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md)
§13 and
[`training_instabilities/README.md`](training_instabilities/README.md).
Filling that gap surfaces a real tension, not just a missing
cross-reference, and it is worth recording here because it bears directly
on which parameterisation of §4 is actually safe to run.

**The three targets a damping value can serve.** With a global scalar
$\gamma_{\text{train}}$, three distinct optimisation targets compete for
the same one number: the perplexity-optimal value (dimension-dependent,
§8), the geodesic-optimal value (tracks the realized $\gamma_{\text{geo}}$
of §9.1, pinned near 0.96-0.98 by LayerNorm regardless of the dial), and
the stability-optimal value (governed by the raw, pre-LayerNorm Jacobian
of the `create_graph` force computation, $J_\ell \approx (1+\rho)I +
\beta \nabla^2_h U$, whose spectral radius the dial lowers directly as
$\gamma_{\text{train}}$ rises). These three do not in general coincide,
and they act through different computational paths -- the first two
through the realized, post-LayerNorm kinematics, the third through the
raw backward-pass Jacobian that only ever exists inside the
`create_graph` graph.

**Promoting $\gamma$ to $\gamma(h)$ promotes the cascade Jacobian too.**
$\gamma(h)$ gives the model one damping value per token rather than one
global number, which is exactly the extra degree of freedom the scalar
dial lacks for resolving the perplexity- and geodesic-optimal split (§8.2)
-- but the same promotion turns $J_\ell$ into a per-position quantity,
$J_\ell(h) \approx (1 + \rho(h))I + \beta \nabla^2_h U(h)$. The
potential-derived parameterisation of §4.1 sets the retained momentum
$\rho(h)$ at its **highest** exactly where $\nabla^2_h U(h)$ is
**largest**: at well centers, where an attractive Gaussian well's
curvature $\nabla^2 V(h_c) = w_i P_i$ peaks. The parameterisation
motivated by fine-grained settling therefore places the lowest damping
exactly where the cascade is most dangerous, concentrating stability risk
at well centers rather than diffusing it across the hidden-state
manifold. This is the opposite of what the stability-optimal target
wants: it wants damping to rise, not fall, wherever curvature is largest.

**This concentration lands on the wells that matter most for the other
question this note-family asks.** The well-gap analysis of
`Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md` §7.3 shows
the systematic order gap between first- and second-order dynamics is
detectable only at high-occupancy **head** wells, because occupancy
cancels in the systematic term but not in the noise floor. The wells most
valuable for detecting a second-order imprint and the wells most exposed
to a naive $\gamma(h)$'s stability risk are therefore the same wells.

**Reading this constructively.** Position-dependent damping is the
natural candidate lever for reaching the corner of low $\gamma_{\text{geo}}$
that §6.4 and §13 of the well-gap note show the scalar dial cannot reach
on its own -- it can lower effective damping locally without lowering it
everywhere. But it does not sidestep the coupling that note's §13.4
flags between $\gamma_{\text{geo}}$ and the cascade margin; it
**relocates** that coupling from a global statement to a per-well one,
sharpening rather than removing it. Left unaddressed, the potential-derived
parameterisation of §4.1 is arguably the *worst* choice from a stability
standpoint precisely because it is the cheapest and most naturally
motivated one.

**A falsifiable prediction.** If the hybrid parameterisation of §4.4 is
trained end to end, the learned $\gamma(h)$ should show damping **rising**
with local curvature or anharmonicity wherever cascade pressure dominates
the settling intuition that motivated §4.1 -- a sign reversal relative to
the potential-derived design. The extent of that reversal is a direct
empirical readout of how much weight training places on stability versus
fine-grained settling, well by well, and it should be logged alongside
watchdog reload frequency whenever any $\gamma(h)$ variant is actually
run (extending the experimental sequence of §10.2 with exactly this
diagnostic).

### 9.6 Could $\gamma(h)$ be used *deliberately* as a gradient-spike governor? (deferred, August 20, 2026)

> **Priority note.** This subsection records an idea raised in discussion,
> not a planned experiment. It is a natural extension of §9.5 but is
> **not on the current agenda** -- the immediate lever for the gradient
> cascade remains the already-working combination of per-group gradient
> clipping and the EMA watchdog
> (`training_instabilities/README.md`).
> It is written down here so the reasoning -- including two failure modes
> §9.5 does not cover -- is not lost.

§9.5 asks how a $\gamma(h)$ *motivated by fine-grained settling* interacts
with the cascade, and answers that the potential-derived design of §4.1
concentrates risk at well centers. The complementary question is whether
$\gamma(h)$ could be turned around and used **on purpose** to suppress the
training-time gradient spikes of
`training_instabilities/CfC_BAOAB_Propagator_and_the_Cascade.md` §26 and
`Determining_optimal_gamma_for_Fock-PARFLM.md` §12.5. The tentative answer
is *yes in principle, but not with any parameterisation §4 currently
recommends, and only after clearing two failure modes*.

**Why targeting could beat a global dial.** The cascade lives in the
`create_graph` second-order backward pass, where each layer contributes a
raw (pre-LayerNorm) Jacobian $J_\ell(h) \approx (1 + \rho(h))\,I + \beta
\nabla^2_h U(h)$ and the run diverges when the spectral radius of
$\prod_\ell J_\ell$ exceeds 1. A **global** $\gamma_{\mathrm{train}}$ can
only lower the retained-momentum term $\rho$ everywhere at once; §12.5
measured the cost of doing so on the aniso-Gaussian family (higher global
$\gamma$ raised both perplexity, $211.63$ vs $184.11$, *and* reload count,
$5$ vs $2$). $\gamma(h)$ is attractive because it could raise damping only
at the tokens/layers where $(1+\rho) + \beta \lambda_{\max}(\nabla^2_h U)$
is about to cross 1, keeping the per-layer spectral radius bounded
*pointwise* while leaving the rest of the manifold underdamped for PPL.
This is the same extra degree of freedom §8.2 invokes for the
PPL/geodesic split, now aimed at stability; conceptually it is a
differentiable, in-the-dynamics cousin of the per-group gradient clipping
the model already uses.

**Failure mode A -- the recommended sign is backwards, and the recommended
signal is the wrong channel.** For spike suppression $\gamma(h)$ must
**rise** with local curvature / force magnitude -- the sign reversal §9.5
predicts -- whereas §4.1 makes it *fall* where $\nabla^2_h U$ is largest.
Worse, in the run that actually spikes (the $d=384$ aniso-Gaussian
$\gamma=0.30$ run of §12.5) the per-group spike attributions are dominated
by the `E`, `P`, `depth_code`, `creation_gate`, and `register` groups,
with `V_theta` consistently near the *bottom* of the contributor list. A
$\gamma(h)$ keyed off $V_\theta$ (§4.1, §4.3) is therefore keyed to a
channel that carries almost none of the spike energy. A spike-suppressing
governor has to read a proxy that tracks the cascade directly -- local
force magnitude $\lVert f(h)\rVert$, retained velocity
$\lVert\delta(h)\rVert$, or an EMA of the per-token pre-clip gradient
contribution -- not the potential value.

**Failure mode B -- $\gamma(h)$ enters its own cascade Jacobian (not
covered by §9.5).** Once $\gamma$ depends on $h$, the second-order
backward pass must differentiate through it, and $J_\ell$ acquires a new
term from
$$\frac{\partial h^{(\ell+1)}}{\partial \gamma(h^{(\ell)})} \nabla_h\gamma(h^{(\ell)}) \propto -\frac{\Delta t^2}{(1+\gamma\Delta t)^2} \nabla_h\gamma(h)\otimes(\cdots).$$
For a potential-derived $\gamma$, $\nabla_h\gamma \propto \nabla_h V_\theta$,
so the term needed by `create_graph` re-injects $\nabla^2_h V_\theta$
-- the very curvature the governor is meant to tame -- back into
the backward chain; for an MLP $\gamma$ it injects the MLP's own Jacobian.
A naive $\gamma(h)$ can therefore be *self-defeating*: it smooths the
forward trajectory while adding fresh second-order structure to the
backward pass. Whether the net effect is stabilising is a genuine
empirical question, which is the main reason not to expect a free win.

**A design constraint that follows: don't leave it to NTP.** Gradient
spikes are rare tail events, so an end-to-end $\gamma(h)$ trained only on
$\mathcal{L}_{\mathrm{NTP}}$ gets almost no signal to grow damping in the
configurations that precede a cascade and is unlikely to become a spike
suppressor spontaneously. Deliberate spike suppression would need either
(a) a **prescribed** (non-learned or lightly-learned) stability governor
$\gamma(h) = \gamma_0 + \kappa \phi(\lVert f(h)\rVert \text{ or }
\lambda_{\max}(\nabla^2_h U))$ with $\phi$ monotone increasing, paired with
the §7.2 smoothness regulariser so that $\gamma$-oscillation does not
itself destabilise the integrator, or (b) an explicit auxiliary penalty on
large per-token force / gradient norm added to the loss.

**If it is ever run.** Evaluate it the way §10.3 already prescribes -- by
watchdog-reload frequency at high-occupancy head wells, not aggregate PPL
-- and benchmark it against the honest baseline of *keeping* per-group clip
plus the watchdog, which already suppresses the cascade cheaply in the
outer loop. The bet $\gamma(h)$ is making is that generating fewer spikes
inside the forward dynamics beats catching them after the fact; it only
pays off if it clears failure mode B.

### 9.7 $\gamma(h)$ under a CfC/BAOAB integrator, and the implementation roadmap

> **Priority note.** Unlike §9.6, this subsection *is* on the agenda,
> because it fixes the order in which two already-planned pieces of work
> should land. The CfC/BAOAB propagator
> (`training_instabilities/CfC_BAOAB_Propagator_and_the_Cascade.md` §24)
> is the next major implementation item; this subsection records what it
> changes for $\gamma(h)$ and why $\gamma(h)$ must come *after* it.

Everything in §9.5 and §9.6 assumed the current damped-velocity-Verlet
integrator, in which friction is baked into the force coefficients
$\rho = 1/(1+\Delta t\gamma)$ and $\beta = \Delta t^2/(m_b(1+\Delta
t\gamma))$. A BAOAB/CfC propagator changes the picture qualitatively,
and almost entirely in $\gamma(h)$'s favour.

**What changes: damping leaves the force step and becomes a standalone
operator.** BAOAB splits each layer into B-A-O-A-B
sub-steps, and *all* friction is handled by the $\mathrm{O}$-step alone,
which is the exact closed-form Ornstein-Uhlenbeck solution and contains
**no force evaluation** (§24.1 of the instabilities note). Position-dependent
damping is then implemented as one localized change to the $\mathrm{O}$-step,
$$v \leftarrow e^{-\gamma(h)\Delta t} v + \sqrt{1-e^{-2\gamma(h)\Delta t}} \sigma_{\mathrm{th}} \zeta,$$
with $\gamma(h)$ read off the position $h$ that is *frozen within that
sub-step* by the Strang splitting. This is exactly the placement the
Rayleigh dissipation function of §2 implies -- $\gamma$ is friction, and
friction belongs in the $\mathrm{O}$-step -- so the integrator finally
matches the physics instead of smearing $\gamma$ across the force
coefficients ρ and β above.

**Why it helps -- three concrete gains.**

1. **$\gamma(h)$ leaves the second-order `create_graph` chain, dissolving
   failure mode B of §9.6.** The $\mathrm{O}$-step is a scalar elementwise
   rescaling of $v$; its backward pass is ordinary first-order autograd.
   Because the CfC substitution has already replaced the $V_\theta$ force
   with a forward-mode analytical propagator (§24.2, no
   `autograd.grad(create_graph=True)`), there is no second-order cascade
   left for $\gamma(h)$ to feed into. The single biggest objection to
   $\gamma(h)$ -- that it adds fresh curvature to its own cascade Jacobian
   -- has nothing to attach to (modulo the residual $V_\phi$ chain of
   §24.3).

2. **CfC hands you the correct-sign control signal analytically, still
   first-order.** §9.6 argued a spike-suppressing $\gamma(h)$ must key off
   local curvature/force, not the potential value -- but reading
   $\lVert \nabla V\rVert$ or $\lambda_{\max}(\nabla^2 V)$ in the Verlet world drags
   a gradient into $\gamma$ and re-introduces a `create_graph` term. CfC
   removes this obstacle too: the propagator already computes the local
   harmonic frequency $\omega_k = \sqrt{2V_0\kappa_k^2}$ near each well,
   which *is* the local curvature. A curvature-keyed governor
   $\gamma(h) = \gamma_0 + \kappa \phi(\omega_k)$ is therefore available
   as an analytic byproduct of the $\mathrm{B}$-step, differentiable by
   first-order autograd -- CfC is what makes the "right" parameterization
   cheap.

3. **The $\mathrm{O}$-step is exact for any $\gamma\ge0$, so $\gamma(h)$
   can vary hard.** In explicit/implicit Verlet a large local $\gamma$ can
   push the update out of its stability region, which is why §7.2 needs a
   smoothness regulariser on $\gamma(h)$. The OU $\mathrm{O}$-step is
   unconditionally stable, so strong per-token variation never breaks the
   integrator; the §7.2 smoothness constraint weakens from a stability
   requirement to a mild regularization preference.

**The deeper change: *why* you would use $\gamma(h)$ at all.** §9.5-§9.6
and §13.5 of `Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md`
frame $\gamma(h)$'s central tension this way: the §4.1 fine-settling sign
(lowest damping at well centers) is dangerous *because* it starves damping
exactly where the `create_graph` cascade Jacobian $\beta\nabla^2_h U$ is
largest. Once CfC removes that cascade at its source, the danger
evaporates -- there is no second-order backward blow-up to punish low
damping at well centers, so the §4.1 sign becomes **safe again**. CfC
therefore does not merely help implement $\gamma(h)$; it changes its job
description:

- In the Verlet world the tempting use of $\gamma(h)$ was as a **spike
  governor** (§9.6), which forced the awkward sign reversal and the
  wrong-channel problem.
- Under BAOAB/CfC the cascade is already handled, so $\gamma(h)$ reverts
  to its **original §4.1 purpose**: a per-token knob on the realized
  $\gamma_{\mathrm{geo}}$ for fine-grained settling and for reaching the
  corner of low $\gamma_{\mathrm{geo}}$ that §13.4 of the corpus note shows
  the global dial cannot reach -- an *inference-geometry* knob decoupled
  from training stability.

This is the sense in which CfC **removes** rather than **relocates** the
§13.5 tension: it severs the forward (geodesic) Jacobian from the backward
(cascade) Jacobian so completely that $\gamma(h)$ acts on the former with
no side effect on the latter.

**The roadmap: CfC/BAOAB first, then $\gamma(h)$.** The ordering is
causal, not merely convenient:

1. **CfC/BAOAB removes the obstacle that makes $\gamma(h)$ dangerous.**
   Building $\gamma(h)$ on the current Verlet integrator adds a new
   position-dependent term to a backward pass already sitting near its
   spectral-radius margin -- tuning a stability knob that is itself a
   stability liability.
2. **CfC/BAOAB creates the correct home for $\gamma(h)$.** The standalone
   $\mathrm{O}$-step is the physically faithful site for a friction field;
   without the splitting there is nowhere clean to put it.
3. **CfC/BAOAB supplies the control signal $\gamma(h)$ needs** ($\omega_k$,
   first-order-differentiable), per gain 2 above.
4. **It de-risks attribution.** With CfC landed and a *constant* $\gamma$
   first, one verifies the propagator reproduces the second-order forward
   kinematics (geodesics intact) and kills the spikes; only then is
   $\gamma(h)$ layered on, so any change is attributable to it alone.

The nuance worth flagging: after step 1, $\gamma(h)$'s success criterion
changes. It is no longer justified by spike suppression (CfC owns that)
but by whether the geodesic/settling gains are real, evaluated by the
§10.3 reload-and-geometry diagnostics rather than by aggregate PPL.

---

## 10. Summary and next steps

### 10.1 Key findings

1. The Lagrangian framework **already admits** position-dependent
   damping through the Rayleigh dissipation function. The constant
   $\gamma$ in the implementation is a simplification.

2. The reinforcement field $\mathfrak{F}$ provides a **natural bridge**
   to position-dependent damping through the scalar potential
   $V_\theta$, pair forces $V_\phi$, and the Fock reverse channel $Q$.

3. The **potential-derived parameterisation** (Section 4.1) is the
   cheapest option that preserves analytical tractability for Gaussian
   $V_\theta$ and BAOAB/Langevin integrators.

4. Position-dependent $\gamma(h)$ could **unify the two-regime formula**
   by allowing the model to be simultaneously overdamped and underdamped
   in different regions of the hidden space.

5. The main **caveat** is the impact on the Jacobi metric and geodesic
   analysis, which assumes a fixed conformal factor.

6. **Position-dependent damping does not resolve the three-way tension
   between perplexity-, geodesic-, and stability-optimal damping -- it
   relocates it from global to local** (§9.5). The potential-derived
   parameterisation places the lowest damping exactly where the
   `create_graph` cascade Jacobian is largest (well centers), which are
   also the high-occupancy wells the well-gap analysis needs most for
   detecting a second-order imprint. Any experiment that runs a
   $\gamma(h)$ variant should log watchdog reload frequency alongside
   the learned spatial profile, not just perplexity.

7. **Using $\gamma(h)$ as a deliberate gradient-spike governor is a
   plausible but deferred idea** (§9.6, not on the current agenda). It
   could in principle raise damping pointwise only where the cascade
   Jacobian is about to cross 1, but only after (a) reversing the §4.1
   sign so damping *rises* with local curvature/force, (b) keying off the
   channels that actually carry the spike energy (`E`, `P`, `depth_code`,
   `creation_gate`, `register` -- not `V_theta`), and (c) clearing the
   self-defeating second-order term $\gamma(h)$ adds to its own cascade
   Jacobian. The current, already-working stability lever remains
   per-group gradient clipping plus the EMA watchdog.

8. **The implementation order is CfC/BAOAB first, then $\gamma(h)$**
   (§9.7). A BAOAB/CfC propagator moves damping out of the force
   coefficients into a standalone $\mathrm{O}$-step, takes $\gamma(h)$ out
   of the second-order `create_graph` chain (dissolving §9.6's failure
   mode B), and supplies the local curvature signal $\omega_k$
   analytically and first-order-differentiably. Because it removes the
   cascade at source, it also removes -- not merely relocates -- the §13.5
   tension, and reverts $\gamma(h)$ from a stability governor to its
   original §4.1 role as an inference-geometry / fine-settling knob. The
   ordering is causal: CfC removes the obstacle, creates the correct home,
   supplies the control signal, and de-risks attribution (verify a
   constant-γ CfC run first, then layer $\gamma(h)$ on top).

### 10.2 Recommended experimental sequence

```mermaid
flowchart TD
    Exp1["Experiment 1:<br>Potential derived gamma<br>on TinyStories d256"]
    Exp2["Experiment 2:<br>Hybrid gamma + fock channel<br>on TinyStories d256"]
    Exp3["Experiment 3:<br>MLP gamma<br>on TinyStories d256"]
    Eval["Compare PPL, alpha evolution,<br>spatial gamma distribution"]
    Winner["Select best parameterisation"]
    Scale["Scale to OWT d384, d768"]

    Exp1 --> Eval
    Exp2 --> Eval
    Exp3 --> Eval
    Eval --> Winner
    Winner --> Scale
```

**Figure 6.** Proposed experimental sequence. Start with TinyStories
$d = 256$ (cheap, fast iteration) and compare three parameterisations.
Scale the winner to OpenWebText.

1. **Experiment 1** (low risk): Potential-derived $\gamma(h)$ on
   TinyStories $d = 256$ with anisotropic Gaussian $V_\theta$ + Fock
   reg. Compare against the $\gamma = 0.300$ constant baseline
   (PPL = 9.04).

2. **Experiment 2** (medium risk): Hybrid potential + Fock-channel
   $\gamma(h)$ on TinyStories $d = 256$. Verify that the Fock-channel
   signal improves over pure potential-derived damping.

3. **Experiment 3** (high risk): Learned MLP $\gamma(h)$ on TinyStories
   $d = 256$. Test whether unconstrained damping landscapes yield
   further gains.

4. **Diagnostic analysis**: For the best performing variant, extract
   the learned $\gamma(h)$ landscape and compare its spatial average to
   the two-regime formula's prediction. Verify the geodesic residual
   analysis still yields a coherent $\gamma_{\text{geo}}$.

5. **Scale-up**: Apply the winning parameterisation to OWT $d = 384$
   and $d = 768$, where the two-regime transition is most pronounced.

### 10.3 Success criteria

- PPL improvement over constant $\gamma^{\ast}$ on at least one
  configuration.
- Spatial average of $\gamma(h)$ within 2x of the two-regime
  prediction (sanity check).
- No training instability (gradient spikes, alpha collapse) beyond
  what the constant-γ baseline exhibits, checked specifically at
  well centers (high-occupancy head wells), not just in aggregate --
  §9.5 predicts this is where any excess risk from $\gamma(h)$ would
  concentrate.
- Geodesic residual analysis remains interpretable (even if the
  interpretation changes).
- Report whether the learned $\gamma(h)$ preserves or reverses the sign
  of the potential-derived design (§9.5's falsifiable prediction), as a
  direct readout of whether stability pressure dominates the
  fine-settling intuition that motivated Section 4.1.

---

## 11. What the October 2026 arms changed (2026-10-11)

Nothing here trained a position-dependent $\gamma$. The arms were SR2 (the exact damped flow of V_θ's stiff modes, protocol §5.19), PM1 and PM1-cap (the Poisson-mode wells, §5.15) and PMX (the wells integrated exactly, §5.15), all at constant $\gamma = 0.1$. Three of their results bear on this note.

### 11.1 Refinement readiness did not need damping

The note's §9.7 and the SR series expected mode-resolved or state-dependent damping to be part of making the layer step a sample of a flow. It was not.

- SR2 keeps $\gamma = 0.1$ constant and integrates the damping exactly on the stiff subspace. Its stiff modes **stiffened** once the split integrator's phase error was gone: $\omega\Delta t$ rose from 4.3 (F3.1) to 8.9 at layer 0 ([Cell 6b-13](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-13)), so the damping ratio of the stiffest modes is

$$
\zeta = \frac{\gamma}{2\omega} = \frac{0.1 \cdot \Delta t}{2 \cdot \omega\Delta t} \approx \frac{0.4}{17.9} \approx 0.02,
$$

  badly underdamped, with about 1.4 rotations per layer step.
- Under the [per-layer flow](depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) (context, stiffness and projection fixed per layer) SR2's refinement **converges** anyway: [FLOW-R](depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md), pre-registered and replicated on fresh batches, pen(8) 0.103, pen(12) 0.104, pen(16) 0.104 nats. The residual failure of F3.1 was integrator error, not under-damping.
- So the rationale that SR3 (constant damping ratio $\zeta = 1$ across modes) inherited from the refinement question is gone. What constant-ratio damping still targets is settling, property (S), and the energy readings.

### 11.2 The wells are where damping matters, and PMX built the tool

The momentum dependence of the trained step sits in the layer-1 memory wells, and nowhere else:

| arm | [Gate 1](Refinement_Experiments_and_Variable_Step_Training.md#n-gates) of [Cell 6b-7](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7) (incoming velocity reset) |
|---|---:|
| SR2 | +3.9% |
| F3.1 | +34% |
| PM1 | +10,600% (+11,737% at layer 1 alone, +0.3% with the wells off) |
| PMX, step 8,000 | +30,600% |

The trained step balances the velocity a token carries into layer 1 against the pull of deep, attractive wells; break the balance and the model collapses. Exact integration of the wells (PMX) fixed their refinement blow-up (Gate 3 at four steps: 5.12 nats for PM1, 0.76 for PMX at step 8,000) but not this dependence, because it changes how the wells are integrated, not how much the model leans on carried momentum.

This is the configuration the note's §4.1 and §9.5 argued about from the other side. §4.1's fine-settling sign asked for the **lowest** damping at well centres, so that a token settles to the bottom; §9.5 worried that this starves damping where the training-time cascade is largest; §9.7 concluded that CfC makes the low-damping sign safe again because it removes the cascade. The new data add a third consideration that none of them had: at inference, low damping in deep wells produces a **momentum lock**, a step that is robust only at its trained velocity. That is a cost in robustness, not in training stability, and it argues for the opposite sign, critical damping where the wells are deep.

PMX makes the test cheap, in exactly the way §9.7 anticipated for V_θ:

- the exact propagator holds an orthonormal basis of the combined operator, V_θ's retained stiff modes plus the wells' quadratic $\alpha I - W$, in `indefinite_lowrank_modes_chol`, including the wells' negative-curvature radial direction;
- `lowrank_iso_damped_substep` integrates the damped flow exactly on all of $\mathbb{R}^d$ with a scalar $\gamma$; replacing it by a per-mode rate,

$$
\gamma_i = \gamma_0 + 2 \zeta \omega_i \quad \text{on the modes with } \omega_i^2 \gt 0, \qquad \gamma_i = \gamma_0 \quad \text{on the rest}, \qquad \zeta = 1,
$$

  is the book's mode-resolved friction (§7a, "Friction resolved by mode") at no extra eigensolve;
- the result is a state-dependent damping, set by the local curvature of V_θ **and** of the wells, with no hand-designed $\gamma(h)$ and no gradient through $\gamma$, and it is exactly integrated. It is the first form of position-dependent damping in the programme that costs nothing to add.

That is SR3 on PMX. Its pre-registration waits for CX3, PMX's per-layer-flow test: if PMX already converges, SR3-on-PMX targets Gate 1 and (S); if it does not, SR3-on-PMX is also a candidate fix for (R). Either way the falsifiable prediction is the one §10.3 asked for in another form: critical damping in the wells lowers Gate 1 by an order of magnitude at a perplexity cost under 1%; if perplexity falls with it, the memory needs its underdamped wells, and the §4.1 sign wins on the data.

### 11.3 LayerNorm is a constraint, not the damping

The clustering note ([`Two_Clustering_Mechanisms_Saturation_and_Synchronization.md`](Two_Clustering_Mechanisms_Saturation_and_Synchronization.md), §1) settled a question this note left implicit. In the attention literature LayerNorm is modelled as the tangential projection onto the sphere, a holonomic constraint that removes the radial mode; constraint forces do no work. In our step the projection acts once per layer on the position while the velocity passes through, and the FLOW results showed the trained model samples that once-per-layer version, not a per-substep one. Whatever $\gamma(h)$ is meant to supply, it is not what LayerNorm supplies; the two levers are independent, and §2's accounting of dissipation should not count the projection as friction.

### 11.4 What this does to the roadmap of §10

- **Order.** SR3-on-PMX, the curvature-keyed and exactly integrated damping of §11.2, comes before any learned or potential-derived $\gamma(h)$ of §4: it tests the sign question of §4.1 against §11.2 with no new parameters and no stability risk.
- **Corpus.** The §10.2 sequence started on TinyStories; the momentum lock is an OpenWebText, L = 2, Poisson-well phenomenon, so the test runs there, on the PMX checkpoint's configuration.
- **Measurements to add** to any $\gamma(h)$ arm: [Gate 1](Refinement_Experiments_and_Variable_Step_Training.md#n-gates) of [Cell 6b-7](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7) and the per-layer-flow convergence ([FLOW-R](depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md)'s criterion), beside perplexity and the settling check. The success criteria of §10.3 did not include robustness off the trained velocity; they should.
- **The FO link of §10's last item** has a preview now: Gate 1 is the FO-a switch applied at inference, and the FO 2×2's second-order anchor has been moved to SR2 for that reason (checklist, FO series, 2026-10-11).

## 12. Per-mode damping ζᵢ(h): theory, and what the October 2026 damping arms set up (2026-10-21)

Three arms on SR2's base, trained between 2026-10-19 and 2026-10-21, moved its damping toward the overdamped end: FO-b (the gradient flow, no velocity in any direction, with a fixed mobility in place of a damping), SR3-crit (critical damping of every stiff mode) and a learned per-token damping ratio ζ(h) on the stiff modes. This section sets out the theory of the next step, a damping ratio per stiff mode, ζᵢ(h), together with the two controls that decide how its result reads (an inference-time damping dial and a constant-ζ control), and how position-dependent damping carries over to the Fock mechanism and the Poisson-mode wells. The experiments are D1–D7 of the checklist; the scored results are in the protocol, §5.13.

### 12.1 From a scalar to a damping tensor

The layer's stiff part is a frozen quadratic with orthonormal modes uᵢ (columns of U) and stiffnesses κᵢ, the eigenpairs SR2's exact flow already computes. Along mode i the position coordinate is zᵢ, the projection of the offset from the well onto uᵢ, and the mode's natural frequency is ωᵢ, the square root of κᵢ divided by the token's mass. Every damping considered here acts mode by mode:

$$
\ddot{z}_i + \gamma_i \dot{z}_i + \omega_i^2 z_i = a_i ,
$$

where aᵢ is the mode's share of the remaining force. The arms differ only in how the damping rate γᵢ is set:

| arm | damping rate of stiff mode i | what sets the damping ratio |
| --- | --- | --- |
| SR2 | γ₀ = 0.1, the same for every mode | nothing: one constant |
| SR3-crit | γ₀ + 2ωᵢ | fixed at critical, ζ = 1 |
| learned γ(h) | γ₀ + 2ζ(h)ωᵢ | one learned ratio per token and layer |
| **per-mode, ζᵢ(h)** | **γ₀ + 2ζᵢ(h)ωᵢ** | **one learned ratio per token, layer and mode** |

The *damping ratio* ζ is the damping rate measured against the mode's own frequency: below 1 the mode oscillates as it settles, at 1 it settles as fast as it can without overshooting, above 1 it creeps. The *total* ratio of a mode includes γ₀'s contribution: it is ζᵢ plus γ₀ divided by twice ωᵢ, which for the stiffest mode of a typical token in SR2 (ω·Δt about 7.6, Δt = 4; the median over tokens of the stiffest mode, which is what the resonance monitor reports) is about 0.026. The rest of the spectrum is much softer: in the learned arm a token's median retained mode at layer 0 sits at ω·Δt ≈ 1.1, and at layer 1 more than half of the 16 retained modes have zero stiffness (protocol §5.13, D1).

**How the learned arm computes ζ(h).** It is a learned MLP in the sense of §4.2, with four differences from that proposal (§4.5).

- **The network.** One small network, the *damping head*, maps the token's state at the start of the layer step, h (d = 384 numbers), to one number: a linear map to 64 hidden units, a GELU nonlinearity, and a linear map to a single output s(h), 24,705 parameters in all. The ratio is $\zeta(h) = \zeta_0 e^{s(h)}$ with $\zeta_0 = 0.005$, and s is capped so that ζ never exceeds 10. The head's last layer starts at zero, so at initialisation ζ = 0.005 for every token: the arm starts as SR3's form at a ratio of 0.005, a total ratio of about 0.03 against SR2's 0.026. Its parameters have their own gradient-clipping group (norm 0.3).
- **One head for both layers.** The same head is applied at layer 0 and at layer 1. The two layers' ratios differ (settled medians 0.56 at layer 0, 0.36 at layer 1) only because their input states differ, not because each layer has its own head.
- **Frozen over the step.** ζ is computed once, from the step's input, and held fixed through both half-steps, as the retained modes U and stiffnesses κᵢ are. Within a step each mode is therefore a damped oscillator with constant coefficients, integrated exactly, which is what makes the layer map of §12.2 exact for the trained arm.
- **What ωᵢ is in the damping.** ωᵢ is the square root of κᵢ over the token's mass, with the mass's gradient stopped in this term (the damping head does not train the mass). A retained mode with negative stiffness, an unstable direction, has no frequency: ωᵢ is set to 0 there, and the mode keeps γ₀ alone.

SR3-crit is the same computation with no head and ζ fixed at 1.

Written for the whole hidden state, these dampings are one object, a Rayleigh dissipation function whose friction is a symmetric, non-negative tensor:

$$
\mathcal{R}(h, \dot{h}) = \tfrac{1}{2} \dot{h}^{\top} \Gamma(h) \dot{h},
\qquad
\Gamma(h) = \sum_i \gamma_i(h) u_i u_i^{\top} + \gamma_0 P_{\perp},
$$

with the friction force equal to minus Γ(h) times the velocity, and P⊥ the projector onto the complement of the retained modes. Γ is symmetric and non-negative, so it only removes energy; the conservative force is untouched. SR2's Γ is a multiple of the identity. Every other arm's Γ is not, because γᵢ depends on the mode.

### 12.2 What a damped mode does in one layer step

Over one layer step of length Δt the mode's state (zᵢ, its velocity) is mapped linearly (for the forced part, the same map shifted by the response to aᵢ). Two numbers describe the map completely:

- its **determinant**, the factor by which it scales area in the mode's phase plane, which is exactly e raised to minus γᵢΔt. It is the share of the distinctions between tokens, along that mode, that survives the step: area lost is distinctions merged;
- its **eigenvalues**, which for total ratio below 1 are a complex pair of modulus e to the minus ζωΔt and argument ±ωΔt times the square root of 1 − ζ². The modulus is the **amplitude kept**, the argument the **angle turned**.

![One stiff mode's phase-space cloud through one layer step, for five damping ratios](figures/per_mode_damping/pmd_phase_space.png)

*Five hundred states of one stiff mode (ω·Δt = 6) through one layer step. At SR2's damping the cloud rotates and keeps most of its area; at ζ = 0.3 it rotates and shrinks; at 0.6 and above it collapses toward the well; at ζ = 3 it is squeezed onto a line, the slow overdamped direction. The area factor and the angle turned are printed in each panel.*

<img src="figures/per_mode_damping/pmd_eigen_locus.png" alt="Eigenvalues of one mode's layer map as damping grows, for three stiffnesses" width="520">

*The two eigenvalues of one mode's layer map as ζ grows from 0 to 3, for three stiffnesses. On the unit circle the map is a pure rotation; inside it a decaying rotation; once the pair meets the real axis (ζ = 1, critical) it is a contraction with no rotation at all. The three markers are SR2 (ζ ≈ 0.03), the learned arm's layer 0 (ζ ≈ 0.6) and SR3-crit (ζ = 1).*

This is the measured order of the damping arms read off one picture. SR2's stiff modes sit near the unit circle: rotations that keep the distinctions. SR3-crit's sit on the real axis: contractions that merge them, like the gradient flow's. SR3-crit settled 8.5% behind SR2 and FO-b 4.9% behind, so on OpenWebText the rotation is what the second-order model gains from (protocol §5.13, SR3-crit block).

![Amplitude kept and angle turned per layer step, by stiffness and damping ratio](figures/per_mode_damping/pmd_retention_turn.png)

*A. The amplitude a mode keeps over one layer step against its stiffness, for five damping ratios (γ₀ included). B. The angle it turns against the damping ratio, for four stiffnesses. Damping does two things at once: it erases (panel A) and it slows the turn (panel B), and the stiffer the mode the faster both happen.*

### 12.3 The coupling in today's arms: a shared ratio erases the stiff modes first

In SR3-crit and in the learned γ(h) the damping rate of mode i is γ₀ plus 2ζωᵢ with **one** ζ for all modes of a token. The amplitude kept, e to the minus ζωᵢΔt, then falls exponentially with the mode's stiffness. The learned arm settled at ζ = 0.56 at layer 0, and its wells are as stiff as SR2's (ω·Δt about 7.9): at that stiffness a mode keeps about 1% of its amplitude through a layer step, while a soft mode at ω·Δt = 1 keeps about 45% (its total ratio is 0.8, γ₀ adding 0.2 at that frequency). A shared ratio cannot keep a stiff mode ringing while damping a soft one; it ties how much a mode is erased to how stiff it is.

![A shared ratio erases the stiff modes first; three per-mode alternatives](figures/per_mode_damping/pmd_coupling.png)

*Sixteen retained modes from ω·Δt = 12 (rank 1, the stiffest) to 0.5 (rank 16). Black: one ratio, ζ = 0.6, for every mode, as in the learned arm; the stiffest modes keep less than 0.1% of their amplitude. Coloured: three hypotheses for what a per-mode damping would learn (§12.5).*

A per-mode ratio removes the tie: each mode gets its own place on the locus of §12.2.

### 12.4 Damping that steers

The correction of 2026-09-27 at the head of this note says that damping is tangential at every position: the friction force is parallel to the velocity, so it adds no force across the velocity and changes the path only indirectly, through the speed at which the potential's own transverse force bends it (paper v6 §8.6). Even that weaker limit holds for **scalar** damping only. A damping tensor that is not a multiple of the identity produces a friction force that is **not** parallel to the velocity, so it bends the path:

$$
-\Gamma(h) \dot{h} \parallel \dot{h} \quad \text{for every velocity} \iff \Gamma(h) = \gamma(h) I .
$$

![Scalar damping is a throttle; a damping tensor steers](figures/per_mode_damping/pmd_steering.png)

*A. The same start in the same two-mode potential, damped by a scalar (blue) and by a tensor that damps the stiff mode ten times harder (red): the paths differ, not only the speeds. B. For one velocity, the scalar friction force points straight back along it; the tensor's does not.*

Two consequences. First, the 2026-09-27 correction needs a scope: SR3-crit and the learned γ(h) already have a mode-dependent Γ (through ωᵢ), so they already steer, along a direction fixed by the stiffness spectrum. Second, a per-mode ζᵢ(h) makes the steering direction learnable: the model can choose, token by token, which directions to slow and so which way the path bends, while the dissipation stays non-negative and the conservative force stays exactly as it was. Damping becomes a control channel, not only a throttle.

### 12.5 Three hypotheses for what ζᵢ(h) will learn, and how the run reads them

Each hypothesis is a different answer to "which modes carry the distinctions the readout needs".

| hypothesis | what ζᵢ(h) does | what it would mean | how D5 reads it |
| --- | --- | --- | --- |
| **H1 carriers** | a few modes keep a small ratio (they ring), the rest are damped hard | the distinctions live in a few stiff directions; the rest is noise to be removed | ζᵢ bimodal across mode rank, the low group stable across tokens |
| **H2 equal retention** | ζᵢ falls with stiffness so that the damping rate γᵢ is about the same for every mode | SR2's choice of one damping *rate* was right in form and too small in value; the per-token arm's coupling was the problem | γᵢ = γ₀ + 2ζᵢωᵢ nearly constant across rank |
| **H3 phase code** | ζᵢ is set so that each mode's angle turned lands on chosen values | the rotation angle itself is the computation: damping tunes the phase each mode delivers to the next layer | the turn ωᵢΔt times the square root of 1 − ζᵢ² clusters, modulo 2π, by mode and token type |

The readings that score them, all from the trained head on fixed weights: ζᵢ by mode rank and layer; the implied γᵢ, amplitude kept and angle turned; and their dependence on token frequency, position and the local anharmonic fraction ε (D1, done for the per-token arm first). The perplexity comparison is against the per-token arm and the constant-ζ control (§12.7).

### 12.6 The damping dial at inference (D3)

Take a trained damping arm and, without retraining, replace its ζ(h) by c·ζ(h) for a dial c from about 0.1 to 10, then measure perplexity. c below 1 moves the model toward SR2's light damping; c above 1 toward critical.

- **What it measures.** How sharp the optimum the model found is, and in which direction the trained wells are more fragile. The wells were shaped together with the damping they were trained under, so the curve has its minimum near c = 1 by construction; its width and asymmetry are the information.
- **What to expect.** The arms so far suggest the curve is steeper toward critical than toward light damping: on OpenWebText critical damping cost 8.5% when trained in, and SR2's light damping is the best measured. A curve that is broad on the light side would mean the learned arm's extra damping (ζ 0.36–0.56) buys little; a sharp one, that it is finely tuned. The learned arm settled 1.7% behind SR2, so the dial also asks whether the trained head is past its own optimum: if scaling ζ down (c below 1) on its fixed weights lowers perplexity, the head added more damping than its own wells need.
- **What it cannot measure.** Like [Gate 1](Refinement_Experiments_and_Variable_Step_Training.md#n-gates), it is reliance, not need: fixed weights tell how a model trained one way reacts to another damping, not what a model trained at that damping would reach. The constant-ζ control (D4) and SR3-crit are the trained counterparts.
- **For the per-mode arm,** the dial generalises to one dial per band of mode ranks (stiffest four, middle, softest), which reads directly which modes' damping the model depends on.

![The damping dial and the constant-ζ decomposition, illustrated](figures/per_mode_damping/pmd_dial_and_control.png)

*A. Two illustrative shapes of the dial curve: a sharp optimum (the trained wells tolerate little change of damping) and a broad one. Not measured; D3 measures it. B. The decomposition D4 makes possible: SR2 (58.32) and the learned ζ(h) (59.29) are recorded; the constant-ζ̄ arm between them is to be measured. From SR2 to ζ̄ is the cost or value of the damping level, from ζ̄ to ζ(h) that of position dependence.*

### 12.7 The constant-ζ control (D4)

The learned arm differs from SR2 in two ways at once: its damping **level** is higher (settled median added ratio ζ 0.56 at layer 0 and 0.36 at layer 1, total ratios of about 0.59 and 0.39 on a typical token's stiffest mode, against SR2's total 0.026) and its damping **varies** with the token. One run separates them: SR3's per-mode form at a **fixed** ratio ζ̄ equal to the learned arm's settled ratio (about 0.46, the mean of the two layers' settled medians; fixed and pre-registered before the run), with no head. The learned arm settled 1.7% behind SR2, so the decomposition now reads a cost: of the 0.97 perplexity points, how much is the level and how much the variation. An arm without a head also starts from SR2's exact initial weights, which the learned arm did not (protocol §5.13, pairing caveat).

$$
\Delta_{\text{level}} = \mathrm{PPL}(\bar{\zeta}) - \mathrm{PPL}(\text{SR2}),
\qquad
\Delta_{\text{position}} = \mathrm{PPL}(\zeta(h)) - \mathrm{PPL}(\bar{\zeta}).
$$

- If Δ_position is within the seed spread, **position dependence adds nothing**; the learned arm's value is all in the level, and a constant ratio of about 0.46 reproduces it without a head.
- If Δ_position is clearly negative, the per-token variation earns its keep, and the per-mode arm's question (does per-*mode* variation earn more?) is the natural next one.
- A **per-layer** constant (0.56 at layer 0, 0.36 at layer 1, the learned medians) is a cheaper intermediate, if the single constant falls short.
- The learned arm's distribution of ζ across tokens bounds what Δ_position can be: if it is narrow (most tokens near the median), a constant reproduces it closely and Δ_position will be small. The ζ distribution (p10, p90) in the learned arm's eval records says this before D4 runs.

### 12.8 Position-dependent damping in the Fock mechanism

The Fock arms add, to the conservative step, a register bank that persists across layers and a reverse channel that injects it into the tokens at every layer, plus, in G3′ and XRB-F, an exchange field built from other tokens' states. Three points govern how damping enters there.

1. **Damping acts on the velocity, whatever produced it.** The reverse channel's increment carries no velocity of its own, while the conservative displacement does, so damping harder raises the channel's share of the step (the 2026-09-27 correction). Per-mode damping keeps that property mode by mode: it slows the conservative motion in the directions it damps and leaves the injected increment alone, so it changes the balance between the two per direction.
2. **The head can read the register state.** In the Fock arms the natural input to ζ(h) or ζᵢ(h) is the layer input together with the register occupancy, so the model can damp where memory is being written or read (the Fock-channel-derived parameterisation of §4.3, read now as a choice of where to damp, not as a geometric compensation, which damping cannot provide). This is GH4's bimodal prediction: inertia kept where the register path acts.
3. **The base matters.** The damping arms are built on SR2's exact damped flow. G3′ and XRB-F use the split integrator of F3.1, which has no per-mode damping coefficients to set; a Fock damping arm therefore needs a Fock arm on the SR2 integrator first (an SR2-based G3′, itself a new second-order baseline), or the head must be built for the split step. This is why D6 chooses its base after D5.

### 12.9 Position-dependent damping at the Poisson-mode wells

PMX integrates, exactly and with damping, the frozen spring made of V_θ's retained modes and the wells' quadratic at the step's start: an isotropic curvature α per token on all of the space, plus the top wells' rank-one terms, of either sign. Today the damping in that flow is one scalar on every direction.

- **The wells are where damping decides something discrete: capture.** A token approaching a memory well either passes through it or is captured, and which depends on the energy it loses near the well. Damping sets the capture threshold: the lighter the damping near the well, the smaller the incoming velocity at which a token passes.

![Damping sets whether a memory well captures a token](figures/per_mode_damping/pmd_well_capture_damping.png)

*A. A token approaching a memory well of depth 2 from x = −3, for four dampings near the well: with light damping it passes beyond a modest incoming velocity, with heavy damping it is captured at every velocity tested. B. The smallest incoming velocity that passes through, against the damping near the well: damping is the capture dial. Exact simulation of the damped equation in a Gaussian well.*

- **A position-dependent damping at the wells is a memory-capture policy.** With ζ(h) or ζᵢ(h) in the wells' flow, the model can capture tokens at the wells it should bind to and let tokens pass the wells it should not, token by token. This is the capture mechanism of the future note (§7) with a learnable control, and the most direct mechanistic test of whether the wells need second-order dynamics: a model that damps every well heavily has chosen capture everywhere, which a gradient flow already provides; a model that keeps light damping at some wells is using inertia to pass them.
- **Implementation.** The per-mode rate goes into `lowrank_iso_damped_substep`, which computes its coefficients mode by mode already, with stiffness κᵢ + α in the span of the retained modes and α on the complement. `damped_mode_coefficients` accepts a damping per mode. Two details need care: the wells' **negative** stiffnesses (an unstable direction has no oscillation, so its damping ratio is defined with the magnitude of its stiffness), and the complement's isotropic spring α, which keeps the scalar damping unless the head is given a separate output for it. The head's guard excludes PMX today, for these reasons.

### 12.10 What the per-mode run will measure

- **The design.** The head outputs one ratio per retained mode, ζᵢ(h), indexed by the mode's stiffness rank (the eigensolve returns the modes in descending stiffness, so rank 1 is the stiffest mode for every token), with the per-token arm's log parameterisation, start (0.005, near SR2) and cap (10) of §12.1. At initialisation it equals SR3 at the fixed ratio 0.005, which the verification checks bit for bit, as for the per-token arm.
- **The readings.** ζᵢ by rank and layer, with their spread over tokens; the implied γᵢ, amplitude kept and angle turned, scoring H1–H3 (§12.5); the dial per rank band (§12.6); perplexity against SR2, the per-token arm and the constant-ζ control (§12.7); [Cell 6b-7](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s gates, 6b-13's stiffness and the [per-layer flow](depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow), as for every damping arm.
- **The calls** are registered in the protocol before the run, once the per-token arm and D4 are scored, since both set what a per-mode gain over them would mean.

![Recorded: perplexity along the damping axis, and the learned ζ(h) through training](figures/per_mode_damping/pmd_damping_axis.png)

*A. Settled perplexity on OpenWebText against the damping ratio of the stiff modes: SR2 (light damping) best, SR3-crit (critical) worst, FO-b (the overdamped end) between; FO-b's place on this axis is approximate, since it removes the velocity in every direction, not only on the stiff modes; the green bar is the learned arm, settled at 59.29, across its two layers' median total ratios (0.39 to 0.59). The axis keeps its order: the more the stiff modes are damped, the worse the settled perplexity. B. The learned arm's median added ζ at layer 0 and layer 1 through training, read from its progress lines: both start at SR2's damping, layer 0 climbs first, to 0.56, layer 1 later, to 0.36, both well below critical. C. The learned arm against SR2, step by step: ahead by up to 4.7% in the stable phase, level early in the decay, 1.7% behind at the end. The two runs share their data order but not their initial weights (protocol §5.13), so the early lead is not attributed to the head.*

---

**End of note.** This document will be updated with experimental results
as they become available.
