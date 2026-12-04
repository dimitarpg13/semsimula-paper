# 6. Inside the Layer Step

**What this file is.** The token dynamics of one layer step of SR2-NP-L8, `_layer_step_langevin` and `_layer_step_langevin_core` in [`model_parf_multixi.py`](../../../notebooks/conservative_arch/parf/model_parf_multixi.py) (lines 1896 and 1985), with the equations each part integrates, the shapes, and what PyTorch does. The mode solve, the curvature factor, the oscillator coefficients and the exact substep are taken apart line by line in [eigensolves_optimization/03](../../productization/eigensolves_optimization/03_The_Mode_Solve_in_the_Layer_Step.md); here they are placed in the step and summarised.

**Sizes.** Per window: $T = 512$ tokens of width $d = 384$; five context channels; $K = 8$ wells of rank $r = 4$ in one joint bank, so a curvature factor of $P = 32$ columns, of which 16 modes are kept (`LOWRANK_MAX_MODES`); step $\Delta t = 1$, half step $\tau = 1/2$, friction $\gamma = 0.1$. A micro-batch is 16 windows, 8,192 tokens.

## 6.1 What the step integrates

**The potential.** The context potential is a mixture of anisotropic Gaussian wells whose parameters are generated, per token and per layer, from the token's context ([`model_aniso_gaussian_vtheta.py`](../../../notebooks/conservative_arch/parf/model_aniso_gaussian_vtheta.py), line 80):

$$
V_{\theta}(h) = -\sum_{k=1}^{K} g_k(h), \qquad g_k(h) = w_k \exp\left( -\tfrac{1}{2} q_k(h) \right), \qquad q_k(h) = (h - \mu_k)^{\top} \mathrm{diag}(a_k) (h - \mu_k) + \lVert B_k^{\top} (h - \mu_k) \rVert^{2},
$$

with centre $\mu_k$, diagonal precision $a_k$, low-rank factor $B_k \in \mathbb{R}^{d \times r}$ and weight $w_k$. Its force is, in closed form,

$$
f_{\theta}(h) = -\nabla V_{\theta}(h) = -\sum_{k} g_k(h) \left( a_k \odot (h - \mu_k) + B_k B_k^{\top} (h - \mu_k) \right).
$$

SR2-NP-L8 has no pair potential (`PAIR_POTENTIAL = 'none'`), no reverse channel and no Poisson-mode wells, so $f_{\theta}$ is the whole force on a token.

**The dynamics.** Each layer step advances the token state $h$ and its velocity $v$ over $\Delta t$ under

$$
\ddot{h} + \gamma \dot{h} = f_{\theta}(h) / m,
$$

a damped Newtonian motion with the token's mass $m$ ([file 5](05_The_Stack_Walk.md), §5.1), the context and the wells' parameters held fixed for the step.

**The split.** At the step's start $h_0$, the curvature of the wells' low-rank part is factored as $L = G G^{\top}$ with $G \in \mathbb{R}^{d \times 32}$, and its 16 stiffest modes, the columns of $U$ with stiffnesses $\kappa_i$, are found by the mode solve. The force splits into the frozen low-rank part on those modes, which an exact flow integrates, and a remainder, which one explicit kick integrates:

$$
f_L(h) = s_L - L h, \qquad f_{\mathrm{kick}}(h) = f_{\theta}(h) - U U^{\top} f_L(h).
$$

The two sum to $f_{\theta}$ wherever they are evaluated, so the split changes how the force is integrated, not which force.

**The scheme** (A–B–O–A, palindromic, one evaluation of $f_{\theta}$ per step), with $\Phi_{\tau}$ the exact flow over $\tau$ of $\ddot{z} + \gamma \dot{z} + (\kappa_i / m) z = (u_i^{\top} f_L) / m$ on each mode and a free drift $\dot{h} = v$ off the modes:

$$
\begin{aligned} (h_{1/2}, v') &= \Phi_{\tau}(h_0, v_0), \cr v'' &= v' + \frac{\Delta t}{m} f_{\mathrm{kick}}(h_{1/2}), \cr v''' &= U U^{\top} v'' + e^{-\gamma \Delta t} (I - U U^{\top}) v'', \cr (h_1, v_1) &= \Phi_{\tau}(h_{1/2}, v'''), \end{aligned}
$$

then the LayerNorm projection of $h_1$ and the encoding of $v_1$ into $h_{\mathrm{prev,out}}$. Friction on the modes is inside $\Phi_{\tau}$ (SR2's `LOWRANK_DAMPED_FLOW = True`), so the O-step applies it only off the modes.

## 6.2 The code

```mermaid
flowchart TD
    IN["h, h_prev (16, 512, 384), m (16, 512, 1)"] --> XI["xi_module(h): five context channels<br/>xis (16, 512, 5, 384)"]
    XI --> WG["V_theta.context_components(xis)<br/>mu, a, w, B per token and well"]
    WG --> CORE["_layer_step_langevin_core"]
    CORE --> V["v = (h - h_prev) / dt"]
    CORE --> HT["harmonic_terms_lowrank: G (8192, 384, 32), G mu"]
    HT --> MS["lowrank_modes(G), detached<br/>U (8192, 384, 16), kappa (8192, 16)"]
    MS --> A1["A: lowrank_damped_substep, tau = 0.5<br/>coefficients in float64"]
    V --> A1
    A1 --> B["B: _layer_forces(h_mid), closed-form V_theta force<br/>minus U U^T f_L(h_mid), then v += dt/m f_kick"]
    B --> O["O: ou_step, v *= exp(-gamma dt)<br/>then undone on span(U)"]
    O --> A2["A: lowrank_damped_substep from h_mid"]
    A2 --> LN["F.layer_norm(h_new), h_prev_out = h_new - dt v_new"]
```

Condensed to the path SR2-NP-L8 takes:

```python
# _layer_step_langevin
xi_input = h                                          # XI_GRAD_PATH = 'live': not detached
xis = self.xi_module(xi_input)                        # (B, T, 5, d)
vtheta_comps = self.V_theta.context_components(xis)   # the wells, built once for the whole step
# _layer_step_langevin_core
half = 0.5 * dt
h_in = h if h.requires_grad else h.requires_grad_(True)
v = decode_velocity(h_in, h_prev, dt)                 # (h - h_prev) / dt
_, _, lr_G, lr_Gmu = self.V_theta.harmonic_terms_lowrank(xis, h_in, comps=vtheta_comps)
lr_U, lr_kappa = lowrank_modes(lr_G, max_modes=16, driver='gram', ...)
lr_sL = lift_modes(lr_G, lr_Gmu)                      # s_L = G mu_G
f_L = lr_sL - self._lowrank_matvec(lr_G, h_in)        # s_L - G (G^T h)
h_mid, v_mid = lowrank_damped_substep(h_in, v, lr_U, lr_kappa, f_L, m_b, gamma, half)
f_theta, f_phi = self._layer_forces(h_mid, xis, layer_idx, split=True, vtheta_comps=vtheta_comps)
f_L_mid = lift_modes(lr_U, proj_modes(lr_U, lr_sL - self._lowrank_matvec(lr_G, h_mid)))
v_mid = v_mid + (dt / m_b) * (f_theta + f_phi - f_L_mid)
_v_pre_o = v_mid
v_mid = ou_step(v_mid, gamma, dt, m=m_b, T=0.0, training=self.training)
v_mid = v_mid + lift_modes(lr_U, proj_modes(lr_U, _v_pre_o - v_mid))
f_L = lr_sL - self._lowrank_matvec(lr_G, h_mid)
h_new, v_new = lowrank_damped_substep(h_mid, v_mid, lr_U, lr_kappa, f_L, m_b, gamma, half)
h_new = self._project(h_new)                          # F.layer_norm, no affine parameters
return h_new, encode_velocity(h_new, v_new, dt)       # h_new - dt v_new
```

### 6.2.1 The context channels

`MultiChannelXi.forward` ([`model_multixi.py`](../../../notebooks/conservative_arch/multixi/model_multixi.py), line 241), with content routing on (`XI_CONTENT_ROUTE = True`). Channel $k$ is a causal average of the token states, $\xi_{k,t} = \sum_{s \le t} W^{(k)}_{t s} h_s$, with weights given by a softmax over earlier positions of a decay term and a content term:

$$
W^{(k)}_{t s} = \mathrm{softmax}_{s \le t} \left( (t - s) \log \alpha_k + \frac{q_{k,t}^{\top} k_{k,s}}{\sqrt{48}} \right), \qquad q_{k,t} = W_q^{(k)} h_t, \quad k_{k,s} = W_k^{(k)} h_s .
$$

With the content term zero this is an exponential moving average with decay $\alpha_k$; the five decays start at 0.5, 0.75, 0.95, 0.99 and 0.995 (`XI_OVERRIDE = '5long'`) and are learned.

PyTorch: the decay logits are built for each channel as a $(T, T)$ tensor, $-\infty$ above the diagonal (`causal_ema_logits`), and stacked to $(5, T, T)$; `W_q` and `W_k` are `nn.Linear(384, 240)` maps whose outputs are viewed as $(B, T, 5, 48)$ and permuted to $(B, 5, T, 48)$; the content scores are one batched product `q @ k.transpose(-1, -2)`, $(B, 5, T, T)$; the softmax runs over the last axis; and `w @ h.unsqueeze(1)` multiplies $(B, 5, T, T)$ by $(B, 1, T, d)$, broadcasting the token states over the five channels. The result is permuted to $(B, T, 5, d)$ and made contiguous, which copies it. The two $(B, 5, T, T)$ tensors are 5 MiB each per window, saved for the backward pass. The whole token axis is computed at once, in causal matrix form, as in a transformer's attention; only the eight layer steps run in sequence.

`XI_GRAD_PATH = 'live'` passes $h$ itself, not `h.detach()`, so the loss gradient reaches the token states through the context as well as through the force. The force is still the partial derivative in $h$ with the context held: it is evaluated at $h_{\mathrm{mid}}$, which lies downstream of $h$, so no derivative through $\xi$ can enter it (the comment at line 1940).

### 6.2.2 The well generator and the curvature factor

`context_components` adds the layer's depth code to the five channels and maps their concatenation, $5 \times 384 = 1{,}920$ numbers per token, through four dense maps to the eight wells' centres, precisions, factors and weights: 35.4 million parameters and 70.8 MFLOP per token and layer in the forward pass, the largest item of the step ([eigensolves_optimization/03](../../productization/eigensolves_optimization/03_The_Mode_Solve_in_the_Layer_Step.md), §3.7). The wells are built once per layer step and handed to both the linearisation and the force (`vtheta_comps`), because building them twice would double most of the step's activation memory (the comment at line 1963). `harmonic_terms_lowrank` then forms $G = [\sqrt{g_1} B_1, \dots, \sqrt{g_8} B_8]$ at $h_0$ and $\mu_G$ (§3.2 there).

### 6.2.3 The mode solve

`lowrank_modes(G)` with the `'gram'` driver: the Gram matrix $G^{\top} G$ ($32 \times 32$ per token, a float32 batched product), symmetrised and cast to float64, one batched Jacobi SVD for all 8,192 tokens of the micro-batch, and $U = G V \Lambda^{-1/2}$ (§3.3 there). The input is `G.detach()`: the modes and stiffnesses are constants of the step for autograd, so the solve has no backward pass, and the gradient reaches the model through the forces and the states the substeps take as inputs.

### 6.2.4 The two A substeps

`lowrank_damped_substep` ([`cfc_baoab.py`](../../../notebooks/conservative_arch/parf/cfc_baoab.py), line 775) projects the state, the velocity and the force on the 16 modes (`einsum('...dq,...d->...q')`, a batched matrix-vector product), advances each mode by the exact solution of its damped, forced oscillator over $\tau$ with four coefficients per mode (`damped_mode_coefficients`, float64, a 40-term series where the closed form cancels), lifts the change back (`einsum('...dq,...q->...d')`) and lets everything off the modes drift freely, $h + \tau v$ (§3.4 and §3.5 there). The coefficients depend on the learned mass through $\omega_i^{2} = \kappa_i / m$, so they stay in the autograd graph, and their 40-term series runs again in the backward pass: 74% of all the kernels a micro-batch launches ([eigensolves_optimization/02](../../productization/eigensolves_optimization/02_Where_the_Training_Step_Goes.md)).

### 6.2.5 The kick

`_layer_forces(h_mid, xis, layer_idx, split=True, vtheta_comps=vtheta_comps)` (line 1666) returns $(f_{\theta}, f_{\phi})$:

- **$f_{\theta}$ is computed in closed form**, `-V_theta.analytical_grad(xis, h_mid, comps=vtheta_comps)` (`_use_analytic_vtheta()` is true for the anisotropic bank): the per-well expression of §6.1, a handful of elementwise operations and two `einsum` calls per well bank. It is ordinary differentiable tensor arithmetic, so the loss gradient through the force is obtained by autograd differentiating that expression once. No `torch.autograd.grad(..., create_graph=True)` is involved; that double backward exists only in arms whose pair force is an autograd gradient.
- **$f_{\phi}$ is zero.** With no pair potential, `_pair_potential` returns a constant zero without a graph, and `_layer_forces` turns it into `torch.zeros_like(h_in)`. Its guard against a pair force silently vanishing under `torch.no_grad` does not fire, because SR2-NP-L8 has no pair force to lose.
- **The kick** subtracts the projection of the low-rank force on the retained modes at $h_{\mathrm{mid}}$, exactly the force the A substeps integrate, and adds $(\Delta t / m) f_{\mathrm{kick}}$ to the velocity. The optional force clamp is off (`force_clamp_max = None`).

### 6.2.6 Friction, the second A substep and the projection

- **The O-step** `ou_step(v, gamma, dt, m, T=0)` multiplies the velocity by $c_1 = e^{-\gamma \Delta t} = e^{-0.1}$; with $T = 0$ no noise is drawn. Because SR2's A substeps already apply friction on the modes, the next line restores the modal component of the velocity, $v \leftarrow v + U U^{\top} (v_{\mathrm{pre}} - v)$.
- **The second A substep** evaluates the frozen low-rank force at $h_{\mathrm{mid}}$ and runs the same exact flow from there, with the same modes.
- **The projection** `_project` is `F.layer_norm(h, (384,), eps=cfg.ln_eps)` without learned scale or shift: every token state leaves the step with zero mean and unit variance over its 384 components.
- **The velocity** handed on is the flow's $v_1$, encoded against the projected state, $h_{\mathrm{prev,out}} = \mathrm{LN}(h_1) - \Delta t v_1$, so the next layer decodes exactly $v_1$.

## 6.3 What one layer step costs

Measured as in [file 4](04_Memory_Checkpointing_and_Precision.md) §4.1 (one window, layer checkpointing off), a layer step from layer 1 on saves 294 MiB per window for the backward pass, 168 MiB of it on the token path:

| component | saved per window, all eight layers | what dominates |
| --- | ---: | --- |
| curvature factor and diagonal spring | 386 MiB | the scaled factors of the eight wells and the curvature factor itself, 24 MiB each per layer |
| well generator | 319 MiB | the eight wells' low-rank factors, 8 by 1,536 numbers per token |
| rest of the layer step | 206 MiB | the low-rank force and projections |
| context-potential force at the midpoint | 145 MiB | the per-well terms of the closed-form force |
| context channels | 110 MiB | the two `(5, 512, 512)` score and weight tensors per window |
| exact substeps | 100 MiB | the modal projections and lifts |
| oscillator coefficients | 91 MiB | the series terms, float64 |

The operation-level budget of the same step (kernels, FLOPs, bytes, with a roofline estimate of each component's time on the A100) is [eigensolves_optimization/02](../../productization/eigensolves_optimization/02_Where_the_Training_Step_Goes.md): of an estimated 0.88 seconds per micro-batch, the well generator takes 30%, the mode solve 23% and memory-bound elementwise work 45%.
