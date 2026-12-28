# How the Context Reaches the Token

**Appendix A** to [*Admissible Regions for Template Search*](Admissible_Regions_for_Template_Search.md). It gives the mechanics behind that note's clauses 3 and 5: how the text before a token moves the token's state in a Gen 3 conservative model, through the equations of motion of one layer. The context is Alternative E of [*Context-Mixing Mechanisms in the Conservative Framework*](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#8-alternative-e-content-addressed-xi-pooling) (§8), as the ladder models train it. Every formula below is the computation the code performs; §11 lists where.

## Contents

1. [The chain at a glance](#1-the-chain-at-a-glance)
2. [The model](#2-the-model)
3. [The state at layer 0, the mass and the velocity](#3-the-state-at-layer-0-the-mass-and-the-velocity)
4. [The context](#4-the-context)
5. [The wells as functions of the context](#5-the-wells-as-functions-of-the-context)
6. [The force on the token, and its stiff and soft parts](#6-the-force-on-the-token-and-its-stiff-and-soft-parts)
7. [The equation of motion and the layer step](#7-the-equation-of-motion-and-the-layer-step)
8. [How an earlier state moves the token](#8-how-an-earlier-state-moves-the-token)
9. [Across layers](#9-across-layers)
10. [What this gives the admissibility clauses](#10-what-this-gives-the-admissibility-clauses)
11. [Code](#11-code)

---

## 1. The chain at a glance

In a model without the pair force, such as SR2-NP, no earlier token pulls on a token's state. The earlier text acts on it in four links, at every layer. In the chart a box is a quantity, and an arrow is the operation that makes the box it points to, labelled with the section that writes it out. The four links are the solid arrows, one section each from §4 to §7. The depth code is trained, not taken from the text. The dotted arrow marks the token's own state, the point at which the wells' pull is taken.

```mermaid
flowchart TD
  S["the states the layer receives:<br>the token's own and every earlier one"]
  DC["the layer's depth code:<br>one trained vector per channel"]
  C["the context of the token:<br>five averages, each shifted by the depth code"]
  subgraph WELLS["the wells at the token"]
    direction LR
    MU["centres"]
    PR["precisions"]
    WT["weights"]
  end
  F["the force on the token's state"]
  N["the token's state and velocity<br>at the next layer"]

  S -->|"§4: each channel averages them,<br>weights set by distance and content"| C
  DC -->|"§5: added to each channel"| C
  C -->|"§5: linear maps"| MU
  C -->|"§5: linear maps; the diagonal part<br>through a softplus; both parts capped"| PR
  C -->|"§5: a softmax over the wells"| WT
  WELLS -->|"§6: minus the gradient of the potential<br>in the state, the context held fixed"| F
  S -.->|"§6: the token's own state,<br>where the gradient is taken"| F
  F -->|"§7: one damped step from the token's state<br>and velocity, then the LayerNorm"| N
```

The earlier states are the *data* the wells are built from, not sources of a force. The text before a token decides where the token's wells sit, how wide they are and how strongly each pulls; the token then moves in that landscape. §8 writes the four links as one first-order response, and §9 follows it across layers.

---

## 2. The model

The setting is SR2-NP, the model of the parent note's settling map, at its trained values; the other Gen 3 ladder models differ where §9 says.

| quantity | SR2-NP |
| --- | --- |
| width of the state | 384 |
| layers | 2 |
| step per layer | 4, so a total integration time of 8 |
| damping | 0.1, fixed |
| context channels | 5, each with a trained decay and a 48-wide query and key |
| wells | 8, one bank shared by the layers, reading all five channels jointly |
| rank of each well's low-rank precision | 4 |
| stiff modes integrated exactly | the 16 stiffest |
| after each layer's step | LayerNorm without gain or bias |
| pair force | none |
| register bank | created and destroyed, with no path to the tokens (reverse channel off) |
| read-out | a separate output matrix and an output bias |

Notation: $d = 384$ is the width, $L = 2$ the number of layers, $\Delta t = 4$ the step of one layer, $\gamma = 0.1$ the damping, $n = 5$ the number of channels, $d_k = 48$, $K = 8$ the number of wells and $r = 4$ the rank. Positions $t$ and $s$ are counted from the window's start, at 0. $\ell$ is the layer index. Inside one layer, the integrator's time is $\eta$, from 0 to $\Delta t$; the parent note's $\tau$, the optimizer step, does not appear here, since everything below is one trained checkpoint.

---

## 3. The state at layer 0, the mass and the velocity

**The state.** At layer 0 the state of the token at position $t$ is its token embedding plus a learned position embedding,

$$
h_t^{(0)} = E_{x_t} + P_t,
$$

with $x_t$ the token, $E$ the embedding table and $P$ the table of position embeddings. After every layer the state is the output of the LayerNorm of §7.

**The mass.** Each token has one mass, a positive number shared by all $d$ components and by all layers:

$$
m_t = \mathrm{softplus}\big(b_m + \alpha_m S(x_t)\big) + 10^{-3},
$$

where $S(x) = -\ln \hat{p}(x)$ is the unigram surprisal of the token, from the token counts of the training text, and $b_m$ and $\alpha_m \gt 0$ are trained ($\alpha_m$ starts at 0.1). With $\alpha_m \gt 0$ a rarer token is heavier, so the same force moves it less.

**The velocity.** The velocity is zero at layer 0. Each layer's step returns a velocity, which the next layer starts from (§7).

---

## 4. The context

**The pooling.** At layer $\ell$, from the states $h_s = h_s^{(\ell)}$ the layer receives, channel $c$ forms at position $t$ the weighted average

$$
\xi_t^{(c)} = \sum_{s \le t} w_c(t, s)  h_s, \qquad
w_c(t, s) = \mathrm{softmax}_{s \le t}\left[(t - s)\ln\alpha_c + \frac{(Q_c h_t)^{\top}(K_c h_s)}{\sqrt{d_k}}\right].
$$

- $\alpha_c \in (0, 1)$ is the channel's trained decay, the sigmoid of a trained number; the first term is the **distance logit**.
- $Q_c$ and $K_c$ are trained $d_k \times d$ matrices, the query and key maps; the second term is the **content logit**. $Q_c$ starts at zero, so training starts from exponential moving averages; $K_c$ starts small and random, so that both can move (Alternative E, §8.4).
- The values are the states themselves: there is no value map.
- The sum includes $s = t$: the token's own state is part of its context.
- One set of decays and maps serves every layer.

The weights $w_c(t, s)$ are averaging weights over positions. They are not the well weights $w_k$ of §5 or the force weights $g_k$ of §6.

**What the decays set.** With the content logit at zero, the weights fall by the factor $\alpha_c$ per position back. Far from the window's start the weight on the token itself is $1 - \alpha_c$, and the channel's horizon, its total weight divided by that, is $1/(1 - \alpha_c)$ positions. SR2-NP's starting decays (0.50, 0.75, 0.95, 0.99, 0.995) give 2, 4, 20, 100 and 200 positions; its trained decays at the best checkpoint (0.384, 0.522, 0.892, 0.987, 0.992) give 1.6, 2.1, 9.3, 77 and 125. The two fastest channels are mostly the token itself and the position before it: 0.85 and 0.73 of their weight. The content logit then moves weight toward the earlier states whose keys match the token's query, within the bound of the parent note's Definition 5.

**The missing text.** A window is cut out of a longer document. The text before the window's start exists, but the model does not see it; each channel spreads its whole weight over the positions inside the window instead.

**Proposition A1 (what the missing text does to the context).** Hold the states fixed and let the document continue before the window. Write $\varepsilon$ for the share of channel $c$'s weight at position $t$ that the full document would put on the missing positions, and $\bar{\xi}$ for the average of the missing states with those weights, renormalised over them. Then the full document's context and the window's are related by

$$
\xi_t^{(c),\mathrm{full}} = (1 - \varepsilon)  \xi_t^{(c),\mathrm{win}} + \varepsilon  \bar{\xi},
\qquad
\big\lVert \xi_t^{(c),\mathrm{full}} - \xi_t^{(c),\mathrm{win}} \big\rVert = \varepsilon \big\lVert \bar{\xi} - \xi_t^{(c),\mathrm{win}} \big\rVert.
$$

With the distance logit alone, $\varepsilon \le \alpha_c^{ t+1}$, at most the $\alpha_c^{ t}$ that Definition 5 uses. From layer 1 on every state has length $\sqrt{d}$ (§7), so both averages lie in the ball of that radius and the change is at most $2\varepsilon\sqrt{d}$, about $39\varepsilon$.

*Proof.* Inside the window, the logits are the same in both runs: the distance logit depends on $t - s$ only, and the states are held fixed. Split the softmax's normaliser into the part over the window, $Z_{\mathrm{w}}$, and the part over the missing positions, $Z_{\mathrm{m}}$. Each weight inside the window is then the window's own weight times $Z_{\mathrm{w}} / (Z_{\mathrm{w}} + Z_{\mathrm{m}}) = 1 - \varepsilon$, which gives the first identity. With the distance logit alone the unnormalised weight at distance $j$ is $\alpha_c^{ j}$; the window holds distances 0 to $t$ and the missing positions at most the distances from $t + 1$ on. The share grows with the missing weight, so it is largest when the document is unbounded before the window, where it equals $\alpha_c^{ t+1}$. $\square$

The proposition holds the states fixed. In a run on the full document the states inside the window would differ too, since their own contexts change, and the position embeddings would be those of the document's positions. A1 is the direct effect at one layer; §9 says how it carries on.

---

## 5. The wells as functions of the context

**The bank's input.** Each channel is shifted by a trained depth code, one vector $\beta_{\ell}^{(c)}$ per layer and channel (the parent note writes it $c_\ell$), and the five are concatenated:

$$
\tilde{\xi}_t = \big[\xi_t^{(1)} + \beta_{\ell}^{(1)};\ \dots;\ \xi_t^{(5)} + \beta_{\ell}^{(5)}\big] \in \mathbb{R}^{nd}.
$$

**The wells.** Well $k$ at the token is four functions of $\tilde{\xi}$, each from a trained map of the whole concatenation (the "joint" bank):

$$
\mu_k = W_k\tilde{\xi} + b_k, \qquad
a_k = \min\big(\mathrm{softplus}(A_k\tilde{\xi} + a_k^{0}) + 10^{-4},\ 2/d\big), \qquad
w_k = \mathrm{softmax}_k\big(y_k^{\top}\tilde{\xi} + o_k\big),
$$

and $B_k \in \mathbb{R}^{d \times r}$, a trained linear map of $\tilde{\xi}$ whose Frobenius norm is then capped smoothly at 1 (the factor is multiplied by $\tanh(\lVert B_k \rVert_F) / \lVert B_k \rVert_F$). Here:

- $\mu_k \in \mathbb{R}^{d}$ is the centre, with $W_k$ a $d \times nd$ matrix; its block for channel $c$ is written $W_k^{(c)}$.
- $a_k \in \mathbb{R}^{d}$ is the diagonal precision, capped at $2/d$, and $B_k B_k^{\top}$ the low-rank precision, whose largest eigenvalue is below 1 after the cap. The precision is $P_k = \mathrm{diag}(a_k) + B_k B_k^{\top}$.
- $w_k$ is the weight, a softmax over the wells.

**The potential.**

$$
V_\theta(h, \tilde{\xi}) = -\sum_{k=1}^{K} w_k  e^{-q_k/2}, \qquad q_k = (h - \mu_k)^{\top} P_k (h - \mu_k).
$$

Every well parameter is a function of the context alone, never of the state: in $h$ the potential is an exact mixture of Gaussians, and the context is what moves it. The two caps make the wells very unequal by direction. Along every axis the diagonal precision is at most $2/d \approx 0.0052$, a width of at least 14; along the at most four directions of $B_k$ the precision can reach about 1, a width of about 1. Those directions are the well's **stiff directions**, and §6 integrates them exactly. The well radius $r_k = \sqrt{q_k}$ is the distance from the centre in widths (parent note, Definition 1).

---

## 6. The force on the token, and its stiff and soft parts

**The force.** With the context held fixed, the force on a state $h$ at the token is

$$
f(h) = -\frac{\partial V_\theta}{\partial h} = -\sum_{k=1}^{K} g_k P_k (h - \mu_k), \qquad g_k = w_k e^{-q_k/2}.
$$

Each well is a spring toward its centre, with stiffness $g_k P_k$; the **force weight** $g_k$ falls off with the radius. Measured in the well's whitened coordinate, the pull of well $k$ has length $g_k r_k = w_k r_k e^{-r_k^2/2}$: it grows with the radius up to $r_k = 1$, the edge of the basin of radius 1, and falls beyond it.

**The stiff part.** At the start of the layer's step, at the state $h^{0}$ the layer receives, the code freezes the force weights and collects the low-rank precisions into one operator

$$
L = \sum_{k} g_k(h^{0})  B_k B_k^{\top},
$$

symmetric, positive semidefinite, of rank at most $Kr = 32$. Its spring is

$$
f_L(h) = \sum_{k} g_k(h^{0})  B_k B_k^{\top} (\mu_k - h),
$$

the part of the force that the low-rank precisions carry, with the force weights frozen. The 16 eigenvectors of $L$ with the largest eigenvalues, $u_q$ with eigenvalue $\kappa_q \ge 0$, are the **stiff modes**; $U$ is the $d \times 16$ matrix of them and $z = U^{\top}h$ the token's stiff coordinates. Everything else in the force, the diagonal springs, the dependence of the force weights on the state, and the modes of $L$ outside $U$, is the **soft part**.

**Proposition A2 (where the stiff modes settle).** Along each stiff mode with $\kappa_q \gt 0$ the spring has the form $\kappa_q(z_q^{\ast} - z_q)$, with

$$
z^{\ast} = \mathrm{diag}(\kappa)^{-1}  U^{\top} \sum_{k} g_k(h^{0})  B_k B_k^{\top} \mu_k .
$$

If one well carries all the force weight, $z^{\ast} = U^{\top}\mu_k$: the token's stiff coordinates are pulled to those of that well's centre. In general $z^{\ast}$ combines the centres, each seen along its own stiff directions and weighted by its force weight.

*Proof.* $U^{\top}L = \mathrm{diag}(\kappa)U^{\top}$, so the projection of $f_L(h)$ on the modes is $U^{\top}\sum_k g_k B_k B_k^{\top}\mu_k - \mathrm{diag}(\kappa)z$, which is the stated form. With one well, $\sum_k g_k B_k B_k^{\top}\mu_k = L\mu_k$, and $U^{\top}L\mu_k = \mathrm{diag}(\kappa)U^{\top}\mu_k$. $\square$

In SR2-NP one well, well 5, carries 77% of the force weight at layer 0 and 100% at layer 1 (parent note, §7), so the single-well case is close to the trained model.

---

## 7. The equation of motion and the layer step

**The equation.** Inside layer $\ell$ the context is the one built at the layer's start, and the token's state follows the damped equation

$$
m_t \frac{d^{2}h_t}{d\eta^{2}} = f\big(h_t;\ \tilde{\xi}_t^{(\ell)}\big) - \gamma  m_t \frac{dh_t}{d\eta}, \qquad 0 \le \eta \le \Delta t,
$$

with the force of §6. The context does not change while the layer runs; it is rebuilt from the new states at the next layer (§9).

**The step.** The code takes one step of length $\Delta t = 4$ per layer, with one evaluation of the full force, in the order A, B, O, A:

1. **A, a half step.** On the stiff modes, the exact solution of the damped spring $m_t\ddot{z} = \kappa(z^{\ast} - z) - \gamma m_t \dot{z}$ for a time $\Delta t/2$. On the rest of $\mathbb{R}^{d}$, a free drift, $h \leftarrow h + (\Delta t/2)v$.
2. **B, the kick.** $v \leftarrow v + (\Delta t / m_t)\big[f(h) - UU^{\top}f_L(h)\big]$ at the state reached: the full force, minus the part the exact flow carries.
3. **O, the friction.** $v \leftarrow e^{-\gamma\Delta t}v$ off the stiff modes. The stiff modes have their friction inside the exact flow.
4. **A, a half step** again.
5. **The LayerNorm.** $h \leftarrow \mathrm{LN}(h) = \sqrt{d} \Pi h / \lVert \Pi h \rVert$, with $\Pi = I - \mathbf{1}\mathbf{1}^{\top}/d$, the projection that removes the mean of the components (up to the LayerNorm's small $\epsilon$). Every state after a layer therefore has mean 0 and length $\sqrt{d} \approx 19.6$. The velocity passes to the next layer unchanged.

After the last layer the logits are the output matrix times the state, plus the output bias.

**The exact flow.** For one stiff mode write $\omega^{2} = \kappa / m_t$ and, when $\omega \gt \gamma/2$, $\omega_d = \sqrt{\omega^{2} - \gamma^{2}/4}$. Over a time $\eta$ the exact solution is

$$
z(\eta) - z^{\ast} = E_{11}(\eta)\big(z(0) - z^{\ast}\big) + E_{12}(\eta) \dot{z}(0),
$$

$$
E_{11}(\eta) = e^{-\gamma\eta/2}\left(\cos\omega_d\eta + \frac{\gamma}{2\omega_d}\sin\omega_d\eta\right), \qquad
E_{12}(\eta) = e^{-\gamma\eta/2} \frac{\sin\omega_d\eta}{\omega_d}.
$$

The code evaluates the same coefficients by a series that also holds at strong damping. On the stiff modes the kick removes the frozen spring and the friction is inside the flow, so the two half steps compose to the exact flow over the whole $\Delta t$ for the frozen spring; what the kick adds there is only the difference between the true force and its frozen spring. However stiff a mode is, the step stays stable, and the layer's step of 4 is one step, not a fine solution of the equation.

---

## 8. How an earlier state moves the token

Fix a layer, the token at position $t$ and an earlier position $s \lt t$, and change the earlier state $h_s$ by a small $\delta$. To first order the change reaches the token in four links.

**Link 1: the context.** Write $\psi_c = K_c^{\top}Q_c h_t / \sqrt{d_k} \in \mathbb{R}^{d}$, the direction in state space that raises the content logit of position $s$ for this token's query. Then

$$
\delta\xi_t^{(c)} = w_c(t, s)\Big[\delta + \big(h_s - \xi_t^{(c)}\big) \psi_c^{\top}\delta\Big].
$$

The first term is the **value route**: the earlier state enters the average with its weight. The second is the **key route**: the change alters how much weight position $s$ gets, which moves the average toward $h_s$ or away from it. Both are scaled by $w_c(t, s)$: a position the channel does not attend to cannot move the context.

*Proof.* The state $h_s$ enters as the value at position $s$ and through the logit of position $s$ only (for $s \lt t$ the query is that of $h_t$); the gradient of that logit in $h_s$ is $\psi_c$. The softmax's derivative then gives

$$
\frac{\partial \xi_t^{(c)}}{\partial h_s} = w_c(t, s)  I + \sum_{j \le t} h_j  w_c(t, j)\big(\delta_{js} - w_c(t, s)\big)\psi_c^{\top} = w_c(t, s)\Big[I + \big(h_s - \xi_t^{(c)}\big)\psi_c^{\top}\Big]. \qquad \square
$$

**Link 2: the wells.** The centres move linearly with the context, $\delta\mu_k = \sum_c W_k^{(c)}\delta\xi_t^{(c)}$. The weights move through their softmax, $\delta \ln w_k = (y_k - \sum_j w_j y_j)^{\top}\delta\tilde{\xi}$. The precisions move through the softplus, where the cap $2/d$ does not bind, and through the norm cap of $B_k$.

**Link 3: the force, at the token's fixed state.** Write $z_k = P_k^{1/2}(h_t - \mu_k)$, the token's whitened offset from well $k$, of length $r_k$.

**Proposition A3 (how a well's motion changes the force).**

$$
\frac{\partial f}{\partial \mu_k} = g_k  P_k^{1/2}\big(I - z_k z_k^{\top}\big)P_k^{1/2}, \qquad
\frac{\partial f}{\partial \ln w_k} = -g_k P_k (h_t - \mu_k),
$$

and a change $\delta P_k$ of the precision changes the force by $-g_k\big[\delta P_k (h_t - \mu_k) - \tfrac12 (h_t - \mu_k)^{\top}\delta P_k (h_t - \mu_k)  P_k (h_t - \mu_k)\big]$.

*Proof.* Differentiate $f = -\sum_k g_k P_k(h - \mu_k)$ with $g_k = w_k e^{-q_k/2}$; the derivative of $q_k$ in $\mu_k$ is $-2P_k(h - \mu_k)$, and in $P_k$ along $\delta P_k$ it is $(h - \mu_k)^{\top}\delta P_k(h - \mu_k)$. $\square$

The first formula is the content of the basin of radius 1. In the whitened coordinate, $I - z_k z_k^{\top}$ is the identity across the line from the centre to the token and $1 - r_k^{2}$ along it. So:

- **Inside the basin of radius 1** ($r_k \lt 1$), the force follows the centre in every direction: move the well and the token is pulled the same way.
- **Outside it** ($r_k \gt 1$), along the line from the centre to the token the response is reversed: a centre moved toward the token pulls it harder toward the centre, a centre moved away pulls it less. Across that line the force still follows the centre.
- At $r_k = 1$ the radial response vanishes: the pull is at its largest there and does not change to first order.

Raising a well's weight scales its pull, the second formula. A precision change reshapes the spring.

**Link 4: the motion over the layer.** The force change moves the token by the layer's step:

- **On the stiff modes**, the context shifts the equilibrium $z^{\ast}$ (Proposition A2), and by linearity of the exact flow the token's stiff coordinates at the end of the layer move by $\big(1 - E_{11}(\Delta t)\big) \delta z^{\ast}$, whatever the state and velocity at the start. With $\gamma\Delta t = 0.4$ and $\omega_d$ well above $\gamma$, the factor $1 - E_{11}$ lies between about 0.18 and 1.82: a mode that completes about a whole oscillation within the layer barely moves toward the new equilibrium, one that completes about half of one overshoots it.
- **Off the stiff modes**, the kick at the middle of the step is followed by the friction and the second half drift, so the end state and the outgoing velocity move by

$$
\delta h = e^{-\gamma\Delta t} \frac{\Delta t^{2}}{2m_t} \delta f, \qquad \delta v = e^{-\gamma\Delta t} \frac{\Delta t}{m_t} \delta f,
$$

which for SR2-NP is $5.36/m_t$ and $2.68/m_t$ times the force change, with the force taken at the middle of the step.
- **The LayerNorm** then passes the change through its Jacobian, $(\sqrt{d}/\lVert \Pi h \rVert) (I - \hat{h}\hat{h}^{\top}/d) \Pi$ with $\hat{h}$ the normalised state: it removes the part along the mean direction and along the state itself, and rescales the rest.

Composed, the four links give the first-order response of the token's next state to an earlier state at one layer. Every factor is a closed form, so the response can be computed exactly from a checkpoint rather than estimated by perturbation.

---

## 9. Across layers

**The context is rebuilt.** At layer $\ell + 1$ the channels average the new states, and those already carry their own contexts. An earlier state therefore reaches the token directly, through the token's context at each layer, and indirectly, through the states of the positions between them. With $L$ layers a path has at most $L$ links between positions: in SR2-NP, from $s$ to $t$ at layer 0 or at layer 1, or from $s$ to an intermediate position $p$ at layer 0 and from $p$ to $t$ at layer 1.

**One way, and causal.** Token $t$'s wells read $h_s$, but nothing pushes back on $h_s$: the force on $h_s$ comes from $h_s$'s own context, which reads only positions up to $s$. A pair potential with both ends free would act on both tokens; the context acts on the reader only. Since every context reads only up to its own position, no later token reaches an earlier one, at any layer.

**What is conservative.** Within a layer, the force is the gradient in the state of one potential, the bank's potential at the layer's context, which stays fixed while the layer runs. Between layers the context is rebuilt, so each layer has its own landscape. The token's own state is part of its context, but the force is taken with the context held fixed, so this term changes where the wells sit, not the form of the force (Alternative E, §8.6).

**Training.** The ladder models set `XI_GRAD_PATH = 'live'`: the context is built from the states without detaching them, so the loss gradient reaches the earlier states through the chain of §8 and trains the query and key maps through it. The forward computation, and so everything above, is the same as with the context detached.

**The other routes, absent in SR2-NP.** In SR2 and the other arms with a pair force (those without NP in their names) a pair potential adds a direct pull of the earlier states on the token, the force of $V_\phi$ over the token's 16 chosen partners with those partners held fixed; it is a second route between positions, outside the wells. The Poisson-mode arms (PM, PMX) add a second set of wells with their own force. The register bank has a path to the tokens only through the reverse channel, which every SR2 arm has off. This appendix covers the context route only.

---

## 10. What this gives the admissibility clauses

- **Clause 3 (context-tame)** measures how far the context moves a well's centre over the tokens, in widths (parent note, §4). By Proposition A3, a centre's motion moves the force by $g_k$ times it, scaled by $1 - r_k^2$ along the radial line, so the context spread is the right quantity for tokens inside the basin of radius 1 and an upper measure of the effect outside it.
- **Clause 5 (warm)** bounds the share $\varepsilon$ of Proposition A1. The missing text then moves the centre of well $k$ by $\varepsilon  W_k^{(c)}(\bar{\xi} - \xi_t^{(c),\mathrm{win}})$ for each channel, at most $2\varepsilon\sqrt{d}$ times the largest singular value of $W_k^{(c)}$ from layer 1 on.
- **The radius decides the sign.** At the best checkpoint of SR2-NP the middle 80% of the tokens sit 0.17 to 0.26 widths from well 5's centre at layer 0 and 1.76 to 2.19 widths at layer 1 (parent note, "The test at a glance"). By Proposition A3, at layer 0 a token follows a context-driven shift of the well; at layer 1, along the line to the centre, it is pushed the other way. This is a reading of the formula at the measured radii, not a measured response; the closed forms of §8 make the response itself measurable.

---

## 11. Code

| step | where |
| --- | --- |
| the context: decays, content logit, pooling | `MultiChannelXi` in [`multixi/model_multixi.py`](../../notebooks/conservative_arch/multixi/model_multixi.py) |
| the bank: centres, precisions, weights, caps, force | `AnisotropicMixtureGaussianVTheta` (`_components`, `analytical_grad`, `harmonic_terms_lowrank`) in [`parf/model_aniso_gaussian_vtheta.py`](../../notebooks/conservative_arch/parf/model_aniso_gaussian_vtheta.py) |
| the joint input and the depth code | `JointContextAnisotropicGaussianVTheta` and `AnisotropicDepthConditionedGaussianVTheta`, same file |
| the layer step: context once per layer, stiff modes, kick, friction, LayerNorm | `_layer_step_langevin` and `_layer_step_langevin_core` in [`parf/model_parf_multixi.py`](../../notebooks/conservative_arch/parf/model_parf_multixi.py) |
| the exact damped flow and the friction | `lowrank_damped_substep`, `lowrank_modes`, `ou_step` in [`parf/cfc_baoab.py`](../../notebooks/conservative_arch/parf/cfc_baoab.py) |
| the stack: state and velocity at layer 0, the loop over layers | `_stack_forward` in [`parf/model_fock_parf_multixi.py`](../../notebooks/conservative_arch/parf/model_fock_parf_multixi.py) |
| the mass | `compute_mass` in [`parf/model_parf.py`](../../notebooks/conservative_arch/parf/model_parf.py) |
| the settings | Cell 0 and the model cell of [the ladder notebook](../../notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb) |
