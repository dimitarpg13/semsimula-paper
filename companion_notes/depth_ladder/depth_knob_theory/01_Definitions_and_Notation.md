# 1. Definitions and Notation

Part 1 of [The Theory of the Depth Knob](README.md). Next: [2. The coarse term trains toward a mixed target](02_The_Coarse_Term_and_the_Mixed_Target.md).

**What this part is (2026-12-12).** Every object the later parts use, defined once. The model is SR2-NP-L8-LN0, the plain arm ([The_Plain_Arm_From_Scratch.md](../../layernorm/The_Plain_Arm_From_Scratch.md)), and its depth-knob branches, arms KB and KB-KE ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md)). The code pointers are to `notebooks/conservative_arch/parf/model_fock_parf_multixi.py` (the walk) and to the ladder notebook's Cell 6 (the objective).

## Contents

- [1.1 The walk](#11-the-walk)
- [1.2 The continuous system the walks discretise](#12-the-continuous-system-the-walks-discretise)
- [1.3 Predictions and losses](#13-predictions-and-losses)
- [1.4 The two-walk objective](#14-the-two-walk-objective)
- [1.5 Calibration](#15-calibration)
- [1.6 Kinetic quantities](#16-kinetic-quantities)
- [1.7 Orders and expansions](#17-orders-and-expansions)
- [1.8 Deployment risk and Pareto optimality](#18-deployment-risk-and-pareto-optimality)

## 1.1 The walk

**Depth time.** The model has $L = 8$ layers and width $d = 384$. Depth is measured in layer units: layer $l$ covers the interval $[l, l+1]$. Layer 0 always takes its one trained step, the embedding's entry onto the sphere, with its LayerNorm projection. The rest of the depth, the **span** $[1, 8]$ of length $S = L - 1 = 7$, is walked in $N$ steps.

**The count and the step.** $N \ge 1$ is the **count**. The step has length $\tau_{N} = S / N$ layer units. In time units the step is $\tau_{N}$ times the trained step `cfg.dt`. Step $i$, for $i = 1, \dots, N$, has its midpoint at

$$t_{i} = 1 + \left(i - \tfrac{1}{2}\right) \tau_{N} .$$

It takes its per-layer weights from layer $\min(\lfloor t_{i} \rfloor, 7)$ and the depth code of $V_{\theta}$ at the continuous position $\min(\max(t_{i} - \tfrac{1}{2}, 1), 7)$ on the codes' index scale. The eight codes sit at the layer midpoints $l + \tfrac{1}{2}$ and are interpolated linearly in depth time. In this model the depth code is the only per-layer weight that acts on a token's motion ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §2). The code is `_depth_walk_plan` and `depth_walk`.

![The depth-knob walk at 4, 5, 7 and 14 steps: layer 0's trained step on depth time 0 to 1, then N equal steps over 1 to 8, each step's midpoint marked with the layer whose weights it takes, and the eight depth codes at the layer midpoints](../../figures/depth_knob_theory/kt_walk.png)

**Figure 1.1.** The walk at four counts, computed from the plan. Each bar is one step, alternately shaded; the dot is its midpoint, and the label above it names the layer whose weights the step takes (shown up to 7 steps). The triangles are the depth codes at the layer midpoints, between which the step's code is interpolated. At 4 and 5 steps some layers lend no weights, but every code contributes through the interpolation. Script: `figures/_make_depth_knob_theory_figs.py`.

**The trained count.** At $N = S = 7$ every midpoint is a layer midpoint, every step takes its own layer's code, and the walk is the trained model bit for bit (checked in [part 7](07_The_Check_on_the_Plain_Arm.md), §7.2).

**States.** For one token:

- $h_{0}$ is its position after layer 0, the start of the walk. (The model's own variable `h0` is the embedding, one step earlier; this note does not use it.)
- $h_{i}$ is its position after step $i$, and $h_{N}$ the **end state**, which the readout reads.
- $\Delta h_{i}$ is the displacement of step $i$, and $\bar{\Delta}$ their mean:

$$\Delta h_{i} = h_{i} - h_{i-1}, \qquad \bar{\Delta} = \frac{1}{N} \sum_{i=1}^{N} \Delta h_{i} = \frac{h_{N} - h_{0}}{N} .$$

Each token also carries a velocity $v$, which the step updates and hands on; the readout does not read it.

**The walk map.** $W_{N}$ maps the start states of all the tokens of a context to their end states. The tokens interact: each step recomputes every token's context channels from the earlier tokens' current states. $W_{N}$ is therefore a map on the whole context, not token by token.

## 1.2 The continuous system the walks discretise

Each step of the walk is the trained integrator `baoab_cfc_lowrank` with the step $\tau_{N}$ ([The_Flow_Gap_Bound.md](../The_Flow_Gap_Bound.md), §2): a half step of the exact damped flow on the stiff modes of $V_{\theta}$'s low-rank quadratic, a kick at the rest of the force, friction on the complement, and the half step again. It is a splitting of the BAOAB family (Leimkuhler and Matthews 2013) without the noise. Everything the force depends on is taken afresh at every step: the context channels, the quadratic and its modes, and the kick. With the velocity handed on correctly where the step length changes (property 4 below), the walks at different counts are therefore one-step discretisations, with different step sizes, of one continuous system: the tokens as interacting particles moving in depth time, the reading of a layer stack that Geshkovski et al. (2023) develop for attention. For token $t$ of the context, with mass $m_{t}$ and friction $\gamma$,

$$\dot{h}_{t} = v_{t}, \qquad m_{t} \dot{v}_{t} = -m_{t} \gamma v_{t} + f\big(h_{t}; \xi_{t}(s), c(s)\big), \qquad s \in [1, 8],$$

where $s$ is depth time, $f$ the force of $V_{\theta}$ at the token, $c(s)$ the interpolated depth code, and $\xi_{t}(s)$ the context channels, computed from the states $h_{u}(s)$ of the earlier tokens $u \lt t$ at the same depth. Its solution operator over the span, when it exists, is the **flow** $\Phi$. Three properties of this system matter later:

1. **It is causal and one-way.** Token $t$'s force depends on earlier tokens; they do not feel it. There is no joint energy ([Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md), §4).
2. **It is only piecewise smooth in depth.** $c(s)$ is piecewise linear, with kinks at the layer midpoints. The top-k selections in the context channels and the gates switch, so $f$ is piecewise smooth in the states too.
3. **The projection is not inside it.** On the plain arm the LayerNorm acts after layer 0 and before the readout only, so it is outside the span the walk covers. With a projection after every step, as on SR2-NP-L8, a walk of $N$ steps projects $N$ times, and the walks at different counts are not discretisations of one system ([Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md), §5).
4. **The velocity must be re-encoded where the step length changes.** The integrator carries the velocity as a shifted position, $h - \delta t v$, and recovers it by dividing the difference by the current step's length $\delta t$. Layer 0 steps with the trained length and the walk with $\tau_{N}$ times it, so the shifted position must be rebuilt with the new length at the boundary. The model's walk does not rebuild it: its first step reads the velocity times $1 / \tau_{N}$, twice at 14 steps and 0.57 times at 4. With the shift rebuilt, the walks converge as the count grows; without it they do not, and the loss above 14 steps climbs by nats. Every statement in parts 3 to 7 that compares counts as discretisations of one system assumes the rebuilt velocity. The fault, the evidence and a drafted fix are in [The_Velocity_Across_a_Change_of_Step.md](../The_Velocity_Across_a_Change_of_Step.md).

## 1.3 Predictions and losses

- $V$ is the vocabulary, with $\lvert V \rvert = 50257$ entries. $y$ is a token's next token, and $e_{y}$ the one-hot vector of $y$.
- $q = q(\cdot \mid x)$ is the data's conditional distribution of the next token given the context so far. It is unknown; the next token $y$ is one draw from it.
- The **readout** $R$ is the read-out LayerNorm followed by the output matrix. The walk at count $N$ gives each token the logits $z_{N} = R(h_{N})$ and the prediction $p_{N} = \mathrm{softmax}(z_{N})$.
- The **per-token loss** is $\ell_{N} = -\log p_{N}(y)$. The **expected loss** $\mathrm{CE}\_{N} = \mathbb{E}[\ell_{N}]$ averages over contexts and tokens; it is estimated on Cell 6b-7's 12 batches of 4 by 512 tokens. The perplexity is its exponential. The **penalty** of count $N$ against count $M$ is the difference of the two expected losses, in nats.
- For distributions $p$ and $p'$ on $V$: the cross-entropy, the entropy and the Kullback–Leibler divergence are

$$\mathrm{CE}(p, p') = -\sum_{v} p(v) \log p'(v), \qquad H(p) = \mathrm{CE}(p, p), \qquad \mathrm{KL}(p \Vert p') = \mathrm{CE}(p, p') - H(p) \ge 0 .$$

- The **Fisher information** in logit coordinates at the prediction $p = \mathrm{softmax}(z)$ is the matrix

$$F(z) = \mathrm{diag}(p) - p p^{\top} .$$

It is the Hessian of the log-partition function $\log \sum_{v} e^{z(v)}$, and the curvature of the divergence: $\mathrm{KL}(\mathrm{softmax}(z) \Vert \mathrm{softmax}(z + \delta)) = \tfrac{1}{2} \delta^{\top} F(z) \delta + O(\lVert \delta \rVert^{3})$. Its null space is the constant shift of all the logits, which changes no prediction.

## 1.4 The two-walk objective

Each microbatch is walked twice ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §2):

- the **fine walk** at the fine count $n_{\mathrm{f}}$ (14 in the screen), with prediction $p_{\mathrm{f}}$;
- the **coarse walk** at a coarse count $n_{\mathrm{c}}$ drawn from the coarse counts (4 and 5), with prediction $p_{\mathrm{c}}$.

With $\mathrm{sg}$ the stop-gradient (the teacher's distribution enters as a constant), the microbatch's loss is

$$\mathcal{L} = \ell_{\mathrm{f}} + \Omega + \lambda E_{\mathrm{f}} + w \ell_{\mathrm{c}} + \beta \mathrm{KL}\big(\mathrm{sg}(p_{\mathrm{f}}) \Vert p_{\mathrm{c}}\big),$$

averaged over the microbatch's tokens. Here:

- $\Omega$ is the regularisers SR2-NP-L8-LN0 trains with: the $V$ regulariser, the context-channel coupling term and the register repulsion.
- $E_{\mathrm{f}}$ is the fine walk's kinetic energy (§1.6). Its weight $\lambda$ is 0 in arm KB and 0.03 in arm KB-KE.
- $w = 0.3$ is the coarse walk's weight on the text.
- $\beta = 1$ is the weight of the divergence from the teacher, raised linearly from 0 over the branch's first 1,000 steps (`KNOB_KL_RAMP_STEPS`).

The code is Cell 6's `forward_with_vreg` (the fine walk, with `keep_logits`) and `knob_coarse_loss` (the coarse walk). The divergence is the mean over tokens of

$$\sum_{v} p_{\mathrm{f}}(v) \big(\log p_{\mathrm{f}}(v) - \log p_{\mathrm{c}}(v)\big),$$

computed from the fine walk's log-probabilities after `.detach()`.

## 1.5 Calibration

- A walk's prediction $p$ is **calibrated** if $\mathbb{E}[e_{y} \mid p] = p$: among the tokens where the walk predicts $p$, the next token is distributed as $p$. The data's own conditional $q$ is calibrated, and so is any prediction that minimises the expected cross-entropy over a class closed under recalibration.
- **Joint calibration** of a reference walk $r$ relative to another walk $n$ is the stronger condition that the next token's expected one-hot vector, given both $p_{r}$ and $p_{n}$, is still $p_{r}$. Knowing the other walk's prediction as well tells nothing more about the next token.
- **Top-1 calibration** is the coarse version that can be measured. The confidence is $\max_{v} p(v)$ and the accuracy is 1 if the top token is $y$ and 0 otherwise. Tokens are sorted into 15 equal-width confidence bins. The **expected calibration error** is the token-weighted mean, over the bins, of the absolute difference between the bin's mean accuracy and its mean confidence.
- The **calibration term** of walk $n$ against reference $r$ is defined per token in [part 3](03_The_Coarse_Fine_Gap_and_Calibration.md):

$$\mathrm{CAL}(n \mid r) = \sum_{v} \big(e_{y}(v) - p_{r}(v)\big) \big(\log p_{r}(v) - \log p_{n}(v)\big) .$$

## 1.6 Kinetic quantities

Per token, over the walk's $N$ steps after layer 0:

$$E = \sum_{i=1}^{N} \frac{\lVert \Delta h_{i} \rVert^{2}}{d \tau_{N}}, \qquad E_{\mathrm{end}} = \frac{\lVert h_{N} - h_{0} \rVert^{2}}{d S}, \qquad E_{\mathrm{exc}} = \sum_{i=1}^{N} \frac{\lVert \Delta h_{i} - \bar{\Delta} \rVert^{2}}{d \tau_{N}}, \qquad S_{2} = \sum_{i=1}^{N-1} \frac{\lVert \Delta h_{i+1} - \Delta h_{i} \rVert^{2}}{d} .$$

- $E$ is the **kinetic energy** of the walk, the discrete form of $\int \lVert \dot{h} \rVert^{2} ds$ (Finlay et al. 2020), per coordinate. It is exactly what the model records with `depth_walk_kinetic` and what arm KB-KE penalises.
- $E_{\mathrm{end}}$ is the **endpoint term**: the kinetic energy of a straight walk at constant speed between the same endpoints.
- $E_{\mathrm{exc}}$ is the **excess**: the spread of the step displacements about their mean.
- $S_{2}$ is the sum of the squared **second differences** of the positions, the discrete acceleration.
- The **straightness** of a walk is the ratio of $E_{\mathrm{end}}$ to $E$, at most 1.

## 1.7 Orders and expansions

- The family of walks has **order** $p \gt 0$ at a context $x$ if its end states approach the flow's as a power of the step:

$$W_{N}(x) = \Phi(x) + C(x) \tau_{N}^{p} + o(\tau_{N}^{p}) \qquad (N \to \infty),$$

with an **error coefficient** $C(x)$, one vector per token, not identically zero. For a smooth vector field the trained integrator, a symmetric splitting with exact linear parts, has $p = 2$ (Hairer, Lubich and Wanner 2006, §II.5). Stiffness ($\omega \tau$ of order one on the modes left in the kick) and the piecewise smoothness of §1.2 lower the order seen at practical steps.

- The **logit error coefficient** is $a = J_{R} C$, with $J_{R}$ the readout's Jacobian at the flow's end state. To first order, the logits at count $N$ are $z_{\infty} + a \tau_{N}^{p}$, where $z_{\infty}$ are the flow's.
- The **relative end-state distance** of count $N$ from count $M$ is, per token, with the superscript naming the walk,

$$D(N, M) = \frac{\lVert h_{N}^{(N)} - h_{M}^{(M)} \rVert}{\lVert h_{M}^{(M)} \rVert} .$$

## 1.8 Deployment risk and Pareto optimality

- A **deployment distribution** $\pi$ gives the share $\pi_{N} \ge 0$ of inference requests run at count $N$.
- The **deployment risk** of parameters $\theta$ is the expected loss under it:

$$R_{\pi}(\theta) = \sum_{N} \pi_{N} \mathrm{CE}_{N}(\theta) .$$

- Parameters $\theta$ are **Pareto optimal** over a set of counts if no $\theta'$ has a loss at least as low at every count and strictly lower at one.
