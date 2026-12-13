# 4. Monotone in the Count

Part 4 of [The Theory of the Depth Knob](README.md). Previous: [3. The coarse–fine gap and calibration](03_The_Coarse_Fine_Gap_and_Calibration.md). Next: [5. The kinetic penalty](05_The_Kinetic_Penalty.md).

**What this part is (2026-12-12).** Part 3 compared two walks. This part asks how the loss behaves across the whole range of counts, when the walks discretise one continuous system (§1.2) and the step is small enough for the error to be a power of the step. Three results follow:

- The divergence from any reference walk grows with the distance of the error scales, so training at the coarse and fine counts bounds every count between them.
- Whether the loss keeps falling with the count is decided by one number, the slope $b$ of the loss in the error. Nothing in the objective makes it positive.
- In a stylised model where training can steer the discretisation error freely, the best count of a model trained at one count is that count, and that of a variable-step model lies inside its draw. Both match what was measured. The same model says what the knob would need.

None of it covers 4 or 5 steps unless the expansion holds there, which [part 7](07_The_Check_on_the_Plain_Arm.md) tests.

## Contents

- [4.1 The asymptotic regime](#41-the-asymptotic-regime)
- [4.2 The divergence from a reference walk](#42-the-divergence-from-a-reference-walk)
- [4.3 The loss along the counts](#43-the-loss-along-the-counts)
- [4.4 The error as a resource: a stylised model](#44-the-error-as-a-resource-a-stylised-model)
- [4.5 What the stylised model says about the knob](#45-what-the-stylised-model-says-about-the-knob)
- [4.6 Outside the asymptotic regime](#46-outside-the-asymptotic-regime)

## 4.1 The asymptotic regime

**Assumption A1 (expansion).** The flow $\Phi$ exists on the contexts of interest, the readout is twice differentiable at its end states, and the walks have an order $p$ with error coefficient $C$ (§1.7). Write the **error scale** of count $N$ as

$$u_{N} = \tau_{N}^{p} = (7 / N)^{p} ,$$

so that, with the logit error coefficient $a = J_{R} C$ of §1.7,

$$z_{N} = z_{\infty} + a u_{N} + o(u_{N}) .$$

The error scale falls as the count grows and is zero at the flow. For the fine count 14 and the coarse counts 4 and 5, at $p = 1$ it is 0.5, 1.75 and 1.4; at $p = 2$, 0.25, 3.06 and 1.96.

**Assumption A1′ (leading order exact).** Where a statement needs the loss to second order, the remainder is dropped, and the logits at each count involved are exactly $z_{\infty} + a u_{N}$. This is a model, not a theorem; §4.6 says when it fails.

Two numbers summarise the error coefficient's effect on the loss at the flow:

$$b = \mathbb{E}\big[(p_{\infty} - e_{y})^{\top} a\big] = \mathbb{E}\big[(p_{\infty} - q)^{\top} a\big], \qquad \kappa = \mathbb{E}\big[a^{\top} F(z_{\infty}) a\big] \ge 0 .$$

The **slope** $b$ is the derivative of the expected loss along the error; the second form follows because $a$ depends on the context only, so the next token can be averaged first. The **curvature** $\kappa$ is the error's size in the Fisher metric, the metric of §1.3. Note what the second form of $b$ says: if the flow predicted the data's conditional exactly, $b$ would be zero. The error can only help where the flow is wrong.

## 4.2 The divergence from a reference walk

**Proposition 3 (divergence across counts).** Under A1, for any two counts $M$ and $N$,

$$\mathbb{E}\big[\mathrm{KL}(p_{M} \Vert p_{N})\big] = \tfrac{1}{2} (u_{N} - u_{M})^{2} \kappa + o\big(\max(u_{M}, u_{N})^{2}\big) .$$

**Proof.** The logits differ by $\delta$, which is $a (u_{N} - u_{M})$ up to a remainder small against the larger of the two error scales. The divergence between the predictions of two logit vectors is $\tfrac{1}{2} \delta^{\top} F(z_{M}) \delta + O(\lVert \delta \rVert^{3})$ (§1.3), and $F(z_{M})$ differs from $F(z_{\infty})$ by $O(u_{M})$. Take the expectation. $\square$

The divergence from a reference walk is therefore V-shaped in the error scale, zero at the reference and growing as the square of the distance on either side. In particular the divergence from the flow, with $M \to \infty$, grows as $u_{N}^{2}$ and falls monotonically with the count.

**Corollary 3a (interpolation).** Take the fine walk as the reference. For every count $N$ between the coarse count $n_{\mathrm{c}}$ and the fine count $n_{\mathrm{f}}$, to leading order,

$$\mathbb{E}\big[\mathrm{KL}(p_{\mathrm{f}} \Vert p_{N})\big] = \left( \frac{u_{N} - u_{\mathrm{f}}}{u_{\mathrm{c}} - u_{\mathrm{f}}} \right)^{2} \mathbb{E}\big[\mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}})\big] \le \mathbb{E}\big[\mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}})\big] .$$

The objective trains the divergence at 4 and 5 steps down directly (§3.5). The bound then carries over to 7 and 10 steps, which the objective never runs. At 7 steps and $p = 1$ the factor is $(1 - 0.5)^{2} / (1.75 - 0.5)^{2} = 0.16$ against the count of 4; at $p = 2$ it is 0.07. The interpolation is the reason two coarse counts and one fine count can stand for the whole range. On the trained arm it fails at 7 steps ([part 9](09_The_Check_on_Arm_KB.md), §9.4).

**Corollary 3b (the order can be read from the end states).** The end states obey the same expansion as the logits, with $C$ in place of $a$, so the relative end-state distance from a reference count $M$ (§1.7) is

$$D(N, M) = \frac{\lVert C \rVert}{\lVert h \rVert} \lvert u_{N} - u_{M} \rvert + o(\cdot) .$$

Against a far-refined reference such as $M = 56$, the logarithm of $D$ is linear in $\log \tau_{N}$ with slope $p$, as long as $u_{M}$ is small against $u_{N}$. By Proposition 3 the square root of the divergence behaves the same way. Part 7 fits $p$ both ways, and reads the local slope between successive counts to see where the straight line starts.

## 4.3 The loss along the counts

**Proposition 4 (the slope decides).** Under A1, the expected loss at count $N$ is $\mathrm{CE}\_{\infty} + b u_{N}$ up to a remainder small against $u_{N}$. Under A1′, to second order,

$$\mathrm{CE}_{N} = \mathrm{CE}_{\infty} + b u_{N} + \tfrac{1}{2} \kappa u_{N}^{2} .$$

**Proof.** Expand $\ell(z_{\infty} + a u)$ in $u$: the gradient of the loss in the logits is $p - e_{y}$ and its Hessian $F$ (§1.3). Take the expectation. $\square$

Under A1′ the loss is a parabola in the error scale, with its minimum at

$$u^{\ast} = -b / \kappa .$$

Everything about the order of the counts follows from where $u^{\ast}$ sits.

**Corollary 4a (the full knob).** The loss falls with the count at every count, down to the flow, if and only if $b \ge 0$. Then $u^{\ast} \le 0$, and the parabola rises on all of $u \gt 0$. This is the knob in the screen's sense: "more steps give a little back", at every count.

**Corollary 4b (the trained range).** The loss falls with the count over the trained range, from the coarse count to the fine one, if and only if $u^{\ast} \le u_{\mathrm{f}}$, that is $b + \kappa u_{\mathrm{f}} \ge 0$. The coarse walk is worse than the fine walk if and only if

$$b \gt -\tfrac{1}{2} \kappa (u_{\mathrm{c}} + u_{\mathrm{f}}) .$$

When $0 \lt u^{\ast} \lt u_{\mathrm{f}}$, the best count lies above the fine count. The loss still falls from the fine count to that count, then rises toward the flow: a refinement penalty above the fine count, of

$$\mathrm{CE}_{\infty} - \mathrm{CE}_{\mathrm{f}} = -b u_{\mathrm{f}} - \tfrac{1}{2} \kappa u_{\mathrm{f}}^{2}$$

at the flow, positive when $b \lt -\tfrac{1}{2} \kappa u_{\mathrm{f}}$.

**Corollary 4c (the divergence bounds the slope).** Let $K^{2} = \mathbb{E}[\chi^{2}(q \Vert p_{\infty})]$, where $\chi^{2}(q \Vert p) = \sum_{v} (q(v) - p(v))^{2} / p(v)$ is the chi-square distance of the data's conditional from the flow's prediction. Then

$$\lvert b \rvert \le K \sqrt{\kappa}, \qquad \text{and under A1 with } n_{\mathrm{c}} \lt n_{\mathrm{f}}, \qquad \lvert b \rvert \le K \frac{\sqrt{2 \mathbb{E}[\mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}})]}}{u_{\mathrm{c}} - u_{\mathrm{f}}} \big(1 + o(1)\big) .$$

**Proof.** Write $r = p_{\infty} - q$, which sums to zero, and $G = \mathrm{diag}(1 / p_{\infty})$. Since $F G r = r - p_{\infty} (\mathbf{1}^{\top} r) = r$, the slope's integrand is $r^{\top} a = (G r)^{\top} F a$. Cauchy–Schwarz in the semi-inner product of $F$ gives $\lvert r^{\top} a \rvert \le \sqrt{r^{\top} G F G r} \sqrt{a^{\top} F a}$, and $r^{\top} G F G r = r^{\top} G r = \chi^{2}(q \Vert p_{\infty})$. Cauchy–Schwarz again over the contexts gives the first bound; Proposition 3 with $M = n_{\mathrm{f}}$, $N = n_{\mathrm{c}}$ substitutes for $\kappa$ in the second. $\square$

So the divergence the coarse term trains down caps the slope, in either direction, and with it the refinement penalty above the fine count, at most $\lvert b \rvert u_{\mathrm{f}}$ to first order. The cap is in units of $K$, the flow's chi-square distance from the data, which is not known. Equality in Cauchy–Schwarz needs $a$ proportional to $G (q - p_{\infty})$ in every context with one constant: an error coefficient that is a natural-gradient step toward the data. §4.4 asks what happens when training can make it so.

**Nothing in the objective rewards $b \gt 0$.** Every text term of the objective, the fine walk's and the coarse walk's share, is a loss at a positive error scale, and to first order it contributes $b u$. Lowering $b$ lowers all of them. The divergence term depends on $\kappa$ only and is indifferent to the sign of $b$. The objective can therefore shrink $\lvert b \rvert$, through $\kappa$, but it pushes the sign of $b$ only one way, toward the refinement penalty.

## 4.4 The error as a resource: a stylised model

**Assumption A2 (free error).** Training can change the error coefficient $a$ in every context without changing the flow's predictions. The flow's loss, and $K$, are then fixed, and training chooses $a$ to minimise its objective.

A2 is the extreme case of a model that uses its own discretisation error as a correction. It is not true of a real network, where the flow and its error are made by the same weights. It is useful because the answer is explicit and two of its consequences can be checked against runs.

**A general objective.** Under A1′, an objective that puts text weights $\pi_{i} \ge 0$ on walks at error scales $u_{i}$, plus divergence weights $\beta_{j}$ between pairs of walks at scales $u_{j}$ and $u_{j}^{\prime}$, is, up to a constant independent of $a$,

$$J(a) = b T + \tfrac{1}{2} \kappa Q, \qquad T = \sum_{i} \pi_{i} u_{i}, \qquad Q = \sum_{i} \pi_{i} u_{i}^{2} + \sum_{j} \beta_{j} (u_{j} - u_{j}^{\prime})^{2} .$$

**Proposition 5 (the free-error optimum).** Under A1′ and A2, with $T \gt 0$, the minimum of $J$ over $a$ is reached at

$$\sqrt{\kappa^{\ast}} = \frac{K T}{Q}, \qquad b^{\ast} = -\frac{K^{2} T}{Q}, \qquad u^{\ast} = -\frac{b^{\ast}}{\kappa^{\ast}} = \frac{Q}{T} .$$

**Proof.** For a given $\kappa$, $J$ is smallest at the most negative slope Corollary 4c allows, $b = -K \sqrt{\kappa}$, reached with $a$ along $G (q - p_{\infty})$. Then $J = -K T \sqrt{\kappa} + \tfrac{1}{2} Q \kappa$, a quadratic in $\sqrt{\kappa}$ with its minimum at $K T / Q$. $\square$

The trained model's loss against the error scale is then the parabola of Proposition 4 with its minimum at $u^{\ast} = Q / T$. Three schemes:

**Corollary 5a (one count).** Training at one count $u_{0}$ alone gives $T = u_{0}$ and $Q = u_{0}^{2}$, so $u^{\ast} = u_{0}$. The model's best count is its trained count, and every other count, finer or coarser, is worse. The penalty at the flow is $K^{2} / 2$. This is what every model trained at one count shows when refined over the whole stack ([Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md)). On the knob's own walk with the velocity rebuilt (§1.2, property 4), SR2-NP-L8-LN0 at step 22,500 pays 0.265 and 0.067 nats at 4 and 5 steps, nothing at 7, and 0.021, 0.029, 0.033, 0.043 and 0.055 at 10, 14, 21, 28 and 56 ([part 7](07_The_Check_on_the_Plain_Arm.md), §7.3). The shape matches: best at the trained count, worse on either side. So does the size, at $p = 2$: the parabola centred on the trained count through the penalty at 14 steps gives 0.221, 0.048, 0.014, 0.041, 0.046 and 0.050 at the other counts, within 35 per cent of every measured value, and 0.052 at the flow. At $p = 1$ it misses by factors of two to four. The walks the screen's baseline measured ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §5.1), with 2.365 nats at 28 steps, carried the velocity fault and are not walks of one system.

**Corollary 5b (variable steps).** Training at counts drawn with probabilities $\pi_{i}$ gives

$$u^{\ast} = \frac{\sum_{i} \pi_{i} u_{i}^{2}}{\sum_{i} \pi_{i} u_{i}} ,$$

a weighted mean of the trained scales with weights $\pi_{i} u_{i}$. The best count lies inside the draw. For the probe's uniform draw from 8, 12 and 16 steps over a span of 8, it lies at about 10 steps for $p = 1$ and about 9 for $p = 2$. The probe's best was at 12, "the middle of the draw" in its own words ([The_Variable_Step_Branch_Probe.md](../The_Variable_Step_Branch_Probe.md), §5): inside the draw, as predicted, a little finer than the stylised value. The comparison is qualitative: the probe's model projects after every step, so its walks at different counts are not discretisations of one system (§1.2).

**Corollary 5c (the knob).** For the knob, with the fine walk at text weight 1, the coarse walks at text weight $w$, and the divergence weight $\beta$ between each coarse walk and the fine one,

$$T = u_{\mathrm{f}} + w \bar{u}_{\mathrm{c}}, \qquad Q = u_{\mathrm{f}}^{2} + w \overline{u_{\mathrm{c}}^{2}} + \beta \overline{(u_{\mathrm{c}} - u_{\mathrm{f}})^{2}},$$

with the bars averaging over the coarse counts drawn. Then

$$Q - T u_{\mathrm{f}} = w \overline{u_{\mathrm{c}} (u_{\mathrm{c}} - u_{\mathrm{f}})} + \beta \overline{(u_{\mathrm{c}} - u_{\mathrm{f}})^{2}} \gt 0 ,$$

so $u^{\ast} \gt u_{\mathrm{f}}$: with a free error, the best count lies below the fine count, and the coarse walks end up at least as good as the fine one. The divergence weight shrinks the error, $\sqrt{\kappa^{\ast}} \propto 1 / Q$, and flattens the whole curve, but it moves the minimum toward the coarse end, not the fine one.

![Left: the loss against the count in the quadratic model of Proposition 4, for four values of the slope b at a fixed curvature, with the coarse counts 4 and 5 and the fine count 14 marked; right: the free-error optimum of Proposition 5 for one count at 7, a variable-step draw from 7, 10 and 14, and the knob with coarse counts 4 and 5, fine count 14, w 0.3 and beta 1](../../figures/depth_knob_theory/kt_stylised.png)

**Figure 4.1.** Stylised model, not measured. Left: Proposition 4's parabola at $p = 1$ and $\kappa = 1$, for slopes on either side of the thresholds of Corollaries 4a and 4b. Right: Proposition 5's optimum at $p = 1$, in units of $K^{2}$, for three training schemes on the knob's span of 7. The variable-step draw is illustrative; no such arm was trained on the plain arm.

## 4.5 What the stylised model says about the knob

The free-error model reproduces the two schemes already measured and predicts that the knob's objective, by itself, does not put the fine walk ahead. The reason is visible in $J$: every text term rewards a helpful error, the coarse walk's most of all because its error scale is largest, and the divergence term only limits the error's size.

So the ordering the knob wants comes from where A2 fails. Split the error coefficient into a part training can steer and a part it cannot: the discretisation error that a coarse step makes whatever the weights. Suppose the fixed part carries no slope and is orthogonal to the steered part in the Fisher metric, with curvature $\kappa_{n}$. The steered part's optimum is unchanged, and the parabola's minimum moves to $u^{\ast} = -b^{\ast} / (\kappa^{\ast} + \kappa_{n})$. The condition of Corollary 4b, $u^{\ast} \le u_{\mathrm{f}}$, becomes

$$\kappa_{n} \ge \frac{K^{2} T}{Q} \left( \frac{1}{u_{\mathrm{f}}} - \frac{T}{Q} \right) .$$

The fixed error must exceed a threshold, and the threshold falls roughly as $1 / Q$, so as $1 / \beta$ once the divergence term dominates $Q$. Two conclusions, both stylised:

- **The knob relies on the coarse walk's error being mostly a cost, not a correction.** That is a statement about the network's capacity at 4 and 5 steps, which no argument here establishes ([part 6](06_Optimality_and_Efficiency.md), §6.5).
- **A larger divergence weight makes the ordering easier,** by shrinking the error training can use. It also flattens the curve, so the fine walk's lead over the coarse walks, and the refinement penalty above the fine count, both shrink. KB4 (a gap of at most 0.10 nats between 4 and 14 steps) and KB5 (21 steps within 0.05 nats of 14) are calls on that flatness.

Above the fine count the picture does not change: the objective trains no count there, $b \lt 0$ at the optimum, and the loss rises toward the flow once the count passes $u^{\ast}$. "More steps give a little back" can hold only up to $u^{\ast}$.

## 4.6 Outside the asymptotic regime

At 4 steps a step covers 1.75 layers. Three things can break A1 there, and a fourth anywhere between the trained counts.

- **Stiffness.** The trained integrator solves the stiff modes of $V_{\theta}$'s quadratic exactly, but the kick on the remaining force is explicit. Where $\omega \tau$ on a mode left in the kick is of order one, the error is not a power of the step ([The_Flow_Gap_Bound.md](../The_Flow_Gap_Bound.md), §2).
- **Switches.** The top-k selections in the context channels change discontinuously with the states. A step that crosses a switch commits a local error of first order in the step, not of third. If a token crosses a fixed number of switches over the span, the global order falls to 1 however smooth the rest is. The kinks of the interpolated depth code are milder: a second-order step loses one order locally at each kink, and with seven kinks the global order stays 2.
- **Large errors.** Proposition 3 and Corollary 3a are second-order expansions of the divergence. When the coarse walk's divergence from the fine one is of order one nat, the quadratic is a poor approximation, and the interpolation bound holds only as far as the measured divergences show it.
- **Training at chosen counts.** A1 gives every count's error one coefficient. The objective drives the error down at the counts it draws, and nothing makes the error between the draws follow the same expansion. On arm KB, with divergences of about 0.02 nats, far from the large-error case, the divergence from the fine walk is 0.015 nats at 4 steps, 0.008 at 5 and 0.019 at 7: not monotone in the step, and above Corollary 3a's bound at 7 ([part 9](09_The_Check_on_Arm_KB.md), §9.4 and §9.6).

What survives at any count are the exact statements: Proposition 1 (the mixed target) and Proposition 2 with its corollaries (the gap). Part 7 (§7.7) reads the local orders on the plain arm: about 1 between 7 and 14 steps, falling to 0.5 to 0.7 between 14 and 56. No single power of the step fits both the divergences from the trained walk and those among the finer walks, and the second-order regime is not reached at any count read.
