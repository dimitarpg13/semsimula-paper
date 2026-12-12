# 6. Optimality and Efficiency

Part 6 of [The Theory of the Depth Knob](README.md). Previous: [5. The kinetic penalty](05_The_Kinetic_Penalty.md). Next: [7. The check on the plain arm](07_The_Check_on_the_Plain_Arm.md).

**What this part is (2026-12-12).** The question that started this note: can it be proved that training for a higher perplexity at lower step counts and a lower one at higher counts is optimal or efficient in some sense? This part gives the senses in which it can, and lists what cannot be proved. §6.6 answers the question in brief.

## Contents

- [6.1 Deployment risk and Pareto optimality](#61-deployment-risk-and-pareto-optimality)
- [6.2 The knob's gradient: a risk plus a teacher bias](#62-the-knobs-gradient-a-risk-plus-a-teacher-bias)
- [6.3 The variance the teacher removes](#63-the-variance-the-teacher-removes)
- [6.4 Using the knob: the best deployment mix](#64-using-the-knob-the-best-deployment-mix)
- [6.5 What cannot be proved](#65-what-cannot-be-proved)
- [6.6 The answer in brief](#66-the-answer-in-brief)

## 6.1 Deployment risk and Pareto optimality

A model that will run at several counts has one loss per count, so "optimal" needs a sense for vectors of losses. Two standard ones (Miettinen 1999; Boyd and Vandenberghe 2004, §4.7) are the deployment risk and Pareto optimality of §1.8.

**Proposition 9 (scalarisation).**

1. If every weight $\pi_{N}$ is positive on a set of counts, every minimiser of the deployment risk $R_{\pi}$ is Pareto optimal over that set.
2. Conversely, if the set of achievable loss vectors, enlarged by everything above them, is convex, every Pareto optimal parameter minimises $R_{\pi}$ for some weights $\pi \ge 0$.

**Proof.** (1) A parameter that dominated the minimiser would have a loss at least as low at every count and strictly lower at one, so a strictly lower risk, since every weight is positive. (2) A Pareto optimal loss vector lies on the boundary of the enlarged set; when the set is convex, a supporting hyperplane there has a non-negative normal, which is a set of weights, and the vector minimises the risk with those weights. $\square$

The convexity in (2) does not hold for a neural network in general, so some Pareto optimal models may be reachable by no choice of weights. Part (1) is the useful direction: **minimising a deployment risk with positive weights never produces a model that another model beats at every count.**

Seen this way:

- **Variable-step training** minimises $R_{\pi}$ with $\pi$ the draw's probabilities, in expectation over the draw.
- **Training at one count** minimises a risk concentrated on that count. It is Pareto optimal for nothing else, and the refinement penalty of Corollary 5a is the price.
- **The knob** minimises almost a risk: §6.2.

Nothing in this sense asks for a worse loss at fewer steps. The ordering is a consequence of what the walks can represent (Corollary 2a and §4.5), not a target.

## 6.2 The knob's gradient: a risk plus a teacher bias

Write $J_{\mathrm{c}} = \partial z_{\mathrm{c}} / \partial \theta$ for the coarse walk's logit Jacobian, a function of the context. Leave out the regularisers and the kinetic penalty, which are the same in the comparison.

**Proposition 10 (gradient).** The knob objective's expected gradient is the gradient of the deployment risk with weights 1 on the fine count and $w + \beta$ on the coarse counts, plus a bias:

$$\mathbb{E}\big[\nabla_{\theta} \mathcal{L}\big] = \nabla_{\theta} \big[\mathrm{CE}_{\mathrm{f}} + (w + \beta) \mathrm{CE}_{\mathrm{c}}\big] + \beta \mathbb{E}\big[J_{\mathrm{c}}^{\top} (q - p_{\mathrm{f}})\big] .$$

**Proof.** By Proposition 1 the coarse term's gradient at the coarse logits is $(w + \beta)(p_{\mathrm{c}} - \tilde{q})$, which equals

$$(w + \beta)(p_{\mathrm{c}} - e_{y}) + \beta (e_{y} - p_{\mathrm{f}}) .$$

The first part is the gradient of $(w + \beta) \ell_{\mathrm{c}}$. Chain the second through $J_{\mathrm{c}}$, and average the next token first: $J_{\mathrm{c}}$ and $p_{\mathrm{f}}$ depend on the context only, so $e_{y}$ averages to $q$. $\square$

At the screen's weights the risk is fine : coarse = 1 : 1.3. The bias is the teacher's error, $q - p_{\mathrm{f}}$, read through the directions in which the parameters move the coarse logits. With the teacher fixed, it is the gradient of $-\beta$ times the calibration term of the coarse walk against the fine one (§3.1), taken through the coarse walk alone. It vanishes when the teacher is the data's conditional, and more generally when the teacher's residual is uncorrelated with every coarse logit direction the parameters can reach. Otherwise it pulls the coarse walk toward the teacher's errors, by the share $\beta / (w + \beta) = 0.77$ of its target that the teacher holds (§2.2).

So the knob is the deployment risk for the mix 1 : 1.3, with a bias toward agreement. Where the bias is zero, its stationary points are those of a risk, and its global minima Pareto optimal over the fine and coarse counts (Proposition 9). Where it is not, the knob trades some of the coarse walks' own loss for agreement with the fine walk.

## 6.3 The variance the teacher removes

The bias buys something. In a given context the next token is random, and so is every gradient that reads it.

**Proposition 11 (variance).** In a given context, the coarse term's gradient at the coarse logits has $\rho^{2}$ times the covariance of the gradient of $(w + \beta) \ell_{\mathrm{c}}$, with $\rho = w / (w + \beta)$. Measured against the risk's conditional mean gradient $(w + \beta)(p_{\mathrm{c}} - q)$, its mean squared error is the smaller of the two if and only if

$$\beta \lVert q - p_{\mathrm{f}} \rVert^{2} \lt (2 w + \beta) \big(1 - \lVert q \rVert^{2}\big) .$$

**Proof.** The coarse term's gradient is

$$w (p_{\mathrm{c}} - e_{y}) + \beta (p_{\mathrm{c}} - p_{\mathrm{f}}) .$$

Only $e_{y}$ is random given the context, with covariance $\mathrm{diag}(q) - q q^{\top}$, so the covariance is $w^{2}$ times that, against $(w + \beta)^{2}$ times it for the plain term. For the error: the knob's gradient minus the risk's mean is $w (q - e_{y}) + \beta (q - p_{\mathrm{f}})$, whose mean square is $w^{2} (1 - \lVert q \rVert^{2}) + \beta^{2} \lVert q - p_{\mathrm{f}} \rVert^{2}$, since $e_{y} - q$ has mean zero and mean square $1 - \lVert q \rVert^{2}$. The plain term's is $(w + \beta)^{2} (1 - \lVert q \rVert^{2})$. Compare. $\square$

At the screen's weights $\rho^{2} = 0.053$: the coarse term's gradient carries about 5 per cent of the conditional variance of a text-only coarse gradient of the same weight. The condition reads $\lVert q - p_{\mathrm{f}} \rVert^{2} \lt 1.6 (1 - \lVert q \rVert^{2})$. The left side is at most 2. The right side is large unless the next token is nearly certain. So the teacher's gradient is closer to the risk's than the text's is, except where the next token is nearly determined and the teacher is far from it.

This is the statistical case for distillation that Menon et al. (2021) make: a teacher's distribution in place of the one-hot label lowers the variance of the empirical risk, at the cost of a bias that grows with the teacher's distance from the data's conditional. Here the teacher and the student share their weights, so the variance the teacher removes is also variance removed from the fine walk's own parameters.

## 6.4 Using the knob: the best deployment mix

If the trained model's losses at the counts are known, the knob's use at inference is a small optimisation. Let a request at count $N$ cost $c_{N}$, for instance $N + 1$ layer steps. Under a budget $B$ on the average cost per request, choose the shares $\pi$ to minimise the average loss.

**Proposition 12 (two counts suffice).** For any budget between the cheapest and the dearest count, an optimal deployment mix uses at most two counts. They are adjacent vertices of the lower convex hull of the points $(c_{N}, \mathrm{CE}_{N})$, and the optimal average loss is that hull's value at $B$. A count whose point lies above the hull is never used.

**Proof.** The problem is a linear programme in $\pi$ with two constraints besides $\pi \ge 0$: the shares sum to one, and the average cost is at most $B$. A basic optimal solution has at most two positive shares. The set of achievable pairs of average cost and average loss is the convex hull of the points, so the optimum lies on its lower boundary. $\square$

This is the sense in which the shape of the curve matters for efficiency. A loss that falls with the count and is convex in the cost puts every count on the hull, and the knob then gives a continuum of cost–quality trade-offs from one set of weights. A count whose loss is no better than a mix of its neighbours, or a count above the fine one that pays a refinement penalty (§4.3), is a wasted setting of the knob.

**Training cost.** The knob makes all counts from one run. A knob step costs about 2.6 plain steps ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §7: 9.18 s on a 40 GB A100). Separate single-count models at 4, 5, 7 and 14 steps would cost about $(4 + 5 + 7 + 14) / 7 = 4.3$ plain runs, and give four sets of weights with the refinement penalty of Corollary 5a between their counts. This is the argument once-for-all networks make for width (Cai et al. 2020).

## 6.5 What cannot be proved

- **That the fine walk beats the trained walk (KB2).** The walks at 7 and at 14 steps are different functions of the same weights. Neither class of functions contains the other, so no argument from the objective says the best 14-step model beats the best 7-step one. One reason it might not: the flow over the span is invertible, as the flow of any Lipschitz system is, and a walk of a few large steps need not be. Finer walks therefore approach a class that is, in that respect, smaller (Dupont et al. 2019 make the point for first-order systems; the velocity here augments the state, which relaxes it, as Norcliffe et al. 2020 show for second-order systems). Whether trained residual stacks behave as discretisations of a flow at all depends on how they are trained (Sander et al. 2022).
- **That the coarse walks can stay close (KB3, KB4).** Corollary 3a interpolates the divergence only in the asymptotic regime, and Proposition 8 bounds the coarse–fine gap with constants that are not measured. Whether 4 steps can represent what 14 do is a capacity question.
- **Anything at 4 and 5 steps that rests on the expansion.** Part 7 finds no single order across the counts (§7.7). Corollary 5a's parabola describes the measured penalties at 4 and 5 steps (§7.3), but as a fit, not a proof (§4.6).
- **What the optimiser reaches.** Every statement here is about an objective, its gradient or its optima. None says where Adam, from SR2-NP-L8-LN0's step 22,500, gets in 10,000 steps.
- **The stylised model's knob prediction (Corollary 5c).** It rests on Assumption A2, which no real network satisfies.

## 6.6 The answer in brief

- **Training the coarse walks to be worse is not optimal in any sense here, and the knob does not do it.** Minimising a deployment risk with positive weights is Pareto optimal (Proposition 9), and the knob is such a risk, fine : coarse = 1 : 1.3, plus a bias toward the teacher (Proposition 10).
- **The ordering is a consequence, with an exact form.** A coarse walk is worse than the fine one by exactly its divergence from it whenever the fine walk is jointly calibrated relative to it (Corollary 2a), and the objective trains that divergence directly. The ordering fails only where the coarse walk knows something the fine walk does not (Corollary 2d), which the text share makes possible (Corollary 2e).
- **The knob is efficient in three precise senses.** The teacher removes 95 per cent of the coarse gradient's conditional variance (Proposition 11). One run gives all counts, at 2.6 plain steps per step against 4.3 plain runs for four separate models (§6.4). At inference, every count on the lower convex hull of cost against loss is a useful setting, and two adjacent ones suffice for any budget (Proposition 12).
- **"More steps give a little back" is not something the objective rewards above the fine count.** Every text term rewards a negative slope (§4.3). The divergence term caps the slope's size (Corollary 4c) and flattens the curve, so the best the knob can do there is a small penalty.
- **Whether the walks are good enough to make the ordering hold with small gaps is empirical.** That is what arms KB and KB-KE measure.
