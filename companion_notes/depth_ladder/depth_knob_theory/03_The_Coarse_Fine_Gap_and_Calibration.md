# 3. The Coarse–Fine Gap and Calibration

Part 3 of [The Theory of the Depth Knob](README.md). Previous: [2. The coarse term trains toward a mixed target](02_The_Coarse_Term_and_the_Mixed_Target.md). Next: [4. Monotone in the count](04_Monotone_in_the_Count.md).

**What this part is (2026-12-12).** The knob asks that fewer steps cost perplexity and more steps give it back. This part settles when the first half holds. The difference between two walks' losses is, token by token, a divergence that is never negative plus a calibration term that can have either sign. The calibration term is the slope of the loss along the line between the two walks' logits, and it averages to zero when the walk with more steps already knows everything the other one knows. [Part 7](07_The_Check_on_the_Plain_Arm.md) measures both terms on the plain arm.

## Contents

- [3.1 The decomposition](#31-the-decomposition)
- [3.2 The line between two walks](#32-the-line-between-two-walks)
- [3.3 Calibration of the reference alone](#33-calibration-of-the-reference-alone)
- [3.4 Why a walk trained on the text tends to calibration](#34-why-a-walk-trained-on-the-text-tends-to-calibration)
- [3.5 What the knob and variable-step training each train](#35-what-the-knob-and-variable-step-training-each-train)
- [3.6 How to read a measured calibration term](#36-how-to-read-a-measured-calibration-term)

## 3.1 The decomposition

Take two walks: a **reference** $r$, the one expected to be better (the fine walk, or the trained walk at 7 steps), and another walk $n$. They read the same tokens and share the readout.

**Proposition 2 (decomposition).** For every token,

$$\ell_{n} - \ell_{r} = \mathrm{KL}(p_{r} \Vert p_{n}) + \mathrm{CAL}(n \mid r), \qquad \mathrm{CAL}(n \mid r) = \sum_{v} \big(e_{y}(v) - p_{r}(v)\big) \big(\log p_{r}(v) - \log p_{n}(v)\big) .$$

**Proof.** The loss difference is $\log p_{r}(y) - \log p_{n}(y)$, which is the sum over $v$ of $e_{y}(v)$ times the log-ratio $\log p_{r}(v) - \log p_{n}(v)$. The divergence is the same sum with $p_{r}(v)$ in place of $e_{y}(v)$. Subtract. $\square$

**The same identity in logits.** Write $A(z) = \log \sum_{v} e^{z(v)}$ for the log-partition function, so that $\ell(z) = A(z) - z(y)$. Since the residual $e_{y} - p_{r}$ sums to zero over the vocabulary, the logits can replace the log-probabilities in the calibration term, and

$$\mathrm{KL}(p_{r} \Vert p_{n}) = A(z_{n}) - A(z_{r}) - p_{r}^{\top} (z_{n} - z_{r}), \qquad \mathrm{CAL}(n \mid r) = (e_{y} - p_{r})^{\top} (z_{r} - z_{n}) .$$

The divergence is the Bregman divergence of the convex function $A$ between the two walks' logits: what is left of $A(z_{n})$ after its tangent at $z_{r}$. The calibration term is the reference's residual, $e_{y} - p_{r}$, read along the difference of the logits.

**In expectation.** Averaging over tokens,

$$\mathrm{CE}_{n} - \mathrm{CE}_{r} = \mathbb{E}[\mathrm{KL}(p_{r} \Vert p_{n})] + \mathbb{E}[\mathrm{CAL}(n \mid r)] .$$

The first term is never negative, and zero only if the two walks predict the same everywhere. The second can have either sign. The ordering $\mathrm{CE}\_{n} \ge \mathrm{CE}\_{r}$ holds exactly when the calibration term's mean is at least minus the divergence's.

## 3.2 The line between two walks

**The line.** For a real number $\alpha$, blend the two walks' logits:

$$z(\alpha) = z_{n} + \alpha (z_{r} - z_{n}), \qquad p(\alpha) = \mathrm{softmax}(z(\alpha)) \propto p_{n}^{1 - \alpha} p_{r}^{\alpha}, \qquad f(\alpha) = \mathbb{E}\big[\ell(z(\alpha))\big] .$$

At $\alpha = 0$ the blend is walk $n$ and at $\alpha = 1$ the reference. Between them it is the normalised geometric mixture of the two predictions. Beyond 1 it extrapolates past the reference, away from walk $n$.

**Lemma 1 (slope and curvature).** With $\delta = z_{r} - z_{n}$, $f$ is convex, and

$$f^{\prime}(1) = -\mathbb{E}[\mathrm{CAL}(n \mid r)], \qquad f^{\prime\prime}(\alpha) = \mathbb{E}\big[\delta^{\top} F(z(\alpha)) \delta\big] \ge 0, \qquad \mathbb{E}[\mathrm{KL}(p_{r} \Vert p_{n})] = \int_{0}^{1} s f^{\prime\prime}(s) ds .$$

**Proof.** The gradient of $\ell(z) = A(z) - z(y)$ is $\mathrm{softmax}(z) - e_{y}$ and its Hessian is $F(z)$ (§1.3). Along the line, $f^{\prime}(\alpha) = \mathbb{E}[(p(\alpha) - e_{y})^{\top} \delta]$, which at $\alpha = 1$ is minus the mean of $(e_{y} - p_{r})^{\top} \delta$, that is, minus the calibration term by §3.1. Differentiating again gives the curvature, a quadratic form in the positive semidefinite $F$. Taylor's theorem with integral remainder, expanded at 1 and evaluated at 0, gives

$$f(0) = f(1) - f^{\prime}(1) + \int_{0}^{1} s f^{\prime\prime}(s) ds ,$$

and comparing with Proposition 2 in expectation, $f(0) - f(1) = \mathbb{E}[\mathrm{KL}] + \mathbb{E}[\mathrm{CAL}]$, identifies the integral with the divergence. $\square$

So the gap between two walks has two parts with two geometric meanings. **The calibration term is minus the slope of the loss at the reference, along the line toward the other walk. The divergence is the curvature integrated along the line.** The curvature is positive whenever the two walks' logits differ by more than a constant shift, which changes no prediction.

**Corollary 2a (joint calibration).** If the reference is jointly calibrated relative to walk $n$ (§1.5), then $\mathbb{E}[\mathrm{CAL}(n \mid r)] = 0$ and

$$\mathrm{CE}_{n} - \mathrm{CE}_{r} = \mathbb{E}[\mathrm{KL}(p_{r} \Vert p_{n})] \ge 0 .$$

*Proof.* The term $\log p_{r} - \log p_{n}$ is a function of the pair of predictions. Conditioning on the pair,

$$\mathbb{E}[\mathrm{CAL}] = \mathbb{E}\big[(\mathbb{E}[e_{y} \mid p_{r}, p_{n}] - p_{r})^{\top} (\log p_{r} - \log p_{n})\big] = 0 . \qquad \square$$

This is the log-loss case of a classical result on comparing forecasters: a calibrated forecaster whose forecasts already contain another's is at least as good under every proper scoring rule (DeGroot and Fienberg 1983). Here the ordering is quantitative: the coarse walk is worse by exactly its divergence from the fine walk, the quantity the coarse term trains down.

**Corollary 2b (the reference is the best of its side).** If no slight blend toward walk $n$ improves on the reference, that is $f^{\prime}(1) \le 0$, then $\mathbb{E}[\mathrm{CAL}] \ge 0$ and the gap is at least the divergence. A strictly positive calibration term then says that extrapolating past the reference, away from walk $n$, would lower the loss: the reference stopped short.

**Corollary 2c (equal losses).** If two walks have the same expected loss and their logits differ by more than a constant shift on a set of tokens of positive probability, some blend $\alpha$ in $(0, 1)$ has a lower loss than both, and $\mathbb{E}[\mathrm{CAL}] = -\mathbb{E}[\mathrm{KL}] \lt 0$.

*Proof.* $f$ is strictly convex under the assumption, and $f(0) = f(1)$, so $f$ is lower somewhere between. The second claim is Proposition 2 with the left side zero. $\square$

Two step counts with the same loss and different predictions are therefore never the best the model can do at either count: each knows something the other does not, and a blend of their logits beats both.

## 3.3 Calibration of the reference alone

Joint calibration is a strong condition. Calibration of the reference alone is weaker, and it does not settle the sign.

**Corollary 2d (calibrated reference).** If the reference is calibrated (§1.5), then with $g = \log p_{r} - \log p_{n}$,

$$\mathbb{E}[\mathrm{CAL}(n \mid r)] = \mathbb{E}\big[(e_{y} - p_{r})^{\top} \big(g - \mathbb{E}[g \mid p_{r}]\big)\big] = -\mathbb{E}\big[(e_{y} - p_{r})^{\top} \big(\log p_{n} - \mathbb{E}[\log p_{n} \mid p_{r}]\big)\big] .$$

*Proof.* The residual $e_{y} - p_{r}$ has mean zero given $p_{r}$, so its product with $\mathbb{E}[g \mid p_{r}]$, a function of $p_{r}$, has mean zero and can be subtracted. In the second form $\log p_{r}$ drops for the same reason, since it is a function of $p_{r}$. $\square$

The calibration term is then a covariance between the reference's residual and the part of the other walk's log-probabilities that the reference's prediction does not determine. It is negative when the other walk puts more probability than expected, given the reference, on exactly the tokens the reference under-predicts. That is the precise sense of "the coarse walk knows something the fine walk does not". Calibration of the reference makes the term a covariance; only the absence of that covariance, which joint calibration guarantees, makes it zero.

## 3.4 Why a walk trained on the text tends to calibration

For any walk with prediction $p$, write $c(p) = \mathbb{E}[e_{y} \mid p]$ for its **recalibration**, the distribution of the next token among the tokens where the walk predicts $p$. Conditioning the loss on $p$,

$$\mathrm{CE} = \mathbb{E}\big[\mathrm{CE}(c(p), p)\big] = \mathbb{E}\big[H(c(p))\big] + \mathbb{E}\big[\mathrm{KL}(c(p) \Vert p)\big] .$$

The second term is the walk's **miscalibration**: the loss that composing the walk with the map $p \mapsto c(p)$ would remove (Bröcker 2009; Gneiting and Raftery 2007). A walk that minimises its expected loss over a class containing its own recalibration is therefore calibrated. A trained walk is calibrated only as far as the class can carry out the map. The usual miscalibrations, a temperature or a bias on a few tokens, the readout can undo cheaply, and the top-1 calibration error is how part 7 checks it.

Joint calibration is the same statement with a map that reads both walks. Write

$$c(p_{r}, p_{n}) = \mathbb{E}[e_{y} \mid p_{r}, p_{n}], \qquad G = \mathbb{E}\big[\mathrm{KL}(c(p_{r}, p_{n}) \Vert p_{r})\big]$$

for the joint recalibration and the loss it would remove. The reference is jointly calibrated relative to walk $n$ exactly when $c(p_{r}, p_{n})$ is $p_{r}$, that is, when $G = 0$. Training the reference on the text pushes this gain toward zero only if the reference can represent the map, which it can when walk $n$ computes nothing the reference cannot compute itself. A finer walk over the same weights plausibly can; nothing proves it.

## 3.5 What the knob and variable-step training each train

**The knob.** Apply Proposition 2 to the coarse walk against the fine one, the teacher.

- The divergence $\mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}})$ is the $\beta$ part of the coarse term (§1.4). The objective trains it down directly.
- The calibration term is not in the objective. The fine walk alone takes the text at full weight, which pushes it toward calibration (§3.4), but nothing pushes it toward joint calibration relative to the coarse walk.
- The text share $w$ pushes the calibration term negative. Corollary 2e says how far.

**Corollary 2e (the text share).** Suppose, in some context, the coarse walk reached its target's optimum, $p_{\mathrm{c}}^{\ast} = \mathbb{E}[\tilde{q} \mid x]$ (§2.2). With $\rho = w / (w + \beta)$, that optimum is $p_{\mathrm{f}} + \rho (q - p_{\mathrm{f}})$, and in that context

$$\mathbb{E}[\ell_{\mathrm{c}} - \ell_{\mathrm{f}} \mid x] \le -\rho \mathrm{KL}(q \Vert p_{\mathrm{f}}) .$$

*Proof.* Given the context, the expected loss of a prediction $p$ is $H(q) + \mathrm{KL}(q \Vert p)$. The divergence is convex in its second argument and zero at $q$, so $\mathrm{KL}(q \Vert (1 - \rho) p_{\mathrm{f}} + \rho q) \le (1 - \rho) \mathrm{KL}(q \Vert p_{\mathrm{f}})$. Subtract $\mathrm{KL}(q \Vert p_{\mathrm{f}})$. $\square$

A coarse walk that could reach its target would beat a teacher that is not the data's conditional, by at least $\rho = 0.23$ of the teacher's excess loss. In the knob the ordering therefore rests on the coarse walk not reaching its target: its fewer steps must cost more than the text share gains. That is a capacity question, and no part of this note proves it ([part 6](06_Optimality_and_Efficiency.md), §6.5). At $w = 0$, in-place distillation (§2.4), the coarse walk's expected gradient $p_{\mathrm{c}} - p_{\mathrm{f}}$ carries no information about the next token beyond the teacher's, so the text share is the only route by which the coarse walk can learn what the teacher misses. The screen keeps it at 0.3 because the teacher starts the branch 0.350 nats behind the trained walk, as the model runs it; with the velocity rebuilt, 0.029 behind (part 2, §2.2).

**Variable-step training.** Every count is trained on the text alone. In the knob's terms each walk is a coarse walk with $w = 1$ and no teacher. Neither part of the gap between two counts is trained: the divergence is not in the objective, and each walk is pushed toward its own calibration, not toward joint calibration with the others. Which count ends ahead is then set only by what each count can represent with the shared weights and by how often each is drawn ([part 6](06_Optimality_and_Efficiency.md), §6.1). On SR2-NP-L8-2B the probe came out insensitive between 8 and 16 steps (VB1, [The_Variable_Step_Branch_Probe.md](../The_Variable_Step_Branch_Probe.md)). By Corollary 2c, if those walks predict differently, a blend of their logits beats each of them. The probe did not measure their divergence, so this stays a reading of the theory, not of the run.

## 3.6 How to read a measured calibration term

Part 7 computes, token by token, the three terms of Proposition 2 for every pair of walks and checks that they add up. The mean calibration term, with its standard error over the 12 batches, reads as follows:

- **About zero.** The reference behaves as jointly calibrated relative to walk $n$ on the moment that matters, and the gap is the divergence (Corollary 2a).
- **Positive.** The reference stopped short. Extrapolating past it, away from walk $n$, lowers the loss, and the gap exceeds the divergence (Corollary 2b).
- **Negative.** Walk $n$ carries information the reference lacks, and a slight blend toward walk $n$ beats the reference (Lemma 1). If it is below minus the divergence, walk $n$ beats the reference outright.

The ordering the knob wants needs the calibration term of every coarse walk against the fine one to be above minus the divergence. On the plain arm, a model trained at one count, the reference that should pass is the trained walk at 7 steps. Part 7 also reads every walk against the 14-step walk, which the plain arm never trained: the expected outcome there is a negative term, the signature of a teacher that is not calibrated. That reading is the baseline for the same check on KB's checkpoint, whose 14-step walk is trained.
