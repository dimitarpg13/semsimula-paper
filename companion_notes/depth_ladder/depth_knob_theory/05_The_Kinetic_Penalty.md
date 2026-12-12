# 5. The Kinetic Penalty

Part 5 of [The Theory of the Depth Knob](README.md). Previous: [4. Monotone in the count](04_Monotone_in_the_Count.md). Next: [6. Optimality and efficiency](06_Optimality_and_Efficiency.md).

**What this part is (2026-12-12).** Arm KB-KE adds $\lambda E$, the fine walk's kinetic energy, to the loss (§1.4). This part shows that the kinetic energy splits exactly into a part fixed by the walk's endpoints and an excess, that the excess controls the walk's accelerations from both sides, and that, under two assumptions on the integrator, the excess bounds how far a coarser walk's end state lands from the fine walk's. The endpoint part bounds nothing of the kind. Penalising the excess alone is the variant this suggests.

## Contents

- [5.1 The endpoint and the excess](#51-the-endpoint-and-the-excess)
- [5.2 The excess and the accelerations](#52-the-excess-and-the-accelerations)
- [5.3 The excess bounds the coarse–fine gap](#53-the-excess-bounds-the-coarsefine-gap)
- [5.4 What the penalty trains, and the excess-only variant](#54-what-the-penalty-trains-and-the-excess-only-variant)

## 5.1 The endpoint and the excess

**Proposition 6 (kinetic split).** For every walk and every token, $E = E_{\mathrm{end}} + E_{\mathrm{exc}}$ (§1.6). In particular $E \ge E_{\mathrm{end}}$, with equality if and only if every step moves the token by the same displacement.

**Proof.** Write each displacement as $\Delta h_{i} = \bar{\Delta} + \varepsilon_{i}$. The deviations $\varepsilon_{i}$ sum to zero, so the cross terms cancel:

$$\sum_{i=1}^{N} \lVert \Delta h_{i} \rVert^{2} = N \lVert \bar{\Delta} \rVert^{2} + \sum_{i=1}^{N} \lVert \varepsilon_{i} \rVert^{2} .$$

Since $N \bar{\Delta} = h_{N} - h_{0}$ and $N \tau_{N} = S$, the first term divided by $d \tau_{N}$ is $\lVert h_{N} - h_{0} \rVert^{2} / (d S)$, the endpoint term. The second divided by $d \tau_{N}$ is the excess. $\square$

This is the discrete form of the inequality behind the dynamic formulation of optimal transport (Benamou and Brenier 2000): among paths between two points in a fixed time, the straight path at constant speed has the least kinetic energy, and it is the only one that has. Rectified flow (Liu et al. 2022) straightens the paths of a generative flow for the reason that matters here: one Euler step follows a straight path at constant speed exactly. Two consequences matter here.

- **The endpoint term does not depend on the count.** For a given start and end it is the same at 4 steps as at 56. What changes with the count, and what a coarse step can get wrong, is in the excess.
- **The endpoint term is the walk's work.** $h_{N} - h_{0}$ is how far the walk moves the token, and that move is what the readout reads. Penalising it pulls end states toward start states, against the language-model loss.

[Part 7](07_The_Check_on_the_Plain_Arm.md), §7.8, measures the split on the plain arm: the endpoint term is about half of the kinetic energy at every count, 0.44 to 0.54.

## 5.2 The excess and the accelerations

The excess measures how far the displacements spread about their mean. The second differences $S_{2}$ (§1.6) measure how much consecutive displacements differ, the walk's discrete acceleration, the quantity Kelly et al. (2020) regularise in continuous time. The two control each other.

**Proposition 7 (two-sided).** For every walk with $N \ge 2$ steps and every token,

$$\frac{S_{2}}{4 \tau_{N}} \le E_{\mathrm{exc}} \le \frac{S_{2}}{4 \tau_{N} \sin^{2}(\pi / 2N)} .$$

**Proof.** Consecutive displacements differ by $\varepsilon_{i+1} - \varepsilon_{i}$. For the first inequality, each squared difference is at most twice the sum of the two squared deviations it joins,

$$\lVert \varepsilon_{i+1} - \varepsilon_{i} \rVert^{2} \le 2 \lVert \varepsilon_{i+1} \rVert^{2} + 2 \lVert \varepsilon_{i} \rVert^{2},$$

and each $\varepsilon_{i}$ appears in at most two of the $N - 1$ differences, so

$$d S_{2} \le 4 \sum_{i} \lVert \varepsilon_{i} \rVert^{2} = 4 d \tau_{N} E_{\mathrm{exc}} .$$

For the second, the deviations have mean zero, and for a sequence of mean zero the discrete Wirtinger inequality bounds its sum of squares by its sum of squared differences divided by the smallest non-zero eigenvalue of the path graph's Laplacian, $2 - 2 \cos(\pi / N) = 4 \sin^{2}(\pi / 2N)$. Apply it coordinate by coordinate. $\square$

The two bounds differ by the factor $1 / \sin^{2}(\pi / 2N)$, about $4 N^{2} / \pi^{2}$: 80 at 14 steps. A walk can bend slowly and still pile up a large excess over many steps, as a token that speeds up steadily does. Small accelerations do not make the excess small, but a small excess does make every acceleration small. Part 7 reads the first inequality's ratio, $S_{2}$ over $4 \tau_{N} E_{\mathrm{exc}}$, at most 1, on every token.

## 5.3 The excess bounds the coarse–fine gap

Take a fine walk of $N_{\mathrm{f}}$ steps and a coarse walk whose count divides it, $N_{\mathrm{f}} = m N_{\mathrm{c}}$ with an integer **merge ratio** $m$. Each coarse step covers a **block** of $m$ fine steps. Write $h^{\mathrm{f}}\_{j}$ for the fine walk's state at the end of block $j$, and $\Psi$ for one coarse step. The walk acts on the whole context at once (§1.1), so in this section a state is the context's positions, norms are summed over its tokens, and $E_{\mathrm{exc}}$ is summed over them too. The coarse step also takes the fine walk's velocity at the start of its block. Two assumptions describe the integrator.

**Assumption C (local consistency).** A coarse step started on the fine walk misses the end of the block by at most $K$ times the block's deviation from a straight constant-speed stretch:

$$\big\lVert \Psi(h^{\mathrm{f}}_{j-1}) - h^{\mathrm{f}}_{j} \big\rVert \le K \Big( \sum_{k \in \mathrm{block}\ j} \lVert \Delta h_{k} - \bar{\Delta}_{j} \rVert^{2} \Big)^{1/2},$$

where $\bar{\Delta}\_{j}$ is the block's mean fine displacement. A consistent integrator reproduces a straight path at constant speed, and its error grows with how far the field varies along the stretch; C makes that growth linear in the block's spread, with one constant.

**Assumption S (stability).** The rest of the coarse walk, from the end of any block, is Lipschitz with constant $\Lambda$ in the state it starts from.

**Proposition 8 (the coarse–fine gap).** Under C and S, for every context,

$$\big\lVert h^{\mathrm{c}}_{N_{\mathrm{c}}} - h^{\mathrm{f}}_{N_{\mathrm{f}}} \big\rVert \le \Lambda K \sqrt{\frac{S d E_{\mathrm{exc}}^{\mathrm{f}}}{m}},$$

where $E_{\mathrm{exc}}^{\mathrm{f}}$ is the fine walk's excess.

**Proof.** Telescope over the blocks, as in the standard global-error argument for one-step methods (Hairer, Nørsett and Wanner 1993, §II.3). Start the coarse walk at the fine walk's state at the end of block $j - 1$ and at the end of block $j$; the two coarse walks' end states differ by at most $\Lambda$ times the coarse step's miss at block $j$, which C bounds. Summing over the $N_{\mathrm{c}}$ blocks and applying Cauchy–Schwarz to the sum,

$$\big\lVert h^{\mathrm{c}}_{N_{\mathrm{c}}} - h^{\mathrm{f}}_{N_{\mathrm{f}}} \big\rVert \le \Lambda K \sum_{j} \sigma_{j} \le \Lambda K \sqrt{N_{\mathrm{c}}} \Big( \sum_{j} \sigma_{j}^{2} \Big)^{1/2}, \qquad \sigma_{j}^{2} = \sum_{k \in \mathrm{block}\ j} \lVert \Delta h_{k} - \bar{\Delta}_{j} \rVert^{2} .$$

The block mean minimises the sum of squared deviations within the block, so each $\sigma_{j}^{2}$ is at most the block's sum of $\lVert \Delta h_{k} - \bar{\Delta} \rVert^{2}$ about the walk's overall mean. Summed over the blocks, that is $d \tau_{\mathrm{f}} E_{\mathrm{exc}}^{\mathrm{f}}$. Finally $N_{\mathrm{c}} \tau_{\mathrm{f}} = S / m$. $\square$

**What it gives the knob.** The end-state gap passes to the logits through the readout, and to second order the divergence is half the logit gap's square in the Fisher metric (§1.3). So, up to the readout's sensitivity, the divergence that the coarse term trains down is bounded by a multiple of the fine walk's excess:

$$\mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}}) \lesssim \tfrac{1}{2} \lVert J_{R} \rVert^{2} \lambda_{\max}(F) \Lambda^{2} K^{2} \frac{S d E_{\mathrm{exc}}^{\mathrm{f}}}{m} .$$

The largest eigenvalue of $F$ is at most the largest predicted probability. The bound is loose: the readout's operator norm and the eigenvalue are worst cases over directions, and $\Lambda$ and $K$ are not measured. It is a statement about which quantity matters, not a number.

**Where it applies.** The screen's coarse counts 4 and 5 do not divide 14, so Proposition 8 applies to them only in spirit, through the fine walk's states at non-grid times. It applies exactly to 7 steps against 14 ($m = 2$), the count the knob must keep (KB3) and never runs during training.

## 5.4 What the penalty trains, and the excess-only variant

By Proposition 6 the penalty of arm KB-KE is

$$\lambda E = \lambda E_{\mathrm{end}} + \lambda E_{\mathrm{exc}} .$$

- **The excess part** is what Proposition 8 asks for. Lowering it makes the fine walk straighter and steadier and tightens the bound on the coarse walks' gap. It is also what the divergence term rewards indirectly.
- **The endpoint part** buys nothing for the knob. It is the same at every count, so it does not change how far one count is from another. It penalises the distance a token travels over the span, which the language-model loss needs.

Finlay et al. (2020) penalise the whole kinetic energy because in a continuous normalising flow the endpoints are not fixed by the task: among the maps that transport one distribution to another, the kinetic energy selects the straightest. In a language model the end state is the prediction, and the endpoint term competes with the loss. KE3 ("at little cost", within 0.5 per cent of arm KB) is a call on how much.

**The variant.** Penalise $\lambda E_{\mathrm{exc}}$ alone. In the code it is the recorded kinetic energy minus the endpoint term computed from the trajectory's first and last states after layer 0, both already available in `_stack_forward` with `return_trajectory`. Without the trajectory, Proposition 6 gives it from $E$ and the walk's first and last states, which the walk computes anyway. On the plain arm at step 22,500 about half of $E$ is the endpoint term (part 7, §7.8), so at the same $\lambda$ the variant applies about half the pressure, all of it on the part that matters. The variant is not part of the screen; whether to test it depends on KE2 and KE3.
