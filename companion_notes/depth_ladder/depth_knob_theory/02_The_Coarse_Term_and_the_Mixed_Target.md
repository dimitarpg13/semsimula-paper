# 2. The Coarse Term Trains Toward a Mixed Target

Part 2 of [The Theory of the Depth Knob](README.md). Previous: [1. Definitions and notation](01_Definitions_and_Notation.md). Next: [3. The coarse–fine gap and calibration](03_The_Coarse_Fine_Gap_and_Calibration.md).

**What this part is (2026-12-12).** The coarse walk's part of the objective (§1.4) is a weighted sum of a cross-entropy against the text and a divergence from a detached teacher. This part shows that the sum is exactly one cross-entropy, against a target that mixes the next token with the teacher's distribution, and says what that target is and is not. The identity is checked on Cell 6's own `knob_coarse_loss` in [part 7](07_The_Check_on_the_Plain_Arm.md), §7.2.

## Contents

- [2.1 The identity](#21-the-identity)
- [2.2 What the coarse walk is trained toward](#22-what-the-coarse-walk-is-trained-toward)
- [2.3 What detaching the teacher does and does not do](#23-what-detaching-the-teacher-does-and-does-not-do)
- [2.4 Relation to known schemes](#24-relation-to-known-schemes)

## 2.1 The identity

**Proposition 1 (mixed target).** For one token, let $p_{\mathrm{f}}$ be the fine walk's prediction, held constant, and $p_{\mathrm{c}} = \mathrm{softmax}(z_{\mathrm{c}})$ the coarse walk's. Define the **mixed target**

$$\tilde{q} = \frac{w e_{y} + \beta p_{\mathrm{f}}}{w + \beta} .$$

Then the coarse term of the objective equals a cross-entropy against $\tilde{q}$, up to a constant:

$$w \ell_{\mathrm{c}} + \beta \mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}}) = (w + \beta) \mathrm{CE}(\tilde{q}, p_{\mathrm{c}}) - \beta H(p_{\mathrm{f}}),$$

and its gradient with respect to the coarse walk's logits is

$$\nabla_{z_{\mathrm{c}}} \big[ w \ell_{\mathrm{c}} + \beta \mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}}) \big] = (w + \beta) (p_{\mathrm{c}} - \tilde{q}) .$$

**Proof.** The per-token loss and the divergence are

$$\ell_{\mathrm{c}} = -\sum_{v} e_{y}(v) \log p_{\mathrm{c}}(v), \qquad \mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}}) = -\sum_{v} p_{\mathrm{f}}(v) \log p_{\mathrm{c}}(v) - H(p_{\mathrm{f}}) .$$

Adding $w$ times the first to $\beta$ times the second,

$$w \ell_{\mathrm{c}} + \beta \mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}}) = -\sum_{v} \big( w e_{y}(v) + \beta p_{\mathrm{f}}(v) \big) \log p_{\mathrm{c}}(v) - \beta H(p_{\mathrm{f}}) = (w + \beta) \mathrm{CE}(\tilde{q}, p_{\mathrm{c}}) - \beta H(p_{\mathrm{f}}) .$$

$H(p_{\mathrm{f}})$ does not depend on the coarse walk, and with the teacher detached it carries no gradient at all. For any distribution $u$ on $V$, the gradient of $\mathrm{CE}(u, \mathrm{softmax}(z))$ with respect to $z$ is $\mathrm{softmax}(z) - u$, because $\log p(v) = z(v) - \log \sum_{v'} e^{z(v')}$. With $u = \tilde{q}$ this gives the second identity. $\square$

The objective averages the coarse term over the microbatch's $n$ tokens, so the gradient that reaches each token's logits is $(w + \beta)(p_{\mathrm{c}} - \tilde{q}) / n$. [Part 7](07_The_Check_on_the_Plain_Arm.md), §7.2, compares both identities with Cell 6's `knob_coarse_loss`, run through the model on real tokens.

## 2.2 What the coarse walk is trained toward

**The weights of the screen.** With $w = 0.3$ and $\beta = 1$ the mixed target is

$$\tilde{q} = 0.231 e_{y} + 0.769 p_{\mathrm{f}} .$$

Three quarters of what each coarse token learns from is the teacher's full distribution over the vocabulary, and one quarter is the token that came next.

**The optimum, if the coarse walk could represent anything.** For a fixed context, $\mathrm{CE}(u, p)$ over all distributions $p$ is smallest at $p = u$ (Gibbs' inequality). Averaged over the next token, which is drawn from $q$, the target is

$$\mathbb{E}[\tilde{q} \mid x] = \frac{w q + \beta p_{\mathrm{f}}}{w + \beta},$$

and an unconstrained coarse walk would predict exactly this mixture of the data's conditional and the teacher. If the teacher is the data's conditional ($p_{\mathrm{f}} = q$), the target is $q$ and the teacher adds no bias. If it is not, the coarse walk is pulled part of the way toward the teacher's errors. That is the design: the knob asks the coarse walk to agree with the fine one, and the weight $w$ on the text limits how far it follows the teacher where the teacher is wrong ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §2).

**The optimum the coarse walk can reach.** The coarse walk cannot represent everything. It shares every weight with the fine walk and has fewer steps. Minimising the expected coarse term over what it can represent is minimising $\mathbb{E}[\mathrm{KL}(\tilde{q} \Vert p_{\mathrm{c}})]$, since $\mathrm{CE}(\tilde{q}, p_{\mathrm{c}}) = H(\tilde{q}) + \mathrm{KL}(\tilde{q} \Vert p_{\mathrm{c}})$ and the entropy does not depend on the coarse walk. This is the moment projection of the target onto the coarse walk's family. It covers the target's mass rather than seeking one of its modes, so a coarse walk that cannot resolve the teacher's distribution spreads its probability over the teacher's likely tokens rather than committing to one.

**The ramp.** In the screen $\beta$ rises from 0 to 1 over the branch's first 1,000 steps. At the branch step $\tilde{q} = e_{y}$ and the coarse walk learns from the text alone; after the ramp, from the mixture above. The ramp exists because the fine walk, the teacher, starts 0.350 nats worse than the trained walk and recovers in the first hundred steps or so ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §5.2). That deficit is the velocity fault's (part 1, §1.2, property 4): with the velocity rebuilt, the 14-step walk starts 0.029 nats behind ([part 7](07_The_Check_on_the_Plain_Arm.md), §7.3), and the ramp has little to protect against. By Proposition 1, the coarse walk would otherwise have spent those steps learning a target three quarters of which was a walk worse than itself.

## 2.3 What detaching the teacher does and does not do

The teacher's distribution enters the coarse term as a constant, so no gradient flows back through the fine walk's computation. That does not leave the fine walk unaffected. Both walks run on the same parameters $\theta$: the coarse term's gradient changes $\theta$ through the coarse walk's computation, and the changed $\theta$ changes the fine walk. What detaching prevents is the direct route by which the fine walk would move its own prediction toward the coarse one to shrink the divergence. Without it, the cheapest way to make two walks agree would be to make the fine walk worse.

The fine walk is trained by the text alone (with the regularisers $\Omega$ and, in arm KB-KE, the kinetic penalty). Its prediction is therefore pushed toward calibration by the same mechanism as any model trained on the log loss ([part 3](03_The_Coarse_Fine_Gap_and_Calibration.md), §3.4). Part 3 shows that this matters: the ordering of the walks needs a calibrated teacher.

## 2.4 Relation to known schemes

- **Knowledge distillation** (Hinton et al. 2015) trains a student on a weighted sum of the cross-entropy against the labels and against a teacher's softened distribution. Proposition 1 is the same identity at temperature 1. Here teacher and student are the same network at two step counts, trained together.
- **In-place distillation** in slimmable networks (Yu and Huang 2019) trains the widest subnetwork on the labels and the narrower ones on the widest's detached predictions alone, within one optimizer step. That is the case $w = 0$, with width in place of step count. The knob keeps a share of the text ($w \gt 0$) for the reason in §2.2. Once-for-all networks (Cai et al. 2020) build on the same arrangement.
- **Label smoothing** (Szegedy et al. 2016) is the special case where the teacher is the uniform distribution. A teacher that has learned the text smooths toward plausible next tokens instead of all tokens.
- **Progressive distillation** (Salimans and Ho 2022) and **consistency** training (Song et al. 2023) teach a sampler that a coarse step must reproduce finer ones. They match states or denoised outputs by a squared error, not distributions by a divergence. The structure, a detached fine computation as the target of a coarse one, is the same.
- **Shortcut models** (Frans et al. 2024) are the closest analogue. One network, told its step size, is trained so that one step of size $2s$ lands where two steps of size $s$ do, with the two-step target detached. The knob does the same for a language model's depth, with the target a distribution, and with the coarse and fine counts not in a ratio of 2.
- **Self-distillation** (Zhang et al. 2019) trains a network's shallow exits on its deepest exit's predictions, within one network and one optimizer step. Its coarse computations skip layers; the knob's take larger steps through all of them.
