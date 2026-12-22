# 4. The Scheme and the Gradient

**What this file is.** Route 3 computes the exact flow of the whole low-rank part without modes ([file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md)). Without modes the current scheme's split, which puts 16 modes in the flow and 16 in the kick and divides the friction along $\mathrm{span}(U)$, cannot be reproduced, so route 3 is a different integrator. This file states which step it computes (§4.1), why that step is consistent (§4.2) and at least as stable (§4.3), how far it moves a model trained with the current scheme (§4.4), and which gradient it should give (§4.5 to §4.7).

## 4.1 The step route 3 computes

| | current scheme (SR2) | route 3 |
| --- | --- | --- |
| exact flow (A) | the 16 stiffest modes of the low-rank part, friction on their span | the whole low-rank part, all 32 modes, friction on all of the space |
| off the flow's span in A | free drift, no friction | (no complement: friction everywhere, the null space of the operator drifts with friction) |
| kick (B) | the force at the midpoint minus its projection on the 16 modes | the force at the midpoint minus the whole low-rank force |
| friction outside the flow (O) | exact friction on the velocity, undone on the 16 modes | none |
| sequence | A, B, O, A | A, B, A |

In formulas, with $\Phi_{\tau}$ the exact flow of §3.1 of [file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md) (the whole low-rank part with friction) and $\mathcal{K}$ the kick,

$$
\mathcal{K}: \quad v \mapsto v + \frac{\Delta t}{m} \left( f(h_{\mathrm{mid}}) - f_L(h_{\mathrm{mid}}) \right),
$$

route 3's layer step is $\Phi_{\tau} \circ \mathcal{K} \circ \Phi_{\tau}$, followed by the LayerNorm projection. It is the arrangement of the PMX arms (`lowrank_iso_damped_substep`), without their wells, and the eigensolve study's variant `iso32` computes the same step by the eigendecomposition.

## 4.2 Consistency of the split

The vector field of one layer, frozen as in [file 2](02_The_SVD_in_the_Layer_Step.md), §2.1, is

$$
\dot{h} = v, \qquad \dot{v} = \underbrace{-\gamma v + \frac{f_L(h)}{m}}_{\text{in the flow}} + \underbrace{\frac{f(h) - f_L(h)}{m}}_{\text{in the kick}}.
$$

The two parts add up to the whole field, with the friction counted once and the low-rank force counted once. So route 3 is a splitting of the same equation the current scheme splits; neither part is dropped or doubled. In the current scheme the same holds with $U U^{\top} f_L$ in place of $f_L$ and the friction divided along $\mathrm{span}(U)$, which is why that scheme needs $U$ ([file 2](02_The_SVD_in_the_Layer_Step.md), §2.4).

**Order.** A composition $\Phi_{\tau} \circ \mathcal{K} \circ \Phi_{\tau}$, where $\Phi_{\tau}$ is the exact flow of one part over half the step and $\mathcal{K}$ the exact flow of the other part over the whole step (a kick is the exact flow of a force that depends on position only), is a symmetric (Strang) splitting: it is second-order accurate, with a local error of order $\Delta t^{3}$. Route 3's step is of this kind. The current scheme is not: its O sub-step follows the whole kick, $\Phi_{\tau} \circ \mathcal{O} \circ \mathcal{K} \circ \Phi_{\tau}$, which is symmetric in the A sub-steps but not in the kick and the friction off $\mathrm{span}(U)$. Its local error therefore has a term of order $\gamma \Delta t^{2}$, and it is first-order accurate in the coupling of force and friction, as the book proves (§9.8, `cor:gx-order`). Measured on SR2-NP-L8, that term is negligible at the trained step and dominates under sub-stepping from about 8 sub-steps on ([file 8](08_The_Splitting_Error.md), §8.7).

**Which step is more accurate.** Neither step is the exact solution of the layer's equation: each is exact only on the part it integrates in closed form. Route 3's step gets the expansion right through the second-order term, and the current step does too except for the force–friction term above; beyond that the two differ in the third-order term, whose size is set by how the flow part and the kick part fail to commute. Route 3 removes the low-rank part's own share of that error, since the current kick integrates the 16 softer modes as leapfrog would, with a local error of order $(\omega \Delta t)^{3}$ for each, and splits the friction from the drift off $\mathrm{span}(U)$. But the force left in the kick in both schemes, $f_a$ and the bank's nonlinear remainder, does not commute with $L$, and moving the soft modes changes those cross terms too, in either direction. So whether route 3 lands closer to the flow had to be measured. [File 8](08_The_Splitting_Error.md) measures it against a fine-step reference: at the trained step the two steps land equally far from the flow (2% to 37% of the move, within a few percent of each other per layer), so route 3 is not closer, and where the soft modes go changes the error by at most 4.4% at any step size.

## 4.3 Stability

The explicit kick is stable for a spring of frequency $\omega$ only while $\omega \Delta t \lt 2$ ([file 2](02_The_SVD_in_the_Layer_Step.md), §2.2). In the current scheme the kick carries the 16 soft modes of $L / m$; in route 3 it carries none of $L$. What remains in the kick in both schemes is the diagonal spring $f_a$ and the nonlinear remainder of the bank. So route 3 removes springs from the kick and adds none; the exact flow itself is stable at any $\omega \tau$, being exact. The series is the only new limit, and it is a limit of accuracy, not of stability: the number of terms (file 3, §3.6), which the tail ratio watches (file 5, §5.4).

## 4.4 How far it moves a trained model

On SR2-NP-L8's best checkpoint, 16 validation windows, the trained step against the step changed in two moves ([eigensolves_optimization/07](../eigensolves_optimization/07_The_CPU_Reading.md), §7.4):

| variant | what changes | perplexity change |
| --- | --- | ---: |
| m32 | all 32 modes in the exact flow, the current friction split | +0.041% |
| iso32 | also friction exact on all of the space, no O-step (eigendecomposition) | +0.086% |
| route 3, 20 terms | the same step by the series in float32 | +0.086% |

The series adds nothing measurable to the scheme change; the scheme change moves a model trained with the other scheme by less than a tenth of a percent. A model trained with route 3 from the start learns under its own step and would not carry even that.

## 4.5 Which parts carry a gradient

The forward pass of route 3 is fixed by §4.1. Its gradient depends on which dependencies autograd follows. The current scheme sets a precedent: the modes are computed from a detached $G$, so the stiff operator and the projection $U U^{\top}$ carry no gradient; the gradient reaches the parameters through the force $f_L$ (in which $G$ is live), the state, the velocity and the mass. Route 3 offers two choices (`cfg.lowrank_series_live_operator`):

- **Operator detached** (`False`, the CPU prototype's choice): $G$ is detached in $M$, in the sources and in the final lift; the gradient flows through $v$, $a = f_L / m$ and $m$.
- **Operator live** (`True`): nothing is detached, and autograd differentiates the series itself. Since the series is a polynomial in $G$ (through $M$, the sources and the lift), this is the exact gradient of the route-3 forward pass, at the cost of a backward pass through the $N - 1$ matrix-vector products and the Gram matrix.

## 4.6 The projection in the kick

The CPU prototype computed route 3's flow but kept the current code's kick, subtracting $U U^{\top} f_L$ with all 32 modes, from a detached $U$. In the forward pass that is the same as subtracting $f_L$. In the backward pass it is not.

**Lemma 6.** Let $f_L = G w$ with $w = \mu_G - G^{\top} h \in \mathbb{R}^{P}$, and let $U$ be an orthonormal basis of $\mathrm{col}(G)$. Then $U U^{\top} f_L = f_L$ for every value of the parameters. If $U$ is held fixed (detached) while the parameters move by $\delta$, the derivative autograd computes is $U U^{\top} \delta f_L$, and it misses

$$
\delta f_L - U U^{\top} \delta f_L = (I - U U^{\top}) (\delta G) w,
$$

the part of the derivative that leaves the column space.

*Proof.* $f_L \in \mathrm{col}(G)$ and $U U^{\top}$ is the orthogonal projection on $\mathrm{col}(G)$, so the identity holds. With $U$ fixed, the derivative of $U U^{\top} f_L$ is $U U^{\top} \delta f_L$. Since $\delta f_L = (\delta G) w + G \delta w$ and $G \delta w \in \mathrm{col}(G)$, the difference is $(I - U U^{\top}) (\delta G) w$, which vanishes only if $(\delta G) w$ stays in $\mathrm{col}(G)$. $\square$

The exact derivative would supply this part through the motion of $U$, which a detached solve does not track. Route 3 has no $U$: its kick subtracts $f_L$ itself, so the part is kept. The current scheme, which subtracts $U U^{\top} f_L$ with 16 modes, has the same kind of gap by design, on its retained modes.

## 4.7 The gradients, measured

`debug/route3_switch_check.py`, SR2-NP-L8's best checkpoint, one window, Cell 6's training loss: the cosine between each variant's whole gradient and the current scheme's, and the ratio of their norms.

| variant | cosine | norm ratio | lowest group cosine |
| --- | ---: | ---: | --- |
| CPU prototype (detached operator, detached projection) | 0.866 | 1.72 | 0.851, `depth_code` |
| route 3, operator detached | 0.935 | 1.21 | 0.865, `depth_code` |
| route 3, operator live | 0.969 | 0.96 | 0.953, `depth_code` and `V_theta` |

![Cosine between each variant's gradient and the current scheme's, by clip group](../../figures/route3_design/rd_grad_cosines.png)

**Figure 1.** Cosine between each variant's gradient and the current scheme's gradient, per clip group and for the whole gradient (SR2-NP-L8, one window of 512 tokens).

- **The prototype's gradient is the furthest away**, and 1.72 times as long. Lemma 6 accounts for it: the force $f_{\theta}$ at the midpoint contains the low-rank force with its full derivative, and subtracting the detached projection cancels only the part of that derivative inside the column space, so the rest stays in the gradient as a term the forward pass does not have.
- **The exact gradient of route 3 is the closest** to the current scheme's: cosine 0.969, norm within 4%. Detaching the operator removes a dependence the current scheme keeps for its 16 soft modes, which sit in its kick with a live $G$; the live operator restores it, for all 32.
- **The groups that differ** are the ones upstream of the bank: the layer codes, the bank's own maps, the embedding and the positions. The output head and its bias are unchanged.

These are cosines at one point, the trained weights; what they mean for training is what a twin measures. The design's recommendation for the twin is the live operator, tag `r3`, provided its GPU time is close to the detached one's; on the A100 it costs about 13% per step more (file 6, §6.5).
