# The Riemannian Diagnostic Battery, Read Again

**Question.** The book's Riemannian Diagnostic Battery subsection (§28.12 in v6.3, `subsec:diagnostic-battery`) reports a five-arm battery, run in June 2026 on three TinyStories models, as evidence that their dynamics are a damped Riemannian flow. What can each arm show, once its code is read, and what do Arms 2 and 5 show when they are measured in a way that can fail?

**Answer in short.**

- The numbers are reproducible. The recheck rebuilds the June batches and reproduces Arms 2 and 5 to three decimals on two of the three models; the third, Fock v2.1, was retrained after the battery ran (§6).
- Arm 1's positivity cannot fail, and the profile it reports is not monotone.
- Arm 2 compared the observed path with the geodesic equation of the Jacobi metric in that metric's own parameter. Its component along the motion has the opposite sign to the equation in layer time. Read in layer time, with each model's own step, the direction agrees about as well (cosine 0.66 to 0.74) and the magnitude score turns positive (0.20 to 0.31). But friction alone scores 0.10 to 0.18, and the step equation leaves out 40 to 50% of the observed second difference at the first layers and about all of it at the last, where the LayerNorm's correction after each step is larger than the net step it leaves.
- Arm 3 is a null at a scale too small to rule out a weak link, which is what the book says.
- Arm 4's anomaly is not calibrated: its expected loss leaves out the mass and uses the continuous-time rate.
- Arm 5's matrix is noise: maps fitted on different batches are uncorrelated, and its fit of 0.78 to 0.83 falls to 0.05 to 0.18 on a held-out batch. A regularised map is reproducible, but its asymmetry ratio, 1.23 to 1.36, is near a random matrix's 1.41; it says the layer map is not symmetric, nothing about why.

## Contents

- [1. The battery](#1-the-battery)
- [2. Definitions](#2-definitions)
- [3. What each arm can show](#3-what-each-arm-can-show)
- [4. Arm 2 in layer time](#4-arm-2-in-layer-time)
- [5. Arm 5 out of sample](#5-arm-5-out-of-sample)
- [6. The checkpoints](#6-the-checkpoints)
- [7. What stands](#7-what-stands)
- [8. Limits](#8-limits)
- [9. Files](#9-files)

## 1. The battery

**Models.** Three TinyStories checkpoints from the Hugging Face Hub, each with $d = 256$, $L = 8$ layers, friction $\gamma = 0.30$, step $\Delta t = 1$, a per-token mass $m$ (1.03 to 1.98 on these batches, mean about 1.3) and a LayerNorm after every layer step, here called the projection $P$: it centres each state over its 256 dimensions and fixes its scale.

| model | checkpoint | parameters | layer step |
| --- | --- | ---: | --- |
| Multi-Xi SPLM | `semsimula-splm-multixi`, `model_16k.pt` | 16.5M | semi-implicit damped Euler, then the projection |
| Fock v2.1 PARFLM | `semsimula-fock-parflm`, `model.pt` | 17.4M | damped position Verlet, the projection, a reverse-channel increment, the projection |
| Fock Attention PARFLM | `semsimula-fock-attention`, `model.pt` | 16.7M | damped position Verlet, the projection, an exchange-force increment, the projection |

With $f$ the conservative force at $h_\ell$, the SPLM's step is

$$v_{\ell+1} = \frac{v_\ell + \Delta t f / m}{1 + \gamma \Delta t}, \qquad h_{\ell+1} = P\left(h_\ell + \Delta t v_{\ell+1}\right),$$

and the PARF models' conservative step is

$$h_{\ell+1} = P\left(h_\ell + \frac{h_\ell - h_{\ell-1}}{1 + \gamma \Delta t} + \frac{\Delta t^2 f}{m (1 + \gamma \Delta t)}\right),$$

before their non-conservative increment. The SPLM's force is $-\nabla V_\theta$; the PARF models' is $-\nabla (V_\theta + V_\phi)$.

**Data.** Three batches of 4 sequences of 128 tokens from the TinyStories validation set: its first 2,000 stories, joined and tokenised with GPT-2's tokenizer, windows drawn with `numpy.random.default_rng(42)`.

**Code and report.** Notebook `notebooks/conservative_arch/scaleup/colab_riemannian_diagnostic.ipynb`, cells 4 to 8 for Arms 1 to 5; report `results/semsimula_riemannian_diagnostic/riemannian_diagnostic_report.json`. Each arm's definition and June result: [the results README](../../notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/README.md#n-rd-arm1) (anchors `n-rd-arm1` to `n-rd-arm5`).

## 2. Definitions

<a name="n-step-equation"></a>
**Step, second difference, step equation.** At a layer $\ell$ from 1 to $L - 1$, the step into the layer is $u = h_\ell - h_{\ell-1}$ and the observed second difference is

$$a = h_{\ell+1} - 2 h_\ell + h_{\ell-1}.$$

Without the projection and the non-conservative increments, both integrators of §1 give exactly

$$a_{\mathrm{step}} = \frac{\Delta t^2 f / m - \gamma \Delta t u}{1 + \gamma \Delta t},$$

the damped equation of motion in layer time, as the model integrates it (for the SPLM, the velocity it carries equals $u / \Delta t$ while the projection does nothing). This is the step equation. Force only keeps the first term, friction only the second.

**Cosine and magnitude compliance.** June's definitions: for a prediction $p$, the cosine between $a$ and $p$ averaged over tokens, and the magnitude compliance $1 - \overline{\lVert a - p \rVert^2} / \overline{\lVert a \rVert^2}$, the bars being token means. A compliance of 0 is what $p = 0$ scores; a negative one is worse than predicting no acceleration.

**Bending and the part along the motion.** With $\hat{u}$ the unit step, each vector splits into its part along $\hat{u}$ and its part normal to it. The cosine between the normal parts of $a$ and of $f / m$ measures whether the path bends the way the force pulls, which does not depend on how time is parametrised. The correlation over tokens between the parts of $a$ and of a prediction along $\hat{u}$ measures whether the prediction speeds up and slows down the motion where the path does.

**Held-out fit.** Arm 5 fits the update $\Delta h = h_{\ell+1} - h_\ell$ as a linear function of $h_\ell$. Here each batch is held out in turn, the fit uses the other two (1,024 tokens) and the $R^2$ is scored on the held-out 512, averaged over the three folds and over output dimensions. Pure noise is the same fit on independent Gaussian inputs and outputs of the same shapes; shuffled pairing fits outputs to the inputs of other tokens.

**Map agreement and ridge.** The matrix cosine $\langle M_1, M_2 \rangle / (\lVert M_1 \rVert \lVert M_2 \rVert)$ of maps fitted on different batches is near 1 when the fit recovers one map and near 0 when it fits noise. Ridge adds $\lambda$ times the identity to the inputs' Gram matrix, shrinking the directions the data do not determine; $\lambda$ is chosen from a grid by the held-out $R^2$. The asymmetry ratio is $\lVert M - M^\top \rVert / \lVert M \rVert$ in the Frobenius norm: 0 for a symmetric matrix, $\sqrt{2}$ for a random one, 2 for an antisymmetric one.

## 3. What each arm can show

**Arm 1, metric validity (cell 4).** It computes $\Omega^2 = m^2 \lVert u \rVert^2$ for every token of the first batch (not at 32 sampled positions per sequence, as the book says; that sampling is Arm 3's) and reports the fraction above $10^{-12}$. A squared norm times a positive mass is positive whenever the state moves, so the 100% cannot fail. The layer means it reports are a real measurement of how the step shrinks, but they are not monotone: the SPLM's rise over the last three layers (16.3, 16.9, 17.0), and both Fock models fall to about 20 at layer 2 and rise to about 53 at layer 3 before decaying.

**Arm 2, geodesic compliance (cell 5).** June's undamped prediction is, with $2T = m \lVert u \rVert^2$ and $\nabla V$ the gradient of $V_\theta$,

$$a_{\mathrm{J}} = \frac{2 u \langle \nabla V, u \rangle - \lVert u \rVert^2 \nabla V}{2T} = \frac{1}{m}\left(2 \hat{u} \langle \nabla V, \hat{u} \rangle - \nabla V\right).$$

The force gives $-\nabla V / m$. The two have the same part normal to $\hat{u}$, $-(\nabla V)_{\perp} / m$, and opposite parts along it: $+\langle \nabla V, \hat{u} \rangle \hat{u} / m$ against $-\langle \nabla V, \hat{u} \rangle \hat{u} / m$. The formula is the geodesic equation of the Jacobi metric $2(E - V) m$, with $E - V = T$, in that metric's own parameter, along which the speed in the metric is constant; the layer index is the integrator's time, in which the part along the motion differs. The damped prediction adds $-\gamma u$, which lies along the motion. Two further points: the friction is in the integrator by construction (the division by $1 + \gamma \Delta t$), so finding it in the path tests nothing; and for the two Fock models the prediction leaves out their non-conservative increments. The book already notes that the forms compared were the earlier ones (`rem:jacobi-layer-time`).

**Arm 3, curvature proxy (cell 6).** At the middle layer only, for 32 random positions in each of the first 3 sequences of the first batch (96 tokens per model): the eigenvalue of largest magnitude of the Hessian of $V_\theta$ by 20 steps of power iteration, without a convergence check and with its sign dropped, divided by $2T$; then the Spearman correlation with the output entropy. With 96 tokens a correlation below about 0.2 cannot reach $p \lt 0.05$, so the null rules out only a strong link, which is how the book words it.

**Arm 4, energy dissipation (cell 7).** It tracks the token mean of $T + V_\theta$ per layer and calls the anomaly the gap between the observed change and an expected loss of $\gamma \lVert u \rVert^2 \Delta t$. That loss leaves out the mass, although $T$ carries it (friction's power is $\gamma m \lVert v \rVert^2$; the masses here average about 1.3), and it is the continuous-time rate, $\gamma m \lVert v \rVert^2 \Delta t$, which at $\gamma \Delta t = 0.3$ is 0.60 of the kinetic energy, where one friction substep of this integrator removes $1 - (1 + \gamma \Delta t)^{-2}$ of it, 0.41. The step $u$ also includes the projection's displacement, which in the SPLM exceeds the step from layer 4 on (§4). So the anomaly mixes these with any real non-conservative effect. The SPLM's energy does fall at every layer, 39.8 to −28.6; the Fock models' jump at layer 1, 0.3 to 143, is real, and its attribution to the exchange force is untested.

**Arm 5, conservativity separator (cell 8).** It fits $\Delta h$ on $h_\ell$ for all 512 tokens of a batch, in sample, with 257 coefficients for each of 256 output dimensions. A fit of pure noise of that shape scores $R^2 = 0.50$ and an asymmetry ratio of 1.41 (five draws: 0.499 to 0.501, 1.406 to 1.412), against the reported 0.78 to 0.83 and 1.35 to 1.40. A symmetric map plus noise, fitted the same way, gave an asymmetry ratio of 0.20 in one such test. And a map from $h_\ell$ alone leaves out the velocity, which a second-order step carries from layer to layer.

## 4. Arm 2 in layer time

**Method.** `scaleup/debug/riemannian_battery_recheck.py` reloads the checkpoints with the current code (no missing or unexpected weights), rebuilds the three batches and takes each model's own forward trajectory. At every layer triplet it forms $a$, $u$, the gradient of $V_\theta$ as June did ($\xi$ held at its value), the model's own conservative force (`_layer_forces` for the PARF models), and the six predictions below; means are over tokens, then batches, then the seven triplets. Replay checks rebuild each layer of the SPLM and of Fock Attention from the trajectory with the model's own step: the largest difference from the stored state is 0.0 for both.

**Direction, token-mean cosine.**

| prediction | Multi-Xi SPLM | Fock v2.1 | Fock Attention |
| --- | ---: | ---: | ---: |
| June, undamped (Jacobi parameter) | 0.727 | 0.433 | 0.436 |
| June, damped | 0.751 | 0.518 | 0.521 |
| step equation, layer time | 0.739 | 0.682 | 0.663 |
| force only | 0.461 | 0.475 | 0.453 |
| friction only | 0.408 | 0.302 | 0.319 |

**Magnitude compliance.**

| prediction | Multi-Xi SPLM | Fock v2.1 | Fock Attention |
| --- | ---: | ---: | ---: |
| June, undamped | −0.478 | −0.608 | −0.420 |
| June, damped | −1.201 | −0.975 | −0.797 |
| step equation, layer time | 0.198 | 0.243 | 0.308 |
| force only | −0.494 | −0.124 | −0.067 |
| friction only | 0.179 | 0.105 | 0.107 |

The step equation with $V_\theta$'s force alone scores within 0.001 of it (0.739, 0.682, 0.663; 0.198, 0.242, 0.307): in these models the pair force adds nothing measurable.

**Bending and the part along the motion.** The normal parts of $a$ and of the force agree with cosine 0.79 (SPLM), 0.69 (Fock v2.1) and 0.67 (Fock Attention); for the Fock models 0.99 and 0.96 at layer 1, about 0.6 from layer 3 on. Along the motion, June's undamped prediction correlates negatively with the path (−0.26, −0.21, −0.30), as the sign of §3 predicts; the step equation correlates positively (0.46, 0.40, 0.51).

**What the step equation leaves out.** One minus its magnitude compliance, per layer from 1 to 7: SPLM 0.40, 0.42, 0.42, 0.50, 0.76, 1.26, 1.86; Fock v2.1 0.49, 0.48, 0.85, 0.81, 0.83, 0.89, 0.96; Fock Attention 0.48, 0.45, 0.63, 0.61, 0.71, 0.88, 1.08. In the SPLM the projection's displacement, as a share of the step's squared length, is 0.02 at layer 1, 0.72 at layer 3 and 2.7 at layer 8: from layer 4 on the LayerNorm's correction is larger than the net step it leaves. In Fock Attention the exchange increment is 1 to 6% of the step's squared length.

![Arm 2 in layer time](../figures/riemannian_battery/arm2_layer_time.png)

*Left: the token-mean cosine between the observed second difference and each prediction, per model. Middle: the magnitude compliance of the same predictions; below zero is worse than predicting no acceleration. Right: the share of the observed second difference that the model's own layer-time step equation leaves out, per layer; above the dashed line the residual is larger than what was observed.*

**Reading.** The damped equation of motion in layer time does describe the direction of the path (cosine 0.66 to 0.74, bending 0.67 to 0.79) and part of its magnitude, but not most of it. Friction alone scores 0.18, 0.10 and 0.11 of the step equation's 0.20, 0.24 and 0.31 (for the SPLM nearly all of it), and what the step equation leaves out, growing with depth, is the projection and, in the Fock models, the non-conservative increment. June's 3 to 20% gain from damping came from adding a term along the motion to a prediction whose part along the motion had the wrong sign; the same term lowers the magnitude compliance for every model.

## 5. Arm 5 out of sample

| statistic | Multi-Xi SPLM | Fock v2.1 | Fock Attention |
| --- | ---: | ---: | ---: |
| in-sample fit, June's | 0.780 | 0.831 | 0.825 |
| held-out fit | 0.053 | 0.167 | 0.176 |
| held-out fit, pure noise | −0.340 | −0.340 | −0.340 |
| held-out fit, shuffled pairing | −0.496 | −0.596 | −0.564 |
| held-out fit, ridge | 0.298 | 0.412 | 0.398 |
| layers 1 to 7, held-out fit on the state alone | 0.027 | 0.056 | 0.067 |
| layers 1 to 7, held-out fit on the state and the incoming step | 0.712 | 0.110 | 0.295 |
| map cosine between batches, plain | −0.022 | 0.046 | 0.048 |
| map cosine between batches, ridge | 0.410 | 0.498 | 0.492 |
| asymmetry ratio, June's | 1.396 | 1.345 | 1.350 |
| asymmetry ratio, ridge | 1.364 | 1.232 | 1.238 |

Pure noise gives a map cosine of 0.00 and an asymmetry ratio of 1.41, plain or with ridge. The inputs have rank 255 of 256 (the projection centres them) and a condition number of $2.4 \times 10^{7}$ to $3.0 \times 10^{7}$; the plain fit's symmetric part therefore predicts the held-out batch catastrophically (an $R^2$ of order $-10^{10}$), so June's $R^2_{\mathrm{sym}}$ is set by the conditioning, not by the dynamics. With ridge it is 0.12 to 0.23.

![Arm 5 out of sample](../figures/riemannian_battery/arm5_held_out.png)

*Left: the coefficient of determination of the linear fit of the layer update on the layer input, in sample as in June and on a held-out batch (plain, ridge, and with the incoming step added), against pure-noise fits of the same shape in sample and held out. Middle: the cosine between maps fitted on different batches. Right: the asymmetry ratio of June's fit and of the ridge fit, against a random matrix and a symmetric map fitted the same way.*

**Reading.** June's matrix is noise: fitted on another batch it comes out uncorrelated, and its fit does not carry over. A regularised fit recovers a reproducible linear part, 0.30 to 0.41 held out, whose asymmetry ratio is 1.23 to 1.36: the map is far from symmetric, about as far as a generic matrix. That is what any map with no reason to be symmetric gives, and a second-order step has none, since the update depends on the incoming velocity; for the SPLM the incoming step raises the held-out fit from 0.03 to 0.71. The ratio cannot tell damping, the LayerNorm or anything else apart. Whether the dynamics are conservative is what the conservativity test asks of the force itself.

## 6. The checkpoints

The battery ran on 2026-06-10. The Fock v2.1 checkpoint on the Hub was replaced on 2026-08-17 by a retrain that fixes a causal leak in its registers (prefix-causal registers; the card's honest perplexity 9.70). The recheck reproduces its Arm 5 (0.831 against 0.832, 1.345 against 1.350) but not its Arm 2 (0.433 against 0.483, 0.518 against 0.558): the book's Fock v2.1 numbers come from the earlier, leaking checkpoint. The SPLM and Fock Attention reproduce to three decimals.

## 7. What stands

| arm | the number | the June reading | stands |
| --- | --- | --- | --- |
| 1 | conformal factor positive everywhere; layer means | the metric is valid; it decays monotonically | positivity holds by construction; not monotone |
| 2 | cosines 0.73 to 0.75, 0.48 to 0.56, 0.44 to 0.52 | the damped geodesic equation captures the direction; friction is in the data | the comparison used the wrong time parameter; in layer time the direction holds, the magnitude only in part |
| 3 | no correlation with entropy at 96 tokens | not significant at the tested scale | yes, as worded |
| 4 | the SPLM's energy falls at every layer; Fock jump at layer 1 | energy dissipates predictably; a computable anomaly signal | the profile yes; the anomaly is not calibrated |
| 5 | in-sample fit 0.78 to 0.83; asymmetry 1.35 to 1.40 | the dynamics are mostly linear; damping and LayerNorm break the symmetry | no: the matrix is noise; a reproducible map is generically asymmetric, for reasons the ratio cannot name |

**For the book.** The book carries this reading from v6.3: in the battery subsection (§28.12) and in the passages that lean on it, the numbers are kept and the readings that do not stand are kept as records. Among those passages are the conformal factor cited as confirmed (§28.1 and the damped regime), the list of what the battery resolves (the empirical claim before §28.12), and the asymmetry of semantic meaning (§28.18). That section, the introduction and the conclusion had cited the ratio of 1.35 to 1.40 as an asymmetry of the geodesic distance; the battery measured no distance.

## 8. Limits

- The same three TinyStories models ($d = 256$, $L = 8$) and 12 sequences as June; no Gen 3 model.
- Fock v2.1 is the retrained checkpoint (§6), and its step equation has no replay check (its register state is not rebuilt).
- Arms 1, 3 and 4 were not rerun; what §3 says of them comes from their code and the June report.
- Ridge's $\lambda$ was chosen on the held-out folds themselves, which flatters the ridge fit slightly.
- The step equation's residual mixes the projection with, for the SPLM, the gap between the velocity it carries and the step it takes; the replay separates only the projection's displacement.

## 9. Files

- Script: `notebooks/conservative_arch/scaleup/debug/riemannian_battery_recheck.py` (CPU, peak 1.9 GB, about 2 minutes after the download).
- Results: `notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/recheck/riemannian_battery_recheck.json`.
- Figures: `companion_notes/figures/_make_riemannian_battery_figs.py` writes `figures/riemannian_battery/arm2_layer_time.png` and `arm5_held_out.png`.
- June battery: [results README](../../notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/README.md), notebook `scaleup/colab_riemannian_diagnostic.ipynb`.
- Related: [Exploiting_the_Riemannian_geometry_of_conservative_language_models.md](../Exploiting_the_Riemannian_geometry_of_conservative_language_models.md), §3.5; [Jacobi_Metric_from_the_Euler_Lagrange_Equations.md](../Jacobi_Metric_from_the_Euler_Lagrange_Equations.md); [layernorm/Earlier_Readings_Reconciled.md](../layernorm/Earlier_Readings_Reconciled.md).
