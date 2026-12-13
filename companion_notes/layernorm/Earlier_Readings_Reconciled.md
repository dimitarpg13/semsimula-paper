# The Earlier Damping Reading, Reconciled: Friction, the Forces and the Projection

**Status (2026-12-12).** Reading done on SR2-NP-L8 and SR2-NP-L8-LN0 (best checkpoints, 0.53B tokens) and on the earlier study's own model, the original SPLM. It answers the red passage of the book's §18 (`par:learned-gamma-diagnostic`), which the author counted as resolvable with existing data for the v6.3 release (plan D10). The book text is not changed here.

**In one paragraph.** An earlier study read the per-layer kinetic energy of the original SPLM, found it decaying far more slowly than its damping parameter implies (an effective damping of 0.13 against 0.93), and attributed the difference to the per-step LayerNorm, "a counter-damping force that absorbs about 85% of the intended dissipation". The projection, in that model as in the Gen 3 models, moves the position and never the velocity the kinetic energy is read from. Split exactly, the earlier figure is the forces' work: in that model the forces put back 95% of what friction removes. In the Gen 3 models they put back more than friction removes at every layer, so the kinetic energy grows, by a median factor of 1.65 per layer; and SR2-NP-L8-LN0, which has no projection at layers 1 to 7, grows the same way (1.63). The projection's own action is on the position: at SR2-NP-L8's layers 1 to 7 it removes 53% to 84% of each step's displacement energy, almost all of it along the radius.

## Contents

1. [The question](#1-the-question)
2. [Definitions](#2-definitions)
3. [Method](#3-method)
4. [The earlier study's model](#4-the-earlier-studys-model)
5. [The Gen 3 models](#5-the-gen-3-models)
6. [What it means](#6-what-it-means)
7. [Limits](#7-limits)
8. [Files](#8-files)

## 1. The question

The book (§18, `par:learned-gamma-diagnostic`) quotes a follow-up ablation study of the original SPLM, [Exploiting_the_Riemannian_geometry_of_conservative_language_models.md](../Exploiting_the_Riemannian_geometry_of_conservative_language_models.md), §3.7 and §3.8: LayerNorm "acts as a persistent counter-damping force that absorbs about 85% of the intended dissipation, reducing the effective inter-layer kinetic-energy decay rate by a factor of about 5 to 7"; for the baseline with learned damping 0.93 the empirical effective damping is 0.13. The study read the effective damping as minus the logarithm of the median ratio of consecutive layers' mean kinetic energy (`colab_gamma_diagnostic.ipynb`, from the ratios logged by `colab_kinetic_rate_regularisation.ipynb`).

The book marks the attribution red: the projection never acts on the velocity, so it cannot act on the friction as a force does, and a decay rate read from the forward pass also carries the work the forces do. This note measures the three candidates separately: friction, the forces and the projection.

## 2. Definitions

All quantities are per token and per layer step $\ell$, with $m$ the token's mass and $\Delta t$ the layer step.

**The velocity.** The Gen 3 integrator carries a velocity $v$ in the pair $(h, h_{\mathrm{prev}})$ and decodes it as

$$
v = \frac{h - h_{\mathrm{prev}}}{\Delta t}.
$$

The step returns `encode_velocity(h_new, v_new, dt)` with the position after the projection (`parf/model_parf_multixi.py`, `_layer_step_langevin_core`), so the projection changes $h$ and leaves $v$ as the step computed it. The original SPLM carries $v$ as a separate variable and projects only $h$ (§4).

**Kinetic energy.** $T = \tfrac{1}{2} m \lVert v \rVert^{2}$. Write $T_{\mathrm{in}}$ for its value before step $\ell$ and $T_{\mathrm{out}}$ after it; $T_{\mathrm{out}}$ of one layer is $T_{\mathrm{in}}$ of the next.

**The T-ratio and the earlier effective damping.** Write $\bar{T}_{\ell}$ for the mean over tokens of the kinetic energy after layer $\ell$. For $\ell \ge 1$ the ratio and the earlier study's effective damping are

$$
r_{\ell} = \frac{\bar{T}_{\ell}}{\bar{T}_{\ell-1}}, \qquad \gamma_{\mathrm{emp}} = -\ln \mathrm{median}_{\ell} r_{\ell} .
$$

**The step (Gen 3).** A, B, O, A: A is the exact damped flow of the frozen low-rank spring for $\Delta t / 2$ on the span of the retained modes $U$, with friction inside it, and free drift on the complement; B is the kick, every force A does not carry; O is the exact friction $e^{-\gamma \Delta t}$ on the complement; the second A repeats the first; then the projection of the position. With friction alone the velocity shrinks by $e^{-\gamma \Delta t}$, so the T-ratio would be $e^{-2\gamma \Delta t}$, which is $0.819$ at $\gamma = 0.1$ and $\Delta t = 1$.

**Friction's removal $D$.** The energy friction takes along the step's actual path. Inside an A substep, with $w(s)$ the mode velocities of the closed-form flow at time $s$,

$$
D_{A} = \int_{0}^{\Delta t/2} \gamma m \lVert w(s) \rVert^{2} \mathrm{d}s ,
$$

and in O, on the complement, with $v_{B}$ the velocity after the kick and $v_{O}$ after the friction,

$$
D_{O} = T(v_{B}) - T(v_{O}), \qquad D = D_{A} + D_{O},
$$

with both A substeps counted in $D_{A}$.

**The forces' work $W$.** Inside an A substep, with $a$ the constant part of the low-rank force over $m$, $\omega_{0}^{2}$ the modes' stiffness over $m$ and $x(s)$ the modes' displacement,

$$
W_{A} = \int_{0}^{\Delta t/2} m w(s) \cdot \bigl( a - \omega_{0}^{2} x(s) \bigr) \mathrm{d}s ,
$$

and in B, with $v_{A}$ the velocity before the kick,

$$
W_{B} = T(v_{B}) - T(v_{A}), \qquad W = W_{A} + W_{B}.
$$

Since the velocity on the complement does not change in A,

$$
T_{\mathrm{out}} - T_{\mathrm{in}} = W - D
$$

holds exactly, and $W/D$ is the share of friction's removal the forces put back: above 1 the kinetic energy grows.

**The projection on the trajectory.** A trajectory shows the step as the displacement $\Delta$ from $h_{\mathrm{in}}$ to $h_{\mathrm{out}}$; before the projection it is $\Delta_{\mathrm{pre}}$, from $h_{\mathrm{in}}$ to the state $h_{\mathrm{pre}}$ the projection receives. The displacement energy is $T_{D} = m \lVert \Delta \rVert^{2} / (2 \Delta t^{2})$, and the share the projection removes is $1 - T_{D} / T_{D,\mathrm{pre}}$. Its removal $R = h_{\mathrm{pre}} - h_{\mathrm{out}}$ has the radial share $(R \cdot u)^{2} / \lVert R \rVert^{2}$, with $u$ the unit centred pre-projection state.

## 3. Method

**Data.** The best checkpoints of SR2-NP-L8 (step 31,000) and SR2-NP-L8-LN0 (step 31,000), each built from its run folder by `code_arm.build`. The tokens are 8 windows of 512 from the OpenWebText validation split, batch seed 20261009: the windows of `debug/no_layernorm_check.py`. Eval mode, no gradients.

**Code.** `notebooks/conservative_arch/scaleup/debug/kinetic_decay_split.py`. It wraps two functions without changing what they return:

- the layer step, to decode $v$ before and after it and to read the state before the projection;
- `lowrank_damped_substep`, to record each A substep's inputs. From them the script evaluates $w(s)$ and $x(s)$ in closed form (`cfc_baoab.damped_mode_coefficients`, float64) at 17 points and integrates $D_{A}$ and $W_{A}$ by Simpson's rule on 16 intervals.

The velocity after the kick is recovered by undoing O on the complement,

$$
v_{B} = P_{U} v_{O} + e^{\gamma \Delta t} (I - P_{U}) v_{O},
$$

where $P_{U}$ projects onto the retained modes; O does not touch their span.

**Why the path integral and not a counterfactual.** Friction acts on the velocity the forces have just added, so friction alone applied to $T_{\mathrm{in}}$ undercounts it. The path integral makes $W$ and $D$ add up to the change exactly, so each is the energy that actually went that way.

**Checks.** All passed; the largest values over both models:

| check | largest |
| --- | ---: |
| the trained loss equals the earlier readings' on the same windows (4.0125 and 4.0621 nats) | equal to 4 decimals |
| the first A substep receives the decoded velocity | 0 |
| the closed-form velocity at the end of an A substep against the substep's own (float32) | 7.0e-6 |
| the balance in each A substep against the work less the removal, relative | 8.5e-6 |
| the kinetic energy from the step's own output against the last A substep's velocity, relative | 5.1e-7 |
| the retained modes are the same in both A substeps | 0 |

The fifth row is the projection's effect on $T$: none, up to rounding.

**The earlier study's model.** Its step is $v \leftarrow (v + \Delta t f / m) / (1 + \gamma \Delta t)$, then $h \leftarrow \mathrm{LN}(h + \Delta t v)$ (`colab_kinetic_rate_regularisation.ipynb`, `integrate_with_kinetic`). The friction is one scalar factor applied after the kick, the same for every token, so from the mean kinetic energies the checkpoint stores (`kin_profiles`, the last training snapshot, the numbers the earlier reading used) the split is exact. With $f = (1 + \gamma \Delta t)^{2}$, the kinetic energy after the kick at layer $\ell$ is $\bar{T}_{\ell} f$, so

$$
W_{\ell} = \bar{T}_{\ell} f - \bar{T}_{\ell-1}, \qquad D_{\ell} = \bar{T}_{\ell} f - \bar{T}_{\ell} .
$$

The same script computes it (`splm-profile=<checkpoint>`).

## 4. The earlier study's model

The baseline checkpoint (learned damping 0.934, $\Delta t = 1$, 6 layers, step 1,950) reproduces the study's figures: median ratio 0.881, $\gamma_{\mathrm{emp}} = 0.127$, and $1 - \gamma_{\mathrm{emp}} / \gamma = 0.864$, the book's "about 85%".

| layer | kinetic energy in | out | ratio | forces' work over T in | friction's removal over T in | work over removal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.102 | 9.312 | 1.023 | 2.827 | 2.804 | 1.008 |
| 2 | 9.312 | 5.870 | 0.630 | 1.358 | 1.728 | 0.786 |
| 3 | 5.870 | 4.988 | 0.850 | 2.179 | 2.329 | 0.935 |
| 4 | 4.988 | 5.229 | 1.048 | 2.922 | 2.874 | 1.017 |
| 5 | 5.229 | 4.606 | 0.881 | 2.295 | 2.414 | 0.951 |

At every layer the kick more than triples the kinetic energy and friction removes nearly all of it again; over the five layers the forces put back 94.5% of friction's removal. The projection does not enter $T$ at all. What the study called the projection absorbing the dissipation is the forces' work.

Two smaller points. The study took $e^{-\gamma} = 0.393$ as the intended ratio; this integrator's friction alone gives $(1 + \gamma \Delta t)^{-2} = 0.267$, against which the share of friction cancelled is 90%, not 86%. And the effective dampings the study lists for the four runs trained from scratch with a kinetic loss (0.84 to 1.02, the run without LayerNorm among them) are artefacts: the logged ratio divides by $\bar{T}_{\ell-1} + \epsilon$ with $\epsilon = 10^{-6}$, and in those runs the kinetic energy collapsed below $8 \times 10^{-7}$. Their true median ratios are 1.14: the kinetic energy grows, with the projection (three runs) and without it (one).

## 5. The Gen 3 models

Both models: $\gamma = 0.1$, $\Delta t = 1$, friction alone $0.819$ per step. Means per token over 4,096 tokens.

**SR2-NP-L8, the projection after every layer.**

| layer | T in | T out | ratio (median per token) | friction's removal | forces' work | work over removal | displacement energy removed by the projection | its radial share |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.198 | 0.214 | 1.080 (0.999) | 0.045 | 0.061 | 1.35 | 77% | 0.999 |
| 2 | 0.214 | 0.237 | 1.107 (1.035) | 0.051 | 0.074 | 1.45 | 80% | 0.999 |
| 3 | 0.237 | 0.417 | 1.764 (1.782) | 0.077 | 0.257 | 3.36 | 84% | 0.997 |
| 4 | 0.417 | 0.546 | 1.310 (1.322) | 0.111 | 0.240 | 2.16 | 84% | 0.995 |
| 5 | 0.546 | 0.903 | 1.654 (1.873) | 0.162 | 0.519 | 3.20 | 70% | 0.982 |
| 6 | 0.903 | 1.900 | 2.103 (2.211) | 0.305 | 1.302 | 4.27 | 53% | 0.967 |
| 7 | 1.900 | 3.646 | 1.919 (1.964) | 0.581 | 2.328 | 4.00 | 62% | 0.987 |

**SR2-NP-L8-LN0, the projection after layer 0 only.**

| layer | T in | T out | ratio (median per token) | friction's removal | forces' work | work over removal | displacement energy removed by the projection |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.045 | 0.046 | 1.021 (1.014) | 0.009 | 0.010 | 1.11 | none applied |
| 2 | 0.046 | 0.071 | 1.523 (1.493) | 0.012 | 0.037 | 2.98 | none applied |
| 3 | 0.071 | 0.073 | 1.029 (1.042) | 0.019 | 0.021 | 1.11 | none applied |
| 4 | 0.073 | 0.130 | 1.788 (1.808) | 0.026 | 0.084 | 3.18 | none applied |
| 5 | 0.130 | 0.321 | 2.469 (2.400) | 0.055 | 0.246 | 4.49 | none applied |
| 6 | 0.321 | 1.015 | 3.159 (3.118) | 0.147 | 0.841 | 5.71 | none applied |
| 7 | 1.015 | 1.653 | 1.629 (1.641) | 0.280 | 0.918 | 3.28 | none applied |

The earlier reading applied to them gives median ratios of 1.654 and 1.629, so $\gamma_{\mathrm{emp}}$ is $-0.50$ and $-0.49$: there is no decay to absorb. Most of the work is the kick's; the spring's work inside the A substeps is small and of either sign (the per-substep numbers are in the outputs). At layer 0 the projection carries the embedding onto the sphere, so the displacement there grows instead (14 times in SR2-NP-L8, 35 in SR2-NP-L8-LN0).

![Left: the forces' work over friction's removal per layer for the three models; right: the share of each step's displacement energy the projection removes, SR2-NP-L8 against SR2-NP-L8-LN0.](../figures/layernorm/kinetic_split.png)

*Figure 1. Left: per layer, the forces' work over friction's removal; on the dashed line the forces put back exactly what friction takes. Right: per layer, the share of the step's displacement energy the projection removes. Script: `figures/_make_kinetic_decay_figs.py`.*

## 6. What it means

- **The projection does not act on the friction.** In both model families it moves the position and leaves the carried velocity as the step computed it: by the code, and by the check in §3 (5e-7).
- **The forces do.** A kinetic energy read from the forward pass changes by the forces' work less friction's removal. In the earlier study's model the two nearly balance, which is the slow decay the study saw; in the Gen 3 models the forces win at every layer and the kinetic energy grows.
- **The control rules the projection out as the cause.** SR2-NP-L8-LN0 has no projection at layers 1 to 7 and its kinetic energy grows like SR2-NP-L8's: median ratio 1.63 against 1.65, the forces 1.1 to 5.7 times friction against 1.4 to 4.3. The earlier study's own run without LayerNorm, read without the epsilon, grows too (§4).
- **What the projection does instead.** It removes most of each step's displacement, along the radius: 53% to 84% of the displacement energy at SR2-NP-L8's layers 1 to 7, with a radial share of 0.97 to 1.00. That is the radial velocity the trained model keeps and the projection keeps cancelling ([The_Plain_Arm_Readings.md](The_Plain_Arm_Readings.md), the velocity's radial share).
- **What is not tested here.** The study's analytic account (§3.8 of its note) is about total energy: the projection raises the potential by holding the state at a radius where the wells are steep, and keeps the forces large. This reading does not measure the potential. It shows that the kinetic decay's departure from friction is the forces' work, and that the forces outweigh friction where no projection acts.

**For the book.** The attribution in §18 can be stated plainly: the slow decay is the forces' work offsetting friction (95% in that model), not the projection, which never touches the velocity; in the Gen 3 models the forces outweigh friction with or without the projection. The wording goes into the release's correction batch (A0), for the author's approval.

## 7. Limits

- One seed per model, and 4,096 tokens for the Gen 3 models; the per-layer ratios agree with their per-token medians to within 0.2 at every layer.
- The earlier study's figures come from one training batch at step 1,950, as that study read them; the split uses those stored means.
- The friction inside the A substeps is integrated by Simpson's rule; its error, measured by the balance check, is below $10^{-5}$ of the work and removal.
- The 2B checkpoint of SR2-NP-L8 was not read; nothing here depends on the training budget, but the numbers are the 0.53B models'.

## 8. Files

- Script: `notebooks/conservative_arch/scaleup/debug/kinetic_decay_split.py` (Gen 3 models; `splm-profile=` for the original SPLM).
- Outputs: `kinetic_decay_sr2-np-l8-0p5b-best.json` and `_output.txt` in SR2-NP-L8's results folder, `layernorm/`; `kinetic_decay_sr2-np-l8-ln0-best.json` and `_output.txt` in SR2-NP-L8-LN0's; `kinetic_decay_splm-baseline.json`, `kinetic_decay_splm-kin_0.1_noLN.json` and their outputs in `results/semsimula_gamma_diagnostic/`.
- Figure: `figures/layernorm/kinetic_split.png`, from `figures/_make_kinetic_decay_figs.py`.
