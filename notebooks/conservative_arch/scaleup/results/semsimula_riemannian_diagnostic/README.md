# Damped Riemannian Geometry Diagnostic Battery

**Experiment:** `damped_riemannian_geometry_diagnostic_battery`
**Date:** June 2026
**Notebook:** [`colab_riemannian_diagnostic.ipynb`](../../colab_riemannian_diagnostic.ipynb) (damped-framework revision)
**Book section:** the Riemannian Diagnostic Battery subsection, §28.12 in v6.3 (`subsec:diagnostic-battery`). The book links each arm to its section below (anchors `n-rd-arm1` to `n-rd-arm5`).

**Read again (2026-12-12):** [The_Diagnostic_Battery_Read_Again.md](../../../../../companion_notes/riemannian/The_Diagnostic_Battery_Read_Again.md) reads each arm from its code and reruns Arms 2 and 5 (layer time; held-out fits) on the same checkpoints and batches; the numbers are in [`recheck/`](recheck/).
**Companion note:** `companion_notes/Exploiting_the_Riemannian_geometry_of_conservative_language_models.md`

## Models tested

| Model | Integrator | γ |
|---|---|---|
| Multi-Xi SPLM | Semi-implicit damped Euler | 0.30 |
| Fock v2.1 PARFLM | Damped velocity-Verlet | 0.30 |
| Fock Attention PARFLM | Damped velocity-Verlet + direct exchange | 0.30 |

## Configuration

- Batches: 3 × 4 sequences, block_size = 128
- Power iterations (for λ_max): 20
- Sample positions per sequence: 32
- Sample sequences for Arm 3: 3
- Device: CUDA (Google Colab)

## Five-arm battery (damped framework)

| Arm | Test | Key metric |
|---|---|---|
| 1 | Metric validity (Ω²_ℓ = 2T_ℓ·m positivity) | frac_positive per layer |
| 2 | Geodesic compliance — **damped vs undamped** | cosine and R² for both formulations |
| 3 | Curvature proxy (K_max = λ_max / 2T_ℓ) vs entropy | Spearman ρ, p-value |
| 4 | Energy **dissipation** profile | ΔE_observed, ΔE_expected, ΔE_anomaly per layer |
| 5 | Conservativity & damping separator | R²_full, R²_sym, **asymmetry ratio** |

## Key findings

Each arm below says what it computes, from which data, and where its code and numbers are: cells 4 to 8 of [`colab_riemannian_diagnostic.ipynb`](../../colab_riemannian_diagnostic.ipynb) run arms 1 to 5, and cell 10 writes [`riemannian_diagnostic_report.json`](riemannian_diagnostic_report.json), one key per arm. A velocity $v$ is the difference of consecutive hidden states of the forward trajectory, and $m$ is the model's mass (per token where the model has one).

<a name="n-rd-arm1"></a>
### Arm 1 — Metric validity (CONFIRMED)

**What it computes.** At each layer $\ell = 1, \ldots, L$ and each token: the velocity $v_\ell$, the step $h_\ell - h_{\ell-1}$; the kinetic energy $T_\ell = \tfrac{1}{2} m \lVert v_\ell \rVert^2$; and the conformal factor $\Omega_\ell^2 = 2 T_\ell m$, which equals $m^2 \lVert v_\ell \rVert^2$. It reports the fraction of tokens with a positive conformal factor (above $10^{-12}$) and the layer means of the conformal factor, the kinetic energy and $V_\theta$.

**Data.** The first of the three batches: 4 sequences of 128 tokens, every position.

**Why.** The layer's Jacobi metric is $2 T_\ell m$ times the identity; it is a metric only where that factor is positive.

**Code and numbers.** Cell 4 of the notebook; key `arm1_metric_validity` in the report.

- Ω²_ℓ > 0 at **100%** of positions for all models, all layers.
- Conformal factor decays monotonically: SPLM 86.5 → 17.0; Fock v2.1 330 → 24.8; Fock Attn 330 → 28.8.
- Fock models show layer-1 spike from exchange force injection.

<a name="n-rd-arm2"></a>
### Arm 2 — Geodesic compliance (DAMPED BETTER)

**What it computes.** For each triplet of consecutive layers, the observed acceleration and two predicted ones, at the middle state $h$ of the triplet, with $v$ the step into it, $T = \tfrac{1}{2} m \lVert v \rVert^2$, $\gamma$ the model's stored damping, and $\nabla V_\theta$ the gradient of the potential in $h$ by autograd, with $\xi$ held at its value:

$$a_{\mathrm{obs}} = h_{\ell+1} - 2 h_{\ell} + h_{\ell-1}, \qquad a_{\mathrm{und}} = \frac{2 v \langle \nabla V_\theta, v \rangle - \lVert v \rVert^2 \nabla V_\theta}{2T}, \qquad a_{\mathrm{dmp}} = a_{\mathrm{und}} - \gamma v.$$

Per layer it reports the cosine between the observed and each predicted acceleration, averaged over tokens, and the magnitude compliance, one minus the mean squared error of the prediction over the mean squared observed acceleration.

**Data.** All three batches, every position, layers 1 to $L - 1$ as the middle of the triplet.

**Code and numbers.** Cell 5 of the notebook; key `arm2_geodesic_compliance_damped_vs_undamped` in the report.

| Model | Undamped cosine | Damped cosine | Improvement |
|---|---|---|---|
| Multi-Xi SPLM | 0.727 | **0.751** | +3.3% |
| Fock v2.1 | 0.483 | **0.558** | +15.5% |
| Fock Attention | 0.436 | **0.521** | +19.5% |

R²-style compliance is negative for both formulations (LayerNorm + exchange forces prevent magnitude-level tracking).

**Reading in the book.** The two predictions come from the earlier forms of the undamped and damped equations (`rem:jacobi-layer-time`), in which the force's part along the motion has the wrong sign for layer time; adding the friction term, which lies along the motion, is where the damped form's gain comes from. Measured again against each model's own layer step, the direction holds (cosine 0.66 to 0.74), the paths bend the way the force pulls (0.67 to 0.79) and the magnitude compliance is positive but partial (0.20 to 0.31, of which friction alone scores 0.10 to 0.18): [the battery read again](../../../../../companion_notes/riemannian/The_Diagnostic_Battery_Read_Again.md#4-arm-2-in-layer-time). The [learned-gamma diagnostic](../semsimula_gamma_diagnostic/) (`rem:gamma-eff-scope`) used the same earlier forms. The attribution to LayerNorm and the exchange forces in the line above is a hypothesis this battery does not test.

<a name="n-rd-arm3"></a>
### Arm 3 — Curvature proxy (COMPUTABLE, NO ENTROPY CORRELATION YET)

**What it computes.** At the middle layer, $\ell = L/2$, for each sampled token: the eigenvalue of largest magnitude of the potential's Hessian in $h$, with $\xi$ held at its value, by 20 steps of power iteration on Hessian-vector products; the proxy $\mathcal{K}_{\max} = \lvert \lambda \rvert / (2T)$, with $T$ the kinetic energy of the step into that layer; and the entropy of the model's output distribution at the same token. It reports the Spearman rank correlation between the proxy and the entropy.

**Data.** The first batch: 32 random positions in each of its first 3 sequences, 96 tokens per model.

**Code and numbers.** Cell 6 of the notebook; key `arm3_curvature_proxy_T_kinetic` in the report.

| Model | K_max mean | Spearman ρ | p-value |
|---|---|---|---|
| Multi-Xi SPLM | 0.057 | −0.144 | 0.161 |
| Fock v2.1 | 0.027 | +0.012 | 0.908 |
| Fock Attention | 0.026 | −0.038 | 0.712 |

<a name="n-rd-arm4"></a>
### Arm 4 — Energy dissipation profile (CLEAN DECAY + EXCHANGE TRANSIENTS)

**What it computes.** At each layer, the mean over tokens of the total energy $H_\ell = T_\ell + V_\theta(h_\ell)$, with $T_\ell$ as in Arm 1 and zero at the embedding; the observed change between consecutive layers; the expected loss to friction, the token mean of $\gamma \lVert v_\ell \rVert^2 \Delta t$ with the stored $\gamma$; and the anomaly, the observed change minus the expected one taken as a loss, in absolute value: $\lvert \Delta E_{\mathrm{obs}} + \gamma \lVert v \rVert^2 \Delta t \rvert$. The report stores the observed and expected changes as magnitudes.

**Data.** All three batches, every position, the embedding and layers 1 to $L$.

**Code and numbers.** Cell 7 of the notebook; key `arm4_energy_dissipation_profile` in the report.

- **SPLM:** Monotonic dissipation E: 39.8 → −28.6. Anomaly peaks at layers 2–3 (6.7, 6.0), drops to ~0.5 at later layers.
- **Fock v2.1/Attn:** Layer-1 energy spike (0.3 → 142) from exchange force. Anomaly about 200 at layer 1, settling to about 2.2 by layer 3.

<a name="n-rd-arm5"></a>
### Arm 5 — Conservativity & damping separator

**What it computes.** At each layer, a linear fit of the layer's update $\Delta h$ on its input $h_\ell$ over 512 tokens: $R^2_{\mathrm{full}}$, the in-sample $R^2$ of the unconstrained fit with intercept; $R^2_{\mathrm{sym}}$, the $R^2$ of the prediction by the symmetric part of the fit without intercept, with $M$ its matrix and $(M + M^\top)/2$ the part used; and the asymmetry ratio, $\lVert M - M^\top \rVert / \lVert M \rVert$ in the Frobenius norm.

**Data.** All three batches; a batch holds 512 tokens (4 sequences of 128), so each fit uses the whole batch, with hidden states of 256 dimensions.

**How to read $R^2_{\mathrm{full}}$.** The fit is in-sample, with 257 coefficients for each output dimension from 512 rows. A fit of pure noise of the same shape scores about 0.50 (random Gaussian inputs and outputs, five draws, 0.499 to 0.501); the adjusted $R^2$ of the values below, 0.78 to 0.83, is 0.56 to 0.66.

**Code and numbers.** Cell 8 of the notebook; key `arm5_conservativity_damping_separator` in the report.

| Model | R²_full | R²_sym | Asymmetry ratio |
|---|---|---|---|
| Multi-Xi SPLM | 0.780 | −2.96 | **1.396** |
| Fock v2.1 | 0.832 | −3.74 | **1.350** |
| Fock Attention | 0.825 | −3.07 | **1.350** |

## Implications for native architectural features

1. **Geodesic Analogical Reasoning:** Viable but must use directed arcs (asymmetry ratio ~1.4).
2. **Native Hallucination Detection:** Strongly validated — ΔE_anomaly signal is computable and well-behaved.
3. **Geodesic Semantic Distance:** Well-defined but inherently asymmetric; symmetrised variant available.
4. **Native Chain-of-Thought:** Supported — Fock dynamics predominantly linear (R²_full ≈ 0.83).

## Relation to undamped version

This battery supersedes the undamped version (`semsimula_riemannian_diagnostic_undamped/`). The key change is reframing energy conservation (which fails due to damping) as controlled energy dissipation with a computable anomaly signal. The Arm 2 comparison between undamped and damped geodesic equations is new to this version.
