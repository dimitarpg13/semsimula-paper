# Repairing the Kernel Mean-Field Surrogate, and the Cost of the Router-Free Kernel

**What this note is.** Two CPU tests that follow [The Kernel Mean-Field Pair Force](Kernel_Mean_Field_Pair_Force.md) (the parent note, tests KM-A and KM-T). KM-A found that the trained pair potential, averaged over every earlier token with weight $1/t$ and with no router, does better than the routed force the model was trained with. The linear-time separable surrogate of that kernel recovered only about half of the value. Test KM-R repairs the surrogate in three ways and scores each repair on the same harness. Test KT-D times the router-free kernel and the repaired surrogate in a CPU training step and at inference. Together they decide which variant a GPU arm would train. (Written 2026-12-19.)

**Status 2026-12-19: calls KR1 to KR6 confirmed by the author before any scored run; running.** Both scripts passed their plumbing runs (§6). KT-D is a measurement without calls (§4).

---

## Contents

1. [What KM-A left open](#1-what-km-a-left-open)
2. [Definitions](#2-definitions)
3. [Test KM-R: three repairs of the surrogate](#3-test-km-r-three-repairs-of-the-surrogate)
4. [Test KT-D: the step time of the router-free kernel](#4-test-kt-d-the-step-time-of-the-router-free-kernel)
5. [Calls](#5-calls)
6. [Scripts, checks and plumbing runs](#6-scripts-checks-and-plumbing-runs)
7. [What follows](#7-what-follows)
8. [Limits](#8-limits)
9. [References](#9-references)

---

## 1. What KM-A left open

The KM-A numbers below are the fraction of the pair force's value recovered, $\rho_{\mathrm{rec}} = 1 - c_{\mathrm{field}} / c_{\mathrm{off}}$, with $c$ the cost in nats per token against the trained model ([parent §7](Kernel_Mean_Field_Pair_Force.md#7-test-km-a-can-the-field-stand-in-for-the-trained-force)).

- **The router-free kernel:** 1.34 on F3.1 and 1.42 on FO-b-PMX-K16.
- **Its separable surrogate, exact:** 0.57 and 0.69.
- **The surrogate with 256 random features:** 0.53 and 0.64.

The surrogate, not the number of features, loses the rest ([parent §10.3](Kernel_Mean_Field_Pair_Force.md#103-readings), reading 2). Three causes can be named from the form of the surrogate and from the fits.

1. **One bandwidth cannot fit every head's type gate.** One head per layer of F3.1 has a gate that a single Gaussian fits worse than a constant (held-out $R^2$ of $-2.2$ and $-1.3$), with the fitted bandwidth driven towards 0.
2. **The constant in place of $1/r$ drops a whole term of the force.** The trained head is $V_\varphi = -C \Theta \Phi / r$. Its gradient has three terms, one through each factor:

   $$
   \nabla_{h} V_\varphi = -C \left( \frac{\Phi}{r} \nabla_{h} \Theta + \frac{\Theta}{r} \nabla_{h} \Phi + \Theta \Phi \nabla_{h} \frac{1}{r} \right).
   $$

   The surrogate replaces $1/r$ by its mean $\bar\rho$. The first two terms survive, scaled, and the third is gone: the part of the force along $u - u'$, with $u$ the layer-normed state on which the head measures $r$. No fit of the remaining parameters brings it back.
3. **The surrogate was fitted to pair values, not to the force.** Least squares on $V_\varphi$ over sampled pairs weights each pair by its value. The force is a gradient, and pairs with small values can carry large gradients.

A fourth cause is the scale, and it affects every field, the exact kernel included. On F3.1 every field raises the loss in the positions 0 to 31, where switching the pair force off lowers it ([parent §10.3](Kernel_Mean_Field_Pair_Force.md#103-readings), reading 3). The routed force sums over $\min(t, 16)$ sources and the field is a mean over $t$, so one constant scale over-weights the field at the first positions.

## 2. Definitions

**The field force of a kernel.** For a pair potential $V$ and the layer's input states $h_0, \ldots, h_{T-1}$, the force on token $t$ is

$$
f_t = -\nabla_{h_t} \frac{1}{t} \sum_{s \lt t} V(h_t, h_s),
$$

with the sources $h_s$ held fixed, as in the routed force; $f_0 = 0$. For $V = V_\varphi$, the trained heads summed, this is the **router-free kernel**, KM-A's `kernel` variant.

**The per-position scale.** With $k = 16$, the number of routed sources,

$$
s_t = \frac{\min(t, k)}{k}.
$$

A variant marked `_t` applies $\lambda_\ell s_\ell s_t$ to its field force. Here $s_\ell$ is the model's own per-layer scale, and $\lambda_\ell$ is fitted by least squares to the model's routed force, per variant and layer. From position 16 on, $s_t = 1$ and nothing changes. Before it, the mean over $t$ sources is weighted like a sum over $t$ of them, as the routed force is.

**The mixture surrogate.** Per head, with $\tilde{\theta}(h) = [W_\theta h, 1]$, $l = W_l h$ and $u = P \mathrm{LN}(h)$:

$$
\hat{V}(h, h') = -C \tilde{\theta}^\top A \tilde{\theta}' \sum_{m=1}^{M} w_m \exp\left( -c_m \lVert l - l' \rVert^2 - a_m \lVert u - u' \rVert^2 \right).
$$

The parameters are the bilinear aligner $A$, and for each of the $M$ terms a type bandwidth $c_m$, a distance bandwidth $a_m$ and a weight $w_m$. With $M = 1$ and $a_1 = 0$ it is KM-A's surrogate, with $w_1$ in the place of $\bar\rho$. The terms in $\lVert u - u' \rVert^2$ can carry $1/r$, because $1/r$ is itself a mixture of Gaussians in $r$:

$$
\frac{1}{\sqrt{r^2 + \varepsilon^2}} = \frac{1}{\sqrt{\pi}} \int_0^\infty \sigma^{-1/2} e^{-\sigma (r^2 + \varepsilon^2)} d\sigma .
$$

A few terms approximate this integral over the range of $r$ that matters. A term with $c_m = a_m = 0$ is a constant.

**The distance projection.** $P$ is a $p \times d$ matrix with orthonormal rows: the top $p$ eigenvectors of the covariance of $\mathrm{LN}(h)$ over the fit windows' states in that layer. Because $\mathbb{E} \lVert u - u' \rVert^2$ is twice the trace of the covariance, the share of the eigenvalues kept is the share of the mean squared distance kept. It is reported. The trained heads measure $r$ on the full width, $d = 384$ for these models. The projection costs accuracy; it is there for the random features (next).

**Random features of a term, and why the projection.** Each term is a Gaussian in $x = [l; u]$, with $d_l + p$ dimensions. With rows of $\Omega_m$ drawn from a normal distribution of variance $2 c_m$ in the type dimensions and $2 a_m$ in the distance dimensions, and $\beta_m$ uniform,

$$
z_m(x) = \sqrt{2/R} \cos(\Omega_m x + \beta_m)
$$

gives, in expectation over the draw (Rahimi and Recht, 2007),

$$
\mathbb{E} \left[ z_m(x) \cdot z_m(x') \right] = \exp\left( -c_m \lVert l - l' \rVert^2 - a_m \lVert u - u' \rVert^2 \right).
$$

The field is then a cumulative mean over the sources of the outer product of $w_m A \tilde{\theta}(h_s)$ with $z_m(x_s)$, as in [parent §4](Kernel_Mean_Field_Pair_Force.md#4-the-kernel-mean-field-pair-force), and the force has a closed form. The force differentiates the features, though. Each feature's gradient is a sine times a row of $\Omega_m$, whose squared length is on average $2c$ times the number of input dimensions $n$, for a Gaussian of bandwidth $c$. The exact gradient at a typical distance is of the order of $\sqrt{c}$. So the relative noise of the force per pair is of the order of $\sqrt{n/R}$. Averaging over sources removes only part of it, since one draw serves every pair. Over the full width, $n = d_l + d = 416$, no affordable $R$ carries the force. Over $n = 32 + 32 = 64$ it is about $0.5$ at $R = 256$, the same regime as KM-A's features, which used the type dimensions only ($n = 32$). The plumbing run showed the problem before the projection was added (§6).

**The force fit.** The parameters are fitted to the router-free kernel's field force (the teacher) by Adam on

$$
\mathcal{L} = \frac{\sum_t s_t^2 \lVert \hat{f}_t - f_t \rVert^2}{\sum_t s_t^2 \lVert f_t \rVert^2},
$$

with $\hat{f}$ the surrogate's exact field force. The weight $s_t^2$ is that of the scaled force. Two windows per step and 300 steps. Each kind of parameter gets a step size matched to its scale: $3 \times 10^{-3}$ times the root mean square of $A$, times the largest $\lvert w_m \rvert$, and $3 \times 10^{-2}$ for the log bandwidths. Gradients are clipped to norm 1, and the parameters with the lowest running loss (a mean over 20 steps) are kept.

**The recompute of the dense kernel in training.** A model trained with the router-free kernel needs the gradient of its loss through the field force, and so a second backward through the kernel's pair tensors, of shape (batch, $T$, $T$, hidden) in each head. Plain autograd keeps all of them until the step's backward; at a batch of 2 × 512 tokens the training step passed 20 GB of memory and was stopped. The recompute keeps no graph in the forward. In the backward, it rebuilds the graph for one chunk of query rows at a time and takes that chunk's vector-Jacobian product, the recompute FlashAttention uses (Dao et al., 2022; Chen et al., 2016). Memory is then bounded by one chunk, at the price of a second evaluation of the kernel.

## 3. Test KM-R: three repairs of the surrogate

**What is measured.** $\rho_{\mathrm{rec}}$ of each variant, in every layer in place of the routed force; the cost by position band (0–31, 32–127, 128–511); and the fraction of `kernel_t`'s $\rho_{\mathrm{rec}}$ each variant reaches.

**From which data.**

- **Scored windows:** Probe A's 64 validation windows of 512 tokens (OpenWebText), as in KM-A.
- **Fit windows:** 40 windows of 512 tokens, each midway between two of Probe A's 64 (checked: none overlaps a scored window). The fits use the first 35; the last 5 are held out and give the reported fit errors.
- **Models:** F3.1 and FO-b-PMX-K16 at their best checkpoints, as in KM-A.

**The variants.**

| variant | kernel | fitted to | evaluated |
| --- | --- | --- | --- |
| `kernel` | the router-free trained kernel, KM-A's constant scale | (none) | exactly |
| `kernel_t` | the router-free trained kernel, per-position scale; the teacher | (none) | exactly |
| `pair1_t` | KM-A's surrogate: one type bandwidth, a constant for one over the distance | pair values | exactly |
| `force1_t` | the same form | the teacher's force | exactly |
| `forceM_full_t` | three terms over the type distance and the full-width distance | the teacher's force | exactly |
| `forceM_t` | three terms, the distance on the top 32 principal directions | the teacher's force | exactly |
| `rff_R_s` | `forceM_t` with R = 64 or 256 features per term, draws s = 0, 1, 2 | (as `forceM_t`) | cumulative mean, linear time |

Every variant but `kernel` carries the per-position scale, and every variant has its own $\lambda_\ell$, fitted on the fit windows. KM-A fitted $\lambda_\ell$ on the scored windows, so `kernel` here can differ a little from KM-A's 1.34. The three terms start from KM-A's fit: one at its bandwidth with almost no distance dependence, one at its bandwidth with $a$ at one over the median squared distance, and one near-constant term with weight 0.

**The ladder of comparisons.**

| comparison | what it isolates |
| --- | --- |
| `kernel_t` against `kernel` | the per-position scale |
| `force1_t` against `pair1_t` | fitting to the force rather than to the pair values |
| `forceM_full_t` against `force1_t` | the form: more terms, and the force of one over the distance |
| `forceM_t` against `forceM_full_t` | the projection of the distance |
| `rff_R_s` against `forceM_t` | the random features |

**Readings beyond the calls.**

- the held-out fit error and median cosine of each fitted variant against the teacher;
- the fitted terms per head;
- $\lambda_\ell$ per variant;
- the share of the mean squared distance the projection keeps;
- the features' relative error against the exact mixture, for the kernel over pairs $s \lt t$ and for the field force, per draw.

**Why.** KM-A could not say which cause loses the surrogate's half (§1). The ladder takes them one at a time, and its last step is the variant a GPU arm could train in linear time.

## 4. Test KT-D: the step time of the router-free kernel

**What is measured.** The CPU wall time of five variants of F3.1's pair force, on KM-T's harness ([parent §8](Kernel_Mean_Field_Pair_Force.md#8-test-km-t-what-it-saves-on-a-cpu)): 8 threads, float32, a training step of 2 × 512 tokens in 6 rotated blocks, inference of one sequence at 512 and at 2,048 tokens in 4 rotated blocks.

- `routed`: the trained routed force by autograd, the reference;
- `mf`: KM-T's single-bandwidth field at $R = 64$;
- `mfmix`: the mixture of §2, three terms, $R = 64$ per term, a random orthonormal projection to 32 dimensions;
- `dense`: the router-free kernel, with the recompute in training (chunks of 128 query rows) and chunks of 512 at inference;
- `none`: no pair force.

As in KM-T, the surrogates are not fitted for timing; their arithmetic per token is that of fitted ones.

**Why.** `dense` is the simplest GPU candidate: nothing to fit, and it beat the routed force in KM-A. Its cost is the question: it evaluates the kernel's networks on all $T^2/2$ pairs where the routed force evaluates 16 per token, and in training it evaluates them twice. `mfmix` is the linear-time candidate, at three times `mf`'s features.

**No calls.** The plumbing run (§6) printed its timings on F3.1's step-500 checkpoint, and step times hardly depend on the weights. A call written now would be written knowing its answer, so KT-D is recorded as a measurement.

## 5. Calls

**Calls (proposed 2026-12-19 and confirmed by the author the same day, before any scored run).** All are on F3.1 unless stated otherwise. A "fraction" is a ratio of $\rho_{\mathrm{rec}}$; for `rff_256`, $\rho_{\mathrm{rec}}$ is the mean over its three draws.

| id | call | proposed at |
| --- | --- | ---: |
| KR1 | in the positions 0–31, `kernel_t` costs at least 0.03 nats per token less than `kernel` | 55% |
| KR2 | `force1_t` recovers at least 0.10 more than `pair1_t` | 45% |
| KR3 | `forceM_full_t` recovers at least 80% of what `kernel_t` recovers | 45% |
| KR4 | `forceM_t` recovers at least 80% of what `forceM_full_t` recovers | 35% |
| KR5 | `rff_256` recovers at least 80% of what `forceM_t` recovers | 45% |
| KR6 | `rff_256` recovers at least 0.75 on both F3.1 and FO-b-PMX-K16 | 30% |

**What was seen before the calls.** The plumbing runs on F3.1's step-500 checkpoint printed their readings: 8 windows, 6 fit windows, 20 to 40 fit steps, $R = 16$. They were seen before these calls were written. An early checkpoint and a fit of a few steps say little about the trained models. They were not unseen, though, and they lowered KR4.

**Reading.**

- **KR6 hits:** a linear-time surrogate carries most of the pair force's value on both models. The GPU arm would train the mixture, its features fixed and its parameters trained.
- **KR3 hits, KR6 misses:** the form is right and the features or the projection lose it. KR4 and KR5 say which; the next step would be a learned projection or more features, on the CPU.
- **KR3 misses:** a separable form fitted to the kernel does not reach it. The GPU arm would be the router-free kernel itself, with the recompute, at the step time KT-D measures.
- **KR1** says whether the per-position scale belongs in the arm's design, whichever arm it is.

## 6. Scripts, checks and plumbing runs

- `notebooks/conservative_arch/scaleup/debug/kernel_mean_field.py`: the mixture surrogate (`MixHead`, with `draw` for the features), its cumulative mean (`mix_moments`), its closed-form force (`mix_force`, through the layer norm's Jacobian and the projection), its potential for the autograd check (`mix_potential`), the scaled dense field force (`dense_force_t`), the recompute (`dense_force_recompute`) and the per-position scale (`source_scale`), beside KM-A's functions.
- `debug/kernel_mean_field_repair.py`: test KM-R. It builds the model and the scored windows with KM-A's own code, by running the first part of `kernel_mean_field_probe.py`. Outputs `scaleup/results/mean_field_kernel/kernel_mean_field_repair_<model>.{txt,json}`.
- `debug/kernel_mean_field_timing.py`: test KT-D, with `vars=routed,mf,mfmix,dense,none`; the default `vars` reproduces KM-T.

**Checks before any reading** (in the outputs):

- KM-R: the closed-form mixture force against autograd of its potential; the cumulative mean of the features against the dense sum of the feature kernel; the scaled dense force at $s_t = 1$ against KM-A's `dense_force`; causality of the mixture field (positions before 300 unchanged when later states are perturbed).
- KT-D: the recompute against plain autograd with a double backward, on 96 random states: the force, and the gradients of a random projection of it in the input and in every head weight.

**Plumbing runs** of 2026-12-19, on F3.1's step-500 checkpoint, to check the plumbing without reading the trained models:

- **KM-R** (8 windows, 6 fit windows, 20 steps, $R = 16$) ran end to end in 182 s at a peak of 8.8 GB. Its checks:
  - closed-form mixture force against autograd: relative difference $1.6 \times 10^{-7}$;
  - cumulative mean of the features against the dense sum: $2.5 \times 10^{-7}$;
  - scaled dense force against KM-A's: identical;
  - causality: no change.
- **KT-D** (one block, 512 tokens) ran end to end at a peak of 7.5 GB. The recompute against plain autograd: force $1.7 \times 10^{-7}$, gradients $3.6 \times 10^{-7}$.

**Three faults found by the plumbing runs, fixed before the calls.**

1. **The fit's step size.** Adam at $10^{-2}$ for every parameter raised the loss of layer 1 within 10 steps. The weights $w_m$ are of the order of 0.07, so one step moved them by a seventh. Hence the step sizes matched to each parameter's scale, the clipping and the kept best (§2).
2. **The features over the full width.** The diagnostic of the features against the exact mixture showed, on layer 0 at $R = 16$, a kernel error of 0.15 and a force error of 8.9. That is the noise of §2. With the projection to 32 dimensions the force error was 2.6 at $R = 16$ and 0.57 at $R = 256$, still on the step-500 checkpoint. Hence `forceM_t` beside `forceM_full_t`.
3. **The dense kernel's memory in training.** Plain autograd passed the run's 20 GB limit at 2 × 512 tokens; hence the recompute (§2).

**Commands** (one job at a time; KM-R about 40 minutes and 12 GB per model, KT-D about 20 minutes):

```bash
cd notebooks/conservative_arch/scaleup/debug
OUT=$PWD/../results/mean_field_kernel
F31=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn
FOB=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn
python3 kernel_mean_field_repair.py $OUT $F31 name=f31_owt rss_gb=20
python3 kernel_mean_field_repair.py $OUT $FOB name=fobk16_owt rss_gb=20
python3 kernel_mean_field_timing.py $OUT $F31 name=f31_owt_ktd vars=routed,mf,mfmix,dense,none rss_gb=20
```

## 7. What follows

The reading of §5 picks the variant. The GPU arm itself is the one in [parent §11](Kernel_Mean_Field_Pair_Force.md#11-what-would-follow): F3.1's recipe with the router dropped, paired against VF0, the twin without the pair force, and scored on the value earned back and on the step time. It would carry the per-position scale if KR1 hits. The arm's code would go into the ladder notebook once the variant is chosen.

## 8. Limits

- Every variant is evaluated in a model trained with the routed force. A model trained with the field may do better or worse; only the arm can say.
- The surrogates are fitted to the router-free kernel, which is itself a stand-in. A surrogate that matched it exactly would inherit its gains and its faults.
- $k = 16$ in the per-position scale is the routed source count, not a fitted number. The projection is fixed by the principal directions, not learned. 300 steps may underfit the mixture; the held-out errors are reported so that this can be seen.
- The timings are CPU timings. On a GPU, the dense kernel's cost depends on how its pair tensors are tiled. The recompute here is the plain PyTorch form, not a fused kernel.

## 9. References

- Chen, T., Xu, B., Zhang, C. and Guestrin, C. (2016). Training deep nets with sublinear memory cost. arXiv:1604.06174.
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A. and Ré, C. (2022). FlashAttention: fast and memory-efficient exact attention with IO-awareness. *Advances in Neural Information Processing Systems* 35.
- Rahimi, A. and Recht, B. (2007). Random features for large-scale kernel machines. *Advances in Neural Information Processing Systems* 20.
