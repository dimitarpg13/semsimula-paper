# Random Features for the Kernel Mean-Field Mixture

**What this note is.** The design and calls of test KM-R2, the CPU step that follows [Repairing the Kernel Mean-Field Surrogate](Repairing_the_Kernel_Mean_Field_Surrogate.md) (tests KM-R and KT-D). KM-R found a surrogate of the router-free kernel that carries its value when it is evaluated exactly: a mixture of three Gaussians fitted to the kernel's force. Its random features, the part that makes it linear in time, lost all of that value on F3.1. KM-R2 asks why, and whether a fit, a cap, a better draw or more features lets the features carry it. Its answer picks the variant a GPU arm would train. (Written 2026-12-19.)

**Status 2026-12-19: scored; four calls of eight hit (KF1 to KF4).** The narrow terms of the force fit carry the features' noise and none of the value. Two linear-time variants recover at least 0.75 on both models: the features of a mixture capped in narrowness, and one fixed draw of 256 features per term with the mixture fitted through it. By the rule set before the run, the GPU arm trains the mixture with one fixed draw of 256 features per term (§6.4). The calls were written before any run of the script and confirmed by the author before any scored run. The plumbing runs found one fault, in the start of the capped fit, fixed before any scored run (§5). The arm's code is written and checked, and a short GPU probe sets its distance projection and starting values (§7).

---

## Contents

1. [What KM-R left open](#1-what-km-r-left-open)
2. [Definitions](#2-definitions)
3. [Test KM-R2](#3-test-km-r2)
4. [Calls](#4-calls)
5. [Script, checks and commands](#5-script-checks-and-commands)
6. [Results](#6-results)
7. [What follows](#7-what-follows)
8. [Limits](#8-limits)
9. [References](#9-references)

---

## 1. What KM-R left open

The numbers are $\rho_{\mathrm{rec}}$, the fraction of the cost of switching the pair force off that a variant recovers in place of the routed force ([KM-R §7](Repairing_the_Kernel_Mean_Field_Surrogate.md#7-results)).

- **The exact mixture on 32 principal directions** (`forceM_t`) recovers 1.19 on F3.1 and 1.02 on FO-b-PMX-K16.
- **The same mixture with 256 random features per term** recovers -0.41 on F3.1 (worse than no pair force) and 0.81 on FO-b-PMX-K16. Its three draws span 0.58 to 0.93 on FO-b-PMX-K16.
- **The features' force error** against the exact mixture is 0.16 in layer 0 of F3.1 and 1.47 in layer 1, at 256 per term. It halves from 64 to 256 features.

KM-R's reading of the failure was a guess, made after the fact. The force fit chose narrow Gaussians, and random features carry a narrow Gaussian's force badly. In layer 1 of F3.1, head 2's two main terms have type bandwidths of 3.1 and 2.8, against 0.26 in KM-A's fit to pair values. KM-R did not record the typical distances, so which terms are narrow for the data was not known.

## 2. Definitions

The mixture surrogate, its random features and the force fit are those of [KM-R §2](Repairing_the_Kernel_Mean_Field_Surrogate.md#2-definitions). Per head, with $\tilde{\theta}(h) = [W_\theta h, 1]$, $l = W_l h$ and $u = P \mathrm{LN}(h)$:

$$
\hat{V}(h, h') = -C \tilde{\theta}^\top A \tilde{\theta}' \sum_{m=1}^{3} w_m \exp\left( -c_m \lVert l - l' \rVert^2 - a_m \lVert u - u' \rVert^2 \right).
$$

Here $P$ holds the top 32 principal directions of $\mathrm{LN}(h)$ in the layer. The teacher is the router-free kernel's field force, and every variant carries the per-position scale $s_t = \min(t, 16)/16$ and its own $\lambda_\ell$, fitted to the routed force.

**The narrowness of a term.** For head $j$ of a layer, let $\tilde{D}$ be the median of $\lVert l_t - l_s \rVert^2$ over the pairs $s \lt t$ of the first fit window, and $\tilde{r}^2$ the median of $\lVert u_t - u_s \rVert^2$ over the same pairs. The narrowness of term $m$ is

$$
\nu_m = c_m \tilde{D} + a_m \tilde{r}^2 ,
$$

so that the term's Gaussian is $e^{-\nu_m}$ at a pair at the median distances. A term with $\nu_m$ near 0 is close to a constant; a term with $\nu_m = 5$ is below 0.01 for half of the pairs.

**Why narrowness should break the features.** One feature product $z_m(x) \cdot z_m(x')$ estimates the Gaussian with a variance of the order of $1/R$, whatever the Gaussian's value (Rahimi and Recht, 2007). Its error is of the order of $1/\sqrt{R}$, against a value of the order of $e^{-\nu_m}$, so the relative error grows as $e^{\nu_m}/\sqrt{R}$. At $R = 256$ that is about a half at $\nu_m = 2$, and 9 at $\nu_m = 5$. The force differentiates the features and adds a factor of the order of $\lVert \Omega_m \rVert$ to the noise. One draw serves every pair, so averaging over the sources removes only part of the error.

**The cap.** In a capped fit, after every step of the optimiser, each term with $\nu_m$ above $\kappa = 2$ has both of its log bandwidths lowered by $\ln(\nu_m / \kappa)$. This widens the term until $\nu_m = \kappa$ and keeps the ratio of its two bandwidths. The value 2 is where the relative error above is about a half at 256 features. At the start of a capped fit, each capped term's weight $w_m$ is also rescaled, so that the term's mean over the pairs of the first fit window is unchanged. Without that, a widened term starts up to $e^{\nu_m - \kappa}$ times too large, more than 300 steps at KM-R's step sizes can undo.

**A fit through the features.** The fits of KM-R fitted the exact mixture and drew features afterwards. A fit through the features fits the mixture's parameters with one fixed draw in the loop. Each term keeps a fixed matrix $G_m$ of standard normal entries, with $R$ rows and $d_l + p$ columns, and fixed phases $\beta_m$. Its frequencies are recomputed from the parameters at every step:

$$
\Omega_m = G_m \mathrm{diag}\left( \sqrt{2 c_m} \mathbf{1}_{d_l}, \sqrt{2 a_m} \mathbf{1}_{p} \right),
$$

where $d_l$ is the number of type dimensions and $p$ the number of distance dimensions. The loss is KM-R's, the $s_t^2$-weighted relative error of the field force against the teacher, but the force is that of the features, in closed form and linear time. The gradient reaches $A$, $w_m$ and, through $\Omega_m$, both bandwidths. The fit sees the noise of its own draw and can move the parameters to what that draw carries. A GPU arm that trains the mixture with a fixed draw would do the same thing. The fit starts from `forceM_t`'s parameters. Draw $s$ is the same as that of `rff_256_s`, so the two differ only by the fit.

**Orthogonal random features** (Yu et al., 2016). The rows of $G_m$ are drawn in blocks of $n = d_l + p = 64$. Each block is an orthogonal matrix, the Q factor of a square Gaussian matrix, and each of its rows is rescaled to the length of an independent Gaussian vector of $n$ entries. Each row is then still a standard normal vector, but the rows of a block are orthogonal to each other. The kernel is the same in expectation and the variance is lower. The columns are then scaled as in $\Omega_m$ above.

**Paired differences.** The script keeps the cost of every variant per scored window. A difference between two variants gets the standard error of its 64 per-window differences, which KM-R could not give.

## 3. Test KM-R2

**What is measured.** $\rho_{\mathrm{rec}}$ of each variant, in every layer in place of the routed force, overall and by position band (0–31, 32–127, 128–511). For features, $\rho_{\mathrm{rec}}$ of a variant is the mean over its three draws, and each draw is reported.

**From which data.** The models, scored windows, fit windows and teacher of KM-R:

- F3.1 and FO-b-PMX-K16 at their best checkpoints;
- Probe A's 64 validation windows of 512 OpenWebText tokens, scored;
- 40 windows between them, 35 to fit and 5 held out.

**The variants.**

| variant | parameters | evaluated |
| --- | --- | --- |
| `kernel_t` | the router-free trained kernel (the teacher) | exactly |
| `forceM_t` | KM-R's fit, repeated with KM-R's code and seeds | exactly |
| `capM_t` | the same fit, capped at a narrowness of 2 | exactly |
| `rff_256_s` | `forceM_t` | 256 features per term, draws 0 to 2 (KM-R's draws) |
| `orf_256_s` | `forceM_t` | 256 orthogonal features per term, three new draws |
| `rff_1024_s` | `forceM_t` | 1,024 features per term, three draws |
| `rffcap_256_s` | `capM_t` | 256 features per term, three draws |
| `rffit_256_s` | fitted through draw s of `rff_256_s` | 256 features per term |
| `rffit_64_s` | fitted through a draw of 64 features per term | 64 features per term |

Every fit runs 300 Adam steps at two windows a step, with KM-R's step sizes, clipping and kept best.

**The comparisons.**

| comparison | what it isolates |
| --- | --- |
| `forceM_t` and `rff_256` against KM-R's | that the run repeats KM-R |
| narrowness against the features' error, per term | whether narrow terms carry the noise |
| `capM_t` against `forceM_t` | what the narrow terms are worth, evaluated exactly |
| `rffcap_256` against `capM_t` | whether the features carry the capped mixture |
| `rffit_256` against `rff_256`, draw by draw | the fit through the features |
| `rffit_64` against `rffit_256` | the number of features, once fitted through |
| `orf_256` against `rff_256` | orthogonal draws |
| `rff_1024` against `rff_256` | four times the features, without a fit |

**Readings beyond the calls.**

- the narrowness of every term of every fitted variant;
- per term, the relative error of the features' force against the term's exact force, for `forceM_t` and `capM_t` at 256 features (scored window 0, each draw);
- per layer, the features' force error against the exact mixture (fixed parameters) and against the teacher (every feature variant);
- the held-out fit error of every fit;
- paired differences, with their standard errors, for the comparisons above;
- the cost by position band.

**Why.** KM-R could not say why the features fail. The variants test the narrowness account from two sides: the per-term error and the cap. They also test three cures that do not depend on the account: the fit, orthogonal draws and more features. The fit through the features is also the CPU stand-in for the arm. If one draw of 256 or 64 features, fitted through, carries the kernel's value, a model can be trained with it.

## 4. Calls

**Calls (proposed 2026-12-19, written before any run of the script, and confirmed by the author the same day, before any scored run).** All are on F3.1 unless stated otherwise. For features, $\rho_{\mathrm{rec}}$ is the mean over the three draws. A "fraction" is a ratio of $\rho_{\mathrm{rec}}$.

| id | call | proposed at |
| --- | --- | ---: |
| KF1 | over the 24 terms of `forceM_t` (two layers, four heads, three terms), the relative error of a term's force at 256 features rises with its narrowness: Spearman rank correlation at least 0.6 | 60% |
| KF2 | `capM_t` recovers at least 80% of what `forceM_t` recovers | 40% |
| KF3 | in layer 1, the features' force error of `rffcap_256` against `capM_t` is at most 0.5 (KM-R's `rff_256`: 1.47) | 60% |
| KF4 | `rffit_256` recovers at least 0.75 on both F3.1 and FO-b-PMX-K16 | 40% |
| KF5 | `rffit_64` recovers at least 0.75 on both models | 25% |
| KF6 | `orf_256` recovers at least 0.3 more than `rff_256` | 30% |
| KF7 | `rff_1024` recovers at least 0.5 | 35% |
| KF8 | on FO-b-PMX-K16, the spread of `rffit_256`'s three draws (the largest recovered fraction minus the smallest) is at most half that of `rff_256`'s | 45% |

**Reading.**

- **KF4 hits:** one fixed draw, its parameters fitted through it, carries the value on both models. The GPU arm trains the mixture with a fixed draw of 256 features per term, or of 64 if KF5 also hits, with the per-position scale.
- **KF4 misses, and another feature variant recovers at least 0.75 on both models:** the arm uses the cheapest such variant. This is read from the results; it is not a call.
- **No feature variant recovers 0.75 on both models:** the linear-time route closes for now. The GPU arm is the router-free kernel with the recompute, timed on the GPU before it runs.
- **KF1 to KF3** say whether narrow terms are the cause. If KF1 and KF3 hit and KF2 misses, the narrow terms carry value and break the features at once. A design would then need an exact path for them; that is a design question, not a run.

## 5. Script, checks and commands

- `notebooks/conservative_arch/scaleup/debug/kernel_mean_field_features.py`: test KM-R2. It builds the model, the windows and the teacher as KM-R does, and repeats KM-R's `forceM_t` fit with KM-R's seeds. Its fixed draws (`FitFeat`) recompute their frequencies from the parameters, so one class serves the fixed and the fitted variants. Outputs `scaleup/results/mean_field_kernel/kernel_mean_field_features_<model>.{txt,json}`, the per-window costs in the json, and the fitted parameters in a `.pt` file beside them.

**Checks before any reading** (in the outputs):

- a fixed draw at the initial parameters against KM-R's `MixHead.draw` with the same seed: the force;
- the closed-form force of an orthogonal draw against autograd of its potential;
- the orthogonality of the orthogonal draws within a block, and their mean squared row length against $n$;
- the cumulative mean of an orthogonal draw's features against the dense feature sum;
- causality of a fitted draw's field (positions before 300 unchanged when later states are perturbed);
- the gradient of the fit-through-features loss in one log bandwidth against a finite difference;
- after the capped fit, the largest narrowness, against $\kappa$.

**Plumbing runs** of 2026-12-19, on F3.1's step-500 checkpoint (8 scored windows, 6 fit windows, 10 and then 20 fit steps, $R = 16$, 8 and 64, one draw), after the calls were written:

- The script ran end to end in 183 s at a peak of 8.7 GB.
- Every check passed:
  - the fixed draw against KM-R's: identical;
  - the orthogonal draw's closed-form force against autograd: $1.6 \times 10^{-7}$;
  - orthogonality within a block: $2.5 \times 10^{-7}$; mean squared row length 62.6 against $n = 64$;
  - the cumulative mean against the dense sum: $2.5 \times 10^{-7}$;
  - causality: no change;
  - the fit-through gradient against a finite difference: $1.7 \times 10^{-5}$;
  - the largest narrowness after the capped fit: 2.0000.
- **The repeat of KM-R.** At 20 steps, KM-R's plumbing run's step count, the run gives KM-R's numbers exactly: $\rho_{\mathrm{rec}}$ of 1.526 for `kernel_t`, 0.673 for `forceM_t` and 0.025 for the 16 features of draw 0. The first run, at 10 steps, differed in `forceM_t` only through the step count; its losses at step 0 were KM-R's.
- **One fault, fixed.** The capped fit started from the widened terms with their weights unchanged. In layer 1, where the step-500 fit has terms of narrowness 8 to 11, the held-out error of the capped fit was 16.2. With the weights rescaled at the start (§2), it was 0.67.

These runs printed readings on the step-500 checkpoint. They were seen after the calls were written, and the calls are unchanged.

**Commands** (one job at a time; about 1 to 1.5 hours and at most 16 GB per model, estimated from KM-R's parts):

```bash
cd notebooks/conservative_arch/scaleup/debug
OUT=$PWD/../results/mean_field_kernel
F31=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn
FOB=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn
python3 kernel_mean_field_features.py $OUT $F31 name=f31_owt rss_gb=20
python3 kernel_mean_field_features.py $OUT $FOB name=fobk16_owt rss_gb=20
```

## 6. Results

Scored on 2026-12-19. F3.1 ran in 82 minutes at a peak of 9.6 GB, and FO-b-PMX-K16 in 113 minutes at 10.5 GB. Outputs: `scaleup/results/mean_field_kernel/kernel_mean_field_features_<model>.{txt,json}`, the fitted parameters in the `_params.pt` file beside them, and the logs `log_features_<model>.txt`.

### 6.1 Checks

Every check of §5 passed on both models (F3.1, then FO-b-PMX-K16):

- the fixed draw against KM-R's: identical on both;
- the orthogonal draw's closed-form force against autograd: $1.7 \times 10^{-7}$ and $1.3 \times 10^{-7}$;
- orthogonality within a block: $2.5 \times 10^{-7}$ on both, with a mean squared row length of 64.0 against $n = 64$;
- the cumulative mean against the dense sum: $2.5 \times 10^{-7}$ and $1.8 \times 10^{-7}$;
- causality of a draw fitted through: no change at positions 0 to 299;
- the fit-through gradient against a finite difference: $4.7 \times 10^{-6}$ and $2.2 \times 10^{-4}$;
- the largest narrowness after the capped fit: 2.0000 on both.

**The repeat of KM-R** is exact on F3.1: `kernel_t` recovers 1.391, `forceM_t` 1.191, and the draws of `rff_256` -0.546, -0.417 and -0.278, as in KM-R. On FO-b-PMX-K16 it gives KM-R's 1.32 and 1.02, and draws of 0.93, 0.58 and 0.93.

### 6.2 Scores

Four calls of eight hit. KF1 to KF3, KF6 and KF7 are on F3.1, KF4 and KF5 on both models, and KF8 on FO-b-PMX-K16.

| id | measured | result |
| --- | --- | --- |
| KF1 | over the 24 terms of `forceM_t`, the Spearman correlation of the narrowness with the features' relative error is 0.96 | hit |
| KF2 | `capM_t` recovers 1.346, which is 113% of the 1.191 of `forceM_t` | hit |
| KF3 | in layer 1, the force error of `rffcap_256` against `capM_t` is 0.11 (draws 0.09, 0.14 and 0.10), against 1.47 for `rff_256` against `forceM_t` | hit |
| KF4 | `rffit_256` recovers 1.296 on F3.1 and 1.030 on FO-b-PMX-K16 | hit |
| KF5 | `rffit_64` recovers 0.240 on F3.1 (draws 0.74, 0.02 and -0.04) and 0.937 on FO-b-PMX-K16 | miss, by F3.1 |
| KF6 | `orf_256` recovers 0.175 less than `rff_256` (standard error 0.016): -0.588 against -0.413 | miss |
| KF7 | `rff_1024` recovers 0.026 | miss |
| KF8 | the spread of `rffit_256`'s three draws is 0.212, against 0.348 for `rff_256`'s: 61% | miss |

The same quantities on the other model, which the calls did not cover:

- On FO-b-PMX-K16, the Spearman correlation is 0.94 and the capped mixture recovers 128% of the uncapped one. The features of the capped mixture have a layer-1 force error of 0.47, the same as those of the uncapped one. Orthogonal draws gain 0.137 (standard error 0.017), and 1,024 features recover 1.031.
- On F3.1, the spread of KF8 is 98% of the unfitted one's.

The standard error of $\rho_{\mathrm{rec}}$ is 0.05 to 0.10 for each variant on F3.1 and 0.09 to 0.14 on FO-b-PMX-K16. Paired differences over the same windows have standard errors of 0.006 to 0.12 (§2).

![rho per variant of KM-R2](../figures/mean_field_kernel/kf_ladder.png)

*Figure 1. The fraction of the cost of switching the pair force off that each variant recovers, standing in for the routed force in every layer, on 64 windows of 512 tokens. For the feature variants the bar is the mean over three draws and the dots are the draws. The dashed line is the 0.75 of KF4 and KF5. Error bars: one standard error of the cost over windows, divided by the cost of switching the force off.*

![narrowness against the features' error](../figures/mean_field_kernel/kf_narrowness.png)

*Figure 2. Per term of the mixture (two layers, four heads, three terms), the relative error of the force of 256 random features against the term's exact force, against the term's narrowness, for the force fit and the capped fit. The error is the mean over three draws, on scored window 0. The dotted line is the cap, 2.*

### 6.3 Readings

1. **The narrow terms carry the features' noise** (KF1, KF3; Figure 2).
   - Over the 24 terms of `forceM_t`, the features' error rises with the narrowness. The Spearman correlation is 0.96 on F3.1 and 0.94 on FO-b-PMX-K16.
   - Terms with $\nu_m$ below 0.2 are close to constants, and their features err by 0.3 at most.
   - In layer 1 of F3.1, six terms have $\nu_m$ from 19 to 519. Their features' force errs by 10 to 197 times the term's exact force.
   - Capped at $\kappa = 2$, no term's features err by more than 0.73 on F3.1, or 0.93 on FO-b-PMX-K16. In layer 1 of F3.1 the force error against the exact mixture falls from 1.47 to 0.11.

   The error grows with $\nu_m$ far more slowly than the $e^{\nu_m}/\sqrt{R}$ of §2: 0.25 to 0.7 for $\nu_m$ from 0.9 to 1.6, 0.5 to 5 from 4 to 13, 12 to 55 near 60, and 180 to 200 near 500. The ordering holds and the size does not. A candidate, not tested: the narrowness is taken at the median pair, while a narrow term's force comes from the nearest pairs, where its Gaussian is not small. On FO-b-PMX-K16 the cap lowers the per-term errors, but layer 1's force error against the exact mixture stays at 0.47.
2. **The narrow terms carry none of the value** (KF2). Evaluated exactly, the capped mixture recovers more than the uncapped one:
   - F3.1: 1.346 against 1.191, a paired difference of +0.155 (standard error 0.119);
   - FO-b-PMX-K16: 1.311 against 1.021, +0.290 (0.045), within 0.02 of the 1.325 of its teacher.

   The capped fit's held-out force error is the larger: in layer 0 of F3.1, 0.075 against 0.035. This repeats [KM-R's reading 3](Repairing_the_Kernel_Mean_Field_Surrogate.md#73-readings): the fit's error does not order the variants by value. A candidate, not tested: the narrow terms fit the force of the nearest pairs in the fit windows, and that fit does not carry over to the scored windows. With KF1 to KF3 all hitting, the design question of §4, an exact path for the narrow terms, does not arise.
3. **Two linear-time variants carry the value on both models** (KF4; Figure 1).
   - The features of the capped mixture, `rffcap_256`, recover 1.062 on F3.1 and 1.327 on FO-b-PMX-K16.
   - The fit through the features, `rffit_256`, recovers 1.296 and 1.030. Draw by draw, it adds 1.94, 1.77 and 1.42 on F3.1 (standard errors 0.08 to 0.11), and 0.10, 0.34 and 0.21 on FO-b-PMX-K16 (0.03), to the same draw unfitted.
   - On F3.1, `rffit_256` recovers more than the exact mixture it started from (1.191), and 0.1 less than the teacher.

   The fit through keeps narrow terms. Fitted through draw 0, head 2's main terms in layer 1 of F3.1 end at $\nu_m$ of 86 and 311. Yet that draw's force in layer 1 errs against the teacher by 0.05 (scored window 0), against 2.1 for the same draw unfitted. With the draw fixed, a term's features are a sum of 256 cosines whose frequencies the fit scales. The fit makes that sum match the teacher's force, and the sum no longer estimates the Gaussian whose bandwidths it carries. The narrowness of a term fitted through says nothing about its error.
4. **More features, or orthogonal ones, do not rescue the uncapped mixture on F3.1** (KF6, KF7).
   - At 1,024 features per term, layer 1's force error against the exact mixture halves, from 1.47 to 0.76, as the square root of the count predicts. The value rises from -0.41 to 0.03 (paired +0.44, standard error 0.04).
   - Orthogonal draws lose 0.175 (0.016) on F3.1 and gain 0.137 (0.017) on FO-b-PMX-K16, whose terms are less narrow. On F3.1 their layer-1 error is 1.54, against 1.47 for plain draws. This is not explained.
5. **One draw still decides much** (KF5, KF8).
   - At 64 features fitted through, one draw of three carries F3.1's value (0.74) and two lose it (0.02 and -0.04). All three carry FO-b-PMX-K16's (0.82 to 1.07).
   - At 256, the fit narrows the spread of FO-b-PMX-K16's draws from 0.35 to 0.21, not to half, and leaves F3.1's at 0.26 (0.27 unfitted).
   - The worst of the six draws of `rffit_256` recovers 0.93.

### 6.4 What the decision rules say

KF4 hits and KF5 misses. The GPU arm therefore trains the mixture with one fixed draw of 256 features per term, with the per-position scale ([KM-R's KR1](Repairing_the_Kernel_Mean_Field_Surrogate.md#74-what-the-decision-rules-say)). Training through a fixed draw is what `rffit_256` stands in for. KF1 to KF3 all hit: the narrow terms carry the noise and none of the value, so no exact path for them is needed.

The rules leave one choice open. `rffcap_256` also clears 0.75 on both models, and the two variants answer the noise in different ways:

- the cap keeps each term a Gaussian that its features estimate;
- the fit through lets the features become a function of their own.

An arm could carry the cap as a constraint in training, at the cost of what the fit through gains on F3.1 (1.296 against 1.062). **Decided by the author on 2026-12-19:** the arm keeps the rule's variant, without the cap, for now.

## 7. What follows

1. **The arm's code** is written and checked ([The Mixture Pair Force Arm](The_Mixture_Pair_Force_Arm.md)). It is a field option beside the router-free kernel's, `cfg.vphi_field = 'mixrff'`. It holds the three-term mixture per head, with one draw of 256 features per term fixed at initialisation, the frequencies scaled by the trained bandwidths, and the per-position scale. Its sources are live: the gradient reaches the source states through the features' running sums. Two choices need a model trained with the field: the distance projection $P$ (learned, fixed at random, or the full width) and the starting values of the bandwidths, the weights and $A$. A short GPU probe sets them, Cell 6b-18 of the ladder notebook, with its pick rules stated before it runs ([§6 there](The_Mixture_Pair_Force_Arm.md#6-the-probe-cell-6b-18)). Its step times are the GPU timing against the routed force.
2. **The GPU arm**, as in [parent §11](Kernel_Mean_Field_Pair_Force.md#11-what-would-follow): F3.1's recipe with the router dropped and the field above, paired against VF0 (the twin without the pair force) and against F3.1. It would be scored on the value earned back and on the step time, with its calls set before it runs.

## 8. Limits

- Every variant is evaluated in a model trained with the routed force, as in KM-R. A fit through the features on a frozen model is a stand-in for training with them; a trained model may adapt to its draw in ways a fit of the surrogate cannot.
- $\kappa = 2$ is set from the noise argument of §2, not tuned. One value of the cap gives one point: a cap that is too tight costs value, and one that is too loose leaves the noise.
- The narrowness uses medians from one fit window per layer.
- The calls on the narrowness account (KF1 to KF3) are on F3.1, where the features fail. FO-b-PMX-K16 is reported beside it.
- Each feature variant has three draws, and the draws of one variant differ by as much as some variants do (§6.3, reading 5).

## 9. References

- Rahimi, A. and Recht, B. (2007). Random features for large-scale kernel machines. *Advances in Neural Information Processing Systems* 20.
- Yu, F. X., Suresh, A. T., Choromanski, K., Holtmann-Rice, D. and Kumar, S. (2016). Orthogonal random features. *Advances in Neural Information Processing Systems* 29.
