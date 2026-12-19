# The Kernel Mean-Field Pair Force: a Linear-Time PARF, and SARF from It

**What this note is.** A proposal and two pre-registered CPU tests. The proposal replaces the routed pair force (the sum of $\nabla V_\varphi$ over the 16 earlier tokens a score head selects) with a **mean-field pair force**: the pair potential averaged over every earlier token with weight $1/t$, with a kernel that is a finite sum of products. Such a force costs time linear in the context length, keeps a decoding state of fixed size, has a closed-form gradient, and stays conservative. The structure-level force SARF, the sum of the pair force over two structures' tokens, becomes the gradient of a dot product of two vectors, one per structure. Test KM-A asks how much of the trained routed force such a field reproduces in two trained models; test KM-T measures what it saves on a CPU. (Written 2026-12-18.)

**Status 2026-12-18: run and scored.** The calls KM1 to KM6 and KT1 to KT3 were confirmed by the author before either test ran; one of nine hits (KM1). The trained pair potential, averaged over every earlier token, does better than the routed force it was trained with, on both models; the linear-time surrogate recovers about half of the pair force's value, and saves 59% of its cost in a CPU training step (§10). The field arm of the [mean-field programme](../Mean_Field_PARFLM_Programme.md) stays closed by the author's ruling of 2026-11-22; this note does not reopen it, and a GPU arm (§11) follows only if the author decides so after these tests.

---

## Contents

1. [The question](#1-the-question)
2. [Definitions](#2-definitions)
3. [Why the routed force has no mean-field limit](#3-why-the-routed-force-has-no-mean-field-limit)
4. [The kernel mean-field pair force](#4-the-kernel-mean-field-pair-force)
5. [SARF from the mean-field pair force](#5-sarf-from-the-mean-field-pair-force)
6. [What the record already says](#6-what-the-record-already-says)
7. [Test KM-A: can the field stand in for the trained force?](#7-test-km-a-can-the-field-stand-in-for-the-trained-force)
8. [Test KM-T: what it saves on a CPU](#8-test-km-t-what-it-saves-on-a-cpu)
9. [Scripts and checks](#9-scripts-and-checks)
10. [Results](#10-results)
11. [What would follow](#11-what-would-follow)
12. [Limits](#12-limits)
13. [References](#13-references)

---

## 1. The question

The author asked (2026-12-18) whether the routed pair force, which complicates training and costs time in training and at evaluation, can be replaced by an approximation that grows more accurate as the number of particles grows, for example a mean field, fast in training and at inference; and whether such a pair force would also give SARF, which the semantic templates may need.

The cost is measured. Without the pair force, F3.1 runs 2.0, 2.7 and 3.6 times faster at inference at 512, 2,048 and 8,192 tokens ([VF0 §7.5](../depth_ladder/VF0_F31_Without_Pair_Force.md)). At evaluation in the training notebook the arms with a pair force keep the autograd graph, because the trained force is built by autograd; only the arms without one evaluate under `no_grad` ([Evaluation_Without_the_Graph.md](../productization/Evaluation_Without_the_Graph.md)).

## 2. Definitions

**The routed pair force.** In layer $\ell$, token $t$ with state $h_t$ receives

$$
f_t = -\nabla_{h_t} \Big[ s_\ell \sum_{j \in K(t)} m_{tj} V_\varphi(h_t, h_j) \Big],
$$

where $K(t)$ is the set of the 16 earlier tokens with the highest score $\pi_{tj}$ of a score head (an MLP with 32 hidden units applied to every pair $s \lt t$), $m_{tj}$ is the straight-through gate (value 1 on the selected sources), $s_\ell$ is a trained per-layer scale, and the sources $h_j$ are detached, so the force is the gradient of a potential in $h_t$. Code: `MultiXiPARFLM._pair_force_analytic` in `notebooks/conservative_arch/parf/model_parf_multixi.py`.

**The trained pair potential.** The book's structural form, summed over 4 heads in both models tested here:

$$
V_\varphi(h, h') = -C \Theta\big(\theta(h), \theta(h')\big) \Phi\big(l(h), l(h')\big) / r(h, h'),
$$

with the value angles $\theta(h) = W_\theta h$ (16 numbers), the type vector $l(h) = W_l h$ (32 numbers), the aligner $\Theta$ a tanh of a one-hidden-layer MLP of the two angle vectors, the type gate $\Phi = \exp(-c D)$ with $D = \lVert l(h) - l(h') \rVert^2$ and $c$ a small MLP of $D$, and $r = \sqrt{\lVert u - u' \rVert^2 + \varepsilon^2}$ with $u$ the LayerNormed state. Code: `StructuralVPhi` in `parf/model_parf.py`. The heads of both models are of the competitive class (`StructuralCompetitiveVPhi`), whose dense form normalises the type gate by a softmax over the sources; on the routed path the model evaluates the gathered form, which falls back to the plain structural kernel above (`forward_gathered`), so the trained force is the plain kernel on the 16 selected sources. The tests below use that kernel.

**The mean-field (Kac) scaling.** Each particle interacts with every other one, each pair with weight $1/N$, so that the total force stays bounded as $N$ grows. For a causal model, token $t$ averages over its $t$ predecessors:

$$
U_t = \frac{1}{t} \sum_{s \lt t} V(h_t, h_s).
$$

**A separable kernel.** A pair potential of finite rank $F$:

$$
V(h, h') = -C \rho \sum_{i=1}^{F} a_i(h) b_i(h').
$$

**The empirical field.** For a separable kernel the average over the predecessors needs only the mean of their features:

$$
U_t = -C \rho a(h_t) \cdot m_t, \qquad m_t = \frac{1}{t} \sum_{s \lt t} b(h_s), \qquad m_0 = 0 .
$$

$m_t$ is the first moment of the predecessors' feature vectors: the mean field of the context, in the features of the kernel.

## 3. Why the routed force has no mean-field limit

The mean-field limit is a statement about the Kac scaling. When every pair carries weight $1/N$ and the particles are weakly correlated, the force on one particle converges as $N$ grows to the force of the density of the others, with an error of order $1/\sqrt{N}$, and in the limit the particles decouple (propagation of chaos; Chaintron and Diez 2022).

The routed force is not in that scaling. It is a sum over exactly 16 sources whatever the context length, each with weight 1: a fixed-degree interaction, whose limit as $N$ grows is a sparse graph, not a field ([Mean_Field_Theory_for_Particle_Language_Models.md](../Mean_Field_Theory_for_Particle_Language_Models.md), §6.2). No approximation of the routed force itself becomes exact as the context grows. What does is a different pair force, in the mean-field scaling. The question is then whether that force does the routed force's work, which is what test KM-A measures.

## 4. The kernel mean-field pair force

**The features.** Each head of the trained potential is matched by a separable surrogate with three changes, each fitted to the trained head:

- **The aligner as a bilinear form.** $\Theta$ is replaced by $\tilde\theta(h)^\top A \tilde\theta(h')$, with $\tilde\theta(h)$ the 16 angles and a constant 1, and $A$ a 17 by 17 matrix fitted by least squares to the trained $\Theta$. A bilinear form has rank 17.
- **One bandwidth for the type gate.** $\Phi$ is replaced by $\exp(-c \lVert l - l' \rVert^2)$ with one constant $c$ fitted to the trained gate, and the Gaussian by $R$ random Fourier features (Rahimi and Recht 2007):

$$
\exp\big(-c \lVert l - l' \rVert^2\big) \approx z(l) \cdot z(l'), \qquad z(l) = \sqrt{2/R} \cos(\Omega l + \beta),
$$

with the $R$ rows of $\Omega$ drawn from a normal law of variance $2c$ per coordinate and $\beta$ uniform on $[0, 2\pi)$, fixed after the draw. The error of the approximation falls as $1/\sqrt{R}$.
- **The inverse distance as a constant.** $1/r$ is replaced by its mean $\rho$ over pairs. In 384 dimensions after LayerNorm the distances between states concentrate; KM-A reports how much $1/r$ varies.

Then $a(h) = \tilde\theta(h) \otimes z(l(h))$ and $b(h') = A \tilde\theta(h') \otimes z(l(h'))$, with $F = 17 R$ features per head, summed over the 4 heads.

**The force.** With $M_t$ the head's mean field reshaped as a 17 by $R$ matrix, the potential of token $t$ is $-C \rho \tilde\theta_t^\top M_t z_t$, and its gradient has a closed form:

$$
f_t = s_\ell \lambda_\ell C \rho \Big[ W_\theta^\top \big(M_t z_t\big)_{1..16} + W_l^\top \Omega^\top \Big( -\sqrt{2/R} \sin(\Omega l_t + \beta) \odot M_t^\top \tilde\theta_t \Big) \Big],
$$

summed over heads, where $\lambda_\ell$ is a scale per layer (fitted in KM-A, trained in an arm). Code: `kernel_mean_field.mf_force`.

**Conservative.** $m_t$ is built from detached sources, so the force on $h_t$ is the gradient of a potential in $h_t$, as the routed force is now.

**Cost.** $m_t$ is an exclusive cumulative mean, one `cumsum` over the sequence. A layer costs time of order $T F$, with no tensor of shape $T \times T$ and no router; the routed force's score head alone evaluates an MLP on all $T^2$ pairs. At decoding, a layer carries $F$ numbers per head and their count: at $R = 64$, $17 \times 64 = 1{,}088$ numbers per head, 4,352 per layer, against a routed force that must keep every earlier state. The force has a closed form, so evaluation needs no autograd graph.

**Two knobs of accuracy.**

- **The number of features $R$** sets how close the surrogate's type gate is to a Gaussian: error of order $1/\sqrt{R}$.
- **The number of particles $N$.** The empirical field $m_t$ is the mean of $t$ feature vectors, so it approaches the field of the density of the context with an error of order $1/\sqrt{t}$ for independent sources. This is the sense in which the force grows more accurate with the number of particles: the force on a token is determined, to that error, by the density of its predecessors and not by which particular ones are there. The computation itself is exact at any $N$.

**What it loses.** Two earlier tokens with the same features are indistinguishable to the field, so it cannot retrieve one specific earlier token. The routed force's top-16 selection is the one part of the pair force of the hard-attention kind, with no limit on its reach ([Upper_Bounds_for_History_Reads.md](../expressivity/Upper_Bounds_for_History_Reads.md), §4.3). The mean field is a fixed-size state carried from token to token, so it is under both ceilings of that note, as the first-generation SPLMs' fixed-weight means are. It cannot lift the expressivity class.

**Relation to earlier proposals.**

- **The content-gated mixture** of the programme (§1 there; tested as Probe A) carries $M$ component means and evaluates $V_\varphi$ at them, a monopole approximation at every $N$. The kernel form averages a separable kernel exactly.
- **The kernel options** of [Context_Mixing_Mechanisms_in_the_Conservative_Framework.md](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md) (§6.3 to §6.6) include random Fourier features, but multiply the kernel by a signed interaction of both states and keep a $T^2$ term. Here the whole potential is separable, the weights are $1/t$, and the causal sum is a cumulative mean.
- **Linear attention** (Katharopoulos et al. 2020; Choromanski et al. 2021) uses the same cumulative sum of feature products to read values. Here the sum defines a potential whose gradient is the force.

## 5. SARF from the mean-field pair force

The book defines SARF, the force between two structures, as the sum of the pair force over every pair of their constituents, and proves that it is the gradient of the structure potential (book p. 90, Proposition "Exact compositional consistency and conservativity of SARF"):

$$
U_{S_1 S_2} = \sum_{a \in S_1} \sum_{b \in S_2} V_\varphi(h_a, h_b).
$$

With a separable kernel the double sum factorises:

$$
U_{S_1 S_2} = -C \rho \alpha_{S_1} \cdot \beta_{S_2}, \qquad
\alpha_{S} = \sum_{a \in S} a(h_a), \qquad \beta_{S} = \sum_{b \in S} b(h_b).
$$

Three consequences.

- **A structure is one vector.** As a source, a structure is described completely by $\beta_S$, $F$ numbers, whatever its size. The book's multipole reduction of SARF (its Proposition on the multipole expansion) truncates an infinite series; for a kernel of rank $F$ the series ends, and $\beta_S$ is all of it.
- **The vector is a kernel mean embedding.** With random Fourier features, $\beta_S / \lvert S \rvert$ is the empirical kernel mean embedding of the structure's states (Smola et al. 2007; Muandet et al. 2017), so the SARF potential is an inner product of two structures' embeddings. Matching a structure held by a template against another costs $F$ multiplications.
- **The routed force does not give SARF exactly.** Only the selected pairs enter its sum, so its block aggregate depends on the router. The mean-field form sums every cross pair, as the book's definition does.

The force on a constituent $a$ of $S_1$ from $S_2$ is $C \rho \nabla_{h_a} \big[ a(h_a) \cdot \beta_{S_2} \big]$, the same closed form as §4 with $M_t$ replaced by the reshaped $\beta_{S_2}$. The book's test of SARF on trained models (the aggregate of the learned couplings within and across parse spans) has not run; with this form it would cost one pass per structure pair.

## 6. What the record already says

- **Probe A** ([Probe_A_Field_Pair_Force.md](Probe_A_Field_Pair_Force.md)). On F3.1 a field recovers 94 to 96% of the cost of switching the pair force off, and a context-free landscape with one centre does as well: the trained pair force acts mostly as a function of the token's own state. FO-b-PMX-K16 recovers 63 to 74%. On the deep layers of the code model the force is not field-like in direction (A2 missed), which fired the programme's stop gate; the author ruled on 2026-11-22: no field arm.
- **Addressing.** In FO-b-PMX-K16, removing the earlier occurrence of the target from the routed sources costs 4% of removing the whole pair force, and the router picks it only 1.3 times as often as chance ([Pair_Force_Recall_Split_FO_b_PMX_K16.md](../productization/Pair_Force_Recall_Split_FO_b_PMX_K16.md)). In F3.1 the pair force carries no recall; the context channels do (VF0 §7.5).
- **Value**, the loss of a model trained without the pair force: 0.056 nats on F3.1 (VF0); 0.3% on SR2; 0.63% on FO-b-PMX-K16; 0.06% on PMX-K16 ([productization/README.md](../productization/README.md)). Reliance, the loss of switching it off in the trained model, is larger: 0.27 nats on F3.1.

So the routed force does little retrieval in the models measured, and a mean field is a credible replacement where the pair force is kept. The two models tested here are those where it carries the most: F3.1 (second order, value 0.056 nats) and FO-b-PMX-K16 (first order, value 0.63%).

## 7. Test KM-A: can the field stand in for the trained force?

**What is measured.** The loss of each trained model when its routed pair force is replaced, in every layer, by a mean-field force, against the loss with the pair force off. The fraction recovered is

$$
\rho_{\mathrm{rec}} = 1 - \frac{c_{\mathrm{field}}}{c_{\mathrm{off}}},
$$

with $c$ the paired cost in nats per token against the trained model.

**From which data.** The 64 validation windows of 512 tokens of Probe A (OpenWebText; evenly spaced over the validation file), so the results sit beside Probe A's on the same tokens. Models: F3.1 and FO-b-PMX-K16, at their best checkpoints in `~/Downloads`.

**How.** `debug/kernel_mean_field_probe.py`, on the Probe A harness: the model is built from its folder tag; a base pass records each layer's input states and the model's own pair force, and the losses with the force as trained and switched off. Then, per layer:

1. **The fit.** 150,000 pairs $(t, s)$ are sampled from the recorded states, $t$ uniform in $1..511$ and $s$ uniform below $t$, which is the weight the $1/t$ field gives each pair. On two thirds, per head: $A$ by least squares on the trained aligner; $c$ by least squares on the trained type gate (a golden-section search on $\log c$); $\rho$ the mean of $1/r$. On the other third the fits are reported: $R^2$ of the aligner and of the gate, the variation of $1/r$, and the correlation of the whole surrogate with the trained $V_\varphi$.
2. **Five variants**, which attribute the loss step by step:
   - `kernel`: the trained $V_\varphi$ itself, averaged over every earlier token with weight $1/t$. Only the router is dropped. Dense, a reference.
   - `gauss`: the fitted surrogate with its Gaussian computed exactly. Adds the cost of the factorisation. Dense, a reference.
   - `rff16`, `rff64`, `rff256`: the surrogate with $R$ features, by the cumulative mean. The candidate.
3. **The scale.** Per variant and layer, $\lambda_\ell$ is fitted by least squares to the model's own force on the recorded states, as in Probe A; the force cosines and errors are reported.
4. **The substitution.** The variant's force, times $\lambda_\ell$, in every layer; the loss on the 64 windows, paired with the trained and pair-force-off losses; $\rho_{\mathrm{rec}}$ overall and in the position bands 0–31, 32–127 and 128–511.
5. **The subsampling reading.** On the recorded states, the force is computed again with a fixed random half of the source positions removed, and compared with the force from all of them. The median relative change per token is read in position bins 16–31 to 256–511, and the slope of its logarithm against $\log t$ is fitted. For the routed force the causal mask is patched; for the fields, the removed sources are left out of the mean.

**Why.** Representability bounds what a trained field could reach; it does not show that a model trained with it reaches it (§12). The variant ladder says which step costs what: dropping the router, factorising the kernel, or using finitely many features. The subsampling reading tests the property the author asked for, that the force grows more accurate as particles are added: a mean field changes less and less as sources are removed later in the window, with a slope near $-1/2$ for independent sources, while a fixed-degree force need not.

**Calls (proposed 2026-12-18 and confirmed by the author the same day, before any run; scored in §10).**

| id | call | proposed at |
| --- | --- | ---: |
| KM1 | on F3.1 the `kernel` field recovers at least three quarters of the cost of switching the pair force off | 75% |
| KM2 | on F3.1 the `rff64` field recovers at least 80% of what the `kernel` field recovers | 50% |
| KM3 | on FO-b-PMX-K16 the `rff64` field recovers at least half of the cost of switching the pair force off | 50% |
| KM4 | on F3.1 the subsampling slope of the `kernel` and `rff256` fields lies between -0.7 and -0.3 in both layers | 65% |
| KM5 | on F3.1 the subsampling slope of the routed force is above -0.15 in both layers | 55% |
| KM6 | on F3.1 the `rff64` field recovers a larger fraction in the band 128–511 than in the band 0–31 | 55% |

**Reading.**

- **KM1 and KM2 hit:** on the model where the pair force matters most, a linear-time field carries most of it, and the rest of the plan (§11) is worth the author's decision.
- **KM1 hits, KM2 misses:** the router is not needed, but the surrogate is too coarse. The next step is a learned separable kernel (features trained, not fitted), or a fit of $A$, $c$ and $\rho$ to the force rather than to the pair values.
- **KM1 misses:** averaging over every earlier token loses what the router selects. This would be the first evidence on these models that the selection matters, against the addressing readings of §6.
- **KM4 and KM5 hit:** the mean-field force converges as particles are added and the routed one does not: the theoretical distinction of §3, measured.

## 8. Test KM-T: what it saves on a CPU

**What is measured.** Wall time on the laptop CPU (8 threads, float32) of four variants of F3.1's pair force, the rest of the step unchanged:

- `routed`: the trained routed force by autograd, as the ladder notebook trains it and as its evaluation runs it;
- `routed_cf`: the same force in closed form (`VPHI_ANALYTIC_FORCE = True`), the fastest existing evaluation;
- `mf`: the kernel mean-field force at $R = 64$, with $A$ trainable and the heads' own $W_\theta$ and $W_l$;
- `none`: no pair force.

**How.** `debug/kernel_mean_field_timing.py`.

- **The training step** is a forward with targets and a backward, without the optimizer step that all variants share, on 2 sequences of 512 validation tokens. One warm-up step per variant, then 6 blocks, each running the four variants in a rotated order, so that drift cancels. Per variant the median; per block the ratio against `routed`, with a bootstrap interval over blocks.
- **Inference** is one sequence at 512 and at 2,048 tokens, in 4 rotated blocks after a warm-up; `routed` under `enable_grad`, the others under `no_grad`.
- The mean-field surrogate is not fitted for timing: its arithmetic per token is that of a fitted one.

**Why.** The engineering payoff bounds the case for the change. The CPU measures the arithmetic; a GPU arm's step time is its own measurement (§12).

**Calls (proposed 2026-12-18 and confirmed by the author the same day, before any run; scored in §10).**

| id | call | proposed at |
| --- | --- | ---: |
| KT1 | the `mf` training step is at least 1.5 times faster than the `routed` one | 70% |
| KT2 | the `mf` training step takes at most 15% longer than the `none` one | 70% |
| KT3 | at 2,048 tokens, `mf` inference is at least 2.5 times faster than `routed_cf` | 60% |

## 9. Scripts and checks

- `notebooks/conservative_arch/scaleup/debug/kernel_mean_field.py`: the surrogate (`KMFHead`), the cumulative mean (`exclusive_mean`, `source_moments`), the closed-form force (`mf_force`), the dense references (`dense_force`, `surrogate_dense`) and the fit (`fit_head`).
- `debug/kernel_mean_field_probe.py`: test KM-A. Outputs `scaleup/results/mean_field_kernel/kernel_mean_field_probe_<model>.{txt,json}`.
- `debug/kernel_mean_field_timing.py`: test KM-T. Outputs `scaleup/results/mean_field_kernel/kernel_mean_field_timing_<model>.{txt,json}`.
- `debug/kernel_mean_field_causality.py`: the end-to-end causality check added after the scoring (§10.1). Outputs `kernel_mean_field_causality_<model>.txt`.
- `companion_notes/figures/_make_kernel_mean_field_figs.py`: Figures 1 and 2, into `figures/mean_field_kernel/`.

**Checks before any reading** (in the probe's output):

- the closed-form field force against autograd of its potential;
- the cumulative mean against the dense sum over $s \lt t$ with weight $1/t$;
- the model's dense $V_\varphi$ against the head factors the fit uses;
- causality: the field at positions before 300 does not move when later states are perturbed;
- the routed force with the patched source mask and every source kept, against the force as recorded.

**Smoke runs.** Both scripts ran in `smoke=1` mode on the models' step-500 checkpoints, early checkpoints of the same architecture, to check the plumbing without reading the trained models. Their checks are given below; their readings are not results.

Smoke runs of 2026-12-18 on F3.1's step-500 checkpoint (8 windows, $R = 16$):

- **KM-A** ran end to end in 111 s at a peak of 10.4 GB. Its checks:
  - closed-form field force against autograd: relative difference $2.0 \times 10^{-7}$;
  - cumulative mean against the dense sum: $2.7 \times 10^{-7}$;
  - the dense trained kernel against the model's gathered $V_\varphi$: $4.2 \times 10^{-7}$ (the fit's head factors against it: $5.0 \times 10^{-8}$);
  - causality: no change;
  - the patched routed force with every source kept: identical to the recorded one.
- **KM-T** ran end to end at a peak of 6.1 GB. Its timings were not read. In train mode the routed force samples Gumbel noise in its router, so the warm-up losses by autograd and in closed form differ by $6 \times 10^{-4}$ nats; in eval mode the two agree to $2 \times 10^{-5}$ (Probe A's check).
- **One reading was seen.** The line filter for the checks also caught one reading of the smoke run: the routed force's subsampling slopes on the step-500 checkpoint, $-0.01$ and $+0.15$ in its two layers. The calls of §7 were written before it, and are left as written.

A first smoke run found two faults, both fixed before the run above: the dense trained kernel had been taken from `V_phi.forward`, the competitive heads' normalised form (§2), which disagreed with the routed path completely; and two readings passed tensors still attached to the graph to NumPy.

**Commands** (one job at a time; about 45 minutes and 12 GB per model for KM-A, by Probe A's runs on the same models):

```bash
cd notebooks/conservative_arch/scaleup/debug
OUT=$PWD/../results/mean_field_kernel
F31=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn
FOB=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn
python3 kernel_mean_field_probe.py $OUT $F31 name=f31_owt
python3 kernel_mean_field_probe.py $OUT $FOB name=fobk16_owt
python3 kernel_mean_field_timing.py $OUT $F31 name=f31_owt
```

## 10. Results

Scored on 2026-12-18. KM-A ran in 15 minutes on F3.1 and 25 on FO-b-PMX-K16, at a peak of 11.9 GB; KM-T ran in 11 minutes at 9.0 GB. Outputs: `scaleup/results/mean_field_kernel/`.

### 10.1 Checks

Every check of §9 passed on both models:

- the closed-form field force against autograd: relative difference $1.6 \times 10^{-7}$ (F3.1) and $1.3 \times 10^{-7}$ (FO-b-PMX-K16);
- the cumulative mean against the dense sum: $2.3 \times 10^{-7}$ and $6.2 \times 10^{-7}$;
- the dense trained kernel against the model's gathered $V_\varphi$: $2.4 \times 10^{-7}$ and $3.6 \times 10^{-7}$;
- the field force at positions before 300 after perturbing the later states: no change;
- the patched routed force with every source kept against the force as recorded: identical.

Because the exact kernel did better than the trained model, one more check was run after the scoring: the whole model with each force substituted, its tokens from position 300 on replaced at random (`debug/kernel_mean_field_causality.py`, 4 windows). The losses at positions 0 to 298 do not change at all, on both models, for the routed force, the exact kernel and `rff64`. No field reads a later position.

### 10.2 Scores

One call of nine hits.

| id | measured | result |
| --- | --- | --- |
| KM1 | the exact kernel recovers 1.34 (standard error 0.06) on F3.1 | hit |
| KM2 | `rff64` recovers 0.46, which is 35% of the kernel's 1.34 | miss |
| KM3 | `rff64` recovers 0.35 on FO-b-PMX-K16 | miss |
| KM4 | slopes: kernel -0.28 and -0.43, `rff256` -0.39 and -0.38 (layers 0 and 1) | miss, by the kernel's layer 0 |
| KM5 | slopes of the routed force -0.50 and -0.39 | miss |
| KM6 | `rff64` recovers 0.74 in the band 128–511 and 8.3 in the band 0–31 | miss as written (§10.3) |
| KT1 | the `mf` training step is 1.25 times faster than `routed` (bootstrap interval 1.23 to 1.27) | miss |
| KT2 | the `mf` step takes 1.21 times as long as `none` | miss |
| KT3 | at 2,048 tokens `mf` is 1.96 times faster than `routed_cf` | miss |

![rho per variant](../figures/mean_field_kernel/km_rho.png)

*Figure 1. The fraction of the cost of switching the pair force off that each field recovers, standing in for the routed force in every layer, on 64 windows of 512 tokens. Above 1, the field does better than the force the model was trained with. Error bars: one standard error of the cost over windows, divided by the cost of switching the force off.*

### 10.3 Readings

1. **The trained pair potential does better averaged over every earlier token than routed to 16 of them.** The exact kernel lowers the loss below the trained model's by 0.048 nats per token on F3.1 (standard error 0.008) and by 0.041 on FO-b-PMX-K16 (0.011). It is better in every position band of FO-b-PMX-K16, and in the bands from position 32 on of F3.1. The scale fitted to the model's own force is between 14 and 17 in both layers of both models, close to the 16 routed sources: a mean over all sources, times about 16, stands in for a sum over 16 of them. Two cautions:
   - This is the trained model, evaluated with a force it was not trained with, and $\lambda_\ell$ was fitted to the force, not to the loss. A model trained with the averaged force may do better or worse.
   - The exact kernel is not linear in time. It runs the type gate's network on every pair, as the router's scoring already does, so its cost is of the router's order, not of the field's.

   This agrees with what the record says about the router (§6): it addresses no better than a little above chance. The reading here is stronger: on these two models, its selection costs loss.
2. **The separable fit, not the number of features, is what loses the rest.** The separable surrogate with its Gaussian computed exactly recovers 0.57 on F3.1 and 0.69 on FO-b-PMX-K16, about what 256 features recover (0.53 and 0.64). The fits per head show where:
   - one head per layer has a type gate that a single bandwidth cannot fit (held-out $R^2$ of $-2.2$ and $-1.3$ on F3.1, with the bandwidth driven towards 0);
   - the surrogate as a whole correlates 0.84 to 0.90 with the trained $V_\varphi$ over pairs (F3.1).

   On FO-b-PMX-K16 the three feature counts recover 0.72, 0.35 and 0.64. With one random draw of features per count, the spread between draws is as large as the differences between counts.
3. **On F3.1 every field fails at the start of the context.** In the band 0–31, switching the pair force off lowers the loss by 0.053 nats, and every field raises it: by 0.07 (exact kernel) to 0.43 (16 features). This is why KM6's ratio is 8.3 there: with a negative switch-off cost, a ratio above 1 means a cost. In cost, `rff64` loses 0.39 nats in the band 0–31 and 0.046 in the band 128–511, which is what KM6 meant. Read after the fact, the likely cause is the constant scale. Fitted over all positions, $\lambda_\ell$ multiplies a mean over $t$ sources as though it were a sum over a fixed number of them, so at the first positions, where the routed force sums over all $t$ sources, the field is too strong by a factor of up to $\lambda_\ell / t$. On FO-b-PMX-K16 the fields help or break even from position 0 to 127, and cost from 128 on.
4. **The routed force stops changing as sources are added; the fields keep converging.** KM5 misses because the routed force changes most in the first bin (positions 16 to 31), where removing half the sources leaves fewer than 16 to select. Read after the fact, without that bin, the slope of the routed force is -0.04 and -0.07 on F3.1 and -0.14 and +0.03 on FO-b-PMX-K16, while the fields' slopes stay between -0.26 and -0.41 (Figure 2). This is the distinction of §3, measured: the field's error falls as particles are added, and the routed force's does not. The rate is slower than the $-1/2$ of independent sources, as §12 expected for correlated tokens.
5. **On the CPU the pair force is a third of the training step.** The step takes 18.1 s with the routed force and 11.9 s without a pair force; the field takes 14.5 s, which removes 59% of the pair force's cost. At inference over 2,048 tokens the field takes 5.6 s, against 8.3 s for the routed force under autograd and 5.4 s with no pair force. The closed-form routed force is the slowest at that length on this machine (11.0 s). The speed calls were set without the pair force's share of the step: a speed-up of 1.5 needed the field to cost nothing.

![subsampling](../figures/mean_field_kernel/km_subsample.png)

*Figure 2. How much the force changes when a fixed random half of the earlier positions is removed, against position; solid layer 0, dashed layer 1. A mean field changes less as more sources lie behind a position. The routed force, after its first bin, does not.*

### 10.4 What the decision rules say

The rule set before the run for "KM1 hits, KM2 misses" applies: the router is not needed, and the separable surrogate is too coarse. Its next step was a separable kernel with its features trained rather than fitted, or a fit of $A$, $c$ and $\rho$ to the force rather than to the pair values. Reading 1 adds a second candidate, found after the fact: keep the trained kernel and drop the router, averaging over every earlier token. It costs the order of the router's scoring, and its step time has not been measured.

## 11. What would follow

The plan before the run went to a GPU arm only if KM1, KM2 and KT1 all hit; KM2 and KT1 missed. What the results point to instead, the GPU steps only if the author reopens the field arm. Steps 1 and 2 are tests KM-R and KT-D of [Repairing the Kernel Mean-Field Surrogate](Repairing_the_Kernel_Mean_Field_Surrogate.md): a fit to the force, a mixture of Gaussians that also carries the force of $1/r$, a per-position scale, and the step time of the router-free kernel with a memory-bounded recompute. Scored 2026-12-19, three calls of six hit: fitted to the force, the surrogate evaluated exactly recovers as much as the kernel, but its random features do not carry it on F3.1, and the next step is on the CPU ([§7 there](Repairing_the_Kernel_Mean_Field_Surrogate.md#7-results)). That step is test KM-R2 of [Random Features for the Kernel Mean-Field Mixture](Random_Features_for_the_Kernel_Mean_Field_Mixture.md), scored 2026-12-19 with four calls of eight hit. One fixed draw of 256 random features per term, with the mixture fitted through it, carries the value on both models, and so do the features of a mixture capped in narrowness ([§6 there](Random_Features_for_the_Kernel_Mean_Field_Mixture.md#6-results)). The arm's code and the GPU probe that sets its projection and starting values are in [The Mixture Pair Force Arm](The_Mixture_Pair_Force_Arm.md).

1. **Two CPU repairs of the surrogate, on the same harness.** The first fits $A$, $c$ and $\rho$ to the force rather than to the pair values. The second gives each head a sum of two or three Gaussians in place of one bandwidth: still separable, with two or three times the features. Either would come with a scale that follows the number of sources at the first positions (reading 3). Both are scored again by KM-A's $\rho_{\mathrm{rec}}$, against the exact kernel's 1.34.
2. **The step time of the router-free dense kernel** (reading 1), as a fifth variant of KM-T. It decides whether dropping the router alone is worth a GPU arm.
3. **One GPU arm**, if the author reopens the field arm: F3.1's recipe with the router dropped, either with the trained kernel averaged over every earlier token or with a separable kernel whose features are trained. It would be paired against VF0, the twin without the pair force, and scored on the value earned back and the step time, as the programme's FA1 and FA2 are.

A SARF test on trained models (§5) would follow the arm, and a template that holds a structure's vector would be the first user of that force.

## 12. Limits

- **Representability is not trainability.** KM-A bounds what a field fitted to a trained model reproduces. A model trained with the field may use it differently; only an arm measures that.
- **The fit is to pair values, not to the force.** Fitting $A$, $c$ and $\rho$ to $V_\varphi$ on sampled pairs is cheap and direct. It weighs every pair alike, where the force weighs the gradient; $\lambda_\ell$ corrects only the overall scale.
- **The context is not a sample of independent particles.** Neighbouring tokens' states are correlated, so the $1/\sqrt{t}$ rate of §4 is a reference, not a prediction; KM4 measures the actual rate.
- **CPU timing.** KM-T measures arithmetic on one machine. The A100 step time depends on kernels and memory traffic and is its own measurement.
- **Two models.** Both are two-layer models on OpenWebText. The deep code model, where Probe A's A2 missed, is not tested.

## 13. References

- Chaintron, L.-P., and Diez, A. (2022). Propagation of chaos: a review of models, methods and applications. I and II. *Kinetic and Related Models* 15.
- Choromanski, K., et al. (2021). Rethinking attention with Performers. *ICLR 2021*.
- Katharopoulos, A., Vyas, A., Pappas, N., and Fleuret, F. (2020). Transformers are RNNs: fast autoregressive transformers with linear attention. *ICML 2020*.
- Muandet, K., Fukumizu, K., Sriperumbudur, B., and Schölkopf, B. (2017). Kernel mean embedding of distributions: a review and beyond. *Foundations and Trends in Machine Learning* 10(1–2), 1–141.
- Rahimi, A., and Recht, B. (2007). Random features for large-scale kernel machines. *NeurIPS 2007*.
- Smola, A., Gretton, A., Song, L., and Schölkopf, B. (2007). A Hilbert space embedding for distributions. *Algorithmic Learning Theory (ALT 2007)*.
