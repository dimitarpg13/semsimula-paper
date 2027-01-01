# Experiment Index

The paper uses short experiment codes (P10g, SQ3, VR2, etc.) throughout.
This file is the master index: look up any code to find what it tests,
where it appears in the paper, which notebook runs it, and where the
result artefacts live.

**Convention.** Most notebooks are multi-arm: a `CELL` variable at the
top selects the experiment.  Set `CELL`, then execute all cells
sequentially.  See [COLAB_NOTEBOOKS.md](COLAB_NOTEBOOKS.md) for Colab
run instructions.

**Links from the book.** Entries that start with an HTML anchor, such as
`<a name="sr3-crit"></a>**SR3-crit**`, are the targets of the experiment
names linked in the book (the `\expt` macro). Keep each anchor and the
bold name after it unchanged; the book's build reads them from this file.
To add an entry, give it a new anchor (lower case, letters, digits and
hyphens) and the name exactly as the book writes it.

---

## Quick-lookup table

| Code | Book (current; "June 2026" = old numbering) | One-line description | Status |
|------|-----------|---------------------|--------|
| [A1–A10](#a1a10) | Table 26 | Structured V_theta TinyStories sweep (SQ1–SQ4 + MLP variants) | completed |
| [B1–B2](#a1a10) | Table 26 | MLP V_theta baselines for structured V_theta comparison | completed |
| [SPLM-SVT-A1–A5](#splmsvt) | §22.4.2 | Structured V_theta (SQ3) sweep on Multi-Xi SPLM — 5 arms, best A2 **13.33 PPL** | completed |
| [PARF-SVT-A2](#parfsvt) | §22.4.3 | Structured V_theta (SQ3) on Multi-Xi PARFLM — A2 arm, **12.27 PPL**, 0.17 PPL gap | completed |
| [Fock-SVT-A2](#focksvt) | §22.4.4 | Structured V_theta (SQ3) on Fock-PARFLM v2.1 — A2 arm, **10.36 PPL**, Fock paradox | completed |
| [D1–D9](#d1d9) | Table 98 | FockPARF v2 debug cells on TinyStories | completed |
| [D6–D10](#d6d10) | Table 98 | Planned QFT v2.1 incremental tests | planned |
| [DY1–DY11](#dyck-gen1) | §11.8 | Dyck-2 per depth on the Gen 1 SPLMs, against a matched transformer and LSTM | done (9 of 11 calls hit) |
| [WF1–WF6, WC1–WC10](#dyck-where-fail) | §11.8 | Where the Gen 1 SPLMs with the context trained fail on Dyck-2: damping, position, training to depth 32, width | stages A, B, C1 and C2 done (WF1–WF6: 3 of 6 hit; WC1–WC10: 7 of 10 hit) |
| [E-init / E15](#einit) | §13.7 | Forward integration of Euler–Lagrange from GPT-2 initial conditions | completed |
| [E1](#e1ms) | Table 7 | Multi-seed SPLM validation with LN-after-step rescue | completed |
| [E1–E3](#e1e3) | §16.6 | Scalar-potential fits (seven functional forms) | completed |
| [E4](#e4damp) | Table 8 | Controlled-γ damping sweep on SPLM | completed |
| [E5](#e5) | §16.6 | Velocity-coupled electromagnetic-analogue gauge sweep | completed |
| [E8](#e8) | Table 86 | Pre-registered inference benchmark (quality, wall-clock, Pareto) | completed |
| [E9](#e9) | Table 11 | SPLM scale-up validation on H100 (TinyStories d=256, L=8) | completed |
| [E10](#e10) | Table 12 | γ-transfer diagnostic: γ* at scale-up | completed |
| [F1–F6](#f1) | §10.8 | Six-falsifier programme testing v0 staircase and MCS bounds | partial |
| [F2-baseline / F2-fock-v1 / F2-fock-v2](#f2baseline) | Table 98 | FockPARF v2 Dyck-2 controlled comparison | completed; does not count (see the entry) |
| [FR0–FR4](#fr) | Table 33 | FockPARF V_theta regularisation sweep | completed |
| [G1–G3](#g1) | Table 33 | Planned PARF γ / d_V / em_ln confound sweeps | planned |
| [H0 + H1](#h0h1) | Table 18 | Hybrid schedule sweep at S=1 | completed |
| [H1.5](#h1p5) | Table 19 | V_theta-narrow FLOP-arm ablation | completed |
| [H2](#h2) | Table 20 | Hybrid paired confirmation at n=5 | completed |
| [H6](#h6) | Table 21 | Substack-restricted shared-V_ψ separator test | completed |
| [HR0–HR4](#hr) | Table 33 | Hybrid V_theta regularisation sweep | completed |
| [KM1–KM6, KT1–KT3](#kernel-mean-field) | — | Kernel mean-field pair force in place of the routed (top-16) one: substitution on F3.1 and FO-b-PMX-K16, convergence with the number of sources, CPU timing | done (1 of 9 calls hit) |
| [KR1–KR6, KT-D](#kernel-mean-field-repair) | — | Repairs of the kernel mean-field surrogate (per-position scale, force fit, Gaussian mixture, distance projection, random features) on F3.1 and FO-b-PMX-K16; CPU step time of the router-free kernel | done (3 of 6 calls hit) |
| [KF1–KF8](#kernel-mean-field-features) | — | Random features for the kernel mean-field mixture: narrowness of the terms against the features' error, a cap on the narrowness, a fit through one fixed draw, orthogonal features, 1,024 features, on F3.1 and FO-b-PMX-K16 | done (4 of 8 calls hit) |
| [MA1–MA6, CN1–CN2, CX1–CX3, SM1, FS1–FS3](#mixture-pair-force-arm) | §20.6.2, §29.11 | The router-free mixture pair force trained on GPU in place of the routed one: F3.1-mix and SR2-mix on OpenWebText, FO-b-PM2-CODE-mix on Python code, with FO-b-PM2-CODE-NP, the code recipe without a pair force; on the CPU, why F3.1's per-layer flow does not settle (FS) | F3.1-mix: 6 of 6 hit; FO-b-PM2-CODE-NP: CN1, CN2 hit; FO-b-PM2-CODE-mix: CX1, CX2, CX3 miss; SR2-mix: SM1 hit; FS1–FS3 miss |
| [SG1–SG4, KC1–KC3](#mixture-code-why) | — | Why the mixture earns nothing on code: where the routed force's gain over the twin lies on the code tokens (SG), and the kernel ladder on the frozen code model (KM-C), on the CPU | SG1, SG3, SG4 hit; SG2 miss; KC1 miss; KC2, KC3 not read |
| [L1–L3](#l1l3) | Table 99 | TinyStories Phase 2 large-scale architecture comparison | completed |
| [M1–M4](#m1) | Table 56 | First-order vs second-order ODE trajectory fitting on GPT-2 | completed |
| [multixi_buggy_2k / multixi_pilot_fixed](#multi-ξ-leak-fix-forensics) | §15.14.3, Tab 26 (June 2026) | Multi-ξ K-channel SPLM leak-fix forensic runs | completed |
| [N5](#n5) | §18.3 | Five-seed paired confirmation at scale-up | completed |
| [OQ-1](#oq1) | §19.9 | Pre-registered structural-vs-MLP V_phi ablation | completed |
| [P0](#p0) | §19.9 | PARF smoke verification and causal-violation probe | completed |
| [P1](#p1) | Table 24 | PARF structural V_phi at seed 0 | completed |
| [P1.5 / P1.5a](#p1p5) | Table 24 | OQ-1 ablation: structural vs unstructured MLP V_phi | completed |
| [P1.6](#p1p6) | §19.9 | Wider structural V_phi capacity disambiguation | completed |
| [P5](#p5) | §19.9 | Stage 1.5 Gumbel-softmax sparsity at top-k=4 | completed |
| [P6](#p6) | Table 24 | Channel-level gate-selectivity diagnostic | completed |
| [P7 / P8](#p7p8) | Table 24 | Force-balance and saturation-fix patches | completed |
| [P10d–P10j](#p10d) | Table 24 | P10 ablation ladder on TinyStories | completed |
| [P1–P5 (Fock)](#p1p5fock) | Table 98 | FockPARF improvement sweep closing ~40 PPL gap | completed |
| [PR0–PR4](#pr) | Table 33 | PARFLM V_theta regularisation sweep | completed |
| [Q0–Q8](#q0) | Table 98 | QFT v2.1 incremental creation-gate improvements | completed |
| [Q9c / Q9d](#q9c) | §19.9; §18.3 | PARF-augmented SPLM (Q9c) and Helmholtz hybrid (Q9d) | completed |
| [R6.*](#r6h0) | Table 2 | R6 information-bottleneck ladder | completed |
| [S1–S4](#s1s4) | Table 99 | TinyStories v3: PARF vs FockPARF vs Hybrids with SQ3 V_theta | completed |
| [Scope 3](#scope3) | Table 4 | Leak-free S=5 retrain of v2 SPLM experiments | completed |
| [SQ1–SQ5](#sq1) | Table 26 | Structured V_theta expressivity test on TinyShakespeare | completed |
| [MXP-H16](#multi-xi-parf-h16-pilot) | §17 (June 2026) | Multi-ξ PARF pilot at H=16 (pre-memory-fix) — 3 arms | completed |
| [MXP-H128](#multi-xi-parf-h128-scaleup) | §17 (June 2026) | Multi-ξ PARF at H=128 (Level-2 ckpt + gathered V_φ) — 6 arms | completed |
| [FMXP-H128](#fock-multi-xi-parf-h128-scaleup) | §17c (June 2026) | Fock Multi-ξ PARF at H=128 (v1/v2 gates, register sweep) — 13 arms | completed |
| [FMXP-v21](#fock-v21-routing-fix) | §17c, Tab 34 (June 2026) | Fock v2.1 routing-fix arms (B1, B1+B2+B3) — PPL **9.30** | completed |
| [FATTN-H128](#fock-attention-h128) | §17c, Tab 34 (June 2026) | Fock Attention direct exchange — 4 arms, best PPL 9.42 | completed |
| [CONS1–5](#cons) | §20.8 | Controlled-conservativity 5-arm diagnostic on trained v2.1 checkpoint | completed |
| [Stage-1.5a](#stage15a) | §19.9; §19.10 | Dense V_phi forward with post-masking | completed |
| [Stage-1.5b](#stage15b) | §19.9; §19.10 | Gathered V_phi (top-k source gathering) | design only |
| [VR0–VR5](#vr) | Table 33 | Standalone SPLM V_theta regularisation sweep | completed |
| [Fock-Gauss-Aniso, Fock-G1, RD, SU-iso, SU-aniso, SCAF-stiff](#gaussian-scaleup) | Appendix D | Gaussian V_θ on Fock-PARFLM, the OpenWebText scale-up and the Riemannian diagnostics | completed |
| [CG1–CG8, SR1–SR5, CB1–CB3, DP1–DP3, VTP, DGN, HC, SI1–SI6](#ladder-diagnostics) | Appendix D (VTP, DGN, HC and SI not in the book) | Geometry, settling, balance and register diagnostics on the ladder; VTP: what the wells' precision takes from the context; DGN: the decay gain against the optimizer's gradient noise; HC: whether the models hallucinate on context-determined slots; SI: the geometry of semantic structures in the state | mixed |
| [Geometry matcher, SA1–SA5, BL1–BL3, TB1–TB5, GA1–GA4, DL1–DL5, PS](#templates) | §11.9.7 | Semantic templates read from frozen trained models: the geometry matcher, the form at "Therefore", a context sentence's binding, the matched GPT-2, depth; the particle store's first run | mixed |
| [F3.1, G2, G3, G3′, XRB-F, PM1, Gen 2, GPT-2 …](#ladder) | Table 101 | The CfC/BAOAB depth ladder on OpenWebText: 18 arms, Gen 2 and Gen 3, and the matched GPT-2 references | completed |
| [SR2, FO-b-OWT, SR3-crit, PMX, …](#fo-series) | §26.9, Tab 45, 47–48, 51 | First- vs second-order twins on the exact integrator: 19 arms on OpenWebText, TinyStories and code | completed |
| [e0–e5 (SP-HSPLM Stage 1)](#e0e5) | Table 99 | Per-token non-conservative force experiment (Class B/C) | completed |
| [q9e_a–q9e_n (SP-HSPLM Stage 2)](#q9e) | Table 99 | Q9(e) pair-skew cell ladder | completed |
| [Pilot Arms 1–5b](#pilot) | §18.3 | Five-arm SPLM-family scale-up comparison | completed |
| [H1–H3 (hypotheses)](#predictions-and-hypotheses) | §13, §18 (June 2026) | Jacobi / overdamped dynamics hypotheses | hypothesis |
| [M1–M5 (mass axioms)](#mass-axioms-m1m5) | §12.1 (June 2026) | Five axioms any mass candidate must satisfy | axiom |
| [P1–P4 (predictions)](#predictions-and-hypotheses) | §11 (June 2026) | Hidden-state testable predictions (geodesic, clustering, wells) | prediction |
| [Q1–Q9 (open questions)](#open-questions-q1q9-19) | §19 (June 2026) | Research-agenda open questions | open question |

---

## Experiment A — Trajectory fitting (§18)

### Experiment A: trajectory fitting (M1–M4)

<a name="m1"></a>**M1** · <a name="m2"></a>**M2** · <a name="m3"></a>**M3** · <a name="m4"></a>**M4** — Book: Table 58 (`tab:experiment-a`)

Tests whether GPT-2 hidden-state trajectories follow first-order or
second-order autonomous ODE dynamics.

| Code | Description | Best test R² (K=8) |
|------|-------------|-------------------|
| **M1** | First-order physics: gradient descent on learned V_ψ | −0.47 |
| **M2** | Second-order physics: damped Velocity-Verlet on V_ψ | −0.43 |
| **M3** | General lag-1 MLP (no physics structure) | −0.93 |
| **M4** | General lag-2 MLP | −0.81 |

- **Per-layer extension:** §18.8, Table 31, Figure 32–33
- **Notebook:** [`notebooks/dynamics_order_test/scripts/experiment_a_trajectory_fitting.ipynb`](notebooks/dynamics_order_test/scripts/experiment_a_trajectory_fitting.ipynb)
- **Per-layer notebook:** [`notebooks/dynamics_order_test/scripts/experiment_a_per_layer_sweep.ipynb`](notebooks/dynamics_order_test/scripts/experiment_a_per_layer_sweep.ipynb)
- **Results:** [`notebooks/dynamics_order_test/results/experiment_a/`](notebooks/dynamics_order_test/results/experiment_a/), [`notebooks/dynamics_order_test/results/experiment_a_per_layer/`](notebooks/dynamics_order_test/results/experiment_a_per_layer/)
- **Key finding:** All four models have negative test R² (worse than predicting the mean). Physics-structured models (M1, M2) degrade more gracefully at long rollout horizons. M2 learns γ=2.40 (velocity retention 29%), independently confirming the overdamped regime. Per-layer sweep shows M2 fails catastrophically at every layer (R²=−35 at layer 3), confirming the non-autonomous regime.

---

## E-init mass validation (§12)

### E-init: mass validation (E15)

<a name="einit"></a>**E-init** — Book: §14.7 (`subsec:e-init-protocol`)

Forward integration of the Euler–Lagrange equation from GPT-2
first-block initial conditions. Fits per-layer Gaussian-well potentials
and tests symplectic Euler integration with γ calibration.

- **Notebook:** [`notebooks/e_init/e_init_validation.ipynb`](notebooks/e_init/e_init_validation.ipynb) (local only)
- **Results:** [`notebooks/e_init/results/`](notebooks/e_init/results/)
- **Key finding:** Registered as experiment E15 of the mass-validation programme (E1–E14). Tests whether fitted well parameters suffice to predict the full trajectory from first-layer boundary data.

### Mass axioms (M1–M5)

Five axioms any mass candidate must satisfy. These are validation
targets, not experiment runs.

| Code | Axiom |
|------|-------|
| **M1** | Inertia: mass resists change |
| **M2** | Gravitational centering: higher-mass entities pull centroid |
| **M3** | Well depth: V_∞ = m·v² = E_t |
| **M4** | Bound-state proximity: heavier properties closer to centroid |
| **M5** | Information × valence decomposition |

- **Paper (June 2026 numbering):** §12.1

---

## Conservative SPLM programme (§15)

### Five negative scalar-potential fits (E1–E5)

<a name="e1e3"></a>**E1–E3** · <a name="e4"></a>**E4** · <a name="e5"></a>**E5** — Book: §17.6 (`subsec:five-negatives`)

| Code | Description |
|------|-------------|
| **E1–E3** | Scalar-potential sweep across seven functional forms |
| **E4** | Linear Helmholtz augmentation: skew-symmetric solenoidal term |
| **E5** | Velocity-coupled electromagnetic-analogue gauge sweep |

- **Results:** [`notebooks/conservative_arch/results/`](notebooks/conservative_arch/results/)
- **Key finding:** Five prior fitting experiments all tie the static null on held-out data. The rotational/solenoidal component exists in principle but the fit is dominated by per-layer potential variation.

### R6 information-bottleneck ladder

<a name="r6h0"></a>**R6.h.0** · <a name="r6h1"></a>**R6.h.1** · <a name="r6a"></a>**R6.a**<!-- aka: R6a --> · <a name="r6e"></a>**R6.e**<!-- aka: R6e --> · <a name="r6i"></a>**R6.i**<!-- aka: R6i --> — Book: Table 2 (`tab:r6-ladder`)

SPLM cells that differ only in how the four-channel context is built from the hidden states. Everything else is shared: TinyStories (5M training tokens), 4,000 steps, batch 16, block 512, width 256, 8 integration steps, damping fixed at 0.30, LayerNorm after each step, per-token log-frequency mass, the context taken from detached states (`causal_force`), seed 0.

**What the names mean.** They are the codes of the experiment ledger, [Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md).

- **R6** is step 6 of the ledger's plan ([§7](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6-plan)): replace the bank of moving averages with a structured state-space context (HiPPO, S4).
- **The letter** numbers the experiments of that programme in the order they were proposed ([§10.6](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6-proposals), [§10.9](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6-redesign)). It has no meaning of its own.
- **The number after h** numbers the pilots of R6.h, the sweep of fixes to the moving-average bank ([§10.10](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6h)). R6.h.0 is the bank as first built, the baseline the sweep starts from.

| code | what it is | status |
|------|------------|--------|
| **R6.h.0** | four moving averages with learnable decays, starting hand-picked at 0, 0.5, 0.9, 0.99 | run ([§10.10](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6h)) |
| **R6.h.1** | the same with log-spaced starting decays, longest horizon 100 tokens (Fix 2) | run ([§10.12](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6h1)) |
| **R6.a** | four HiPPO-LegT coefficients (Legendre memory of a 200-token window), fixed step | run ([§10.7](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6a)) |
| **R6.c** | the channel-correlation diagnostic, applied to every trained cell (the last four columns of the book's table) | run ([§10.8](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6c)) |
| **R6.e** | R6.a with a learnable step | run ([§10.11](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6e)) |
| **R6.i** | S4D: four learnable diagonal complex modes, initialised from LegT, learnable step and input gains | run ([§11.14](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6i)) |
| **R6.b**, **R6.d** | eight HiPPO-LegT channels; the LegS basis | not run ([§10.9](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6-redesign)) |
| **R6.f**, **R6.g** | a per-channel window schedule; band-pass differencing alone | withdrawn; R6.g folded into R6.h ([§10.9](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6-redesign)) |
| **R6.h.2** to **R6.h.4** | band-pass differencing; a decorrelation penalty; the best of the sweep against the best HiPPO cell | not run ([§10.10](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6h)) |
| **R6.j**, **R6.k** | diagonal plus low-rank, and dense, state matrices | not run ([§11.3](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md#n-r6-state-matrices)) |

Code, settings and results of the cells that were run:

| code | model class | training script and settings | results |
|------|-------------|------------------------------|---------|
| **R6.h.0** | `ScalarPotentialLMSARFMassLNMultiXi` ([model_multixi.py](notebooks/conservative_arch/multixi/model_multixi.py)) | [train_splm_em_ln_multixi_scaleup.py](notebooks/conservative_arch/scaleup/train_splm_em_ln_multixi_scaleup.py) `--mode pilot` | [multixi_pilot_fixed/](notebooks/conservative_arch/scaleup/results/multixi_pilot_fixed/) |
| **R6.h.1** | the same | the same, `--xi-alpha-init-mode log_spaced --xi-tau-max 100` | [multixi_pilot_logspaced_taumax100/](notebooks/conservative_arch/scaleup/results/multixi_pilot_logspaced_taumax100/) |
| **R6.a** | `ScalarPotentialLMSARFMassLNMultiHiPPO` ([model_multixi_hippo.py](notebooks/conservative_arch/multixi/model_multixi_hippo.py)) | [train_splm_em_ln_multixi_hippo_scaleup.py](notebooks/conservative_arch/scaleup/train_splm_em_ln_multixi_hippo_scaleup.py) `--mode pilot` | [multihippo_pilot_fixed/](notebooks/conservative_arch/scaleup/results/multihippo_pilot_fixed/) |
| **R6.e** | the same | the same, `--xi-learnable-dt` | [multihippo_pilot_learndt/](notebooks/conservative_arch/scaleup/results/multihippo_pilot_learndt/) |
| **R6.i** | `ScalarPotentialLMSARFMassLNMultiS4D` ([model_multixi_s4d.py](notebooks/conservative_arch/multixi/model_multixi_s4d.py)) | [train_splm_em_ln_multixi_s4d_scaleup.py](notebooks/conservative_arch/scaleup/train_splm_em_ln_multixi_s4d_scaleup.py) `--mode pilot` | [multis4d_pilot_legtinit/](notebooks/conservative_arch/scaleup/results/multis4d_pilot_legtinit/) |
| **R6.c** | (diagnostic) | [diagnose_xi_channel_correlations.py](notebooks/conservative_arch/multixi/diagnose_xi_channel_correlations.py) on each checkpoint | `*_channel_corr_diagnostic.json` in each results folder |

### Multi-seed validation and divergence diagnostic (E1)

<a name="e1ms"></a>**E1** (multi-seed) — Book: Table 7 (`tab:e1-leakfree-summary`)

Multi-seed SPLM validation with the LN-after-step rescue.

- **Results:** [`notebooks/conservative_arch/ln_damping_sweep/results/leakfree_3seed/`](notebooks/conservative_arch/ln_damping_sweep/results/leakfree_3seed/)
- **Key finding:** LN-after-step is a necessary rescue for training stability; without it, most seeds diverge or NaN.

### Controlled-γ damping sweep (E4)

<a name="e4damp"></a>**E4** — Book: Table 8 (`tab:e4-leakfree-Ucurve`)

- **Notebook:** included in the `ln_damping_sweep` scripts
- **Results:** [`notebooks/conservative_arch/ln_damping_sweep/results/`](notebooks/conservative_arch/ln_damping_sweep/results/) (gamma subdirs + `leakfree_5seed_confirmation/`)
- **Key finding:** U-shaped PPL-vs-γ curve; overdamped basin at γ∈[0.10, 0.15]; five-seed confirmation locks optimal γ.

### Scope 3: leak-free multi-seed retrain

<a name="scope3"></a>**Scope 3** — Book: Table 4 (`tab:scope3-headline`)

Re-runs v2 SPLM-family TinyShakespeare experiments under the v4
leak-free integrator.

| Cell | Description |
|------|-------------|
| **splm_baseline** | SPLM baseline (5 seeds) |
| **splm_sarf** | SARF variant |
| **splm_sarfmass_embed_head** | SARF-mass embed head |
| **splm_sarfmass_logfreq** | SARF-mass log-frequency |
| **matched_baseline** | Matched-attention baseline |

- **Notebook:** [`notebooks/conservative_arch/multi_seed/colab_scope3.ipynb`](notebooks/conservative_arch/multi_seed/colab_scope3.ipynb)
- **Results:** [`notebooks/conservative_arch/multi_seed/results/scope3_shakespeare/`](notebooks/conservative_arch/multi_seed/results/scope3_shakespeare/)
- **Key finding:** Under leak-free training the SARF xi-recomputation fix reduces the SARF advantage by 1.34×. The per-token mass head still provides a statistically significant benefit.

### SPLM scale-up on H100 (E9)

<a name="e9"></a>**E9** — Book: Table 11 (`tab:e9-phase1`)

- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_pilot.ipynb`](notebooks/conservative_arch/scaleup/colab_pilot.ipynb), [`notebooks/conservative_arch/scaleup/colab_gamma_sweep.ipynb`](notebooks/conservative_arch/scaleup/colab_gamma_sweep.ipynb)
- **Results:** [`notebooks/conservative_arch/scaleup/results/pilot/`](notebooks/conservative_arch/scaleup/results/pilot/), [`notebooks/conservative_arch/scaleup/results/gamma_sweep/`](notebooks/conservative_arch/scaleup/results/gamma_sweep/)
- **Key finding:** Matched-attention beats SPLM em_ln by ~18–31 PPL at the prototype scale (Phase 1 grade Q3).

### γ-transfer diagnostic (E10)

<a name="e10"></a>**E10** — Book: Table 12 (`tab:e10-gamma-sweep`)

Tests whether small-scale optimal γ (0.166 from E5) holds at scale-up.

- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_gamma_sweep.ipynb`](notebooks/conservative_arch/scaleup/colab_gamma_sweep.ipynb)
- **Results:** [`notebooks/conservative_arch/scaleup/results/gamma_sweep/`](notebooks/conservative_arch/scaleup/results/gamma_sweep/)
- **Key finding:** γ*=0.30 at scale-up vs 0.166 at small scale; the transfer is imperfect but the U-shape is preserved.

### Multi-ξ leak-fix forensics

| Code | Description |
|------|-------------|
| **multixi_buggy_2k** | Pre-fix multi-ξ run (leaked integrator) |
| **multixi_pilot_fixed** | Post-fix multi-ξ run (leak-free) |
| **multihippo**, **multis4d** | Planned multi-ξ sweep IDs |

- **Paper (June 2026 numbering):** §15.14.3, Table 26
- **Results:** [`notebooks/conservative_arch/scaleup/results/multixi_buggy_2k/`](notebooks/conservative_arch/scaleup/results/multixi_buggy_2k/), [`notebooks/conservative_arch/scaleup/results/multixi_pilot_fixed/`](notebooks/conservative_arch/scaleup/results/multixi_pilot_fixed/)

---

## Hybrid SPLM (§16)

### H0 + H1 schedule sweep

<a name="h0h1"></a>**H0+H1** — Book: Table 18 (`tab:hybrid-H1`)

Tests six hybrid SPLM+attention schedules at S=1.

- **Results:** [`notebooks/conservative_arch/hybrid/results/h1_sweep/`](notebooks/conservative_arch/hybrid/results/h1_sweep/)
- **Key finding:** Best hybrid (Variant A, k=4, m=4) reaches 133.01 PPL — a 15 PPL improvement over matched attention with identical parameter count.

### H1.5: V_theta-narrow ablation

<a name="h1p5"></a>**H1.5** — Book: Table 19 (`tab:hybrid-H1p5`)

- **Key finding:** V_theta-narrow prevents any cell from clearing the FLOP bar at long context; confirms the need for V_theta capacity.

### H2: paired confirmation

<a name="h2"></a>**H2** — Book: Table 20 (`tab:hybrid-H2-paired`)

- **Results:** [`notebooks/conservative_arch/hybrid/results/h2_paired_confirmation/`](notebooks/conservative_arch/hybrid/results/h2_paired_confirmation/)
- **Key finding:** Hybrid advantage over matched attention confirmed at n=5 seeds.

### H6: substack-restricted V_ψ separator

<a name="h6"></a>**H6** — Book: Table 21 (`tab:hybrid-H6`)

- **Key finding:** The substack-restricted shared-V_ψ separator test is empirically confirmed for the Helmholtz hybrid.

### Q9c / Q9d architecture definitions

<a name="q9c"></a>**Q9c** · <a name="q9d"></a>**Q9d** — Book: §20.9 (`ssec:parf-experiments`); §19.3 (`ssec:hybrid-experiments`)

| Code | Description |
|------|-------------|
| **Q9c** | PARF-augmented SPLM |
| **Q9d** | Helmholtz hybrid (layer-type decomposition) with AAAASSSS schedule |

- **Notebook (Q9d scale-up):** [`notebooks/conservative_arch/scaleup/colab_pilot.ipynb`](notebooks/conservative_arch/scaleup/colab_pilot.ipynb)

### Scale-up pilot (Arms 1–5b)

<a name="pilot"></a>**Pilot** — Book: §19.3 (`ssec:hybrid-experiments`)

Five-arm SPLM-family comparison at the E9 scale-up configuration.

| Arm | Description |
|-----|-------------|
| **Arm 1** | Matched-attention baseline |
| **Arm 2** | SPLM em_ln (fixed γ=0.30) |
| **Arm 2b** | TF32-on sub-arm |
| **Arm 3** | Helmholtz Q9d |
| **Arm 4** | Hybrid VA (k=4, m=4) |
| **Arm 5 / 5b** | PARF Q9c sparse (k=4); H100 scale-up |

- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_pilot.ipynb`](notebooks/conservative_arch/scaleup/colab_pilot.ipynb)
- **Results:** [`notebooks/conservative_arch/scaleup/results/pilot/`](notebooks/conservative_arch/scaleup/results/pilot/)

### Scale-up N5 confirmation

<a name="n5"></a>**N5** — Book: §19.3 (`ssec:hybrid-experiments`)

Five-seed paired confirmation of pilot results with 95% CIs.

- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_n5_confirmation.ipynb`](notebooks/conservative_arch/scaleup/colab_n5_confirmation.ipynb)
- **Results:** [`notebooks/conservative_arch/scaleup/results/n5_confirmation/`](notebooks/conservative_arch/scaleup/results/n5_confirmation/)

---

## PARF empirical programme (§17)

### P0: smoke verification

<a name="p0"></a>**P0** — Book: §20.9 (`ssec:parf-experiments`)

- **Key finding:** PARF passes the causal-violation probe; no signal leakage from future tokens.

### P1: structural V_phi at seed 0

<a name="p1"></a>**P1** — Book: Table 24 (`tab:parf-single-xi-retrospective`)

- **Key finding:** Structural V_phi achieves 210.5 PPL with ~4,000 V_phi params.

### OQ-1: structural vs MLP ablation

<a name="oq1"></a>**OQ-1**<!-- aka: OQ1 --> — Book: §20.9 (`ssec:parf-experiments`)

Pre-registered ablation testing whether the structural prior on V_phi
matters.


### P1.5 / P1.5a: OQ-1 ablation

<a name="p1p5"></a>**P1.5** · <a name="p1p5a"></a>**P1.5a** — Book: Table 24 (`tab:parf-single-xi-retrospective`)

| Code | V_phi type | Val PPL |
|------|-----------|---------|
| **P1** | Structural | 210.5 |
| **P1.5a** | Unstructured MLP | 297.2 |

- **Key finding:** Structural V_phi outperforms unstructured MLP by 87 PPL — OQ-1 verdict confirms the structural prior.

### P1.6: capacity disambiguation

<a name="p1p6"></a>**P1.6** — Book: §20.9 (`ssec:parf-experiments`)

Wider structural V_phi to disentangle capacity from structural prior.

- **Key finding:** PPL gain comes from the structural prior, not from V_phi width.

### P5: Gumbel sparsity at top-k=4

<a name="p5"></a>**P5** — Book: §20.9 (`ssec:parf-experiments`)

Stage 1.5 Gumbel-softmax sparsity.

- **Key finding:** Large PPL gain vs P1.6; k∈{4,8,16} ordering preserved at TinyStories scale.

### P6: channel-level diagnostic

<a name="p6"></a>**P6** — Book: Table 24 (`tab:parf-single-xi-retrospective`)

- **Key finding:** P10j attains better gate selectivity than P10i yet worse PPL — the v0 ceiling binds.

### P7 / P8: composite patches

<a name="p7p8"></a>**P7, P8** — Book: Table 24 (`tab:parf-single-xi-retrospective`)

Four P8 patches: LN-before-distance, per-layer V_phi scale, softsign
theta, bilinear theta.

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/p8_cell_a100_h100.ipynb`](notebooks/conservative_arch/parf/scripts/p8_cell_a100_h100.ipynb)
- **Results:** [`notebooks/conservative_arch/parf/results/structural/`](notebooks/conservative_arch/parf/results/structural/)
- **Key finding:** Fixes P6 Layer-1 force imbalance and theta saturation.

### P10 ablation ladder (P10d–P10j)

<a name="p10d"></a>**P10d** · <a name="p10f"></a>**P10f** · <a name="p10g"></a>**P10g** · <a name="p10h"></a>**P10h** · <a name="p10i"></a>**P10i** · <a name="p10j"></a>**P10j** — Book: Table 24 (`tab:parf-single-xi-retrospective`)

Eight-cell ablation ladder on TinyStories, progressively adding
structural improvements.

| Code | Change from previous | k | Steps | Corpus | Best PPL |
|------|---------------------|---|-------|--------|----------|
| **P10d** | Full P5+P7+P8 baseline | 4 | 8,000 | 5M | 28.67 |
| **P10f** | V_theta: 1024→2048 | 4 | 8,000 | 5M | 28.50 |
| **P10g** | + 16k steps | 4 | 16,000 | 5M | **26.42** |
| **P10h** | + 20M tokens (4×) | 4 | 16,000 | 20M | 26.43 |
| **P10i** | top-k Gumbel routing | 8 | 16,000 | 5M | 27.10 |
| **P10j** | top-k Gumbel routing | 16 | 16,000 | 5M | 27.73 |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/p10_tinystories_a100_h100.ipynb`](notebooks/conservative_arch/parf/scripts/p10_tinystories_a100_h100.ipynb) (P10a–P10h), [`notebooks/conservative_arch/parf/scripts/p10_sparsity_ladder_k8_k16.ipynb`](notebooks/conservative_arch/parf/scripts/p10_sparsity_ladder_k8_k16.ipynb) (P10i–P10j)
- **Results:** [`notebooks/conservative_arch/scaleup/results/semsimula_parflm/p10_tinystories/`](notebooks/conservative_arch/scaleup/results/semsimula_parflm/p10_tinystories/) (P10e–P10g), [`notebooks/conservative_arch/scaleup/results/parflm/p10_tinystories/`](notebooks/conservative_arch/scaleup/results/parflm/p10_tinystories/) (P10h–P10j)
- **Key finding:** P10h null result (zero improvement from 4× corpus) is the empirical signature of the v0 expressivity ceiling. Monotone degradation in k confirms k=4 as optimal. The ~26.4 PPL ceiling is confirmed across both corpus and sparsity axes.

### Stage-1.5a / Stage-1.5b: V_phi memory variants

<a name="stage15a"></a>**Stage-1.5a** · <a name="stage15b"></a>**Stage-1.5b** — Book: §20.9 (`ssec:parf-experiments`); §20.10 (`ssec:parf-multixi-results`)

| Code | Description |
|------|-------------|
| **Stage-1.5a** | Dense V_phi evaluation with post-masking (current implementation) |
| **Stage-1.5b** | Gathered V_phi (evaluating only top-k pairs) — proposed |

- **Design doc:** [`companion_notes/PARF_Stage_1_5b_design.md`](companion_notes/PARF_Stage_1_5b_design.md)
- **POC notebook:** [`notebooks/conservative_arch/parf/scripts/gradient_checkpoint_gathered_vphi_poc.ipynb`](notebooks/conservative_arch/parf/scripts/gradient_checkpoint_gathered_vphi_poc.ipynb)
- **Key finding:** Stage-1.5b reduces V_phi intermediates from O(T²) to O(T·k); combined with Level 2 checkpointing, peak V_phi activation memory drops from O(L·B·T²·H) to O(B·T·k·H).

### Multi-Xi PARF H=16 pilot

Three-arm pilot combining multi-channel K-EMA ξ (K=4) with sparse PARF
pair forces (MultiXiPARFLM) at the memory-constrained setting (H=16,
grad-accum=2).

| Arm | V_φ kind | k | PPL |
|-----|----------|---|-----|
| **competitive_k8** | structural_competitive | 8 | 15.44 |
| **competitive_k4** | structural_competitive | 4 | 16.03 |
| **structural_k8** | structural | 8 | — |

- **Paper (June 2026 numbering):** §17 (multi-ξ results subsection)
- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_parf_multixi.ipynb`](notebooks/conservative_arch/scaleup/colab_parf_multixi.ipynb)
- **Results:** GDrive `semsimula_parf_multixi/`
- **Key finding:** Multi-ξ dramatically improves PARF (15.44 vs 28 PPL with single ξ) but V_φ at H=16 adds ~0.75 PPL overhead vs multi-ξ SPLM alone (14.69 pilot; 11.51 at 16k). V_φ capacity is the binding constraint.

### Multi-Xi SPLM full training rerun (8k / 16k)

Full training rerun of the α-sweep winner (`learned_from_uniform`,
α=[0.25, 0.50, 0.75, 0.95]) at the standard 8k scaleup and extended
16k schedules, to determine the converged Multi-Xi SPLM PPL for the
HuggingFace model card.

| Arm | Steps | PPL |
|-----|-------|-----|
| **scaleup_8k** | 8,000 | 12.49 |
| **extended_16k** | 16,000 | **11.51** |

- **Paper (June 2026 numbering):** §17 (multi-ξ results subsection)
- **Model:** `ScalarPotentialLMSARFMassLNMultiXi` (16.5M params)
- **Training script:** [`notebooks/conservative_arch/scaleup/train_splm_em_ln_multixi_scaleup.py`](notebooks/conservative_arch/scaleup/train_splm_em_ln_multixi_scaleup.py)
- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_splm_multixi_rerun.ipynb`](notebooks/conservative_arch/scaleup/colab_splm_multixi_rerun.ipynb)
- **Results:** [`notebooks/conservative_arch/scaleup/results/splm_multixi_rerun/`](notebooks/conservative_arch/scaleup/results/splm_multixi_rerun/)
- **Key finding:** Extended training from the pilot's 4000 steps (14.69 PPL) to 16,000 steps closes 3.18 PPL, reaching **11.51** — within 3.70 PPL of the attention baseline (7.81) despite no pairwise token interactions. The α channels converge to similar values regardless of training length: [0.25, 0.60, 0.81, 0.96] at 16k.
- **HuggingFace:** Both checkpoints uploaded to [`dimitarpg13/semsimula-splm-multixi`](https://huggingface.co/dimitarpg13/semsimula-splm-multixi)

### Multi-Xi PARF H=128 scaleup

Re-runs multi-ξ PARF at full V_φ capacity (H=128) enabled by Level-2
per-layer checkpointing + Stage-1.5b gathered V_φ. Six arms sweep
channel count (K=2, 4, 8), α-init strategy (hand-picked, log-spaced),
routing density (k=4, 8), and V_φ kind (competitive, structural).

| Arm | K | α-init | V_φ | k | PPL |
|-----|---|--------|-----|---|-----|
| **comp_K4_best_alpha** | 4 | [0.25,0.50,0.75,0.95] | competitive | 8 | 13.19 |
| **comp_K4_k4** | 4 | [0.25,0.50,0.75,0.95] | competitive | 4 | 13.11 |
| **comp_K4_log_spaced** | 4 | log_spaced | competitive | 8 | 12.47 |
| **comp_K2** | 2 | [0.50,0.95] | competitive | 8 | 13.48 |
| **comp_K8** | 8 | log_spaced | competitive | 8 | **12.06** |
| **struct_K4** | 4 | [0.25,0.50,0.75,0.95] | structural | 8 | — |

- **Paper (June 2026 numbering):** §17 (multi-ξ results subsection, Table `tab:parf-multixi-h128`)
- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_parf_multixi_h128.ipynb`](notebooks/conservative_arch/scaleup/colab_parf_multixi_h128.ipynb)
- **Results:** GDrive `semsimula_parf_multixi_h128/`
- **Key finding:** K=8 log-spaced α achieves **12.06 PPL** — within 1.55× of attention (7.81), closing 77% of the single-ξ-to-attention gap. The K=2→4→8 progression (13.48→12.47→12.06) shows clear diminishing returns, confirming the remaining gap is not addressable by widening ξ alone. The 2.80-PPL improvement over multi-ξ SPLM (14.86) is the first direct evidence that the pair force actively helps beyond multi-ξ V_θ.

### Fock Multi-Xi PARF H=128 scaleup

Adds Fock-space latent register pools (v1 and v2 gates) on top of the
multi-ξ PARF H=128 architecture. Thirteen arms sweep Fock version (v1/v2),
register count (M=4, 8, 16, 32), activation discipline (LIFO vs free),
reverse channel (on/off), routing density (k=4, 8), V_φ kind
(competitive, structural), channel count (K=2, 4), and training schedule
(8k / 16k / 32k steps).

| Arm | Fock | K | M | Disc | Rev | k | V_φ | Steps | PPL |
|-----|------|---|---|------|-----|---|-----|-------|-----|
| **v1_K4_M16_lifo** | v1 | 4 | 16 | LIFO | — | 8 | competitive | 8k | — |
| **v1_K4_M32_lifo** | v1 | 4 | 32 | LIFO | — | 8 | competitive | 8k | — |
| **v1_K4_M16_free** | v1 | 4 | 16 | free | — | 8 | competitive | 8k | — |
| **v2_K4_M16_lifo** | v2 | 4 | 16 | LIFO | ✓ | 8 | competitive | 8k | **14.21** |
| **v2_K4_M16_no_rev** | v2 | 4 | 16 | LIFO | ✗ | 8 | competitive | 8k | — |
| **v2_K4_M32_lifo** | v2 | 4 | 32 | LIFO | ✓ | 8 | competitive | 8k | — |
| **v2_K2_M16_lifo** | v2 | 2 | 16 | LIFO | ✓ | 8 | competitive | 8k | — |
| **v2_K4_M16_k4** | v2 | 4 | 16 | LIFO | ✓ | 4 | competitive | 8k | — |
| **v1_K4_M16_struct** | v1 | 4 | 16 | LIFO | — | 8 | structural | 8k | — |
| **v2_K4_M8_lifo** | v2 | 4 | 8 | LIFO | ✓ | 8 | competitive | 8k | — |
| **v2_K4_M4_lifo** | v2 | 4 | 4 | LIFO | ✓ | 8 | competitive | 8k | — |
| **v2_K4_M16_lifo_16k** | v2 | 4 | 16 | LIFO | ✓ | 8 | competitive | **16k** | **12.31** (best 12.00 @ 14.4k) |
| **v2_K4_M16_lifo_32k** | v2 | 4 | 16 | LIFO | ✓ | 8 | competitive | **32k** | — |

- **Paper (June 2026 numbering):** §17 (first result: v2_K4_M16_lifo = 14.21 PPL)
- **Model:** [`notebooks/conservative_arch/parf/model_fock_parf_multixi.py`](notebooks/conservative_arch/parf/model_fock_parf_multixi.py)
- **Training script:** [`notebooks/conservative_arch/scaleup/train_fock_multixi_scaleup.py`](notebooks/conservative_arch/scaleup/train_fock_multixi_scaleup.py)
- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_fock_multixi_h128.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_multixi_h128.ipynb)
- **Results:** [`notebooks/conservative_arch/scaleup/results/semsimula_fock_multixi_h128/`](notebooks/conservative_arch/scaleup/results/semsimula_fock_multixi_h128/) + GDrive
- **Key question:** Can Fock registers close the remaining gap between multi-ξ PARF (12.06 PPL) and attention (7.81 PPL)?
- **First finding:** v2_K4_M16_lifo achieves 14.21 PPL at 8k steps (best 13.76 at step 7600) — 2.15 PPL above non-Fock baseline, suggesting Fock registers add interference at short schedules.
- **Second finding:** v2_K4_M16_lifo_16k achieves 12.31 PPL at 16k steps (best **12.00** at step 14,400) — crossing below the non-Fock K=8 baseline (12.06). The Fock mechanism is beneficial but requires ~1.8× more training steps. Three convergence phases observed: rapid descent (0–6k), plateau (6k–12k), resumed improvement (12k–16k). See [convergence analysis](companion_notes/Improving_the_Fock_Mechanism_to_match_Attention.md#18-fock-v2-convergence-slowdown-diagnosis-and-future-work).
- **Status:** completed (2/13 arms ran at this scale; superseded by the v2.1 routing fix below)

### Fock v2.1 routing fix

The v2.1 routing fix addresses the creation-gate routing collapse diagnosed
in §17c.4 via three fixes: B1 (per-register learnable temperature),
B2 (per-register key subspaces), and B3 (orthogonal register init).

| Arm | Fixes | K | M | Steps | PPL |
|-----|-------|---|---|-------|-----|
| **v21_tau_only** | B1 | 4 | 16 | 16k | 11.18 |
| **v21_tau_perK_ortho** | B1+B2+B3 | 4 | 16 | 16k | **9.30** |

- **Paper (June 2026 numbering):** §17c.5, Table 34
- **Model:** [`notebooks/conservative_arch/parf/model_fock_parf_multixi.py`](notebooks/conservative_arch/parf/model_fock_parf_multixi.py), [`notebooks/conservative_arch/parf/model_fock_parf_v2.py`](notebooks/conservative_arch/parf/model_fock_parf_v2.py)
- **Training script:** [`notebooks/conservative_arch/scaleup/train_fock_multixi_scaleup.py`](notebooks/conservative_arch/scaleup/train_fock_multixi_scaleup.py)
- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_fock_v21_routing_fix.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_v21_routing_fix.ipynb)
- **Results:** [`notebooks/conservative_arch/scaleup/results/semsimula_fock_v21_routing_fix/`](notebooks/conservative_arch/scaleup/results/semsimula_fock_v21_routing_fix/) + GDrive
- **Key finding:** The full B1+B2+B3 routing fix achieves **9.30 PPL** — the best result in the SPLM programme without an attention primitive. B1 alone gives only 0.19 PPL improvement (11.37 → 11.18); adding B2+B3 drops a further 1.88. The routing diagnostics confirm the mechanism: normalised entropy rises from 0.04 to 0.45, cross-register diversity from 0.37 to 0.58. The learned reverse-channel scale converges to tanh(s_ex) = −0.227 (repulsive).
- **Design doc:** [`companion_notes/Improving_the_Fock_Mechanism_to_match_Attention.md`](companion_notes/Improving_the_Fock_Mechanism_to_match_Attention.md)

### Fock Attention (H=128)

Direct token-to-token exchange force (Route 2 of §17c), injecting the
bare non-conservative force with no register mediator and no
cross-layer persistence. The $\lambda=0$, $M=0$ limit of the register
mechanism.

| Arm | K | Heads | d_k | Steps | PPL |
|-----|---|-------|-----|-------|-----|
| **direct_K4_h1_8k** | 4 | 1 | 64 | 8k | 11.48 |
| **direct_K4_h4_8k** | 4 | 4 | 32 | 8k | 10.93 |
| **direct_K8_h4_8k** | 8 | 4 | 32 | 8k | 11.65 |
| **direct_K4_h4_16k** | 4 | 4 | 32 | 16k | **9.42** |

- **Paper (June 2026 numbering):** §17c.5, Table 34
- **Model:** [`notebooks/conservative_arch/parf/model_fock_attention.py`](notebooks/conservative_arch/parf/model_fock_attention.py)
- **Training script:** [`notebooks/conservative_arch/scaleup/train_fock_attention_scaleup.py`](notebooks/conservative_arch/scaleup/train_fock_attention_scaleup.py)
- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_fock_attention_h128.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_attention_h128.ipynb)
- **Results:** [`notebooks/conservative_arch/scaleup/results/semsimula_fock_attention_h128/`](notebooks/conservative_arch/scaleup/results/semsimula_fock_attention_h128/)
- **Key finding:** The direct route reaches **9.42 PPL** at 16k steps — both routes cross below 10 PPL. The mediated route (9.30) slightly outperforms the direct route, confirming that once routing is solved, the register mechanism's cross-layer persistence is an advantage. The learned exchange scale is repulsive (tanh(s_ex) ∈ [−0.14, −0.32]), independently confirming the same sign discovered by the mediated route (−0.227). Costs $O(T^2)$ per layer (vs $O(1)$ for registers).

### Conservativity diagnostic (CONS1–5)

<a name="cons"></a>**CONS1–5** — Book: §21.8 (`ssec:fock-conservativity-diagnostic`)

Five-arm empirical verification of FockPARFLM v2.1 controlled
conservativity, run on the trained 9.30 PPL checkpoint
(`v21_tau_perK_ortho`). Validates the three-axis "design knob" claim
of §17c (shape, magnitude, localisation).

| Arm | Test | Result |
|-----|------|--------|
| **CONS1** | Jacobian symmetry — conservative channel curl-free | antisymmetry 1.4% (PASS), Q_i curl 25.8% (PASS) |
| **CONS2** | Conservative ablation — Q_i=0 recovers high R² | deep-layer R² +0.43 with Q_i disabled |
| **CONS3** | Energy budget — ΔH = W_damp + W_Q + residual | all named sources accounted for |
| **CONS4** | Conservativity dial — sweep tanh(s_ex) 0 → −0.227 | PPL 15.95 → 11.46 (28% improvement) |
| **CONS5** | Architectural separator — extend §15 R² diagnostic | GPT-2 0.46 < Fock 0.62 < Fock(Q=0) 0.74 < SPLM 0.96 |

- **Script:** [`notebooks/conservative_arch/parf/conservativity_diagnostic.py`](notebooks/conservative_arch/parf/conservativity_diagnostic.py)
- **Results:** [`notebooks/conservative_arch/parf/results/conservativity_v21/`](notebooks/conservative_arch/parf/results/conservativity_v21/) (5 PNGs, JSON report, summary)
- **Companion note:** [`companion_notes/Fock_PARFLM_Conservativity_Diagnostic.md`](companion_notes/Fock_PARFLM_Conservativity_Diagnostic.md)
- **Key finding:** The conservative channel is curl-free at trained weights (Hessian antisymmetry 1.4%, vs 25.8% for the reverse-channel force Q_i). Disabling Q_i recovers high R² at all layers (Arm 2). The conservativity dial (Arm 4) quantifies the central trade: a 28% PPL reduction is bought by controlled non-conservatism, while R² stays above 0.97 throughout the sweep. FockPARFLM sits at R² = 0.615 on the architectural separator — between unconstrained GPT-2 (0.46) and fully conservative SPLM (0.957), exactly where its hybrid architecture predicts.

### Scale-up PARF OOM picture

Five distinct CUDA OOM failure modes catalogued at scale-up.

- **Paper (June 2026 numbering):** §17.9.2, Table 29


### Kernel mean-field pair force (KM-A, KM-T)

<a name="kernel-mean-field"></a>**KM1–KM6, KT1–KT3** — Book: not yet in the book

Can a mean-field pair force, a separable kernel averaged over every earlier token with weight one over its position and computed as a cumulative mean in time linear in the context, stand in for the trained routed (top-16) pair force, and what does it save?

- **Tests:**
  - KM-A: the trained model's pair force replaced, in every layer, by five fields: the trained kernel averaged over every earlier token (no router), the separable surrogate with its Gaussian exact, and the surrogate with 16, 64 and 256 random features. Scored by the fraction of the cost of switching the pair force off that each recovers, overall and by position band, on Probe A's 64 windows of 512 OpenWebText tokens; and by how much each force changes when half the earlier positions are removed, against position.
  - KM-T: the CPU training step and inference time of F3.1 with the routed force, its closed form, the field at 64 features, and no pair force.
- **Calls:** KM1 to KM6 and KT1 to KT3 confirmed 2026-12-18, scored 2026-12-18. KM1 hits; the other eight miss.

| Model | Test | Result |
|-------|------|--------|
| F3.1 | KM-A | the router-free trained kernel recovers 1.34 (loss 0.048 nats below the trained model); the surrogate with 64 features 0.46, with 256 features 0.53, with its Gaussian exact 0.57 |
| FO-b-PMX-K16 | KM-A | the router-free trained kernel recovers 1.42 (0.041 nats below); 64 features 0.35, 256 features 0.64, Gaussian exact 0.69 |
| F3.1 | KM-T | training step 18.1 s routed, 14.5 s field, 11.9 s without the pair force; inference over 2,048 tokens 8.3 s routed, 5.6 s field, 5.4 s without |

- **Code:** [`kernel_mean_field.py`](notebooks/conservative_arch/scaleup/debug/kernel_mean_field.py), [`kernel_mean_field_probe.py`](notebooks/conservative_arch/scaleup/debug/kernel_mean_field_probe.py) (KM-A), [`kernel_mean_field_timing.py`](notebooks/conservative_arch/scaleup/debug/kernel_mean_field_timing.py) (KM-T), [`kernel_mean_field_causality.py`](notebooks/conservative_arch/scaleup/debug/kernel_mean_field_causality.py) (end-to-end causality), CPU.
- **Results:** [`scaleup/results/mean_field_kernel/`](notebooks/conservative_arch/scaleup/results/mean_field_kernel/). Figures: [`km_rho.png`](companion_notes/figures/mean_field_kernel/km_rho.png), [`km_subsample.png`](companion_notes/figures/mean_field_kernel/km_subsample.png).
- **Key findings:**
  - The trained pair potential does better averaged over every earlier token than routed to 16 of them, on both models; the substituted models are causal end to end.
  - The separable fit, not the number of features, loses about half of the pair force's value.
  - After the first positions the routed force no longer changes as sources are added, while the fields keep converging.
  - On the CPU the pair force is a third of the training step, and the field removes 59% of that.
- **Written up in:** [Kernel_Mean_Field_Pair_Force.md](companion_notes/mean_field/Kernel_Mean_Field_Pair_Force.md).

### Repairs of the kernel mean-field surrogate (KM-R, KT-D)

<a name="kernel-mean-field-repair"></a>**KR1–KR6, KT-D** — Book: not yet in the book

KM-A's separable surrogate of the router-free kernel recovered about half of the pair force's value. Which of its causes loses the rest, and can a linear-time surrogate carry the value? What does the router-free kernel cost in a training step?

- **Tests:**
  - KM-R: a ladder of variants in place of the routed force in every layer, each with its own scale fitted to the routed force. The router-free kernel at a constant scale and with a per-position scale (min(t, 16)/16). KM-A's one-Gaussian surrogate fitted to the pair values and fitted to the kernel's force. A mixture of three Gaussians over the type distance and the distance (which carries the force of one over the distance), at full width and on 32 principal directions. The projected mixture with 64 and 256 random features per term, three draws each. Fitted on 35 windows between Probe A's, scored on Probe A's 64 windows of 512 OpenWebText tokens, overall and by position band.
  - KT-D: the CPU training step and inference time of F3.1 with the routed force, the one-Gaussian field, the three-term mixture, the router-free kernel (with a memory-bounded recompute in training) and no pair force.
- **Calls:** KR1 to KR6 confirmed 2026-12-19, scored 2026-12-19. KR1, KR2 and KR3 hit; KR4, KR5 and KR6 miss. KT-D is a measurement without calls.

| Model | Test | Result |
|-------|------|--------|
| F3.1 | KM-R | router-free kernel 1.43 (per-position scale 1.39); one Gaussian fitted to pair values 0.67, to the force 1.33; three-term mixture 1.66 at full width, 1.19 projected; 256 random features per term -0.41 (worse than no pair force) |
| FO-b-PMX-K16 | KM-R | router-free kernel 1.32 (1.32); one Gaussian 0.65 and 0.74; three-term mixture 1.06 and 1.02; 256 random features per term 0.81 (draws 0.58 to 0.93) |
| F3.1 | KT-D | training step 15.8 s routed, 15.1 s mixture, 35.5 s router-free kernel, 10.5 s without the pair force; inference over 2,048 tokens 8.1 s routed, 5.1 s mixture, 41.5 s router-free kernel, 4.7 s without |

- **Code:** [`kernel_mean_field.py`](notebooks/conservative_arch/scaleup/debug/kernel_mean_field.py), [`kernel_mean_field_repair.py`](notebooks/conservative_arch/scaleup/debug/kernel_mean_field_repair.py) (KM-R), [`kernel_mean_field_timing.py`](notebooks/conservative_arch/scaleup/debug/kernel_mean_field_timing.py) (KT-D), CPU.
- **Results:** [`scaleup/results/mean_field_kernel/`](notebooks/conservative_arch/scaleup/results/mean_field_kernel/). Figures: [`kr_ladder.png`](companion_notes/figures/mean_field_kernel/kr_ladder.png), [`kr_bands.png`](companion_notes/figures/mean_field_kernel/kr_bands.png), [`kt_timing.png`](companion_notes/figures/mean_field_kernel/kt_timing.png).
- **Key findings:**
  - Fitting the surrogate to the force rather than to the pair values is the repair that matters on F3.1; on FO-b-PMX-K16 the mixture's extra terms are needed as well.
  - Evaluated exactly, the three-term mixture recovers more than the kernel it was fitted to on F3.1 (not on FO-b-PMX-K16; not explained).
  - Its random features fail on F3.1's layer 1, with a force error of 1.5 at 256 per term; the features, not the projection, lose most of the value.
  - The per-position scale removes the field's cost at the first positions on F3.1.
  - On the CPU the router-free kernel makes the training step 2.25 times the routed one, and its inference cost grows with the square of the length.
- **Written up in:** [Repairing_the_Kernel_Mean_Field_Surrogate.md](companion_notes/mean_field/Repairing_the_Kernel_Mean_Field_Surrogate.md).

<a name="kernel-mean-field-features"></a>**KF1–KF8** — Book: not yet in the book

KM-R's three-term mixture recovered the router-free kernel's value when evaluated exactly, but its random features lost all of it on F3.1. Is the cause the narrow terms of the force fit, and does a cap, a fit through one fixed draw, orthogonal draws or more features let the features carry the value?

- **Tests:** KM-R2. Each variant stands in for the routed force in every layer, with its own scale fitted to the routed force and the per-position scale, on Probe A's 64 windows of 512 OpenWebText tokens. Fits use KM-R's 35 windows and teacher.
  - The narrowness of a term is its Gaussian's exponent at the median distances of one fit window. Per term, the features' force error is read against that narrowness.
  - The exact mixture is fitted again with every term capped at a narrowness of 2.
  - The features are drawn in five ways, three draws each: 256 per term, 256 orthogonal, 1,024, 256 of the capped mixture, and 256 and 64 with the mixture fitted through one fixed draw (the CPU stand-in for training with it).
  - Per-window costs give paired standard errors.
- **Calls:** KF1 to KF8 confirmed 2026-12-19, before any scored run, and scored 2026-12-19. KF1, KF2, KF3 and KF4 hit; KF5, KF6, KF7 and KF8 miss.

| Model | Result |
|-------|--------|
| F3.1 | kernel 1.39; three terms exactly 1.19, capped 1.35; 256 features -0.41, orthogonal -0.59, 1,024 features 0.03; capped mixture's features 1.06; fitted through 256 features 1.30, through 64 features 0.24 (draws 0.74, 0.02, -0.04); narrowness against the features' error, Spearman 0.96 |
| FO-b-PMX-K16 | kernel 1.32; three terms 1.02, capped 1.31; 256 features 0.81, orthogonal 0.95, 1,024 features 1.03; capped mixture's features 1.33; fitted through 256 features 1.03, through 64 features 0.94; Spearman 0.94 |

- **Code:** [`kernel_mean_field_features.py`](notebooks/conservative_arch/scaleup/debug/kernel_mean_field_features.py), CPU.
- **Results:** [`scaleup/results/mean_field_kernel/`](notebooks/conservative_arch/scaleup/results/mean_field_kernel/). Figures: [`kf_ladder.png`](companion_notes/figures/mean_field_kernel/kf_ladder.png), [`kf_narrowness.png`](companion_notes/figures/mean_field_kernel/kf_narrowness.png).
- **Key findings:**
  - The narrow terms of the force fit carry the features' noise: the error per term rises with the narrowness on both models.
  - They carry none of the value: capped, the exact mixture recovers more on both models.
  - Two linear-time variants recover at least 0.75 on both models: the capped mixture's features, and one fixed draw of 256 features per term with the mixture fitted through it. The fitted terms stay narrow, so the draw computes a function of its own rather than estimating the Gaussian.
  - Without a fit or a cap, neither 1,024 features nor orthogonal draws rescue F3.1.
  - At 64 features fitted through, the outcome on F3.1 depends on the draw.
  - By the confirmed rule, a GPU arm would train the mixture with one fixed draw of 256 features per term.
- **Written up in:** [Random_Features_for_the_Kernel_Mean_Field_Mixture.md](companion_notes/mean_field/Random_Features_for_the_Kernel_Mean_Field_Mixture.md). The arm's code, its checks and the GPU probe that sets its projection and starting values: [The_Mixture_Pair_Force_Arm.md](companion_notes/mean_field/The_Mixture_Pair_Force_Arm.md).

<a name="mixture-pair-force-arm"></a>**MA1–MA6, CN1–CN2, CX1–CX3, SM1, FS1–FS3** — Book: §20.6.2 (`subsubsec:parf-mixture`), §29.11 (`subsec:cm-pair-force`)

KM-R2 chose a router-free pair force that frozen models could use: a mixture of three Gaussian terms over every earlier token, each carried by one fixed draw of 256 random features. Trained from scratch in place of the routed top-16 force, does it earn back what the routed force earns, and at what cost?

- **Tests:** three GPU arms on Colab A100s, each the recipe of a routed run with `VPHI_FIELD = 'mixrff'` and nothing else changed, on the same data, batches and seed.
  - F3.1-mix: F3.1's recipe on 0.5B OpenWebText tokens, read against F3.1 (routed) and VF0 (no pair force).
  - FO-b-PM2-CODE-mix: FO-b-PM2-CODE's recipe (first order, two exact Poisson-mode wells) on 315M tokens of Python code, read against the routed run and against FO-b-PM2-CODE-NP, the same recipe trained without a pair force.
  - SR2-mix: SR2's recipe (the damped flow) on 0.5B OpenWebText tokens, read against SR2 (routed) and SR2-NP (no pair force).
  - The probe Cell 6b-18 set the projection and starting values first, under pick rules stated before it ran; Cell 6b-19 reads each term of the trained mixture.
  - The FS test, on the CPU, on FLOW-R's fresh batches: VF0's per-layer flow (FS-a), and F3.1's with the routed force's selection held per layer share (FS-b) and with its router term dropped as well (FS-c).
- **Calls:** MA1 to MA6 confirmed 2026-12-19 at step 500 of F3.1-mix, and scored 2026-12-20: all six hit. CN1, CN2, CX1 to CX3 and SM1 confirmed 2026-12-19 before any code arm ran. CX1 scored 2026-12-20: miss. CN1 and CN2 scored 2026-12-20 on FO-b-PM2-CODE-NP: both hit; CX2 and CX3 with it: both miss. SM1 scored 2026-12-21 on SR2-mix: hit. FS1 to FS3 confirmed 2026-12-20 after the checks had passed and before any penalty was read, and scored the same day: all three miss.

| Model | Result |
|-------|--------|
| F3.1-mix | settled 57.91 against F3.1's 57.76 (+0.26%) and VF0's 61.06: 0.95 of the routed force's value earned back; 0.68 s per step, 0.75 times the routed force on the same GPU; peak 18.0 GB, 0.70 times; the widest term worth 0.081 nats, all three 0.127, the narrowest switched off; switching the mixture off costs 12.1% (F3.1's routed force: 30.9%, same tokens); causality exact at all 511 cut points; the per-layer flow converges 0.113 nats from the trained step on fresh batches (0.139 on Cell 6b-7's), where F3.1's does not on either (0.438, still falling) |
| FO-b-PM2-CODE-mix | settled 5.69 against the routed run's 5.62 (+1.3%; band 5.56 to 5.68); tied to step 12,500, then behind by 0.006 to 0.013 nats at every evaluation; 0.80 s per step, peak 18.9 GB; the widest term worth 0.166 nats, all three 0.178; switching the mixture off costs 18.4% (the routed force: 8.5%, same tokens); causality exact at all 511 cut points; the per-layer flow, wells live, does not converge and drifts like the routed run's, 0.23 to 0.25 nats further from the trained step (0.654 against 0.421 at eight substeps per layer) |
| FO-b-PM2-CODE-NP | settled 5.68 (5.58, 5.69, 5.77): 1.0% above the routed run, so the routed force is worth 1.0% on code; the mixture settles 0.24% above this twin and earns back none of that gain; behind the routed run at every evaluation from step 13,000 (mean 0.008 nats), with the mixture within 0.005 nats of it there; 0.72 s per step, peak 15.6 GB; leak audit clean at all four audits; per-layer flow on fresh batches 0.612, 0.626 and 0.624 nats from the trained step at 4, 6 and 8 substeps per layer, converges (the routed run and the mixture miss from four to six by +0.041); switching the wells off costs 349%, against 207% routed and 174% mixture; causal at every cut point |
| SR2-mix | settled 58.08 (58.08, 58.08, 58.09) against SR2's 58.32 (−0.41%) and SR2-NP's 58.51 (−0.73%; band 57.93 to 59.10); behind both to step 3,500, then ahead of both at every evaluation from 5,500 on, by 0.023 nats on average over 10,500 to 15,000 and 0.004 over the last five; 0.71 s per step (0.77 on the second session's 40 GB card), peak 18.4 GB; two sessions, resumed from step 22,500, the six redone logged steps matching the first session in every logged quantity but time and reserved memory; leak audit clean at all seven audits; the widest term worth 0.151 nats, all three 0.205, the narrowest switched off; switching the mixture off costs 17.8% (SR2's routed force: 1.0%, same tokens); the stiffness at the endpoint as SR2-NP's (layer 0 ω·Δt 7.31 against 7.29; SR2 8.93); a map across the whole stack, with the largest refinement penalty of the three (0.591 nats at three steps against 0.405 and 0.404); causality exact at all 511 cut points; inside each layer the per-layer flow converges, as SR2's does, 0.175 nats from the trained step on FLOW-R's batches (changes +0.0097, −0.0003) and 0.224 on Cell 6b-7's, against SR2's 0.104 and 0.129 |
| VF0 (FS-a) | per-layer flow on fresh batches 0.155, 0.148 and 0.191 nats from the trained step at 4, 6 and 8 substeps per layer: meets the first tolerance, then rises by 0.044; does not converge |
| F3.1, selection held (FS-b, FS-c) | 0.559, 0.452 and 0.442 nats with the selection held, 0.558, 0.452 and 0.442 with the router term dropped as well, against 0.549, 0.449 and 0.438 live: still falling at 8 substeps per layer by 0.010; does not converge |

- **Code:** `cfg.vphi_field = 'mixrff'` ([`_MixField`](notebooks/conservative_arch/parf/model_parf_multixi.py)), ladder notebook Cells 0, 6, 6b-18 and 6b-19; on the CPU, [`mechanism_ablations.py`](notebooks/conservative_arch/scaleup/debug/mechanism_ablations.py) and [`causality_check_checkpoint.py`](notebooks/conservative_arch/scaleup/debug/causality_check_checkpoint.py) (options `bytag allcuts`) and [`refinement_flow_confirmation.py`](notebooks/conservative_arch/scaleup/debug/refinement_flow_confirmation.py) (FLOW-R, kinds `f31`, `sr2` and `code`; F3.1 read on the fresh batches for the comparison; the FS test with options `topk=frozen` and `router=off`).
- **Results:** [FO-b-PM2-CODE-NP](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm2_pmx16_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/), [F3.1-mix](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_vfmix_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/), [SR2-mix](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_vfmix_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/), [FO-b-PM2-CODE-mix](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_vfmix_pm2_pmx16_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/); the FS runs beside [VF0](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) and [F3.1](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`refinement_flow_confirmation_vf0_*`, `refinement_flow_confirmation_f31-topkfrozen*`).
- **Key findings:**
  - On F3.1's recipe the mixture trains to the routed force's perplexity, faster and in less memory.
  - On code it trails the routed force by 1.3%, a gap that opens in the decay of the learning rate. One seed per run, so a gap of this size is not yet told apart from the seed spread.
  - On code the routed force is worth 1.0% over no pair force, a gain that also opens in the decay, and the mixture earns none of it: it settles 0.24% above the twin without a pair force.
  - In both, training switched the narrowest term off and put the value in the widest, as KM-R2 found on frozen models.
  - How hard a trained model leans on its pair force does not carry over from the routed force to the mixture: the mixture's share is smaller than the routed force's on OpenWebText and twice as large on code.
  - On F3.1's recipe the mixture makes the per-layer flow converge, at about SR2's distance, where the routed force's does not; across the whole stack the two are alike.
  - On code it is the other way round: the twin without a pair force converges inside each layer, and the routed run and the mixture do not.
  - In the damped flow (SR2's recipe), where the routed force earns 0.3%, the mixture settles 0.4% below the routed run and 0.7% below the run without a pair force, ahead of both at every evaluation after the first 5,000 steps; its lead is largest in the stable phase and mostly gone by the end of the decay, and the end gap is under what one seed resolves.
  - How hard a model leans on its pair force predicts nothing about the force's value here either: SR2-mix loses 17.8% when its mixture is switched off, SR2 1.0% when its routed force is, and the two settle within 0.4%.
  - The routed force's partner set is not why F3.1's flow does not settle: holding it, with or without the router term, moves the penalty by at most 0.01 nats. Trained without a pair force (VF0) the recipe does not settle either, so why the mixture makes F3.1-mix settle is open.
- **Written up in:** [The_Mixture_Pair_Force_Arm.md](companion_notes/mean_field/The_Mixture_Pair_Force_Arm.md) §7.

<a name="mixture-code-why"></a>**SG1–SG4, KC1–KC3** — Book: not yet in the book

On code the routed pair force is worth 1.0% over no pair force, and the mixture earns none of it. Where does the routed force's gain lie, and can a field over every earlier token carry it on the frozen code model?

- **Tests:** two CPU tests on FO-b-PM2-CODE at its best checkpoint (step 18,000).
  - SG: the per-target gain of the routed model over FO-b-PM2-CODE-NP, and of the mixture, on 512 windows of the code validation set. Read by target class (first occurrence, repeat, induction), token kind and distance; by whether the router selected a source carrying the target (S) or not (U); and with those sources removed from its routing.
  - KM-C: KM-R2's kernel ladder (the router-free kernel, the three-term fits, the random features) in place of the routed force in every layer, on 64 windows.
- **Calls:** SG1 to SG4 and KC1 to KC3 confirmed 2026-12-20, scored the same day. SG1, SG3 and SG4 hit; SG2 missed, the other way; KC1 missed; KC2 and KC3 are not read, because the fit did not reach the layer-1 force.

| Test | Result |
|-------|--------|
| SG | gain over the twin +0.0116 nats per target (settled 0.0102); 77.7% of it on induction targets, half the targets; 47.1% at distances 65 to 256 (10.7% of the targets); the routers pick a source carrying the target for 0.40 of the queries against 0.45 by chance; gain on U +0.0214, on S +0.0085; masked routing costs 0.78 of the gain on S; the mixture gains -0.0048 on S and +0.0006 on U |
| KM-C | pair force off +0.0706 nats per token; recovered by the router-free kernel 0.688 (1.39 and 1.33 on OpenWebText), by the three-term force fit 0.578, capped 0.469, by 256 features fitted through the draw 0.547; layer-1 force fit error 0.73 against 0.12 at layer 0 |

- **Code:** [`selection_gain.py`](notebooks/conservative_arch/scaleup/debug/selection_gain.py), [`copy_split.py`](notebooks/conservative_arch/scaleup/debug/copy_split.py) (`nll`, the twin's and the mixture's per-token losses), [`kernel_mean_field_features.py`](notebooks/conservative_arch/scaleup/debug/kernel_mean_field_features.py) (CPU).
- **Results:** [SG](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`selection_gain_fobpm2code.*`, `copy_split_nll_*_fobpm2code.*`), [KM-C](notebooks/conservative_arch/scaleup/results/mean_field_kernel/) (`kernel_mean_field_features_fobpm2code_code.*`). Figures: [`sg_gain.png`](companion_notes/figures/mean_field_kernel/sg_gain.png), [`kc_ladder.png`](companion_notes/figures/mean_field_kernel/kc_ladder.png).
- **Key findings:**
  - The routed force's gain on code lies on copyable targets, mostly induction targets and identifiers, and grows with the distance to the earlier occurrence.
  - Where the router picked the target's carriers, they earn the gain there, and the mixture earns none of it.
  - The routers pick the target's carriers less often than chance, and three quarters of the gain lies where they did not pick them: the force works there through sources that do not hold the target token.
  - On the frozen code model no dense kernel stands in for the routed force, and capping the narrow terms of a fitted kernel loses value, where on OpenWebText it gained.
  - The layer-1 kernel is very narrow, and a three-term fit does not reach it.
  - Whether the 1.0% survives a second seed is not tested.
- **Written up in:** [Why_the_Mixture_Earns_Nothing_on_Code.md](companion_notes/mean_field/Why_the_Mixture_Earns_Nothing_on_Code.md) §7; follow-up tests proposed in §8.
---

## V_theta regularisation sweeps (§17b)

### SPLM V_theta regularisation (VR0–VR5)

<a name="vr"></a>**VR0–VR5** — Book: Table 35 (`tab:vreg-cross-arch`)

| Code | λ_V | Description |
|------|-----|-------------|
| **VR0** | 0 | Unregularised |
| **VR1** | 1e-6 | |
| **VR2** | 1e-4 | |
| **VR3** | 1e-2 | |
| **VR4** | 1 | |
| **VR5** | — | Verlet integrator variant (L=16, dt=0.5) |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/vreg_sweep_v_theta_regularisation.ipynb`](notebooks/conservative_arch/parf/scripts/vreg_sweep_v_theta_regularisation.ipynb)
- **Results:** [`notebooks/conservative_arch/parf/results/vreg_sweep/VR0/`](notebooks/conservative_arch/parf/results/vreg_sweep/) through `VR5/`

### PARFLM V_theta regularisation (PR0–PR4)

<a name="pr"></a>**PR0–PR4** — Book: Table 35 (`tab:vreg-cross-arch`)

| Code | λ_V | Best PPL |
|------|-----|----------|
| **PR0** | 0 | 246.4 |
| **PR1** | 1e-6 | 191 |
| **PR2** | 1e-4 | **186.0** |
| **PR3** | 1e-2 | |
| **PR4** | 1 | |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/vreg_sweep_parf.ipynb`](notebooks/conservative_arch/parf/scripts/vreg_sweep_parf.ipynb)
- **Results:** [`notebooks/conservative_arch/parf/results/vreg_sweep_parf/PR0/`](notebooks/conservative_arch/parf/results/vreg_sweep_parf/) through `PR4/`
- **Key finding:** PR2 (λ_V=10⁻⁴) achieves the largest PPL improvement of any conservative architecture: −60.4 PPL vs PR0. GD attractor extraction converges at 99.9% (1919/1920 prompts). V_theta range collapses from 59 (PR0) to 20 (PR2). This is the canonical gauge-breaking recipe.

### FockPARF V_theta regularisation (FR0–FR4)

<a name="fr"></a>**FR0–FR4** — Book: Table 35 (`tab:vreg-cross-arch`)

| Code | λ_V |
|------|-----|
| **FR0** | 0 |
| **FR1** | 1e-6 |
| **FR2** | 1e-4 |
| **FR3** | 1e-2 |
| **FR4** | 1 |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/vreg_sweep_fockparf.ipynb`](notebooks/conservative_arch/parf/scripts/vreg_sweep_fockparf.ipynb)
- **Results:** [`notebooks/conservative_arch/parf/results/vreg_sweep_fockparf/FR0/`](notebooks/conservative_arch/parf/results/vreg_sweep_fockparf/) through `FR4/`
- **Key finding:** FockPARF is most tolerant of V_theta regularisation via V_phi and register lifecycle (M=16 registers, d=128, L=8).

### Hybrid V_theta regularisation (HR0–HR4)

<a name="hr"></a>**HR0–HR4** — Book: Table 35 (`tab:vreg-cross-arch`)

| Code | λ_V |
|------|-----|
| **HR0** | 0 |
| **HR1** | 1e-6 |
| **HR2** | 1e-4 |
| **HR3** | 1e-2 |
| **HR4** | 1 |

- **Notebook:** [`notebooks/conservative_arch/hybrid/scripts/vreg_sweep_hybrid.ipynb`](notebooks/conservative_arch/hybrid/scripts/vreg_sweep_hybrid.ipynb)
- **Results:** [`notebooks/conservative_arch/hybrid/results/vreg_sweep_hybrid/HR0/`](notebooks/conservative_arch/hybrid/results/vreg_sweep_hybrid/) through `HR4/`
- **Key finding:** Hybrid PPL stays within 0.7–1.6 PPL of unregularised HR0 (140.4) at all λ_V — the attention front-end pre-normalises the state, making V_theta regularisation effectively free.

### Planned confound-resolution sweeps (G1–G3)

<a name="g1"></a>**G1** · <a name="g2"></a>**G2** · <a name="g3"></a>**G3** — Book: Table 35 (`tab:vreg-cross-arch`)

| Code | Description |
|------|-------------|
| **G1** | PARF γ sweep at λ_V=10⁻⁴, d_V=128, γ∈{0.05, 0.10, 0.15} |
| **G2** | PARF d_V sweep at λ_V=10⁻⁴, γ=0.10, d_V∈{128, 256, 512} |
| **G3** | SPLM em_ln at d_V=512, γ=0.10, λ_V=10⁻⁴ |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/fockparf_improvement_sweep.ipynb`](notebooks/conservative_arch/parf/scripts/fockparf_improvement_sweep.ipynb) (G1–G3 cells)
- **Results:** planned — no results yet
- **Status:** planned

---

## Structured V_theta (§17)

### Structured V_theta sweep (SQ1–SQ5)

<a name="sq1"></a>**SQ1** · <a name="sq2"></a>**SQ2** · <a name="sq3"></a>**SQ3** · <a name="sq4"></a>**SQ4** · <a name="sq5"></a>**SQ5** — Book: Table 26 (`tab:structured-vtheta-summary`)

Tests whether structured V_theta (analytical gradient, fewer params)
can match the PR2 MLP baseline on TinyShakespeare.

| Code | V_theta variant | Description |
|------|----------------|-------------|
| **SQ1** | Diagonal quadratic | Cheapest; axis-aligned wells |
| **SQ2** | Low-rank quadratic (rank=8) | Rotated wells |
| **SQ3** | Mixture K=4 | K Gaussian-well basins |
| **SQ4** | Quadratic + small MLP residual | Hybrid interpretable + learned |
| **SQ5** | MLP reference | Full MLP rerun |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/structured_vtheta_sweep.ipynb`](notebooks/conservative_arch/parf/scripts/structured_vtheta_sweep.ipynb)
- **Results:** [`notebooks/conservative_arch/parf/results/structured_vtheta/SQ3/`](notebooks/conservative_arch/parf/results/structured_vtheta/) through `SQ5/`
- **Key finding:** SQ3 (mixture K=4) matches the PR2 MLP baseline on PPL with analytical ∇_h V_theta, zero autograd cost, and interpretable basins.

### Structured V_theta TinyStories sweep (A1–A10, B1–B2)

<a name="a1a10"></a>**A1–A10** · <a name="b1b2"></a>**B1–B2** — Book: Table 26 (`tab:structured-vtheta-summary`)

Systematic comparison at TinyStories scale. Fixed SparsePARFLM backbone
(d=256, L=8); only V_theta is swapped.

| Code | V_theta variant |
|------|----------------|
| **A1** | SQ1 diagonal quadratic |
| **A2** | SQ2 low-rank (rank=4) |
| **A3** | SQ2 low-rank (rank=16) |
| **A4** | SQ3 mixture K=4 |
| **A5** | SQ3 mixture K=8 |
| **A6** | SQ3 mixture K=16 |
| **A7** | SQ3 mixture K=4 (tau variant) |
| **A8** | SQ3 mixture K=8 (tau variant) |
| **A9** | SQ4 small MLP residual |
| **A10** | SQ4 large MLP residual |
| **B1** | MLP baseline (v_hidden=2048) |
| **B2** | MLP baseline (v_hidden=512) |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/structured_vtheta_tinystories_sweep.ipynb`](notebooks/conservative_arch/parf/scripts/structured_vtheta_tinystories_sweep.ipynb)
- **Key finding:** SQ3 matches the MLP reference at TinyStories scale. SQ5 (MLP rerun) diverges due to large initial ‖V_theta‖² destabilising next-token loss.


### Multi-Xi SPLM structured V_theta (A1–A5)

<a name="splmsvt"></a>**SPLM-SVT A1–A5** — Book: §23.4.2 (`sssec:ssp-results-multixi-splm`)

Five-arm SQ3 hyperparameter sweep on the Multi-Xi SPLM, replacing the MLP V_theta
with `StructuredVThetaMultiXiAdapter(MixtureQuadraticVTheta(...))`. Arms vary K_mix
(4 or 8), tau (1.0 or 0.5), and K_xi (4 or 8), all with lambda_V=0.01. Run at the
standard scaleup config (d=256, L=8, 16k steps, TinyStories 5M tokens).

| Arm | K_mix | tau | K_xi | PPL | V_theta params |
|-----|-------|-----|------|-----|----------------|
| A1 | 4 | 1.0 | 4 | 14.10 | 2.1M |
| **A2** | **8** | **1.0** | **4** | **13.33** | **4.2M** |
| A3 | 4 | 0.5 | 4 | 14.10 | 2.1M |
| A4 | 4 | 1.0 | 8 | 14.16 | 4.2M |
| A5 | 8 | 1.0 | 8 | 14.25 | 8.4M |
| B1 (MLP ref.) | — | — | 4 | 11.51 | — |

- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_splm_multixi_structured_vtheta.ipynb`](notebooks/conservative_arch/scaleup/colab_splm_multixi_structured_vtheta.ipynb)
- **Model file:** [`notebooks/conservative_arch/parf/model_structured_vtheta_multixi.py`](notebooks/conservative_arch/parf/model_structured_vtheta_multixi.py)
- **Results:** GDrive `semsimula_splm_multixi_structured_vtheta/`
- **HuggingFace (A2):** [`dimitarpg13/semsimula-splm-multixi-structured-vtheta`](https://huggingface.co/dimitarpg13/semsimula-splm-multixi-structured-vtheta)
- **Key finding:** A2 (K_mix=8, K_xi=4) achieves **13.33 PPL** — a 1.82 PPL expressivity gap vs the MLP reference (11.51). Six of eight attractor basins are active at convergence. V_theta landscape: mean 0.31, range 47.2. Learned xi-channel alphas: [0.25, 0.60, 0.81, 0.96].

### Multi-Xi PARFLM structured V_theta (A2)

<a name="parfsvt"></a>**PARF-SVT A2** — Book: §23.4.3 (`sssec:ssp-results-multixi-parf`)

Single-arm structured V_theta experiment on the Multi-Xi PARFLM using the SPLM
winner configuration (A2: SQ3, K_mix=8, tau=1.0, K_xi=4, lambda_V=0.01). Reveals
V_theta landscape compression: the pairwise V_phi potential absorbs the bulk of the
nonlinear force budget, leaving V_theta operating as a near-flat bias field and
drastically shrinking the structured-vs-MLP PPL gap.

| Arm | K_mix | K_xi | PPL | PPL gap vs MLP |
|-----|-------|------|-----|----------------|
| **A2** | **8** | **4** | **12.27** | **0.17 PPL (0.6%)** |
| MLP ref. | — | 4 | 12.10 | — |

- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_parf_multixi_structured_vtheta.ipynb`](notebooks/conservative_arch/scaleup/colab_parf_multixi_structured_vtheta.ipynb)
- **Model file:** [`notebooks/conservative_arch/parf/model_structured_vtheta_multixi.py`](notebooks/conservative_arch/parf/model_structured_vtheta_multixi.py)
- **Results:** GDrive `semsimula_parf_multixi_structured_vtheta/`
- **HuggingFace (A2):** [`dimitarpg13/semsimula-parflm-multixi-structured-vtheta`](https://huggingface.co/dimitarpg13/semsimula-parflm-multixi-structured-vtheta)
- **Key finding:** V_phi in PARFLM compresses the V_theta landscape (mean 0.02, range 31.4 vs 47.2 in SPLM), reducing the expressivity gap from 1.82 PPL (SPLM) to just 0.17 PPL (0.6%). Learned xi-channel alphas: [0.24, 0.49, 0.74, 0.95].

### Fock-PARFLM structured V_theta (A2)

<a name="focksvt"></a>**Fock-SVT A2** — Book: §23.4.4 (`sssec:ssp-results-multixi-fock`)

Structured V_theta experiment on Fock-PARFLM v2.1 (`FockMultiXiPARFLM`, d=256, L=8,
M=16 registers, LIFO, reverse channel, per-register learnable temperature, per-register
key subspaces, orthogonal init). Uses the A2 arm (SQ3, K_mix=8, K_xi=4, lambda_V=0.01)
from the same hyperparameter sweep as SPLM and PARFLM experiments.

| Arm | K_mix | K_xi | PPL | PPL gap vs MLP |
|-----|-------|------|-----|----------------|
| **A2** | **8** | **4** | **10.36** | **1.06 PPL (11.4%)** |
| MLP ref. (B1) | — | 4 | 9.30 | — |

- **Notebook:** [`notebooks/conservative_arch/scaleup/colab_fock_multixi_structured_vtheta.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_multixi_structured_vtheta.ipynb)
- **Model file:** [`notebooks/conservative_arch/parf/model_structured_vtheta_multixi.py`](notebooks/conservative_arch/parf/model_structured_vtheta_multixi.py)
- **Results:** GDrive `semsimula_fock_multixi_structured_vtheta/`
- **HuggingFace (A2):** [`dimitarpg13/semsimula-fock-parflm-structured-vtheta`](https://huggingface.co/dimitarpg13/semsimula-fock-parflm-structured-vtheta)
- **Key finding:** The "Fock precision paradox" — despite the most compressed V_theta landscape of all three architectures (mean 0.008, range 19.1), the structured-vs-MLP PPL gap is *larger* than PARFLM's (1.06 PPL vs 0.17 PPL). Attributed to the Fock model operating closer to the TinyStories entropy floor, where residual V_theta imprecision has amplified marginal impact. Learned xi-channel alphas: [0.24, 0.51, 0.76, 0.97].
---

## FockPARF v2 / QFT (§17c)

### FockPARF v2 debug (D1–D9)

<a name="d1d9"></a>**D1–D9** — Book: Table 97 (`tab:expidx-fock`)

Debug and tune FockPARF v2 on TinyStories before full P10g scale. Tests
six bottleneck hypotheses.

| Code | Description |
|------|-------------|
| **D1** | Baseline FockPARF v2 (M=16) |
| **D2** | M=32 registers |
| **D3** | d_k=128 query width |
| **D4** | Increased blend scale |
| **D5** | tau_create temperature |
| **D6** | Learnable τ |
| **D7** | + Gumbel-Softmax |
| **D8** | + per-register keys |
| **D9** | + orthogonal init |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/fockparf_v2_tinystories_debug.ipynb`](notebooks/conservative_arch/parf/scripts/fockparf_v2_tinystories_debug.ipynb)

### QFT v2.1 experimental ladder (Q0–Q8)

<a name="q0"></a>**Q0** · <a name="q1fock"></a>**Q1** · <a name="q2fock"></a>**Q2** · <a name="q3fock"></a>**Q3** · <a name="q4fock"></a>**Q4** · <a name="q5fock"></a>**Q5** · <a name="q6fock"></a>**Q6** · <a name="q7fock"></a>**Q7** · <a name="q8fock"></a>**Q8** — Book: Table 97 (`tab:expidx-fock`)

Controlled 9-arm experiment testing four QFT-motivated creation-gate
improvements.

| Code | Description | Best PPL | vs Q0 |
|------|-------------|----------|-------|
| **Q0** | FockPARF v2 baseline | 58.84 | — |
| **Q1** | + Gumbel-Softmax creation | 58.83 | −0.0% |
| **Q2** | + per-register key subspaces | 59.38 | +0.9% |
| **Q3** | + orthogonal W_Q init | 56.35 | −4.2% |
| **Q4** | + canonical destruction | 55.89 | −5.0% |
| **Q5** | Full QFT v2.1 (all four) | 58.48 | −0.6% |
| **Q6** | Q5 + learnable τ (τ_0=1.0) | **53.47** | **−9.1%** |
| **Q7** | Q5 + M=32 registers | 122.24 | +108% |
| **Q8** | PARFLM baseline (no registers) | 56.43 | −4.1% |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/fockparf_v2_qft_improvements.ipynb`](notebooks/conservative_arch/parf/scripts/fockparf_v2_qft_improvements.ipynb)
- **Results:** [`notebooks/conservative_arch/parf/results/fock_v2_qft/Q0/`](notebooks/conservative_arch/parf/results/fock_v2_qft/) through `Q8/`
- **Key finding:** Q6 (full QFT stack + learnable temperature) achieves 53.47 PPL — 9.1% below FockPARF v2 baseline and 5.2% below plain PARFLM. The four QFT improvements are not optional refinements — they are what makes the register mechanism beneficial. Q7 (M=32) diverges: diversity collapses at layers 5–7.

### QFT v2.1 planned series (D6–D10)

<a name="d6d10"></a>**D6–D10** — Book: Table 97 (`tab:expidx-fock`)

Planned incremental tests isolating each QFT-motivated change.

| Code | Description |
|------|-------------|
| **D6** | Learnable τ only (baseline) |
| **D7** | + Gumbel-Softmax |
| **D8** | + per-register keys |
| **D9** | + orthogonal initialisation |
| **D10** | + canonical destruction |

- **Status:** planned — no notebook yet

### Dyck-2 falsifier (F2)

<a name="f2baseline"></a>**F2-baseline** · <a name="f2fockv2"></a>**F2-fock-v2** — Book: Table 97 (`tab:expidx-fock`)

Three-arm comparison on synthetic bracket matching, one seed per arm (May 2026).

**Status: these runs do not count as a test of Dyck-2.** The reasons:

- **The language is F1's, not F2's.** Despite the names, the strings are plain Dyck-2 from [`dyck_data.py`](notebooks/conservative_arch/parf/dyck_data.py), with no topic shift. In the [falsifier programme](#f1), plain Dyck-2 is F1's language.
- **The F2-fock-v2 arm could read future tokens.** It ran in May 2026 (results committed 2026-05-23), before the fix of 2026-06-04 (commit `8c47d90`): the creation gate's softmax over all positions had no causal mask, so the reverse channel could carry later tokens to earlier positions. The arm has not been run again since the fix.
- **F2-fock-v1 is the baseline again.** In that design the registers sit after the tokens under a strictly causal force mask and cannot affect any prediction (book §11.8, "Status"), so its difference from F2-baseline is run-to-run variation.
- **The score cannot tell a model that holds the stack from one that does not.** "Deep-test acc" is next-token accuracy over every position, and opening brackets are random. On this deep test set, a model that holds the stack exactly but does not know the string's length scores 52.6%, the best possible score is 54.9%, and a model that tracks the depth but not the bracket types scores 28.3% ([Dyck note, §2.2](companion_notes/expressivity/The_Dyck_Test_of_the_Gen1_SPLM.md#22-the-score)). The [Gen 1 Dyck test](#dyck-gen1) used the same deep test set: the transformer and the LSTM, which hold the stack (top-of-stack accuracy 1.000), score 54.4%; the original SPLM, which sees only bracket counts, 47.3%; R6.e, which copies the top from recent positions, 51.5%. F2-fock-v2's 49.01% lies between two models that do not hold the stack.
- **One seed, no reference model, and the best of 20 test evaluations.** Each arm ran once, with no transformer or LSTM to show what the setting allows. The accuracies below are each arm's best over the 20 evaluations on the test set itself; the final values are 43.51%, 43.36% and 49.01%.

| Code | Description | Best validation PPL | Best deep-test next-token accuracy |
|------|-------------|-----------|---------------|
| **F2-baseline** | PARFLM (no registers) | 3.078 | 43.64% |
| **F2-fock-v1** | Mean-conditioned creation | 3.037 | 45.12% |
| **F2-fock-v2** | Q/K/V creation + gated reverse; run before the leak fix | 2.856 | 49.01% |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/fockparf_v2_dyck2_falsifier.ipynb`](notebooks/conservative_arch/parf/scripts/fockparf_v2_dyck2_falsifier.ipynb)
- **Results:** [`notebooks/conservative_arch/parf/results/fock_v2/F2-baseline_seed0/`](notebooks/conservative_arch/parf/results/fock_v2/) through `F2-fock-v2_seed0/`
- **Key finding, as recorded then:** FockPARF v2 reached 49.01%, short of the run's 50% success criterion. For the reasons above, this says nothing about whether any of the three models holds the stack. Dyck-2 was tested again per depth, scored by top-of-stack accuracy at closing brackets and with a matched transformer and LSTM, on the Gen 1 SPLMs ([DY1–DY11](#dyck-gen1)); FockPARF has not been tested again.

### FockPARF improvement sweep (P1–P5 Fock, G1–G3)

<a name="p1p5fock"></a>**P1–P5** — Book: Table 97 (`tab:expidx-fock`)

Eight cells targeting the ~40 PPL gap between FockPARF+λ_V=1 (~190 PPL)
and attention (~150) on TinyShakespeare.

| Code | Strategy |
|------|----------|
| **P1** | Hybrid FockPARF + Attention |
| **P2** | Wider V_theta |
| **P3** | More registers |
| **P4** | Width scale-up |
| **P5** | Phased gates |
| **G1–G3** | γ/v_hidden confound resolution |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/fockparf_improvement_sweep.ipynb`](notebooks/conservative_arch/parf/scripts/fockparf_improvement_sweep.ipynb)
- **Results:** [`notebooks/conservative_arch/parf/results/fockparf_improvement/P1/`](notebooks/conservative_arch/parf/results/fockparf_improvement/) through `P5/`

---

## Architecture comparison

### Architecture comparison (S1–S4)

<a name="s1s4"></a>**S1–S4** — Book: Table 98 (`tab:expidx-nonconservative`)

TinyStories v3 scale-up: replaces MLP V_theta with structured SQ3
(K=4) across four architectures at d=256.

| Code | Architecture |
|------|-------------|
| **S1** | Regularised PARF |
| **S2** | Regularised FockPARF (M=32 registers) |
| **S3** | Hybrid FockPARF + Attention |
| **S4** | Hybrid SPLM + Attention reference |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/tinystories_parf_vs_fockparf.ipynb`](notebooks/conservative_arch/parf/scripts/tinystories_parf_vs_fockparf.ipynb) (also at [`notebooks/conservative_arch/tinystories_parf_vs_fockparf.ipynb`](notebooks/conservative_arch/tinystories_parf_vs_fockparf.ipynb))
- **Results:** [`notebooks/conservative_arch/parf/results/tinystories_scaleup/`](notebooks/conservative_arch/parf/results/tinystories_scaleup/) (S1, S2), [`notebooks/conservative_arch/parf/results/tinystories_v2/`](notebooks/conservative_arch/parf/results/tinystories_v2/) (S2, S3)

### Architecture comparison Phase 2 (L1–L3)

<a name="l1l3"></a>**L1–L3** — Book: Table 98 (`tab:expidx-nonconservative`)

TinyStories Phase 2 large-scale comparison.

| Code | Architecture |
|------|-------------|
| **L1** | Large PARF |
| **L2** | Large FockPARF |
| **L3** | Large Hybrid |

- **Notebook:** [`notebooks/conservative_arch/parf/scripts/tinystories_parf_phase2_large.ipynb`](notebooks/conservative_arch/parf/scripts/tinystories_parf_phase2_large.ipynb)
- **Results:** not yet available

---

## Non-conservative / SP-HSPLM

### SP-HSPLM Stage 1 (e0–e5)

<a name="e0e5"></a>**e0–e5** — Book: Table 98 (`tab:expidx-nonconservative`)

Per-token non-conservative terms (gyroscopic and solenoidal forces)
testing whether they close the SPLM-vs-attention gap.

| Code | Description |
|------|-------------|
| **e0_baseline** | em_ln comparator |
| **e1_const_skew** | Full-rank gyroscopic |
| **e2_affine_rank1** | Affine rank-1 |
| **e3_lowrank_rank2** | Low-rank rank-2 |
| **e4_solenoidal_rank4** | Solenoidal rank-4 |
| **e5_lowrank_rank4** | Low-rank rank-4 |

- **Notebook:** [`notebooks/conservative_arch/non_conservative/scripts/sp_hsplm_stage1_a100_h100.ipynb`](notebooks/conservative_arch/non_conservative/scripts/sp_hsplm_stage1_a100_h100.ipynb)
- **Results:** [`notebooks/conservative_arch/non_conservative/results/sp_hsplm/stage1/`](notebooks/conservative_arch/non_conservative/results/sp_hsplm/stage1/)

### SP-HSPLM Stage 2 (q9e_a–q9e_n)

<a name="q9e"></a>**q9e** — Book: Table 98 (`tab:expidx-nonconservative`)

Q9(e) pair-skew cell ladder covering mechanism-2 autonomous force law,
mechanism-1 extensions, additivity tests, and full Class F.

| Code | Description |
|------|-------------|
| **q9e_a** | Mechanism-2 autonomous |
| **q9e_b–q9e_n** | Progressive additions through full Class F |

- **Notebook:** [`notebooks/conservative_arch/sphsplm/scripts/sp_hsplm_stage2_a100_h100.ipynb`](notebooks/conservative_arch/sphsplm/scripts/sp_hsplm_stage2_a100_h100.ipynb)
- **Results:** [`notebooks/conservative_arch/sphsplm/results/sp_hsplm/stage2/`](notebooks/conservative_arch/sphsplm/results/sp_hsplm/stage2/)

---

## Inference efficiency (Appendix A2)

### Inference efficiency benchmark (E8)

<a name="e8"></a>**E8** — Book: Table 85 (`tab:e8-phase2-verdict`)

Pre-registered three-phase inference benchmark.

| Phase | Description | Grade |
|-------|-------------|-------|
| **Phase 1** | Matched-compute quality | Q3 (matched-attn beats SPLM by ~18–31 PPL) |
| **Phase 2** | Per-token wall-clock and FLOP | C (2 CONFIRMED, 2 MARGINAL, 2 REFUTED) |
| **Phase 3** | Quality-adjusted Pareto | Attention dominates at prototype scale |

- **Results:** [`notebooks/conservative_arch/inference_efficiency/results/`](notebooks/conservative_arch/inference_efficiency/results/)
- **Key finding:** SPLM achieves ~38% FLOP advantage at $T\geq 512$ but 2.5–3× wall-clock overhead due to `create_graph=True`. Phase 2 structured V_theta (SQ3) path is expected to recover 30–40% of the wall-clock overhead.

---

## Formal-language falsifiers (§9)

### F1–F6 falsifier programme

<a name="f1"></a>**F1** · <a name="f2"></a>**F2** · <a name="f3"></a>**F3** · <a name="f4"></a>**F4** · <a name="f5"></a>**F5** · <a name="f6"></a>**F6** — Book: §11.8 (`subsec:falsifiers`)

Six experiments testing the v0 lower-bound staircase and MCS bounds.

| Code | Target language | Tests |
|------|----------------|-------|
| **F1** | Dyck_n (base) | Falsifies v0 alone; motivates v2. Predicted collapse depth D* |
| **F2** | Dyck_n + topic-shift | Falsifies v0+v2 without decay; motivates v1.5 |
| **F3** | Dyck_n + let-binding | Falsifies v0+v2+v1.5 without operators; motivates v3 |
| **F4** | Cross-serial a^n b^n c^n | Confirms v0+v2+v1.5+v3 reaches MCS |
| **F5** | Bounded copy ww | Confirms MCS reach via different construction |
| **F6** | 2-counter machine simulation | Falsifies the upper bound (intentional over-strong) |

- **Status:** F1's language, plain Dyck-2, has been run twice: by the May 2026 FockPARF runs, named F2 by mistake, which do not count ([F2 arms](#dyck-2-falsifier-f2)), and per depth on the Gen 1 SPLMs ([DY1–DY11](#dyck-gen1), below). A follow-up looked for where those with the context trained fail ([WF1–WF6, WC1–WC10](#dyck-where-fail)); trained to depth 32, F1's first prediction holds at width 64; across widths 8 to 32 its call WC10 misses only at width 16, where R6.h.1 does not fail. F1's prediction is closed-form. F2 to F6 are post-M2 deliverables: planned, no notebooks yet.

### Dyck-2 per depth on the Gen 1 SPLMs

<a name="dyck-gen1"></a>**DY1–DY11** — Book: §11.8 (`subsec:falsifiers`)

Do the first-generation SPLMs learn Dyck-2 to nesting depth 12, against a transformer and an LSTM of the same size? Their only path between positions is a context recursion of fixed size, so they are v0 simulators by construction. This is the per-depth Dyck test that [Expressivity_Bounds_For_v0_Simulator.md](companion_notes/Expressivity_Bounds_For_v0_Simulator.md) (§6, §7) proposed for that class.

- **Score:** top-of-stack accuracy at closing brackets: which of the two closing brackets the model ranks higher, against the type of the most recent unclosed opening bracket (chance 1/2). Taken on the 2,000 strings of depth 5 to 12 that the [F2 runs](#dyck-2-falsifier-f2) used as their deep test.
- **Training:** about 100,000 parameters per model, 4,000 steps, three seeds per arm, peak learning rate 3e-3, chosen on validation loss; it is the top of the grid, and the original and SARF-faithful SPLMs were still improving there.
- **Calls:** DY1 to DY11, confirmed 2026-12-16 before the main runs; scored 2026-12-16: 9 of 11 hit.

| Arm | Context | Deep-test top accuracy, median of 3 seeds |
|-----|---------|-----:|
| SPLM (original) | causal mean of the embeddings, fixed over the integration steps | 0.739 (counts-only ceiling 0.743) |
| SARF-faithful SPLM | causal mean of the current states | 0.783 |
| R6.h.1 | four moving averages | 0.833 |
| R6.i | four S4D modes | 0.882 |
| R6.e | four HiPPO-LegT channels with a learnable step | 0.909 |
| SARF-faithful SPLM, context trained | as above, with the gradient through the context | 0.908 |
| R6.h.1, context trained | as above, with the gradient through the context | 0.979 |
| matched transformer | attention | 1.000 |
| LSTM | recurrent state | 1.000 |

- **Code:** [`notebooks/conservative_arch/dyck_gen1/`](notebooks/conservative_arch/dyck_gen1/): `dyck_tasks.py` (data, annotations, the counts-only ceiling), `arms.py`, `checks.py`, `train_arm.py`, `queue_runs.py`, `analyse.py`; CPU.
- **Results:** [`dyck_gen1/results/`](notebooks/conservative_arch/dyck_gen1/results/): `analysis_output.txt`, `summary.json`, per-run files in `main/`, logs in `logs/`; figure [`dyck_gen1.png`](companion_notes/figures/expressivity/dyck_gen1.png).
- **Key finding:** as built, with the context computed from detached states, no Gen 1 model holds the stack. The original SPLM sits on the ceiling that bracket counts allow, and the R6 cells copy the top from recent positions, losing accuracy with distance where the baselines lose none. With the gradient through the context restored, R6.h.1 reaches 0.979, within 0.02 of the baselines. DY1 misses by 0.012, a sampling effect of an expected-value ceiling in the smallest depth bin; DY4 misses because R6.e comes within 0.091 of the baselines, not the 0.10 called.
- **Written up in:** [The_Dyck_Test_of_the_Gen1_SPLM.md](companion_notes/expressivity/The_Dyck_Test_of_the_Gen1_SPLM.md). The mechanism is in [How_a_Detached_Context_Starves_the_Gen1_SPLM.md](companion_notes/expressivity/How_a_Detached_Context_Starves_the_Gen1_SPLM.md). Follow-ups: [The_Transformer_Cut_Test.md](companion_notes/expressivity/The_Transformer_Cut_Test.md), [The_Writing_Gradient_Tests.md](companion_notes/expressivity/The_Writing_Gradient_Tests.md) and [where the models fail](#dyck-where-fail).

---

### Where the v0 models fail on Dyck-2

<a name="dyck-where-fail"></a>**WF1–WF6, WC1–WC10** — Book: §11.3 (`subsec:v0bound`), §11.5.2 (`subsubsec:apparatus-v2`) and §11.8 (`subsec:falsifiers`)

Where do the two Gen 1 SPLMs with the context trained, the single-channel SARF-faithful SPLM and R6.h.1, fail on Dyck-2? Does the analytical estimate of the failure depth in [Expressivity_Bounds_For_v0_Simulator.md](companion_notes/Expressivity_Bounds_For_v0_Simulator.md) §7, about 4.6 divided by the damping, predict it? This follows the [Gen 1 Dyck test](#dyck-gen1). The codes WF1 to WF6 are not the well-frame calls WF1 to WF5 of the semantic-templates notes.

- **Stages:**
  - A: the Gen 1 models scored by position, and on strings nested up to 32 deep without retraining.
  - B: the damping swapped between the two models (0.30 and 1.0), with a learning rate added above the Gen 1 grid.
  - C1: the two SPLMs, the transformer and the LSTM retrained on strings nested up to 32 deep and up to 128 brackets long.
  - C2: the same four arms retrained as in C1 at widths 8, 16 and 32, scored by the distance back to the top of the stack.
- **Score:** top-of-stack accuracy at closing brackets, as in DY1 to DY11, at each depth, median of three seeds. A depth fails when it is below 0.90.
- **Calls:**
  - WF1 to WF6: confirmed 2026-12-16, scored 2026-12-16 and 2026-12-17. WF3, WF4 and WF6 hit; WF1, WF2 and WF5 miss.
  - WC1 to WC5: confirmed 2026-12-16, scored 2026-12-17. WC1, WC2, WC3 and WC5 hit; WC4 misses.
  - WC6 to WC10 (stage C2): confirmed 2026-12-17, scored 2026-12-18. WC7, WC8 and WC9 hit; WC6 and WC10 miss.

| Model | Stage | Result |
|-------|-------|--------|
| single-channel SARF-faithful SPLM, damping fixed at 0.30 | B | 0.989 at depths 10 to 12 (damping learned, same learning rate: 0.868) |
| R6.h.1, damping fixed at 1.0 | B | 0.983 at depths 10 to 12 (damping 0.30: 0.974); the estimate put its failure at depth 4.6 |
| R6.h.1 | C1 | fails at depth 7 (estimate 14.8); at least 0.967 at every depth up to 31 when the top was opened 2 to 7 positions back |
| single-channel SARF-faithful SPLM | C1 | fails at depth 4 (estimate 3.0); falls with depth at every distance back to the top, and with position at a fixed depth |
| matched transformer | C1 | at least 0.996 at every depth up to 31 |
| LSTM | C1 | at least 0.975 at every depth up to 31 |
| R6.h.1, widths 8, 16, 32 | C2 | fails at depths 5, none, 7 (estimates 11.9, 13.4, 14.3); at depths 9 to 16 and distances 32 to 63: 0.713, 0.867, 0.762 (width 64: 0.765) |
| LSTM, widths 8, 16, 32 | C2 | fails at depths 1, 10, none; at depths 9 to 16 and distances 32 to 63: 0.651, 0.764, 0.896 (width 64: 0.977) |
| matched transformer, widths 8, 16, 32 | C2 | at least 0.978 in every cell of depth and distance where R6.h.1 fails |
| single-channel SARF-faithful SPLM, widths 8, 16, 32 | C2 | fails at depths 4, 6, 7 (width 64: 4); learns damping about 3.0 at width 8 |

- **Code:** [`notebooks/conservative_arch/dyck_where_fail/`](notebooks/conservative_arch/dyck_where_fail/), CPU:
  - stage A: `stage_a.py`, `stage_a_split.py`;
  - stage B: `wf_arms.py`, `train_wf.py`, `queue_wf.py`, `score_b.py`, `stage_b_split.py`;
  - stage C1: `c1_data.py`, `c1_arms.py`, `train_c1.py`, `queue_c1.py`, `queue_c1_extra.py`, `score_c1.py`, `c1_by_distance.py`;
  - stage C2: `c2_arms.py`, `train_c2.py`, `queue_c2.py`, `score_c2.py`, `c2_by_seed.py`;
  - checks: `checks_wf.py`, `checks_c1.py`, `checks_c2.py`.
- **Results:** `dyck_where_fail/results/` (stages A and B), `dyck_where_fail/results_c1/` (stage C1), `dyck_where_fail/results_c2/` (stage C2). Figures: [`where_fail_stage_a.png`](companion_notes/figures/expressivity/where_fail_stage_a.png), [`where_fail_stage_b.png`](companion_notes/figures/expressivity/where_fail_stage_b.png), [`where_fail_stage_c1.png`](companion_notes/figures/expressivity/where_fail_stage_c1.png), [`where_fail_stage_c2.png`](companion_notes/figures/expressivity/where_fail_stage_c2.png).
- **Key findings:**
  - Beyond the trained depth every model fails, the transformer included, so extrapolation in depth cannot locate a limit of the class.
  - Inside the trained depth the estimate is refuted wherever it can be tested. The damping decides how deep the single-channel SARF-faithful SPLM holds the stack, but not R6.h.1. The one agreement came from too low a learning rate.
  - Trained to depth 32, R6.h.1 fails at depth 7, and only when a deep stack must be held over a long distance, a quantity the estimate has no term for.
  - The transformer and the LSTM hold there, so F1's first prediction holds at width 64. The LSTM is itself a recursion of fixed size.
  - Narrowing the width, R6.h.1's failure does not follow its memory. Widths 64 and 32 agree, width 8 loses up to 0.08 at long distances, and width 16 is the best width, for two of three seeds. The LSTM, with the same memory, gains steadily with width. The transformer holds wherever R6.h.1 fails, at every width.
- **Written up in:** [Where_the_v0_Models_Fail_on_Dyck.md](companion_notes/expressivity/Where_the_v0_Models_Fail_on_Dyck.md); stage C2 in [The_Width_Sweep_on_Dyck.md](companion_notes/expressivity/The_Width_Sweep_on_Dyck.md).

---

## PARFLM scaling optimisations

Engineering proof-of-concept notebooks validating memory-reduction
techniques for PARFLM. These address the `create_graph=True` memory
bottleneck.

| Notebook | Description |
|----------|-------------|
| [gradient_checkpoint_poc](notebooks/conservative_arch/parf/scripts/gradient_checkpoint_poc.ipynb) | Level 2 per-layer-step gradient checkpointing POC |
| [gradient_checkpoint_gathered_vphi_poc](notebooks/conservative_arch/parf/scripts/gradient_checkpoint_gathered_vphi_poc.ipynb) | Integrated Level 2 checkpointing + Stage-1.5b gathered V_phi POC |

- **Paper (June 2026 numbering):** §17.12 (scaling discussion)
- **Design docs:** [`companion_notes/Gradient_Checkpointing_for_PARF.md`](companion_notes/Gradient_Checkpointing_for_PARF.md), [`companion_notes/PARF_Stage_1_5b_design.md`](companion_notes/PARF_Stage_1_5b_design.md)
- **Key finding:** Combined Level 2 checkpointing + Stage-1.5b reduces peak V_phi activation memory from O(L·B·T²·H) to O(B·T·k·H) — constant in L, linear in T. At B=16, T=512, L=8, k=4: ~10–14 GB → ~8 MB (~1000× reduction).

---

## Gaussian V_θ on Fock-PARFLM, the OpenWebText scale-up, and the Riemannian diagnostics (book Appendix D)

<a name="gaussian-scaleup"></a>Models and diagnostics of August 2026 that the book's Appendix D lists
without an earlier entry here. Where a notebook writes to Google Drive,
the run's artefacts are on its Hugging Face card, not in the repository.

| Code | What it is | Status | Notebook, cell or script | Results | Checkpoint | Written up in |
|---|---|---|---|---|---|---|
| <a name="fockgaussaniso"></a>**Fock-Gauss-Aniso** | Bounded anisotropic-Gaussian V_θ (diagonal plus rank-4 precision) with the Fock-coupling regulariser on Fock-PARFLM v2.1; TinyStories, d = 256, L = 8, γ = 0.30, 20,000 steps, leak-free; PPL 9.04 (`Fock_Mechanism_Engagement…` §8.2 reports 9.14 for its Experiment D) — Book: §21.7 (`ssec:fock-multixi-results`) | completed (2026-08-06) | [`colab_fock_aniso_gaussian_fockreg_tinystories.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_aniso_gaussian_fockreg_tinystories.ipynb); γ sweep [`colab_fock_gamma_sweep_geodesic_aniso_gaussian_fockreg_tinystories.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_gamma_sweep_geodesic_aniso_gaussian_fockreg_tinystories.ipynb) | on the card (the notebook writes to Drive) | [card](https://huggingface.co/dimitarpg13/semsimula-fock-parflm-anisogaussian-vtheta) | [γ note §11](companion_notes/Determining_optimal_gamma_for_Fock-PARFLM.md#n-fockgaussaniso) |
| <a name="fockg1"></a>**Fock-G1** | First-order (gradient-flow) ablation of Fock-Gauss-Aniso: same architecture, data and γ; PPL 8.95 against 9.04, one seed — Book: §21.7 (`ssec:fock-multixi-results`) | completed (2026-08-16) | [`colab_fock_g1_aniso_gaussian_fockreg_tinystories.ipynb`](notebooks/conservative_arch/first_order_ablation/colab_fock_g1_aniso_gaussian_fockreg_tinystories.ipynb) | on the card (`fock_g1_vs_second_order_report.json`, `training_log.jsonl`) | [card](https://huggingface.co/dimitarpg13/semsimula-fock-parflm-anisogaussian-vtheta-fock-g1) | [first- vs second-order note §6](companion_notes/Implicit_vs_Explicit_Damping_and_the_First_vs_Second_Order_Dynamics_Hypothesis.md#n-fockg1) |
| <a name="fockgaussiso"></a>**Fock-Gauss-Iso** | Isotropic, depth-conditioned multi-context Gaussian V_θ on Fock-PARFLM v2.1; TinyStories, d = 256, leak-free; PPL 16.33, the reference for the anisotropy premium — Book: §23.7.9 (`sssec:ssp-gw-status`) | completed | [`colab_fock_gaussian_vtheta_tinystories.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_gaussian_vtheta_tinystories.ipynb) | on the card | [card](https://huggingface.co/dimitarpg13/semsimula-fock-parflm-depthcond-vtheta) | [Fock-engagement note §4.2](companion_notes/Fock_Mechanism_Engagement_MLP_vs_Gaussian_VTheta.md#n-fockgaussiso) |
| <a name="rd"></a>**RD1–5** | Riemannian diagnostic battery on Multi-ξ SPLM, Fock v2.1 and Fock-Attention checkpoints: metric validity, geodesic compliance (damped and undamped), curvature proxy, energy dissipation, conservativity separator — Book: §28.12 (`subsec:diagnostic-battery`) | completed (June 2026) | [`colab_riemannian_diagnostic.ipynb`](notebooks/conservative_arch/scaleup/colab_riemannian_diagnostic.ipynb) | [damped](notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/) (arms [1](notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/README.md#n-rd-arm1), [2](notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/README.md#n-rd-arm2), [3](notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/README.md#n-rd-arm3), [4](notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/README.md#n-rd-arm4), [5](notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic/README.md#n-rd-arm5)), [undamped](notebooks/conservative_arch/scaleup/results/semsimula_riemannian_diagnostic_undamped/) | evaluation only | [Riemannian note §3.5](companion_notes/Exploiting_the_Riemannian_geometry_of_conservative_language_models.md#n-rd); [read again](companion_notes/riemannian/The_Diagnostic_Battery_Read_Again.md) (Arms 2 and 5 rerun) |
| <a name="rdgamma"></a>**RD-γ** | Learned-γ diagnostic: Arm 2 re-run with the effective γ on six checkpoints; the kinetic energy decays far more slowly than the stored damping implies, because the forces' work offsets most of the friction ([the split](companion_notes/layernorm/Earlier_Readings_Reconciled.md)), but magnitude compliance stays negative (R² ≈ −2.5) — Book: §28.12 (`par:learned-gamma-diagnostic`) | completed | [`colab_gamma_diagnostic.ipynb`](notebooks/conservative_arch/scaleup/colab_gamma_diagnostic.ipynb) | [`semsimula_gamma_diagnostic`](notebooks/conservative_arch/scaleup/results/semsimula_gamma_diagnostic/) | evaluation only | [Riemannian note, learned-γ diagnostic](companion_notes/Exploiting_the_Riemannian_geometry_of_conservative_language_models.md#n-rdgamma) |
| <a name="su-iso"></a>**SU-iso** | OpenWebText scale-up pilot, isotropic depth-conditioned Gaussian V_θ, d = 384, L = 16 (tag `e5c_plgate`): 27.23 PPL, apparent (L3 leak); reverse-channel-off ablation `e5a` 125.94 — Book: §24.7 (`subsec:su-payoff`) | retired (L3 leak) | [`colab_fock_depthcond_vtheta_openwebtext.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_depthcond_vtheta_openwebtext.ipynb), [`colab_fock_depthcond_vtheta_openwebtext_ext.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_depthcond_vtheta_openwebtext_ext.ipynb) | [training logs](companion_notes/data/d384_e5c_plgate/) | [card](https://huggingface.co/dimitarpg13/semsimula-fock-parflm-depthcond-vtheta-openwebtext) (leak banner) | [d384 results note §1](companion_notes/Fock-PARFLM_d384_Training_Results_OpenWebText.md#n-su-iso) |
| <a name="su-aniso"></a>**SU-aniso** | OpenWebText anisotropic-Gaussian V_θ with the Fock regulariser: damping sweeps (8 values of γ, 3,000 steps), leak-free; γ* = 0.10 at d = 384 (184.11), 0.05 at d = 768 (326.97) and d = 1024 (244.23). The d = 384 full run reached its best checkpoint, 184.11, at step 10,000 and stalled at step 17,100 of 100,000 (card) — Book: §24.9 (`subsec:su-damping`) | completed | [d384](notebooks/conservative_arch/scaleup/colab_fock_gamma_sweep_geodesic_aniso_gaussian_fockreg_d384.ipynb), [d768](notebooks/conservative_arch/scaleup/colab_fock_gamma_sweep_geodesic_aniso_gaussian_fockreg_d768.ipynb), [d1024](notebooks/conservative_arch/scaleup/colab_fock_gamma_sweep_geodesic_aniso_gaussian_fockreg_d1024.ipynb) sweeps; full run [`colab_fock_aniso_gaussian_fockreg_openwebtext.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_aniso_gaussian_fockreg_openwebtext.ipynb) | on the cards | [d384](https://huggingface.co/dimitarpg13/semsimula-fock-parflm-anisogaussian-vtheta-owt-d384-gammasweep), [d768](https://huggingface.co/dimitarpg13/semsimula-fock-parflm-anisogaussian-vtheta-owt-d768-gammasweep), [d1024](https://huggingface.co/dimitarpg13/semsimula-fock-parflm-anisogaussian-vtheta-owt-d1024-gammasweep), [d384 full run](https://huggingface.co/dimitarpg13/semsimula-fock-parflm-anisogaussian-vtheta-owt-d384-verlet-instability) | [γ note §12–14](companion_notes/Determining_optimal_gamma_for_Fock-PARFLM.md#n-su-aniso) |
| <a name="scaf-stiff"></a>**SCAF-stiff** | SCAF `StiffnessProbe` envelope audit: the off-diagonal σ_max(B_k)² is unbounded and pushes ω·Δt past the Verlet ceiling of 2; motivates CfC/BAOAB — Book: Table 42 (`tab:su-envelope`) | completed (L = 8 bracket; L = 16 not started) | [`scaf_checkpoint_analysis_stiffness_probe.ipynb`](notebooks/conservative_arch/scaleup/debug/scaf_checkpoint_analysis_stiffness_probe.ipynb) (Phase 7), [`scaf_checkpoint_analysis.ipynb`](notebooks/conservative_arch/scaleup/debug/scaf_checkpoint_analysis.ipynb) (7b/7c); probe code in the separate `semsimula-scaf` repository | [L = 8 bracket](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc/) | evaluation only | [CfC/BAOAB note §28, §31](companion_notes/training_instabilities/CfC_BAOAB_Propagator_and_the_Cascade.md#n-scaf-stiff) |

---

## The CfC/BAOAB depth ladder on OpenWebText (book §D.10)

<a name="ladder"></a>The models of the book's CfC/BAOAB programme: d = 384,
532,480,000 training tokens per arm (32,500 steps of 32 × 512), the
CfC/BAOAB integrator, a joint V_θ bank. **Gen 2** arms were trained with
detached V_φ and ξ sources, **Gen 3** arms with live source gradients and
the same forward pass. Registered and scored in the protocol, §5.

- **Book:** Table 100 (`tab:expidx-ladder`) lists the arms; they are
  discussed from §27 on.
- **Notebook (every CfC/BAOAB arm):**
  [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb);
  the GPT-2 references use
  [`colab_matched_gpt2_baseline_openwebtext.ipynb`](notebooks/conservative_arch/scaleup/colab_matched_gpt2_baseline_openwebtext.ipynb). The full Cell 0
  of each published arm is printed on its Hugging Face card.
- **Settled PPL** is the mean of the last three evaluations.
- **SR2, PMX** and the first- versus second-order twins are in the next
  section ([SR2](#sr2), [PMX](#pmx)).

### Gen 3: live source gradients

| Arm | What it is: Cell 0 against its base | Settled PPL | Run folder and training log | Checkpoint | Scored in |
|---|---|---:|---|---|---|
| <a name="f3-1"></a>**F3.1** | **Conservative-only**, no Fock mechanism (`LADDER_MECHANISM = 'none'`, `REVERSE_CHANNEL = False`), with live V_φ and ξ source gradients (`VPHI_GRAD_PATH = XI_GRAD_PATH = 'live'`); the base of SR2, PM1, PMX and XRB-F | 57.76 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_idt4_lr0p0012_norc_vplive_xilive_noattn_32500_result.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc) | [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="vf0"></a>**VF0** | F3.1 trained **without the pair force** (`PAIR_POTENTIAL = 'none'`; tag `…norc_nophi…`): the split step's corner of the two-by-two with SR2 and SR2-NP | 61.06 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…norc_nophi…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_F3.1-NP_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-nophi) | [protocol and result](companion_notes/depth_ladder/VF0_F31_Without_Pair_Force.md) |
| <a name="g2-ladder"></a>**G2** | F3.1 with the **Fock mechanism** on (register path, `REVERSE_CHANNEL = True`), no exchange field | 53.12 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_arm_none_live_grads_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none) | [protocol](companion_notes/depth_ladder/Abstract_Gating_Runs.md) |
| <a name="l4-live"></a>**L = 4 live** | G2 at **depth 4** (`LADDER_L = 4`, Δt = 2, T = 8) | 50.10 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_vplive_xilive_L4probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt2_lr0p0012_noattn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_vplive_xilive_L4probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt2_lr0p0012_noattn/L4_idt2_lr0p0012_vplive_xilive_noattn_32500_result.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l4-none) | [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="g3-ladder"></a>**G3** | G2 plus the conservative **exchange field** (`LADDER_MECHANISM = 'attention_potential'`, `RELAX_GRAD_PATH = 'live'`): everything live | 54.21 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_rglive_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_rglive_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/L2_arm_attnpot_live_grads_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-attention-potential) | [protocol](companion_notes/depth_ladder/Abstract_Gating_Runs.md) |
| <a name="g3p"></a>**G3′** | G3 with **hardened routing**: QK-normalised exchange-field routing (`RELAX_ATTN_QK_NORM = True`) and its own clip group (`RELAX_FIELD_CLIP = 0.3`) | 52.90 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_rglive_vplive_xilive_rfqk_rfclip0p3_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_rglive_vplive_xilive_rfqk_rfclip0p3_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/L2_arm_attnpot_rfqk_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-attention-potential-rfqk) | [protocol](companion_notes/depth_ladder/Abstract_Gating_Runs.md) |
| <a name="xrb-f"></a>**XRB-F** | F3.1 plus G3′'s exchange field, **no register read** (`REVERSE_CHANNEL = False`) | 54.27 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_rglive_vplive_xilive_rfqk_rfclip0p3_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_rglive_vplive_xilive_rfqk_rfclip0p3_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/L2_attnpot_norc_F3.1prim_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-attention-potential-rfqk-norc) | [protocol](companion_notes/depth_ladder/Exchange_Field_Routes_XR.md) |
| <a name="pm1"></a>**PM1** | F3.1 plus 64 **Poisson-mode registers** with explicit wells (`POISSON_MODES = 64`, own clip group at 0.3); probe to 8,000 steps, then resumed to 32,500 | 55.17 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm64_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/), [log 1](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm64_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2probe_arm_none_pm64_clip0.3_8000steps_output.txt), [log 2](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm64_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_arm_none_pm64_clip0.3_32500steps_output.txt) | not published | [protocol](companion_notes/depth_ladder/Poisson_Mode_Wells_PM1_PMX.md) |

### Gen 2: detached sources

| Arm | What it is: Cell 0 against its base | Settled PPL | Run folder and training log | Checkpoint | Scored in |
|---|---|---:|---|---|---|
| <a name="gen2-attention"></a>**attention (Gen 2)** | Non-conservative **exchange field** (`LADDER_MECHANISM = 'attention'`), detached sources | 63.51 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attn/L2_idt4_lr0p0012_attn_altE_fromscratch_32500_result.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-l2-attention) | [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="gen2-none"></a>**no-exchange (Gen 2)** | **Fock mechanism** on, no exchange field (`LADDER_MECHANISM = 'none'`), detached sources | 66.98 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_idt4_lr0p0012_noattn_altE_fromscratch_32500_result.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-l2-none) | [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="gen2-attnpot"></a>**attention_potential (Gen 2)** | Conservative **exchange field** (`LADDER_MECHANISM = 'attention_potential'`), detached sources | 80.90 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/L2_idt4_lr0p0012_attnpot_altE_fromscratch_32500_result.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-l2-attention-potential) | [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="gen2-none-norc"></a>**conservative-only (Gen 2)** | No-exchange without the reverse channel (`REVERSE_CHANNEL = False`), detached sources | 87.93 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_idt4_lr0p0012_norc_noattn_altE_fromscratch_32500_result.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-l2-none-norc) | [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="gen2-none-l4"></a>**no-exchange L = 4 (Gen 2)** | No-exchange at depth 4 (`LADDER_L = 4`, Δt = 2), detached sources (run 4) | 71.75 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L4probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt2_lr0p0012_noattn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L4probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt2_lr0p0012_noattn/L4_idt2_lr0p0012_noattn_altE_fromscratch_32500_result.txt) | not published | [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="gen2-none-l1"></a>**no-exchange L = 1 (Gen 2)** | No-exchange at depth 1 (`LADDER_L = 1`, Δt = 8), detached sources (run 7) | 87.09 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L1probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt8_lr0p0012_noattn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L1probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt8_lr0p0012_noattn/L1_idt8_lr0p0012_noattn_altE_fromscratch_32500_result.txt) | not published | [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="gen2-attnpot-rglive"></a>**attention_potential, live field (probe)** | The gradient-path probe: attention_potential with a live exchange-field gradient only (`RELAX_GRAD_PATH = 'live'`), extended from 3,000 to 32,500 steps | 61.11 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_rglive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/), [log 1](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_rglive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/L2_idt4_lr0p0012_attnpot_rglive_probe3000_result.txt), [log 2](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_rglive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/L2_attnpot_live_grad_exchange_field_32500steps.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-l2-attention-potential-rglive) | [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |

### Matched GPT-2 references

| Arm | What it is: Cell 0 against its base | Settled PPL | Run folder and training log | Checkpoint | Scored in |
|---|---|---:|---|---|---|
| <a name="gpt2-matched"></a>**matched GPT-2** | The **reference**: d = 384, L = 8, 33.7M parameters, cosine schedule (peak 6e-4), batch 32 × 512, 32,500 steps | 49.81 | [folder](notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8/), [log](notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8/matched_batch32_32500_result.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-l2-gpt2-matched) | [protocol](companion_notes/depth_ladder/Matched_GPT2_Baselines.md) |
| <a name="w1"></a>**W1** | The same GPT-2 on the ladder's WSD schedule (`LR_SCHEDULE = 'wsd'`), peak 6e-4 | 48.82 | [folder](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd/), [log](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd/gpt2_matched_baseline_wsd_schedule_output.txt) | not published | [protocol](companion_notes/depth_ladder/Matched_GPT2_Baselines.md) |
| <a name="w2"></a>**W2** | W1 at the ladder's peak learning rate (`LR = 1.2e-3`) | 48.37 | [folder](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd_lr0p0012/), [log](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd_lr0p0012/W2_matched_gpt2_wsd_lr1.2e-3_32500steps_training_output.txt) | not published | [protocol](companion_notes/depth_ladder/Matched_GPT2_Baselines.md) |
| <a name="ff14"></a>**FF14** | W2 with **feed-forward width 5,376** (14 times the width, instead of 4) and **untied embeddings** at width 384 (`D_FF = 5376`, `TIE_EMBEDDINGS = False`; tag `_d384_L8_h6_untied_ff5376_wsd_lr0p0012`); 76,614,144 parameters, matched to SR2-NP-L8 in width, depth, embeddings, total and body; 8.9% below W2; SR2-NP-L8 is 1.118 times it (CP16 misses), though 7 to 10% below it before the learning-rate decay: decay gain 0.381 nats against SR2-NP-L8's 0.184 | 44.07 | [folder](notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8_h6_untied_ff5376_wsd_lr0p0012/), [log](notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8_h6_untied_ff5376_wsd_lr0p0012/matched_gpt_ff5376_0.5B_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-gpt2-matched-ff14) | [setup and result](companion_notes/depth_ladder/FF14_Parameter_Matched_GPT2.md) |
| <a name="g2b"></a>**G2B** | W2 for **2.13B tokens** (`TOTAL_STEPS = 130_000`) | 42.69 | [folder](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd_lr0p0012_st130000/), [log](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd_lr0p0012_st130000/matched_gpt2_LR=1.2e-03_130000steps_training_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-gpt2-matched-2b) | [protocol](companion_notes/depth_ladder/Matched_GPT2_Baselines.md) |
| <a name="ff14-2b"></a>**FF14-2B** | [FF14](#ff14) for **2.13B tokens** (`TOTAL_STEPS = 130_000`; the ladder's 2B pool read in place; tag `_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st130000`), with full checkpoints at steps 21,125, 40,000, 59,500, 82,500, 84,500 and 130,000 for the decay branches and FF14-4B; one A100 80 GB, 15.6 h; [SR2-NP-L8-2B](#sr2-np-l8-2b) is 1.045 times it (GN1 hits; PA1, CP14 and CP15 miss), though 16% below it at the end of the peak learning rate: decay gain 0.428 nats against SR2-NP-L8-2B's 0.209 | 37.22 | [folder](notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st130000/), [log](notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st130000/matched_gpt_ff5376_2B_OWT_130000steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-gpt2-matched-ff14-2b) | [plan, §4.3](companion_notes/depth_ladder/Conservative_Parity_at_2B_Plan.md) |
| <a name="ff14-4b"></a>**FF14-4B** | [FF14-2B](#ff14-2b) continued from its full checkpoint at step 82,500 to **4.26B tokens** (`TOTAL_STEPS = 260_000`: peak rate to step 169,000, decay to 260,000; the 4B pool from step 82,500, `MAX_TRAIN_TOKENS = 4_000_000_000`; tag `_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st260000_pool4000M`), as [SR2-NP-L8-4B](#sr2-np-l8-4b) continued its trunk; full checkpoints at steps 169,000 and 260,000; one A100 80 GB, 21.2 h; SR2-NP-L8-4B is 1.048 times it (GN2 and PA2 miss: the ratio holds from 2.13B), though 17% below it at the end of the peak learning rate: decay gain 0.445 nats against SR2-NP-L8-4B's 0.210 | 35.41 | [folder](notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st260000_pool4000M/), [log](notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st260000_pool4000M/matched_gpt_ff5376_4B_OWT_pool4000M_260000steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-gpt2-matched-ff14-4b) | [plan, §4.3](companion_notes/depth_ladder/Conservative_Parity_at_2B_Plan.md) |
| <a name="ff14-vs"></a>**FF14-VS** | [FF14](#ff14) trained **from the first step at step counts drawn from 8, 12 and 16** at every optimizer step, evaluated at 8 (`VARIABLE_STEP_COUNTS = (8, 12, 16)`: the eight blocks walked in N steps of length 8/N, each branch of a block scaled by the length; settings `scaleup/run_settings/ff14_vs.py`; tag `_d384_L8_h6_untied_ff5376_wsd_lr0p0012_vs8-12-16`); 76,614,144 parameters, FF14's evaluation windows, the step counts the conservative arms draw; the transformer partner of [SR2-NP-L8-2B-VS](#sr2-np-l8-2b-vs): does a transformer trained at several step counts refine over the whole stack, and at what cost at eight steps? read against FF14's 44.07; FF14 as trained is 2.12 nats off at 12 steps and 2.73 at 16; calls TV1 to TV3 confirmed 2026-12-31, TV4 (the penalty at 32 steps) on 2027-01-01 | — (running since 2027-01-01) | — | — | [design and calls](companion_notes/depth_ladder/Variable_Step_Transformer_Contrast.md) |
| <a name="ff14-2b-vs"></a>**FF14-2B-VS** | [FF14-2B](#ff14-2b) with the change of [FF14-VS](#ff14-vs), for **2.13B tokens** (settings `scaleup/run_settings/ff14_2b_vs.py`; tag `_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st130000_vs8-12-16`); the like-for-like partner of [SR2-NP-L8-2B-VS](#sr2-np-l8-2b-vs): the same pool, steps, schedule and sequence of drawn step counts, on FF14-2B's batches; read against FF14-2B's 37.22; its calls are set after FF14-VS is read | — (set up, not run) | — | — | [design, §9](companion_notes/depth_ladder/Variable_Step_Transformer_Contrast.md#n-ff14-2b-vs) |

---

## Geometry, settling, balance and register diagnostics on the CfC/BAOAB ladder (book §D.10)

<a name="ladder-diagnostics"></a>The CG, SR, CB and DP codes of the book's Appendix D, plus VTP (CPU readings of SR2's well bank, not in the book), DGN (the decay gain against AdamW's gradient noise, not yet in the book), and HC and SI (the hallucination capture probe and the semantic-structure geometry of the hallucination plan, not yet in the book). The CG codes are
cells of the ladder notebook run on trained arms; their outputs sit in
each arm's results folder (see [the ladder](#ladder)). SR2 and SR3 ran as
[SR2](#sr2) and [SR3-crit](#sr3-crit).

| Code | What it is | Status | Notebook, cell or script | Results | Checkpoint | Written up in |
|---|---|---|---|---|---|---|
| <a name="cg1"></a>**CG1** | One-step replay: how far each layer step deflects from the damped V_θ geodesic step, with arms that switch off V_φ, LayerNorm and the reverse channel (note label E1) — Book: Table 60 (`tab:cg1-arms`) | done (2026-09-25; re-run on later arms) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 6b-9 | `Cell-6b-9_*_output.txt` in each arm's folder, e.g. [F3.1](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/); the first run's output is not in the repository | evaluation only | [geodesic note §4](companion_notes/Geodesic_Experiments_with_CfC_BAOAB.md#n-cg1) |
| <a name="cg2"></a>**CG2** | Refinement at fixed integration time T: is the layer stack a flow or a sequence of maps? (Gates 0–3, defined in [`Refinement_Experiments_and_Variable_Step_Training.md`, §2](companion_notes/Refinement_Experiments_and_Variable_Step_Training.md#n-gates): Gate 0 reproduces the trained walk, Gate 1 zeroes the velocity between steps, Gate 2 adds steps at the trained Δt, Gate 3 takes more, smaller steps over the same T; the note's decomposed refinement E2 was designed but not run) — Book: Remark 67 (`rem:refinement-invariance`) | done (Gate 3, 2026-09-24 on; re-run on later arms) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 6b-7 | `Cell-6b-7_flow_or_maps*_output.txt` in each arm's folder, e.g. [F3.1](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) | evaluation only | [flow-or-maps note §8](companion_notes/Composing_Single_Layer_Inferences_Flow_or_Maps.md#n-cg2-gate3); design [geodesic note §5](companion_notes/Geodesic_Experiments_with_CfC_BAOAB.md#n-cg2) |
| <a name="cg3"></a>**CG3** | Is the trajectory more forecastable than the matched GPT-2's? Three metrics (note label E3) — Book: Proposition 115 (`prop:cg-sphere`) | done (null at L = 2; scored on L = 4 live, 2026-10-03) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 6b-10 | [F3.1](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/Cell-6b-10_forecastable_trajectory_output.txt), [L = 4 live](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_vplive_xilive_L4probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt2_lr0p0012_noattn/Cell-6b-10_forecastable_trajectory_output.txt) | evaluation only | [geodesic note §6](companion_notes/Geodesic_Experiments_with_CfC_BAOAB.md#n-cg3); [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="cg4"></a>**CG4** | LayerNorm acts as a position-only constraint, not a perturbation (note label E4), read from CG1's LayerNorm-off arm — Book: Proposition 113 (`prop:cg-ln-velocity`) | analysis | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 6b-9 (LayerNorm-off arm) | in the Cell 6b-9 outputs | evaluation only | [geodesic note §7](companion_notes/Geodesic_Experiments_with_CfC_BAOAB.md#n-cg4) |
| <a name="cg5"></a>**CG5** | Reverse-channel slider: scale the reverse channel by λ from 1 to 0 and trade perplexity for geodesicity (note label E5) — Book: Figure 71 (`fig:e5-slider`) | done (2026-09-25, re-run 09-27: 69.5 → 271.8 PPL, no knee) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 6b-11 | no Cell 6b-11 log in the repository; figure [slider](companion_notes/figures/geodesic_cfc/gcfc_e5_slider_measured.png) | evaluation only | [geodesic note §11](companion_notes/Geodesic_Experiments_with_CfC_BAOAB.md#n-cg5) |
| <a name="cg6"></a>**CG6** | Per-token forcing: is the non-conservative deflection sparse? Uniform on every arm (note label F1) — Book: §28.14 (`par:forcing-is-uniform`) | done (2026-09-26/27) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 6b-12 | [Gen 2 conservative-only](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/F1_6b12_per_token_deflection.txt); `Cell-6b-12_sparse_forcing_output.txt` in later arms' folders | evaluation only | [forced-Lagrangian note §3.1](companion_notes/Forced_Lagrangian_Reformulation.md#n-cg6) |
| <a name="cg7"></a>**CG7** | ω·Δt at the end of training on fixed tokens, compared across arms (note label D2) — Book: Proposition 119 (`prop:cfp-no-wall`) | done (scored 2026-09-29; run on later arms) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 6b-13 | [Gen 2 L = 2](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/D2_6b13_omega_dt_endpoint.txt); `Cell-6b-13_*_output.txt` in later arms' folders | evaluation only | [diagnostic note §18.3](companion_notes/training_instabilities/Diagnostic_Programme_in_CfC_BAOAB_Integrator.md#n-cg7); [protocol](companion_notes/depth_ladder/Ladder_Early_Arms_Results.md) |
| <a name="cg8"></a>**CG8** | Does the geometry predict the model's own next-token errors beyond its confidence? — Book: §39.2 (`subsec:geom-energy-signal`) | done (scored 2026-12-04) on SR2-NP-L8 and L8-PMX-K16-NP: no energy or geometry signal adds 0.01 to the entropy (CG8a–CG8d hit), for next-token errors read per particle at the trained step; sensitivity checks 2026-12-07 (descriptive): a gain of 0.005 would have shown, and GPT-2 small's reading adds 0.059, so the event leaves room; hallucination untested; the registered Cell 6b-14 arms were never run | [`cg8_geometry_errors.py`](notebooks/conservative_arch/scaleup/debug/cg8_geometry_errors.py), [`cg8_sensitivity.py`](notebooks/conservative_arch/scaleup/debug/cg8_sensitivity.py) (CPU) | [scores](notebooks/conservative_arch/scaleup/results/cg8/cg8_scores.json), [readings alone](notebooks/conservative_arch/scaleup/results/cg8/cg8_describe.json), [sensitivity](notebooks/conservative_arch/scaleup/results/cg8/sensitivity/cg8_headroom.json) | evaluation only (SR2-NP-L8, L8-PMX-K16-NP) | [protocol §5.12](companion_notes/depth_ladder/Side_Probes_CG8_DP_F0_RF_MT_BF.md); [energy-signal note §7](companion_notes/capabilities/Energy_Signal_and_Model_Errors.md#n-cg8-result); [sensitivity checks](companion_notes/capabilities/Energy_Signal_Sensitivity_Checks.md) |
| <a name="sr1"></a>**SR1** | Palindromic step order, the friction split around the kick (A·O½·B·O½·A); F3.1 base — Book: Table 102 (`tab:expidx-sr`) | planned | ladder notebook (to be added) | — | — | [protocol §5.9](companion_notes/depth_ladder/SR_Series_Settling_and_Refinement.md) |
| <a name="sr4"></a>**SR4** | Variable-step training: (a) N ~ U{2, 3, 4} at fixed T (refinement axis), (b) N ~ U{2, 3} at Δt = 4 (extension axis) — Book: Table 102 (`tab:expidx-sr`) | planned | ladder notebook (to be added) | — | — | [protocol §5.9](companion_notes/depth_ladder/SR_Series_Settling_and_Refinement.md) |
| <a name="sr5"></a>**SR5** | Thermal training: an O-step thermostat in training only, `LANGEVIN_T` ∈ {0.00025, 0.0022}; annealed variant only if SR4(b) passes — Book: Table 102 (`tab:expidx-sr`) | planned (temperatures calibrated 2026-10-03) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 0 `LANGEVIN_T`; [`calibrate_langevin_T.py`](notebooks/conservative_arch/scaleup/debug/calibrate_langevin_T.py) | [calibration](notebooks/conservative_arch/scaleup/debug/calibrate_langevin_T_output.txt) | — | [protocol §5.9](companion_notes/depth_ladder/SR_Series_Settling_and_Refinement.md) |
| <a name="cb1"></a>**CB1** | Register path ramped in late: `REVERSE_CHANNEL_WARMUP_STEPS = 20000` (tag `rcw20000`) instead of 4,000 — Book: Table 103 (`tab:expidx-cb`) | planned (switch verified) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 0; [`verify_cb_switches.py`](notebooks/conservative_arch/scaleup/debug/verify_cb_switches.py) | — | — | [protocol §5.11](companion_notes/depth_ladder/Abstract_Gating_Runs.md) |
| <a name="cb2"></a>**CB2** | Per-token cap on the register increment at ρ times the conservative step: `FOCK_BUDGET` = 1.0 (CB2a) or 0.3 (CB2b) — Book: Table 103 (`tab:expidx-cb`) | planned (switch verified) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 0; [`verify_cb_switches.py`](notebooks/conservative_arch/scaleup/debug/verify_cb_switches.py) | — | — | [protocol §5.11](companion_notes/depth_ladder/Abstract_Gating_Runs.md) |
| <a name="cb3"></a>**CB3** | Learned per-token gate on the register increment, L1-penalised: `FOCK_GATE_L1 = 0.02` (tag `fg0p02`) — Book: Table 103 (`tab:expidx-cb`) | planned (switch verified) | [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb), Cell 0; [`verify_cb_switches.py`](notebooks/conservative_arch/scaleup/debug/verify_cb_switches.py) | — | — | [protocol §5.11](companion_notes/depth_ladder/Abstract_Gating_Runs.md) |
| <a name="hc"></a>**HC** | Do the Gen 3 models hallucinate in a form that can be caught? What they write into slots their context determines (480 synthetic prompts, entity-like induction targets in natural text): the stated value, another stated value, an invented value, or no value — Book: §39.2 (`par:geom-hallucination-structures`) | done (2026-12-07, feasibility, no calls): SR2-NP-L8 143 faithful against 71 hallucinated of 480 prompts, L8-PMX-K16-NP 128 against 93, FF14 137 against 151; natural text: right about half the time at entity-like induction targets, 75 to 82 wrong values in 32,768 tokens | [`hallucination_capture.py`](notebooks/conservative_arch/scaleup/debug/hallucination_capture.py) (CPU) | [report](notebooks/conservative_arch/scaleup/results/hallucination_capture/capture_report.json) | evaluation only (SR2-NP-L8, L8-PMX-K16-NP, FF14) | [capture note](companion_notes/capabilities/Capturing_Hallucinations_in_the_Models.md) |
| <a name="si"></a>**SI1–SI6** | Do the particles of one semantic structure (noun chunk, entity, clause, coreference chain) belong together in the state, in how many directions, with what shape, aligned with which of the model's subspaces? Step 0 of the hallucination plan — Book: §39.2 (`par:geom-hallucination-structures`) | done (scored 2026-12-07): SI2, SI3, SI5 hit, SI1, SI4, SI6 miss; distance over all 384 whitened directions barely groups any structure (AUROC 0.46 to 0.58); 4 to 16 learned directions separate them on held-out text (noun chunks 0.85 at layer 7); with parts of speech matched (control, after scoring) 0.74 to 0.76 in 12 to 32 directions; no shape beyond random spans; noun-chunk directions nearer the read-out, coreference directions in the stiff span | [`structure_geometry.py`](notebooks/conservative_arch/scaleup/debug/structure_geometry.py) (CPU) | [SR2-NP-L8](notebooks/conservative_arch/scaleup/results/structure_geometry/sr2-np-l8_structure_scores.json), [L8-PMX-K16-NP](notebooks/conservative_arch/scaleup/results/structure_geometry/l8-pmx-k16-np_structure_scores.json), [FF14](notebooks/conservative_arch/scaleup/results/structure_geometry/ff14_structure_scores.json), control in `*_structure_scores_pos.json` | evaluation only (SR2-NP-L8, L8-PMX-K16-NP, FF14) | [design](companion_notes/capabilities/Semantic_Structure_Identification.md); [results](companion_notes/capabilities/Semantic_Structure_Identification_Results.md) |
| <a name="dp1"></a>**DP1** | Is particle number dynamic? Active fraction of the registers from layer 1 on — Book: Table 104 (`tab:expidx-dp`) | done (2026-10-05): 0.9995–1.000, no number dynamics | [`dp_register_statistics.py`](notebooks/conservative_arch/scaleup/debug/dp_register_statistics.py) (CPU) | [output](notebooks/conservative_arch/scaleup/debug/dp_register_statistics_output.txt), [JSON](notebooks/conservative_arch/scaleup/debug/dp_register_statistics.json) | evaluation only (G2, L = 4 live, G3) | [protocol §5.14](companion_notes/depth_ladder/Side_Probes_CG8_DP_F0_RF_MT_BF.md); [Doi–Peliti note §7](companion_notes/Doi_Peliti_Dynamics_of_Semantic_Particles_and_Registers.md#n-dp) |
| <a name="dp2"></a>**DP2** | Do registers share content? Near-duplicate pairs (cosine > 0.9) among active registers — Book: Table 104 (`tab:expidx-dp`) | done: at most 1.3%, distinct slots | [`dp_register_statistics.py`](notebooks/conservative_arch/scaleup/debug/dp_register_statistics.py) | [output](notebooks/conservative_arch/scaleup/debug/dp_register_statistics_output.txt) | evaluation only | [protocol §5.14](companion_notes/depth_ladder/Side_Probes_CG8_DP_F0_RF_MT_BF.md) |
| <a name="dp3"></a>**DP3** | Does salience act as intensity? Spearman correlation of salience with the register's own leave-one-out force — Book: Table 104 (`tab:expidx-dp`) | done: −0.41 to 0.0, retention not intensity | [`dp_register_statistics.py`](notebooks/conservative_arch/scaleup/debug/dp_register_statistics.py) | [output](notebooks/conservative_arch/scaleup/debug/dp_register_statistics_output.txt) | evaluation only | [protocol §5.14](companion_notes/depth_ladder/Side_Probes_CG8_DP_F0_RF_MT_BF.md) |
| <a name="vtp"></a>**VTP** | What SR2's V_θ precision takes from the context, and whether the wells can share one core: fixed, shared and truncated replacements for the wells' rank-4 factors B_k and diagonal precisions a_k, a shared-subspace oracle, and a fitted shared-subspace head, all on SR2's best checkpoint without retraining; not in the book | done (2026-11-13/14): B_k carries the context and the wells' orientations differ per token at layer 0 (one shared B +1,021%, fitted head at s = 8 +731%); a_k is nearly context-free (+1.2%); no shared-core twin; twins PA and PB proposed, not run | [`vtheta_precision_ablation.py`](notebooks/conservative_arch/scaleup/debug/vtheta_precision_ablation.py), [`vtheta_projection_svd.py`](notebooks/conservative_arch/scaleup/debug/vtheta_projection_svd.py), [`vtheta_shared_subspace_fit.py`](notebooks/conservative_arch/scaleup/debug/vtheta_shared_subspace_fit.py) (CPU) | [precision_ablation/](notebooks/conservative_arch/scaleup/results/precision_ablation/) (five outputs) | evaluation only (SR2) | [protocol, setup](companion_notes/depth_ladder/Well_Screen_and_Precision.md); [protocol, result](companion_notes/depth_ladder/Well_Screen_and_Precision.md); [well-count note §8](companion_notes/Minimum_Well_Count_for_Conservative_Models.md#n-shared-core) |
| <a name="dgn"></a>**DGN** | Does the decay gain follow the gradient noise the optimizer carries at the peak rate? AdamW's second moment summed over every coordinate, eta/4 times the sum of sqrt(v), against the measured decay gain, and by parameter block between SR2-L1 and SR2; eleven checkpoints, no training; not yet in the book | done (2026-11-15): at the peak rate just before the decay, measured over predicted is 0.72 (SR2-L1), 0.73 (SR2-2B) and 0.74 (GPT-2 2B) for gains from 0.142 to 0.368; L = 2 adds noise only in the parameters both layers share (bank ×1.5 to ×2.2, ξ routing ×3.5, embeddings ×1.00) | [`adam_noise_decay_gain.py`](notebooks/conservative_arch/scaleup/debug/adam_noise_decay_gain.py) (CPU) | [decay_noise/](notebooks/conservative_arch/scaleup/results/decay_noise/) | evaluation only (SR2-L1, SR2, SR2-2B, GPT-2 2B) | [protocol](companion_notes/depth_ladder/SR2_L1_and_Decay_Noise.md) |
| <a name="dsm"></a>**DSM1–DSM6** | Does the depth trajectory follow a smooth flow? SR2-NP-L8 against the parameter-matched GPT-2 FF14, measured the same way: the cosine of successive displacements, each trained step's distance from its own flow, the change of the layer map from one layer to the next, and whole-stack refinement (both GPT-2 walks; SR2-NP-L8 as trained and per-layer flow); GPT-2 small as a reference without calls; [FF14-2B](#ff14-2b) read the same way without calls on 2026-12-31 (note §6.7: 1.73, 3.12 and 3.97 nats at 12, 16 and 24 steps, against 0.44, 0.97 and 2.60 for [SR2-NP-L8-2B](#sr2-np-l8-2b)) — Book: §2.2 (`subsec:td-depth-time`), §9.9 (`ssec:settling-refinement`) | done (2026-12-01): DSM1–DSM4 and DSM6 hit, DSM5 missed (SR2-NP-L8's per-layer flow settles at 0.200 nats, called at most 0.15) | [`depth_smoothness.py`](notebooks/conservative_arch/scaleup/debug/depth_smoothness.py) (CPU, FF14 and GPT-2 small), [`template_depth_test.py`](notebooks/conservative_arch/scaleup/debug/template_depth_test.py) `flowonly=1 mapchange=1`, [`refinement_flow_confirmation.py`](notebooks/conservative_arch/scaleup/debug/refinement_flow_confirmation.py) kind `owt` (SR2-NP-L8) | [results](notebooks/conservative_arch/scaleup/results/depth_smoothness/) | best checkpoints of [SR2-NP-L8](#sr2-np-l8) and [FF14](#ff14) | [note](companion_notes/transformer/Depth_Smoothness_GPT2_vs_Conservative.md) |
| <a name="lt"></a>**LT1–LT5** | Is the transformer's jagged depth path a turbulent one? Sensitive dependence and the many-body part of each layer step, SR2-NP-L8 against FF14 measured the same way: the growth of a small random perturbation of the normalized states from each layer to each later one (central differences, float64), and the share of a layer's update that responds to the other tokens' states; GPT-2 small as a reference without calls — Book: Introduction (`par:intro-landscape-kicks`) | done (2026-12-13): LT2 and LT5 hit, LT1, LT3 and LT4 missed; a perturbation at layer 0 shrinks through both stacks (FF14 to 0.270, SR2-NP-L8 to 0.698, GPT-2 small to 0.157), so no sensitive dependence; started at FF14's layer 2 it grows by 1.94 over six blocks; many-body share 0.54 (FF14) against 0.18 (SR2-NP-L8) | [`flow_sensitivity.py`](notebooks/conservative_arch/scaleup/debug/flow_sensitivity.py) (CPU) | [results](notebooks/conservative_arch/scaleup/results/flow_sensitivity/) | best checkpoints of [SR2-NP-L8](#sr2-np-l8) and [FF14](#ff14) | [note](companion_notes/transformer/Laminar_or_Turbulent_The_Flow_Analogy.md) |
| <a name="v0-class"></a>**V1–V6** | Does a trained Gen 3 model compute through a summary of fixed size, as a v0 simulator would (ceiling: a finite automaton), or read its history as attention does? From the trained weights, models that are v0 by construction: the v0 twin (the context channels without their content term, an exact recursion of fixed size) and windowed reads (the content term for the last W positions only), against the model as trained, by position band; and a copy test of retrieval by content (text, then n random tokens, then the same n tokens; n from 32 to 192) with the matched GPT-2 — Book: §11.3 (`par:v0-class-test`) | done (scored 2026-12-15): V1, V3, V4 and V6 hit, V2 and V5 missed (a window of 64 costs 1.46 to 1.47 times as much at positions 256–511 as at 128–255, called at least 2); the twin costs 1.1 to 1.4 nats (SR2-NP-L8) and 3.9 to 4.4 (SR2-NP-L8-2B); a window of 256 still costs 0.028 and 0.037 at positions 256–511; both models copy at every n up to 192, a window of 64 only at n of 32 and 64, a window of 16 never; second copy at 5.2 to 5.8 nats (SR2-NP-L8; GPT-2 W2 1.8 to 2.1) and 2.6 to 3.2 (SR2-NP-L8-2B; GPT-2 G2B 2.1 to 3.3). Reach probe (2026-12-18, for T3): each channel's decay is below 1 and its content term is bounded, so its read has a finite reach as inputs grow; at float32 the longest channel reaches about 10,400 positions per layer step (SR2-NP-L8) and 16,500 (SR2-NP-L8-2B) | [`v0_class_test.py`](notebooks/conservative_arch/scaleup/debug/v0_class_test.py), [`reach_probe.py`](notebooks/conservative_arch/scaleup/debug/reach_probe.py) (CPU) | [results](notebooks/conservative_arch/scaleup/results/v0_class/) | best checkpoints of [SR2-NP-L8](#sr2-np-l8) and [SR2-NP-L8-2B](#sr2-np-l8-2b), with [GPT-2 W2](#w2) and [GPT-2 G2B](#g2b) | [note](companion_notes/expressivity/The_v0_Class_Test.md); [plan](companion_notes/expressivity/History_Reads_and_the_v0_Class_Investigation_Plan.md); [T3: upper bounds](companion_notes/expressivity/Upper_Bounds_for_History_Reads.md) |

---

## Semantic templates read from trained states (book §11.9.7)

<a name="templates"></a>The template programme's tests on frozen trained models, run on the CPU from 2026-11-25 to 2026-11-29, and the particle store's first training run (2026-11-01). The programme's status, with every test and its standing, is [Template_Programme_Status_and_Plan.md](companion_notes/semantic_templates/Template_Programme_Status_and_Plan.md); the terms are defined in [the folder's README](companion_notes/semantic_templates/README.md). The items and their scores are the dataset `semsimula-template-battery` in the semantic-templates collection on Hugging Face. Outputs are in [results/template_matcher/](notebooks/conservative_arch/scaleup/results/template_matcher/). Calls were confirmed by the author before each test was scored; one seed per model.

| Code | What it is | Status | Script | Results | Checkpoint | Written up in |
|---|---|---|---|---|---|---|
| <a name="tpl-matcher"></a>**Geometry matcher** | One Gaussian cloud per logical form (modus ponens, modus tollens, the two disjunctive syllogisms) in a subspace of about ten coordinates of a premise's particle vectors; fires at a threshold set for 1% false fires; with the lexical baseline (token identity, no learned vector) — Book: §11.9.7 (`subsubsec:template-first-measurements`) | done (2026-11-25 and 26): known wordings 92 to 97% at 0.3% false fires on SR2-2B, with the connective's position added after the first results (67 to 87% with the coordinates fixed in advance); token identity 0.906 on unseen wordings against the embedding's 0.95 to 0.98 | [`template_geometry_analysis.py`](notebooks/conservative_arch/scaleup/debug/template_geometry_analysis.py), [`template_lexical_baseline.py`](notebooks/conservative_arch/scaleup/debug/template_lexical_baseline.py) (CPU) | [folder](notebooks/conservative_arch/scaleup/results/template_matcher/) | evaluation only ([SR2](#sr2), [SR2-2B](#sr2-2b), best and step 500) | [matcher](companion_notes/semantic_templates/Template_Matcher_From_Geometry.md); [lexical baseline](companion_notes/semantic_templates/Lexical_Baseline.md) |
| <a name="tpl-task-a"></a>**SA1–SA5** | Task A: the logical form read from one vector, the state of the final token "Therefore"; the premise's length as the control — Book: §11.9.7 (`subsubsec:template-first-measurements`) | done (scored 2026-11-27): SA2 and SA3 hit, SA1 and SA5 missed (the firing rule never fires on one vector), SA4 hit vacuously; the right form ranked first 0.57 to 0.62 (embedding 0.20 to 0.22, length 0.41), valid against twin AUROC 0.75 to 0.76 | [`template_summary_state.py`](notebooks/conservative_arch/scaleup/debug/template_summary_state.py) (CPU) | [folder](notebooks/conservative_arch/scaleup/results/template_matcher/) | evaluation only ([SR2-NP](#sr2-np), [G2](#g2-ladder), [L = 4 live](#l4-live)) | [Summary_State_Test.md](companion_notes/semantic_templates/Summary_State_Test.md) |
| <a name="tpl-blogic"></a>**BL1–BL3** | B-logic: one premise string per frame whose form only a context sentence sets (modus ponens, a fallacy twin or a foil); token identity and the embedding tie at 0.5 by construction; the control names both clauses in every context — Book: §11.9.7 (`subsubsec:template-first-measurements`) | done (scored 2026-11-27): gate passed; BL1 and BL2 hit, BL3 missed; control (its own gate CG1 and calls CB1–CB3, not the ladder codes of the same names): gate passed, CB1 and CB2 hit on all three models (foil 0.57 to 0.97, twin 0.69 to 0.84 in both word orders), CB3 missed | [`template_blogic_items.py`](notebooks/conservative_arch/scaleup/debug/template_blogic_items.py), [`template_blogic_control_items.py`](notebooks/conservative_arch/scaleup/debug/template_blogic_control_items.py), [`template_summary_state.py`](notebooks/conservative_arch/scaleup/debug/template_summary_state.py) (CPU) | [folder](notebooks/conservative_arch/scaleup/results/template_matcher/) | evaluation only ([SR2-NP](#sr2-np), [G2](#g2-ladder), [L = 4 live](#l4-live)) | [BLogic_Test.md](companion_notes/semantic_templates/BLogic_Test.md) |
| <a name="tpl-task-b"></a>**TB1–TB5** | Task B: one premise string whose meaning only a context sentence sets, through a word sense ("the bank") or a pronoun's referent ("he") — Book: §11.9.7 (`subsubsec:template-first-measurements`) | done (scored 2026-11-28): gate passed; TB1 hit (GPT-2 0.90, L = 4 live 0.63), TB2 to TB4 missed on all four models, TB5 hit but uninformative: the state at "Therefore" carries who was named, not what the sentence then means | [`template_bcontext_items.py`](notebooks/conservative_arch/scaleup/debug/template_bcontext_items.py), [`template_bcontext_calls.py`](notebooks/conservative_arch/scaleup/debug/template_bcontext_calls.py) (CPU) | [folder](notebooks/conservative_arch/scaleup/results/template_matcher/) | evaluation only ([SR2-NP](#sr2-np), [G2](#g2-ladder), [L = 4 live](#l4-live), [W2](#w2)) | [Task_B_Results.md](companion_notes/semantic_templates/Task_B_Results.md) |
| <a name="tpl-gpt2"></a>**GA1–GA4** | The template tests on the matched GPT-2 [W2](#w2) (eight blocks, width 384, the ladder's schedule and tokens), read through its residual stream — Book: §11.9.7 (`subsubsec:template-first-measurements`) | done (2026-11-27; GA3 2026-11-29): GA1, GA2 and GA4 hit (the right form first 0.653, control twin 0.73 and 0.77), from the third block; GA3 hit as a tie (SR2-NP-L8 0.760 against GPT-2 0.750) | [`template_analogy_test.py`](notebooks/conservative_arch/scaleup/debug/template_analogy_test.py), [`template_summary_state.py`](notebooks/conservative_arch/scaleup/debug/template_summary_state.py) (CPU) | [folder](notebooks/conservative_arch/scaleup/results/template_matcher/gpt2_w2/) | evaluation only ([W2](#w2)) | [GPT2_Template_Battery_Results.md](companion_notes/semantic_templates/GPT2_Template_Battery_Results.md); calls in [Depth_and_Architecture_Battery.md](companion_notes/semantic_templates/Depth_and_Architecture_Battery.md) |
| <a name="tpl-depth"></a>**DL1–DL5** | Depth on a clean recipe: the template tests on [SR2-NP-L8](#sr2-np-l8) against SR2-NP — Book: §11.9.7 (`subsubsec:template-first-measurements`) | done (scored 2026-11-29): DL4 hit, DL1, DL2, DL3 and DL5 missed; the right form first 0.584 against 0.621, control twin averaged 0.760 against 0.769 | [`template_analogy_test.py`](notebooks/conservative_arch/scaleup/debug/template_analogy_test.py), [`template_summary_state.py`](notebooks/conservative_arch/scaleup/debug/template_summary_state.py) (CPU) | [folder](notebooks/conservative_arch/scaleup/results/template_matcher/sr2np_l8/) | evaluation only ([SR2-NP-L8](#sr2-np-l8)) | [SR2_NP_L8_Template_Battery_Results.md](companion_notes/semantic_templates/SR2_NP_L8_Template_Battery_Results.md) |
| <a name="tpl-xd"></a>**XD1–XD3** | A reader of the logical form at "Therefore" fitted at one layer and read at the next with nothing refitted, [SR2-NP-L8](#sr2-np-l8) against GPT-2 [W2](#w2); each layer whitened by its own ordinary-text statistics with the state's axes kept — Book: §11.9.7 (`subsubsec:template-first-measurements`) | done (scored 2026-12-23): XD1 hit (0.934 of the margin over chance kept one layer on), XD2 and XD3 missed (GPT-2 0.898, difference 0.036, interval -0.017 to 0.092); equal over the layers both enter; not called: with layer i's whitening 0.86 against 0.68 | [`template_vectors_extract.py`](notebooks/conservative_arch/scaleup/debug/template_vectors_extract.py), [`template_depth_transfer.py`](notebooks/conservative_arch/scaleup/debug/template_depth_transfer.py) (CPU) | [folder](notebooks/conservative_arch/scaleup/results/template_matcher/) | evaluation only ([SR2-NP-L8](#sr2-np-l8), [W2](#w2)) | [Readers_Carried_Across_Depth.md](companion_notes/semantic_templates/Readers_Carried_Across_Depth.md); calls in [Template_Hosts_Time_Flow_and_Energy.md](companion_notes/semantic_templates/Template_Hosts_Time_Flow_and_Energy.md) |
| <a name="tpl-wv"></a>**WV1–WV4** | A template well added to the potential of [SR2-NP-L8](#sr2-np-l8) at "Therefore" (centre the valid premises' mean state, width the reader's cloud) against a steering vector in GPT-2 [W2](#w2) (the valid premises' mean state minus the twins'), each fitted on development premises to raise the valid conclusion's margin — Book: §11.9.7 (`subsubsec:template-first-measurements`) | done (scored 2026-12-24): WV1 and WV2 missed, WV3 and WV4 not read: neither push reached the floor of 0.1 nats on any form, so no form had an operating strength; the well's largest change 0.0019 nats at up to 64 times its unit; the steering vector lowers the valid margin on every form (by up to 0.53 nats) | [`template_well_steering.py`](notebooks/conservative_arch/scaleup/debug/template_well_steering.py) (CPU) | [folder](notebooks/conservative_arch/scaleup/results/template_matcher/) | evaluation only ([SR2-NP-L8](#sr2-np-l8), [W2](#w2)) | [Template_Well_Against_Steering.md](companion_notes/semantic_templates/Template_Well_Against_Steering.md); calls in [Template_Hosts_Time_Flow_and_Energy.md](companion_notes/semantic_templates/Template_Hosts_Time_Flow_and_Energy.md) |
| <a name="tpl-wvb"></a>**WB1–WB4** | A template well added to the potential of [SR2-NP-L8](#sr2-np-l8) at the decision position (the last token the two conclusion strings share), centred on the top third of the valid premises by margin, in the reader's directions and the margin direction, against a tilt (a uniform force along the well's force at the valid mean) in the same layer and the same basin applied once in GPT-2 [W2](#w2) (basin kick, with steering along its direction) — Book: not yet in the book | done (scored 2026-12-26): WB1 to WB4 missed; the well reaches 0.5 nats only on MT and lowers the valid margin on MP, DS1 and DS2 at every depth tried, so every comparison keeps one form; on MT's test premises the well writes 0.37 nats (0.24 to 0.51) at 0.018% cost but raises the twins 0.59 (selectivity −0.22), the tilt writes 0.71 (selectivity +0.67) at 11.2%, GPT-2's kick 0.47 (selectivity +0.31) at no measurable cost | [`template_well_decision.py`](notebooks/conservative_arch/scaleup/debug/template_well_decision.py), [`template_well_decision_readings.py`](notebooks/conservative_arch/scaleup/debug/template_well_decision_readings.py), [`template_well_decision_analysis.py`](notebooks/conservative_arch/scaleup/debug/template_well_decision_analysis.py) (CPU) | [folder](notebooks/conservative_arch/scaleup/results/template_matcher/) | evaluation only ([SR2-NP-L8](#sr2-np-l8), [W2](#w2)) | [Template_Well_At_The_Decision_Position.md](companion_notes/semantic_templates/Template_Well_At_The_Decision_Position.md); why it misses: [decision_well_analysis/](companion_notes/semantic_templates/decision_well_analysis/README.md); calls in [Template_Hosts_Time_Flow_and_Energy.md](companion_notes/semantic_templates/Template_Hosts_Time_Flow_and_Energy.md) |
| <a name="ps"></a>**PS** | The particle store's first training run: a write-once, block-causal store of created particles, three arms from scratch (store off; particles with half-lives of 1 to 16 tokens; particles that do not decay), 300 steps of 4 × 256 tokens, seed 0 — Book: §11.9.7 (`subsubsec:template-first-measurements`) | done (2026-11-01, far from trained): existences driven by content (position R² negative at every layer); removal cost 0.16% without decay against 5.41% with it, so the arm the class argument needs is unused and destruction by consumption is required | [`ps_short_train.py`](notebooks/conservative_arch/scaleup/debug/ps_short_train.py), [`verify_particle_store.py`](notebooks/conservative_arch/scaleup/debug/verify_particle_store.py) (CPU) | [output](notebooks/conservative_arch/scaleup/debug/ps_short_train_output.txt) | trained on the CPU, not kept | [The_Particle_Store_Making_Allocation_Real.md](companion_notes/The_Particle_Store_Making_Allocation_Real.md) |

---

## First- versus second-order twins on the exact integrator (book §26.9)

<a name="fo-series"></a>Does a model need second-order (inertial) dynamics, or does a first-order
gradient flow of the same potential do as well? Each arm below is trained
from scratch beside its twin, at the same seed and on the same batches, so
each pair is also compared step by step. Pre-registered in the protocol,
[§5.13 FO series](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) and the memory-substitution block that
follows it.

- **Book:** §27.9 (`subsec:fos-memory-substitution`); Table 47
  (`tab:ms-twobytwo`), Table 53 (`tab:ms-tinystories`), Tables 49–50
  (`tab:ms-code`, `tab:ms-code-split`). The numbers are those of the
  build of 2026-10-27; the labels in brackets are what to search for in
  the book's source if they move.
- **Notebook (every arm except the two GPT-2 references):**
  [`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb).
  Set Cell 0 as listed, then run the cells in order. Common settings:
  L = 2, d = 384, seed 0, register path off (`REVERSE_CHANNEL = False`,
  tag `norc`), speed switches on (`VPHI_ANALYTIC_FORCE = True`,
  `LAYER_CHECKPOINT = False`; same arithmetic). The full Cell 0 of each
  arm is printed on its Hugging Face card.
- **Two first-order forms.** <a name="fo-a"></a>**FO-a**
  ([definition](companion_notes/depth_ladder/First_vs_Second_Order_Series.md)) resets the velocity where each layer begins
  and keeps the stiff modes' rotation within the layer.
  <a name="fo-b"></a>**FO-b** ([definition](companion_notes/depth_ladder/First_vs_Second_Order_Series.md)) replaces each
  layer's second-order step by the gradient flow of the same potential,
  with the stiff modes relaxed exactly and no velocity anywhere.
- **Settled PPL.** On OpenWebText, the mean of the last three
  evaluations once a line fitted to the last 3,000 steps moves by less
  than its residual scatter (book, caption of Table 45). On TinyStories
  and code, the mean of the evaluations at steps 18,000, 18,500 and
  19,000 (caption of Table 51).

### OpenWebText (32,500 steps, 0.53B tokens)

| Arm | What it is: Cell 0 against the base | Settled PPL | Run folder and training log | Checkpoint | Scored in |
|---|---|---:|---|---|---|
| <a name="sr2"></a>**SR2** | **Second order**, the conservative core: the stiff modes integrated as exact damped oscillators (`LOWRANK_DAMPED_FLOW = True`); the base of this table | 58.32 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2_for_noattn_none_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-sr2) | [protocol](companion_notes/depth_ladder/SR_Series_Settling_and_Refinement.md) |
| <a name="sr2-l1"></a>**SR2-L1** | SR2 at **one layer** (`LADDER_L = 1`, Δt = 8): differs from SR2 only in depth; trained on the rebuilt pool | 69.15 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_L1probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt8_lr0p0012_noattn/) (`…sr2_L1probe…idt8…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_L1probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt8_lr0p0012_noattn/L1_SR2_0.5B_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l1-none-norc-sr2) | [protocol, setup](companion_notes/depth_ladder/SR2_L1_and_Decay_Noise.md); [protocol, result](companion_notes/depth_ladder/SR2_L1_and_Decay_Noise.md) |
| <a name="sr2-2b"></a>**SR2-2B** | SR2 for **2.13B tokens** (`LADDER_STEPS = 130_000`, nine snapshots); against [G2B](#g2b) | 48.59 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_st130000…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-2B_OWT_130Ksteps_training_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-sr2-2b) | [protocol, setup](companion_notes/depth_ladder/Two_Billion_Token_Runs.md); [protocol, result](companion_notes/depth_ladder/Two_Billion_Token_Runs.md) |
| <a name="fo-b-2b"></a>**FO-b-2B** | [FO-b-OWT](#fo-b-owt) for **2.13B tokens**: [SR2-2B](#sr2-2b) trained as a true first-order gradient flow (`FIRST_ORDER_OVERDAMPED = True`, `LADDER_STEPS = 130_000`; settings `scaleup/run_settings/fo_b_2b.py`; tag `…vplive_xilive_sr2_fob_st130000_L2probe…idt4_lr0p0012_noattn`); 76,572,110 parameters; does the 0.53B first-order gap of 4.9% hold at four times the tokens; registered 2026-10-22 with calls TL3, TL5, TL6; FD1, FD2 confirmed 2026-12-25; one session of 34.8 h on an A100 80 GB. It settles 2.6% above SR2-2B (0.025 nats): the gap at the end of the stable phase is 0.029 nats, as at 0.53B, and the decay does not widen it. TL6 MISS, FD1 HIT, FD2 MISS, TL5's half MISS; TL3 and TL4 wait for the snapshot readings | 49.84 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_fob_st130000…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b_2B_OWT_130Ksteps_output.txt), [diagnostic cells](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-SR2_2B_OWT_diagnostics_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-sr2-fob-2b) | [plan, result and calls](companion_notes/depth_ladder/FO_b_at_2B_Two_Layers.md) |
| <a name="pmx-k16-2b"></a>**PMX-K16-2B** | [PMX-K16](#pmx-k16) for **2.13B tokens**: [SR2-2B](#sr2-2b) with the 16 exact Poisson-mode wells (`LADDER_STEPS = 130_000`; settings `scaleup/run_settings/pmx_k16_l2_2b.py`; tag `…vplive_xilive_pm16_pmx16_sr2_st130000_L2probe…idt4_lr0p0012_noattn`); 76,578,318 parameters; do more tokens take the wells' gain at two layers, where depth takes it at eight; calls WT1–WT4 confirmed 2026-12-24; trained 2026-12-25 to 12-27 on one A100 80 GB (47.98 h). **Done 2026-12-27:** settled 43.34 (best 42.27 at step 126,500), 0.114 nats below [SR2-2B](#sr2-2b)'s 48.59, against 0.073 at 0.53B tokens: the gap grew; ahead at all 260 evaluations, the lead peaking at 0.160 nats in the decay (step 95,500); decay gain 0.186 nats against 0.220; **WT1, WT3, WT4 hit, WT2 missed**; diagnostic cells: velocity reset +3,234% (0.53B +5,788%), whole-stack refinement at three steps 3.14 nats (SR2-2B 0.77), no wells-tuning fault, no dead mode. Book: §29.6 (`subsec:cm-substitution`) | 43.34 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-pm16-pmx16-sr2-2b) | [plan, result and diagnostics](companion_notes/depth_ladder/PMX_K16_at_2B_Two_Layers.md) |
| <a name="fo-b-pmx-k16-2b"></a>**FO-b-PMX-K16-2B** | [FO-b-PMX-K16](#fo-b-pmx-k16) for **2.13B tokens**: [PMX-K16-2B](#pmx-k16-2b) trained as a true first-order gradient flow (`FIRST_ORDER_OVERDAMPED = True`, `LADDER_STEPS = 130_000`; settings `scaleup/run_settings/fo_b_pmx_k16_2b.py`; tag `…vplive_xilive_pm16_pmx16_sr2_fob_st130000_L2probe…idt4_lr0p0012_noattn`); 76,578,318 parameters; the fourth corner of order by wells at 2.13B tokens, with [SR2-2B](#sr2-2b), [FO-b-2B](#fo-b-2b) and [PMX-K16-2B](#pmx-k16-2b): does the first-order twin with wells stay level or ahead, as at 0.53B tokens (53.73 against 54.24); calls FK1–FK6 confirmed 2026-12-28; one session of 46.2 h on one A100 80 GB, ended 2026-12-31. Settled 5.5% above PMX-K16-2B's 43.34 (0.054 nats; best 44.70 at step 126,500); without wells the first-order gap is 0.025 nats, so the wells do not stand in for the velocity at this budget; FK1–FK5 miss, FK6 hits. The pair is level for 45,000 steps and the whole deficit opens between steps 45,500 and 49,500, at the peak rate. CPU readings on the checkpoints (descriptive, no call): from that episode on the first-order model leans on its pair force (0.895 nats per token when it is switched off at the best checkpoint, against 0.018 in PMX-K16-2B and 0.016 in the same model at step 45,000); removing the wells costs the two models about the same (3.51 and 3.61 nats) | 45.73 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm16_pmx16_sr2_fob_st130000…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-PMX-K16_2B_OWT_130Ksteps_output.txt), [calls and four corners](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/calls_and_four_corners_2b_output.txt), [diagnostic cells](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-PMX-K16_2B_OWT_diagnostics_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-pm16-pmx16-sr2-fob-2b) | [plan, result and calls](companion_notes/depth_ladder/FO_b_PMX_K16_at_2B_Two_Layers.md) |
| <a name="sr2-np"></a>**SR2-NP** | SR2 trained **without the pair force** (`PAIR_POTENTIAL = 'none'`; tag `…nophi…`); the base of the productization levers | 58.51 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…nophi…`), [log to step 28,000](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-NP_OWT_output_to_step28000.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-nophi-sr2) | [protocol and result](companion_notes/productization/Stage3_SR2_Without_Pair_Force.md) |
| <a name="sr2-np-t"></a>**SR2-NP-T** | SR2-NP with **tied input and output embeddings** (`TIE_EMBEDDINGS = True`, output bias kept; tag `…ob_tied…`); 57.1M parameters, +1.4%: the untied head stays | 59.35 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_tied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…ob_tied…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_tied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-TE_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_tied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-nophi-sr2-tied) | [protocol and result](companion_notes/productization/Stage3b_SR2_NP_Tied_Embeddings.md); closed-form tables in place of trained ones, CPU readings: [analytic_tables/](companion_notes/productization/analytic_tables/README.md) |
| <a name="sr2-np-at"></a>**SR2-NP-AT** | [SR2-NP](#sr2-np) with the input table and the head **frozen at closed-form tables** computed from next-token pair counts, each times a trained 384 by 384 map that starts at the identity (`ANALYTIC_TABLES = 'spectral'`; settings `scaleup/run_settings/sr2_np_at.py`; tag `…ob_atspec…`); 38,131,843 parameters against 76,434,307; does a model trained around closed-form tables reach SR2-NP's 58.51; calls SF1 to SF4 confirmed 2026-12-26; SF3 hit (4.944 at step 2,000 against 5.030); level with SR2-NP at step 3,000 and behind since; settles 0.237 nats behind (26.8% in perplexity): SF1 and SF2 miss, SF4 not scored; the author stopped the programme after this arm on 2026-12-26; not published on Hugging Face (the author's decision, 2026-12-26): the best checkpoint is kept on Drive with its tables file | 74.17 | — | — | [setup and calls](companion_notes/productization/analytic_tables/07_The_Frozen_Tables_Arm.md) |
| <a name="sr2-np-at-g"></a>**SR2-NP-AT-G** | [SR2-NP-AT](#sr2-np-at) plus **one trained gain per token type on the head**, started at 1, which multiplies the type's logit before the output bias is added (`ANALYTIC_TABLES = 'spectral_gain'`; settings `scaleup/run_settings/sr2_np_at_gain.py`; tag `…ob_atgain…`); 38,182,100 parameters; at gain 1 it is SR2-NP-AT; does the smallest trained part on the output side recover some of the frozen head's cost; calls TG1 to TG4 confirmed 2026-12-26, lapsed unscored when the author stopped the programme the same day | — (set up, not run) | — | — | [setup and calls](companion_notes/productization/analytic_tables/10_A_Trained_Gain_On_The_Output_Side.md) |
| <a name="sr2-nc"></a>**SR2-NC** | [SR2](#sr2) with **no content term in the context channels** (`XI_CONTENT_ROUTE = False`: each channel a moving average with a learned decay, no query or key maps; settings `scaleup/run_settings/sr2_nc.py`; tag `…norc_xinc_vplive…`); 76,387,790 parameters; the pair force is its only read addressed by content; with [SR2-NP-NC](#sr2-np-nc), [SR2](#sr2) and [SR2-NP](#sr2-np), the content term by pair force factorial: does the pair force take over the reading by content? calls PF1 to PF5 confirmed 2026-12-28; PF3 hits, PF4 and PF5 miss; PF1 and PF2 wait for SR2-NP-NC | 75.54 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…norc_xinc_vplive…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-NC_0.5B_OWT_32500steps_output.txt), [CPU readings](notebooks/conservative_arch/scaleup/results/pair_force_without_content/) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-xinc-sr2) | [results](companion_notes/pair_force_without_content/06_SR2_NC_Results.md); [design and calls](companion_notes/pair_force_without_content/01_Design_and_Calls.md) |
| <a name="sr2-np-nc"></a>**SR2-NP-NC** | [SR2-NP](#sr2-np) with **no content term in the context channels** (`XI_CONTENT_ROUTE = False`; settings `scaleup/run_settings/sr2_np_nc.py`; tag `…nophi_xinc_xilive…`); 76,249,987 parameters; nothing reads an earlier token by content, so it is a v0 simulator by construction; the fourth corner of the factorial with [SR2-NC](#sr2-nc) | — (set up, not run) | — | — | [design and calls](companion_notes/pair_force_without_content/01_Design_and_Calls.md) |
| <a name="sr2-nc-pfk64"></a>**SR2-NC-PFK64** | [SR2-NC](#sr2-nc) with the pair force's router keeping **64 earlier tokens instead of 16** (`TOP_K = 64`, with the pair-force checkpoint on; settings `scaleup/run_settings/sr2_nc_pfk64.py`; tag `…topk64…norc_xinc_vplive…`); 76,387,790 parameters, SR2-NC's batches and evaluation grid; does coverage limit the pair force's read by content? calls PK1 to PK4 confirmed 2026-12-28; a stop rule at step 15,000 (stop unless 0.5% ahead of SR2-NC) stopped it: 2.27% behind SR2-NC on average over the 11 evaluations from step 10,000 to 15,000, behind at every one; PK4 misses by the rule; on the step-15,000 checkpoints PK1 hits at layer 0 (the router selects the right source for 43.3% of the copy positions against SR2-NC's 18.1%), PK2 misses (pair force off costs 0.064 nats at far recall) and PK3 misses (no copy) | — (stopped at step 15,000: 92.74 there, SR2-NC 90.56) | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk64_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…topk64…norc_xinc_vplive…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk64_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-NC-PFK64_0.5B_OWT_32500steps_output.txt), [stop rule](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk64_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_xinc_vplive_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/stop_rule_step15000_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-xinc-topk64-sr2) (the step-15,000 checkpoint) | [design, calls and the run](companion_notes/pair_force_without_content/02_Top_K_64_Arm.md) |
| <a name="sr2-np-nc-xf"></a>**SR2-NP-NC-XF** | [SR2-NP-NC](#sr2-np-nc) with **G3′'s exchange field in the empty pair slot**: a conservative attention, routing from the token states, live gradient path (`LADDER_MECHANISM = 'attention_potential'`, `RELAX_GRAD_PATH = 'live'`, `RELAX_ATTN_QK_NORM = True`, `RELAX_FIELD_CLIP = 0.3`; settings `scaleup/run_settings/sr2_np_nc_xf.py`; tag `…norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2…attnpot`); 76,839,819 parameters; can a conservative force take over the reading by content? calls XF1 to XF5 confirmed 2026-12-28; finished 2026-12-29: level with [SR2-NP](#sr2-np)'s 58.51 within one seed (0.0046 nats above; XF3 misses), after leading by up to 0.152 nats at step 6,500; XF4 hits (switching the field off costs 1.58 nats per far recalled token; three heads of layer 1 address the recalled token); it copies a repeated random sequence at about 6.2 nats on the second copy, against 9.0 for SR2 and SR2-NP; XF1, XF2 and the first half of XF5 wait for SR2-NP-NC | 58.78 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/) (`…xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L2probe…attnpot`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_attnpot/L2_SR2-NP-NC-XF_0.5B_OWT_32500steps_output.txt), [CPU readings](notebooks/conservative_arch/scaleup/results/pair_force_without_content/) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-attention-potential-rfqk-norc-nophi-xinc-sr2) | [results](companion_notes/pair_force_without_content/09_SR2_NP_NC_XF_Results.md); [design and calls](companion_notes/pair_force_without_content/03_Conservative_Attention_Arm.md) |
| <a name="sr2-np-nc-rc"></a>**SR2-NP-NC-RC** | [SR2-NP-NC](#sr2-np-nc) with **the read of its Fock registers on**: the reverse channel as [G2](#g2) trained it (`REVERSE_CHANNEL = True`, the notebook's default; settings `scaleup/run_settings/sr2_np_nc_rc.py`; tag `…cgqk_nophi_xinc_xilive_sr2…noattn`, SR2-NP-NC's without `norc`); 76,448,134 parameters; can the register path, with a decoding state of fixed size, take over the reading by content? companion of [SR2-NP-NC-XF](#sr2-np-nc-xf); calls RC1 to RC5 confirmed 2026-12-29; finished 2026-12-30: 9.5% above [SR2-NP](#sr2-np)'s 58.51 (0.091 nats; RC3 misses) and 0.086 nats above SR2-NP-NC-XF's 58.78, the exchange field on the same base; ahead of SR2-NP by up to 0.035 nats to step 10,000, behind from step 10,500; RC4 hits, its second half within half a standard error of its bar (switching the read off costs 1.40 nats per far recalled token; the register path's kernel at layer 1 addresses the recalled token in 10.4% of the far pairs); it hardly copies a repeated random sequence, 11.2 to 11.7 nats on the second copy against about 6.2 for SR2-NP-NC-XF; the first layer's read is a map of the token's own state, and the read, outside the conservative step, makes the second layer's step; RC1, RC2 and RC5 wait for SR2-NP-NC | 64.06 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…cgqk_nophi_xinc_xilive_sr2_L2probe…noattn`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_nophi_xinc_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-NP-NC-RC_0.5B_OWT_32500steps_output.txt), [CPU readings](notebooks/conservative_arch/scaleup/results/pair_force_without_content/) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-nophi-xinc-sr2) | [results](companion_notes/pair_force_without_content/10_SR2_NP_NC_RC_Results.md); [design and calls](companion_notes/pair_force_without_content/07_Register_Path_Arm.md) |
| <a name="sr2-np-nc-xf-l8"></a>**SR2-NP-NC-XF-L8** | [SR2-NP-NC-XF](#sr2-np-nc-xf) at **eight layers** (`LADDER_L = 8`; [SR2-NP-L8](#sr2-np-l8) without the content term and with the exchange field; settings `scaleup/run_settings/sr2_np_nc_xf_l8.py`; tag `…norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe…attnpot`); 76,999,569 parameters; does the conservative attention hold its level against the content-addressed channels at depth? read against [SR2-NP-L8](#sr2-np-l8) and [FF14](#ff14); calls XL1 to XL6 confirmed 2026-12-29; finished 2026-12-31: 11.9% above [SR2-NP-L8](#sr2-np-l8)'s 49.27 (0.112 nats), where the two-layer pair is level; behind at every evaluation from step 2,000; XL1 to XL4 miss, XL5 and XL6 hit (softer wells, a smaller loss under a finer walk); not trained at 2B tokens, by the rule confirmed with the calls; six more layers are worth 0.064 nats to this model and 0.172 to the content-addressed channels; the field acts at every layer and no single layer's field is needed (off at all eight it costs 1.46 nats per far recalled token, off at one at most 0.09 over all positions); it copies a repeated random sequence at 4.7 to 5.6 nats on the second copy, against 5.9 to 6.6 at two layers and 5.2 to 5.8 in SR2-NP-L8; on the same validation windows it is behind by 0.15 nats where nothing is recalled and 0.13 where a token is, so the gap is not a deficit of recall; the cause is not assigned | 55.13 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/) (`…xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe…attnpot`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/L8_SR2-NC-NP-XF_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_attnpot/training_log.jsonl), [CPU readings](notebooks/conservative_arch/scaleup/results/pair_force_without_content/) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-attention-potential-rfqk-norc-nophi-xinc-sr2) | [results](companion_notes/pair_force_without_content/13_SR2_NP_NC_XF_L8_Results.md); [design and calls](companion_notes/pair_force_without_content/08_Conservative_Attention_at_Eight_Layers.md); [the cause of the gap: plan](companion_notes/pair_force_without_content/12_Testing_the_Cause_of_the_Eight_Layer_Gap.md) |
| <a name="sr2-np-xf-l8"></a>**SR2-NP-XF-L8** | [SR2-NP-L8](#sr2-np-l8) with **the exchange field of [SR2-NP-NC-XF-L8](#sr2-np-nc-xf-l8) added**: both reads of earlier tokens by content at eight layers (`LADDER_MECHANISM = 'attention_potential'`, `RELAX_GRAD_PATH = 'live'`, `RELAX_ATTN_QK_NORM = True`, `RELAX_FIELD_CLIP = 0.3`, the content term of the context channels kept; settings `scaleup/run_settings/sr2_np_xf_l8.py`; tag `…norc_nophi_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe…attnpot`); 77,183,889 parameters; with the field held fixed, are the moving-average channels what SR2-NP-NC-XF-L8 lacks at depth? read against SR2-NP-L8 and SR2-NP-NC-XF-L8, paired by step; calls BR1 to BR3 confirmed 2026-12-31 | — (set up, not run) | — | — | [design and calls](companion_notes/pair_force_without_content/12_Testing_the_Cause_of_the_Eight_Layer_Gap.md) |
| <a name="sr2-np-nc-l8"></a>**SR2-NP-NC-L8** | [SR2-NP-NC](#sr2-np-nc) at **eight layers** (`LADDER_L = 8`, `XI_CONTENT_ROUTE = False`: [SR2-NP-L8](#sr2-np-l8) without the content term, [SR2-NP-NC-XF-L8](#sr2-np-nc-xf-l8) without the exchange field; settings `scaleup/run_settings/sr2_np_nc_l8.py`; tag `…norc_nophi_xinc_xilive_sr2_L8probe…noattn`); 76,409,737 parameters; nothing reads an earlier token by content at any of the eight layers; does a stack of well banks fed moving averages gain from depth? calls TN1 and TN2 confirmed 2026-12-31 | — (set up, not run) | — | — | [design and calls](companion_notes/pair_force_without_content/12_Testing_the_Cause_of_the_Eight_Layer_Gap.md) |
| <a name="twin-pb"></a>**Twin PB** | SR2-NP with the bank's `B_proj` through a **512-wide bottleneck** and a **context-free diagonal precision** (`VTHETA_B_BOTTLENECK = 512`, `VTHETA_A_CONTEXT_FREE = True`; tag `…bb512_afree…`; 54,220,675 parameters): PB1, PB2 miss, PB3 hits | 63.15 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_bb512_afree_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_bb512_afree_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-NP-CFDP_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_bb512_afree_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/training_log.jsonl) | not published | [Stage3c](companion_notes/productization/Stage3c_Twin_PB_Precision_Bottleneck.md) |
| <a name="sr2-np-l8"></a>**SR2-NP-L8** | SR2-NP with **eight layers** (`LADDER_L = 8`, Δt = 1, same total time; tag `…sr2_L8probe…`, no `idt` token); 76,594,057 parameters; 15.8% below SR2-NP, 1.9% above the matched eight-layer GPT-2 W2 | 49.27 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…sr2_L8probe…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_SR2-NP_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2) | [depth series](companion_notes/semantic_templates/Template_Matchers_and_Depth.md), [calls](companion_notes/semantic_templates/Depth_and_Architecture_Battery.md) |
| <a name="sr2-np-l8-2b"></a>**SR2-NP-L8-2B** | SR2-NP-L8 for **2.13B tokens** (`LADDER_STEPS = 130_000`, nine snapshots; full checkpoints also at steps 40,000 and 59,500 for the decay branches, `BRANCH_CKPT_STEPS`; tag `…nophi_xilive_sr2_st130000_L8probe…`); 76,594,057 parameters; against [FF14](#ff14) at 2B tokens, and the fixed-step arm of the flow-retention test; calls CP1–CP3, CP5, CP6, CP14, CP15 and FL1–FL5 confirmed 2026-12-04; scored 2026-12-08 and 12-09: 0.911 times GPT-2-2B, CP1, CP2, CP6, FL2 and FL3 hit, FL1, FL4 and FL5 miss (CP14, CP15 wait for FF14-2B) | 38.90 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…sr2_st130000_L8probe…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_SR2-NP_2B_OWT_130Ksteps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-2b) | [results](companion_notes/depth_ladder/Eight_Layers_at_Two_Billion_Tokens.md); [plan](companion_notes/depth_ladder/Conservative_Parity_at_2B_Plan.md); [flow-gap bound](companion_notes/depth_ladder/The_Flow_Gap_Bound.md) |
| <a name="sr2-np-l8-4b"></a>**SR2-NP-L8-4B** | [SR2-NP-L8-2B](#sr2-np-l8-2b) continued from the trunk's full checkpoint at step 82,500 to **4.26B tokens** (`LADDER_STEPS = 260_000`: peak rate to step 169,000, decay to 260,000; the 2B pool to step 82,500, then the **4B pool**, `OWT_TRAIN_TOKENS = 4_000_000_000`; six snapshots; tag `…sr2_st260000_pool4000M_L8probe…`); fixed step, one A100 80 GB, 113.4 h; 0.954 times SR2-NP-L8-2B (0.047 nats), a gain already in place before the decay (decay gain 0.209 nats against the 2B run's 0.208); best 35.65 at step 254,500, a low draw; 1.048 times [FF14-4B](#ff14-4b) (GN2 and PA2 miss); at this fixed step layers 1 to 7 no longer converge on their flows as a stack (0.441 nats) | 37.10 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st260000_pool4000M_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…sr2_st260000_pool4000M_L8probe…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st260000_pool4000M_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_SR2-NP_4B_OWT_pool4000M_260Ksteps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-4b) | [results](companion_notes/depth_ladder/Eight_Layers_at_Four_Billion_Tokens.md), [plan](companion_notes/depth_ladder/Conservative_Parity_at_2B_Plan.md) |
| <a name="sr2-np-l8-r3"></a>**SR2-NP-L8-R3** | [SR2-NP-L8](#sr2-np-l8) trained with the **series step**: each layer's low-rank flow by a Taylor series on the 32-dimensional factor space, in single precision, instead of the per-token eigensolve (`LOWRANK_SERIES_FLOW = True`, operator live, `LOWRANK_SERIES_LIVE_OPERATOR = True`; tag `…sr2_r3_L8probe…`); same seed, batches and evaluation batches, so a twin; 76,594,057 parameters; one 102 GB card, 15.4 h; calls R3T1–R3T3 confirmed 2026-12-22, scored 2026-12-22 and 12-23, all hit: 0.79% above SR2-NP-L8 (band 1%), the series converged at every logged step, and its layers land closer to their own flows (geometric means of the median splitting errors 21% lower in position, 32% in velocity), a gain in the trained weights rather than in the step; stiffer than SR2-NP-L8 at layers 1 to 5 | 49.66 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_r3_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…sr2_r3_L8probe…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_r3_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_SR2_NP_R3_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_r3_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/training_log.jsonl), [splitting error](notebooks/conservative_arch/scaleup/results/splitting_error_r3_twin/) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-r3) | [calls and cells](companion_notes/productization/route3_design/06_Verification_and_Cost.md), [splitting error](companion_notes/productization/route3_design/08_The_Splitting_Error.md) |
| <a name="vb"></a>**VB1–VB5** | The variable-step branch probe at 2B tokens: [SR2-NP-L8-2B](#sr2-np-l8-2b) trained from the trunk's step 75,000 to 84,500 at step counts drawn from 8, 12 and 16 (tag `…sr2_vs8-12-16_st130000_L8probe…`); does training at several step counts pull an already-drifted trunk back onto its flows, and what does it cost at 8 steps? | done (2026-12-09; calls confirmed 2026-12-10): VB1–VB4 hit, VB5 missed; the whole stack's per-layer flow 0.461 nats against the trunk's 1.406, the repair mostly in layer 0; refines at 12, 16 and 24 steps (at most 0.085 nats from 8); 0.025 nats at 8 steps | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_vs8-12-16_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-2b-vs8-12-16-probe) | [note](companion_notes/depth_ladder/The_Variable_Step_Branch_Probe.md); [plan §4.4](companion_notes/depth_ladder/Conservative_Parity_at_2B_Plan.md) |
| <a name="sr2-np-l8-2b-vs"></a>**SR2-NP-L8-2B-VS** | [SR2-NP-L8-2B](#sr2-np-l8-2b) trained **from the first step at step counts drawn from 8, 12 and 16** at every optimizer step, evaluated at 8 (`VARIABLE_STEP_COUNTS = (8, 12, 16)`, `LAYER_CHECKPOINT = True`, `RUN_TAG_NOTE = 'fs'`; settings `scaleup/run_settings/sr2_np_l8_2b_vs.py`; tag `…xilive_sr2_vs8-12-16_fs_st130000_L8probe…`); 76,594,057 parameters, the trunk's batches and evaluation grid (the starting weights are a fresh draw, as in every ladder run); do the eight layers stay steps of a flow at 2.13B tokens when the model never trains at one step count alone, and what does that cost at eight steps? read against the trunk's 38.90 and the branch probe ([VB1–VB5](#vb)); calls VD1 to VD6 confirmed 2026-12-31, VD7 (the penalty at 32 steps) on 2027-01-01 | — (running since 2026-12-31) | — | — | [design and calls](companion_notes/depth_ladder/SR2_NP_L8_2B_VS.md) |
| <a name="sr2-np-l8-ln0"></a>**SR2-NP-L8-LN0** | SR2-NP-L8 with the **projection at layer 0 only** and a LayerNorm before the head (`LN_AFTER_STEP_LAYERS = (0,)`, `LN_READOUT = True`; tag `…sr2_ln0_ro_L8probe…`); 76,594,057 parameters, unchanged; calls LP1–LP5 confirmed 2026-12-09, LR1–LR3 2026-12-10; scored 2026-12-10: 1.67% above SR2-NP-L8, LP1–LP3, LP5 and LR3 hit, LP4, LR1 and LR2 missed | 50.09 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…sr2_ln0_ro_L8probe…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_SR2-NP-0.5B_OWT_layernorm_on_layer0_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-ln0-ro) | [run and calls](companion_notes/layernorm/The_Plain_Arm_From_Scratch.md), [readings](companion_notes/layernorm/The_Plain_Arm_Readings.md) |
| <a name="kb"></a>**KB1–KB5** | The depth-knob screen's arm KB on the corrected walk: [SR2-NP-L8-LN0](#sr2-np-l8-ln0) branched at step 22,500 and trained to 32,500 with a fine walk of 14 steps over layers 1 to 7 as the teacher of coarse walks of 4 and 5 through a KL term, the depth code interpolated in depth time and the velocity re-encoded where the step length changes (`KNOB_FINE_COUNTS = (14,)`, `KNOB_BRANCH_STEP = 22_500`, `KNOB_KL_RAMP_STEPS = 1_000`, `KNOB_REENCODE_VELOCITY = True`; tag `…sr2_ln0_ro_kb14c4-5w0p3b1r1000vr_L8probe…`); calls confirmed 2026-12-12; scored 2026-12-13: KB2, KB4 and KB5 hit, KB1 and KB3 missed, both at 7 steps; every count read from 4 to 28 but 7 within 0.016 nats of SR2-NP-L8-LN0's trained walk | 50.07 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_kb14c4-5w0p3b1r1000vr_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…kb14c4-5w0p3b1r1000vr…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_kb14c4-5w0p3b1r1000vr_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_SR2-NP-KB-vr_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_kb14c4-5w0p3b1r1000vr_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-ln0-ro-kb14c4-5) | [screen, calls and scores](companion_notes/depth_ladder/The_Depth_Knob_Screen.md), [theory checked on the arm](companion_notes/depth_ladder/depth_knob_theory/09_The_Check_on_Arm_KB.md) |
| <a name="kb-ke"></a>**KE1–KE3** | The depth-knob screen's arm KB-KE: [arm KB](#kb) with the fine walk's kinetic energy added to its loss at weight 0.025 (`KNOB_KINETIC_WEIGHT = 0.025`; tag `…sr2_ln0_ro_kb14c4-5w0p3b1r1000ke0p025vr_L8probe…`); calls confirmed 2026-12-12; scored 2026-12-14: KE1, KE2 and KE3 hit; the walk has a third less kinetic energy at every count and the coarse walks come closer to the fine one, but every count but 7 is about 0.003 nats worse than arm KB's: the penalty does not sharpen the knob | 50.22 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_kb14c4-5w0p3b1r1000ke0p025vr_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…kb14c4-5w0p3b1r1000ke0p025vr…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_kb14c4-5w0p3b1r1000ke0p025vr_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_SR2-NP-KB-KE_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_ln0_ro_kb14c4-5w0p3b1r1000ke0p025vr_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-ln0-ro-kb14c4-5-ke0p025) | [screen, calls and scores](companion_notes/depth_ladder/The_Depth_Knob_Screen.md), [theory checked on the arm](companion_notes/depth_ladder/depth_knob_theory/10_The_Check_on_Arm_KB-KE.md) |
| <a name="sr2-t"></a>**SR2-T** | SR2 with **tied input and output embeddings**, pair force kept (`TIE_EMBEDDINGS = True`, output bias kept; tag `…vplive…ob_tied…`); 57.3M parameters, +5.1%: the tie and the pair force compete, and the model trains into F3.1's regime | 61.27 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_L2probe_ob_tied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…vplive…ob_tied…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_L2probe_ob_tied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-P-TE_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_L2probe_ob_tied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-sr2-tied) | [protocol and result](companion_notes/productization/Stage3d_SR2_Tied_With_Pair_Force.md) |
| <a name="gamma-h"></a>**learned ζ(h)** | SR2 plus a learned per-token damping ratio, ζ(h) = 0.005·exp(head(h)), capped at 10 (`LEARNED_DAMPING_RATIO = True`, `DAMPING_RATIO_INIT = 0.005`) | 59.29 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_gzh_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_gzh…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_gzh_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_learned-gamma-h_on_SR2_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-sr2-gzh) | [protocol](companion_notes/depth_ladder/SR_Series_Settling_and_Refinement.md) |
| <a name="fo-b-owt"></a>**FO-b-OWT** | SR2 trained as a true **first-order** gradient flow (`FIRST_ORDER_OVERDAMPED = True`) | 61.16 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_fob…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-SR2_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-sr2-fob) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |
| <a name="sr3-crit"></a>**SR3-crit** | SR2 with its stiff modes **critically damped**, γᵢ = γ₀ + 2ωᵢ; keeps the velocity between layers, removes the oscillation (`STIFF_MODE_DAMPING_RATIO = 1.0`) | 63.28 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_sr3_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_sr3…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_sr3_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR3-crit_on_SR2_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-sr2-sr3) | [protocol](companion_notes/depth_ladder/SR_Series_Settling_and_Refinement.md) |
| <a name="pmx"></a>**PMX**<!-- aka: PMX-PARFLM --> | SR2 plus **64 Poisson-mode wells** integrated exactly (`POISSON_MODES = 64`, `POISSON_WELLS_EXACT = True`), second order | 54.63 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm64_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm64_pmx16_sr2…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm64_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_PMX_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-pm64-pmx16-sr2) | [protocol](companion_notes/depth_ladder/Poisson_Mode_Wells_PM1_PMX.md) |
| <a name="fo-b-pmx"></a>**FO-b-PMX** | PMX trained first order (`FIRST_ORDER_OVERDAMPED = True`) | 54.02 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm64_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm64_pmx16_sr2_fob…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm64_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-PMX_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-pm64-pmx16-sr2-fob) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |
| <a name="pmx-k16"></a>**PMX-K16** | PMX with **16 wells** (`POISSON_MODES = 16`), second order | 54.24 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm16_pmx16_sr2…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_PM16-PMX16_on_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-pm16-pmx16-sr2) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |
| <a name="fo-b-pmx-k16"></a>**FO-b-PMX-K16** | PMX-K16 trained first order; protocol name FO-b-PM16-PMX16 | 53.73 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm16_pmx16_sr2_fob…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm16_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-PM16-PMX16_on_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-pm16-pmx16-sr2-fob) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |
| <a name="fo-b-pmx-k16-np"></a>**FO-b-PMX-K16-NP** | FO-b-PMX-K16 trained **without the pair force** (`PAIR_POTENTIAL = 'none'`; tag `…nophi…pm16_pmx16_sr2_fob…`) | 53.39 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…nophi…fob…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-PMX-K16-NP_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-nophi-pm16-pmx16-sr2-fob) | [protocol and result](companion_notes/productization/Stage3e_FO_b_PMX_K16_Without_Pair_Force.md) |
| <a name="pmx-k16-np"></a>**PMX-K16-NP** | PMX-K16 trained **without the pair force** (`PAIR_POTENTIAL = 'none'`; tag `…nophi…pm16_pmx16_sr2…`), second order; 0.06% below PMX-K16: in second order the pair force has no measurable value, in first order it costs 0.63% | 54.21 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…nophi…pm16_pmx16_sr2…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_PMX-K16-NP_0.5B_OWT_32500steps_output.txt), [training log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/training_log.jsonl) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-nophi-pm16-pmx16-sr2) | [protocol and result](companion_notes/productization/Stage3f_PMX_K16_Without_Pair_Force.md) |
| <a name="l8-pmx-k16-np"></a>**L8-PMX-K16-NP** | SR2-NP-L8 with the **16 exact wells** of PMX-K16-NP (`POISSON_MODES = 16`, `POISSON_WELLS_EXACT = True`, `LADDER_L = 8`; tag `…nophi_xilive_pm16_pmx16_sr2_L8probe…`); 76,600,361 parameters; do the wells pay at eight layers: 1.46% below SR2-NP-L8 (two layers: 7.35%), a head start that depth learns by step 3,000; decay gain 0.191 nats against 0.184; LW2 hit, LW1, LW3, LW4 miss | 48.55 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_PMX-K16-NP_0.5B_OWT_32500steps_output.txt) | — | [setup and result](companion_notes/depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md), [over training](companion_notes/depth_ladder/Wells_at_Eight_Layers_Over_Training.md) |
| <a name="l8-pmx-k16-np-2b"></a>**L8-PMX-K16-NP-2B** | [L8-PMX-K16-NP](#l8-pmx-k16-np) on the schedule of [SR2-NP-L8-2B](#sr2-np-l8-2b) (`LADDER_STEPS = 130_000`; settings `scaleup/run_settings/l8_pmx_k16_np_2b.py`; tag `…nophi_xilive_pm16_pmx16_sr2_st130000_L8probe…`); 76,600,361 parameters; screened on its mean lead over SR2-NP-L8-2B at the eleven evaluations from step 20,000 to 25,000, with a bar of 0.0165 nats: −0.0148 (standard error 0.0013), so stopped, at step 30,600, with full checkpoints at steps 25,000 and 30,000 that keep it resumable; removing the Poisson-mode wells costs +47% at step 25,000 and +73% at 30,000; LW5 and LW6 miss, LW7 and LW8 lapse. Book: §24.14 (`subsec:su-depth-2b`), §29.6 (`subsec:cm-substitution`) | — (stopped; 56.50 at step 30,000) | [screen](notebooks/conservative_arch/scaleup/results/wells_at_depth/lead_screen_l8pmx2b_output.txt), [wells off at step 25,000](notebooks/conservative_arch/scaleup/results/wells_at_depth/pm_static_landscape_l8pmx2b_step25000_output.txt) and [at 30,000](notebooks/conservative_arch/scaleup/results/wells_at_depth/pm_static_landscape_l8pmx2b_step30000_output.txt); the logs are on the card | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-pm16-pmx16-sr2-2b) | [plan, screen and calls](companion_notes/depth_ladder/L8_PMX_K16_NP_at_2B_and_4B.md) |
| <a name="pm2-pmx16"></a>**PM2-PMX16** | PMX with **2 wells** (`POISSON_MODES = 2`), second order | 54.71 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm2_pmx16_sr2…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_PM2-PMX16_on_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-pm2-pmx16-sr2) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |
| <a name="fo-b-pm2-pmx16"></a>**FO-b-PM2-PMX16** | PM2-PMX16 trained first order | 53.81 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm2_pmx16_sr2_fob…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_fob_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-PM2-PMX16_on_OWT_32500steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-pm2-pmx16-sr2-fob) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |

### TinyStories (16,250 steps plus 3,000 at the floor rate, 315M tokens)

Cell 0 adds `CORPUS = 'tinystories'`, `LADDER_STEPS = 16_250`,
`EXTRA_FLOOR_STEPS = 3_000`. SO-TS and FO-TS were trained to 16,250 steps
and then extended, so each has two logs.

| Arm | What it is: Cell 0 against the base | Settled PPL | Run folder and training log | Checkpoint | Scored in |
|---|---|---:|---|---|---|
| <a name="gpt2-ts"></a>**GPT-2-TS** | The **matched GPT-2** (d = 384, L = 8, 33.7M parameters) on the same tokens and schedule; notebook [`colab_matched_gpt2_baseline_openwebtext.ipynb`](notebooks/conservative_arch/scaleup/colab_matched_gpt2_baseline_openwebtext.ipynb) with `CORPUS = 'tinystories'` | 4.47 | [folder](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd_lr0p0012_st19250_sch16250_ts/), [log](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd_lr0p0012_st19250_sch16250_ts/matched_GPT2_TS_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-ts-d384-gpt2-matched) | [protocol](companion_notes/depth_ladder/Matched_GPT2_Baselines.md) |
| <a name="so-ts"></a>**SO-TS** | SR2 on TinyStories, **second order**, no wells; the base of this table | 5.16 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2…`), [log 1](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SO-TS_16250steps_output.txt), [log 2](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SO-TS_19250steps_ext_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-ts-d384-l2-none-norc-sr2) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |
| <a name="fo-ts"></a>**FO-TS** | SO-TS with the velocity reset where each layer begins (**FO-a**, `FIRST_ORDER_MEMORYLESS = True`); keeps the rotation within a layer | 5.13 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fo_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_fo…`), [log 1](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fo_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-TS_16250steps_output.txt), [log 2](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fo_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-TS_19250steps_ext_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-ts-d384-l2-none-norc-sr2-fo) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |
| <a name="fo-b-ts"></a>**FO-b-TS** | SO-TS trained as a true **first-order** gradient flow (**FO-b**) | 5.28 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_fob…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-noattn_SR2_on_TS_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-ts-d384-l2-none-norc-sr2-fob) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |
| <a name="pm2-ts"></a>**PM2-TS** | SO-TS plus **2 wells** (PM2-PMX16's settings), second order | 4.99 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm2_pmx16_sr2…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_PM2-PMX16_on_TS_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-ts-d384-l2-none-norc-pm2-pmx16-sr2) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |
| <a name="fo-b-pm2-ts"></a>**FO-b-PM2-TS** | PM2-TS trained first order | 4.96 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm2_pmx16_sr2_fob…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-PM2-PMX16_on_TS_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-ts-d384-l2-none-norc-pm2-pmx16-sr2-fob) | [protocol](companion_notes/depth_ladder/First_vs_Second_Order_Series.md) |

### Python code (CodeParrot; 16,250 steps plus 3,000 at the floor rate, 315M tokens)

Cell 0 adds `CORPUS = 'code'`, `LADDER_STEPS = 16_250`,
`EXTRA_FLOOR_STEPS = 3_000`. The copy split of every arm (where the gap
sits, by kind of token and by distance to an earlier occurrence) is in
[`results/copy_split_code/`](notebooks/conservative_arch/scaleup/results/copy_split_code/).

| Arm | What it is: Cell 0 against the base | Settled PPL | Run folder and training log | Checkpoint | Scored in |
|---|---|---:|---|---|---|
| <a name="gpt2-code"></a>**GPT-2-CODE** | The **matched GPT-2** on the same Python tokens and schedule; notebook [`colab_matched_gpt2_baseline_openwebtext.ipynb`](notebooks/conservative_arch/scaleup/colab_matched_gpt2_baseline_openwebtext.ipynb) with `CORPUS = 'code'` | 4.96 | [folder](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd_lr0p0012_st19250_sch16250_code/), [log](notebooks/conservative_arch/scaleup/results/gpt2_baseline_wsd_lr0p0012_st19250_sch16250_code/matched_GPT2_Code_19250steps_output.txt) | not published | [protocol](companion_notes/depth_ladder/Code_Set_First_vs_Second_Order.md) |
| <a name="so-code"></a>**SO-CODE** | SR2 on Python code, **second order**, no wells; the base of this table | 6.00 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_noattn-sr2_on_Code_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l2-none-norc-sr2) | [protocol](companion_notes/depth_ladder/Code_Set_First_vs_Second_Order.md) |
| <a name="fo-b-code"></a>**FO-b-CODE** | SO-CODE trained as a true **first-order** gradient flow (**FO-b**) | 6.55 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_fob…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-noattn-sr2_on_Code_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l2-none-norc-sr2-fob) | [protocol](companion_notes/depth_ladder/Code_Set_First_vs_Second_Order.md) |
| <a name="pm2-code"></a>**PM2-CODE** | SO-CODE plus **2 wells** (PM2-PMX16's settings), second order; with FO-b-PM2-CODE, the two-well pair C5 | 5.71 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm2_pmx16_sr2_st16250…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2-PM2-PMX16-on_Code_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l2-none-norc-pm2-pmx16-sr2) | [protocol](companion_notes/depth_ladder/Code_Set_First_vs_Second_Order.md) |
| <a name="fo-b-pm2-code"></a>**FO-b-PM2-CODE** | PM2-CODE trained as a true **first-order** gradient flow (**FO-b**); 1.6% ahead of PM2-CODE: CODE3, CODE4, CODE5 and MS5 hit | 5.62 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…pm2_pmx16_sr2_fob_st16250…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_pm2_pmx16_sr2_fob_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2-FO-b-PM2-PMX16-on_Code_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l2-none-norc-pm2-pmx16-sr2-fob) | [protocol](companion_notes/depth_ladder/Code_Set_First_vs_Second_Order.md) |
| <a name="fock-code"></a>**FOCK-CODE** | SO-CODE with the **register path** on (`REVERSE_CHANNEL = True`), second order; exploratory, outside MS5 | 5.66 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_vplive_xilive_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…xilive_sr2…`, no `norc`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_vplive_xilive_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_Fock-rc-noattn_on_Code_19250steps_output.txt) | not published | [protocol](companion_notes/depth_ladder/Code_Set_First_vs_Second_Order.md) |
| <a name="xi6-code"></a>**XI6-CODE** | SO-CODE with a **sixth content-routed context channel** (`XI_OVERRIDE = '6long'`), second order; exploratory, outside MS5; its layer-1 wells died ([root cause](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md)) | 8.55 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`xi6long_…dcvt6x8…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_XI6_on_Code_19250steps_output.txt) | not published | [protocol](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md) |
| <a name="xi6-code-wr"></a>**XI6-CODE-WR** | XI6-CODE plus the **well-reachability penalty** (`WELL_REACH_RHO = 3`); exploratory; layer 1 died again ([result](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md)) | 8.87 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_wr3l0p1_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…wr3l0p1…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_wr3l0p1_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_XI6-WR_on_Code_19250steps_output.txt) | not published | [protocol](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md) |
| <a name="dw-screen-a"></a>**DW-SCREEN-A** | XI6-CODE-WR plus **unit-norm context channels at V_θ's bank input** (`VTHETA_INPUT_UNIT_NORM = True`), V_θ at full speed; dead-wells screen A, screened to step 3,000 ([screen](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md)) and resumed to full length; layer 1 alive at the end, level with SO-CODE and screen B, with SO-CODE's refinement penalty ([result](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md)) | 5.95 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_wr3l0p1_vtun_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…wr3l0p1_vtun…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_wr3l0p1_vtun_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_XI6-WR-Scan_A_on_Code_19250steps_output.txt) (steps 3,001–19,250; the first 3,000 in [the screen's log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_wr3l0p1_vtun_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2probe_XI6-WR-Scan_A_on_Code_3000steps_output.txt)) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l2-none-norc-xi6long-sr2-wr3-vtun) | [protocol](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md) |
| <a name="dw-screen-b"></a>**DW-SCREEN-B** | XI6-CODE-WR plus **V_θ's learning rate × 0.25** (`VTHETA_LR_MULT = 0.25`); dead-wells screen B, screened to step 3,000 ([screen](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md)) and resumed to full length; layer 1 alive at the end, level with SO-CODE ([result](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md)) | 5.98 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_wr3l0p1_vtlr0p25_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…wr3l0p1_vtlr0p25…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_wr3l0p1_vtlr0p25_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_XI6-WR-Scan_B_on_Code_19250steps_output.txt) (steps 3,001–19,250; the first 3,000 in [the screen's log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi6long_topk16_dt32da16_mh4_aniso_dcvt6x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_wr3l0p1_vtlr0p25_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2probe_XI6-WR-Scan_B_on_Code_3000steps_output.txt)) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l2-none-norc-xi6long-sr2-wr3-vtlr0p25) | [protocol](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md) |
| <a name="so-code-vtlr"></a>**SO-CODE-VTLR** | SO-CODE plus **V_θ's learning rate × 0.25** (`VTHETA_LR_MULT = 0.25`), screen B's switch without the sixth channel; exploratory; the early lead of screen B is this switch's, and it ends +1.6% against SO-CODE ([result](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md)) | 6.09 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_vtlr0p25_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_st16250_vtlr0p25…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_vtlr0p25_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-WR-vth_lr=0.25_on_Code_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l2-none-norc-sr2-vtlr0p25) | [protocol](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md) |
| <a name="so-code-vtun"></a>**SO-CODE-VTUN** | SO-CODE plus **unit-norm context channels at V_θ's bank input** (`VTHETA_INPUT_UNIT_NORM = True`), screen A's switch without the sixth channel; exploratory; layer 1 alive, but it ends +5.8% against SO-CODE, so screen A's parity is the sixth channel making up for the switch ([result](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md)) | 6.34 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_vtun_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_st16250_vtun…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_vtun_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SO-VTUN_on_Code_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l2-none-norc-sr2-vtun) | [protocol](companion_notes/depth_ladder/Code_Dead_Wells_and_Screens.md) |
| <a name="l4-code"></a>**L4-CODE** | SO-CODE at **L = 4** (Δt = 2, T = 8 as at L = 2); exploratory; −8.5% against SO-CODE, the largest gain on code so far, and a general one: it closes 47% of SO-CODE's gap to GPT-2-CODE on every kind of target; no dead wells ([result](companion_notes/depth_ladder/Code_Depth_Runs.md)); its per-layer flow converges, 0.31 nats from the trained step, SO-CODE's 0.37 ([FLOW-R](companion_notes/depth_ladder/Code_Refinement_and_Router_Probes.md)) | 5.48 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L4probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt2_lr0p0012_noattn/) (`…sr2_st16250_L4probe…idt2…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L4probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt2_lr0p0012_noattn/L4_SO_on_Code_19250steps_output.txt) | [card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l4-none-norc-sr2) | [protocol](companion_notes/depth_ladder/Code_Depth_Runs.md) |
| <a name="l8-code"></a>**L8-CODE** | SO-CODE at **L = 8** (Δt = 1, T = 8), the matched GPT-2's depth; exploratory; −2.4% against L4-CODE, −10.7% against SO-CODE: the second doubling of depth buys about a quarter of the first; closes 60% of SO-CODE's gap to GPT-2-CODE; resetting the velocity costs +172%; many updates skipped on non-finite gradients over steps 1,400–3,600 ([result](companion_notes/depth_ladder/Code_Depth_Runs.md)) | 5.35 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…sr2_st16250_L8probe…lowrank_lr0p0012…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_SO_on_Code_19250steps_output.txt) | not published yet | [protocol](companion_notes/depth_ladder/Code_Depth_Runs.md) |
| <a name="k2-l8-code"></a>**K2-L8-CODE** | L8-CODE with **two V_θ wells** instead of eight (paired from step 0); exploratory; +5.8% against L8-CODE, +3.3% against L4-CODE, −5.5% against SO-CODE with 26.4 M fewer parameters; the gap to L8-CODE opened in the learning-rate decay; no skipped updates (L8-CODE's were tied to the eight-well bank); V_φ-force checkpoint, 3.5 s per step ([result](companion_notes/depth_ladder/Code_Depth_Runs.md)) | 5.67 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x2_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…dcvt5x2…L8probe…lowrank_lr0p0012…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x2_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_K2_SO_on_Code_19250steps_output.txt) | not published yet | [protocol](companion_notes/depth_ladder/Code_Depth_Runs.md) |
| <a name="sr4a-code"></a>**SR4a-CODE** | SO-CODE trained at **variable step counts**, N drawn from {2, 3, 4} at T = 8 (paired from step 0); +2.5% against SO-CODE at N = L; refines inside the trained range (N = 3 and 4 better than N = 2), not beyond it (N = 8 +1.39 nats); per-layer flow limit 0.84 nats (SO-CODE 0.37); VS1–VS3 hit, VS4–VS5 miss ([result](companion_notes/depth_ladder/SR_Series_Settling_and_Refinement.md)) | 6.14 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_vs234_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/) (`…sr2_vs234…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_vs234_st16250_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L4_SR4a_on_Code_19250steps_output.txt) | not published yet | [protocol](companion_notes/depth_ladder/SR_Series_Settling_and_Refinement.md) |
| <a name="k2-l8-r6-code"></a>**K2-L8-R6-CODE** | K2-L8-CODE with the wells' **rank 6** instead of 4 (paired from step 0); parameter-matched to GPT-2-CODE outside the embeddings (+2.3%); −2.2% against K2-L8-CODE (recovers 41% of what L8-CODE's six extra wells are worth, with 2.95 M parameters against 26.6 M), +3.4% against L8-CODE, +0.9% against L4-CODE, −7.6% against SO-CODE; +11.8% against GPT-2-CODE; participation ratio 4.87 of 6 under the binding Frobenius cap; per-layer flow limit 0.059 nats (rank 4 0.098, L8-CODE 0.035); freezing V_φ's top-k selection per layer leaves the refinement penalty unchanged, and dropping the router term costs nothing at N = 8 ([TKF-A](companion_notes/depth_ladder/Code_Refinement_and_Router_Probes.md)); R6-1, R6-4, R6-5 hit, R6-2, R6-3 miss ([result](companion_notes/depth_ladder/Code_Depth_Runs.md)) | 5.54 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x2_ar6_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…dcvt5x2_ar6…L8probe…lowrank_lr0p0012…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x2_ar6_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8_K2_R6_SO_on_Code_19250steps_output.txt) | not published yet | [protocol](companion_notes/depth_ladder/Code_Depth_Runs.md) |
| <a name="k2-l8-r6-vs-code"></a>**K2-L8-R6-VS-CODE** | K2-L8-R6-CODE trained at **N ∈ {8, 12, 16}** steps over T = 8 (drawn per optimizer step; paired from step 0, evaluated at N = 8); +0.020 nats against K2-L8-R6-CODE (+1.9%), level with K2-L8-CODE, +5.5% against L8-CODE; **the whole stack refines**: penalty within ±0.01 nats at every N from 8 to 16, the untrained 9–15 included, +0.038 at N = 24 and +0.081 at N = 32 (fixed-step K2-L8-R6-CODE +1.28 and +1.73), but not converging beyond 16 and failing below 8 (N = 6 +0.175); first launch failed (NaN gradient from step 1,000: the sqrt(w) backward at w = 0, fixed in `15c236d`), relaunched from step 500; per-layer flow limit 0.034 nats (fixed-step parent 0.059, L8-CODE 0.035); freezing V_φ's top-k selection per layer leaves the refinement penalty unchanged, and dropping the router term costs nothing at N = 8 ([TKF-A](companion_notes/depth_ladder/Code_Refinement_and_Router_Probes.md)); RV-1, RV-2, RV-3, RV-6 hit, RV-4 and RV-5 miss (both favourably) ([result](companion_notes/depth_ladder/Code_Depth_Runs.md)) | 5.65 | [folder](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x2_ar6_vtjoint_cgqk_norc_vplive_xilive_sr2_vs8-12-16_st16250_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/) (`…dcvt5x2_ar6…sr2_vs8-12-16…L8probe…`), [log](notebooks/conservative_arch/scaleup/results/cfc_baoab_code_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x2_ar6_vtjoint_cgqk_norc_vplive_xilive_sr2_vs8-12-16_st16250_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/L8-K2-R6-VS_on_Code_19250steps_output.txt) | [HF](https://huggingface.co/dimitarpg13/semsimula-ladder-live-code-d384-l8-none-norc-sr2-k2-r6-vs8-12-16) | [protocol](companion_notes/depth_ladder/Code_Depth_Runs.md) |

---

## Predictions and hypotheses

These are not experiment runs but testable claims and research
questions used throughout the paper.

### Predictions (P1–P4, §11)

| Code | Prediction |
|------|-----------|
| **P1** | Geodesic: hidden-state trajectories approximate near-geodesics |
| **P2** | Clustering: semantically related tokens cluster in potential wells |
| **P3** | Well depth: potential well depth correlates with attention mass |
| **P4** | Bound-state proximity: heavier tokens sit closer to trajectory centroid |

### Hypotheses (H1–H3, §13/§18)

| Code | Hypothesis |
|------|-----------|
| **H1** | Jacobi metric governs hidden-state geometry |
| **H2** | Overdamped regime: dynamics is effectively first-order |
| **H3** | Per-layer potential variation dominates over autonomous dynamics |

### Open questions (Q1–Q9, §19)

| Code | Question |
|------|---------|
| **Q1** | Is the hidden-state dynamics first-order or second-order? |
| **Q2** | Can the framework match attention-level PPL? |
| **Q3** | What is the optimal γ at scale? |
| **Q4** | Can Fock-space structure close the remaining PPL gap? |
| **Q5** | Does the F1 falsifier collapse prediction hold empirically? |
| **Q6** | (a) Can v3 operators be learned end-to-end? (b) Do they improve PPL? |
| **Q7** | Is the MCS upper bound tight? |
| **Q8** | Can the framework scale to GPT-2-level parameter counts? |
| **Q9** | Which hybrid design (a–d) is the right architecture for practice? |

---

## Overloaded codes

Some short codes are reused across different contexts. This table
disambiguates them.

| Code | Context 1 | Context 2 | Context 3 |
|------|-----------|-----------|-----------|
| **P1** | PARF Stage 1 cell (§17.8.2) | Hidden-state prediction (§11) | E8 inference grade (App A2) |
| **P1–P5** | PARF cells P1, P1.5, P1.6, P5 (§17) | FockPARF improvement sweep cells (notebook-only) | — |
| **M1–M4** | Experiment A dynamics models (§18.7) | — | — |
| **M1–M5** | Mass axioms (§12.1) | — | — |
| **H1–H3** | Dynamics hypotheses (§13, §18) | — | — |
| **H0–H6** | Hybrid SPLM experiment cells (§16) | — | — |
| **Q1–Q9** | Open research questions (§19) | — | — |
| **Q0–Q8** | QFT v2.1 experiment cells (§17c) | — | — |
| **E1** | Divergence diagnostic (§15.12) | Scalar-potential fit (§15.5) | — |
| **F2** | Falsifier programme (§9.7) | Dyck-2 arms F2-baseline etc. (§17c) | — |

---

## Other local-only notebooks

These notebooks have no Colab setup and no short experiment codes. They
run locally and auto-detect CUDA/MPS/CPU.

| Notebook | Path | Description |
|----------|------|-------------|
| e_init_validation | `notebooks/e_init/e_init_validation.ipynb` | Forward integration of Euler–Lagrange from GPT-2 first-block initial conditions |
| pythia_tangential_acceleration | `notebooks/cross_model/pythia_tangential_acceleration.ipynb` | Cross-model tangential acceleration test (GPT-2 vs Pythia-160M) |
| energy_landscape_validation | `notebooks/stp_loss/energy_landscape_validation.ipynb` | Gaussian-well energy landscape hypothesis validation |
| energy_landscape_validation_executed | `notebooks/stp_loss/energy_landscape_validation_executed.ipynb` | Same as above with frozen execution outputs |

---

## Reproducing the paper's experiments

This section contains step-by-step reproduction commands for every experiment in the paper.
See the [README.md](README.md) for prerequisites (clone, venv, dependencies, Git LFS).

### 0. Prerequisites

```bash
# 1. Clone and enter the repository
git clone https://github.com/dimitarpg13/semsimula-paper.git
cd semsimula-paper

# 2. Create and activate a Python 3.10+ virtual environment
python -m venv .venv && source .venv/bin/activate   # Linux / macOS
# python -m venv .venv && .venv\Scripts\activate    # Windows

# 3. Install dependencies
pip install -r requirements.txt
# For GPU training, replace the torch line first:
#   pip install torch==2.2.2+cu121 --index-url https://download.pytorch.org/whl/cu121

# 4. Pull Git LFS artefacts (PNG figures, NPZ result archives, NPY surprisal
#    tensors, GIF landscape rotations). Note: as of the v3 release no model
#    checkpoints or trajectory pickles are shipped -- see the "Checkpoint
#    policy" notice at the top of this README.
git lfs pull
```

All results committed to this repository were produced on a **MacBook Pro,
Intel Core i9 2.3 GHz (8-core), 64 GB RAM**, running Python 3.12.11,
between 18 April and 25 April 2026. GPU is **not required**; every script
runs on CPU (or MPS on Apple Silicon). The shipped `results/` artefacts
mean that any figure in the paper can be replotted without retraining.

---

### §13 — descriptive experiments (Results 1–5)

```bash
# Results 1–4 and Figures 4–6: STP–acceleration identity and
# Gaussian-well analysis on GPT-2 small.
jupyter lab notebooks/stp_loss/energy_landscape_validation.ipynb
# Static rendering with all outputs pre-executed:
#   notebooks/stp_loss/energy_landscape_validation_executed.ipynb

# Result 5: cross-architecture replication on GPT-2 small + Pythia-160M.
jupyter lab notebooks/cross_model/pythia_tangential_acceleration.ipynb
```

Expected runtime: **5–15 minutes** per notebook on the reference hardware
(GPT-2 small hidden-state extraction over a ~200-sentence corpus is the
bottleneck; the Pythia notebook adds a second model load).

---

### §14.1 — negative-results chain on attention transformers (E1–E5)

```bash
# Baseline Gaussian-well E-init on GPT-2 (prerequisite for E1–E5):
jupyter lab notebooks/e_init/e_init_validation.ipynb

# E1 (damping sweep) + E2 (first-order gradient flow):
python notebooks/e_init/extended_gamma_and_first_order.py

# E3 (seven scalar-well functional forms):
python notebooks/e_init/well_functional_form_comparison.py

# E4 (linear Helmholtz position-coupled skew augmentation):
python notebooks/e_init/helmholtz_curl_augmented.py

# E5 (velocity-coupled gauge, constant / affine-rank-1 / affine-rank-2):
python notebooks/e_init/velocity_coupled_gauge.py
```

See [`notebooks/e_init/README.md`](notebooks/e_init/README.md) for the
exact command sequence and the mapping from experiment IDs E1–E5 to
scripts. Each script writes a markdown summary, an `.npz` result archive,
and one or more figures to `notebooks/e_init/results/`.

Expected runtime: **2–10 minutes** per script on the reference hardware.

---

### §14.2 ff. and Appendix A — prescriptive experiments (SPLM pipeline)

The full end-to-end pipeline is documented step by step in
[`notebooks/conservative_arch/README.md`](notebooks/conservative_arch/README.md).
The quick summary:

```bash
cd notebooks/conservative_arch

# 1. Train SPLM and the scale-matched attention baseline
python train_splm.py
python train_matched.py

# 2. Extract hidden-state trajectories from all three models
python trajectory_extraction.py          # SPLM
python extract_matched_baseline.py       # matched GPT-2
python extract_gpt2_baseline.py          # pretrained GPT-2 small

# 3. Run the full diagnostic suite
python shared_potential_fit.py           # strict shared-V_psi separator
python jacobian_symmetry.py              # velocity-aware Jacobian-symmetry test
python sharedV_capacity_sweep.py         # 6-config V_psi capacity band
python splm_oracle_fit.py                # oracle upper bound (SPLM's own V_theta)
python token_direction_fit.py            # token-direction replication

# 4. Produce paper figures
python plot_three_way_comparison.py      # Fig. 8: SPLM / matched / pretrained GPT-2
python plot_token_vs_layer_three_way.py  # token-direction two-panel figure
python plot_sharedV_comparison.py        # shared-V_psi profile plot
```

**Note (v3 release, May 2026):** earlier releases shipped the
checkpoint files (`*.pt`) and trajectory pickles (`*.pkl`) via Git
LFS, which made it possible to skip steps 1–2 and run steps 3–4 in
~5 minutes. As of v3 those artefacts are no longer shipped (see the
*Checkpoint policy* notice at the top of this README); the full
pipeline must be re-run end-to-end. Total **~35–45 minutes** (SPLM
~20 min, matched baseline ~15 min, extraction ~5 min, diagnostics
~5 min) on the reference hardware. The training logs, summary
markdown, and loss-curve PNGs remain committed and back the
quantitative claims that depend on the historical (v2-buggy) runs;
the v3 paper documents which of those numbers survive the leak fix
and which are flagged as casualties of the bug.

#### SARF-faithful ablation (§14.13)

```bash
cd sarf_variant
python train_splm_sarf.py
python trajectory_extraction_sarf.py
python compare.py
# Re-runs shared_potential_fit.py and token_direction_fit.py from the
# parent directory automatically; outputs go to ../results/.
```

#### Per-token semantic-mass ablation (§14.14)

```bash
cd sarf_mass_variant
python compute_unigram_frequencies.py    # build frozen surprisal lookup (once)
python train_splm_sarf_mass.py --mass-mode global
python train_splm_sarf_mass.py --mass-mode embed_head
python train_splm_sarf_mass.py --mass-mode logfreq
python trajectory_extraction_sarf_mass.py
python compare.py
```

#### Attractor analysis (§14.15)

```bash
cd attractor_analysis
python attractor_extraction.py --mode gradient    # Adam descent on V_theta
python attractor_extraction.py --mode dynamical   # damped Euler from random seeds
python compare_landscapes_3d.py                    # Euler-vs-Verlet 3D comparison
python train_with_snapshots.py                     # retrain with log-spaced checkpoints
python render_training_evolution.py                # seven-panel landscape-evolution grid
```

See [`notebooks/conservative_arch/attractor_analysis/README.md`](notebooks/conservative_arch/attractor_analysis/README.md)
for the per-prompt JSON/PNG/MD output catalogue.

#### Energetic-minima alternatives (F5 of §14.17)

```bash
cd energetic_minima
python train.py --variant ln   # LayerNorm-after-step
python train.py --variant sg   # scale-gauge regulariser
python train.py --variant gm   # Gaussian-mixture V_theta head
bash run_attractor_pipeline.sh  # attractor extraction over all four checkpoints
python compare.py               # produces results/comparison_report.md
python make_compare_figure.py   # produces results/landscape3d_compare_four_variants_dialogue.png
```

See [`notebooks/conservative_arch/energetic_minima/README.md`](notebooks/conservative_arch/energetic_minima/README.md)
for variant flags, training schedule, and expected outputs.

#### Multi-seed variance harness (E1 of `Next_Model_Experiments_for_SPLM.md`)

```bash
cd notebooks/conservative_arch

# 0. (Once) Precompute the surprisal lookup table for SPLM logfreq mass.
python sarf_mass_variant/compute_unigram_frequencies.py

# 1. Smoke test (single seed, ~1-2 minutes total).
python multi_seed/multi_seed_runner.py \
    --mode smoke --n-seeds 1 --models splm_sarfmass_logfreq

# 2. E1 production: 5 seeds x 3 models on Tiny Shakespeare
#    (~7-8 hours wall-clock on Apple MPS; runs sequentially).
python multi_seed/multi_seed_runner.py \
    --mode shakespeare --n-seeds 5 \
    --models splm_em_ln,splm_sarfmass_logfreq,matched_baseline

# 3. Aggregate logs into report + overlay plots + divergence diagnostic.
python multi_seed/multi_seed_aggregator.py --tag E1_shakespeare
python multi_seed/e1_divergence_diagnostic.py --tag E1_shakespeare
```

The shipped `results/E1_shakespeare/` includes 13 per-seed training
logs (JSONL + summary markdown) and loss-curve PNGs (5 seeds for
`matched_baseline` and `splm_em_ln`, 3 for `splm_sarfmass_logfreq`
before the divergence-rate diagnostic short-circuited the sweep), plus
the curated [`E1_report.md`](notebooks/conservative_arch/multi_seed/results/E1_shakespeare/E1_report.md)
narrative. **Per-seed `*.pt` checkpoints are not shipped** as of the
v3 release (see the *Checkpoint policy* notice at the top of this
README) — re-run step 2 above to regenerate them. Re-running step 3
alone, however, *does* reproduce the mean / std / Welch-t table and
the overlay figures from the shipped per-seed JSONL training logs in
**~20 seconds**, since the aggregator and the divergence diagnostic
only read the logs (not the checkpoints). See
[`notebooks/conservative_arch/multi_seed/README.md`](notebooks/conservative_arch/multi_seed/README.md)
for the model-spec interface and the recipe for adding new variants
(E2 width sweep, E3 integrator ablation, etc.).

#### Energy-drift diagnostic (E3 of `Next_Model_Experiments_for_SPLM.md`)

The production E3 comparison is `parent_euler_L8` × `verlet_L16_dt05` ×
`em_ln_L8_seed0` (LayerNorm-after-step SPLM, val ppl 88.63 at seed 0,
the production-best variant of the multi-seed E1 sweep). The originally
planned `sarfmass logfreq` (no-LN) column is omitted: E1 multi-seed
falsified its stability (2/3 NaN-divergent seeds), so a single-seed
energy trace from it is not representative.

> **Note (v3 release).** As of the v3 release the three SPLM
> checkpoints referenced below are *not* shipped (see the *Checkpoint
> policy* notice at the top of this README). To re-run the E3
> diagnostic from scratch, first regenerate the relevant checkpoints
> by running the appropriate `train_*.py` scripts under
> `notebooks/conservative_arch/`,
> `notebooks/conservative_arch/symplectic_variant/`, and
> `notebooks/conservative_arch/multi_seed/multi_seed_runner.py`
> (`splm_em_ln` model spec, seed 0). The example commands below
> assume the regenerated checkpoint paths.

```bash
cd notebooks/conservative_arch

# 1. Extract energy states for the three production SPLM checkpoints
#    (must be regenerated locally; see the v3 note above).
python energy_drift/extract_energy_states.py \
    --variant euler \
    --ckpt results/splm_shakespeare_ckpt_latest.pt \
    --label splm_euler_L8 \
    --out_npz energy_drift/results/splm_euler_L8.npz

python energy_drift/extract_energy_states.py \
    --variant symplectic \
    --ckpt symplectic_variant/results/splm_sym_logfreq_shakespeare_L16_dt05_ckpt_latest.pt \
    --label splm_verlet_L16_dt05 \
    --logfreq sarf_mass_variant/results/logfreq_surprisal.npy \
    --out_npz energy_drift/results/splm_verlet_L16_dt05.npz

python energy_drift/extract_energy_states.py \
    --variant em_ln \
    --ckpt multi_seed/results/E1_shakespeare/splm_em_ln/seed_0/em_ln_shakespeare_ckpt_latest.pt \
    --label splm_em_ln_L8_seed0 \
    --logfreq sarf_mass_variant/results/logfreq_surprisal.npy \
    --out_npz energy_drift/results/splm_em_ln_L8_seed0.npz

# 2. Cross-variant comparison: drift slope, oscillation bandwidth,
#    overlay plots of H_l, kinetic, and potential per layer.
python energy_drift/energy_drift_diagnostic.py \
    --inputs splm_euler_L8.npz,splm_verlet_L16_dt05.npz,splm_em_ln_L8_seed0.npz \
    --tag E3_splm_em_ln_compare
```

The full pipeline finishes in under three minutes on MPS. The diagnostic
is forward-pass-only on existing checkpoints; no retraining is required.
See
[`notebooks/conservative_arch/energy_drift/README.md`](notebooks/conservative_arch/energy_drift/README.md)
for the variant flags, the expected drift signatures for each
integrator, the production-result interpretation, and the relationship
to `shared_potential_fit.py` and `attractor_analysis/`. If you want to
run the diagnostic on the original `sarfmass logfreq` no-LN checkpoint
as an ablation, the syntax is documented in the in-folder README; any
conclusion drawn from such a single-seed run must be qualified by the
E1 multi-seed instability finding.

---

### v3 — leak-correction audit and the R6 ladder

The v3 paper revision (May 2026) adds a regression-tested causality
audit, a leak-corrected re-evaluation of every v2 SPLM checkpoint, a
leak-corrected single-channel pilot, an information-bottleneck
programme over the multi-channel-ξ basis (the *R6 ladder*: K-EMA /
log-spaced K-EMA / HiPPO-LegT / learnable-Δ HiPPO / S4D), and
leak-free 3-seed retrains of the v2 SPLM-1 first-order ablation
and the controlled-$\gamma$ damping sweep — both of whose v2
absolute and paired numbers do not survive the leak-fix (see the
*v3 leak-correction and information-bottleneck programme* table
above). The full programme is documented in
[`companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md`](companion_notes/Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md);
the audit framework is documented in
[`companion_notes/Causal_Leak_in_SPLM_Integrate_Bug_and_Fix.md`](companion_notes/Causal_Leak_in_SPLM_Integrate_Bug_and_Fix.md).
Quick-start commands:

```bash
cd notebooks/conservative_arch

# 1. Causality regression test (≤ 5 s; runs on every model variant
#    registered in the file — fails loudly if a future change
#    re-introduces the v2 leak).
python causal_probe.py --strict

# 2. Leak-free re-evaluation of any v2 SPLM checkpoint
#    (closed-loop, fixed-graph; produces (PPL_buggy, PPL_fixed)).
python eval_ppl_under_fix.py \
    --ckpt scaleup/results/multixi_buggy_2k/em_ln_multixi_tinystories_ckpt_latest.pt

# 3. Leak-corrected single-channel SPLM pilot on TinyStories
#    (~30 min on Apple MPS; ~10 min on a single A100).
python post_fixed_pilot.py

# 4. R6 ladder pilots (~30 min – 4 h each on Apple MPS, depending on
#    cell — see `scaleup/README.md` for per-cell runtimes).
python scaleup/train_splm_em_ln_multixi_scaleup.py        \
    --xi-channels 4 --xi-alpha-init-mode log_spaced       \
    --xi-tau-max 100  --tag multixi_pilot_logspaced_taumax100   # R6.h.1
python scaleup/train_splm_em_ln_multixi_hippo_scaleup.py  \
    --xi-channels 4 --tag multihippo_pilot_fixed                # R6.a
python scaleup/train_splm_em_ln_multixi_hippo_scaleup.py  \
    --xi-channels 4 --learnable-dt --tag multihippo_pilot_learndt   # R6.e
python scaleup/train_splm_em_ln_multixi_s4d_scaleup.py    \
    --xi-channels 4 --xi-eigval-init legt --tag multis4d_pilot_legtinit  # R6.i

# 5. Forensic re-eval of the buggy SPLM-1 / SPLM-2 ckpts under the
#    corrected integrator (loads the v2 ckpts, runs them through
#    causal_force=True; reports asymmetric inflation 3.89× / 14.83×
#    and predicts the asymmetric collapse the leak-free retrain
#    in step 6 confirms).
python first_order_ablation/splm1_leakfree_re_eval.py \
    --out-md   first_order_ablation/results/LEAKFREE_RE_EVAL.md \
    --out-json first_order_ablation/results/leakfree_re_eval.json

# 6. Leak-free 3-seed retrains of the v2 ablation grid:
#      (a) SPLM-1 vs SPLM-2 6-cell at γ=0.30 (~3 h 12 min on MPS)
#      (b) γ-sweep 9-cell at γ ∈ {0.00, 0.10, 0.85} (~4 h 47 min on MPS)
#    Combined with the existing γ=0.30 leak-free 3-seed retrain from
#    (a) above, (b) gives a 4-point leak-free U-curve that puts the
#    new γ* at 0.10 (vs the buggy γ* = 0.30); see the
#    *v3 leak-correction* paragraph above for the full headline.
bash first_order_ablation/scripts/run_ablation_leakfree.sh
bash ln_damping_sweep/scripts/run_gamma_sweep_leakfree.sh
# Per-cell artefacts land under
#   first_order_ablation/results/{splm1_leakfree,splm2_gamma0p30_leakfree}/
#   ln_damping_sweep/results/leakfree_3seed/gamma{0p00,0p10,0p85}/
# (training logs + summary mds + loss-curve PNGs; per-cell .pt
#  checkpoints are .gitignored and stay local-only).

# 7. S=5 confirmation sweep. Refine the γ-grid to {0.05, 0.10, 0.15,
#    0.20} at 5 paired SPLM-1/SPLM-2 seeds per γ to firmly establish
#    or refute the +4.71-PPL second-order lift from step 6 against
#    the pre-registered Δ_min = 5.0 PPL. Reuses the leak-free 3-seed
#    γ=0.10 cells from step 6 above; runs ~11 h of wall-clock on MPS
#    for the remaining 16 cells.
bash ln_damping_sweep/scripts/run_confirmation_5seed_sweep.sh
python ln_damping_sweep/aggregate_confirmation_5seed.py
# Per-cell artefacts land under
#   ln_damping_sweep/results/leakfree_5seed_confirmation/gamma{0p05,...,0p20}/seed{0..4}/
# Aggregated paired-t / d_z / sign-consistency table:
#   ln_damping_sweep/results/leakfree_5seed_confirmation/RESULTS_CONFIRMATION_S5.md
#   ln_damping_sweep/results/leakfree_5seed_confirmation/results_confirmation_s5.json

# 8. Tier 0.5 — γ*-prediction reanchored on a leak-corrected ckpt.
#    Runs the four-estimator framework of
#    companion_notes/Determining_optimal_gamma_for_SPLM.md on a
#    leak-free SPLM-2 checkpoint at the inference-optimal γ = 0.10.
#    Validates the *resonance-predictor double success*: the same
#    closed form predicts both v2 buggy γ* = 0.30 and leak-free
#    γ* = 0.10, with only ρ shifting (0.18 → 0.565).
python scaleup/gamma_transfer/predict_gamma_hessian.py \
    --ckpt ln_damping_sweep/results/leakfree_3seed/gamma0p10/seed0/splm_em_ln_shakespeare_gamma0p10_seed0_ckpt_latest.pt \
    --mode shakespeare \
    --tag leakfree_gamma0p10_seed0
# Output: scaleup/gamma_transfer/results/leakfree_gamma0p10_seed0/predict_gamma_summary.md
#       + scaleup/gamma_transfer/results/leakfree_gamma0p10_seed0/predict_gamma.json

# 9. Tier 0.6 — shared-potential separator on a leak-corrected ckpt.
#    Re-fits the §14.7 separator regression on a leak-free em_ln
#    checkpoint (the same Tier-0.5 ckpt). Yields median per-layer
#    test R^2 = 0.949, range [0.925, 0.960] — *higher* than the v2
#    buggy R^2 = 0.90. Used to fill the placeholders in TMLR1 §A.3.3.
python energetic_minima/trajectory_extraction_em_ln.py \
    --ckpt ln_damping_sweep/results/leakfree_3seed/gamma0p10/seed0/splm_em_ln_shakespeare_gamma0p10_seed0_ckpt_latest.pt \
    --tag em_ln_leakfree_gamma0p10_seed0
python shared_potential_fit.py \
    --traj results/splm_em_ln_leakfree_gamma0p10_seed0.trajectories.pkl \
    --tag em_ln_leakfree_gamma0p10_seed0
# Output: results/sharedV_em_ln_leakfree_gamma0p10_seed0_{fig.png, results.npz, summary.md}

# 10. Tier 1 / Tier 2a–b / Tier 3a–b retrains of the energetic-minima
#     alternatives + attractor extractions on leak-free ckpts.
#     Tier 1 — leak-free fixed-γ=0.10 attractor (~5 min on CPU):
python attractor_analysis/attractor_extraction.py \
    --ckpt ln_damping_sweep/results/leakfree_3seed/gamma0p10/seed0/splm_em_ln_shakespeare_gamma0p10_seed0_ckpt_latest.pt \
    --tag em_ln_leakfree_gamma0p10_seed0 \
    --mode dynamical --device cpu --seed 0
#     Tier 2a + 3a + 3b — em_ln / em_sg / em_gm leak-free retrains
#     on Tiny Shakespeare (~3 h on Apple MPS):
bash energetic_minima/scripts/run_leakfree_tiers_2_3.sh
#     Tier 2b — attractor extraction on the em_ln free-γ ckpt
#     produced by Tier 2a (~5 min on CPU):
bash energetic_minima/scripts/run_tier2b_attractor.sh
#     Cross-variant 4-way comparison + 3D landscape grid:
bash energetic_minima/run_attractor_pipeline.sh
python energetic_minima/compare.py
python energetic_minima/make_compare_figure.py
# Per-tier artefacts land under
#   attractor_analysis/results/attractors_em_ln_leakfree_gamma0p10_seed0_*  (Tier 1)
#   energetic_minima/results/em_{ln, sg_lam1e-03, gm_K64}_shakespeare_*     (Tiers 2a, 3a, 3b)
#   attractor_analysis/results/attractors_em_ln_leakfree_freegamma_seed0_*  (Tier 2b)
#   attractor_analysis/results/attractors_em_{ln, sg, gm}_*                 (pipeline n_sim_steps=8)
#   energetic_minima/results/comparison_{report.md, table.json}
#   energetic_minima/results/landscape3d_compare_four_variants_dialogue.png
# Canonical synthesis report:
#   energetic_minima/results/leakfree_tiers_2_3_summary.md

# 11. Information-theoretic diagnostics on a trained ξ trajectory:
#     pairwise correlation matrix, mean off-diagonal |corr|,
#     total correlation TC, entropy-power K_eff. Same script for
#     every R6-ladder variant — dispatched on the checkpoint config.
python multixi/diagnose_xi_channel_correlations.py \
    --ckpt scaleup/results/multihippo_pilot_learndt/em_ln_multixi_hippo_tinystories_ckpt_latest.pt
```

Output: each pilot writes a per-step training log, val\_ppl trajectory,
and a final-summary `.md` to `scaleup/results/<tag>/`. The
`diagnose_xi_channel_correlations.py` script writes a
`channel_correlations.json` next to the checkpoint and an overlay PNG
of the K×K correlation matrix; these are the source of the
`mean |corr|`, `TC`, and `K_eff/K` numbers in the §14 R6-ladder table
of the paper. Steps 5–10 land their own report markdowns
([`LEAKFREE_RE_EVAL.md`](notebooks/conservative_arch/first_order_ablation/results/LEAKFREE_RE_EVAL.md),
[`RESULTS_LEAKFREE.md`](notebooks/conservative_arch/first_order_ablation/results/RESULTS_LEAKFREE.md),
[`RESULTS_LEAKFREE_GAMMA_SWEEP.md`](notebooks/conservative_arch/ln_damping_sweep/results/RESULTS_LEAKFREE_GAMMA_SWEEP.md),
[`RESULTS_CONFIRMATION_S5.md`](notebooks/conservative_arch/ln_damping_sweep/results/leakfree_5seed_confirmation/RESULTS_CONFIRMATION_S5.md),
[`predict_gamma_summary.md`](notebooks/conservative_arch/scaleup/gamma_transfer/results/leakfree_gamma0p10_seed0/predict_gamma_summary.md),
[`sharedV_em_ln_leakfree_gamma0p10_seed0_summary.md`](notebooks/conservative_arch/results/sharedV_em_ln_leakfree_gamma0p10_seed0_summary.md),
[`leakfree_tiers_2_3_summary.md`](notebooks/conservative_arch/energetic_minima/results/leakfree_tiers_2_3_summary.md))
that the v3 paper's §15 leak-free addenda and the prospective TMLR1
paper's §A.3 leak-correction note cite directly.

---

### §17 — PARFLM and FockPARFLM experiments

The PARFLM (Property-Attractive-Repulsive Force Language Model) adds a
learnable pairwise potential $V_\phi$ on top of the SPLM's single-particle
$V_\theta$. The FockPARFLM further augments this with Fock-space
creation/annihilation registers to reach context-free expressivity.

```bash
cd notebooks/conservative_arch

# --- Shakespeare-scale PARF prototyping (P1–P5, ~5 min each on CPU/MPS) ---
# P1 dense structural V_phi:
python parf/train_parf.py --v-phi-kind structural --seed 0
# P5 winner — Gumbel-softmax sparse k=4:
python parf/train_parf.py --v-phi-kind structural --sparse-top-k 4 --seed 0

# --- P6 V_phi channel diagnostic on any trained PARF checkpoint ---
python parf/diagnostics/diagnose_v_phi_channels.py \
    --ckpt parf/results/structural_sparse/seed0_k4/ckpt.pt

# --- P10 TinyStories ladder (A100/H100 on Google Colab) ---
# Open parf/scripts/p10_tinystories_a100_h100.ipynb, set CELL='P10h',
# and run all cells.  Artefacts route to GDrive under
# semsimula_parflm/p10_tinystories/P10h/seed0/.

# --- FockPARFLM: Dyck_2 expressivity falsifier (Phase 1, local MPS/CPU) ---
OMP_NUM_THREADS=1 python parf/train_fock_parf.py \
    --corpus dyck --arch fock --discipline stack \
    --d 64 --L 4 --M 16 --steps 4000 --seed 0
# Baseline comparison (same scale, no registers):
OMP_NUM_THREADS=1 python parf/train_fock_parf.py \
    --corpus dyck --arch parflm \
    --d 64 --L 4 --steps 4000 --seed 0
```

**P10 results (committed training logs):**

| Cell | Val PPL (best) | What it tests |
| ---- | -------------- | ------------- |
| P10a | 32.60 | Anchor — broke the SPLM em\_ln 33.55 wall |
| P10e | 31.12 | V\_φ capacity ablation (4× wider V\_φ) |
| P10f | 28.67 | V\_θ ceiling test (v\_hidden 1024 → 2048) |
| P10g | 26.42 | Training-budget disambiguator (16k steps) |
| **P10h** | **26.43** | **Corpus scale-up (5M → 20M tokens) — architectural ceiling confirmed** |

**FockPARFLM Dyck₂ falsifier (Phase 1, seed 0):**

| Arm | Val PPL | Deep-test acc. (depth 5–12) |
| --- | ------- | --------------------------- |
| PARFLM baseline (no registers) | 3.50 | 37.9% |
| FockPARFLM (bag, M=16) | 3.57 | 37.4% |
| FockPARFLM (LIFO stack, M=16) | **3.43** | **39.2%** |

Design documents:
[`companion_notes/PARF_Augmented_SPLM_Architecture_v2.md`](companion_notes/PARF_Augmented_SPLM_Architecture_v2.md),
[`companion_notes/PARF-SPLM_Path_Forward_and_Experiments.md`](companion_notes/PARF-SPLM_Path_Forward_and_Experiments.md),
[`companion_notes/Augmenting_PARFLM_to_handle_MCS_Languages.md`](companion_notes/Augmenting_PARFLM_to_handle_MCS_Languages.md).

**Fock v2.1 routing-fix (B1+B2+B3) — best SPLM-family result (PPL 9.30):**

```bash
# Open colab_fock_v21_routing_fix.ipynb, set CELL to the desired arm,
# and run all cells.  Artefacts route to GDrive under
# semsimula_fock_v21_routing_fix/<arm_tag>/.
# Locally: results land under
# notebooks/conservative_arch/scaleup/results/semsimula_fock_v21_routing_fix/
```

**Fock Attention direct exchange (Route 2):**

```bash
# Open colab_fock_attention_h128.ipynb, set CELL to the desired arm,
# and run all cells.  Artefacts route to GDrive under
# semsimula_fock_attention_h128/<arm_tag>/.
# Locally: results land under
# notebooks/conservative_arch/scaleup/results/semsimula_fock_attention_h128/
```

**Controlled-conservativity diagnostic (CONS1–5):**

```bash
cd notebooks/conservative_arch/parf

# Run the 5-arm diagnostic on the trained v2.1 checkpoint.
# Replace <CHECKPOINT_PATH> with the path to the
# v21_tau_perK_ortho ckpt_latest.pt file.
python conservativity_diagnostic.py \
    --checkpoint <CHECKPOINT_PATH> \
    --output-dir results/conservativity_v21
# Produces: arm{1..5}_*.png, conservativity_report.json,
#           conservativity_summary.md
```

---

