# A Leak Verdict from TF32 Rounding: the Relocation Probe at Step 85,000

**What this note is.** At step 85,000 the in-training causality audit of the SR2-NP-L8-2B trunk returned LEAK, the first non-clean verdict in 18 audits. The failing statistic was the target-relocation gap, $\tau = -1.37 \times 10^{-3}$ nats, outside the two-sided tolerance $10^{-3}$ in the direction a leak cannot produce; every other probe read exactly 0. A CPU rerun of the same audit on the step-88,843 checkpoint, in float32 and in float64, shows that the gap shrinks with the arithmetic's unit roundoff, by the ratio of the two formats' roundoffs to within a few per cent: it is rounding, not a dependence on the future. The A100 ran the audit's matrix products in TF32, whose roundoff is 8,192 times float32's. The remedy, in the SCAF library, runs the audit with TF32 off and makes the relocation verdict one-sided. The first audit with it, on the GPU at step 90,000, reads $\tau = -2.38 \times 10^{-7}$, one float32 step, and costs no measurable time. Written 2026-12-07.

## Contents

- [1. The alarm](#1-the-alarm)
- [2. Definitions](#2-definitions)
- [3. The question, and why float64 decides it](#3-the-question-and-why-float64-decides-it)
- [4. The test](#4-the-test)
- [5. Results](#5-results)
- [6. Why the GPU read a gap of 1e-3](#6-why-the-gpu-read-a-gap-of-1e-3)
- [7. The remedy](#7-the-remedy)
- [8. The first audit with the remedy](#8-the-first-audit-with-the-remedy)
- [9. What it means, and the limits](#9-what-it-means-and-the-limits)
- [10. Files](#10-files)

---

## 1. The alarm

Cell 6 of the ladder notebook runs SCAF's `LeakMonitor` every 5,000 steps on the live model ([Framework_for_Causal_Analysis_SemSimula_Models.md](../Framework_for_Causal_Analysis_SemSimula_Models.md) describes the framework). On the SR2-NP-L8-2B trunk the audits from step 5,000 to 80,000 were all CLEAN. At step 85,000 (session 3, A100, 2026-12-07) the record read:

| statistic | value at 85,000 |
| --- | --- |
| verdict | LEAK |
| relocation gap, nats | -1.367e-3 |
| standard and honest NLL | 3.9113 and 3.9099 |
| future perturbation, largest logit change | 0.0 |
| geometry, tier A largest cosine change and tier B crossing rate | 0.0 and 0.0 |
| latent leak | no |
| controls | pass |

Only the relocation probe failed, and in the direction that favours the honest pass. Cell 6's own causal probe and the trained leak probe (at step 80,000) were clean as well.

## 2. Definitions

**Definition 1 (the relocation gap).** The probe draws $n = 4$ sequences of $T = 512$ tokens from the OpenWebText validation tokens and picks 16 target positions spread evenly from 128 to 510. For sequence $b$ and target position $t$ it scores the next token $x_{t+1}$ twice: from the logits at position $t$ of a forward pass over the whole sequence (standard), and from the logits at position $t$ of a forward pass over $x_0, \dots, x_t$ only (honest). With $\ell$ the negative log-likelihood of $x_{t+1}$, the gap is the mean over the 64 rows:

$$\tau = \frac{1}{64} \sum_{b,t} \Big(\ell_{b,t}^{\mathrm{hon}} - \ell_{b,t}^{\mathrm{std}}\Big).$$

The code is `TargetRelocationProbe` in `semsimula-scaf` (`src/scaf/probes/target_relocation.py`); Cell 6 arms the monitor with the library's defaults except `micro_batch = 2`.

**Definition 2 (the verdict).** Until commit `bda41f4` of `semsimula-scaf` the probe passed when $|\tau| \le 10^{-3}$. Since then it passes when $\tau \le 10^{-3}$ (§7).

**Why a leak makes the gap positive.** The standard pass has the future tokens in its input and the honest pass does not. If the logits at position $t$ use any of them, the standard pass gains information and its NLL falls, so $\tau \gt 0$. A negative gap means the future-blind pass did better, which no leak produces.

**Definition 3 (the unit roundoff).** For a floating-point format with $p$ bits of significand, counting the implicit bit, the unit roundoff is $u = 2^{-p}$: the largest relative error of rounding a real number. Float64 has $u_{64} = 2^{-53} = 1.1 \times 10^{-16}$, float32 $u_{32} = 2^{-24} = 6.0 \times 10^{-8}$. TF32, used by A100 tensor cores for float32 matrix products when allowed, rounds each product's inputs to 10 explicit significand bits, $u_{\mathrm{tf32}} = 2^{-11} = 4.9 \times 10^{-4}$, and accumulates in float32. Cell 2 of the notebook allows TF32 for training (`torch.backends.cuda.matmul.allow_tf32 = True`), and until `bda41f4` the audit ran under the same setting.

## 3. The question, and why float64 decides it

For a causal model the two passes compute the same function at position $t$. They differ only in the length of the sequence dimension, which changes the kernels' tiling and the order of their sums. The gap of a causal model is therefore a sum of rounding differences, and its size scales with the unit roundoff of the arithmetic: to first order, $\tau = O(u \kappa)$, where $\kappa$ gathers how much the model amplifies a relative perturbation of its intermediate values. A leak is a property of the function the model computes. Its contribution to $\tau$ does not depend on $u$.

So a rerun of the same audit in float32 and in float64 separates the two. Going from float32 to float64 should shrink a rounding gap by about

$$\frac{u_{64}}{u_{32}} = 2^{-29} = 1.9 \times 10^{-9},$$

and should leave a leak's gap where it was.

## 4. The test

**Data and model.** The step-88,843 autosave of the trunk, the newest checkpoint at hand; no checkpoint of step 85,000 exists. The model is rebuilt from its run tag by the ladder harness (`code_arm.build`, the notebook's own cells) with the OpenWebText validation tokens.

**Procedure.** [`scaf_relocation_dtype.py`](../../notebooks/conservative_arch/scaleup/debug/scaf_relocation_dtype.py) runs `scaf.LeakMonitor` once, exactly as Cell 6 arms it (the validation tokens, `seq_len = 512`, `micro_batch = 2`, the library's defaults otherwise: 4 sequences, 16 targets, seed 0, threshold $10^{-3}$), on the CPU with six threads, once with the model in float32 and once converted to float64. Besides the monitor's record it keeps every row of the relocation probe: the standard and honest NLL, their difference, and the largest absolute difference between the two logit rows.

**Fixed before running.** The decision rule: a float64 gap at the level of $u_{64}$ means rounding; a float64 gap that stays near $10^{-3}$ means a dependence on the future.

## 5. Results

| quantity | float32 | float64 |
| --- | --- | --- |
| verdict | CLEAN | CLEAN |
| gap, nats | +4.77e-7 | -8.88e-16 |
| largest row gap, absolute | 9.5e-6 | 2.0e-14 |
| standard deviation of the row gaps | 3.48e-6 | 6.75e-15 |
| largest logit difference over the rows | 8.8e-5 | 3.1e-13 |
| median of the rows' largest logit differences | 3.34e-5 | 6.39e-14 |
| every other probe | 0.0 | 0.0 |
| run time and peak memory | 327 s, 13.6 GB | 537 s, 22.8 GB |

The ratios of float64 to float32 are $1.94 \times 10^{-9}$ for the spread of the row gaps and $1.91 \times 10^{-9}$ for the median logit difference, against $u_{64}/u_{32} = 1.86 \times 10^{-9}$. The gap scales with the unit roundoff to within a few per cent, so it is rounding. The float32 gap itself, $4.77 \times 10^{-7}$, is two steps of float32 at a mean NLL near 3.9, where adjacent float32 numbers lie $2.38 \times 10^{-7}$ apart: the probe's resolution in float32. Figure 1 shows the rows.

![The 64 rows of the relocation probe on the step-88,843 checkpoint, in float32 and in float64. Left: the absolute NLL difference per row, about 1e-6 in float32 and 1e-14 in float64. Right: the largest absolute logit difference per row, about 3e-5 in float32 and 6e-14 in float64.](../figures/relocation_tf32/rt_rows_by_dtype.png)

Figure 1. The rows of the relocation probe in the two formats. Rows whose gap is exactly zero (4 of 64 in float32, 14 of 64 in float64) cannot be drawn on the logarithmic axis.

## 6. Why the GPU read a gap of 1e-3

The CPU's float32 and the GPU's TF32 differ in roundoff by $u_{\mathrm{tf32}} / u_{32} = 2^{13} = 8{,}192$. If the GPU's rounding behaved like the CPU's at that larger roundoff, the spread of the row gaps would grow from $3.5 \times 10^{-6}$ to about $2.8 \times 10^{-2}$ nats, and the spread of their mean over 64 independent rows to about $3.6 \times 10^{-3}$. The GPU audits read between $2.3 \times 10^{-5}$ and $1.37 \times 10^{-3}$, at or below that estimate, so TF32 is enough to explain them in size. The estimate is an order of magnitude only: TF32 rounds the inputs of each product and accumulates in float32, and the GPU's kernels are not the CPU's.

Figure 2 shows every audit of the run to step 90,000. Two features of the TF32 audits are not explained. The gap is negative at 13 of the 17 audited steps, and its size grew over the run: at most $1.4 \times 10^{-4}$ to step 25,000, $4.1 \times 10^{-4}$ at 30,000, $8.4 \times 10^{-4}$ at 65,000 and $1.37 \times 10^{-3}$ at 85,000. A rounding difference between two kernel paths need not average to zero: the honest passes are short and the standard pass is long, a systematic difference of shapes, so a bias of either sign can survive the mean. The growth may follow the size of the logits as the model sharpens, since absolute rounding errors grow with the values rounded; that is untested.

![The absolute relocation gap of every audit of the SR2-NP-L8-2B trunk to step 90,000, on a logarithmic axis. The GPU audits with TF32 lie between 2e-5 and 1.4e-3 and reach the threshold 1e-3 at step 85,000; the GPU audit with TF32 off at 90,000 and the CPU float32 rerun at 88,843 lie near 2e-7 to 5e-7, one to two float32 steps; the CPU float64 rerun lies near 1e-15.](../figures/relocation_tf32/rt_tau_over_training.png)

Figure 2. The absolute gap of every audit. Red: GPU audits with TF32 (filled where the gap is negative). Green: the first GPU audit with TF32 off. Blue and purple: the CPU reruns of the step-88,843 checkpoint. The dashed line is the threshold, the dotted line one float32 step at a mean NLL near 3.9.

## 7. The remedy

Commit `bda41f4` on the `causal_probe_add_in` branch of `semsimula-scaf`, which Cell 6 clones at the start of every session, makes two changes.

**TF32 off during the audit.** `full_precision_matmul()` (`src/scaf/core/precision.py`) sets the float32 matrix-product precision to `"highest"` and turns off TF32 for CUDA matrix products and for cuDNN, then restores the caller's three settings on exit. `LeakMonitor` and `audit()` run every probe inside it unless `allow_tf32=True` is passed, and the monitor's record carries `matmul_tf32`. Training keeps TF32.

**A one-sided verdict.** The relocation probe now fails only when $\tau \gt 10^{-3}$, the leak direction. A gap below $-10^{-3}$ is not a leak tax, but it would mean the logit at position $t$ depends on the sequence length, a mismatch between training and evaluation worth knowing about. It is recorded (`negative_excursion` in the probe's detail, `tau_leak_negative_excursion` in the monitor's record) and printed as a warning, without failing the audit. `one_sided=False` restores the two-sided test.

The two changes do different work. With TF32 off the gap falls to the float32 level, four orders of magnitude below the threshold, so the tolerance again measures the model. The one-sided verdict keeps any remaining numerical gap in the non-leak direction, from a run that opts back into TF32 or from other hardware, from reading as a leak.

**A wider threshold was the alternative, and it was not taken.** A tolerance sized for TF32 would need about $10^{-2}$ today, would have to grow with the gap as training goes on, and would let real small leaks through. The threshold stays at $10^{-3}$. The library's tests cover the one-sided and two-sided verdicts on a model with a planted negative gap, and the monitor's handling of the TF32 flags: off during the audit, restored afterwards, the opt-out, and the record's fields.

## 8. The first audit with the remedy

Session 4 resumed the trunk on an A100 with `semsimula-scaf` at `bda41f4`. Its first audit, at step 90,000, read:

| statistic | value at 90,000 |
| --- | --- |
| verdict | CLEAN |
| relocation gap, nats | -2.38e-7 |
| standard and honest perplexity | 46.51 and 46.51 |
| future perturbation, geometry, latent leak | 0.0, 0.0, no |
| controls | pass |
| audit time | 28.05 s |

The gap is one float32 step at a mean NLL near 3.9, the same size as the CPU's float32 rerun of the step-88,843 checkpoint, and 100 to 5,700 times smaller than the gaps of the TF32 audits (median $1.4 \times 10^{-4}$). The audit took 28.05 s, against 24.9 to 28.0 s for the TF32 audits on the A100 in sessions 1 and 3, so turning TF32 off costs no measurable time here.

## 9. What it means, and the limits

**The trunk's causality stands.** The future-perturbation probe read 0.0 at all 18 audits to step 85,000 and at 90,000, the geometry probes read 0, and Cell 6's causal probe and trained leak probe are clean. The LEAK at 85,000 is a verdict about the GPU's arithmetic, not about the model.

**The model cards.** The usual line "SCAF CLEAN at all audits" does not hold for this run as written: one audit, at 85,000, returned LEAK from TF32 rounding (this note). From 90,000 on the audits run in full float32.

**Earlier runs.** Every earlier ladder run audited on a GPU ran with TF32 on, so its relocation gaps carry the same rounding. Their verdicts were CLEAN. A rounding contribution of up to about $10^{-3}$ could mask a leak of the same size, not one well above it. The future-perturbation probe is an independent check that rounding does not touch: it compares two passes of the same length, so the kernels are the same and a causal model reads exactly 0.0, which every audit did.

**Limits.**

- The CPU reruns used the step-88,843 weights, 3,843 steps after the alarm; no checkpoint of step 85,000 exists. The argument of §3 does not depend on the particular weights, and the GPU audit at 90,000 confirms it on the card.
- The sign preference and the growth of the TF32 gap are not explained (§6).
- The creation readout casts its inputs to float32 whatever the model's dtype, so the float64 rerun was float64 everywhere except there. In this arm the registers do not reach the logits, so the logits were float64 throughout.
- The estimate of §6 assumes the GPU's rounding resembles the CPU's at a larger roundoff; it is an order of magnitude, not a measurement.

## 10. Files

| what | where |
| --- | --- |
| the rerun of the audit in float32 and float64 | [`scaleup/debug/scaf_relocation_dtype.py`](../../notebooks/conservative_arch/scaleup/debug/scaf_relocation_dtype.py) |
| outputs, rows, summaries, monitor records of the rerun | [`results/<2B trunk tag>/scaf_relocation_dtype_step88843/`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/scaf_relocation_dtype_step88843/) |
| the run's monitor records to step 85,000 | `results/<2B trunk tag>/scaf_leak_monitor.jsonl` |
| the audit at step 90,000, transcribed from the Cell 6 output | `results/<2B trunk tag>/scaf_step90000_tf32_off.json` |
| figures | [`figures/_make_relocation_tf32_figs.py`](../figures/_make_relocation_tf32_figs.py) |
| the remedy | `semsimula-scaf` commit `bda41f4` (`src/scaf/core/precision.py`, `src/scaf/probes/target_relocation.py`, `src/scaf/monitor.py`, `src/scaf/api.py`) |

Related: the non-finite gradient of the same trunk at step 59,034 ([training_instabilities/Creation_Readout_Underflow_and_the_NaN_at_Step_59034.md](../training_instabilities/Creation_Readout_Underflow_and_the_NaN_at_Step_59034.md)); the final-weights causality check of the ladder ([depth_ladder/Causality_and_Conservativity_Checks.md](../depth_ladder/Causality_and_Conservativity_Checks.md)); the trunk's plan ([depth_ladder/Conservative_Parity_at_2B_Plan.md](../depth_ladder/Conservative_Parity_at_2B_Plan.md)).
