# L8-PMX-K16-NP: the Exact Wells at Eight Layers

**Status (2026-11-29).** Running: launched on a G4 (RTX PRO 6000 Blackwell, 102 GB) without layer checkpointing; at step 2,000 the validation perplexity is 151.72 (§4 has speed and memory). CPU build check passed (§3). **Calls LW1 to LW4 (§5) were proposed by the agent and confirmed by the author on 2026-11-29, as written; they are binding.** Proposed by the author on 2026-11-29, to run before the 2B trunks of the parity plan ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md)). The run needs the per-matrix solver fallback of §6 pushed to GitHub first.

**In brief.**
- **The question.** Do the 16 exact Poisson-mode wells still pay at eight layers? L8-PMX-K16-NP is SR2-NP-L8 with the wells of PMX-K16-NP added, and nothing else changed.
- **Why now.** At two layers the wells are worth 7.3% (SR2-NP 58.51, PMX-K16-NP 54.21). Wells have never been trained beyond two layers. If they pay at depth, the 2B trunks should carry them, so the answer is wanted before about 250 GPU hours go to the trunks.
- **Why without the pair force.** In second order beside the wells the pair force is worth nothing measurable (PMX-K16-NP against PMX-K16, −0.06%; [Stage3f](../productization/Stage3f_PMX_K16_Without_Pair_Force.md), §7), and SR2-NP-L8, the partner, has none.

---

## Contents

1. [The design](#1-the-design)
2. [Configuration](#2-configuration)
3. [The build check](#3-the-build-check)
4. [Memory and time](#4-memory-and-time)
5. [Calls](#5-calls)
6. [The solver fallback, made per matrix](#6-the-solver-fallback-made-per-matrix)
7. [Launch](#7-launch)

---

## 1. The design

A two-by-two of depth against the wells, all four second order, without the pair force, at 0.53B tokens of OpenWebText:

| | two layers, step 4 | eight layers, step 1 |
| --- | --- | --- |
| without wells | SR2-NP (58.51) | SR2-NP-L8 (49.27) |
| with 16 exact wells | PMX-K16-NP (54.21) | **L8-PMX-K16-NP** (this note) |

Settled perplexity is the mean of the last three evaluations; the ladder runs share their evaluation batches, so the comparisons are also read paired by step. The matched transformer at eight layers is FF14, 44.07 ([FF14_Parameter_Matched_GPT2.md](FF14_Parameter_Matched_GPT2.md)).

**What the wells are.** Each token carries occupations of $K = 16$ Poisson modes, and each mode defines a quadratic well in the state space. In PMX the wells' quadratic at the start of each step joins the low-rank stiff part of $V_{\theta}$ in the exact damped flow, so the step integrates them exactly instead of by an explicit kick (protocol §5.15; [First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md)).

**What is known before the run.**
- **Wells at two layers.** Before the learning-rate decay they lower perplexity by about 10% (mean over steps 19,000 to 21,000: SR2-NP 70.55, PMX-K16-NP 63.88), and they slightly lower the decay gain, 0.187 against 0.164 nats.
- **Depth without wells.** SR2-NP-L8 is 15.8% below SR2-NP. Before the decay it leads FF14 by 7 to 10%; the decay gives FF14 0.381 nats against its 0.184, and FF14 settles 10.6% lower. The gap is the gradient noise the transformer stores at the peak rate ([FF14 note](FF14_Parameter_Matched_GPT2.md), §6.2).
- **Landscape capacity at depth** has been measured only for the wells of the bank $V_{\theta}$, on code: two of them instead of eight cost +5.8% at eight layers (K2-L8-CODE).

## 2. Configuration

SR2-NP-L8's Cell 0 with the two wells settings of PMX-K16-NP. Layer checkpointing stays on, its default, as in SR2-NP-L8's first session; without it the evaluations would not fit in 80 GB (§4).

| setting | default | SR2-NP-L8 | PMX-K16-NP | this arm |
| --- | --- | --- | --- | --- |
| `REVERSE_CHANNEL` | True | False | False | False |
| `XI_GRAD_PATH` | `'default'` | `'live'` | `'live'` | `'live'` |
| `LOWRANK_DAMPED_FLOW` | False | True | True | True |
| `PAIR_POTENTIAL` | `'sparse_topk'` | `'none'` | `'none'` | `'none'` |
| `POISSON_MODES` | 0 | 0 | 16 | **16** |
| `POISSON_WELLS_EXACT` | False | False | True | **True** |
| `POISSON_WELLS_EXACT_MODES` | 16 | 16 | 16 | 16 |
| `LADDER_L` | 2 | 8 | 2 | 8 |
| `LAYER_CHECKPOINT` | True | True | False | True |
| `SEED` | 0 | 0 | 0 | 0 |

**Tag:**

```text
xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_pm16_pmx16_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
```

SR2-NP-L8's tag with `pm16_pmx16` before `sr2`, as in PMX-K16-NP's. There is no `idt` token at a step of 1.

## 3. The build check

Run 2026-11-29 on the CPU through the notebook's own Cells 0 to 5b (`debug/verify_sr2_nophi_build.py`'s `build`), from fresh weights at seed 0, one training forward and backward on two windows of 256 validation tokens:

| arm | layers | step | parameters | train loss | loss and gradients finite | forward and backward on the CPU |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| PMX-K16-NP (reference) | 2 | 4 | 76,440,515 | 7.6201 | yes | 2.87 s |
| SR2-NP-L8 (as run) | 8 | 1 | 76,594,057 | 7.6199 | yes | 11.01 s |
| L8-PMX-K16-NP | 8 | 1 | 76,600,361 | 7.6194 | yes | 16.45 s |

- Cell 0 prints the tag of §2; Cell 5b prints `L=8  dt=1  T=L*dt=8`, 32,500 steps, no pair potential.
- The counts include `raw_gamma`, which is frozen; trainable, the arms have one parameter fewer (PMX-K16-NP 76,440,514, as in Stage3f). The wells add 6,304 parameters at eight layers.
- The model is 1.0001 times SR2-NP-L8 and 0.9998 times FF14 (76,614,144) in parameters.

## 4. Memory and time

Estimated from measured GPU runs, scaling SR2-NP-L8 by the ratio the wells cost at two layers (PMX-K16-NP against SR2-NP, both from their training logs):

| | SR2-NP | PMX-K16-NP | ratio |
| --- | ---: | ---: | ---: |
| peak memory, with evaluations | 19.4 GB | 25.0 GB | 1.29 |
| seconds per training step | 0.74 | 0.95 | 1.28 |

| | SR2-NP-L8, measured | L8-PMX-K16-NP, estimated |
| --- | ---: | ---: |
| with layer checkpointing (A100 40 GB, session 1): peak | 19.8 GB | about 26 GB |
| with layer checkpointing: seconds per step | 3.7 | about 4.7 |
| without checkpointing (A100 80 GB, session 2): peak at the evaluations | 76.9 GB | about 99 GB, does not fit |

**On a 96 GB card (G4) or an 80 GB A100, the faster setting.** `LAYER_CHECKPOINT = False` with `EVAL_LAYER_CHECKPOINT = True`: training without the recompute (SR2-NP-L8 peaked at 44.3 GB, so about 57 GB with the wells), and the evaluations with it, which removes the 99 GB evaluation peak. SR2-NP-L8 ran at 2.42 s per step without checkpointing against 3.58 with it, so about 3.1 to 3.6 s per step, 28 to 33 hours. Both switches keep the arithmetic (identical up to float rounding) and are not in the tag, so sessions on different cards may differ in them; a session on a 40 GB A100 needs `LAYER_CHECKPOINT = True`. `VPHI_FORCE_CHECKPOINT` does nothing here: it checkpoints only the pair force, which this arm does not have. Cell 5 must still choose batch 16 × 2.

On the CPU the wells cost 1.49 times per forward and backward at eight layers (§3), more than the 1.28 measured on the GPU at two, since the CPU spends relatively longer in the small eigensolves. Expect 4.7 to 5.5 s per step: 42 to 50 hours for 32,500 steps, two or three Colab sessions with resumes. Any A100 serves.

**Measured on the G4, session 1** (`LAYER_CHECKPOINT = False`, `EVAL_LAYER_CHECKPOINT = True`, batch 16 × 2). Memory is as estimated: training peak 55.5 GB, evaluation peak 60.0 GB. Speed is not: 5.7 s per step from step 2,000 to 2,200 (6.3 at the start, with the cache warm-up), about 55 hours for the run, against 3.1 to 3.6 estimated for an 80 GB A100 with the same setting. SR2-NP-L8 ran 3.7 s per step over the same stretch (with checkpointing, 40 GB A100), so this run is 1.55 times slower per step, above the wells' 1.28 to 1.49. The likely cause is the card rather than the setting: the stiff-mode and well eigensolves run in float64, where this card is weak. Not measured on an A100 for this arm. The switches keep the arithmetic, so a later session may move to an A100 (80 GB with the same setting, 40 GB with `LAYER_CHECKPOINT = True`), best right after an evaluation, since a resume restarts from the last saved checkpoint.

| step | SR2-NP-L8 | L8-PMX-K16-NP | change | PMX-K16-NP (two layers) |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 501.33 | 494.87 | -1.3% | 457.12 |
| 1,000 | 260.63 | 252.16 | -3.2% | 238.97 |
| 1,500 | 193.10 | 182.47 | -5.5% | 177.74 |
| 2,000 | 157.12 | 151.72 | -3.4% | 149.93 |

Validation perplexity in warm-up and early stable phase; not predictive of the settled value the calls use. The step dynamics are calm: $\omega \Delta t$ at most 1.12 at step 2,000 with nothing over the wall (SR2-NP-L8 1.31; PMX-K16-NP at two layers 3.75, 14.6% over the wall), gradient norm 0.44 to 0.55 as in SR2-NP-L8.

## 5. Calls

Proposed 2026-11-29, before the run, and **confirmed by the author the same day**, as written and at the probabilities below.

| id | prediction | proposed |
| --- | --- | ---: |
| LW1 | settles at least 2% below SR2-NP-L8: 48.28 or less (the wells still pay at depth) | 60% |
| LW2 | settles above 45.65: the wells' relative gain at eight layers is smaller than at two (54.21 / 58.51 applied to 49.27) | 75% |
| LW3 | settles at or below FF14's 44.07 (parity with the matched transformer at 0.53B) | 10% |
| LW4 | its decay gain is smaller than SR2-NP-L8's 0.184 nats | 60% |

The decay gain is the mean log-perplexity over the evaluations from step 19,000 to 21,000 minus the settled log-perplexity, in nats ([SR2_L1_and_Decay_Noise.md](SR2_L1_and_Decay_Noise.md), §1).

**Reasoning.**
- **LW1, LW2.** At two layers the wells give 7.3%. Depth and the wells both add landscape: eight layers already give the state more steps through $V_{\theta}$, so part of what the wells add may already be there. A gain of 2% or more is called at 60%; the full two-layer gain at 25%.
- **LW3.** FF14 is 10.6% below SR2-NP-L8. The wells would have to give more at eight layers than they gave at two, against a transformer whose lead comes from the decay, which the wells do not raise.
- **LW4.** At two layers the wells lowered the decay gain by 0.023 nats; with the wells the model stores no more gradient noise.

**How it reads.**
- **LW1 hits:** the wells pay at depth; the 2B trunk should be weighed between SR2-NP-L8 and this recipe on stable-phase level, decay gain and cost per step.
- **LW1 misses:** depth takes over what the wells give at two layers; SR2-NP-L8 stays the 2B trunk, and the wells' case rests on interpretability and the template work.
- **Either way**, the stable-phase level against FF14 and the decay gain are read by step, as in the FF14 note, §6.2.

## 6. The solver fallback, made per matrix

`cfc_baoab._psd_eig_desc` diagonalises every token's well matrix in one batched SVD. Until 2026-11-29, when any one matrix failed to converge, it redid the whole batch with `eigh`, which gives the same eigenpairs to rounding. A matrix after position $p$ could then move every token's modes by one float step, position 0 included. The causality check on PMX-K16-NP flagged exactly that (Stage3f, §7.4). At eight layers there are four times as many eigensolves per pass, so it would fire more often.

**The change.** On a failure the batch is halved until each failing matrix is alone; the rest keep their SVD and only the failing matrices use `eigh`. Each token's modes then depend on its own matrix alone.

**Checks, 2026-11-29:**
- whenever the batched SVD succeeds, the result is the SVD's, bit for bit (the old code path, unchanged);
- with one failure forced in a batch of 150 random matrices, the other 149 are bit-identical to the batched SVD and the failing one equals `eigh` in descending order, eigenvalues within $2 \times 10^{-13}$ of the SVD's;
- `python3 cfc_baoab.py` (the module's self-test) passes;
- the causality check on PMX-K16-NP, rerun: future perturbation exactly 0 at every cut and draw, batch independence exactly 0, leak tax $-7.5 \times 10^{-7}$ nats, all CLEAN; on the draw that flagged before, the batch was halved down to the one failing matrix (`debug/causality_svd_fallback_probe.py`).

Trained runs are unaffected: the change acts only on a failure, and there the old result differed from the new by rounding.

## 7. Launch

Push `notebooks/conservative_arch/parf/cfc_baoab.py` first. In Cell 0 of `colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`, set:

```python
REVERSE_CHANNEL=False, XI_GRAD_PATH='live',
LOWRANK_DAMPED_FLOW=True, PAIR_POTENTIAL='none',
POISSON_MODES=16, POISSON_WELLS_EXACT=True,
LADDER_L=8                                # LAYER_CHECKPOINT stays at its default, True
```

Run Cell 0 → 1 → 1b → 1c → 1d → 2 → 3 → 4 → 5 → 5b → 6. Before Cell 6, check that Cell 0 prints the tag of §2, Cell 5 reports 76,600,361 parameters and Cell 5b `L=8  dt=1`, with batch 16 × 2.

**Resume.** The resume Cell 0 is the launch Cell 0 unchanged; SR2-NP-L8's second session failed once because its resume Cell 0 turned checkpointing off.

**CPU checks after the run.** The causality check and the conservativity test take the options `pm16 sr2 nophi pmx16 L8`; `mechanism_ablations.py` has no option for the number of layers yet and needs one.
