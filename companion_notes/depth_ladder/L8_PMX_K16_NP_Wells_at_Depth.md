# L8-PMX-K16-NP: the Exact Wells at Eight Layers

**Status (2026-12-02): done; settled 48.55, 1.46% below SR2-NP-L8 (49.27). LW2 hits; LW1, LW3 and LW4 miss (§5).** Sessions 1 and 2 ran on a G4 (RTX PRO 6000 Blackwell, 102 GB), session 3 on an A100 80 GB from step 25,625 to the end. The best evaluation, 46.75 at step 31,000, is a dip SR2-NP-L8 shares (47.43 at the same step, on the same evaluation batches). The decay gain is 0.191 nats against SR2-NP-L8's 0.184, so the wells did not lower it at eight layers as they did at two. The creation gate's sharpness reached its ceiling at step 20,200, a first for the ladder; it does not explain the wells' missing gain (§4). Leak probes CLEAN to step 32,500. The diagnostic cells on the best checkpoint are read in [L8_PMX_K16_NP_Standard_Cells.md](L8_PMX_K16_NP_Standard_Cells.md): the wells leave the model further from a smooth flow than SR2-NP-L8 (the as-trained walk at 32 steps costs 2.96 nats against 2.06, the stack of [per-layer flows](The_Per_Layer_Flow_Test.md#n-per-layer-flow) lies 0.82 nats from the trained model at eight substeps per layer against 0.20, still rising; 0.42 and settled when the wells' quadratic and occupation are re-taken at every substep). Why the wells pay so little at depth is answered by the checkpoints (§8.9, [Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md)): nothing is broken; the wells act as at two layers, and eight layers without them learn the same job by step 3,000. CPU build check passed (§3). **Calls LW1 to LW4 (§5) were proposed by the agent and confirmed by the author on 2026-11-29, as written; they are binding.** Proposed by the author on 2026-11-29, to run before the 2B trunks of the parity plan ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md)). The run needs the per-matrix solver fallback of §6 pushed to GitHub first.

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
8. [Why the wells stop paying at eight layers](#8-why-the-wells-stop-paying-at-eight-layers)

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

SR2-NP-L8's Cell 0 with the two wells settings of PMX-K16-NP. Layer checkpointing is off in training and on in the evaluations (`EVAL_LAYER_CHECKPOINT = True`, default False): the training peak is then 55.5 GB and the evaluation peak 60.0 GB, so it fits a card of 80 GB or more (§4); on an A100 40 GB both stay at their defaults.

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
| `LAYER_CHECKPOINT` | True | True | False | False |
| `EVAL_LAYER_CHECKPOINT` | False | False | False | True |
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

**Measured on the G4, session 1** (`LAYER_CHECKPOINT = False`, `EVAL_LAYER_CHECKPOINT = True`, batch 16 × 2). Memory is as estimated: training peak 55.5 GB, evaluation peak 60.0 GB. Speed is not: 5.7 s per step from step 2,000 to 2,200 (6.3 at the start, with the cache warm-up), about 55 hours for the run, against 3.1 to 3.6 estimated for an 80 GB A100 with the same setting. SR2-NP-L8 ran 3.7 s per step over the same stretch (with checkpointing, 40 GB A100), so this run is 1.55 times slower per step, above the wells' 1.28 to 1.49. The likely cause is the card rather than the setting: the stiff-mode and well eigensolves run in float64, where this card is weak. Not measured on an A100 for this arm. At steps 11,500 to 12,000 the run still takes 5.9 s per step (training peak 55.5 GB, so without recompute); the well's mode solve (`cfc_baoab.py`, the restriction of $B$ to its range and its eigendecomposition) runs in float64 for every token at every layer. The switches keep the arithmetic, so a later session may move to an A100 (80 GB with the same setting, 40 GB with `LAYER_CHECKPOINT = True`), best right after an evaluation, since a resume restarts from the last saved checkpoint.

| step | SR2-NP-L8 | L8-PMX-K16-NP | change | PMX-K16-NP (two layers) |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 501.33 | 494.87 | -1.3% | 457.12 |
| 1,000 | 260.63 | 252.16 | -3.2% | 238.97 |
| 1,500 | 193.10 | 182.47 | -5.5% | 177.74 |
| 2,000 | 157.12 | 151.72 | -3.4% | 149.93 |
| 3,000 | 124.16 | 122.39 | -1.4% | 125.63 |
| 4,000 | 108.24 | 107.66 | -0.5% | 112.26 |
| 5,000 | 94.44 | 94.78 | +0.4% | 99.51 |
| 6,000 | 86.00 | 86.57 | +0.7% | 90.99 |
| 7,000 | 79.82 | 80.16 | +0.4% | 84.62 |
| 8,000 | 75.53 | 75.84 | +0.4% | 80.34 |
| 9,000 | 74.05 | 73.34 | -1.0% | 78.06 |
| 10,000 | 70.30 | 70.33 | +0.0% | 75.11 |
| 10,500 | 68.92 | 68.38 | -0.8% | |
| 11,000 | 70.54 | 70.25 | -0.4% | 75.21 |

Validation perplexity in warm-up and early stable phase; not predictive of the settled value the calls use. The step dynamics are calm: $\omega \Delta t$ at most 1.12 at step 2,000 with nothing over the wall (SR2-NP-L8 1.31; PMX-K16-NP at two layers 3.75, 14.6% over the wall), gradient norm 0.44 to 0.55 as in SR2-NP-L8.

**The stable phase to step 11,000.** The wells' early lead (5.5% at step 1,500) is gone by step 3,500. From step 4,500 to 8,000 the arm runs 0.2 to 0.9% above SR2-NP-L8, and from 8,500 to 11,000 between 1.0% below and 0.1% above, a mean of 0.4% below. At two layers the same wells put PMX-K16-NP 10 to 13% below SR2-NP from step 6,000 to 20,000, and the gap closed to 7.3% at the settled value (SR2-NP's log ends at step 27,500, where the gap is 8.5%). If the gap at eight layers behaves the same way, it settles at about 0%, so near 49 against SR2-NP-L8's 49.19. The pair force does not explain the difference: neither eight-layer arm has it, and at two layers the wells gave the same gain with it (SR2 58.32 to PMX-K16 54.24, −7.0%) as without it (SR2-NP 58.51 to PMX-K16-NP 54.21, −7.35%). Two things change together between the columns of §1, the depth and the step; §8 sets out the two explanations and the CPU readings that test them. Leak probe at step 10,000: CLEAN (future perturbation 0, leak tax $+9.9 \times 10^{-5}$ nats). The whole run so far averages 6.2 s per step, evaluations included, so about 37 hours remain on the same card.

**The next session (the author's order, 2026-11-30).** Let session 1 finish, then resume on an A100 80 GB with session 1's Cell 0 unchanged (`LAYER_CHECKPOINT = False`, `EVAL_LAYER_CHECKPOINT = True`); if none is available, a G4 again with the same Cell 0; failing that, an A100 40 GB with `LAYER_CHECKPOINT = True`. Before Cell 6, run the GPU timing of PR1 below in a scratch cell (about two minutes; it restores the model and the random state, and needs `debug/solve_precision.py` on GitHub):

```python
import sys; sys.path.insert(0, str(CA_DIR / 'scaleup' / 'debug')); import solve_precision as SP
SP.gpu_timing(model)       # forward + backward, batch 16 x 512, f64 against wells32 and all32
```

**PR1: the float64 mode solves in float32** (`debug/solve_precision.py`). Three things run in float64 inside the step and return float32: $V_{\theta}$'s stiff-mode solve (the Gram matrix $G^{\top} G$ and its decomposition, in `lowrank_modes`), the wells' mode solve (`indefinite_lowrank_modes_chol` and its Cholesky-QR basis), and the damped-oscillator coefficients. Float64 was added on 2026-09-17, when float32 failed on real $G$ at the first training step: forming $G^{\top} G$ squares the condition number. The script rebinds the solves to float32 copies (the same source with float32, the tie-breaking ramp raised from $10^{-12}$ to $10^{-6}$ of the shift, the $10^{-300}$ clamps raised to $10^{-30}$), leaves `cfc_baoab.py` unchanged, and compares three variants on the 16 validation windows: `f64` as trained, `wells32` (only the wells' solve in float32) and `all32` (all three). On PMX-K16-NP at two layers (base perplexity 55.24, peak memory 7.6 GB):

| variant | perplexity change | largest relative logit difference | wells' stiffnesses, largest relative difference | solver failures |
| --- | ---: | ---: | ---: | ---: |
| wells32 | +0.00001% | 3.2e-6 | 5.6e-6 | 0 |
| all32 | +0.017% | 2.0e-2 | 1.0 | 0 |

The wells' solve in float32 is the same model to float32 rounding. $V_{\theta}$'s is not: its $G$ has a median condition number of 70 but reaches the cutoff of the reading ($10^{6}$) at the 99th percentile, so its square is beyond float32, and the errors in its modes reach the wells' solve, which starts from them. If anything moves to float32, it is the wells' solve alone, behind a flag, on a new arm, never on this run. Whether it is worth it depends on how much of the G4's time the wells' solve takes, which the GPU timing measures.

**The GPU timing, G4, session 2** (`SP.gpu_timing(model)` before Cell 6, so on freshly built weights, which do not change the cost of the solves; `LAYER_CHECKPOINT = False`; one forward and backward of a batch of 16 windows of 512 tokens, median of three):

| variant | seconds | against f64 |
| --- | ---: | ---: |
| f64 | 2.787 | 1.000 |
| wells32 | 1.877 | 0.674 |
| all32 | 0.825 | 0.296 |

A training step is two such batches plus the optimizer, so the f64 row accounts for the measured 5.9 s per step. On this card the float64 solves take 70% of the forward and backward: the wells' solve 0.91 s (33%), $V_{\theta}$'s solve and the oscillator coefficients 1.05 s (38%). The wells' solve in float32 would bring the step to about 4.1 s, and the remaining 19,340 steps from about 32 to about 22 hours; all three in float32 to about 2.0 s, but that variant is a different model (the table above). This is the cause of the gap between the G4 and the estimate of 3.1 to 3.6 s per step: the estimate scaled from SR2-NP-L8, which has no wells' solve, on A100s. The run keeps float64 throughout, as decided above. For later arms, [Mode_Solves_Without_Float64.md](../productization/Mode_Solves_Without_Float64.md) separates the three solves and gives a replacement for $V_{\theta}$'s that does no iterative solve on $G^{\top} G$ in float32 (logits within $1.3 \times 10^{-4}$ at two layers); its speed on the G4 is measured at the start of the next session.

**The GPU timing, A100 80 GB, session 3** (the same reading, with the three variants of that note added; `LAYER_CHECKPOINT = False`):

| variant | seconds | against f64 |
| --- | ---: | ---: |
| f64 | 1.474 | 1.000 |
| wells32 | 1.204 | 0.817 |
| all32 | 1.053 | 0.714 |
| vtchol | 1.358 | 0.921 |
| vtcholr | 1.386 | 0.940 |
| fast | 1.128 | 0.765 |

The same arithmetic runs 1.9 times faster per forward and backward than on the G4, and the float64 solves take 29% of it instead of 70%: the wells' solve 0.27 s (18%), $V_{\theta}$'s solve and the oscillator coefficients 0.15 s (10%). The step should take about 3.1 to 3.3 s with the evaluations, so the remaining 6,875 steps about 6 to 6.5 hours. `fast` (the wells' solve in float32 and $V_{\theta}$'s replaced by `vtcholr`) saves 23.5% of the forward and backward on this card. The run keeps float64.

**The end of the stable phase and the start of the decay** (session 2; the learning-rate decay starts at step 21,125):

| step | SR2-NP-L8 | L8-PMX-K16-NP | change |
| ---: | ---: | ---: | ---: |
| 12,000 | 67.58 | 66.86 | -1.1% |
| 18,500 | 59.54 | 58.90 | -1.1% |
| 19,000 | 59.52 | 59.22 | -0.5% |
| 19,500 | 59.62 | 60.09 | +0.8% |
| 20,000 | 58.76 | 57.57 | -2.0% |
| 20,500 | 58.45 | 57.96 | -0.8% |
| 21,000 | 59.71 | 58.91 | -1.3% |
| 21,500 | 58.54 | 58.10 | -0.8% |
| 22,000 | 59.78 | 58.82 | -1.6% |
| 22,500 | 56.58 | 55.74 | -1.5% |
| 23,000 | 56.71 | 55.89 | -1.4% |
| 23,500 | 59.36 | 58.31 | -1.8% |
| 24,000 | 57.21 | 56.25 | -1.7% |
| 24,500 | 55.42 | 54.58 | -1.5% |
| 25,000 | 55.06 | 54.24 | -1.5% |

- **The level by stretch** (ratio of the geometric means of the evaluations): steps 5,000 to 10,000, 1.003; 10,500 to 15,000, 0.990; 15,500 to 21,000, 0.988. The arm's small lead over SR2-NP-L8 builds after step 10,000. Over the window of the decay gain, steps 19,000 to 21,000, the arm is 0.8% below SR2-NP-L8 (ratio of the geometric means 0.992). Over the first six evaluations of the decay, steps 22,500 to 25,000, it is 1.6% below (0.984), and steady, between 1.4 and 1.8%.
- **What it means for the calls.** The window of the decay gain is now fixed, so LW1 and LW4 cannot both hit. The arm's decay gain minus SR2-NP-L8's equals $\ln(0.992 / r)$, where $r$ is the ratio of the two settled values. LW4 needs $r$ above 0.992; LW1 needs $r$ at or below $48.28 / 49.27 = 0.980$. If the ratio holds at 0.984, the arm settles near 48.5: LW1 misses by about 0.2, LW4 misses (0.192 nats against 0.184), LW2 hits and LW3 misses. LW1 needs the lead to widen from 1.6% to 2.0% over the rest of the decay.
- **Against two layers.** There the wells lowered the decay gain, from 0.187 to 0.164 nats. Here, so far, they raise it.
- **Session 2, the resume.** Session 1 saved a safety checkpoint at step 13,160, when the VM's uptime passed 23.5 hours, and session 2 resumed from it: 62 of 62 tensors, the optimizer state, the batch sampler and the running best (66.68) restored. The "Previous PPL: 99.48" it prints is the placeholder the safety save writes, $e^{4.6}$, not an evaluation. Steps 13,200 to 13,450 ran in both sessions; their training losses agree to 0.002, close but not bit-identical, as expected of the GPU's nondeterministic reductions. In session 2 there are no spikes and no watchdog events; the largest gradient norm is 1.81 at step 18,800, recovered at once. Leak probes at steps 15,000, 20,000 and 25,000 CLEAN; the trained-model probe at step 20,000 CLEAN (the target with 511 tokens of left context has the lower perplexity, 32.99 against 34.38, as a causal model should), and the causal probe at step 20,000 PASS.
- **The rest of the step line.** Leak tax at step 25,000 $+9.5 \times 10^{-7}$ nats. $\omega \Delta t$ has a median of 1.39 to 1.44 and a maximum of 3.0 to 3.4, with 16 to 18% over the wall, in the logs from step 18,000 on. Session 2 runs at about 6.3 s per training step.

**Session 3 and the end of the run** (A100 80 GB, from the manual checkpoint at step 25,625; 62 of 62 tensors, the optimizer state and the batch sampler restored):

| step | SR2-NP-L8 | L8-PMX-K16-NP | change |
| ---: | ---: | ---: | ---: |
| 26,000 | 52.92 | 52.26 | -1.2% |
| 27,000 | 52.24 | 51.35 | -1.7% |
| 28,000 | 51.05 | 50.36 | -1.4% |
| 29,000 | 49.95 | 49.28 | -1.3% |
| 30,000 | 49.34 | 48.52 | -1.7% |
| 30,500 | 48.87 | 48.18 | -1.4% |
| 31,000 | 47.43 | 46.75 | -1.4% |
| 31,500 | 49.25 | 48.57 | -1.4% |
| 32,000 | 49.36 | 48.69 | -1.4% |
| 32,500 | 49.19 | 48.39 | -1.6% |

- **The lead held through the decay.** From step 25,000 to the end the arm sits 0.8 to 1.7% below SR2-NP-L8 at every evaluation, 1.46% at the settled value. Both runs dip at step 31,000 by the same amount, so the dip belongs to the evaluation batches, and the best checkpoints of both runs are from that step.
- **Health.** No spikes and no watchdog events; the largest gradient norm 0.82. Causal probe at step 30,000 PASS; leak probes at steps 30,000 and 32,500 CLEAN. `sig_max` stays at 100 (register 6). $\omega \Delta t$ median 1.45 and maximum 3.25 at the end, 18.7% over the wall.
- **Time.** 6,875 steps in 25,485 s, 3.71 s per step with the evaluations, against the 3.1 to 3.3 s estimated from the timing; about 7.1 hours.

**The creation gate reaches its sharpness ceiling.** The creation gate of the Fock registers normalizes its queries and keys (`cgqk`) and multiplies each register's cosine scores by a learned sharpness $\sigma_k = \min(e^{\lambda_k}, 100)$, where 100 is `CREATION_LOGIT_SCALE_MAX` (`parf/model_fock_parf_v2.py`). The step line logs the largest $\sigma_k$ and its register as `sig_max`. The ceiling is a clamp in the forward pass. Once $e^{\lambda_k}$ is above 100, the loss gives $\lambda_k$ no gradient, and $\lambda_k$, a one-dimensional parameter, has no weight decay either (`NO_DECAY_1D = True`). So the register's sharpness stops learning for the rest of the run. The notebook's comment on the monitor calls this an absorbing state. Session 2's optimizer line confirms that `logit_scale` is among the 27 undecayed one-dimensional tensors. Its fallback is to project $\lambda_k$ back under the ceiling after each optimizer step instead of clamping in the forward pass, as Cell 12 already does for the creation temperature's floor (`TAU_CREATE_MIN`).

| step | SR2-NP-L8 `sig_max` | L8-PMX-K16-NP `sig_max` |
| ---: | ---: | ---: |
| 2,000 | 28.9 | 30.8 |
| 12,000 | 59.6 | 58.3 (register 28) |
| 14,000 | 66.1 | 65.9 (register 28) |
| 14,500 | | 69.8 (register 8) |
| 16,500 | | 91.0 (register 8) |
| 19,000 | 71.5 | 95.8 |
| 20,000 | 73.7 | 99.2 |
| 20,200 | | 100.0 (register 8) |
| 25,000 | 82.3 | 100.0 (register 6) |
| 32,500 | 91.1 | |

- **When.** The two arms are level up to step 14,000. At step 14,500 register 8 takes the lead and rises from 70 to 91 in 2,000 steps; then it slows, and it reaches the ceiling at step 20,200. At step 25,000 the logged register changes from 8 to 6. Ties go to the first index, and register 8 cannot leave the ceiling, so register 6 has reached it too.
- **No other run reached it.** SR2-NP-L8 ends at 91.1, still rising. PMX-K16-NP at two layers ends at 61.5. SR2-2B, at two layers and 2.1B tokens, levels off at 62 to 64 (64.4 at step 80,000, 62.1 at step 130,000). Depth raises the gate's sharpness, and the wells at depth raise it further.
- **In this arm the gate cannot change the predictions.** The arm has no reverse channel (`REVERSE_CHANNEL = False`, the `norc` in the tag), the Fock exchange force through which the tokens read the registers (`ReverseChannel` in `parf/model_fock_parf_v2.py`). The registers are still created and destroyed, but with prefix-causal registers (`prefix_causal_registers = True`, the default) the token step never receives them (`_fock_layer_step` in `parf/model_fock_parf_multixi.py`). So neither the logits nor the token trajectory depend on the creation gate. Its one effect on training is the register repulsion penalty (`REGISTER_REPULSION_COEFF = 0.05`, `rep=` in the step line, below $10^{-4}$ in all but a few lines), whose gradient reaches the gate and, through the gate's key and value projections of the token states, the rest of the model. That penalty is also the only gradient $\lambda_k$ receives (`fock_reg` in the step line, despite its name, is $-\lambda \sum \log \alpha$ on the context channels' decay rates, not on the registers), and AdamW's step barely depends on the gradient's scale, which is why the sharpness rises steadily on so small a penalty: sharper registers pick more distinct tokens, and distinct registers lower the penalty.
- **It does not explain the missing gain of the wells.** It could not, since the gate does not reach the logits, and the timing agrees: the wells' early lead was gone by step 3,500 (the first table of this section), and at step 12,000 the two arms' `sig_max` were still level, 8,000 steps before the ceiling. After the ceiling the arm's lead over SR2-NP-L8 grew, from 0.8% to 1.6%.
- **For the 2B trunks.** SR2-NP-L8 was at 91 and rising when its run ended. A trunk at eight layers that trains four times longer will likely reach the ceiling, with or without wells. In a trunk without the reverse channel, as SR2-NP-L8-2B is, the ceiling freezes a parameter the logits do not depend on, so the projection would change nothing the tokens see; it matters for arms with the reverse channel.

## 5. Calls

Proposed 2026-11-29, before the run, and **confirmed by the author the same day**, as written and at the probabilities below.

| id | prediction | proposed |
| --- | --- | ---: |
| LW1 | settles at least 2% below SR2-NP-L8: 48.28 or less (the wells still pay at depth) | 60% |
| LW2 | settles above 45.65: the wells' relative gain at eight layers is smaller than at two (54.21 / 58.51 applied to 49.27) | 75% |
| LW3 | settles at or below FF14's 44.07 (parity with the matched transformer at 0.53B) | 10% |
| LW4 | its decay gain is smaller than SR2-NP-L8's 0.184 nats | 60% |

The decay gain is the mean log-perplexity over the evaluations from step 19,000 to 21,000 minus the settled log-perplexity, in nats ([SR2_L1_and_Decay_Noise.md](SR2_L1_and_Decay_Noise.md), §1).

**Scored 2026-12-02.** Settled 48.55 (48.57, 48.69 and 48.39 at steps 31,500 to 32,500); SR2-NP-L8 49.27; ratio 0.985.

| id | result | verdict |
| --- | --- | --- |
| LW1 | 48.55, 1.46% below SR2-NP-L8, against 48.28 or less | MISS by 0.27 |
| LW2 | 48.55, above 45.65 | HIT |
| LW3 | 48.55, against FF14's 44.07 | MISS, as called at 10% |
| LW4 | decay gain 0.191 nats (mean log-perplexity 4.0732 over steps 19,000 to 21,000, minus the log of 48.55), against 0.184 | MISS |

LW1 misses: by the reading written before the run, depth takes over what the wells give at two layers; SR2-NP-L8 stays the 2B trunk, and the wells' case rests on shallow models, interpretability and the template work. The wells raised the decay gain by 0.007 nats where at two layers they lowered it by 0.023. The ratio before the decay was 0.992 and after it 0.985, as projected in §4 at step 25,000.

**Reasoning.**
- **LW1, LW2.** At two layers the wells give 7.3%. Depth and the wells both add landscape: eight layers already give the state more steps through $V_{\theta}$, so part of what the wells add may already be there. A gain of 2% or more is called at 60%; the full two-layer gain at 25%.
- **LW3.** FF14 is 10.6% below SR2-NP-L8. The wells would have to give more at eight layers than they gave at two, against a transformer whose lead comes from the decay, which the wells do not raise.
- **LW4.** At two layers the wells lowered the decay gain by 0.023 nats; with the wells the model stores no more gradient noise.

**How it reads.**
- **LW1 hits:** the wells pay at depth; the 2B trunk should be weighed between SR2-NP-L8 and this recipe on stable-phase level, decay gain and cost per step.
- **LW1 misses:** depth takes over what the wells give at two layers; SR2-NP-L8 stays the 2B trunk, and the wells' case rests on interpretability and the template work.
- **Either way**, the stable-phase level against FF14 and the decay gain are read by step, as in the FF14 note, §6.2.

## 6. The solver fallback, made per matrix

`cfc_baoab._psd_eig_desc` diagonalises every token's well matrix in one batched SVD. Until 2026-11-29, when any one matrix failed to converge, it redid the whole batch with `eigh`, which gives the same eigenpairs to rounding. A matrix after position $p$ could then move every token's modes by one float step, position 0 included. The [causality check](Causality_and_Conservativity_Checks.md#n-causality-check) on PMX-K16-NP flagged exactly that (Stage3f, §7.4). At eight layers there are four times as many eigensolves per pass, so it would fire more often.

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
LADDER_L=8,
LAYER_CHECKPOINT=False, EVAL_LAYER_CHECKPOINT=True   # on a card of 80 GB or more; defaults True and False
```

With these two settings the training peak is 55.5 GB and the evaluation peak 60.0 GB (session 1, G4). On an A100 40 GB keep both at their defaults.

Run Cell 0 → 1 → 1b → 1c → 1d → 2 → 3 → 4 → 5 → 5b → 6. Before Cell 6, check that Cell 0 prints the tag of §2, Cell 5 reports 76,600,361 parameters and Cell 5b `L=8  dt=1`, with batch 16 × 2.

**Resume.** The resume Cell 0 is the launch Cell 0 unchanged (session 2 on the G4, session 3 on an A100 80 GB); SR2-NP-L8's second session failed once because its resume Cell 0 turned checkpointing off.

**CPU checks after the run.** The [causality check](Causality_and_Conservativity_Checks.md#n-causality-check) and the [conservativity test](Causality_and_Conservativity_Checks.md#n-conservativity-test) take the options `pm16 sr2 nophi pmx16 L8`; `mechanism_ablations.py` takes the run as `tag folder=<run folder>`, which rebuilds it from its tag, layers included.

## 8. Why the wells stop paying at eight layers

At two layers the 16 exact wells lower the settled perplexity by 7.35% (SR2-NP 58.51, PMX-K16-NP 54.21) and by 10 to 13% before the decay. At eight layers, to step 11,000, they lower it by nothing (§4). This section sets out what could explain the difference and the CPU readings that test it.

### 8.1 Not the pair force

Neither eight-layer arm has the pair force, and at two layers the wells' gain does not depend on it (published model cards):

| settled perplexity, two layers | trained with the pair force | trained without it |
| --- | ---: | ---: |
| no wells | 58.32 (SR2) | 58.51 (SR2-NP) |
| 16 exact wells | 54.24 (PMX-K16) | 54.21 (PMX-K16-NP) |
| gain from the wells | −7.0% | −7.35% |

### 8.2 Two explanations

Going from the left column of §1 to the right changes two things at once: the number of layers, 2 to 8, and the step of each layer, $\Delta t = 4$ to $\Delta t = 1$. The total integration time is the same, $T = L \Delta t = 8$.

- **Depth.** Eight layers, each with its own $V_{\theta}$, may supply by themselves the landscape the wells added to two layers. SR2-NP-L8 without wells settles at 49.19, already below PMX-K16-NP with them (54.21). The wells, as trained at two layers, are positional: swapping their occupations between sequences costs 0.00% (the PMX-K16-NP card), so what they add is a landscape that depends on the position, not on the content. Eight layers may build that from the context channels $\xi$ instead. This is the reasoning behind LW1.
- **Step.** Each layer integrates the wells' quadratic exactly over its step. Over a step of 4 a well can pull the state most of the way to its centre in one layer; over a step of 1 it pulls only part of the way, and the layer above sets the wells again from the new state. What the wells gave at two layers may be what an exact well does over a long step, which a step of 1 does not need.

Being over the stability wall does not separate them. At two layers nearly every mode ends over the wall with or without the wells (SR2-NP 95.8% at step 10,000, PMX-K16-NP 97.4%; 99.7% and 98.8% at step 20,000), so it is a property of the step of 4, not of the wells. At eight layers the wells arm has fewer modes over the wall than SR2-NP-L8 (10.4% against 26.0% at step 10,000).

The two explanations can both hold in part. A clean separation needs a GPU pair at a fixed depth with two steps, or at a fixed step with two depths; it is not proposed here.

### 8.3 The CPU readings (WD1 to WD3)

All three run on the best checkpoints, for inference only, on the 16 validation windows of the two-layer card: 4 batches of 4 sequences of 512 tokens from OpenWebText's validation split, drawn with seed 20261009. The checkpoints of SR2-NP, PMX-K16-NP and SR2-NP-L8 are on machine A; L8-PMX-K16-NP's best checkpoint is needed after its run ends.

**WD1, how much the trained model leans on the wells.** `debug/mechanism_ablations.py` on L8-PMX-K16-NP with the variants `wells_off` (every occupation set to zero, so no well acts), `wells_swap` (the occupations of another sequence in the batch) and `xi_ctx_swap` (the three context channels of $\xi$ from another sequence); and on SR2-NP-L8 with `xi_ctx_swap`. Each variant changes one path; the reading is the change in perplexity against the unchanged model on the same tokens, with the spread over the 16 sequences. The script's `tag` mode rebuilds the eight-layer run from its folder. At two layers the readings are +150.4%, 0.00% and +347.7%. Why: removing a mechanism measures how much the trained model routes through it, not what it is worth; at two layers the wells cost +150% to remove and are worth 7.35% when trained out.

**WD2, the wells' share of each layer's force.** `debug/layer_force_split.py` on PMX-K16-NP and L8-PMX-K16-NP: at each layer, from the layer's input state, the force is split into the part from $V_{\theta}$, $f_{\theta}$, and the part from the wells, $f_{w}$. The reading is the median over tokens of

$$s_{\ell} = \frac{\lVert f_{w} \rVert}{\lVert f_{\theta} + f_{w} \rVert}$$

at each layer $\ell$, and the cosine between $f_{\theta}$ and $f_{w}$. The force is per unit time, so the two depths compare directly; what a layer does with it scales with its step. Why: under the step explanation the wells' force at eight layers is small next to $V_{\theta}$'s or set along it; under the depth explanation it stays as large as at two layers.

**WD3, how well the state knows its position.** A new script: at the output of each layer, a ridge regression from the state $h \in \mathbb{R}^{384}$ to the logarithm of the token's position, $\log(1 + t)$, fitted on three of the four batches and scored by $R^{2}$ on the fourth (each batch held out in turn), for all four arms of §1. The ridge penalty is chosen on the fitting batches. Why: the wells carry position (WD1's `wells_swap` at two layers), so the depth explanation needs SR2-NP-L8's layers to carry position about as well as the wells arm's do, while at two layers SR2-NP should carry less than PMX-K16-NP.

**What each explanation predicts.**

| reading | depth explanation | step explanation |
| --- | --- | --- |
| WD1, removing the wells at eight layers | a large cost, of the order of the two-layer +150%: the model uses them, but depth would have done the same | a small cost: the wells barely act at a step of 1 |
| WD2, the wells' share of the force at eight layers | similar to two layers | well below two layers |
| WD3, position in the state | SR2-NP-L8 level with L8-PMX-K16-NP by the middle layers, while SR2-NP is below PMX-K16-NP | does not decide |

**Memory.** One reading at a time, at most 6 threads; the peak memory is printed with each run and is expected to stay under 8 GB (a 76.6M-parameter model, inference on 4 × 512 tokens).

### 8.4 Readings so far (the three finished arms)

Run on machine A on 2026-11-30, one at a time, 6 threads; peak memory 6.9 GB (two layers) and 12.2 GB (eight layers). L8-PMX-K16-NP follows when its run ends.

**WD2 at two layers** (`layer_force_split.py`, PMX-K16-NP; medians over tokens of the force norms, per unit time):

| layer | force from the bank | force from the wells | cosine between them |
| ---: | ---: | ---: | ---: |
| 0 | 0.158 | 0.092 | 0.39 |
| 1 | 0.164 | 0.618 | 0.08 |

At two layers the wells drive the second layer: their force is 3.8 times $V_{\theta}$'s there, and nearly orthogonal to it. The script now reads the number of layers from the folder's tag.

**WD3, $R^{2}$ of the position from the state** (`wd3_position_probe.py`; held-out batch, spread over the four held-out batches 0.005 to 0.07):

| state | SR2-NP | PMX-K16-NP | SR2-NP-L8 |
| --- | ---: | ---: | ---: |
| input of layer 0 | 0.574 | 0.603 | 0.497 |
| output of layer 0 | 0.640 | **0.792** | 0.614 |
| output of layer 1 | 0.017 | 0.061 | 0.602 |
| output of layer 2 | | | 0.589 |
| output of layer 3 | | | 0.566 |
| output of layer 4 | | | 0.515 |
| output of layer 5 | | | 0.371 |
| output of layer 6 | | | 0.163 |
| output of layer 7 | | | 0.056 |

- **At two layers the wells add position.** After the first layer the wells arm knows the position better than SR2-NP (0.79 against 0.64); both drop it at the last layer, whose state feeds the output head.
- **Eight layers without wells do not build more position.** SR2-NP-L8 peaks after its first layer at 0.61, at SR2-NP's level, and loses it over the last four layers. Depth does not reproduce what the wells add at two layers, at least as position read linearly. If the depth explanation holds, it is not through position: eight layers reach 49.19 without knowing the position better than two layers do.
- **What L8-PMX-K16-NP's reading will say.** If its first layers read near 0.79, the wells still add position at a step of 1 and the eight-layer model gains nothing from it: position stops being worth anything at depth. If they read near 0.61, the wells no longer add position at a step of 1, which is the step explanation.

**WD1 on SR2-NP-L8** (`mechanism_ablations.py tag`; base perplexity 50.20 on these windows): taking the context channels from another sequence costs +376.3% (per-sequence spread 40.6%), averaging them over the sequences at each position +100.9% (23.8%). At two layers PMX-K16-NP pays +347.7% for the swap, inside the spread of this one.

### 8.5 What a book claim would rest on

If the wells pay only at shallow depth, their benefit is to make a shallow model better at a fixed number of tokens. At two layers PMX-K16-NP reached SR2-NP's perplexity at step 20,000 (70.39) by step 13,500, and its level at step 25,000 (65.70) by step 16,000: about a third fewer tokens. Per step it costs 0.95 s against SR2-NP's 0.68 s (one A100 80 GB and 40 GB, from the two cards), 40% more, so in wall-clock time the two reach the same level at about the same time (12,800 s against 13,600 s to 70.39). The gain is in tokens and in the settled level at a fixed budget, not in time. The eight layers of SR2-NP-L8 give 15.9% for 2.42 s per step. No book wording until WD1 to WD3 are read on L8-PMX-K16-NP.

**The wording agreed with the author (2026-11-30), pending WD1 to WD3 on L8-PMX-K16-NP:** the Poisson-mode wells give *a better shallow model at a fixed number of tokens, about level in compute*. If the eight-layer readings confirm it, this is the wells' use case in the shallow family of models. It may extend beyond second order: at two layers the wells help the first-order models about twice as much as the second-order ones (0.128 against 0.064 in log perplexity at K = 2, the PM2-PMX16 card). Whether they help a shallow model that is not conservative, such as an attention arm, has not been measured.

### 8.6 If the step is the cause: the wells' time can be set apart from the layer's

In PMX each layer expands the wells' potential to second order at its input state and integrates that quadratic exactly over the layer's step, together with the stiff part of $V_{\theta}$ (`model_parf_multixi.py`, the `pmx` branch of the layer step). At a step of 4 the quadratic is held for four time units: it keeps pulling toward the well's centre with a spring's force for the whole step, where the Gaussian well itself would weaken as the state moves away from where it was expanded. At a step of 1 it is expanded again every time unit, and the flow is closer to that of the Gaussian wells. Because the quadratic is integrated exactly, how long it is held is a free choice, with no stability limit. Two changes would test this; each is a small code change and one GPU run at 0.53B tokens.

- **Expand the wells once per block of layers.** Every layer of a block of four computes its own wells' quadratic at the state that entered the block, not at its own input. Eight layers then hold each quadratic for four time units, as two layers do, while $V_{\theta}$ keeps its step of 1.
- **The wells in the first layer only, held for four time units.** At two layers the wells add the position at the first layer (WD3: 0.79 against 0.64). Wells in the first layer alone, integrated over a time of 4 before the layer's own step, would remove most of the wells' cost per step (1.28 to 1.49 times at every layer).

Neither is worth running unless WD1 to WD3 point to the step. If they point to depth, the wells do not need fixing at depth; they belong to the shallow models (§8.5).

### 8.7 The provisional plan (agreed with the author, 2026-11-30)

| what WD1 to WD3 show on L8-PMX-K16-NP | reading | next step |
| --- | --- | --- |
| the wells cost little to remove, a small share of the force, position near 0.61 | the step: at a step of 1 the wells barely act | the GPU run of §8.6, wells in the first layer only, held for four time units; the block version if that one does not recover the gain |
| the wells cost much to remove, a share of the force as at two layers, position near 0.79 | depth: the wells act, and eight layers gain nothing from them | no fix; the wells' use case is the shallow models (§8.5), and the book wording follows |
| mixed | both in part | the GPU run of §8.6 decides how much of the gain the step can recover |

### 8.8 The CPU queue when the best checkpoint arrives

Download the run folder of L8-PMX-K16-NP into `~/Downloads` (its `checkpoints/` with the best checkpoint), then, one at a time, at most 6 threads (from `notebooks/conservative_arch/scaleup/debug`, `F` the folder name):

1. WD1: `python3 mechanism_ablations.py OUT tag threads=6 folder=$F variants=wells_off,wells_swap,xi_ctx_swap,xi_ctx_posmean`
2. WD2: `THREADS=6 python3 layer_force_split.py so $F OUT`
3. WD3: `THREADS=6 python3 wd3_position_probe.py OUT $F`
4. PR1: `THREADS=6 python3 solve_precision.py OUT $F variants=wells32,vt32,osc32,vtchol,vtcholr,fast`

Each has run on at least one finished arm (§8.4, §4); the peak memory at eight layers is about 13 GB.

### 8.9 Is something wrong with the arm? The checkpoints answer

Read on this arm's checkpoints at steps 1,500, 3,000, 5,000 and 25,500 and on SR2-NP-L8's at 1,500, 3,000 and 5,000; the readings, tables and figures are in [Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md), with what the logs and the code showed before the checkpoints arrived (its §1.1).

- **No defect.** The wells reach every token at every layer (the LayerNorm after each layer puts every state on the same sphere), their force is several times the bank's, they are the same fixed landscape plus start-of-window clock as at two layers, and at step 25,500 removing them costs +156%, against +150% at two layers.
- **The depth explanation of §8.2 holds; the step explanation does not.** At step 1,500 the wells act at a step of 1 with a gain four times their two-layer gain at that step (5.8% on the probes' windows, in every position bucket); SR2-NP-L8 has caught up in every bucket by step 3,000. From then on the model routes through the wells what SR2-NP-L8 routes through its bank. The wells arm knows the position better than SR2-NP-L8 at every layer (WD3) and gains at most 1.2% from it.
- **Training moves the wells.** The same landscape at every layer at step 1,500; the top two layers by step 5,000; at step 25,500 the same centres as hills in layers 1 to 3 and wells in layers 6 and 7, balanced against each other (removing only the hills multiplies the perplexity by 73). One set of centres serves every layer, so a layer can only scale or flip it. The two-layer arm is built the same way, small hills in layer 0 against deep wells in layer 1 (×204 when only the hills go), so this arrangement is how the trained wells work, not what differs at depth. Below the top layers the wells' force along the sphere is nearly the same vector for every token (coherence 0.96 to 0.997): at depth they act mostly as a drift per layer.
- **The plan of §8.7, depth row:** no fix; the run of §8.6 is not indicated; the wells' use case is the shallow models (§8.5), with the book wording after the calls are scored.

**After the run (agreed with the author, 2026-12-02).** One book batch for the PMX experiments, drafted for the author's review once three things are in: LW1 to LW4 scored at the end of the run; [Cells 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7) (flow or maps) and 6b-9 (the damped geodesic) read, since they say whether the wells keep the smooth flow at eight layers; and the author's approval of the wording. At the level of design principles: the substitution of depth for the wells in §29 (*Competing Mechanisms*); the wells' use case, *a better shallow model at a fixed number of tokens, about level in compute*, where the book states what the wells are worth; an L8-PMX-K16-NP row in §23's table of arms and in the experiment index. The detail (the arrangement across layers, the removals, the coherence) stays in the note. The FO-b-PMX-K16-NP batch, drafted but not yet written, joins it. The diagnostic cells after Cell 6, in this order: 7, 6b-13, 6b-7, 6b-9, 6b-15, 6b-10, 6b-12. Read on 2026-12-02: [L8_PMX_K16_NP_Standard_Cells.md](L8_PMX_K16_NP_Standard_Cells.md).
