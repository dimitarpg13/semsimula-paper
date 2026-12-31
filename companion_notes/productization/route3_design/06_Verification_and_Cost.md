# 6. Verification and Cost

**What this file is.** What has been checked about route 3 and what it costs: the checks of the switch on the trained model (§6.1), the series against the eigendecomposition on the trained model (§6.2), an independent check of the mathematics on a random factor (§6.3), the end-to-end change (§6.4), the GPU timing (§6.5), and what remains open (§6.6). The scripts and outputs are listed in the [README](README.md#reproduce).

## 6.1 The switch on the trained model

`debug/route3_switch_check.py` on SR2-NP-L8's best checkpoint, one window of 512 validation tokens, Cell 6's training loss (cross-entropy, the $V_{\theta}$ regulariser, the Fock regulariser and the register repulsion), on the CPU. The model is built through the notebook's own Cells 0 to 5b, so the edited cells are exercised too. All checks pass:

| check | result |
| --- | --- |
| switch off, against the layer step at commit `0e5d39c` (its source compiled in the current module) | loss, logits and every gradient bit-identical |
| switch on, against the CPU prototype of [eigensolves_optimization/07](../eigensolves_optimization/07_The_CPU_Reading.md) | logits equal to 3.6e-6 of the largest logit |
| 40 terms against 20 | logits and gradients bit-identical |
| 20 terms in two pieces, and 12 terms, against 20 | logits within 1.3e-6 |
| layer checkpointing on against off, switch on | loss and every gradient bit-identical |
| the convergence statistic, per layer | 4.4e-13 at layer 0, at most 8.7e-15 at layers 1 to 7 |
| existing integrator tests (`parf/test_cfc_baoab.py`) | 12 passed |
| the resonance monitor's tests, with the new hook (`semsimula-diag`) | 142 passed |

That 40 terms reproduce 20 to the bit says the terms after the twentieth are below float32's resolution of the sums on this model, as Theorem 4 of [file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md) predicts for $\rho = 2.015$.

## 6.2 Against the eigendecomposition, on the trained model

The eigensolve study's reading 4 ([eigensolves_optimization/07](../eigensolves_optimization/07_The_CPU_Reading.md)): at the first A substep of every layer, for every token of 16 validation windows, with the substep's actual state, velocity and force, the series in float32 against the same flow from the full float64 eigendecomposition (all modes, with the code's own oscillator coefficients, the complement a damped free particle). Relative error of the displacement and of the velocity, worst layer:

| terms | displacement, 99th percentile | displacement, largest | velocity, 99th percentile | velocity, largest |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 1.4e-7 | 2.1e-7 | 6.8e-7 | 1.5e-6 |
| 20 | 1.2e-7 | 1.6e-7 | 1.6e-7 | 2.8e-7 |
| 30 | 1.2e-7 | 1.6e-7 | 1.6e-7 | 2.8e-7 |
| 40 | 1.2e-7 | 1.6e-7 | 1.6e-7 | 2.8e-7 |

From 20 terms on, the two agree to float32 rounding at every layer. How stiff the model is, layer by layer:

![SR2-NP-L8: omega times the half step of the top mode, quantiles over the tokens, by layer](../../figures/route3_design/rd_omega_tau.png)

**Figure 1.** The stiffest mode's $\omega \tau$ on SR2-NP-L8's best checkpoint, 16 windows: median, 90th and 99th percentiles and largest over the tokens, by layer, against the largest $\omega \tau$ for which 20 terms meet float32 by the bound of file 3 (about 3.07). Layer 0 is the stiffest, with a largest value of 1.99.

## 6.3 An independent check of the mathematics

The readings above test the code against itself on one model. The figure script `figures/_make_route3_design_figs.py` checks the derivation of [file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md) independently, in NumPy, on a random factor:

- **The factor.** $d = 384$, $P = 32$, 64 tokens. Each token's $G$ is a Gaussian random matrix mixed by a random orthogonal $32 \times 32$ matrix with singular values from 1 down to 0.03, a spread like a bank's; each token gets a random mass between 0.5 and 2, and random $v$ and $a$. $G$ is scaled per token so that the stiffest mode has $\omega \tau$ equal to 0.5, 2, 4 or 8; $\gamma = 0.1$ and $\tau = 0.5$, as in the model.
- **The reference.** The exact flow in float64: the eigendecomposition of $M$, the eigenvectors of $L$ by Lemma 1 of [file 2](02_The_SVD_in_the_Layer_Step.md), each mode advanced by the closed-form damped oscillator coefficients (in complex arithmetic, which gives the hyperbolic forms of the over-damped modes), the complement as a damped free particle.
- **The series.** The recurrence of Lemma 2 in float32, written independently of the model's code but with the same arithmetic.
- **The measure.** The error in the stiffest mode, where the series has to work, relative to the size of that mode's first terms ($\tau \lvert u_1^{\top} v \rvert + \tau^{2} \lvert u_1^{\top} a \rvert$ for the displacement, $\lvert u_1^{\top} v \rvert + \tau \lvert u_1^{\top} a \rvert$ for the velocity), the larger of the two, largest over the tokens. Measured over the whole vector instead, the error would be dominated by the many soft and free directions, where the series is exact after a few terms.

![The series in float32 against the exact flow, by number of terms, for four stiffnesses](../../figures/route3_design/rd_toy_check.png)

**Figure 2.** The error in the stiffest mode against the number of terms per piece, for four stiffnesses with one piece, and for the stiffest with four pieces.

| largest omega times tau | 12 terms | 20 terms | 30 terms |
| ---: | ---: | ---: | ---: |
| 0.5 | 6.4e-7 | 6.4e-7 | 6.4e-7 |
| 2 | 8.5e-6 | 4.1e-6 | 4.1e-6 |
| 4 | 3.1e-2 | 4.4e-6 | 4.6e-6 |
| 8 | 1.0e+2 | 4.0e-1 | 7.8e-5 |
| 8, in four pieces | 2.1e-5 | 6.5e-6 | 6.5e-6 |

- **Convergence as the theory says.** At SR2-NP-L8's stiffness ($\omega \tau$ up to 2) 12 terms are already close and 20 are at the floor; at 4, 20 terms suffice where the bound asked for 24; at 8, 20 terms do not, 30 do, and four pieces of 12 come close.
- **The rounding floor grows with the stiffness**, $6 \times 10^{-7}$, $4 \times 10^{-6}$ and $8 \times 10^{-5}$, as the $e^{\rho}$ factor of [file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md), §3.7 predicts; pieces lower it, to $6.5 \times 10^{-6}$ at $\omega \tau = 8$.

## 6.4 End to end

| reading | trained step | route 3 | change in perplexity |
| --- | ---: | ---: | ---: |
| 16 validation windows (the eigensolve study, perplexity) | 50.20 | | +0.086% |
| one window (`route3_switch_check.py`, training loss in nats) | 3.65015 | 3.65059 | +0.044% |

All of it is the scheme change of [file 4](04_The_Scheme_and_the_Gradient.md), §4.4: the same step computed by the eigendecomposition (`iso32`) moves the perplexity by the same 0.086%.

## 6.5 Cost

**The part each route replaces** (`ER.gpu_route_timing`, forward and backward, at 8,192 tokens, median of 10), on the G4 at SR2-NP-L8-2B's second session and on the A100 80 GB at its third ([eigensolves_optimization/08](../eigensolves_optimization/08_The_GPU_Reading.md) and [09](../eigensolves_optimization/09_The_A100_Reading.md)), and **the whole pass with the switch** on the A100 (`R3.gpu_switch_timing`, 16 windows of 512 tokens, median of 3):

![The G4 and A100 timing of the part of the layer step each route replaces, and the A100 whole pass with the switch](../../figures/route3_design/rd_gpu_timing.png)

**Figure 3.** Left: milliseconds per micro-batch (8 layers) for the current solve and A substeps, the Gram matrix and SVD alone, route 2, and route 3's two A substeps, on both cards. Right: the A100's whole forward and backward pass with the switch off, and on with the operator detached and live.

- **On the G4** route 3's part takes 164 ms per micro-batch against 1,135 ms, 6.9 times less, saving 970 ms per micro-batch and 1.94 s per optimizer step: about half the G4's step.
- **On the A100** it takes 282.1 ms against 522.5 ms, 1.85 times less, saving 240 ms per micro-batch. The SVD is half of the current part there; the other half is the oscillator series, whose small float64 kernels cost about 17 µs each on the A100's machine against about 4.6 µs on the G4's ([eigensolves_optimization/09](../eigensolves_optimization/09_The_A100_Reading.md), §9.5).
- **The whole pass on the A100**: 0.950 s with the switch off, 0.662 s with route 3 and the operator detached (1.43 times), 0.775 s with it live (1.23 times). The switch saves more than the route timing shows, since it also removes the O-step, the kick's projection and the solve's host waits. On the training step, with the optimizer and the rest unchanged, it gives about 1.33 times detached and 1.18 times live (2.32 s per step to about 1.74 and 1.97 s). The live operator's backward pass through the series and the Gram matrix costs 113 ms per micro-batch.

**Still to measure: the whole pass on the G4**, before Cell 6 of a G4 session:

```python
import sys; sys.path.insert(0, str(CA_DIR / 'scaleup' / 'debug')); import route3_switch_check as R3
R3.gpu_switch_timing(model)
```

It restores the switch, the gradients, the random states, the repulsion terms, the model's mode and the convergence statistic that Cell 6 prints (checked on the CPU).

## 6.6 Open

1. **The GPU timing of the switch on the G4**, live and detached operator (§6.5); on the A100 it is measured.
2. **The twin, SR2-NP-L8-r3**: SR2-NP-L8 at 0.53B tokens with route 3 and the operator live, with SR2-NP-L8's Cell 0, seed, batch order and evaluation grid ([`run_settings/sr2_np_l8_r3.py`](../../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_l8_r3.py)). Route 3 has been checked only at a step length of 1, so the twin is at eight layers. [File 8](08_The_Splitting_Error.md) measured the series step on weights trained with the current step; whether a model trained with the series step lands closer to its own flow is open, and R3T3 asks it. The calls, confirmed by the author on 2026-12-22:
   - **R3T1 (the perplexity matches).** The twin's settled perplexity, the mean of its last three evaluations, lies within 1% of SR2-NP-L8's 49.27: from 48.78 to 49.76. SR2-NP-L8's spread from seed to seed is not known, so a miss by less than about 1% would not separate the step from the noise of training.
   - **R3T2 (the series converges).** The logged `r3tail`, the largest ratio over tokens of the series' last term to its sum, is below 1e-6 at every logged step. It checks the implementation, at the logging steps only. In single precision the statistic reads exactly 0 when the true tail is below about $10^{-20}$, because the squares in the last term's norm underflow; above that it agrees with double precision (checked on the CPU on random factors at a set stiffness: $\omega \tau = 0.45$ gives $7.6 \times 10^{-24}$ in double precision and 0 in single, $\omega \tau = 0.7$ gives $1.8 \times 10^{-20}$ in both, $\omega \tau = 2$ gives $3.9 \times 10^{-13}$ in both). A reading of 0 therefore means a tail below about $10^{-20}$, which meets the call.
   - **R3T3 (the trained twin lands closer to its flow).** The splitting-error test of file 8, rerun on the twin's best checkpoint on the same tokens. For each step, take the median $e_h$ of each layer and the geometric mean over the eight layers, and the same for $e_v$. The call hits if both of the twin's series-step means are at least 10% below SR2-NP-L8's current-step means, 0.0998 and 0.5858 (the series step on SR2-NP-L8's weights gives 0.1011 and 0.5884). The geometric mean keeps layer 7's large velocity error from deciding the call alone. The margin is set above the largest difference between the two steps at one layer on the same weights (6%), since with one seed of each model the spread between trainings is unknown. The script runs on either model and scores the call (`splitting_error.py TWIN_DIR - r3t3 BASE_DIR`); about 46 minutes and 15 GB on six CPU threads.
   - **R3T1 and R3T2, scored 2026-12-22 from the training log.** The twin finished all 32,500 steps on a 102 GB card in 15.4 hours, evaluations included.
     - **R3T1 hits, near the edge of the band.** The twin settles at 49.66, the mean of 49.62, 49.88 and 49.47 at steps 31,500 to 32,500. That is 0.79% above SR2-NP-L8's 49.27, inside the band, which ends at 49.76. Its best evaluation is 47.86 at step 31,000, against SR2-NP-L8's 47.43 at the same step.
     - **R3T2 hits.** The largest of the 650 logged `r3tail` readings is $1.4 \times 10^{-11}$; 612 are above zero, and none is above $10^{-6}$.
     - **The paired evaluations.** The two runs see the same evaluation batches at the same steps, so their difference at each step is free of the batch draw. The twin leads early (0.020 nats lower in validation loss at step 5,000, 0.006 at 10,000) and trails from step 15,000 on, by 0.004 to 0.013 nats; over the last tenth of the run it trails by 0.008 nats, about 0.8%. Over all 65 evaluations the mean difference is 0.0001 nats. With one seed of each model, a lag this size cannot be told apart from the spread between trainings, but it is steady through the decay, so the 2B arms on the series step should be read against SR2-NP-L8-2B with it in mind.
     - **The step on the G4, across two runs.** The twin trained on the G4 (the 102 GB RTX PRO 6000 card) at 1.70 s a step, evaluations included: 55,418 s for 32,500 steps, 1.704 s from step 1,000 to 30,000. SR2-NP-L8 at 0.53B trained on one A100 80 GB in two sessions, so its hours do not compare. SR2-NP-L8-2B, the same model with the eigensolve, trained its second session on the same card type at 3.83 s a step (80,353 s from step 35,000 to 56,000; 3.84 s from 40,000), with the same batch shape (16 × 2) and an evaluation every 500 steps. So on the G4 the series step makes the training step about 2.2 times faster, as the G4 profile predicted (the two passes alone 3.26 s, about 1.9 s saved; [eigensolves_optimization/08](../eigensolves_optimization/08_The_GPU_Reading.md), §8.3). It is two runs, not one controlled timing: the controlled timing of the switch on the G4 is still item 1 above.
     - **R3T3 hits, scored 2026-12-22 on the CPU** ([file 8](08_The_Splitting_Error.md), §8.11). The twin's series step lands closer to its frozen flow than SR2-NP-L8's current step: the geometric means over the layers of the median errors are 0.0786 in position and 0.400 in velocity, against 0.0998 and 0.586, ratios of 0.787 and 0.684 (a hit needs both at or below 0.9). On the twin's own weights the current step reads the same as the series step to within 2.3% at every layer, so what changed is the trained layers, not the step: the twin's layers are closer to their flows whichever step evaluates them. The gain sits at layers 0, 2, 3 and 7; layers 5 and 6 are worse in velocity. One seed of each model.
     - **The diagnostic cells, read 2026-12-22.** On the twin's best checkpoint (step 31,000), against SR2-NP-L8's best (the same step), with the same cells and settings. One seed of each model, so no difference below is shown to be the step's.
       - **Gate 1** (Cell 6b-7): resetting the velocity between layers costs 1.065 nats, against 1.071.
       - **Gate 3** (Cell 6b-7): the twin's stack refines with less loss on both sides of its trained eight steps. Splitting the depth time of 8 into 12, 16, 24 and 32 steps costs 0.19, 0.49, 1.23 and 1.75 nats, against 0.28, 0.65, 1.47 and 2.06; six steps cost 0.37 nats, against 1.09. Both still read as maps rather than a flow: the cost grows away from eight steps in both directions.
       - **Cell 6b-9**: the step's distance from the bare $V_\theta$ geodesic, relative to the step and averaged over the layers, is 1.36, against 1.52. Cell 6b-12 confirms, token by token, that the $V_\theta$ geodesic step followed by the LayerNorm projection is the whole step, as it must be with no pair force and no reverse channel.
       - **Cell 6b-10**, against the matched GPT-2 at 0.53B on the same tokens: the coherence of successive steps (tangential) is 0.830, against 0.833; the finite-difference forecast error 0.561, against 0.572; the forecast error with the model's own velocity 0.478, against 0.430; the perturbation growth per step 0.955 for both. GPT-2 reads 0.195, 1.314 and 0.980.
       - **Cell 6b-13: the twin is stiffer.** The median of $\omega \Delta t$ at the endpoint is 2.31, against 1.63, and 65.1% of the readings lie past 2, against 29.0%. Layers 1 to 5 carry the difference, with medians of 2.04 to 2.77 against 1.41 to 1.92; layer 0 is stiff in both (2.95 and 3.18), and layers 6 and 7 differ little. The largest reading is 4.40, so $\omega \tau$ stays below 2.2, inside the range where 20 terms of the series reach single-precision rounding. Both steps integrate the stiff modes exactly, so this reads stiffness, not instability. Its cause is not identified.
       - **Cell 7**: the registers do nothing, as designed: 46.50 with and without them on the probe batches.
3. **The resonance monitor's hook** is in `semsimula-diag` (commit 592168c, 2026-12-21), which Colab clones fresh each session.
4. **The variable-step flow-retention arm** uses the current solve (decided 2026-12-31), which keeps it comparable with the fixed-step trunk and the branch probe; route 3 would have made it about 1.23 times cheaper on the A100 ([SR2_NP_L8_2B_VS.md](../../depth_ladder/SR2_NP_L8_2B_VS.md), §7).
5. **The CPU tests**, queued in [file 7](07_The_CPU_Queue.md). The first, which step lands closer to the layer's flow, has run ([file 8](08_The_Splitting_Error.md)): at the trained step neither does; two candidates remain.
