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

**On the G4, measured** (`ER.gpu_route_timing`, SR2-NP-L8-2B's second session, before Cell 6; [eigensolves_optimization/08](../eigensolves_optimization/08_The_GPU_Reading.md)): the part of one layer step each route replaces, forward and backward, at 8,192 tokens, median of 10.

![The G4 timing of the part of the layer step each route replaces](../../figures/route3_design/rd_gpu_timing.png)

**Figure 3.** Milliseconds per micro-batch (8 layers) for the current solve and A substeps, the Gram matrix and SVD alone, route 2, and route 3's two A substeps.

Route 3's part takes 164 ms per micro-batch against 1,135 ms, 6.9 times less, saving 970 ms per micro-batch and 1.94 s per optimizer step: about half of the G4's step. The timing was of the CPU prototype's substep at one layer; it leaves out the O-step and the projection in the kick, which route 3 also removes.

**On the A100, estimated**: the solve is about 23% of the step's compute, and route 3 should give about 1.33 times on the step ([eigensolves_optimization/02](../eigensolves_optimization/02_Where_the_Training_Step_Goes.md), [06](../eigensolves_optimization/06_Route_3_The_Flow_Without_Eigenvectors.md)). One measurement on both cards, of the float64 work alone, puts the A100's float64 cost at about a seventh of the G4's, which is why the gain is card-dependent.

**The measurement to run**, before Cell 6 of a session on any card, now that the switch is on GitHub: the whole forward and backward pass with the switch off, on, and on with the live operator.

```python
import sys; sys.path.insert(0, str(CA_DIR / 'scaleup' / 'debug')); import route3_switch_check as R3
R3.gpu_switch_timing(model)
```

It restores the switch, the gradients, the random states, the repulsion terms and the model's mode (checked on the CPU). On an A100, the two profile cells of the eigensolve study belong in the same slot.

## 6.6 Open

1. **The GPU timing of the switch** itself, on the G4 and on an A100, live and detached operator (§6.5).
2. **The twin**: SR2-NP-L8 at 0.53B tokens with route 3, same Cell 0 and seed, judged against the seed-to-seed spread; route 3 has been checked only at a step length of 1, so the twin is at eight layers. It waits for the GPU, which SR2-NP-L8-2B holds.
3. **The resonance monitor's hook** must be pushed to `semsimula-diag` before any route-3 run, since Colab clones that repository fresh each session.
4. **The variable-step flow-retention arm**: the current solve, which keeps it comparable with the fixed-step trunk, or route 3, which makes it cheaper; to be decided before it launches.
