# 8. The GPU Reading

**What this file is.** The first GPU measurement of the step's budget ([file 2](02_Where_the_Training_Step_Goes.md)) and of the routes' cost ([file 7](07_The_CPU_Reading.md), §7.5), taken on the G4 at the start of SR2-NP-L8-2B's second session. The A100 reading, taken at the start of the third session, is in [file 9](09_The_A100_Reading.md); §8.4 sets out what was expected for that card from the G4 reading.

## 8.1 Data and run

- **Card.** NVIDIA RTX PRO 6000 Blackwell Server Edition, 102 GB, Colab's G4.
- **Model.** SR2-NP-L8-2B as resumed at step 34,886, before Cell 6, with `LAYER_CHECKPOINT = False`, as the session trains. The weights do not change the cost of any operation measured here.
- **Commands.** `ER.gpu_profile(model)` and `ER.gpu_route_timing(model)` from `debug/eigensolve_routes.py`, after Cell 5b. They take a batch of 16 windows of 512 tokens, random tokens for the profile; [file 2, §2.5](02_Where_the_Training_Step_Goes.md) and the function's docstring describe the method. Both restore everything they touch.
- **Output.** `scaleup/results/eigensolve_routes/gpu_g4_sr2np_l8_2b_session2_output.txt`.

## 8.2 Where the forward and backward pass goes on the G4

One forward and backward pass of a micro-batch takes 1.628 s, or 1.648 s with the profile's events (forward 1.291, backward 0.358). By component:

| component | forward, s | backward, s | share |
| --- | ---: | ---: | ---: |
| mode solve: Gram matrix and SVD | 1.068 | 0 | 64.8% |
| well parameters (the well generator) | 0.036 | 0.086 | 7.4% |
| not labelled | 0.009 | 0.107 | 7.1% |
| Fock registers and glue | 0.070 | 0 | 4.2% |
| curvature factor G | 0.023 | 0.037 | 3.6% |
| rest of the layer step | 0.022 | 0.037 | 3.6% |
| oscillator coefficients | 0.018 | 0.027 | 2.7% |
| forces | 0.017 | 0.027 | 2.7% |
| exact substeps | 0.013 | 0.014 | 1.7% |
| context channels | 0.006 | 0.010 | 1.0% |
| head, loss, rest of the mode solve, embedding, O-step, LayerNorm, other | 0.008 | 0.013 | 1.3% |

- **The solve is the step on this card.** The eight float64 SVDs and the Gram matrices around them take 1.07 s of 1.65 s, 65%, all in the forward pass: 133 ms per layer call. The other components together take 0.57 s.
- **Against the A100 estimate.** The budget put the solve at 205 ms per micro-batch on the A100 (125 to 285 ms), 23% of an estimated 879 ms, with the SVD at 10 to 30 ms per call. On the G4 one call takes 133 ms. The other components take 0.57 s here against 0.67 s in the A100 estimate; the two are not measured the same way, but outside the solve the G4 is not the slow card.
- **The well generator** was the budget's largest item on the A100, 263 ms, 30%. On the G4 it takes 0.12 s, 7.4%: the float32 work is not what makes this card slow.
- **Not labelled**: autograd nodes of the backward pass that carry no component's label, 0.107 s.

## 8.3 The routes on the G4

`gpu_route_timing` times, at layer 3, the part of the layer step each route replaces, forward and backward, median of 10 calls:

| what is timed | ms per layer call | ms per micro-batch (8 layers) |
| --- | ---: | ---: |
| the Gram matrix and SVD alone | 132.6 | 1,060.5 |
| the current solve and the two A substeps | 141.8 | 1,134.6 |
| route 2: the 3 strongest wells' block in place of the solve | 44.4 | 354.9 |
| route 3: the two A substeps by the series, no solve | 20.5 | 164.3 |

- **Route 3** is 6.9 times faster than the current solve and substeps, and saves 970 ms per micro-batch, 1.94 s per optimizer step. The forward and backward pass would fall from 1.63 s to about 0.66 s per micro-batch. The timing leaves out the kick's projection and the O-step, which route 3 also removes, so the saving is if anything understated.
- **Route 2** as it passed on the CPU keeps the exact solve at layer 0 (`dom3x0`, +0.020% perplexity; [file 7](07_The_CPU_Reading.md), §7.4): seven layers at 44.4 ms and one at 141.8 ms save 682 ms per micro-batch, 1.36 s per step.
- **The SVD is nearly all of the current part:** 132.6 of 141.8 ms. The substeps and the oscillator coefficients are 9 ms.

What the step itself takes on the G4 comes from Cell 6's log: two forward and backward passes, 3.26 s at the plain timing, plus the optimizer, clipping, the host waits and the evaluations. Route 3 would take about 1.9 s off it, roughly halving it.

## 8.4 Against the A100

**What was expected before the A100 was measured** ([file 9](09_The_A100_Reading.md) has the measurement):

- **The budget's estimate** ([file 2](02_Where_the_Training_Step_Goes.md), §2.4): the solve 205 ms per micro-batch (125 to 285), 23% of the estimated compute, at least 12% of the measured step; route 3 about 1.33 times on the step.
- **One measurement on both cards.** On L8-PMX-K16-NP, whose $V_{\theta}$ solve is the same, moving $V_{\theta}$'s solve and the oscillator coefficients from float64 to float32 saved 1.05 s per forward and backward on the G4 and 0.15 s on the A100 80 GB ([L8_PMX_K16_NP_Wells_at_Depth.md §4](../../depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md#4-memory-and-time)). The G4's float64 cost for the same arithmetic is about seven times the A100's. The 1.05 s on the G4 matches the 1.07 s of §8.2.

With the A100's float64 cost about a seventh of the G4's, the solve's share there should stay near the budget's 23%, not 65%, and route 3 should give about 1.2 to 1.33 times on the step, not 2. Measured on the A100 ([file 9](09_The_A100_Reading.md)): the solve takes 26% of the pass, and route 3 gives 1.33 times on the step with the operator detached, 1.18 times with it live.

## 8.5 What changes

- **Route 3 is worth more than the CPU reading said**, by a factor that depends on the card: about 1.33 times on the A100 by the estimate, about 2 times on the G4 by measurement. The G4 is one of the cards Colab assigns (this session, and two of L8-PMX-K16-NP's three), and the larger saving applies to every session that lands on it.
- **The decision of [file 7](07_The_CPU_Reading.md), §7.5, stands.** Route 3 goes into the model behind a switch that defaults to the current solve, and a twin of a trained SR2 arm with the same Cell 0 and seed tests it in training. The switch changes the model's arithmetic (the scheme change of [file 6](06_Route_3_The_Flow_Without_Eigenvectors.md), §6.3, +0.086% perplexity), so SR2-NP-L8-2B keeps the current solve to its end.
- **Next.** The A100 profile and the switch's GPU timing ran at the start of SR2-NP-L8-2B's third session ([file 9](09_The_A100_Reading.md)). The switch's timing on the G4 is still to run.
