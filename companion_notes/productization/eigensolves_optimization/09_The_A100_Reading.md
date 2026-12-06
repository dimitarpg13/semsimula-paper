# 9. The A100 Reading

**What this file is.** The A100 measurement of the step's budget ([file 2](02_Where_the_Training_Step_Goes.md)), of the routes' cost ([file 7](07_The_CPU_Reading.md), §7.5) and of route 3's switch on the whole forward and backward pass ([route3_design/06](../route3_design/06_Verification_and_Cost.md), §6.5), taken at the start of SR2-NP-L8-2B's third session. It completes the G4 reading of [file 8](08_The_GPU_Reading.md) and compares the two cards.

## 9.1 Data and run

- **Card.** NVIDIA A100-SXM4-80GB, 85.1 GB, Colab.
- **Model.** SR2-NP-L8-2B as resumed at step 56,344, before Cell 6, with `LAYER_CHECKPOINT = False`, as the session trains. The weights do not change the cost of any operation measured here.
- **Commands.** After Cell 5b, `ER.gpu_profile(model)` and `ER.gpu_route_timing(model)` from `debug/eigensolve_routes.py`, and `R3.gpu_switch_timing(model)` from `debug/route3_switch_check.py`. All three take a batch of 16 windows of 512 tokens of random tokens and restore everything they touch.
- **Outputs.** `scaleup/results/eigensolve_routes/gpu_a100_sr2np_l8_2b_session3_output.txt` (profile and routes) and `scaleup/results/route3_switch/gpu_a100_sr2np_l8_2b_session3_output.txt` (switch).

## 9.2 Where the forward and backward pass goes on the A100

One forward and backward pass of a micro-batch takes 0.971 s, or 1.512 s with the profile's events (forward 0.755, backward 0.757). By component, with the G4's shares of file 8 beside them:

| component | forward, s | backward, s | share | share on the G4 |
| --- | ---: | ---: | ---: | ---: |
| oscillator coefficients | 0.212 | 0.168 | 25.1% | 2.7% |
| not labelled | 0.009 | 0.276 | 18.9% | 7.1% |
| mode solve: Gram matrix and SVD | 0.256 | 0 | 16.9% | 64.8% |
| well parameters (the well generator) | 0.046 | 0.106 | 10.1% | 7.4% |
| Fock registers and glue | 0.100 | 0 | 6.6% | 4.2% |
| rest of the layer step | 0.030 | 0.055 | 5.6% | 3.6% |
| curvature factor G | 0.023 | 0.052 | 5.0% | 3.6% |
| exact substeps | 0.031 | 0.032 | 4.2% | 1.7% |
| forces | 0.027 | 0.034 | 4.0% | 2.7% |
| context channels | 0.009 | 0.015 | 1.5% | 1.0% |
| head, loss, rest of the mode solve, embedding, O-step, LayerNorm, other | 0.013 | 0.018 | 2.0% | 1.3% |

- **The solve is a quarter of the pass on this card.** The eight float64 SVDs and the Gram matrices around them take 0.256 s, 32 ms per layer call: 26% of the plain 0.971 s (16.9% of the instrumented total). On the G4 they took 1.07 s, 65%. The route timing of §9.3, which runs without the profile's events, gives the same 254.5 ms.
- **Against the A100 estimate** of [file 2](02_Where_the_Training_Step_Goes.md), §2.4: the solve was put at 205 ms per micro-batch (125 to 285 ms), with the SVD at 10 to 30 ms per call; measured, 255 ms and 32 ms, at the top of the range. The well generator, the estimate's largest item at 263 ms, takes 0.152 s.
- **The events cost much more here than on the G4**: 0.54 s on a 0.97 s pass, against 0.02 s on the G4. They add host work for every labelled call and every autograd node, so the shares of the parts made of many small operations are inflated on this card: the oscillator coefficients (the 40-term float64 series that launches 74% of the pass's kernels, [file 2](02_Where_the_Training_Step_Goes.md), §2.4) and the unlabelled backward nodes. Read their shares as upper bounds. The SVD, one batched call per layer, is not affected.

## 9.3 The routes on the A100

`gpu_route_timing` times, at layer 3, the part of the layer step each route replaces, forward and backward, median of 10 calls, with CUDA events and without the profile's instrumentation:

| what is timed | ms per layer call | ms per micro-batch (8 layers) | on the G4, ms per micro-batch |
| --- | ---: | ---: | ---: |
| the Gram matrix and SVD alone | 31.8 | 254.5 | 1,060.5 |
| the current solve and the two A substeps | 65.3 | 522.5 | 1,134.6 |
| route 2: the 3 strongest wells' block in place of the solve | 50.7 | 405.2 | 354.9 |
| route 3: the two A substeps by the series, no solve | 35.3 | 282.1 | 164.3 |

- **Route 3** is 1.85 times faster than the current solve and substeps on this part and saves 240 ms per micro-batch, against 6.9 times and 970 ms on the G4.
- **The SVD is half of the current part here**, 31.8 of 65.3 ms. The other half, the oscillator coefficients and the two A substeps, takes 33.5 ms per layer call, against 9.2 ms on the G4.
- **Route 2** as it passed on the CPU, with the exact solve kept at layer 0 (`dom3x0`), saves seven times 14.7 ms, 103 ms per micro-batch, about 0.2 s per step: about 9% on this card, against 1.36 s per step on the G4.

## 9.4 The route-3 switch on the whole pass

`gpu_switch_timing` runs the whole model, forward and backward, at the training batch, with the switch off, on with the operator detached (tag `r3d`), and on with it live (tag `r3`); median of 3 passes after a warm-up:

| setting | seconds per forward and backward | speed against the current solve |
| --- | ---: | ---: |
| switch off (the current solve) | 0.950 | 1.00 |
| route 3, operator detached | 0.662 | 1.43 |
| route 3, operator live | 0.775 | 1.23 |

- **On the training step.** Between evaluations, session 1 of this run trained at 2.32 s per optimizer step on the same card (116 s per 50 steps). Two passes take 1.90 s of it, which leaves 0.42 s for the optimizer, the clipping, the data and the logging. With that part unchanged, route 3 gives about 1.74 s per step with the operator detached, 1.33 times faster, and about 1.97 s with it live, 1.18 times. The estimate of [file 2](02_Where_the_Training_Step_Goes.md) was 1.33.
- **The switch saves more than the route timing shows**: 288 ms per micro-batch with the operator detached, against 240 ms in §9.3, because it also removes the O-step, the kick's projection and the solve's two host waits per layer, which the route timing leaves out.
- **The live operator costs 113 ms per micro-batch**: the backward pass through the series and the Gram matrix, which the detached operator does not run.
- **Against FF14.** SR2-NP-L8 trains at 2.41 s per step against FF14's 0.43 s, 5.6 times ([Training_Step_Optimization_Roadmap.md](../Training_Step_Optimization_Roadmap.md), §1). With route 3 that becomes about 1.81 s, 4.2 times, with the operator detached, and about 2.04 s, 4.7 times, with it live.

## 9.5 The two cards

| part | A100 | G4 | faster card |
| --- | ---: | ---: | --- |
| the Gram matrix and SVD, ms per layer call | 31.8 | 132.6 | A100, 4.2 times |
| the oscillator coefficients and the two A substeps, ms per layer call | 33.5 | 9.2 | G4, 3.6 times |
| route 3's two A substeps, ms per layer call | 35.3 | 20.5 | G4, 1.7 times |
| everything outside the solve, s per micro-batch | 0.72 | 0.57 | G4, 1.25 times |
| the whole forward and backward pass, s per micro-batch | 0.97 | 1.63 | A100, 1.7 times |

- **The SVD follows float64 arithmetic.** The A100's float64 rate is several times the G4's, and so is its SVD speed.
- **The oscillator series does not.** It is float64 too, yet the G4 runs it 3.6 times faster. Its kernels act on tensors of 8,192 tokens by 16 modes, about a megabyte each, so each kernel's arithmetic and memory traffic take about a microsecond on either card, and its cost is the cost of launching it. The oscillator coefficients and the substeps launch about 2,000 kernels per layer call (15,000 and 1,100 per micro-batch, [file 2](02_Where_the_Training_Step_Goes.md), §2.3): about 17 µs per kernel on the A100's machine, about 4.6 µs on the G4's. The 4 µs per kernel that file 2's estimate assumed fits the G4, not the A100; on the A100 the series takes about four times the 60 ms the estimate gave it.
- **The likely cause is the host.** In eager PyTorch every small operation costs host time in Python and in the dispatcher, of the order of 5 to 20 µs depending on the processor, and when the kernels are this small that host time sets the rate. Colab's A100 and G4 runtimes run on different host machines. The profile's events point the same way: they add host work per operation, and they cost 0.54 s on the A100 against 0.02 s on the G4. This reading does not measure the host directly; `lscpu` in the runtimes' terminals names the processors.
- **Under route 3 the two cards come close.** The A100's pass falls to 0.66 s with the operator detached; the G4's, by its route timing, to about 0.66 s or less (its switch timing has not run yet). Route 3 removes the float64 work that slows the G4 and the oscillator series that slows the A100.

## 9.6 What changes

- **Route 3 on the A100 is worth what the estimate said**: 1.33 times on the step with the operator detached, 1.18 times with it live; on the G4 about 2 times. The choice of operator for the twin now has a measured price: the live operator costs about 13% per step more than the detached one.
- **Route 2 is not worth it on the A100**: about 9% on the step, against the 1.36 s per step it saves on the G4. Route 3 is the route on both cards.
- **Fusion is worth more on the A100 than the roofline estimate said.** The parts made of many small kernels run three to four times slower per kernel on the A100's machine than on the G4's. Route 3 removes the largest of them, the oscillator series, but its own series is the same kind of work (35.3 ms per layer call here against 20.5 on the G4). CUDA graphs or `torch.compile`, which remove the per-kernel host cost, are the measurement after route 3 ([Training_Step_Optimization_Roadmap.md](../Training_Step_Optimization_Roadmap.md), §2).
- **SR2-NP-L8-2B keeps the current solve** to its end; the switch changes the model's arithmetic ([file 6](06_Route_3_The_Flow_Without_Eigenvectors.md), §6.3).
- **Next.** `R3.gpu_switch_timing(model)` at the start of a G4 session, and the route-3 twin.
