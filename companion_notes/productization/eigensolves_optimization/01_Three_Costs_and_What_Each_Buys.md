# 1. Three Costs and What Each Buys

**What this file is.** The introduction to the folder. The layer step of the SR2 arms pays for its arithmetic in three ways that a GPU handles badly: (a) float64 arithmetic, (b) a small eigensolve for every token at every layer, and (c) long chains of small elementwise kernels. For each: where it sits in the step, how large a share of the step it is, and how much faster the step would be without it or with it reduced. The shares come from the operation-level budget of [file 2](02_Where_the_Training_Step_Goes.md), a roofline estimate for the A100 80 GB that runs SR2-NP-L8-2B, and from the A100 timings already on record; the speed-ups are estimates until a GPU timing confirms them. The rest of the folder takes up (b).

## 1.1 The step budget in one picture

The GPU is not idle: during training it runs a kernel 94 to 100% of the time at a mean of 337 W, near its 400 W limit ([plan note §8](../../depth_ladder/Conservative_Parity_at_2B_Plan.md)). A shorter step therefore needs less work or cheaper work. Per training micro-batch (16 windows of 512 tokens, forward and backward) the estimate is 0.88 s, two micro-batches per optimizer step, against 2.42 s per step measured with the evaluations and checkpoint saves:

![Estimated time per component of one training micro-batch on an A100 80 GB](../../figures/eigensolves_optimization/eo_step_budget.png)

The well bank (the well generator, the curvature factor, the mode solve, the oscillator coefficients, the exact substeps and the forces) is 78% of it. The parts a transformer also has are 6%.

**How the speed-ups below are computed.** If a lever removes a fraction $f$ of the step's time, or makes that fraction $s$ times faster, the step becomes

$$
S = \frac{1}{1 - f + f / s}
$$

times faster (Amdahl's law). The fractions are taken from the budget, with the range that the unmeasured SVD cost gives (10 to 30 ms per call).

## 1.2 (a) Float64 arithmetic

**Where it is.** Three places, all inside the solve and its coefficients ([file 3](03_The_Mode_Solve_in_the_Layer_Step.md)): the decomposition of each token's $32 \times 32$ Gram matrix (a batched Jacobi SVD), the casts and the product that turn its eigenvectors into those of the curvature (41 GB of float64 traffic per micro-batch), and the damped-oscillator coefficients, a 40-term series of float64 elementwise kernels (35 GB). The PMX arms add a second float64 solve, the wells'. Float64 was introduced on 2026-09-17, when the float32 decomposition failed at the first training step: forming the Gram matrix squares the condition number of the factor.

**What dropping it buys, measured.** On L8-PMX-K16-NP, whose well bank is the same, moving the well bank's solve and the oscillator coefficients to float32 saved 0.151 s of 1.474 s per forward and backward on an A100 (10%), and 1.05 s of 2.79 s on the G4 card (38%), whose float64 runs at one sixty-fourth of its float32 rate ([Mode_Solves_Without_Float64.md](../Mode_Solves_Without_Float64.md)). The plain float32 solve is not accurate enough at eight layers (logits off by $2.9 \times 10^{-2}$); the accurate float32 route (a float64 Cholesky factor, a float32 SVD of it, one refinement step) saved 0.088 s, 6%, on the A100.

**For the SR2 arms at eight layers:** about 0.09 to 0.15 s per micro-batch, so 0.18 to 0.30 s of the 2.42 s step: **1.08 to 1.14 times** faster on an A100 (1.08 with the accurate route), several times more on the G4. It leaves the solve itself, its host synchronisations and its kernels in place.

## 1.3 (b) The per-token eigensolves

**Where it is.** Once per layer step, for each of the 8,192 tokens of a micro-batch, the code decomposes the curvature of the well bank at the token, $L = G G^{\top}$ with $G$ of 32 columns, to find its stiff modes, which the integrator then moves exactly ([file 3](03_The_Mode_Solve_in_the_Layer_Step.md)). Eight batched solves per micro-batch, sixteen per optimizer step, each with two host synchronisations.

**Its share.** 205 ms of the 879 ms per micro-batch in the central estimate, 23% (16 to 30%). Independently, the L8-PMX timing puts it above 0.30 s per optimizer step, over 12% of the measured step, since that timing removed only its float64 premium. (An earlier figure of 0.23 s per step, 10%, came from a timing of the function's first, float32 version and is superseded.)

**What removing it would buy:** at most **1.30 times** (1.19 to 1.42) in the estimate. What the three physics routes of files 4 to 6 recover, from the CPU reading of [file 7](07_The_CPU_Reading.md):

- **Route 1, warm start** from the previous layer's modes: closed. The curvature changes by a third to a factor of four from one layer to the next and its stiff directions rotate; the corrected modes are wrong and the perplexity triples ([file 4](04_Route_1_Warm_Start_Along_the_Flow.md)).
- **Route 2, dominant wells**: solve only the strongest wells' block. From layer 1 on, the three or four strongest wells carry the whole curvature; layer 0 does not localise and keeps the full solve. With the 4 strongest wells at layers 1 to 7 (a $16 \times 16$ block, in effect the 16 modes the solve keeps now) the model is unchanged, perplexity −0.001% and logits within $4 \times 10^{-3}$; with the 3 strongest, +0.02%. It shrinks seven of the eight decompositions to an eighth of their work or less but keeps the float64 work around them, the synchronisations and the oscillator series: about **1.1 to 1.15 times** in the estimate ([file 5](05_Route_2_Dominant_Wells.md)).
- **Route 3, the flow without eigenvectors**: compute the exact flow as a series in time with $32 \times 32$ matrix-vector products in float32, with no decomposition at all. It agrees with the eigendecomposition to float32 rounding and moves the trained model's perplexity by +0.086%, all of it from the scheme change it implies (all 32 modes exact, friction inside the flow). It removes the solve, its float64 work, its synchronisations *and* the oscillator series: about **1.33 times** (1.21 to 1.46) in the estimate, the 2.42 s step to about 2 s, if its small kernels run near the memory bandwidth ([file 6](06_Route_3_The_Flow_Without_Eigenvectors.md)).

## 1.4 (c) Long chains of small kernels

**Where it is.** A micro-batch launches 20,074 kernels. Two kinds matter:

1. **The oscillator series**: 14,939 kernels, 74% of all, each on a megabyte, launched forward and, because the mass is learned and the coefficients depend on it, again backward. At a floor of 4 µs per kernel, about 60 ms per micro-batch, 7%.
2. **Memory-bound elementwise chains**: the curvature factor, the forces, the rest of the layer step and the backward pass of the well generator push 529 GB per micro-batch through one kernel per operation, 391 ms of the estimate, 45%.

**What reducing it buys.**

- *The series.* `SERIES_TERMS_AUTO` (already in `cfc_baoab.py`) cuts the 40 terms to the number the friction needs, at least 8, identical to the 40-term sum to float64 rounding; evaluating the coefficients outside autograd, with the derivative in the mass added in closed form, would remove the backward half. Together up to about 50 ms per micro-batch: **about 1.06 times**. Route 3 removes the series altogether.
- *Fusion.* A compiler that fuses each elementwise chain into one kernel reads and writes each tensor once instead of once per operation. If that halves the 529 GB, about 195 ms per micro-batch: **up to about 1.3 times**, the largest of the three levers on paper and the least certain. `torch.compile` gave 1.02 to 1.39 times on the layer step's core for CPU inference ([Stage2_Decoding.md §5](../Stage2_Decoding.md#5-torchcompile)); on the GPU in training it is unmeasured, and the SVD's host synchronisations and the autograd graph through the step are where it would break.

## 1.5 The largest item is none of the three

The well generator, 263 ms of the 879 per micro-batch (30%), is ordinary dense matrix arithmetic: per token and layer, maps from the 1,920-wide context to the 8 wells' centres, precisions, factors and weights, 13.9 TFLOP per micro-batch, fifteen times the output head ([file 2](02_Where_the_Training_Step_Goes.md), [file 3 §3.7](03_The_Mode_Solve_in_the_Layer_Step.md)). Running it in bf16 (`AMP_BF16`, already in the notebook: the generator, the context channels, the head and the Fock gates in bf16, the layer step in float32) would double its tensor-core rate; on 2026-10-18 that switch made a step only 2% faster ([Side_Probes_CG8_DP_F0_RF_MT_BF.md §5.26](../../depth_ladder/Side_Probes_CG8_DP_F0_RF_MT_BF.md#526-bf-selective-bf16-training-draft-not-binding)), but that was an earlier configuration, with the pair force and before the generator was the largest item; in the present budget it could save 90 to 130 ms per micro-batch, **1.1 to 1.17 times**, and it needs a new timing. A narrower generator is not on the table: the factor map through a bottleneck of 512 (twin PB) trained 7.9% worse ([Stage3c_Twin_PB_Precision_Bottleneck.md](../Stage3c_Twin_PB_Precision_Bottleneck.md)).

## 1.6 Summary

| lever | what it changes | estimated step speed-up on the A100 | new arm needed | state |
| --- | --- | --- | --- | --- |
| (a) solves in float32, accurate route | precision of the solve | 1.08 | yes, tag `ms32` | accuracy checked at eight layers; planned |
| (b) route 1, warm start | the solve | none | | closed |
| (b) route 2, dominant wells | the solve at layers 1 to 7 | 1.1 to 1.15 | yes | 4 wells: −0.001% perplexity on the CPU, the trained model |
| (b) route 3, flow without eigenvectors | the solve, its float64, its synchronisations, the oscillator series | 1.33 (1.21 to 1.46) | yes | exact to float32 rounding, +0.086% perplexity on the CPU; GPU timing next |
| (c) shorter oscillator series, outside autograd | kernel count | 1.06 | no (the same values to float64 rounding) | the shorter series is a switch already |
| (c) fusion of elementwise chains | memory traffic | up to 1.3 | no (same arithmetic) | unmeasured on the GPU |
| bf16 well generator | the largest item | 1.1 to 1.17 | yes, tag `bf16` | switch exists; re-timing needed |

The levers act on different parts of the step, so their gains roughly multiply: route 3 with fusion and a bf16 generator would put the step near half its present time, on paper. None of them touches the running SR2-NP-L8-2B, whose arithmetic must stay as SR2-NP-L8's for the comparisons it serves.
