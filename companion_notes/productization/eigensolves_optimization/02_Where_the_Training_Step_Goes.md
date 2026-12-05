# 2. Where the Training Step Goes

**What this file is.** An operation-by-operation budget of one training micro-batch of the SR2 arms at eight layers (SR2-NP-L8, and SR2-NP-L8-2B, which has the same shapes): which part of the model launches how many kernels, does how many floating-point operations and moves how many bytes, and a roofline estimate of the time each part takes on the A100 80 GB that runs SR2-NP-L8-2B. Status 2026-12-04: the counts are exact (recorded on the CPU); the times are an estimate, not a measurement, and the GPU profile of §5 measures them.

## 2.1 Why a budget

SR2-NP-L8-2B trains at 2.42 s per optimizer step on an A100 80 GB, evaluations and checkpoints included. During training the card runs a kernel 94 to 100% of the time at 270 to 423 W, mean 337 W, near its 400 W limit, with the clock at its maximum ([plan note §8](../../depth_ladder/Conservative_Parity_at_2B_Plan.md)). So the step does not wait on Python or on kernel launches as a whole; it is bounded by its arithmetic and its memory traffic. A faster step needs less work or cheaper work, and a budget shows where the work is.

## 2.2 Method

**Data.** The SR2-NP-L8 best checkpoint (`semsimula_fock_cfc_baoab_owt_..._nophi_xilive_sr2_L8probe_..._noattn`, 76,594,057 parameters), rebuilt from its tag by `debug/code_arm.py`; one window of 512 OpenWebText validation tokens (batch seed 20261009); training mode; layer checkpointing off, as in the 2B run's training sessions on the 80 GB card.

**What is recorded.** One forward pass, the cross-entropy loss and one backward pass, under two PyTorch interposition modes ([`debug/eigensolve_routes.py`](../../../notebooks/conservative_arch/scaleup/debug/eigensolve_routes.py), `accounting`):

1. A `TorchFunctionMode` sees every torch call of the forward pass and labels every autograd node the call creates with the *component* active at the call. Components are set by wrapping functions and modules: the context channels (`xi_module`), the well generator (`context_components`), the curvature factor (`harmonic_terms_lowrank`), the mode solve (`lowrank_modes`), the oscillator coefficients (`damped_mode_coefficients`), the exact substeps (`lowrank_damped_substep`), the forces (`_layer_forces`), the O-step (`ou_step`), the LayerNorm projection (`_project`), the rest of the layer step (`_layer_step_langevin_core`), the Fock registers and the glue around the step (`_fock_layer_step`), the head, the embedding and the loss. An operation belongs to the innermost component active when it runs.
2. A `TorchDispatchMode` sees every ATen operation below autograd, in the forward and in the backward pass, and records its name, its component (in the backward pass, the label of the autograd node that runs it, `torch._C._current_autograd_node()`), its dtype, its FLOPs and the bytes it moves. Views (operations whose schema returns an alias, such as `view`, `permute`, `expand`, `_unsafe_view`) launch no kernel and are not counted; every other operation counts as one kernel.

**FLOPs.** For the matrix products $2 m k n$ per product (`mm`, `addmm`, `bmm`, `baddbmm`); for elementwise operations one per output element (they are bound by memory, so the count does not enter the estimate). The SVD is counted as a solver call.

**Bytes.** The bytes of every tensor input, capped at the size of its storage (a broadcast input is read once), plus the bytes of every output. Parameters are read once per call whatever the batch, so their bytes are kept apart.

**Scaling to the training batch.** A micro-batch is 16 windows. Every activation scales with the number of windows, and the parameter reads do not, so the counts at one window are scaled by 16, the parameter bytes by 1. The kernel count does not scale.

**The roofline estimate.** Each kernel's time on the A100 is taken as the largest of three bounds,

$$
t = \max\left( \frac{F}{R}, \frac{b}{W}, t_{0} \right),
$$

with $F$ its FLOPs, $b$ its bytes, $R$ the rate of its kind of arithmetic, $W$ the memory bandwidth and $t_0 = 4$ µs a floor per kernel for its launch and tail (NVIDIA's CUDA Graphs article measures 3.8 µs per kernel for a 2.9 µs kernel launched back to back). The A100 80 GB SXM4 datasheet gives 2,039 GB/s, 156 TFLOPS for TF32 on the tensor cores (the notebook enables TF32 for every float32 matrix product) and 19.5 TFLOPS for float64 on the tensor cores. The estimate assumes three quarters of the bandwidth ($W = 1.53$ TB/s), half the TF32 peak ($R = 78$ TFLOPS for float32 products) and three quarters of the float64 peak ($R = 14.6$ TFLOPS). The float64 SVD has no measurement of its own (see §2.4), so it enters as 10, 20 or 30 ms per call at 8,192 tokens, and the totals are given for all three.

**Why this way.** Counting on the CPU gives the exact work at the exact shapes, without taking the A100 away from the 2B run; the roofline turns work into time under stated assumptions, so the estimate can be checked against the measured step (§2.4) and replaced by the GPU profile (§2.5) where they disagree.

## 2.3 The budget

One micro-batch, forward and backward, at 16 windows of 512 tokens: 20,074 kernels. The table gives, per component, the kernels in the forward and in the backward pass, the matrix-product work in float32 and in float64 (GFLOP), the bytes moved (GB, and how many of them are float64), and the estimated time in ms with the SVD at 10, 20 and 30 ms per call.

| component | kernels, forward | kernels, backward | GFLOP, float32 products | GFLOP, float64 products | GB moved | of it float64 | ms (SVD 10) | ms (SVD 20) | ms (SVD 30) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| well generator | 136 | 407 | 13,922 | 0 | 167.6 | 0 | 263 | 263 | 263 |
| mode solve | 288 | 0 | 51.5 | 51.5 | 69.9 | 40.8 | 125 | 205 | 285 |
| rest of the layer step | 208 | 390 | 40.3 | 0 | 150.1 | 0 | 98 | 98 | 98 |
| curvature factor G | 232 | 320 | 9.7 | 0 | 121.9 | 0 | 81 | 81 | 81 |
| oscillator coefficients | 7,072 | 7,867 | 0 | 0 | 34.9 | 34.7 | 60 | 60 | 60 |
| forces at the midpoint | 152 | 240 | 9.7 | 0 | 78.2 | 0 | 52 | 52 | 52 |
| Fock registers and glue | 528 | 0 | 316.1 | 0 | 61.3 | 0 | 42 | 42 | 42 |
| exact substeps | 416 | 690 | 16.0 | 0 | 39.6 | 0.1 | 28 | 28 | 28 |
| context channels | 440 | 581 | 507.3 | 0 | 30.2 | 0 | 24 | 24 | 24 |
| head | 1 | 2 | 948.6 | 0 | 6.4 | 0 | 12 | 12 | 12 |
| loss, embedding, O-step, LayerNorm, other | 70 | 34 | 0 | 0 | 20.7 | 0 | 14 | 14 | 14 |
| **total** | 9,543 | 10,531 | 15,821 | 51.5 | 781 | 75.6 | **799** | **879** | **959** |

![Estimated time per component of one training micro-batch on an A100 80 GB](../../figures/eigensolves_optimization/eo_step_budget.png)

![Kernels launched per micro-batch by component](../../figures/eigensolves_optimization/eo_kernels.png)

Output: `scaleup/results/eigensolve_routes/accounting.json` (every recorded operation) and `accounting_summary.txt`; the table again with `python3 eigensolve_routes.py OUT_DIR - summary`.

## 2.4 Reading

- **The well bank is most of the step.** The well generator, the curvature factor, the mode solve, the oscillator coefficients, the exact substeps and the forces at the midpoint take 690 of the 879 ms of the central estimate, 78%. The parts a transformer also has, the context channels (the model's attention), the head, the embedding and the loss, take about 50 ms, 6%.
- **The largest single item is the well generator**, 263 ms, 30%: per token and layer, four dense maps from the 1,920-wide context to the 8 wells' centres, precisions, factors and weights ([file 3, §3.7](03_The_Mode_Solve_in_the_Layer_Step.md)), 13.9 TFLOP per micro-batch, fifteen times the head's 0.95 TFLOP. Nearly three quarters of it, 193 ms, is the backward pass: the gradients with respect to the inputs and to the weights are each a product as large as the forward one, and the backward pass also sums the gradients of the 18,440 outputs through elementwise kernels.
- **The mode solve is the second item**, 205 ms (125 to 285), 23% (16 to 30%): the eight SVD calls, and the float64 copies and products around them (41 GB of float64 traffic per micro-batch). It has no backward pass. It is the subject of [files 3 to 7](03_The_Mode_Solve_in_the_Layer_Step.md).
- **Memory-bound elementwise operations** take 391 ms of the estimate, 45%, and move 529 GB per micro-batch: most of it in the well generator's backward pass (127 GB), the curvature factor (98 GB), the rest of the layer step (66 GB), the forces (54 GB) and the Fock registers (52 GB), through tensors of $8{,}192 \times 8 \times 384$ elements, one kernel per operation. These are the kernels a compiler would fuse.
- **The oscillator coefficients launch 74% of all kernels** (14,939 of 20,074), for 7% of the estimated time: a 40-term series of tiny float64 kernels, in the forward pass and, because the mass is learned, again in the backward pass ([file 3, §3.4](03_The_Mode_Solve_in_the_Layer_Step.md)). The floor alone, 4 µs per kernel, is 80 ms per micro-batch for all 20,074 kernels, 60 ms of it for the series.
- **Against the measured step.** Two micro-batches at the central estimate take 1.76 s, against 2.42 s per step measured with the evaluations and checkpoint saves. The difference, 27%, is what one would expect from a roofline that assumes near-peak efficiency for every kernel, plus the evaluations and checkpoint saves the measured figure includes, and the optimizer (AdamW over 76.6 million parameters, a few milliseconds). The estimate ranks the components; the profile of §2.5 measures them.
- **The solve's share, corrected.** The earlier statement in conversation, "about 0.23 s of the 2.42 s step, roughly 10%", took the 14.1 ms per call from the `_gram_eigh` docstring, which was measured on the first, float32 `eigh` version of the function. Two independent readings now put the solve higher. The A100 timing of L8-PMX-K16-NP, whose well bank is the same, saved 0.151 s per forward and backward by moving the solve's decomposition and the oscillator coefficients from float64 to float32 alone ([L8_PMX_K16_NP_Wells_at_Depth.md §4](../../depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md#4-memory-and-time)); since that leaves the float32 solve in place, the solve costs more than 0.30 s per optimizer step, over 12% of the 2.42 s. The budget's central estimate is 0.41 s per step (two micro-batches of 205 ms), 17% of the measured step and 23% of the estimated compute.

## 2.5 The GPU profile

`gpu_profile` in the same script measures the same components on the session's card with CUDA events: at the entry and exit of every labelled function in the forward pass (each component's exclusive time is its time minus that of the labelled functions it calls) and at the start and end of every autograd node in the backward pass, each node carrying the label of the forward call that created it. It splits the mode solve further into the Gram matrix and SVD (`mode_solve:gram_svd`) and the rest. Random tokens (the cost does not depend on the text), one warm-up step, one plain timed step and one instrumented step at 16 windows of 512 tokens; the RNG states, the model's mode, its gradients and every wrapped function are restored afterwards, which was checked on the CPU.

At the start of the next session of SR2-NP-L8-2B, after Cell 5b and before Cell 6 (about two to three minutes; `debug/eigensolve_routes.py` must be on GitHub first):

```python
import sys; sys.path.insert(0, str(CA_DIR / 'scaleup' / 'debug')); import eigensolve_routes as ER
ER.gpu_profile(model)
```

It prints the plain and instrumented forward-and-backward times and a table of forward and backward seconds and share per component. The instrumented total is a little higher than the plain one (the events add CPU work); the shares are what the budget above needs. The first reading, on the G4, is in [file 8](08_The_GPU_Reading.md).
