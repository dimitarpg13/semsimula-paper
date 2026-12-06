# Eigensolves Optimization

**What this folder is.** A technical study of the cost of the training step of the conservative models at eight layers (SR2-NP-L8, and the running SR2-NP-L8-2B, which has the same shapes), and of one item in it: the per-token mode solve of the layer step, the small eigendecomposition of each token's well-bank curvature that lets the integrator treat the stiff part of the force exactly. The folder discusses the three costs the step pays for its arithmetic (float64, the per-token eigensolves, chains of small kernels) and what removing each would buy, measures where the step's time goes, walks through the solve's code and the PyTorch and cuSOLVER internals under it, sets out three physics routes to a cheaper solve, and reports the CPU reading that decides between them. Status 2026-12-06: the accounting and the CPU reading are done, and the GPU profile has run on the G4 (SR2-NP-L8-2B's second session) and on the A100 80 GB (its third), with route 3's switch timed on the A100. Route 3 is in the model behind a switch that is off by default; SR2-NP-L8-2B runs with the current solve.

## Findings

- **Where the step goes** ([file 2](02_Where_the_Training_Step_Goes.md)). Of an estimated 0.88 s per training micro-batch on the A100 (two per optimizer step; 2.42 s measured with evaluations), the well bank takes 78%: the **well generator** 30% (13.9 TFLOP of dense maps per micro-batch, the largest item), the **mode solve** about 23% (16 to 30%), then the curvature factor, the oscillator coefficients, the forces and the exact substeps. Memory-bound elementwise kernels are 45% of the estimate; the oscillator series launches 74% of the 20,074 kernels. The earlier figure of 10% for the solve is superseded: it is at least 12% of the measured step, about 17% in the estimate.
- **Under the solve** ([file 3](03_The_Mode_Solve_in_the_Layer_Step.md)). Each layer's solve is one batched cuSOLVER Jacobi SVD (`gesvdjBatched`) over all 8,192 tokens' $32 \times 32$ Gram matrices in float64, with two device-to-host synchronisations per call. The Gram matrix itself is formed in float32, on the TF32 tensor cores on the A100, before the float64 decomposition.
- **The three costs** ([file 1](01_Three_Costs_and_What_Each_Buys.md)). Float64 in float32: about 1.08 to 1.14 times on the step. The per-token eigensolves: at most 1.30 times if removed. Small kernels: about 1.06 times from a shorter oscillator series, up to about 1.3 times from fusing elementwise chains (unmeasured on the GPU).
- **The routes** ([file 7](07_The_CPU_Reading.md)). Route 1, warm start across layers: closed, the curvature changes too much from layer to layer. Route 2, dominant wells: from layer 1 on, the 4 strongest of the 8 wells carry all of each token's curvature, and with the exact solve kept at layer 0 they reproduce the trained model (perplexity −0.001%). Route 3, the flow as a series in time on the 32-dimensional factor space: exact to float32 rounding, +0.086% perplexity (from the scheme change it implies), no solve, no float64, no synchronisations, no oscillator series; about 1.33 times on the step in the estimate.
- **On the G4** ([file 8](08_The_GPU_Reading.md)). The solve's Gram matrices and float64 SVDs take 65% of a micro-batch's forward and backward pass, 1.07 of 1.65 s, 133 ms per layer call against the budget's 10 to 30 ms on the A100. Route 3 is 6.9 times faster than the current solve and substeps and would save 1.94 s per optimizer step, about half the step; route 2 with layer 0 exact 1.36 s. The A100 is not measured; one timing on both cards puts its float64 cost at about a seventh of the G4's, so there the budget's 23% and about 1.33 times should hold.
- **On the A100** ([file 9](09_The_A100_Reading.md)). The Gram matrices and float64 SVDs take 0.256 s of a 0.97 s pass, 26%, 32 ms per layer call. Route 3's switch on the whole pass: 1.43 times faster with the operator detached, 1.23 times with it live, about 1.33 and 1.18 times on the step, as estimated. Route 2 gives about 9%. The oscillator series runs at about 17 µs per kernel here against 4.6 µs on the G4, so the many-small-kernel parts are slower on the A100 than on the G4, and fusion is worth more there than the budget said.
- **Next.** `R3.gpu_switch_timing(model)` at the start of a G4 session, and the route-3 twin ([Training_Step_Optimization_Roadmap.md](../Training_Step_Optimization_Roadmap.md), §4).

Route 3 as implemented is designed and documented in [route3_design/](../route3_design/README.md).

## Files

| file | what it answers |
| --- | --- |
| [01_Three_Costs_and_What_Each_Buys.md](01_Three_Costs_and_What_Each_Buys.md) | the introduction: float64 arithmetic, the per-token eigensolves and chains of small kernels, where each sits in the step, and how much faster the step would be without it; and the largest item, which is none of the three |
| [02_Where_the_Training_Step_Goes.md](02_Where_the_Training_Step_Goes.md) | an operation-by-operation budget of one training micro-batch (kernels, FLOPs, bytes per component) and a roofline estimate of its time on the A100; the GPU profile that will measure it |
| [03_The_Mode_Solve_in_the_Layer_Step.md](03_The_Mode_Solve_in_the_Layer_Step.md) | the code path of the solve line by line, with shapes, dtypes and the PyTorch and cuSOLVER operations under each line (batched Jacobi SVD, two host synchronisations per call, TF32 in the Gram matrix); what a replacement must deliver |
| [04_Route_1_Warm_Start_Along_the_Flow.md](04_Route_1_Warm_Start_Along_the_Flow.md) | correcting the previous layer's eigenbasis instead of solving afresh: closed, the curvature is not continuous from layer to layer |
| [05_Route_2_Dominant_Wells.md](05_Route_2_Dominant_Wells.md) | solving only the strongest wells, from the Gaussian locality of the bank: works from layer 1 on, with the exact solve at layer 0 |
| [06_Route_3_The_Flow_Without_Eigenvectors.md](06_Route_3_The_Flow_Without_Eigenvectors.md) | the exact flow as a series in time on the 32-dimensional factor space, with no eigensolve and no float64: the candidate |
| [07_The_CPU_Reading.md](07_The_CPU_Reading.md) | the measurement behind files 4 to 6: data, definitions, full tables, the decision |
| [08_The_GPU_Reading.md](08_The_GPU_Reading.md) | the budget and the routes measured on the G4: the solve 65% of the pass, route 3 about half the step |
| [09_The_A100_Reading.md](09_The_A100_Reading.md) | the budget, the routes and route 3's switch measured on the A100: the solve 26% of the pass, route 3 1.33 times on the step (1.18 with the live operator); the two cards compared |

Figures: [`figures/eigensolves_optimization/`](../../figures/eigensolves_optimization/), made by [`figures/_make_eigensolves_optimization_figs.py`](../../figures/_make_eigensolves_optimization_figs.py).

## Reproduce

From `notebooks/conservative_arch/scaleup/debug/` on machine A (the checkpoint folder in `~/Downloads`):

```bash
F=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
THREADS=6 python3 eigensolve_routes.py ../results/eigensolve_routes $F accounting       # file 2, about 20 s, 4.7 GB
THREADS=6 python3 eigensolve_routes.py ../results/eigensolve_routes $F routes           # file 7, 11 min, 14.5 GB
THREADS=6 python3 eigensolve_routes.py ../results/eigensolve_routes $F routes nodiag variants=m32,iso32,r3,dom2x0,dom3x0
THREADS=6 python3 eigensolve_routes.py ../results/eigensolve_routes $F routes nodiag variants=dom1x0,dom4x0 name=routes_extra2
python3 ../../../../companion_notes/figures/_make_eigensolves_optimization_figs.py
```

and in Colab, before Cell 6 of a session, `ER.gpu_profile(model)` ([file 2, §2.5](02_Where_the_Training_Step_Goes.md)), `ER.gpu_route_timing(model)` ([file 7, §7.5](07_The_CPU_Reading.md)) and `R3.gpu_switch_timing(model)` from `debug/route3_switch_check.py` ([file 9](09_The_A100_Reading.md), §9.4).

## Related notes

- [Mode_Solves_Without_Float64.md](../Mode_Solves_Without_Float64.md): the precision route for the same solve (float32 with a Cholesky factor and one refinement step), with its A100 and G4 timings on L8-PMX-K16-NP.
- [Stage1_CPU_Levers.md](../Stage1_CPU_Levers.md): where SR2's time goes on the CPU for inference, at two layers.
- [Stage2b_Decode_Step_Levers.md](../Stage2b_Decode_Step_Levers.md): the oscillator series evaluated only where it is used (an inference switch, `SERIES_ONLY_WHERE_USED`).
- [Stage3c_Twin_PB_Precision_Bottleneck.md](../Stage3c_Twin_PB_Precision_Bottleneck.md): the well generator's factor map through a bottleneck, trained: 7.9% worse, so the dense map stays.
- [Conservative_Parity_at_2B_Plan.md](../../depth_ladder/Conservative_Parity_at_2B_Plan.md) §8: the GPU utilisation and power readings of SR2-NP-L8-2B.
