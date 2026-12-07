# Training-Step Optimization: The Roadmap

**What this note is.** The order of work for making the eight-layer conservative models cheaper in time and memory, set out on 2026-12-05 after the G4 profile of SR2-NP-L8-2B ([eigensolves_optimization/08_The_GPU_Reading.md](eigensolves_optimization/08_The_GPU_Reading.md)) and the memory readings of the layer-step deep dive ([deep_dives/layer_step_and_micro_batching/](../deep_dives/layer_step_and_micro_batching/README.md)). It lists the levers, what each buys, whether it changes the model, and which run may take it, and it says what the levers can and cannot do against a transformer. The inference side (prefill, the incremental decoder, decoding speed) has its own plan, [Conservative_Core_Productization_Plan.md](Conservative_Core_Productization_Plan.md).

## 1. Where it starts

- **Time per step.** SR2-NP-L8 takes 2.41 s per optimizer step of 32 windows on an A100 80 GB with layer checkpointing off, 3.54 s with it on. SR2-NP-L8-2B's second session on the G4 started at about 3.6 s. FF14, the GPT-2 of the same width, depth and parameter count, takes 0.43 s on the A100 80 GB ([FF14_Parameter_Matched_GPT2.md](../depth_ladder/FF14_Parameter_Matched_GPT2.md)): SR2-NP-L8 is 5.6 times slower per step.
- **Where the time goes.** On the A100, by the operation-level estimate: the well generator 30%, the mode solve about 23%, memory-bound elementwise kernels 45%, and the oscillator series launches 74% of the kernels ([eigensolves_optimization/02](eigensolves_optimization/02_Where_the_Training_Step_Goes.md)). On the G4, measured: the solve's float64 SVDs take 65% of the forward and backward pass ([file 8](eigensolves_optimization/08_The_GPU_Reading.md)). On the A100, measured: 26% of the pass, and the oscillator series' small kernels cost about four times what the estimate gave them ([file 9](eigensolves_optimization/09_The_A100_Reading.md)).
- **Memory.** The backward pass needs 38.9 GiB per micro-batch of 16 windows with checkpointing off, 44.3 GB at the training peak. The register path, which does not reach the logits in this arm, holds 38% of it. The resonance check before each evaluation leaves about 35 GB allocated during the evaluation ([deep dive, file 4, §4.6](../deep_dives/layer_step_and_micro_batching/04_Memory_Checkpointing_and_Precision.md)).

## 2. The levers

| lever | what it buys | changes the model | which run may take it | status |
| --- | --- | --- | --- | --- |
| drain the repulsion terms after the resonance check | about 35 GB less during every evaluation with checkpointing off | no | the running trunk, at a session boundary | checked on the CPU and in the notebook since commit `c3881da` (§3) |
| route 3, the flow without eigenvectors | no SVD, no float64, about 32 fewer host waits per step, no oscillator series: about half the step on the G4 (measured on the replaced part); on the A100, measured on the whole pass, about 1.33 times on the step with the operator detached and 1.18 times with it live | yes, the scheme: +0.086% perplexity on a model trained with the current one | new arms (switch `lowrank_series_flow`, tag `r3`), after a twin | in the model and the notebook behind a switch since commit `f04c142`, checked on the CPU (§4); timed on the A100; the G4 timing and the twin next |
| the A100 profile | the A100's share of the solve, measured | no | any session on an A100, before Cell 6 | done at SR2-NP-L8-2B's third session: the solve 26% of the pass ([eigensolves_optimization/09](eigensolves_optimization/09_The_A100_Reading.md)) |
| skip the register path where nothing reads it | 38% less activation memory, so a training peak near 28 GB: checkpointing off fits on 40 GB cards (about 1.4 times there); about 5% of the forward pass | yes: removes the repulsion term's gradient (about a ten-thousandth of the loss's) | new arms, with its own twin | not started; inference already skips it (`skip_unread_registers`) |
| `torch.compile` of the layer step | fused elementwise chains and no per-kernel host cost: up to about 1.3 times on the A100 by the estimate, likely more, since the A100 reading puts the cost per small kernel at about 17 µs, not 4 | no, up to float rounding | measured after route 3, which removes the oscillator series first | not started |
| a cheaper well bank | the largest item on the A100, 30% | yes | new arms, judged by perplexity | partly measured in the inference plan (K4-R6, twins PA and PB) |
| a cheaper evaluation | each evaluation (the resonance check and 40 batches of 16 windows) takes 73 s on the A100 and 122 s on the G4, about 6% of the trunk's time; per token it is slower than training (about 4,500 tokens per second against 7,300), where a forward pass alone should cost under half of a training step, and 26 times slower than FF14's evaluation (about 119,000 tokens per second), against 5.6 times in training. The cause: every evaluation batch ran a weight-inert backward pass with layer checkpointing on, to free the graph its grad-mode forward recorded | no: the same losses and gradients, bit for bit | the running trunk, at a session boundary | in Cell 6 since 2026-12-06 (uncommitted): arms without a pair force evaluate under `torch.no_grad`, 3.7 times faster per batch on the CPU, checked bit-identical ([Evaluation_Without_the_Graph.md](Evaluation_Without_the_Graph.md)) |

`V_theta.depth_code` is weight-decayed although its docstring says otherwise ([deep dive, file 1](../deep_dives/layer_step_and_micro_batching/01_One_Optimizer_Step.md)). That is not a speed item; it is a decision for new arms.

## 3. The drain, checked

**The change.** In Cell 6, right after the resonance check's `with` block (inside its `try`), drain the terms the training-mode forward appended:

```python
                with _resonance.observe(model, _resonance_mpx) as _rmon:
                    with torch.enable_grad():
                        _rloss, _, _, _ = forward_with_vreg(
                            x, y, LAMBDA_V, LAMBDA_FOCK_REG, FOCK_REG_EPS)
                    del _rloss
                # the forward appended the per-layer repulsion terms; drain them, or their graphs stay
                # allocated through the evaluation that follows (about 35 GB at 16 windows, checkpointing off)
                if hasattr(model, 'pop_repulsion_loss'):
                    model.pop_repulsion_loss()
```

**The check** (`debug/resonance_drain_check.py`, SR2-NP-L8's best checkpoint, micro-batches of 2 windows, 2 evaluation batches). Cell 6's sequence, run twice from the same weights and sampler seed, as the notebook does it and with the drain: a training step of two micro-batches, the resonance check, the evaluation with its weight-inert backward pass, a second training step.

| reading | as Cell 6 does it | with the drain |
| --- | ---: | ---: |
| repulsion terms on the model before the evaluation | 8 | 0 |
| memory their graphs keep alive, per window | 2,117.8 MiB | 0 |
| losses of the first training step | 3.6498, 4.0864 | the same, bit for bit |
| evaluation losses | 4.1302, 4.2008 | the same, bit for bit |
| losses of the second training step | 4.0225, 3.8436 | the same, bit for bit |
| gradients after the second training step | | all bit-identical |

At 16 windows the terms hold 33.1 GiB (35.5 GB), against the 35.05 GB measured on the A100. The drain changes nothing in the training or the evaluations, so it went into Cell 6 (commit `c3881da`, 2026-12-05) and takes effect at SR2-NP-L8-2B's next session. With it, the evaluation should peak near 12 GB with `EVAL_LAYER_CHECKPOINT = True` (46.6 GB now); on cards of 80 GB or more, `EVAL_LAYER_CHECKPOINT` could then be turned off, near 42 GB, saving the evaluation's recompute. Both numbers are estimates until a session measures them: the first evaluation of the next session shows the first.

## 4. Route 3 in the model, checked

The full design, with definitions, proofs and the code, is [route3_design/](route3_design/README.md); this section summarises it.

**The switch.** `cfg.lowrank_series_flow = True` replaces, in SR2's layer step, the per-token SVD and the two damped substeps on its 16 stiffest modes by `cfc_baoab.lowrank_series_damped_substep`: the exact flow of the whole low-rank part as a Taylor series in the 32-dimensional factor space ([eigensolves_optimization/06](eigensolves_optimization/06_Route_3_The_Flow_Without_Eigenvectors.md), §6.2). The kick then subtracts the whole low-rank force, and there is no O-step, since the friction is inside the flow on all of the space. `lowrank_series_terms` (20) and `lowrank_series_pieces` (1) set the series. `lowrank_series_live_operator` keeps the flow's operator in the autograd graph (below). The friction enters as the configured Python number, so the series reads nothing from the device. The model refuses the switch without SR2's damped flow and a constant friction at zero temperature, and with PMX, FO-b or per-mode damping. Off, the code path is the one it replaces.

**The checks** (`debug/route3_switch_check.py`, SR2-NP-L8's best checkpoint, one window of 512 tokens, Cell 6's training loss):

| check | result |
| --- | --- |
| switch off, against the layer step at commit `0e5d39c` | loss, logits and every gradient bit-identical |
| switch on, against the CPU prototype of files 6 and 7 | logits equal to 3.6e-6 of the largest logit |
| 40 terms against 20 | logits and gradients bit-identical |
| 20 terms in two pieces, or 12 terms, against 20 | logits within 1.3e-6 |
| layer checkpointing on against off, switch on | loss and every gradient bit-identical |
| existing integrator tests (`parf/test_cfc_baoab.py`) | 12 passed |

On this window the switch moves the loss from 3.65015 to 3.65059 nats, +0.044% in perplexity; file 7 measured +0.086% on 16 windows. The CPU forward and backward take 16.8 s with the switch and 18.0 s without, which says nothing about the GPU (file 8).

**The gradient.** The forward pass of route 3 is fixed, but which parts of it carry a gradient is a choice. The current scheme detaches its 16 modes: no gradient flows through the stiff operator, nor through the projection $U U^{\top}$ of the kick. Cosine between the whole gradient and the current scheme's, with the ratio of the norms:

| variant | what carries no gradient | cosine | norm ratio | lowest group (cosine) |
| --- | --- | ---: | ---: | --- |
| the CPU prototype | the operator, and the kick's projection on all 32 modes | 0.866 | 1.72 | `depth_code` (0.851) |
| the switch | the operator | 0.935 | 1.21 | `depth_code` (0.865) |
| the switch with `lowrank_series_live_operator` | nothing: the exact gradient of the route-3 forward | 0.969 | 0.96 | `depth_code` and `V_theta` (0.953) |

The prototype's detached projection drops the part of the low-rank force's derivative that lies outside the modes' span, though in the forward the projection changes nothing; the switch subtracts the force itself and keeps that part. With the live operator, route 3 gives the exact gradient of its own forward pass at the price of a backward pass through the series, and it is the variant closest to the gradient the current models were trained with. The cosines are for one window at the trained point; how they translate into training is what the twin measures.

**Recommended for the twin:** the switch with the live operator, if its GPU time is close to the detached one's. `route3_switch_check.gpu_switch_timing(model)` times the whole forward and backward pass with the switch off, on and on with the live operator, before Cell 6 of a session once the code is on GitHub (smoke-tested on the CPU: it restores the switch, the gradients, the repulsion terms and the mode).

**For a twin** (all in place since commit `f04c142`, 2026-12-05):

- **Cell 0.** `LOWRANK_SERIES_FLOW = True` turns route 3 on; `LOWRANK_SERIES_LIVE_OPERATOR` (default `True`) chooses the live operator, tag `r3`, or the detached one, tag `r3d`. Both are conditional, so every existing tag is unchanged; Cell 0 refuses route 3 without SR2 or with PMX, FO-b or per-mode damping, and Cell 5b checks that the built model carries the switch and the tag the token.
- **The convergence check.** In training the series records, per layer, the largest ratio over tokens of its last factor-space term to its sum (`model.series_tail`, computed under `no_grad` on the device). Cell 6 prints the largest over layers as `r3tail` on its log line, writes it to the training log as `series_tail`, and warns above $10^{-6}$. On SR2-NP-L8's best checkpoint it is at most $4.4 \times 10^{-13}$ (layer 0) and below $10^{-14}$ elsewhere.
- **The resonance monitor.** `semsimula_diag.probes.resonance.observe` closes its record on `lowrank_series_damped_substep` too, so the training-time $\omega \Delta t$ reading works under route 3; under route 3 it also says how many series terms the flow needs. Its tests pass (142), including a new one for this path; the change is in the `semsimula-diag` repository.

## 5. Rules

- **Only arithmetic-neutral changes enter a running arm.** A change is neutral when the training losses, gradients and evaluations come out bit-identical with it; the drain is checked this way. Everything else goes into new arms.
- **One change per twin.** Each model-changing lever gets a twin of a trained arm with the same Cell 0 and seed, judged against the seed-to-seed spread. Route 3 has been checked only at a step length of 1, so its twin is SR2-NP-L8 at 0.53B tokens. Two changes in one twin cannot be told apart.
- **The variable-step flow-retention arm.** It is the most expensive run in the queue, 1.5 times SR2-NP-L8's step, and would gain the most from route 3; but it is compared with the fixed-step trunk, which keeps the current solve, and route 3 would change the integrator between them. To be decided before it launches.

## 6. Against the transformer

- **Arithmetic.** Per optimizer step of 32 windows, SR2-NP-L8's matrix products come to about 31.6 TFLOP forward and backward (twice the 15.8 TFLOP per micro-batch of [file 2](eigensolves_optimization/02_Where_the_Training_Step_Goes.md)). FF14's come to about 5.9 TFLOP, counted from its shapes: 57.1 million multiply-adds per token in the blocks and the head, plus the attention products, times three for the backward pass, over 16,384 tokens. The conservative model does about 5.4 times the transformer's arithmetic per token, most of it in the well generator.
- **What the levers can do.** Route 3 and kernel fusion remove overheads: the solve, float64, host waits, elementwise traffic. On the A100, route 3 as measured takes the step from 5.6 times FF14's to about 4.2 with the operator detached (4.7 live), and the compounded estimate with fusion to about 3.2. On the G4, where the solve is most of the step, route 3 alone halves it. Below that the arithmetic itself has to shrink, which means a cheaper bank: a change to the model, to be judged by perplexity.
- **Memory.** At inference the decoder's cache is already smaller than GPT-2's: 624 numbers per token and layer against GPT-2's 768, so about 0.81 of it at eight layers ([Stage2_Decoding.md](Stage2_Decoding.md)). In training the conservative model keeps more activations; FF14's training memory was not logged, so the two are not compared here.

So the levers make the conservative models cheaper but, by these estimates, not as cheap to train as a transformer of the same size. They are competitive in memory at inference, and on time only if the bank's arithmetic shrinks too.

## 7. Files

- `notebooks/conservative_arch/scaleup/debug/resonance_drain_check.py`, output `scaleup/results/resonance_drain/`.
- `notebooks/conservative_arch/parf/cfc_baoab.py` (`lowrank_series_damped_substep`) and `parf/model_parf_multixi.py` (the switch `lowrank_series_flow`, `lowrank_series_terms`, `lowrank_series_pieces`).
- `notebooks/conservative_arch/scaleup/debug/route3_switch_check.py` (the checks of §4, and `gpu_switch_timing` for Colab), output `scaleup/results/route3_switch/` (`route3_switch.json`; `route3_switch_run1.json` is the first run, without the cosines).
