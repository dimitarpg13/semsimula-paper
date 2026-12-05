# The Layer Step and the Micro-Batch Loop

**What this folder is.** A code-level deep dive into how SR2-NP-L8 trains: one optimizer step of Cell 6 of the ladder notebook, computed as two micro-batches whose gradients are accumulated and clipped per group and per micro-batch; the forward pass through eight layer steps; what PyTorch does underneath (gradient accumulation, `clip_grad_norm_`, layer checkpointing, autocast, the points where the host waits for the GPU); and what each part costs in memory and time, measured on the CPU and read from the run's logs. The mode solve inside the layer step has its own deep dive, [eigensolves_optimization/](../../productization/eigensolves_optimization/README.md); this folder links to it rather than repeat it.

**The arm.** SR2-NP-L8, 76,594,057 parameters, trained on OpenWebText for 32,500 steps; SR2-NP-L8-2B has the same shapes and code path over 130,000 steps. Its five changes from the notebook's defaults are `REVERSE_CHANNEL = False`, `XI_GRAD_PATH = 'live'`, `LOWRANK_DAMPED_FLOW = True`, `PAIR_POTENTIAL = 'none'` and `LADDER_L = 8` ([Conservative_Parity_at_2B_Plan.md](../../depth_ladder/Conservative_Parity_at_2B_Plan.md)). Sizes used throughout: width 384; eight layer steps of length 1; five context channels; eight wells of rank 4 in one joint bank; 32 registers; windows of 512 tokens; micro-batches of 16 windows; two micro-batches per optimizer step.

**Code and versions.** Line numbers refer to `semsimula-paper` at commit `5b6b774`; notebook cells are cited by their header (`Cell 6`) and function. The PyTorch internals were read in the PyTorch source at tag v2.9.0, as in the eigensolve folder; the CPU readings ran on torch 2.2.2.

## Findings

- **One optimizer step** is two forward and backward passes of 16 windows, the gradients summed in `.grad`, clipped per group, then one AdamW update: 2.41 seconds on an 85.1 GB A100 with layer checkpointing off, 3.54 seconds with it on, the same card type in both of SR2-NP-L8's sessions ([file 1](01_One_Optimizer_Step.md), [file 4](04_Memory_Checkpointing_and_Precision.md) §4.3).
- **Accumulation is exact.** Two micro-batches accumulated as Cell 6 does give the gradient of one pass over both to float32 rounding (largest relative difference $2.2 \times 10^{-5}$ over 51 tensors; [file 2](02_Micro_Batches_and_Accumulation.md), §2.5). The split still matters for the clip-then-sum of the embedding and positional tables and for the evaluation draws, which is why the 2B run fixes it at 16 by 2.
- **Clipping binds on one group.** Thirteen clip groups; the token embedding E and the positional table P are clipped per micro-batch at 0.3 before the sum. At the final checkpoint only the layer codes (`depth_code`) exceed their threshold (0.315 against 0.25), and along the run the summed pre-clip norm had median 0.35 and never exceeded 0.97 ([file 3](03_Clipping_Per_Micro_Batch_and_Per_Group.md)).
- **Memory.** Without checkpointing the backward pass needs 2,487 MiB per window, 38.9 GiB per micro-batch, consistent with the 44.3 GB training peak; with checkpointing the forward pass keeps 373 MiB per window and recomputes each layer in the backward pass, with gradients identical to the bit ([file 4](04_Memory_Checkpointing_and_Precision.md), §4.1 to §4.3).
- **The register path does not reach the logits.** With no reverse channel the registers never enter the token dynamics, yet they are built in full at every layer: 38% of the activation memory, 94% of what each checkpointed segment keeps, 1.9 million parameters (2.5%). Their only effect on training is the repulsion term, whose gradient on the parameters that produce the logits is about $10^{-4}$ of the loss's ([file 5](05_The_Stack_Walk.md), §5.5).
- **About 35 GB stay allocated during every evaluation of a run without checkpointing.** The resonance check before each evaluation runs a training-mode forward pass and never drains the repulsion terms it appends, which keep that micro-batch's graph alive: 2,125 MiB per window, 35.7 GB, against the 35.05 GB measured on the A100. This explains SR2-NP-L8's evaluation peak of 76.9 GB and most of SR2-NP-L8-2B's 46.6 GB; training is not affected. Draining the list after the check releases it and, on the CPU, leaves training and evaluation bit-identical; Cell 6 drains it since commit `c3881da` ([file 4](04_Memory_Checkpointing_and_Precision.md), §4.6).
- **Two smaller things.** With checkpointing on, the backward pass's recompute leaves one repulsion term on the model, 1.1 GB per micro-batch between steps (file 4, §4.2). And `split_decay_params` decays every tensor of two or more dimensions, so `V_theta.depth_code` ($8 \times 5 \times 384$) is weight-decayed although its docstring and the printed line list it among the undecayed parameters (file 1, §1.5).

## Files

| file | what it covers |
| --- | --- |
| [01_One_Optimizer_Step.md](01_One_Optimizer_Step.md) | Cell 6's loop for one step: the learning rate, zeroing, the micro-batch loop, splice, per-group clip, the finiteness gate, AdamW and its decay split, the projections after the update, logging and evaluation; where the host waits for the GPU (about 60 times per step) |
| [02_Micro_Batches_and_Accumulation.md](02_Micro_Batches_and_Accumulation.md) | why the step is split, how Cell 5 chooses 16 by 2, the batch sampler shared with the evaluation, `AccumulateGrad` in the two backward passes, the CPU check of the accumulation, what depends on the split |
| [03_Clipping_Per_Micro_Batch_and_Per_Group.md](03_Clipping_Per_Micro_Batch_and_Per_Group.md) | the 13 clip groups, `clip_grad_norm_` in PyTorch, clip-then-sum on E and P with its geometry and history, SR2-NP-L8's gradient norms |
| [04_Memory_Checkpointing_and_Precision.md](04_Memory_Checkpointing_and_Precision.md) | what autograd saves, by component and layer; layer checkpointing in PyTorch and what the recompute must reproduce; its memory and time; precision (float32, TF32, the bf16 switch); the evaluation's weight-inert backward pass; the 35 GB held during evaluations |
| [05_The_Stack_Walk.md](05_The_Stack_Walk.md) | the embedding, the per-token mass, the loop over the eight layer steps and the velocity encoding, one Fock layer step, the head and the loss; the register path's cost and effect |
| [06_Inside_the_Layer_Step.md](06_Inside_the_Layer_Step.md) | the equations of the A–B–O–A step, the code path with shapes, the context channels, the well generator, the mode solve, the substeps, the closed-form kick, friction and the projection, in PyTorch's terms |

## Reproduce

From `notebooks/conservative_arch/scaleup/debug/` on machine A (the checkpoint folder in `~/Downloads`):

```bash
F=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
THREADS=6 python3 layer_step_anatomy.py ../results/layer_step_anatomy $F memory              # files 4 and 5, about 1.5 min, 7 GB
THREADS=6 python3 layer_step_anatomy.py ../results/layer_step_anatomy $F accum windows=2     # files 2, 3 and 5, about 4 min, 10 GB
python3 ../../../../companion_notes/figures/_make_layer_step_figs.py
```

Outputs: [`results/layer_step_anatomy/`](../../../notebooks/conservative_arch/scaleup/results/layer_step_anatomy/) (`memory.json`, `accum.json` and their `_output.txt`). The session figures read SR2-NP-L8's `training_log.jsonl`. Figures: [`figures/_make_layer_step_figs.py`](../../figures/_make_layer_step_figs.py) into [`figures/layer_step_micro_batching/`](../../figures/layer_step_micro_batching/).

## Related notes

- [eigensolves_optimization/](../../productization/eigensolves_optimization/README.md): the mode solve in the layer step, the operation-level budget of the training step, and three routes to a cheaper solve.
- [training_instabilities/](../../training_instabilities/README.md): the spike capture (§33, §36), the resumable training loop and `grad_clip_utils.py` (§37), and the clip order that led to clip-then-sum (§45, §47).
- [Conservative_Parity_at_2B_Plan.md](../../depth_ladder/Conservative_Parity_at_2B_Plan.md): SR2-NP-L8-2B's settings per card, its memory and speed per session.
