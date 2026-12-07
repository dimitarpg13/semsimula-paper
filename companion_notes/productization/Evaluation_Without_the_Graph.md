# The Evaluation Without the Graph

**What this note is.** Why Cell 6's evaluation of the eight-layer conservative models cost more per token than their training, the change that removes the cause (Cell 6, 2026-12-06), the CPU check that it changes no number, and what it should save on the GPU. It is one lever of [Training_Step_Optimization_Roadmap.md](Training_Step_Optimization_Roadmap.md), §2.

## 1. What the evaluation cost

Cell 6 evaluates every 500 steps: the resonance check (one training-mode forward pass under the monitor's hooks), then `evaluate()`, 40 batches of 16 validation windows of 512 tokens, 327,680 tokens. Read from SR2-NP-L8-2B's log, as the extra time of the 50-step blocks that contain an evaluation over those that do not:

| | SR2-NP-L8-2B | FF14 |
| --- | ---: | ---: |
| one evaluation | 73 s on the A100 80 GB, 122 s on the G4 | 11 s on the A100 80 GB (40 batches of 32 windows, run twice) |
| tokens per second in evaluation | about 4,500 | about 119,000 |
| tokens per second in training | about 7,300 | about 40,000 |

- **Slower than training.** A forward pass alone should cost well under half of a training step's forward and backward pass. SR2-NP-L8-2B's evaluation ran at about 1.8 s per batch, against 0.95 s for a training micro-batch's forward and backward pass.
- **26 times FF14's**, against 5.6 times in training.
- **About 6% of the trunk's time**: 73 s every 500 steps of about 1,120 s.

## 2. Why

Since 2026-09-06 `evaluate()` has run every batch in grad mode and then a backward pass whose gradients it discards, with layer checkpointing on for the evaluation (`EVAL_LAYER_CHECKPOINT = True`), followed by `gc.collect()` and `torch.cuda.empty_cache()`:

```python
@torch.no_grad()
def evaluate():
    ...
        for _i in range(EVAL_ITERS):
            xb, yb = get_batch(val_ids, BATCH_SIZE, BLOCK_SIZE, rng)
            x = torch.from_numpy(xb).to(DEVICE)
            y = torch.from_numpy(yb).to(DEVICE)
            with torch.enable_grad():
                _, loss = model(x, y)
                losses.append(loss.item())
                loss.backward()
            model.zero_grad(set_to_none=True)
            del loss, x, y
            gc.collect()
            torch.cuda.empty_cache()
```

- **Why grad mode.** In the arms with a pair potential the pair force is an autograd gradient taken inside the forward pass, and the model refuses to run it without grad mode, since the force would silently be zero. The code path is shared, so the arms without a pair force paid for it too.
- **Why the backward pass.** In grad mode the forward pass records the graph of the closed-form $V_{\theta}$ force and the register path, about 2,451 MiB per window, and the logits held from one batch to the next keep it alive. The backward pass frees it ([layer-step deep dive, file 4, §4.5](../deep_dives/layer_step_and_micro_batching/04_Memory_Checkpointing_and_Precision.md)).
- **What it cost.** With checkpointing on, every evaluation batch is a forward pass, a recompute of each layer and a backward pass: a training step with checkpointing, plus a cache flush.

## 3. The change

The arms without a pair force take no autograd gradient in their forward pass: their $V_{\theta}$ force is in closed form, and with `PAIR_POTENTIAL = 'none'` the model builds no pair potential (`V_phi = None`). For them `evaluate()` now runs the forward pass under `torch.no_grad`, which records no graph, so it needs neither the backward pass nor layer checkpointing nor the cache flush. The other arms keep the old path.

```python
def _eval_graph_free():
    _cfg = model.cfg
    _pair = (getattr(model, 'V_phi', None) is not None
             and not getattr(_cfg, 'vphi_analytic_force', False))
    _attn = getattr(model, 'V_attn', None) is not None
    _relax = (getattr(model, 'relax_field', None) is not None
              and getattr(_cfg, 'force_relaxation', 'none')
              in ('potential', 'attention_potential'))
    return (bool(globals().get('EVAL_NO_GRAD', True))
            and model._use_analytic_vtheta()
            and not (_pair or _attn or _relax))
```

and in the loop of `evaluate()`:

```python
            if _no_grad:
                with torch.no_grad():
                    _, loss = model(x, y)
                losses.append(loss.item())
                if not globals().get('_EVAL_NO_GRAD_CHECKED'):
                    ...                      # once per kernel: batch 0 by the old path, and the difference printed
                del loss, x, y
            else:
                ...                          # the old path, unchanged
```

- **The condition** is the model's own: the $V_{\theta}$ force in closed form, and no pair force (unless in its closed form, `vphi_analytic_force`), no attention pair and no potential-type exchange field.
- **A wrong answer fails loudly.** If the condition were wrong for some arm, its forward pass under `torch.no_grad` would meet the model's guard in `MultiXiPARFLM._layer_forces`, which raises rather than return a loss computed without the pair force.
- **A check in every session.** At the first evaluation of each kernel, batch 0 is also run by the old path, and the line `[evaluate] no-grad forward: batch 0 loss …, old path …, difference …` is printed, with a warning above a relative difference of $10^{-5}$. That is the confirmation on the GPU.
- **A switch.** `EVAL_NO_GRAD = False` in Cell 0 keeps the old path. Neither the switch nor the change is in the tag.

## 4. The check

`debug/eval_no_grad_check.py` takes `evaluate()` from Cell 6 as it is at the last commit and as changed, straight from the notebook, and runs Cell 6's sequence once with each, from SR2-NP-L8's best checkpoint and the same batch-sampler seed: a training step of two micro-batches of 2 windows, the resonance check and the drain, the evaluation (2 batches), and a second training step. Training runs with layer checkpointing off, the evaluation with `EVAL_LAYER_CHECKPOINT = True`, as on the A100 80 GB. On the CPU, 6 threads.

| reading | old path | graph-free |
| --- | ---: | ---: |
| losses of the first training step | 3.6498, 4.0864 | the same, bit for bit |
| evaluation loss | 4.165478706 | the same, bit for bit |
| batch 0, the check of §3 | 4.1301718 | 4.1301718, difference 0 |
| losses of the second training step | 4.0225, 3.8436 | the same, bit for bit |
| gradients after the second training step (51 tensors) | | all bit-identical |
| layer checkpointing and training mode after the evaluation | restored | restored |
| seconds per evaluation batch of 2 windows | 29.72 | 7.96 |
| memory above the start during the evaluation | 1.05 GB | none measurable |

A training micro-batch of 2 windows takes 42.7 s on the same CPU. An arm with the pair force (SR2-2B) gets `False` from `_eval_graph_free()` and keeps the old path; a forward pass under `torch.no_grad` on it is refused by the model's guard, as intended. The losses of the old path are those of the drain check ([roadmap, §3](Training_Step_Optimization_Roadmap.md)).

## 5. What it should save

- **On the CPU** the evaluation batch is 3.7 times faster, and a fifth of a training micro-batch.
- **On the A100**, estimated from the profile of [eigensolves file 9](eigensolves_optimization/09_The_A100_Reading.md), §9.2. The CPU's ratio does not carry over. On the A100 the forward pass holds the Gram matrix and SVD, 0.256 s of the 0.95 s micro-batch with no backward part, and many small kernels whose host cost `torch.no_grad` does not remove; the instrumented profile splits the pass evenly (forward 0.755 s, backward 0.757 s). The old evaluation's 1.8 s per batch, a forward pass, its recompute and a backward pass with the 0.95 s of forward and backward pass inside it, puts the forward pass between about 0.4 and 0.6 s, the rest being the garbage collection and the cache flush. A forward pass without a graph at 0.35 to 0.55 s puts the 40 batches at 14 to 22 s, so an evaluation at about 15 to 23 s with the resonance check, against 73 s: 3 to 5 times faster. Over the about 146 evaluations left in SR2-NP-L8-2B that is about 2 to 2.3 hours. The G4, where an evaluation took 122 s, saves more.
- **Against FF14.** 327,680 tokens in 14 to 22 s is about 15,000 to 23,000 tokens per second: 5 to 8 times slower per token than FF14's 119,000, against 26 times before the change and 5.6 times in training. The evaluation stays a little further behind than the training because the forward pass is about half of SR2-NP-L8's forward and backward pass, and about a third of FF14's (FF14 evaluates at 3 times its training rate).
- **Route 3** ([route3_design/](route3_design/README.md)) takes about 0.29 s out of the forward pass of a batch, by the timings of file 9, §9.3 and §9.4: the Gram matrix and SVD (0.256 s), the forward part of the oscillator series and the two A substeps (about 0.15 s, against about 0.14 s for route 3's own series), and the O-step, the kick's projection and the solve's host waits. With the instrumented profile's even split, the current forward pass in grad mode is about 0.48 s, so route 3's is about 0.19 s, and about 0.15 to 0.19 s without a graph; detached or live, the operator makes no difference to a pass without a backward. That puts an evaluation at about 7 s (5 to 13 s across the range of the forward pass above), about 48,000 tokens per second: about 2.5 times slower per token than FF14 (1.5 to 4.5 times), against 4.2 to 4.7 times in training with route 3 (file 9, §9.4).
- **Memory.** Without the graph the evaluation keeps only the forward pass's transient tensors, so `EVAL_LAYER_CHECKPOINT` no longer matters for these arms.
- **The measurement**: the first session with the change, as the extra time of the evaluation blocks in Cell 6's log and the `peak_during` of the `[evaluate]` line.

## 6. Where it takes effect

The change is in the ladder notebook's Cell 6. SR2-NP-L8-2B takes it at its next session boundary once it is on GitHub: the evaluation losses are the same numbers, so the run's validation curve continues unchanged, and the check line of §3 confirms it on the GPU at the session's first evaluation. Arms with the pair force evaluate as before.

## 7. Reproduce

From `notebooks/conservative_arch/scaleup/debug/` on machine A (the checkpoint folders in `~/Downloads`), about 10 minutes and 11 GB:

```bash
F=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn
P=semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn
THREADS=6 python3 eval_no_grad_check.py ../results/eval_no_grad $F windows=2 eval_iters=2 time_iters=3 pair=$P
```

Outputs: `results/eval_no_grad/` (`eval_no_grad.json` and `eval_no_grad_output.txt` for the final code; `eval_no_grad_run1*` for the first run, with the pair arm).
