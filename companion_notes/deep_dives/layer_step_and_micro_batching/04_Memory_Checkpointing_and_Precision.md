# 4. Memory: What Autograd Keeps, Layer Checkpointing and Precision

**What this file is.** What the backward pass of SR2-NP-L8 needs from its forward pass, measured per component and per layer; how layer checkpointing trades that memory for a recompute, in PyTorch's terms; why the evaluation runs a backward pass; what keeps about 35 GB allocated during every evaluation of a run without checkpointing; and what runs in which precision.

## 4.1 What the backward pass needs

**Definitions.** When an operation's derivative needs some of its inputs or outputs, autograd *saves* them on the operation's node in the graph; they stay alive until the backward pass reaches that node, which then frees them (`retain_graph=False`, the default). The *activation memory* of a micro-batch is the size of everything saved, taken once per storage (views share their base's storage), parameters excluded, since they exist anyway.

**Data and method.** `debug/layer_step_anatomy.py`, mode `memory`: the SR2-NP-L8 best checkpoint, rebuilt from its tag by `debug/code_arm.py`; one window of 512 OpenWebText validation tokens (batch seed 20261009); training mode; Cell 6's training loss; layer checkpointing off, as in the 80 GB sessions. `torch.autograd.graph.saved_tensors_hooks` calls a *pack hook* for every tensor autograd saves; the hook records the tensor's storage, shape and dtype with two labels, the component active at the time (the labels of the step accounting in [eigensolves_optimization/02](../../productization/eigensolves_optimization/02_Where_the_Training_Step_Goes.md), with the register creation apart) and the layer step. After the forward pass, the saved tensors the loss's graph reaches are kept and the rest dropped: those belong to branches whose outputs are discarded (the last layer's destruction gate, for one) and are freed during the forward pass itself. The hook holds a reference to each storage while it records, so that no freed address is reused and counted twice.

**Why.** The measured peaks on the A100 (19.8 and 44.3 GB) are totals; this breaks the larger one down by what the code computes, at the exact shapes, without a GPU.

**Result.** 2,487 MiB per window, 38.9 GiB (41.7 GB) for a micro-batch of 16 windows. The measured training peak with checkpointing off is 44.3 GB; the difference is the weights, their gradients and the AdamW moments (1.2 GB) and the backward pass's own temporaries.

![What autograd saves for the backward pass, one window of 512 tokens, layer checkpointing off: left by component, right by layer, the register path apart](../../figures/layer_step_micro_batching/ls_saved_memory.png)

- **Each layer step needs about 294 MiB per window**: 168 MiB on the token path (the context channels, the well generator, the curvature factor, the substeps, the forces) and 126 MiB on the register path. Layers 0 and 7 need less: layer 0 starts from a single register bank, not one per position, and layer 7's destruction gate output is never used.
- **The register path is 38% of the total** (945 MiB of 2,487): the per-position register bank, a $(1, 512, 32, 384)$ float32 tensor of 24 MiB per layer and window, the creation gate that builds it and the blend, destruction gate and repulsion term that follow. Nothing on it enters the logits of SR2-NP-L8 ([file 5](05_The_Stack_Walk.md), §5.5).
- **The largest single tensor** is outside the layers: the softmax of the cross-entropy, $512 \times 50{,}257$ float32, 98 MiB per window and 1.6 GB per micro-batch, saved by `cross_entropy` for its backward pass.
- **The well bank's per-token tensors** are 24 MiB each per layer and window: the factors $B_k$ for all eight wells ($8 \times 1{,}536$ numbers per token), the scaled factors that make up the curvature factor $G$, and $G$ itself ($384 \times 32$ per token).

## 4.2 Layer checkpointing in PyTorch

With `LAYER_CHECKPOINT = True` each layer step runs inside `torch.utils.checkpoint.checkpoint` ([`model_fock_parf_multixi.py`](../../../notebooks/conservative_arch/parf/model_fock_parf_multixi.py), line 825):

```python
elif cfg.use_layer_checkpoint and torch.is_grad_enabled():
    def _ckpt_step(_h, _h_prev, _r, _sal, _m_b, _gamma, _dt=dt, _ell=ell):
        h_n, h_p, r_n, s_n = self._fock_layer_step(_h, _h_prev, _r, _sal, _m_b, _gamma, _dt, _ell)
        return h_n, h_p, r_n, s_n
    h_new, h_prev_out, r, salience = torch.utils.checkpoint.checkpoint(
        _ckpt_step, h, h_prev, r, salience, m_b, gamma, use_reentrant=False)
```

What the non-reentrant checkpoint does (`torch/utils/checkpoint.py`, v2.9.0):

1. **It saves the segment's inputs** with a no-op autograd function, `_NoopSaveInputs`, which calls `ctx.save_for_backward` on every tensor argument, before anything else.
2. **It keeps nothing from inside the segment.** It then enters its own saved-tensor hooks (`_checkpoint_hook`), whose pack hook returns an empty `_Holder` in place of each tensor an operation inside the segment would save. Inner hooks take precedence over outer ones, so these holders are all the segment leaves behind.
3. **The backward pass recomputes.** When the backward pass first unpacks a holder, the hook re-runs the whole function (`recompute_fn`) under `_recomputation_hook`, which fills the holders with the recomputed tensors. With early stop on by default, the recompute stops as soon as every tensor it needs exists.
4. **Random state.** `preserve_rng_state` defaults to `True`: the CPU random state, and the GPU's if CUDA is initialised, are stashed at the forward pass and restored for the recompute, so a step that draws random numbers draws the same ones again. SR2-NP-L8 draws none.
5. **The determinism check** (`"default"`) compares the shapes, dtypes and devices of the recomputed tensors with the originals and raises on a mismatch.

```mermaid
sequenceDiagram
    participant F as forward pass
    participant C as checkpoint (layer l)
    participant B as backward pass
    F->>C: checkpoint(_ckpt_step, h, h_prev, r, salience, m, gamma)
    C->>C: _NoopSaveInputs saves the six inputs
    C->>C: run _fock_layer_step under _checkpoint_hook<br/>every saved tensor becomes an empty holder
    C-->>F: h_new, h_prev_out, r, salience
    Note over F: layers l+1 .. 7, head, loss
    B->>C: the first node of layer l unpacks a holder
    C->>C: re-run _fock_layer_step from the saved inputs<br/>(RNG restored), fill the holders, stop early
    C-->>B: the recomputed tensors
    B->>B: backward through layer l, freeing them as it goes
```

**What the recompute must reproduce, and how the code makes sure.** The recompute calls the same Python function again, outside the loop, during the backward pass. Three things in the code exist for that:

- **The loop variables are bound as default arguments**, `_dt=dt, _ell=ell`. A closure reads a free variable when it runs, not when it is defined, so without them every recompute would see the loop's last values, layer 7 and its step length.
- **The layer's depth code is selected inside the segment.** `install_aniso_depth_routing` ([`model_aniso_gaussian_vtheta.py`](../../../notebooks/conservative_arch/parf/model_aniso_gaussian_vtheta.py), line 831) replaces `model._fock_layer_step` with a wrapper that calls `V_theta.set_active_layer(layer_idx)` before the step. Because the wrapper is what the checkpointed function calls, the recompute selects layer $\ell$'s code again; if the code were chosen outside, the recompute would use whichever layer was set last.
- **Per-forward records are not written twice.** `_in_stack_forward` is false and `_stack_j` is `None` during a recompute (they are set only inside the loop), so the readings and penalty terms gated on them (the CB readings, the Fock gate terms, the well-reachability inputs) are recorded once per forward pass; the reverse channel's warm-up counter is advanced outside the checkpoint, so it counts forward passes, not recomputes.

The register repulsion is the one per-forward term that is not gated this way: `_fock_layer_step` appends it whenever the model is in training mode. The recompute in the backward pass therefore appends new repulsion terms to `model._repulsion_terms` after the loss has drained the list. The list is reset at the start of layer 0 (`_first`, which outside the loop is `layer_idx == 0`), and the backward pass recomputes layer 0 last, so after the step one term is left: layer 0's, with its recomputed graph. It is never used (the next training forward's layer 0 clears the list) and it keeps 65 MiB per window, 1.1 GB per micro-batch, allocated between steps. This matches the logs: between steps, 2.4 GB were allocated in SR2-NP-L8's checkpointed session and 1.3 GB in the other.

## 4.3 What checkpointing keeps, and what it costs

**Kept.** With checkpointing on, the forward pass keeps 373 MiB per window, 5.8 GiB per micro-batch, instead of 2,487 MiB and 38.9 GiB. Of it, 180 MiB are the segments' inputs, about 25.6 MiB per layer: $h$ and $h_{\mathrm{prev}}$ (0.75 MiB each), the register bank (24 MiB), the salience, the mass and the friction. The register bank is 94% of what each segment keeps. The rest, 193 MiB, is saved outside the segments: the output head and cross-entropy and the $V_{\theta}$ regulariser after the stack.

**The same arithmetic.** On the CPU the gradients with and without checkpointing are identical to the bit (largest relative difference 0 over every parameter tensor).

**Cost.** The backward pass runs every layer's forward pass a second time. SR2-NP-L8 trained its two sessions on the same card type, an A100 with 85.1 GB, checkpointing on in the first and off in the second:

![SR2-NP-L8's two sessions: peak memory and seconds per optimizer step at every logged step, layer checkpointing on (session 1) and off (session 2)](../../figures/layer_step_micro_batching/ls_sessions.png)

| setting | training peak | seconds per optimizer step (median) |
| --- | ---: | ---: |
| checkpointing on (steps 1,000 to 23,000) | 19.8 GB | 3.54 |
| checkpointing off (steps 24,500 to 32,500) | 44.3 GB | 2.41 |

Without the recompute a step takes 1.47 times less time, for 2.2 times the memory. (Session 1 logged on to step 23,900; session 2 resumed from the checkpoint of step 23,365, so the two overlap in the figure between those steps. The times include the evaluations and checkpoint saves, in the same proportion in both.) On the CPU, one window, the ratio is 1.29 (forward and backward 18.2 seconds without, 23.4 with).

## 4.4 Precision

**SR2-NP-L8 trains in float32.** Its forward pass runs inside `torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=AMP_BF16)` with `AMP_BF16 = False`, so autocast is a no-op. The notebook sets `torch.backends.cuda.matmul.allow_tf32 = True` (Cell 2): cuBLAS runs every float32 matrix product on the TF32 tensor cores, which round the inputs to a 10-bit mantissa and accumulate in float32. The mode solve casts to float64 for its decomposition ([eigensolves_optimization/03](../../productization/eigensolves_optimization/03_The_Mode_Solve_in_the_Layer_Step.md), §3.3), and the oscillator coefficients are float64 (§3.4 there).

**What the bf16 switch would do.** With `AMP_BF16 = True` (a separate arm, tag `bf16`) the large matrix products of the context channels, the well generator and the output head run in bfloat16, and the layer step from the linearisation on stays in float32: `_layer_step_langevin` checks `_autocast_active` and, when it is, calls `_layer_step_langevin_core` under `torch.autocast(..., enabled=False)` with its inputs cast back by `_to_fp32` ([`model_parf_multixi.py`](../../../notebooks/conservative_arch/parf/model_parf_multixi.py), line 1977). The backward pass runs outside autocast, as PyTorch recommends: autograd records each operation with the dtype it ran in, so the backward pass follows the same casts. On 2026-10-18, in an earlier configuration, selective bf16 made a step only 2% faster on the A100 ([Side_Probes_CG8_DP_F0_RF_MT_BF.md](../../depth_ladder/Side_Probes_CG8_DP_F0_RF_MT_BF.md), §5.26).

## 4.5 The evaluation and its weight-inert backward pass

`evaluate()` (Cell 6) runs 40 batches of 16 validation windows every 500 steps:

```python
@torch.no_grad()
def evaluate():
    ...
    model.eval()
    for _i in range(EVAL_ITERS):
        xb, yb = get_batch(val_ids, BATCH_SIZE, BLOCK_SIZE, rng)
        x = torch.from_numpy(xb).to(DEVICE); y = torch.from_numpy(yb).to(DEVICE)
        with torch.enable_grad():
            _, loss = model(x, y)
            losses.append(loss.item())
            loss.backward()
        model.zero_grad(set_to_none=True)
        del loss, x, y
```

- **Why grad mode is on.** In the arms with a pair potential the pair force is an autograd gradient taken inside the forward pass; `_layer_forces` refuses to run without grad mode, because the force would silently be zero. The code path is shared, so SR2-NP-L8's evaluation builds a graph too.
- **What the graph holds.** Measured as in §4.1, the evaluation's forward pass saves 2,451 MiB per window (38.3 GiB for 16 windows), most of it held to the end of the stack: the register bank of each layer is built from the one before, so the register path's saved tensors stay alive until the stack returns, although in evaluation (no repulsion term) nothing on that path reaches the loss. The loss reaches 1,454 MiB per window.
- **What the backward pass is for.** Its gradients are discarded. What it does is free the graph's saved tensors, and that matters because of how the loop is written: `_, loss = model(x, y)` keeps the logits in `_` until the next iteration's call returns, and the logits reach 1,356 MiB per window of the graph (21.2 GiB per batch). Without the backward pass, `del loss` would leave all of that alive through the next batch's forward pass, which would run with the previous batch's 21 GiB still held. With it, nothing is reachable from `_` afterwards (measured: 0 MiB).

Deleting the logits (`del _`, or not binding them) would free the graph as well, without computing a backward pass over 16 windows 40 times per evaluation. For the arms without a pair force Cell 6 now goes further and evaluates under `torch.no_grad`, so no graph is recorded at all: the same losses bit for bit, 3.7 times faster per batch on the CPU ([Evaluation_Without_the_Graph.md](../../productization/Evaluation_Without_the_Graph.md)).

`EVAL_LAYER_CHECKPOINT = True` turns checkpointing on for the evaluation only, when training runs without it; the evaluation then keeps 373 MiB per window, as in §4.3.

## 4.6 What keeps about 35 GB allocated during every evaluation

In SR2-NP-L8's second session (checkpointing off) every evaluation began with 36.35 GB allocated and peaked at 76.9 GB, while between steps only 1.3 GB were allocated (`[evaluate] mem before=36.35GB ... peak_during=76.89GB` in the run's output, `mem_alloc=1.3GB` in its log lines). The 35 GB come from the resonance check that runs just before each evaluation (file 1, §1.6):

```python
with _resonance.observe(model, _resonance_mpx) as _rmon:
    with torch.enable_grad():
        _rloss, _, _, _ = forward_with_vreg(x, y, LAMBDA_V, LAMBDA_FOCK_REG, FOCK_REG_EPS)
    del _rloss
```

This is a training-mode forward pass on the step's last micro-batch, with no backward pass. In training mode `_fock_layer_step` appends each layer's repulsion term to `model._repulsion_terms`, and the training loop drains that list with `pop_repulsion_loss()`; the resonance check does not. The eight terms stay on the model with their graphs until the next training forward pass clears the list at layer 0, and their graphs reach far: a layer's repulsion term depends on its register bank, the bank on the creation gate's keys, the keys on the token states (`forward_prefix` reads $h$ without detaching it), and the token states on every layer step before. `debug/layer_step_anatomy.py` (mode `memory`, reading 4) runs the same forward pass and walks the terms' graphs: they keep 2,125 MiB per window alive, **35.7 GB for a micro-batch of 16 windows**, against the 35.05 GB measured on the A100 (36.35 GB less the 1.3 GB between steps).

The evaluation then runs on top of it: 36.35 GB plus its own forward pass's 38.3 GiB (41.1 GB) is 77.5 GB, against the 76.9 GB measured. SR2-NP-L8-2B evaluates with `EVAL_LAYER_CHECKPOINT = True` and peaks at 46.6 GB ([Conservative_Parity_at_2B_Plan.md](../../depth_ladder/Conservative_Parity_at_2B_Plan.md)), consistent with the same 36 GB plus a checkpointed evaluation of about 10 GB (in session 1, with checkpointing on throughout, an evaluation added 10.3 GB to what was allocated before it).

Training itself is not affected: the terms are cleared at the next training forward pass's first layer, before its activations are built, so the training peak stays 44.3 GB, and the terms never enter a loss. Draining the list after the resonance check (`model.pop_repulsion_loss()`, its value discarded) would release the 35 GB before the evaluation; by the arithmetic above the evaluation would then peak near 42 GB without `EVAL_LAYER_CHECKPOINT` and near 12 GB with it. On the CPU the drain leaves the training losses, the evaluation losses and every gradient bit-identical ([Training_Step_Optimization_Roadmap.md §3](../../productization/Training_Step_Optimization_Roadmap.md#3-the-drain-checked)); it is in Cell 6 since commit `c3881da` and takes effect at SR2-NP-L8-2B's next session.
