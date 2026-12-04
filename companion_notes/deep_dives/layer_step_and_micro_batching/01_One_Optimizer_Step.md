# 1. One Optimizer Step

**What this file is.** Cell 6's training loop (`run_training`) for one optimizer step of SR2-NP-L8, in the order the code runs it, with what each part does in PyTorch. Files 2 and 3 take the micro-batch loop and the clipping apart, file 4 the memory, files 5 and 6 the forward pass.

**Where the code is.** The loop is `run_training` in Cell 6 of the ladder notebook ([`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`](../../../notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb)); the clipping helpers are in [`grad_clip_utils.py`](../../../notebooks/conservative_arch/scaleup/grad_clip_utils.py); the training loss is `forward_with_vreg`, also in Cell 6.

## 1.1 The step in one picture

```mermaid
flowchart TD
    LR["learning rate for this step<br/>lr_schedule(step), written into every param group"] --> ZG["optim.zero_grad(set_to_none=True)<br/>every p.grad becomes None"]
    ZG --> RNG["snapshot the CPU and CUDA RNG states<br/>(for a replay of this step)"]
    RNG --> MB{"micro-batch 1, then 2"}
    MB --> GB["get_batch: 16 windows of 512 tokens<br/>numpy, then .to('cuda')"]
    GB --> FW["forward_with_vreg under autocast<br/>(autocast disabled for SR2-NP-L8)"]
    FW --> RP["+ register repulsion<br/>model.pop_repulsion_loss()"]
    RP --> BW["(loss / 2).backward()<br/>gradients add into .grad"]
    BW --> SC["read four loss scalars to the host"]
    SC --> CTS["groups E and P: clip this micro-batch's<br/>gradient at 0.3, add to a running total, zero .grad"]
    CTS --> MB
    MB -->|"after both"| SP["splice the E and P totals back into .grad"]
    SP --> CL["clip_grads_per_group: one clip_grad_norm_ per group<br/>returns the summed pre-clip norm"]
    CL --> FIN{"norm and loss finite?"}
    FIN -->|"yes"| ST["optim.step(): AdamW<br/>then clamp_params on the well bank"]
    FIN -->|"no"| SK["skip the update, zero the gradients"]
    ST --> AFT["watchdog, logging every 50 steps,<br/>resonance check and evaluation every 500"]
    SK --> AFT
```

## 1.2 The learning rate

Every step begins by computing the rate and writing it into each parameter group:

```python
for step in range(start_step, total_steps):
    lr_now = lr_schedule(step)
    for g in optim.param_groups:
        g['lr'] = lr_now * g.get('lr_mult', 1.0)
```

`torch.optim.AdamW` reads `group['lr']` when `step()` runs, so assigning it before the step is all a schedule needs; no scheduler object is involved, and nothing about the schedule is stored in the optimizer state except the last value written. `lr_mult` is 1 for SR2-NP-L8 (it is set only by the dead-wells screen, `VTHETA_LR_MULT`).

The schedule is warmup, stable, decay (WSD, `LR_SCHEDULE = 'wsd'`). With peak rate $\eta_0 = 1.2 \times 10^{-3}$ (`LADDER_LR`), floor $\eta_f = 6 \times 10^{-5}$ (one twentieth of the peak), $S = 32{,}500$ steps, the warmup ending at $s_w = 1{,}625$ (5%) and the decay starting at $s_d = 21{,}125$ (after 60% more):

$$
\eta(s) = \begin{cases} \eta_0 (s + 1) / s_w & s \lt s_w, \cr \eta_0 & s_w \le s \lt s_d, \cr \eta_f + \tfrac{1}{2} (\eta_0 - \eta_f) \left( 1 + \cos \pi p \right), \quad p = \dfrac{s - s_d}{S - s_d} & s \ge s_d. \end{cases}
$$

![The learning rate of SR2-NP-L8's run: Cell 6's lr_schedule and the values the run logged](../../figures/layer_step_micro_batching/ls_lr_schedule.png)

The logged rates (every 50 steps in `training_log.jsonl`) lie on the formula. SR2-NP-L8-2B runs the same shape over 130,000 steps.

## 1.3 Zeroing the gradients and saving the random state

`optim.zero_grad(set_to_none=True)` sets every parameter's `.grad` to `None` rather than filling it with zeros. Two things follow in PyTorch. The gradient buffers of the last step are released (their memory returns to the caching allocator), and the first backward pass of the new step does not add into an existing buffer: the autograd engine's `AccumulateGrad` node, finding `.grad` undefined, stores the incoming gradient itself when it may (no other reference to it, layout matching the parameter), and otherwise a copy. The second micro-batch's backward then adds in place, `variable_grad += new_grad` (`torch/csrc/autograd/functions/accumulate_grad.h`). File 2 follows this through the two micro-batches.

The loop then copies the random-number state of the CPU and of every GPU (`torch.get_rng_state()`, `torch.cuda.get_rng_state_all()`). Nothing in SR2-NP-L8's forward pass draws random numbers (the thermostat temperature is 0, `LANGEVIN_T = 0.0`), so for this arm the snapshot only completes the spike capture of §1.5: a step whose gradient norm crosses the capture threshold is saved with its weights, its micro-batches and this state, and can be replayed exactly.

## 1.4 The micro-batch loop

```python
for _acc in range(GRAD_ACCUM):                                   # 2 for SR2-NP-L8
    xb, yb = get_batch(train_ids, BATCH_SIZE, BLOCK_SIZE, rng)   # 16 windows of 512 tokens
    _this_step_batches.append((xb.copy(), yb.copy()))
    x = torch.from_numpy(xb).to(DEVICE)
    y = torch.from_numpy(yb).to(DEVICE)
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                        enabled=bool(globals().get('AMP_BF16', False))):
        loss, loss_ntp, v_reg, fock_reg = forward_with_vreg(
            x, y, LAMBDA_V, LAMBDA_FOCK_REG, FOCK_REG_EPS)
    if REGISTER_REPULSION:
        _rep = model.pop_repulsion_loss()
        loss = loss + _rep
        accum_rep += float(_rep.detach()) / GRAD_ACCUM
    (loss / GRAD_ACCUM).backward()
    accum_ntp      += loss_ntp.item()       / GRAD_ACCUM
    accum_vreg     += float(v_reg.detach()) / GRAD_ACCUM
    accum_fock_reg += float(fock_reg.detach()) / GRAD_ACCUM
    # ... clip-then-sum on the groups E and P (file 3) ...
```

The loss of one micro-batch has four terms ([file 5](05_The_Stack_Walk.md), §5.6):

$$
\mathcal{L} = \mathrm{CE} + \lambda_V \overline{V_{\theta}^{2}} + \mathcal{R}_{\mathrm{Fock}} + \mathcal{R}_{\mathrm{rep}},
$$

the cross-entropy of the next token, the mean square of the context potential at the final states with $\lambda_V = 10^{-2}$ (`LAMBDA_V`), a regulariser $-\lambda_F \sum_k \log(\alpha_k + \epsilon)$ on the five context channels' decay rates $\alpha_k$ with $\lambda_F = 5 \times 10^{-3}$ (`LAMBDA_FOCK_REG`, $\epsilon = 10^{-6}$), and the register repulsion, the mean over the eight layers of $0.05$ times the mean squared cosine between distinct registers at the last position (`REGISTER_REPULSION_COEFF`). Autocast is off for SR2-NP-L8 (`AMP_BF16 = False`, no `bf16` in the tag): the forward pass runs in float32, its matrix products on the A100's TF32 tensor cores (`torch.backends.cuda.matmul.allow_tf32 = True`, Cell 2). File 2 covers the division by `GRAD_ACCUM` and the accumulation, file 3 the clipping inside the loop.

## 1.5 After the loop: splice, clip, update

1. **Splice.** The clip-then-sum totals of the groups E and P replace their `.grad` ([file 3](03_Clipping_Per_Micro_Batch_and_Per_Group.md), §3.3).
2. **Gradient centralisation** is off (`GRAD_CENTRALIZATION = False`).
3. **Per-group clipping.** `clip_grads_per_group(model, _GRAD_CLIP_CFG)` clips each group's gradient at its threshold and returns `grad_norm`, the square root of the sum of the groups' squared pre-clip norms, and every group's norm ([file 3](03_Clipping_Per_Micro_Batch_and_Per_Group.md), §3.1 to §3.2).
4. **Spike capture.** If `grad_norm` exceeds 100 (`CAPTURE_SPIKE_THRESHOLD`), or is the first non-finite one of a streak, the step is saved before the update: the weights, the two micro-batches, `GRAD_ACCUM` and the random state of §1.3. SR2-NP-L8's summed norm never exceeded 0.97 (file 3, §3.4), so its run saved none.
5. **The finiteness gate.** `if torch.isfinite(grad_norm) and math.isfinite(accum_ntp):` the optimizer steps; otherwise the step is skipped and its gradients dropped, and `NONFINITE_ABORT_STEPS` such steps in a row stop the run.
6. **The update.** `optim.step()` is AdamW with $\beta = (0.9, 0.95)$, weight decay 0.01 on every tensor of two or more dimensions (30 tensors, 76,524,800 parameters) and none on the 25 one-dimensional ones (69,256 parameters: biases, the output bias, the mass and decay parameters, the registers' logit scale), the split of `split_decay_params`. On CUDA, with the `foreach` argument left unset, PyTorch's AdamW uses its multi-tensor implementation, which updates all the tensors of a group with a few batched `_foreach_*` kernels instead of a loop of per-tensor kernels.
7. **Feasible-set projections.** `bank.clamp_params()` on every bank of the well bank, then the clamp of the registers' temperature (`log_tau`), which this model does not have (the run prints `[tau-floor] ... skipped`). These are projections applied after the update, not part of the forward function.

**One observation on the decay split.** `split_decay_params` puts a tensor in the decayed group when `p.ndim >= 2`. Its docstring names `V_theta.depth_code` among the parameters that must not be decayed, and the line Cell 6 prints lists `depth_code` among the undecayed ones, but `depth_code` has shape $(8, 5, 384)$, one code per layer and channel, and is therefore decayed. Checked on the SR2-NP-L8 model: `V_theta.depth_code` is in the decayed group, and the 25 undecayed tensors are the ones listed in item 6. The effect is a pull of 0.01 times the learning rate per step towards zero on the 15,360 entries of the layer codes. Whether that matters was not measured.

## 1.6 After the update

- **Allocator warm-up.** For the first 1,000 steps after a resume, `torch.cuda.empty_cache()` every 50 steps (`CUDA_EMPTY_CACHE_WARMUP_STEPS`, `CUDA_EMPTY_CACHE_INTERVAL`): it returns cached, unused blocks to the device, a mitigation for slow first steps after a resume.
- **Safety save.** Past a set uptime of the Colab virtual machine (`AUTOSAVE_WALLCLOCK_HOURS`) one checkpoint is written, once per process.
- **Watchdog.** An exponential moving average of `grad_norm` above 50 for 200 consecutive steps, or a single step above 500, reloads the best checkpoint (`_reload_best`).
- **Every 50 steps** a log line and a record in `training_log.jsonl`: losses, rate, norm, the memory counters (`torch.cuda.memory_allocated`, `memory_reserved`, `max_memory_allocated`) and seconds per step.
- **Every 500 steps** the resonance check (a throwaway forward pass on the step's last micro-batch that reads $\omega \Delta t$ at every substep, from the `semsimula-diag` package), then the evaluation: 40 batches of 16 validation windows, drawn with the training sampler's generator (file 2, §2.3), forward and a weight-inert backward pass ([file 4](04_Memory_Checkpointing_and_Precision.md), §4.5). The resonance check leaves the forward graph of a whole micro-batch alive while the evaluation runs, about 35 GB with layer checkpointing off (file 4, §4.6).

## 1.7 Where the host waits for the GPU

A CUDA kernel launch returns at once and the GPU runs the queue behind it; the Python thread waits only when it needs a value from the GPU. One optimizer step of SR2-NP-L8 waits at these points:

- **The token copies, two per micro-batch:** `torch.from_numpy(xb).to(DEVICE)` and the same for `yb`. A copy from ordinary (unpinned) host memory without `non_blocking` ends in `at::cuda::memcpy_and_sync` (`aten/src/ATen/native/cuda/Copy.cu`): an asynchronous copy, then a synchronisation of the stream. Four per step.
- **In the micro-batch loop, four per micro-batch:** `loss_ntp.item()` and `float(...)` of the regulariser, the Fock term and the repulsion term. Eight per step.
- **In the forward pass, two per mode solve:** `torch.linalg.svd` on CUDA checks convergence on the host twice ([eigensolves_optimization/03](../../productization/eigensolves_optimization/03_The_Mode_Solve_in_the_Layer_Step.md), §3.3). Eight solves per micro-batch, 32 waits per step.
- **In `clip_grads_per_group`, one per clip group:** `per_group[key] = float(gn)`. SR2-NP-L8 has 13 groups (file 3, §3.1). `clip_grad_norm_` itself does not wait: it multiplies by the clamped coefficient instead of testing it (`torch/nn/utils/clip_grad.py`, "avoids a `if clip_coef < 1:` conditional which can require a CPU <=> device synchronization").
- **The finiteness gate, the spike test and the watchdog:** `torch.isfinite(grad_norm)` in an `if`, and `float(grad_norm)` twice, before and after the update. Three per step.

That is about 60 waits per optimizer step. Each drains the launch queue: the GPU finishes what was queued and idles until the Python thread launches the next kernels. The A100 runs a kernel 94 to 100% of the time during training (`nvidia-smi`, [Conservative_Parity_at_2B_Plan.md](../../depth_ladder/Conservative_Parity_at_2B_Plan.md)), so these bubbles are short against the step's 2.4 seconds.
