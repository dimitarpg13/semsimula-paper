# 2. Micro-Batches and Gradient Accumulation

**What this file is.** Why one optimizer step of SR2-NP-L8 is computed as two forward and backward passes of 16 windows each, how the notebook chooses that split, how the batches are drawn, what PyTorch does when the two gradients are added, and a CPU check that the accumulated gradient equals the gradient of one pass over both micro-batches.

**Terms.** A *window* is one training sequence of 512 tokens (`BLOCK_SIZE`). A *micro-batch* is the set of windows that go through one forward and one backward pass together (`BATCH_SIZE`, 16). An *optimizer step* updates the weights once, from the gradients of `GRAD_ACCUM` micro-batches (2). The *effective batch* is their product, 32 windows or 16,384 tokens (`EFFECTIVE_BATCH`).

## 2.1 Why the step is split

The backward pass needs what the forward pass saved, and that grows with the number of windows: 2,545 MiB per window for SR2-NP-L8 with layer checkpointing off ([file 4](04_Memory_Checkpointing_and_Precision.md), §4.1). All 32 windows in one pass would need 79.5 GiB of saved tensors alone, more than the 85.1 GB card holds beside the weights, the gradients and the optimizer state. Sixteen windows need 39.8 GiB, and the run's measured peak was 44.3 GB. The gradient does not depend on the split (§2.5), so the step is computed in two halves, and the activations of the first are freed by its backward pass before the second's forward pass begins.

The effective batch is fixed at 32 windows (`TARGET_EFFECTIVE_BATCH`, Cell 0) because the reference run it is compared with, the Verlet anisotropic-Gaussian run on OpenWebText, trained at 16 by 2 on an 80 GB card. A smaller micro-batch is paid for in accumulation steps, not in a smaller effective batch, so the gradient noise stays the same and the perplexity curves stay comparable.

## 2.2 How Cell 5 chooses the split

Cell 5 measures one training-shaped step and extrapolates. Condensed:

```python
_reserve_bytes = 2.5 * _n_params * 4          # AdamW exp_avg + exp_avg_sq + slack
_budget_gb = 0.80 * _vram_gb                  # 80% of the card
_peak2 = _probe_batch(2)                      # stack + V_theta regulariser + backward, 2 windows
BATCH_SIZE = 2
_act2 = max(_peak2 - _base_gb, 0.0)
for bs in (4, 8, 16):
    _est = _base_gb + _act2 * (bs / 2.0)      # linear in the number of windows
    if _est + _reserve > _budget_gb:
        break                                 # not attempted: an out-of-memory error here is unrecoverable
    _peak = _probe_batch(bs)                  # measured; an out-of-memory error keeps the last size
    if _peak + _reserve > _budget_gb:
        break
    BATCH_SIZE = bs
    _act2 = max(_peak - _base_gb, 0.0) / (bs / 2.0)
GRAD_ACCUM = max(1, TARGET_EFFECTIVE_BATCH // BATCH_SIZE)
```

- **What it measures.** `_probe_batch(bs)` draws `bs` windows, runs the stack, the output head, the cross-entropy and the $V_{\theta}$ regulariser, and calls `backward()`, then reads `torch.cuda.max_memory_allocated()`. It leaves out the Fock and repulsion terms, which are small, and it runs with the session's `LAYER_CHECKPOINT`, since the model was built with it.
- **The reserve.** $2.5 \times 76.6 \times 10^{6} \times 4$ bytes, 0.77 GB: AdamW's two moment tensors per parameter (two copies of the 306 MB of weights) and some slack. The gradients themselves are inside the measured peak.
- **The budget.** 80% of the card. The Cell's comment records why: with 92%, a batch of 4 passed the probe on an 80 GB card and then ran out of memory at 78.6 GiB on the first training step.
- **What SR2-NP-L8 got.** `batch=16 x accum=2` in both sessions, on 85.1 GB cards: session 1 with layer checkpointing on (peak 19.8 GB), session 2 with it off (peak 44.3 GB).

The split is not free to change within a run. The clip-then-sum of the groups E and P acts on each micro-batch's own gradient, so its result depends on how the 32 windows are divided ([file 3](03_Clipping_Per_Micro_Batch_and_Per_Group.md), §3.3), and the evaluation draws `BATCH_SIZE` windows per batch from the training sampler (§2.3). SR2-NP-L8-2B therefore fixes 16 by 2 for every session, on any card, and overrides Cell 5 if it prints anything else ([Conservative_Parity_at_2B_Plan.md](../../depth_ladder/Conservative_Parity_at_2B_Plan.md)).

## 2.3 How the windows are drawn

`get_batch` ([`data_module.py`](../../../notebooks/conservative_arch/data_module.py), line 202):

```python
def get_batch(ids, batch_size, block_size, rng):
    n = len(ids) - block_size - 1
    starts = rng.integers(0, n, size=batch_size)
    x = np.stack([ids[s:s + block_size]     for s in starts])
    y = np.stack([ids[s + 1:s + 1 + block_size] for s in starts])
    return x.astype(np.int64), y.astype(np.int64)
```

Each window starts at a uniformly random position of the tokenised corpus (a NumPy array of GPT-2 token ids), independently of the others, and its targets are the same tokens shifted by one. Windows may overlap; nothing aligns them with document boundaries.

The generator `rng` is created once in Cell 6, `np.random.default_rng(SEED)` with `SEED = 0`, and it serves the training batches and the evaluation batches alike: every 500 steps `evaluate()` draws 40 batches of `BATCH_SIZE` windows from the validation split with the same `rng`. Its state is saved in every checkpoint (`batch_rng_state`) and restored on resume (`[resume] batch sampler restored`). Three consequences:

1. Two runs with the same seed and the same split see the same training windows in the same order and are evaluated on the same validation windows, which is what makes their evaluations *paired*.
2. The training windows after step 500 depend on the evaluations before them, because those draws advance the same generator.
3. A different `BATCH_SIZE` changes both streams.

**On the GPU.** `torch.from_numpy(xb)` wraps the NumPy array without a copy, as a CPU tensor sharing its memory; `.to(DEVICE)` then copies it to the card. Without pinned memory and without `non_blocking=True` the copy is synchronous: the Python thread waits for the stream (file 1, §1.7). The two tensors are 64 KiB each per micro-batch, so the copy itself takes microseconds.

## 2.4 What PyTorch does with the two backward passes

The loop divides each micro-batch's loss by `GRAD_ACCUM` before calling `backward()`:

```python
(loss / GRAD_ACCUM).backward()
```

Each micro-batch's loss is a mean over its 8,192 tokens, and both micro-batches hold the same number of tokens, so the sum of the two halves is the mean over all 16,384:

$$
\nabla \tfrac{1}{2} \left( \mathcal{L}_1 + \mathcal{L}_2 \right) = \tfrac{1}{2} \nabla \mathcal{L}_1 + \tfrac{1}{2} \nabla \mathcal{L}_2 .
$$

The three terms of the loss that are not token means behave the same way: the Fock regulariser depends only on the five decay rates and has the same value in both halves, and the repulsion term is a mean over layers recomputed in each pass.

In PyTorch the sum happens in the parameters' `.grad`:

```mermaid
sequenceDiagram
    participant L as Python loop
    participant E as autograd engine
    participant G as p.grad
    L->>G: optim.zero_grad(set_to_none=True)
    Note over G: None
    L->>E: (loss_1 / 2).backward()
    E->>G: AccumulateGrad: .grad undefined, store the incoming gradient (no copy when it may)
    Note over E: the graph of micro-batch 1 is freed
    L->>E: (loss_2 / 2).backward()
    E->>G: AccumulateGrad: .grad defined, grad mode off, variable_grad += new_grad (in place)
    Note over G: g_1 / 2 + g_2 / 2
    L->>G: clipping, then optim.step() reads .grad
```

- **The first backward pass** reaches each parameter's `AccumulateGrad` node with `.grad` undefined. The node stores the incoming gradient tensor itself, without a copy, when grad mode is off, the gradient is dense, nothing else references it and its layout obeys the parameter's; otherwise it stores a copy laid out like the parameter (`torch/csrc/autograd/functions/accumulate_grad.h`).
- **The second** finds `.grad` defined and, with grad mode off (it is, during a plain `backward()`), adds in place, `variable_grad += new_grad`. No new gradient buffer is allocated.
- **Between the two,** `backward()` with the default `retain_graph=False` frees every saved tensor of micro-batch 1's graph as the engine passes each node. That release is what makes micro-batching save memory: the peak is one micro-batch's activations, not two.

Parameters that receive no gradient keep `.grad = None`, and AdamW skips them. In SR2-NP-L8 these are the four tensors of the last layer's destruction gate (`destruction_gates.7`): it updates the registers' salience after layer 7, which nothing reads.

## 2.5 The check: two micro-batches against one

**Data.** The SR2-NP-L8 best checkpoint, rebuilt from its tag by `debug/code_arm.py`; four OpenWebText validation windows of 512 tokens (batch seed 20261009), in two micro-batches of two windows; training mode; Cell 6's training loss, the repulsion term included.

**How.** `debug/layer_step_anatomy.py`, mode `accum`: the gradient of one pass over all four windows, then the gradient accumulated over the two micro-batches exactly as Cell 6 does it, `(loss / 2).backward()` each, and per parameter tensor the relative difference of the two, $\lVert g_{\mathrm{acc}} - g_{\mathrm{joint}} \rVert / \lVert g_{\mathrm{joint}} \rVert$. Layer checkpointing is on, to keep the CPU run within a few GB; it does not change the arithmetic (file 4, §4.3, checks this to the bit).

**Why.** The equality of §2.4 holds in exact arithmetic. The check confirms that nothing in the model breaks it, for example a term that is not a per-token mean or state that one pass leaves for the next.

**Result.** Micro-batch losses 3.650 and 4.086, joint loss 3.868 (their mean). Over the 51 tensors that receive a gradient, the largest relative difference is $2.2 \times 10^{-5}$ (the registers' key map, `creation_gate_qkv.W_K`) and the median $4.1 \times 10^{-6}$: float32 rounding, from summing in a different order. Run time 3.6 minutes on 6 CPU threads, peak resident memory 10.0 GB.

## 2.6 What does depend on the split

- **The clip-then-sum of E and P** acts on each micro-batch's own gradient before the sum ([file 3](03_Clipping_Per_Micro_Batch_and_Per_Group.md)). When neither micro-batch's gradient reaches the threshold of 0.3, as in the check above, the split does not matter; when one does, it does.
- **The logged scalars** (`accum_ntp` and the others) are means of per-micro-batch values, which equal the means over the step only because the micro-batches have equal sizes.
- **The spike capture** stores the step's micro-batches as the loop drew them (`_this_step_batches`, NumPy copies of `xb` and `yb`, 128 KiB per micro-batch, kept every step and dropped unless the step is captured), so a replay reproduces the same split.
- **SR4a's variable step count** (`VARIABLE_STEP_COUNTS`, off for SR2-NP-L8) draws one step count per optimizer step and uses it for every micro-batch of that step.
