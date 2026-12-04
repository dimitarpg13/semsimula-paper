# 3. Clipping, per Micro-Batch and per Group

**What this file is.** How Cell 6 bounds the gradient of SR2-NP-L8 before each update: every parameter belongs to a clip group with its own threshold, the groups are clipped one by one after the micro-batches, and two groups, the token embedding E and the positional table P, are clipped inside the micro-batch loop, each micro-batch's gradient on its own, before the sum. What PyTorch's `clip_grad_norm_` does, what the two orders give, and what the gradient norms of SR2-NP-L8 were.

## 3.1 The clip groups

`assign_clip_group` ([`grad_clip_utils.py`](../../../notebooks/conservative_arch/scaleup/grad_clip_utils.py), line 49) maps a parameter name to a group and a threshold:

```python
def assign_clip_group(pname, cfg):
    low = pname.lower()
    for sub, thr in cfg.overrides.items():
        if sub.lower() in low:
            return f'override:{sub}', thr
    return pname.split('.', 1)[0], cfg.default_clip
```

The first override whose key occurs in the name wins, in the order of the dictionary; a parameter matching none belongs to the group named after its top-level module, with the default threshold 1.0 (`GRAD_CLIP`). SR2-NP-L8's run printed the overrides it used:

```text
{'V_phi': 0.3, 'log_tau': 0.3, 'creation_gate_qkv.logit_scale': 0.3, 'creation_gate': 0.3,
 'destruction_gate': 0.3, 'reverse_channel_scale': 0.1, 'reverse_ch': 0.1, 'register': 0.3, 'depth_code': 0.25}
```

On this model (no pair potential, no reverse channel) they produce 13 groups:

| group | tensors | threshold | what it holds |
| --- | ---: | ---: | --- |
| `V_theta` | 8 | 1.0 | the well generator's four maps and their biases (35.4 million parameters) |
| `override:depth_code` | 1 | 0.25 | the per-layer, per-channel codes added to the context |
| `lm_head` | 1 | 1.0 | the output matrix |
| `xi_module` | 3 | 1.0 | the context channels' decay rates and content-routing maps |
| `E` | 1 | 1.0, and 0.3 per micro-batch | the token embedding |
| `P` | 1 | 1.0, and 0.3 per micro-batch | the positional table |
| `raw_m_bias`, `raw_logfreq_alpha` | 1 each | 1.0 | the mass's two parameters |
| `out_bias` | 1 | 1.0 | the output bias |
| `override:creation_gate`, `override:creation_gate_qkv.logit_scale` | 3, 1 | 0.3 | the registers' creation gate: its query, key and value maps, and its per-register logit scale |
| `override:register` | 1 | 0.3 | the registers' initial content (`register_embed`) |
| `override:destruction_gate` | 28 | 0.3 | the destruction gates of layers 0 to 6 (layer 7's four tensors get no gradient, file 2 §2.4) |

The frozen friction parameter (`raw_gamma`, `FIXED_GAMMA = 0.1`) has no gradient and no group.

## 3.2 What `clip_grad_norm_` does

`clip_grads_per_group` ([`grad_clip_utils.py`](../../../notebooks/conservative_arch/scaleup/grad_clip_utils.py), line 75) collects the parameters with a gradient into their groups and calls `torch.nn.utils.clip_grad_norm_(ps, thr[key])` once per group. In PyTorch (`torch/nn/utils/clip_grad.py`, v2.9.0):

1. **The norm.** The gradients are grouped by device and dtype; each group's per-tensor norms come from one fused `torch._foreach_norm` call, and the total is the norm of the stacked per-tensor norms: for the default $p = 2$, $n = \sqrt{\sum_i \lVert g_i \rVert^{2}}$ over the group's tensors.
2. **The coefficient.** $c = \min\left(1, \theta / (n + 10^{-6})\right)$, computed on the device as `torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)`.
3. **The rescale.** `torch._foreach_mul_(grads, c)`: every gradient is multiplied in place, also when $c = 1$. The source explains why: the multiplication "avoids a `if clip_coef < 1:` conditional which can require a CPU <=> device synchronization".
4. **The return value** is $n$, the norm *before* the rescale. `error_if_nonfinite` defaults to `False`, so a non-finite norm is returned, not raised.

`clip_grads_per_group` then reads each group's norm to the host (`float(gn)`, one wait per group, file 1 §1.7) and returns their root sum of squares as `grad_norm`, the number the log prints as `grad=` and the watchdog and spike capture test. It is the norm of the whole gradient before clipping, except that for E and P it counts the clip-then-sum totals of §3.3.

## 3.3 E and P: clip each micro-batch, then sum

Every other group's micro-batch gradients are summed by the backward passes and clipped once. E and P are clipped inside the loop (`CLIP_THEN_SUM_GROUPS = {'E', 'P'}` when the output matrix is untied, threshold `CLIP_THEN_SUM_THRESHOLD = 0.3`):

```python
for _acc in range(GRAD_ACCUM):
    # ... forward, (loss / GRAD_ACCUM).backward() ...
    for _gparams in _CLIP_THEN_SUM_PARAMS.values():           # [E.weight], [P]
        nn.utils.clip_grad_norm_(_gparams, CLIP_THEN_SUM_THRESHOLD)
        for _p in _gparams:
            _contrib = _p.grad.detach().clone()
            _cts_running[id(_p)] = _cts_running.get(id(_p), 0) + _contrib
            _p.grad.zero_()
# after the loop
for _gparams in _CLIP_THEN_SUM_PARAMS.values():
    for _p in _gparams:
        _p.grad = _cts_running[id(_p)]                        # the clipped sum replaces .grad
```

(condensed from Cell 6). Right after a micro-batch's backward pass, `.grad` of E and P holds that micro-batch's contribution alone, because the previous one was moved out and zeroed. With $g_1, g_2$ the two micro-batches' gradients of a group (each already divided by 2, §2.4) and $c(n, \theta)$ the coefficient of §3.2, the two orders give

$$
\hat{g}_{\mathrm{sum, clip}} = c\left( \lVert g_1 + g_2 \rVert, 1 \right) (g_1 + g_2), \qquad \hat{g}_{\mathrm{clip, sum}} = c\left( \lVert g_1 \rVert, 0.3 \right) g_1 + c\left( \lVert g_2 \rVert, 0.3 \right) g_2 .
$$

The clipped sum is spliced back into `.grad`, and the per-group clip of §3.2 then applies to it too, at 1.0; since each term is at most 0.3 long, the sum is at most 0.6 and that second clip never binds.

![Sum, then clip against clip, then sum, on two made-up two-dimensional micro-batch gradients, one an outlier](../../figures/layer_step_micro_batching/ls_clip_geometry.png)

**Why.** In the sum, one outlier micro-batch sets the direction: in the figure the outlier points at 80 degrees, the ordinary micro-batch at 24, and the clipped sum at 74. Clipping each micro-batch first bounds every micro-batch's say in the update to the same length, and the result points between the two (58 degrees). The order was changed after replays of two gradient spikes of an earlier CfC run (steps 52,940 and 55,919), in which the accumulated gradients of E and P had norms near 260, one or a few of the four micro-batches dominated them, and the two orders disagreed in direction by about 46 degrees at the threshold of 1.0 ([Near_Trigger_Replays_and_the_Clip_Ablation.md](../../training_instabilities/Near_Trigger_Replays_and_the_Clip_Ablation.md), §45.3 to §45.4; first production use in [Session_Loss_clip_then_sum_and_Replay_Fidelity.md](../../training_instabilities/Session_Loss_clip_then_sum_and_Replay_Fidelity.md), §47).

**In PyTorch.** E is an `nn.Embedding` with `sparse=False`, so its gradient is a dense $50{,}257 \times 384$ float32 tensor, 77 MB, of which only the rows of the tokens in the micro-batch are nonzero. The clip-then-sum clones it once per micro-batch and zeroes `.grad` in place, two passes over 77 MB per micro-batch; P's gradient is $1{,}024 \times 384$, 1.6 MB. The clone, not the original, goes into the running total, so the in-place `zero_()` and the next backward pass's in-place accumulation into `.grad` (§2.4) cannot touch it.

## 3.4 What SR2-NP-L8's gradients were

**At the final checkpoint** (`debug/layer_step_anatomy.py`, mode `accum`: the SR2-NP-L8 best checkpoint, two micro-batches of two validation windows, the training loss, gradients accumulated as in Cell 6):

- **E and P are not clipped.** Each micro-batch's own gradient has norm 0.125 and 0.129 (E), 0.119 and 0.124 (P), under the 0.3 threshold, so both orders give the same result, a norm of 0.180 (E) and 0.172 (P).
- **One group is clipped: `depth_code`.** Its gradient norm is 0.315 against its threshold of 0.25, so it is scaled by 0.79. `V_theta` (0.666), `lm_head` (0.404) and `xi_module` (0.312) are under 1.0.
- **The register parameters' gradients are tiny**: $2.3 \times 10^{-5}$ for the creation gate, $10^{-10}$ for the destruction gates. They come from the repulsion term alone ([file 5](05_The_Stack_Walk.md), §5.5).

![Left, each clip group's gradient norm at the final checkpoint against its threshold; right, the summed pre-clip norm along SR2-NP-L8's run](../../figures/layer_step_micro_batching/ls_group_norms.png)

Two micro-batches of two windows are noisier than training's two of 16, so these norms are larger than training's at the same weights; they show the groups' relative sizes and which thresholds are near, not the training values.

**Along the run** (`training_log.jsonl`, every 50 steps): the summed pre-clip norm has median 0.35 and never exceeded 0.97, so no step came near the spike-capture threshold of 100 or the watchdog's 50. The log line names the group with the largest norm: `V_theta` in 403 of the 660 lines, `depth_code` in 204, `lm_head` in 41, E in 10, `xi_module` in 2. Rounded to one decimal, `depth_code`'s printed norm was 0.3 or 0.4 in 47 of its 204 lines, at or above its threshold of 0.25: of all groups, the layer codes are the one whose clip binds in training.
