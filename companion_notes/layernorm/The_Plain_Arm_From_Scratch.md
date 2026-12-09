# The Plain Arm: SR2-NP-L8 With the Projection at Layer 0 Only, Trained From Scratch

**Status (2026-12-09).** Planned as the next GPU run, before the remaining 2B experiments. Code and CPU checks done (§3); calls LP1 to LP5 proposed, not yet confirmed (§5).

## Contents

1. [What the arm asks](#1-what-the-arm-asks)
2. [The configuration](#2-the-configuration)
3. [The code and its checks](#3-the-code-and-its-checks)
4. [The readings](#4-the-readings)
5. [Calls](#5-calls)
6. [What follows](#6-what-follows)
7. [Cost](#7-cost)

## 1. What the arm asks

SR2 ends every layer step with a LayerNorm projection of the state $h$ onto the centred sphere of radius $\sqrt{d}$; the velocity is not projected ([README.md](README.md)). The fine-tunes of this folder remove the projection from a model trained with it. Their weights were fitted on the sphere, so they measure the cost of taking the projection away from a model that relied on it. They do not tell whether a model trained without it from the start needs it.

This arm trains SR2-NP-L8 from scratch with the projection after layer 0's step only. The projection at layer 0 stays because it normalises the embedding: removing it there alone costs 1.6 nats on the trained model, against at most 0.13 for any single later layer. Layers 1 to 7 move off the sphere. A LayerNorm before the read-out head gives the head the same normalised input it has in SR2-NP-L8. The friction stays fixed at $\gamma = 0.1$, as in SR2-NP-L8. Nothing replaces the projection at layers 1 to 7: the arm shows the side effects of its absence in training, at the cost of one 0.53B run. If the state's norm drifts, the confinement arm follows (§6).

## 2. The configuration

SR2-NP-L8's Cell 0 with two lines changed:

```python
LN_AFTER_STEP_LAYERS      = (0,)
LN_READOUT                = True
```

- **Everything else is SR2-NP-L8's.** That includes the seed, the 32,500 steps (0.53B tokens), the WSD schedule at peak $1.2 \times 10^{-3}$, batch $16 \times 2$ of 512 tokens, $\gamma = 0.1$, and the float64 low-rank mode solve.
- **Paired evaluations.** The training and evaluation batches come from the same generator in the same order. Every evaluation therefore pairs with SR2-NP-L8's at the same step.
- **Tag and folder.** The tag gains the parts `ln0` and `ro`, so the run writes to its own folder.
- **Arm label.** SR2-NP-L8-LN0.

## 3. The code and its checks

**The model switch.** `cfg.ln_after_step_layers` (`parf/model_parf.py`) lists the layers whose step ends with the projection; `None`, the default, means every layer. The helper `_projects_after_step(layer_idx)` replaces the test of `cfg.ln_after_step` at the six places a layer step projects (`model_parf.py`, `model_parf_sparse.py`, `model_parf_multixi.py` three times, `model_fock_parf_multixi.py`). `cfg.ln_readout` applies the same LayerNorm, without gain or bias, to the final state inside `compute_logits`, so every caller that turns states into logits gets it. Neither adds a parameter.

**The notebook.**

- **Cell 0.** Adds the two options. Its asserts refuse three combinations:
  - a list with every layer, which is the default and should be written `None`;
  - a last layer left unprojected without `LN_READOUT`;
  - a combination with variable steps, targeted substeps, the first-order arms or the reverse channel.
- **Cell 5.** Passes both options into the config. It refuses a kernel whose imported model predates the switch.
- **Cell 6.** When either option is set, it logs per-layer state norms after every evaluation, on its own fixed batch (one line `>>> LN norms`). The line gives the median and the 90th percentile over tokens of $\lVert h - \bar{h} \rVert / \sqrt{d}$ at the end of each layer step, where $\bar{h}$ is the mean of $h$'s coordinates. It ends with the running count of eigensolve retries.
- **`debug/copy_split.py`.** Maps the tag parts back to the options, so the CPU readings rebuild the arm from its folder.

**The eigensolve retry.** A fine-tune without the projection raised in the low-rank modes' eigensolve ([The_Eigensolve_Off_the_Sphere.md](The_Eigensolve_Off_the_Sphere.md)). `cfc_baoab._gram_svd_desc` now retries a batched SVD that raises, first on the same matrices divided by their largest diagonal entry, then by the symmetric eigensolve. A batch the SVD solves keeps its bits.

**CPU checks on SR2-NP-L8's best checkpoint.**

| check | script | result |
| --- | --- | --- |
| the retry on the saved failing input: the as-coded SVD raises, the retry returns, the operator $U \operatorname{diag}(S^{2}) U^{\top}$ against $G G^{\top}$ formed in float64 | `debug/gram_fallback_check.py` | raised, solved by the first retry; relative error at most $1.8 \times 10^{-7}$, median $5.6 \times 10^{-8}$ |
| the retry where the SVD converges: logits on 4 windows and the gradient of one window, against the solve without the retry | same | bit-identical; no retry |
| defaults against HEAD: Cell 6's training loss, logits and the 51 gradients, through the seven methods the switch touches as they are at HEAD | `debug/projection_layers_check.py` (1) | bit-identical |
| every layer listed | same (2) | bit-identical to the default |
| `ln_readout` on a fully projected stack | same (3) | logits within $3.3 \times 10^{-6}$ relative, loss $5 \times 10^{-7}$ nats |
| the arm's configuration in eval mode, against the earlier patched ablation (projection removed at layers 1 to 7 by patching, LayerNorm before the head by hand; 8 windows) | same (4) | 5.881929874420166 nats, bit-equal |
| the arm's configuration in training mode | same (5) | loss and gradients finite; the same parameters receive gradients |
| layer checkpointing on against off, the arm's configuration | same (6) | gradients bit-identical |
| from scratch: the notebook's own Cells 0 to 5b build the arm, 30 steps at the peak learning rate, against the projected control from the same initial weights and batches; Cell 6's norm probe run once | `debug/projection_layers_smoke.py` | (running) |

## 4. The readings

During the run, from Cell 6's log:

- the validation perplexity, paired with SR2-NP-L8's at every evaluation;
- the `LN norms` line: the state norm at each layer along training, and the retry count;
- the SCAF leak audits.

After the run, on the CPU, on the best checkpoint:

1. **Settled perplexity**, the mean of the last three evaluations, against SR2-NP-L8's 49.27; the paired mean log ratio over the evaluations of the decay phase.
2. **The conservativity test** at all eight layers ([Causality_and_Conservativity_Checks.md](../depth_ladder/Causality_and_Conservativity_Checks.md#n-conservativity-test)). The forces are gradients whether or not the state is projected, so this is a check, not a call.
3. **The whole stack's per-layer flow** at $k = 2, 4, 8$ substeps per layer with the wells live (FLOW-R, `refinement_flow_confirmation.py ... factors=1,2,4,8 walks=flow`), against SR2-NP-L8's $P_4 = 0.20$ nats. In SR2-NP-L8 the projection ends every layer's step, so a flow through it is continuous only within a layer. In this arm the walk from layer 1 to layer 7 is a flow without interruption.
4. **The radial velocity and the norm per layer**, with `debug/no_layernorm_check.py`'s records, set against the trained SR2-NP-L8's.

## 5. Calls

**Proposed 2026-12-09, not yet confirmed.**

| call | prediction | probability |
| --- | --- | ---: |
| LP1 | the run completes its 32,500 steps without a step skipped for a non-finite loss or gradient | 75% |
| LP2 | from step 2,500 on, at every evaluation, the median state norm at every layer lies between 0.5 and 2 times $\sqrt{d}$ (Cell 6's `LN norms`) | 75% |
| LP3 | settled perplexity at most 3% above SR2-NP-L8's, so at most 50.75 | 45% |
| LP4 | settled perplexity below SR2-NP-L8's 49.27 | 20% |
| LP5 | the whole stack's per-layer flow at 4 substeps per layer is at most half SR2-NP-L8's, $P_4 \le 0.10$ nats | 45% |

## 6. What follows

- **LP1 and LP3 hit.** At 0.53B the projection at layers 1 to 7 is not needed for the perplexity. The book's design section can say where it is needed: at layer 0, as the embedding's normaliser. The question then moves to 2B, and the confinement arm becomes optional.
- **LP2 hits and LP3 misses.** The radius stays bounded, yet the model is worse. The projection then buys more than a bounded radius, and the confinement arm (the projection at layer 0 and the potential $m \phi_c$ at layers 1 to 7) tests whether a soft radius recovers it.
- **LP2 misses.** The norm drifts, which is the side effect the confinement potential is designed against; the confinement arm follows.
- **LP5** stands apart from the perplexity: it tells whether removing the projection makes the layers' walk closer to a flow, the property the 2B plan measures as flow retention.

## 7. Cost

SR2-NP-L8 ran at 2.42 s per step on an 80 GB A100 without layer checkpointing, evaluations included, so 32,500 steps take about 22 hours: one Colab session. The arm adds only one forward of $4 \times 512$ tokens per evaluation. On a 40 GB card with layer checkpointing (3.58 s per step) it takes about 32 hours, two sessions.
