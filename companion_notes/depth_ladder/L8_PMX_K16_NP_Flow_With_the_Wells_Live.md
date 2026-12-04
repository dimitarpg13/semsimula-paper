# L8-PMX-K16-NP: the Per-Layer Flow with the Wells Live

**Status 2026-12-04: read.** The [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) of [L8-PMX-K16-NP](L8_PMX_K16_NP_Wells_at_Depth.md) with the wells' quadratic and occupation re-taken at every substep (`wells=live`, the definition for models with exact wells since 2026-12-02), read four ways: on [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches (test 1), on fresh batches ([FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md)), with only some layers on their flow (test 2), and on the checkpoints at steps 1,500, 3,000, 5,000 and 25,500 (test 3). Each is set against the same reading on SR2-NP-L8, the same model without wells. No calls were registered for these tests. Where the two explanations of the failed reading came from: [L8_PMX_K16_NP_Standard_Cells.md](L8_PMX_K16_NP_Standard_Cells.md), §3.1. The definition: [The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §3.7.

**In brief.**
- **The flow converges on both batch sets.** At eight substeps per layer the stack of per-layer flows lies 0.424 nats from the trained model on Cell 6b-7's batches and 0.400 on fresh ones. The changes from four to six and from six to eight substeps are at most 0.003 nats on both. With the wells frozen the same model failed on both, at 0.819 and 0.792 (§4.1).
- **Layer 0 costs the most, then layers 7, 5 and 4.** Alone on its flow, layer 0 costs 0.169 nats (SR2-NP-L8: 0.131), and layers 1 to 7 together cost 0.175 (SR2-NP-L8: 0.061). Of layers 1 to 7, layer 7 costs the most (0.035), then 5 and 4; layers 1 and 6 cost little. The second explanation had put most of the cost at layers 7, 1 and 6, where the wells' force exceeds the bank's; that holds for layer 7 only (§4.2).
- **With the wells the parts do not add.** The penalties of layer 0, layers 1 to 4 and layers 5 to 7 sum to 0.71 of the penalty with every layer on its flow; for SR2-NP-L8 they sum to 0.98. The cross terms are 0.12 nats, about a third of what this model adds over SR2-NP-L8 (§4.2, §5.1).
- **Early in training it is nearer its flow than SR2-NP-L8.** At steps 1,500, 3,000 and 5,000 it reads 0.0005, 0.0013 and 0.0064 nats, 7, 8 and 4 times less than SR2-NP-L8's 0.0035, 0.010 and 0.027, although the wells already act strongly then. From step 5,000 to the end its penalty grows 67-fold, SR2-NP-L8's 7.3-fold, and four fifths of that growth is in place by step 25,500 (§4.3).
- **The [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) orders both models.** The kick share is the part of each trained step carried by the force that the exact quadratic leaves out. Up to step 25,500, the whole-stack penalty follows the mean kick share over the layers along nearly the same steep curve in both models (log-log slope about 1.7 below a mean share of 0.1, 3.6 to 4.0 above). This model sits a little below SR2-NP-L8's curve: 0.65 times it at the one checkpoint inside SR2-NP-L8's range of kick shares. Within each model the layers rank by their kick shares (Spearman 0.93 and 0.86, layers 1 to 7). This model's mean kick share starts at half SR2-NP-L8's and ends 1.3 times it (0.29 against 0.23). From step 25,500 to the end it does not change while the penalty still grows by a quarter, so the last stretch of growth comes from something the mean kick share does not measure (§4.4).
- **What it means.** The half of the distance that the live definition did not remove belongs to the trained model (the second explanation of the cells note), and its form is a step that carries more of its motion in the kick by the end of training, not wells that a flow cannot follow. A definition term that grows only late in training is not excluded (§5, §7).

## Contents

- [1. The question](#1-the-question)
- [2. Definitions](#2-definitions)
- [3. The runs](#3-the-runs)
- [4. Results](#4-results)
- [5. Analysis](#5-analysis)
- [6. What it informs](#6-what-it-informs)
- [7. Limits](#7-limits)
- [8. Files and how to rerun](#8-files-and-how-to-rerun)

## 1. The question

[FLOW-C](The_Per_Layer_Flow_Test.md) and [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md) read L8-PMX-K16-NP's stack of [per-layer flows](The_Per_Layer_Flow_Test.md#n-per-layer-flow) 0.82 and 0.79 nats from the trained model, approaching that limit at first order and failing the [convergence criterion](The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion) on both batch sets. The cells note offered two explanations ([L8_PMX_K16_NP_Standard_Cells.md](L8_PMX_K16_NP_Standard_Cells.md), §3.1):

1. **The flow's definition.** The wells' occupation was frozen at the first substep's midpoint, a point that moves with the number of substeps $k$, so the equation the flow integrates changed with $k$ by a term of order $1/k$.
2. **The trained model.** Training with the wells gave steps that a flow sampled within each layer follows poorly.

Test 1 took the wells live and removed the first-order approach and half the distance: 0.424 nats against SR2-NP-L8's 0.200. This note asks where the other half sits, by batch set, by layer and over training.

## 2. Definitions

- **Layer step.** L8-PMX-K16-NP has $L = 8$ layers. Layer $\ell$ maps its input state $h^{(\ell)}$ to $h^{(\ell+1)}$ by one step of time $\Delta t = 1$ of a damped second-order integrator, then a LayerNorm. Within the step the force is split. $V_{\theta}$'s low-rank quadratic and the wells' quadratic, linearised at the step's start, are integrated exactly together with the damping. The rest of the force, the **kick**, is applied once at the step's midpoint ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §2.2).
- **The wells.** Sixteen Poisson-mode wells. All layers share their centres and widths, and each layer has its own depths. Each well is weighted at every token by its occupation $\varphi$, the strict-past Poisson mean (`poisson_mode_occupation` in `parf/model_parf_multixi.py`). The wells are integrated exactly through their quadratic (the `pmx16` tag).
- **[Per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) at $k$ substeps.** Layer $\ell$'s step cut into $k$ substeps of $\Delta t / k$ with the layer's own parameters, one LayerNorm at the end of the layer. The context $\xi$ and $V_{\theta}$'s quadratic are frozen at the layer's entry state for every $k$. **With the wells live** the wells' quadratic and $\varphi$ are re-taken at the start of every substep, so the equation integrated is the same for every $k$ and at $k = 1$ the flow is the trained model (`wells=live`, [The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §3.7).
- **Whole-stack penalty.** With $\bar{\ell}(N)$ the mean next-token loss in nats of the stack in which every layer is on its per-layer flow at $k = N / L$ substeps,

$$P_{k} = \bar{\ell}(kL) - \bar{\ell}(L).$$

- **Convergence criterion** ([FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md)): $\lvert P_{6} - P_{4} \rvert \le 0.02$ and $\lvert P_{8} - P_{6} \rvert \le 0.01$ nats. If $P_{k} = P_{\infty} - c k^{-p}$, the ratio $(P_{8} - P_{6}) / (P_{6} - P_{4})$ is 0.50 for $p = 1$ and 0.35 for $p = 2$.
- **Penalty of a set of layers.** For a set $S$ of layers, $P(S)$ is the loss with the layers of $S$ on their per-layer flow at $k = 8$ and every other layer as trained, minus the trained loss (`flowlayers=`, [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.5). $P$ of every layer is $P_{8}$.
- **Cross term.** For two disjoint sets $A$ and $B$,

$$X(A, B) = P(A \cup B) - P(A) - P(B).$$

  It is 0 when the two sets' departures add.
- **Kick share.** For one layer on the first batch at the trained $N = L$: the step is replayed from its captured input as is and with the kick set to zero, and the [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) is the median over tokens of $\lVert h_{\mathrm{nk}} - h_{\mathrm{out}} \rVert / \lVert h_{\mathrm{out}} - h_{\mathrm{in}} \rVert$ ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §2.4). The mean kick share is its mean over the eight layers.
- **Checkpoints.** L8-PMX-K16-NP: the best checkpoints at steps 1,500, 3,000 and 5,000, and the run's best (step 31,000, in the decay). SR2-NP-L8: the best checkpoints at 1,500, 3,000 and 5,000, the periodic one at 22,500 and the run's best at 31,000. Both runs share the schedule: warm-up to step 1,625, the peak rate to 21,125, then a cosine decay to 32,500.

## 3. The runs

**Inputs.** [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s 12 batches of 4 sequences of 512 tokens (seed 20260920) for tests 1 to 3; the 12 fresh batches of [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md) (seed 20261009) for the fourth reading. SR2-NP-L8's readings are the ones on file, on Cell 6b-7's batches ([Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md), [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.5); it has no FLOW-R reading.

**What each run computes,** with `refinement_flow_confirmation.py` (in `notebooks/conservative_arch/scaleup/debug/`), every run with `wells=live detach micro=1 threads=6`:

| run | checkpoint | batches | arguments | reads |
| --- | --- | --- | --- | --- |
| test 1 | best | Cell 6b-7's | `walks=flow` | whole-stack penalty at 1.5, 2, 3, 4, 6, 8 substeps per layer |
| FLOW-R | best | fresh | `seed=20261009 walks=flow` | the same |
| test 2 | best | Cell 6b-7's | `walks=none sub=8 flowlayers=0/1-4/5-7/1-7/1/2/3/4/5/6/7` | penalty of eleven sets of layers at 8 substeps |
| test 3 | steps 1,500, 3,000, 5,000 | Cell 6b-7's | `factors=1,2,4,6,8 walks=flow` | whole-stack penalty at 2, 4, 6, 8 substeps per layer |

Each run also reads the [kick shares](The_Per_Layer_Flow_Test.md#n-kick-share). `detach` cuts each step's graph from the steps before; the values are unchanged (checked bit for bit) and the memory no longer grows with the number of steps.

**Checks.** Every run passed every check; each comparison of logits or states differs by exactly 0:

- the trained model reproduces Cell 6b-7's forward at $N = 8$ and $N = 9$;
- the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) at $N = 8$ is the trained model;
- the flow with `detach` equals the flow without it at $N = 16$;
- one wells' quadratic per substep (32 at $N = 32$);
- the flow at $N = 32$ equals the model's own `substeps_per_layer = 4`, run with a flow context that keeps neither the wells' quadratic nor $\varphi$;
- each layer's replay with the normal clamp matches its captured output.

Test 2 adds three checks:

- no layer on its flow reproduces the trained model;
- every layer on its flow reproduces the flow at $N = 64$;
- across a boundary where the step length changes, the velocity decoded on the two sides agrees to a relative $2.3 \times 10^{-7}$ or better.

In test 2 no batched solve fell back to the per-matrix solver, and no other output reports a fallback.

**What was fixed before the numbers.** The four readings, their checkpoints and the comparison with SR2-NP-L8's readings were set on 2026-12-02, before any of them ran (cells note, §3.1). Test 2 was to say which layers carry the 0.42 nats, and the second explanation was expected to put most of it at layers 7, 1 and 6. Test 3 was to say whether the distance starts like SR2-NP-L8's and grows apart with training. No thresholds or probabilities were registered. The kick-share comparison of §4.4 and the decomposition of §5.1 were made after the numbers were seen.

**Cost.** On machine A, one at a time, under a guard that reads the process's memory every 5 seconds: test 2 took 2.3 hours at a peak of 11.5 GB; each checkpoint of test 3 took 1.6 hours at 11.0 to 11.1 GB; FLOW-R took 2.0 hours at 12.5 GB; test 1 took 2.0 hours at 13.4 GB.

## 4. Results

### 4.1 Both batch sets

Whole-stack penalty in nats, best checkpoint:

| substeps per layer | 1.5 | 2 | 3 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches, wells live | 0.890 | 0.616 | 0.401 | 0.420 | 0.423 | 0.424 |
| fresh batches, wells live | 0.859 | 0.598 | 0.376 | 0.397 | 0.399 | 0.400 |
| Cell 6b-7's batches, wells frozen | 0.898 | 0.857 | 0.706 | 0.771 | 0.803 | 0.819 |
| fresh batches, wells frozen | 0.865 | 0.835 | 0.677 | 0.743 | 0.776 | 0.792 |

The trained model reads perplexity 46.90 on Cell 6b-7's batches and 46.11 on the fresh ones.

- **The criterion holds on both batch sets with the wells live.** The changes from four to six and from six to eight substeps are 0.0029 and 0.0013 nats on Cell 6b-7's batches and 0.0025 and 0.0013 on the fresh ones. With the wells frozen they were 0.032 and 0.016 on both.
- **The level moves with the batches by 0.024 nats,** as SR2's does (0.025) and as this model's frozen reading did (0.027).
- **The small first-order term is on both sets.** The ratio of the two changes is 0.46 and 0.50; the coefficient $c$ of $P_{\infty} - c/k$ is 0.032 and 0.031, against 0.38 with the wells frozen. The limits are near 0.43 and 0.40 nats.
- **The dip at three substeps stays on both sets** (0.019 and 0.021 nats below the reading at four).

### 4.2 By layer

Penalty of a set of layers at eight substeps, best checkpoints, [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches, in nats:

| layers on their flow | L8-PMX-K16-NP, wells live | SR2-NP-L8 |
| --- | ---: | ---: |
| every layer | 0.424 | 0.200 |
| layer 0 | 0.169 | 0.131 |
| layers 1 to 4 | 0.039 | 0.0097 |
| layers 5 to 7 | 0.094 | 0.055 |
| layers 1 to 7 | 0.175 | 0.061 |
| layer 1 | 0.0024 | 0.0004 |
| layer 2 | 0.0048 | 0.0016 |
| layer 3 | 0.0089 | 0.0040 |
| layer 4 | 0.0167 | 0.0045 |
| layer 5 | 0.0255 | 0.0304 |
| layer 6 | 0.0071 | 0.0384 |
| layer 7 | 0.0351 | 0.0051 |

How the parts combine, as fractions:

| ratio | L8-PMX-K16-NP, wells live | SR2-NP-L8 |
| --- | ---: | ---: |
| layer 0, layers 1 to 4 and layers 5 to 7 summed, over every layer | 0.71 | 0.98 |
| layer 0 plus layers 1 to 7, over every layer | 0.81 | 0.96 |
| layers 1 to 4, over the sum of their single penalties | 1.19 | 0.93 |
| layers 5 to 7, over the sum of their single penalties | 1.39 | 0.74 |
| layers 1 to 7, over layers 1 to 4 plus layers 5 to 7 | 1.31 | 0.94 |

![Left, the penalty with one layer on its flow and the others as trained, both models; right, the same penalty against the kick share of that layer's trained step, layer 0 as a square](../figures/l8pmx_flow_live/fl_by_layer.png)

![The penalties of layer 0, layers 1 to 4 and layers 5 to 7 stacked, next to the penalty with every layer on its flow, for both models](../figures/l8pmx_flow_live/fl_groups.png)

- **Layer 0 is the largest single part in both models,** 0.169 against 0.131 nats. It is the entry step, from the embedding to the sphere ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.5).
- **Layers 1 to 4 cost four times as much as without wells,** 0.039 against 0.0097 nats, and each of them 2 to 6 times its counterpart, although the steps are shorter: layers 1 to 5 move the state by 7.5% to 10.6% of its length, against 11% to 26% without wells (cells note §2).
- **The top layers trade places.** Without wells, layers 5 and 6 carry the top group and layer 7 costs little. With the wells, layers 7 and 5 carry it and layer 6 costs a fifth of its counterpart.
- **The prediction of the second explanation holds for layer 7 only.** Most of the 0.42 nats was expected at layers 7, 1 and 6, where the wells' force exceeds the bank's. Layer 7 is the largest of layers 1 to 7 (0.035). Layer 1 is the smallest (0.0024), and layer 6 the third smallest (0.0071). The size of the wells' force at a layer does not tell its penalty, and neither does the wells' share of its step (cells note §4: 0.30 at layer 1, 0.73 at layer 7).
- **The parts reinforce.** Without wells, groups of layers add to within 4% and inside the top group the departures partly cancel. With the wells, every combination costs more than its parts: the three groups cover 0.71 of the whole, layers 5 to 7 together cost 1.39 times their single penalties, and layers 1 to 7 together cost 1.31 times their two groups.

### 4.3 Along training

Whole-stack penalty in nats, [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches, with the trained perplexity on the same batches:

| step | perplexity, L8-PMX-K16-NP | 2 substeps per layer | 4 | 6 | 8 | perplexity, SR2-NP-L8 | SR2-NP-L8 at 8 | SR2-NP-L8 over L8-PMX-K16-NP at 8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,500 | 196.66 | 0.0004 | 0.0005 | 0.0005 | 0.0005 | 207.58 | 0.0035 | 7.0 |
| 3,000 | 125.96 | 0.0010 | 0.0012 | 0.0013 | 0.0013 | 128.11 | 0.0103 | 7.9 |
| 5,000 | 95.65 | 0.0048 | 0.0060 | 0.0062 | 0.0064 | 94.90 | 0.0273 | 4.3 |
| 22,500 | | | | | | | 0.123 | |
| 25,500 | 52.40 | 0.511 | 0.340 | 0.342 | 0.343 | | | |
| 31,000 | 46.90 | 0.616 | 0.420 | 0.423 | 0.424 | 47.81 | 0.200 | 0.47 |

![Left, the whole-stack penalty at eight substeps per layer against the training step for both models, log scale, with the frozen reading of L8-PMX-K16-NP's best checkpoint hollow; right, the same penalties against the mean kick share over the eight layers, labelled by step](../figures/l8pmx_flow_live/fl_along_training.png)

- **The flow converges at every checkpoint,** with changes of at most 0.0004 nats from four to eight substeps per layer up to step 5,000, and 0.0021 and 0.0008 at step 25,500.
- **Up to step 5,000 the wells model is the nearer to its flow,** by a factor of 4 to 8, at about the same perplexity. The wells act strongly over this stretch: at step 1,500 they lower the perplexity by 5.8% against SR2-NP-L8, and their force is 4.2 to 5.9 times the conservative force at layers 1 to 6 ([Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md)).
- **The whole excess forms after step 5,000.** From step 5,000 to 31,000 the penalty grows 67-fold here and 7.3-fold for SR2-NP-L8. At step 25,500, in the learning-rate decay, it is already 0.343, four fifths of the final 0.424; the last 5,500 steps add 0.081 nats. SR2-NP-L8 at step 22,500 had reached 0.123 of its final 0.200.

### 4.4 The kick share

Mean [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) over the eight layers, at the same checkpoints:

| step | L8-PMX-K16-NP | SR2-NP-L8 |
| ---: | ---: | ---: |
| 1,500 | 0.020 | 0.041 |
| 3,000 | 0.032 | 0.094 |
| 5,000 | 0.091 | 0.140 |
| 22,500 | | 0.205 |
| 25,500 | 0.294 | |
| 31,000 | 0.293 | 0.229 |

Per layer at step 25,500, layers 0 to 7: 0.22, 0.20, 0.28, 0.32, 0.39, 0.34, 0.20, 0.42 here. Per layer at the best checkpoints: 0.21, 0.21, 0.26, 0.33, 0.38, 0.33, 0.21, 0.41 here, and 0.24, 0.14, 0.15, 0.23, 0.21, 0.25, 0.30, 0.31 for SR2-NP-L8.

- **The penalty follows the mean kick share in both models.** The log-log slope of the penalty against the mean kick share is 1.69 from step 1,500 to 5,000 and 3.58 from 5,000 to 31,000 here, and 1.66 and 4.05 for SR2-NP-L8. SR2-NP-L8's mean kick shares span 0.041 to 0.229, and only this model's step 5,000 (0.091) falls inside that range. There, at the same mean kick share, its penalty is 0.65 times SR2-NP-L8's (interpolated on SR2-NP-L8's curve). At steps 1,500, 3,000 and 31,000 the shares lie outside the range, and SR2-NP-L8's curve extended at its end slopes gives 0.35, 0.51 and 0.72.
- **The last stretch departs from the curve.** From step 25,500 to 31,000 this model's mean kick share stays at 0.29 (0.294, then 0.293), and every layer's within 0.02, while the penalty grows from 0.343 to 0.424. Over that stretch the penalty grows by a quarter at a fixed kick share, so the kick share alone does not account for it. In the leading-order account a step's distance from its flow is its kick share times a sixth of the remainder's relative change over the step; with the kick share fixed, the second factor, or a term of the definition, has to grow (§5.2).
- **The wells model starts with half the kick share and ends with more.** Its kick share stays below SR2-NP-L8's at every early checkpoint and ends 1.3 times it, as its penalty goes from 7 times less to 2.1 times more.
- **Within a model the layers rank by kick share.** Over layers 1 to 7 at the best checkpoint, the Spearman correlation between a layer's kick share and its penalty alone is 0.93 here and 0.86 for SR2-NP-L8. In both models layer 0 costs more than its kick share alone would place it.

## 5. Analysis

### 5.1 Where the excess over SR2-NP-L8 sits

With $Z = \lbrace 0 \rbrace$ and $U = \lbrace 1, \dots, 7 \rbrace$, the penalty of every layer splits exactly as

$$P_{8} = P(Z) + P(U) + X(Z, U),$$

$$P(U) = P(\lbrace 1, \dots, 4 \rbrace) + P(\lbrace 5, 6, 7 \rbrace) + X(\lbrace 1, \dots, 4 \rbrace, \lbrace 5, 6, 7 \rbrace).$$

In nats:

| part | L8-PMX-K16-NP, wells live | SR2-NP-L8 | difference | share of the difference |
| --- | ---: | ---: | ---: | ---: |
| layer 0 alone | 0.169 | 0.131 | 0.038 | 17% |
| layers 1 to 7 together | 0.175 | 0.061 | 0.114 | 51% |
| cross term of layer 0 with layers 1 to 7 | 0.081 | 0.009 | 0.072 | 32% |
| every layer | 0.424 | 0.200 | 0.224 | 100% |

Inside layers 1 to 7 the cross term of the two groups is 0.042 nats here and -0.004 for SR2-NP-L8. So of the 0.224 nats this model adds, about half is layers 1 to 7 on their own and a third is the interaction of their departures with layer 0's.

**What a cross term is.** Write $\delta_{S}$ for the change in the logits when the layers of $S$ go on their flow. To second order in the departure the loss changes by $P(S) \approx g^{\top} \delta_{S} + \tfrac{1}{2} \delta_{S}^{\top} H \delta_{S}$, with $g$ and $H$ the gradient and curvature of the loss in the logits. If the departures of disjoint sets add in the logits, $\delta_{A \cup B} = \delta_{A} + \delta_{B}$, the linear part adds and

$$X(A, B) \approx \delta_{A}^{\top} H \delta_{B}.$$

A positive cross term says the two sets move the logits in directions the loss counts together. Departures that propagate through the later layers and grow there do the same. SR2-NP-L8's departures add to first order, as the account of [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.2 assumes. This model's do not. The split does not separate curvature from propagation.

### 5.2 The two explanations

The live definition removed the $1/k$ term of the first explanation and halved the distance (§4.1). Three readings place the other half in the trained model:

- **At the same definition, early checkpoints with strong wells are nearer their flow than SR2-NP-L8** (§4.3). A term of the definition that comes with the wells' presence would show there; none does.
- **The excess grows with the [kick share](The_Per_Layer_Flow_Test.md#n-kick-share),** a property of the trained step, up to step 25,500. Read against the kick share, this model is not further from its flow than SR2-NP-L8; it is further because its steps carry more of their motion in the kick by the end (§4.4). The leading-order account says the same: a layer step's distance from its flow is its kick share times a sixth of the remainder's relative change over the step ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §3.3; [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.1).
- **The layers that cost most have the largest kick shares.** Of layers 1 to 7 the costliest are 7, 5 and 4, with kick shares 0.41, 0.33 and 0.38, the three largest with layer 3's 0.33. The layers where the wells' force is largest are not the costliest (§4.2).

Early in training the wells are broad and act on every token nearly as one tilt along the sphere ([Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md), §3.6). Their quadratic then captures most of their force, which may be why the kick share starts low. Why it grows past SR2-NP-L8's later is not read here.

What the readings do not exclude: a term of the definition that grows only as training changes the wells, for example as they become token-dependent at the top layers (coherence 0.73 at layer 7 at step 25,500). The last stretch of training makes this more pressing, not less: from step 25,500 to 31,000 the penalty grows by 0.081 nats at an unchanged kick share (§4.4). The small first-order term of §4.1 ($c$ about 0.03 on both batch sets) is also still unexplained.

## 6. What it informs

- **The live definition stands for models with exact wells.** It converges on both batch sets and on every checkpoint read. Read with it, no two-layer model with exact wells converges, PMX-K16 included, which converged with the wells frozen ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md), §6.1), and PM1 lies further from its flow than with its occupation frozen ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §6).
- **L8-PMX-K16-NP's flow reading is 0.40 to 0.42 nats, converging,** and its excess over SR2-NP-L8 is a property of the trained model, of the form above. Its model card is to be updated with these readings, together with the cards of the other models with exact wells.
- **For the flow-retention calls of the 2B plan** ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.3, still to be proposed), two consequences follow.
  - With the wells, the penalty of a set of layers is not the sum of its parts. A criterion on a subset, such as the stack from layer 1 on with layer 0 as trained ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §3.5), has to be read as that subset on its flow, not assembled from smaller sets.
  - The mean [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) at the trained step tracks the whole-stack penalty across both models. It needs one replay of one batch, against hours for the penalty, so it could be logged at every checkpoint of a 2B run as an early sign of a growing departure. That is a proposal, not yet adopted.

Two readings sharpen this:

- **This model at step 25,500 with the wells live.** Read on 2026-12-04: 0.343 nats, converged, four fifths of the final distance, at the final mean kick share (§4.3, §4.4).
- **SR2-NP-L8 on FLOW-R's batches.** Read on 2026-12-04: 0.191 nats, converged, so this model's 0.400 is about twice it on the same batches ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md), §7).

## 7. Limits

- One run and one seed for each model.
- No reading of this model between steps 5,000 and 31,000.
- SR2-NP-L8's checkpoints were read at 1, 2, 4 and 8 substeps per layer, without 6, so the comparison uses the reading at 8.
- The [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) is read on the first batch only, 2,048 tokens per layer. The mean over layers weights every layer alike, although the layers do not cost alike.
- The near-common curve of §4.4 rests on nine points from two runs. Only one of this model's four checkpoints lies inside SR2-NP-L8's range of kick shares; the other three comparisons extend SR2-NP-L8's curve.
- The second-order account of the cross terms (§5.1) is not tested directly; the split reads losses, not logits.
- The kick-share comparison and the decomposition were made after the numbers were seen (§3).
- The test 2 reading of SR2-NP-L8 at step 31,000 solved one batch of layer 0's low-rank modes matrix by matrix after the batched CPU solve did not converge ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.5); none of this model's solves fell back.

## 8. Files and how to rerun

Outputs, in `notebooks/conservative_arch/scaleup/results/`:

- **Best checkpoint, whole stack.** In the arm's folder (`cfc_baoab_owt_..._nophi_xilive_pm16_pmx16_sr2_L8probe_..._noattn/`): `refinement_flow_confirmation_l8-pmx-k16-np-wellslive.{json,_output.txt}` (test 1) and `refinement_flow_confirmation_l8-pmx-k16-np-wellslive_seed20261009.{json,_output.txt}` ([FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md)). The frozen readings are beside them without the suffix.
- **Tests 2 and 3,** in `depth_smoothness/l8pmx_along_training/`: `flowlayers_l8pmx_step31000.{json,_output.txt}` (test 2) and `refine_l8pmx_step{1500,3000,5000,25500}.{json,_output.txt}` (test 3). SR2-NP-L8's counterparts are in `depth_smoothness/sr2np_l8_along_training/` and `depth_smoothness/sr2np_l8/`.

Figures: `companion_notes/figures/_make_l8pmx_flow_live_figs.py` into `figures/l8pmx_flow_live/`.

From `notebooks/conservative_arch/scaleup/debug`, one at a time, with `F` the arm's run folder in `~/Downloads` and `C` the stem of its checkpoint files in `checkpoints/`:

```bash
python3 refinement_flow_confirmation.py OUT $F owt name=l8-pmx-k16-np-wellslive micro=1 threads=6 detach wells=live walks=flow
python3 refinement_flow_confirmation.py OUT $F owt name=l8-pmx-k16-np-wellslive seed=20261009 micro=1 threads=6 detach wells=live walks=flow
python3 refinement_flow_confirmation.py OUT $F owt name=l8-pmx-k16-np-layers micro=1 threads=6 detach wells=live walks=none sub=8 flowlayers=0/1-4/5-7/1-7/1/2/3/4/5/6/7
python3 refinement_flow_confirmation.py OUT $F owt name=l8-pmx-k16-np-stepS ckpt=${C}_stepS_best.pt micro=1 threads=6 detach wells=live factors=1,2,4,6,8 walks=flow
```

`wells=live` is the default for this model and is spelled out here for clarity.
