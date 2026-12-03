# L8-PMX-K16-NP: the Standard Cells on the Best Checkpoint

**Status (2026-12-02): read.** The notebook's diagnostic cells on the best checkpoint of [L8-PMX-K16-NP](L8_PMX_K16_NP_Wells_at_Depth.md) (step 31,000, perplexity 46.75), against the same cells on SR2-NP-L8 (the same model without wells) and PMX-K16-NP (the wells at two layers). The wells leave the model further from a smooth flow than SR2-NP-L8: the as-trained walk refined to 32 steps costs 2.96 nats against 2.06, and the stack of [per-layer flows](The_Per_Layer_Flow_Test.md#n-per-layer-flow) sits 0.82 nats from the trained model at eight substeps per layer against 0.20 (0.79 on fresh batches), still rising at first order. Most of that failure is the flow's definition: with the wells' quadratic and occupation re-taken at every substep the stack meets the [convergence criterion](The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion) and lies 0.42 nats from the trained model (0.40 on fresh batches), still twice SR2-NP-L8's distance (§3, §3.1). That remaining half goes with the trained model. Early checkpoints are nearer their flow than SR2-NP-L8's, the excess forms after step 5,000 as the model's [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) grows past SR2-NP-L8's, and the layers' departures reinforce instead of adding ([L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md)). The wells carry most of the top layer's step and a small part of the others', about equally for every token (§4).

**In brief.**
- **Stiffness.** With the wells fewer stiff modes are past the explicit-integrator bound: 18.1% of the readings against 29.0% without them (§2).
- **Inertia.** Resetting the velocity between layers costs 1.35 nats against 1.07 without wells. The velocity carried into a layer is 7 to 8 times the layer's step, against 1.6 to 1.8 times (§2, §5).
- **Flow.** Further from a smooth flow than SR2-NP-L8 by both readings. The per-layer flow's first-order failure came mostly from freezing the wells' occupation half a substep into each layer: with the wells live the flow converges, 0.42 nats from the trained model against SR2-NP-L8's 0.20 (§3, §3.1). The rest grows with training after step 5,000, in step with the kick share.
- **Where the wells act.** Removing the wells from one layer's step, with the LayerNorm kept, moves its endpoint by 72% of the step at layer 7 and by 6% to 30% at layers 0 to 6. The deflection is nearly the same for every token (§4).
- **Against GPT-2.** All three trajectory readings still favour this model over the matched eight-layer GPT-2, each by a little less than SR2-NP-L8 (§5).
- **The wells' tuning.** No dead modes. The cell flags the wells' centres and depths as over-stepped at the end of the run, which it did not at two layers (§6).

## Contents

- [1. The cells and the data](#1-the-cells-and-the-data)
- [2. The cells side by side](#2-the-cells-side-by-side)
- [3. Flow or maps](#3-flow-or-maps)
- [4. What the wells do to each layer's step](#4-what-the-wells-do-to-each-layers-step)
- [5. The trajectory against GPT-2](#5-the-trajectory-against-gpt-2)
- [6. The wells' tuning](#6-the-wells-tuning)
- [7. What it means](#7-what-it-means)
- [8. Files](#8-files)

## 1. The cells and the data

Run on 2026-12-02 on an A100 40 GB with the launch Cell 0 and layer checkpointing at its default (on), in a probe-only session (Cells 0 to 5b, then the diagnostic cells; Cell 6 skipped). Every cell loads `_best.pt` itself and checks that the replayed step reproduces the model's own output exactly (gate 0, difference 0 in every cell). The batches are each cell's fixed validation batches from OpenWebText, the same for every arm:

| cell | what it reads | batches |
| --- | --- | --- |
| 7 | register health; the cost of removing the registers | 2 sequences |
| 6b-13 | frequency times step of the bank's stiffest modes, at the endpoint | 8 × 4 × 512 tokens, seed 20260928 |
| 6b-7 | gate 1 (velocity reset), gate 3 (the as-trained walk in more or fewer steps over the trained time) | 12 × 4 × 512, seed 20260920 |
| 6b-9 | each layer's step against the bank's damped geodesic, with and without the LayerNorm and the wells | 3 × 4 × 512 |
| 6b-12 | the same deflection per token | 8 × 4 × 512 |
| 6b-15 | the wells' half-lives, widths, depths and optimizer steps | 4 × 4 × 512, seed 20261007 |
| 6b-10 | direction coherence, velocity as forecast, perturbation growth, against the matched GPT-2 with eight blocks | 3 × 4 × 512 |

[Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7) runs to 32 steps at this depth ($4L$). With layer checkpointing off it ran out of memory at 24 steps on an 80 GB card (78.5 GB in use); with it on it ran to the end on 40 GB. Its readings at 12 and 16 steps equal the earlier session's to the second decimal, and those at 24 and 32 steps equal the CPU replay of the same walk (813.54 and 902.61, from `debug/refinement_flow_confirmation.py`).

## 2. The cells side by side

| reading | L8-PMX-K16-NP | SR2-NP-L8 | PMX-K16-NP (two layers) |
| --- | ---: | ---: | ---: |
| frequency times step, median, all layers (6b-13) | 1.44 | 1.63 | 3.77 |
| readings past the bound of 2, all layers | 18.1% | 29.0% | 99.7% |
| the same, layer 0 | 80.4% | 99.8% | |
| the same, layers 1 to 7 | 0.2% to 23.4% | 2.4% to 42.4% | |
| velocity reset (6b-7, gate 1), nats | 1.350 | 1.071 | 4.226 |
| step relative to the entering state, layer 0 (6b-9) | 5.53 | 5.72 | 6.14 |
| the same, layers 1 to 6 | 0.075 to 0.153 | 0.113 to 0.423 | 1.16 (layer 1) |
| the same, layer 7 | 1.10 | 0.52 | |
| inertial part of the step (length of the carried velocity's move over the step's length), mean (6b-10) | 7.13 | 1.77 | |
| removing the registers (Cell 7) | +0.00 | +0.00 | +0.00 |

The velocity reset is the change in log perplexity when the velocity handed from layer to layer is set to zero at every layer (gate 1); on these batches the trained models read 46.90, 47.81 and 53.07. The registers have no path to the tokens in any of these models (no reverse channel), so removing them costs nothing by construction.

- **Fewer stiff modes with the wells.** At every layer but 7 a smaller share of $V_{\theta}$'s stiffest modes is past the bound; at layer 0 the median falls from 3.18 to 2.15. The training log showed the same from step 10,000 on (10.4% against 26.0%).
- **Small steps in the middle, a long one at the top.** Layers 1 to 5 move the state by 7.5% to 10.6% of its length, against 11% to 26% without wells; layer 7 moves it by 110%, against 52%.
- **The velocity is large and mostly turned back.** The velocity carried into a layer would move the state 7 to 8 times as far as the layer's step does. Without wells it is 1.6 to 1.8 times. Most of the carried motion is cancelled within the layer, and resetting it costs more (1.35 nats against 1.07).

## 3. Flow or maps

**The as-trained walk** ([Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7), gate 3): the trained eight layers walked in $N$ steps of $\Delta t = 8/N$, each layer held for its share of the time, every per-step operation applied at every step. The penalty is the log of the perplexity ratio to the trained $N = 8$, in nats:

| steps | L8-PMX-K16-NP | SR2-NP-L8 |
| ---: | ---: | ---: |
| 4 | 5.74 | 3.03 |
| 6 | 1.52 | 1.09 |
| 12 | 0.559 | 0.282 |
| 16 | 2.069 | 0.647 |
| 24 | 2.853 | 1.471 |
| 32 | 2.957 | 2.062 |

Both models are maps under this walk: the penalty grows away from $N = 8$. The wells make it grow faster, by about 0.9 nats at 24 and 32 steps.

**The [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow)** (FLOW-C, [The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md)): each layer integrated in $k$ substeps of its own flow, with the context and $V_{\theta}$'s low-rank quadratic frozen at the layer's entry and the LayerNorm applied once per layer. The first two rows below freeze the wells too, their quadratic at the layer's entry and their occupation at the first substep's midpoint; the last two take them live, the definition adopted on 2026-12-02 for every model with exact wells (§3.1); on CPU, on Cell 6b-7's batches and, for FLOW-R ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md)), on twelve fresh ones. The penalty $P_{k}$ against the trained model, in nats:

| substeps per layer | 2 | 3 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cell 6b-7's batches, wells frozen | 0.857 | 0.706 | 0.771 | 0.803 | 0.819 |
| fresh batches, wells frozen | 0.835 | 0.677 | 0.743 | 0.776 | 0.792 |
| Cell 6b-7's batches, wells live (§3.1) | 0.616 | 0.401 | 0.420 | 0.423 | 0.424 |
| fresh batches, wells live | 0.598 | 0.376 | 0.397 | 0.399 | 0.400 |

SR2-NP-L8 settles at 0.200 by $k = 3$ and moves by at most 0.002 from $k = 4$ to 8. Here $P_{6} - P_{4} = 0.032$ and $P_{8} - P_{6} = 0.016$, both above what the convergence part of the criteria allows (0.02 and 0.01; [Near_Flow_Criteria.md](Near_Flow_Criteria.md)). The ratio of the two changes, 0.49, is that of first-order convergence ($P_{k} = P_{\infty} - c/k$ gives 0.50), where SR2-NP-L8 converges at second order or faster; a first-order fit puts the limit near 0.86 nats. The as-trained walk reaches 3.03 and 3.06 nats at 48 and 64 steps. FLOW-R repeats all of this on fresh batches: the level is 0.022 to 0.030 nats lower at every $k$ (0.027 at $k = 8$), the changes are 0.033 and 0.016 (ratio 0.48), and the criterion fails on both parts again, so the first-order approach does not depend on the batches. The rows are in the FLOW-C note's §6 and the FLOW-R note's §6 and §7. With the wells' quadratic and occupation re-taken at every substep (last two rows, §3.1) the changes fall to 0.0029 and 0.0013 on Cell 6b-7's batches and 0.0025 and 0.0013 on fresh ones, about a seventh of what the criterion allows. The penalty at $k = 8$ falls to 0.424 and 0.400.

- **The wells cost smoothness at eight layers, less than FLOW-C says.** Under FLOW-C's definition the trained model lies about four times as far from the stack of its per-layer flows as SR2-NP-L8 does, and the stack has not settled by eight substeps per layer. With the wells live the stack settles, near 0.43 nats from the trained model: twice SR2-NP-L8's distance, not four times.
- **Where the remaining distance sits.** Layer 0 costs 0.169 nats alone and layers 1 to 7 together 0.175, against SR2-NP-L8's 0.131 and 0.061. The parts reinforce instead of adding, and the costliest of layers 1 to 7 are those with the largest [kick shares](The_Per_Layer_Flow_Test.md#n-kick-share) (7, 5, 4), not those where the wells' force is largest (1, 6, 7; §6). Read in full in [L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md).

### 3.1 Is it the wells?

The wells are the only setting in which this model differs from SR2-NP-L8, so at the level of the recipe they are what changed (one seed each). Across the ladder, the [convergence criterion](The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion) fails mostly where wells are added or the damping is changed. Every [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) reading on file, [FLOW-C](The_Per_Layer_Flow_Test.md) and [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md), second-order models only:

| second-order models | readings | meet the criterion |
| --- | ---: | ---: |
| fixed damping, no wells: SR2 (both batch sets), SR2-TS, SO-CODE, L4-CODE, L8-CODE, K2-L8-CODE, K2-L8-R6-CODE, SR2-NP-L8, SR2-2B at ten checkpoints | 19 | 18 |
| with exact wells, frozen per layer (the definition before 2026-12-02): PMX-K16, PMX, PM2-PMX16, PM2-CODE, L8-PMX-K16-NP (both batch sets) | 6 | 1 |
| with exact wells, live: the same | 6 | 2 |
| damping changed, no wells: D2, SR3-crit | 2 | 0 |

The one miss in the first row is SR2-2B at step 65,000, by 0.0004. With the wells frozen the one hit among the models with wells is PMX-K16, by the same margin. With them live the hits are this model's two readings, and PMX-K16 misses by 0.010 ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md), §6.1). The two models trained at several step counts split: K2-L8-R6-VS-CODE meets the criterion, SR4a-CODE does not. F3.1, whose stiff modes are integrated by a split step, does not.

**The failures differ in shape.** At two layers the wells models miss on the change from four to six substeps, falling after the dip at three, and have nearly stopped moving by eight (at most 0.006 nats, PM2-CODE 0.010; with the wells live at most 0.0033, PM2-PMX16 0.026). Here the penalty rises at every step past three, each change about half the one before. The two-layer readings say the wells make the flow settle more slowly; they do not show the first-order rise seen here.

**Two explanations, which test 1 below separates.**
- **The flow's definition for the wells.** Within each layer's share of the interval the per-layer flow freezes the wells' quadratic and its linearisation point at the share's first substep (`split_stack`, option `pmq_freeze`), as it freezes $V_{\theta}$'s low-rank quadratic. That alone only moves force between the exact flow and the kicks. The wells' occupation $\phi$, the strict-past Poisson mean that weights each well, is frozen too, but at the share's first force evaluation: the midpoint of the first substep. This choice keeps the flow at $N = L$ equal to the trained model, whose kick takes $\phi$ at the step's midpoint. That point lies half a substep into the layer, so it moves with the number of substeps $k$ per layer: the frozen $\phi$ is off from its value at the layer's entry by about $\tfrac{\Delta t}{2k}$ times its rate of change. The equation the flow integrates then changes with $k$, by a term of order $1/k$. That gives a first-order approach, larger where the state moves fast within a layer, and this model carries 7 times the step in velocity (§2). The context $\xi$ is frozen at the share's first substep, the same point for every $k$, and SR2-NP-L8 has no wells, so neither has such a term. If this is the cause, the failure belongs to the test's definition, and a definition without it would converge.
- **The trained model.** Training with the wells gave steps that a flow sampled within each layer follows poorly. Layer 7 moves the state by 110% of its length (SR2-NP-L8: 52%), the wells' force there is 5.7 times the bank's, and the carried velocity is 7 times the step (§2, §6).

**The tests, all inference only on checkpoints already on disk.**
1. **The wells live** (`refinement_flow_confirmation.py`, option `wells=live`). The wells' quadratic and $\phi$ are re-taken at every substep, as the trained step takes them once per layer; $\xi$ and $V_{\theta}$'s quadratic stay frozen, and everything else is as in FLOW-C. The equation no longer changes with $k$, and at $N = L$ the flow is still the trained model. If the first explanation holds, the order returns to two and the limit falls toward SR2-NP-L8's; if the second, little changes. The script checks this flow against the model's own substeps path, run with a flow context that keeps neither (`WellsLiveCtx`). Run on FLOW-C's batches; result below.
2. **The split by layer** (`flowlayers=`, the eleven sets of layers read on SR2-NP-L8 in [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.5), with the wells live: which layers carry the 0.42 nats that remain. The second explanation puts most of it at layers 7, 1 and 6, where the wells' force exceeds the bank's.
3. **The same reading along training,** with the wells live, on the checkpoints at steps 1,500, 3,000 and 5,000, at 1, 2, 4, 6 and 8 substeps per layer, against SR2-NP-L8's 0.003, 0.010 and 0.027 nats: whether the remaining distance starts like SR2-NP-L8's and grows apart with training. Then FLOW-R with the wells live on the best checkpoint.

Tests 2 and 3 and FLOW-R ran on 2026-12-03; they are read in [L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md) and summed up after test 1's result below.

**What test 1 found.** Every check passed exactly, including the agreement with the model's own substeps path and one wells' quadratic per substep (32 at $N = 32$); the trained model reads 46.90 on these batches, as in FLOW-C. With the wells live the penalty is 0.890, 0.616, 0.401, 0.420, 0.423 and 0.424 nats at 1.5, 2, 3, 4, 6 and 8 substeps per layer, against 0.898, 0.857, 0.706, 0.771, 0.803 and 0.819 with them frozen. The changes from four to six and from six to eight substeps are 0.0029 and 0.0013, against 0.032 and 0.016: the criterion holds with a margin of seven on both parts. Their ratio, 0.46, is still nearer first order's 0.50 than second order's 0.35, but the coefficient $c$ in $P_{k} = P_{\infty} - c/k$ falls from about 0.38 to 0.03, so the limit lies about 0.004 above the reading at $k = 8$, near 0.43 nats. The dip at $k = 3$ stays.
- **Most of the failure was the definition.** With $\phi$ frozen the flow's equation changes with $k$, and as $k$ grows it tends to the equation with $\phi$ held at its value at the layer's entry for the whole layer. With $\phi$ live the equation is the same at every $k$ and uses the wells' occupation at the current state throughout, as the kicks use $V_{\theta}$'s force. Changing only this takes the stack from failing the criterion at first order to meeting it, and halves the distance: from 0.82 to 0.42 nats at $k = 8$, from about 0.86 to 0.43 in the limit.
- **Half of the distance is not the definition.** Near 0.43 nats the limit is still about twice SR2-NP-L8's 0.200, under the same freezing of $\xi$ and $V_{\theta}$'s quadratic. That part goes with the trained model with the wells (the second explanation), or with something in the definition test 1 did not change. A small term of first-order shape also remains (coefficient about 0.03); its source is not identified.
- **The definition to use for models with exact wells.** `wells=live` keeps the flow equal to the trained model at $N = L$, removes the $1/k$ term and gives the wells the treatment $V_{\theta}$'s force already gets. Adopted on 2026-12-02 as the per-layer flow for every model with exact wells, in FLOW-C and FLOW-R alike ([The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), §3.7); the frozen readings stay on disk for comparison. The two-layer models with exact wells (PMX, PM2-PMX16, PM2-CODE, and PMX-K16, which passed) were read with the frozen definition, which has the same $1/k$ term. Their failures have another shape (above). Read again with the wells live, none of them converges, nor any of the five first-order models with exact wells; PMX-K16 now misses by 0.010 ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md), §6.1).

**What tests 2 and 3 and FLOW-R found** ([L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md)):
- **FLOW-R with the wells live converges too.** It reads 0.400 nats at eight substeps per layer, with changes of 0.0025 and 0.0013. The level is 0.024 below [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches.
- **By layer.** Layer 0 alone costs 0.169 nats and layers 1 to 7 together 0.175 (SR2-NP-L8: 0.131 and 0.061). Of layers 1 to 7, layer 7 costs most (0.035), then 5 and 4; layers 1 and 6 cost little. So the second explanation's prediction holds for layer 7 only. The groups sum to 0.71 of the whole (SR2-NP-L8: 0.98), so the layers' departures reinforce.
- **Along training.** At steps 1,500, 3,000 and 5,000 the penalty is 0.0005, 0.0013 and 0.0064 nats, 4 to 8 times below SR2-NP-L8's, while the wells already act strongly. The excess forms after step 5,000: 67-fold growth to the end, against 7.3-fold.
- **The [kick share](The_Per_Layer_Flow_Test.md#n-kick-share).** In both models the penalty follows the mean kick share along nearly the same steep curve. This model's kick share starts at half SR2-NP-L8's and ends 1.3 times it.
- **So the remaining half goes with the trained model.** By the end of training its steps carry more of their motion in the kick. A term of the definition that grows only late in training is not excluded.

A forward through the stack keeps every step's graph unless told otherwise: 0.5 to 0.9 GB per step on one 512-token sequence, 51 GB of resident memory at $N = 64$ in FLOW-C and 45 GB in FLOW-R, on a 64 GB machine. The option `detach` cuts each step's outputs from the steps before; the values are unchanged (the script checks this bit for bit), and the peak no longer grows with $N$. Test 1, with `detach`, peaked at 13.4 GB and took 2.0 hours (per-layer flow only, one sequence per forward, six threads); tests 2 and 3 and FLOW-R peaked at 11.0 to 12.5 GB. The runs still go one at a time, under a guard that reads the process's memory every 5 s.

## 4. What the wells do to each layer's step

[Cell 6b-9](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-9) replays each layer's step from its captured input with parts of the force or the LayerNorm removed, and reads the distance of each variant's endpoint from the full step's, relative to the full step's length: $R = \lVert h_{\mathrm{variant}} - h_{\mathrm{full}} \rVert / \lVert h_{\mathrm{full}} - h_{\mathrm{in}} \rVert$, for the position ($R_{h}$) and the velocity ($R_{v}$). With no reverse channel and no pair force, the variant "damped $V_{\theta}$ geodesic plus LayerNorm" is the step with only the wells removed:

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| position, wells removed | 0.18 | 0.30 | 0.09 | 0.06 | 0.09 | 0.11 | 0.19 | 0.73 |
| velocity, wells removed | 0.34 | 0.92 | 1.20 | 0.73 | 0.43 | 0.16 | 0.87 | 1.00 |

At two layers the same reading on PMX-K16-NP is 0.38 and 0.85 for the position, 0.56 and 0.94 for the velocity.

[Cell 6b-12](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-12) reads the same deflection token by token (16,384 tokens per layer). The medians match the table (0.178, 0.299, 0.085, 0.061, 0.089, 0.108, 0.195, 0.722), and the spread is narrow: at layers 2 to 5 every token is below 0.25; at layer 7 the interquartile range is 0.69 to 0.75, 26.2% of the tokens are above 0.75 and 1.2% below 0.25. At layer 7 the deflection correlates weakly with the position in the window, the semantic mass, the next-token loss and the step size (Spearman correlation 0.15 to 0.25 in size).

- **The wells carry the top layer.** Without them layer 7's endpoint moves by nearly three quarters of the step; at layers 2 to 5 by 6% to 11%.
- **They act on every token about alike.** The narrow spread agrees with the coherence of the wells' force along the sphere below the top layers, 0.96 to 0.997 ([Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md)): at depth the wells act mostly as a drift per layer, not as a force that singles out tokens.
- **The velocity is what they change most.** Removing the wells changes the velocity leaving layers 1 to 3 and 6 to 7 by 73% to 120% of the step's length, more than the position.
- **The LayerNorm's part is larger with the wells.** Without the LayerNorm (and without the wells) the endpoint lies on average 6.0 steps from the full step's, against 1.5 without wells; the cell does not separate the LayerNorm's learned gain and bias from its projection, so this is not read further here.

## 5. The trajectory against GPT-2

[Cell 6b-10](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-10), on the same 3 × 4 × 512 tokens, against the matched GPT-2 with eight blocks (the cosine-schedule checkpoint, perplexity 49.76 at the end of its run; 47.42 on these batches, this model 47.05, SR2-NP-L8 48.27). Each reading is per step:

| reading | L8-PMX-K16-NP | SR2-NP-L8 | matched GPT-2 | the cell expects for the conservative model |
| --- | ---: | ---: | ---: | --- |
| direction coherence of successive steps, tangential, layers 1 to 7 | +0.775 | +0.833 | +0.195 | higher |
| forecast error of the finite-difference velocity, mean | 0.725 | 0.572 | 1.314 | lower |
| forecast error of the model's own velocity, mean | 0.574 | 0.430 | | below its finite-difference row |
| perturbation growth per step, perturbation of 1% | 0.963 | 0.955 | 0.979 | at or below |

- **Every reading still favours the conservative model,** and each is slightly weaker than without the wells.
- **Layer 6 is where coherence dips:** +0.51 against +0.78 to +0.87 at layers 2 to 5 and +0.90 at layer 7. Layers 6 and 7 are where the wells' depths turn positive at every token (§6).

## 6. The wells' tuning

[Cell 6b-15](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-15), at 16 modes and eight layers, against PMX-K16-NP at two:

| reading | L8-PMX-K16-NP | PMX-K16-NP |
| --- | --- | --- |
| half-life in tokens, 5th / 50th / 95th percentile | 4.2 / 9.1 / 21.3 | 4.6 / 7.7 / 15.9 |
| width parameter (squared inverse width times the dimension), median | 0.49 | 0.57 |
| share of tokens with positive depth, by layer | 44, 0, 6, 19, 44, 44, 100, 100% | 19, 94% |
| wells' force over the bank's, by layer | 0.27, 3.42, 1.68, 0.78, 0.44, 0.19, 2.60, 5.71 | 0.56, 3.68 |
| modes no token reaches (overlap 0.01) at any layer | 0 of 16 | 0 of 16 |
| step size flag (Adam moments at the checkpoint) | centres and depths over-stepped | none |

- **The two-layer arrangement, spread over eight layers.** Negative depths (hills) in layers 1 to 3, positive (wells) at every token in layers 6 and 7, mixed between; at two layers, hills in layer 0 and wells in layer 1. The wells' force exceeds $V_{\theta}$'s where they are deepest (layers 1, 2, 6 and 7).
- **The flag.** The wells' centres and depths take relative steps 320 and 580 times the median tensor's, with a gradient consistency at the noise floor: at the end of the decay these parameters move by noise. The cell suggests a lower learning rate for the wells' group. Not flagged at two layers; nothing here says whether it costs perplexity.

## 7. What it means

- **For the flow claim.** At eight layers the wells move the trained model away from a smooth flow, by both readings: with the wells live its [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) converges, but twice as far from it as SR2-NP-L8's. The extra distance forms after step 5,000 and goes with a [kick share](The_Per_Layer_Flow_Test.md#n-kick-share) that grows past SR2-NP-L8's ([L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md)). SR2-NP-L8 stays the configuration with the near-flow reading (0.20 nats, converging); the 2B trunk of the parity plan is SR2-NP-L8 without wells, as decided when LW1 missed ([L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md), §5), and these readings add a second reason.
- **For the wells' use case.** The book wording agreed on 2026-11-30, *a better shallow model at a fixed number of tokens, about level in compute*, is not changed by these readings: at eight layers the wells gain 1.46% and cost smoothness.
- **For the book batch.** Two of its three conditions are met: LW1 to LW4 are scored and [Cells 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7) and 6b-9 are read. The flow reading should enter it in the form of §3 and §3.1: both definitions, and why they differ.

## 8. Files

In `notebooks/conservative_arch/scaleup/results/` + the run folder (`cfc_baoab_owt_…_pm16_pmx16_sr2_L8probe_…_noattn/`):

- `Cell-7_…`, `Cell-6b-13_…`, `Cell-6b-7_…`, `Cell-6b-9_…`, `Cell-6b-15_…`, `Cell-6b-10_…`, `Cell-6b-12_…`: the cell outputs;
- `omega_dt_endpoint.jsonl`, `pm_tuning_diagnostics.jsonl`: the records [Cells 6b-13](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-13) and 6b-15 file;
- `refinement_flow_confirmation_l8-pmx-k16-np.json` and `_output.txt` ([FLOW-C](The_Per_Layer_Flow_Test.md)), the same with `_seed20261009` ([FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md)), with `-wellslive` (test 1) and with `-wellslive_seed20261009` (FLOW-R, wells live): the [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) on CPU, from `debug/refinement_flow_confirmation.py`; tests 2 and 3 are in `depth_smoothness/l8pmx_along_training/`;
- `training_log.jsonl`, `scaf_leak_monitor.jsonl`, `training_curve_aniso_gaussian_owt.png`: the run's log, leak audits and curve.

SR2-NP-L8's cells are in its run folder (`…_nophi_xilive_sr2_L8probe_…`), PMX-K16-NP's in `…_pm16_pmx16_sr2_L2probe_…_idt4_…`.
