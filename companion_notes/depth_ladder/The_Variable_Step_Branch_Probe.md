# The Variable-Step Branch Probe at 2B Tokens

**Status 2026-12-09: run and scored. The probe trained SR2-NP-L8-2B from the trunk's step 75,000 to 84,500 at step counts drawn from 8, 12 and 16, on an A100 80 GB. The calls VB1 to VB5 were proposed on 2026-12-08, before any probe checkpoint was read. The author confirmed them on 2026-12-10, after the scores.** VB1, VB2, VB3 and VB4 hit; VB5 misses.

- **Refinement is repaired.** As trained, the probe refines inside its trained counts and a step beyond them. The trunk at the same step does not.
- **Its whole-stack per-layer flow comes three times closer** than the trunk's.
- **The cost at eight steps is 0.025 nats.**
- **The repair sits in layer 0.** Layer 0's penalty on its flow falls from 1.31 to 0.31 nats, while layers 1 to 7 move from 0.109 to 0.088.
- **The per-layer criterion FL1 still misses,** on layer 2's fitted order and on the median gap.

The plan the probe belongs to is [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.4. The model card is [semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-2b-vs8-12-16-probe](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-2b-vs8-12-16-probe).

## Contents

1. [The question](#1-the-question)
2. [Definitions](#2-definitions)
3. [What ran](#3-what-ran)
4. [Results](#4-results)
5. [What the readings say](#5-what-the-readings-say)
6. [Limits](#6-limits)
7. [Files](#7-files)

## 1. The question

SR2-NP-L8-2B, the eight-layer conservative model trained on 2.13B tokens, settled at 38.90 but missed the per-layer criterion FL1 and the consecutive-layer criterion FL5 on its best checkpoint (plan §4.3). Its [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) at eight substeps per layer sits 1.42 nats from the trained model, against 0.20 at 0.53B tokens. At 0.53B that distance grew in proportion to the steps taken at the peak learning rate ([Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md)).

The plan's variable-step arm asks whether training at several step counts keeps the flow from the start; it costs about 130 A100 hours. This probe asks a cheaper question first: does training at several step counts pull an already-drifted trunk back, and what does that cost at the trained step count of eight?

## 2. Definitions

**Step counts.** The model integrates over a fixed time $T = 8$. A walk of $N$ steps takes steps of length $\Delta t = T/N$. Step $j$ ($j = 0, \dots, N-1$) uses trained layer $\min(\lfloor 8j/N \rfloor, 7)$, the hold policy of [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7). So at $N = 16$ each layer is applied twice with $\Delta t = 1/2$; at $N = 12$ the layers alternate between one and two applications. The trained model is $N = 8$.

**The as-trained walk and its penalty.** The as-trained walk takes the $N$ full layer steps, recomputing the context and projecting with the LayerNorm after each one. [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates)'s penalty at $N$ is

$$\Delta_{N} = \ln \frac{\mathrm{PPL}_{N}}{\mathrm{PPL}_{8}}$$

in nats, with both perplexities on the same tokens. A negative $\Delta_{N}$ means the finer walk predicts better than the trained one.

**The per-layer flow and its penalty.** The per-layer flow at $k$ substeps replaces each layer step by $k$ steps of length $\Delta t/k$ with the layer's context and low-rank quadratic frozen at the layer's input, and one LayerNorm at the end ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §3.1). For a set $S$ of layers,

$$P_{k}(S) = \mathcal{L}(\text{layers of } S \text{ on their flow at } k \text{ substeps}) - \mathcal{L}(\text{trained model}),$$

in nats. $P_{k}$ without a set is the whole stack, the walk at $N = 8k$. $P_{1}(S) = 0$ exactly.

**The flow gap and its order.** For layer $\ell$, with $h_{\ell}$ the state entering it and $h_{\ell}^{(k)}$ the position after $k$ substeps of its flow, before the LayerNorm,

$$g_{\ell}(k) = \mathrm{median}_{\text{tokens}} \frac{\lVert h_{\ell}^{(k)} - h_{\ell}^{(16)} \rVert}{\lVert h_{\ell}^{(16)} - h_{\ell} \rVert}.$$

$g_{\ell}(1)$ is the trained step's distance from its flow, relative to the flow's displacement. The fitted order $p_{\ell}$ is the exponent of the least-squares fit $g_{\ell}(k) = a_{\ell} (k^{-p_{\ell}} - 16^{-p_{\ell}})$ over $k = 1, 2, 4, 8$, searched on a grid of step 0.001; a first-order scheme gives about 1 ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §3.4).

**The paired cost.** At each evaluation step $s$ both models are evaluated at $N = 8$ on the same validation batches, and

$$d_{s} = \ln \mathrm{PPL}_{\text{probe}}(s) - \ln \mathrm{PPL}_{\text{trunk}}(s).$$

VB4 scores the mean of $d_{s}$ over the ten evaluations at steps 80,000 to 84,500. The nine at 75,500 to 79,500 are the adaptation, reported and not scored.

## 3. What ran

**Training (plan §4.4).**

- **Start.** The trunk's full checkpoint at step 75,000 (weights, AdamW state and batch sampler), in the stable phase at the peak learning rate $1.2 \times 10^{-3}$.
- **Steps 75,000 to 84,500, the end of the stable phase,** with `VARIABLE_STEP_COUNTS = (8, 12, 16)`: every optimizer step draws $N$ uniformly from the three, with its own generator. `LADDER_STEPS = 130_000` keeps the learning rate equal to the trunk's at every step, and the restored sampler makes every training and evaluation batch the trunk's.
- **Evaluation at $N = 8$** every 500 steps, so each pairs with the trunk's evaluation at the same step.
- **Layer checkpointing on** (the trunk ran without it), since a step at $N = 16$ holds twice the activations. The trunk's integrator, float64 SVD solve included.
- **Time.** 5.69 s per step at the end, against the plan's estimate of 4.5 to 5 and the trunk's 2.4 without checkpointing. Cell 6's refinement probe ran every 2,000 steps: Gate 3 on Cell 6b-7's batches at $N = 8, 12, 16, 24, 32$. The step-80,000 relocation check of semsimula-scaf reported CLEAN.
- **Saved.** The full checkpoint `_step84500_probe_stop.pt` and a weights snapshot at 80,000.

**Readings (CPU, one at a time).** On the probe's step-84,500 checkpoint and on the trunk's step-84,500 weights snapshot, which saw the same training and evaluation batches:

1. **Gate 3 as trained**, $\Delta_{N}$ at $N = 8, 12, 16, 24$. Data: Cell 6b-7's 12 batches of 4 sequences of 512 OpenWebText validation tokens (seed 20260920), 24,576 tokens. `refinement_flow_confirmation.py … owt factors=1,1.5,2,3 walks=trained micro=1 detach`. Why: VB1 and VB2 ask whether the probe refines.
2. **The whole stack on its per-layer flow**, $P_{2}$, $P_{4}$, $P_{8}$, on the same tokens. The same script with `factors=1,2,4,8 walks=flow`. Why: VB3.
3. **Per layer:** $g_{\ell}(k)$, $p_{\ell}$, the cosine between successive layers' displacements and the map change (layer $\ell+1$'s step replayed from layer $\ell$'s input, relative to layer $\ell$'s step). Data: the first 16 windows of 160 tokens from the validation stream at offsets 300,000 + 700i, positions 32 to 159, so 2,048 tokens. `template_depth_test.py flowonly=1 mapchange=1`, scored by FL1's fit. Why: VB5 (FL1), and FL5 reported.
4. **Where the penalty sits:** $P_{8}(\lbrace 0 \rbrace)$ and $P_{8}(\lbrace 1, \dots, 7 \rbrace)$, the other layers as trained, on reading 1's tokens. `walks=none sub=8 flowlayers=0/1-7`. Why: on the trunk's best checkpoint layer 0 alone costs 1.277 nats and layers 1 to 7 together 0.182, so this says whether variable steps repair layer 0, the rest, or both.
5. **The paired cost** from the two runs' training logs (§2). Why: VB4.

Every script ran its exact checks first, and all passed. The replay of each layer with the normal clamp reproduces the captured output to 0. The `flowlayers` walk with no layer flowed reproduces the trained model to 0. Every layer at 8 substeps reproduces the per-layer flow at $N = 64$ to 0. The peak resident memory was about 10 GB for readings 1, 2 and 4 and 15.5 GB for reading 3.

## 4. Results

### 4.1 The calls

| call | prediction | probability | reading | verdict |
| --- | --- | ---: | --- | --- |
| VB1 | Gate 3 penalty at most 0.05 nats at both N = 12 and N = 16 | 70% | −0.027 and −0.014 | hit |
| VB2 | Gate 3 penalty at N = 24 at most 0.20 nats | 45% | 0.085 | hit |
| VB3 | P8 at most half the trunk's at step 84,500 | 55% | 0.461 against 1.406, ratio 0.33 | hit |
| VB4 | paired mean difference over steps 80,000 to 84,500 at most +0.03 nats | 55% | +0.0247 (sd 0.0036, se 0.0011, 10 evaluations) | hit |
| VB5 | FL1 holds on the probe's step-84,500 checkpoint | 30% | layer 2's order 1.35; median gap 0.162; largest 0.395 | miss |

FL1 needs every order from layer 1 on at least 1.5, the median $g_{\ell}(1)$ over layers 1 to 7 at most 0.15 and the largest at most 0.40. The probe passes the third part and misses the first two.

### 4.2 Refinement as trained

![Left: the Gate 3 penalty as trained at 8, 12, 16 and 24 steps for the probe and the trunk at step 84,500; middle: the whole stack's penalty on its per-layer flow at 1, 2, 4 and 8 substeps per layer for both; right: the probe's Gate 3 penalties at 24 and 32 steps from Cell 6's refinement probe along the 9,500 probe steps](../figures/variable_step_probe/vb_refinement.png)

Perplexity on reading 1's tokens, step 84,500:

| steps N | probe | trunk |
| ---: | ---: | ---: |
| 8 | 48.15 | 46.89 |
| 12 | 46.85 | 62.31 |
| 16 | 47.47 | 96.00 |
| 24 | 52.40 | 462.18 |

The probe's penalties are −0.027, −0.014 and 0.085 nats at 12, 16 and 24 steps; the trunk's are 0.284, 0.717 and 2.288. On its best checkpoint, after the decay, the trunk read 0.44, 0.97 and 2.60.

**The probe is best at $N = 12$,** the middle of its draw, and there it matches the trunk at $N = 8$ on these tokens: 46.85 against 46.89.

**The course (Cell 6, panel c).** Inside the trained counts the probe refined within the first 1,000 steps: at step 76,000 $\Delta_{12} = -0.011$ and $\Delta_{16} = 0.019$. Beyond them the penalties fell through the whole run: $\Delta_{24}$ from 0.378 at step 76,000 to 0.124 at 84,000, $\Delta_{32}$ from 1.516 to 0.476. Neither had levelled off when the probe stopped.

### 4.3 The whole stack on its per-layer flow

| substeps per layer k | probe | trunk |
| ---: | ---: | ---: |
| 2 | 0.352 | 2.840 |
| 4 | 0.396 | 1.923 |
| 8 | 0.461 | 1.406 |

Penalties in nats against each model's own trained perplexity. The trunk approaches from above, by 0.92 and then 0.52 nats. The probe rises from below, by 0.044 and then 0.065. Neither sequence settles to within the 0.01 and 0.02 nats of C2's convergence part, which is defined on $P_{4}$, $P_{6}$ and $P_{8}$; $P_{6}$ was not read.

### 4.4 Where the penalty sits

| layers on their flow at 8 substeps | probe | trunk at 84,500 | trunk's best checkpoint |
| --- | ---: | ---: | ---: |
| layer 0 | 0.313 | 1.311 | 1.277 |
| layers 1 to 7 | 0.088 | 0.109 | 0.182 |
| the whole stack | 0.461 | 1.406 | 1.421 |

The two groups add to 0.401 of the probe's whole-stack 0.461, and to 1.420 of the trunk's 1.406.

### 4.5 Per layer

![Per layer, for the probe and the trunk at step 84,500: left, the trained step's flow gap with FL1's largest allowed gap; right, the fitted order of the gap's fall from layer 1 on with FL1's threshold of 1.5](../figures/variable_step_probe/vb_layers.png)

| layer | gap, probe | gap, trunk | order, probe | order, trunk | kick share, probe | kick share, trunk |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.943 | 1.102 | 1.74 | 2.30 | 0.264 | 0.379 |
| 1 | 0.124 | 0.066 | 2.00 | 1.40 | 0.251 | 0.129 |
| 2 | 0.093 | 0.088 | 1.35 | 0.91 | 0.343 | 0.285 |
| 3 | 0.201 | 0.156 | 2.51 | 2.27 | 0.360 | 0.321 |
| 4 | 0.162 | 0.159 | 1.93 | 2.32 | 0.372 | 0.346 |
| 5 | 0.115 | 0.109 | 2.51 | 2.43 | 0.266 | 0.246 |
| 6 | 0.167 | 0.147 | 2.69 | 2.76 | 0.319 | 0.290 |
| 7 | 0.395 | 0.560 | 1.89 | 2.15 | 0.392 | 0.453 |

The gap is $g_{\ell}(1)$ and the order $p_{\ell}$ (§2). The kick share is the median over the first batch's 2,048 tokens of the position change when the step is replayed with the kick set to zero, relative to the step ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §3.2).

- **FL1 on layers 1 to 7.** Probe: smallest order 1.35 (layer 2), median gap 0.162, largest 0.395 (layer 7). Trunk at 84,500: 0.91 (layer 2), 0.147, 0.560 (layer 7). Trunk's best checkpoint: 0.92, 0.111, 0.725.
- **FL5, reported.** The smallest cosine between successive displacements is 0.714 on the probe (layers 5 to 6), 0.643 on the trunk at 84,500 and 0.558 on its best checkpoint, against FL5's 0.70. The median map change of layers 1 to 6 is 0.230, 0.307 and 0.302, against 0.45. FL5's two parts both hold on the probe.
- **The bound note's BG3,** proposed and not registered ([The_Flow_Gap_Bound.md](The_Flow_Gap_Bound.md), §7), asked for the median gap over layers 1 to 7 at most 0.8 times the trunk's. It reads 1.10 times.

### 4.6 The cost at eight steps

Over the ten evaluations at steps 80,000 to 84,500 the probe's perplexity at $N = 8$ is above the trunk's by a mean of 0.0247 nats, every one of the ten between 0.020 and 0.031 (sd 0.0036, standard error 0.0011). Over the nine evaluations of the adaptation, 75,500 to 79,500, the mean was 0.0286. At step 84,500 the probe reads 48.52 on validation against the trunk's 47.27.

## 5. What the readings say

**Variable steps repair refinement in 9,500 steps, mostly in layer 0.** The as-trained walk refines on the probe and not on the trunk (§4.2), and the whole stack's per-layer flow comes three times closer (§4.3). Split by layer, the probe's gain is almost all in layer 0, whose penalty on its flow falls from 1.311 to 0.313 nats. Layers 1 to 7 move from 0.109 to 0.088, a fifth of their penalty (§4.4).

**Layer 0's penalty fell far more than its gap did.** Its $g_{0}(1)$ fell from 1.10 to 0.94, by 14 per cent, while its penalty fell by 76 per cent. A penalty is the gap's defect weighted by the readout's sensitivity along it ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.2), so most of layer 0's repair did not come from moving its trained step onto its flow. Two causes fit:

- the optimizer turned the readout away from the defect, the bound note's route 4;
- the defect moved into the radial direction the LayerNorm removes.

The second applies because the gap is read before the LayerNorm and the penalty after it ([The_Flow_Gap_Bound.md](The_Flow_Gap_Bound.md), §8). These readings cannot tell the two apart. The bound check on the probe's checkpoint (`flow_gap_bound_check.py`), against the trunk's at the same step, separates the defect's factors from the readout. By the bound note's BG4 (proposed, not registered) the ratio of a layer's penalty to its gap should fall by less than the gap; at layer 0 it fell by 72 per cent against the gap's 14.

**At every layer the gap moved with the kick share.** Layers 0 and 7 lowered both, layers 1 to 6 raised both (§4.5). The ratio of gap to kick share changed by at most 15 per cent at layers 1 to 6, while layer 1's gap and kick share both doubled. That fits the bound, whose leading factor is a kick share, there measured in free drift ([The_Flow_Gap_Bound.md](The_Flow_Gap_Bound.md), §4), and the bound's route 1 at layers 0 and 7. At layers 1 to 6 the probe made each step lean more on the remainder force. Their gaps grew, but their orders rose or held: layer 1 from 1.40 to 2.00, layer 2 from 0.91 to 1.35. So FL1 misses on the probe on one order (two on the trunk at the same step) and on the median gap, 0.012 above its limit. The trunk at the same step passes the median and misses on layer 7's gap.

**The cost at eight steps is a shift, not a loss, on Gate 3's tokens.** The probe at 12 steps matches the trunk at 8 (46.85 against 46.89). Its 0.025-nat cost at 8 steps is therefore the price of having its best step count at the middle of the draw. Running it at 12 steps recovers that price on these tokens, at 1.5 times the compute.

**Beyond the trained counts the repair was still under way.** $\Delta_{24}$ and $\Delta_{32}$ fell at every probe of the run (§4.2). The whole stack's per-layer flow at 4 and 8 substeps per layer probes the same territory, and there the probe's penalty grows with the substeps instead of settling (§4.3).

**What follows, under the plan's rule.** VB1 and VB4 hit. In the plan's words, variable steps repair the drift cheaply. A variable-step decay branch from step 84,500 to 130,000 (45,500 steps) then gives a 2B variable-step model to score against FL1 to FL5 and CP1, at about half the cost of the variable-step arm from scratch. The author chooses between the two (plan §4.4). The probe's full checkpoint `_step84500_probe_stop.pt` is the branch point. It is also the continuation point the plan names for the 4B arm (plan §4.3). VB5's miss says the branch alone may not bring every layer onto its flow. Layer 2's order and the median gap are what remain, the per-layer gaps that the targeted-substep probe (plan §4.5) trains directly.

**The choice waits for the LayerNorm investigation** (the author, 2026-12-10; [../layernorm/README.md](../layernorm/README.md)). Its plain arm, SR2-NP-L8-LN0, keeps the projection at layer 0 and removes it at layers 1 to 7, the layers where VB5 misses. Layer 0's repair also bears on it: one of its two candidate causes above is the radial direction the projection removes. If the plain arm holds, the 2B variable-step model is built on it, from the start; a decay branch from this probe continues a model trained with the projection at every layer.

## 6. Limits

- **The calls were confirmed after the scores.** They were proposed on 2026-12-08, the probe launched before the author confirmed them, and the author confirmed them on 2026-12-10. They were written before any of the probe's checkpoints was read. VB4 comes from the training log, which the author saw as it ran.
- **One seed, one branch point,** in the stable phase. The decay that follows step 84,500 changed the trunk's readings (its best checkpoint against its step-84,500 snapshot, §4.4 and §4.5); a decay branch may change the probe's.
- **One batch set.** Readings 1, 2 and 4 use Cell 6b-7's batches. At 0.53B the per-layer flow on fresh batches differed from these by up to 0.025 nats ([Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md), §7). Reading 3 uses 2,048 tokens.
- **The trunk's step-84,500 file is a weights snapshot.** It is the trunk at the same step. From step 75,000 on the two models saw the same training batches and differ by the draw of $N$, which changes the gradients.
- **No step count of 6** was read for the whole stack, so C2's convergence part could not be scored (§4.3).

## 7. Files

**Results.**

- The probe's folder `notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_vs8-12-16_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/` holds:
  - `vs_probe_paired_evals.json`: the paired evaluations, the scored and adaptation means, Cell 6's refinement course;
  - `refinement_flow_confirmation_sr2-np-l8-2b-vs-step84500-g3.json` and `-flow.json`: readings 1 and 2;
  - `refinement_flow_confirmation_sr2-np-l8-2b-vs-layers-step84500.json`: reading 4;
  - `flow_l8_2b_vs_step84500.json`: reading 3;
  - each `.json` with its `_output.txt`.
- The trunk's folder (the same tag without `vs8-12-16_`) holds the trunk's step-84,500 counterparts, with `trunk` in the name.

**Commands.** From `notebooks/conservative_arch/scaleup/debug`, with `OUT` an output folder, `F` the run folder in `~/Downloads` and `C` the checkpoint file in its `checkpoints/`:

```bash
python3 refinement_flow_confirmation.py OUT $F owt ckpt=$C name=<stem>-g3 micro=1 threads=6 factors=1,1.5,2,3 walks=trained detach
python3 refinement_flow_confirmation.py OUT $F owt ckpt=$C name=<stem>-flow micro=1 threads=6 factors=1,2,4,8 walks=flow detach
python3 template_depth_test.py OUT $F name=<stem> flowonly=1 mapchange=1 threads=6 ckpt=$C
python3 refinement_flow_confirmation.py OUT $F owt ckpt=$C name=<stem>-layers micro=1 threads=6 walks=none sub=8 flowlayers=0/1-7 detach
```

Readings 1, 2 and 4 take 19 to 48 minutes each, and reading 3 about 13.

**Figures.** `companion_notes/figures/variable_step_probe/`, made by `companion_notes/figures/_make_variable_step_probe_figs.py`.

**Notebook.** `scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`, Cell 0 options `VARIABLE_STEP_COUNTS`, `PROBE_MAX_STEPS` and `SNAPSHOT_STEPS`.
