# Depth Smoothness: The Matched GPT-2 Against SR2-NP-L8

**Status 2026-12-01: measured (§6). DSM1 to DSM4 and DSM6 hit; DSM5 misses on its bound: SR2-NP-L8's [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) converges, to 0.200 nats above the trained model where the call allowed 0.15. GPT-2 small, a fully trained reference measured without calls, shows the same picture as FF14 (§6.6). FF14-2B, the same transformer at 2.13B tokens, read on 2026-12-31 without calls, shows it again (§6.7).**

## 1. The question

A geodesic of a smooth metric is a smooth curve, and a curve with a corner is not a geodesic. The geodesic readings of the conservative models, and any depth-geodesic reading of a transformer, therefore need a depth trajectory that samples a smooth flow. For a stack of eight layers this is a measured property: a finite set of states always lies on some smooth curve, so the question is how close the trained steps lie to a smooth flow, at the step size they were trained at.

None of the papers in [Transformers_as_Dynamical_Systems.md](Transformers_as_Dynamical_Systems.md) measures this on a trained transformer. Sander, Ablin and Peyré (2022) bound the distance between a residual network and the equation that interpolates its residual functions in depth by a constant times the step (their Proposition 1); the bound is tight and does not shrink with depth unless the residual functions change smoothly from layer to layer. A transformer whose layers are initialised independently has no such guarantee. On the conservative side, SR2-NP-L8 samples a smooth path inside each layer ([SR2_NP_L8_Template_Battery_Results.md](../semantic_templates/SR2_NP_L8_Template_Battery_Results.md), §4.5), and every model trained at one step count that has been measured fails whole-stack refinement (book §7a). Its own layers are not autonomous either: $V_{\theta}$'s wells are shared by the layers, but each layer adds its own learned depth code to the context, drawn independently per layer at initialisation (`depth_code` in `parf/model_aniso_gaussian_vtheta.py`).

One reading of each side already exists. The forecastability test CG3 ([Cell 6b-10](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-10), book §18, subsection "The replay instrument and the forecastability test") compares successive steps along depth: the tangential direction coherence of successive steps is $+0.195$ for the matched eight-layer GPT-2 (the W2 configuration on its cosine schedule) and $+0.833$ for SR2-NP-L8, and the error of forecasting the next step from the last is 1.314 against 0.572, where $\sqrt{2}$ is the value for unrelated steps ([SR2-NP-L8's model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2), "The trajectory against GPT-2 at the same depth"). [Cell 6b-7](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) on SR2-NP-L8 costs $+0.282$ nats at 12 steps, 1.5 per trained layer (the same card).

This note measures both models the same way, at equal depth, width and tokens, and extends those readings to the flow each step samples, the change of the layer maps along depth, and refinement over a range of step counts.

## 2. Models and data

- **SR2-NP-L8**: the conservative model, $L = 8$, $d = 384$, no pair force, trained on 532M OpenWebText tokens; its best checkpoint.
- **FF14**: the matched GPT-2, $L = 8$, $d = 384$, six heads, feed-forward width 5,376, untied, 76.6M parameters, the same tokens ([FF14_Parameter_Matched_GPT2.md](../depth_ladder/FF14_Parameter_Matched_GPT2.md)); its best checkpoint (step 32,500).
- **GPT-2 small** (OpenAI, 12 layers, $d = 768$), from the Hugging Face cache: a fully trained transformer for reference. Descriptive only, no calls.

Two token sets, both from the OpenWebText validation split:

- **Path set**: the 2,048 ordinary-text tokens of `template_depth_test.py` (16 windows of 160 tokens, positions 32 to 159), so that SR2-NP-L8's path readings reproduce §4.5 of the battery note.
- **Perplexity set**: [Cell 6b-7](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s 12 batches of $4 \times 512$ tokens at the cell's own batch seed 20260920, as [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) in the training notebook. ([FLOW-R](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md)'s seed 20261009 runs the as-trained walk at two step counts only, so the full range needs the cell's seed.)

## 3. What is measured

Write $h_{t}^{(\ell)}$ for the state of token $t$ entering layer $\ell$, for $\ell$ from 0 to $L$ (the last one leaves the last layer, before the final LayerNorm), and $\Phi_{\ell}$ for layer $\ell$'s map, which takes the states entering layer $\ell$ to the states entering layer $\ell + 1$ for the whole sequence. For GPT-2 the state is the residual stream and $\Phi_{\ell}$ is the pre-LN block. For SR2-NP-L8 the state is the position after the layer's LayerNorm, the layer also carries a velocity, and $\Phi_{\ell}$ is the trained layer step.

### 3.1 How the path turns

The displacement of layer $\ell$ is $D_{t}^{(\ell)} = h_{t}^{(\ell+1)} - h_{t}^{(\ell)}$. Two readings per layer, medians over the path set:

$$c_{\ell} = \cos\big(D_{t}^{(\ell)}, D_{t}^{(\ell+1)}\big), \qquad s_{\ell} = \frac{\lVert D_{t}^{(\ell)} \rVert}{\lVert h_{t}^{(\ell)} \rVert}.$$

A sampled smooth curve turns little from one sample to the next when the samples are dense, so $c_{\ell}$ near 1 is what a smooth path at this resolution gives; $c_{\ell}$ near 0 means each layer moves the state in a direction unrelated to the last. Both are scale-free, which matters because SR2-NP-L8's state is LayerNorm-projected and GPT-2's residual stream grows along depth. For SR2-NP-L8 the displacement is the one `template_depth_test.py` records (the state before the layer-end LayerNorm minus the state that enters), as in the battery note.

### 3.2 How far each step lies from its own flow

The [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) cuts layer $\ell$'s step into $k$ substeps of a $k$-th of its size, with the layer's own parameters, from the trained input $h^{(\ell)}$:

- **GPT-2**: write $A_{\ell}$ for block $\ell$'s attention sub-block and $F_{\ell}$ for its feed-forward sub-block, each with the LayerNorm it reads through. Each substep applies the two with weight $1/k$, attention first, as the block does: first $h \leftarrow h + A_{\ell}(h)/k$, then $h \leftarrow h + F_{\ell}(h)/k$, every token moved together and the attention recomputed from the current states at each substep. This is the Lie–Trotter reading of the block (Lu et al. 2019) with the step $1/k$ written out. At $k = 1$ it is the trained block, bit for bit.
- **SR2-NP-L8**: the per-layer flow of protocol §5.19 as `template_depth_test.py` replays it: substeps of $\Delta t/k$, the context, the low-rank quadratic and the wells frozen at the first substep, one LayerNorm at the end.

With $h_{k}$ the endpoint after $k$ substeps, the flow gap at $k$ is the median over tokens of

$$g_{k} = \frac{\lVert h_{k} - h_{16} \rVert}{\lVert h_{16} - h^{(\ell)} \rVert},$$

and $g_{1}$ is how far the trained step lies from the flow it samples, relative to the length of that flow's displacement. $g_{k}$ should shrink as $k$ grows; if it does not, the layer has no flow to sample.

### 3.3 How much a layer's map changes from one layer to the next

Sander et al.'s constant measures how fast the residual function changes along depth. Weight differences cannot measure it across layers that were initialised independently: hidden units and heads can be permuted without changing the function, so two layers computing nearly the same map can have unrelated weight matrices. The measurement is therefore on the maps, at the same input. With $x^{(\ell)}$ layer $\ell$'s trained input (for SR2-NP-L8 the position, velocity and context together),

$$r_{\ell} = \frac{\lVert \Phi_{\ell+1}(x^{(\ell)}) - \Phi_{\ell}(x^{(\ell)}) \rVert}{\lVert \Phi_{\ell}(x^{(\ell)}) - h^{(\ell)} \rVert},$$

the median over tokens: how different the next layer's step would be from this one's, from the same place, relative to this one's step. For SR2-NP-L8, $\Phi_{\ell+1}$ at $x^{(\ell)}$ is the layer step with layer $\ell + 1$'s depth code (`set_active_layer`), everything else the same. Layers whose maps vary smoothly give $r_{\ell}$ of order $1/L$; unrelated maps give $r_{\ell}$ of order 1. FF14's weight-matrix ratios $\lVert W_{\ell+1} - W_{\ell} \rVert_{F} / \lVert W_{\ell} \rVert_{F}$ are reported as well, as the quantity Sander et al. use, with the permutation caveat.

### 3.4 Whole-stack refinement

The stack is walked in $N = kL$ steps over the same depth, each trained layer taking $k$ of them, for $k$ = 1.5, 2, 3, 4, 6 and 8. The penalty is the logarithm of the ratio of the perplexity at $N$ steps to the trained one, in nats, on the perplexity set. A stack that samples a flow gives penalties that settle as $k$ grows; the volume's [convergence criterion](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion) is a change of at most 0.02 nats from $k = 4$ to 6 and at most 0.01 from 6 to 8.

- **GPT-2, piecewise constant**: each layer's $k$ substeps as in §3.2. GPT-2 has no operation between blocks other than the addition to the stream, so for GPT-2 this is both the whole stack and the [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow).
- **GPT-2, interpolated residual functions**: substep $j$ of layer $\ell$ ($j = 0, \dots, k - 1$, depth $\ell + j/k$) uses $(1 - j/k)$ times layer $\ell$'s sub-block plus $j/k$ times layer $\ell + 1$'s, the last layer held constant: Sander et al.'s interpolation of the residual functions (their Definition 1), which is permutation-free. At $k = 1$ it is the trained model.
- **SR2-NP-L8**: [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) as trained (every per-step operation applied at every step, the `hold` walk) and the per-layer flow, by `refinement_flow_confirmation.py`.

Fractional $k$ ($N = 12$) gives the layers unequal shares, as K2-L8-R6-VS-CODE's walk does.

## 4. Calls

Proposed and confirmed 2026-12-01, before anything was measured. One seed per model.

- **DSM1 (the path turns in GPT-2).** FF14's $c_{\ell}$ is below 0.5 at every pair of successive layers from layer 1 on (six pairs), where SR2-NP-L8 measured 0.79 to 0.96. A replication, not a blind call: CG3 read a tangential coherence of $+0.195$ on the W2 GPT-2. P = 0.80.
- **DSM2 (GPT-2's trained steps lie further from their flows).** The median over layers 1 to 7 of FF14's $g_{1}$ is at least twice SR2-NP-L8's. P = 0.60.
- **DSM3 (GPT-2's maps change from layer to layer).** The median over layers 1 to 6 of FF14's $r_{\ell}$ is at least 0.5, and at least twice SR2-NP-L8's. P = 0.60.
- **DSM4 (GPT-2's stack does not refine).** FF14's piecewise-constant penalty at $k = 2$ is at least 0.3 nats, and under both GPT-2 walks the penalty fails the convergence criterion. P = 0.70.
- **DSM5 (SR2-NP-L8: smooth per layer, a map as a stack).** SR2-NP-L8's [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) as trained costs more than 0.5 nats at $k = 4$, and its [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) meets the [convergence criterion](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion) with a penalty of at most 0.15 nats at $k = 8$. P = 0.65.
- **DSM6 (the margin, like for like).** At $k = 2$, FF14's piecewise-constant penalty (its per-layer flow) is at least three times SR2-NP-L8's per-layer flow penalty. P = 0.65.

DSM1 to DSM4 and DSM6 measure the transformer against the conservative model; DSM5 measures the conservative model against itself. A hit on DSM1 to DSM4 shows that the matched GPT-2's depth trajectory is not a sample of a smooth flow at its trained step; a hit on DSM6 shows by how much more than the conservative model's. A miss on DSM3 for SR2-NP-L8's half (its $r_{\ell}$ not below FF14's) would mean that the depth code makes the conservative model as non-autonomous as the transformer, layer to layer.

## 5. How it is run

On machine A's CPU, one job at a time, at most six threads.

1. **`debug/depth_smoothness.py`** (new), for FF14 and GPT-2 small: §3.1 to §3.4 on the GPT-2 side. Checks first, all exact: the hand-written block reproduces the model's own forward (FF14 through the matched-GPT-2 notebook's model class, GPT-2 small through `transformers`), and $k = 1$ reproduces the trained logits under both walks. Peak memory under 4 GB.
2. **`debug/template_depth_test.py ... flowonly=1`** on SR2-NP-L8: §3.1 and §3.2, reproducing the battery note's numbers, plus §3.3 by a new option that replays each layer with the next layer's depth code.
3. **`debug/refinement_flow_confirmation.py`** on SR2-NP-L8 with a new kind for OpenWebText models of any depth, built from the folder's tag as the `code` kind is, `micro=1`: §3.4. It ran 2 hours 23 minutes at a peak of 34 GB (the L8 code runs had suggested 20 to 27).

Every check passed exactly: for FF14 the hand-written blocks reproduce the model's per-block states and both walks at $N = L$ reproduce its logits; for SR2-NP-L8 the as-trained walk at $N = 8$ and 9 reproduces [Cell 6b-7](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s stack, the [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) at $N = 8$ reproduces the trained model, and at $N = 32$ it reproduces the model's own `substeps_per_layer = 4`, all to a maximum logit difference of 0. The figures are drawn by `figures/_make_depth_smoothness_figs.py`; the outputs are in `scaleup/results/depth_smoothness/`.

## 6. Results

### 6.1 The calls

| Call | Measured on | FF14 | SR2-NP-L8 | Verdict |
| --- | --- | --- | --- | --- |
| DSM1 | cosine of successive displacements, the six pairs from layer 1 | 0.12 to 0.35 | 0.79 to 0.96 | hit |
| DSM2 | median flow gap of the trained step, layers 1 to 7 | 0.373 | 0.092 | hit, 4.1 times |
| DSM3 | median map change, layers 1 to 6 | 1.26 | 0.30 | hit, 4.3 times |
| DSM4 | piecewise penalty at two steps per layer; convergence of both walks | 2.73 nats; neither walk converges | | hit |
| DSM5 | as trained at four steps per layer; [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) at eight | | 2.06 nats; converges, at 0.200 nats | miss: the bound was 0.15 |
| DSM6 | per-layer flow penalty at two steps per layer | 2.73 nats | 0.312 nats | hit, 8.7 times |

Five hits in six, where the stated probabilities add up to four.

### 6.2 The path, each step's flow, and the change of the maps

![Per layer, FF14 against SR2-NP-L8: the cosine of successive displacements, the trained step's flow gap, and the change of the layer map from one layer to the next](../figures/transformer/ds_path.png)

**The path turns at every block of the transformer.** FF14's successive displacements are nearly orthogonal: the cosine is between 0.12 and 0.35 at every pair, 0.19 at the first. Each block moves the residual stream in a direction almost unrelated to the previous block's, which replicates CG3's $+0.195$ on W2 with the parameter-matched GPT-2. SR2-NP-L8's cosines are 0.79 to 0.96. FF14's relative step is 29.4 at block 0, which writes a stream that starts as the small embedding, and 0.24 to 0.96 after it.

**The transformer's trained steps lie far from their flows.** FF14's trained block step lies between 0.34 and 0.81 of the flow's own displacement away from the flow it samples (median 0.37 over blocks 1 to 7). SR2-NP-L8's lies 0.02 to 0.26 away from layer 1 on (median 0.09). Its layer 0, which starts from the embedding, is the exception at 0.35.

**Successive transformer blocks compute unrelated maps.** FF14's map change is 1.16 to 1.60 at every pair. The next block's step, taken from the same input, differs from this block's step by more than the step's own length. Two unrelated steps of equal length differ by the square root of 2, 1.41. The weight matrices tell the same story, with the permutation caveat of §3.3: the Frobenius ratios are 1.19 to 2.33, against 1.41 for independent matrices of equal norm. SR2-NP-L8's map change is 0.20 to 0.37 from layer 1 on, and 0.81 from layer 0 to 1. Maps that vary smoothly in depth would give a value of order $1/L$, here 0.125. SR2-NP-L8's depth code therefore makes successive layer maps differ by a fifth to a third of a step. That is not autonomous, but it is four times closer than FF14's blocks.

### 6.3 How fast each layer's flow converges

![The flow gap against the number of substeps, every layer after the first, both models, with reference slopes 1 and 2](../figures/transformer/ds_flow_order.png)

Fitting

$$g_{k} = a \big(k^{-p} - 16^{-p}\big)$$

to $k$ = 1, 2, 4 and 8 for each layer gives the order $p$:

- FF14: 0.7 to 1.4, and 1.0 to 1.1 at five of the eight blocks.
- SR2-NP-L8: 2.0 to 3.0.

The order belongs to the scheme, not to training. A GPT-2 block cut into $k$ substeps is two forward Euler steps in sequence, which is first order in the substep. SR2-NP-L8's layer step is a symmetric splitting, which is second order: half a kick, the exact harmonic drift of the frozen quadratic, the exact friction step, the drift again, and the other half kick (BAOAB, `parf/cfc_baoab.py`). The exponents above 2 come from the first halving. From one substep to two, SR2-NP-L8's gap falls by a factor of 4.5 to 8.5, more than the factor of 4 that a second-order scheme gives once the step is small. The finding about training is the size of the gap at the trained step, $g_{1}$ (§6.2).

### 6.4 Whole-stack refinement

![The whole-stack penalty against the steps per trained layer, FF14 under both walks and SR2-NP-L8 as trained and per-layer flow; the fractional point hollow](../figures/transformer/ds_refinement.png)

Penalty in nats against the trained step count, at each number of steps per trained layer:

| Walk | 2 steps | 3 steps | 4 steps | 6 steps | 8 steps | Perplexity at 8 steps |
| --- | --- | --- | --- | --- | --- | --- |
| FF14, weights held per block | 2.728 | 4.369 | 4.719 | 4.938 | 5.031 | 6,487 |
| FF14, blocks interpolated | 3.827 | 5.373 | 6.216 | 7.236 | 7.845 | 108,192 |
| SR2-NP-L8, as trained | 0.647 | 1.471 | 2.062 | 2.599 | 2.784 | 773.8 |
| SR2-NP-L8, [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) | 0.312 | 0.197 | 0.202 | 0.201 | 0.200 | 58.41 |

The trained perplexities are 42.37 for FF14 and 47.81 for SR2-NP-L8.

**FF14's blocks each define a flow, but together those flows are not a language model.** With a block's weights held fixed, the block is a vector field and has a flow, and §6.3 shows each block's substeps converging to it. The stack of those flows is the piecewise walk. Its penalty changes by 0.219 nats from four to six steps per layer and by 0.093 from six to eight, against the criterion's 0.02 and 0.01. The changes shrink roughly as $1/k$. If the walk converges at first order, as the per-block gaps do, its limit lies near 5.3 nats, a perplexity near 8,600. The trained transformer is a coarse discretisation far from the flows of its own blocks. Sander et al.'s interpolation of the residual functions does worse: its penalty changes by 1.020 and then 0.609 nats and is still climbing at 7.8.

**Refined as trained, SR2-NP-L8 does not pass, but pays about half what FF14 pays.** With every per-step operation applied at every step, its penalty reaches 2.78 nats at eight steps per layer and is still rising, by 0.19 from six to eight. This matches every model trained at one step count measured before (book §7a): applying every per-step operation at every step changes the model. FF14's walk applies everything at every substep too, since nothing acts between its blocks, and costs 2.73, 4.72 and 5.03 nats at two, four and eight steps per layer, against SR2-NP-L8's 0.65, 2.06 and 2.78.

**SR2-NP-L8's per-layer flows define a language model.** The penalty settles from three steps per layer on: 0.197, 0.202, 0.201 and 0.200, so it changes by 0.001 at each of the criterion's two steps. The limit is a language model at perplexity 58.4, against the trained 47.8. The miss on DSM5 is the size of that limit: the trained step is 0.200 nats better than the flow it samples, where the call allowed 0.15. At like for like, the per-layer flows cost 0.31 nats at two steps per layer against FF14's 2.73, 8.7 times less; at eight steps per layer they cost 0.20 against 5.03, 25 times less.

**The point at 1.5 steps per layer, drawn hollow, is not a refinement.** Each step there is two thirds of a layer's depth time. The even layers therefore run for four thirds of their trained time and the odd layers for two thirds, which reshares depth time between layers instead of integrating it more finely. No call uses that point. SR2-NP-L8's per-layer flow costs 1.108 nats there, against 0.312 at two steps per layer. The model is sensitive to how long each layer's flow runs, much more than to how finely it is integrated.

### 6.5 What the measurements establish

- **SR2-NP-L8 follows a smooth flow, layer by layer.** From layer 1 on:
  - its trained step lies 2% to 26% of a step from the flow it samples;
  - successive steps turn little, with cosines of 0.79 to 0.96;
  - the stack of [per-layer flows](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) converges to a language model 0.20 nats above the trained one.
- **The parameter-matched GPT-2 does not.**
  - Its trained block steps lie 34% to 81% of a step from the flows they sample.
  - Successive steps are nearly orthogonal.
  - Successive blocks compute maps that differ as much as unrelated ones.
  - The stack of its block flows is not a language model at any step count tried: 5.0 nats at eight steps per layer, still rising.
- **Refined as trained, neither passes, and SR2-NP-L8 still pays about half.** With every per-step operation applied at every step, the penalty at four steps per layer is 2.06 nats for SR2-NP-L8 and 4.72 for FF14, and at eight it is 2.78 and 5.03 (7.85 for FF14's interpolated walk); neither settles.
- **Layer by layer, the trained SR2-NP-L8 is a coarse sample of a smooth model.** It lies 0.20 nats from the stack of its layers' flows, which is smooth within each layer, with a LayerNorm projection and a moderate change of the force (a fifth to a third of a step) at each layer boundary. FF14 is not a sample of the stack of its block flows, which is no language model.
- **The scope is narrow.** There is one seed and one checkpoint per model. The path readings use 2,048 tokens and the perplexities 24,576.

### 6.6 GPT-2 small, for reference

GPT-2 small (12 layers, $d = 768$, trained by OpenAI on WebText) was measured the same way, with the same checks passing exactly, as a reference for a fully trained transformer. No calls were set for it. Readings from layer 1 on:

| Reading | GPT-2 small | FF14 | SR2-NP-L8 |
| --- | --- | --- | --- |
| cosine of successive displacements | 0.14 to 0.55 | 0.12 to 0.35 | 0.79 to 0.96 |
| median flow gap of the trained step | 0.354 | 0.373 | 0.092 |
| median map change | 1.18 | 1.26 | 0.30 |
| fitted order of each layer's flow | 1.0 to 1.2 | 0.7 to 1.4 | 2.0 to 3.0 |

**Successive blocks again compute unrelated maps.** The weight-matrix ratios between successive blocks are 1.21 to 1.59; the feed-forward input matrices give 1.36 to 1.42, around the value for independent matrices of equal norm.

**The stack of block flows is again no language model.** GPT-2 small reads perplexity 22.8 on the perplexity set. Its piecewise walk costs 4.03, 4.38, 4.48, 4.55 and 4.56 nats at two, three, four, six and eight steps per layer. That walk nearly settles: it changes by 0.064 and then 0.012 nats, just outside the criterion's 0.02 and 0.01. It settles at a perplexity near 2,170. The interpolated walk heads to the same place, at 4.53 nats at eight steps per layer and still changing by 0.058.

A fully trained, twelve-layer transformer therefore shows what the matched eight-layer one shows. Its blocks each define a flow, the trained blocks lie a quarter to two thirds of a step from those flows, and together the flows do not make a language model.

### 6.7 FF14 at 2.13B tokens

[FF14-2B](../../EXPERIMENTS.md#ff14-2b), the same transformer trained on 2.13B tokens, was measured the same way on 2026-12-31: its best checkpoint (step 130,000), the token sets of §2, and the same checks, which passed exactly. No calls were set for it. It is the transformer's reading beside [SR2-NP-L8-2B](../../EXPERIMENTS.md#sr2-np-l8-2b), the conservative model at the same tokens, whose best checkpoint (step 126,500) was read in [Eight_Layers_at_Two_Billion_Tokens.md](../depth_ladder/Eight_Layers_at_Two_Billion_Tokens.md), §4. The command is `debug/depth_smoothness.py results/depth_smoothness ff14 ckpt=CHECKPOINT name=ff14_2b`, and the outputs are `depth_smoothness_ff14_2b.json` and `depth_smoothness_ff14_2b_output.txt` in `scaleup/results/depth_smoothness/`.

Readings from layer 1 on, as in §6.6:

| Reading | FF14, 0.53B | FF14-2B | SR2-NP-L8, 0.53B | SR2-NP-L8-2B |
| --- | --- | --- | --- | --- |
| cosine of successive displacements | 0.12 to 0.35 | −0.03 to 0.17 | 0.79 to 0.96 | smallest 0.56 |
| median flow gap of the trained step | 0.373 | 0.405 | 0.092 | 0.111 |
| median map change | 1.26 | 1.50 | 0.30 | 0.30 |

Penalty in nats against the trained step count, at each number of steps per trained layer. FF14-2B's trained perplexity on the perplexity set is 36.17 (37.20 on the run's own evaluation). A dash marks a point that was not read.

| Walk | 1.5 steps | 2 steps | 3 steps | 4 steps | 6 steps | 8 steps |
| --- | --- | --- | --- | --- | --- | --- |
| FF14-2B, weights held per block | 1.729 | 3.116 | 3.973 | 4.346 | 4.492 | 4.555 |
| FF14-2B, blocks interpolated | 1.513 | 3.573 | 4.240 | 4.429 | 4.622 | 4.681 |
| SR2-NP-L8-2B, as trained | 0.44 | 0.97 | 2.60 | — | — | — |
| SR2-NP-L8-2B, per-layer flow | — | — | — | — | — | 1.421 |

- **Four times the training tokens did not bring the transformer nearer to a flow.** The piecewise walk costs 3.12 nats at two steps per layer, against 2.73 at 0.53B, and 4.56 at eight, against 5.03: a perplexity of 3,440 beside the trained 36.17. It changes by 0.146 nats from four to six steps per layer and by 0.063 from six to eight, against the criterion's 0.02 and 0.01.
- **The interpolated walk now ends near the piecewise one.** It stands at 4.68 nats at eight steps per layer and still changes by 0.059, where at 0.53B it stood at 7.85.
- **The path turns as much as before, or more.** The cosine of successive displacements is −0.03 to 0.17 from layer 1 on, and −0.10 between blocks 0 and 1. From block 1 on the trained block steps lie 38% to 60% of a step from the flows they sample (82% at block 0). The weight-matrix ratios between successive blocks are 1.28 to 2.82, and 1.28 to 1.57 for the feed-forward input matrices.
- **Beside the conservative model at the same tokens the margin is narrower than at 0.53B.** As trained, SR2-NP-L8-2B's whole-stack penalties are 0.44, 0.97 and 2.60 nats at 1.5, 2 and 3 steps per layer. FF14-2B's are 3.9, 3.2 and 1.5 times those; at 0.53B the ratios were 7.5, 4.2 and 3.0. The stack of SR2-NP-L8-2B's per-layer flows lies 1.42 nats from the trained model (layer 0 alone on its flow costs 1.28), against 4.56 for the stack of FF14-2B's block flows; at 0.53B the two figures were 0.20 and 5.03.
- **Most of the narrowing is on the conservative side.** Its distance from the stack of its flows grew from 0.20 to 1.42 nats, in layer 0, while the transformer's moved by half a nat. A branch of SR2-NP-L8-2B trained at 8, 12 and 16 steps brought that distance from 1.41 to 0.46 nats ([The_Variable_Step_Branch_Probe.md](../depth_ladder/The_Variable_Step_Branch_Probe.md), §4); no transformer trained that way has been read ([Variable_Step_Transformer_Contrast.md](../depth_ladder/Variable_Step_Transformer_Contrast.md)).
- **The scope is as narrow as in §6.5.** There is one seed and one checkpoint per model, the two best checkpoints lie at different steps, and the two runs start from different random weights.
