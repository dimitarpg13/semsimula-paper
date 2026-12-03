# The Per-Layer Flow Test (FLOW-C)

**Status 2026-12-02: method note for FLOW-C, the [per-layer flow](#n-per-layer-flow) test on [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s fixed evaluation batches.** FLOW-C was pre-registered and first scored on 2026-10-09, on SR2, F3.1 and PM1 ([Refinement_Invariance_Tests.md](Refinement_Invariance_Tests.md); the registration text is §5.19 of the ladder protocol at commit `0e3e3f2`). `refinement_flow_confirmation.py` now prints the label FLOW-C for any run on those batches. Its replication on fresh batches, FLOW-R, has its own note with the same structure, [The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md). A naming warning: FLOW-C's pre-registered calls are labelled C0 to C5. They are not the per-layer and whole-stack criteria C1 and C2 of [Near_Flow_Criteria.md](Near_Flow_Criteria.md), which use FLOW-C's readings. Since 2026-12-02 the per-layer flow takes the exactly integrated wells live, re-taking their quadratic and occupation at every substep (§2.2, §3.7); the readings of models with exact wells made before then froze them and have been repeated with them live ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md), §6.1), and PM1's registered reading has a reading with its occupation live beside it (§6).

**In brief.**
- **The question.** [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) of Cell 6b-7 cuts the trained depth into more, smaller steps of the trained layer and finds that every ladder model gets worse as the steps get finer. That rules out the trained step being a sample of the ODE Gate 3 refines. FLOW-C asks whether it is a sample of a different, explicitly defined ODE: the per-layer flow (§1).
- **The per-layer flow.** Within each trained layer, the context and the low-rank quadratic of the potential are taken once, at the layer's entry. The damped motion is then integrated in $k$ substeps, with the remaining force applied as kicks at the current state, and one LayerNorm projection at the layer's end. For models with exact wells the wells' quadratic and occupation are re-taken at every substep, as the trained step takes them once per layer. At $k = 1$ it is the trained model, bit for bit (§2, §3.7).
- **The readings.** The penalty, in nats, of the stack of per-layer flows against the trained model at $k = 1.5$ to 8 substeps per layer; the same for the as-trained walk; and the [kick share](#n-kick-share), the part of each trained step that the remaining force carries. Exact checks run first (§4).
- **What decides.** The penalty must stop changing as $k$ grows (the flow exists and the trained step samples it), its limit must be small, and the kick share must be material, so that the convergence is not by construction (§3).
- **What it found.** SR2's per-layer flow settles 0.129 nats from the trained model; F3.1's does not settle; PM1's diverges. SR2-NP-L8, at eight layers, settles 0.200 nats away by three substeps per layer, and most of that distance is its first layer; L8-PMX-K16-NP, the same model with 16 exactly integrated wells, settles near 0.43 nats, twice SR2-NP-L8's distance, an excess that forms late in training as its kick share grows. Under the earlier definition, which froze the wells' occupation at a point that moves with the number of substeps, it rose at first order past 0.82 nats and failed the criterion (§3.7, §6).

## Contents

- [1. The problem](#1-the-problem)
- [2. Definitions](#2-definitions)
- [3. Analysis](#3-analysis)
- [4. The experiment](#4-the-experiment)
- [5. The pre-registered calls](#5-the-pre-registered-calls)
- [6. Readings on Cell 6b-7's batches](#6-readings-on-cell-6b-7s-batches)
- [7. Limits](#7-limits)
- [8. Files](#8-files)

## 1. The problem

The book's first claim is that the conservative model's depth is a continuous flow: each layer is one step of an integrator of an explicit ODE, so the trained stack should be a coarse sample of a curve, and refining the steps should approach that curve rather than leave it. The property is called refinement readiness, (R).

[Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) tests (R) in the most direct way. It keeps the total depth time $T$ fixed, walks it in $N \gt L$ steps of the trained layer step, and reads the perplexity. On every ladder model the perplexity rises with $N$: the stack is a sequence of maps, not a sampled flow, under that refinement ([Composing_Single_Layer_Inferences_Flow_or_Maps.md](../Composing_Single_Layer_Inferences_Flow_or_Maps.md), §8).

That walk, though, changes more than the step size. It recomputes the context and the potential's quadratic at every step and applies LayerNorm after every step, so it refines an ODE in which those quantities vary continuously within a layer. The trained model never sampled that ODE. A diagnostic on four batches on 2026-10-09 found that freezing three quantities per layer made SR2's refinement converge ([Refinement_Invariance_Tests.md](Refinement_Invariance_Tests.md)). FLOW-C is the full test of that definition: all twelve evaluation batches, step counts up to eight per layer, a control model, a model with wells, and a measurement of how much of the step the convergence actually tests.

## 2. Definitions

### 2.1 Depth time and step counts

The model has $L$ trained layers, each a step of length $\Delta t$, so the stack covers the depth time $T = L \Delta t$ ($T = 8$ on the ladder: $\Delta t = 4$ at $L = 2$, $\Delta t = 1$ at $L = 8$). A refined walk takes $N$ steps of length $T/N$ and $k = N/L$ is the number of steps per trained layer. Under [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s `hold` policy step $j$ of $N$ uses the weights of layer

$$\ell(j) = \min\big( \lfloor jL/N \rfloor, L - 1 \big).$$

The scripts read $N = fL$ for $f$ in 1, 1.5, 2, 3, 4, 6 and 8; at $L = 2$ these are the original $N$ = 2, 3, 4, 6, 8, 12 and 16.

<a name="n-per-layer-flow"></a>

### 2.2 The two walks

Within a layer the state of a token is its position $h$ and velocity $v$, carried as the previous position $h - v \Delta t$ (`parf/cfc_baoab.py`, `encode_velocity`). The layer step is the integrator's palindromic splitting: an exact half step of the linear damped motion (drift, friction and the low-rank quadratic of $V_\theta$), a kick by the remaining force, another exact half step, then LayerNorm ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §3.1).

**The as-trained walk** ([Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s `_fom_stack`, policy `hold`) takes the $N$ steps as full layer steps of length $T/N$: each recomputes the context $\xi$ and the quadratic from the current state, and each ends with LayerNorm. [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) is this walk.

**The per-layer flow** takes the same $N$ steps with three switches on (`refinement_ln_linearisation_split.split_stack`):

- **LayerNorm once:** the projection runs only at the end of a trained layer's share of the steps (`ln_once`);
- **quadratic frozen:** $V_\theta$'s low-rank quadratic (its factor $G$, hence its modes $U$ and stiffnesses $\kappa$) is taken at the share's first substep (`freeze`);
- **context frozen:** the context $\xi$, which feeds $V_\theta$'s wells and the pair force, is taken at the share's first substep (`xi_freeze`).

Models with wells (§4.2): PM1 freezes the occupation $\varphi$ at the share's first force evaluation (`phi_freeze`), the token's own overlap staying live. For the exactly integrated wells the per-layer flow takes the wells live: their quadratic, with its linearisation point, and the occupation are re-taken at every substep, as the trained step takes them once per layer (since 2026-12-02, §3.7). Before, it froze the quadratic at the share's first substep and the occupation at the share's first force evaluation, the first substep's midpoint (`pmq_freeze`; the option `wells=frozen` keeps that definition, §4.5). The force in every kick is always the real one at the current state. At $N = L$ the per-layer flow is the trained model exactly. Write $\Phi_{\ell}^{(k)}$ for layer $\ell$'s map under the per-layer flow at $k$ substeps.

![One layer's share of depth time under the trained step, the as-trained walk and the per-layer flow at four substeps; right, the depth time each layer receives under the hold policy at 1.5 and 2 steps per layer](../figures/per_layer_flow_test/plf_walks.png)

### 2.3 The penalty

For an evaluation set of $B$ batches, with $\ell_b(N)$ the mean next-token loss of batch $b$ under a walk of $N$ steps,

$$\mathcal{L}(N) = \frac{1}{B} \sum_{b=1}^{B} \ell_b(N), \qquad P(N) = \mathcal{L}(N) - \mathcal{L}(L),$$

in nats; $P(N) = \ln(\text{PPL at } N) - \ln(\text{PPL at } L)$. Write $P_k$ for the [per-layer flow](#n-per-layer-flow)'s penalty at $k = N/L$, so $P_1 = 0$. The batches are the same at every $N$, so differences between step counts are paired.

<a name="n-kick-share"></a>

### 2.4 The kick share

At the trained $N = L$ each layer step of the first batch is captured, then replayed from its captured inputs twice: once as is, and once with the kick set to exactly zero (`force_clamp_max = 0` clamps the kick and only the kick). With $h_{\text{in}}$ the input, $h_{\text{out}}$ the output and $h_{\text{nk}}$ the output without the kick, the kick share of a token is

$$\kappa = \frac{\lVert h_{\text{nk}} - h_{\text{out}} \rVert}{\lVert h_{\text{out}} - h_{\text{in}} \rVert},$$

reported as the median and 90th percentile over the batch's 2,048 tokens, per layer, with the same ratio for the velocity.

### 2.5 The evaluation batches

FLOW-C uses [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches: twelve batches of four sequences of 512 tokens, 24,576 tokens, drawn by `get_batch` (`notebooks/conservative_arch/data_module.py`) from the validation tokens with `numpy.random.default_rng(20260920)`. `get_batch` picks each sequence's start uniformly over the validation stream, so sequences can overlap. The validation stream is the harness's 2,000,000-token OpenWebText file (`openwebtext_val_2M.npy`) for OpenWebText models and the 2,000,000-token code file for code models. They are the same batches Cell 6b-7 evaluates in Colab, so the as-trained column reproduces the notebook's [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates).

## 3. Analysis

### 3.1 What the as-trained walk refines

As $N$ grows, the as-trained walk recomputes $\xi$ and the quadratic at intervals $T/N \to 0$ and projects onto the LayerNorm sphere at the same intervals. If it converges at all, its limit is an ODE whose context and stiffness follow the state continuously within a layer, and whose motion is held to the sphere at every instant rather than returned to it once per layer. The trained step samples neither: it sees one context and one quadratic per layer and is projected once per layer. A rising [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) penalty therefore says that the trained step is not a sample of that continuous ODE. It says nothing about whether the step samples another one.

### 3.2 Why the three switches act together

The diagnostic of 2026-10-09 put each switch on alone and in combination, on four batches (penalty in nats; [Refinement_Invariance_Tests.md](Refinement_Invariance_Tests.md)):

| switches | SR2, 3 steps | SR2, 4 steps | SR2, 8 steps |
| --- | ---: | ---: | ---: |
| none (as trained) | 0.421 | 1.029 | 2.219 |
| LayerNorm once | 0.540 | 0.421 | 1.138 |
| quadratic frozen | 2.919 | 2.779 | 2.280 |
| context frozen | 0.536 | 1.443 | 2.420 |
| all three | 0.331 | 0.269 | 0.143 |

Freezing the quadratic alone is the worst choice. The frozen quadratic is a local model of $V_\theta$ around the layer's entry state; projecting after every substep moves the state along the sphere, out of the region where that model holds, while the kick, evaluated at the live state, no longer matches the frozen part. With LayerNorm once and the context frozen as well, the layer becomes one piecewise-autonomous ODE: fixed coefficients within the layer, a projection and a change of coefficients at its boundary. That is the framework's reading of a layer as a fixed potential over its depth interval.

### 3.3 Convergence and what the limit means

Within a layer the splitting's error comes only from the kick: the linear part is integrated exactly, and the local error of one substep of length $\tau$ is of order $\tau^{3}$, made of commutators that all contain the kick's vector field ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.1). Over $k$ substeps of $\tau = \Delta t / k$ the layer's error is of order $k^{-2}$, so once $k$ is in the asymptotic range

$$P_k = P_{\infty} + \frac{c}{k^{2}} + O(k^{-3}), \qquad k \ge 2 .$$

$P_{\infty}$ is the loss of the exact [per-layer flow](#n-per-layer-flow) minus the loss of the trained model. It need not be zero, and a well-trained model should not be expected to give zero: training optimised the coarse step at $k = 1$, not the flow, so $P_1 = 0$ is not on the curve above. The useful statement is that $P_k$ stops changing, and at what level. FLOW-C's call C2 was written for a penalty falling toward zero and missed for that reason, although SR2's penalty had settled (§5).

### 3.4 When the convergence is by construction

If the remaining force were zero, every substep would be an exact flow of a frozen linear system, the substeps would compose exactly, and $P_k$ would be 0 at every $k$: convergence without any test. The test bites only on the kick. The [kick share](#n-kick-share) $\kappa$ of §2.4 measures how much of the trained step the kick carries; at leading order the step's distance from its flow is $\kappa$ times a sixth of the remainder's relative change over the step ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.1). FLOW-C called a median $\kappa$ of at least 0.10 at every layer the threshold below which the convergence is mostly by construction.

### 3.5 Step counts that are not refinements

With an integer $k$ the `hold` policy gives every layer $k$ substeps of $\Delta t / k$, a refinement. At $N = 1.5L$ it does not: for even $L$ it gives the even layers two steps and the odd layers one, each of length $2 \Delta t / 3$, so the even layers run for $4/3$ of their trained time and the odd layers for $2/3$ (the figure above, right). The penalty at $k = 1.5$ measures how the stack tolerates depth time moved between layers, not discretisation, and it is left out of every convergence reading.

### 3.6 A dip at three substeps

On most two- and four-layer second-order models the penalty at $k = 3$ is lower than at $k = 2$ and at $k = 4$, and the curve is flat from $k = 4$ (SR2: 0.237, 0.101, 0.127, 0.129, 0.129 at $k$ = 2, 3, 4, 6, 8). The first-order models do not show it, and of the eight-layer models only L8-PMX-K16-NP does, the one far from its flow. One candidate, not tested: with an odd $k$ one substep's kick falls at the layer's midpoint, where the trained step's single kick falls, so the odd refinements share the trained step's most heavily weighted force evaluation. The analysis of the dip across all arms is in the [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md) note, §3.4.

### 3.7 Where a frozen quantity is taken

A frozen quantity has to be taken at a point that does not move with $k$; otherwise the equation the flow integrates changes with $k$. The context and $V_{\theta}$'s quadratic are taken at the share's first substep, at the layer's entry state $h_{\mathrm{in}}$, for every $k$. The wells' occupation $\varphi$, the strict-past Poisson mean that weights each well (`poisson_mode_occupation` in `parf/model_parf_multixi.py`), was taken at the share's first force evaluation. In the splitting of §2.2 that is the first substep's midpoint, reached from $h_{\mathrm{in}}$ by an exact half step of length $\Delta t / (2k)$. To first order in the substep,

$$\varphi_{\mathrm{frozen}}(k) = \varphi(h_{\mathrm{in}}) + \frac{\Delta t}{2k} \dot{\varphi}(h_{\mathrm{in}}) + O(k^{-2}),$$

with $\dot{\varphi}$ the occupation's rate of change along the motion. The vector field of the flow then changes with $k$ by a term of order $1/k$, and the penalty approaches its limit as $P_k = P_{\infty} - c/k$, not as the $k^{-2}$ of §3.3; $c$ grows with how fast the state moves within the layer. As $k$ grows, the frozen definition tends to the flow with $\varphi$ held at $\varphi(h_{\mathrm{in}})$ over the whole layer. The midpoint had been chosen so that the flow at $k = 1$ is the trained model, whose kick takes $\varphi$ at the step's midpoint.

Taking the wells live keeps both properties. At $k = 1$ each substep is the trained step, so the flow is the trained model. At every $k$ the wells' force, and the occupation in it, belong to the current state, as the kick already does for $V_{\theta}$'s force, so the equation does not change with $k$. Each substep linearises the wells at its own start and integrates that quadratic exactly with $V_{\theta}$'s, and the rest of the wells' force goes into the kick at the substep's midpoint, as in the trained step. Check 3 of §4.3 counts one wells' quadratic per substep; check 4 compares the flow with the model's own `substeps_per_layer`, run with a flow context that keeps the context and $V_{\theta}$'s quadratic but neither the wells' quadratic nor the occupation (`WellsLiveCtx` in `refinement_flow_confirmation.py`).

On L8-PMX-K16-NP, on these batches, the two definitions give, in nats:

| substeps per layer | 2 | 3 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| wells live | 0.616 | 0.401 | 0.420 | 0.423 | 0.424 |
| wells frozen (before 2026-12-02) | 0.857 | 0.706 | 0.771 | 0.803 | 0.819 |

Frozen, the changes from four to six and from six to eight substeps are 0.032 and 0.016 nats, their ratio 0.49 is that of first-order convergence, a first-order fit puts the limit near 0.86, and the criterion fails. Live, the changes are 0.0029 and 0.0013, the criterion holds with a margin of about seven, and the limit is near 0.43 ([L8_PMX_K16_NP_Standard_Cells.md](L8_PMX_K16_NP_Standard_Cells.md), §3.1). A small term of first-order shape remains (ratio 0.46, $c$ about 0.03 against 0.38 frozen); its source is not identified.

The live definition was adopted on 2026-12-02 for every model with exact wells. The readings made before then are repeated with it: L8-PMX-K16-NP on [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md)'s batches (done: 0.400 nats at eight substeps per layer, converging, [L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md)), and the two-layer models with exact wells, all read on FLOW-R's batches only (PMX, PMX-K16, PM2-PMX16, PM2-CODE and the five FO-b models with exact wells; done: none converges with the wells live, PMX-K16 included, which passed with them frozen, and three of the four second-order ones miss only on the change from four to six substeps, where each substep is a whole unit of depth time; FLOW-R note, §6.1). The FO-b step evaluates the wells' force after a half-step relaxation from the substep's start, so its frozen occupation moved with $k$ in the same way. The frozen outputs stay on disk under their names; the live ones carry the suffix `-wellslive`, and the figures use a model's live reading wherever it has one. PM1 freezes its occupation through `phi_freeze` at the same kind of point. Its pre-registered reading (C5) stands as scored; a reading with the occupation live (`wells=live` on the `pm1` kind, whose default stays frozen) sits beside it in §6, and moves further from the trained model: 5.74 nats at eight substeps per layer against 5.33.

## 4. The experiment

### 4.1 Data and walks

- **Data:** [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s twelve batches (§2.5).
- **Walks:** the as-trained walk and the [per-layer flow](#n-per-layer-flow) at $N = fL$, $f$ in 1, 1.5, 2, 3, 4, 6, 8, policy `hold`, $T$ fixed.
- **Kick share:** on the first batch at $N = L$ (§2.4).
- **Penalty:** $P(N) = \mathcal{L}(N) - \mathcal{L}(L)$ for each walk (§2.3).

### 4.2 Model kinds and what the flow freezes

The third argument of the script names the kind; it selects how the model is rebuilt and what the [per-layer flow](#n-per-layer-flow) freezes beyond the quadratic and the context.

| kind | models | also frozen per layer | checked against the model's own `substeps_per_layer` |
| --- | --- | --- | --- |
| `f31` | F3.1 (split stiff-mode step) | nothing | no |
| `sr2` | SR2 (exact damped stiff-mode flow) | nothing | no |
| `pm1` | PM1 (Poisson-mode wells, split) | the occupation, the token's own overlap live | no |
| `pmx` | PMX and its well-count siblings | nothing: the wells' quadratic and occupation are re-taken at every substep (with `wells=frozen`, both per layer, §3.7) | yes |
| `fob` | FO-b-OWT (first-order gradient flow) | nothing; no velocity is carried | yes |
| `fob-pmx` | FO-b-PMX and siblings | as `pmx`, first-order | yes |
| `sr3` | SR3-crit (critically damped stiff modes) | nothing | yes |
| `gzh` | D2 (learned damping ratio) | the quadratic only; the damping ratio is recomputed each substep | yes |
| `sr2-ts`, `fo-ts` | SO-TS, FO-TS (TinyStories) | nothing; FO-TS resets the velocity at each layer's start | FO-TS only |
| `code` | any code arm, of any depth, rebuilt from its folder's tag | as `pmx` when the tag carries the wells | yes |
| `owt` | any OpenWebText ladder model, of any depth, rebuilt from its folder's tag | as `pmx` when the tag carries the wells | yes |

### 4.3 Checks before any number is read

The checks run on two sequences of 256 tokens from the first batch. Any failure stops the script.

1. **The as-trained walk is [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s:** with the switches off, the loop reproduces `_fom_stack` at $N = L$ and $L + 1$; largest logit difference 0.
2. **The [per-layer flow](#n-per-layer-flow) at $N = L$ is the trained model:** largest logit difference 0.
3. **Each frozen quantity is computed once per trained layer** at $N = 4L$: the counts of fresh quadratics, contexts (and occupations) equal $L$; the wells' quadratics, live, number one per substep, $4L$ (one per trained layer, $L$, with `wells=frozen`).
4. **An independent implementation agrees** (the kinds marked yes above): the per-layer flow at $N = 4L$ against the model's own inference switch `substeps_per_layer = 4`; relative logit difference below $10^{-5}$, 0 in every run so far. With the wells live the model's path runs with a flow context that keeps neither the wells' quadratic nor the occupation (`WellsLiveCtx`).
5. **The kick replay is faithful:** each captured layer step, replayed with the normal clamp, reproduces its captured output; difference 0.
6. **With `flowlayers=`** (only some layers on their flow): no layer flowed reproduces the trained model; every layer flowed reproduces the per-layer flow at $N$ equal to the substeps times $L$; and where the step length changes between a flowed layer and a trained one, the velocity decoded on the two sides agrees to a relative $10^{-5}$.

### 4.4 Outputs

`OUT/refinement_flow_confirmation_<name>.json` and `_output.txt`, where `<name>` is the `name=` option (default: the kind) and a [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md) run adds `_seed<seed>`. The JSON holds:

- `kick_share`: per layer, `h_share_median`, `h_share_p90`, `v_share_median` and the replay difference;
- `gate3`: for each walk (`as trained`, `per-layer flow`), $\mathcal{L}(N)$ in nats keyed by $N$;
- `options`: for a model with exact wells, `wells` (`live` or `frozen`), and `detach`; outputs before 2026-12-02 have none and froze the wells;
- `flowlayers` (with that option): the substep count, the trained loss, and per group its layers, its loss and the number of batched mode solves that needed the SVD fallback (§4.5).

### 4.5 Options

| option | what it does |
| --- | --- |
| `seed=<int>` | draw the twelve batches with this seed instead of 20260920 and run the as-trained walk at N = L and 4L only: [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md) |
| `ckpt=<file>` | a checkpoint in the run folder's `checkpoints/` other than the best one |
| `name=<stem>` | the output's stem suffix |
| `micro=<k>` | evaluate each four-sequence batch as forwards of k sequences and average; peak memory scales with k |
| `threads=<n>` | torch threads (code and owt kinds) |
| `factors=<f,...>` | restrict N = fL to these factors |
| `walks=flow` or `walks=none` | run only the [per-layer flow](#n-per-layer-flow), or neither walk (with `flowlayers=`) |
| `flowlayers=<g>/<g>/...` | put only the layers of each group on their flow, the others as trained ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.5) |
| `sub=<k>` | substeps per flowed layer with `flowlayers=` (default 8) |
| `wells=frozen` | models with exact wells only: the definition before 2026-12-02, the wells' quadratic frozen at the share's first substep and the occupation at its first force evaluation, the first substep's midpoint (§3.7). The default for these models, `wells=live`, re-takes both at every substep. On the `pm1` kind `wells=live` leaves the occupation live, and the default stays frozen, the definition C5 was registered under |
| `detach` | cut each step's outputs from the graph of the steps before; the values are unchanged (checked bit for bit), and peak memory no longer grows with the number of steps |
| `checks` | run the checks and stop |

The low-rank modes are solved by one batched SVD of a 32 by 32 Gram matrix per token (`cfc_baoab._gram_eigh`), with no fallback, because training recomputes it inside gradient checkpointing. The script wraps it: a batch whose SVD does not converge is solved again matrix by matrix through `cfc_baoab._psd_eig_desc`, which returns the SVD's result bit for bit wherever it converges and uses `eigh` for each failing matrix alone. The output counts the fallbacks.

### 4.6 Cost and how to run

One job at a time on the CPU. Recorded peaks and times: SR4a-CODE, two layers, [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md), 33.0 GB and 25 minutes; at eight layers with `micro=1`, L8-CODE 26.5 GB and 1.8 hours, K2-L8-CODE 51.6 GB and 1.2 hours (both FLOW-R), and SR2-NP-L8's per-layer split, eleven sets of layers, 30 to 32 GB and about 95 minutes. L4-CODE peaked at 52 GB at the default of four sequences per forward. Without `detach` a forward keeps every step's graph and the peak grows with $N$: L8-PMX-K16-NP reached 51 GB in FLOW-C and 45 GB in FLOW-R; with `detach` and the wells live, [per-layer flow](#n-per-layer-flow) only, 13.4 GB in 2.0 hours. From `notebooks/conservative_arch/scaleup/debug`, with `F` the run folder in `~/Downloads`:

```bash
python3 refinement_flow_confirmation.py OUT $F owt name=<stem> micro=1 threads=6 detach                 # FLOW-C, both walks
python3 refinement_flow_confirmation.py OUT $F owt name=<stem> micro=1 threads=6 checks                 # the checks only
python3 refinement_flow_confirmation.py OUT $F owt name=<stem> micro=1 threads=6 detach seed=20261009   # FLOW-R
```

## 5. The pre-registered calls

Registered on 2026-10-09 before the run (protocol §5.19 at commit `0e3e3f2`), scored the same day on SR2, F3.1 and PM1, each on its best checkpoint. Penalties are in nats and $N$ is at $L = 2$.

- **C0, called 90%:** SR2 as trained reproduces Colab's [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7) within 0.03 nats at $N$ = 3, 4, 8. **Hit:** 0.405, 0.986, 2.110.
- **C1, called 80%:** SR2's [per-layer flow](#n-per-layer-flow) penalty at $N = 8$ is at most 0.25. **Hit:** 0.127.
- **C2, called 65%:** SR2's per-layer flow penalty does not rise from $N = 4$ to 16 (each successive change at most +0.02) and ends at or below its value at $N = 8$. **Miss on the letter:** +0.026 from $N = 6$ to 8, and 0.002 above $N = 8$ at 16.
- **C3, called 55%:** SR2's median [kick share](#n-kick-share) is at least 0.10 at both layers. **Hit:** 0.367 and 0.506.
- **C4, called 65%:** F3.1's per-layer flow does not converge: penalty at $N = 16$ above 0.5 or above its value at 8. **Hit on the letter:** 0.510.
- **C5, called 35%:** PM1's per-layer flow, with the occupation frozen, has a penalty at most 1.0 at $N = 8$. **Miss:** 5.039.

| call | verdict |
| --- | --- |
| C0 | hit |
| C1 | hit |
| C2 | miss |
| C3 | hit |
| C4 | hit |
| C5 | miss |

The decision rule needed C1, C2 and C3 for an (R) claim, so FLOW-C licensed none. SR2's successive changes were −0.136, +0.026, +0.002 and −0.0002 nats: the refined stack had settled at a constant gap, which C2, written for a penalty falling to zero, could not accept (§3.3). The author chose to replicate on fresh batches under a [convergence criterion](The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion) registered before that run: [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md).

## 6. Readings on Cell 6b-7's batches

Penalties in nats against the trained model on these batches, [per-layer flow](#n-per-layer-flow) and as-trained walk, at $k$ steps per trained layer. The [convergence criterion](The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion) is [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md)'s, read in steps per layer: the change from $k = 6$ to 8 at most 0.01 and from $k = 4$ to 6 at most 0.02. The model with exact wells is read with the wells live (§3.7). PM1 is read both ways: its registered reading, and beside it with its occupation re-taken at every force evaluation; the as-trained columns of that row are from the registered run, since that walk does not depend on how the flow treats the occupation.

| model | layers | trained perplexity | flow, 2 per layer | flow, 3 | flow, 4 | flow, 8 | as trained, 2 | as trained, 4 | as trained, 8 | [kick share](#n-kick-share), range of layer medians | converges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SR2 | 2 | 57.59 | 0.237 | 0.101 | 0.127 | 0.129 | 0.986 | 2.110 | 2.650 | 0.37 to 0.51 | yes |
| F3.1 | 2 | 56.30 | 0.911 | 0.530 | 0.616 | 0.510 | 1.555 | 2.275 | 2.528 | 0.42 to 0.78 | no |
| PM1 | 2 | 53.71 | 3.953 | 4.714 | 5.039 | 5.328 | 5.124 | 3.638 | 3.177 | 0.62 to 0.94 | no |
| PM1, occupation live | 2 | 53.71 | 5.288 | 5.440 | 5.618 | 5.743 | 5.124 | 3.638 | 3.177 | 0.62 to 0.94 | no |
| SR2-NP-L8 | 8 | 47.81 | 0.312 | 0.197 | 0.202 | 0.200 | 0.647 | 2.062 | 2.784 | 0.14 to 0.31 | yes |
| L8-PMX-K16-NP | 8 | 46.90 | 0.616 | 0.401 | 0.420 | 0.424 | 2.069 | 2.957 | 3.064 | 0.21 to 0.41 | yes |

![The FLOW-C readings: the penalty of the per-layer flow (solid) and of the as-trained walk (dashed) against the steps per trained layer, log and linear scales](../figures/per_layer_flow_test/plf_flowc.png)

- **SR2 settles; the control does not; the wells diverge.** SR2's per-layer flow is flat from $k = 4$ at 0.129 nats, while its as-trained walk climbs to 2.65. F3.1, which integrates its stiff modes by a split step rather than exactly, does not settle within eight steps per layer. PM1's per-layer flow grows at every $k$, above its as-trained walk from $k = 3$. With its occupation re-taken at every force evaluation (2026-12-03; checks pass, trained loss equal to the registered run's) it lies further out at every $k$ from 2: 5.288 nats at $k = 2$ and 5.743 at $k = 8$, changes of 0.095 and 0.030 from four to six and six to eight. C5 stands as scored, and the live definition does not change the verdict.
- **SR2-NP-L8 settles by three steps per layer** at 0.200 nats, on its best checkpoint (step 31,000). Its kick shares are lower than SR2's, as expected for steps a quarter as long, but at least 0.14 at every layer. The same reading on its earlier checkpoints gives 0.003, 0.010, 0.027 and 0.123 nats at steps 1,500, 3,000, 5,000 and 22,500 ([Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md)). With only some layers on their flow, its first layer carries two thirds of the 0.200 and layers 1 to 4 only 0.010 ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.5).
- **L8-PMX-K16-NP settles, twice as far as SR2-NP-L8.** Eight layers with sixteen exactly integrated wells, best checkpoint at step 31,000; the checks pass, including one wells' quadratic per substep and the agreement with its own `substeps_per_layer`, and its median kick shares are 0.21 to 0.41. Past the dip at $k = 3$ the penalty reads 0.420, 0.423 and 0.424 nats at 4, 6 and 8 steps per layer: changes of 0.0029 and 0.0013, inside the criterion, and a limit near 0.43 nats, twice SR2-NP-L8's. Under the earlier definition, with the occupation frozen at a point that moves with $k$, it rose at first order to 0.819 and failed the criterion (§3.7). Its as-trained walk costs 3.06 nats at 64 steps, against SR2-NP-L8's 2.78. The wells' cells on this checkpoint are read in [L8_PMX_K16_NP_Standard_Cells.md](L8_PMX_K16_NP_Standard_Cells.md). Its split by layer, its earlier checkpoints and FLOW-R with the wells live are read in [L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md). Layer 0 costs 0.169 nats alone, the layers' departures reinforce, and at steps 1,500 to 5,000 it is 4 to 8 times nearer its flow than SR2-NP-L8.

## 7. Limits

- **One batch set.** [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches were used for every [Gate 3](../Refinement_Experiments_and_Variable_Step_Training.md#n-gates) reading in Colab and for the decisions that followed, so a conclusion drawn on them alone risks fitting that sample. [FLOW-R](The_Per_Layer_Flow_Test_on_Fresh_Batches.md) repeats the test on batches drawn with another seed; on SR2 the gap moved from 0.129 to 0.104 nats.
- **Inference only.** Training is unchanged; the [per-layer flow](#n-per-layer-flow) is a property of the trained weights read at inference.
- **The flow is a definition.** Freezing the context and the quadratic per layer is a modelling choice, motivated by the framework's piecewise-autonomous reading and by §3.2. A model can satisfy (R) under this definition and still fail the stricter one Gate 3 tests. The choice can decide the verdict: taking the wells live rather than frozen takes L8-PMX-K16-NP from failing the criterion to meeting it, and PMX-K16, at two layers, from meeting it to missing it (§3.7; FLOW-R note, §6.1).
- **The [kick share](#n-kick-share) is read on the first batch only,** 2,048 tokens per layer.
- **Single seeds.** Every model was trained once.

## 8. Files

- Code: `notebooks/conservative_arch/scaleup/debug/refinement_flow_confirmation.py` (the test, its kinds, checks and options), `debug/refinement_ln_linearisation_split.py` (`split_stack`: the switches, and a schedule of layers and step lengths for `flowlayers=`), `parf/cfc_baoab.py` (the splitting and the velocity encoding), `data_module.py` (`get_batch`), [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7) of `scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb` (`_fom_stack`, `_fom_policy_index`, the batch seed).
- Outputs: each model's results folder under `notebooks/conservative_arch/scaleup/results/`, as `refinement_flow_confirmation_<name>.json` and `_output.txt` (a model with exact wells read again with the wells live: `<name>` ends in `-wellslive`); SR2-NP-L8's in `results/depth_smoothness/sr2np_l8/`, its earlier checkpoints and the per-layer split in `results/depth_smoothness/sr2np_l8_along_training/`.
- Figures: `companion_notes/figures/_make_per_layer_flow_test_figs.py` into `figures/per_layer_flow_test/`; it reads every output above, so a new run appears on the next build.
