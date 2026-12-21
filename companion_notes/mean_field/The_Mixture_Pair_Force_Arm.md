# The Mixture Pair Force Arm

**What this note is.** The code of the GPU arm that [KM-R2](Random_Features_for_the_Kernel_Mean_Field_Mixture.md) chose, its checks, and the short GPU probe that sets the two choices no CPU test can make: the distance projection and the starting values. The arm trains F3.1's recipe with the router of the pair force dropped. In its place is a mixture of three Gaussian terms over every earlier token, each term carried by one fixed draw of 256 random features. (Written 2026-12-19.)

**Status 2026-12-19: the probe has run and the arm is training.** The field is `cfg.vphi_field = 'mixrff'` in `parf/model_parf_multixi.py`. All 22 CPU checks pass on F3.1's step-500 checkpoint (§5). Every routed arm is unchanged, bit for bit (§5.3). The probe, Cell 6b-18 of the ladder notebook, ran on a Colab A100 under the pick rules of §6.4: it keeps Cell 0's projection and starting values, and at 2,000 steps the mixture ties the routed force at 0.74 times its step time (§6.6). The arm, F3.1's recipe with the mixture, started the same day, with its calls set before any result (§7.1). Three more arms follow, chosen by where the routed force earned its value against a twin trained without it (§7.2). The CPU checks pass on both of their recipes as well.

**Status 2026-12-20: the arm has finished, and all six of its calls hit** (§7.1). It settles at 57.91 against F3.1's 57.76, earning back 0.95 of the pair force's value, at 0.75 times the routed force's step time and 0.70 times its peak memory. FO-b-PM2-CODE-mix, the first of the three arms of §7.2, is training.

**Status 2026-12-21: all four arms have finished.** SR2-mix, the last, settles at 58.08, within 1% of SR2-NP's 58.51 as SM1 called, and ahead of both SR2 and SR2-NP at every evaluation from step 5,500 on, by a lead that closes to 0.004 nats in the decay of the learning rate (§7.2).

---

## Contents

1. [Where the arm comes from](#1-where-the-arm-comes-from)
2. [The field](#2-the-field)
3. [Starting values](#3-starting-values)
4. [Training choices](#4-training-choices)
5. [Checks](#5-checks)
6. [The probe: Cell 6b-18](#6-the-probe-cell-6b-18)
7. [What follows](#7-what-follows)
8. [Limits](#8-limits)
9. [References](#9-references)

---

## 1. Where the arm comes from

[KM-R](Repairing_the_Kernel_Mean_Field_Surrogate.md) found that the router-free kernel, the trained pair force averaged over every earlier token, carries the value of the routed force. Its cost is quadratic in the context length. A mixture of three Gaussians fitted to its force carries that value when it is evaluated exactly. [KM-R2](Random_Features_for_the_Kernel_Mean_Field_Mixture.md#64-what-the-decision-rules-say) found the linear-time form that keeps it on both test models: the mixture trained through one fixed draw of 256 random features per term. The author decided on 2026-12-19 to keep that form without the narrowness cap.

Two choices were left open, because a model trained with the routed force has no mixture in it:

- **The distance projection.** In KM-R2, $u$ was the state projected on the top 32 principal directions of a trained layer. A model trained from the start has no such directions yet, so $P$ is either learned with the model, fixed at random, or dropped (the full width).
- **The starting values** of the bandwidths, the term weights and the form $A$.

## 2. The field

**Definition 1 (the pair potential).** Per head $j$, with the head's own maps $W_\theta$ and $W_l$,

$$
V_j(h, h') = -C_j \tilde{\theta}^\top A_j \tilde{\theta}' \sum_{m=1}^{M} w_{jm} \exp\left( -c_{jm} \lVert l - l' \rVert^2 - a_{jm} \lVert u - u' \rVert^2 \right),
$$

where $\tilde{\theta} = [W_\theta h, 1]$ (the head's type code with a constant appended), $l = W_l h$ (its type position) and $u = P \mathrm{LN}(h)$ (the layer-normalised state through the distance projection). $C_j$ is the head's fixed constant, and $A_j$ is a learned square matrix of the size of $\tilde{\theta}$. The arm has $M = 3$ terms. The heads' MLP and distance shape, and the router's score head, stay in the model and are not used.

**Definition 2 (the distance projection).** $P$ has $p$ rows of $d$ entries, $d = 384$:

- *learned*: $p = 32$ or $64$, trained with the model and used with each row scaled to unit length (the row length would only repeat the bandwidth $a$), started at random orthonormal rows;
- *random*: $p = 32$ random orthonormal rows, fixed;
- *full*: no projection, $u = \mathrm{LN}(h)$ and $p = d$.

**Definition 3 (the features).** Term $m$ of head $j$ has a fixed matrix $G_{jm}$ of standard normal entries, with $R = 256$ rows and $d_l + p$ columns, and fixed phases $\beta_{jm}$, uniform on $[0, 2\pi)$. With $x = [l, u]$,

$$
\Omega_{jm} = G_{jm} \mathrm{diag}\left( \sqrt{2 c_{jm}} \mathbf{1}_{d_l}, \sqrt{2 a_{jm}} \mathbf{1}_{p} \right), \qquad z_{jm}(x) = \sqrt{2/R} \cos\left( \Omega_{jm} x + \beta_{jm} \right),
$$

and $z_{jm}(x) \cdot z_{jm}(x')$ estimates the Gaussian of term $m$ (Rahimi and Recht, 2007). The frequencies follow the bandwidths at every step; the draw does not change. $G$ and $\beta$ are buffers of the model, so a checkpoint keeps its draw.

**Definition 4 (the force).** The force on token $t$ in layer $\ell$ holds its sources fixed:

$$
f_t = -s_\ell \frac{\min(t, k)}{t} \sum_{s \lt t} \nabla_{h_t} V(h_t, h_s), \qquad k = 16,
$$

with $s_\ell$ the layer's learned scale and $V$ the sum over the heads. The weight $\min(t, k)/t$ is the per-position scale of [KM-R](Repairing_the_Kernel_Mean_Field_Surrogate.md) (call KR1): a token with $k$ or more sources feels $k$ times the mean pair force, as with the routed force's $k$ sources.

**How it is computed, in linear time.** With the features, the sum over sources factorises. For head $j$ and term $m$, let

$$
M_t = \frac{\min(t, k)}{t} \sum_{s \lt t} w_{jm} \left( A_j \tilde{\theta}_s \right) z_{jm}(x_s)^\top .
$$

Then the potential of term $m$ of head $j$ at token $t$ is

$$
-C_j \tilde{\theta}_t^\top M_t z_{jm}(x_t),
$$

and its gradient in $h_t$ needs two vectors. The first, $M_t z_t$, reaches $h_t$ through $W_\theta$. The second, $M_t^\top \tilde{\theta_t}$, reaches it through $z_t$, $W_l$, $P$ and the layer norm. Both are taken as one causal linear attention (Katharopoulos et al., 2020). Positions are grouped in chunks of 64. The sums over earlier chunks are kept as a running state, and the pairs inside a chunk are taken directly with a strictly lower mask. No tensor of size $T \times T$ and no $M_t$ per position is built. In training, autograd differentiates this forward like any other, so the gradient reaches the mixture's parameters, the heads' maps and, through $M_t$, the source states.

The code is `_MixField` in `parf/model_parf_multixi.py`, used by `MultiXiPARFLM._pair_force_field` when `cfg.vphi_field == 'mixrff'`. The force runs in float32, outside any bf16 autocast.

## 3. Starting values

**Definition 5 (narrowness at the start).** On the first training batch, let $\tilde{D_j}$ be the median of $\lVert l_t - l_s \rVert^2$ for head $j$, and $\tilde{r}^2$ the median of $\lVert u_t - u_s \rVert^2$, over the pairs $s \lt t$ of the first sequence (at most 256 positions, evenly spaced). As in [KM-R2 §2](Random_Features_for_the_Kernel_Mean_Field_Mixture.md#2-definitions), the narrowness of term $m$ is

$$
\nu_{jm} = c_{jm} \tilde{D}_j + a_{jm} \tilde{r}^2 .
$$

At the first forward the bandwidths are set so that term $m$ has a chosen narrowness $\nu_m$, a share $\tau$ of it from the type distance:

$$
c_{jm} = \tau \nu_m / \tilde{D}_j, \qquad a_{jm} = (1 - \tau) \nu_m / \tilde{r}^2 .
$$

The bandwidths are stored and trained as their logarithms. The medians come from the first layer's inputs, because the field is shared across layers.

The defaults, which the probe tests:

- $\nu = (0.05, 0.5, 2.0)$: one wide term, one middling, one at KM-R2's noise limit $\kappa = 2$;
- $\tau = 0.5$;
- term weights $w_m = 0.05$;
- $A_j$ zero except its constant entry, set to 1, so that each head starts as a pure kernel, $V = -C \sum_m w_m e^{-\ldots}$. The alternatives are the identity, and small normal entries at the initial scale of $V_\varphi$.

## 4. Training choices

- **Random draws.** $G$, $\beta$, the starting projection and a small random $A$ come from generators seeded with `vphi_mix_seed`, never from torch's global stream. A model with the field therefore starts all its other parameters exactly as the routed model built from the same seed does.
- **Weight decay.** The notebook decays every tensor of 2 or more dims. The mixture's log-bandwidths have 2 dims (head by term), and decay would pull them toward $c = a = 1$, the fault Cell 6's split exists to avoid for the creation temperature. The field names the tensors to keep out of decay (`NO_WEIGHT_DECAY`): the log-bandwidths, the term weights, which are scales, and the projection, whose rows are normalised in use, so that decay would only shrink their raw length. $A$ is decayed, as the heads' other matrices are. Cell 6's `split_decay_params` reads the list. No other module has one, so every other arm splits exactly as before.
- **Gradient clipping.** The mixture's parameters are named `V_phi.mix.*`, so they fall in the clip group of $V_\varphi$, at 0.3, with the heads' maps.

## 5. Checks

### 5.1 The field on a trained model

`scaleup/debug/verify_mix_field.py` runs on F3.1's step-500 checkpoint, with two windows of 128 OpenWebText validation tokens and $k = 16$. It uses the trained heads' $W_\theta$ and $W_l$ and the model's own layer inputs, with 3 terms, 256 features per term, $\nu = (0.05, 0.5, 2.0)$ and a small random $A$. All 22 checks pass. For each of the three projections:

1. the force against plain autograd of $\sum_t \frac{\min(t, k)}{t} \sum_{s \lt t} V(h_t, h_s)$ with the same features: relative difference $2.0 \times 10^{-7}$;
2. chunks of 32 and 128 against 64: $1.7 \times 10^{-7}$;
3. the gradients of a random projection of the force, with live sources, in the states, the mixture's parameters and the heads' maps, against plain autograd with a double backward: $7.3 \times 10^{-7}$ at worst; the source path changes the state gradient by 26 to 28%;
4. the force of the features against the exact Gaussian mixture's force: a relative error of 0.36 to 0.39 at 256 features, falling to 0.09 at 4,096. The 16 times more features cut it by about 4, the square root of 16, which checks the scaling $\sqrt{2c}$ and $\sqrt{2a}$ of the frequencies;
5. after the start of §3, each term's narrowness on that batch is its target.

In the model, with `vphi_field = 'mixrff'` and a learned projection:

6. the bandwidths are set at the first forward, and each layer's pair force is $s_\ell$ times the field's force, exactly. The evaluation loss is 5.578 with the fresh field and 5.577 with the routed force;
7. when the field's first forward is a training forward, with layer checkpointing on, the loss and every gradient are finite. The router gets no gradient. $A$, both log-bandwidths, the weights, the projection and the heads' $W_\theta$ and $W_l$ all get one;
8. causality: the logits before position 64 do not change when the tokens from 64 on are replaced (exactly 0);
9. a state-dict round trip into a field built from another seed restores the draw: the same force, exactly;
10. the model class builds the field from its config and refuses five kinds of bad options;
11. building the field leaves torch's global random stream unchanged;
12. the optimizer split decays $A$, keeps the log-bandwidths, weights and projection out, and moves none of the other 86 tensors.

The output is `scaleup/results/mean_field_kernel/verify_mix_field_f31_owt.txt`. A unit test on a small synthetic stack, with the same checks of the force, chunks, causality and gradients, passed before it.

### 5.2 The notebook

A CPU run of the notebook's own Cells 0 to 5b, through the harness of `verify_pm_switch.py`, checks the settings:

- with `VPHI_FIELD = 'mixrff'`, the tag is F3.1's with one piece added, `vfmix`; with the full projection and $w_0 = 0.2$ it is `vfmixpfw0.2`;
- Cell 5 builds the field with the settings of Cell 0, and Cell 5b prints its banner;
- Cell 6's split keeps the four tensors out of decay;
- the first training forward sets the narrowness to its targets.

Cell 6b-18 ran end to end on the CPU with 4 steps per arm, 2 evaluation batches, three projections and two changes of starting value: Stage A, its pick, Stage B and the picked lines.

Cell 6b-19 reads a trained mixture: each term's narrowness on each layer's inputs, split into what the bandwidths and what the spread of the states contribute; the term weights; the layer scales; and the validation loss with each term switched off. The split uses the bandwidths the field set at its first forward, which follow from the medians at a fresh model's layer-0 inputs. Fresh models give the same medians to within 2.3% (type distance) and 2.5% (distance) across two seeds and two sequences, so a fresh build stands in for the run's own start. The cell ran on the CPU on F3.1's best checkpoint with a fresh field attached, through the same harness. Its intact loss and its loss with every term off match independent forwards, the latter with $A$ zeroed in place of the weights, to $10^{-6}$ nats. The two parts add up to the narrowness, and the weights, the mode and the random state are restored. It reads only arms trained with the mixture. On an arm without a pair force (FO-b-PM2-CODE-NP, VF0) or with the routed one it stops with an error that names which, and the cell is skipped.

### 5.3 The routed arms are unchanged

F3.1 was built through the notebook and both model files twice: once from the committed tree (`a675f934`) and once from the working copy. The two give the same tag, and the same evaluation logits, training logits, loss and 73 parameter gradients, bit for bit. The working copy also carries the router-free kernel's code ([KM-R §8](Repairing_the_Kernel_Mean_Field_Surrogate.md#8-what-follows)).

## 6. The probe: Cell 6b-18

### 6.1 What it does

It trains short runs from scratch, one option at a time, with the same seed, batches and recipe. It reads three things: early validation loss, stability and step time.

- **Stage A, the projection.** The routed arm (the reference), the mixture with each projection (learned 32, learned 64, random 32, full) at Cell 0's starting values, and Cell 0's own projection again from the next seed, which gives a read of the noise.
- **Stage B, the starting values.** With the projection Stage A picks, one value changed at a time: $\nu$ wider $(0.02, 0.2, 0.8)$ or narrower $(0.1, 1.0, 4.0)$; $\tau = 0.25$ or $0.75$; $w_0 = 0.01$ or $0.2$; $A$ the identity or small.
- **Stage C**, only if Stage B changes two or more values: those values together.

That is 14 arms, and at most one more in Stage C.

### 6.2 The recipe

Each arm is built as Cell 5 builds the model, right after `torch.manual_seed`. It trains as Cell 6 trains, over the first 2,000 steps of the real schedule: the WSD warm-up to step 1,625, then the stable rate. The recipe:

- AdamW with betas $(0.9, 0.95)$ and the split of §4;
- the loss of `forward_with_vreg` plus the register repulsion;
- `BATCH_SIZE` by `GRAD_ACCUM` microbatches of 512 tokens;
- clip-then-sum on the E and P groups, then Cell 6's per-group clip;
- after each step, the clamps of $V_\theta$ and the floor on the creation temperature; a non-finite step is skipped.

Cell 6 need not run. Its settings are read if it has run, and copied otherwise. Every 250 steps, the arm is evaluated on the same 20 validation batches. For the mixture arms, each term's narrowness at each layer is also recorded, on the first evaluation batch, with the term weights and the layer scales $s_\ell$. Step time is the synchronised median after the first 20 steps. Peak memory, skipped steps, and the median and largest gradient norms are kept too.

### 6.3 Where it writes

To `mix_probe/mix_probe.json` in the arm's results folder, rewritten after every arm. A rerun skips the arms already there with the same settings, so a disconnect loses at most the arm in progress. The probe writes no checkpoint and leaves Cell 5's model alone.

### 6.4 Pick rules, stated before any run

- **Stable**: no skipped step, and every evaluation finite.
- **The tie margin** $\delta$ is the larger of 0.01 nats and the difference in last validation loss between Cell 0's settings and the same settings from the next seed.
- **Stage A**: take the stable projections within $\delta$ of the lowest last loss, and pick the fastest by median step time. Times within 5% of the fastest count as equal, and among those the lower loss wins.
- **Stage B**: for each factor, a value replaces Cell 0's only when it is stable and beats Cell 0's value by more than $\delta$. Of several such values, the lowest loss wins.
- **Stage C**: the combination is kept when it is stable and not worse than the best single change by more than $\delta$. Otherwise only the best single change is kept.

The cell prints its picks as Cell 0 lines. Nothing changes until Cell 0 is edited by hand.

### 6.5 Running it

Cell 0 at F3.1's settings with `VPHI_FIELD = 'routed'`, then Cells 1, 1b, 2, 3, 4, 5, 5b and 6b-18. A setting `MX_STEPS = 50` with `MX_OUT_NAME = 'mix_probe_smoke'` before the cell gives a short trial run. The first arm's time is printed with an estimate for all of them.

### 6.6 What the probe found

The probe ran on 2026-12-19 on a Colab A100-SXM4-80GB, with Cell 0 at F3.1's settings and layer checkpointing off: 15 arms of 2,000 steps, evaluated every 250 steps on the same 20 validation batches. The log is `Cell-6b-18_mix_probe_2000steps_output.txt` in F3.1's results folder. The losses below are the last evaluation's, in nats; the tie $\delta$ is 0.0158, the difference between Cell 0's settings from seeds 0 and 1.

**Stage A, the projection.** Every arm at Cell 0's starting values.

| arm | last loss | against routed | seconds per step | peak memory (GB) | largest gradient norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed (reference) | 4.9708 | 0 | 0.901 | 25.8 | 2.63 |
| learned, 32 rows | 4.9823 | +0.0115 | 0.668 | 19.9 | 2.31 |
| learned, 64 rows | 4.9832 | +0.0124 | 0.673 | 19.9 | 1.85 |
| random, 32 rows | 4.9843 | +0.0135 | 0.669 | 19.9 | 1.80 |
| full width | 4.9843 | +0.0135 | 0.677 | 19.9 | 1.46 |
| learned, 32 rows, seed 1 | 4.9981 | +0.0273 | 0.668 | 19.9 | 1.94 |

**Stage B, the starting values.** The learned 32-row projection, one value changed at a time. The last column is the narrowness of the narrowest term at layer 0 on the first evaluation batch at step 2,000, the mean over the heads; it starts at the narrowest target (2.0 at Cell 0's values).

| change | last loss | against Cell 0's values | narrowest term at step 2,000 |
| --- | ---: | ---: | ---: |
| none (Cell 0's values) | 4.9823 | 0 | 7.8 |
| narrowness (0.02, 0.2, 0.8) | 4.9818 | -0.0005 | 2.7 |
| narrowness (0.1, 1.0, 4.0) | 4.9892 | +0.0069 | 20.3 |
| type share 0.25 | 4.9877 | +0.0054 | 5.7 |
| type share 0.75 | 4.9825 | +0.0002 | 10.4 |
| starting weights 0.01 | 4.9748 | -0.0075 | 16.4 |
| starting weights 0.2 | 5.0405 | +0.0582 | 9.6 |
| form A the identity | 4.9932 | +0.0109 | 9.7 |
| form A small | 4.9829 | +0.0006 | 23.5 |

What it says:

1. **The picks are Cell 0's values.** The four projections end within 0.002 nats of each other and within 1.4% in step time, so at this length the projection is a tie. The learned 32-row projection wins on the rule's tiebreak, by 0.0009 nats. No starting value beats Cell 0's by more than $\delta$, so Stage C did not run. Cell 0 and `VPHI_MIX_DEFAULTS` stay as they are.
2. **Against the routed force, a tie at 2,000 steps.** The mixture is 0.0115 nats behind, inside $\delta$. Every mixture arm at or near Cell 0's values is behind by 0.004 to 0.018 nats, but these arms share the seed and the batches, so they are not independent reads. The probe has no arm without the pair force, so it does not say how much of the pair force's value (VF0's 61.06 against F3.1's 57.76, at the end) is present at 2,000 steps.
3. **Cost.** On the same GPU, the mixture's step takes 0.74 times the routed step's time, and its peak memory is 0.77 times the routed arm's.
4. **The starting weights matter, at both ends.** Weights of 0.2 are clearly worse, by 0.058 nats. Weights of 0.01 are the best change, 0.0075 nats better than Cell 0's 0.05, inside $\delta$. That arm led the routed arm from step 500 to step 1,500, by up to 0.013 nats, and fell 0.004 behind by step 2,000.
5. **Stable.** No arm skipped a step or had a non-finite evaluation. The mixture arms' largest gradient norms, 1.3 to 2.6, are at most the routed arm's 2.6.
6. **Every term narrows.** At layer 0, every term of every mixture arm is narrower at step 2,000 than at the start. At Cell 0's values the three terms go from (0.05, 0.5, 2.0) to (0.24, 1.68, 7.77), and the narrowest term's growth speeds up: its narrowness is multiplied by 1.22, 1.30 and 1.30 over the last three intervals of 250 steps. The narrowness is read at the batch's current median distances (Definition 5), so this growth mixes larger bandwidths with states and type positions that spread apart; the log does not separate the two. Either way the narrowest term, started at $\nu = 2$, KM-R2's limit for 256 features, is above that limit from the first evaluation on. In KM-R2, fitted to a frozen model, the narrow terms carried the features' noise and none of the value. A model trained through one fixed draw uses the features' kernel as its own, so whether the narrow terms carry value here is a question for the trained arm.

## 7. What follows

1. **The probe on the GPU** (Colab A100), and its reading against the rules of §6.4: done, §6.6.
2. **Cell 0 set** to the picked projection and starting values: the picks are Cell 0's values, so nothing changes, and the arm's tag is F3.1's with `vfmix` added.
3. **The arm**, started 2026-12-19 on the same A100: F3.1's recipe with `VPHI_FIELD = 'mixrff'`, paired against VF0, the twin without the pair force, and against F3.1, as in [parent §11](Kernel_Mean_Field_Pair_Force.md#11-what-would-follow). It is scored on the value earned back and on the step time, with its calls set before it runs (§7.1).
4. **Three arms on other recipes** (§7.2), then two more seeds of the arm.

### 7.1 The arm's calls

Confirmed 2026-12-19, while the arm was at step 500, before any evaluation counted toward them.

| call | prediction | basis |
| --- | --- | --- |
| MA1 | settles at a perplexity of at most 58.59, earning back at least three quarters of the pair force's value (VF0 61.06, F3.1 57.76) | KM-R2 found at least 0.75 with one fixed draw of features, on frozen models |
| MA2 | lands within 1% of F3.1: a settled perplexity from 57.18 to 58.34 | the probe's gap is inside the noise margin |
| MA3 | median step time at most 0.80 times the routed force's on the same A100 | the probe measured 0.74 |
| MA4 | peak memory at most 0.85 times the routed force's | the probe measured 0.77 |
| MA5 | no skipped step, and no more gradient clipping than F3.1 had | all 15 probe arms were stable |
| MA6 | the narrowest term ends with a narrowness above 10 at layer 0 | it was at 7.8 by step 2,000 and rising |

How each is read:

- **MA1, MA2.** The settled perplexity is the mean of the last three evaluations, as for F3.1 and VF0.
- **MA3.** The median over the logged intervals of 50 steps that hold no evaluation, against the probe's routed arm on the same A100, 0.901 seconds per step (§6.6). The probe's arms ran without the run's monitors and early cache releases, so this reference favours the routed force.
- **MA4.** The run's largest logged peak against the probe's routed arm, 25.8 GB: at most 21.9 GB.
- **MA5.** No watchdog trigger, and no more logged steps with a gradient norm above the clip threshold of 1.0 than F3.1's 4 of 650.
- **MA6.** The narrowness of §6.6, mean over heads, on layer 0's inputs at the run's best checkpoint (the one every diagnostic cell reads), averaged over 64 validation sequences. Cell 6b-19 reads it (§5.2).

**Scores (2026-12-20): six of six hit.** The run trained all 32,500 steps without a restart.

| call | measured | |
| --- | --- | --- |
| MA1 | settled perplexity 57.91 (the last three evaluations 57.94, 57.94, 57.85), earning back 0.95 of the pair force's value | hit |
| MA2 | 57.91, 0.26% above F3.1's 57.76 | hit |
| MA3 | median 0.68 seconds per step over 585 intervals with no evaluation: 0.75 times the routed 0.901 | hit |
| MA4 | largest logged peak 18.0 GB: 0.70 times the routed 25.8 GB | hit |
| MA5 | no watchdog trigger, and one logged step of 650 with a gradient norm above 1.0 (1.0007 at step 700) against F3.1's 4; the leak audit clean at all seven audits | hit |
| MA6 | the narrowest term at layer 0 ends at a narrowness of about 1,700 | hit |

What Cell 6b-19 adds:

- **The narrow term has switched itself off.** MA6 holds, but the narrowest term ends with a weight of $1.75 \times 10^{-5}$, and switching it off changes the validation loss by less than $10^{-4}$ nats. Training reached on its own what KM-R2 found on frozen models: the narrow terms carry the noise of the random features and none of the value.
- **The widest term carries the value.** Switching it off costs 0.081 nats (standard error 0.005), the middle term 0.003, all three 0.127.
- **The model leans on the field less than F3.1 leans on the routed force.** Switching the whole field off costs about 13.5% in perplexity, against 30.9% for the routed force in F3.1, yet the two train to within 0.26%. As in §7.2, the cost of switching a mechanism off in a trained model does not predict what training without it would cost.
- **Layer 1 barely uses the field.** Its layer scale ends at 0.0004, against 0.013 at layer 0.

What the CPU readings on the best checkpoint add:

- **The mechanism ablations** (`debug/mechanism_ablations.py`, 16 sequences of 512 validation tokens, the same as F3.1's and VF0's). Switching the mixture off costs 12.1% (spread over sequences 4.4%), against 30.9% for the routed force in F3.1 on the same tokens, in line with Cell 6b-19's reading on other sequences. The context channels carry the same share in all three models: swapping the three long channels with another sequence's costs 280%, against 286% in F3.1 and 278% in VF0.
- **Causality** (`debug/causality_check_checkpoint.py` with every cut point and every prefix). No earlier logit moves when the future changes, at all 511 cut points; sequences in a batch are independent; scoring each position on its prefix alone changes the loss by $-1.1 \times 10^{-7}$ nats.
- **Inside each layer** (the [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow), `debug/refinement_flow_confirmation.py` with kind `f31`). On [FLOW-R](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md)'s fresh batches the mixture's flow settles 0.113 nats from the trained step, a perplexity 1.12 times the trained model's, at about SR2's distance (0.104). It meets the [convergence criterion](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion) with changes of −0.0002 and +0.0001 nats from four to six and six to eight substeps per layer. F3.1, read on the same batches for this comparison, does not converge: 0.549, 0.449 and 0.438 nats at four, six and eight substeps, changes of −0.100 and −0.0105, still falling. [Cell 6b-7](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches give the same verdicts: the mixture settles at 0.139 nats (changes −0.0005 and −0.0002), F3.1 does not (0.616, 0.520, 0.510; changes −0.096 and −0.009). Across the whole stack the two are alike, maps both: eight steps cost 2.163 nats against 2.166 on the fresh batches. So the mixture changes how a single layer refines, not how the stack does. The kick's share of each layer's position update at the trained step is 0.44 and 0.50 at layers 0 and 1, against F3.1's 0.41 and 0.77: F3.1's second layer takes most of its update from the kick and the mixture's does not, in line with the layer scale of 0.0004 above.
- **Why F3.1's flow does not settle** is not read by these runs. One candidate, untested: the routed force picks its 16 partners from scores on the current state, so inside the flow the partner set is picked again at every substep and the force jumps as the state moves, while the mixture's force is smooth in the state. SR2 settles with the same routed force, but switching it off there costs 1.0% against F3.1's 30.9%. Two readings would test it: VF0's per-layer flow, which has no pair force, and F3.1's with the partner set held at each layer's entry. Neither has been run.

Two readings that are not calls:

- **The best checkpoint is one low evaluation.** The best perplexity, 56.19 at step 31,000, lies 0.03 nats below the evaluations on either side of it. VF0 dipped at the same step (59.23 against about 61). Every diagnostic cell reads that checkpoint.
- **The landscape's stiffness.** The median $\omega \Delta t$ of the stiffest mode at layer 0 (Cell 6b-13) is 7.43, between F3.1's 4.34 and VF0's 16.98. It bears on the reading of [VF0_F31_Without_Pair_Force.md §7.6](../depth_ladder/VF0_F31_Without_Pair_Force.md#76-why-the-pair-force-has-value-only-under-the-split-step-a-reading) without testing it.

### 7.2 Where the routed force earned its value, and the next arms

The arm asks whether the mixture earns back what the routed force earned. That question has an answer only where the routed force earned something against a twin trained without it. The twins trained so far, all on OpenWebText at two layers and 0.5B tokens:

| setting | with the routed force | twin without it | the force's gain | cost of switching it off in the trained model |
| --- | ---: | ---: | --- | ---: |
| F3.1, split step | 57.76 | 61.06 ([VF0](../../EXPERIMENTS.md#vf0)) | 5.4% | +30.9% |
| SR2, damped flow | 58.32 | 58.51 ([SR2-NP](../../EXPERIMENTS.md#sr2-np)) | 0.3% | +1.0% |
| PMX-K16, 16 exact wells | 54.24 | 54.21 ([PMX-K16-NP](../../EXPERIMENTS.md#pmx-k16-np)) | none | +1.7% |
| FO-b-PMX-K16, first order | 53.73 | 53.39 ([FO-b-PMX-K16-NP](../../EXPERIMENTS.md#fo-b-pmx-k16-np)) | the twin is 0.6% better | +3.6% |
| SR2-T, tied embeddings | 61.27 | 59.35 ([SR2-NP-T](../../EXPERIMENTS.md#sr2-np-t)) | the twin is 3.2% better | not measured |

The gain is the twin's perplexity less the routed arm's, as a share of the twin's. The last column is the mechanism ablation: the trained model's perplexity with the pair force switched off and nothing retrained. Only F3.1 shows a clear gain, and that is the arm of §7.1.

The last column does not predict the gain. A model trained with the force leans on it; a twin trained without it makes up for most of it elsewhere. FO-b-PMX-K16 loses 3.6% when the force is switched off, yet its twin trained better.

On Python code every arm was trained with the routed force until FO-b-PM2-CODE-NP, the last of the three arms below. Before it the mechanism ablation was the only evidence:

| code arm | perplexity | cost of switching the force off (spread over sequences) |
| --- | ---: | ---: |
| [FO-b-PM2-CODE](../../EXPERIMENTS.md#fo-b-pm2-code) | 5.62 | +8.5% (4.2%) |
| [PM2-CODE](../../EXPERIMENTS.md#pm2-code) | 5.71 | +2.8% (2.9%) |

FO-b-PM2-CODE leans on the force more than any arm but F3.1. By the paragraph above that is a hint, not a gain. The twin measured the gain: 1.0%, against the 8.5% the ablation shows (scored below).

The next arms, on the A100 after this one:

1. **FO-b-PM2-CODE-NP.** FO-b-PM2-CODE's recipe with `PAIR_POTENTIAL = 'none'`. It settles whether code has a gain to earn back.
2. **FO-b-PM2-CODE-mix.** The same recipe with `VPHI_FIELD = 'mixrff'` and the picks of §6.6. With the routed 5.62 it gives the routed force, the mixture and no pair force on one recipe.
3. **SR2-mix.** SR2's recipe with the mixture, against SR2 (58.32) and SR2-NP (58.51). The routed force earned 0.3% there, so this arm asks a different question: whether a field over every earlier token earns something in the damped flow, where the routed force did not. Swapped into trained models, the router-free kernel carried 1.3 to 1.4 times the routed force's value ([KM-A](Kernel_Mean_Field_Pair_Force.md)). SR2-NP is the base of the eight-layer and 2B-token models, so a gain there would carry to them.

The checks of §5.1 pass 22 of 22 on both new recipes: FO-b-PM2-CODE's best checkpoint on code tokens, which runs the first-order step with exact wells, and SR2's best checkpoint, which runs the damped flow (`verify_mix_field_fobpm2code_code.txt` and `verify_mix_field_sr2_owt.txt` in `scaleup/results/mean_field_kernel/`).

The notebook's own Cell 0 builds all three on the CPU, each with a finite training step. FO-b-PM2-CODE's lines reproduce its run's folder name and its 76,572,885 trained parameters. The twin without the pair force has 76,435,082, the code arm with the mixture 76,586,365 and SR2-mix 76,585,589. The model cards count one more parameter in each code arm, one that is not trained.

The calls on the three arms, confirmed 2026-12-19 before any of them ran:

| call | arm | prediction | basis |
| --- | --- | --- | --- |
| CN1 | FO-b-PM2-CODE-NP | settles above the routed run's 5.62: the routed force has some value on code | the trained model loses 8.5% when the force is switched off |
| CN2 | FO-b-PM2-CODE-NP | settles below 5.79, less than 3% above the routed run | on OpenWebText the twins made up most of what the mechanism ablation shows: F3.1 30.9% against a gain of 5.4%, SR2 1.0% against 0.3%, FO-b-PMX-K16 3.6% with the twin better |
| CX1 | FO-b-PM2-CODE-mix | lands within 1% of the routed run: a settled perplexity from 5.56 to 5.68 | the probe's tie on F3.1; on a frozen FO-b-PMX-K16 the exact mixture carried about the routed force's whole value (KM-R) |
| CX2 | FO-b-PM2-CODE-mix | settles below the twin without the pair force | |
| CX3 | FO-b-PM2-CODE-mix | earns back at least three quarters of the routed force's gain over the twin; scored only when that gain is above 1% | the rule of MA1 |
| SM1 | SR2-mix | lands within 1% of SR2-NP: a settled perplexity from 57.93 to 59.10 | the damped flow leaves the routed force little to do (switching it off costs 1.0%, training without it 0.3%); at the 1.3 to 1.4 times the routed value that the field carried on frozen models, that stays small |

Each is read on the settled perplexity, the mean of the last three evaluations. Each arm's step time and peak memory are measured without a call: no routed arm has been timed on code on this GPU.

FO-b-PM2-CODE-mix runs first. It started on 2026-12-20 on the same A100, and the author confirmed CX1 to CX3 again at its start. CX2 and CX3 wait for FO-b-PM2-CODE-NP, which follows it; SR2-mix comes last.

**CX1 misses (2026-12-20).** FO-b-PM2-CODE-mix settles at 5.69 (the last three evaluations 5.59, 5.70, 5.79), 1.3% above the routed run's 5.62 and just past the band's top of 5.68. Both runs' evaluations swing together from step to step, so the gap read at each step is steadier than either curve: from step 4,000 to 12,500 the two stay within 0.007 nats of each other, and from 13,000 on the mixture is behind at every evaluation, by 0.006 to 0.013 nats, 0.012 to 0.013 over the three settled evaluations. The gap opened in the decay of the learning rate. On F3.1 the mixture settled 0.003 nats from the routed force; on this recipe it is four times that. The run trained without a restart, the leak audit clean at all four audits, at a median 0.80 seconds per step and a largest logged peak of 18.9 GB.

The diagnostic cells, read against the routed run's at the same checkpoint step (18,000), find the two models alike in everything but the field itself:

- **The step.** The deflection from the $V_\theta$-only geodesic is 0.880 against 0.876 (Cell 6b-9). The pair force moves it by 0.004 in both, the Poisson wells by 0.21 against 0.19. Under refinement of the whole stack (Cell 6b-7) both are maps, not flows: the penalty grows the further the step count moves from the trained two, and grows faster for the mixture, 0.716 nats against 0.624 at three steps and a perplexity of 40.2 against 24.9 at eight.
- **Inside each layer** (the [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow), [FLOW-R](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md)'s fresh batches and options, the wells re-taken at every substep, as the routed run's reading). The mixture's per-layer flow lies 0.613, 0.654 and 0.654 nats from its trained step at 4, 6 and 8 substeps per layer, the routed run's 0.367, 0.408 and 0.421. Both miss the [convergence criterion](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion) on the change from four to six substeps, by the same +0.041 nats. The mixture meets it from six to eight (+0.0006), the routed run does not (+0.013). At 12 and 16 substeps both still rise, by 0.012 and 0.008 nats against the routed run's 0.014 and 0.008: within the same two tolerances read one refinement further, as for the routed run ([FLOW-R](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md) note, §6.2), but drifting. So the two flows move alike under refinement, and the mixture's lies 0.23 to 0.25 nats further from its trained step at every count from four substeps on. The kick's share of each layer's position update at the trained step is 0.51 and 0.62 at layers 0 and 1, against 0.47 and 0.60. On these batches the trained models read 5.51 and 5.45.
- **The stiffness.** The median relaxation exponent of the first-order step at layer 0 is 0.25 against 0.34, at layer 1 0.59 against 0.60 (Cell 6b-13).
- **The Poisson modes** train alike (Cell 6b-15): median half-life 13.0 against 12.1 tokens, and the same depths and widths.
- **The field (Cell 6b-19).** As on F3.1, the narrowest term has switched itself off (weight $-2.4 \times 10^{-5}$, worth nothing) and the widest carries the value: switching it off costs 0.166 nats, all three 0.178. Layer 1 barely uses the field (scale 0.0001 against 0.030 at layer 0), and Cell 6b-12 agrees: at layer 1 the per-token deflections with and without the field are the same to three places. On code the model leans on the field more than on OpenWebText (0.178 against 0.127 nats).
- **The mechanism ablations, like for like.** `debug/mechanism_ablations.py` reads both best checkpoints on the same 16 sequences of 512 code tokens. Switching the mixture off costs 18.4% (spread over sequences 5.3%), against 8.5% (4.2%) for the routed force in the routed run: on code the model leans on the mixture twice as hard as the routed run on its force, the reverse of OpenWebText (§7.1). The context channels carry about the same in both (swapping the three long channels with another sequence's costs 1,686% against 1,545%), the wells a little less (174% against 207% when they are switched off), and the wells' occupations nothing in either (under 0.1% when swapped).
- **Causality on the best weights.** `debug/causality_check_checkpoint.py` with every cut point and every prefix: no earlier logit moves when the future changes, at all 511 cut points; sequences in a batch are independent; scoring each position on its prefix alone changes the loss by $3.8 \times 10^{-8}$ nats.

**FO-b-PM2-CODE-NP: CN1 and CN2 hit, CX2 and CX3 miss (2026-12-20).** The twin without a pair force settles at 5.68 (the last three evaluations 5.58, 5.69, 5.77), 1.0% above the routed run's 5.62 and 0.24% below the mixture's 5.69. It trained all 19,250 steps without a restart, the leak audit clean at all four audits, with 76,435,083 parameters, 137,803 fewer than the routed run: the pair force's four heads, its score head and its per-layer scale (76,435,082 of them trained). It ran at a median 0.72 seconds per step with a largest logged peak of 15.6 GB.

| call | measured | |
| --- | --- | --- |
| CN1 | 5.678 against the routed run's 5.621: the routed force is worth 1.0% on code | hit |
| CN2 | 5.678, below 5.79 | hit |
| CX2 | the mixture's 5.692 is 0.24% above the twin, not below it | miss |
| CX3 | the routed force's gain is 1.01%, just above the 1% that makes the call count; the mixture earns back −0.24 of it, against at least 0.75 | miss |

Read per evaluation, as for CX1, the three runs' evaluations swing together. From step 4,000 to 12,500 the twin and the routed run differ by −0.004 to +0.017 nats (mean +0.002). From 13,000 on the twin is behind at every evaluation, by 0.004 to 0.011 nats (mean 0.008). The mixture tracks the twin: from 13,000 on it lies between 0.0008 nats ahead of it and 0.0053 behind (mean 0.002 behind). So on code the routed force's gain opens in the decay of the learning rate, where the mixture's gap to it opened, and the mixture earns none of it: trained on this recipe, it is worth what no pair force is worth. On F3.1's recipe it earned back 0.95 of the routed force's value (§7.1). The routed force's 1.0% is at the edge of what one seed resolves; the mixture's 0.24% from the twin is inside it. Why the mixture earns the routed force's value on F3.1's recipe and none of it here, a reading and two CPU tests to tell its explanations apart: [Why_the_Mixture_Earns_Nothing_on_Code.md](Why_the_Mixture_Earns_Nothing_on_Code.md). Scored 2026-12-20: the routed force's gain on code lies on copyable targets at long distance and in the router's choice of sources, mostly not in picking the target's own carriers, and on the frozen model no dense kernel stands in for it (§7 there); whether the 1.0% survives a second seed is not tested.

The diagnostic cells, read on the twin's best checkpoint (step 18,000, as for the other two):

- **The step.** The deflection from the $V_\theta$-only geodesic is 0.882, against 0.876 for the routed run and 0.880 for the mixture (Cell 6b-9); the Poisson wells move it by 0.26, against 0.19 and 0.21. Under refinement of the whole stack (Cell 6b-7) it is a map like the other two: 0.584 nats at three steps (0.624 routed, 0.716 mixture) and a perplexity of 31.8 at eight (24.9, 40.2).
- **The stiffness.** The median relaxation exponent of the first-order step is 0.26 at layer 0 and 0.52 at layer 1 (routed 0.34 and 0.60, mixture 0.25 and 0.59; Cell 6b-13).
- **The Poisson modes** train as in the other two (Cell 6b-15): median half-life 12.9 tokens (routed 12.1, mixture 13.0), no tuning problem indicated.
- **Inside each layer** (the [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow), [FLOW-R](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md)'s fresh batches and options, the wells re-taken at every substep, as for the other two). The twin's per-layer flow lies 0.612, 0.626 and 0.624 nats from its trained step at 4, 6 and 8 substeps per layer. The routed run's lies 0.367, 0.408 and 0.421 nats away, the mixture's 0.613, 0.654 and 0.654. The twin meets the [convergence criterion](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion): +0.014 nats from four to six substeps and −0.002 from six to eight. Both models with a pair force miss on the first change, by +0.041. At 12 and 16 substeps the twin's penalty falls by 0.007 and 0.004 nats. So on code the model without a pair force is the one of the three whose flow settles, at about the mixture's distance from its trained step. On F3.1's recipe it is the other way round: VF0, without a pair force, does not converge, and F3.1-mix does (§7.3). The kick's share of each layer's position update is 0.44 and 0.61 at layers 0 and 1 (routed 0.47 and 0.60, mixture 0.51 and 0.62). On these batches the trained model reads 5.48 (routed 5.45, mixture 5.51).
- **The mechanism ablations, like for like** (`debug/mechanism_ablations.py`, the same 16 sequences of 512 code tokens). With no pair force, switching it off changes nothing (+0.00%), as it must. The twin leans harder on the wells: switching them off costs 349%, against 207% in the routed run and 174% in the mixture. That fits the wells' larger share of the step above (0.26, against 0.19 and 0.21), though each arm is one seed. The context channels carry a little less: swapping the three long channels with another sequence's costs 1,294%, against 1,545% and 1,686%. The wells' occupations carry nothing, as in the other two (0.09% when swapped).
- **Causality on the best weights.** `debug/causality_check_checkpoint.py` with every cut point and every prefix: no earlier logit moves when the future changes, at all 511 cut points; sequences in a batch are independent; scoring each position on its prefix alone changes the loss by $6.5 \times 10^{-8}$ nats.

**SR2-mix: SM1 hits (2026-12-21).** SR2's recipe with the mixture settles at 58.08 (the last three evaluations 58.08, 58.08, 58.09): 0.73% below SR2-NP's 58.51, 0.41% below SR2's 58.32, and inside the band of 57.93 to 59.10.

| call | measured | |
| --- | --- | --- |
| SM1 | 58.08, from 57.93 to 59.10 | hit |

Read per evaluation, as for the code arms, the mixture starts slower: it is behind both runs to step 3,500, by 0.038 nats at step 500. From step 5,500 on it is ahead of both at every evaluation, of SR2 at all 55 and of SR2-NP at all 45 to step 27,500, where SR2-NP's record ends. The lead is largest in the stable phase, a mean of 0.023 nats over steps 10,500 to 15,000 against SR2 and 0.018 against SR2-NP. It closes in the decay of the learning rate, which starts at step 21,125: over the last ten evaluations, from step 28,000, it is 0.0015 to 0.006 nats, and over the last five 0.004 nats with a spread of 0.0006. So in the damped flow, where the routed force earns 0.3%, the mixture does at least as well as the routed force and keeps a small lead over it at every evaluation. The end gap of 0.4% to SR2 and 0.7% to SR2-NP lies under what one seed resolves. On code the routed force's gain opened in the decay and the mixture earned none of it; here the mixture's lead opens in the stable phase, and most of it is gone by the end of the decay.

The run has 76,585,590 parameters, 76,585,589 of them trained. It trained in two sessions on Colab A100s. The first ended at step 22,800, and the second resumed from the step-22,500 checkpoint with the model, the optimiser and the batch sampler restored: the six redone logged steps, 22,550 to 22,800, match the first session in every logged quantity but the time and the memory reserved. The leak audit is clean at all seven audits, and the trained-scale leak probe at step 30,000 passes. None of the 656 logged steps has a gradient norm above 1.0, and none was skipped. Over the logged intervals of 50 steps that hold no evaluation, the median step took 0.71 seconds in the first session and 0.77 in the second, on a 40 GB card; the largest logged peak is 18.4 GB.

The diagnostic cells and the CPU readings, on the best checkpoint (step 31,000, as for SR2 and SR2-NP):

- **The field (Cell 6b-19).** As on F3.1 and on code, the narrowest term has switched itself off (weight $1.0 \times 10^{-5}$, worth nothing) and the widest carries the value: switching it off costs 0.151 nats, all three 0.205. Layer 1 barely uses the field (scale 0.0007 against 0.016 at layer 0), and every term is 16 to 18 times narrower on layer 1's inputs. The terms end close to F3.1-mix's: a narrowness at layer 0 of 0.61, 13.5 and 1,215, against 0.61, 19.2 and 1,702.
- **The mechanism ablations, like for like.** `debug/mechanism_ablations.py` reads the three best checkpoints on the same 16 sequences of 512 OpenWebText tokens. Switching the mixture off costs 17.8% (spread over sequences 6.8%), against 1.0% (0.7%) for SR2's routed force: the model leans on the mixture about seventeen times as hard as SR2 on its routed force, though the two settle within 0.4%. On F3.1's recipe it was the other way round (12.1% against 30.9%), on code as here (18.4% against 8.5%). The context channels carry the same in all three: swapping the three long channels with another sequence's costs 276%, against 290% for SR2 and 284% for SR2-NP.
- **The step.** The field moves layer 0's step further from the $V_\theta$ geodesic than the routed force does. With the LayerNorm, the per-token deflection at layer 0 has a median of 0.141 (Cell 6b-12), against 0.053 in SR2 and 0 in SR2-NP, where the geodesic step with the LayerNorm is the whole step. At layer 1 that step reproduces every token's step in all three (RMS deflection 0.0009 here, 0.002 in SR2), as the field's layer-1 scale says it should.
- **The stiffness.** The median $\omega \Delta t$ at the endpoint is 7.31 at layer 0 and 4.28 at layer 1 (Cell 6b-13), the same as SR2-NP's 7.29 and 4.31; SR2's routed force raised them to 8.93 and 5.46. On F3.1's recipe the mixture's stiffness lay between the routed run's and the twin's.
- **The whole stack** (Cell 6b-7). All three are maps under refinement: the penalty grows the further the step count moves from the trained two, and grows fastest for the mixture, 0.591 nats at three steps against 0.405 for SR2 and 0.404 for SR2-NP, and 2.243 at eight against 2.110 and 1.993. Resetting the velocity between the layers costs 7.3%, against 3.9% and 5.6%.
- **Inside each layer** (the [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow), `debug/refinement_flow_confirmation.py` with kind `sr2`). On [FLOW-R](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md)'s fresh batches the mixture's flow settles 0.175 nats from the trained step, a perplexity 1.19 times the trained model's: 0.166, 0.176 and 0.175 nats at four, six and eight substeps per layer. It meets the [convergence criterion](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion), with changes of +0.0097 and −0.0003 nats, as SR2 does on the same batches (0.103, 0.104 and 0.104; changes +0.0012 and +0.0001), but 0.07 nats further from its trained step. [Cell 6b-7](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches (FLOW-C) give the same verdict: the mixture settles at 0.224 nats (changes +0.011 and −0.0004), SR2 at 0.129. The mixture's level moves by 0.049 nats between the two batch sets, about twice SR2's 0.025. So the swap keeps SR2's verdict, and, as on code, the mixture's flow lies further from its trained step than the routed run's. The kick's share of each layer's position update at the trained step is 0.38 and 0.58 at layers 0 and 1, against SR2's 0.37 and 0.51.
- **Causality on the best weights.** `debug/causality_check_checkpoint.py` with every cut point and every prefix: no earlier logit moves when the future changes, at all 511 cut points; sequences in a batch are independent; scoring each position on its prefix alone changes the loss by $4.9 \times 10^{-8}$ nats.
- **Forecastability** (Cell 6b-10), against the matched GPT-2 on the same batches: the trajectory is easier to forecast from its velocity (finite-difference error 0.990 against 1.314) and shrinks small perturbations a little more per step (0.924 against 0.979), while its steps are less aligned from layer to layer (tangential coherence +0.125 against +0.195). SR2 and SR2-NP have no reading of this cell.
- Cell 7 finds the registers unused, as in every model without the reverse channel.

Every arm here is one seed. A gap of under about 3% between one-seed arms is read against a seed spread nobody has measured, and one under about 1% cannot be told from it. Two more seeds of the arm of §7.1 follow these three arms.

### 7.3 Why F3.1's flow does not settle: the FS test

**Status 2026-12-20: scored; all three calls miss.** The calls were confirmed by the author after the checks had passed and before any penalty was read. Without a pair force F3.1's recipe does not settle either (FS1), and holding the routed force's selection, with or without its router term, moves the penalty by at most 0.01 nats (FS2, FS3). By the rule set before the runs, the split step stays a candidate, and what needs explaining is why the mixture makes F3.1-mix settle.

**The question.** On F3.1's recipe the mixture's [per-layer flow](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) converges and the routed force's does not, on both batch sets (§7.1). [FLOW-C](../depth_ladder/The_Per_Layer_Flow_Test.md) registered F3.1 as the control that would not converge (its call C4), because it integrates its stiff modes by a split step rather than exactly. F3.1-mix takes the same split step and converges, so the split step does not explain the miss on its own. What else differs is the pair force. Inside the flow the routed force differs from the mixture in three ways:

1. **Its selection.** The 16 partners are picked from the score head on the current state at every force evaluation, so the force jumps wherever the partner set changes. The mixture sums over every earlier token with smooth weights.
2. **Its router term.** The gate passes a straight-through gradient through the soft weights. That part of the force is not the gradient of the potential at a fixed selection.
3. **Its size.** F3.1 leans on its force harder than F3.1-mix leans on the mixture: switching it off costs 30.9% against 12.1%.

[TKF-A](../depth_ladder/Code_Refinement_and_Router_Probes.md#tkf-a-result) held the selection inside the per-layer flow of two eight-layer code models, and the penalty moved by at most 0.003 nats. Their flows already converge, and no mechanism ablation of them has been run, so how hard they lean on the force is not known.

**The runs.** Three, on the CPU, through `debug/refinement_flow_confirmation.py` with kind `f31` on [FLOW-R](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md)'s batches (seed 20261009, `micro=1`):

- **FS-a.** VF0, F3.1's recipe trained without a pair force, read as FLOW-R reads every arm.
- **FS-b.** F3.1 with the selection held per layer share (`topk=frozen`): it is taken at the share's first substep and reused by the later ones, as TKF-A's switch does. The sources' states, the pair potential and the soft weights stay live. At one substep per layer this is the trained model.
- **FS-c.** F3.1 with the selection held and the router term dropped (`topk=frozen router=off`). At a fixed context and selection the pair force is then the exact gradient of the potential. Dropping the term changes the model at the trained step too; the penalty is read against this model's own trained step.

**The checks**, on all three before any penalty (`checks`): the walks reproduce Cell 6b-7's at two and three steps and the trained model at one substep per layer, exactly. With the router term off that comparison is against the trained model with the term off; dropping it moves single logits by up to 0.67 at the trained step. At four substeps per layer F3.1's flow takes one selection per layer and holds it for the three substeps after, two taken and six held. One descriptive reading came with them, on the two check sequences: in F3.1's live flow at four substeps per layer, the share of a query's 16 sources still selected from the layer's first substep. At layer 0 it is 0.81, 0.64 and 0.60 after one, two and three substeps, at layer 1 0.92, 0.72 and 0.41. In TKF-A's fixed-step code model it was 0.93 to 0.96 after one substep in layers 1 to 6, and 0.66 in layer 0. So holding the selection changes F3.1's flow a good deal, and FS2 can tell the two apart.

Each is read by the [convergence criterion](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md#n-flow-criterion): the penalty moves by at most 0.02 nats from four to six substeps per layer and by at most 0.01 from six to eight.

| call | run | prediction | basis | called |
| --- | --- | --- | --- | ---: |
| FS1 | FS-a | VF0's per-layer flow converges | F3.1-mix, with the same split step, converges; its field is small at layer 0 and nearly off at layer 1 (§7.1), so it is close to having no pair force | 70% |
| FS2 | FS-b | F3.1's per-layer flow converges with the selection held | if the jumps of the selection are what keep it from settling; TKF-A found the selection carried nothing on the code models | 40% |
| FS3 | FS-c | F3.1's per-layer flow converges with the selection held and the router term off | if the selection or the router term is the cause | 45% |

**How the outcomes are read.**

- **FS1 hits, and FS2 or FS3 hits:** the routed force keeps F3.1's flow from settling through its selection (FS2) or its router term (FS3 alone).
- **FS1 hits, FS2 and FS3 miss:** the routed force is the cause, but through how its value changes along the motion, not its selection or its router term.
- **FS1 misses:** without any pair force F3.1's recipe does not settle either. The split step stays a candidate, and what needs explaining is why the mixture makes F3.1-mix settle.

**Cost.** One run at a time, each about 25 minutes at a peak near 10 GB of resident memory on an eight-core laptop: about 1.3 hours in all.

**Results.** The three runs took 17, 21 and 20 minutes. Every check passed again in each scored run. Penalties in nats against each model's own trained step, at 4, 6 and 8 substeps per layer, with F3.1 and F3.1-mix as read in §7.1:

| model | 4 | 6 | 8 | change from 4 to 6 | change from 6 to 8 | converges |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| F3.1-mix | 0.113 | 0.113 | 0.113 | −0.0002 | +0.0001 | yes |
| F3.1 | 0.549 | 0.449 | 0.438 | −0.100 | −0.0105 | no |
| FS-a: VF0 | 0.155 | 0.148 | 0.191 | −0.008 | +0.044 | no |
| FS-b: F3.1, selection held | 0.559 | 0.452 | 0.442 | −0.106 | −0.0104 | no |
| FS-c: F3.1, selection held, router term off | 0.558 | 0.452 | 0.442 | −0.106 | −0.0103 | no |

| call | measured | |
| --- | --- | --- |
| FS1 | VF0 meets the first tolerance (−0.008 against 0.02) and misses the second: its penalty rises by 0.044 from six to eight substeps per layer | miss |
| FS2 | −0.106 and −0.0104: still falling at eight substeps per layer, as F3.1 is | miss |
| FS3 | −0.106 and −0.0103 | miss |

- **The routed force's selection and its router term are not why F3.1's flow does not settle.** In the live flow only 0.41 to 0.92 of a query's sources stay selected from a layer's first substep (the checks), yet holding them moves each penalty by at most 0.010 nats. Dropping the router term as well moves them by at most 0.001 more, although it moves single logits by up to 0.67 at the trained step. As on TKF-A's code models, the selection carries nothing the flow notices.
- **Without a pair force the recipe does not settle either, and fails differently.** F3.1's penalty still falls at eight substeps per layer, by 0.0105 nats, just past the tolerance. VF0's settles from four to six and then rises by 0.044. VF0's flow lies 0.19 nats from its trained step, F3.1's 0.44.
- **Neither the landscape's stiffness nor the size of the force orders the three models.** At layer 0 the median $\omega \Delta t$ at the endpoint (Cell 6b-13) is 4.34 for F3.1, 7.43 for F3.1-mix and 16.98 for VF0. Switching the pair force off costs F3.1 30.9% and F3.1-mix 12.1%, and VF0 has none. On both counts F3.1-mix lies between the other two, and it alone settles.

So of the three ways the routed force differs from the mixture inside the flow, the selection and the router term are ruled out, and the size of the force does not order the models. Why the mixture makes F3.1-mix settle is open. Each model is one seed, and no model's flow verdict has been read across training seeds.

## 8. Limits

- The probe reads 2,000 steps of a 32,500-step schedule. An option that starts well may not end well, and one that starts slowly may catch up. The rules prefer a tie to a guess: a change needs a margin larger than the seed-to-seed difference.
- The noise read is one pair of seeds, on one setting. A seed changes the start and the batches together, so it may overstate the noise of two arms that share both.
- The starting bandwidths come from the first layer's inputs, which are the embeddings. Later layers' states may sit at other distances; the layer scale $s_\ell$ and the trained bandwidths have to absorb that.
- With 256 features, the features' force differs from the exact mixture's by about 0.36 relative at the start (§5.1, check 4). KM-R2 found that training through the draw recovers most of what the features lose; that was on a frozen model, and only the arm tests it in training.
- The probe's step times are those of F3.1's two layers on one GPU type. The arm's real cost against the routed force is read on its own run.

## 9. References

- Katharopoulos, A., Vyas, A., Pappas, N. and Fleuret, F. (2020). Transformers are RNNs: fast autoregressive transformers with linear attention. *Proceedings of the 37th International Conference on Machine Learning*, PMLR 119.
- Rahimi, A. and Recht, B. (2007). Random features for large-scale kernel machines. *Advances in Neural Information Processing Systems* 20.
