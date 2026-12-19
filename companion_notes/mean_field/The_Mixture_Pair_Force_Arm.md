# The Mixture Pair Force Arm

**What this note is.** The code of the GPU arm that [KM-R2](Random_Features_for_the_Kernel_Mean_Field_Mixture.md) chose, its checks, and the short GPU probe that sets the two choices no CPU test can make: the distance projection and the starting values. The arm trains F3.1's recipe with the router of the pair force dropped. In its place is a mixture of three Gaussian terms over every earlier token, each term carried by one fixed draw of 256 random features. (Written 2026-12-19.)

**Status 2026-12-19: code written and checked; the probe has not run.** The field is `cfg.vphi_field = 'mixrff'` in `parf/model_parf_multixi.py`. All 22 CPU checks pass on F3.1's step-500 checkpoint (§5). Every routed arm is unchanged, bit for bit (§5.3). The probe is Cell 6b-18 of the ladder notebook, and its pick rules are stated in §6.4 before any run. The arm itself follows once the probe has been read and Cell 0 has been set (§7).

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

## 7. What follows

1. **The probe on the GPU** (Colab A100), and its reading against the rules of §6.4.
2. **Cell 0 set** to the picked projection and starting values. The defaults in `VPHI_MIX_DEFAULTS` move to them, so the arm's tag stays `vfmix`.
3. **The arm**: F3.1's recipe with `VPHI_FIELD = 'mixrff'`, paired against VF0, the twin without the pair force, and against F3.1, as in [parent §11](Kernel_Mean_Field_Pair_Force.md#11-what-would-follow). It is scored on the value earned back and on the step time, with its calls set before it runs.

## 8. Limits

- The probe reads 2,000 steps of a 32,500-step schedule. An option that starts well may not end well, and one that starts slowly may catch up. The rules prefer a tie to a guess: a change needs a margin larger than the seed-to-seed difference.
- The noise read is one pair of seeds, on one setting. A seed changes the start and the batches together, so it may overstate the noise of two arms that share both.
- The starting bandwidths come from the first layer's inputs, which are the embeddings. Later layers' states may sit at other distances; the layer scale $s_\ell$ and the trained bandwidths have to absorb that.
- With 256 features, the features' force differs from the exact mixture's by about 0.36 relative at the start (§5.1, check 4). KM-R2 found that training through the draw recovers most of what the features lose; that was on a frozen model, and only the arm tests it in training.
- The probe's step times are those of F3.1's two layers on one GPU type. The arm's real cost against the routed force is read on its own run.

## 9. References

- Katharopoulos, A., Vyas, A., Pappas, N. and Fleuret, F. (2020). Transformers are RNNs: fast autoregressive transformers with linear attention. *Proceedings of the 37th International Conference on Machine Learning*, PMLR 119.
- Rahimi, A. and Recht, B. (2007). Random features for large-scale kernel machines. *Advances in Neural Information Processing Systems* 20.
