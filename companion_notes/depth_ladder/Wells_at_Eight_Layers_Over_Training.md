# The Wells at Eight Layers over Training (L8-PMX-K16-NP)

**Status 2026-12-02: read on the checkpoints at steps 1,500, 3,000, 5,000 and 25,500, and on SR2-NP-L8's at 1,500, 3,000 and 5,000. Nothing in the arm is broken.** The 16 exact wells reach every token at every layer, they act, and at step 25,500 the model leans on them as heavily as the two-layer arm leans on its own (+156% to remove them, against +150%). What they add at eight layers is a head start: 5.8% at step 1,500, spread over every position, which SR2-NP-L8 has caught up by step 3,000. After that, training moves the wells: at step 1,500 every layer carries the same landscape, by step 5,000 it sits in the top two layers, and at step 25,500 layers 1 to 3 hold the same centres as hills, balanced against the wells of layers 6 and 7 (removing only those hills multiplies the perplexity by 73). The two-layer arm has the same balance, small hills in layer 0 against deep wells in layer 1 (×204 when only the hills go), so the balance is how the trained wells work at either depth, not what goes wrong at eight. This is the depth explanation of the run note (§8.2 there); the step explanation, that a step of 1 leaves the wells too weak to act, does not hold. Source of the question: [L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md), §8.9.

**In brief.**
- **Not silent.** The state is projected by a LayerNorm after every layer, so from layer 1 on every token lies on the sphere of radius $\sqrt{384} = 19.6$, and the shared centres overlap every token at every layer at every step read (§3.1).
- **Not switched off.** The wells' force is 0.1 to 6.7 times the conservative force per layer; at step 25,500 it is 5.7 times at the last layer, against 3.6 times at the second and last layer of the two-layer arm (§3.3).
- **The same kind of object as at two layers.** Beyond the first 128 tokens the wells are a fixed landscape: holding every occupation at its late value costs 0.00% to 0.10% (§3.4).
- **What depth replaces.** The wells' gain over SR2-NP-L8 falls from 5.8% at step 1,500 to 0.4% at 3,000 and 0.0% at 5,000, evenly over the positions of the window (§3.2). At step 5,000 removing the wells costs +13.9% while they gain nothing over the arm without them: the model routes through them a job that SR2-NP-L8 does with its bank.
- **Hills below, wells above, at both depths.** A layer can only scale or flip the one set of centres and widths. Both trained wells arms end with small hills below that shift every token by nearly the same vector and deep wells above that pull back token by token; removing only the hills breaks either model (§3.4, §3.6). It is not what differs between the depths.

## Contents

- [1. The question](#1-the-question)
- [2. The wells, the checkpoints and the readings](#2-the-wells-the-checkpoints-and-the-readings)
- [3. Results](#3-results)
- [4. What it means](#4-what-it-means)
- [5. Caveats](#5-caveats)
- [6. How to rerun](#6-how-to-rerun)

## 1. The question

At two layers the 16 exact wells lower the settled perplexity by 7.35% (SR2-NP 58.51, PMX-K16-NP 54.21) and by 10 to 13% before the decay. At eight layers, against SR2-NP-L8 at the same step, they lower it by 5.5% at step 1,500, by nothing from step 5,000 to 10,000, by 0.8% on average late in the stable phase and by 1.6% over the decay so far (the run note, §4 and §8.9; 1.2% at step 25,500: 52.91 against 53.56). Three readings were set out before the checkpoints arrived:

- **Switched off.** Training drives the depths $a_{\ell v}$ toward zero between steps 1,500 and 5,000.
- **Silent at the deep layers.** One set of centres and widths serves every layer, and the deep layers' tokens fall out of their reach.
- **Active, and replaced by depth.** The wells keep working as at two layers, and SR2-NP-L8 learns the same job without them.

### 1.1 What the logs and the code showed first

**The wells' gain over training, at two depths.** The change in validation perplexity of the wells arm against its partner without wells, at the same step (training logs; two layers: PMX-K16-NP against SR2-NP; eight layers: L8-PMX-K16-NP against SR2-NP-L8):

| step | two layers | eight layers |
| ---: | ---: | ---: |
| 500 | -1.3% | -1.3% |
| 1,000 | -0.8% | -3.2% |
| 1,500 | -1.3% | -5.5% |
| 2,000 | -2.0% | -3.4% |
| 3,000 | -2.7% | -1.4% |
| 4,000 | -5.2% | -0.5% |
| 5,000 | -7.9% | +0.4% |
| 8,000 | -13.1% | +0.4% |
| 10,000 | -12.7% | +0.0% |
| 15,000 | -10.0% | -0.7% |
| 20,000 | -10.1% | -2.0% |
| 25,000 | -8.6% | -1.5% |

- **At eight layers the wells act at a step of 1.** Early in training their gain is larger than at two layers: 5.5% at step 1,500, four times the two-layer gain at that step. So the step explanation of the run note's §8.2, in the form "at a step of 1 the wells barely act", does not hold for the early model.
- **Their benefit goes in one window.** Between steps 1,500 and 5,000, just after the warm-up ends (step 1,625), the eight-layer gain falls to zero, while the two-layer gain starts to grow; it reaches 13% at step 8,000. Whatever removes the benefit at depth happens in that window, and the checkpoints of that window can show it.

**The wells' gradient.** The step line names the parameter group with the largest gradient norm before the per-group clip (`top[...]`). The wells' parameters (`pm_mu`, `pm_log_kappa2`, `pm_logit_lambda`, `pm_depth`) form the group `pm_`, clipped at 0.3 (`POISSON_MODE_CLIP`); at two layers 99% of its squared norm is `pm_depth` ([Cell 6b-15](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-15) on PMX-K16-NP).

| steps | two layers: `pm_` largest | its norm, median | eight layers: `pm_` largest | its norm, median |
| --- | ---: | ---: | ---: | ---: |
| 1,625 to 4,000 | 29% of steps | 0.6 | 0% (`depth_code` in all) | |
| 4,000 to 10,000 | 74% | 0.5 | 77% | 0.3 |
| 10,000 to 21,125 | 90% | 0.5 | 63% | 0.4 |
| 21,125 to 32,500 | 78% | 0.3 | 34% (to step 25,000) | 0.4 |

In the window where the eight-layer gain disappears, the wells' depths received a smaller gradient than at two layers. The clip is not by itself a cause: under Adam a clip that scales a group's gradient by a steady factor barely changes the step (the notebook's comment on the `log_tau` clip). The reading is about the size of the gradient, not about the clip.

**What the code shows.** The layer step handles the wells with the layer's own step and index (`model_parf_multixi.py`, the `pmx` branch: the wells' quadratic at the layer's input state, the kick that subtracts it, the friction inside the exact flow): no step-size or layer-index defect. The rank budget is the same in every arm (`LOWRANK_MAX_MODES = 16`, the notebook's default). One structural fact matters at depth: one set of centres $\mu_v$ (`pm_mu`, $K \times d$) and widths $\kappa_v$ (`pm_log_kappa2`, $K$) serves every layer, and only the depths are per layer (`pm_depth`, $L \times K$). At two layers it serves two state clouds (median norm of the layer input 3.0 and 19.6, centres at 15.0, every token reached at both layers); at eight layers it serves eight.

**What the wells are at two layers.** `pm_static_landscape.py`, run earlier on the two-layer wells arms, replaces each occupation $\phi_v(t)$ by its late value, the mean over the batch and positions 256 to 511, from token 128 on (`static_128`) or everywhere (`static`), or removes the wells (`off`):

| arm | `static_128` | `static` | `static`, first 16 tokens | `off` |
| --- | ---: | ---: | ---: | ---: |
| PMX, 64 wells, pair force | +0.02% | +1.03% | +19.4% | +165% |
| PM2-PMX16, 2 wells, pair force | +0.00% | +1.25% | +26.0% | +100% |
| FO-b-PMX-K16-NP, 16 wells, first order | +0.00% | +2.04% | +61.8% | +383% |

So beyond the first few dozen tokens the wells are a fixed landscape: 16 broad Gaussians, the same for every context, with a depth per layer, plus a clock over the first tokens. The cost of removing them grows with position.

**Where the gains sit, by position** (`nll_by_position.py`, best checkpoints, the probes' 16 windows; perplexity change, paired by sequence; the spreads over the 16 sequences are in `scaleup/results/wells_at_depth/`):

| comparison | all | tokens 0 to 15 | 16 to 63 | 64 to 127 | 128 to 255 | 256 to 511 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| the wells at two layers (PMX-K16-NP against SR2-NP) | -5.7% | +1.0% | -7.0% | -1.9% | -5.7% | -6.9% |
| depth (SR2-NP-L8 against SR2-NP) | -14.3% | -0.3% | -11.5% | -10.4% | -16.2% | -15.7% |
| SR2-NP-L8 against PMX-K16-NP | -9.1% | -1.4% | -4.8% | -8.7% | -11.2% | -9.5% |

Neither gain is a start-of-window effect: both spread across the positions from token 16 on, and neither helps the first 16 tokens. With 16 sequences the standard error of a bucket is a quarter of its spread, 1 to 4%, so only the overall shape is read here, not the differences between buckets. Depth's gain is larger in every bucket. A fixed extra landscape, which is what the wells add at two layers, is what eight layers of $V_{\theta}$ may supply on their own: the depth explanation of the run note's §8.2, with a mechanism; the checkpoints test it for this arm (§3).

## 2. The wells, the checkpoints and the readings

### 2.1 The wells

Each of the $K = 16$ wells $v$ has a centre $\mu_{v} \in \mathbb{R}^{d}$, $d = 384$, a width $\kappa_{v}$ and a decay $\lambda_{v} \in (0, 1)$, shared by every layer, and a depth $a_{\ell v}$ for each layer $\ell$ (`model_parf_multixi.py`: `pm_mu` $(K, d)$, `pm_log_kappa2` and `pm_logit_lambda` $(K)$, `pm_depth` $(L, K)$). The overlap of token $s$ with well $v$ and the occupation of well $v$ at position $t$ are

$$E_{v}(s) = \exp\left(-\kappa_{v}^{2} \lVert h_{s} - \mu_{v} \rVert^{2}\right), \qquad \phi_{v}(t) = \sum_{s \lt t} \lambda_{v}^{\,t-1-s} E_{v}(s),$$

with $h_{s}$ the state at the layer's input, so $\phi_{v}(t)$ reads only earlier tokens. At layer $\ell$ the wells add the potential

$$U_{\ell}(h_{t}) = -\sum_{v=1}^{K} \phi_{v}(t) a_{\ell v} \exp\left(-\kappa_{v}^{2} \lVert h_{t} - \mu_{v} \rVert^{2}\right).$$

A positive depth makes a well, which pulls the state toward $\mu_{v}$; a negative one makes a hill, which pushes it away. In PMX each layer expands $U_{\ell}$ to second order at its input state and integrates that quadratic exactly over the layer's step together with $V_{\theta}$'s stiff part (`poisson_mode_quadratic`, and the `pmx` branch of `_layer_step_langevin_core`). After every layer the state is projected by a LayerNorm without a learned scale (`ln_after_step`), so it has mean zero over its coordinates and norm $\sqrt{d} = 19.6$.

### 2.2 The checkpoints

| arm | steps | from |
| --- | --- | --- |
| L8-PMX-K16-NP | 1,500, 3,000, 5,000 (the best checkpoints of those steps) and 25,500 (the running best of session 2) | the author's Drive, 2026-12-01 |
| SR2-NP-L8 | 1,500, 3,000, 5,000 (best checkpoints) | the same |
| PMX-K16-NP (two layers), for comparison | the best checkpoint | machine A |

Every reading runs on CPU for inference only, from the checkpoint rebuilt from its run folder's tag (`debug/code_arm.py`, `build`), on OpenWebText's validation split: the probes' 16 windows, 4 batches of 4 sequences of 512 tokens drawn with seed 20261009, unless said otherwise. Changes in perplexity are paired by sequence; the spread over the 16 sequences is in the output files.

### 2.3 The readings

**R1, the wells layer by layer** (`debug/pm_depth_readout.py`, one batch of 4 × 512 tokens). From the parameters: the effective depths $a_{\ell v}$ of every layer, the half-lives $-\ln 2 / \ln \lambda_{v}$ in tokens, and $\kappa_{v}^{2} d$. From a forward pass, at each layer's input state: the median $\lVert h \rVert$, the mean overlap $E_{v}$ over tokens and wells, the share of tokens whose largest overlap exceeds 0.01, the median norm of the wells' force, and the model's own ratio of the wells' force to the conservative force at the layer's kick (`pm_share`, the norm over the batch of each). Why: under "switched off" the depths fall toward zero; under "silent" the deep layers' overlaps fall toward zero.

**R2, where the two arms differ by position** (`debug/nll_by_position.py`). The per-token loss of each checkpoint on the 16 windows; for the wells arm $b$ against SR2-NP-L8 $a$ at the same step, the perplexity change

$$\exp\left(\bar{n}_{b} - \bar{n}_{a}\right) - 1,$$

with $\bar{n}$ an arm's mean loss per token, overall and in the position buckets 0–15, 16–63, 64–127, 128–255 and 256–511. Why: a gain from the wells' start-of-sequence clock would sit in the first buckets; a gain from the fixed landscape would spread over all of them.

**R3, clock or fixed landscape** (`debug/pm_static_landscape.py`, mode `tag`). Every occupation $\phi_{v}(t)$ replaced by its late value, the mean over the batch and positions 256 to 511, at every position (`static`) or from position 128 on (`static_128`); or the wells removed (`off`, $\phi = 0$). Why: at two layers `static_128` costs nothing and `off` costs +100% to +383% in the three wells arms read (the run note, §8.9); if the eight-layer wells are the same kind of object, the profile repeats.

**R5, the wells removed layer by layer** (`debug/pm_layer_ablation.py`, new). The depths of a group of layers set to zero, so no well acts there and every other layer is unchanged; the occupations are still read from each layer's own state. Groups: layer 0, layers 1–3, layers 4–5, layers 6–7, and all eight (which must equal R3's `off`, and does to the second decimal at every step); on PMX-K16-NP at two layers, layer 0, layer 1 and both. Why: R1 says where the depths are large; this says which layers' wells the trained model depends on.

**R4, the readings of the run note's §8.8 at step 25,500**: WD1 (`debug/mechanism_ablations.py`, the wells' occupations or the context channels taken from another sequence), WD2 (`debug/layer_force_split.py`, the force of each layer split into $V_{\theta}$'s and the wells', and the cosine between them), WD3 (`debug/wd3_position_probe.py`, the position read linearly from the state of each layer).

**R6, the coherence of the wells' force** (R1 with one column added). Over the tokens $t$ of a layer,

$$C_{\ell} = \frac{\lVert \sum_{t} F_{\ell}(t) \rVert}{\sum_{t} \lVert F_{\ell}(t) \rVert},$$

with $F_{\ell}(t)$ the wells' force on token $t$; also for the part of $F_{\ell}(t)$ tangent to the state, $F - (F \cdot h) h / \lVert h \rVert^{2}$, since the LayerNorm after the layer removes the radial part. $C_{\ell} = 1$ when every token gets the same vector, a drift common to all; near 0 when the force has no common direction. Why: broad Gaussian wells seen from a sphere are close to linear tilts, so the wells could be acting as a learned drift per layer, which depth can supply in other ways.

`pm_depth_readout.py` reproduces [Cell 6b-15](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-15) on PMX-K16-NP (force shares 0.56 and 3.62 against 0.558 and 3.675; the same half-lives and widths; 42 s, 7.4 GB). `nll_by_position.py` on the three best checkpoints above took 133 s and 13.4 GB. Both outputs, from before the checkpoints arrived, are in `scaleup/results/wells_at_depth/`.

Peak memory per run 17 to 24 GB, 6 threads, one run at a time.

## 3. Results

### 3.1 The wells reach every token at every layer

At every step read and every layer, 100% of the tokens have an overlap above 0.01 with some well (R1). From layer 1 on the median $\lVert h \rVert$ is 19.6 at every layer, the LayerNorm's radius; the centres' median norm is 13.4 to 16.9, so they sit inside the sphere and every token is about as far from them at layer 7 as at layer 1. The mean overlap is the same at layers 1 to 7 within 0.005 (0.29 at step 1,500, 0.41 at step 25,500). The "silent" reading is excluded by the construction of the model.

### 3.2 The head start

The wells arm against SR2-NP-L8 at the same step (R2; perplexity on the 16 windows: 174.94 against 185.68, 116.66 against 117.13, 91.43 against 91.44):

| step | all | tokens 0 to 15 | 16 to 63 | 64 to 127 | 128 to 255 | 256 to 511 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,500 | -5.8% | -4.8% | -5.1% | -4.1% | -8.6% | -5.0% |
| 3,000 | -0.4% | +0.1% | -2.7% | -3.5% | +0.7% | +0.2% |
| 5,000 | -0.0% | +1.8% | +2.1% | -6.2% | -2.0% | +2.1% |

The early gain is spread over every bucket, the first 16 tokens included, so it is not the wells' clock. It is gone in every bucket by step 3,000. The standard error of a bucket is a quarter of its spread over the 16 sequences, 1 to 6% here, so only the overall shape is read.

### 3.3 Where the wells sit

![The effective depth of each well at each layer, at four steps](../figures/wells_at_depth/wd_depths.png)

*The depth of each of the 16 wells at each of the 8 layers. Blue: a well, which attracts; red: a hill, which repels.*

| step | depth profile across layers 1 to 7 | where the wells' force is large |
| ---: | --- | --- |
| 1,500 | the same profile at every layer, scaled (correlation between layers 0.99 to 1.00); every depth of layers 1 to 6 positive | layers 1 to 6: 4.2 to 5.9 times the conservative force |
| 3,000 | layers 2 to 4 shallower; correlation 0.94 to 1.00 | layers 1, 6, 7: 2.7 to 4.3 times |
| 5,000 | layers 1 to 4 small (largest depth 0.15 to 0.29), the shallow wells already hills in layers 2 to 4; correlation 0.85 to 0.99 | layers 6, 7: 4.1 and 6.7 times |
| 25,500 | layers 1 to 3 mostly hills, layers 4 and 5 a few shallow wells and hills, layers 6 and 7 deep wells; correlation 0.09 to 0.99 | layers 1, 6, 7: 3.2, 2.7 and 5.7 times |

![The wells' gain over training at two and eight layers, and the wells' force layer by layer](../figures/wells_at_depth/wd_gain_share.png)

*Left: the wells arm against its partner without wells, from the training logs' evaluations. Right: R1's ratio of the wells' force to the conservative force at each layer's kick, at the four steps.*

Layer 0, whose input is the embedding ($\lVert h \rVert$ 0.8 at step 1,500 to 3.2 at step 25,500), has small depths, mostly negative (largest magnitude 0.07 to 0.11); its force is 0.2 to 0.6 times the conservative force. Over training the wells also narrow in time and widen in space: median half-life 28 tokens at step 1,500, 9.5 at step 25,500 (two layers: 7.7); median $\kappa^{2} d$ 0.71 and 0.50 (two layers: 0.57).

### 3.4 What the model routes through the wells

**Clock or fixed landscape** (R3; perplexity change against the unchanged model):

| step | `static` | `static_128` | `off` | `off`, tokens 0 to 15 | `off`, 256 to 511 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,500 | +0.25% | +0.04% | +17.4% | +1.5% | +19.9% |
| 5,000 | +0.29% | -0.00% | +13.9% | +1.7% | +15.3% |
| 25,500 | +0.77% | +0.10% | +156.4% | +21.7% | +178.8% |

At every step the wells are a fixed landscape beyond the first tokens, as at two layers, and removing them costs more the further along the window. By step 25,500 the model depends on them as much as the two-layer arm on its own (+150.4%, the run note's §8.3).

**Layer by layer** (R5; perplexity change with the wells removed in the layers named):

| step | layer 0 | layers 1–3 | layers 4–5 | layers 6–7 | all |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,500 | +17.6% | +16.2% | +3.8% | +0.2% | +17.4% |
| 5,000 | +3.1% | +10.5% | +5.5% | +15.5% | +13.9% |
| 25,500 | +131.4% | +7,241% | +2.3% | +162.4% | +156.4% |

![The perplexity ratio with the wells removed in a group of layers](../figures/wells_at_depth/wd_removal.png)

*Removed against intact, on a logarithmic axis. Left, eight layers: at step 25,500, removing the hills of layers 1 to 3 while the wells of layers 6 and 7 stay multiplies the perplexity by 73. Right, two layers at the best checkpoint: removing the hills of layer 0 while the wells of layer 1 stay multiplies it by 204.*

- **At step 1,500 the model uses the wells of the early layers.** Removing those of layer 0 alone costs as much as removing all; the top layers' wells, as deep as the others, cost nothing to remove.
- **At step 5,000 the use has moved up.** The top two layers' wells cost the most, and no group costs much more than all together.
- **At step 25,500 the layers oppose each other.** The hills of layers 1 to 3 and the wells of layers 6 and 7 act on the same centres with opposite signs. Removing the top wells costs about as much as removing everything (+162% and +156%); removing only the hills leaves the top wells pulling without the displacement they were trained against, and the model fails (×73). Layer 0's small depths cost +131% to remove: a small change at the embedding propagates through the balance above it.
- **The two-layer arm is built the same way.** PMX-K16-NP's layer 0 has small depths, 13 of the 16 negative (largest magnitude 0.22), and its layer 1 deep wells (to 0.93). Removing both costs +150.4%, layer 1's alone +175.1%, layer 0's alone +20,272% (×204). Small hills below and deep wells above, balanced, is how the trained wells work at two layers too, where they are worth 7.35%; at eight layers it is spread over more layers, not new.

### 3.5 The run note's readings at step 25,500

**WD2, each layer's force split into the bank's and the wells'** (medians over tokens of the force norms, per unit time, read as in the run note's §8.4; two layers from there):

| layer | force from the bank | force from the wells | cosine between them |
| ---: | ---: | ---: | ---: |
| 0 | 0.275 | 0.085 | 0.46 |
| 1 | 0.090 | 0.311 | 0.17 |
| 2 | 0.098 | 0.125 | -0.32 |
| 3 | 0.093 | 0.073 | 0.06 |
| 4 | 0.119 | 0.016 | 0.19 |
| 5 | 0.114 | 0.020 | -0.14 |
| 6 | 0.186 | 0.513 | 0.07 |
| 7 | 0.195 | 1.146 | 0.05 |
| two layers, 0 | 0.158 | 0.092 | 0.39 |
| two layers, 1 | 0.164 | 0.618 | 0.08 |

At the last layer the wells push 5.9 times harder than the bank and nearly at right angles to it, as at the last of two layers (3.8 times, cosine 0.08). In layers 4 and 5 they barely push. The force is per unit time; at a step of 1 a layer moves the state a quarter as far per unit force as at a step of 4.

**WD3, the position read from the state** ($R^{2}$ of a ridge regression from $h$ to $\log(1 + t)$, held-out batch; spread over the held-out batches 0.02 to 0.04 here; the other three arms from the run note's §8.4, at their best checkpoints):

| state | SR2-NP | PMX-K16-NP | SR2-NP-L8 | L8-PMX-K16-NP, step 25,500 |
| --- | ---: | ---: | ---: | ---: |
| input of layer 0 | 0.574 | 0.603 | 0.497 | 0.510 |
| output of layer 0 | 0.640 | 0.792 | 0.614 | 0.639 |
| output of layer 1 | 0.017 | 0.061 | 0.602 | 0.682 |
| output of layer 2 | | | 0.589 | 0.685 |
| output of layer 3 | | | 0.566 | 0.698 |
| output of layer 4 | | | 0.515 | 0.711 |
| output of layer 5 | | | 0.371 | 0.708 |
| output of layer 6 | | | 0.163 | 0.649 |
| output of layer 7 | | | 0.056 | 0.180 |

The wells still add position at a step of 1: the wells arm knows the position better than SR2-NP-L8 at every layer, and keeps it to layer 6 (0.65 against 0.16), where SR2-NP-L8 has dropped it. After the first layer it does not reach the two-layer wells arm's 0.79. The extra position is worth at most the 1.2% the arm gains. SR2-NP-L8 is read at the end of its training and this arm at step 25,500, so the columns differ in training stage too.

**WD1, content swaps** (`mechanism_ablations.py`; base perplexity 56.54; the other arms from the run note's §8.3 and §8.4):

| variant | L8-PMX-K16-NP, step 25,500 | SR2-NP-L8 | PMX-K16-NP (two layers) |
| --- | ---: | ---: | ---: |
| the wells' occupations from another sequence (`wells_swap`) | +0.10% | | 0.00% |
| the three context channels from another sequence (`xi_ctx_swap`) | +326% | +376% | +348% |

The wells stay positional at depth: what a token's occupations carry is its position, not its text. The model keeps about as much in its context channels as SR2-NP-L8 and the two-layer wells arm (per-sequence spread about 40%). The variant `xi_ctx_posmean` (the context channels averaged over the sequences at each position) stops this model: $V_{\theta}$'s Gram matrix becomes so ill-conditioned that its float64 decomposition does not converge, so it is left out; on SR2-NP-L8 it costs +100.9%.

### 3.6 At depth the wells act mostly as a drift

The coherence of the wells' force over the tokens of a layer, of its part tangent to the state (R6; one batch; the full force's coherence is in the output files):

| layer | step 1,500 | step 5,000 | step 25,500 |
| ---: | ---: | ---: | ---: |
| 0 | 0.988 | 0.991 | 0.989 |
| 1 | 0.962 | 0.992 | 0.995 |
| 2 | 0.961 | 0.991 | 0.993 |
| 3 | 0.963 | 0.991 | 0.990 |
| 4 | 0.967 | 0.992 | 0.997 |
| 5 | 0.968 | 0.978 | 0.994 |
| 6 | 0.970 | 0.957 | 0.849 |
| 7 | 0.988 | 0.956 | 0.732 |

Two layers, PMX-K16-NP: 0.991 and 0.990 at step 500, 0.996 and 0.815 at its best checkpoint.

- **Below the top layers the wells give every token nearly the same push along the sphere.** A tangent coherence of 0.96 to 0.997 means the force is close to one fixed vector, projected onto each token's tangent plane. This is what broad wells give: $\kappa^{2} d$ of 0.4 to 0.9 on a sphere of radius 19.6 makes each Gaussian nearly a linear tilt, and with the occupations levelled off (R3) the sum is close to a constant drift per layer. At layers 1 to 7 the full force is much less coherent (0.25 to 0.94) only because of its radial part, which the LayerNorm removes.
- **Only the last layers become token-dependent,** and only late: 0.85 and 0.73 at step 25,500, like the last of two layers (0.82).
- **So the balance of §3.4 reads as a drift and a correction.** The hills of layers 1 to 3 shift every token by nearly the same vector; the wells of layers 6 and 7 pull back by an amount that depends on where each token is. Without the hills the top wells' pull is not offset, and every token is moved too far.
- **Why depth can take this over (a reading, not a measurement).** A near-constant drift per layer is a simple thing to supply, and eight layers of $V_{\theta}$ can build its effect over the stack; at two layers the wells keep paying to the end. SR2-NP-L8's bank was not decomposed the same way.

## 4. What it means

**Is something wrong with the arm?** No defect was found in the code or in the run. The wells reach every token (§3.1), act with forces several times the bank's (§3.3), are the same fixed landscape plus start-of-window clock as at two layers (§3.4), and the trained model depends on them as much as the two-layer one (§3.4). The arm does what the wells do; the eight-layer model without them does the same job another way.

**Which explanation of the run note's §8.2.** Its table (§8.7 there) reads:

| reading | the step explanation predicts | the depth explanation predicts | measured |
| --- | --- | --- | --- |
| removing the wells at eight layers | a small cost | a large cost, as at two layers | +156%, against +150% at two layers |
| the wells' share of the force | well below two layers | similar to two layers | 5.9 times the bank's at the last layer, against 3.8 |
| position in the state | does not decide | SR2-NP-L8 short of the wells arm, as SR2-NP is at two layers | the wells arm above SR2-NP-L8 at every layer |

and the early checkpoints add the timing: at a step of 1 the wells act from the start, with a gain at step 1,500 four times their two-layer gain at that step. **It is the depth explanation.** The fix of the run note's §8.6, holding the wells' quadratic for four time units, addresses the step explanation and is not indicated.

**What depth replaces, and when.** The wells give a fixed landscape at once, before the bank has learned one. Eight layers of $V_{\theta}$ learn an equivalent within the first 3,000 steps (about 50M tokens), after which the wells' gain is gone in every position bucket (§3.2); two layers never do, and there the wells' gain keeps growing to step 8,000. From step 3,000 on, the eight-layer wells arm routes through the wells what SR2-NP-L8 routes through its bank, at 1.3 to 1.6 times the cost per step (the run note, §4: 1.28 to 1.49 expected, 1.55 measured on the G4 against SR2-NP-L8 on an A100).

**An addition that turns into a substitute.** In the terms of [the competing-mechanisms note](../Competing_Mechanisms_Families_Dominance_and_Substitution.md) (§6.1 there), the wells are an addition at two layers and become a substitute at eight at about step 3,000: their value, the paired gain, falls to zero while the reliance, the cost of removing them, stays high and grows (+13.9% at step 5,000, +156% at step 25,500). The step at which the paired gain vanishes is the measurement that tells the two apart.

**The shared centres.** One set of centres and widths serves every layer, and a layer can only scale or flip it. Training starts at eight layers by applying the same landscape at every layer, moves it to the top two layers, and ends with hills below and wells above, tightly balanced (×73 when the balance is broken). The two-layer arm ends in the same arrangement (×204), and there the wells pay 7.35%, so the arrangement does not explain why they pay little at eight. Whether per-layer centres and widths would change the outcome at depth is not measured, and nothing here points to them. Not proposed.

**Consequences.**
- **The provisional plan of the run note (§8.7), depth row:** no fix; the wells' use case is the shallow models, *a better shallow model at a fixed number of tokens, about level in compute* (the run note, §8.5), and the book wording follows when the run ends and LW1 to LW4 are scored.
- **The 2B trunks** of the parity plan stay without wells, as planned ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md)).
- **A head start is not a use at depth.** Fewer tokens to step 3,000's level does not pay for 1.3 to 1.6 times the cost of every step.

## 5. Caveats

- **One run and four checkpoints.** The order of events between steps 1,500 and 5,000 is read from three checkpoints; what happens between 5,000 and 25,500, when the hills form, is not resolved.
- **Inference only.** Removing a group of wells measures how much the trained model routes through them, not what they are worth: a model trained without them routes through something else. The wells' worth is the paired gain against SR2-NP-L8 (§3.2), 0 to 2% from step 3,000 on.
- **R1 reads one batch** (4 × 512 tokens); its depths come from the parameters and do not depend on the batch.
- **The first-16-token buckets** are noisy (spread 13 to 24%).

## 6. How to rerun

From `notebooks/conservative_arch/scaleup/debug`, one at a time, with the run folders in `~/Downloads` (`F` the run folder, `C` a checkpoint file in its `checkpoints/`):

```bash
python3 pm_depth_readout.py OUT folder=$F ckpts=$C1,$C2 threads=6                                   # R1, R6
python3 nll_by_position.py OUT a=$F_A:$C_A b=$F_B:$C_B pairs=b/a threads=6                          # R2
python3 pm_static_landscape.py OUT tag threads=6 folder=$F ckpt=$C                                  # R3
python3 pm_layer_ablation.py OUT folder=$F ckpts=$C groups=all:0-7,l0:0,low:1-3,mid:4-5,top:6-7 threads=6   # R5
python3 mechanism_ablations.py OUT tag threads=6 folder=$F ckpt=$C variants=wells_swap,xi_ctx_swap  # WD1
THREADS=6 CKPT=$C python3 layer_force_split.py so $F OUT                                            # WD2
THREADS=6 python3 wd3_position_probe.py OUT $F ckpt=$C                                              # WD3
```

The outputs are in `scaleup/results/wells_at_depth/`; the figures come from `companion_notes/figures/_make_wells_at_depth_figs.py`.
