# Laminar or Turbulent? A Flow Analogy for Transformers and the Conservative Models

**Status (2026-12-13).** Settled: the analogy "an attention-based transformer is a turbulent flow, the conservative Lagrangian models a laminar one" is not used in this form, and the author agreed. The author adopted the framing of §4 for the book's introduction. The test of §5 has calls LT1 to LT5, set before it ran and confirmed by the author; it ran on 2026-12-13 and two of the five hit (§6). Neither model shows sensitive dependence, and what separates them is how much of each step depends on the other tokens.

**Answer in short.**

- Half of the intuition is measured. The conservative model's path through the layers is smooth and the transformer's is not. SR2-NP-L8's successive layer steps point nearly the same way (cosine 0.79 to 0.96). The parameter-matched GPT-2's are nearly orthogonal (0.12 to 0.35), and its successive blocks compute maps that differ as much as unrelated ones ([Depth_Smoothness_GPT2_vs_Conservative.md](Depth_Smoothness_GPT2_vs_Conservative.md), §6).
- "Turbulent" claims more than roughness, and the rest of what it claims is not found or points the other way. Turbulence is a regime of one fixed law, with chaos and an energy cascade. What is measured of the transformer is that no fixed law fits it, and the autonomous fit that does best is first order, which in fluid terms is the friction-dominated side. Self-attention tends to cluster tokens, not to mix them.
- Neither family shows the defining marker, sensitive dependence (§6). A small random perturbation of the states at the first layer shrinks through both stacks: to 0.27 of its size through the matched GPT-2, 0.70 through SR2-NP-L8 and 0.16 through GPT-2 small. Started at the matched GPT-2's layer 2, its third block, it grows by a factor of about 2 over the remaining six blocks, and the growth dies out before the top.
- What does separate the families is the coupling. About half of the sensitivity of a transformer block's update lies in the other tokens' states (0.54 in the matched GPT-2, 0.55 in GPT-2 small), under a fifth of a conservative layer's (0.18).
- A fairer framing: a smooth flow in a landscape, against a chain of unrelated kicks (§4).

## Contents

- [1. Definitions](#1-definitions)
- [2. The markers, measured](#2-the-markers-measured)
- [3. What the image does catch](#3-what-the-image-does-catch)
- [4. A fairer framing](#4-a-fairer-framing)
- [5. The test that would decide](#5-the-test-that-would-decide)
- [6. Results](#6-results)
- [7. Sources](#7-sources)

## 1. Definitions

**Laminar and turbulent flow.** The Reynolds number $\mathrm{Re} = U L / \nu$, with $U$ a typical speed, $L$ a typical length and $\nu$ the viscosity, compares the fluid's inertia with its internal friction. At low Reynolds number the flow is laminar: friction dominates, parcels of fluid on neighbouring streamlines stay neighbours, and the flow is predictable. At high Reynolds number it becomes turbulent, a regime of the same equations (Navier–Stokes) with three markers:

- small differences grow exponentially (sensitive dependence, or chaos);
- energy passes from large eddies to ever smaller ones, where friction finally removes it (the cascade);
- neighbouring parcels separate and mix.

**Sensitive dependence.** A small perturbation of the state grows by a factor $e^{\lambda t}$ over a time $t$; $\lambda$ is the largest Lyapunov exponent. Over a finite horizon, such as a stack of layers, the measured rate is a finite-time Lyapunov exponent.

**Autonomous and non-autonomous.** A flow is autonomous when one fixed vector field drives it, $\dot{h} = F(h)$, and non-autonomous when the field changes with time: here with the layer, or with the input. Turbulence is autonomous: the Navier–Stokes equations do not change while the flow is turbulent.

**The depth path.** The states of one token as it enters each layer, read with the layer index as time.

## 2. The markers, measured

| marker | the transformer | the conservative model | source |
| --- | --- | --- | --- |
| smooth depth path | no: successive steps nearly orthogonal, cosine 0.12 to 0.35 (FF14), 0.14 to 0.55 (GPT-2 small) | yes: 0.79 to 0.96 (SR2-NP-L8) | depth smoothness, §6.2 and §6.6 |
| one fixed law | no: successive blocks' maps differ by 1.16 to 1.60 of a step, against 1.41 for unrelated maps; an autonomous first-order fit explains at most about 30% of the variance | nearly: the learned depth code makes successive maps differ by a fifth to a third of a step | depth smoothness, §6.2; book, Experiment A and its per-layer sweep |
| inertia over friction | the autonomous fits that fit at all are first order, read in the book as overdamped; weak evidence, since they explain at most 30% | in Gen 3 the forces' work is 1.4 to 4.3 times friction's removal at every layer of SR2-NP-L8, so the kinetic energy grows | book, Experiment A; the earlier damping reading, §5 |
| sensitive dependence | no: a random perturbation at layer 0 shrinks to 0.27 (FF14) and 0.16 (GPT-2 small); started at FF14's layer 2, it grows by 1.9 over six blocks | no: it shrinks to 0.70 (SR2-NP-L8) | §6 |
| many-body part of a step | about half of a block's update (0.54 FF14, 0.55 GPT-2 small) | under a fifth of a layer's update (0.18) | §6 |
| mixing of neighbours | groups the words of a constituent together | groups them too, through its context field | synchronization programme, §23 |
| energy cascade | no counterpart | no counterpart | |

Three readings follow.

- **The smoothness half stands.** It is the measured content of "laminar". At the trained step SR2-NP-L8 lies 2% to 26% of a step from the flow its layer samples. The matched GPT-2 lies 34% to 81% of a step away, and the stack of its block flows is no language model at any step count tried.
- **The regime half does not.** The transformer's measured property is non-autonomy, a property of the law and not of its regime: a laminar flow can be non-autonomous, as pulsing blood flow is, and a turbulent one is autonomous. Read by Reynolds number, the labels would if anything come out reversed: the transformer's best autonomous fit is overdamped, and the conservative models are the ones whose forces outweigh friction.
- **Chaos, the defining marker, is not found.** A random perturbation shrinks through both stacks (§6). The mathematics of self-attention as particle dynamics predicts that tokens cluster (Geshkovski et al. 2023), and the synchronization tests found the matched GPT-2 grouping the words of a constituent together, as the conservative models do, by a different mechanism. Clustering is ordering, the opposite of turbulent mixing. A stack of 8 to 16 layers also gives little time for chaos to develop.

## 3. What the image does catch

- **Roughness.** The transformer's depth path is jagged and the conservative model's is smooth (§2).
- **A flow that steers itself.** In the Navier–Stokes equations the velocity carries itself along, through the term $(u \cdot \nabla) u$, and that term is what makes a fluid turbulent at high Reynolds number. In attention the mixing weights are computed from the very states being mixed, $\mathrm{softmax}(q_i \cdot k_j)$, so the tokens redraw their own coupling at every layer. Attention has the ingredient of turbulence; on present evidence it does not have the regime.
- **A term a mean-flow model cannot close.** The book reads the attention component, seen from any autonomous model, as an irreducible "noise" source (Experiment A). A model of a turbulent flow's mean has the same kind of residue: the Reynolds stress, which the mean flow alone does not determine.

## 4. A fairer framing

**The conservative model: a smooth flow in a landscape.** Each token is a particle that moves with friction in a learned landscape. The force is the gradient of one scalar, whose shape the context sets, and the paths bend the way that force pulls (cosine 0.67 to 0.79 on the Riemannian battery's models, [The_Diagnostic_Battery_Read_Again.md](../riemannian/The_Diagnostic_Battery_Read_Again.md#4-arm-2-in-layer-time)). The path is smooth within each layer, with a moderate change of the force and a LayerNorm projection at each layer boundary.

**The transformer: a chain of unrelated kicks.** Each block applies its own map, about as unrelated to the previous block's as two random maps are. The tokens pull one another in pairs, with weights set by the content of each pair and not mutual. The weight $A_{ij}$ that token $i$ gives token $j$ comes from $i$'s query against $j$'s key, normalized over $i$'s own context, and it would differ from $A_{ji}$ even without the causal mask; the mask alone makes any causal model's coupling one-way, so it is not what matters here. Pulls of that kind derive, in general, from no shared energy. Causality makes every causal language model one-way, the conservative ones included; what differs is how the coupling is set. In the conservative models it passes through a shared field that each token's landscape reads, like cells that synchronize through a chemical they all secrete and all sense ([Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md](../Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md#20-clustered-not-global-synchronization), §20). The test of §5 puts a number on the difference: the share of a step's sensitivity that lies in the other tokens' states (§6).

## 5. The test that would decide

Turbulence would become a measured claim only through its defining marker, sensitive dependence. The test measures it, and the many-body part of each step, on FF14 and SR2-NP-L8 at their best checkpoints, with GPT-2 small as a reference without calls.

**Tokens.** The depth-smoothness note's path set: 16 windows of 160 OpenWebText validation tokens, read at positions 32 to 159 (2,048 tokens).

**Coordinates.** Each token's state is read in normalized coordinates, $n(h) = (h - \bar{h}) / s(h)$, with $\bar{h}$ the mean of its $d$ entries and $s(h)$ their standard deviation. This is the final LayerNorm without its affine part, so both models are read on the same sphere, and the growth of GPT-2's residual stream along depth does not count as growth of a perturbation. A perturbation of token $t$ is $\epsilon s(h_t) u_t$, with $u_t$ a random unit vector orthogonal to the constant vector and to $n(h_t)$: it moves $n(h_t)$ by $\epsilon u_t$ to first order. SR2-NP-L8 carries a velocity as the pair $(h, h_{\mathrm{prev}})$; both are shifted by the same amount, so the perturbation moves the position and leaves the velocity.

**Method.** Central finite differences in float64, $\epsilon = 10^{-4}$, checked against $\epsilon = 10^{-5}$. They need only forward passes, through each model's own layer code, and no gradient through the conservative model's force, which is itself an autograd gradient. The conservative model's layers are replayed from the inputs recorded in its own forward pass, a replay that reproduces every layer exactly.

**Growth.** All tokens at positions 32 to 159 are perturbed together, each by a random direction as above, at the entry of layer $\ell$. The growth to layer $\ell'$ is

$$G_{\ell \to \ell'} = \frac{\lVert n(H_{\ell'}^{+}) - n(H_{\ell'}^{-}) \rVert}{2 \epsilon \lVert U \rVert},$$

with $H^{\pm}$ the states of the read positions after the perturbation of sign $\pm$, $U$ the field of the $u_t$, and the norms over all read tokens. Four directions per window; their geometric mean per window, the median over windows. From it, the finite-time exponent from layer $\ell$, $\lambda_{\ell} = \ln G_{\ell \to L} / (L - \ell)$, and the growth at each layer of the perturbation started at layer 0, $g_{\ell} = G_{0 \to \ell + 1} / G_{0 \to \ell}$.

**Many-body share.** For one layer's step, with every token's state perturbed independently by the same relative amount, the variance of a token's update splits into the part from its own perturbation and the part from the other tokens'. The share is the second over the sum. It is measured at 16 tokens per window (positions 64 to 154, every 6th), from two perturbations per token: its own state alone, and all earlier tokens' states together. The update is the change of the state, raw, the step's identity part removed. Summed over the tokens of a window, the median over windows.

**Calls.** Proposed 2026-12-13, before anything was measured, and confirmed by the author the same day. The confirmation came after a one-window smoke test of each model had run to check the script; its numbers were not shown to the author, and the calls were not changed after it.

- **LT1 (the transformer amplifies).** FF14's $G_{0 \to 8}$ is above 1. P = 0.50.
- **LT2 (the conservative model does not).** SR2-NP-L8's $G_{0 \to 8}$ is at most 1. P = 0.55.
- **LT3 (the transformer is the more sensitive).** FF14's $G_{0 \to 8}$ is at least twice SR2-NP-L8's. P = 0.55.
- **LT4 (sustained growth, the marker of chaos).** FF14's $g_{\ell}$ is above 1 at every layer from 1 to 7. P = 0.25.
- **LT5 (the many-body part).** FF14's many-body share, the median over layers 1 to 7, is at least twice SR2-NP-L8's. P = 0.55.

**What follows from them.** If LT1 and LT2 both hit, the book may say that small perturbations grow through the transformer and shrink through the conservative model. The word "turbulent" stays out in every case: even with LT4, no cascade has been measured.

## 6. Results

The test ran on 2026-12-13, on CPU in float64, after the calls were confirmed.

**Calls.** Two hits, against 2.4 expected from the stated probabilities.

- **LT1, miss.** FF14's $G_{0 \to 8}$ is 0.270, between 0.22 and 0.29 in every window.
- **LT2, hit.** SR2-NP-L8's is 0.698, between 0.64 and 0.76 in every window.
- **LT3, miss, reversed.** FF14's growth is 0.39 times SR2-NP-L8's: the transformer shrinks the perturbation more.
- **LT4, miss.** FF14's $g_{\ell}$ is above 1 at layers 3 to 6 only (1.04, 1.08, 1.13, 1.03), and below it at layers 1, 2 and 7 (0.68, 0.95, 0.99).
- **LT5, hit.** FF14's many-body share is 0.54 and SR2-NP-L8's 0.18, a ratio of 2.9.

![Three panels. (a) Growth of a random perturbation of the states at layer 0, after each number of layers, on a log scale: SR2-NP-L8 falls to 0.46 and recovers to 0.70; FF14 falls to 0.21 and recovers to 0.27; GPT-2 small falls steadily to 0.16. (b) Growth through each single layer of a fresh perturbation: SR2-NP-L8 between 0.74 and 0.86 after its first layer; FF14 peaks at 1.55 at layer 2 and falls below 1 at layers 6 and 7; GPT-2 small near or below 1 after its first two layers. (c) Many-body share of each layer's update: FF14 0.49 to 0.66 at layers 1 to 6 and 0.17 at layer 7; GPT-2 small 0.45 to 0.71 from layer 2; SR2-NP-L8 rising from 0.07 at layer 0 to 0.27 at layer 6.](../figures/transformer/lt_sensitivity.png)

*Figure.* (a) The growth $G_{0 \to \ell}$ of a random perturbation of the states at layer 0, after $\ell$ layers, the median over 16 windows; log scale. (b) The growth $G_{\ell \to \ell + 1}$ of a fresh random perturbation through layer $\ell$ alone. (c) The many-body share of layer $\ell$'s update. Blue SR2-NP-L8, red FF14, grey dashed GPT-2 small (reference, no calls).

The main numbers, medians over the 16 windows:

| quantity | FF14 | SR2-NP-L8 | GPT-2 small |
| --- | --- | --- | --- |
| growth from layer 0 to the top | 0.270 | 0.698 | 0.157 |
| range over the 16 windows | 0.22 to 0.29 | 0.64 to 0.76 | 0.12 to 0.30 |
| growth from layer 2 to the top | 1.94 | 1.10 | 0.36 |
| largest growth from any layer to the top | 1.94, from layer 2 | 1.16, from layer 5 | 0.69, from layer 11 |
| many-body share, median over the layers after the first | 0.54 | 0.18 | 0.55 |
| its range over those layers | 0.17 to 0.66 | 0.13 to 0.27 | 0.09 to 0.71 |
| growth of the state's spread at layer 0 | 29.5 times | 6.5 times | 11.1 times |

### 6.1 Readings

- **No sensitive dependence in either family, on this measure.** A random perturbation at layer 0 shrinks through every stack, in every window and in each of the 64 directions per model (the largest: 0.31 for FF14, 0.84 for SR2-NP-L8, 0.55 for GPT-2 small). The finite-time exponent from the first layer is negative in all three: $\lambda_0 = -0.16$ for FF14, $-0.05$ for SR2-NP-L8 and $-0.15$ for GPT-2 small. The transformer shrinks the perturbation more, not less, against the turbulent image.
- **Where it shrinks.** Read in normalized coordinates, a perturbation that a layer passes on unchanged shrinks by the factor by which the layer grows the state's spread $s(h)$. Layer 0 grows that spread 29.5-fold in FF14, 11-fold in GPT-2 small and 6.5-fold in SR2-NP-L8. A perturbation passed on unchanged would end at 0.034, 0.090 and 0.153 of its size, so the measured 0.32, 0.50 and 0.56 mean that layer 0 amplifies it in raw terms, by about 9.5, 5.6 and 3.6, which is less than it grows the state. After layer 0 the families part:
  - SR2-NP-L8 projects back to a fixed spread after every layer, so its single-layer growth at layers 1 to 7, 0.74 to 0.86, is the layers' own contraction.
  - FF14's blocks pass a random perturbation on at about 1.0 to 1.6 times its raw size, and GPT-2 small's at about 0.7 to 1.4 times (the single-layer growth over the dilution, a ratio of medians). In normalized coordinates it shrinks where the residual stream grows faster than that: at FF14's layers 0, 1, 6 and 7, and at most of GPT-2 small's, most strongly at its top layers.
  - Every GPT-2 block reads its input through a LayerNorm, and the readout reads the final one, so the normalized state is what the next block and the readout see. The growth of the residual stream is how the transformer damps a perturbation, and it is a real effect of the computation, not of the coordinates.
- **The one place the image points the right way.** A perturbation started at FF14's layer 2 grows through the remaining six blocks by 1.94: $\lambda_2 = +0.11$ per layer, and block 2 alone gives 1.55. Its largest single direction grows 2.59 over layers 2 to 6. From SR2-NP-L8's layer 2 the growth is 1.10, and from any layer at most 1.16. The growth in FF14 is mild, a factor of about 2 over six blocks, and it dies out at the top, where the last two blocks give 0.91 and 0.85. GPT-2 small does not show it in the median: from every starting layer the perturbation shrinks, to at most 0.69, though single directions in some windows grow up to 2.09 from layer 2.
- **The propagated perturbation and a fresh one.** SR2-NP-L8's perturbation from layer 0 grows at layers 5 to 7, by 1.10, 1.22 and 1.13, while a fresh one shrinks at every layer. A fresh one moves the position and leaves the velocity; by layer 5 the propagated one carries a velocity of its own, which the next steps carry forward. This reading is not tested.
- **What separates the families: the coupling.** In the transformer about half of the sensitivity of a block's update lies in the other tokens' states: 0.49 to 0.66 at FF14's layers 1 to 6, 0.17 at its last block, and 0.45 to 0.71 from GPT-2 small's layer 2. In SR2-NP-L8 it is under a fifth, rising with depth from 0.07 at layer 0 to 0.27 at layer 6. The first layer's update is almost all the token's own in every model: its share is 0.02 in FF14, 0.07 in SR2-NP-L8 and 0.15 in GPT-2 small. This is the measured counterpart of §4: pairs whose weights each token computes against every other, against a shared field that each token's landscape reads. The share measures how much of the update responds to the other tokens, not the mechanism by which it does.

**What follows.** LT1 missed, so the sentence that §5 made conditional on LT1 and LT2 is not available: the book may not say that small perturbations grow through the transformer. It may say that a small random perturbation shrinks through both stacks, more through the transformer, and that where it grows, in the transformer's middle blocks, it grows by about a factor of 2 over six blocks and dies out before the top. And it may say that the families differ in how much of each step depends on the other tokens. "Turbulent" stays out.

### 6.2 Checks

- **Replay.** Each model's layers, run by hand or replayed from the recorded inputs, reproduce its own forward pass exactly, for all three.
- **Linearity.** The growth at $\epsilon$ and at $\epsilon / 10$ differ by at most $1.9 \times 10^{-9}$ (FF14), $4.2 \times 10^{-5}$ (SR2-NP-L8) and $1.5 \times 10^{-8}$ (GPT-2 small), relative: the perturbations are in the linear regime.
- **Directions.** Within a window, the four random directions give nearly the same growth: the largest over the smallest is 1.06, 1.03 and 1.17 in the median window.
- **Spread.** The growth of the state's spread at each layer, run after the scoring (the script's `spread=1` mode), gives the dilution used in §6.1.

### 6.3 Limits

- **Typical growth, not the largest.** Each direction is a field over 128 tokens, so $G$ averages over the tokens and over the tangent directions of each. The largest growth of any direction of the stack's Jacobian, which defines a Lyapunov exponent, is not measured: it needs the transposed product, and for SR2-NP-L8 a second derivative of its force. A stack can shrink a typical perturbation and still grow a few directions.
- **A finite horizon.** Eight layers, twelve for GPT-2 small: the exponents are finite-time exponents.
- **Position only.** SR2-NP-L8's perturbation leaves the velocity at entry.
- **The coordinates.** The normalized coordinates were set before the run. In raw coordinates the transformer's blocks after the first pass a perturbation on at or above its size; the readings above give both.
- **One checkpoint each.** The best checkpoint of each 0.5B-token run (FF14 at step 32,500, validation perplexity 43.83); GPT-2 small as released.
- **The share.** Measured at 16 tokens per window, from one random field per layer and window.

### 6.4 Files

- Script: [flow_sensitivity.py](../../notebooks/conservative_arch/scaleup/debug/flow_sensitivity.py).
- Results: [results/flow_sensitivity/](../../notebooks/conservative_arch/scaleup/results/flow_sensitivity/), with each model's printed output, a JSON with the growth per window, layer pair and direction, the spread check, and the scored calls.
- Figure: [_make_flow_sensitivity_figs.py](../figures/_make_flow_sensitivity_figs.py).
- Run time and peak memory on 6 CPU threads: 168 s and 2.9 GB (FF14), 2,104 s and 7.8 GB (SR2-NP-L8), 691 s and 2.6 GB (GPT-2 small).

## 7. Sources

- Depth smoothness, FF14 and GPT-2 small against SR2-NP-L8: [Depth_Smoothness_GPT2_vs_Conservative.md](Depth_Smoothness_GPT2_vs_Conservative.md), §6.2, §6.5 and §6.6.
- Experiment A and its per-layer sweep: book chapter on the Riemannian geometry of hidden states, `subsec:experiment-a` and `subsec:experiment-a-per-layer` (§28.9 and §28.10 in v6.3).
- Forces' work against friction in Gen 3: [layernorm/Earlier_Readings_Reconciled.md](../layernorm/Earlier_Readings_Reconciled.md#5-the-gen-3-models), §5.
- Clustering in self-attention and the matched transformer's grouping: [Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md](../Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md#23-the-matched-transformer-what-is-generic-and-what-is-not), §23; [Two_Clustering_Mechanisms_Saturation_and_Synchronization.md](../Two_Clustering_Mechanisms_Saturation_and_Synchronization.md); [Transformers_as_Dynamical_Systems.md](Transformers_as_Dynamical_Systems.md).
- B. Geshkovski, C. Letrouit, Y. Polyanskiy, P. Rigollet, The emergence of clusters in self-attention dynamics, NeurIPS 36 (2023).
