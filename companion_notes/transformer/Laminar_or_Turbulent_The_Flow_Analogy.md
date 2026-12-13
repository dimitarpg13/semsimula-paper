# Laminar or Turbulent? A Flow Analogy for Transformers and the Conservative Models

**Status (2026-12-13).** Settled: the analogy "an attention-based transformer is a turbulent flow, the conservative Lagrangian models a laminar one" is not used in this form, and the author agreed. The author adopted the framing of §4 for the book's introduction. The test of §5 has calls LT1 to LT5, set before it ran.

**Answer in short.**

- Half of the intuition is measured. The conservative model's path through the layers is smooth and the transformer's is not. SR2-NP-L8's successive layer steps point nearly the same way (cosine 0.79 to 0.96). The parameter-matched GPT-2's are nearly orthogonal (0.12 to 0.35), and its successive blocks compute maps that differ as much as unrelated ones ([Depth_Smoothness_GPT2_vs_Conservative.md](Depth_Smoothness_GPT2_vs_Conservative.md), §6).
- "Turbulent" claims more than roughness, and the rest of what it claims is either untested or points the other way. Turbulence is a regime of one fixed law, with chaos and an energy cascade. What is measured of the transformer is that no fixed law fits it, and the autonomous fit that does best is first order, which in fluid terms is the friction-dominated side. Chaos has not been measured in either family, and self-attention tends to cluster tokens, not to mix them.
- A fairer framing: a smooth flow in a landscape, against a chain of unrelated kicks (§4).

## Contents

- [1. Definitions](#1-definitions)
- [2. The markers, measured](#2-the-markers-measured)
- [3. What the image does catch](#3-what-the-image-does-catch)
- [4. A fairer framing](#4-a-fairer-framing)
- [5. The test that would decide](#5-the-test-that-would-decide)
- [6. Sources](#6-sources)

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
| sensitive dependence | not measured | not measured | |
| mixing of neighbours | groups the words of a constituent together | groups them too, through its context field | synchronization programme, §23 |
| energy cascade | no counterpart | no counterpart | |

Three readings follow.

- **The smoothness half stands.** It is the measured content of "laminar". At the trained step SR2-NP-L8 lies 2% to 26% of a step from the flow its layer samples. The matched GPT-2 lies 34% to 81% of a step away, and the stack of its block flows is no language model at any step count tried.
- **The regime half does not.** The transformer's measured property is non-autonomy, a property of the law and not of its regime: a laminar flow can be non-autonomous, as pulsing blood flow is, and a turbulent one is autonomous. Read by Reynolds number, the labels would if anything come out reversed: the transformer's best autonomous fit is overdamped, and the conservative models are the ones whose forces outweigh friction.
- **Chaos, the defining marker, is untested.** The mathematics of self-attention as particle dynamics predicts that tokens cluster (Geshkovski et al. 2023), and the synchronization tests found the matched GPT-2 grouping the words of a constituent together, as the conservative models do, by a different mechanism. Clustering is ordering, the opposite of turbulent mixing. A stack of 8 to 16 layers also gives little time for chaos to develop.

## 3. What the image does catch

- **Roughness.** The transformer's depth path is jagged and the conservative model's is smooth (§2).
- **A flow that steers itself.** In the Navier–Stokes equations the velocity carries itself along, through the term $(u \cdot \nabla) u$, and that term is what makes a fluid turbulent at high Reynolds number. In attention the mixing weights are computed from the very states being mixed, $\mathrm{softmax}(q_i \cdot k_j)$, so the tokens redraw their own coupling at every layer. Attention has the ingredient of turbulence; on present evidence it does not have the regime.
- **A term a mean-flow model cannot close.** The book reads the attention component, seen from any autonomous model, as an irreducible "noise" source (Experiment A). A model of a turbulent flow's mean has the same kind of residue: the Reynolds stress, which the mean flow alone does not determine.

## 4. A fairer framing

**The conservative model: a smooth flow in a landscape.** Each token is a particle that moves with friction in a learned landscape. The force is the gradient of one scalar, whose shape the context sets, and the paths bend the way that force pulls (cosine 0.67 to 0.79 on the Riemannian battery's models, [The_Diagnostic_Battery_Read_Again.md](../riemannian/The_Diagnostic_Battery_Read_Again.md#4-arm-2-in-layer-time)). The path is smooth within each layer, with a moderate change of the force and a LayerNorm projection at each layer boundary.

**The transformer: a chain of unrelated kicks.** Each block applies its own map, about as unrelated to the previous block's as two random maps are. The tokens interact in pairs, with weights set by their own states and not mutual ($A_{ij} \neq A_{ji}$), and such interactions admit no global energy. Causality makes every causal language model one-way, the conservative ones included; what differs is how the coupling is set. In the conservative models it passes through a shared field that each token's landscape reads, like cells that synchronize through a chemical they all secrete and all sense ([Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md](../Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md#20-clustered-not-global-synchronization), §20).

## 5. The test that would decide

Turbulence would become a measured claim only through its defining marker, sensitive dependence. The test measures it, and the many-body part of each step, on FF14 and SR2-NP-L8 at their best checkpoints, with GPT-2 small as a reference without calls.

**Tokens.** The depth-smoothness note's path set: 16 windows of 160 OpenWebText validation tokens, read at positions 32 to 159 (2,048 tokens).

**Coordinates.** Each token's state is read in normalized coordinates, $n(h) = (h - \bar{h}) / s(h)$, with $\bar{h}$ the mean of its $d$ entries and $s(h)$ their standard deviation. This is the final LayerNorm without its affine part, so both models are read on the same sphere, and the growth of GPT-2's residual stream along depth does not count as growth of a perturbation. A perturbation of token $t$ is $\epsilon s(h_t) u_t$, with $u_t$ a random unit vector orthogonal to the constant vector and to $n(h_t)$: it moves $n(h_t)$ by $\epsilon u_t$ to first order. SR2-NP-L8 carries a velocity as the pair $(h, h_{\mathrm{prev}})$; both are shifted by the same amount, so the perturbation moves the position and leaves the velocity.

**Method.** Central finite differences in float64, $\epsilon = 10^{-4}$, checked against $\epsilon = 10^{-5}$. They need only forward passes, through each model's own layer code, and no gradient through the conservative model's force, which is itself an autograd gradient. The conservative model's layers are replayed from the inputs recorded in its own forward pass, a replay that reproduces every layer exactly.

**Growth.** All tokens at positions 32 to 159 are perturbed together, each by a random direction as above, at the entry of layer $\ell$. The growth to layer $\ell'$ is

$$G_{\ell \to \ell'} = \frac{\lVert n(H_{\ell'}^{+}) - n(H_{\ell'}^{-}) \rVert}{2 \epsilon \lVert U \rVert},$$

with $H^{\pm}$ the states of the read positions after the perturbation of sign $\pm$, $U$ the field of the $u_t$, and the norms over all read tokens. Four directions per window; their geometric mean per window, the median over windows. From it, the finite-time exponent from layer $\ell$, $\lambda_{\ell} = \ln G_{\ell \to L} / (L - \ell)$, and the growth at each layer of the perturbation started at layer 0, $g_{\ell} = G_{0 \to \ell + 1} / G_{0 \to \ell}$.

**Many-body share.** For one layer's step, with every token's state perturbed independently by the same relative amount, the variance of a token's update splits into the part from its own perturbation and the part from the other tokens'. The share is the second over the sum. It is measured at 16 tokens per window (positions 64 to 154, every 6th), from two perturbations per token: its own state alone, and all earlier tokens' states together. The update is the change of the state, raw, the step's identity part removed. Summed over the tokens of a window, the median over windows.

**Calls.** Proposed 2026-12-13, before anything was measured. The author asked for the test to run at once, so they were not confirmed beforehand.

- **LT1 (the transformer amplifies).** FF14's $G_{0 \to 8}$ is above 1. P = 0.50.
- **LT2 (the conservative model does not).** SR2-NP-L8's $G_{0 \to 8}$ is at most 1. P = 0.55.
- **LT3 (the transformer is the more sensitive).** FF14's $G_{0 \to 8}$ is at least twice SR2-NP-L8's. P = 0.55.
- **LT4 (sustained growth, the marker of chaos).** FF14's $g_{\ell}$ is above 1 at every layer from 1 to 7. P = 0.25.
- **LT5 (the many-body part).** FF14's many-body share, the median over layers 1 to 7, is at least twice SR2-NP-L8's. P = 0.55.

**What follows from them.** If LT1 and LT2 both hit, the book may say that small perturbations grow through the transformer and shrink through the conservative model. The word "turbulent" stays out in every case: even with LT4, no cascade has been measured.

## 6. Sources

- Depth smoothness, FF14 and GPT-2 small against SR2-NP-L8: [Depth_Smoothness_GPT2_vs_Conservative.md](Depth_Smoothness_GPT2_vs_Conservative.md), §6.2, §6.5 and §6.6.
- Experiment A and its per-layer sweep: book chapter on the Riemannian geometry of hidden states, `subsec:experiment-a` and `subsec:experiment-a-per-layer` (§28.9 and §28.10 in v6.3).
- Forces' work against friction in Gen 3: [layernorm/Earlier_Readings_Reconciled.md](../layernorm/Earlier_Readings_Reconciled.md#5-the-gen-3-models), §5.
- Clustering in self-attention and the matched transformer's grouping: [Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md](../Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md#23-the-matched-transformer-what-is-generic-and-what-is-not), §23; [Two_Clustering_Mechanisms_Saturation_and_Synchronization.md](../Two_Clustering_Mechanisms_Saturation_and_Synchronization.md); [Transformers_as_Dynamical_Systems.md](Transformers_as_Dynamical_Systems.md).
- B. Geshkovski, C. Letrouit, Y. Polyanskiy, P. Rigollet, The emergence of clusters in self-attention dynamics, NeurIPS 36 (2023).
