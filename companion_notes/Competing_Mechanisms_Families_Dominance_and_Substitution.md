# Competing Mechanisms: Families, Dominance and Substitution in the Conservative Core

**Status:** working note, 2026-10-24, updated 2026-10-26 with the final numbers of the dose series (2, 16 and 64 wells) and the TinyStories set, and 2026-12-02 with the first pair measured across depth: the wells and depth, where an addition turns into a substitute during training (§6, §6.1). It states a tenet that the Gen 3 ladder, the coupling-dominance ablations (CD), the exchange-field factorial (XRB) and the first-versus-second-order pairs (MS, TS-K2) point to, and draws it as a graph. Every edge cites its measurement; edges not yet measured are marked as such. All numbers are from runs at L = 2, d = 384, one seed per arm: OpenWebText at 0.53B tokens, TinyStories at 315M (protocol §5.13, §5.21 and the ladder sections). The book's version is the chapter "Competing Mechanisms: Families, Dominance and Substitution" (book v6.1, §28).

---

## Contents

1. [The tenet](#1-the-tenet)
2. [The mechanisms](#2-the-mechanisms)
3. [Two measures of influence](#3-two-measures-of-influence)
4. [The whole picture in one graph](#4-the-whole-picture-in-one-graph)
5. [The order of dominance (solid arrows)](#5-the-order-of-dominance-solid-arrows)
6. [Substitution: who can stand in for whom (dotted arrows)](#6-substitution-who-can-stand-in-for-whom-dotted-arrows)
7. [The replacement hierarchy along the dose](#7-the-replacement-hierarchy-along-the-dose)
8. [The evidence behind each edge](#8-the-evidence-behind-each-edge)
9. [What the graph does not yet show](#9-what-the-graph-does-not-yet-show)
10. [Toward a measured substitution matrix](#10-toward-a-measured-substitution-matrix)

---

## 1. The tenet

The mechanisms of the design compete for influence over a token's step. A stronger mechanism displaces a weaker one's share, and some weaker mechanisms can take most of that share back when the stronger one is removed. The competition is not among interchangeable parts:

- **It is ordered.** Some mechanisms dominate others wherever both are present.
- **It is asymmetric.** A can stand in for B without B standing in for A.
- **It is confined, mostly, to two families:** mechanisms that route information from token to token, and mechanisms that give the step more landscape or dynamical capacity without carrying other tokens' content.
- **One mechanism is not part of it:** the context channels ξ underlie both families and have not been displaced at this scale.

Second-order dynamics is one of the competitors. That is the reading behind the book's planned scoping of its premise: second order is what makes the framework's geometry exist, and at this scale it is one predictive mechanism among several that can stand in for each other.

## 2. The mechanisms

Each entry below is one node of the graph in §4, under the label the graph uses, with what it does in plain words and the note that documents its design.

**Context channels ξ (the content backbone).** Five running averages of the earlier token states, each a causal exponential moving average with its own learned decay, so each channel remembers over a different horizon (from about 2 to about 200 tokens). The two short channels mostly carry the current token; the three long ones carry its context. They are the input to $V_\theta$ and the sources that the pair force and the Fock routes read. *Design:* [`Multi-Channel_vs_Single_Channel_Xi_SPLM_Design.md`](Multi-Channel_vs_Single_Channel_Xi_SPLM_Design.md); [`Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md`](Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md).

**Fock register path (non-conservative).** A bank of virtual "register" particles that are created and destroyed as the text is read. Tokens deposit content into the registers, and through the reverse channel the registers' content acts back on later tokens. The reverse channel's force is not the gradient of any potential, so this path makes the model non-conservative. With the reverse channel off (tag `norc`), the registers still exist but have no path to the tokens. *Design:* [`Fock_Mechanism_v2.1_Principle_of_Operation.md`](Fock_Mechanism_v2.1_Principle_of_Operation.md) §5–7; [`Improving_the_Fock_Mechanism_to_match_Attention.md`](Improving_the_Fock_Mechanism_to_match_Attention.md) §9.6 and §10.

**Fock exchange field (conservative).** The direct route between tokens. Each token is routed over the earlier tokens by attention-like heads (normalised queries and keys, a softmax over earlier tokens), and the routed values push the token. At frozen routing the push is the gradient of a potential, so the model stays conservative. *Design:* [`Fock_Mechanism_v2.1_Principle_of_Operation.md`](Fock_Mechanism_v2.1_Principle_of_Operation.md) §4 and §9 (attention, the exchange field and the register path side by side).

**Pair force $V_\phi$ (conservative).** A learned potential between a token and each of its 16 strongest sources among the earlier tokens (four heads; type and angle features; the softmax-normalised "structural competitive" variant). The token feels minus its gradient, so it is pulled or pushed according to how it relates to each source. *Design:* [`Structured_VPhi_Design_and_Theory.md`](Structured_VPhi_Design_and_Theory.md) §5.2; [`PARF_Augmented_SPLM_Architecture_v2.md`](PARF_Augmented_SPLM_Architecture_v2.md).

**Poisson-mode wells (as trained, a positional, then fixed, potential).** K modes, each with a learned centre, width, depth and half-life. A mode's occupation is a decaying running sum of how close earlier tokens came to its centre, and each mode adds a Gaussian well whose depth grows with its occupation. PM1 applies the wells' force as a kick; PMX integrates it exactly. As trained, the occupations follow token position, not content, and beyond the first ~100 tokens the wells act as a fixed extra landscape. *Design:* [`Poisson_Mode_Registers_PM1.md`](Poisson_Mode_Registers_PM1.md); [`Exact_Integration_of_Poisson_Mode_Wells_PMX.md`](Exact_Integration_of_Poisson_Mode_Wells_PMX.md); the deep dive [`Deep_Dive_in_the_Poisson_Mode_Registers_Wells_and_Semantic_Templates.pdf`](deep_dives/Deep_Dive_in_the_Poisson_Mode_Registers_Wells_and_Semantic_Templates.pdf).

**Second-order velocity and stiff rotation.** Under second-order dynamics a token carries a velocity from one layer step into the next, its own previous displacement, so it can keep moving in the direction it was already moving. Inside a step, the stiffest modes of $V_\theta$ rotate position into velocity and back. The first-order twins (FO-b) remove the velocity entirely: each step is an overdamped gradient flow. *Design:* [`training_instabilities/README.md`](training_instabilities/README.md); [`First_Order_vs_Second_Order_Dynamical_Systems.md`](First_Order_vs_Second_Order_Dynamical_Systems.md); FO-b in [`Future_of_Semantic_Simulation_When_Second_Order_Earns_Its_Keep.md`](Future_of_Semantic_Simulation_When_Second_Order_Earns_Its_Keep.md).

**Stiffer $V_\theta$ landscape.** $V_\theta$ is the token's own potential: eight anisotropic Gaussian wells, each a joint function of all five context channels, so the landscape a token moves on changes with its context. "Stiffer" means a larger curvature along the landscape's stiffest direction, measured as ω·Δt (the angle the stiffest mode turns through in one step). *Design:* [`Structured_VTheta_Design_and_Theory.md`](Structured_VTheta_Design_and_Theory.md); [`Curvature_Diagnostics_and_Rank_Selection_for_Aniso_Gaussian_Vtheta.md`](training_instabilities/Curvature_Diagnostics_and_Rank_Selection_for_Aniso_Gaussian_Vtheta.md).

**Exact damped flow of the stiff modes.** A choice of integrator, not a mechanism of the model (introduced with SR2, `LOWRANK_DAMPED_FLOW = True`): the up to 16 stiffest modes of $V_\theta$ are integrated exactly as damped oscillators within the step instead of being kicked; PMX extends the exact flow to the wells. It is in the graph because it changes the order of dominance. *Design:* [`Exact_Integration_of_Poisson_Mode_Wells_PMX.md`](Exact_Integration_of_Poisson_Mode_Wells_PMX.md) §5; [`Tech_Report_Position_Dependent_Damping_CfC_BAOAB.md`](Tech_Report_Position_Dependent_Damping_CfC_BAOAB.md).

**Damping ratio and learned mass (step modulators).** The damping sets how quickly a token's velocity decays (a fixed rate of 0.1, or a damping ratio learned per token); the mass sets how far a token moves per unit of force. They scale how strongly the capacity mechanisms act and are not competitors in their own right. *Design:* [`Tech_Report_Position_Dependent_Damping_CfC_BAOAB.md`](Tech_Report_Position_Dependent_Damping_CfC_BAOAB.md); [`Position_Dependent_Damping_and_Reinforcement_Field.md`](Position_Dependent_Damping_and_Reinforcement_Field.md); [`On_the_Interpretation_of_Semantic_Mass.md`](On_the_Interpretation_of_Semantic_Mass.md).

## 3. Two measures of influence

The tenet needs two measurements, kept apart throughout (book §27.15, protocol §5.21):

- **Reliance:** the cost of removing a mechanism from a trained model at inference. It says what the network routes through the mechanism.
- **Value:** the cost of training without the mechanism. It says what the model would lose, after it has had the chance to compensate.

Reliance overstates value, often by a large factor: removing the register path from the trained L = 2 model costs 4.0 times in perplexity, while the model trained without it is only 1.087 times worse. **Displacement is visible in reliance** (a displaced mechanism's [removal cost](depth_ladder/Coupling_Removal_Costs_CD.md#n-removal-cost) falls), **substitution only in value** (a model trained without the stronger mechanism recovers through the weaker one).

## 4. The whole picture in one graph

One graph carries all of it, with one visual channel per kind of relation:

- **boxes are the families:** token-to-token routing, and landscape and dynamics capacity;
- **solid arrows are dominance:** where both are present, A crowds out B's share of the step;
- **dotted arrows are substitution:** trained without B, the model recovers B's value through A;
- **thick arrows are the backbone feeding the families:** the context channels ξ sit outside both boxes;
- **the cross-family exception is visible by construction:** it is the only pair of dotted arrows that cross from one box into the other.

```mermaid
flowchart TB
    XI["Context channels xi<br>the content backbone"]
    REG["Fock register path<br>non conservative"]
    XF["Fock exchange field<br>conservative"]
    PHI["Pair force V phi<br>conservative"]
    WELLS["Poisson mode wells<br>positional then fixed potential"]
    VEL["Second order velocity<br>and stiff rotation"]
    STIFF["Stiffer V theta landscape"]
    EXACT["Exact damped flow<br>of the stiff modes"]
    DAMP["Damping ratio and learned mass<br>step modulators"]

    subgraph ROUTE [Token to token routing]
        REG
        XF
        PHI
    end
    subgraph CAP [Landscape and dynamics capacity]
        WELLS
        VEL
        STIFF
    end

    XI ==>|feeds| REG
    XI ==>|feeds| XF
    XI ==>|feeds| PHI
    XI ==>|shapes| STIFF
    DAMP ==>|scales| VEL

    REG -->|crowds out| XF
    REG -->|crowds out| PHI
    XF -->|crowds out| PHI
    WELLS -->|crowds out| VEL
    EXACT -->|idles| PHI

    XF -.->|stands in for most| REG
    WELLS -.->|stands in fully| VEL
    VEL -.->|cannot stand in| WELLS
    PHI -.->|partly stands in, cross family| VEL
    STIFF -.->|partly stands in| VEL
    WELLS -.->|coexists with| PHI
```

### The families

- **Token-to-token routing** carries content from earlier tokens to the current one: the register path (non-conservative, through the reverse channel), the exchange field (conservative, attention-like routing as a potential) and the pair force $V_\phi$ (conservative pair potential over the token's sources).
- **Landscape and dynamics capacity** shapes how a token moves without bringing in other tokens' content:
  - the velocity, the token's own previous displacement, with the stiff modes' rotation inside a step;
  - the Poisson-mode wells, which as trained act as a positional, then fixed, potential;
  - the stiffness of $V_\theta$'s landscape.
- **Step modulators** (the damping ratio, the learned mass) set how strongly the capacity acts: how quickly the velocity decays, how far a token moves per unit force. They are not competitors in their own right.
- **The context channels ξ** are five normalised causal averages of earlier states. They drive $V_\theta$'s wells and the content routing. Replacing their three long channels with another text's costs 300–340% in every model, and that cost does not change when another mechanism is removed. They are the backbone the competition sits on.
- **The exact damped flow** is a choice of integrator, not a mechanism of the model. It enters the graph because it changes the order: under it the pair force goes nearly idle.

## 5. The order of dominance (solid arrows)

Within routing the register path dominates the exchange field, and both dominate the pair force. Integrating the stiff modes exactly leaves the pair force nearly idle even alone. Across the capacity family the wells crowd out the velocity: with fewer wells a second-order model loads more into its velocity (resetting it costs +91% at 64 wells, +5,788% at 16 and +5,150% at 2). Beyond 16 wells the reset reading is at its ceiling: a cost of thousands of percent says the model collapses without its velocity, and cannot show whether it leans on it more.

## 6. Substitution: who can stand in for whom (dotted arrows)

- **Within routing:** the exchange field, trained alone, recovers three quarters of the register path's value.
- **Within capacity, one way only:** the wells replace the velocity completely, on both corpora: with 2, 16 or 64 wells on OpenWebText, and with 2 on TinyStories, a first-order model matches or beats its second-order twin. The velocity does not replace the wells: a second-order model without wells is 6–7% worse than one with them on OpenWebText, 3.4% on TinyStories.
- **What the wells stand in for is the rotation.** On TinyStories, a first-order arm that resets the velocity between layers but keeps the stiff modes' rotation within each layer (FO-a) ties second order without wells (−0.6%); the arm that removes the rotation too (FO-b) trails it (+2.3%). On OpenWebText, critical damping of the stiff modes, which keeps the velocity between layers and removes the rotation, cost 8.5%.
- **The cross-family exception:** the first-order models compensate for the missing velocity partly through the pair force, a routing mechanism, and partly through a stiffer landscape. In the graph this is the dotted arrow from the routing box into the capacity box.
- **Coexistence:** under the explicit integrator the wells and the pair force are both load-bearing and overlap little; neither displaces the other.
- **Depth stands in for the wells, after a head start.** At two layers the 16 exact wells are worth 7.35% at the end of training and their paired gain grows to 13% by step 8,000. At eight layers they are worth 5.8% at step 1,500, nothing from step 3,000 to 10,000, and about 1% later, while the model still relies on them as heavily as the two-layer one (removing them costs +156% against +150%). Trained without the wells, the eight-layer model recovers their value through its depth ([depth_ladder/Wells_at_Eight_Layers_Over_Training.md](depth_ladder/Wells_at_Eight_Layers_Over_Training.md)).

### 6.1 When an addition turns into a substitute

Value is not one number per mechanism: read paired by step along training, it is a curve, and the wells and depth show what its shape means.

- **An addition** supplies something the host model cannot supply in the budget. Its paired gain holds or grows to the end, and removing it costs much. The wells at two layers.
- **A substitute** supplies something the host learns by itself. Its paired gain peaks early and falls to about zero at the point where the host has learned the same job, here about step 3,000 at eight layers (about 50M tokens); the reliance stays high or grows after that point (+13.9% at step 5,000, +156% at step 25,500), because the trained model still routes the job through the mechanism it has. The wells at eight layers.
- **The signature of the switch** is reliance high while value falls to zero. Reliance alone cannot tell an addition from a substitute; value at the end alone cannot tell a substitute from a mechanism that never helped. The step at which the paired gain vanishes is the measurement.
- **What decides the switch** is the host's capacity for the mechanism's job within the budget, so the same mechanism can be an addition in a shallow model and a substitute in a deep one, and a longer budget can move the switch earlier in relative terms. Here the job is simple: below the top layers the wells give every token nearly the same push along the sphere, a near-constant drift per layer, which eight layers of $V_{\theta}$ supply on their own.
- **The design rule:** judge a mechanism by its paired gain along training at the depth and budget it is meant for, not by its reliance and not by its gain at a shallower depth.
- **The reverse direction is not yet measured.** A substitute would turn back into an addition if the host's own capacity for the job ran out, and its paired gain, near zero after the switch, would rise again. There is a hint at eight layers: from about zero at step 10,000 the wells' gain returns to 0.8% on average late in the stable phase and 1.6% over the decay to step 25,000 (one seed; paired evaluation noise about 0.1%). At the end of L8-PMX-K16-NP the gain is 1.46% settled. At 2.13B tokens it does not return: L8-PMX-K16-NP-2B trails SR2-NP-L8-2B at every evaluation from step 8,000 to step 30,500, by 0.0148 nats over steps 20,000 to 25,000, and stopped at its screen. Over the same steps removing its wells costs +47% (step 25,000) and +73% (step 30,000): reliance without value, now with a cost. Whether a decay of the learning rate would bring the gain back is not measured, since the run stopped before its decay ([depth_ladder/L8_PMX_K16_NP_at_2B_and_4B.md](depth_ladder/L8_PMX_K16_NP_at_2B_and_4B.md), §4). the one at two layers asks whether more tokens take the gain where depth does not ([depth_ladder/PMX_K16_at_2B_Two_Layers.md](depth_ladder/PMX_K16_at_2B_Two_Layers.md)).

## 7. The replacement hierarchy along the dose

The dose of wells shows the competition at work in one family. Everything else fixed, OpenWebText:

| wells K | 0 | 2 | 16 | 64 |
| --- | ---: | ---: | ---: | ---: |
| second order, settled | 58.32 | 54.71 | 54.24 | 54.63 |
| first order (FO-b), settled | 61.16 | 53.81 | 53.73 | 54.02 |
| first order against second | +4.9% | −1.6% | −0.9% | −1.1% |
| resetting the velocity (second order) | +3.9% | +5,150% | +5,788% | +91% |
| removing V phi, second / first order | 1.4% / ― | 2.8 / 3.3% | 1.7 / 3.6% | 1.5 / 2.7% |
| V theta's stiffest-mode ω·Δt at layer 1, second / first order | ― | 4.75 / 7.05 | 4.55 / 5.31 | 4.21 / 5.08 |
| removing the wells, second / first order | ― | 100 / 831% | 156 / 343% | 165 / 282% |

- **From 64 wells down to 2 the second-order model's perplexity hardly moves** (a spread of 0.9%) while its reliance moves through the other mechanisms in order: first onto the velocity (between 64 and 16 wells), then, below 16 wells, onto the pair force and the stiffness of V theta.
- **The first-order models, which have no velocity to load, go straight to the pair force and the stiffness, and lean harder on the wells the fewer there are** (eight times their twin at two wells).
- **Then the hierarchy ends.** With no wells the second-order model relies on neither the velocity (+3.9%) nor V phi (1.4%) and is 6.6% worse. Its heavy use of the velocity appears only together with the wells and does not replace them.

Three readings fit the flat perplexity from 64 wells down to 2, and the measurements so far do not separate them:

1. **Abundant replacement:** when one mechanism is constrained, others take over its share. The reliance shifts support it.
2. **Little demand:** what the wells do, as trained, is simple enough (a correction at the start of the sequence plus a fixed extra landscape) that two wells already do almost all of it, and the shifts are reorganisation that contributes little.
3. **A budget floor:** at 0.53B tokens, about 7 per parameter, every variant may reach the same floor set by training, not by mechanism.

The 2B-token runs decide the third, through their snapshots along training. The second needs a dose test of value rather than reliance: V phi trained out at two well counts, or a two-well model at 2B tokens.

## 8. The evidence behind each edge

| edge | measurement | numbers | source |
| --- | --- | --- | --- |
| register path crowds out exchange field | value: the field beside the registers against alone | alone −6.0% against the conservative core (54.27 against 57.76); beside the registers 0.4% (52.90 against 53.12) | protocol, XRB factorial |
| exchange field stands in for most of the register path | value: trained without the registers | field alone recovers 6.0 of the register path's 8.0 points (−6.0% against −8.0%) | protocol, XRB factorial |
| register path crowds out V phi | reliance: removing V phi | 0.282 nats alone (F3.1), 0.037 beside the registers (G2) | protocol, CD |
| exact damped flow idles V phi | reliance: removing V phi | 0.014 nats under SR2, 0.015 under PMX, against 0.282 under the explicit integrator | protocol, CD and its PMX extension |
| wells coexist with V phi | reliance: removing each and both (PM1) | V phi 0.324 nats, wells 0.775, both 0.956: 13% overlap | protocol, CD |
| wells make the velocity redundant | value: first-order twins with the wells | the first-order twin matches at 64 wells (−1.1%) and leads at 16 (−0.9%) and 2 (−1.6%), paired by step; on TinyStories level at 2 wells (−0.5%) | protocol §5.13, MS, TS-K2 |
| velocity does not stand in for the wells | value: second order without wells | SR2 58.32 against 54.24–54.71 with 2 to 64 wells; on TinyStories SO-TS 5.16 against PM2-TS 4.99 | protocol §5.13, TS-K2 |
| the wells matter more without a velocity | value: the wells' gain by order, in log perplexity | twice as large in first order at 2, 16 and 64 wells (0.128 against 0.064 at two); 1.8 times on TinyStories (0.061 against 0.034) | protocol §5.13, MS, TS-K2 |
| the velocity takes up share as the wells shrink | reliance: resetting the velocity ([Gate 1](Refinement_Experiments_and_Variable_Step_Training.md#n-gates)) | SR2 +3.9%, 64 wells +91%, 16 wells +5,788%, 2 wells +5,150% (at the reading's ceiling); TinyStories +2.0% without wells, +3,907% with two | [Cell 6b-7](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7) outputs |
| V phi and a stiffer landscape partly stand in for the velocity | reliance in the first-order twins | V phi removal 1.7, 2.1 and 1.2 times its twin's (64, 16, 2 wells); V theta layer-1 stiffness +21%, +17%, +48% | protocol §5.13, M1–M4 |
| depth stands in for the wells after a head start | value by step: the wells' paired gain at two and at eight layers; reliance: removing the wells | two layers: 7.35% settled, 13% at step 8,000; eight layers: 5.8% at step 1,500, 0.0% at 5,000, 1.2% at 25,500; removal +150% (two layers), +156% (eight, step 25,500); at 2.13B tokens, eight layers: −0.0148 nats over steps 20,000 to 25,000, removal +47% and +73% at steps 25,000 and 30,000 | [Wells_at_Eight_Layers_Over_Training.md](depth_ladder/Wells_at_Eight_Layers_Over_Training.md); [L8_PMX_K16_NP_at_2B_and_4B.md](depth_ladder/L8_PMX_K16_NP_at_2B_and_4B.md), §4 |
| the context channels are not displaced | reliance: context channels from another text | +303% to +351%, the two orders within 1.01–1.05 times of each other at every K | protocol §5.13, M2 amendment |

**The second corpus confirms the edges between the wells and the velocity.** On TinyStories, without wells, true first order trails second order by 2.3% (OpenWebText: 4.9%); with two wells the first-order twin is level (−0.5%); the wells help first order 1.8 times as much; and the second-order model's reliance on its velocity jumps from +2.0% without wells to +3,907% with them. The two wells learn nearly the same landscape on both corpora (layer 0 repulsive, layer 1 attractive, median half-life about 14 tokens). Two wells give the second-order model 88% of what sixteen give over none on OpenWebText: a very small amount of the capacity family's landscape does most of the work.

## 9. What the graph does not yet show

- **Several cells are unmeasured.** No Gen 3 model has been trained without the context channels, so "ξ is not displaced" is a statement about reliance, not value. The register path and the wells have never been combined in one model, so their relation is unknown. The pair force has never been removed from a trained model's design (the VF factorial is registered, not run).
- **Coexistence depends on the integrator.** Wells and pair force coexist under the explicit integrator and the pair force goes idle under the exact flow. The graph's edges are therefore conditional on the integrator, and the order may differ again under other designs.
- **All of it is at one budget and, but for one pair, one depth, on two corpora, the second of them narrow.** The wells and depth (§6, §6.1) is the one pair measured at eight layers. A mechanism that loses at 0.53B tokens and L = 2 may win at 2B tokens or at L = 4; the velocity in particular has only one layer boundary to act across at L = 2. A third corpus, code (protocol MS5), is fixed and queued after book v23.
- **One seed per arm.** Paired evaluation removes the evaluation noise (to about 0.1%), not the training-seed spread.

## 10. Toward a measured substitution matrix

The graph would become a measured result with a **substitution matrix**: for each pair of mechanisms, the value of training without each, alone and together. Most cells exist already; the missing ones name the runs the tenet needs:

| pair | measured | missing |
| --- | --- | --- |
| register path and exchange field | all four corners (XRB factorial) | none |
| register path and V phi | reliance in both; value of the register path | V phi trained out beside the registers (VF2) |
| wells and V phi | reliance in both (PM1, PMX) | V phi trained out beside the wells (VF1) |
| wells and velocity | all four corners at 2, 16 and 64 wells on OpenWebText, and at 2 wells on TinyStories | the top of the dose (256 wells); the code corpus |
| register path and wells | nothing | a model with both |
| context channels and anything | reliance only | a model without the long context channels |
| wells and depth | all four corners at 16 wells (SR2-NP, PMX-K16-NP, SR2-NP-L8, L8-PMX-K16-NP), paired by step; at 2.13B tokens the eight-layer pair to step 30,500 | the two-layer pair at 2.13B tokens (PMX-K16-2B against SR2-2B, both with V phi); per-layer centres and widths at eight layers |
| velocity and a fixed bank of Gaussian wells | nothing | the proposed fixed-bank arm: whether the Poisson machinery is needed at all |

The two runs that test the tenet most directly are the fixed-bank arm (does a fixed extra landscape, without occupations, stand in for the velocity as fully as the wells do?) and VF1/VF2 (is the pair force valuable, or only relied on, beside the dominant mechanisms?). The coherence of the wells' force at eight layers suggests the simplest fixed bank to try first: a constant force per layer (a linear term in the potential), since below the top layers that is nearly what the trained wells give; at two layers the second layer's force is less uniform (coherence 0.82 along the sphere), so a drift alone would likely recover only part of the wells' 7.35%.
