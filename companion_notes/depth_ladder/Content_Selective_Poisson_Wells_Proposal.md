# Content-Selective Poisson Wells: a Proposal for Eight Layers

**What this note is.** A design proposal, 2026-12-24, for an eight-layer arm whose Poisson-mode wells carry the content of the text, not only the position of the token. It sets out what the trained wells are, why they carry no content, what Stage 0′ of [Implementing_Semantic_Templates_A_Path.md](../Implementing_Semantic_Templates_A_Path.md) already built toward it, the proposed design, the checks before a GPU run, the arm and its calls, and the cost. **Nothing is built for it yet. The calls DC1 to DC4 were confirmed by the author on 2026-12-24, as written, before anything was built and before any score; they are binding.** Figures 1 to 3 are measured; Figure 4 is an illustration with synthetic tokens; Figure 5 is a schematic; Figures 6 to 8 are diagrams.

**In brief.**
- **At 0.53B tokens the wells' gain falls from 7.35% at two layers to 1.46% at eight.** Eight layers remove the wells' benefit by doing the same job another way ([L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md), §8).
- **The trained wells carry position and a fixed landscape, not content.** Taking a token's occupations from another sequence costs 0.10% at eight layers and 0.00% at two. Freezing them from token 128 on costs 0.10%. Removing the wells costs +156%, and taking the context channels from another sequence costs +326%.
- **Three design choices keep the content out.** One Gaussian per mode serves both creation and force, so it must be broad to act at all. In 384 dimensions a broad Gaussian overlaps every token about equally. Half-lives of 4 to 128 tokens then average what variation is left, and one set of centres serves all eight layers.
- **Stage 0′ built the content-selective half on 2026-10-23.** It is a matcher that measures distance in 8 projected directions per layer, with centres per layer. Its selectivity survived 300 CPU training steps, and half-lives of 1 to 16 tokens leave 57 to 59% of the occupations' variance to content. It was never trained on a GPU. It couples creation and force, so its wells pull only where they detect, and it runs only on the explicit kick.
- **The proposal decouples the two.** Narrow detectors in a projection decide which modes the earlier tokens create. Broad wells with centres per layer pull, weighted by those counts, and they stay in PMX's exact flow. The force the model now leans on is kept, and its strength becomes a function of the content.
- **The test is one arm at 0.53B tokens,** L8-PMX-DC-K16-NP, against L8-PMX-K16-NP and SR2-NP-L8 on the same evaluation batches. The calls are DC1 to DC4: content reaches the wells (50%), selectivity survives training (60%), no loss (50%), a gain of 1% (25%). The run takes about 28 to 33 hours on an A100 80 GB, after CPU checks K1 to K5.

---

## Contents

1. [Definitions](#1-definitions)
2. [What the trained wells are](#2-what-the-trained-wells-are)
3. [Why they carry no content](#3-why-they-carry-no-content)
4. [What Stage 0′ built and found](#4-what-stage-0-built-and-found)
5. [The proposed design](#5-the-proposed-design)
6. [What it could add beside the context channels](#6-what-it-could-add-beside-the-context-channels)
7. [Checks before the GPU](#7-checks-before-the-gpu)
8. [The arm and the calls](#8-the-arm-and-the-calls)
9. [How the outcomes read](#9-how-the-outcomes-read)
10. [Cost and order](#10-cost-and-order)
11. [Caveats](#11-caveats)

---

## 1. Definitions

- **Mode, well.** One of $K = 16$ Poisson modes $v$. Each mode has a well at each layer: a Gaussian dip in that layer's potential, with a depth per layer.
- **Creation overlap.** How strongly an earlier token $s$ creates particles in mode $v$. Today it is the overlap of the token's state with the mode's Gaussian, $E_v(s)$.
- **Occupation.** The Poisson mean of mode $v$ at token $t$: the creations of the earlier tokens, each decayed by the mode's survival per token, $\lambda_v$. It is computed from the strict past only. A mode's **half-life** is the number of tokens after which half its particles survive.
- **Selectivity.** The median over modes of the coefficient of variation of a mode's creation overlap across tokens: 0 when every token creates equally, above about 0.5 when a mode creates for part of the tokens only.
- **Position share.** The share of the occupations' variance explained by the token's position alone. The rest is what the occupations carry about the content.
- **Content swap.** The perplexity change when each sequence's occupations are taken from another sequence in the batch. It measures how much the model uses what the occupations carry about the text.
- **Context channels.** The three channels of $\xi$, the multi-channel moving average of earlier states that sets the context of $V_{\theta}$.
- **Drift.** A force that is nearly the same vector for every token at a layer.

## 2. What the trained wells are

PMX adds to each layer's potential one Gaussian well per mode, weighted by the mode's occupation. The step expands the wells to second order at its input state and integrates them exactly with the stiff part of $V_{\theta}$ ([Poisson_Mode_Wells_PM1_PMX.md](Poisson_Mode_Wells_PM1_PMX.md)). Today, with $h^{\ell}\_s$ the state of token $s$ entering layer $\ell$:

$$
E_v^{\ell}(s) = \exp\left(-\kappa_v^2 \lVert h_s^{\ell} - \mu_v \rVert^2\right), \qquad
\phi_v^{\ell}(t) = \sum_{s \lt t} \lambda_v^{t-1-s} E_v^{\ell}(s),
$$

$$
U^{\ell}(h; t) = -\sum_{v=1}^{K} a_{\ell v} \phi_v^{\ell}(t) \exp\left(-\kappa_v^2 \lVert h - \mu_v \rVert^2\right).
$$

The centres $\mu_v$ and widths $\kappa_v$ are shared by every layer; only the depths $a_{\ell v}$ are per layer (`parf/model_parf_multixi.py`: `poisson_mode_occupation`, `poisson_mode_quadratic`). The same Gaussian sets both how a token creates and how the well pulls.

```mermaid
flowchart LR
    H["State of each earlier token<br>entering layer l"]
    E["Overlap with mode v<br>one wide Gaussian"]
    O["Occupation of mode v<br>decaying sum, half lives 4 to 128"]
    W["Well of mode v at layer l<br>the same wide Gaussian, depth per layer"]
    F["Force on the current token"]
    S["Centres and widths<br>shared by all eight layers"]
    H --> E
    E --> O
    O --> W
    W --> F
    S -.-> E
    S -.-> W
```

**Figure 6 (diagram).** The wells as built: one Gaussian per mode for creation and for force, one set of centres for every layer.

![The wells' gain at two and eight layers, and what L8-PMX-K16-NP routes through its wells](../figures/content_wells/cw_carry.png)

**Figure 1 (measured).** (a) The settled perplexity cut by the 16 exact wells at 0.53B tokens: PMX-K16-NP against SR2-NP at two layers, L8-PMX-K16-NP against SR2-NP-L8 at eight. (b) L8-PMX-K16-NP at step 25,500, each path removed or replaced, against the unchanged model ([Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md), §3.4 and §3.5).

What the readings of [Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md) establish:
- **The model leans on the wells:** removing them costs +156% at eight layers and +150% at two.
- **What goes through them is not the text.** Occupations from another sequence cost 0.10% (0.00% at two layers). Occupations frozen at their late mean from token 128 on cost 0.10%, and at every token 0.77%: a clock over the first tokens, then a fixed landscape.
- **The text goes through the context channels:** taking them from another sequence costs +326% (+376% in SR2-NP-L8, which has no wells).
- **At depth the wells act mostly as a drift.** Below the top layers the force along the sphere is nearly one vector for every token (tangent coherence 0.96 to 0.997).
- **One set of centres serves every layer, so a layer can only scale or flip it.** At step 25,500 the same centres are hills in layers 1 to 3 and wells in layers 6 and 7, balanced against each other: removing only the hills multiplies the perplexity by 73.

![The effective depth of each well at each layer, at four steps](../figures/wells_at_depth/wd_depths.png)

**Figure 2 (measured, from [Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md), §3.3).** The depth of each of the 16 wells at each of the 8 layers. Blue: a well, which attracts; red: a hill, which repels.

## 3. Why they carry no content

Four causes. The first three are measured by Stage 0′a on the two-layer configuration (`debug/narrow_wells_design.py`, `debug/pm_halflife_range.py`); the fourth by the eight-layer readings above.

1. **One Gaussian does two jobs.** For the force to act on every token, as the drift does, the Gaussian must be wide. A wide Gaussian overlaps every token about equally, so creation cannot tell tokens apart. The trained modes' selectivity is 0.01 to 0.04.
2. **In 384 dimensions distances do not grade.** The distances from tokens to a centre spread by only 20 to 24% of their median. Halving a width moves a mode from reaching 97 to 100% of tokens to reaching 1 to 6%. Measured in 8 projected directions, the spread is 0.77 to 1.00 of the median (Figure 3a).
3. **Long half-lives average the rest away.** An occupation sums a mode's overlaps over its half-life. With the default range of 4 to 128 tokens, even selective overlaps give occupations that are 94 to 96% position; with 1 to 16 tokens, 41 to 43% (Figure 3b, Figure 4). The two-layer PMX-K16 started at 4 to 128 and ended with half-lives of 4 to 16 (median 7.9).
4. **One set of centres for eight layers.** Layer 0's states lie near the origin (norm 0.6 at initialisation, 2.9 trained), layers 1 to 7 on the sphere of radius 19.6 that the per-layer normalisation sets. A mode can sit inside at most one of these clouds, and at eight layers the shared landscape is scaled and flipped per layer rather than placed (Figure 2).

![Distance spread by matching dimension, position share by half-life range, selectivity after training](../figures/content_wells/cw_stage0.png)

**Figure 3 (measured, Stage 0′, two layers, CPU).** (a) The relative spread of token-to-centre distances against the number of principal directions in which the distance is measured; 384 is the full state. (b) The share of the occupations' variance explained by position, by initial half-life range, with the rank-8 matcher on PMX-K16's trained states. (c) The overlap's selectivity after 300 training steps from scratch: today's isotropic modes against the rank-8 matcher.

![Occupations under broad and under selective creation, synthetic tokens](../figures/content_wells/cw_clock.png)

**Figure 4 (illustration with synthetic tokens, not a trained model).** The model's occupation formula applied to a sequence whose content changes every 16 tokens (the strip). (a) Every token creates about equally, half-lives 4 to 128: each occupation rises with position and levels off, a clock. (b) Each mode creates only for its kind of token, half-lives 1 to 16: the occupations follow the content.

## 4. What Stage 0′ built and found

Stage 0′ of [Implementing_Semantic_Templates_A_Path.md](../Implementing_Semantic_Templates_A_Path.md) (2026-10-23) made matching content-selective for the template programme. It is in the model as `poisson_match_rank` (Cell 0 `POISSON_MATCH_RANK`, tag `pmlr<r>`), off by default (`_lowrank_match` in `parf/model_parf_multixi.py`):

$$
E_{\ell v}(s) = \exp\left(-\frac{c_{\ell v}}{\bar{D}_{\ell}^2} \lVert P_{\ell} (h_s^{\ell} - \mu_{\ell v}) \rVert^2\right).
$$

- **The pieces.** $P_{\ell}$ is a learned projection of rank 8 per layer, set at the first training forward to the top principal directions of the layer's states. The centres $\mu_{\ell v}$ are per layer, set by k-means in the span of $P_{\ell}$. $\bar{D}^2\_{\ell}$ is a running median of the squared projected distance between tokens, so the width follows the cloud as it grows, and $c_{\ell v}$ is learned from 1.
- **Verified.** With the switch off, four configurations are bit-identical to the committed code. With it on, the force equals minus the gradient to about $10^{-7}$, and every new parameter gets a finite gradient.
- **Selectivity survives early training.** At initialisation it is 3.2 to 3.6. After 300 CPU steps it is 1.54 at layer 0 and 0.74 at layer 1, against 0.004 and 0.11 for today's modes. The occupations at layer 0 drop to 82% position. The content swap is +0.08% (spread 0.20%): the model does not use the content yet, after 300 steps.
- **Half-lives of 1 to 16 tokens** leave 57 to 59% of the occupations' variance to content; `POISSON_HALFLIFE_MIN` and `POISSON_HALFLIFE_MAX` set the range.
- **Never trained on a GPU.** A 2B-token pair (`…pm16_pmhl1t16_pmlr8_sr2_st130000…` and its isotropic control) was proposed and never scheduled.

**Why Stage 0′ is not the arm to run for eight layers.** It uses one Gaussian for both jobs, as today, only narrow. Its wells then pull only near what they detect. That removes the broad drift that the trained models lean on (+156% when removed) and turns the wells into local attractors, which is what a template needs and not what the perplexity at depth uses. It also runs only on the explicit kick: PMX's exact flow refuses `poisson_match_rank > 0`. The proposal keeps Stage 0′'s matcher for creation and gives the force its own broad Gaussians.

## 5. The proposed design

**Decoupled creation.** Creation uses Stage 0′'s detector, with its own parameters (projection $P_{\ell}$, detector centres $\nu_{\ell v}$, width factors $c_{\ell v}$); the force uses broad wells with centres and widths per layer:

$$
C_{\ell v}(s) = \exp\left(-\frac{c_{\ell v}}{\bar{D}_{\ell}^2} \lVert P_{\ell} (h_s^{\ell} - \nu_{\ell v}) \rVert^2\right), \qquad
\phi_{\ell v}(t) = \sum_{s \lt t} \lambda_v^{t-1-s} C_{\ell v}(s),
$$

$$
U^{\ell}(h; t) = -\sum_{v=1}^{K} a_{\ell v} \phi_{\ell v}(t) \exp\left(-\kappa_{\ell v}^2 \lVert h - \mu_{\ell v} \rVert^2\right).
$$

- **The detectors** are Stage 0′'s: rank 8, set from the layer's states at the first training forward, the width following the cloud. They decide which modes the earlier tokens create, so the occupations count kinds of content.
- **The half-lives** start log-spaced from 1 to 16 tokens, so the counts keep the content (Figure 3b); they stay learnable.
- **The force wells** start as today's (centres drawn at the normalisation's scale, $\kappa^2 = 1/d$), one copy per layer, so each starts as broad as today's and can move on its own. Their depths start at zero, so the force is exactly zero at step 0, as today.
- **What changes for the force.** Only its weights: the drift each layer applies becomes a sum of the wells' pulls weighted by what the last few tokens were. Today it is weighted by how far into the window the token is.

**Conservativity and causality.** The occupation uses the strict past only, so it is constant in the current token's state. The wells' potential is a scalar function of that state, and the force is its exact gradient, as today. The loss reaches the detectors through the occupations, as it reaches today's overlaps.

**Integration.** The wells keep their form, so PMX's second-order expansion and exact flow apply unchanged with the occupations replaced (`poisson_mode_quadratic`). The change is in the code that computes the occupations, which would call the matcher on the detector parameters, and in indexing the force's centres and widths by layer. A new switch keeps Stage 0′'s coupled matcher as it is. Proposed names, to be fixed when it is built:
- Cell 0 `POISSON_CREATE_RANK = 8`, tag `pmcr8`;
- Cell 0 `POISSON_LAYER_CENTRES = True`, tag `pmlc`;
- `POISSON_HALFLIFE_MIN = 1` and `POISSON_HALFLIFE_MAX = 16`, tag `pmhl1t16`.

**Size and speed.** About 120,000 new parameters, about 0.16% of the model's 76.6M:
- the projections, 8 by 8 by 384;
- the detector centres, stored in the state space as Stage 0′ stores them, 8 by 16 by 384;
- the force centres per layer, 8 by 16 by 384;
- the widths;
- less today's shared centres, 16 by 384.

The detectors add one projection to 8 directions per layer and 16 short distances. The occupation sum and the wells' expansion are today's. The step should cost what L8-PMX-K16-NP's does.

```mermaid
flowchart LR
    H["State of each earlier token<br>entering layer l"]
    P["Projection to 8 directions<br>per layer"]
    D["Narrow detector of mode v<br>centre and width per layer"]
    O["Occupation of mode v<br>decaying sum, half lives 1 to 16"]
    W["Broad well of mode v<br>centre and width per layer"]
    X["Exact damped flow of layer l<br>with the stiff part of the bank"]
    H --> P
    P --> D
    D --> O
    O --> W
    W --> X
```

**Figure 7 (diagram).** The proposed wells: detectors decide what the earlier tokens create, broad wells per layer pull with those counts as weights, inside the exact flow.

![Today's modes against the proposed detectors and wells, a two-dimensional schematic](../figures/content_wells/cw_design.png)

**Figure 5 (schematic).** Two dimensions stand for 384. Left: today, one wide Gaussian per mode (dashed) both creates and pulls, and every token overlaps it about equally. Right: each mode's narrow detector (solid) covers one kind of state; the mode's broad well (dashed) pulls every token, weighted by how many of that kind came recently.

## 6. What it could add beside the context channels

The context channels already carry the text: three moving averages of earlier states, which $V_{\theta}$ reads. The occupations would be different in kind: 16 moving counts of detected kinds, with their own half-lives. An average of states blurs which kinds occurred. A count of detections keeps them apart, so "a negation two tokens back" and "a name eight tokens back" can be separate numbers rather than parts of one mean. The hypothesis is that the wells can turn such counts into a content-dependent drift per layer that the averages carry less well.

What speaks against it:
- the model already routes the text through the context channels (+326% when swapped);
- at eight layers the bank does with depth what the wells do at two (§2);
- after 300 steps Stage 0′'s model did not use the content its occupations held.

The run decides; nothing here measures it yet.

A second use is for templates. A template that fires on a premise must leave something that later tokens can read, such as the token where a conclusion is decided ([Template_Hosts_Time_Flow_and_Energy.md](../semantic_templates/Template_Hosts_Time_Flow_and_Energy.md), §7.5). A content-selective occupation is such a carried signal: a decaying count of what was detected earlier. A trained arm whose wells carry content would be the first host where that signal exists without a separate store.

## 7. Checks before the GPU

On the CPU, before any GPU time, with the tools Stage 0′ used:

- **K1, switch off.** L8-PMX-K16-NP's configuration with the new switches off is bit-identical to the committed code: loss, logits, every parameter and every gradient, against a checkout of HEAD (as `debug/verify_pm_match.py` did for Stage 0′).
- **K2, the force and causality.** With the occupations held, the force equals minus the gradient of the wells' potential by autograd within $10^{-6}$ relative. Changing the tokens after $t$ leaves every output at $t$ unchanged.
- **K3, the exact flow.** The PMX step with content-weighted wells matches a fine explicit integration of the same potential as closely as today's wells do (`debug/verify_pm_wells_exact.py`).
- **K4, at initialisation, every layer.** Detector selectivity at least 0.5, coverage at least 90% of tokens, occupations' position share at most 0.6.
- **K5, a short training run.** 300 CPU steps from scratch at two layers, Stage 0′'s protocol (`debug/pm_match_short_train.py`), against the same configuration with today's modes. After training, selectivity is at least 0.3 and the position share at most 0.8 at both layers; the content swap is reported. Then a 50-step GPU dry run for memory and step time.

A failed check stops the plan until it is understood.

## 8. The arm and the calls

**L8-PMX-DC-K16-NP.** L8-PMX-K16-NP with the decoupled creation, the force centres per layer and the half-lives of 1 to 16. Everything else is the same:
- eight layers, width 384, untied embeddings, 16 modes, no pair force;
- 32,500 steps of 32 sequences of 512 tokens (0.53B tokens), the same schedule, token pool and evaluation batches as L8-PMX-K16-NP and SR2-NP-L8;
- one seed.

**Calls (confirmed 2026-12-24).** Confirmed by the author as written, before anything was built and before any score. Read at the best checkpoint unless stated otherwise.

- **DC1 (content reaches the wells).** Taking the wells' occupations from another sequence costs at least 1% perplexity (L8-PMX-K16-NP: +0.10%). P = 0.50.
- **DC2 (selectivity survives training).** At every layer the detectors' median selectivity is at least 0.3 (today's modes: 0.01 to 0.04). P = 0.60.
- **DC3 (no loss).** The arm settles at most at L8-PMX-K16-NP's 48.55. P = 0.50.
- **DC4 (a gain).** The arm settles at most at 0.99 times 48.55, that is 48.06. P = 0.25.

**Reasoning.**
- **DC1.** The content is offered, which it never was: half-lives of 1 to 16 leave 57 to 59% of the occupations to content. Against it: the model already carries the text in its context channels, and Stage 0′'s 300-step run did not use the content its occupations held (+0.08%).
- **DC2.** Stage 0′'s selectivity fell from 3.2 to 3.6 at initialisation to 0.74 to 1.54 in 300 steps, and 32,500 steps may flatten detectors the loss does not use. The width follows the cloud, so the cloud's growth alone does not flatten them.
- **DC3.** The broad wells the model leans on are kept, and the shorter half-lives shorten the clock it uses over the first tokens. Occupations that vary with content are a noisier weight if the model does not use them.
- **DC4.** The wells' whole gain at eight layers is 1.46%. A further 1% needs the content in the wells to be worth two thirds as much again, in a model whose context channels already carry the text.

**Reported, not called:**
- the lead over L8-PMX-K16-NP and SR2-NP-L8 along training, on the shared evaluation batches;
- the occupations' position share per layer;
- the costs of freezing the occupations from token 128 and of removing the wells;
- how far the per-layer force centres move apart;
- the step time.

## 9. How the outcomes read

```mermaid
flowchart TB
    C["CPU checks K1 to K5"]
    G["L8-PMX-DC-K16-NP at 0.53B tokens"]
    Q1{"DC1: content reaches the wells"}
    Q2{"DC4: a gain of 1 percent"}
    N1["The wells stay positional even when offered content<br>their place is the shallow models"]
    N2["Content-selective wells pay at depth<br>a 2B slot with a screen like LW"]
    N3["The wells carry content, perplexity does not gain<br>a substrate for templates, not a perplexity lever"]
    C --> G
    G --> Q1
    Q1 -->|no| N1
    Q1 -->|yes| Q2
    Q2 -->|yes| N2
    Q2 -->|no| N3
```

**Figure 8 (diagram).** How the calls would be read.

- **DC1 and DC4 hit.** The wells pay at depth once they carry content. A 2B run follows, with a screen at step 25,000 like that of [L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md).
- **DC1 hits, DC4 misses.** The model moves content into the wells without a perplexity gain: the content is shared with the context channels rather than added. The arm is then the host to read templates on, not a lever on perplexity.
- **DC1 misses.** Training keeps the wells positional even when content is offered. Depth's substitution for the wells stands, and their use case stays the shallow models ([L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md), §8.5). The template route then goes through the particle store (Stage 0″).
- **DC2 misses.** The detectors flatten in training, and selectivity has to be held by design (a floor on the width factor, or a sparsity term on creation) before another arm.

**Beside the 2B run.** L8-PMX-K16-NP-2B, launched on 2026-12-24, asks whether today's wells keep a lead at 2B tokens; its screen at step 25,000 answers that in about a day. This arm asks a different question, about content. If that screen finds no lead (LW5 misses), this arm's case for perplexity weakens; its case for content and templates stands.

## 10. Cost and order

| step | where | time |
| --- | --- | --- |
| the code change and K1 to K4 | CPU | about a day of work, minutes of compute |
| K5, two 300-step runs at two layers | CPU | about 3 hours (Stage 0′: 4,300 and 5,000 s) |
| the arm, 32,500 steps | A100 80 GB | about 28 to 33 hours |

The arm's time is L8-PMX-K16-NP's estimate for an A100 80 GB without layer checkpointing (3.1 to 3.6 s per step; on the G4 it ran at 5.7). On QuantaCloud at USD 1.55 an hour that is about USD 45 to 52. On a Colab A100, if one is granted, it is about USD 20 to 30, in sessions of up to 24 hours with resumes. A Colab session can run beside the QuantaCloud queue. The CPU steps wait for the template tests WV and WV-b, one heavy job at a time.

## 11. Caveats

- **One seed per arm.** The comparison is one seed against one seed, and a difference of 1% is below what one seed establishes. DC3 and DC4 are read together with the lead's course over training, as the wells' screen at 2B is; a second seed is needed if the result lands near a threshold.
- **Three changes in one arm:** the detectors, the centres per layer and the half-lives. DC1 and the frozen-occupation reading attribute the content; the calls do not separate the centres per layer from the half-lives.
- **Stage 0′'s figures are from the two-layer configuration on the CPU.** Layers 1 to 7 of the eight-layer model lie on the same sphere as layer 1 of the two-layer one, so the distance concentration applies there, but the numbers are not measured at eight layers.
- **Figure 4 uses synthetic tokens** and shows the mechanism only.

**Companion notes.**
- [Poisson_Mode_Wells_PM1_PMX.md](Poisson_Mode_Wells_PM1_PMX.md): the mechanism.
- [L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md): the eight-layer run at 0.53B.
- [Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md): what the trained wells do.
- [L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md): the 2B run and its screen.
- [Implementing_Semantic_Templates_A_Path.md](../Implementing_Semantic_Templates_A_Path.md): Stage 0′ and Stage 0″.
- [Template_Hosts_Time_Flow_and_Energy.md](../semantic_templates/Template_Hosts_Time_Flow_and_Energy.md): the carry a template needs.

Figures: [`_make_content_wells_figs.py`](../figures/_make_content_wells_figs.py).
