# SR2-NP-NC-XF: a Conservative Attention in the Pair Slot

**What this note is.** The design of one arm of the series on context channels without the content term ([00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md)). It fills the pair slot of SR2-NP-NC, empty there, with a conservative attention, and asks whether a conservative force that reads by content can take over what the content term did.

**Status 2026-12-29.** Training is finished and the model is published ([card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-attention-potential-rfqk-norc-nophi-xinc-sr2)): the arm settles at 58.78 against SR2-NP's 58.51, so XF3 misses by 0.46%; XF4 hits; the second half of XF5 holds at every length; XF1, XF2 and the first half of XF5 wait for SR2-NP-NC ([09_SR2_NP_NC_XF_Results.md](09_SR2_NP_NC_XF_Results.md)). The calls XF1 to XF5 (§5) were confirmed by the author on 2026-12-28, before the arm ran, and the name SR2-NP-NC-XF was kept. The arm runs at 0.53B tokens of OpenWebText, like every arm of the series.

## Contents

- [1. The arm](#1-the-arm)
- [2. Why this arm, and why this form](#2-why-this-arm-and-why-this-form)
- [3. Checks on CPU](#3-checks-on-cpu)
- [4. The readings](#4-the-readings)
- [5. The calls](#5-the-calls)
- [6. What the outcomes would mean](#6-what-the-outcomes-would-mean)
- [7. Caveats](#7-caveats)
- [8. Card, time and order](#8-card-time-and-order)
- [9. Files](#9-files)

## 1. The arm

SR2-NP-NC is SR2 with two mechanisms removed: the content term of the context channels, so each channel is a moving average, and the routed pair force. Nothing in it reads an earlier token by content. SR2-NP-NC-XF adds one mechanism to it: G3′'s exchange field, in the slot the pair force left.

The exchange field has 8 heads. For head $c$, the routing weight of an earlier token $s$ for token $t$ is a softmax over cosines of query and key, both maps of the token states, with a learned temperature capped at 100. The force on token $t$ is

$$f_t = \sum_{c=1}^{8} \sum_{s \lt t} a^{(c)}_{ts} \frac{U^{(c)\top} W^{(c)}_{\mathrm{v}} h_s}{\sqrt{48}},$$

the sources' values mapped back into the token space ([Fock_Mechanism_v2.1, §4.1](../Fock_Mechanism_v2.1_Principle_of_Operation.md#41-definition)). It is minus the gradient in the token's state of the attention potential

$$V_t = -\sum_{c=1}^{8} \sum_{s \lt t} a^{(c)}_{ts} \frac{(U^{(c)} h_t)^{\top} (W^{(c)}_{\mathrm{v}} h_s)}{\sqrt{48}},$$

with the routing weights and the sources held fixed. That is the footing of every force of these models: the well bank's force is the gradient at a fixed context, the pair force's at fixed sources ([00, §6](00_Context_Channels_Without_the_Content_Term.md#6-discussion)).

**The settings.** SR2-NP-NC's Cell 0 with four more lines, as G3′ and XRB-F trained the field:

| setting | value | what it does |
| --- | --- | --- |
| `LADDER_MECHANISM` | `'attention_potential'` | the exchange field, as an attention potential |
| `RELAX_GRAD_PATH` | `'live'` | the same force written over live tensors, so the loss reaches the routing and the sources |
| `RELAX_ATTN_QK_NORM` | `True` | cosine scores with a learned temperature, capped at 100 |
| `RELAX_FIELD_CLIP` | `0.3` | the field's parameters in their own gradient-clip group |

The notebook's defaults give the rest: 8 heads, key and value width 48, routing from the token states, the gate fixed at 1. The field adds 589,832 parameters, four maps of 384 by 384 and a temperature per head: 76,839,819 in all. The tag is SR2-NP-NC's with `rglive` after `xinc`, `rfqk_rfclip0p3` before `sr2`, and `attnpot` in place of `noattn` at the end. Settings: [`sr2_np_nc_xf.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_xf.py).

## 2. Why this arm, and why this form

**The question.** SR2-NC asks whether the routed pair force takes over the reading by content, and SR2-NC-PFK64 whether its number of sources limits it. The pair force's write is the gradient of a function of the pair, and it adds two-body terms instead of normalising over the sources ([00, §6](00_Context_Channels_Without_the_Content_Term.md#6-discussion)). An attention has both properties the pair force lacks: weights that sum to one over the sources, so that one match can take nearly all of them, and a write that is a learned map of the source. This arm asks whether a conservative force with both can do what the content term did. If SR2-NC-PFK64 misses and this arm hits, the limit of the routed pair force was its write and its lack of normalisation, not its number of sources.

**Why the exchange field, not the pair-slot module.** The conservative attention exists in two forms of one class (`XiRoutedConservativeAttention`):

- **Family A**, `PAIR_POTENTIAL = 'xi_attention'`, built into the pair slot with routing from the context channels ([Content_Addressed_Context_Routing.md, §3](../joint_vtheta_arm/Content_Addressed_Context_Routing.md#3-family-a-content-routed-attention-in-the-pair-slot)). Its routing and its sources are detached and its force does not depend on the token's own state, so no loss gradient reaches any hidden state through it. The live source path is refused for it. Checked in September 2026, never trained.
- **The exchange field**, `LADDER_MECHANISM = 'attention_potential'`, with routing from the token states. With `RELAX_GRAD_PATH = 'live'` it computes the same force over live tensors, so the loss reaches the routing and the sources while the forward value is unchanged.

The detached form is the starved class. A Gen 2 model with the conservative field and detached sources trained to 80.90, against 66.98 for the same model without the field ([EXPERIMENTS](../../EXPERIMENTS.md#gen2-attnpot)). The live form helped: XRB-F, F3.1 with G3′'s field and no register read, settled at 54.27, 6.0% below F3.1's 57.76 ([EXPERIMENTS](../../EXPERIMENTS.md#xrb-f)). A null result from the starved form would say nothing about conservative attention, so the arm uses the live one, on the settings it has trained with. With the pair force off, the field sits in the pair slot.

**Why without the pair force.** The routed pair force is worth 0.3% in SR2 (SR2-NP against SR2), and SR2-NC shows it does not make up the content term's loss: that arm settles 0.259 nats behind SR2 ([06](06_SR2_NC_Results.md)). Leaving it out makes the field the only read of the past by content, and makes the twin SR2-NP-NC, the model with nothing in the pair slot. The three arms SR2-NP-NC, SR2-NC and SR2-NP-NC-XF then compare an empty pair slot, the routed pair force and a conservative attention, all without the content term. An arm with both the field and the pair force, SR2-NC with the field, would add little at this pair force's value.

**Routing from the states.** The field routes from the token states, as trained. Family A's routing from the context channels would, in an NC model, read moving averages: a key would carry the states around a source, not the source alone. That variant is not planned.

## 3. Checks on CPU

From [`verify_nc_exchange_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_nc_exchange_build.py), which builds both arms through the ladder notebook's own Cells 0 to 5b at fresh initialisation ([output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_nc_exchange_build_output.txt)):

| check | SR2-NP-NC | SR2-NP-NC-XF |
| --- | ---: | ---: |
| parameters | 76,249,987 | 76,839,819 |
| loss at the starting weights, 2 sequences of 512 | 7.6046 | 7.6054 |
| CPU time of one forward and backward, 2 sequences of 512 | 4.17 s | 4.44 s |
| memory saved for the backward, scaled to 16 sequences | 10.3 GiB | 11.2 GiB |
| gradient of one layer step into earlier tokens, layer 0 | 2.25 | 40.2 |

- **The field is the one addition.** The parameter difference is exactly the field's 589,832; the field is the `XiRoutedConservativeAttention` class with 8 heads, key and value width 48, routing from the states, cosine scores, the live path and the gate fixed at 1. Cell 5b prints that the arm has no content term and no pair potential.
- **It acts from the first step.** Zeroing its readout changes the logits by up to 0.34 at the starting weights.
- **Its force is the gradient of its potential at fixed routing.** The live force against minus the autograd gradient of the potential, with the routing and the sources held fixed, on random states: relative error 2.1e-7.
- **It is causal.** Replacing the tokens from position 256 on leaves the logits before 256 unchanged (largest change 0) and moves the later ones (2.1).
- **The live path works.** The gradient of a layer step into earlier tokens is larger with the field than without it, at both layers.
- **The start is not the twin's.** Built at one generator seed, the field's random draws come first in the seed's stream, so 11 of the 32 tensors the two arms share start with different values (the register embeddings, parts of the well bank, the creation gate's maps). The starting losses differ by 7.9e-4. XRB-F stood in the same relation to F3.1. The trained runs share no starting weights at all: the notebook builds the model before it seeds the generator, so each run starts from its own random draw. The arms still see the same batches in the same order and the same evaluation batches at the same steps.

## 4. The readings

The readings of [01_Design_and_Calls.md, §4](01_Design_and_Calls.md#4-the-readings), with the field in the place of the pair force:

- **R1, value.** The settled perplexity, the mean of the last three evaluations, and the paired gaps by phase. With $c$ the content term's value without the pair force, from PF1, and $v_{X}$ the field's value without the content term:

$$c = \ln \mathrm{PPL}(\text{SR2-NP-NC}) - \ln \mathrm{PPL}(\text{SR2-NP}), \qquad v_{X} = \ln \mathrm{PPL}(\text{SR2-NP-NC}) - \ln \mathrm{PPL}(\text{SR2-NP-NC-XF}).$$

The ratio $v_{X}/c$ is the share of the content term's value the field recovers.

- **R2, reliance at recall.** The recall pathway probe on the best checkpoint, with the field switched off in both layers: the change of the loss at far recall positions (the earlier occurrence 17 to 256 tokens back) and at control positions.
- **R3, addressing.** The field's routing weight on the earlier occurrence $p$ at far recall pairs, per head and layer: the share of pairs where $p$ gets the largest weight of all sources, against the chance of one over the number of sources, as in [00, §4.5](00_Context_Channels_Without_the_Content_Term.md#45-what-the-content-term-does-in-a-trained-model).
- **R4, copying.** The copy test with $n$ = 32, 64, 128 and 192 random tokens: the loss on the second copy, against SR2-NP-NC's, and its rise when the field is switched off.
- **The wells' stiffness**, read from the training log's resonance monitor, against SR2-NP-NC's. Not a call: the field's potential is linear in the token's state, so it adds no curvature of its own.

The field-off switch (the field's force zero at every layer, or at one) and the record of its routing weights are in the probe scripts [`recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py) (arms `fieldoff`, `fieldoff@0`, `fieldoff@1`) and [`copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py) (variant `fieldoff`), through [`route_switches.py`](../../notebooks/conservative_arch/scaleup/debug/route_switches.py). The switch at every layer gives exactly the model with the field's readout at zero, and the recorded weights reproduce the field's force exactly ([`verify_route_switches.py`](../../notebooks/conservative_arch/scaleup/debug/verify_route_switches.py), [output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_route_switches_output.txt)).

## 5. The calls

Proposed 2026-12-28 and confirmed by the author the same day, before the arm runs; each with the probability given when it was proposed.

| call | statement | probability |
| --- | --- | ---: |
| XF1 | the field is worth at least 0.020 nats without the content term (R1) | 85% |
| XF2 | it recovers at least half of the content term's value: the share of R1 at least 0.5 | 55% |
| XF3 | SR2-NP-NC-XF settles at or below SR2-NP, 58.51: the field replaces all of the content term's value, or more | 25% |
| XF4 | switching the field off costs at least 0.10 nats per far recalled token, and in layer 1 at least one head gives the earlier occurrence the largest weight in at least 10% of the far pairs (chance about 0.5%) | 70% |
| XF5 | at every length of the copy test, the second copy's loss is at least 1 nat below SR2-NP-NC's, and switching the field off raises it by at least 1 nat | 60% |

**Why these numbers.** With the content term on, the field is worth 0.062 nats (XRB-F against F3.1). Without it the field has no competitor, so XF1 is the safe call. XF2 and XF3 are the open ones. The content term chooses what the well bank sees, at every layer, and the field instead moves the token's state; the wells see what it brought only through the next layer's moving averages ([00, §6](00_Context_Channels_Without_the_Content_Term.md#6-discussion)). At two layers, the first layer's wells never see it. The field could therefore copy well (XF4, XF5) and still leave part of the content term's value unrecovered. XF5 asks for every length, because the field has no slot limit; the register path's 32 slots are what a later arm would test.

## 6. What the outcomes would mean

- **XF1 to XF3 hit.** A conservative force on the token can carry the reading by content in place of the content term, at a similar decoding cost: the field's state for decoding also grows with the context (below).
- **XF1 and XF2 hit, XF3 misses.** The field takes over most of the reading by content; the remainder is what the content term gives the wells' input, which a force on the token cannot give.
- **XF1 hits, XF2 misses, XF4 and XF5 hit.** The field copies, but most of the content term's value lies in what the wells see, not in copying.
- **XF1 misses.** A conservative attention in the pair slot does not help at this scale, even with the live path, and the series turns to the register path.

**The state for decoding.** Neither model decodes with a state of fixed size. SR2-NP's content-addressed channels keep, for every earlier token and at every layer, its state and its five keys: $384 + 5 \times 48 = 624$ numbers. In SR2-NP-NC-XF the moving-average channels need only five running sums of 384 per layer, a fixed size, but the field keeps, for every earlier token and at every layer, its eight keys and eight values: $2 \times 8 \times 48 = 768$ numbers, 1.23 times SR2-NP's. Keeping only the states and recomputing the keys and values, both would keep 384. Of the routes compared in [00, §5](00_Context_Channels_Without_the_Content_Term.md#5-what-could-stand-in-for-the-content-term), only the register path and the mixture pair force decode with a state of fixed size. A hit here would therefore not make the model leaner than SR2-NP; whether a route with a fixed-size state can take the content term's place is the question of the register-path arm ([04, §7](04_Content_Routes_Compared.md#7-what-the-arms-of-the-series-add)). What a state of fixed size excludes as the context grows, and what is known about the quadratic work of the reads that keep every token, is in [What_Forces_a_Growing_State_and_a_Quadratic_Read.md](../expressivity/What_Forces_a_Growing_State_and_a_Quadratic_Read.md).

Read together with SR2-NC-PFK64: a miss there and a hit here locate the routed pair force's limit in its write and its missing normalisation. SR2-NC-PFK64 has missed on its perplexity: stopped by its rule at step 15,000, 2.27% behind SR2-NC ([02, §8](02_Top_K_64_Arm.md#8-the-run-to-step-15000)). On its step-15,000 checkpoint its router selects the right source more often (PK1 hits) and it does not copy (PK3 misses), the miss on the write ([02, §8.5](02_Top_K_64_Arm.md#85-the-readings-at-step-15000)).

## 7. Caveats

- **The start is not exact** (§3). The two arms differ in 11 starting tensors besides the field, so their gap carries some of the scatter between seeds, which is unmeasured on this ladder. The bars of XF1 to XF3 are set well above a few tenths of a percent.
- **One seed**, as every arm of the ladder.
- **The field writes into the token, not into the wells' input.** The arm tests a conservative attention force, not a conservative replacement of the content term's place in the model.
- **0.53B tokens, two layers.** The same model at eight layers is designed in [08_Conservative_Attention_at_Eight_Layers.md](08_Conservative_Attention_at_Eight_Layers.md), and its results are in [13_SR2_NP_NC_XF_L8_Results.md](13_SR2_NP_NC_XF_L8_Results.md): it settles 11.9% above SR2-NP-L8, its call XL1 misses, and by the rule set with that call it is not trained at 2B tokens.

## 8. Card, time and order

The CPU step is 1.07 times SR2-NP-NC's, with 0.9 GiB more saved for the backward at 16 sequences (11.2 GiB in all). SR2-NP ran at about 0.75 s per step on an A100 40 GB with no memory switch, so about 7 hours is expected on the same card; the run took 6.9. By the author's decision the arm ran first, then the register-path arm SR2-NP-NC-RC ([07](07_Register_Path_Arm.md); its results are in [10](10_SR2_NP_NC_RC_Results.md)). The twin SR2-NP-NC, which is also the twin of PF1 and PF2, has not run. The arms do not start from the same weights (§3), so the order does not change the comparison. XF1, XF2 and XF5 are scored once SR2-NP-NC has run; XF3 and XF4 need only this arm.

## 9. Files

- Settings: [`sr2_np_nc_xf.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_xf.py)
- Build check: [`verify_nc_exchange_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_nc_exchange_build.py) and its [output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_nc_exchange_build_output.txt)
- Probe switches and records: [`route_switches.py`](../../notebooks/conservative_arch/scaleup/debug/route_switches.py), used by [`recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py) and [`copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py); check [`verify_route_switches.py`](../../notebooks/conservative_arch/scaleup/debug/verify_route_switches.py) and its [output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_route_switches_output.txt)
- The field: [`model_xi_attention.py`](../../notebooks/conservative_arch/parf/model_xi_attention.py) (`XiRoutedConservativeAttention`, `force_live`); its construction in [`model_parf_multixi.py`](../../notebooks/conservative_arch/parf/model_parf_multixi.py)
- [Fock_Mechanism_v2.1_Principle_of_Operation.md, §4](../Fock_Mechanism_v2.1_Principle_of_Operation.md#4-the-direct-route-the-exchange-field): the exchange field
- [Content_Addressed_Context_Routing.md](../joint_vtheta_arm/Content_Addressed_Context_Routing.md): Family A and its checks
- [Context_Mixing_Mechanisms_in_the_Conservative_Framework.md, §4](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#4-alternative-a-xi-routed-conservative-attention): the conservative attention potential
