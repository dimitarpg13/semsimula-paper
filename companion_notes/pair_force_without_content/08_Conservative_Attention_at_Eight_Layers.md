# SR2-NP-NC-XF-L8: the Conservative Attention at Eight Layers

**What this note is.** The design of an eight-layer run of [SR2-NP-NC-XF](03_Conservative_Attention_Arm.md), the model whose only read of earlier tokens by content is the exchange field, a conservative attention, over context channels that are moving averages. At two layers that model settles level with SR2-NP, whose channels read by content. This arm asks whether that holds at depth: it is read against SR2-NP-L8, the eight-layer model with content-addressed channels, and against FF14, the transformer of the same depth, width and parameter count.

**Status 2026-12-31.** Trained on 2026-12-30 and 2026-12-31 with the settings of §8; the results are in [13](13_SR2_NP_NC_XF_L8_Results.md). The arm settles at 55.13 against SR2-NP-L8's 49.27: XL1 to XL4 miss, XL5 and XL6 hit, and by the rule of §5 the run at 2B tokens is not made. The arm was set up and checked on CPU on 2026-12-29. The calls XL1 to XL6 and the rule for a run at 2B tokens (§5) were confirmed by the author on 2026-12-29, before the arm ran, and the name SR2-NP-NC-XF-L8 was kept. The two-layer arm has finished ([09](09_SR2_NP_NC_XF_Results.md)).

## Contents

1. [The arm](#1-the-arm)
2. [Why this arm](#2-why-this-arm)
3. [Checks on CPU](#3-checks-on-cpu)
4. [The readings](#4-the-readings)
5. [The calls](#5-the-calls)
6. [What the outcomes would mean](#6-what-the-outcomes-would-mean)
7. [Caveats](#7-caveats)
8. [Card and time](#8-card-and-time)
9. [Files](#9-files)

## 1. The arm

SR2-NP-L8 is the conservative core at eight layers: the well bank and its context channels, no pair force, no register read, eight layers at step 1 with the total integration time held at 8 ([EXPERIMENTS](../../EXPERIMENTS.md#sr2-np-l8)). SR2-NP-NC-XF-L8 is that model with two changes:

- **The context channels have no content term.** Each of the five channels is a moving average of the earlier states with a learned decay, as in Gen 1; the query and key maps are absent ([00, §4](00_Context_Channels_Without_the_Content_Term.md#4-the-two-context-channels)).
- **The empty pair slot holds the exchange field.** It is the field of the two-layer arm, unchanged: 8 heads of key and value width 48, routing weights from a softmax over cosines of query and key maps of the token states, the live gradient path, a gate fixed at 1 at every layer ([03, §1](03_Conservative_Attention_Arm.md#1-the-arm)). At each layer the force on a token is the sum over heads and earlier tokens of the routing weight times a learned map of the source's state, and it is minus the gradient of the attention potential with the routing and the sources held fixed.

Equivalently, it is the two-layer arm with `LADDER_L = 8`: eight layers at step 1 in place of two at step 4.

**What the layers share.** The field's four maps (query, key, value and readout, each 384 by 384) and its eight per-head scales are one set, used by all eight layers. The same holds for the channels' query and key maps in SR2-NP-L8. So neither model has a routing map of its own per layer. The parameters that differ from layer to layer are the same in both: the potential's depth code and the registers' destruction gate, 26,625 per layer.

**The settings.** SR2-NP-L8's Cell 0 with `XI_CONTENT_ROUTE = False` and the field's four settings of the two-layer arm (`LADDER_MECHANISM = 'attention_potential'`, `RELAX_GRAD_PATH = 'live'`, `RELAX_ATTN_QK_NORM = True`, `RELAX_FIELD_CLIP = 0.3`). The seed, the training pool, the validation file, the schedule and the evaluation grid are SR2-NP-L8's: 32,500 steps of 32 sequences of 512 tokens, 0.53B tokens of OpenWebText. Settings: [`sr2_np_nc_xf_l8.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_xf_l8.py). A dry run of the notebook's Cell 0 with this file gives the tag `…norc_nophi_xinc_rglive_xilive_rfqk_rfclip0p3_sr2_L8probe…lowrank_lr0p0012_attnpot`.

## 2. Why this arm

**The two-layer result.** SR2-NP-NC-XF and SR2-NP share their evaluation batches, so their gap can be read at every evaluation ([09, §2](09_SR2_NP_NC_XF_Results.md#2-value-the-settled-level-and-the-gap-over-the-run)):

- the arm settles at 58.78 against SR2-NP's 58.51, 0.0046 nats apart;
- it is ahead of SR2-NP at 56 of the 65 evaluations;
- its lead peaks at 0.152 nats at step 6,500 (85.98 against 100.11);
- SR2-NP then gains on it under the constant learning rate: the mean gap is 0.110 nats over steps 2,000 to 10,000 and 0.047 over steps 10,500 to 21,000, and SR2-NP is ahead at eight of the last thirteen evaluations.

So at two layers and 0.53B tokens a conservative attention over moving averages reaches the level of the content-addressed channels, after learning faster for most of the run. One seed.

**The other route on the same base.** With the register path in the field's place, SR2-NP-NC-RC settles at 64.06: 0.086 nats above the arm and 9.5% above SR2-NP, with a read that acts outside the conservative step ([10](10_SR2_NP_NC_RC_Results.md)). Of the two routes, the field is the one taken to eight layers.

The best checkpoint shows how ([09, §4 to §6](09_SR2_NP_NC_XF_Results.md#4-the-copy-test)): the field carries the recall and the copy, and it does so at the last layer, where the wells make 5% of the step. At two layers the field's read therefore never passes through a later well bank. At eight layers it can, which is what R6 and the diagnostic cells will read.

**What depth could change.** Three things differ between two and eight layers, and they do not point the same way.

- **The wells see more of what the field brings.** The field moves the token's state; the well bank sees that only through the next layer's moving averages ([00, §6](00_Context_Channels_Without_the_Content_Term.md#6-discussion)). At two layers one layer's wells of two see it, at eight layers seven of eight. The content term has no such delay: it chooses what the wells see at every layer.
- **Both routes can chain.** A head at a later layer reads states that earlier layers have already moved, and so does a content-addressed channel. Neither has a routing map of its own per layer (§1), so the chain is one map applied again to moved states.
- **Depth has replaced a mechanism before.** The sixteen exact wells were worth 7.3% at two layers and 1.5% at eight ([L8_PMX_K16_NP_Wells_at_Depth.md](../depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md)). There the wells were an addition; here one route stands in for another, so the precedent says only that a two-layer gap need not carry over.

**What it is read against.** Three trained models at eight layers and 0.53B tokens of the same corpus:

| model | what it is | settled perplexity |
| --- | --- | ---: |
| [SR2-NP-L8](../../EXPERIMENTS.md#sr2-np-l8) | the conservative core, content-addressed channels | 49.27 |
| [L8-PMX-K16-NP](../../EXPERIMENTS.md#l8-pmx-k16-np) | SR2-NP-L8 with sixteen exact wells | 48.55 |
| [FF14](../../EXPERIMENTS.md#ff14) | transformer, 8 layers, width 384, matched parameter count | 44.07 |

SR2-NP-L8 sees the same training batches in the same order as this arm and the same evaluation batches at the same steps, so the two compare paired by step. FF14 is trained by the transformer notebook and compares by its settled perplexity; it is 0.112 nats below SR2-NP-L8.

**What it cannot say.** The share of the content term's value the field recovers at eight layers needs the eight-layer model with neither route, which has not been trained. The arm compares two complete models; it does not split the gap.

## 3. Checks on CPU

From [`verify_nc_exchange_l8_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_nc_exchange_l8_build.py), which builds three eight-layer models through the ladder notebook's own Cells 0 to 5b at fresh initialisation: SR2-NP-L8, the same without the content term, and the arm ([output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_nc_exchange_l8_build_output.txt)).

| check | SR2-NP-L8 | without the content term | the arm |
| --- | ---: | ---: | ---: |
| parameters | 76,594,057 | 76,409,737 | 76,999,569 |
| loss at the starting weights, 2 sequences of 512 | 7.6101 | 7.6100 | 7.6081 |
| CPU time of one forward and backward, 2 sequences of 512 | 15.35 s | 14.73 s | 15.18 s |
| memory saved for the backward without layer recompute, scaled to 16 sequences | 38.0 GiB | 37.8 GiB | 41.4 GiB |
| gradient of one layer step into earlier tokens, layer 0 | 0.184 | 0.173 | 3.69 |
| the same, layers 1 to 7 | 0.022 to 0.024 | 0.022 to 0.023 | 0.114 to 0.120 |

- **The build is SR2-NP-L8's.** The notebook builds SR2-NP-L8 with its trained parameter count, 76,594,057, and its tag. The model without the content term has 184,320 fewer, the channels' query and key maps. The arm has 589,832 more than that, the field: 76,999,569 in all, 0.5% above SR2-NP-L8. Cell 5b prints that the arm has no content term and no pair potential.
- **The field acts from the first step.** Zeroing its readout changes the logits by up to 0.52 at the starting weights (0.34 at two layers).
- **Its force is the gradient of its potential at fixed routing.** The live force against minus the autograd gradient of the potential, with the routing and the sources held fixed, on random states: relative error 2.1e-7.
- **It is causal, in evaluation and in training mode.** Replacing the tokens from position 256 on leaves the logits before 256 unchanged (largest change 0) and moves the later ones (2.2).
- **The live path works at every layer.** The gradient of a layer step into earlier tokens is 20 times SR2-NP-L8's at layer 0 and 5 times at each of layers 1 to 7.
- **Layer recompute changes nothing.** With `LAYER_CHECKPOINT = True` the training loss and the gradient of every parameter tensor that receives one (21 tensors) equal those without it exactly, at 1.53 times the CPU time. No model with the field had been run with the recompute, and a 40 GB card needs it (§8).
- **The start is not SR2-NP-L8's.** Built at one generator seed, the field's random draws come first in the seed's stream, so 23 of the 56 tensors the two models share start with different values, and the starting losses differ by 0.002. At two layers it was 11 of 32. The trained runs share no starting weights at all: the notebook builds the model before it seeds the generator, so each run starts from its own random draw. The two models still see the same batches in the same order and the same evaluation batches at the same steps.

## 4. The readings

Throughout, the settled perplexity is the mean of the last three evaluations, and the paired gap at an evaluation step $n$ is

$$g(n) = \ln \mathrm{PPL}_{\text{XF-L8}}(n) - \ln \mathrm{PPL}_{\text{SR2-NP-L8}}(n),$$

negative when the arm is ahead.

- **R1, value.** The settled perplexity against SR2-NP-L8's 49.27 and FF14's 44.07, and the mean of $g$ by phase of the schedule (warm-up to step 1,625, stable to 21,125, decay to 32,500).
- **R5, the early lead.** The mean of $g$ over the 17 evaluations from step 2,000 to step 10,000. At two layers it is -0.110 nats.
- **R6, the wells' stiffness.** The median of $\omega \Delta t$ over tokens and layers at step 28,000, from the training log's resonance monitor, where $\omega$ is the frequency of the stiffest low-rank mode of the well bank's potential at a token and $\Delta t = 1$ the layer step. SR2-NP-L8 reads 1.58, with 27% of the readings above 2. At two layers, where the step is 4, the arm reads 2.05 against SR2-NP's 6.21 at the same training step ([09, §7](09_SR2_NP_NC_XF_Results.md#7-the-wells-and-the-channels)).
- **R7, flow.** Cell 6b-7 of the ladder notebook on the best checkpoint: the loss with the total time of 8 walked in 12 steps of two thirds, each layer's weights held over its share of the walk, less the loss as trained in 8 steps. SR2-NP-L8 reads 0.282 nats (63.39 against 47.81), and 0.647 at 16 steps.
- **R2 to R4, reliance, addressing and copying**, as defined for the two-layer arm ([03, §4](03_Conservative_Attention_Arm.md#4-the-readings)): the recall pathway probe with the field switched off at every layer and at each of the eight, the field's routing weights at far recall pairs per head and layer, and the copy test. The probe scripts take the layer count from the model. No call is made on them here: SR2-NP-L8 has no copy-test baseline yet.

## 5. The calls

Proposed 2026-12-29 and confirmed by the author the same day, before the arm runs; each with the probability given when it was proposed.

| call | statement | probability |
| --- | --- | ---: |
| XL1 | the arm settles within 2% of SR2-NP-L8: at or below 50.26 | 60% |
| XL2 | it settles at or below SR2-NP-L8's 49.27 | 40% |
| XL3 | it closes at least a quarter of SR2-NP-L8's gap to FF14: at or below 47.91 | 15% |
| XL4 | it leads early as at two layers: the mean paired gap over steps 2,000 to 10,000 is -0.05 nats or lower (R5) | 65% |
| XL5 | its wells stay softer than SR2-NP-L8's: the median of R6 at step 28,000 is below 1.58 | 65% |
| XL6 | it is no further from its flow than SR2-NP-L8: R7 at 12 steps is at most 0.282 nats | 50% |

**Why these numbers.** At two layers the two models end level, and nothing measured so far says which route gains more from depth: the first two points of §2 favour the field or neither, the third warns against carrying a two-layer result over. XL1 is therefore a little above even and XL2 a little below. XL3 would need the field to do at depth what the content-addressed channels do not, and the two-layer run gives no sign of that. XL4 rests on a cause that depth does not remove: the field acts from the first step, while the content term's query map starts at zero and has to grow. XL5 carries the two-layer reading over; SR2-NP-L8's wells are already soft outside layer 0, which leaves less room. XL6 is an even call: softer wells are resolved better by the trained step, but the field's routing is recomputed at every step of a finer walk, and no model with the field has been walked at eight layers.

**A rule for the larger run.** Confirmed with the calls: the arm is trained at 2B tokens only if XL1 hits.

## 6. What the outcomes would mean

- **XL1 and XL2 hit.** The two-layer result holds at depth: the conservative family has two routes for reading by content that reach the same level, one through what the wells see and one as a force on the token. A 2B run would then say whether it holds with more tokens, where SR2-NP-L8 reads 38.90 against FF14's 37.22.
- **XL1 hits, XL2 misses.** Level within the scatter of one seed. The same conclusion, with no claim about which route is ahead.
- **XL1 misses.** The two-layer tie does not carry to depth: the content-addressed channels gain more from eight layers than the field does. The field would remain what it was measured to be beside the content term, an addition worth 0.062 nats at two layers ([04, §5](04_Content_Routes_Compared.md#5-what-each-route-has-been-measured-to-be-worth)).
- **XL3 hits.** The field would be doing at depth what the channels do not, and the model with both routes at eight layers would be the next arm to consider.
- **XL4 hits and XL2 misses.** The pattern of two layers again: faster early, level or behind at the end. The lead would then be a property of how the two routes start, not of what they reach.
- **XL5 and XL6.** They say whether the second route keeps the property the eight-layer core was measured for: layers that are steps of a flow. A miss on XL6 with a hit on XL1 would mean a model at the same perplexity that is further from its flow.

## 7. Caveats

- **One seed**, as every arm of the ladder, and the gap between the two models at two layers is below what one seed resolves.
- **The start is not SR2-NP-L8's.** The two models start from different weights, as any two runs of the notebook do (§3), and see the same batches.
- **SR2-NP gained on the arm through the two-layer run.** If that continues past 0.53B tokens, a tie at 0.53B would turn into a lead for the content-addressed channels with more tokens. This arm does not test that; the 2B run would.
- **No model with the field has been trained at eight layers.** The checks of §3 are at the starting weights.
- **The decoding state grows with the context in both models**, as at two layers ([03, §6](03_Conservative_Attention_Arm.md#6-what-the-outcomes-would-mean)): the arm is a second route, not a leaner one.

## 8. Card and time

**Cost against SR2-NP-L8.** The CPU step is 0.99 times SR2-NP-L8's and 1.03 times that of the model without the content term: the field costs about what the channels' query and key maps cost. Without layer recompute it keeps 3.4 GiB more for the backward at 16 sequences (41.4 GiB against 38.0), 0.45 GiB per layer.

**What SR2-NP-L8 measured.** It trained on an A100 80 GB in two sessions: with layer recompute at 3.58 s per step, evaluations included, at a peak of 19.8 GB; without it at 2.41 s per step, with a training peak of 44.3 GB and evaluations that kept the whole graph and peaked at 76.9 GB. Scaled by the ratios above:

| setting | seconds per step | hours for 32,500 steps | training peak |
| --- | ---: | ---: | ---: |
| no layer recompute in training, recompute in the evaluations (80 GB card) | about 2.4 | about 22 | about 48 GB |
| layer recompute throughout (40 GB card) | about 3.6, as measured on an 80 GB card | about 32 | about 21 GB |

- **The evaluations need the recompute on the 80 GB card.** The notebook's graph-free evaluation leaves out a model with the field, so its evaluation keeps the graph, as SR2-NP-L8's did when it reached 76.9 GB; the field adds to that. The settings file sets `EVAL_LAYER_CHECKPOINT = True`.
- **A 40 GB card is slower** than the 80 GB card the 3.6 s was measured on, so 32 hours is a lower bound there, and the run would be resumed at least once.
- **These are estimates** from another model's log and a CPU ratio. The first hundred steps of the run replace them.

**At launch (2026-12-30, A100 80 GB).** The batch probe read 48.1 GB at 16 sequences and chose 16 by 2. At step 50 the training loss is 7.6179 against SR2-NP-L8's 7.6198, the peak is 47.4 GB, and the first 50 steps took 2.48 s each, start-up included. SR2-NP-L8's log gives the parts of its 2.41 s: 2.26 s per training step and about 72 s per evaluation with its checkpoint, every 500 steps.

## 9. Files

- Settings: [`sr2_np_nc_xf_l8.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_xf_l8.py)
- Build check: [`verify_nc_exchange_l8_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_nc_exchange_l8_build.py) and its [output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_nc_exchange_l8_build_output.txt)
- The two-layer arm: [03_Conservative_Attention_Arm.md](03_Conservative_Attention_Arm.md); the field's code: [`parf/model_xi_attention.py`](../../notebooks/conservative_arch/parf/model_xi_attention.py)
- SR2-NP-L8's training log and diagnostic cells: its [results folder](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/)
