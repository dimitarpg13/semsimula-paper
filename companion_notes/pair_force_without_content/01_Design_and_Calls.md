# Does the Pair Force Take Over When the Context Channels Cannot Address by Content?

**Status 2026-12-28.** SR2-NC is finished; its results and the scores of PF3 to PF5 are in [06_SR2_NC_Results.md](06_SR2_NC_Results.md). SR2-NP-NC is set up and checked on CPU, not run, so PF1 and PF2 are open. The calls PF1 to PF5 (§6) were confirmed by the author on 2026-12-28, before either arm ran. The baselines of §5 were measured on SR2 and SR2-NP the same day. How many seeds is still open (§8).

The series this arm belongs to, its terms and the two kinds of context channel are set out in [00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md).

## Contents

- [1. The question](#1-the-question)
- [2. The four arms](#2-the-four-arms)
- [3. What the pair force can read and write](#3-what-the-pair-force-can-read-and-write)
- [4. The readings](#4-the-readings)
- [5. Baselines on SR2 and SR2-NP](#5-baselines-on-sr2-and-sr2-np)
- [6. The calls](#6-the-calls)
- [7. What the outcomes would mean](#7-what-the-outcomes-would-mean)
- [8. Setup, checks and cost](#8-setup-checks-and-cost)
- [9. Caveats](#9-caveats)
- [10. Files](#10-files)

## 1. The question

The first conservative models read earlier tokens through a bank of moving averages, the context channels. A moving average weighs an earlier token by its distance alone, so it cannot pick out one earlier token for what that token holds. The design of those models gave that job to the pair force ([Context_Mixing_Mechanisms_in_the_Conservative_Framework.md, §3.2](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#32-multi-channel-xi-causal-ema-context)): the moving averages "cannot selectively attend to individual past tokens. This is the role of $V_\phi$."

The Gen 3 models took another route. Each channel got a content term, a score of query against key added to the distance logit ([§8 of the same note](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#8-alternative-e-content-addressed-xi-pooling)), so the channels address by content themselves. In SR2, the simplest of them, the pair force then does almost none of that reading:

| reading on SR2 | value | source |
| --- | --- | --- |
| what the pair force is worth: SR2-NP settled against SR2 | +0.33% (58.51 against 58.32) | [Stage3_SR2_Without_Pair_Force.md](../productization/Stage3_SR2_Without_Pair_Force.md) |
| removing the pair force after training, at far recall positions | +0.029 nats per token (se 0.006) | [Recall_Pathway_Probe.md](../depth_ladder/Recall_Pathway_Probe.md) |
| the same over all positions | +0.014 nats | the same |
| removing the pair force of layer 1 only | 0.0000 nats | the same |
| the router selects the earlier occurrence, at far recall positions | 1.33 to 1.35 times chance | the same |
| removing the earlier occurrence from the channels of layer 1 | +0.38 nats per recalled token | the same |

With the content term on, reading by content runs through the channels. The question is whether the pair force would do that reading if it had to: trained beside channels that cannot address by content, does it take over?

## 2. The four arms

A two by two at two layers and 0.53B tokens (32,500 steps of 32 sequences of 512 tokens), SR2's recipe otherwise unchanged:

| arm | content term | pair force | parameters | settled | status |
| --- | --- | --- | ---: | ---: | --- |
| SR2 | yes | yes | 76,572,110 | 58.32 | done |
| SR2-NP | yes | no | 76,434,307 | 58.51 | done |
| SR2-NC | no | yes | 76,387,790 | | set up |
| SR2-NP-NC | no | no | 76,249,987 | | set up |

Each new arm is its twin with the notebook switch `XI_CONTENT_ROUTE = False` and nothing else changed. Channel $j$ then weighs the earlier token $s$ at token $t$ by

$$w_j(t, s) = \frac{\alpha_j^{\,t-s}}{\sum_{r \le t} \alpha_j^{\,t-r}}, \qquad s \le t,$$

where $\alpha_j$ is the channel's decay, trained as in SR2 from the starting values 0.50, 0.75, 0.95, 0.99 and 0.995. The query and key maps of the content term are gone: two maps from the 384 dimensions of the state to 5 channels of 48 dimensions each, 184,320 parameters.

These are the multi-channel causal moving averages of [Context_Mixing §3.2](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#32-multi-channel-xi-causal-ema-context), the channels of the first conservative models. With the switch off, the context module runs the same code as theirs: the branch of `MultiChannelXi.forward` without a query map ([`model_multixi.py`, line 246](../../notebooks/conservative_arch/multixi/model_multixi.py#L246)), which weighs the earlier tokens by `causal_ema_weights`. What SR2-NC keeps from SR2 is everything else: five channels instead of four, their longer starting decays, the trained decays, and the rest of SR2's recipe.

**The same start.** In SR2 and SR2-NP the query map starts at zero, so their channels start as exactly these moving averages. Each new arm therefore starts from the same function as its twin: with the twin's starting weights loaded (less the query and key maps), the new arm gives the same training loss, to 0.0 for SR2-NC and $4.8 \times 10^{-7}$ for SR2-NP-NC (§8). With the same seed, the arms also see the same batches in the same order. What differs is that the twins' content term grows from zero during training, and the new arms have none.

**SR2-NP-NC** reads earlier tokens only through the five moving averages, and a moving average is computed by a recursion of fixed size ([Context_Mixing, Appendix A](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#n-cm-ema-model)). It is a v0 simulator by construction: the v0 twin of the [v0-class test](../expressivity/The_v0_Class_Test.md), trained as such instead of cut out of a trained model.

**SR2-NC** keeps the pair force, which is then its only read addressed by content. The particle registers are not a second one: with the reverse channel off (`norc` in the tag), the token step never receives the registers ([`model_fock_parf_multixi.py`, line 525](../../notebooks/conservative_arch/parf/model_fock_parf_multixi.py#L525)). The `cgqk` in the tag is the scoring of the registers' creation gate, not of the channels.

## 3. What the pair force can read and write

At each layer, the pair force on token $t$ is the gradient of a pair potential summed over 16 earlier tokens chosen for $t$, the set $K(t)$:

$$f_t = -\nabla_{h_t} \sum_{j \in K(t)} V_\phi(h_t, h_j),$$

with the earlier states $h_j$ held fixed, so that the force is the gradient of one potential at a fixed context.

**What it reads.** A router chooses $K(t)$. A small network scores every earlier token $j$ from $h_t$ and $h_j$, and the 16 highest scores win. A straight-through gate lets training adjust the scores, so the router learns which tokens to choose. This is a read addressed by content, of the hard kind ([Upper_Bounds_for_History_Reads.md](../expressivity/Upper_Bounds_for_History_Reads.md)): it can pick one earlier token for what it holds, which a moving average cannot.

**What it writes.** Each of the four heads has the pair potential

$$V(h_t, h_j) = -C \frac{\Theta(h_t, h_j) \Phi(h_t, h_j)}{r(h_t, h_j)},$$

where $r$ is the distance between the layer-normalised states of $t$ and $j$, $\Phi$ a gate on the distance between their projections $W_l h$ (32 dimensions), and $\Theta$ a learned agreement between their projections $W_\theta h$ (16 dimensions), a small network of the two. Its gradient with respect to $h_t$ moves the state of $t$ in four ways:

- along the line between the two normalised states, toward the state of $j$ or away from it, by the sign of $\Theta$;
- along the difference of the two states seen through $W_l$, written back into the same 32 directions;
- within the 16 directions of $W_\theta$, by a learned function of the two projections;
- within the 32 directions of the router's query side, by a learned function of both states, since the gate makes the scores part of the potential.

The first part points wherever the state of $j$ lies; the other three, over the four heads, lie in at most 224 of the 384 directions of the state. Attention writes a learned map of the source, $W_O W_V h_s$, into any direction. Of the four parts here, the first two can only make the state of $t$ more like the state of $j$, or less like it, in some measure of distance; they cannot carry what $j$ holds into another direction. Only the last two are learned maps of the source, through 16 and 32 directions. To copy, a model must turn the state of the token that followed the earlier occurrence into a prediction of that token. A pull toward that state does not do this by itself. So the router can find the right token (PF4) while the model still fails to copy through it (PF5), and the calls keep the two apart.

## 4. The readings

All readings except the first are measured on CPU on the best checkpoint of each arm, the one with the lowest validation perplexity.

**R1, value.** The settled level, the mean of the last three evaluations, and the paired gap: the mean over the evaluations two arms share of the difference in log perplexity, by phase of the schedule (warm-up to step 1,625, stable to 21,125, decay to 32,500), as in [Stage3_SR2_Without_Pair_Force.md](../productization/Stage3_SR2_Without_Pair_Force.md). Three gaps, each in nats:

- what the content term is worth without the pair force, $c$ = log of SR2-NP-NC's settled perplexity minus log of SR2-NP's;
- what the pair force is worth with the content term, $v_C$ = log SR2-NP minus log SR2 = 0.0033;
- what the pair force is worth without the content term, $v_N$ = log SR2-NP-NC minus log SR2-NC.

The conjecture of §1 says that $v_N$ is well above $v_C$. The ratio $v_N / c$ is the share of the content term's value that the pair force recovers.

**R2, reliance at recall.** The recall pathway probe ([`recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py); [Recall_Pathway_Probe.md](../depth_ladder/Recall_Pathway_Probe.md)) on 16 fresh windows of 512 tokens of the ladder's OpenWebText validation file, the windows of SR2's own reading. The probe's default file is the code corpus's, so `val=` must name the OpenWebText file. A recall position is a position $q$ whose target token last occurred at an earlier input position $p$, near if the distance $q + 1 - p$ is 1 to 16 and far if 17 to 256; tokens that occur more than 8 times in the window are left out. A control position is one whose target does not occur earlier in the window. The reading is the change of the per-token loss when the pair force is switched off at both layers (`phioff`), by class of position. For a model without a content term the probe's channel cut removes $p$ from $q$'s moving averages and renormalises the rest.

**R3, addressing.** The same probe records the 16 sources the router selects for each position and reads how often $p$ is among them, against the chance rate of 16 over the number of sources $q$ can select. The same reading on the copy test (R4) asks for the first copy's next token, the one source that answers the second copy.

**R4, copying.** The copy test ([`copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py)), on the v0-class test's sequences: ordinary text, then $n$ random tokens drawn from the 20,000 most frequent, then the same $n$ tokens again, for $n$ = 32, 64, 128 and 192, 16 sequences each. Nothing in the first copy can be predicted. In the second copy every token is fixed: find where the current token stood in the first copy and read the token after it. The reading is the mean loss on the second copy, for the model as trained, with its pair force switched off (`phioff`), with its content term cut (`twin`, each channel the moving average of its distance term alone), and with both cut (`twin+phioff`). A model with both cut has a state of fixed size and cannot copy, except by the blur of the moving averages.

## 5. Baselines on SR2 and SR2-NP

Measured 2026-12-28 on the best checkpoints. "SR2 with the content term cut" is SR2's trained weights, less the query and key maps, built as an arm without the content term. It is a post-hoc cut, not a model trained without the term. It checks the new build path, and it shows what a pair force trained beside the content term does without it.

**The copy test**, loss on the second copy in nats (standard error over sequences), for $n$ random tokens; the first copy costs 12.4 to 12.5 nats in every column:

| random tokens | SR2 | SR2 `phioff` | SR2 `twin` | SR2 `twin+phioff` | SR2-NP | SR2-NP `twin` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 8.99 (0.19) | 9.39 (0.19) | 12.48 (0.11) | 12.48 (0.11) | 8.99 (0.23) | 12.04 (0.11) |
| 64 | 8.93 (0.10) | 9.28 (0.10) | 12.28 (0.05) | 12.30 (0.05) | 8.97 (0.13) | 11.94 (0.06) |
| 128 | 8.82 (0.09) | 9.09 (0.08) | 12.03 (0.04) | 12.05 (0.04) | 8.77 (0.10) | 11.76 (0.03) |
| 192 | 9.17 (0.09) | 9.39 (0.09) | 11.96 (0.04) | 11.98 (0.04) | 9.07 (0.08) | 11.86 (0.03) |

- **SR2 copies weakly.** Its second copy costs about 9 nats, about 1 in 8,000 for the right token, against 1.8 to 2.1 nats for the eight-layer GPT-2 W2 and 5.2 to 5.8 for SR2-NP-L8 on the same sequences ([The_v0_Class_Test.md](../expressivity/The_v0_Class_Test.md)).
- **The content term carries the copy.** Cut from the trained weights, it takes SR2 and SR2-NP back to the level of the first copy.
- **The pair force adds a little, only beside the content term.** Switched off, it costs SR2 0.2 to 0.4 nats; with the content term cut, it changes the second copy by at most 0.02 nats.
- **The router points the right way but not sharply.** As trained, SR2's router selects the first copy's next token for 11.7% of the second copy's positions at layer 0 ($n$ = 32; chance 3.2%, ratio 3.6), falling to 1.3 to 1.4 times chance at $n$ = 192. With the content term cut it still selects 10.5% (ratio 3.3), while the copy is gone. Finding the token is not enough: the force does not turn it into a prediction.

**The recall probe on SR2 with the content term cut**, on the 16 windows of SR2's own reading: switching the pair force off costs 0.036 nats per token at far recall positions (se 0.011), against 0.029 on SR2 as trained, so the pair force carries no more after the cut than before it. At far recall positions the router selects the earlier occurrence at 1.34 times chance, as in SR2. Removing the earlier occurrence from the moving averages of layer 1 costs 0.040 nats per far recalled token, against 0.376 for the channels with the content term.

These numbers set the scale of the calls. They do not predict the trained arms: a model trained without the content term can learn to use its pair force in ways that a model trained with it never needed.

## 6. The calls

Proposed 2026-12-28, after the baselines of §5, and confirmed by the author the same day, before either arm runs.

| call | prediction | probability |
| --- | --- | --- |
| PF1 | the content term is worth at least 2% without the pair force: SR2-NP-NC settles at 59.68 or above (SR2-NP 58.51) | 65% |
| PF2 | the pair force is worth at least 0.010 nats without the content term (three times its 0.0033 with it): log SR2-NP-NC minus log SR2-NC, settled, at least 0.010 | 40% |
| PF3 | SR2-NC relies on its pair force at recall: switching it off costs at least 0.10 nats per token at far recall positions (SR2 0.029) | 45% |
| PF4 | SR2-NC's router addresses: on the copy test with 32 random tokens it selects the first copy's next token for at least 30% of the second copy's positions, at one layer at least (SR2 11.7%) | 40% |
| PF5 | SR2-NC copies through its pair force: with 32 and 64 random tokens its second copy is at least 1.0 nat below SR2-NP-NC's, and switching its pair force off raises its second copy by at least 1.0 nat | 30% |

**Why these numbers.**

- **PF1.** Adding the content term to an early two-layer checkpoint was worth 2.1%, a floor under that warm start ([Content_Addressed_Context_Routing.md](../joint_vtheta_arm/Content_Addressed_Context_Routing.md)), and the content term carries SR2's recall (0.38 nats per recalled token) and its copy (about 3 nats). Against it, a model trained without the term learns to do without it. The eight-layer no-content retrain has its own call at 3% and 65% ([Conservative_Parity_at_2B_Plan.md, §10](../depth_ladder/Conservative_Parity_at_2B_Plan.md#10-why-the-conservative-core-comes-this-close-the-context-mixing-hypothesis)).
- **PF2.** A 1% gap is half the evaluation scatter and inside the unmeasured seed spread (§9), so PF2 is read on the paired gap by phase as well as the settled level, and with one seed it counts as supporting evidence, not as proof.
- **PF3, PF4.** The router already points the right way in SR2 (§5), and with nothing else to read by content, training has a reason to sharpen it. Against it: the router's scores come from a network with 32 hidden units, trained only through the straight-through gate.
- **PF5.** It needs the read and the write. §3 gives a reason the write may fail even when the read succeeds, and §5 shows exactly that on SR2 with the content term cut.

## 7. What the outcomes would mean

| outcome | reading |
| --- | --- |
| PF1 misses | the content term is worth little at two layers when the model trains without it; the value calls say little, and only the mechanism readings (PF3 to PF5) speak |
| PF3, PF4 and PF5 hit | the pair force takes over the reading by content when the channels cannot do it: the sentence of §3.2 holds for this pair force; PF2 says whether it also pays in perplexity |
| PF4 hits, PF5 misses | the router finds the right token, but the force cannot turn it into a copy: what limits the pair force is what it can write (§3), not what it can read |
| PF3, PF4 and PF5 miss | the pair force does not take over: in the Gen 3 design, reading by content comes from the content term alone, and the sentence of §3.2 does not hold for this pair force |

## 8. Setup, checks and cost

**The switch reaches the tag.** With `XI_CONTENT_ROUTE = False`, Cell 0 of the [ladder notebook](../../notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb) adds the tag part `xinc`, so an arm without the content term gets its own Drive folder and cannot resume from its twin's checkpoints. Cell 5b checks that the part is there and that the query and key maps are absent, and prints the parameter count. The part is added only when the switch is off; every ladder run so far had it on, so every existing tag is unchanged. All nine stored run-settings files of the ladder notebook still produce their expected tags. The eight-layer no-content retrain needs the same tag part, and now has it.

**Run settings.** [`run_settings/sr2_nc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_nc.py) is SR2's six changes from the defaults plus the switch. [`run_settings/sr2_np_nc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc.py) is SR2-NP's five plus the switch. Both dry runs match the expected tags:

- SR2-NC: `…cgqk_norc_xinc_vplive_xilive_sr2_L2probe…`
- SR2-NP-NC: `…cgqk_norc_nophi_xinc_xilive_sr2_L2probe…`

**Build check.** [`verify_xinc_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_xinc_build.py) builds the four arms through the notebook's own Cells 0 to 5b on CPU ([output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_xinc_build_output.txt)):

- each new arm has exactly 184,320 parameters fewer than its twin, with no query or key map in its state;
- forward and backward passes are finite, and every layer step passes gradient to earlier tokens;
- the twin's starting weights give the same losses in the new arm (0.0 and $4.8 \times 10^{-7}$);
- one forward and backward pass takes 0.96 of the twin's CPU time.

**Launch checks.** Both run-settings files list them. Cell 5 must print a batch of 16 by 2, as for the twins. The first logged losses must retrace the twin's at steps 50 and 100 (SR2 7.6064 and 7.4470; SR2-NP 7.6010 and 7.4381): the twins' content term has barely left zero by then. A difference above 0.02 at step 50 means something else differs, and the run stops for a decision.

**Cost.**

- SR2-NC: about 9.5 hours on an A100 80 GB, at SR2-2B's 1.05 s per step with the code as it is now. SR2's own 0.53B run took 15.6 hours with older code.
- SR2-NP-NC: about 6.5 hours, at SR2-NP's 0.75 s per step on an A100 40 GB.
- The CPU readings: a few minutes per model for the copy test and the recall probe.

**Where and how many.**

- SR2-NC first, on a Colab A100, by hand with its settings file's seven lines; SR2-NP-NC after it, on Colab or on the rented machine with the headless runner. On a 40 GB card, `VPHI_FORCE_CHECKPOINT = True`, which recomputes the pair force in the backward pass: the same arithmetic and the same tag. Without it, the batch probe on that card falls back to 8 by 4 for SR2's pair force, which would break the pairing with SR2 ([Stage3d_SR2_Tied_With_Pair_Force.md](../productization/Stage3d_SR2_Tied_With_Pair_Force.md)); with it, SR2 with tied embeddings ran at 16 by 2 in 12.2 hours. `LAYER_CHECKPOINT = True` also keeps 16 by 2, at about 14 to 15 hours.
- A third arm follows SR2-NC (decided 2026-12-28): SR2-NC with the router keeping 64 earlier tokens instead of 16 (`TOP_K = 64`, tag part `topk64`, the parameters unchanged). It checks whether coverage limits the read: if SR2-NC's router rarely selects the right earlier token (PF4), four times the slots give it four times the chances. It cannot help if the router finds the token and the force cannot write it (§3). It is set up after SR2-NC's readings, with its own calls; PF4's threshold does not carry over, since chance selection is four times as high. Expected about 2 s per step, 18 to 22 hours, not measured.
- After the pair-force arms, two arms with the particle registers' routes and no content term were trained, each on SR2-NP-NC: the reverse channel off with the exchange field on (SR2-NP-NC-XF: [03](03_Conservative_Attention_Arm.md), results in [09](09_SR2_NP_NC_XF_Results.md)), and the reverse channel on (SR2-NP-NC-RC: [07](07_Register_Path_Arm.md), results in [10](10_SR2_NP_NC_RC_Results.md)). They are the two single-route models of [Fock_Mechanism_v2.1_Principle_of_Operation.md, §7.4](../Fock_Mechanism_v2.1_Principle_of_Operation.md#74-the-two-routes-compared-on-the-trained-models) on SR2-NP's recipe without the content term. Unlike the pair force, both routes read by content through a softmax over query against key, and write a value separate from the key, which is what copying needs (§7.3 of that note). The exchange field is causal multi-head attention entering as a force; the register path is a two-hop read through 32 slots, so its copying is bounded by the slots. That they can take over reading by content was close to given; what the arms measure is how much of the content term's value each route recovers, and, for the registers, where their 32 slots run out on the copy test. The field ends level with SR2-NP, 58.78 against 58.51, and the register path 9.5% above it, at 64.06, hardly copying at any length. The share each recovers waits for SR2-NP-NC.
- How many seeds is open. One seed per arm is enough for PF3 to PF5, whose effects are tenths of a nat or more. PF1 and PF2 are perplexity gaps of 1 to 2%, inside the seed spread, which has not been measured for any arm.
**After training.** On the best checkpoint, the diagnostic cells the twins have ([Ladder_Notebook_Diagnostic_Cells.md](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md)): 6b-7 (flow or maps), 6b-9 (the step against the damped $V_\theta$ geodesic), 6b-12 (the pair force's share of the layer step), 6b-13 ($\omega \Delta t$ at the endpoint), 7 (perplexity with components removed) and 8 (the training curve). In SR2, 6b-12 gives the pair force a share of 0.053 at layer 0 and none at layer 1; if the pair force takes over, the share grows. Cells 6b-6, 6b-8, 6b-10, 6b-11, 6b-15, 6b-16 and 6b-19 concern planted attention, the register path, the reverse channel, the Poisson modes or the mixture force, and do not apply. The readings R2 and R4 then run on the CPU (§4).

## 9. Caveats

- **One seed** in all four corners, as for every arm so far.
- **Two layers only.** The eight-layer no-content retrain, SR2-NP-L8-NC, is a separate test without the pair force ([Conservative_Parity_at_2B_Plan.md, §10](../depth_ladder/Conservative_Parity_at_2B_Plan.md#10-why-the-conservative-core-comes-this-close-the-context-mixing-hypothesis)); this factorial does not replace it.
- **The training file.** SR2 read the OpenWebText training file before it was rebuilt on 2026-11-12; SR2-NP and both new arms read the rebuilt file, with evidence that the draws are the same ([Well_Screen_and_Precision.md](../depth_ladder/Well_Screen_and_Precision.md)). The comparison of SR2-NC with SR2 carries that caveat; the one of SR2-NP-NC with SR2-NP does not.
- **OpenWebText only.**

## 10. Files

| file | what it is |
| --- | --- |
| [`run_settings/sr2_nc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_nc.py), [`run_settings/sr2_np_nc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc.py) | Cell 0 settings of the two arms, with their launch checks |
| [`debug/verify_xinc_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_xinc_build.py) | the build check of §8 |
| [`debug/copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py) | the copy test (R3, R4) on any two-layer ladder model |
| [`debug/recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py) | the recall pathway probe (R2, R3), now also for channels without a content term |
| [`results/pair_force_without_content/`](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/) | the build check and the baselines of §5 |
