# SR2-NP-NC-RC: the Register Path in Place of the Content Term

**What this note is.** The design of one arm of the series on context channels without the content term ([00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md)): SR2-NP-NC with the read of its Fock registers switched on. It answers Q6 of [00, §3](00_Context_Channels_Without_the_Content_Term.md#3-the-questions-and-the-arms): does the register path take over the reading by content? It is the companion of [SR2-NP-NC-XF](03_Conservative_Attention_Arm.md), which puts the exchange field on the same base.

**Status 2026-12-30.** Run and read; the results are in [10_SR2_NP_NC_RC_Results.md](10_SR2_NP_NC_RC_Results.md). The arm settles at 64.06 against SR2-NP's 58.51, so RC3 misses, and 0.086 nats above SR2-NP-NC-XF. RC4 hits, its second half within half a standard error of its bar. RC1, RC2 and RC5 wait for SR2-NP-NC. The calls RC1 to RC5 (§5), the base SR2-NP-NC and the name SR2-NP-NC-RC were confirmed by the author on 2026-12-29, before the arm ran. It ran after SR2-NP-NC-XF, at 0.53B tokens of OpenWebText, like every arm of the series.

## Contents

1. [The arm](#1-the-arm)
2. [Why this arm](#2-why-this-arm)
3. [Checks on CPU](#3-checks-on-cpu)
4. [The readings](#4-the-readings)
5. [The calls](#5-the-calls)
6. [What the outcomes would mean](#6-what-the-outcomes-would-mean)
7. [Caveats](#7-caveats)
8. [Card, time and order](#8-card-time-and-order)
9. [Files](#9-files)

## 1. The arm

SR2-NP-NC is SR2 with two mechanisms removed: the content term of the context channels, so each channel is a moving average, and the routed pair force. It still builds, writes and destroys its 32 registers at every layer, but nothing reads them: without the read the registers cannot change a prediction ([Fock_Mechanism_v2.1, §6.3](../Fock_Mechanism_v2.1_Principle_of_Operation.md#63-the-only-read-port)). SR2-NP-NC-RC switches the read on, and changes nothing else.

**The register path** has two ports ([Fock_Mechanism_v2.1, §5](../Fock_Mechanism_v2.1_Principle_of_Operation.md#5-the-mediated-route-the-fock-registers) and [§6](../Fock_Mechanism_v2.1_Principle_of_Operation.md#6-the-reverse-channel-in-detail)):

- **The write.** At each layer each of the 32 registers scores the tokens with a softmax of query against key and blends the weighted summary into its state, kept or replaced according to its salience. The registers are prefix-causal: the bank that token $t$ reads holds only tokens up to $t$. A register written at one layer is carried to the next.
- **The read, the reverse channel.** Each token takes a softmax-weighted mixture of the active registers, through a value map of its own, and adds it to its state after the integrator step:

$$h_t \leftarrow \mathrm{P}\left( h_t + \frac{\Delta t^2}{m_{\mathrm{b}}} \tanh(s_\ell) w(n) Q_t \right), \qquad Q_t = \frac{\tilde{Q}_t}{\sqrt{\mathrm{ms}(\tilde{Q}_t) + 1}}, \qquad \tilde{Q}_t = \sum_{i=1}^{32} b_{ti} W_{\mathrm{V}} \mathrm{LN}(r_i).$$

Here $h_t$ is the token's state after the integrator step and $r_i$ the registers as of position $t$. The read weights $b_{ti}$ are a softmax over the active registers of cosine scores between a query map of $\mathrm{LN}(h_t)$ and a key map of $\mathrm{LN}(r_i)$, times a learned temperature, with $\mathrm{LN}$ a LayerNorm. $W_{\mathrm{V}}$ is the read's value map. $\mathrm{ms}$ is the mean square over the 384 components, so a small read passes nearly unchanged and a large one is capped near unit root mean square. $\tanh(s_\ell)$ is the gate of layer $\ell$, $w(n) = \min(n/4000, 1)$ the warmup factor at training step $n$, $m_{\mathrm{b}}$ the token's mass, and $\mathrm{P}$ the projection that also follows the integrator step. The read is a displacement added after the step, not a force inside it ([Fock_Mechanism_v2.1, §6.5](../Fock_Mechanism_v2.1_Principle_of_Operation.md#65-why-the-read-is-not-the-gradient-of-a-potential)).

**The settings.** SR2-NP-NC's Cell 0 with one line changed, `REVERSE_CHANNEL = True`, the notebook's default, which SR2-NP and every arm of this series set to `False`. The rest are the notebook's defaults, as G2 trained the read: the stabilised reverse channel with pre-LayerNorm and soft normalisation, key width 64, a gate per layer starting at $s_\ell = 0$, and a warmup of 4,000 steps. The read adds 198,147 parameters, the three maps (384 by 64 twice, 384 by 384), two LayerNorms, a temperature and the two gates: 76,448,134 in all. The tag is SR2-NP-NC's without `norc`. Settings: [`sr2_np_nc_rc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_rc.py).

## 2. Why this arm

**The question.** Of the mechanisms that could stand in for the content term, two have both parts a read by content needs: a read that picks sources by a match on one feature, and a write that brings in another feature of the source ([00, §5](00_Context_Channels_Without_the_Content_Term.md#5-what-could-stand-in-for-the-content-term)). One is the exchange field, tested by SR2-NP-NC-XF. The other is the register path. The two arms put one of them each on the same base, so their values compare directly.

**What has been measured.** On F3.1, with the content term on, the register path was worth 0.084 nats (G2) and the exchange field 0.062 (XRB-F); together they were worth 0.088 ([04, §5](04_Content_Routes_Compared.md#5-what-each-route-has-been-measured-to-be-worth)). The lead of 0.022 nats is about one evaluation spread, and the two largely stand in for each other. Neither has been measured on a base without the content term.

**How it differs from the field.**

| | register path (this arm) | exchange field (SR2-NP-NC-XF) |
| --- | --- | --- |
| how it picks sources | two hops: the registers pick tokens with their own queries, the token picks among 32 registers | one hop: the token's query over every earlier token |
| how many items at a time | at most 32 | every earlier token |
| memory across layers | yes: a register written at layer 0 can be read at layer 1 | none |
| state to decode the next token | fixed size: the registers and their running sums, with the channels' five running sums | grows with the context: every earlier token's keys and values |
| where it enters | a displacement after the integrator step | a force inside it |
| conservative, per token with its weights held | the increment does not depend on the token's state, but it is built as a displacement, not a gradient | yes |

**The same limit as the field.** The content term chooses what the well bank sees, at every layer. The register read moves the token's state, and the wells see what it brought only through the next layer's moving averages; at two layers the first layer's wells never see it ([00, §6](00_Context_Channels_Without_the_Content_Term.md#6-discussion), "Where the content goes"). This limit is why XF3 was called at 25%, and it applies to this arm equally.

**What this arm adds: the lean model.** No other route measured so far can select a source and still decode with a state of fixed size. SR2-NP-NC decodes with a fixed state but reads nothing by content; SR2-NP and SR2-NP-NC-XF read by content with a state that grows with the context ([03, §6](03_Conservative_Attention_Arm.md#6-what-the-outcomes-would-mean)). If the register path recovers the content term's value, the model is a fixed-state model at SR2-NP's level, with one route outside the conservative step.

**Why on SR2-NP-NC.** As for SR2-NP-NC-XF ([03, §2](03_Conservative_Attention_Arm.md#2-why-this-arm-and-why-this-form)): the routed pair force is worth 0.3% in SR2 and does not make up the content term's loss in SR2-NC ([06](06_SR2_NC_Results.md)). Without it the register path is the model's only read of the past by content, and the twin is the model with nothing in that place. G2 trained the read beside the pair force; this arm trains it without one.

## 3. Checks on CPU

From [`verify_nc_register_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_nc_register_build.py), which builds both arms through the ladder notebook's own Cells 0 to 5b at fresh initialisation ([output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_nc_register_build_output.txt)):

| check | SR2-NP-NC | SR2-NP-NC-RC |
| --- | ---: | ---: |
| parameters | 76,249,987 | 76,448,134 |
| loss at the starting weights, 2 sequences of 512 | 7.6101 | 7.6094 |
| CPU time of one forward and backward, 2 sequences of 512 | 3.40 s | 4.17 s |
| memory saved for the backward, scaled to 16 sequences | 10.3 GiB | 12.2 GiB |
| gradient of one layer step into earlier tokens, layer 0 | 2.08 | 2.35 |

- **The read is the one addition.** The parameter difference is exactly the read's 198,147. The reverse channel is the stabilised one, with key width 64, a gate per layer, a warmup of 4,000 steps, and 32 prefix-causal registers. Cell 5b prints that the arm has no content term and no pair potential.
- **It starts shut and can open.** At the start the gates are at zero. After one training step, with the warmup at 1 of 4,000, the gates receive a gradient ($1.5 \times 10^{-6}$ and $1.4 \times 10^{-5}$) and the read's maps none, since they act only through the gates.
- **It acts once open.** With the gates at $\tanh(0.5) = 0.46$ and the warmup done, the logits change by up to 2.2 at the starting weights. The read's increment is 0.26 of the token states' size at layer 0 and 1.16 at layer 1.
- **It is causal.** With the read open, replacing the tokens from position 256 on leaves the logits before 256 unchanged, in evaluation and in training mode (largest change 0), and moves the later ones (2.2).
- **The start is not the twin's.** Built at one generator seed, the read's random draws come before three of the well bank's tensors in the seed's stream, so 3 of the 32 tensors the two arms share start with different values (the depth code and two maps of the first bank). The starting losses differ by $-6.5 \times 10^{-4}$. The trained runs share no starting weights at all: the notebook builds the model before it seeds the generator, so each run starts from its own random draw. The arms still see the same batches in the same order and the same evaluation batches at the same steps.

## 4. The readings

The readings of [03, §4](03_Conservative_Attention_Arm.md#4-the-readings), with the register path in the place of the field:

- **R1, value.** The settled perplexity, the mean of the last three evaluations, and the paired gaps by phase. With $c$ the content term's value without the pair force, from PF1, and $v_{R}$ the register path's value without the content term:

$$c = \ln \mathrm{PPL}(\text{SR2-NP-NC}) - \ln \mathrm{PPL}(\text{SR2-NP}), \qquad v_{R} = \ln \mathrm{PPL}(\text{SR2-NP-NC}) - \ln \mathrm{PPL}(\text{SR2-NP-NC-RC}).$$

The ratio $v_{R}/c$ is the share of the content term's value the register path recovers. The difference $v_{R} - v_{X}$ against SR2-NP-NC-XF's value compares the two routes on one base; at about one evaluation spread, 0.02 nats, it is not read as a difference.

- **R2, reliance at recall.** The recall pathway probe on the best checkpoint, with the read switched off in both layers (both gates set to zero): the change of the loss at far recall positions (the earlier occurrence 17 to 256 tokens back) and at control positions.
- **R3, addressing.** The register path's kernel, the write weights multiplied through the read weights, as in [Fock_Mechanism_v2.1, §7.4](../Fock_Mechanism_v2.1_Principle_of_Operation.md#74-the-two-routes-compared-on-the-trained-models), defined below: at far recall pairs, the share of pairs where the earlier occurrence $p$ gets the largest weight of all earlier tokens, against the chance of one over their number. It is read at layer 1; at layer 0 the kernel is zero.
- **R4, copying.** The copy test with $n$ = 32, 64, 128 and 192 random tokens: the loss on the second copy, against SR2-NP-NC's, and its rise when the read is switched off. The register path holds at most 32 items at a time, so its advantage should shrink beyond $n = 32$, where the field's should not ([04, §6](04_Content_Routes_Compared.md#6-does-the-register-path-stand-in-for-the-others)).
- **The read's share**, from the training log: the gates and the read's increment against the token states, per layer.
- **The wells' stiffness**, read from the training log's resonance monitor, against SR2-NP-NC's. Not a call.

### 4.1 The read-off switch and the kernel

R2 and R4 switch the read off, and R3 records the register path's kernel. Both are in [`route_switches.py`](../../notebooks/conservative_arch/scaleup/debug/route_switches.py), which the recall pathway probe and the copy test load; the same file holds the field-off switch and the routing record for SR2-NP-NC-XF.

**The switch.** The reverse channel's force is set to zero at the chosen layers, which is what its gate at zero gives. The registers are still written and destroyed, so the next layer sees the same register bank. The recall pathway probe has the arms `readoff` (both layers), `readoff@0` and `readoff@1`; the copy test has the variant `readoff`.

**The kernel.** At one layer, let $\beta(i, k)$ be the read weight of token $i$ on register $k$, $\sigma(i, k)$ the salience of register $k$ entering the layer at position $i$, and $\alpha_{k}(i, j)$ the write weight of register $k$ on token $j$ in its readout at position $i$, a softmax over $j \le i$ of the write's scores. The write keeps the share $\sigma$ of the register and replaces the share $1 - \sigma$ with its readout, so the weight with which what token $j$ wrote at this layer enters what token $i$ reads is

$$A(i, j) = \sum_{k} \beta(i, k) \bigl(1 - \sigma(i, k)\bigr) \alpha_{k}(i, j), \qquad j \le i.$$

Three properties of $A$ fix how R3 is read:

- **It traces this layer's write only.** What a register carries into the layer is not traced back to tokens, so a row sums to less than one.
- **It is zero at layer 0.** Every register enters layer 0 with salience 1, a constant of the build, so the layer-0 write keeps the registers' trained starting vectors and nothing a token writes there reaches the read. The destruction step lowers the salience and leaves the vectors as they are. With two layers, the kernel at layer 1 therefore holds everything the read receives from tokens, and the rest of each row is the weight on the trained starting vectors.
- **It has a weight on the reading token itself.** The write at position $q$ includes token $q$, so $A(q, q)$ is not zero. R3 asks about earlier tokens: the largest weight is taken over the strictly earlier tokens $s \lt q$, the chance rate is $1/q$, and the share of the row on $q$ itself is reported beside it. The field's routing weights run over $s \lt q$ only, so the two routes are scored over the same sources.

**The record follows the write's cap.** The write caps its scores at 40 before its softmax (`_prefix_causal_creation_readout` in [`model_fock_parf_v2.py`](../../notebooks/conservative_arch/parf/model_fock_parf_v2.py)), and the record applies the same cap before it forms $\alpha$. A freshly built model's scores stay below the cap, so the checks below do not exercise it. In the trained arm the scores of layer 1 reach it, in about 3% of the register rows of the windows examined; with the cap, the write's readout rebuilt from the record agrees with the model's to 1e-5 on the probes' windows ([10, §5](10_SR2_NP_NC_RC_Results.md#5-recall-in-ordinary-text)).

**Checks.** [`verify_route_switches.py`](../../notebooks/conservative_arch/scaleup/debug/verify_route_switches.py) runs on freshly built models of this arm and of SR2-NP-NC-XF, with this arm's gates opened to $\tanh(0.5)$ ([output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_route_switches_output.txt)):

| Check | Field (SR2-NP-NC-XF) | Read (SR2-NP-NC-RC) |
| --- | --- | --- |
| patched model, nothing off, against its own forward (largest logit difference) | 0 | 0 |
| off at every layer against the route's own zero | 0 | 0 |
| on against off (largest logit difference) | 0.31 | 2.23 |
| off at one layer differs from on and from off everywhere | both layers | both layers |
| the route's force rebuilt from the recorded weights | 0 | 0 |
| the write's readout rebuilt from the recorded scores | | below 2e-6 |
| weight on later tokens (for the field, also on the token itself) | 0 | 0 |
| the forward after the off and record passes against the first | 0 | 0 |

The route's own zero is the field's output map set to zero and the read's gates set to zero. On the fresh model the kernel's rows sum to exactly 0 at layer 0 and to 0.71 on average at layer 1. Both probe scripts then run end to end on fresh checkpoints of the two arms and pass their own checks; their rates there are within noise of chance, as they must be for untrained routes. The readings on the trained checkpoints are the ones that count.

## 5. The calls

Confirmed by the author on 2026-12-29, before the arm runs.

| call | the claim | confidence |
| --- | --- | ---: |
| RC1 | the register path is worth at least 0.020 nats without the content term (R1) | 85% |
| RC2 | it recovers at least half of the content term's value: the share of R1 at least 0.5 | 50% |
| RC3 | SR2-NP-NC-RC settles at or below SR2-NP, 58.51: the register path replaces all of the content term's value, or more | 20% |
| RC4 | switching the read off costs at least 0.10 nats per far recalled token, and at layer 1 the kernel gives the earlier occurrence the largest weight in at least 10% of the far pairs (chance about 0.5%) | 55% |
| RC5 | with 32 random tokens the second copy's loss is at least 1 nat below SR2-NP-NC's, and with 192 the advantage is less than half of that with 32 | 45% |

**Why these numbers.** With the content term on, the register path is worth 0.084 nats on F3.1; without it the read has no competitor, so RC1 is the safe call. RC2 and RC3 are the open ones, for the reason of §2: the content term's value lies partly in what the wells see, which a displacement of the token cannot give. RC3 is put below XF3's 25% because the register path holds at most 32 items at a time. RC4 rests on G2, where removing the register path cost 2.42 nats at induction positions, twice its cost elsewhere; its kernel there put a mean weight of 0.075 on induction targets, half of the field's, which makes the addressing part the uncertain one. RC5 is the call that separates the two routes: XF5 asks for an advantage at every length, RC5 for one that fades beyond the number of registers.

## 6. What the outcomes would mean

- **RC1 to RC3 hit.** A route with a state of fixed size takes the content term's place: the model reaches SR2-NP's level and decodes with a fixed state, with its read outside the conservative step.
- **RC1 and RC2 hit, RC3 misses.** The register path takes over most of the reading by content; the remainder is what the content term gives the wells' input, as for the field.
- **RC1 hits, RC2 misses, RC4 and RC5 hit.** The register path copies within its 32 items, but most of the content term's value lies in what the wells see.
- **RC1 misses.** Without the content term and the pair force the register path does not help at this scale, unlike in G2.

Read together with SR2-NP-NC-XF:

- **$v_{R}$ and $v_{X}$ within 0.02 nats.** At this scale a growing cache buys no perplexity over a fixed state.
- **$v_{X}$ above $v_{R}$.** The field's reach over every earlier token is worth its cache.
- **$v_{R}$ above $v_{X}$.** The register path's memory across layers and its learned registers are worth more than one-hop selection.
- **RC5 and XF5 both hit.** The division of labour found in G3 and G3′ ([Fock_Mechanism_v2.1, §7.4](../Fock_Mechanism_v2.1_Principle_of_Operation.md#74-the-two-routes-compared-on-the-trained-models)): the register path copies within its slots, the field at any distance.

## 7. Caveats

- **The start is not exact** (§3). The two arms differ in 3 starting tensors besides the read, so their gap carries a little of the scatter between seeds, which is unmeasured on this ladder.
- **One seed**, as every arm of the ladder.
- **The read is not part of the conservative step.** A hit gives a model with a fixed decoding state, not a conservative replacement of the content term.
- **The read opens over the first 4,000 steps**, 12% of the run, so the paired gap of the first phase reflects the warmup as well as the route.
- **0.53B tokens, two layers.** No arm of the series is planned at 2B tokens for now.

## 8. Card, time and order

The CPU step is 1.22 times SR2-NP-NC's, with 1.9 GiB more saved for the backward at 16 sequences (12.2 GiB in all). For SR2-NP-NC-XF the CPU ratio was 1.07 and the first steps on an A100 40 GB ran at about 1.05 times a comparable arm's, so the GPU ratio may be smaller than the CPU's. SR2-NP ran at about 0.75 s per step on an A100 40 GB with no memory switch, so about 0.85 to 0.9 s per step, or about 8 hours, is expected on the same card.

The run took 6.9 hours at 0.76 s per step, with a peak of 18.5 GB ([10, §1](10_SR2_NP_NC_RC_Results.md#1-the-run)).

The arm ran after SR2-NP-NC-XF and before SR2-NP-NC. Its twin is SR2-NP-NC, so RC1, RC2 and RC5 are scored once SR2-NP-NC has run; RC3 and RC4 need only this arm.

## 9. Files

- Results: [10_SR2_NP_NC_RC_Results.md](10_SR2_NP_NC_RC_Results.md)
- Settings: [`sr2_np_nc_rc.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_nc_rc.py)
- Build check: [`verify_nc_register_build.py`](../../notebooks/conservative_arch/scaleup/debug/verify_nc_register_build.py) and its [output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_nc_register_build_output.txt)
- Probe switches and records: [`route_switches.py`](../../notebooks/conservative_arch/scaleup/debug/route_switches.py), used by [`recall_pathway_probe.py`](../../notebooks/conservative_arch/scaleup/debug/recall_pathway_probe.py) and [`copy_test_pair_force.py`](../../notebooks/conservative_arch/scaleup/debug/copy_test_pair_force.py); check [`verify_route_switches.py`](../../notebooks/conservative_arch/scaleup/debug/verify_route_switches.py) and its [output](../../notebooks/conservative_arch/scaleup/results/pair_force_without_content/verify_route_switches_output.txt)
- The register path: [`model_fock_parf_multixi.py`](../../notebooks/conservative_arch/parf/model_fock_parf_multixi.py) (`FockMultiXiPARFLM`, the reverse-channel increment after the step) and [`model_fock_parf_v2.py`](../../notebooks/conservative_arch/parf/model_fock_parf_v2.py) (`ReverseChannel`)
- [Fock_Mechanism_v2.1_Principle_of_Operation.md](../Fock_Mechanism_v2.1_Principle_of_Operation.md), §5 to §7: the registers, the reverse channel, and the two routes compared on the trained models
- [04_Content_Routes_Compared.md](04_Content_Routes_Compared.md), §6: does the register path stand in for the others?
