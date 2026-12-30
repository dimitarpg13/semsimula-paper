# Context Channels Without the Content Term

What does the content term of the context channels buy, at what price, and does any other mechanism of the conservative framework take over the reading of earlier tokens by content when the channels are moving averages? Trained arms at two layers and 0.53B tokens, each a Gen 3 model with Gen 1's kind of channel, changing one mechanism at a time: first the pair force, then a wider router, a conservative attention in the pair slot, and the register path; an arm with the mixture pair force is planned. One arm repeats the conservative attention at eight layers. Every arm runs at 0.53B tokens; the eight-layer arm alone goes on to 2B tokens, and only if its call XL1 hits ([08](08_Conservative_Attention_at_Eight_Layers.md), §5). The series tests a sentence of the first conservative design, that reading individual past tokens "is the role of $V_\phi$" ([Context_Mixing_Mechanisms_in_the_Conservative_Framework.md, §3.2](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md#32-multi-channel-xi-causal-ema-context)).

| note | what it holds |
| --- | --- |
| [00_Context_Channels_Without_the_Content_Term.md](00_Context_Channels_Without_the_Content_Term.md) | the overview: terms and definitions, the problem, the questions and the arms, the two kinds of channel in mathematical form, what could stand in for the content term, discussion, first readings |
| [01_Design_and_Calls.md](01_Design_and_Calls.md) | the question, the four arms, what the pair force can read and write, the readings, baselines on SR2 and SR2-NP, the calls PF1 to PF5 (confirmed 2026-12-28), setup and cost |
| [02_Top_K_64_Arm.md](02_Top_K_64_Arm.md) | SR2-NC-PFK64, the router keeping 64 earlier tokens instead of 16: why it runs, the CPU build check, the calls PK1 to PK4 (confirmed 2026-12-28), the stop rule at step 15,000, card, time and launch checks; the run to step 15,000: stopped by its rule, 2.27% behind SR2-NC; the readings at step 15,000: PK1 hits at layer 0, PK2, PK3 and PK4 miss |
| [03_Conservative_Attention_Arm.md](03_Conservative_Attention_Arm.md) | SR2-NP-NC-XF, G3′'s exchange field in the empty pair slot of SR2-NP-NC: why this form and not the pair-slot module, the CPU build check, the readings, the calls XF1 to XF5 (confirmed 2026-12-28), card and time |
| [04_Content_Routes_Compared.md](04_Content_Routes_Compared.md) | the routes to earlier tokens compared: routed pair force, conservative attention (the exchange field), register path, and the content-addressed channel; one form for the conservative routes, which contains which, what each has been measured to be worth, whether the register path stands in for the others |
| [05_Against_the_Frozen_Tables_Arm.md](05_Against_the_Frozen_Tables_Arm.md) | SR2-NC's gap to SR2 beside the gap of the frozen-tables arm SR2-NP-AT to SR2-NP, read from the logs: the paired gap in nats, the same gap in training steps, the gap per trained parameter given up |
| [06_SR2_NC_Results.md](06_SR2_NC_Results.md) | SR2-NC finished: settled 75.54 against SR2's 58.32; the gap over the run; PF3 hits, PF4 and PF5 miss; the copy test, the recall probe, the diagnostic cells (an idle second layer), the ablations |
| [07_Register_Path_Arm.md](07_Register_Path_Arm.md) | SR2-NP-NC-RC, the read of the Fock registers switched on in SR2-NP-NC: the register path, with a decoding state of fixed size, in the content term's place; how it differs from the exchange field, the CPU build check, the readings, the calls RC1 to RC5 (confirmed 2026-12-29), card, time and order |
| [10_SR2_NP_NC_RC_Results.md](10_SR2_NP_NC_RC_Results.md) | SR2-NP-NC-RC finished and published: settled 64.06 against SR2-NP's 58.51 (RC3 misses) and 0.086 nats above SR2-NP-NC-XF, the exchange field on the same base; the gaps over the run (ahead of SR2-NP by up to 0.035 nats to step 10,000, then behind); the best checkpoint read: the read carries the recall (RC4 hits, its second half within half a standard error of its bar), the model hardly copies, the first layer's read is a map of the token's own state, the second layer's step is the read's, soft wells, and the read against the test of a gradient |
| [09_SR2_NP_NC_XF_Results.md](09_SR2_NP_NC_XF_Results.md) | SR2-NP-NC-XF finished and published: settled 58.78 against SR2-NP's 58.51 (XF3 misses by 0.46%); the gap over the run (ahead by up to 0.152 nats, caught under the constant learning rate); the best checkpoint read: the field carries the recall (XF4 hits) and the copy, the second layer's step is the field's, soft wells and shortened channels, the three tests of "conservative" on the trained weights |
| [08_Conservative_Attention_at_Eight_Layers.md](08_Conservative_Attention_at_Eight_Layers.md) | SR2-NP-NC-XF-L8, the conservative attention arm at eight layers, read against SR2-NP-L8 and FF14: what depth could change, the CPU build check, the readings, the calls XL1 to XL6 (confirmed 2026-12-29) and the rule for a 2B run, card and time |

## Names

The same mechanisms carry different names in these notes, in the older design note and in the book:

| in these notes | in [Context_Mixing_Mechanisms_in_the_Conservative_Framework.md](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md) | in the book |
| --- | --- | --- |
| routed pair force | the baseline (sparse pairwise potential) | the baseline, the pair force |
| conservative attention, Family A | Alternative A | family A |
| exchange field | Alternative A as built in G3 and G3′, with the routing read from the token states | the exchange field, an instance of family A |
| mixture pair force | an instance of Alternative C | a kernel through random features, family C |
| content-addressed channel | Alternative E | family E |

"Conservative" is used of three different tests, which order these routes differently. They are set out in [04_Content_Routes_Compared.md](04_Content_Routes_Compared.md), §3.
