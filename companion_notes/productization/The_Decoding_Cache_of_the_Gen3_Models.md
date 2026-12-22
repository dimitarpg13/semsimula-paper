# The Decoding Cache of the Gen 3 Models: Size, Scale and Ways to Bound It

**What this note is.** What the Gen 3 conservative models must keep from earlier tokens when they generate text one token at a time, read from the code: how large that cache is at eight layers against the matched GPT-2, why the parameter count does not set it, what it would be in a model of a few hundred billion parameters against published transformers of that size, and four ways it could be bounded. It also corrects the statements that the earlier PARF and Fock models decode in constant memory.

**Status.** Code reading and arithmetic, 2026-12-22. The cache counts are exact for the code as it stands. The figures at scale are an illustration under stated assumptions, not a measurement. Of the four ways to bound the cache, one has been measured on trained models (the window, through the windowed reads of the v0-class test); the others are designs, untested.

---

## Contents

1. [Definitions](#1-definitions)
2. [What the Gen 3 models keep between tokens](#2-what-the-gen-3-models-keep-between-tokens)
3. [The eight-layer models against the matched GPT-2](#3-the-eight-layer-models-against-the-matched-gpt-2)
4. [The earlier PARF and Fock models are not constant-memory either](#4-the-earlier-parf-and-fock-models-are-not-constant-memory-either)
5. [Why the parameter count does not set the cache](#5-why-the-parameter-count-does-not-set-the-cache)
6. [The cache at a few hundred billion parameters](#6-the-cache-at-a-few-hundred-billion-parameters)
7. [Four ways to bound the cache](#7-four-ways-to-bound-the-cache)
8. [What this note does not claim](#8-what-this-note-does-not-claim)
9. [Files](#9-files)

---

## 1. Definitions

- **Decoding cache.** When a model generates text, it reads the prompt once and then computes one new position per token. Whatever later positions need from earlier ones is kept, so that it is not recomputed: that store is the decoding cache. In a transformer it holds the keys and values of every earlier token at every layer and is called the key–value cache. Its size grows linearly with the context. [Incremental_Decoder.md](Incremental_Decoder.md) explains the decoder that keeps it for the Gen 3 core.
- **Layer step.** One step of the damped flow, the Gen 3 counterpart of a transformer layer. An eight-layer model takes eight layer steps per token. Its weights are shared by all layer steps; only a depth code and a few scales per layer step differ.
- **Context channels.** The $H = 5$ channels through which a token reads the earlier tokens ($K$ in the code). Channel $j$ forms a weighted average of the earlier states, with weights that fall with the distance at a learned rate $\alpha_j$ and, in every Gen 3 model, also depend on content.
- **Content term.** The part of a channel's weight that depends on content: the query of the current state against a key of each earlier state, both of width $d_k = 48$.
- **Reach.** The distance beyond which a channel's total weight is below the precision of the arithmetic ([Upper_Bounds_for_History_Reads.md](../expressivity/Upper_Bounds_for_History_Reads.md), §5.3).

## 2. What the Gen 3 models keep between tokens

**The context channels.** At layer step $\ell$, channel $j$ gives position $t$ the average

$$
\xi_{t,j} = \sum_{s \le t} w_{j}(t, s) h_{s},
\qquad
w_{j}(t, s) = \mathrm{softmax}_{s \le t}\left[(t - s)\log\alpha_{j} + \frac{q_{j}(h_{t}) \cdot k_{j}(h_{s})}{\sqrt{d_k}}\right],
$$

where $h_s$ is the state of position $s$ at the start of the layer step, and $q_j$ and $k_j$ are learned linear maps of width $d_k$. This is softmax attention with five heads, keys of width 48, a bias that falls with the distance, and the states themselves as the values. Three facts of the code set the cache:

- the channels are computed again at every layer step, from that layer step's states (`notebooks/conservative_arch/parf/model_parf_multixi.py`, `_layer_step_langevin`, the call `self.xi_module(xi_input)`);
- the values are the states $h_s$ themselves, at the full width $d = 384$, with no projection (`notebooks/conservative_arch/multixi/model_multixi.py`, `MultiChannelXi.forward`: `w @ h`);
- with the content term, the weight of an earlier position depends on the current query, so the sum cannot be carried as a running total.

To decode one token, every layer step needs, for every earlier position, the five keys of width 48 and the state: $H d_k + d = 240 + 384 = 624$ numbers per token and layer step.

**The routed pair force** $V_\varphi$, in the models that keep it. Its score network is evaluated on every earlier position before the 16 highest-scoring ones are selected, and the force is evaluated at the drifted midpoint state of each layer step, not at the state the channels read. It needs its own cache: each earlier position's midpoint state and the 32-wide projection the score network takes of it, $d + 32 = 416$ numbers per token and layer step. A model with both pathways keeps $1{,}040$.

**The mixture pair force** of SR2-mix (`vphi_field='mixrff'`, `_MixField` in the same file) sums random features of the earlier states into a running matrix per head and term: a causal linear attention. Its decoding state has a fixed size, whatever the context.

**Everything else** acts within one position: the well bank $V_\theta$ reads the position's own state and context channels; the integrator, the mass and the velocity are per position. The Fock registers have a fixed size, and with the reverse channel off nothing reads them.

| pathway | what decoding keeps per earlier token and layer step | numbers at width 384 |
| --- | --- | ---: |
| context channels with the content term (every Gen 3 model) | the five keys and the state | 624 |
| routed pair force (models that keep it) | the midpoint state and its score projection | 416 |
| mixture pair force (SR2-mix) | nothing per token; a fixed running state | 0 |
| context channels without the content term | nothing per token; five running averages | 0 |
| Fock registers | nothing per token; a fixed pool | 0 |

## 3. The eight-layer models against the matched GPT-2

SR2-NP-L8, the model of the 0.5B-, 2B- and 4B-token runs, has no pair force. Its cache per token is

$$
L (H d_k + d) = 8 \times 624 = 4{,}992
$$

numbers, against $2 L d = 6{,}144$ for the matched GPT-2 (FF14: eight layers, $d = 384$, full multi-head attention): **0.81** of the transformer's. In bfloat16, at the 512 tokens these models were trained on, that is 5.1 MB per sequence against 6.3 MB.

At two layers, the depth of SR2 and SR2-NP, the same count gave $1{,}248$ numbers per token, a fifth of the eight-layer GPT-2's, and with the pair force $2{,}080$, a third ([CPU_Inference_Benchmark.md](../depth_ladder/CPU_Inference_Benchmark.md), §1). Those ratios compare a two-layer model with an eight-layer one. At equal depth the channels alone cost 0.81 of a transformer's cache, and an eight-layer model that kept the routed pair force would need $8 \times 1{,}040 = 8{,}320$ numbers per token, 1.35 times the transformer's.

## 4. The earlier PARF and Fock models are not constant-memory either

The original SPLM's context is a running mean, cumulative or exponential, whose weights depend only on the distance. It decodes with a fixed state of one vector per channel and layer, and needs no cache. That property holds for any model whose channels are moving averages without the content term.

It does not hold for the PARF and Fock-PARFLM models of the TinyStories programme:

- **PARF.** Its pair force selects the $k$ highest-scoring earlier tokens by a score computed on every causal pair (`notebooks/conservative_arch/parf/model_parf_sparse.py`, steps 1–3 of the module's description). To decode, it needs the state of every earlier token at every layer.
- **Fock-PARFLM.** The register pool is a fixed-size state. The register write is a softmax over the earlier tokens with a query that does not depend on the position, so it can be carried as running sums (`model_fock_parf_v2.py`, `_causal_creation_readout` and the prefix-causal step). But every Fock-PARFLM model also runs the full sparse PARF step on its tokens (the `super()._layer_step(...)` call of both layer steps), so it carries the pair force's cache. There is no switch that turns that force off.

What holds is narrower: the register mechanism alone decodes in constant memory. A Fock-PARFLM model keeps a per-token cache of about $d + 32$ numbers per token and layer, a little over half of a transformer's $2d$.

## 5. Why the parameter count does not set the cache

In a transformer every layer has its own weights, so depth and width both grow with the parameter count, and so does the cache, $2 L n_{\mathrm{kv}} d_{\mathrm{head}}$ numbers per token for $n_{\mathrm{kv}}$ key–value heads of width $d_{\mathrm{head}}$.

In the Gen 3 models one well bank $V_\theta$ and one channel module serve all layer steps. Of SR2-NP-L8's 76.6M parameters:

- 38.6M are the input and output embeddings (untied, $2 \times 50{,}257 \times 384$);
- 35.4M are the well bank, about $240 d^2$. Most of it is the map from the five channels to the centres of the 40 wells (five heads of eight), $5 \times 40 \times d^{2} = 200 d^{2}$;
- the channels' query and key maps hold $2 \times 384 \times 240 = 184{,}320$.

The cache, $L (H d_k + d)$ numbers per token, depends on the width and the number of layer steps only. Adding wells, or layer steps with shared weights, adds no parameter to the cache. Adding layer steps adds to the cache and not to the parameters.

## 6. The cache at a few hundred billion parameters

**Assumptions.** About 400B parameters; a vocabulary of 128,256 with untied embeddings; the well bank growing as $c d^2$ with $c = 240$ at 40 wells, $c$ in proportion to the wells; the channels' keys kept at $5 \times 48$; bfloat16. Two ways to place the parameters:

- **widen**: keep the 40 wells and grow the width, which gives $d \approx 40{,}300$;
- **add wells**: keep the width of Llama 3.1 405B, $d = 16{,}384$, and grow the bank to about 250 wells.

The transformers are the published configurations: Llama 3.1 405B (126 layers, $d = 16{,}384$, grouped-query attention with 8 key–value heads of width 128; Grattafiori et al., 2024), the same model with full multi-head attention, and DeepSeek-V3 (multi-head latent attention, which caches a compressed key–value vector of 512 and a rotary key of 64 per layer at 61 layers; a mixture of experts with 671B parameters, 37B active per token; DeepSeek-AI, 2024).

| model | numbers per token | kB per token | GB at 8k tokens | GB at 128k tokens | against Llama 3.1 405B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama 3.1 405B, grouped-query | 258,048 | 516 | 4.2 | 67.6 | 1.00 |
| the same with multi-head attention | 4,128,768 | 8,258 | 67.6 | 1,082 | 16.0 |
| DeepSeek-V3, latent attention | 35,136 | 70 | 0.6 | 9.2 | 0.14 |
| Gen 3, add wells, 8 layer steps | 132,992 | 266 | 2.2 | 34.9 | 0.52 |
| Gen 3, add wells, 16 layer steps | 265,984 | 532 | 4.4 | 69.7 | 1.03 |
| Gen 3, widen, 8 layer steps | 324,271 | 649 | 5.3 | 85.0 | 1.26 |
| Gen 3, widen, 16 layer steps | 648,543 | 1,297 | 10.6 | 170.0 | 2.51 |

**Readings.**

- **Against full multi-head attention** the Gen 3 cache is 6 to 31 times smaller at 8 to 16 layer steps. The transformer needs 126 layers to hold its parameters; the Gen 3 model does not need more layer steps to hold more.
- **Against grouped-query attention** it is about the same, from half to two and a half times.
- **Against latent attention** it is 4 to 18 times larger.
- **The values are what costs.** The keys are already narrow (240 numbers per token and layer step against the state's $d$). The state is cached at full width. Grouped-query and latent attention owe their small caches to compressing exactly this part.
- **The cache grows with the layer steps.** Whether 8 to 16 layer steps would still suffice at that scale is unknown. The figures are as uncertain as that.

## 7. Four ways to bound the cache

### 7.1 A window

**Why it can work.** The distance term bounds every weight, whatever the content term does: $w_j(t, s) \le e^{S_j} \alpha_j^{t-s}$, where $S_j$ bounds the content spread. Beyond the reach $R_j(p)$ the total weight is below $2^{-p}$ ([Upper_Bounds_for_History_Reads.md](../expressivity/Upper_Bounds_for_History_Reads.md), §5.3). A cache that keeps only the last $R = \max_j R_j(24)$ positions of each layer step is therefore exact to float32 precision. A transformer with learned absolute positions, such as GPT-2, has no such bound: a window there changes the model unless it was trained with one.

**Measured.** The longest channel reaches about 10,400 positions per layer step in SR2-NP-L8 (0.53B tokens) and 16,500 in SR2-NP-L8-2B (2.13B tokens), computed from the largest content spread seen on eight validation windows, which is a lower estimate of $S_j$ (§6 of that note). The longest decay grows with training: 0.9957 at 0.53B tokens, 0.9973 at 2.13B, 0.998 at step 109,300 of the 4B run. So the reach lengthens with training. At 128k tokens a window of 16,500 positions would make the cache eight times smaller: 4.4 GB for the add-wells model at 8 layer steps.

**Shorter windows trade accuracy for memory.** The windowed reads of the v0-class test keep the content term for the last $W$ positions and the distance term everywhere. Their state is the last $W$ keys and states of each layer step plus a running average per channel ([The_v0_Class_Test.md](../expressivity/The_v0_Class_Test.md), §3). At positions 256–511, windows of 64, 128 and 256 cost 0.166, 0.082 and 0.028 nats per token on SR2-NP-L8, and 0.174, 0.098 and 0.037 on SR2-NP-L8-2B (§7.2 there). Each doubling removes a half to two-thirds of what remains.

**Limit.** The models were trained on 512 tokens. A reach of 10,000 positions says what a layer step can read, not that the model reads it usefully. Its behaviour past its training length is untested.

### 7.2 A value projection

The channels could average a projection $P h_s$ of width $d_v \ll d$ instead of the state. The cache per token and layer step would be $H d_k + d_v$; with $d_v = 512$ at $d = 16{,}384$ it would fall 22 times, to 752 numbers per layer step, near DeepSeek-V3's 576 per layer. This is the step latent attention takes. It changes what the well bank reads, so it needs a model trained with it. Untested; nothing in the code supports it.

### 7.3 Fewer channel reads

The cache counts the layer steps at which the channels read the earlier tokens, not the integration steps. The code can already split a layer step into several sub-steps that reuse the channels read at the first (`substeps_per_layer`, `model_parf_multixi.py`). A model trained with $L_r$ reads and several sub-steps per read would keep $L_r (H d_k + d)$ numbers per token. Every trained model reads at every layer step. The depth ladder shows that depth pays: SR2-NP settles at 58.51 with two layer steps and SR2-NP-L8 at 49.27 with eight, over the same integration time. But four times the layer steps were also four times the reads, so it does not separate the two. Untested.

### 7.4 No cache at all

- **Without the content term** the channels are moving averages, a fixed state of $H (d + 1)$ numbers per layer step. Removing the term from trained models costs 1.1 to 1.4 nats per token on SR2-NP-L8 and 3.9 to 4.4 on SR2-NP-L8-2B (the v0 twin, [The_v0_Class_Test.md](../expressivity/The_v0_Class_Test.md), §7.2). This measures how much the trained models rely on the term, not what a model trained without it would lose. Added to an early checkpoint, the term was worth 2.1%. A retrain of SR2-NP-L8 without it is listed in [Conservative_Parity_at_2B_Plan.md](../depth_ladder/Conservative_Parity_at_2B_Plan.md) and not set up.
- **A content-gated recurrence.** A mixture of $M$ components whose weights and means are content-gated exponential averages of the earlier states is a linear recurrence. It keeps a dependence on content with a fixed state ([Mean_Field_PARFLM_Programme.md](../Mean_Field_PARFLM_Programme.md), §1.1). Untested for the channels.
- **The pair force has a trained fixed-state form.** The mixture pair force of SR2-mix settles at 58.08, against 58.32 for SR2 with the routed force and 58.51 for SR2-NP without one, one seed each, at two layers ([The_Mixture_Pair_Force_Arm.md](../mean_field/The_Mixture_Pair_Force_Arm.md)). A model that keeps a pair force does not need the force's 416 numbers per token and layer step.

## 8. What this note does not claim

- No cache has been measured at scale, and no Gen 3 model larger than 76.6M parameters has been trained. Whether the family scales by widening one shared bank or by adding wells is a design question this note does not answer.
- The comparison with DeepSeek-V3 sets a dense design against a mixture of experts. It shows the best published compression of the cache, not a model of equal cost.
- Transformers can be trained with sliding windows too. What the Gen 3 channels add is a bound that holds in a model trained without one, set by their own decay.
- Decoding speed is a separate matter ([Stage2b_Decode_Step_Levers.md](Stage2b_Decode_Step_Levers.md)).

## 9. Files

- Channels: `notebooks/conservative_arch/multixi/model_multixi.py` (`MultiChannelXi`: `W_q`, `W_k`, the content route in `forward`).
- Layer step, the channels' per-step call, the sub-step reuse, the pair forces (`_pair_force_analytic`, `_MixField`): `notebooks/conservative_arch/parf/model_parf_multixi.py`.
- Well bank: `notebooks/conservative_arch/parf/model_aniso_gaussian_vtheta.py` (`JointContextAnisotropicGaussianVTheta`).
- PARF and Fock: `notebooks/conservative_arch/parf/model_parf_sparse.py`, `model_fock_parf_v2.py`.
- Reach: `notebooks/conservative_arch/scaleup/debug/reach_probe.py`; outputs in `notebooks/conservative_arch/scaleup/results/v0_class/reach_*.txt`.
- Related notes: [CPU_Inference_Benchmark.md](../depth_ladder/CPU_Inference_Benchmark.md) (the code audit and the measured cost at two layers), [Incremental_Decoder.md](Incremental_Decoder.md), [Stage2_Decoding.md](Stage2_Decoding.md).
