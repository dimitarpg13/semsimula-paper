# Productionizing Fock-PARFLM: Where the Inference Cost Is, and How to Remove It

**Status:** analysis complete, measured. **Update 2026-10-18:** the analytic V_phi gradient (§8a.4, step 1) is implemented and verified; §10 adds the training-speed levers for the 2B-token runs, ordered by priority.
**Successor (2026-11-17):** for the Gen 3 conservative core, the plan is [Conservative_Core_Productization_Plan.md](Conservative_Core_Productization_Plan.md); its §3 says which levers of this note carry over.
**Date:** 2026-09-18.
**Scope:** the joint `V_theta` + QK-norm arm at `d=384`, `L=8`, as configured in
[`colab_fock_cfc_baoab_joint_vtheta_qknorm_openwebtext_d384.ipynb`](../../notebooks/conservative_arch/scaleup/colab_fock_cfc_baoab_joint_vtheta_qknorm_openwebtext_d384.ipynb).

---

## 0. Executive summary

A matched-width GPT-2 costs **36.6 MMAC per generated token**. Fock-PARFLM
costs **323.6 MMAC** — a factor of **8.84**. But the cost is not spread across
the architecture's interesting mechanisms. It is concentrated almost entirely
in one place:

| Component | MMAC/token | Share |
| --------- | ---------: | ----: |
| `V_theta` | 283.435 | **87.60%** |
| `lm_head` | 19.299 | 5.96% |
| `V_phi` (top-k pair potential) | 12.452 | 3.85% |
| `xi` channels (as implemented) | 7.864 | 2.43% |
| `ScoreHead` (routing) | 0.524 | 0.16% |
| **Fock total** | **323.574** | |
| **GPT-2 total** | **36.600** | |

![Per-token inference cost breakdown](../figures/fock_inference/cost_breakdown.png)

And within `V_theta`, the split is more extreme still. `V_theta` is a
*hypernetwork*: each token, at each layer, it **generates** a bank of 8
anisotropic Gaussian wells from its context, then evaluates a force against
them. Separating those two phases:

| `V_theta` phase | MMAC/token/layer | Share |
| --------------- | ---------------: | ----: |
| **generate** the well bank | 35.4048 | 99.93% |
| **use** the well bank (the actual force) | 0.0246 | 0.07% |

**The model spends 1441 MACs generating well parameters for every 1 MAC of
force it computes with them.** That single ratio is the whole optimization
story. Nothing else in this document matters as much.

The good news: parameter generation is a dense linear map, and dense linear
maps factorize. Three changes — none of which alters what the model can
express beyond introducing a bottleneck — take it from **8.84x to 2.24x**;
a fourth, which does change the hypothesis class, reaches **1.45x**.

---

## 1. Methodology

All FLOP counts in this document are **measured**, not derived by hand, using
`torch.utils.flop_counter.FlopCounterMode` against the real modules imported
from the repository. Hand derivations are given alongside and agree to the
digit; where they disagreed, the measurement won and the derivation was
corrected.

One MAC is one multiply-accumulate. `FlopCounterMode` reports FLOPs and counts
one MAC as 2 FLOPs, so every figure below is `flops / 2 / n_tokens`.

**What is counted:** all matmul and einsum work in the forward pass.

**What is not counted:** elementwise operations (GELU, softmax, exponentials,
LayerNorm) and memory traffic. This matters in exactly one place — the
`ScoreHead`, whose FLOP cost is negligible but whose *memory* cost is not.
Section 5.5 treats it separately for that reason.

**Configuration under test**, read from the notebook rather than assumed:

| Symbol | Meaning | Value |
| ------ | ------- | ----: |
| `d` | model width | 384 |
| `L` | layers, i.e. integration steps | 8 |
| `n_c` | `xi` channels, also `V_theta` contexts | 5 |
| `K` | Gaussian wells per bank | 8 |
| `r` | anisotropic low-rank width | 4 |
| `k` | top-k routing fan-in | 16 |
| `H_s` | `ScoreHead` hidden width | 32 |
| `n_phi` | `V_phi` heads | 4 |
| `V` | vocabulary | 50257 |
| `T` | context length | 512 |

Coupling is `joint`, so the `V_theta` bank sees the **concatenated** channels,
giving an input width of

$$\xi_{\dim} = n_c \cdot d = 5 \cdot 384 = 1920 .$$

---

## 2. The cost model, term by term

### 2.1 Reference: the GPT-2 decoder block

A pre-LN block with $d_F = 4d$ costs, per token:

$$F_{\mathrm{blk}} = \underbrace{3d^2}_{\text{QKV}} + \underbrace{d^2}_{\text{out}} + \underbrace{8d^2}_{\text{FFN}} + \underbrace{2Td}_{\text{attention}} = 12d^2 + 2Td .$$

At $d = 384$ and $T = 512$ this is $1769472 + 393216 = 2162688$ MAC, and over
$L = 8$ layers, $17.302$ MMAC. The output projection adds $Vd = 19298688$, so

$$F_{\mathrm{gpt2}} = L(12d^2 + 2Td) + Vd = 36.600 \text{ MMAC/token} .$$

Measurement agrees to five significant figures. Note that the `lm_head` alone
is **larger than the entire 8-layer body** at this width — a fact that
compresses every architectural ratio in this document, and one worth keeping
in mind before reading too much into any of them.

### 2.2 The `xi` channels

Mathematically each channel is a normalized causal EMA,

$$\xi^{(j)}_t = \frac{1}{Z_t}\sum_{s \le t} \alpha_j^{t-s} h_s, \qquad Z_t = \sum_{i=0}^{t}\alpha_j^{i} = \frac{1 - \alpha_j^{t+1}}{1 - \alpha_j} .$$

This is a first-order linear recurrence and costs $O(d)$ per token. The
implementation in `model_multixi.py` does not exploit that. It builds the dense
$(T, T)$ weight matrix explicitly and multiplies:

```python
def forward(self, h):                       # h: (B, T, d) -> (B, T, K, d)
    B, T, d = h.shape
    xis = []
    for k in range(self.K):
        W_k = causal_ema_weights(T, self.alpha[k], h.dtype, h.device)  # (T, T)
        xi_k = W_k.unsqueeze(0) @ h                                    # (B, T, d)
        xis.append(xi_k)
    return torch.stack(xis, dim=2)
```

Cost per token per layer:

$$F_{\xi}^{\mathrm{dense}} = n_c T d = 983040, \qquad F_{\xi}^{\mathrm{rec}} = n_c d = 1920 .$$

A factor of $T = 512$, for identical values. Verified exact to `4.9e-15` in
float64 against the dense form, and the single-step decode update verified to
`4.4e-16` against ground truth.

### 2.3 `V_theta`: the dominant term

This is the whole ballgame. `AnisotropicDepthConditionedGaussianVTheta` parses
the context into well parameters through four linear projections:

```python
def _components(self, xi):
    lead = xi.shape[:-1]
    mu = self.mu_proj(xi).view(*lead, self.K, self.d)
    a  = (F.softplus(self.a_proj(xi)) + 1e-4).view(*lead, self.K, self.d)
    w  = F.softmax(self.w_proj(xi), dim=-1) * self.w_scale
    B  = self.B_proj(xi).view(*lead, self.K, self.d, self.rank)
    B  = self._bound_lowrank(B)
    return mu, a, w, B
```

Write $W_\mu$, $W_a$, $W_w$ and $W_B$ for those four maps. The
per-token-per-layer generation cost is

$$F_{\mathrm{gen}} = \underbrace{\xi_{\dim} K d}_{W_\mu} + \underbrace{\xi_{\dim} K d}_{W_a} + \underbrace{\xi_{\dim} K}_{W_w} + \underbrace{\xi_{\dim} K d r}_{W_B}$$

$$F_{\mathrm{gen}} = \xi_{\dim} K d \left( 2 + r + \tfrac{1}{d} \right) = 1920 \cdot 8 \cdot 384 \cdot 6.0026 = 35404800 .$$

Numerically:

| projection | shape | MAC/token/layer | share |
| ---------- | ----- | --------------: | ----: |
| `W_B` | 1920 → 12288 | **23592960** | **66.6%** |
| `W_mu` | 1920 → 3072 | 5898240 | 16.7% |
| `W_a` | 1920 → 3072 | 5898240 | 16.7% |
| `W_w` | 1920 → 8 | 15360 | 0.04% |
| total | | 35404800 | |

Now the force. Given the generated components, `analytical_grad` computes

$$f_t = -\nabla_h V_\theta = \sum_{k=1}^{K} g_k \left( a_k \odot \delta_k + B_k B_k^{\top} \delta_k \right), \qquad \delta_k = h_t - \mu_k,$$

where the per-well gate is

$$g_k = w_k \exp\left(-\tfrac{1}{2}\left(\delta_k^{\top} a_k \delta_k + \lVert B_k^{\top}\delta_k \rVert^2\right)\right).$$

The only matmul work is the two einsums forming $B_k^{\top}\delta_k$ and then
the product of $B_k$ with that vector:

$$F_{\mathrm{use}} = 2 K d r = 2 \cdot 8 \cdot 384 \cdot 4 = 24576 .$$

Measured: `0.0246` MMAC. Exact agreement.

$$\boxed{\ \frac{F_{\mathrm{gen}}}{F_{\mathrm{use}}} = \frac{35404800}{24576} = 1441 \ }$$

![Generate versus use](../figures/fock_inference/generate_vs_use.png)

The model manufactures $K(2d + dr) = 8 \cdot (768 + 1536) = 18432$ fresh
numbers per token per layer, and then performs 24576 MACs with them. Put
differently: **the generated well bank is 18432 numbers wide, while the state
it acts on is 384 numbers wide.** The bank is 48 times larger than the vector
it is built to push around.

This also explains a parameter-count anomaly noted earlier in the programme:
`V_theta` holds **35438600 parameters, which is 93.9% of Fock's 37.76M
non-embedding parameters.** The architecture is, by parameter mass, almost
entirely a well-parameter generator.

### 2.4 `ScoreHead`: cheap in FLOPs, expensive in memory

```python
def forward(self, h_q, h_s):                       # -> (B, T, T)
    proj_t = self.w_q(h_q) + self.w_d(h_q) + self.b1
    proj_u = self.w_s(h_s) - self.w_d(h_s)
    hidden = proj_t.unsqueeze(2) + proj_u.unsqueeze(1)   # (B, T, T, H)
    return self.w2(F.gelu(hidden)).squeeze(-1)
```

Four projections of width $H_s$ (note `w_d` is applied to **both** sides), plus
the readout over pairs:

$$F_{\mathrm{score}} = \underbrace{4 d H_s}_{\text{projections}} + \underbrace{T H_s}_{\text{readout}} = 49152 + 16384 = 65536 .$$

That is 0.52 MMAC over all 8 layers — **0.16% of the model**. In FLOPs the
routing is free.

The memory is not. The intermediate `hidden` is a real materialized tensor of
shape $(B, T, T, H_s)$:

$$M_{\mathrm{score}} = 4 B T^2 H_s \text{ bytes} = 537 \text{ MiB at } B=16, T=512 ,$$

per layer, per forward, growing as $T^2$. GPT-2's comparable quantity is
$(B, n_h, T, T)$ and **flash SDPA never materializes it at all**.

![ScoreHead memory scaling](../figures/fock_inference/scorehead_memory.png)

### 2.5 `V_phi` and the output head

`MultiHeadVPhi.forward_gathered` over $k = 16$ gathered sources with
$n_\phi = 4$ heads measures **1.5565 MMAC/token/layer**, so 12.45 over the
stack — 3.85% of the model. The output projection is $Vd = 19.299$ MMAC,
identical to GPT-2's.

Both are minor. This corrects an earlier hypothesis in this programme that
`V_phi` width was the leading optimization target; it is not, by a factor
of 23.

---

## 3. Where the cost goes

```mermaid
flowchart LR
  TOK["token h&#95;t at layer l"]
  XI["xi channels<br>n&#95;c EMAs<br>0.98 MMAC dense<br>0.002 MMAC as recurrence"]
  GEN["V&#95;theta GENERATE<br>four dense projections<br>35.40 MMAC"]
  WB["W&#95;B  1920 to 12288<br>23.59 MMAC<br>66.6 percent of V&#95;theta"]
  WMA["W&#95;mu plus W&#95;a<br>11.80 MMAC"]
  USE["V&#95;theta USE<br>two einsums<br>0.025 MMAC"]
  SH["ScoreHead<br>0.07 MMAC<br>but B T T H memory"]
  VP["V&#95;phi on top k pairs<br>1.56 MMAC"]
  OUT["force f&#95;t and integrator step"]

  TOK --> XI
  XI --> GEN
  GEN --> WB
  GEN --> WMA
  WB --> USE
  WMA --> USE
  TOK --> SH
  SH --> VP
  USE --> OUT
  VP --> OUT
```

The single fat edge is `xi` into `GEN`: a 1920-dimensional context is expanded
into 18432 well parameters, and 66.6% of that expansion is $W_B$ alone.

---

## 4. Two cost regimes: prefill and decode

These behave very differently and must be optimized separately.

```mermaid
flowchart TB
  P1["V&#95;theta  L times T times 35.40 MMAC<br>linear in T, dominant"]
  P2["ScoreHead  materialises B T T H<br>quadratic in T, memory bound"]
  P3["xi dense  L times T times T times n&#95;c times d<br>quadratic in T"]
  D1["V&#95;theta  L times 35.40 MMAC<br>constant in T, dominant"]
  D2["ScoreHead row  L times T times H&#95;s<br>linear in T, tiny"]
  D3["xi recurrence  L times n&#95;c times d<br>constant in T"]

  subgraph PF [Prefill or scoring, one forward over T tokens]
    P1
    P2
    P3
  end
  subgraph DC [Decode, one new token at context T]
    D1
    D2
    D3
  end
  PF --> DC
```

**Prefill** is what `val_ppl` evaluation and any batch-scoring workload do. It
is dominated by `V_theta` in compute and by `ScoreHead` in memory.

**Decode** is what a deployed model does. Here the picture is better than it
first looks, and one earlier claim in this programme was wrong and is corrected
here: the `ScoreHead` **does** admit an incremental form. Because

$$\mathrm{hidden}[t,s] = \mathrm{proj}_t[t] + \mathrm{proj}_u[s]$$

and $\mathrm{proj}_u[s]$ depends only on the source token, it can be cached.
A new token needs one row, at $O(T H_s)$ work against a cache of $H_s = 32$
floats per token per layer. What the GELU between the two indices blocks is
collapsing the sum over $s$ into a *fixed-size* recurrent state — but top-k
ranking needs per-source scores anyway, so that was never available.

The resulting runtime state compares favourably with attention:

| per token per layer | GPT-2 | Fock |
| ------------------- | ----: | ---: |
| routing work at context `T` | `2Td = 768T` | `T H_s = 32T` |
| cache | K and V, 768 floats | `proj_u` 32 + `h` 384 = 416 floats |

Fock's routing is ≈24x cheaper per decode token than attention, on a cache
about half the size. **The paper's claim of $O(1)$ runtime state does not hold
for the deployed sparse form — it is $O(T)$ — but the honest correction is
"$O(T)$ at roughly half a KV cache", which remains a selling point.**

So decode cost is set by `V_theta`, which is constant in $T$ and enormous in
constant. Everything below targets that constant.

---

## 5. The optimization levers

### 5.1 Lever A — factorize $W_B$ through a bottleneck

$W_B$ maps $\mathbb{R}^{1920} \to \mathbb{R}^{12288}$ densely: 23.59 MMAC and
23.6M parameters. Replace it with $W_B \approx U V^{\top}$ of inner width $b$:

$$F_A(b) = b\left(\xi_{\dim} + K d r\right) = b \cdot 14208 .$$

Break-even against the dense map is at

$$b^{\ast} = \frac{\xi_{\dim} \cdot K d r}{\xi_{\dim} + K d r} = \frac{1920 \cdot 12288}{14208} = 1660 ,$$

so **any** $b \lt 1660$ is a strict win. The dense map has rank at most
$\min(1920, 12288) = 1920$ to begin with, so $b = 1920$ is already lossless;
every reduction below that is a genuine capacity constraint, but a mild one.

![B_proj factorisation](../figures/fock_inference/bproj_factorisation.png)

| `b` | MMAC/token/layer | vs dense | saving over 8 layers |
| --: | ---------------: | -------: | -------------------: |
| 128 | 1.82 | 13.0x | 174.2 MMAC |
| 256 | 3.64 | 6.5x | **159.6 MMAC** |
| 512 | 7.27 | 3.2x | 130.5 MMAC |
| 1024 | 14.55 | 1.6x | 72.3 MMAC |

At $b = 256$ this **single change removes 49% of the model's inference cost**. Measured in §6.1: at $b = 256$ it also costs **+32.34 PPL** without retraining. The saving is real; the "mild" capacity constraint asserted above is not.

### 5.2 Lever B — factorize $W_\mu$ and $W_a$

Identical treatment, $\mathbb{R}^{1920} \to \mathbb{R}^{3072}$ each:

$$F_B(b) = 2b\left(\xi_{\dim} + K d\right) = 2b \cdot 4992, \qquad b^{\ast} = 1181 .$$

At $b = 256$: 2.56 MMAC against 11.80, saving 73.9 MMAC over the stack — a
further 23%. But $W_\mu$ is the map §6.1 finds **cannot** be factorised
faithfully at all: it needs rank 1483 to retain 99% of its energy and
breaks even at 1181, so every faithful factorisation of it is an
expansion. $W_a$ is the opposite case and the cheapest win in the
document.

### 5.3 Lever C — make $B$ context-independent or well-shared

Two stronger variants, which do change the hypothesis class:

1. **Static $B$.** Learn $B_k$ per well per layer as a plain parameter instead
   of generating it from $\xi$. Generation cost falls to zero: **saves the full
   188.7 MMAC, 58.3% of the model.** The wells keep context-dependent
   *location* ($\mu$) and *scale* ($a$); only the anisotropic *orientation*
   becomes fixed.
2. **Shared $B$ across wells.** Emit one $d \times r$ factor instead of $K$,
   reducing the output width from 12288 to 1536, an 8x cut.

These are the highest-yield changes available and also the only ones in this
section that require a quality ablation before adoption.

### 5.4 Lever D — `xi` as the recurrence

Exact, verified, no hypothesis change. Saves 7.85 MMAC/token (2.4%) in compute,
which is modest — but it also removes a $(T,T)$ materialization per channel per
layer and turns the decode-time `xi` update from $O(Td)$ into $O(d)$. Do it
regardless of the FLOP number; it is a prerequisite for a real decode path.

For the chunked-parallel form needed at training time, note the recurrence is
scan-associative. With

$$u_t = \alpha u_{t-1} + h_t,$$

two successive steps compose as

$$(\alpha_2\alpha_1, \ \alpha_2 h_1 + h_2),$$

so a Blelloch scan gives $O(Td)$ work at matmul throughput.

### 5.5 Lever E — fuse the `ScoreHead`, cache `proj_u`

Zero FLOP change, zero quality risk, two distinct wins:

1. **Tile the pairwise MLP** over blocks of $s$ so $(B,T,T,H_s)$ is never
   materialized — the same transformation flash attention applies to the
   $(T,T)$ score matrix. Removes the 537 MiB-per-layer prefill wall.
2. **Cache `proj_u`** at decode. Without it there is no incremental path at
   all, and the model cannot generate a sequence in better than $O(T^3)$.

### 5.6 Levers deliberately rejected

| Candidate | Why not |
| --------- | ------- |
| Reduce `r` from 4 | Participation ratio measured at **3.68 against rank 4** — the anisotropy is nearly fully used. This is the one dimension already correctly sized. |
| Shrink `V_phi` (heads, hidden, `k`) | Only 3.85% of cost. Even eliminating it entirely leaves 8.5x. Previously hypothesised as the main lever; the measurement refutes that. |
| Reduce `L` from 8 | Linear saving but directly trades model capacity, and `L=16` was already tested without benefit. Use only after Levers A-E are exhausted. |
| Tie embeddings | Saves 19.3M parameters of memory but no inference FLOPs — the output projection is still required. |
| Reduce `K` from 8 wells | Saves proportionally, but `K=8` joint already beat `K=40` additive on quality; do not disturb without cause. |

---

## 6. Roadmap

![Optimization waterfall](../figures/fock_inference/waterfall.png)

```mermaid
flowchart TB
  P0["Phase 0 verify<br>run bench&#95;inference.py<br>confirm the profile on real hardware"]
  P1["Phase 1 free wins<br>xi recurrence plus ScoreHead tiling plus proj&#95;u cache<br>no quality risk"]
  P2["Phase 2 factorise<br>W&#95;B and W&#95;mu and W&#95;a at b equal 256<br>retrain, ablate quality"]
  P3["Phase 3 structural<br>static or shared B<br>needs a full ablation"]
  P4["Phase 4 decode path<br>generate loop with caches<br>first quotable inference numbers"]

  P0 --> P1
  P1 --> P2
  P2 --> P3
  P1 --> P4
  P3 --> P4
```

| Phase | Change | Fock MMAC/token | vs GPT-2 | Quality risk |
| ----- | ------ | --------------: | -------: | ------------ |
| today | | 323.57 | 8.84x | |
| 1 | `xi` recurrence | 315.73 | 8.63x | none, exact |
| 2 | + `W_B`, `W_mu`, `W_a` at `b = 256` | **82.16** | **2.24x** | **measured +32.34 PPL, §6.1** |
| 2' | same at `b = 128` | 57.38 | 1.57x | **measured +90.78 PPL, §6.1** |
| 3 | + static `B` | **53.06** | **1.45x** | real, needs ablation |

The Phase 2 number is the one to aim at first. It requires no change to the
model's functional form beyond constraining four matrices to be low-rank, and
it recovers **75% of the gap to GPT-2**.

That paragraph was written before the premise was tested. §6.1 tests it.
The quality column above is what changed.

---

### 6.1 Measured (2026-09-19): the factorisation premise does not hold

Phase 2 rests on one unstated assumption — that the three generator maps are
**effectively low-rank**, so a bottleneck of width $b \ll 1920$ discards
directions the model was not using. `semsimula_diag.probes.generator_rank`
tests that assumption directly against the deployed $d = 384$ step-28,500
checkpoint, by truncating the trained weights in place and re-evaluating.
No retraining.

![Generator truncation](../figures/fock_inference/generator_truncation.png)

#### The spectrum

Against a maximum possible rank of $\xi_{\dim} = 1920$:

| map | shape | PR | r@0.9 | r@0.99 | break-even mn/(m+n) |
| --- | --- | ---: | ---: | ---: | ---: |
| `W_B` | (12288, 1920) | 421.9 | 707 | 1506 | 1661 |
| `W_mu` | (3072, 1920) | 92.0 | 668 | 1483 | 1182 |
| `W_a` | (3072, 1920) | 5.7 | 242 | 773 | 1182 |

The break-even rank is where $UV^{\top}$ costs exactly what the dense map
costs, $r^{\ast} = mn/(m+n)$. Above it, factorising makes the model
**larger**. $W_\mu$ needs rank 1483 for 99% of its energy and breaks even at
1182: there is no factorisation of $W_\mu$ that is both faithful and a
saving. $W_B$ clears its break-even by 9%, which is a saving in name only.

The one genuine concentration is $W_a$, at a participation ratio of **5.7**.
The anisotropy amplitudes ride on roughly six effective directions out of
1920 — and $W_a$ is zero-initialised, so those are six directions it grew.

#### The sweep

Uniform rank across all three maps, 12 fixed batches of 4 × 512 = 24,576
tokens. The batches are **the same for every row**, so the comparison is
paired and the deltas carry no sampling noise; only the absolute baseline
carries sample error, which is why it reads 84.96 against the checkpoint's
recorded 84.31 on the full eval set.

| rank | factorised params | of full | val loss | ppl | delta ppl |
| ---: | ---: | ---: | ---: | ---: | ---: |
| — | 35,389,440 | 100.0% | 4.4422 | 84.96 | — |
| 1024 | 24,772,608 | 70.0% | 4.4455 | 85.25 | +0.29 |
| 512 | 12,386,304 | 35.0% | 4.5070 | 90.65 | +5.69 |
| 256 | 6,193,152 | 17.5% | 4.7648 | 117.30 | +32.34 |
| 128 | 3,096,576 | 8.8% | 5.1690 | 175.74 | +90.78 |
| 64 | 1,548,288 | 4.4% | 5.4803 | 239.92 | +154.96 |
| 32 | 774,144 | 2.2% | 5.9032 | 366.21 | +281.26 |

The knee sits between rank 1024 and 512, exactly where the spectrum said it
would. Phase 2's $b = 256$ target is well past it.

#### What this corrects in this document

§2.3 measures a generate-to-use ratio of **1441:1** and this document has
been reading that as slack. It is not. Truncate the generator and the loss
moves immediately and monotonically: those parameters carry information. The
inefficiency is at the **interface** between a high-rank generator and a
rank-4 consumer, not in the generator's own weights — and an interface is a
much harder thing to fix than a bottleneck would have been.

#### The parameter-matched GPT-2 point, for free

A matched-parameter comparison usually costs a training run. The sweep hands
one over as a by-product, since truncation moves Fock down the parameter axis
without retraining:

| rank | non-emb params | vs GPT-2's 14.17M | ppl | inference cost | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| full | 37.69M | 2.66x | 84.96 | 1.000 | 1.00x |
| 1024 | 27.07M | 1.91x | 85.25 | 0.737 | 1.36x |
| **512** | **14.69M** | **1.04x** | **90.65** | 0.431 | 2.32x |
| 256 | 8.49M | 0.60x | 117.30 | 0.277 | 3.61x |

Rank 512 puts Fock within 4% of GPT-2's non-embedding parameter count. On the
settled scale that is roughly $81.58 \times 1.067 \approx 87$ PPL against
GPT-2's 54.67 — a **1.59x gap, wider than the 1.49x at full size**.

So Fock does not lose to GPT-2 by carrying dead weight. It loses at full
size and loses by more at matched size. For the elimination argument in §7
this is a strengthening result, not a weakening one: the architecture is not
wasteful, it is that conservative dynamics buys less per parameter than
attention does.

#### What survives

**Rank 1024 is a real, free win.** 30% of the generator removed, 1.36x faster
inference, +0.3% PPL, no retraining. Worth quoting in the paper's efficiency
section as-is.

**The uniform rank was leaving savings on the table**, and a per-map
allocation collects them. $W_a$ reaches 90% of its energy by rank 242 while
$W_B$ needs 707, so a uniform sweep is already gutting $W_B$ at ranks where
$W_a$ is nearly intact — the damage at rank 256 is not coming from $W_a$ at
all. Measured on the same 12 fixed batches, so directly comparable to the
table above:

![Allocation frontier](../figures/fock_inference/generator_frontier.png)

| allocation | generator | of gen | ppl | delta ppl | non-emb | inference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform r = 1024 | 24.77M | 70.0% | 85.25 | +0.29 | 27.07M | 1.36x |
| **mixed `B`/`mu` 1024, `a` 256** | **20.94M** | **59.2%** | 85.25 | **+0.30** | 23.24M | **1.56x** |
| mixed `B`/`mu` 1024, `a` 64 | 19.98M | 56.5% | 85.33 | +0.37 | 22.28M | 1.62x |
| 99% energy, capped | 31.15M | 88.0% | 85.01 | +0.05 | 33.45M | 1.12x |

**3.83M fewer parameters for +0.01 PPL.** Whole-model inference improves
1.36x to 1.56x at no measurable quality cost beyond what uniform-1024
already paid. This is the best free operating point in the document.

**But the knee does not move.** $W_a$ is 5.9M of 35.4M and its rank barely
registers — 256 to 64 costs +0.07 — so the uniform sweep's numbers were
always essentially $W_B$ and $W_\mu$'s numbers. The mixed allocation
recovers $W_a$'s over-provisioning; it does not shift the quality/rank
frontier, and §6.1's conclusion is unchanged. Pushing $W_a$ below 64 is
near-exhausted: rank 8 would save 1.24M more, because PR 5.7 means the map
was nearly rank-6 all along and its parameters are simply few.

#### Energy retention is the wrong objective

The `99% energy, capped` row is the most instructive result here. It is
**not** dominated — no measured point has both fewer parameters and a
smaller loss — so it is Pareto-optimal and should not be described
otherwise. What it is, is a **bad buy**: 10.2M parameters for 0.25 PPL,
about 41M per PPL, against a mixed-to-uniform step that moves 3.83M for
0.01.

SVD energy optimises **Frobenius fidelity**, and fidelity is not what is
being purchased. `cap_at_break_even=True` stops such an allocation asking
for an outright *expansion* — $W_\mu$ was clamped from 1483 to 1181 — but
nothing stops it overspending, and at 88% of the generator it very nearly
does not factorise at all. Treat `allocation_from_energy` as a diagnostic
that reports what fidelity *would* cost, not as a recommended allocation.

`generator_rank.per_map_truncation` evaluates allocations directly, which is
what the frontier above was measured with.

#### The honest limit

SVD truncation is optimal in Frobenius norm, not for the task, and nothing
was retrained. Every number above is therefore a **lower bound** on what a
trained rank-$b$ factorisation could reach — a trained $b = 512$ might
recover much of the 5.69. Survival is the strong direction of this test;
collapse is the weak one. What the sweep rules out is the *free* version of
Phase 2, not Phase 2 with a training budget attached.

---

## 7. The bottleneck diagnosis: why this capacity does not convert into quality

A matched GPT-2 baseline at the same tokens, same val set and same endpoint
crossed this arm's fully-decayed PPL at **47% of the token budget**, using
**2.28x fewer parameters**. The cost analysis above explains why, and the
explanation is not about cost at all.

### 7.1 The information path

```mermaid
flowchart LR
  H["all history h&#95;s"]
  XI["xi&#95;t   five fixed decay EMAs<br>weight depends on distance t minus s<br>NEVER on content"]
  GEN["35.4M parameter generator<br>93.9 percent of all non embedding params"]
  W["eight Gaussian wells<br>mu and a and B"]
  F["force on h&#95;t"]

  H --> XI
  XI --> GEN
  GEN --> W
  W --> F
```

The first arrow is the constriction. An EMA weights token $s$ by
$\alpha^{t-s}$ — **purely by distance, never by content**. What $h_s$
contains, and what $h_t$ is looking for, are both irrelevant to the weighting.
Attention's $q_t^{\top} k_s$ is content-addressed; this is a fixed five-tap
filter bank.

That compression is irreversible. **The 35.4M-parameter generator sits
downstream of it** and can only reshape what survived. This is the most likely
reason 2.28x GPT-2's parameters do not buy quality: they are spent on the
wrong side of the bottleneck.

### 7.2 Every prior ablation is consistent with this

| Ablation | Result | Reading under this diagnosis |
| -------- | ------ | ---------------------------- |
| wells, K=40 additive vs K=8 joint | K=8 won | widening a downstream stage does not help |
| anisotropic rank `r=4` | participation ratio 3.68 of 4 | already fully used; correctly sized |
| depth, L=16 vs L=8 | not better, spikier | reprocessing impoverished context does not recover it |
| `V_phi` width | 3.85% of compute | the content-addressed path is 16 pairs against attention's 512 positions per head |

Four independent negative results, all pointing upstream.

### 7.3 The learned decays say it directly

Comparing initialization against the values at step 32,500, in horizons
$1/(1-\alpha)$:

| channel | init horizon | learned horizon | direction |
| ------: | -----------: | --------------: | --------- |
| 1 | 2.0 | 1.4 | contracted |
| 2 | 4.0 | 2.5 | contracted |
| 3 | 20.0 | 5.2 | contracted |
| 4 | 100.0 | 27.8 | contracted |
| 5 | 200.0 | 500.0 | **expanded 2.5x** |

Four channels pulled in toward fine local resolution while one pushed out to
500 tokens. The model is spreading its taps as far apart as it can in both
directions at once — the signature of a filter bank starved for resolution it
cannot buy, because it has only five fixed taps to allocate.

### 7.4 What this does not establish

It does not separate the context hypothesis from a second one: that a
second-order conservative flow is simply a weaker inductive bias for language
than a residual stream, independent of how context is pooled. The ablations
point upstream, but they do not distinguish these two.

### 7.5 Pre-registered predictions

1. **Phase 2 factorization at $b = 256$** cuts `V_theta` parameters ≈6.5x.
   **Prediction: PPL moves by less than 2.** If it holds, the parameters were
   not doing work and the bottleneck is upstream. If PPL degrades sharply,
   this diagnosis is wrong.
2. **`XI_CHANNELS` from 5 to 10.** **Prediction: gain under 2 PPL.** More
   fixed taps do not fix content-independence.
3. **Content-addressed pooling** — paper section `17f` family A (xi-routed
   attention, $O(T^2 d)$) or family C (RFF or Mercer kernel, $O(TMd)$ and
   factorizing by construction). **Prediction: gain of 10 PPL or more.**

Predictions 2 and 3 separate "too few taps" from "wrong kind of pooling".
Prediction 1 is the cheapest, is the sharpest discriminator, and is already
scheduled for cost reasons — which makes the cheapest optimization also the
best diagnostic available.

### 7.6 Resolution: two of the three predictions are refuted

**Prediction 1 — refuted (2026-09-19).** §6.1 truncates the generator at
rank 256 without retraining and PPL moves **+32.34**, against a predicted
"less than 2". §7.5 states the consequence itself: *"If PPL degrades
sharply, this diagnosis is wrong."* The parameters are doing work.

This is the weaker form of the test, not the stronger one — truncation is a
lower bound, and a *trained* $b = 256$ could still land under +2. But the
prediction was written against the cheap version, and the cheap version
failed by 16x.

**Prediction 3 — refuted (Alternative E).** Content-addressed $\xi$ pooling
gained **1.79 PPL** against a predicted 10 or more, landing inside the
pre-registered refutation band. See
[`Context_Mixing_Mechanisms_in_the_Conservative_Framework.md`](../Context_Mixing_Mechanisms_in_the_Conservative_Framework.md)
§8.

**Prediction 2 — not run.**

Predictions 1 and 3 were designed to fail in opposite directions: 1 says the
capacity is idle, 3 says the capacity is fine but fed badly. Both failed,
and they cannot both be wrong for the same reason. What survives is the
reading in §6.1 — the generator's parameters are used, the context feeding
them is adequate, and the loss is being paid somewhere neither prediction
was looking. §7's diagnosis as stated does not survive this pair.

---

## 8. What must be validated before any of this is believed

1. **Run [`bench_inference.py`](../../notebooks/conservative_arch/scaleup/debug/bench_inference.py).**
   Everything above is an analytic FLOP count. FLOPs are not wall-clock: the
   `ScoreHead` is the clearest case where a negligible FLOP count hides a
   severe memory-bandwidth cost, and there may be others. The benchmark's
   Part B2 hooks `V_theta`, `V_phi`, `score_head` and `xi_module` and times
   them with CUDA events on a real forward.
2. **Ablate the bottleneck width.** Levers A and B constrain rank. Train at
   $b \in \lbrace 128, 256, 512 \rbrace$ against the current 81.58 settled
   baseline and read the PPL cost.
3. **Ablate static $B$ separately.** This is the only change that alters what
   the model can represent. It is also the single largest saving, so it
   deserves its own experiment rather than being bundled.
4. **Re-derive the paper's cost claims.** Appendix `A2_inference_efficiency`
   is correct for the SPLM core but does not cover the PARF pair term, and
   section `17f`'s table lists the deployed baseline at $O(Tkd)$ compute
   and $O(Tk)$ memory, which accounts for the `V_phi` evaluation but not the
   `ScoreHead` that selects the pairs. Both need amending before review.

---

## 8a. Benchmark results (A100, 2026-09-19) — PARTIAL

Parts A, A2 and C ran in the GPT-2 session. **Part B did not**, so `V_theta`
— the 87.6% term this entire roadmap rests on — has **not** been measured on
hardware. Read §6 as provisional until it has.

### 8a.1 Confirmed

| claim | measured |
| ----- | -------- |
| `xi` recurrence beats the dense path at decode | **14x to 22x** across T = 128 to 2048, flat in T as predicted |
| `ScoreHead` materialises `(B,T,T,H)` and it grows as T squared | 8, 32, 128, 512 MiB at T = 128, 256, 512, 1024 — exactly 4x per doubling |
| the naive recurrence loop is launch-bound and loses on full sequences | 0.01x to 0.03x, scaling O(T^0.99) — one launch per token, as the script warned |

### 8a.2 Refuted — two of this document's claims

**Wall-clock does not follow the T-squared exponent.** Dense `xi` measured
**O(T^0.37)** and `ScoreHead` **O(T^0.98)**, against ~2 predicted for both.
The FLOP counts are not wrong — `ScoreHead`'s memory grows as T squared
exactly — but at these sizes both kernels are launch- and overhead-bound on
an A100, not compute-bound. The exponent only begins to appear at T = 2048.

**`ScoreHead` is far more expensive than its FLOP share implied.** §2.4 put
it at 0.16% of per-token compute. Measured at T = 512, B = 4, one layer costs
0.84 ms, so eight layers cost **6.7 ms — about 69% of a complete GPT-2
forward pass (9.78 ms)**, for a term this document called negligible. At
T = 1024 it is 21.1 ms against GPT-2's 19.3 ms: one Fock routing term exceeds
an entire GPT-2 forward.

**Consequence for §5: Lever E is under-prioritised.** It was filed as a
zero-quality-risk win worth only 0.16% of FLOPs. On wall-clock it is worth
far more, and it remains zero-risk. It should move ahead of Lever B.

### 8a.3 Part B, measured (A100 80GB, 2026-09-19) — and it is not 8.84x

Part B finally ran in a Fock session. Two findings, and the second is larger
than the first.

**The model cannot execute under `torch.no_grad()` at all.** The benchmark's
`no_grad` attempt failed with *"element 0 of tensors does not require grad"*
and fell back to `enable_grad`. The cause is structural: `_layer_forces`
obtains the V_phi force through `torch.autograd.grad(U_pair, h_in)`, so a
forward pass requires a live autograd graph even in eval. `V_theta` already
has an analytic gradient (`vtheta_analytic_force=True`); `V_phi` does not.

The consequences are not subtle. Peak memory is **32.8 GB at batch 1,
T=128**, rising to **49.7 GB at batch 4, T=1024** — for inference. And no
`no_grad` path means no straightforward TorchScript or ONNX export either.

**Measured forward cost, batch 1:**

| T | Fock | GPT-2 | ratio |
| ---: | ---: | ---: | ---: |
| 128 | 334.1 ms | 3.62 ms | 92.3x |
| 256 | 358.1 ms | 3.68 ms | 97.2x |
| 512 | 346.9 ms | 3.91 ms | 88.7x |
| 1024 | 373.4 ms | 4.16 ms | 89.9x |

**Roughly 90x, against the FLOP model's 8.84x.** The two numbers are both
real and they measure different things.

Fock's scaling exponent is **O(T^0.04)** — its forward time is essentially
*constant* from T=128 to T=1024. Arithmetic cannot behave that way. The time
is going to graph construction and kernel-launch overhead, not to the
multiplies the FLOP model counts. Batching confirms it: at batch 4 the ratio
falls to 55.7x at T=1024, because the fixed overhead amortises. The training
runs at effective batch 32, well beyond anything measured here, so the
overhead share in training is lower still.

So there are now two defensible numbers, and they answer different questions:

| claim | number |
| ----- | ------ |
| what this **architecture** costs, at matmul throughput | **8.84x** (§2) |
| what this **implementation** costs today, batch 1 | **≈90x**, an upper bound including graph construction |

### 8a.4 This reorders the roadmap

§6 targets the FLOP number: factorise `V_theta`'s projections, 8.84x to
2.24x. That work is still correct, but it optimises a term that is currently
**not** the bottleneck in wall-clock. Removing 49% of the MACs from a forward
whose time is 96% overhead buys almost nothing.

**The prior lever is an analytic V_phi gradient.** It would remove the
autograd dependency, permit `no_grad` inference, collapse the 33-50 GB peak,
and bring wall-clock toward the FLOP model's prediction — at which point
Phase 2's 49% actually materialises. It is not in §5's lever list at all,
because the FLOP model gave no reason to look for it.

Order of work, revised:

1. **Analytic V_phi gradient** — unblocks `no_grad`, fixes the memory, and
   is a precondition for any inference claim.
   *Done 2026-10-18 (§10.3): Cell 0 `VPHI_ANALYTIC_FORCE`; inference runs under `no_grad`. The GPU
   memory and time of the gain are still to be measured.*
2. **Lever E** (`ScoreHead` fusion) and **Lever D** (`xi` recurrence) — both
   already argued, both wall-clock rather than FLOP wins.
3. **Phase 2** factorisation — now known to cost quality (§6.1), so it is
   a *trained* ablation rather than a free win. Rank 1024 and the per-map
   allocation in §6.1 are the parts that remain free.

### 8a.5 What this does and does not say about the roadmap

FLOP counts mispredicted wall-clock for the two **memory-bound** terms. They
are most reliable exactly where arithmetic intensity is high, and `V_theta`
is four dense matmuls — 1920 by 12288 and three smaller — which is the
compute-bound regime where a FLOP model should hold.

That reasoning was sound as far as it went, and §8a.3 shows it was also
beside the point: the forward never reaches the compute-bound regime,
because it is dominated by graph construction the FLOP model does not
represent at all. The lesson is not that FLOP counts are unreliable for
`V_theta` — they are fine — but that a FLOP count cannot see a cost that is
not arithmetic.

### 8a.6 Stale output note

The Part D narrative printed in that run is the pre-`4e554b7` text and still
carries two retracted claims: that no per-source cache can reconstruct the
routing scores (`proj_u` caches fine, §4), and that the integrator is "8
substeps x 32 wells x rank-16" and sets the floor (ABOBA takes one force
evaluation per layer over 40 wells at rank 4, and `V_theta` sets the floor).
Measurements were unaffected. The cross-check against the real
`model_multixi.causal_ema_weights` also skipped, since that path is not on
`sys.path` in the GPT-2 notebook; the identity was verified locally instead.

---

## 10. Training speed for the 2B-token runs (2026-10-18)

This section is about **training** the current Gen 3 arms, not inference: the 2B-token runs (Epic 3) need
4× the steps of every earlier run, and speed now decides how many models can be taken there. The models
are the L = 2 ladder arms on the CfC/BAOAB low-rank integrator, not the L = 8 joint arm of §0–§8.

### 10.1 What a step costs today

| model | A100 seconds per step | hours at 2B tokens (130,000 steps) |
| --- | ---: | ---: |
| matched GPT-2 (33.7M parameters) | 0.28–0.30 | about 10.7 |
| F3.1, G3′, XRB-F, SR2 (76.6–77.4M) | 1.60–1.72 | about 58–62 |
| PMX | 2.72 | about 98 |

Our models are about 6× slower per step than GPT-2, with about 2.3× its parameters.

### 10.2 What the training code does today

- TF32 matrix multiplies are on; there is no bf16 mixed precision and no `torch.compile`.
- Layer checkpointing is on: each layer's forward pass is recomputed during the backward pass.
- The batch is 16 × 2 accumulation steps, because peak memory is 22–26 GB on the 40 GB card.
- The V_θ force is analytic. Until 2026-10-18 the V_φ force went through `torch.autograd.grad` with
  `create_graph`, a double backward; it now has an analytic option (§10.3, item 1).

### 10.3 The levers, in priority order

Two groups. The first changes no arithmetic beyond float rounding, so a lever can be switched on even in the
middle of a series. The second changes numerics, so each needs a pre-registered check before a series uses it.

**Measure first.** [Cell 6c](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6c), the GPU bottleneck profile, says whether a step is bound by GPU arithmetic or by
kernel launches. It has never been recorded for these arms. Its answer decides between items 5 and 7 below.
It takes about ten minutes on the A100, and should run before the next training series (SO-TS).

**Identical arithmetic (up to float rounding):**

| # | lever | expected gain | status |
| --- | --- | --- | --- |
| 1 | **Analytic V_φ force** (`Eliminating_the_Autograd_Dependency_in_VPhi.md`, Option B, with the router term that note's §5.1 had missed) | CPU: train step 1.06–1.16×, eval forward 1.5–1.7×; inference under `no_grad` | **done, verified** 2026-10-18: float64 identity with autograd (force 1e-14, derivatives 2e-12); float32 on F3.1, SR2, G2, G3′, PMX. Cell 0 `VPHI_ANALYTIC_FORCE`, off by default. GPU measurement pending |
| 2 | **Cache the stiff-mode basis for the checkpoint recompute.** Each layer's low-rank basis (an SVD or eigendecomposition per token) is computed in the forward pass and again in the recompute | the eigensolves are 11% of an SR2-type step and 26% of a PMX step on the CPU; caching should remove about half of that | to do |
| 3 | **PMX's faster well basis**: a Cholesky basis and a shorter coefficient series (`debug/verify_pmx_fast.py`) | about 8% of a PMX step on the CPU; GPU unknown | implemented and verified equal; not yet used in a run |
| 4 | **Turn off layer checkpointing** where memory allows | the recompute is typically 20–30% of a step | blocked by memory at batch 16 until item 5 halves the activations |

**Changes numerics (each needs a pre-registered check):**

| # | lever | expected gain | check before use |
| --- | --- | --- | --- |
| 5 | **Selective bf16 mixed precision**: MLPs, projections and attention in bf16; integrator, eigensolves, LayerNorm and force assembly in fp32 (the force code already guards its differentiation in fp32) | probably the largest single gain, plausibly 1.3–2×, and it frees memory for item 4 | an 8,000-step probe in bf16 tracks the fp32 curve within eval noise. All 2B Fock arms then use the same setting, so they stay comparable. **Implemented 2026-10-18** (Cell 0 `AMP_BF16`, tag `bf16`; the layer-step core runs in fp32 under autocast) and verified on the CPU (`debug/verify_bf16_switch.py`: off bit-identical to HEAD on SR2, PMX, G3′; on, the well generator in bf16 and every eigensolve and substep input in fp32). Probe drafted as protocol §5.26; GPU timing in [Cell 6b-17](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-17) |
| 6 | **Drop V_φ** on the bases where it is marginal ([removal costs](../depth_ladder/Coupling_Removal_Costs_CD.md#n-removal-cost): SR2 0.014 nats, PMX 0.015; but F3.1 0.28, PM1 0.32) | removes the V_φ evaluation altogether | an architecture decision, not a speed-up: the queued VF factorial (protocol §5.21) |
| 7 | **Fuse the many small operations**: `torch.compile`, or compiling just the propagator's element-wise parts | depends on the bottleneck profile: worthwhile only if the step is launch-bound | the riskiest item; `torch.compile`'s support for a double backward is poor (less of an issue once item 1 is on) |

**Hardware.** If Colab Pro+ offers an H100 or an A100-80GB: bf16 on an H100 is the largest gain of all; the
80 GB card alone would allow batch 32 with no accumulation and no checkpointing (items 4 and 5's memory
argument), with identical arithmetic.

### 10.3a Measured on the A100 (Cell 6b-17, SR2's best checkpoint, batch 16 × 512, 2026-10-18)

| training microbatch (forward + backward) | seconds | peak GiB | against float32 + autograd |
| --- | ---: | ---: | ---: |
| float32, autograd V_φ (every run so far) | 0.736 | 19.87 | ×1.00 |
| float32, analytic V_φ | 0.638 | 15.13 | ×1.15 |
| bf16, autograd V_φ | 0.724 | 19.60 | ×1.02 |
| bf16, analytic V_φ | 0.628 | 15.03 | ×1.17 |
| bf16, analytic V_φ, no layer checkpointing | 0.457 | 29.44 | ×1.61 |
| **float32, analytic V_φ, no layer checkpointing** (second session, same day) | **0.468** | **29.89** | **×1.62** |

| inference forward | autograd (graph) | analytic (`no_grad`) |
| --- | --- | --- |
| batch 16 × 512 | 0.317 s, 16.16 GiB | 0.185 s, 8.48 GiB (×1.71 faster, ×1.91 less memory) |
| batch 1 × 512 | 0.154 s, 3.96 GiB | 0.061 s, 3.47 GiB (×2.50 faster) |

Eval logits, analytic against autograd: max difference 0.028 (TF32 matrix multiplies, different order of arithmetic), loss equal to 1e-5.

- **Item 1 (analytic V_φ) pays on the GPU**: ×1.15 per training step and 4.7 GiB less peak memory; inference ×1.7–2.5.
- **Item 5 (bf16) adds almost nothing** (×1.02 alone, +2% on top of item 1): the bf16 region (the well generator, the output head, the Fock gates) is not where the time goes, and TF32 already makes the float32 matrix multiplies fast.
- **Item 4 (layer checkpointing off) is the large lever.** Confirmed in a second session: **float32 + analytic V_φ + no checkpointing is ×1.62 at 29.9 GiB**, and bf16 on top adds 2% (the second session's timings ran about 3% slower throughout; the ratios agree). Both levers are identical arithmetic up to float rounding, so **the speed-up needs no numerics change and no probe**. Cell 0: `VPHI_ANALYTIC_FORCE = True`, `LAYER_CHECKPOINT = False` (neither in the tag).
- Per optimiser step (2 microbatches) that is about 0.94 s against 1.52 s, so a 2B-token SR2 run of about 37 h against 60 h.
- **PMX** (same cell, PMX's best checkpoint, A100-80GB): float32 + autograd 1.103 s at 22.9 GiB; float32 + analytic 0.903 s at 16.3 GiB (×1.22); **float32 + analytic + no checkpointing 0.613 s at 32.9 GiB (×1.80)**; bf16 on top ×1.84. Inference ×1.75 (batch 16) and ×2.42 (batch 1). Eval logits differ by up to 0.21 between the two force paths (loss equal to 1e-5): PMX's exact well integration is more sensitive to rounding. 32.9 GiB plus about 1 GB of optimizer state fits the 40 GB card with about 5 GiB to spare. A 2B-token PMX run: about 55 h against 100 h.

### 10.3b The bottleneck profile, before FOCK-CODE (2026-10-27)

After the two speed switches a code-corpus step still takes 1.11 s against the matched GPT-2's 0.30 s (SO-CODE and GPT-2-CODE, 19,250 steps: 5.9 h against 1.6 h). [Cell 6c](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6c), the GPU bottleneck profile, has still never been recorded on these models; its answer decides between the remaining levers (one microbatch of 32 instead of 2 × 16 if the step is launch-bound; compiling the integrator's element-wise parts; a faster GPU only if it is compute-bound). Cell 6c was reworked for this: it runs after Cell 5b and before Cell 6 (Cell 6 reseeds torch and numpy and builds the optimizer itself, so the training run is unchanged), it carries a copy of Cell 6's loss for that case (CPU check on the FOCK-CODE build: equal to Cell 6's `forward_with_vreg` on the same batch, difference 0), it times batches 1, 2, 4, 8, 16 and 32 (an out-of-memory at 32 is reported and skipped) and prints one optimizer step as 2 × 16 against 1 × 32, and it loads `debug/cfc_step_bottleneck_profile.py` from the repo clone instead of an embedded copy that had fallen behind. Batch 32 without accumulation draws the same batches (the sampler's draws are identical) but is not identical arithmetic: the embeddings' gradients are clipped per microbatch before they are summed (`CLIP_THEN_SUM_GROUPS`). So it would be adopted only at the start of a series, not inside the code series.

**Result, on the FOCK-CODE build before its Cell 6 (2026-10-27, A100 80 GB, fresh initialisation, bs = 16, accumulation 2).** Verdict: **compute-bound at the operating point** (votes launch, compute, compute).
- **Batch scaling (one microbatch, forward and backward):** 0.19, 0.20, 0.20, 0.29, 0.53 and 1.02 s at bs = 1, 2, 4, 8, 16, 32. Below bs = 8 the time is a flat floor of about 0.19 s, the launch cost of one microbatch; from bs = 16 the time per sequence has levelled off at 32–33 ms (186 ms at bs = 1). The fitted slope over 1–32 (0.14) voted "launch" because the small sizes dominate the fit; at bs = 16 the floor is hidden behind the work, and the step is compute.
- **One microbatch of 32 instead of 2 × 16:** 1.02 s against 1.06 s, **4%**, at 63.0 GiB peak. Not worth a change of arithmetic (`CLIP_THEN_SUM_GROUPS`); **not adopted**, in this series or the next.
- **Spare SMs:** a side-stream GEMM load overlaps with the step at efficiency 0.06 (the SMs are busy); nvidia-smi during a full step reads 86% mean utilisation, 99% median.
- **Where the GPU time goes** (profiler, one microbatch, 0.52 s of CUDA time): element-wise kernels about half (`aten::mul` 21%, `aten::add_` 10%, `aten::add` 5%, `aten::copy_` 5%, `aten::sum` 4%); matrix products 27% (`bmm` 14%, `mm` 13%); and **the float64 SVD of the low-rank driver 10.6%**, two calls of 28 ms each (one per layer: a batched Jacobi SVD of one 32 × 32 Gram matrix per token in double precision, `cfc_baoab._gram_eigh`; float64 and SVD rather than float32 `eigh` because the float32 path failed on real inputs, 2026-09-17).
- **FOCK-CODE's cost:** the register path adds almost nothing per step (2 × 0.53 s, as SO-CODE's 1.11 s per step including the optimizer), so about **6 h** for 19,250 steps, not the 7–9 h estimated from G2.
- **Levers, in order:** (1) **a faster GPU** — the step is compute- and memory-bandwidth-bound, so an H100 (1.7× the memory bandwidth, 3× the float64 throughput) should give roughly 1.5–2×; it changes the kernels, so only between series, not inside a paired one. (2) **Fusing the integrator's element-wise work** (`torch.compile` on the layer step, or hand-fused kernels): about half the GPU time is element-wise and bandwidth-bound; it changes float32 rounding, so a series-boundary change with a parity check like item 1's. (3) **The float64 SVD:** at most 10%; a float32 or `eigh` route needs the stability study of 2026-09-17 redone first. **Inference** at batch 1 is launch-bound (the 0.19 s floor), so for generation CUDA graphs or compilation are the lever, not the GPU.

### 10.4 Decision points

- Whether the FO runs and the 2B runs use item 1: after its GPU measurement, and before SO-TS starts, since
  switching it on in the middle of a series changes float32 rounding between arms.
- Whether to adopt item 5: only through its probe, and for every 2B Fock arm or none.
- **[Cell 6b-17](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-17)** measures items 1, 4 and 5 together in one GPU session: training step time and peak memory for float32 and bf16, each with the autograd and the analytic V_φ force, bf16 with checkpointing off, and inference with and without the autograd graph.

## 9. Honest caveats

- **These are MAC counts, not times.** The conversion depends on arithmetic
  intensity, and the terms here differ wildly in it. A dense 1920x12288 matmul
  runs near peak; the `ScoreHead`'s broadcast-add-GELU does not.
- **`lm_head` compresses every ratio.** It is 19.3 MMAC on both sides and
  5.96% of Fock but 52.7% of GPT-2. Body-only, the ratio is
  304.3 / 17.3 = **17.6x**, not 8.84x. Quote whichever is appropriate, but
  say which.
- **Two earlier cost models in this programme were wrong** — one estimating
  the integrator at 8 substeps per layer when ABOBA uses one, another placing
  the dominant cost in `V_phi`. Both were hand-derived. That is why every
  number here is measured, and why Phase 0 exists.
