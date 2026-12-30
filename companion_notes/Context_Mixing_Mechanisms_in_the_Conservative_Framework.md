# Context-Mixing Mechanisms in the Conservative Framework

**Status:** companion note to *Semantic Simulation: A Prescriptive Lagrangian Framework for Efficient Semantic Inference* (Gueorguiev, 2026).
**Scope:** technical report surveying the current context-mixing mechanism used by Fock-PARFLM v2.1 and analysing four alternative approaches, all formulated within the conservative dynamics framework to preserve the gradient-of-a-potential force law.
**Companion docs:**

- [`Structured_VTheta_Design_and_Theory.md`](./Structured_VTheta_Design_and_Theory.md) -- structured scalar potential theory and analysis.
- [`Structured_VPhi_Design_and_Theory.md`](./Structured_VPhi_Design_and_Theory.md) -- pairwise potential design.
- [`Xi_Bottleneck_Diagnosis_Phase5.md`](./Xi_Bottleneck_Diagnosis_Phase5.md) -- the D0.4 long-tail diagnostic.
- [`Fock-PARFLM_vs_GPT-2_on_OpenWebText_Next_Steps.md`](./Fock-PARFLM_vs_GPT-2_on_OpenWebText_Next_Steps.md) -- next-step experiment plan.
- **Implementation:** [`notebooks/conservative_arch/parf/model_parf.py`](../notebooks/conservative_arch/parf/model_parf.py), [`model_parf_multixi.py`](../notebooks/conservative_arch/parf/model_parf_multixi.py), [`model_fock_parf_multixi.py`](../notebooks/conservative_arch/parf/model_fock_parf_multixi.py).

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Background: conservative dynamics and the force law](#2-background-conservative-dynamics-and-the-force-law)
3. [Current mechanism: sparse pairwise V_phi with multi-channel xi EMA](#3-current-mechanism-sparse-pairwise-v_phi-with-multi-channel-xi-ema)
   - 3.6 [Prior art: FockAttentionPARFLM (non-conservative exchange force)](#36-prior-art-fockattentionparflm-non-conservative-exchange-force)
4. [Alternative A: xi-routed conservative attention](#4-alternative-a-xi-routed-conservative-attention)
5. [Alternative B: latent field interactions](#5-alternative-b-latent-field-interactions)
6. [Alternative C: symmetric kernel V_phi](#6-alternative-c-symmetric-kernel-v_phi)
7. [Alternative D: graph-structured conservative dynamics](#7-alternative-d-graph-structured-conservative-dynamics)
8. [Alternative E: content-addressed xi pooling](#8-alternative-e-content-addressed-xi-pooling)
9. [Comparison and cost analysis](#9-comparison-and-cost-analysis)
10. [Recommendations and roadmap](#10-recommendations-and-roadmap)
11. [References](#11-references)

Appendix A. [The multi-channel EMA context: model and implementation](#n-cm-ema-model)

---

## 1. Introduction

The SPLM family of models (SPLM, PARFLM, Fock-PARFLM) evolves hidden states through conservative dynamics: each integration layer applies a force $f = -\nabla_h U$ derived from a total scalar potential $U$. In all current implementations, the potential decomposes as:

$$
U = \sum_t V_\theta(\xi_t, h_t) + \sum_{t} \sum_{s \lt t} V_\phi(h_t, h_s)
$$

The first term, $V_\theta$, is the single-particle potential conditioned on a causal context summary $\xi_t$. The second term, $V_\phi$, is the pairwise interaction potential that mediates **context mixing** -- the mechanism by which information from past tokens influences the current token's trajectory through hidden-state space.

Context mixing is the binding constraint on model expressivity once the output head (tied vs. untied embeddings) and single-particle dynamics ($V_\theta$ architecture) are fixed. This report provides a rigorous treatment of the current mechanism and four conservative alternatives, analysing each for:

- **Conservativity guarantee** (whether $F = -\nabla V$ is preserved).
- **Computational and memory cost** as a function of sequence length $T$, hidden dimension $d$, and sparsity parameter $k$.
- **Expressivity** -- what classes of token interactions each mechanism can represent.
- **Stability** -- gradient behaviour during training.

![Overview of context-mixing mechanisms](images/context_mixing_mechanisms_overview.png)

---

## 2. Background: conservative dynamics and the force law

### 2.1 The governing equation

At each integration layer $\ell$, the hidden state $h_t$ evolves according to the damped Euler--Lagrange equation:

$$
w_t \ddot{h}\_t + \gamma \dot{h}\_t = -\nabla_h U(h_t, \xi_t)
$$

where $w_t$ is the token mass, $\gamma$ is the damping coefficient, and $U$ is the total scalar potential. The velocity-Verlet discretisation yields:

$$
h_t^{(\ell+1)} = h_t^{(\ell)} + \frac{\delta_t^{(\ell)}}{1 + \mathrm{dt} \cdot \gamma} + \frac{\mathrm{dt}^2}{w_t (1 + \mathrm{dt} \cdot \gamma)} f_t^{(\ell)}
$$

where $\delta_t^{(\ell)} = h_t^{(\ell)} - h_t^{(\ell-1)}$ is the velocity proxy and the force is:

$$
f_t^{(\ell)} = -\nabla_{h_t} U(h_t^{(\ell)}, \xi_t^{(\ell)})
$$

### 2.2 The conservativity constraint

A force field mapping $d$-dimensional real space to itself is **conservative** if and only if it can be written as the negative gradient of a scalar potential:

$$
F(h) = -\nabla_h V(h) \quad \text{for some } V: \mathbb{R}^d \to \mathbb{R}
$$

Equivalently, the curl vanishes: $\partial F_i / \partial h_j = \partial F_j / \partial h_i$ for all $i, j$. This ensures:

1. **Path independence** -- the work done by the force depends only on the endpoints, not the trajectory.
2. **Energy conservation** -- the total energy $E = T + V$ is conserved (up to damping).
3. **Lyapunov stability** -- $V$ acts as a Lyapunov function, guaranteeing bounded trajectories when $V$ is bounded below.

Any proposed context-mixing mechanism must produce forces that satisfy this constraint. The key design principle: **define a scalar potential first, then derive the force by differentiation**. Never define forces directly.

### 2.3 The conservativity requirement for pairwise terms

For a pairwise potential $V_\phi(h_t, h_s)$, the force on token $t$ from the interaction with token $s$ is:

$$
f_{t \leftarrow s} = -\nabla_{h_t} V_\phi(h_t, h_s)
$$

This is automatically conservative in $h_t$ as long as $V_\phi$ is a well-defined scalar function. The key subtlety is the treatment of $h_s$: in the current implementation, $h_s$ is **detached** (treated as a frozen external field), so the force on $t$ does not induce a back-reaction on $s$. This preserves strict causality ($s \lt t$) and avoids the Newton's-third-law symmetry that would break autoregressive generation.

---

## 3. Current mechanism: sparse pairwise $V_\phi$ with multi-channel $\xi$ EMA

### 3.1 Architecture overview

The current context-mixing architecture in Fock-PARFLM v2.1 has two components:

1. **Multi-channel causal EMA $\xi$**: $K$ exponential moving averages of the hidden state at different decay scales, providing a compressed causal context to $V_\theta$.
2. **Sparse pairwise $V_\phi$**: a Gumbel-softmax top $k$ routed pair interaction evaluated on selected $(h_t, h_s)$ pairs only.

```mermaid
flowchart LR
    H["h hidden state"]
    XI["xi K EMA channels"]
    VT["V theta"]
    SC["Score head pi"]
    TK["top k routing"]
    VP["V phi pair potential"]
    FRC["force neg grad U"]

    H --> XI
    H --> VT
    XI --> VT
    H --> SC
    SC --> TK
    TK --> VP
    VT --> FRC
    VP --> FRC
```

### 3.2 Multi-channel $\xi$: causal EMA context

The model has $K$ context channels. Channel $j$ has one parameter, a decay $\alpha_j$ between 0 and 1, and its context summary at token $t$ is a weighted average of the states up to and including the token. The weight of a state falls by the factor $\alpha_j$ for each step back, and the weights are divided by their total. With positions counted from 0:

$$
\xi_t^{(j)} = \sum_{s \le t} W_j[t,s] h_s, \qquad W_j[t,s] = \frac{\alpha_j^{t-s}}{Z_t}, \qquad Z_t = \sum_{r \le t} \alpha_j^{t-r}
$$

Here $h_s$ is the state of token $s$ at the input of the layer, $W_j[t,s] = 0$ for $s \gt t$, and $Z_t$ is the total of the weights before normalisation, so that every row of $W_j$ sums to one. This is what the code computes (`causal_ema_weights` and `MultiChannelXi` in [`model_multixi.py`](../notebooks/conservative_arch/multixi/model_multixi.py)).

The decay length $\tau_j = -1/\ln\alpha_j$, in tokens, is the distance over which the weight falls by the factor $e$ ([Appendix A.0](#n-cm-decay-length) gives the definition, the lengths related to it and what it is used for). The decays are trained. With channels at different decay scales (e.g. decays of 0.0, 0.5, 0.9 and 0.99, where a decay of 0 gives the token's own state), the bank captures both short-range and long-range context.

The channel is an exponential moving average (EMA). The same summary can be computed token by token, from the previous summary and the new state, by a first-order recursion whose gain, the weight it gives the new state, starts at 1 and settles at $1 - \alpha_j$. [Appendix A](#n-cm-ema-model) derives that recursion, sets it beside the textbook EMA with a fixed gain, which the code does not compute, and describes the implementation.

The concatenated context is:

$$
\bar{\xi}\_t = [h_t; \xi_t^{(1)}; \xi_t^{(2)}; \ldots; \xi_t^{(K)}] \in \mathbb{R}^{(K+1)d}
$$

The scalar potential $V_\theta$ takes this extended context as input: $V_\theta(\bar{\xi}\_t, h_t) \to \mathbb{R}$.

**Key properties:**

- Strictly causal: $\xi_t^{(j)}$ depends only on $h_0, \ldots, h_t$.
- Content-independent: the weight on the state of token $s$ depends on the distance $t-s$ and, through $Z_t$, on the position $t$. It does not depend on any state.
- No pairwise interactions: $\xi$ compresses past context into a fixed-size summary per token.
- Cost: $O(T^2 \cdot K \cdot d)$ per layer as implemented, one $(T, T)$ weight matrix per channel multiplied by the states. The recursion gives the same values in $O(T \cdot K \cdot d)$, but the code does not run it (Appendix A.6).

**Limitation:** the EMA compression is lossy. It cannot represent arbitrary functions of the past-token set; in particular, it cannot selectively attend to individual past tokens. This is the role of $V_\phi$. Whether a trained pair force takes on that role when the channels are moving averages, as in this section, is the question of [pair_force_without_content/01_Design_and_Calls.md](pair_force_without_content/01_Design_and_Calls.md): two models trained with channels of this kind, one with the pair force and one without, against SR2 and SR2-NP.

### 3.3 Sparse pairwise $V_\phi$: structural competitive variant

The pairwise potential $V_\phi(h_t, h_s)$ decomposes into three multiplicative factors:

$$
V_\phi(h_t, h_s) = \Theta_\phi(h_t, h_s) \cdot \tilde{\Phi}\_\phi(h_t, h_s) \cdot \frac{1}{r(h_t, h_s) + \epsilon}
$$

where:

- **Sign channel** $\Theta_\phi \in [-1, 1]$: encodes whether the pair interaction is attractive or repulsive, computed via $\tanh$ of the cosine similarity between angle projections.
- **Type-gate** $\tilde{\Phi}\_\phi$: computed from type-projection distances. In dense evaluation, over every earlier token, it is a row-softmax competitive gate that determines how much attention to allocate to each source. Under sparse routing to the $k$ highest-scoring sources, which every OpenWebText model and every Gen 3 model uses, the potential is evaluated at the selected sources only, and there the gate is the plain Gaussian of the type distance: no softmax is applied, and the weights do not sum to one ([`route_form_checks.py`](../notebooks/conservative_arch/scaleup/debug/route_form_checks.py), part C).
- **Distance kernel** $1/(r + \epsilon)$: a gravity-like radial kernel based on the squared norm of the difference.

The total pairwise contribution to the potential is:

$$
U_\phi = \sum_t \sum_{s \lt t} \tilde{m}\_{ts} \cdot V_\phi(h_t, h_s)
$$

where $\tilde{m}\_{ts}$ is the Gumbel-softmax routing mask from the score head $\pi(h_t, h_s)$, selecting the top $k$ most relevant sources for each target $t$.

**Code excerpt** (from `model_parf_multixi.py`, the gathered-form computation):

```python
# Score head → routing
pi = self.score_head(h_in, h_src_for_score)           # (B, T, T)
causal = self._pair_mask_for(T, h_in.device)

# Gathered form: select top-k source tokens
idx, m_g = self._sparse_topk_indices(pi, causal, T)   # (B,T,k), (B,T,k)
idx_for_gather = idx.unsqueeze(-1).expand(-1, -1, -1, d)
h_src_g = h_src.unsqueeze(1).expand(-1, T, -1, -1).gather(
    2, idx_for_gather,
)                                                      # (B, T, k, d)
V_phi_g = self.V_phi.forward_gathered(h_in, h_src_g)  # (B, T, k)
U_pair = (V_phi_g * m_g).sum()
```

### 3.4 Force computation

With the total potential $U = \sum_t V_\theta(\bar{\xi}\_t, h_t) + U_\phi$, the force is:

$$
f_t = -\nabla_{h_t} U
$$

When $V_\theta$ is a structured variant (Gaussian, SARF, SQ3), the gradient is computed analytically; when it is an MLP, `torch.autograd.grad` is used. The $V_\phi$ gradient always requires autograd due to the non-linear structural decomposition.

### 3.5 Strengths and limitations

**Strengths:**

- $O(T \cdot k)$ memory for the gathered form (vs. $O(T^2)$ for dense).
- Exact conservativity: forces are always $-\nabla U$.
- The structural decomposition provides interpretable channels (sign, type, distance).
- In dense evaluation the competitive gate imports attention-like selectivity. Under sparse routing the selection of the $k$ sources is the competition.

**Limitations:**

- **Information bottleneck**: the top $k$ routing discards $(T - k)$ sources per target. With $k = 3$ and $T = 1024$, each token sees only 0.3% of its causal context through $V_\phi$.
- **Routing errors**: the score head $\pi$ must learn to identify the relevant sources without seeing their content through $V_\phi$ first (the score head uses $h$, not the $V_\phi$ internal projections).
- **No all-to-all mixing**: unlike attention, there is no mechanism for every token to influence every other token (even softly).
- **Shared $V_\theta$ across layers**: the same potential governs all layers, limiting the model's ability to perform different computations at different depths.

### 3.6 Prior art: FockAttentionPARFLM (non-conservative exchange force)

Before describing conservative alternatives, it is important to document an existing implementation that already introduces attention-like O(T^2) mixing into the PARFLM dynamics: `FockAttentionPARFLM` (defined in `model_fock_attention.py`).

**Architecture.** FockAttentionPARFLM extends MultiXiPARFLM with a **non-conservative exchange force** modelled on Section 5.1 of the paper ("Attention as Virtual Particle Exchange"). In the particle reading of attention, each token $j$ emits a quantum carrying a key $k_j = W_K h_j$ and payload $v_j = W_V h_j$, and each token $i$ absorbs it with query $q_i = W_Q h_i$: attention itself, applied as a force. The coupling is:

$$
\alpha_{ij} = \mathrm{softmax}_j(q_i \cdot k_j / \sqrt{d_k})
$$

The exchange force on token $i$ is:

$$
F_i^{\mathrm{ex}} = W_O \sum_{j \le i} \alpha_{ij} \cdot v_j
$$

This force is injected **post-Verlet** as an additive correction:

$$
h_\mathrm{new} \leftarrow h_\mathrm{new} + \frac{\mathrm{dt}^2}{w_t(1 + \mathrm{dt} \cdot \gamma)} \cdot \tanh(s) \cdot F^{\mathrm{ex}}
$$

where $s$ is a learnable scalar gate initialised to 0.

**Code excerpt** (from `model_fock_attention.py`):

```python
# Conservative dynamics (MultiXi PARF Verlet step)
h_new = super()._layer_step(
    h, h_prev, m_b, gamma, dt, layer_idx=layer_idx,
)

# Non-conservative exchange force (§5.1 Feynman diagram)
F_ex = self.exchange_force(h_new)
scale = torch.tanh(self.exchange_scale)
denom = 1.0 + dt * gamma
h_new = h_new + (dt * dt / (m_b * denom)) * scale * F_ex
```

**Key finding: the exchange force is explicitly non-conservative.** The force $F_i^{\mathrm{ex}}$ cannot be written as $-\nabla_h V$ for any scalar potential $V$ because:

1. **Asymmetric coupling**: $\alpha_{ij} \neq \alpha_{ji}$ in general (the softmax normalisation is over columns for each row independently).
2. **Vector-valued output**: the force $W_O \sum_j \alpha_{ij} v_j$ is a linear map of a value-weighted sum, not a gradient of a scalar.
3. **$h$-dependent routing**: both $\alpha_{ij}$ and $v_j$ depend on the current hidden state $h$, creating a non-integrable force field.

**Experimental results** (from the TinyStories experiments documented in `Improving_the_Fock_Mechanism_to_match_Attention.md`):

- FockAttentionPARFLM with 4 heads reached **9.42 PPL** at 16k steps, closing 65.5% of the gap to MatchedGPT (7.81 PPL).
- The model learned a **negative** (repulsive) exchange scale, pushing tokens apart rather than blending them.
- The conservative dynamics already handles attractive clustering; the exchange provides the complementary dispersive pressure.
- K=4 EMA channels outperformed K=8, suggesting over-regularisation in the conservative dynamics leaves less room for the exchange.

**Implication for this report.** FockAttentionPARFLM demonstrates that attention-like mixing dramatically improves PPL, but it breaks the conservativity guarantee. The alternatives proposed in this report (Sections 4--7) seek to achieve similar benefits **while preserving the gradient-of-a-potential force law**. Section 4 in particular proposes a conservative reformulation of the same attention mechanism.

---

## 4. Alternative A: $\xi$-routed conservative attention

### 4.1 Motivation

The FockAttentionPARFLM experiment (Section 3.6) demonstrates that O(T^2) attention-like mixing closes 65.5% of the PPL gap to transformers but sacrifices conservativity. The question is: **can we achieve similar mixing without breaking the potential-derived force law?**

Standard scaled dot-product attention computes:

$$
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}(QK^\top / \sqrt{d_k}) V
$$

This is **not** conservative: it directly defines a transformation of $h_t$ (an additive update) rather than deriving a force from a scalar potential. The existing FockAttentionPARFLM confirms this non-conservativity empirically (it learns repulsive forces with no potential interpretation). To import attention's all-to-all mixing into the conservative framework, we must reformulate it as a potential.

### 4.2 The scalar attention potential

Define a scalar potential whose form mirrors the attention mechanism:

$$
V_\mathrm{attn}(h_t, H_{\lt t}) = -\sum_{s \lt t} \alpha(t, s) \cdot \phi(h_t, h_s)
$$

where $\alpha(t, s)$ is an attention weight and $\phi(h_t, h_s)$ is a scalar interaction kernel. The conservative force on $h_t$ is:

$$
f_t = -\nabla_{h_t} V_\mathrm{attn} = \sum_{s \lt t} \alpha(t, s) \nabla_{h_t} \phi(h_t, h_s) + \sum_{s \lt t} \phi(h_t, h_s) \nabla_{h_t} \alpha(t, s)
$$

The second term exists whenever $\alpha$ depends on $h_t$, as in standard attention, where $\alpha \propto \exp(q_t^{\top} k_s / \sqrt{d})$. This term is well-defined and conservative as long as $V_\mathrm{attn}$ is differentiable, but it introduces additional complexity.

### 4.3 Xi-routed variant: decoupling routing from forces

The key insight is to compute the attention weights $\alpha$ from the **EMA context** $\xi_t$ rather than from $h_t$ itself:

$$
\alpha(t, s) = \frac{\exp(q(\xi_t)^\top k(\xi_s) / \sqrt{d_k})}{\sum_{s' \lt t} \exp(q(\xi_t)^\top k(\xi_{s'}) / \sqrt{d_k})}
$$

where $q(\cdot)$ and $k(\cdot)$ are learned projections of the detached EMA context $\xi_t$. Since $\xi_t$ is computed from `h.detach()`, the attention weights $\alpha(t, s)$ are **constant** with respect to $h_t$ in the current integration step. The potential simplifies to:

$$
V_\mathrm{attn}(h_t, H_{\lt t}) = -\sum_{s \lt t} \alpha(t, s) \cdot \phi(h_t, h_s)
$$

and the force becomes:

$$
f_t = \sum_{s \lt t} \alpha(t, s) \nabla_{h_t} \phi(h_t, h_s)
$$

with no second-order routing term, since $\nabla_{h_t} \alpha = 0$.

### 4.4 Choices for the interaction kernel $\phi$

The scalar kernel $\phi$ determines the nature of the pairwise force:

**Option A1: Squared-norm kernel (Gaussian RBF)**

$$
\phi(h_t, h_s) = -\frac{1}{2\sigma^2} \lVert h_t - h_s \rVert^2
$$

Force: $f_{t \leftarrow s} = \alpha(t, s) \cdot \frac{1}{\sigma^2}(h_s - h_t)$. This is a spring-like attractive force proportional to the displacement.

**Option A2: Dot-product kernel**

$$
\phi(h_t, h_s) = h_t^\top W h_s
$$

where $W$ is a learned symmetric matrix. Force: $f_{t \leftarrow s} = \alpha(t, s) \cdot W h_s$. This resembles the "value" computation in standard attention.

**Option A3: Structured kernel (from current $V_\phi$)**

$$
\phi(h_t, h_s) = \Theta_\phi(h_t, h_s) \cdot \frac{1}{r(h_t, h_s) + \epsilon}
$$

This retains the sign-channel and distance-kernel structure from the current implementation, now with attention weights providing the routing.

### 4.5 Multi-head extension

For $H$ attention heads, define $H$ independent potentials:

$$
V_\mathrm{attn}^{(h)}(h_t, H_{\lt t}) = -\sum_{s \lt t} \alpha^{(h)}(t, s) \cdot \phi^{(h)}(h_t, h_s)
$$

The total pairwise potential is:

$$
U_\mathrm{attn} = \sum_t \sum_{h=1}^{H} V_\mathrm{attn}^{(h)}(h_t, H_{\lt t})
$$

Each head can specialise in different scales or types of interaction, analogous to multi-head attention in the transformer.

### 4.6 Computational analysis

| Component | Cost | Notes |
| --------- | ---- | ----- |
| Query/key projections from xi | O(T d d_k H) | Computed once per layer |
| Attention scores alpha | O(T^2 d_k H) | Quadratic in T |
| Kernel evaluations phi | O(T^2 d H) | All pairs |
| Force via autograd | O(T^2 d H) | Backward through phi |
| **Total** | **O(T^2 d H)** | Same as standard attention |

**Memory:** O(T^2 H) for the attention matrix, plus O(T d) for the hidden states. This matches standard attention memory.

### 4.7 Conservativity proof

**Theorem.** The $\xi$-routed conservative attention potential $V_\mathrm{attn}$ defines a conservative force field.

**Proof.** The attention weights $\alpha(t, s)$ depend on $\xi_t$ and $\xi_s$, which are computed from `h.detach()` and are therefore constant with respect to $h_t$. The kernel $\phi(h_t, h_s)$ is a scalar function of $h_t$ (with $h_s$ detached). Therefore:

$$
V_\mathrm{attn}(h_t) = -\sum_{s \lt t} c_{ts} \cdot \phi(h_t, h_s)
$$

where each $c_{ts} = \alpha(t, s)$ is a constant scalar. This is a finite linear combination of scalar functions of $h_t$, hence a scalar function of $h_t$. Its gradient $-\nabla_{h_t} V_\mathrm{attn}$ is by construction a conservative force. $\square$

### 4.8 Advantages and risks

**Advantages:**

- **All-to-all mixing**: every token receives a weighted contribution from every past token, eliminating the top $k$ information bottleneck.
- **Proven mechanism**: attention is empirically well-understood from transformer research.
- **Smooth gradients**: the softmax produces smooth, non-zero gradients for all pairs.

**Risks:**

- **Quadratic cost**: $O(T^2)$ in both compute and memory, which may be prohibitive for long sequences.
- **Expressivity ceiling**: the kernel $\phi$ must be a scalar function, which is less expressive than the additive vector-valued update in standard attention.
- **Routing-force decoupling**: since $\alpha$ is computed from $\xi$ (detached), the routing cannot adapt to the current hidden state. This may limit the model's ability to perform content-dependent retrieval.

---

## 5. Alternative B: latent field interactions

### 5.1 Motivation

The fundamental cost driver in pairwise potentials is the $O(T^2)$ quadratic scaling: every pair $(h_t, h_s)$ must be evaluated. Latent field interactions avoid this by introducing a **shared latent field** $z$ that mediates all-to-all interactions with $O(T)$ cost.

### 5.2 The latent field potential

Introduce a latent field variable $z \in \mathbb{R}^{d_z}$ (shared across all tokens in the sequence). Define the total field potential:

$$
U_\mathrm{field}(H, z) = \sum_{t=1}^{T} V_\mathrm{couple}(h_t, z) + V_\mathrm{prior}(z)
$$

where:

- $V_\mathrm{couple}(h_t, z)$: a coupling potential between token $t$ and the field.
- $V_\mathrm{prior}(z)$: a regularising prior on the field state.

The field $z$ is not a model parameter -- it is a **dynamical variable** that is optimised jointly with the token states at each forward pass. Specifically, at each integration layer, we perform:

**Step 1:** Update the field by minimising $U_\mathrm{field}$ over $z$ (holding $H$ fixed):

$$
z^\ast = \arg\min_z U_\mathrm{field}(H, z)
$$

**Step 2:** Compute the force on each token from the field:

$$
f_t = -\nabla_{h_t} V_\mathrm{couple}(h_t, z^\ast)
$$

### 5.3 Parametric forms for the coupling potential

**Option B1: Bilinear coupling**

$$
V_\mathrm{couple}(h_t, z) = -h_t^\top W z
$$

This is the simplest coupling. The field optimum (ignoring the prior) is:

$$
z^\ast \propto W^\top \bar{h} \quad \text{where } \bar{h} = \frac{1}{T}\sum_t h_t
$$

The resulting force is $f_t = W z^\ast$, which is the same for all tokens -- a global bias. This is too simple for context mixing.

**Option B2: Multi-component field with position-dependent coupling**

$$
V_\mathrm{couple}(h_t, z) = -\sum_{m=1}^{M} g_m(h_t) \cdot z_m
$$

where $z = [z_1, \ldots, z_M]$ with each $z_m \in \mathbb{R}$ and $g_m: \mathbb{R}^d \to \mathbb{R}$ are learned scalar features. The field optimum is:

$$
z_m^\ast = \frac{\sum_t g_m(h_t)}{\lambda_m} \quad \text{(with quadratic prior } V_\mathrm{prior} = \frac{1}{2}\sum_m \lambda_m z_m^2\text{)}
$$

The force becomes:

$$
f_t = \sum_m z_m^\ast \nabla_{h_t} g_m(h_t)
$$

This is richer: each feature $g_m$ can capture a different aspect of the token, and the field component $z_m^\ast$ aggregates that aspect across all tokens.

**Option B3: Non-linear coupling with MLP features**

$$
V_\mathrm{couple}(h_t, z) = -\psi(h_t)^\top z
$$

where $\psi: \mathbb{R}^d \to \mathbb{R}^{d_z}$ is an MLP producing a feature vector. With a quadratic prior:

$$
z^\ast = \frac{1}{\lambda} \sum_t \psi(h_t)
$$

$$
f_t = \frac{1}{\lambda} J_\psi(h_t)^\top \sum_s \psi(h_s)
$$

where $J_\psi$ is the Jacobian of $\psi$. This achieves all-to-all mixing through the shared field at $O(T \cdot d \cdot d_z)$ cost.

### 5.4 Causal variant

For autoregressive models, the field must be causal. Replace the global sum with a causal prefix sum:

$$
z_t^\ast = \frac{1}{\lambda} \sum_{s \le t} \psi(h_s)
$$

This can be computed incrementally in $O(T \cdot d_z)$ time and $O(d_z)$ memory (carrying a running sum).

The per-token force becomes:

$$
f_t = \frac{1}{\lambda} J_\psi(h_t)^\top z_t^\ast
$$

### 5.5 Relationship to mean-field theory

The latent field approach is the **mean-field approximation** of the full pairwise potential. The all-to-all interactions are replaced by each particle interacting with the mean field created by all others:

$$
V_\phi(h_t, h_s) \approx V_\mathrm{couple}(h_t, z(H))
$$

This is exact for quadratic potentials (where the mean field is sufficient) and approximate for non-linear potentials.

```mermaid
flowchart TB
    H["h hidden state"]
    PSI["psi feature extraction"]
    AGG["z causal prefix sum"]
    COUP["V couple potential"]
    FRC["force neg grad V couple"]

    H --> PSI
    PSI --> AGG
    AGG --> COUP
    H --> COUP
    COUP --> FRC
```

### 5.6 Computational analysis

| Component | Cost | Notes |
| --------- | ---- | ----- |
| Feature extraction psi(h_t) | O(T d d_z) | MLP forward |
| Causal prefix sum | O(T d_z) | Running sum |
| Coupling potential | O(T d_z) | Dot product |
| Force via autograd | O(T d d_z) | Backward through psi |
| **Total** | **O(T d d_z)** | **Linear in T** |

**Memory:** O(T d_z) for the prefix sums, plus O(d_z) for the field state. This is a dramatic improvement over O(T^2) for pairwise potentials.

### 5.7 Conservativity proof

**Theorem.** The latent field potential $U_\mathrm{field}$ with causal prefix-sum field $z_t^\ast$ defines a conservative force field.

**Proof.** Since $z_t^\ast$ depends on $h_1, \ldots, h_t$ with all $h_{s \ne t}$ detached, from $h_t$'s perspective $z_t^\ast$ decomposes as:

$$
z_t^\ast = \underbrace{\frac{1}{\lambda}\sum_{s \lt t} \psi(h_s.detach())}_\text{constant w.r.t. } h_t + \frac{1}{\lambda}\psi(h_t)
$$

Therefore:

$$
V_\mathrm{couple}(h_t, z_t^\ast) = -\psi(h_t)^\top c_t - \frac{1}{\lambda}\lVert \psi(h_t) \rVert^2
$$

where $c_t = \frac{1}{\lambda}\sum_{s \lt t} \psi(h_s)$ is a constant vector. Both terms are scalar functions of $h_t$, so the force $f_t = -\nabla_{h_t} V_\mathrm{couple}$ is conservative. $\square$

### 5.8 Advantages and risks

**Advantages:**

- **Linear cost**: $O(T)$ in both compute and memory.
- **All-to-all mixing**: every token contributes to the field and every token is influenced by it.
- **Simple implementation**: prefix sums are trivially parallelisable.

**Risks:**

- **Expressivity**: the mean-field approximation is lossy. It cannot represent arbitrary pairwise interactions: for example, "token $t$ interacts strongly with token $s$ but not with token $s'$" cannot be captured if $\psi(h_s) \approx \psi(h_{s'})$.
- **Feature design**: the quality of the approximation depends entirely on the feature function $\psi$. A poorly designed $\psi$ may not capture the relevant aspects of the tokens.
- **Mode collapse**: the shared field may converge to a trivial mean, providing no useful per-token information.

---

## 6. Alternative C: symmetric kernel $V_\phi$

### 6.1 Motivation

The current structural $V_\phi$ uses an asymmetric decomposition (separate type-gate and sign-channel for query vs. source). An alternative is to use a **symmetric kernel** that enforces $V_\phi(h_t, h_s) = V_\phi(h_s, h_t)$. Symmetric kernels have a rich mathematical theory (Mercer's theorem, reproducing kernel Hilbert spaces) and naturally satisfy the conservativity constraint.

### 6.2 Kernel potential formulation

Define the pairwise potential using a kernel function:

$$
V_\mathrm{kern}(h_t, h_s) = K(h_t, h_s) \cdot \phi(h_t, h_s)
$$

where $K$ is a positive-definite kernel (routing) mapping pairs to non-negative reals and $\phi$ is a signed interaction function mapping pairs to reals.

### 6.3 Kernel choices

**Option C1: Gaussian (RBF) kernel**

$$
K(h_t, h_s) = \exp\left(-\frac{\lVert h_t - h_s \rVert^2}{2\sigma^2}\right)
$$

This provides locality: tokens with similar hidden states interact more strongly. The kernel bandwidth $\sigma$ controls the interaction range.

**Option C2: Polynomial kernel**

$$
K(h_t, h_s) = (h_t^\top h_s + c)^p
$$

For $p = 1$ this reduces to a bilinear interaction. For $p = 2$ it captures second-order correlations.

**Option C3: Learned spectral kernel**

Parameterise the kernel via a spectral decomposition:

$$
K(h_t, h_s) = \sum_{m=1}^{M} \lambda_m \cdot \varphi_m(h_t) \cdot \varphi_m(h_s)
$$

where $\varphi_m: \mathbb{R}^d \to \mathbb{R}$ are learned basis functions and $\lambda_m \gt 0$ are positive eigenvalues. By Mercer's theorem, any positive-definite kernel admits such a decomposition. The learned variant uses MLPs for $\varphi_m$.

**Crucial observation:** the spectral kernel decomposes the $O(T^2)$ kernel evaluation into $O(T \cdot M)$ feature evaluations plus an $O(T^2 \cdot M)$ outer product. More importantly, when combined with the signed interaction $\phi$, the total potential can be written as:

$$
U_\mathrm{kern} = \sum_t \sum_{s \lt t} \sum_m \lambda_m \varphi_m(h_t) \varphi_m(h_s) \phi(h_t, h_s)
$$

### 6.4 Connection to the Random Fourier Feature approximation

For the Gaussian kernel, the Random Fourier Feature (RFF) approximation (Rahimi and Recht, 2007) provides:

$$
K(h_t, h_s) \approx \frac{1}{M}\sum_{m=1}^{M} \cos(\omega_m^\top h_t + b_m) \cos(\omega_m^\top h_s + b_m)
$$

where $\omega_m \sim \mathcal{N}(0, \sigma^{-2} I)$ and $b_m \sim \mathrm{Uniform}(0, 2\pi)$. This reduces the kernel evaluation to $O(T \cdot M \cdot d)$ with controllable approximation error.

### 6.5 Dense vs. gathered evaluation

Like the current $V_\phi$, the symmetric kernel can be evaluated in either dense form, at cost $O(T^2)$, or gathered form over the top $k$ sources, at cost $O(T \cdot k)$. The kernel value $K(h_t, h_s)$ itself can serve as the routing score, eliminating the need for a separate score head:

$$
\tilde{m}\_{ts} = \mathbb{1}[K(h_t, h_s) \in \mathrm{top}\text{-}k_s\lbrace K(h_t, h_{s'}) : s' \lt t\rbrace]
$$

### 6.6 Computational analysis

| Variant | Compute | Memory | Notes |
| ------- | ------- | ------ | ----- |
| Dense Gaussian | O(T^2 d) | O(T^2) | Full kernel matrix |
| RFF-approximated | O(T M d) | O(T M) | Approximate; M controls accuracy |
| Spectral learned | O(T M d + T^2 M) | O(T M) | Exact for M-rank kernels |
| Top-k gathered | O(T k d) | O(T k) | Sparse; same as current |

### 6.7 Conservativity

Symmetric kernels are automatically conservative because $V_\mathrm{kern}(h_t, h_s)$ is a well-defined scalar function of $h_t$ (with $h_s$ detached). The symmetry $K(h_t, h_s) = K(h_s, h_t)$ is not required for conservativity (since $h_s$ is always detached), but it provides a useful inductive bias: the force that $s$ exerts on $t$ is related to the force that $t$ would exert on $s$, encouraging physically meaningful interactions.

### 6.8 Advantages and risks

**Advantages:**

- **Rich mathematical theory**: kernel methods have well-understood approximation and generalisation properties.
- **Natural routing**: the kernel value itself serves as a similarity/routing score, eliminating the separate score head.
- **RFF approximation**: provides a principled path to $O(T)$ cost with controllable error bounds.
- **Mercer decomposition**: connects to the latent field approach (Alternative B) via the spectral decomposition.

**Risks:**

- **Isotropy**: Gaussian kernels are isotropic in hidden space, which may not match the anisotropic structure of learned representations. Learned kernels address this but add parameters.
- **Kernel bandwidth**: the bandwidth $\sigma$ is a critical hyperparameter. Too small gives isolated clusters; too large gives uniform interactions.
- **Expressivity vs. approximation**: the RFF approximation trades expressivity for speed; the required $M$ for a good approximation in $d = 256$ or $d = 512$ may be large.

---

## 7. Alternative D: graph-structured conservative dynamics

### 7.1 Motivation

Both the current sparse routing and the attention alternative define the interaction structure implicitly through scores or kernels. An alternative is to **explicitly learn a graph** over the token sequence and define the potential in terms of graph-theoretic operators (Laplacian, adjacency matrix).

### 7.2 Graph Laplacian potential

Given a sequence of $T$ tokens with hidden states $H = [h_1, \ldots, h_T] \in \mathbb{R}^{T \times d}$, define a learned causal adjacency matrix:

$$A_{ts} = \begin{cases} \sigma(a(h_t, h_s)) & \text{if } s \lt t \cr 0 & \text{otherwise} \end{cases}$$

where $a$ is a learned scoring function mapping token pairs to scalars and $\sigma$ is the sigmoid. The degree matrix is $D_{tt} = \sum_s A_{ts}$, and the graph Laplacian is:

$$
L = D - A
$$

The graph potential is a quadratic form over the Laplacian:

$$
U_\mathrm{graph} = \frac{1}{2} \sum_{i=1}^{d} H_{:,i}^\top L H_{:,i} = \frac{1}{2} \mathrm{tr}(H^\top L H)
$$

This can be expanded as:

$$
U_\mathrm{graph} = \frac{1}{2} \sum_t \sum_{s \lt t} A_{ts} \lVert h_t - h_s \rVert^2
$$

The force on token $t$ is:

$$
f_t = -\nabla_{h_t} U_\mathrm{graph} = -\sum_{s \lt t} A_{ts}(h_t - h_s) - \frac{1}{2}\sum_{s \lt t} \nabla_{h_t} A_{ts} \lVert h_t - h_s \rVert^2
$$

When the adjacency weights $A_{ts}$ are detached (i.e. computed from $\xi$ or `h.detach()`), the second term vanishes and the force simplifies to:

$$
f_t = -\sum_{s \lt t} A_{ts}(h_t - h_s)
$$

This is a **graph diffusion** force: each token is pulled towards its connected neighbours, weighted by the edge strength.

### 7.3 Beyond quadratic: non-linear graph potentials

The quadratic Laplacian potential can be generalised to non-linear interactions:

$$
U_\mathrm{graph} = \sum_t \sum_{s \lt t} A_{ts} \cdot \phi(h_t - h_s)
$$

where $\phi: \mathbb{R}^d \to \mathbb{R}$ is a scalar function of the displacement. Choices include:

- **Quadratic**: $\phi(r) = \frac{1}{2}\lVert r \rVert^2$ (the Laplacian case).
- **Logarithmic**: $\phi(r) = \log(1 + \lVert r \rVert^2)$ (softer, bounded gradient).
- **Plummer-softened**: $\phi(r) = -1/(\lVert r \rVert + \epsilon)$ (gravity-like).

```mermaid
flowchart LR
    H["h tokens"]
    XI["xi EMA context"]
    SCORE["score function a"]
    ADJ["adjacency A sigmoid"]
    LAP["Laplacian L"]
    POT["graph potential U"]
    FRC["force neg grad U"]

    H --> XI
    XI --> SCORE
    SCORE --> ADJ
    ADJ --> LAP
    LAP --> POT
    H --> POT
    POT --> FRC
```

### 7.4 Sparse graph construction

The adjacency matrix $A$ can be sparsified by retaining only the top $k$ edges per node:

$$
\tilde{A}\_{ts} = A_{ts} \cdot \mathbb{1}[s \in \mathrm{top}\text{-}k_s\lbrace A_{ts'} : s' \lt t \rbrace]
$$

This reduces the potential evaluation from $O(T^2 \cdot d)$ to $O(T \cdot k \cdot d)$, matching the current sparse PARF cost.

### 7.5 Graph attention networks connection

The graph potential framework subsumes Graph Attention Networks (GATs). In a GAT, the aggregation is:

$$
h_t' = \sum_{s \in \mathcal{N}(t)} \alpha_{ts} W h_s
$$

where $\alpha_{ts}$ are attention coefficients. This can be rewritten as a potential:

$$
U_\mathrm{GAT} = -\sum_t \sum_{s \in \mathcal{N}(t)} \alpha_{ts} h_t^\top W h_s
$$

with force $f_t = \sum_s \alpha_{ts} W h_s$, recovering the GAT update. The conservative constraint thus provides a principled foundation for graph neural network operations.

### 7.6 Multi-scale graph hierarchy

A powerful extension is to maintain graphs at multiple scales:

- **Fine-grained graph** ($k_1$ edges): captures local syntactic dependencies (adjacent tokens, within-phrase).
- **Coarse graph** ($k_2$ edges, different $A$): captures long-range semantic dependencies (cross-sentence, topic-level).

$$
U_\mathrm{multi} = \sum_l w_l \sum_t \sum_{s \lt t} A_{ts}^{(l)} \phi_l(h_t - h_s)
$$

where $l$ indexes the graph scale and $w_l$ are learnable scale weights.

### 7.7 Computational analysis

| Variant | Compute | Memory | Notes |
| ------- | ------- | ------ | ----- |
| Dense Laplacian | O(T^2 d) | O(T^2) | Full adjacency |
| Sparse (k edges) | O(T k d) | O(T k) | Matches current PARF |
| Multi-scale (L levels) | O(L T k d) | O(L T k) | Linear overhead per level |

### 7.8 Conservativity

With detached adjacency weights (computed from $\xi$ or `h.detach()`):

$$
f_t = -\nabla_{h_t} \sum_{s \lt t} c_{ts} \phi(h_t - h_s)
$$

where $c_{ts} = A_{ts}$ is a constant. Each term $\phi(h_t - h_s)$ is a scalar function of $h_t$ (with $h_s$ detached), so the force is conservative.

### 7.9 Advantages and risks

**Advantages:**

- **Explicit structure**: the graph is interpretable -- edges correspond to specific token-token dependencies.
- **Sparsity control**: the number of edges $k$ directly controls the compute/memory budget.
- **Multi-scale**: hierarchical graphs can capture both local and global dependencies.
- **Connection to GNNs**: enables transfer of ideas from the graph neural network literature.

**Risks:**

- **Graph learning**: learning the adjacency matrix end-to-end is challenging. Discrete graph selection is non-differentiable; continuous relaxations (sigmoid, Gumbel-softmax) add their own complexities.
- **Quadratic potential**: the Laplacian potential is inherently a spring-network model. Tokens are pulled towards their graph neighbours, which may not be expressive enough for complex language modelling.
- **Scalability**: while the sparse variant matches current PARF cost, the graph construction itself requires $O(T^2)$ score evaluations (before sparsification), unless the score function has special structure.

---

<a name="n-cm-content-xi"></a>

## 8. Alternative E: content-addressed $\xi$ pooling

**Orthogonal to A-D.** Alternatives A through D all replace the *pair*
potential: they are candidates for the $V_\phi$ slot. This one replaces the
*pooling* of §3.2 and is composable with any of them.

### 8.1 Motivation

Measured on the deployed `d=384, L=8` joint arm, the pair potential is
**3.85%** of per-token inference compute. The path from $\xi$ into
$V_\theta$ is **87.6%**, and $V_\theta$ alone holds **93.9%** of the model's
non-embedding parameters. If the context representation is the bottleneck,
no amount of work in the $V_\phi$ slot can reach it.

And the §3.2 pooling is content-independent by construction. The weight on
source $s$ depends on the distance $t-s$ and on nothing else: not on what
$h_s$ contains, not on what $h_t$ is looking for. Everything downstream is a
reshaping of whatever survived that compression.

### 8.2 The pooling is already a softmax

The §3.2 weights of channel $j$, as `causal_ema_weights` builds them with
positions counted from 0, are

$$W_j[t,s] = \frac{\alpha_j^{t-s}}{Z_t}, \qquad Z_t = \sum_{r \le t}\alpha_j^{t-r}, \qquad 0 \le s \le t,$$

and $W_j[t,s] = 0$ for $s \gt t$. This section writes them as a softmax over
the sources and reads the channel as an attention head. Their other reading,
as the solution of a recursion, is in [Appendix A](#n-cm-ema-model).

**From the ratio to the softmax.** Four steps.

**Step 1.** A power of a positive number is the exponential of a multiple of
its logarithm: $\alpha_j^{n} = e^{n \ln \alpha_j}$ for $\alpha_j \gt 0$. For
the numerator $n = t - s$, and the exponent is called the **logit** of source
$s$ at token $t$:

$$\ell_j(t,s) = (t-s)\ln\alpha_j, \qquad 0 \le s \le t.$$

**Step 2.** The numerator is then $\alpha_j^{t-s} = e^{\ell_j(t,s)}$.

**Step 3.** The normaliser, term by term with the same identity, is

$$Z_t = \sum_{r \le t} e^{\ell_j(t,r)}.$$

**Step 4.** Substitute both into the ratio:

$$W_j[t,s] = \frac{e^{\ell_j(t,s)}}{\sum_{r \le t} e^{\ell_j(t,r)}} = \mathrm{softmax}_{s \le t}\big[\ell_j(t,s)\big] = \mathrm{softmax}_{s \le t}\big[(t-s)\ln\alpha_j\big].$$

The middle equality is the definition of the softmax: for logits $x_s$ over a
set of sources, its value at source $s$ is $e^{x_s}$ divided by the sum of
$e^{x_r}$ over the set.

Sources after the token can stay in both sums with the logit $-\infty$,
because $e^{-\infty} = 0$: that is the causal mask, and it is how the code
writes it. `causal_ema_logits` returns $\ell_j(t,s)$, with $-\infty$ above the
diagonal, under the name `log_W` (the log of the weight before
normalisation), and `causal_ema_weights` returns
`exp(log_W - logsumexp(log_W))`, which is step 4 with $\ln Z_t$ computed as
the logsumexp of the logits $\ell_j(t,r)$ over $r \le t$. Computed both
ways, the weights agree to `5.6e-17`.

Since $\ln\alpha_j \lt 0$, the logit is a penalty linear in the distance. It
is zero for the token itself and falls by $\lvert \ln\alpha_j \rvert$ for each
step back, so each step back multiplies the weight by $\alpha_j$. With
$\tau_j = -1/\ln\alpha_j$, the decay length in tokens ([A.0](#n-cm-decay-length)), the logit is
$-(t-s)/\tau_j$. At $\alpha_j = 0.809$, $\tau_j = 4.7$ tokens and
$W_j[3,3] = 1/Z_3 = 0.334$, the value §8.3 quotes.

**The channel as a causal attention head.** One causal attention head of a
transformer (Vaswani et al. 2017) computes, for token $t$,

$$a(t,s) = \mathrm{softmax}_{s \le t}\left[\frac{q_t^{\top} k_s}{\sqrt{d_k}} + b(t,s)\right], \qquad q_t = W_Q h_t, \qquad k_s = W_K h_s,$$

$$o_t = W_O \sum_{s \le t} a(t,s) W_V h_s.$$

Here $q_t$ is the token's query and $k_s$ the source's key, $W_Q$, $W_K$,
$W_V$ and $W_O$ are the query, key, value and output maps, and $b(t,s)$ is an
optional position bias. The head has three parts: a logit for each pair of
token and earlier source, a softmax over the sources up to the token, which
makes the weights positive with sum one, and a weighted sum over the sources.
An EMA channel has the same three parts: the logit $\ell_j(t,s)$, the same
softmax over $s \le t$, and the sum

$$\xi_t^{(j)} = \sum_{s \le t} W_j[t,s] h_s.$$

The channel is the head with three settings: no content term ($W_Q = 0$),
the bias $b(t,s) = (t-s)\ln\alpha_j$, and the identity for $W_V$ and $W_O$.
The correspondence is one of form: each of the $K$ channels is a causal
attention head of this kind.

**The logit as a relative-position bias.** A position
bias that depends on the pair only through the distance $t-s$ is called a
relative-position bias. T5 (Raffel et al. 2020) learns one scalar for each
bucket of distances in each head. ALiBi (Press et al. 2022) fixes it to
$-m(t-s)$: linear in the distance, with a slope $m$ set per head before
training. The EMA logit is ALiBi's bias with the slope $m_j = -\ln\alpha_j$,
which is $1/\tau_j$, trained through $\alpha_j$ instead of fixed. A
transformer head adds such a bias to its content logit, the first term inside
its softmax; the EMA channel has the bias and nothing else.

**What the channel cannot do.** Without a content term the weights do not
depend on the text. Every sequence and every token gets the same profile over
distance, up to the normalisation near the start of the sequence. Such a head
cannot pick out an earlier token by what it contains, which is the limitation
§3.5 states. "Attention" here names the form only: weights from a softmax over
the sources, then a weighted sum. The selection that makes attention useful
in a transformer is what the content term adds. Two differences from a
transformer head remain after it is added (§8.3). The values are the states
themselves, with no value or output map. And the result is an input of
$V_\theta$, not an addition to the state.

**Content addressing as one more term in the logit.** Because the EMA is already a
softmax, content addressing is one more term in the same logit (§8.3):

$$w_j(t,s) = \mathrm{softmax}_{s \le t}\big[\ell_j(t,s) + c_j(t,s)\big], \qquad c_j(t,s) = \frac{q_j(h_t)^{\top} k_j(h_s)}{\sqrt{d_k}}.$$

Undo the softmax as in step 4. A sum in the logit is a product in the weight:

$$w_j(t,s) = \frac{\alpha_j^{t-s} e^{c_j(t,s)}}{\sum_{r \le t} \alpha_j^{t-r} e^{c_j(t,r)}}.$$

Each source keeps its EMA weight, multiplied by a content factor
$e^{c_j(t,s)}$, and the row is normalised again. Three things follow.

1. **The EMA model is a special case.** With $c_j = 0$ the content factor is
   one and $w_j = W_j$ exactly. §8.4 starts training there, so the
   content-addressed model begins bit-identical to the EMA model, and
   whatever the EMA model computes, the content-addressed model can compute.
2. **The distance prior stays.** Take a source $\Delta$ steps further back
   than another. The ratio of its weight to the nearer source's weight is
   $\alpha_j^{\Delta}$ times the ratio of their content factors. To outweigh
   the nearer source, its content logit must exceed the nearer one's by more
   than $\Delta / \tau_j$.
3. **The interface stays.** Each channel is still a weighted average of the
   states up to the token, with weights that sum to one, and of the same
   shape. So $V_\theta$, the integrator, the registers and the pair potential
   do not change (§8.3), and the warm start of §8.8 is exact.

A replacement would put a standard attention head in the channel's place,
with its own position scheme and its own value and output maps. The EMA model
would then not be a special case at the start, and a trained checkpoint could
not be warm-started exactly.

One property of the EMA does not carry over. Without the content term the
summary of a channel can be computed token by token from the previous summary.
With it, every earlier state must be kept (Appendix A.7).

### 8.3 The content-addressed generalisation

Write $w_j(t,s)$ for the pooling weight of channel $j$, keeping $\alpha_j$
for the learned decay. Add a content term inside the same softmax:

$$w_j(t,s) = \mathrm{softmax}_{s \le t}\left[(t-s)\log\alpha_j + \frac{q_j(h_t)^{\top} k_j(h_s)}{\sqrt{d_k}}\right], \qquad \xi^{(j)}_t = \sum_{s \le t} w_j(t,s) h_s.$$

The distance term survives as a learned prior, $\alpha_j$ remains trainable,
and the output contract `(B, T, K, d)` is unchanged -- so $V_\theta$, the
integrator, the registers and the pair potential are all untouched.

Note the mask is $s \le t$ **inclusive**: the EMA includes the current token
($W[3,3] = 0.334$ at $\alpha = 0.809$), unlike the strict $s \lt t$ mask the
pair potential uses. No row is ever fully masked, so unlike the pair case the
softmax cannot produce `NaN`.

### 8.4 Initialisation: a bilinear saddle to avoid

Setting $q$ to zero makes the content logit identically zero, so the model
is **bit-identical** to §3.2 at step 0. The tempting next step -- zero both
projections -- is a trap. The logit is bilinear, so

$$\frac{\partial (q^{\top}k)}{\partial W_q} = h_t \otimes (W_k h_s), \qquad \frac{\partial (q^{\top}k)}{\partial W_k} = (W_q h_t) \otimes h_s.$$

With both at zero **both gradients vanish**, and the optimiser never leaves
the saddle. A probe built that way would report no improvement while nothing
had ever been learned -- a null result with no bearing on the hypothesis, and
one that looks exactly like a refutation.

The fix is an asymmetric initialisation: $W_q = 0$, $W_k \sim N(0, \sigma^2)$
with $\sigma = 0.02$. The content logit is still exactly zero at step 0, but
$\partial / \partial W_q \ne 0$, so $W_q$ moves on the first step and $W_k$
unlocks on the second. Confirmed: gradient magnitudes 1.6e+03 on $W_q$ and
1.8e+02 on the decays at init, against 0.0 for both under the symmetric
initialisation.

### 8.5 Computational analysis

At $d = 384$, $K = 5$, $d_k = 48$, $T = 512$, per token per layer:

| Component | Cost | MAC |
| --------- | ---- | --- |
| Query/key projections | `2 d K d_k` | 184320 |
| Scores | `K T d_k` | 122880 |
| Weighted sum | `K T d` | already present in §3.2 |
| **Added total** | | **307200** |

Over $L = 8$ layers that is **2.46 MMAC/token against a 323.6 MMAC/token
model: +0.76%**. The weighted sum is not new -- the §3.2 implementation
already materialises a dense $(T, T)$ matrix per channel and multiplies, so
this alternative adds only the scoring.

**Memory:** $(B, K, T, T)$, which is 80 MiB per layer at $B = 16$, $T = 512$.

### 8.6 Conservativity

**Theorem.** Content-addressed $\xi$ pooling leaves the conservativity of the
force field unchanged.

**Proof.** With `causal_force` set, the pooling input is `h.detach()`, so
$\xi$ is constant with respect to $h_t$ *however it is computed*. The force is

$$f_t = -\nabla_{h_t} V_\theta(\xi, h_t),$$

and $V_\theta(\xi, \cdot)$ is a scalar function of its second argument with
$\xi$ frozen, so its gradient is by construction conservative. The argument never refers to the pooling at all. $\square$

This is a stronger statement than §4.7 needs: Alternative A required its
routing to be detached, whereas here the entire pooling already sits inside
the detached context computation. There is no new conservativity obligation.

### 8.7 Causality

The mask is $s \le t$, so no future token can reach position $t$. A local
check -- perturb all tokens at $t \ge 4$, measure $\xi$ at $t \lt 4$ --
gives a change of exactly `0.0` against a control of `7.1`.

**That check is not sufficient on its own.** A single future-perturbation
probe is precisely what certified a Fock-PARFLM checkpoint reporting 7.69
perplexity whose honest value was 258.07. The authoritative gate is
`scaf.audit(...).assert_causal()` from the SemSimula Causal Auditing
Framework, which also runs the target-relocation (honest-perplexity) and
mediation probes that a perturbation test cannot replace.

### 8.8 Warm start

Because §8.4's initialisation is exact rather than approximate, this
alternative can be added to an **already-trained checkpoint** and annealed,
instead of requiring a run from scratch. That converts the experiment from a
full training run into the compressed-decay probe shape already used twice in
this programme, at roughly an eighth of the compute, and makes the comparison
a controlled one: same checkpoint, same schedule, same step count, with the
content term as the only difference.

The checkpoint loader must be allowed to treat the new projections as
freshly initialised rather than asserting an exact key match.

### 8.9 Advantages and risks

**Advantages:**

- **Reaches the dominant path.** The only alternative here that touches the
  87.6% of compute and 93.9% of parameters downstream of $\xi$.
- **Strictly generalises §3.2.** The EMA is retained as a learned distance
  prior, not discarded; the hypothesis class strictly grows.
- **No conservativity obligation.** §8.6 holds without any detach discipline
  beyond what `causal_force` already provides.
- **Exact warm start**, hence a cheap controlled experiment.
- **Negligible cost:** +0.76% compute.
- **Composable** with Alternatives A-D, which occupy a different slot.

**Risks:**

- **Quadratic in $T$.** Though §3.2 already is, as implemented.
- **The saddle of §8.4** is a silent failure mode, and the natural
  initialisation choice walks straight into it.
- **May not be the bottleneck.** The diagnosis rests on a parameter-and-compute
  argument, not on a direct measurement of information flow. A null result
  here, unlike a null result from Alternative A, would genuinely refute it.
- **Untested.** No training run has been performed.

### 8.10 Implementation status

Implemented in `model_multixi.py` as an option on `MultiChannelXi`
(`content_route`), selected through `xi_content_route` on the config, default
off. `causal_ema_logits` is factored out of `causal_ema_weights` so the two
paths cannot drift. Verified: identity of §8.2 to `5.6e-17`, bit-identity at
initialisation to `4.4e-16`, gradient flow per §8.4, causality per §8.7.
[Gates 3](Refinement_Experiments_and_Variable_Step_Training.md#n-gates) and beyond are recorded in
[`joint_vtheta_arm/Content_Addressed_Context_Routing.md`](joint_vtheta_arm/Content_Addressed_Context_Routing.md).

In the trained ladder models (`XI_GRAD_PATH = 'live'`) the pooling input is the live state rather
than `h.detach()`; the force is still the partial in the state with the context held fixed, so
§8.6 holds for the force as stated. The mechanics of this route as trained, from an earlier state
through the context and the wells to the token's next state, are in
[`semantic_templates/How_the_Context_Reaches_the_Token.md`](semantic_templates/How_the_Context_Reaches_the_Token.md).

---

## 9. Comparison and cost analysis

![Cost and conservativity comparison](images/context_mixing_cost_comparison.png)

### 9.1 Summary table

| Mechanism | Slot | Compute | Memory | Conservative | All-to-all | Score head needed |
| --------- | ---- | ------- | ------ | ------------ | ---------- | ----------------- |
| Current: sparse V_phi (top-k) | pair | O(Tkd) | O(Tk) | Yes | No | Yes |
| A: xi-routed attention | pair | O(T^2 d) | O(T^2) | Yes | Yes | No (uses xi QK) |
| B: latent field | pair | O(T d d_z) | O(T d_z) | Yes | Yes (via field) | No |
| C: symmetric kernel (RFF) | pair | O(TMd) | O(TM) | Yes | Yes (approx.) | No (kernel is score) |
| D: graph Laplacian (sparse) | pair | O(Tkd) | O(Tk) | Yes | No (sparse) | Yes (graph scores) |
| E: content-addressed xi | **pooling** | O(T K d_k) added | O(B K T^2) | Yes (§8.6) | Yes | No (reuses the EMA softmax) |

A-D are alternatives to one another; **E occupies a different slot and
composes with any of them**. A-D govern 3.85% of measured per-token compute,
E governs the path carrying 87.6% (§8.1).

### 9.2 Expressivity ranking

From most to least expressive (capacity to represent arbitrary pairwise interactions):

1. **A: $\xi$-routed attention** -- full-rank attention matrix, non-linear kernel. Limited only by the kernel $\phi$.
2. **Current: sparse $V_\phi$** -- arbitrary non-linear interaction through the structural decomposition, but limited to top $k$ pairs.
3. **D: graph-structured** -- arbitrary graph topology, but interaction form is typically simpler (quadratic or Plummer-softened).
4. **C: symmetric kernel** -- rich kernel theory, but the RFF approximation introduces a rank $M$ bottleneck.
5. **B: latent field** -- mean-field approximation; cannot represent interactions that depend on the specific identity of the source token (only on its contribution to the field).

**E is not on this ladder.** It does not represent pairwise interactions at
all; it determines what context $V_\theta$ is conditioned on. Ranked instead
against the §3.2 pooling it replaces, it strictly dominates: the distance-only
weighting is the special case $q = 0$ (§8.3).

### 9.3 Composability

These mechanisms are **not mutually exclusive**. The total potential can combine multiple terms:

$$
U_\mathrm{total} = \sum_t V_\theta(\xi_t, h_t) + \lambda_1 U_\mathrm{sparse} + \lambda_2 U_\mathrm{field} + \lambda_3 U_\mathrm{graph}
$$

A practical hybrid could use:

- **Latent field** (Alternative B) for cheap, global context (replacing or augmenting $\xi$ EMA).
- **Sparse $V_\phi$** or **sparse graph** for fine-grained, selective interactions.
- **Per-layer specialisation**: early layers use the cheap field; later layers use sparse pairwise attention.

```mermaid
flowchart TB
    H["h hidden state"]
    FIELD["latent field z"]
    SPARSE["sparse V phi"]
    GRAPH["graph potential"]
    VT["V theta"]
    UTOT["U total combined"]
    FRC["force neg grad U"]

    H --> FIELD
    H --> SPARSE
    H --> GRAPH
    H --> VT
    FIELD --> UTOT
    SPARSE --> UTOT
    GRAPH --> UTOT
    VT --> UTOT
    UTOT --> FRC
```

---

## 10. Recommendations and roadmap

### 9.1 Immediate experiments (highest diagnostic value)

**Experiment 1: MLP $V_\phi$ (already supported).** Before exploring new mechanisms, test the MLP $V_\phi$ variant which removes the structural decomposition bottleneck. This diagnoses whether the structural $V_\phi$ architecture itself is the binding constraint.

**Experiment 2: increased top $k$.** Double the current $k$ value. If PPL improves significantly, the information bottleneck in the routing is confirmed and mechanisms providing denser mixing (A, B) become high-priority.

### 9.2 Medium-term extensions

**Experiment 3: latent field augmentation.** Add a latent field potential (Alternative B, Option B3) alongside the existing sparse $V_\phi$. This adds $O(T \cdot d \cdot d_z)$ cost (negligible for small $d_z$) and provides all-to-all mixing without replacing the proven sparse mechanism.

**Experiment 4: $\xi$-routed attention (single-head).** Replace the top $k$ routing with a single-head conservative attention potential using a dot-product kernel. This provides a direct comparison between sparse routing and attention-based all-to-all mixing at the cost of $O(T^2)$ memory.

### 9.3 Long-term research directions

**Direction 1: hierarchical graph potential.** Implement the multi-scale graph (Alternative D) with learnable adjacency, targeting interpretable token-dependency structures.

**Direction 2: hybrid field + sparse.** Use the latent field for global context (replacing the EMA $\xi$) and sparse pairwise for fine-grained retrieval, achieving the best of both worlds.

**Direction 3: per-layer mechanism selection.** Allow different layers to use different context-mixing mechanisms (e.g. field in early layers, attention in middle layers, sparse pairwise in final layers), with the selection itself learned via a gating mechanism.

### 9.4 Decision flowchart

```mermaid
flowchart TB
    START["PPL plateaus around 170"]
    MLP["Exp 1 MLP V phi"]
    TOPK["Exp 2 increase top k"]
    PPL1{"PPL improves"}
    PPL2{"PPL improves"}
    FIELD["Exp 3 add latent field"]
    ATTN["Exp 4 conservative attention"]
    GRAPH["Long term graph potential"]
    HYBRID["Long term hybrid field plus sparse"]
    DONE["Context mixing is not the bottleneck"]
    NEXT["Investigate V theta or depth"]

    START --> MLP
    START --> TOPK
    MLP --> PPL1
    TOPK --> PPL2
    PPL1 -->|Yes| DONE
    PPL1 -->|No| FIELD
    PPL2 -->|Yes| ATTN
    PPL2 -->|No| NEXT
    FIELD --> ATTN
    ATTN --> GRAPH
    ATTN --> HYBRID
```

---

## 11. References

1. Gueorguiev, D. (2026). *Semantic Simulation: A Prescriptive Lagrangian Framework for Efficient Semantic Inference*.
2. Vaswani, A., et al. (2017). "Attention is All You Need." *NeurIPS*.
3. Rahimi, A. and Recht, B. (2007). "Random Features for Large-Scale Kernel Machines." *NeurIPS*.
4. Kipf, T. N. and Welling, M. (2017). "Semi-Supervised Classification with Graph Convolutional Networks." *ICLR*.
5. Velickovic, P., et al. (2018). "Graph Attention Networks." *ICLR*.
6. Ramsauer, H., et al. (2021). "Hopfield Networks is All You Need." *ICLR*.
7. Arnol'd, V. I. (1989). *Mathematical Methods of Classical Mechanics*. Springer.
8. Kingma, D. P. and Ba, J. (2015). "Adam: A Method for Stochastic Optimization." *ICLR*.
9. Raffel, C., et al. (2020). "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer." *JMLR* 21(140).
10. Press, O., Smith, N. A., and Lewis, M. (2022). "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation." *ICLR*.

---

<a name="n-cm-ema-model"></a>

## Appendix A. The multi-channel EMA context: model and implementation

This appendix collects what the note says about the context channels of §3.2 as moving averages: the decay length, which says how far back a channel reads, the model the code computes, the textbook exponential moving average (EMA) it is compared with, the recursion that the model's weights solve, the meaning of that recursion's two coefficients, how long the two recursions differ, and the implementation. Until A.7 the channels have no content term: they are the channels of §3.2, which the content-addressed channels of §8 reduce to when their query map is zero.

**Notation.** Positions are counted from 0. One channel $j$ is fixed, with a decay $\alpha_j$ strictly between 0 and 1, and $\xi_t$ stands for $\xi_t^{(j)}$. $h_s$ is the state of token $s$ at the input of the layer. $\tau_j$ is the channel's decay length, defined in A.0.

<a name="n-cm-decay-length"></a>

### A.0 The decay length

**Definition.** The decay length of a channel with decay $\alpha_j$ is

$$\tau_j = -\frac{1}{\ln\alpha_j} = \frac{1}{\ln(1/\alpha_j)},$$

a positive number of tokens. It is the one value of $\tau$ for which $\alpha_j = e^{-1/\tau}$, so $n$ steps back multiply a weight by

$$\alpha_j^{n} = e^{-n/\tau_j}.$$

**What it measures.** Take one token $t$ and two of its sources, $s$ and $s - n$, the second $n$ tokens further back. In the weights of §3.2 the normalisation $Z_t$ is the same for both sources and cancels in their ratio:

$$\frac{W_j[t,s-n]}{W_j[t,s]} = \alpha_j^{n} = e^{-n/\tau_j}.$$

The decay length is therefore the distance in tokens over which the weight falls by the factor $e$, to 36.8% of its value. Because this is a statement about a ratio of weights and not about one weight, it holds exactly at every position and for every pair of sources, the first tokens of a sequence included. The decay length need not be a whole number. It grows with the decay, from 0 as $\alpha_j \to 0$ and without bound as $\alpha_j \to 1$, and the decay is recovered from it as $e^{-1/\tau_j}$.

**Three other lengths.** Each is a different number for the same channel, and the names should not be exchanged.

- **The half-life** is $\tau_j \ln 2$, which is 0.693 decay lengths: the distance over which the weight halves.
- **The horizon** is $1/(1-\alpha_j)$: the value $Z_t$ grows toward (A.1) and the reciprocal of the fixed gain (A.2). An average of that many states with equal weights gives its newest state the weight the settled channel gives its own. The ladder notebook prints it at start-up as `horizons`.
- **The mean lag** is $\alpha_j/(1-\alpha_j)$, the horizon less one: the average distance back of the states in the summary, taken with the settled weights.

The horizon is the longer of the two main lengths, by between half a token and one token, and for a slow channel by half a token:

$$\frac{1}{1-\alpha_j} = \tau_j + \frac{1}{2} + \frac{1}{12\tau_j} - \cdots$$

A horizon of 100 tokens and a decay length of 99.5 tokens name the same channel.

**Values,** in tokens, for the starting decays of the ladder models (A.5) and the decay 0.809 of the example in §8.3:

| decay | decay length | half-life | horizon |
| ----: | ----: | ----: | ----: |
| 0.50 | 1.44 | 1.00 | 2.00 |
| 0.75 | 3.48 | 2.41 | 4.00 |
| 0.809 | 4.72 | 3.27 | 5.24 |
| 0.95 | 19.50 | 13.51 | 20.00 |
| 0.99 | 99.50 | 68.97 | 100.00 |
| 0.995 | 199.50 | 138.28 | 200.00 |

**From the stored parameter.** The code stores one number per channel, `raw_alpha`, and the decay is its sigmoid (A.6). Writing $a_j$ for the stored number,

$$\tau_j = \frac{1}{\ln\left(1 + e^{-a_j}\right)}, \qquad \frac{1}{1-\alpha_j} = 1 + e^{a_j}.$$

The horizon is exactly one more than the exponential of the stored number, and for a slow channel the decay length is close to that exponential plus one half. The code clamps the decay into the range from `1e-6` to `1 - 1e-6` before it takes the logarithm, so the decay lengths it can represent run from 0.07 to a million tokens.

**What it is used for.**

1. **Reach.** Once the channel has settled (A.5), the nearest $n$ states, the token's own included, hold the share $1 - e^{-n/\tau_j}$ of the weight: 63.2% within one decay length, 86.5% within two, 95.0% within three and 99.0% within 4.6. At a position $t$ where it has not settled, the share is that number divided by $1 - e^{-(t+1)/\tau_j}$, for $n$ up to $t + 1$.
2. **Settling.** The gain of a channel is within 1% of its fixed gain after 4.6 decay lengths, whatever the decay (A.5).
3. **Fit to the window.** A channel settles inside a window of $T$ tokens only if its decay length is below $T/4.62$, which is 111 tokens for a window of 512 (A.5). A channel much slower than the window is close to the plain mean of the states so far (A.1).
4. **Comparing trained decays.** Decays near 1 are close as numbers and far apart as lengths: 0.990 and 0.995 differ by 0.005, and their decay lengths are 99.5 and 199.5 tokens. The derivative of $\tau_j$ with respect to $\alpha_j$ is $\tau_j^2/\alpha_j$, about 10,000 at a decay of 0.99, where a change of 0.001 in the decay moves the decay length by 11 tokens. Trained decays are best reported and compared as decay lengths.
5. **The slope of the distance penalty.** Written as a softmax, the channel has the logit $-(t-s)/\tau_j$ (§8.2), so $1/\tau_j$ is the penalty in nats for each token of distance. With the content term of §8.3 the decay length keeps this meaning and loses the first three. The weights are then set by distance and content together: a source $n$ tokens further back has the same weight when its content logit is higher by $n/\tau_j$ (§8.2), and the reach and the settling rule no longer hold (A.7).

### A.1 The model: a normalised weighted average

The channel's summary at token $t$ is the weighted average of §3.2,

$$\xi_t = \sum_{s \le t} W_j[t,s] h_s, \qquad W_j[t,s] = \frac{\alpha_j^{t-s}}{Z_t}, \qquad Z_t = \sum_{r \le t} \alpha_j^{t-r} = \frac{1 - \alpha_j^{t+1}}{1 - \alpha_j}.$$

Before normalisation the token's own state has the weight 1, and each step back multiplies the weight by $\alpha_j$. $Z_t$ is the total of those weights; its last form is the sum of a geometric series. It is 1 at $t = 0$ and grows toward $1/(1-\alpha_j)$. Dividing by it makes the weights of every row sum to one, so $\xi_t$ is an average of states at every position, the first included.

Two limits bracket the model (module header of `model_multixi.py`). As $\alpha_j \to 0$, $Z_t \to 1$ and $\xi_t = h_t$: the channel holds the token's own state. As $\alpha_j \to 1$, $Z_t \to t + 1$, every weight is $1/(t+1)$ and $\xi_t$ is the plain mean of the states so far. That is the causal cumulative mean, the single context of the SPLM that the multi-channel model extends.

### A.2 The textbook EMA with a fixed gain

The textbook EMA is defined by a recursion with constant coefficients, started from zero. Write $\eta_t$ for its summary, to keep it apart from the model's $\xi_t$:

$$\eta_t = \alpha_j \eta_{t-1} + (1 - \alpha_j) h_t, \qquad \eta_{-1} = 0.$$

Unrolled, it is a weighted sum of the states with the weights $(1-\alpha_j)\alpha_j^{t-s}$:

$$\eta_t = (1 - \alpha_j) \sum_{s \le t} \alpha_j^{t-s} h_s.$$

These weights sum to $(1-\alpha_j) Z_t$, which is $1 - \alpha_j^{t+1}$ and so below one. The missing $\alpha_j^{t+1}$ is the weight the recursion still holds on its zero starting value, so early in a sequence $\eta_t$ is pulled toward zero. The model's weights are these weights divided by their sum:

$$\xi_t = \frac{\eta_t}{1 - \alpha_j^{t+1}}.$$

This division is the bias correction that Adam applies to its moment estimates (Kingma and Ba 2015). At every position the fixed-gain summary is the model's summary scaled down by $1 - \alpha_j^{t+1}$. The two point in the same direction and differ in size, and the difference fades as $\alpha_j^{t+1}$ goes to zero (A.5).

The code computes the model of A.1. It does not run the fixed-gain recursion anywhere. The fixed-gain EMA is the form the model tends to after the first few decay lengths, and for a slow channel that can be longer than the context window (A.5).

### A.3 The recursion the model's weights solve

The model is itself the exact solution of a recursion, of the same shape as A.2's and with coefficients that change along the sequence. Four steps.

**Step 1: $\xi_t$ as one fraction.** All the weights in the sum that defines $\xi_t$ share the denominator $Z_t$, so

$$\xi_t = \frac{N_t}{Z_t}, \qquad N_t = \sum_{s \le t} \alpha_j^{t-s} h_s.$$

$N_t$ is the numerator of that fraction: the states weighted by $\alpha_j^{t-s}$ before normalisation.

**Step 2: a recursion for each sum.** Take the term $s = t$ out of $N_t$ and factor one $\alpha_j$ out of the rest:

$$N_t = h_t + \alpha_j \sum_{s \le t-1} \alpha_j^{t-1-s} h_s = \alpha_j N_{t-1} + h_t, \qquad N_0 = h_0.$$

$Z_t$ is the same sum with every state replaced by 1, so

$$Z_t = \alpha_j Z_{t-1} + 1, \qquad Z_0 = 1.$$

**Step 3: substitute.** Step 1 at $t-1$ gives $N_{t-1}$ as $Z_{t-1} \xi_{t-1}$, so

$$\xi_t = \frac{\alpha_j N_{t-1} + h_t}{Z_t} = \frac{\alpha_j Z_{t-1}}{Z_t} \xi_{t-1} + \frac{1}{Z_t} h_t.$$

**Step 4: simplify the first coefficient.** The recursion for $Z_t$ gives $\alpha_j Z_{t-1}$ as $Z_t - 1$, so the first coefficient is $1 - 1/Z_t$. Writing $\lambda_t = 1/Z_t$,

$$\xi_t = (1 - \lambda_t) \xi_{t-1} + \lambda_t h_t, \qquad \lambda_t = \frac{1}{Z_t} = \frac{1 - \alpha_j}{1 - \alpha_j^{t+1}}.$$

At $t = 0$ the coefficient $\lambda_0$ is 1, so $\xi_0 = h_0$ whatever $\xi_{-1}$ is taken to be: the recursion needs no starting value.

### A.4 The two coefficients: the gain and the share kept

The recursion of A.3 has two coefficients. $\lambda_t$ multiplies the new state $h_t$ and is called the **gain**. $1 - \lambda_t$ multiplies the previous summary and is the share of it that is kept. The fixed-gain recursion of A.2 has the same two places, and they hold $1 - \alpha_j$ and $\alpha_j$. So the two recursions have one form and differ in one respect: the fixed-gain EMA uses the gain $1 - \alpha_j$ at every position, and the model uses a gain that depends on the position.

**The name.** Rearranged, the recursion reads

$$\xi_t = \xi_{t-1} + \lambda_t \left(h_t - \xi_{t-1}\right).$$

The summary moves toward the new state by the fraction $\lambda_t$ of the gap between them. This is the form of the update in a Kalman filter, where the factor in that place is the Kalman gain. The model's gain is the one that keeps the summary an exact weighted least-squares fit: $\xi_t$ is the vector $x$ that minimises

$$\sum_{s \le t} \alpha_j^{t-s} \lVert h_s - x \rVert^2,$$

since setting the gradient in $x$ to zero gives $x = N_t / Z_t$. In recursive least squares $\alpha_j$ is called the forgetting factor, and $1/Z_t$ is the gain of that estimator when it fits a constant. The fixed gain $1 - \alpha_j$ is its limit at large $t$.

**Which Kalman filter.** The recursion is the Kalman filter of one model, exactly. A constant vector $x$ is observed at each position as $h_t = x + v_t$, with noise $v_t$ of variance $r$ in each coordinate, and nothing is known about $x$ beforehand. Before each observation the filter divides its error variance $P$ by $\alpha_j$, which discounts what it has learned so far: a fading memory. One step is

$$P_t^{-} = \frac{P_{t-1}}{\alpha_j}, \qquad g_t = \frac{P_t^{-}}{P_t^{-} + r}, \qquad P_t = (1 - g_t) P_t^{-},$$

where $P_t^{-}$ is the variance before the observation at position $t$ and $g_t$ is the Kalman gain. The three relations give $g_t = P_t / r$ and

$$\frac{r}{P_t} = \alpha_j \frac{r}{P_{t-1}} + 1,$$

the recursion of $Z_t$ in A.3. With nothing known beforehand the ratio $r / P$ is zero before the first token, so it equals $Z_t$ at every position, and the Kalman gain $g_t$ is the model's gain $\lambda_t$.

- **The gain is also the filter's uncertainty.** The error variance is $P_t = r \lambda_t$. In units of the noise variance it equals the gain: 1 at the first token, falling toward $1 - \alpha_j$.
- **The channels are a bank of such filters,** one per forgetting factor.

**It is not the filter of a random walk.** The usual model behind a moving average is a level that drifts: a random walk whose step has variance $q r$ at each position, observed in the same noise. Its filter adds $q r$ to the variance where the fading memory divides by $\alpha_j$. Its gain also starts at 1 and settles at a constant, which is $1 - \alpha_j$ when $q = (1 - \alpha_j)^2 / \alpha_j$. The fixed-gain EMA of A.2 is that filter at its steady state. In between, the two gains differ. At position 1, the second token, they are

$$g_1^{\text{walk}} = \frac{1 - \alpha_j + \alpha_j^2}{1 + \alpha_j^2}, \qquad \lambda_1 = \frac{1}{1 + \alpha_j},$$

0.600 against 0.667 at $\alpha_j = 0.5$.

**What the reading does not say.** The decays are trained on the language-model loss, not derived from a noise model. The reading names the estimator a channel computes and says nothing about how the states are distributed. It holds only without the content term (A.7).

**The gain is the token's own weight.** $\xi_{t-1}$ is built from $h_0, \ldots, h_{t-1}$ only, so $h_t$ enters $\xi_t$ only through the term $\lambda_t h_t$. Its weight in the average is therefore $\lambda_t$, which is $W_j[t,t] = 1/Z_t$.

**One number depends on the position.** Both coefficients change with $t$, but they sum to one, so the share kept is fixed by the gain. As $\alpha_j^{t+1}$ goes to zero the gain falls from 1 toward $1 - \alpha_j$, and the share kept rises from 0 toward $\alpha_j$.

**Values.** At $\alpha_j = 0.809$, the decay of the example in §8.3, the fixed gain is 0.191 and the fixed share kept is 0.809. The model's coefficients are:

| position<br> $t$ | decay to the power of the position plus one<br> $\alpha_j^{t+1}$ | gain<br> $\lambda_t$ | share kept<br> $1 - \lambda_t$ | gain over the fixed gain<br> $\lambda_t / (1 - \alpha_j)$ |
| -------: | ------: | ----: | ----: | ----: |
| 0 | 0.809 | 1.000 | 0.000 | 5.24 |
| 1 | 0.654 | 0.553 | 0.447 | 2.89 |
| 2 | 0.529 | 0.406 | 0.594 | 2.13 |
| 3 | 0.428 | 0.334 | 0.666 | 1.75 |
| 21 | 0.009 | 0.193 | 0.807 | 1.01 |

The gain at position 3 is the weight $W[3,3] = 0.334$ that §8.3 quotes for the inclusive mask. Early in the sequence the model gives the new state much more weight than the fixed-gain EMA does: 5.2 times as much at position 0 and 1.75 times at position 3. A row for an early token has few states to share the weight, and the weights must sum to one, so the token's own state takes a large share, all of it at position 0. The fixed-gain EMA gives the new state 0.191 at every position and leaves $\alpha_j^{t+1}$ of the weight on its zero starting value.

### A.5 How long the two recursions differ

The ratio of the model's gain to the fixed gain is

$$\frac{\lambda_t}{1 - \alpha_j} = \frac{1}{1 - \alpha_j^{t+1}} = \frac{1}{1 - e^{-(t+1)/\tau_j}},$$

the same factor that separates the two summaries (A.2). It is within a fraction $\varepsilon$ of one when $\alpha_j^{t+1} \le \varepsilon/(1+\varepsilon)$, that is, when

$$t + 1 \ge \tau_j \ln\frac{1+\varepsilon}{\varepsilon}.$$

For $\varepsilon$ of 1% the logarithm is $\ln 101 = 4.62$. Measured in decay lengths ([A.0](#n-cm-decay-length)) the answer does not depend on the decay: the gain of any channel is within 1% of its fixed gain after 4.6 decay lengths. At $\alpha_j = 0.809$ the decay length is 4.72 tokens and the condition is $t + 1 \ge 21.8$. The gain is within 1% from position 21 on, about 4.5 decay lengths in: the ratio is 1.012 at position 20 and 1.0095 at position 21.

For a slow channel 4.6 decay lengths is a long way. The ladder models start from the decays below (`xi_alpha_inits` in [`train_fock.py`](../notebooks/conservative_arch/scaleup/train_fock.py)) and train on windows of 512 tokens:

| decay | decay length in tokens | first position with the gain within 1% of the fixed gain | gain over the fixed gain at position 511 | sum of the fixed-gain weights at position 49 |
| ----: | ----: | ----: | ----: | ----: |
| 0.50 | 1.4 | 6 | 1.000 | 1.000 |
| 0.75 | 3.5 | 16 | 1.000 | 1.000 |
| 0.95 | 19.5 | 89 | 1.000 | 0.923 |
| 0.99 | 99.5 | 459 | 1.006 | 0.395 |
| 0.995 | 199.5 | 920 | 1.083 | 0.222 |

The channel with decay 0.99 reaches its fixed gain only near the end of the window, and the channel with decay 0.995 does not reach it inside the window. A channel settles inside a window of $T$ tokens only if its decay length is below $T/4.62$. For $T = 512$ that is 111 tokens, a decay of 0.991.

The last column shows what the fixed-gain EMA would do to the slow channels. At position 49 its summary would be the model's summary scaled to 0.395 or 0.222 of its size, and the scale would keep changing along the window. With the model's weights the summary is an average of states at every position, and a channel much slower than the window is close to the plain mean of the window so far (A.1).

The decays are trained, so the trained values differ from these starting values. The rule of 4.6 decay lengths holds for any value.

### A.6 As implemented

The channels are computed by `MultiChannelXi` in [`model_multixi.py`](../notebooks/conservative_arch/multixi/model_multixi.py), in the branch of its `forward` without a query map.

- **Decays.** The module stores one number per channel, `raw_alpha`, and the decay is its sigmoid, so it stays strictly between 0 and 1. The starting values come from `alpha_inits`, and the decays are trained unless `learnable` is off.
- **Log-weights.** `causal_ema_logits` returns a $(T, T)$ matrix whose entry for token $t$ and source $s$ is $(t-s)\ln\alpha_j$ when $s \le t$ and $-\infty$ when $s \gt t$. The decay is clamped into the range from `1e-6` to `1 - 1e-6` before the logarithm.
- **Normalisation.** `causal_ema_weights` returns `exp(log_W - logsumexp(log_W))`, row by row: the division by $Z_t$ of A.1, done in log space. The module header gives the reason, that the log-space form is stable for decays near 0 and near 1. The exponential of a logit minus the log of the summed exponentials is a softmax over the sources, which is where §8.2 starts.
- **Summaries.** For each channel the $(T, T)$ weight matrix multiplies the states, which gives all $T$ summaries of the sequence at once. The $K$ results are stacked to the shape `(B, T, K, d)`.

Neither recursion is run. The matrix form costs $O(T^2 \cdot K \cdot d)$ per layer. The recursion of A.3 would cost $O(T \cdot K \cdot d)$ and would carry a state of fixed size per channel, the previous summary and the position. For a whole sequence the matrix form is one product per channel, and the recursion is a loop of $T$ steps. Part A of [`bench_inference.py`](../notebooks/conservative_arch/scaleup/debug/bench_inference.py) computes the channels both ways: by the matrix, and by the recursion for $N_t$ of step 2 divided by the closed form of $Z_t$. It asserts that the two agree to `1e-9` in double precision and times them.

Decoding one token at a time is where a state of fixed size would pay. The repository's token-by-token decoder ([`incremental_decoder.py`](../notebooks/conservative_arch/parf/incremental_decoder.py)) does not use the recursion either. It keeps the earlier states of every layer in a cache and applies the same softmax over them, with or without the content term.

### A.7 With the content term there is no recursion

Step 2 of A.3 is what makes the recursion possible: row $t$ of the weights is row $t-1$ rescaled by one number, $\alpha_j Z_{t-1}$ over $Z_t$, with the token's own weight appended. With the content term of §8.3 each weight also carries the factor $e^{c_j(t,s)}$, which depends on the token's query $q_j(h_t)$. Each new token reweights every earlier state, so row $t$ is not a rescaling of row $t-1$, $\xi_t$ cannot be computed from $\xi_{t-1}$, and every earlier state must be kept, as in a transformer's key-value cache.

So A.1 to A.5 describe the pooling only with the content term off ($W_q = 0$). That is the case for the models trained before the content term existed, for a content-addressed model at initialisation (§8.4), and for the arms of the [pair_force_without_content](pair_force_without_content/README.md) series, which train with the content term switched off. Models trained with content-addressed channels, SR2 among them ([00_Context_Channels_Without_the_Content_Term.md](pair_force_without_content/00_Context_Channels_Without_the_Content_Term.md), §4), have the content term on. For them neither recursion describes the pooling. The distance term of A.1 remains inside the softmax as a prior over distance (§8.2), and the weights are set by it and the content term together.

In training the content term changes little in cost: the implementation of A.6 already builds the full $(T, T)$ matrix, so only the scores are new (§8.5). The difference that remains is in decoding one token at a time, where a channel without the content term could carry a summary of fixed size and a channel with it must keep every earlier state.

---

**Document history:**

| Date | Change |
| ---- | ------ |
| 2026-06-26 | Initial version. |
