# 5. The Stack Walk: From Tokens to the Loss

**What this file is.** The forward pass of SR2-NP-L8 around the layer step: the embedding and the per-token mass, the loop over eight layer steps, what `_fock_layer_step` does before and after the token dynamics, the output head and the loss. File 6 opens the layer step itself. Section 5.5 measures what the register path costs and what it does in this arm.

## 5.1 Embedding, mass and friction

```python
h0 = model._embed(x)                     # E(x) + P[:T]                         (B, T, 384)
m_b = self.compute_mass(x)               # per-token mass                        (B, T, 1)
gamma, dt = self.gamma, cfg.dt           # 0.1 (fixed), 1.0
```

- **The embedding** ([`model_parf.py`](../../../notebooks/conservative_arch/parf/model_parf.py), line 1058) is the token embedding `E` ($50{,}257 \times 384$, an `nn.Embedding`) plus a learned positional table `P` ($1{,}024 \times 384$, of which the first 512 rows are used).
- **The mass** (line 1043, `mass_mode = 'logfreq'`) is per token, from the token's surprisal $s(x) = -\log p(x)$ under the corpus's unigram frequencies, read from a file into a buffer:

$$
m(x) = \mathrm{softplus}\left( b_m + \alpha s(x) \right) + 10^{-3}, \qquad \alpha = \mathrm{softplus}(a),
$$

  with $b_m$ (`raw_m_bias`) and $a$ (`raw_logfreq_alpha`) learned. Rare tokens are heavier. The mass enters every substep, as $\omega^{2} = \kappa / m$ in the exact flow and as $\Delta t / m$ in the kick, and it is learned, which is why the oscillator coefficients have a backward pass ([eigensolves_optimization/03](../../productization/eigensolves_optimization/03_The_Mode_Solve_in_the_Layer_Step.md), §3.4).
- **The friction** $\gamma = 0.1$ is fixed (`FIXED_GAMMA`): `self.gamma` returns `torch.full((), 0.1)` and `raw_gamma` has no gradient.
- **The step length** is $\Delta t = T / L = 8 / 8 = 1$: the ladder holds the total integration time $T = 8$ fixed and divides it among the layers (`LADDER_T`, `LADDER_DT = None`).

## 5.2 The loop

`FockMultiXiPARFLM._stack_forward` ([`model_fock_parf_multixi.py`](../../../notebooks/conservative_arch/parf/model_fock_parf_multixi.py), line 733), condensed for SR2-NP-L8 (no per-layer flow substeps, no variable step count):

```python
r, salience = self._init_registers(B, h0.device)    # (B, 1, 32, 384), (B, 1, 32): one bank for every position
h = h0
h_prev = h0                                          # zero velocity into layer 0
self._in_stack_forward = True
for j_walk in range(8):
    ell = j_walk
    self._stack_j = j_walk
    if cfg.use_layer_checkpoint and torch.is_grad_enabled():
        h_new, h_prev_out, r, salience = torch.utils.checkpoint.checkpoint(_ckpt_step, h, h_prev, r, salience,
                                                                            m_b, gamma, use_reentrant=False)
    else:
        h_new, h_prev_out, r, salience = self._fock_layer_step(h, h_prev, r, salience, m_b, gamma, dt, layer_idx=ell)
    h_prev = h_prev_out
    h = h_new
self._in_stack_forward = False
return h, None
```

**The state carried between layers** is the pair $(h, h_{\mathrm{prev}})$ and the register state. The pair encodes a velocity: the step decodes $v = (h - h_{\mathrm{prev}}) / \Delta t$ on entry and encodes its outgoing velocity as $h_{\mathrm{prev,out}} = h_{\mathrm{new}} - \Delta t v_{\mathrm{new}}$ on exit (`decode_velocity`, `encode_velocity` in [`cfc_baoab.py`](../../../notebooks/conservative_arch/parf/cfc_baoab.py), lines 1173 and 1179). The integrator therefore carries a true velocity through a state signature, $(h, h_{\mathrm{prev}})$, that the older Verlet step, the checkpoints and the inference path all share. Layer 0 starts at rest, $h_{\mathrm{prev}} = h_0$.

**Checkpointing** wraps each layer step as described in [file 4](04_Memory_Checkpointing_and_Precision.md), §4.2. The test is `torch.is_grad_enabled()`, not `self.training`, because the evaluation runs this forward pass in eval mode with grad mode on (file 4, §4.5), and gating on the mode would silently turn checkpointing off there.

```mermaid
flowchart LR
    X["tokens x<br/>(16, 512)"] --> EMB["E(x) + P<br/>h0 (16, 512, 384)"]
    X --> MASS["mass m(x)<br/>(16, 512, 1)"]
    EMB --> L0["layer step 0<br/>(h, h_prev) = (h0, h0)"]
    MASS --> L0
    REG["registers: register_embed<br/>(16, 1, 32, 384)"] --> L0
    L0 -->|"h, h_prev, r, salience"| L1["layer steps 1 .. 7<br/>same code, layer index and depth code change"]
    L1 --> HL["h_L (16, 512, 384)"]
    HL --> HEAD["lm_head + out_bias<br/>logits (16, 512, 50257)"]
    HEAD --> CE["cross-entropy"]
    HL --> VREG["V_theta regulariser<br/>on xi(h_L, detached)"]
    L0 -. "repulsion term per layer" .-> REP["register repulsion"]
    L1 -.-> REP
    CE --> LOSS["loss"]
    VREG --> LOSS
    REP --> LOSS
```

## 5.3 One Fock layer step

`_fock_layer_step` (line 433) is reached through the depth-routing wrapper of `install_aniso_depth_routing`, which first calls `V_theta.set_active_layer(layer_idx)`: the context potential's well generator is shared by all layers, and each layer adds its own learned code to the context (`depth_code`, $8 \times 5 \times 384$) before the wells are generated. For SR2-NP-L8 (`fock_version = 'v2'`, `prefix_causal_registers = True`, no reverse channel) the step does, in order:

1. **Register creation** (lines 500 to 508). Each of the 32 registers holds, at every position $t$, a state built only from tokens $1, \dots, t$. The creation gate's `forward_prefix` ([`model_fock_parf_v2.py`](../../../notebooks/conservative_arch/parf/model_fock_parf_v2.py), line 550) scores every token against every register (queries from the register state, `einsum("btmd,mdk->btmk", r_state, W_Q)`; keys from the token states, one key map per register, `einsum("btd,mdk->btmk", h_tokens, W_K)`; normalised queries and keys with a learned per-register scale) and reads out a prefix-causal average of the values `W_V(h)`, with a cumulative softmax over positions. The new bank blends old and new by the salience, $r \leftarrow s r + (1 - s) \mathrm{readout}$, and the salience moves towards the readout's largest attention weight, $s \leftarrow \tfrac{1}{2} s + \tfrac{1}{2} \alpha_{\max}$. At layer 0 the salience starts at 1 (`LADDER_SALIENCE_INIT`), so the readout has no effect there and the bank stays the learned initial content; from layer 1 on, the bank is a full $(B, T, 32, 384)$ tensor, one bank per position.
2. **The active mask** (`_active_mask`): a register is active while its salience is above 0.005 (`register_salience_threshold`).
3. **The token dynamics** (line 523): `super()._layer_step_ex(h, h_prev, m_b, gamma, dt, layer_idx)`, the BAOAB step of [file 6](06_Inside_the_Layer_Step.md). With prefix-causal registers the registers are not appended to the token state, so the step sees the tokens only.
4. **The repulsion term** (line 556), in training mode only: $0.05$ times the mean squared cosine between distinct active registers at the last position, appended to `model._repulsion_terms`.
5. **The reverse channel** (line 569) would add a non-conservative force from the registers to the tokens; it is off (`REVERSE_CHANNEL = False`, `self.reverse_ch is None`), so this block is skipped.
6. **Destruction** (line 650): a small network per layer reads the bank and lowers the salience of active registers, $s \leftarrow s (1 - g_{\mathrm{destroy}})$.

The step returns $(h_{\mathrm{new}}, h_{\mathrm{prev,out}}, r, s)$.

## 5.4 The head and the loss

After the eighth step, the training loss of Cell 6 (`forward_with_vreg` plus the repulsion):

- **Logits**: `lm_head(h_L) + out_bias`, an untied $384 \times 50{,}257$ matrix (`TIE_EMBEDDINGS = False`) and an output bias initialised to the log unigram frequencies (`USE_OUTPUT_BIAS`), so that the dynamics need not carry the frequency prior.
- **Cross-entropy** of the next token, a mean over the micro-batch's 8,192 tokens.
- **The $V_{\theta}$ regulariser**: the context potential at the final states, with the context built from the detached final states, `V_theta(xi_module(h_L.detach()), h_L)`, squared and averaged, times $\lambda_V = 10^{-2}$. It keeps the potential's scale bounded; its gradient reaches the wells' parameters and, through $h_L$, the stack.
- **The Fock regulariser**: $-\lambda_F \sum_k \log(\alpha_k + 10^{-6})$ on the five context channels' decay parameters, $\lambda_F = 5 \times 10^{-3}$. Channel $k$ weights the token $t - s$ steps back by $\alpha_k^{s}$ (normalised), so $\alpha_k \to 0$ would make it see the current token only; the term grows without bound there and keeps every channel's memory open.
- **The repulsion**: the mean of the eight per-layer terms, drained from the model by `pop_repulsion_loss()`.

## 5.5 The register path in SR2-NP-L8: what it costs and what it does

**It never reaches the logits.** With prefix-causal registers the token step does not see the registers (§5.3, item 3), and the only path from the registers back to the tokens, the reverse channel, is off. The logits of SR2-NP-L8 are therefore a function of the token path alone. An inference-only switch skips the register computation when nothing reads it (`skip_unread_registers`, unset by default); training and the evaluation in Cell 6 compute it in full.

**What it costs.**

- **Memory, checkpointing off**: 945 MiB of the 2,487 MiB the backward pass needs per window, 38% ([file 4](04_Memory_Checkpointing_and_Precision.md), §4.1); about 126 of every layer step's 294 MiB.
- **Memory, checkpointing on**: the register bank is 24 of the 25.6 MiB each segment keeps per window, 94% (file 4, §4.3).
- **Time**: the step accounting puts the register creation and the glue around the step at 42 ms of the 879 ms estimated for a micro-batch's forward and backward passes, 4.8%, all of it in the forward pass ([eigensolves_optimization/02](../../productization/eigensolves_optimization/02_Where_the_Training_Step_Goes.md)). That accounting ran without the repulsion term, so the register path's own backward pass is not in it.
- **Parameters**: the creation gate (1,720,352), the destruction gates (197,640) and the registers' initial content (12,288), 1,930,280 of the model's 76,594,057 parameters, 2.5%. None of them affects the logits, so at inference SR2-NP-L8 computes with 74,663,777.

**What it does: the repulsion term's gradient.** The repulsion term is the register path's only contribution to the loss. Its gradient reaches the token path, because the creation gate's keys read the token states $h$ without detaching them, and so reaches every parameter upstream of $h$. `debug/layer_step_anatomy.py`, mode `accum`, reading 4, measures it at the final checkpoint on four validation windows: the gradient of the repulsion term alone, per clip group, against the gradient of the whole loss.

| clip group | repulsion term alone | whole loss |
| --- | ---: | ---: |
| `V_theta` | 5.3e-05 | 0.666 |
| `lm_head` | 0 | 0.404 |
| `depth_code` | 4.0e-05 | 0.315 |
| `xi_module` | 1.5e-05 | 0.312 |
| `E` | 5.1e-05 | 0.180 |
| `P` | 6.8e-05 | 0.172 |
| creation gate | 2.3e-05 | 2.3e-05 |

The term's value is $4.9 \times 10^{-7}$: the registers are nearly orthogonal already. On the parameters that produce the logits its gradient is about $10^{-4}$ of the loss's, and on the creation gate it is the whole gradient. In SR2-NP-L8 the register path therefore holds about two fifths of the activation memory and a few percent of the step time, and acts on training through a gradient four orders of magnitude below the rest. Removing it would change the arm only through that gradient; it would still be a different arm, and whether its perplexity moves is a training question, not settled here.
