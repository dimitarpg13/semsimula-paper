# How a Detached Context Starves the Gen 1 SPLM: It Passes State Forward but Cannot Learn What to Pass

**What this is.** An account of what the detached context of the first-generation SPLM does and does not do. It covers the forward pass and the training gradient, the derivation of the term the detach removes, a measurement on one Dyck string, the code, and the same cut in Gen 3. It expands §2.6 of [The_Dyck_Test_of_the_Gen1_SPLM.md](The_Dyck_Test_of_the_Gen1_SPLM.md), where the two trained-context arms measure what the cut costs on a task.

**Status 2026-12-16: mechanism derived (§3) and measured exactly on one string with random weights (§5). Its cost on a task is measured.** With the training path restored, the deep-test top accuracy rises from 0.833 to 0.979 for R6.h.1 and from 0.783 to 0.908 for the SARF-faithful SPLM (§6.2 of the Dyck note). On the trained models, the dropped term is as large as the gradient training follows or larger, and following it from where as-built training ended lowers the loss at once, while the as-built gradient has almost nothing left to give ([The_Writing_Gradient_Tests.md](The_Writing_Gradient_Tests.md)).

## Contents

- [1. The short answer](#1-the-short-answer)
- [2. The Gen 1 step, and three ways to take its force](#2-the-gen-1-step-and-three-ways-to-take-its-force)
- [3. What training computes, and what it leaves out](#3-what-training-computes-and-what-it-leaves-out)
- [4. When writing for oneself is enough, and when it is not](#4-when-writing-for-oneself-is-enough-and-when-it-is-not)
- [5. Measured on one string](#5-measured-on-one-string)
- [6. The same cut in Gen 3, and what removing it did](#6-the-same-cut-in-gen-3-and-what-removing-it-did)
- [7. Would a transformer starve the same way?](#7-would-a-transformer-starve-the-same-way)
- [8. Open questions](#8-open-questions)
- [9. Files](#9-files)

## 1. The short answer

Two statements hold for every leak-fixed Gen 1 SPLM: every class run with `causal_force = True`, and the original SPLM with its mean taken over detached embeddings, as in the Dyck test.

1. **The forward pass carries state forward.** Each position's context is a causal average of the earlier states (in the original SPLM, of the earlier embeddings), and the potential reads it at every integration step. A later position's state therefore depends on every earlier input. Figure 1, top row, as-built panel: every cell below the diagonal is nonzero.
2. **Training cannot shape what is carried.** The context is computed from *detached* copies of the states. To the training gradient, the context is a constant handed in from outside. So the loss at a later position has exactly zero gradient into anything an earlier position computes. Figure 1, bottom row, as-built panel: only the diagonal is left.

The model is a reader that learns, fed by writers that are never told what to write:

- The parameters learn to *read* whatever ends up in the context.
- What ends up there is whatever each earlier position computed for its *own* next-token prediction.
- Nothing in training asks an earlier position to write something for the benefit of a later one.

The detach was the fix of a real bug (§2.2). It made the force correct and, as a side effect, cut the training path between positions. The two can be separated: the live context of §2.3 has the same forward pass, value for value, and the exact gradient.

### 1.1 An analogy

People in a queue answer one question each. Before answering, each reads a board on which everyone before them has pinned a note. Each person is graded on their own answer only, and the grade treats the board as a given. Nobody's grade ever reflects how useful their note was to the people after them.

The people get good at reading boards. The notes are written for the writer. If a later person needs a fact that nobody before them had a reason to note down for themselves, it is not on the board.

## 2. The Gen 1 step, and three ways to take its force

### 2.1 The step

Positions are $t = 0, \dots, T - 1$; the integration steps are $k = 0, \dots, L - 1$ ($L = 8$ here). Position $t$ has a state $h_{t}^{(k)}$ and a velocity $v_{t}^{(k)}$ in $\mathbb{R}^{d}$. They start from the input embedding $e_{t}$ (token plus position) and zero velocity.

In the SARF-faithful SPLM (book §15) the context of position $t$ at step $k$ is the causal mean of the current states. SARF itself names the attractive and repulsive force between structures that the PARF force induces, not a model; this model is named for recomputing its context along the trajectory, as that force's reinforcement field evolves. Its context is

$$
\xi_{t}^{(k)} = \sum_{s \le t} w_{ts} h_{s}^{(k)}, \qquad w_{ts} = \frac{1}{t + 1}.
$$

The step is a damped semi-implicit Euler step with mass $m$, damping $\gamma$ and step size $\Delta t$:

$$
v_{t}^{(k+1)} = \frac{v_{t}^{(k)} + \Delta t f_{t}^{(k)} / m}{1 + \Delta t \gamma}, \qquad h_{t}^{(k+1)} = h_{t}^{(k)} + \Delta t v_{t}^{(k+1)},
$$

with the force the gradient of a learned scalar potential $V_{\theta}$ in the state, at the position's own context:

$$
f_{t}^{(k)} = - \frac{\partial V_{\theta}(\xi, h)}{\partial h} \bigg|_{\xi = \xi_{t}^{(k)}, \ h = h_{t}^{(k)}}.
$$

The logits at $t$ are $h_{t}^{(L)} E^{\top}$ (tied embeddings). The loss at $t$, written $\ell_{t}$, is the cross-entropy of the next token, and training lowers $\mathcal{L} = \sum_{t} \ell_{t}$.

The context is the **only** path between positions: the potential, the mass and the damping act on one position at a time. The Gen 1 classes differ only in how the context is computed:

| class | context | when |
| --- | --- | --- |
| SPLM (original; the book's fixed-context form) | causal mean of the input embeddings | once, before the first step |
| SARF-faithful SPLM | causal mean of the current states | at every step |
| R6.h.1 | four exponential moving averages of the current states | at every step |
| R6.e | four Legendre (LegT) coefficients of the current states | at every step |
| R6.i | four diagonal state-space (S4D) modes of the current states | at every step |

Each is a causal linear map of earlier states, so what follows holds for every class with $w_{ts}$ replaced by that map's kernel.

### 2.2 The leak, and its fix by detaching

The force is computed with automatic differentiation: sum the potential over positions and differentiate with respect to the states. If the context is built from the same states, that derivative is a *total* one:

$$
\frac{\partial}{\partial h_{s}} \sum_{t} V_{\theta}(\xi_{t}, h_{t}) = \partial_{h} V_{\theta}(\xi_{s}, h_{s}) + \sum_{t \ge s} w_{ts} \ \partial_{\xi} V_{\theta}(\xi_{t}, h_{t}).
$$

The first term is the intended force. The second is a push on position $s$ from every *later* position $t$ whose context contains $h_{s}$. The forward pass then looks into the future. This leak was found on 2026-04-30; its mechanism and the size of its effect are in [../Causal_Leak_in_SPLM_Integrate_Bug_and_Fix.md](../Causal_Leak_in_SPLM_Integrate_Bug_and_Fix.md).

The fix builds the context from `h.detach()`. In the SARF-faithful SPLM ([`sarf_variant/model_sarf.py`](../../notebooks/conservative_arch/sarf_variant/model_sarf.py), lines 152 to 164; `causal_force` is `True` by default):

```python
for _ in range(cfg.L):
    xi_input = h.detach() if cfg.causal_force else h
    xi_now = causal_cumulative_mean(xi_input)
    # (four lines that record the trajectory, omitted)
    h_in = h
    if not h_in.requires_grad:
        h_in = h_in.requires_grad_(True)
    V = self.V_theta(xi_now, h_in).sum()
    grad_V, = torch.autograd.grad(
        V, h_in, create_graph=self.training, retain_graph=True,
    )
```

The second term disappears from the force, and the forward pass is the intended one. But `detach` does not act on the force alone. It takes the context out of the computation graph that training differentiates, so the training gradient also loses every path from a later loss back to an earlier position. That is the starvation.

The original SPLM ([`model.py`](../../notebooks/conservative_arch/model.py), lines 113 to 161) computes its mean from the embeddings once, outside the loop, and differentiates at step 1 with respect to `h_in = emb`, from which that mean was built. So it leaks at the first step only. Its Dyck arm computes the mean from detached embeddings instead (see §3 of the Dyck note).

### 2.3 The live context: same forward, exact gradient

The force needs the context held fixed; training needs the context with its gradient. Both are possible at once. Build the context from the live states, and take the force with respect to a *copy* of the state. Automatic differentiation then sees the context and the copy as different nodes, so the force is the partial derivative at fixed context. The training loss still reaches earlier positions through the context. From [`dyck_gen1/arms.py`](../../notebooks/conservative_arch/dyck_gen1/arms.py) (`TrainedContextSARF`, lines 78 to 86):

```python
for _ in range(cfg.L):
    if not h.requires_grad:
        h = h.requires_grad_(True)
    xi = h.cumsum(dim=1) / denom                  # context with its gradient (for training)
    h_in = h.clone()                              # the force differentiates this copy only
    V = self.V_theta(xi, h_in).sum()
    (grad_V,) = torch.autograd.grad(V, h_in, create_graph=self.training, retain_graph=True)
    v = (v + dt * (-grad_V) / m) / (1.0 + dt * gamma)
    h = h_in + dt * v
```

Gen 3 has had this as a switch since 2026-10-01 (`xi_grad_path = 'live'`, tag `xilive`). From [`parf/model_parf_multixi.py`](../../notebooks/conservative_arch/parf/model_parf_multixi.py), lines 1908 to 1920:

```python
xi_live = getattr(cfg, "xi_grad_path", "default") == "live"
if xi_live and not h.requires_grad:
    h = h.requires_grad_(True)
xi_input = h.detach() if (cfg.causal_force and not xi_live) else h
xis = self.xi_module(xi_input)                           # (B, T, K, d)

h_in = h
if not h_in.requires_grad:
    h_in = h_in.requires_grad_(True)
if xi_live:
    # The force is differentiated w.r.t. h_in, and xi (which includes
    # h_t itself) was built from h: an alias keeps dV/dxi . dxi/dh_t
    # out of the force, so it stays the partial in h with xi fixed.
    h_in = h_in.view_as(h_in)
```

The Gen 1 classes never received the switch.

The three implementations side by side:

```mermaid
flowchart TD
    Q["How is the context built,<br/>and what is the force differentiated against?"]
    Q --> A["context from live states;<br/>force through the context<br/>(causal_force = False)"]
    Q --> B["context from detached states;<br/>force in the state<br/>(causal_force = True, as built)"]
    Q --> C["context from live states;<br/>force in a copy of the state, context held fixed<br/>(live context)"]
    A --> A1["forward: NOT causal,<br/>later positions push earlier ones<br/>training gradient: exact, for that wrong forward"]
    B --> B1["forward: causal and correct<br/>training gradient: zero between positions"]
    C --> C1["forward: causal, identical to the as-built one<br/>training gradient: exact"]
    classDef bad fill:#FEE2E2,stroke:#DC2626,color:#0b0b0b
    classDef half fill:#FEF3C7,stroke:#F59E0B,color:#0b0b0b
    classDef good fill:#D1FAE5,stroke:#059669,color:#0b0b0b
    class A,A1 bad
    class B,B1 half
    class C,C1 good
```

## 3. What training computes, and what it leaves out

### 3.1 The two parts of the exact gradient

Because the context is the only path between positions, position $t$'s whole trajectory is a function of three things:

- the parameters $\theta$;
- its own input $e_{t}$;
- the sequence of contexts it reads, $\xi_{t}^{(0)}, \dots, \xi_{t}^{(L-1)}$.

Write $F_{t}$ for that function, so that

$$
\ell_{t} = F_{t}(\theta, e_{t}, \xi_{t}^{(0)}, \dots, \xi_{t}^{(L-1)}).
$$

The chain rule then splits the exact gradient into two sums:

$$
\nabla_{\theta} \mathcal{L} = \underbrace{\sum_{t} \frac{\partial F_{t}}{\partial \theta}}_{\text{reading}} + \underbrace{\sum_{t} \sum_{k} \sum_{s \le t} w_{ts} \Big( \frac{d h_{s}^{(k)}}{d \theta} \Big)^{\top} \frac{\partial F_{t}}{\partial \xi_{t}^{(k)}}}_{\text{writing}}.
$$

- **Reading.** How each position's loss changes with the parameters when its contexts are held at their current values: how to use what is there.
- **Writing.** How the parameters change what earlier positions hold ($d h_{s}^{(k)} / d\theta$, a total derivative), weighted by how much the later loss cares about its context ($\partial F_{t} / \partial \xi_{t}^{(k)}$): how to make earlier states worth reading.

The detach keeps the first sum and deletes the second. The gradient training follows is

$$
g_{\text{det}} = \sum_{t} \frac{\partial F_{t}}{\partial \theta} \bigg|_{\text{contexts held at their current values}}.
$$

The same split holds for the embeddings, which are what each position writes at $k = 0$. For the embedding of token $x_{s}$, the writing term is

$$
\sum_{t \ge s} w_{ts} \frac{\partial F_{t}}{\partial \xi_{t}^{(0)}}.
$$

Without it the embedding table learns as an input and an output, never as a contribution to the mean. For the original SPLM, whose context is the mean of the embeddings, this is the whole of its writing.

In the R6 cells the context kernel has parameters of its own: the decays of the moving averages, and the step of the LegT and S4D systems. Those parameters stay on the reading side: training learns how to mix the earlier states it is given, not what those states hold.

### 3.2 The same thing, position by position

Run backwards through the steps, the gradient with respect to the states shows the cut locally. Collect the state and velocity of a position into one vector, and write the step as a map $\Phi_{\theta}$:

$$
z_{t}^{(k)} = (h_{t}^{(k)}, v_{t}^{(k)}), \qquad z_{t}^{(k+1)} = \Phi_{\theta}(z_{t}^{(k)}, \xi_{t}^{(k)}).
$$

Define the adjoint as the gradient of the training loss with respect to a position's state and velocity at one step:

$$
\bar{z}_{s}^{(k)} = \frac{\partial \mathcal{L}}{\partial z_{s}^{(k)}}.
$$

It obeys, exactly,

$$
\bar{z}_{s}^{(k)} = \underbrace{\Big( \frac{\partial \Phi_{\theta}}{\partial z} \Big|_{s, k} \Big)^{\top} \bar{z}_{s}^{(k+1)}}_{\text{own path}} + \underbrace{\sum_{t \ge s} w_{ts} \Pi^{\top} \Big( \frac{\partial \Phi_{\theta}}{\partial \xi} \Big|_{t, k} \Big)^{\top} \bar{z}_{t}^{(k+1)}}_{\text{context path: what later positions need from } s},
$$

with $\Pi$ the map from $z$ to its state part $h$. At the last step, the adjoint of each position is the gradient of its own loss.

The detach deletes the context path. By induction down from $k = L$, the adjoint at position $s$ then carries the loss at $s$ alone:

$$
\bar{z}_{s}^{(k)} \Big|_{\text{det}} = \frac{\partial \ell_{s}}{\partial z_{s}^{(k)}} \bigg|_{\text{every context held fixed}}.
$$

The losses at later positions have left it entirely. That is the empty lower triangle of the as-built panel in Figure 1 (bottom row). Note also that $s = t$ is in the deleted sum: position $t$'s own state is part of its own context (weight $w_{tt}$), and that path is cut too. It is why even the diagonal of the as-built panel differs from the true dependence, by 3% in §5.

Where the training gradient goes from the loss at a later position $t$, as built and with a live context:

```mermaid
flowchart RL
    Lt["loss at t"] -.->|"gradient"| Ht["state at t,<br/>last step"]
    Ht -.->|"gradient"| Ft["force at t:<br/>the potential reads the context"]
    Ft -.->|"reaches: as built and live"| R["parameters of the potential<br/>(reading)"]
    Ft -.->|"reaches: live only"| Ct["context at t"]
    Ct -.->|"reaches: live only"| Hs["state at s,<br/>an earlier position<br/>(writing)"]
    Hs -.->|"live only"| W["parameters and embeddings,<br/>through what s holds"]
    classDef cut fill:#FEE2E2,stroke:#DC2626,color:#0b0b0b
    classDef ok fill:#DBEAFE,stroke:#3B82F6,color:#0b0b0b
    class Ct,Hs,W cut
    class Lt,Ht,Ft,R ok
```

Blue: reached in both cases. Red: reached only with a live context; as built, the path stops at the context.

### 3.3 The shared parameters write anyway, by accident

In the SARF-faithful SPLM the potential that reads the context at $t$ is the same potential that moves $h_{s}$ at $s$, and $h_{s}$ is what $s$ writes. So an update along $g_{\text{det}}$ does change what earlier positions write. But that change is a side effect:

- $g_{\text{det}}$ was computed for each position with its contexts frozen;
- it takes no account of whether the change helps or hurts later readers;
- what each position holds is shaped by its own next-token loss alone.

$g_{\text{det}}$ is, at each update, the gradient of $\sum_{t} F_{t}$ with the contexts frozen at their current values. Each update moves the states and therefore those frozen values, so the target moves with every step. Training can still lower the loss: it improves every position's prediction given its current context. What it cannot do is aim the context.

## 4. When writing for oneself is enough, and when it is not

**Enough** when what an earlier position needs for its own next token is also what later positions need from it. In text much of it plausibly is: the topic, the recent words and the register help the next word at every position. This may be why the Gen 1 models train well on text as built. That is a reading, not a measurement (§7).

**Not enough** when a later position needs something that no earlier position needs for its own prediction. Dyck-2 is such a case. §2.5 of the Dyck note shows that the SARF-faithful SPLM's uniform mean can hold the whole stack if each bracket writes a signed feature tagged by depth:

- an opening bracket of type $j$ to depth $d$ writes $+u_{j,d}$;
- the closing bracket of the pair writes $-u_{j,d}$, so the closed pair cancels in the mean.

The opening half is close to what the position needs anyway: at an opening bracket, its own top is the bracket itself. The closing half is not. A closing bracket's own next-token prediction needs the *new* top, the bracket below. Nothing in its own loss asks it to write a vector that cancels its partner's. So the construction is within reach of the architecture and out of reach of its training as built.

```mermaid
flowchart LR
    subgraph own["what the closing bracket's own loss asks it to hold"]
        O1["the new top:<br/>the bracket below,<br/>to predict its own next token"]
    end
    subgraph later["what a later position needs it to have written"]
        N1["minus its partner's feature,<br/>so the closed pair cancels<br/>in the mean"]
    end
    own -->|"as built: the only signal it receives"| X["what the closing bracket holds"]
    later -.->|"live context: also reaches it"| X
```

**The same limit is known for the simple recurrent network.** Elman's simple recurrent network (Elman 1990) feeds a copy of the previous hidden state back as extra input units, and its original training treats that copy as an input. That is the same cut as here, one step back in time instead of one context back in position. The PDP handbook summarises what Servan-Schreiber, Cleeremans and McClelland (1991) found about long-distance dependencies in it: "the network could learn to use such subtle shading to carry information forward over an embedded sequence, but this will only happen in the SRN if the material needed at the end of the embedding is also of some relevance within the sequence" (McClelland, *Explorations in Parallel Distributed Processing*, chapter "The Simple Recurrent Network", §7.1.2).

## 5. Measured on one string

[`dyck_gen1/gradient_paths.py`](../../notebooks/conservative_arch/dyck_gen1/gradient_paths.py) compares, for each pair of positions $(t, s)$:

- **the true dependence** of the loss at $t$ on the input at $s$, by central finite differences on the forward pass;
- **the gradient training sees**, from automatic differentiation in training mode.

Both are taken along a fixed random unit direction $u_{s}$ for each input. Setup:

- **Data:** one Dyck-2 string of the test split, its first 24 positions.
- **Precision and differences:** float64; the finite-difference step is $10^{-4}$.
- **Weights:** random, every matrix drawn with variance one over its input width. The same weights are used for three versions of the SARF-faithful SPLM's step: with the leak, as built, and with a live context. The matched transformer is included for comparison.

The magnitudes are those of random weights and say nothing about a trained model. The zeros are structural: they hold for every value of the weights.

![Maps of the true dependence and of the training gradient for the four implementations](../figures/expressivity/detached_context_paths.png)

**Figure 1.** Each panel is a 24 by 24 map over the loss position (rows) and the input position (columns); white cells are exactly zero. Top row: the true dependence of the loss at $t$ on the input at $s$. Bottom row: the gradient automatic differentiation hands to training. With the leak (first column), the forward pass depends on later inputs (the upper triangle). As built (second column), every loss depends on every earlier input, but training sees only the diagonal. With a live context (third column), the same forward has the exact gradient. The transformer (fourth column) is exact as well.

![The loss at the last position: its true dependence on each input, and the gradient training sees](../figures/expressivity/detached_context_last_position.png)

**Figure 2.** The last row of Figure 1 (the loss at position 23) for the as-built SARF-faithful SPLM, on a log scale. The loss depends on all 23 earlier inputs (blue). The as-built gradient is exactly zero for each of them (red, on the "exactly 0" line). The live-context gradient lies on the true dependence (green rings).

Each entry below is the root of the sum of squares of the map's entries in one region, from [`results/gradient_paths_output.txt`](../../notebooks/conservative_arch/dyck_gen1/results/gradient_paths_output.txt):

| implementation | region | true dependence | training gradient | relative error of the gradient |
| --- | --- | ---: | ---: | ---: |
| SARF-faithful SPLM, leak | earlier input, later loss | 0.0396 | 0.0396 | 6e-10 |
| SARF-faithful SPLM, leak | same position | 0.583 | 0.583 | 5e-11 |
| SARF-faithful SPLM, leak | later input, earlier loss | 0.0515 | 0.0515 | 5e-10 |
| SARF-faithful SPLM, as built | earlier input, later loss | 0.0342 | **0** | **1 (all of it missing)** |
| SARF-faithful SPLM, as built | same position | 0.582 | 0.578 | 0.031 |
| SARF-faithful SPLM, as built | later input, earlier loss | 0 | 0 | none |
| SARF-faithful SPLM, live context | earlier input, later loss | 0.0342 | 0.0342 | 7e-10 |
| SARF-faithful SPLM, live context | same position | 0.582 | 0.582 | 5e-11 |
| SARF-faithful SPLM, live context | later input, earlier loss | 0 | 0 | none |
| transformer | earlier input, later loss | 4.07 | 4.07 | 9e-9 |
| transformer | same position | 3.19 | 3.19 | 1e-8 |
| transformer | later input, earlier loss | 0 | 0 | none |

The readings:

- **The as-built and live-context forward passes are the same function.** Their per-position losses agree exactly (largest difference 0), and so do their true dependences.
- **As built, the dependence on earlier inputs is all missing from training.** The true dependence is 0.0342; the gradient is exactly 0.
- **As built, even the same-position gradient is wrong by 3%.** The input at $t$ also reaches the loss at $t$ through its own context, and that path is cut too (§3.2).
- **The live context gives the exact gradient everywhere,** to within rounding.
- **With the leak, the forward pass depends on later inputs** (0.0515 above the diagonal). Automatic differentiation is exact for that non-causal function, so this is the old bug in the forward pass, not a gradient error.

The Dyck test checks the same fact on all its arms before training (check C4, [`dyck_gen1/checks.py`](../../notebooks/conservative_arch/dyck_gen1/checks.py)). It takes the gradient of the loss at the last position with respect to the position embedding of position 1:

- exactly 0 for the five arms as built;
- $8.7 \times 10^{-4}$ and $1.6 \times 10^{-4}$ for the two trained-context arms;
- $0.14$ for the transformer.

## 6. The same cut in Gen 3, and what removing it did

Gen 3 inherited the detach for two channels: its multi-channel context and the sources of its pair potential. [../Gradient_Starvation_Investigation.md](../Gradient_Starvation_Investigation.md) records what followed:

- **Tier 0 (2026-09-30), on trained checkpoints:** no loss gradient reached an earlier token through either channel. Where there was a force to act through, a live context offered 12 to 25 times more gradient to earlier tokens than live pair-potential sources.
- **Tier 1 (2026-10-01):** the switches were built, with the forward pass bit-identical and the gradient to earlier tokens restored.
- **P2.1 (both channels live, 3,000 steps):** 127.73 against its parent's 158.09, −19.2%.
- **F3.1 (the same run continued):** 57.76 settled against the parent's 87.93, −34.3%. The pair potential, nearly inert before, became active.

The decomposition into the context alone (probe P2.4) was not run, so the share of those gains due to the context is not measured. The Gen 1 classes never received the switch. Every leak-fixed Gen 1 model was trained with a detached context, and the Dyck test's two trained-context arms are the first Gen 1 models trained without the cut.

## 7. Would a transformer starve the same way?

**A standard causal transformer has no such cut.** The loss at a position reaches every earlier position through the keys and values it attends to, at every layer. Figure 1 (fourth column) and check C4 (0.14) show it.

**The same cut is one line away.** Compute the keys and values from detached states and keep the query live. In the matched transformer's attention ([`matched_baseline_model.py`](../../notebooks/conservative_arch/matched_baseline_model.py)), that would read:

```python
q, _, _ = self.qkv(x).split(D, dim=-1)            # the query: live
_, k, v = self.qkv(x.detach()).split(D, dim=-1)   # keys and values: from detached states
```

The forward pass is unchanged. Training keeps the reading: the query, and also the key and value projections, since only the states are detached, not the weights. It loses the writing: what earlier states hold.

**The cut is used in practice:**

- Transformer-XL (Dai et al. 2019) caches the previous segment's states and attends to them under a stop-gradient. That is the same cut, between segments instead of within one.
- Truncated backpropagation through time makes the same cut in a recurrent network.
- The Recurrent Memory Transformer (Bulatov et al. 2022) keeps the gradient through its memory between segments.

**It should cost a transformer less, because its reader chooses where to look.** Under the cut the query, key and value projections still train. So a cut transformer can still pick out, among the earlier states, whatever those positions hold for their own reasons, and expose it through learned projections. The SARF-faithful SPLM's reader averages with fixed weights, so it can use only what the writers prepared.

The cost should therefore grow with how much later positions need something that no earlier position needs for itself:

- **Dyck-2:** probably little. What a later position looks for, the bracket's type and its depth, every position needs for its own prediction anyway.
- **Induction (copying a repeated segment):** probably much. The standard two-layer circuit (Elhage et al. 2021; Olsson et al. 2022) has each position write which token came *before* it, and that feature serves only later positions' keys. One caveat: a route on the reading side alone may exist. A position could find the earlier copy of its own token, then look one position further through the position embeddings. So the outcome is not certain.

Neither has been measured yet. The test, with its calls, is [The_Transformer_Cut_Test.md](The_Transformer_Cut_Test.md).

## 8. Open questions

- **What the cut costs on a task.** Calls DY10 and DY11 of the Dyck test: does restoring the gradient lift R6.h.1 by at least 0.10 in top accuracy, and does the SARF-faithful SPLM with a trained context reach 0.90? (Running.)
- **What it costs on language.** No Gen 1 model has been trained on text with a live context. §4 suggests the cut costs less on text than on Dyck; that is a reading, not a measurement.
- **How much the cut throws away in trained models, how far back the exact gradient reaches, what the context holds, and whether switching the writing on pays:** [The_Writing_Gradient_Tests.md](The_Writing_Gradient_Tests.md).
- **Whether a transformer starves under the same cut** where later positions need prepared writing (induction) and not where they do not (Dyck-2), §7.
- **What a live context costs to compute.** The backward pass gains the context path at every step. The step times of the trained-context Dyck arms against their as-built arms will give a first number.

## 9. Files

- [`notebooks/conservative_arch/dyck_gen1/gradient_paths.py`](../../notebooks/conservative_arch/dyck_gen1/gradient_paths.py): the measurement of §5. It writes `results/gradient_paths.npz` and `results/gradient_paths_output.txt`.
- [`companion_notes/figures/_make_detached_context_figs.py`](../figures/_make_detached_context_figs.py): Figures 1 and 2 from that file.
- [`notebooks/conservative_arch/dyck_gen1/arms.py`](../../notebooks/conservative_arch/dyck_gen1/arms.py): the trained-context arms (`TrainedContextSARF`, `TrainedContextMultiXi`).
- [`notebooks/conservative_arch/dyck_gen1/checks.py`](../../notebooks/conservative_arch/dyck_gen1/checks.py): check C4.

**References.**

- A. Bulatov, Y. Kuratov and M. Burtsev (2022). Recurrent memory transformer. *NeurIPS 2022*.
- Z. Dai, Z. Yang, Y. Yang, J. Carbonell, Q. Le and R. Salakhutdinov (2019). Transformer-XL: attentive language models beyond a fixed-length context. *ACL 2019*.
- N. Elhage et al. (2021). A mathematical framework for transformer circuits. *Transformer Circuits Thread*.
- J. L. Elman (1990). Finding structure in time. *Cognitive Science* 14(2), 179 to 211.
- J. L. McClelland. *Explorations in Parallel Distributed Processing: A Handbook of Models, Programs, and Exercises*, chapter "The Simple Recurrent Network". Stanford PDP lab, online edition.
- C. Olsson et al. (2022). In-context learning and induction heads. *Transformer Circuits Thread*.
- D. Servan-Schreiber, A. Cleeremans and J. L. McClelland (1991). Graded state machines: the representation of temporal contingencies in simple recurrent networks. *Machine Learning* 7, 161 to 193.
