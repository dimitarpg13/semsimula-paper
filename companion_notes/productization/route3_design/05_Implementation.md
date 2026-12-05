# 5. Implementation

**What this file is.** How route 3 is built into the code (commit `f04c142`, 2026-12-05): the series function (§5.1), the model's switch and the four places of the layer step it changes (§5.2), the notebook settings (§5.3), the convergence check (§5.4), the resonance monitor (§5.5), and the properties the training loop relies on (§5.6). File and line references are to `semsimula-paper` at that commit.

```mermaid
flowchart TD
    C0["Cell 0: LOWRANK_SERIES_FLOW, LOWRANK_SERIES_LIVE_OPERATOR<br/>tag token r3 (live) or r3d (detached)"] --> C5["Cell 5: MultiXiPARFConfig(<br/>lowrank_series_flow, lowrank_series_live_operator)"]
    C5 --> INIT["model __init__: refuses the switch without SR2's<br/>damped flow, with PMX, FO-b, per-mode damping or T above 0"]
    C5 --> C5B["Cell 5b: the built model carries the switch,<br/>the tag carries the token"]
    INIT --> CORE["_layer_step_langevin_core:<br/>no lowrank_modes; M = G^T G once per layer"]
    CORE --> SER["cfc_baoab.lowrank_series_damped_substep<br/>(both A substeps)"]
    SER --> TAIL["model.series_tail[layer]:<br/>the series' relative tail, on the device"]
    TAIL --> C6["Cell 6 log line: r3tail; warning above 1e-6"]
    SER -. "hooked by" .-> MON["semsimula_diag resonance monitor:<br/>omega dt every 500 steps"]
```

## 5.1 The series function

`lowrank_series_damped_substep(h, v, G, f, m, gamma, dt, n_terms=20, pieces=1, M=None, live_operator=False, stats=None)` in [`cfc_baoab.py`](../../../notebooks/conservative_arch/parf/cfc_baoab.py), line 1128, returns $(h + x(\tau), \dot{x}(\tau))$ for the system of [file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md), §3.1, with $\tau$ = `dt`. Its core, with the names of Lemma 2 (`al_m`, `al_n` are $\alpha_n$, $\alpha_{n+1}$; `c_m`, `c_n` are $c_n$, $c_{n+1}$; `k2` is $\tau^{2} / m$):

```python
Gd = (G if live_operator else G.detach()).to(h.dtype)
if M is None:
    M = Gd.transpose(-1, -2) @ Gd                              # the Gram matrix, (..., P, P)
a = f / m
sv = torch.einsum('...dp,...d->...p', Gd, v)                   # s_v = G^T v
sa = torch.einsum('...dp,...d->...p', Gd, a)                   # s_a = G^T a
tau = dt / pieces
k2 = (tau * tau) / m                                           # (..., 1): broadcasts over the P factors
g = float(gamma)                                               # a Python float: nothing is read from the device
xa, xb, xc = 0.0, 0.0, None                                    # displacement at a piece's start: (alpha, beta, c)
va, vb, vc = 1.0, 0.0, None                                    # velocity at a piece's start
for _ in range(pieces):
    al_m, al_n = xa, tau * va                                  # T_0 = x, T_1 = tau x'
    be_m, be_n = xb, tau * vb
    c_m, c_n = xc, (None if vc is None else tau * vc)
    ...                                                        # running sums A, B, C and A', B', C' start here
    for n in range(n_terms - 1):
        den = (n + 2) * (n + 1)
        al_new = -g * tau * (n + 1) * al_n / den
        be_new = ((tau * tau) if n == 0 else 0.0) / den - g * tau * (n + 1) * be_n / den
        src = al_m * sv + be_m * sa                            # L T_n = G (alpha_n s_v + beta_n s_a + M c_n)
        if c_m is not None:
            src = src + (M @ c_m.unsqueeze(-1)).squeeze(-1)    # the one 32 x 32 matrix-vector product per term
        c_new = -k2 * src / den
        if c_n is not None:
            c_new = c_new - (g * tau * (n + 1) / den) * c_n
        al_m, al_n, be_m, be_n, c_m, c_n = al_n, al_new, be_n, be_new, c_n, c_new
        ...                                                    # add the new term to the sums
    xa, xb, xc = A, B, C
    va, vb, vc = Ad / tau, Bd / tau, Cd / tau
x = xa * v + xb * a + torch.einsum('...dp,...p->...d', Gd, xc)   # x = A v + B a + G C
v_new = va * v + vb * a + torch.einsum('...dp,...p->...d', Gd, vc)
return h + x, v_new
```

- **Scalars stay on the host.** $\alpha_n$ and $\beta_n$ are Python floats: they depend only on $\gamma$, $\tau$ and $n$, so the scalar series costs no kernels. `None` marks a factor-space vector that is still zero (the first terms of the first piece), so no kernel is spent on it.
- **The friction** is passed as a Python float (the model passes `cfg.fixed_gamma`). The current substep reads `gamma` from the device to choose its series length when `SERIES_TERMS_AUTO` is on; route 3 never does.
- **`M` may be passed in**: the model forms it once per layer and both A substeps reuse it.
- **No division by a device value** other than the mass, which is positive: a degenerate token ($G \approx 0$) gives $M = 0$ and zero sources, so every $c_n$ is zero and the flow is the damped free particle. Nothing can produce a NaN, where the SVD path needed a floor and a NaN scrub.

## 5.2 The model's switch

**Configuration** ([`model_parf_multixi.py`](../../../notebooks/conservative_arch/parf/model_parf_multixi.py), `MultiXiPARFConfig`, from line 259): `lowrank_series_flow: bool = False`, `lowrank_series_terms: int = 20`, `lowrank_series_pieces: int = 1`, `lowrank_series_live_operator: bool = False`. At construction (line 884) the model refuses the switch unless the SR2 damped flow is on with a constant friction at zero temperature, and refuses it with PMX's exact wells, FO-b or per-mode damping, each of which uses the modes.

**The layer step** (`_layer_step_langevin_core`, from line 2022) changes in four places, each gated by `series`; with the switch off every line it executes is the line it executed before.

1. **No solve; the Gram matrix once per layer** (line 2127):

```python
elif series:
    _Gd = lr_G if _ser["live_operator"] else lr_G.detach()
    lr_M = _Gd.transpose(-1, -2) @ _Gd                         # shared by both A substeps
else:
    lr_U, lr_kappa = lowrank_modes(lr_G, max_modes=..., driver=...)   # the batched SVD, as before
```

2. **The A substeps** (lines 2162 and 2260), with the convergence statistic of §5.4:

```python
elif series:
    _st1 = {} if (self.training and getattr(self, "_in_stack_forward", True)) else None
    h_mid, v_mid = lowrank_series_damped_substep(
        h_in, v, lr_G, f_L, m_b, _gam, half, M=lr_M, stats=_st1, **_ser)
```

3. **The kick** subtracts the whole low-rank force (line 2228):

```python
elif series:
    f_kick = f_kick - f_L_mid                                  # the flow carries all of f_L
else:
    f_L_mid = lift_modes(lr_U, proj_modes(lr_U, f_L_mid))      # the current scheme: only U U^T f_L
    f_kick = f_kick - f_L_mid
```

4. **No O-step and no undo** (line 2240): `if not (pmx or series):` around `ou_step`, and the same condition on the undo along $\mathrm{span}(U)$.

```mermaid
sequenceDiagram
    participant PY as Python thread
    participant GPU as GPU stream
    Note over PY,GPU: current scheme, one layer
    PY->>GPU: Gram matrix, gesvdjBatched
    GPU-->>PY: convergence flags (sync 1)
    GPU-->>PY: error check (sync 2)
    PY->>GPU: U = G V / sigma, A, kick, O, undo, A
    Note over PY,GPU: route 3, one layer
    PY->>GPU: Gram matrix, A (series), kick, A (series)
    Note over GPU: the queue never drains inside the layer step
```

## 5.3 The notebook

**Cell 0** of the ladder notebook (`colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb`):

```python
LOWRANK_SERIES_FLOW = False
LOWRANK_SERIES_LIVE_OPERATOR = True
...
# Route 3: conditional, so every existing tag is unchanged.
if globals().get('LOWRANK_SERIES_FLOW', False):
    assert LOWRANK_DAMPED_FLOW and not POISSON_WELLS_EXACT and not FIRST_ORDER_OVERDAMPED, \
        'route 3 (LOWRANK_SERIES_FLOW) is defined on SR2 (LOWRANK_DAMPED_FLOW) without PMX or FO-b'
    assert STIFF_MODE_DAMPING_RATIO is None and not LEARNED_DAMPING_RATIO, 'route 3 has no per-mode damping'
    _variant_parts.append('r3' if LOWRANK_SERIES_LIVE_OPERATOR else 'r3d')
```

The token follows `sr2`: SR2-NP-L8 with route 3 would run as `…nophi_xilive_sr2_r3_L8probe…`. Executing Cell 0 locally reproduces the tags of SR2-NP-L8 and SR2-NP-L8-2B unchanged with the switch off. **Cell 5** passes both settings to the configuration; **Cell 5b** asserts that the built model carries the switch and that the tag carries the token, so a stale clone of the model files fails loudly instead of training the old scheme under the new folder name.

## 5.4 The convergence check

With a dict as `stats`, the series records the largest ratio over tokens of its last factor-space term to its sum, in the last piece:

```python
if stats is not None and c_n is not None:
    with torch.no_grad():
        stats['tail'] = (c_n.detach().norm(dim=-1) / C.detach().norm(dim=-1).clamp(min=1e-30)).max()
```

By Theorem 4 of [file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md), the remainder after the last term is smaller than that term by a factor of about $\rho / N$, so the ratio overstates the truncation error. The model keeps the larger of its two A substeps per layer in `model.series_tail` (a plain dict of device scalars, not a buffer, so the state dict and every checkpoint are unchanged), in training only. Cell 6 reads it at its logging step, every 50 steps, where the loop already waits for the GPU, and prints the largest over layers as `r3tail=` on the log line, writes it to the training log as `series_tail`, and prints a warning naming the layer when it exceeds $10^{-6}$. On SR2-NP-L8's best checkpoint it is $4.4 \times 10^{-13}$ at layer 0 and below $10^{-14}$ at every other layer.

## 5.5 The resonance monitor

Cell 6's monitor (`semsimula_diag.probes.resonance.observe`, every 500 steps) opens a record when `harmonic_terms_lowrank` returns $G$, from which it computes $\lambda_{\max}$ by power iteration, and closes it in the substep, which supplies the mass and the step. Route 3 calls none of the substeps it hooked, so the monitor would have printed an empty summary. It now also closes on `lowrank_series_damped_substep`:

```python
def _wrap_lowrank_series_damped_substep(original):
    def _wrapped(h, v, G, f, m, gamma, dt, *a, **kw):
        mon._finish(m, float(dt))
        return original(h, v, G, f, m, gamma, dt, *a, **kw)
    return _wrapped
```

Under route 3 the $\omega \Delta t$ it reports is the stiffness reading it always was, and also says how many terms the series needs ([file 3](03_The_Flow_as_a_Series_on_the_Factor_Space.md), §3.6). This change is in the `semsimula-diag` repository, with a regression test; all 142 of its tests pass.

## 5.6 Properties the training loop relies on

- **Fixed shapes, no data-dependent branch.** The number of terms and pieces are configuration; every tensor has the same shape for every token. A checkpoint recompute in the backward pass therefore takes exactly the forward pass's path: with layer checkpointing on, the gradients equal those with it off, bit for bit ([file 6](06_Verification_and_Cost.md), §6.1).
- **The statistic leaves the recompute exact.** It is computed under `no_grad` on detached tensors, so autograd saves nothing for it, and the recompute, which runs outside the stack loop and skips it, saves the same tensors as the forward pass.
- **No host synchronisation** anywhere in the substep: no `.item()`, no solver flags, no Python scalar read from the device.
- **Off by default, bit for bit.** With `lowrank_series_flow = False` the loss, the logits and every gradient equal those of the layer step before the change (file 6, §6.1). SR2-NP-L8-2B, which trains with the switch off, picks up the new code at its next session unchanged.
