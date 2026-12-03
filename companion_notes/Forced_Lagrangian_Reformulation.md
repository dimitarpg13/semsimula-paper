# The forced Lagrangian: reformulating Semantic Simulation around the non-conservative forces

> **Status.** Opened **2026-09-25**, the day E1 (R(geo) = 1.09) and E3
> (null at L=2) closed the geodesic reading of the trained trajectory. This
> is the thesis document; the lab notebook with the pre-registered
> experiments and gate-0 checks stays in
> [`Geodesic_Experiments_with_CfC_BAOAB.md`](Geodesic_Experiments_with_CfC_BAOAB.md)
> and is cited, not repeated. **F1 is built ([Cell 6b-12](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-12)) and
> harness-validated; nothing in the F-series has run.** E5 ([Cell 6b-11](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-11))
> has run: §3.0. The paper-side consequences are
> planned separately in
> [`Paper_v5_Restructure_Plan.md`](Paper_v5_Restructure_Plan.md).
>
> **Rule for this document.** Every claim is tagged *measured*, *exact by
> construction*, or *open*. The programme's forecast record (checklist §8)
> is three misses from three extrapolations; the reformulation must not
> add a fourth by wording a thesis ahead of F1.

---

## 0. Summary

**The finding.** With CfC+BAOAB the integrator is stable, the E/P spikes
are gone, and the L=2 `'none'` model reaches 66.98 against a matched
GPT-2's 49.81. But the trained layer step is *not* the damped geodesic of
$V_\theta$'s Jacobi metric: replacing the full step by that geodesic leaves
a residual of 109% of the step, and about 90% of the deflection is the
reverse channel — the force by which the Fock register bank acts on the
token state. Damping is not the cause; friction is tangential and bends
nothing (master doc §4.8). The pairwise potential $V_\phi$ is inert. At
L=2 the second-order state at layer 1 is the raw embedding, not a velocity
along a curve (E3, §6.8). Refinement fails ([Gate 3](Refinement_Experiments_and_Variable_Step_Training.md#n-gates)). *All measured, at
L=2.*

**The other half, measured the same week.** Switch the reverse channel off
and train from scratch, and the trajectory *is* the geometry the framework
always claimed: at the one dynamically clean layer the step is the damped
Vθ geodesic step followed by LayerNorm, to **R = 0.0003** (master doc
§4.9). Riemannian geodesics are not refuted — they are **established, for
the conservative architecture, and priced at 31.3%** (87.93 against 66.98).
Refinement still fails there (flow/maps §8.2), so the conservative model is
piecewise geodesic with maps between the pieces; the forced model is not
even that. Two obstructions, independent, one measurement of each.

**The reformulation.** Non-conservative forces do not leave Lagrangian
mechanics; they enter through the Lagrange–d'Alembert principle. What died
is the **geodesic** reading — inference as *free* motion on a learned
metric — not the framework. The restated thesis:

> *Semantic inference is the numerical integration of a forced, damped
> mechanical system. The conservative potential sets the default motion —
> what the state would do with no new information — and the Fock register
> bank supplies the forcing that redirects it. Every layer step decomposes
> exactly, per token, into what the prior geometry would have done and
> what memory did.*

The last sentence is the asset. A transformer's residual stream is also
forced — by attention — but it has no principled null motion to subtract.
Here the decomposition is exact and already computed (E1's replay).

**The programme.** Five experiments on the forcing itself (§3), each
pre-registered. F1 — is the forcing *sparse* across tokens? — decides the
wording of the thesis and runs first.

```mermaid
flowchart LR
    G["<b>Geometry</b><br>V theta defines a Jacobi metric<br><i>exact by construction</i>"]
    U["<b>Unforced motion</b><br>damped geodesic of that metric<br>between punctuations<br><i>exact: E1 geo arm, gate 0</i>"]
    T["<b>Trained trajectory</b><br>geodesic plus reverse channel forcing<br><i>measured: R(geo) is 1.09 at L2</i>"]
    G --> U --> T
    F["<b>Forcing</b> F rc(h, r)<br>from the register bank<br>about 90% of the deflection"] --> T
    D["<b>Damping</b> minus gamma v<br>tangential: changes speed, not path"] -.-> U
```

---

## 1. What was claimed, what was measured

| stage | claim | what happened | status |
| --- | --- | --- | --- |
| Verlet era | trajectory = damped geodesic; residual diagnostic (§18 of the paper) | trained stiffness pushed ω·Δt past Verlet's stability bound of 2; E/P spikes; runs unstable | integrator replaced |
| CfC+BAOAB | exact harmonic A-substep, exact friction; Jacobi's theorem removes the Christoffel symbols | stable; 66.98 at L=2 `'none'`; spikes gone | **kept, exact** |
| [Gate 3](Refinement_Experiments_and_Variable_Step_Training.md#n-gates) ([Cell 6b-7](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)) | refinement invariance: the stack samples one curve | PPL 68.7 → 435.6 as N goes 2 → 8; the stack is maps between flows | **withdrawn** |
| E1 ([Cell 6b-9](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-9)) | the step is the damped V_θ geodesic | R(geo) = 1.09; reverse channel ~90%; V_φ inert; LN helps | **withdrawn at L=2** |
| E3 ([Cell 6b-10](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-10)) | the second-order state makes the trajectory forecastable | null at L=2; two of three metrics structurally invalid there | **open, L ≥ 3** |
| E1 on the conservative arm (6b-9) | — | **`geo+LN` = 0.0003**: the step is the projected Vθ geodesic; LN accounts for the deflection, Vφ for none | **geodesics established** |
| Gate 3 on the conservative arm (6b-7) | the reverse channel is what breaks refinement | **refuted** — still fails (4.32×); the per-step maps are the cause | two independent obstructions |
| Gate 1 on the conservative arm (6b-7) | inertia is worth +50.5% | **+5.2% without the Fock mechanism** — the velocity carries memory, not dynamics | §17h, measured |
| F5 (run 8) | the Fock mechanism is worth +275% | **+31.3%** trained-without; ablations overstate by 2.9× | price measured |
| L=1 (ladder run 7) | one hop is the floor | 87.09, +30% vs L=2; register bank static | measured |

What is *not* on this list, because nothing measured touches it: the
geometry (§2 of the paper through §6), the exact machinery of the
integrator, the energy bookkeeping, and the Fock mechanism's contribution
(+275% when its token path is ablated at L=2, OOD-inflated but large).

---

## 2. The reformulation

### 2.1 Three layers, three statuses

The geodesic programme conflated three claims of different strength.
Separating them is the whole of the reformulation:

| layer | claim | status |
| --- | --- | --- |
| geometry | V_θ defines a Jacobi metric g = (E − V_θ)·δ on semantic space | exact by construction |
| unforced motion | with the reverse channel off, one CfC+BAOAB step is exactly one damped-geodesic step of that metric | exact: E1's `geo` arm, validated bit-exactly by gate 0 |
| trained trajectory | the trained step *is* that geodesic step | **false at L=2**: R(geo) = 1.09 |

The first two are the framework. The third was the thesis as stated, and
it is the one E1 measured.

### 2.2 The formal home: Lagrange–d'Alembert

A mechanical system with Lagrangian $L = T - V_\theta$ and a
non-conservative force $F$ obeys

$$\delta \int L dt + \int F \cdot \delta h dt = 0$$

which yields the equation of motion the trained model actually integrates
(master doc §4.8):

$$m \ddot{h} = -\nabla V_\theta(h) - \gamma m \dot{h} + F_{\mathrm{rc}}(h, r) + F_\phi(h)$$

with $F_\phi$ measured inert. This is standard mechanics — a driven, damped
system — and everything the paper builds on the Lagrangian (energy
bookkeeping, the BAOAB splitting, the exact propagators, semantic mass)
survives unchanged. What does not survive is any statement that begins
"the trajectory is a geodesic".

### 2.3 Damping bends nothing; the forcing does

Stated once, in master doc §4.8, and load-bearing here: friction is
parallel to the velocity, so it changes the speed along the path and not
the path. The geodesic curvature of the trained trajectory is

$$\kappa_g = \frac{\lVert F_\perp \rVert}{\lVert \dot{h} \rVert^2}$$

— the transverse part of the non-gradient forcing. At L=2 that is the
reverse channel. This is why "heavily damped" was never the threat to the
geodesic reading, and why a slider on the damping would show nothing while
a slider on the reverse channel (E5) shows everything.

![One layer step decomposed](figures/forced_lagrangian/step_decomposition.png)

*Figure 1. One layer step, decomposed the way E1 computes it. The damped
geodesic step of $V_\theta$ (blue) is the unforced motion and is exact; the
reverse-channel forcing (red) is transverse and is what bends the path; the
trained step (black) is their sum, projected back to the LayerNorm sphere.
Damping acts along the radius of the velocity and never enters $\kappa_g$.*

### 2.4 The decomposition is the asset

Every step of the trained model splits, per token and per layer, into

$$s_\ell = s_\ell^{\mathrm{geo}} + \big(s_\ell - s_\ell^{\mathrm{geo}}\big)$$

where $s_\ell^{\mathrm{geo}}$ is what the prior geometry would have done
from the same state, and the remainder is what memory did. E1 computes
both terms exactly (replay on the captured state, gate 0). No transformer
offers this: its residual stream is forced by attention, but there is no
principled null motion to subtract — the whole step is "what the network
did".

Three things follow from taking the decomposition seriously rather than
treating the remainder as an error:

1. **The geodesic residual is the signal, not a defect.** The paper's §18
   residual and §13 STP loss (normalised normal acceleration — that *is*
   $\kappa_g$) stop being diagnostics to drive to zero and become the
   measurement of how hard memory steered at each token.
2. **Anomaly has a definition.** A hallucination, in this picture, is an
   atypical forcing — the register readout driving the state somewhere the
   geometry would not take it. That is a per-token scalar with a null
   distribution (F4).
3. ~~**The thesis has a testable strong form.**~~ **Settled 2026-09-26 —
   the forcing is UNIFORM.** The proposal here was that if forcing were
   *sparse* across tokens, "geodesic between events, forced at events"
   would hold at the token level despite an average R above 1. F1 measured
   the distribution on the `'attention'` arm and found no such structure:
   0.0% of layer-1 tokens below R = 0.25, 93.8% above 0.75, a tight
   unimodal spread with IQR [0.83, 0.95] (§3.1). **The thesis therefore
   reads *memory steers*, without the qualifier.**

### 2.5 What "semantic simulation" now means

The word *simulation* survives: the model is a numerical integrator of a
mechanical system in semantic space, with an exact propagator per
substep. What is dropped is *free*. The system is driven, and the driver is
a working-memory mechanism whose output is a force. "Semantic simulation of
a driven system" is a narrower name and a true one.

### 2.6 Given up, without hedging

- Refinement invariance and any continuum-limit language ([Gate 3](Refinement_Experiments_and_Variable_Step_Training.md#n-gates); Remark
  52 and its footnote already in the paper).
- Depth as an inference-time knob.
- The geodesic residual as a *geometric* statement about a curve; it is a
  property of the trained discretisation (flow/maps note §5).
- Any claim that the dynamics are more forecastable than a transformer's,
  pending L ≥ 3 (E3 §6.8).
- **Any ablation figure as the price of the Fock mechanism.** Ablation A's
  +275% and E5's 3.9x are inference-time removals from a trained model;
  the trained-without arm says +31.3% (§3.5). The ablations remain valid
  as upper bounds and as *sensitivity* measurements, and must be named as
  such wherever they appear.
- "$V_\phi$ is inert at 0.0002." That number was the *change in E1's
  residual* between two arms, not $V_\phi$'s contribution. E5 measured
  the contribution directly: 6% of the step at layer 0, 0.5% at layer 1,
  resolvable and small. "Minor" is the word; "inert" overstated it.

### 2.7 Scope of the evidence — the conditioning set, stated once

Every *measured* claim in this document is conditioned on one
configuration, and the reformulation inherits that scope until the
F-series widens it:

| condition | value in every E/F measurement so far | what it could change |
| --- | --- | --- |
| **corpus** | OpenWebText (GPT-2 BPE, 50,257) | how much of the predictable structure is *local* (reachable by a pointwise potential) versus *contextual* (reachable only through memory); the balance between V_θ and the reverse channel is a property of the corpus as much as of the model — **F6** |
| depth | L = 2 | F2 |
| arm | `'none'` (no attention potential) | the `'attention'` arm has a second context mechanism competing with the registers |
| width | d = 384 | the Verlet-era γ sweeps found a V_θ-dependent crossover with width |
| integrator config | CfC+BAOAB low-rank, `ln_after_step`, gate warmup 4,000, γ = 0.1 | the layer-1 "direction set by the readout" result (E5) depends on LN being applied *after* the increment |
| learning rate, budget | 1.2e-03, 32,500 steps at 32 × 512 | the geodesic share may change along training; nothing here is measured mid-run |

The corpus row carries a historical confound worth naming: the Verlet-era
geodesic and damping work was done on **both** corpora — anisotropic
Gaussian V_θ at d = 256, L = 8 on TinyStories, MLP and aniso V_θ at
d = 384 on OWT (`Determining_optimal_gamma_for_Fock-PARFLM.md` §11–§12,
where the PPL-geodesic coincidence held on one and broke on the other) —
while the CfC+BAOAB era is OWT only. The corpus changed *with* the
integrator. No CfC+BAOAB model has been trained on TinyStories; the
unigram-surprisal file for it exists
(`results/logfreq_surprisal_tinystories.npy`), the Verlet-era TinyStories
notebooks do not carry the new integrator, and the matched GPT-2 baseline
is OWT only.

---

## 3. The F-series: experiments on the forcing

All zero-training unless marked. All use the E1 replay method and carry a
gate-0 check. Pre-registered readings are stated before any of them runs.

### 3.0 E5 — the reverse-channel slider (Cell 6b-11) — **run 2026-09-25**

Prices geodesicity in PPL by turning the forcing down continuously; full
table and reading in master doc §11.6. Three results carry into the thesis:

1. **No free region.** PPL 69.5 at λ = 1 to 271.8 at λ = 0, a factor 3.91,
   smooth and convex in log-PPL, with every notch below λ = 0.9 costing.
   The unforced motion predicts at bigram level. *Measured.*
2. **At layer 1 the forcing sets the direction outright.** R_geo at layer 1
   is invariant to λ from 1 down to 0.3 and only then collapses: the
   layer-1 output is the normalised direction of the reverse-channel
   increment, and the geodesic-stepped state shows through only when the
   increment is scaled below the state's own size. Layer 0 behaves
   linearly instead. So "forcing" is the right word at layer 0 and too
   weak at layer 1, where the register readout *replaces* the state — a
   state-keyed read from memory. *Measured; the pre-LN increment-to-state
   ratio is to be read on the next run.*
3. **V_φ's direct contribution is 6% of the step at layer 0 and 0.5% at
   layer 1** (the λ = 0 row, where nothing modulates it), and it does not
   grow anywhere in the sweep. E1's "−0.0002" was the change in the
   residual between two arms, not this quantity; the two are consistent.
   With the reverse channel on, V_φ's effect is amplified at layer 1 and
   masked at layer 0 because the readout reads `h_new`. *Measured.*

Consequence for §2: the driven-system picture is confirmed and, at layer
1, strengthened past "driven" — the last layer's output is a memory read.
The thesis wording still waits for F1, which asks whether this holds for
every token.

**Re-run 2026-09-27, and the open item in point 2 is now closed.** The cell
was re-run on the same checkpoint to file a log that had never been saved.
Every λ point reproduces, and the version that ran carries two readings the
first one did not.

The **pre-LN increment-to-state ratio**, the quantity point 2 deferred, is
**1.408 at layer 0 and 1.195 at layer 1**. Both exceed 1. The reverse-channel
increment is larger than the state it is added to, at *both* layers, so the
sum points essentially where the increment points and LayerNorm then fixes the
length. Point 2 restricted "replaces the state" to layer 1 on the evidence of
the λ-invariance of R_geo; the ratio says the overwriting is happening at
layer 0 as well, and what distinguishes layer 1 is only that the geodesic
component never shows through. Read the two together: at layer 0 the increment
dominates but the underlying step still varies with λ, at layer 1 it does not.

The **Vφ sweep now reports both directions**. Relative to λ = 1, |Δφ| at layer
0 rises to at most 1.61× and never falls; at layer 1 it **falls to 0.09×**, a
factor of eleven, before recovering slightly at λ = 0. Point 3's "does not
grow anywhere" survives, since neither layer doubles. But the layer-1 collapse
is the more informative half and the first version of the cell could not see
it: it checked increases only. What it means is that Vφ's *apparent* size at
layer 1 under normal operation is mostly the reverse channel modulating it,
not Vφ's own force, which is the 4.25% in point 3.

![The measured slider: PPL against λ with no knee, R_geo pinned near 1 at
layer 1 until λ &lt; 0.2, and Vφ's elevenfold collapse at layer
1](figures/geodesic_cfc/gcfc_e5_slider_measured.png)

<a name="n-cg6"></a>
### 3.1 F1 — is the forcing sparse? (Cell 6b-12, built, harness-validated)

**Question.** E1's R(geo) = 1.09 is an RMS ratio averaged over tokens. Is
it carried uniformly, or by a minority?

**Measured.** Per token, per layer,

$$R_{\mathrm{tok}} = \frac{\lVert h_{\mathrm{full}} - h_{\mathrm{arm}} \rVert}{\lVert h_{\mathrm{full}} - h_{\mathrm{in}} \rVert}$$

with the arm replayed on the same captured state. Primary arm: damped
geodesic with LN kept and $V_\phi$ kept (E1's `cons+LN`, since LN is a
constraint, master doc §7). Reference arm: bare $V_\theta$ geodesic. 16,384
tokens per layer (8 batches × 4 × 512), TF32 off. Reported: quantiles,
fraction below 0.25 and above 0.75, Sarle's bimodality coefficient, and
rank correlations of $R_{\mathrm{tok}}$ with position in block, semantic
mass, the model's own next-token loss, and step size. Layer 1 is the clean
layer; layer 0's step is the embedding-to-sphere projection.

**Pre-registered readings.**

| pattern | criterion (layer 1, primary arm) | thesis wording |
| --- | --- | --- |
| **SPARSE** | ≥ 30% of tokens with R_tok below 0.25 while RMS ≈ 1, or bimodality above 0.555 | *memory steers occasionally*: piecewise-geodesic holds at the token level; F3 asks what the events are |
| **UNIFORM** | IQR inside [0.6, 1.6] and < 10% below 0.25 | *memory steers*: the geodesic is not the default motion for any sizeable class of tokens |
| neither | — | read the histogram; do not word the thesis yet |

**What could turn.** The correlates. If $R_{\mathrm{tok}}$ tracks the
model's own loss (high-surprise tokens forced harder), forcing is
*corrective*; if it tracks position (early tokens forced, later ones
geodesic), forcing is *initialisation*; if it tracks nothing, the events
are semantic and F3 needs token classes.

### Result — **run 2026-09-26** on the `'attention'` arm: **UNIFORM**

First F1 run. Checkpoint `..._lr0p0012_attn_best.pt`, 16,384 tokens per
layer, TF32 off, gate 0 bit-exact.

| layer | mean | q05 | q25 | q50 | q75 | q95 | < 0.25 | > 0.75 | bimodality |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.559 | 0.425 | 0.517 | 0.568 | 0.610 | 0.661 | 0.0% | 0.0% | 0.407 |
| **1** | **0.894** | 0.739 | 0.825 | 0.882 | 0.950 | 1.091 | **0.0%** | **93.8%** | 0.322 |

**The pre-registered SPARSE criterion is not met, and not nearly.** It
required ≥ 30% of tokens below 0.25 or a bimodality coefficient above
0.555; the measurement gives **0.0%** and 0.322. The UNIFORM criterion is
met exactly: the interquartile range is **[0.83, 0.95]**, well inside the
[0.6, 1.6] band, with under 10% below 0.25. The distribution is tight and
unimodal — the histogram is a single narrow peak at each layer, not a
near-geodesic bulk with a forced tail.

**So the thesis wording is decided: *memory steers*, not *memory steers
occasionally*.** §2.4's third consequence — that "geodesic between events,
forced at events" might hold at the token level even though the average is
above 1 — is **refuted** for this arm. There is no sizeable class of
near-geodesic tokens. Every token is substantially redirected, and the
spread around that is narrow.

**Correlates, with one large confound.** The step-size correlation is
ρ = **−0.936**, which is essentially the normalisation rather than a
finding: R_tok is defined as a ratio to the step, so anything correlated
with step size inherits a correlation with R. That matters for reading the
rest of the row, because semantic mass — the only other substantial
correlate at ρ = **+0.319** — is itself expected to co-vary with step size
(heavier tokens move less). **It needs partialling out before "rare tokens
are forced harder" can be claimed**, and that is a ten-line addition to the
cell rather than a new experiment. Position in block (ρ = −0.122) and
next-token loss (ρ = −0.094) are weak. Token-level consistency across
layers is real: ρ = +0.530 between a token's layer-0 and layer-1
deflection.

The weak position correlation is the first evidence on the inference-time
question: deflection barely depends on how much prefix the register bank
has accumulated over 512 tokens, which is mild evidence that
generation-time R will not differ wildly from eval-time R. Mild, because it
carries the same step-size confound.

### Second arm — **`'attention_potential'`, run 2026-09-27**: UNIFORM again, more so

| layer | mean | q25 | q50 | q75 | < 0.25 | > 0.75 | bimodality |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.903 | 0.817 | 0.901 | 0.992 | 0.0% | 87.7% | 0.361 |
| **1** | **1.176** | 1.057 | 1.142 | 1.258 | **0.0%** | **100.0%** | 0.485 |

**100.0% of layer-1 tokens above 0.75**, against the `'attention'` arm's
93.8%, with an IQR of [1.06, 1.26] — every value above 1. So for this arm
the Vθ geodesic step lands further from the true next state than not
moving, *for every token measured*. UNIFORM is confirmed on a second,
structurally different arm.

Two numbers moved sharply from the first run and both are informative:

- **Layer-to-layer consistency rose to ρ = +0.805** (from +0.530). A token
  forced at layer 0 is forced at layer 1. Forcing is a property of the
  token, not of the layer.
- **Position in block reads ρ = −0.546** (from −0.122), quintile means
  1.363 → 1.079. Early tokens deflect much more. That is mechanically
  plausible here — the causal mask means token *t* has only *t* sources, so
  the exchange potential has almost nothing to act on at low *t* — **but it
  is confounded**, see below.

### The step-size confound, and the fix

R_tok is a ratio to the step, so any key co-varying with step size inherits
a correlation with it, and step size itself reads ρ = −0.925. The
position and step-size quintile profiles have nearly the same shape
(1.363 → 1.079 against 1.433 → 1.002), which is what mediation looks like.

**[Cell 6b-12](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-12) now prints a partial correlation** alongside the raw one:
both R_tok and the key are rank-residualised against step size and then
correlated. Validated on the toy harness, where it separates the two
cleanly (`position` raw −0.123 / partial −0.185; `mass` raw +0.020 /
partial −0.097). **Read the partial column.** The two runs above predate
it, so their position and mass correlations remain uninterpreted — a rerun
of 6b-12 on either checkpoint is minutes and would settle whether early
tokens really are forced harder.

### Third arm — **the conservative one, run 2026-09-27**: the mirror image

The prediction was near-zero deflection for every token. Confirmed, and it
upgrades the headline claim from an average to a per-token statement.

| arm at the clean layer | RMS | q05 | q50 | q95 | < 0.25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vθ geodesic + LN vs the full step | **0.0002** | 0.000 | 0.000 | 0.000 | **100.0%** |
| bare Vθ geodesic (LN off) | 0.675 | 0.287 | 0.606 | 1.071 | 3.3% |

**Every one of 16,384 tokens** deflects by less than 0.25, with all five
quantiles at 0.000 to three decimals. So "the trained step is the
projected damped Vθ geodesic step" holds token by token, not merely in
aggregate — and the mirror image of the two forced arms (0.0% below 0.25
there) shows the statistic is reading the forcing rather than producing
the pattern.

**And the per-token view separates two things the average could not.**
With LayerNorm switched off the deflection is **0.632** and *broad* —
q05 0.287 to q95 1.071. So on this arm the entire gap between the bare
geodesic step and the trained step is the LayerNorm constraint, and the
constraint's effect is strongly token-dependent. Vφ contributes
essentially nothing to either: it is the 0.0002.

**Two cell defects found and fixed by this run**, both mine:

- **The primary arm was tautological here.** F1's primary was
  `conservative + LN` = (Vφ on, RC off, LN on), which on a model with *no*
  reverse channel **is the full step** — R = 0 identically, gate 0
  restated. The first run reported 0.000 at every quantile and it meant
  nothing. Arm selection is now conditional: `conservative + LN` where a
  reverse channel exists, `Vθ geodesic + LN` where it does not.
- **Sarle's bimodality coefficient exploded** on the degenerate
  distribution (reported 1820.074), tripping the `> 0.555` branch and
  printing **"SPARSE forcing"** — the opposite of the truth. It now
  returns `nan` on near-zero variance, and a third reading, `NO FORCING`,
  is checked first, since the SPARSE/UNIFORM criteria were written for
  forced arms only.

### Fourth arm — **the `'none'` arm, run 2026-09-27**: the band was pre-registered and met

The last arm without a per-token distribution. The band was recorded before
the run: above 80% of tokens over 0.75, under 5% below 0.25, bimodality under
0.6. Measured at the clean layer: **100.0%** over 0.75, **0.0%** below 0.25,
bimodality **0.515**. **Prediction met on all three.**

| arm at layer 1 | RMS | q05 | q50 | q95 | > 0.75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| conservative + LN vs the full step | 1.048 | 0.955 | 1.029 | 1.191 | **100.0%** |
| Vθ geodesic + LN | 1.047 | 0.955 | 1.028 | 1.191 | 100.0% |
| bare Vθ geodesic | 1.289 | 1.139 | 1.267 | 1.493 | 100.0% |

**The distribution is tight, not merely shifted.** The interquartile range is
[0.99, 1.08] around a median of 1.03. Every token is displaced by about as far
as the step itself is long, and they are displaced by nearly the same amount.
Compare the conservative arm, where every token sits at 0.000, and the
exchange arm, where the median is 0.88 with a wider spread. Across the four
arms the reading is the same: forcing is uniform where it exists at all.

![Per-token deflection on the `'none'` arm: one tight spike at R = 1, no
near-geodesic population, and the correlate panel whose apparent trend is
mostly step size](figures/forced_lagrangian/f1_per_token_none_arm.png)

**Vφ is invisible again, now per token.** Dropping Vφ from the arm moves the
whole distribution by 0.001 in RMS and leaves every quantile unchanged to
three decimals. The two top rows of that table are the same curve.

**The correlate panel is the one thing in this figure to distrust.** Raw
Spearman says semantic mass tracks deflection at +0.437, which looks like a
real mechanism. Controlling for step size it falls to **+0.081**. Step size
itself correlates at **−0.833**, and the quintile means in the right-hand
panel of the figure run over a range of 0.99 to 1.08, a span of nine percent
drawn across the full height of the axis. The eye reads a strong effect where
the partial correlation says there is almost none. This is exactly why the
partial columns were added after the exchange arm, where the same confound
reads −0.936.

**Still open:** nothing on F1. All four L=2 arms now have a per-token
distribution.

**Harness (2026-09-25).** Random-init toy at the live configuration:
gate 0 passes at $0.000\mathrm{e}{+00}$; all quantities compute; the
reading logic fires; weights, gate and warmup buffer restore bit-exactly.
At random init the reading is UNIFORM (99% of layer-1 tokens above 0.75),
which is what an untrained reverse channel with the gate forced open
should give and says nothing about the trained model.

### 3.2 F2 — does the forcing shrink with depth? (needs the L=4 run)

E1 at L=4 (and at L=8 on the earlier ladder arm if its gate state permits).
Per-step geodesic segments are shorter with more layers; the reverse
channel may need to redirect less per layer, or may not.
**Pre-registered:** no strong prior on the sign; the *shape* of
$R(\mathrm{geo})$ versus $L$ is the result. If it falls, L=2 is a floor and
the geodesic share of the dynamics grows with depth. If it is flat, the
forcing is a fixed fraction of every step and depth does not buy
geodesicity.

### 3.3 F3 — what triggers the forcing? (minutes on F1 captures)

Conditional on F1 returning SPARSE. Which tokens are the events: by
part-of-speech class, by position, by register age (how recently the
registers read were written), by the surprise of the token itself and of
the token *predicted*. The E1 captures already carry `r` and `salience`
per layer, so register age is available without re-running.
**Pre-registered:** the reverse channel reads registers and registers
change slowly (master doc §6.6), so forcing should be *smooth in position*
and *spiky in surprise*; the opposite would say the bank is being rewritten
every token, which the salience decay makes unlikely.

### 3.4 F4 — forcing as an anomaly score (hours)

The hallucination claim, re-based. Compute the per-token forcing on
held-out text and on the same text with controlled corruptions (swapped
entities, negated clauses, shuffled sentences); ask whether the forcing
distribution separates them, and at what layer. **Pre-registered:** the
null distribution of $\kappa_g$ on clean text is what F1 measures; the
claim survives only if corruptions land in its tail at a rate a simple
loss-based detector does not match. Loss is the baseline to beat, and it
may win.

### 3.5 F5 — the conservative-only baseline: PARFLM trained without the Fock mechanism (one full run)

**Promoted 2026-09-25**, from "can $V_\phi$ be active at all?" to the
control the whole programme has been missing. It is the arm that says what
the conservative architecture achieves *on its own*, from scratch, with
every parameter free to compensate.

**Why the existing numbers do not answer it.** Three measurements look
like they price the Fock mechanism and none of them does:

| measurement | value | why it is not the answer |
| --- | ---: | --- |
| 6b-8 ablation A, L=2 | 248.37 vs 66.22 (**+275%**) | inference-time removal from a *trained* model; already labelled an upper bound in [`Fock_Mechanism_Efficiency_Across_Layer_Depth.md`](Fock_Mechanism_Efficiency_Across_Layer_Depth.md) §6.1 |
| E5 at λ = 0 | **271.83** vs 69.47 (3.91×) | the same ablation, reached continuously; same objection |
| 6b-8 ablation B, L=2 | 878.33 (+1226%) | measures out-of-distribution sensitivity, recorded as a design failure (§6.2 there) |

All three take weights trained *with* the reverse channel and then remove
it. Every other parameter was fitted in its presence, so the model is out
of distribution the moment it is gone. The honest reading of 271.83 is
**an upper bound on the damage**, not a prediction of what a
conservative-only model reaches.

**The counter-evidence is already in the ladder.** The L=1 run trains with
a register bank that is read but never updated (protocol §6.1) — a
crippled Fock mechanism, from scratch — and lands at 87.09, **+30%** over
L=2's 66.98, not +275%. A model trained with the mechanism impaired
adapts; a trained model with the mechanism amputated does not. That gap
between +30% and +275% is the size of the effect this run measures.

**What the arm retains.** Switching the reverse channel off removes the
register-to-token path only. The model keeps $V_\theta$ (depth-conditioned
anisotropic Gaussian), $V_\phi$ (`structural_competitive`, gathered top-k
with k = 16, multi-head) and the ξ content routing — genuine token mixing.
This is not a context-free model, and it should not be compared to a
bigram floor as though it were.

**Configuration.** One knob: `REVERSE_CHANNEL = False` in Cell 0, at
`LADDER_L = 2`, `LADDER_MECHANISM = 'none'`, `LADDER_LR = 1.2e-03`,
32,500 steps — everything else identical to ladder run 3, which is the
paired comparison. Verified locally: `reverse_ch` and
`reverse_channel_scale` become `None`, the `_fock_layer_step` guard skips
the increment cleanly, forward and backward run, `V_phi` still receives
gradient, and `register_embed` / `creation_gate_qkv` receive **none** — the
bank is created and destroyed but never read, so the Fock mechanism is off
rather than merely quiet. Parameter difference is ~1% (the `reverse_ch`
module).

**Tag safety, already applied.** `REVERSE_CHANNEL` did not reach the
variant tag, so this arm would have shared a Drive folder with the
full-Fock L=2 run and silently resumed from its checkpoint. Cell 0 now
appends `norc` when the reverse channel is off, and prints a
conservative-only banner. This is not a ladder point: the ladder varies
depth, this varies the architecture.

**Pre-registered: 105, band 85–140.**

Reasoning, with the quantity that could turn named per the forecast rule
(checklist §8): the arm keeps two real context mechanisms, and the L=1
static-bank point shows that from-scratch training recovers most of what
ablation destroys. **The quantity that could turn is $V_\phi$'s share of
the step.** E5 measured it at 6.0% (layer 0) and 0.5% (layer 1) under
competition from the reverse channel. If from-scratch training grows it
into the tens of percent, the run lands at the low end or below. If it is
structurally capped — the gathered top-k force scale, which is what this
experiment was originally about — the model has almost no context mixing
left, and the result could land above 150 and vindicate the ablation
numbers after all. The band is therefore wide on the high side by
construction.

This is the programme's fourth forecast; the record is 0 for 3, and all
three misses came from extrapolating one trend through a turn.

**Result — run 2026-09-25: 87.93 settled** (best 85.90; final 88.82).
Ladder protocol §5.6 has the full reading. Three things carry into this
document:

1. **The price of the Fock mechanism is +31.3%** (66.98 → 87.93, +0.272
   nats), ratio to the matched GPT-2 1.765 against 1.345. Large, and the
   biggest single term in the mechanism ladder — but not the 3.9x the
   ablations implied.
2. **The inference-time ablations overstated it by 2.9x in PPL ratio and
   4.9x in nats.** Ablation A said 3.75x, E5 at λ = 0 said 3.91x, the
   truth is 1.31x. Both were labelled upper bounds; now the looseness is
   measured. **§2.6's list of things given up gains a line: no "+275%" or
   "3.9x" figure may be quoted as the price of the mechanism.**
3. **V_φ did not grow — measured, correcting an inference made here.**
   After the run landed at the bottom of its band this section inferred
   that V_φ had probably taken over once uncontested. E1 on the resulting
   checkpoint (master doc §4.9) says otherwise: V_φ moves the step's
   deflection by −0.0015, against LayerNorm's −0.669. Trained with no
   competition at all, the pairwise potential is still inert. **F5's
   original question is answered in the negative: V_φ's inertness is a
   V_φ/PARF matter, not crowding-out by the Fock mechanism.** How the arm
   *did* reach 87.93 — refitting V_θ, the embedding, the head — is open.
4. **Riemannian geodesics exist, and this is the only model in the corpus
   where they do.** At the one dynamically clean layer the step is the
   damped V_θ geodesic step followed by LayerNorm, to R = 0.0003. The
   framework's geometric claim is exactly true of *this* architecture, and
   the ladder prices it: **31.3%**.

Prediction scored: **band hit** (105, band 85–140), point high by 16%.

**What it settles.** The price of the Fock mechanism, measured rather than
ablated — the number the model card has been waiting for. It also gives
§2's reformulation its denominator: "the register bank supplies the
forcing that redirects the motion" is worth stating only if the motion
without it is materially worse, and this says by how much. Secondarily, it
answers the original F5 question: if $V_\phi$ is inert here too, with no
competition at all, its inertness is a $V_\phi$/PARF matter and no amount
of turning the Fock mechanism off recovers it.

### 3.6 F6 — corpus dependence: does the forcing dominate on TinyStories? (two training runs)

**Question.** E1/E5 say the reverse channel dominates the dynamics *on
OpenWebText*. Is that the model, or the corpus? TinyStories has a
vocabulary of ~12,700 used types, short sentences, and simple syntax; the
suspicion is that a corpus with more locally predictable structure lets
the pointwise potential carry more of the prediction, and the exposure to
non-conservative forces is smaller or differently distributed.

**Design.** Train the same L=2 `'none'` configuration on TinyStories
(same tokenizer, same LR, same schedule shape; the budget can be shorter
since TinyStories converges in far fewer tokens — pre-register the step
count before launch) and a matched GPT-2 on the same data. Run E1, E5 and
F1 on the result. Compare not the absolute PPLs across corpora but three
corpus-relative quantities:

| quantity | OWT value | reading on TinyStories |
| --- | --- | --- |
| R(geo) at λ = 1, layer 1 | 1.03 | lower ⇒ the potential carries more of the step |
| PPL(λ = 0) / PPL(λ = 1) | 3.91 | the price of the pure geodesic, dimensionless across corpora |
| PPL(λ = 0) against the corpus's own bigram floor | ≈ bigram | whether the unforced motion is more than an n-gram model *anywhere* |
| F1 sparsity at λ = 1 | (pending) | whether forcing concentrates on entity/name tokens |

**Pre-registered, with both mechanisms stated because they point in
opposite directions.**

- *H1 (the local-structure hypothesis).* Simpler local statistics → the
  potential predicts more on its own → R(geo) lower, price ratio below
  3.9, unforced PPL clearly above the bigram floor. This is the
  suspicion that motivates the experiment.
- *H2 (the contextual-structure hypothesis).* What makes TinyStories
  predictable beyond n-grams is *story state* — which character is
  acting, what was said two sentences ago — and that is exactly what a
  register bank carries and a pointwise potential cannot. Then the
  reverse channel dominates at least as much, but the forcing is
  *sparser*: it fires on the tokens where story state is consulted.
- *The quantity that decides:* the price ratio for H1 versus H2's
  dominance, and F1's sparsity for H2's distribution. The two hypotheses
  can both be partly right — a lower price ratio *and* sparser forcing —
  and that outcome would be the most informative one.

**Cost.** One L=2 CfC+BAOAB run on TinyStories (hours at a reduced
budget), one matched GPT-2 (about an hour), then three zero-training
cells. Requires a corpus switch in the ladder notebook (data loading, the
TinyStories unigram file for the mass mode) and in the GPT-2 baseline
notebook.

---

## 4. Where the paper already has the machinery

Three sections of `paper_v5` turn out to contain the reformulation's
formal apparatus, written for a different purpose:

- **§13, the STP loss as normalised normal acceleration.** This is
  $\kappa_g$ up to normalisation. Written as a diagnostic to be driven
  down; in the reformulation it is the forcing measurement.
- **Appendix A1, the non-autonomous framework** — "two non-autonomy
  mechanisms", the fibre-bundle geometry and holonomy, adiabaticity. A
  time-dependent forcing from a slowly changing register bank is exactly a
  non-autonomous system with an adiabatic parameter. The reformulation
  should be written *in* this language rather than beside it.
- **§17h, first-order sufficiency.** E3's L=2 finding — the layer-1
  "velocity" is the embedding-projection step — is direct evidence for the
  depth-memory mismatch that section describes.

---

## 5. Ledger

| item | status | date |
| --- | --- | --- |
| reformulation stated (§2) | drafted; wording of the strong form held for F1 | 2026-09-25 |
| F1 | **UNIFORM on the two forced arms; NO FORCING on the conservative one.** `'attention'`: 93.8% above 0.75. `'attention_potential'`: **100.0%**, IQR [1.06, 1.26], every token above 1. Layer-to-layer consistency +0.805. Conservative arm: **100% of 16,384 tokens below 0.25**, all quantiles 0.000 — the 0.0003 holds per token. Two cell defects found and fixed (tautological primary arm, bimodality on a degenerate sample) | 2026-09-27 |
| E5 | **run**: 3.91× price, no knee; layer-1 direction set by the readout; V_φ 6% / 0.5% direct | 2026-09-25 |
| F2 | needs L=4 (ladder run 4, queued) | — |
| F3 | conditional on F1 SPARSE | — |
| F4 | designed | — |
| F5 | **run: 87.93**, +31.3% vs the mechanism on; ablations overstated by 2.9x. Band hit (105, 85–140). Follow-up: confirm V_φ's share on this checkpoint | 2026-09-25 |
| F6 | designed; corpus dependence (TinyStories); two training runs | — |
