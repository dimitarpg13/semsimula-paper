# 7. The CPU Queue

**What this file is.** The series step's CPU tests waiting to run, in the order agreed with the author. Each entry sets out the question, the data, the method, the measures, the proposed calls and the cost, in enough detail to write the script. A test that runs gets its own note in this folder and leaves the queue. The GPU items stay in [file 6](06_Verification_and_Cost.md), §6.6.

## Contents

- [7.1 First: the splitting error](#71-first-the-splitting-error) (run on 2026-12-21: [file 8](08_The_Splitting_Error.md))
- [7.2 Candidates, not yet agreed](#72-candidates-not-yet-agreed)

## 7.1 First: the splitting error

**Status.** Run on 2026-12-21; the results, the scored calls and the readings are in [file 8](08_The_Splitting_Error.md). SPL1 hit, SPL2 missed (the trained step is outside the asymptotic regime, not a fault of the test, file 8, §8.8), SPL3 missed: at the trained step the series step is not closer to the flow. The test was first in the queue by the author's decision of 2026-12-13, and the calls SPL1–SPL3 were confirmed by the author on 2026-12-21, before the run. What follows is the design as registered, with one correction.

**The question.** Which step lands closer to the continuous flow of the layer's equation, the current one or the series step? Both are splittings of the same frozen equation ([file 4](04_The_Scheme_and_the_Gradient.md), §4.2). The series step is symmetric (Strang), so second-order accurate: its expansion in $\Delta t$ is exact through the second-order term, and its leading error is the third-order term. (Correction, from [file 8](08_The_Splitting_Error.md), §8.3: the current step is not symmetric. Its friction sub-step follows the whole kick, so it is first-order accurate in the coupling of force and friction, as the book's `cor:gx-order` (§9.8) states. This section first treated both steps as symmetric.) The size of that term is set by how the part in the exact flow and the part in the kick fail to commute.

The series step removes the low-rank part's own share of that error. The current step's kick integrates the 16 softer modes of $L$ as leapfrog would, with a local error of order $(\omega \Delta t)^{3}$ for each. Off $\mathrm{span}(U)$ it also splits the friction from the drift. The series step does neither. But the force left in the kick in both steps, the diagonal springs $f_a$ and the bank's nonlinear remainder, does not commute with $L$. Moving the soft modes from the kick to the flow changes those cross terms too, and they can grow or shrink: a splitting's error does not fall by force when more of the field is integrated exactly. So the answer has to be measured.

Two readings bound what to expect. The 16 softer modes are soft: on SR2-NP-L8, moving all 32 modes into the exact flow with the current friction split moves perplexity by 0.041% (variant m32, file 4, §4.4). And that number cannot decide the question, since it measures how far a model trained under the current step moves, not which step is closer to the flow. The book states the question as not measured (§30.4, `par:cfp-series-step`). This test measures it.

**Data.**

- **Model.** SR2-NP-L8, best checkpoint, rebuilt from its tag by [`debug/code_arm.py`](../../../notebooks/conservative_arch/scaleup/debug/code_arm.py); evaluation mode, layer checkpointing off. The same model as the eigensolve study's CPU reading ([eigensolves_optimization/07](../eigensolves_optimization/07_The_CPU_Reading.md)).
- **Tokens.** The 16 validation windows of that reading: 4 batches of 4 windows of 512 OpenWebText validation tokens, batch seed 20261009.
- **States.** At each layer $\ell = 0, \dots, 7$, the input state $(h, v)$ and the frozen context of the trained forward pass, run with the current step. Both steps and the reference start from the same state, so the test measures the error of one layer step, not an error carried through the stack.

**The equation.** The layer's frozen equation ([file 2](02_The_SVD_in_the_Layer_Step.md), §2.1). The context $\xi$, the well bank and the low-rank operator $L = G G^{\top}$ are computed once at the layer's input and held fixed. Each token then moves under

$$
\dot{h} = v, \qquad \dot{v} = -\gamma v + \frac{f(h)}{m},
$$

over depth time $\Delta t = 1$, with $f$ the force the layer's kick evaluates. The comparison is made before the LayerNorm projection, which is not part of the equation. In both steps the flow and the kick add up to this field (file 4, §4.2), so both are splittings of it.

**The reference.** The same equation integrated in $n$ sub-steps of length $\Delta t / n$ by the series step. Each sub-step is a full A, B, A sequence, with the kick evaluated at the sub-step's midpoint and the frozen quantities unchanged. It is run at $n = 64$ and $n = 128$. Two checks make it a reference:

1. **Convergence.** The runs at $n = 64$ and $n = 128$ agree.
2. **No favoured scheme.** The current step at $n = 64$ agrees with the series step at $n = 64$ to the same level. So the reference does not favour the scheme it is built from: both converge to the same flow.

**The measures.** For each layer and token, the error of each step's output $(h_{\mathrm{out}}, v_{\mathrm{out}})$ against the reference's $(h_{\mathrm{ref}}, v_{\mathrm{ref}})$, relative to what the reference moves:

$$
e_h = \frac{\lVert h_{\mathrm{out}} - h_{\mathrm{ref}} \rVert}{\lVert h_{\mathrm{ref}} - h_{\mathrm{in}} \rVert}, \qquad
e_v = \frac{\lVert v_{\mathrm{out}} - v_{\mathrm{ref}} \rVert}{\lVert v_{\mathrm{ref}} - v_{\mathrm{in}} \rVert}.
$$

Reported per layer, for both steps:

- the median, the 90th and 99th percentiles and the largest value of each error over the tokens;
- the per-token ratio of the series step's error to the current step's, its median, and the share of tokens on which the series step is closer.

**The order check.** Both steps are also run as two half steps of $\Delta t / 2$. With a third-order local error, halving the step divides the error of one step by 8, so the two half steps' error is about a quarter of one full step's. If the measured factor is far from that, the layer is outside the asymptotic regime, where "second order" does not order the errors, and the comparison there is read as such. This matters most in the stiffest layer: the stiff modes are exact in both steps, but $\omega \tau$ reaches 1.99 there (file 6, §6.2).

**Calls, proposed 2026-12-13, confirmed by the author 2026-12-21; scored in [file 8](08_The_Splitting_Error.md), §8.8.**

- **SPL1 (the reference holds).** At every layer the reference's own error, $n = 64$ against $n = 128$, is below a tenth of the smaller of the two steps' median errors. The current step at $n = 64$ agrees with the series step at $n = 64$ within the same tenth.
- **SPL2 (the regime).** At every layer, the two half steps' median error is between a sixth and a third of the full step's, for both steps.
- **SPL3 (the series step is closer).** At every layer the series step's median $e_h$ and median $e_v$ are below the current step's.

No call on the size of the gain; the ratio is reported.

**What it would change.** If SPL3 hits, the book's "not measured" in §30.4 becomes the measured statement, and the result gets its own note. If it misses, the book says the series step is not closer to the flow, and the case for it rests on its cost alone. If SPL1 or SPL2 misses, the test is repaired before anything is read.

**The script.** Written as [`debug/splitting_error.py`](../../../notebooks/conservative_arch/scaleup/debug/splitting_error.py) ([file 8](08_The_Splitting_Error.md), §8.4): it records each layer's inputs with a wrapper on the layer step's core, rebuilds both steps in float64 from the model's own functions and calls `_layer_forces` at any state. The plan as registered: it reuses the hooks of [`debug/eigensolve_routes.py`](../../../notebooks/conservative_arch/scaleup/debug/eigensolve_routes.py), where `lowrank_modes` hands over each layer's factor $G$ and the first `lowrank_damped_substep` of the layer hands over the mass and the state. It also reuses the switch's substep `cfc_baoab.lowrank_series_damped_substep` ([file 5](05_Implementation.md)). The new piece is calling the layer's force $f$, with its frozen quantities, at arbitrary states, which the reference's sub-steps need. How the model exposes that has to be read from the code before the script is written.

**Cost.** CPU, on machine A, run alone. Per layer it needs about 260 force evaluations:

- 2 for the two steps;
- 4 for their half steps;
- 64 and 128 for the series reference;
- 64 for the current step's reference.

That is about 2,100 force evaluations for eight layers, on one batch of 4 windows (2,048 tokens) at a time. The peak memory is estimated on one batch, under the watchdog, before the full run.

## 7.2 Candidates, not yet agreed

Two further CPU tests follow from what the book leaves open in §24.13 (`par:su-series-step-cost`). Neither is in the queue until the author agrees.

- **The 2B model's stiffest layer.** On SR2-NP-L8-2B, layer 7, whose largest $\omega \tau$ is 3.27: the series at 20, 22, 24 and 30 terms against the float64 eigendecomposition, as in file 6, §6.2. This is the accuracy half of the open question about the extra terms. Their cost is a GPU question.
- **Generation.** The laptop CPU's generation benchmark (book §C.10) rerun with the switch on, for the two-layer and the eight-layer model. Generation runs the same layer step on each new token, so it would drop the eigensolve too.
