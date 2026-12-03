# The Final-Weights Checks: Causality and Conservativity

**Status 2026-12-03: method note.** The two checks every published ladder model runs on its final weights before its card states it is causal and conservative: the independent [causality check](#n-causality-check) and the [conservativity test](#n-conservativity-test). The model cards and the companion notes link the first mention of either check in each section to its definition here. Both checks run on CPU, on the model built through the ladder notebook's own Cells 0 to 5b on the best checkpoint.

**In brief.**
- **The causality check** asks whether any output depends on a later token. Three direct tests: future perturbation and batch independence must give exactly zero difference in the logits, and prefix-only scoring must agree with full-sequence scoring to float precision (§2).
- **The conservativity test** asks whether the trained force on each token, at fixed context, is a gradient of its own state: a symmetric Jacobian and zero work around closed loops, within thresholds written before the first run (§3).
- **Why both.** The in-flight leak monitor (SCAF) audits training; these test the weights that are published. Conservativity is a design property that training could in principle break, and the router of $V_{\phi}$ carries a term that is not a gradient by construction.

## Contents

- [1. Why the checks exist](#1-why-the-checks-exist)
- [2. The causality check](#2-the-causality-check)
- [3. The conservativity test](#3-the-conservativity-test)
- [4. Files](#4-files)

## 1. Why the checks exist

A language model is causal if the output at position $t$ depends only on the tokens up to $t$. The ladder's models mix context through several mechanisms (the context channels, the pair force, the registers and their wells), any of which can leak the future through a bug, as one did in the explicit integrator of an earlier model family ([Causal_Leak_in_SPLM_Integrate_Bug_and_Fix.md](../Causal_Leak_in_SPLM_Integrate_Bug_and_Fix.md)). A model is conservative, in the book's property (C), if at fixed context each token's force is the gradient of a potential in that token's own state. The step is built from terms that are gradients by construction, but the trained network is what the card describes, so the claim is tested on the trained weights.

<a name="n-causality-check"></a>

## 2. The causality check

All three tests run in eval mode, the mode every reported perplexity uses.

1. **Future perturbation.** For several cut points $p$, the tokens after $p$ are replaced by random tokens, over several draws. The logits at positions up to $p$ must be bit-identical to the unperturbed ones.
2. **Batch independence.** One sequence of the batch is replaced entirely. The logits of the other sequences must be bit-identical.
3. **Prefix-only scoring.** At sampled positions $t$, the model is fed only the tokens up to $t$, and the logit at $t$ is compared with the full-sequence logit at $t$. The check reports the largest logit difference and the leak tax in nats, the change in loss from scoring this way. Float noise is expected here, because a shorter sequence changes the order of the reductions.

The validation perplexity on the local data is printed as well, as a check that the checkpoint loaded. A model passes when tests 1 and 2 are exactly zero and test 3 is at float level. When a test flags a float-level difference, `debug/causality_svd_fallback_probe.py` checks whether it comes from the batch-wide fallback of the PMX eigensolve rather than from a leak, as on PMX-K16-NP.

<a name="n-conservativity-test"></a>

## 3. The conservativity test

**The claim tested.** For each token $t$, with the other tokens' states and the context channels held fixed, the trained force on token $t$ as a function of its own state $h_t$ is a gradient. Causal forces act one way between tokens, so no single energy exists for the whole sequence; that is neither tested nor claimed.

**The data.** One forward pass over 256 validation tokens captures every layer's input state. Per layer and for 5 token positions, each force term $F(x)$ is evaluated with row $t$ of the captured state replaced by $x$: the force of $V_{\theta}$, the force of $V_{\phi}$, the wells' force where the model has them, their total (the conservative force the step uses), and the reverse channel where present.

**Jacobian symmetry.** With 12 random pairs of probe vectors $(u, v)$, the quantities $u^{\top} J v$ and $v^{\top} J u$ are each computed from one vector-Jacobian product, and

$$\mathrm{asym} = \frac{\mathrm{RMS}(u^{\top} J v - v^{\top} J u)}{\mathrm{RMS}(u^{\top} J v,\ v^{\top} J u)} .$$

A symmetric Jacobian gives float noise. The same symmetry is also read by finite differences of the force itself, with steps of $10^{-3}$ of the state's norm. That reading is descriptive only: in float32 its floor, $3 \times 10^{-4}$ to $10^{-2}$ even for the exact analytic force of $V_{\theta}$, exceeds the threshold.

**Closed-loop work.** Around 2 circles per token in random planes through $h_t$, of radius 2% of $\lVert h_t \rVert$, with 48 points each,

$$\mathrm{loop} = \frac{\lvert \oint F \cdot dx \rvert}{\sum \lvert F \cdot \Delta x \rvert} .$$

**The verdict, stated before the first run (2026-10-07).** A term is conservative if both readings are at most $10^{-3}$ at every layer, for the worst token; float32 noise sits around $10^{-6}$ to $10^{-4}$. It is not conservative if either reading is $0.1$ or more, and unclear in between. The test counts only if its two controls behave: the reverse channel of G2 must read not conservative and the total of F3.1 conservative.

**The router term.** $V_{\phi}$ selects its sources with a straight-through mask, so its autograd derivative treats part of the force as a constant and is symmetric by construction, while the real force carries a router term that need not be a gradient. A separate mode measures that term exactly, from the force as trained against the force with the score head's query input detached, and reports it as a share of the $V_{\phi}$ force and of the total. Selecting a hard top $k$ also makes the potential of $V_{\phi}$ switch when the selected set changes, so the field is a gradient piecewise; the small loops rarely cross a switch.

**A correction.** Before 2026-11-25 five scripts, this one among them, read every layer with the last layer's depth code; the corrected readings are in [Depth_Code_Correction.md](Depth_Code_Correction.md).

## 4. Files

- `notebooks/conservative_arch/scaleup/debug/causality_check_checkpoint.py`: the [causality check](#n-causality-check). Output: `causality_check_output.txt` in the model's results folder and on its card.
- `notebooks/conservative_arch/scaleup/debug/conservativity_test_checkpoint.py`: the [conservativity test](#n-conservativity-test), with the option `router` for the router term. Outputs: `conservativity_test_output.txt` and `conservativity_router_term_by_position_output.txt`.
- `notebooks/conservative_arch/scaleup/debug/causality_svd_fallback_probe.py`: the probe that separates the eigensolve's batch-wide fallback from a leak.
- The in-flight leak monitor: [Framework_for_Causal_Analysis_SemSimula_Models.md](../Framework_for_Causal_Analysis_SemSimula_Models.md) and the audits recorded in each run's `scaf_leak_monitor.jsonl`.
