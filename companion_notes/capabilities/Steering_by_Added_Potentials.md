# Steering by Added Potentials

**What this note is.** A proposal: steer a trained conservative model at inference by adding a user-defined potential to each token's landscape. What the conservative structure guarantees about such a term, how it would be added, and the CPU test that decides whether it is better than activation steering on a transformer. Status 2026-12-04: proposal, test designed, not run.

## 1. The capability

Add a scalar potential $U(h)$ to the potential a token descends at chosen layers: an attractive Gaussian well centred on a target state, or a repulsive one centred on a state to avoid,

$$U(h) = \mp \beta \exp\Big(-\frac{\lVert h - c \rVert^{2}}{2 s^{2}}\Big),$$

with depth $\beta$ (the strength), width $s$ (how far its influence reaches) and centre $c$. Its force $-\nabla U$ joins the step's forces.

Three properties follow from the structure of the model.

- **The step stays a gradient flow.** $U$ is a scalar function of the token's own state, so the step remains conservative per token at fixed context, and the energy accounting of the model still holds.
- **Steering stays bounded.** Within a layer the token's energy, kinetic plus potential, can only fall through friction. With $U$ bounded below, a strong steering term changes where the token goes but cannot make its trajectory run away; the LayerNorm projection after each layer bounds the state as well.
- **Terms compose, and report their effect.** Two steering terms add as potentials. The work each did on a token, the integral of its force along the step, is an exact ledger of how much it moved that token.

Activation steering on a transformer adds a fixed vector to the residual stream. It is easy and often works; it is not a potential, has no width, and at high strength it is known to cost fluency.

## 2. How it would be added

- **The centre.** From data: the mean hidden state at layer $\ell$ over tokens in contexts about the target topic, minus nothing (an attractor) or used as a state to repel. Validation text supplies both topic and neutral contexts.
- **Where it acts.** In the explicit kick, as an extra force, at the layers chosen; strong, narrow wells could instead join the exact damped flow, as the exact Poisson-mode wells do, so that a stiff steering term is integrated without a step-size limit.
- **What is held fixed.** The trained weights; nothing is retrained.

## 3. The test that decides it (CPU)

- **Models.** SR2-NP-L8, and GPT-2 W2, the transformer of the same depth and width trained on the same tokens, with activation addition at the matched layer.
- **Sweep.** Strength from zero up to where fluency collapses, at two or three widths for the potential.
- **Measures.** For each strength: the share of sampled continuations that reach the target topic (a word list, fixed in advance), the perplexity of the continuations under a fixed reference model (fluency), and the rate of repeated n-grams.
- **Decision.** Plot topic share against fluency for both models. The capability is real if the conservative model's curve dominates: more topic at equal fluency, over the range a user would use. Calls to set before the sweep is read.

## 4. Risks

- The trained wells may override a weak steering term and resist a strong one; the curve could be flat until it breaks.
- The LayerNorm projection after every layer bounds both models' states, so the stability advantage may be smaller than the energy argument suggests.
- Topic share by word list is a crude measure of steering; it is chosen for being fixed in advance.
