# Does Reading the Whole History Take a Model Out of the v0 Class? An Investigation Plan

**Status 2026-12-01: plan only, nothing run. This question gates the next book release (decided 2026-12-01).** **2026-12-15:** M1 for SR2-NP-L8, the one mechanism it has, is set up as a direct test of the class question, with a copy test: [The_v0_Class_Test.md](The_v0_Class_Test.md), run on SR2-NP-L8 and SR2-NP-L8-2B with calls V1 to V6 scored: neither trained model is a v0 simulator in effect; the read they need reaches beyond 256 of their 512 positions, and they copy by content over every distance tested. It came out of the book audit of 2026-12-01 (finding E18).

## Contents

- [1. The question](#1-the-question)
- [2. Why it matters](#2-why-it-matters)
- [3. Hypotheses](#3-hypotheses)
- [4. Plan](#4-plan)
- [5. What each outcome changes in the book](#5-what-each-outcome-changes-in-the-book)
- [6. Order, cost and decision points](#6-order-cost-and-decision-points)
- [7. Questions for the author](#7-questions-for-the-author)
- [References to read and check](#references-to-read-and-check)

## 1. The question

### 1.1 The v0 class and its ceiling

The book defines the v0 class in §11.2 (`subsec:v0class`, p. 136). A v0 simulator integrates the damped Euler–Lagrange flow on a configuration manifold $\mathcal{M}$ whose dimension is fixed at calibration time: $\dim \mathcal{M} = O(d) + O(K) + O(N_{S}) + O(P)$, with state dimension $d$, **context width $K$**, structure inventory $N_{S}$ and parameter slot $P$. It works at finite precision $\epsilon$. Three structural facts are stated:

- (a) $\dim \mathcal{M}$ is fixed; it does not grow during inference;
- (b) the cast of particles is fixed;
- (c) the potential has bounded Hessian, so with damping the Lyapunov spectrum is negative on average.

The ceiling (Theorem 61, `thm:v0-ceiling`, p. 138) follows from these. At precision $\epsilon$ the state takes at most $N_{\epsilon}(\mathcal{M}) = 2^{O(\dim \mathcal{M} \log(1/\epsilon))}$ values. The update $\delta(s, x)$ is a deterministic function of the **current state $s$ and the current input $x$**, and nothing makes the state space grow. So the simulator is a deterministic finite automaton and accepts at most the regular languages. The predicted Dyck collapse depth of §11.3 comes from the same state capacity.

### 1.2 Where the trained models may leave the class

Two mechanisms in the trained models read **every earlier token** at every step.

- **The top-k pair force $V_{\phi}$** (PARFLM, the Fock models, SR2 and the PMX arms). To pick its $k$ sources it scores every earlier position, and at decoding it must keep every earlier state. The book says so itself (§25, p. 409): "The runtime state of the trained form is thus $O(T)$."
- **The content-addressed context channels** of every Gen 3 model (family E, `par:cm-family-e`, p. 406). Each channel is a softmax over the earlier states with a distance bias and a query–key content term. Appendix C.10 (p. 613) calls it "five-head attention with a distance bias". The channel value at position $t$ needs the key and state of every earlier token, so it is no longer a fixed-size running average.

In both cases the step at position $t$ is a function $\delta(s_{t}, x_{t}, H_{t})$ of the current state, the input, and the history $H_{t}$ of all earlier states. The information the model must keep to continue grows as $T d$ numbers. Premise (a) therefore appears to fail, and the finite-automaton argument of Theorem 61 does not apply as written. The proof needs the next state to depend on the current state and input alone.

Which models keep a fixed-width context:

| model | context mechanism | fixed width? |
| --- | --- | --- |
| original SPLM | cumulative-mean or exponential-moving-average channels, updated recursively | yes |
| Gen 3 channels without the content term | exponential moving averages | yes |
| Fock register path alone | a pool of a fixed number of registers | yes, for the register path |
| any model with the top-k pair force | reads all earlier states | apparently not |
| every Gen 3 model (family E) | content-addressed softmax over all earlier states | apparently not |

So the question is not only PARFLM's. It concerns every trained Gen 3 model in the book.

### 1.3 The book's claims at stake

Located in main.pdf as built on 2026-12-01:

- "at most a finite automaton": pp. 6, 41, 135, 137, 164, 293, 577 and 587. On p. 293 (§17) it is said of PARF-augmented SPLM; the others are summaries or the theorem itself.
- p. 308 (§21, Fock-PARFLM opening): the fixed-dimensional state space "confines the model to regular languages".
- p. 163 (§11): "a two-layer model sits below the constructive floor for generating such derivations, whatever its training."
- §11.3 and the falsifier programme (§11.8, p. 158): the predicted Dyck collapse depth, wherever it is applied to trained models.
- p. 19 (Summary of Results, "Expressivity"): attention without serial chain-of-thought "sits in $\mathrm{TC}^{0}$". This contrast is drawn while the conservative models carry an attention-like read themselves.

## 2. Why it matters

- **The ceiling the templates must lift.** The programme's second central claim is that semantic templates will lift expressivity beyond that of attention transformers. If the trained Gen 3 models are not v0, the baseline they start from is not the regular languages. It is whatever class an attention-like read places them in, plausibly the same class as attention at finite precision. The claim must then be measured against that class.
- **The Dyck predictions.** The collapse depth $D^{\ast}$ is derived from the state capacity of a fixed-width model. If the trained models read the history, $D^{\ast}$ need not bind them.
- **The classes are incomparable.** Regular languages and constant-depth threshold circuits are different kinds of class. A fixed-depth attention model can, in principle, count (majority), which no finite automaton can. Whether it can recognise every regular language is tied to open questions in circuit complexity. Moving a model from "regular" to "attention-like" is a change of kind, not of degree.

## 3. Hypotheses

The investigation decides between these; none is assumed.

- **H-A. The history read leaves the class.** Any model whose step reads an unbounded set of earlier states (the top-k pair force, family-E channels) violates premise (a), and Theorem 61 does not apply. At finite precision and fixed depth $L$, such a model is bounded instead by a constant-depth circuit class, as soft-attention transformers are.
- **H-B. The trained read is effectively local.** The architecture permits an unbounded read, but the trained models use a bounded effective window: the distance bias decays, and the pair force selects nearby sources. The v0 ceiling then holds for the trained weights with $K$ replaced by an effective width $K_{\mathrm{eff}}$, while the architecture alone permits more.
- **H-C. The read can count.** With suitable weights, a family-E channel or the top-k pair force recognises a non-regular language at finite precision, up to a length set by the precision. Candidates are majority, $a^{n} b^{n}$ and the depth counter of Dyck-1. If so, H-A holds in its strong form: the class is not contained in the regular languages.

H-A and H-B can both hold: one is about the architecture, the other about trained weights.

## 4. Plan

### 4.1 Theory (desk work, no compute)

- **T1. The computation model of each mechanism.** For each row of the table in §1.2, write down what must be stored to continue from position $t$, as a function of $T$, the update map, and the precision assumptions. Make "fixed context width" precise as "the stored state has a size independent of $T$".
- **T2. v0 as a family indexed by the summary.** Restate the v0 class for a fixed-size recursive context summary of width $K$. Check that the cumulative-mean channels, the exponential-moving-average channels and the register pool fall inside it, and that Theorem 61's proof goes through for them unchanged.
- **T3. Upper bounds for history reads.** Map the two mechanisms onto known results on what attention transformers can express. Soft attention at bounded or logarithmic precision is bounded by uniform constant-depth threshold circuits. Unique hard attention is bounded by constant-depth circuits without threshold gates. Averaging over tied maxima recovers majority. Then check which assumptions our mechanisms meet:
  - the top-k selection with soft weights inside the selected set;
  - the distance bias as positional information;
  - LayerNorm;
  - the fixed depth $L$;
  - the closed-form integration inside each layer, a fixed function of the layer's inputs.

  Output: one upper-bound statement per mechanism, with its assumptions listed.
- **T4. Lower bounds by construction.** Write explicit weights for:
  - a family-E channel whose content term and distance bias make the channel value a running fraction, and a readout that accepts majority or $a^{n} b^{n}$;
  - a top-k pair force that tracks the depth of Dyck-1.

  Output: a list of non-regular languages each mechanism can recognise, with the precision each needs.
- **T5. Precision.** For each construction in T4, find where finite precision limits it (counting up to about $2^{p}$ with $p$ bits), and compare with the $D^{\ast}$ of §11.3.

### 4.2 Measurements on the trained models (CPU)

- **M1. The effective context width of the trained reads.**
  - *What:* for every family-E channel at every layer, the softmax weight mass as a function of the distance $t - s$; for the pair force, the distribution of the distances of the selected sources. The effective width $K_{\mathrm{eff}}(\eta)$ is the distance beyond which a share $\eta$ of the weight lies, for $\eta = 0.01$ and $0.001$.
  - *Data:* the 2,048 ordinary-text tokens already used by the template and depth tests (OpenWebText validation windows of 512 tokens). Also longer windows of 1,024 and 2,048 tokens, if the models' positional handling allows them, to see whether $K_{\mathrm{eff}}$ grows with the window.
  - *Models:* SR2-NP-L8, SR2, PMX-K16-NP and FO-b-PMX-K16-NP; SR2 for the pair force.
  - *How:* a new debug script on the existing harness (the loader of `debug/template_depth_test.py`), reading the channel weights in the forward pass.
  - *Why:* it decides between H-A and H-B for the trained weights. If $K_{\mathrm{eff}}$ is small and does not grow with the window, the trained models behave as v0 with $K = K_{\mathrm{eff}}$.
- **M2. Dependence on distant tokens.**
  - *What:* the change in the next-token distribution (KL divergence) when the token at distance $\delta$ is replaced by a random token, as a function of $\delta$, with GPT-2 W2 and FF14 measured the same way.
  - *Why:* weight mass is not influence; this reads influence directly.
  - *Already known:* the recall probes show long reads in use. Removing an earlier occurrence 17 to 256 tokens back from the second layer's channels costs about 0.4 nats per recalled token on OpenWebText and 0.8 on code (book §24 and §26). M2 makes that general.

### 4.3 Synthetic tests (CPU, small models)

- **S1. Can each mechanism learn a non-regular language and generalise in length?**
  - *Models:* small models ($d$ = 64 to 128, $L$ = 2 to 8) of four kinds. The first three are (i) channels without the content term, v0 by construction; (ii) family-E channels; (iii) the top-k pair force alone. The fourth is a small transformer of the same size.
  - *Tasks:* majority, $a^{n} b^{n}$ and the Dyck-1 depth counter (non-regular, countable); Dyck-2 (needs a stack); parity (regular, hard for attention).
  - *Protocol:* train on lengths up to $N$; test up to $4N$.
  - *Predictions:* to be written and confirmed before any run. The expected pattern under H-A and H-C is that (i) fails the counting tasks beyond precision-limited lengths, while (ii) and (iii) pass them as the transformer does, and that none passes Dyck-2 at depth.
  - *Coordination:* this overlaps the book's falsifier programme (§11.8, F1 to F6; F2 is Dyck-2) and [../Expressivity_Benchmark_Foundations.md](../Expressivity_Benchmark_Foundations.md). The tasks should be shared, not duplicated.

## 5. What each outcome changes in the book

- **If H-A holds (and H-C).** Theorem 61 is restated for models with a fixed-width context summary: the original SPLM, the channels without the content term, the register path. The trained Gen 3, PARFLM and Fock models with history reads are placed outside the v0 class, with the upper bound of T3. Every claim of §1.3 is edited: p. 293, p. 308, p. 163, the Dyck predictions for trained models, and the expressivity contrast of p. 19. The templates claim is framed against the attention-like class.
- **If H-B holds for the trained weights.** The architecture statement still changes (the class permits more). The trained models are described as v0 with an effective width $K_{\mathrm{eff}}$, measured and stated, and the Dyck predictions use $K_{\mathrm{eff}}$.
- **If neither.** Explain which premise rescues the theorem, and why.

## 6. Order, cost and decision points

1. T1 to T3 first: desk work, a few days, no compute. Their outcome decides whether the rest is needed in full.
2. M1 and M2: CPU, a few hours per model, one model at a time on machine A.
3. T4 and T5: desk work, in parallel with M1 and M2.
4. S1: CPU, small models; the cost depends on the task set shared with the falsifier programme. Calls to be confirmed by the author before training.

## 7. Questions for the author

- Is the v0 class meant as a class of **architectures** (what some weights could do) or of **trained models**? Theorem 61's proof is architectural; M1 and M2 are about trained models.
- Should the register path be studied alone, or only as it sits in the trained Fock models, which also carry the top-k pair force?
- Should the book's expressivity contrast with attention (p. 19) wait for this investigation, or be qualified now?

## References to read and check

From memory; each is to be read and checked before any claim leans on it.

- H. T. Siegelmann, E. D. Sontag, on the computational power of recurrent networks (cited in the book).
- M. Hahn (2020), *Theoretical limitations of self-attention in neural sequence models*, TACL.
- Y. Hao, D. Angluin, R. Frank (2022), *Formal language recognition by hard attention transformers: perspectives from circuit complexity*, TACL.
- W. Merrill, A. Sabharwal, N. A. Smith (2022), *Saturated transformers are constant-depth threshold circuits*, TACL.
- W. Merrill, A. Sabharwal (2023), *The parallelism tradeoff: limitations of log-precision transformers*, TACL.
- L. Strobl, W. Merrill, G. Weiss, D. Chiang, D. Angluin (2024), *What formal languages can transformers express? A survey*, TACL.
- J. Hewitt et al. (2020) and S. Yao et al. (2021), on Dyck languages and bounded-depth recognition (cited in the book; see audit finding C12 on how the book reads them).
