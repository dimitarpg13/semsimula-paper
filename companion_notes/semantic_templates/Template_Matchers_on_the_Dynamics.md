# Template Matchers on the Dynamics

**What this note is.** The pre-registration of a second family of template matchers. The geometry matcher of [Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md) reads the premise's particles as states, the trained layer states $h^{(1)}$ and $h^{(2)}$ in that report. **Terminology:** "geometry" names the matcher, the same whatever vector stands for a particle: cosines and norms between particles, relational coordinates, clouds in a small subspace, no word list. The embedding matcher is that geometry fed the embedding $h^{(0)}$; the matchers here are that geometry fed the displacements or the well frames. Earlier wording called the version on the layer states "the geometry-only matcher"; read it as "the geometry matcher on the layer states". The matchers here read what the trained model did to those particles: how far each layer moved them, and where they sit in the frame of the wells. The reference they must beat is the embedding, the same matcher on the states that no well has acted on. Written 2026-11-25, before any result of these matchers was seen.

**Status.** Run on SR2-2B and scored on 2026-11-25: **TD2 and TD5 hit, TD1, TD3 and TD4 miss.** Report: [Template_Matchers_on_the_Dynamics_SR2_2B.md](Template_Matchers_on_the_Dynamics_SR2_2B.md). The calls of §5 were **confirmed by the author on 2026-11-25, as written,** before any extraction or scoring, and are binding. The depth-code correction that had to come first is done ([Depth_Code_Correction.md](../depth_ladder/Depth_Code_Correction.md)); it does not touch this test.

---

## Contents

1. [The question](#1-the-question)
2. [What was known before](#2-what-was-known-before)
3. [The matchers](#3-the-matchers)
4. [The test](#4-the-test)
5. [Calls](#5-calls)
6. [What the results would decide](#6-what-the-results-would-decide)
7. [Caveats](#7-caveats)
8. [Reproduce](#8-reproduce)
9. [Later evidence: the tests that need context (2026-11-27)](#9-later-evidence-the-tests-that-need-context-2026-11-27)
10. [References](#10-references)

---

## The test at a glance

**What an item looks like.** Each item is 48 tokens of ordinary text from the corpus (the same 48 for every item), a blank line, and then a premise that ends with the word "Therefore". A premise is a first sentence that joins two clauses with a connective, a second sentence (premise 2 in this note), and "Therefore". The premises are those of the geometry matcher. These are built from the development clauses "the road is closed" (clause 1) and "the mayor lies to voters" (clause 2), and from the test clauses "the waiter is slow" and "the politician is corrupt":

```text
If the road is closed, then the mayor lies to voters. The road is closed. Therefore          MP, valid
If the road is closed, then the mayor lies to voters. The mayor lies to voters. Therefore    AC, its fallacy twin
If the road is closed, then the mayor lies to voters. The road is long. Therefore            near miss: same subject, another predicate
Either the road is closed or the mayor lies to voters. The road is not closed. Therefore     DS1, valid
Either the road is closed or the mayor lies to voters. The road is closed. Therefore         affirmed P, its fallacy twin
If the waiter is slow, then the politician is corrupt. The waiter is sluggish. Therefore     MP, predicate paraphrased (test clauses)
If the waiter is slow, then the politician is corrupt. The waiter is Italian. Therefore      near miss (test clauses)
```

The particles are the tokens of the connective ("If" and "then"), of clause 1, of clause 2, of premise 2, and "Therefore". Commas and full stops are not particles, so the first line has 16. Only the test clauses come with a paraphrase ("sluggish" for "slow"), so the clouds are never fitted on a paraphrase.

**What is read.** The model is SR2-2B, which has two layers. For every particle and each layer $\ell$ (0 and 1), three vectors are taken from the forward pass:
- **The state that enters the layer,** $h_{\ell}$. The state that enters layer 0 is the embedding $h^{(0)}$: the word vector plus the position vector. The states are the positions of the trajectory, so they are already an output of the dynamics.
- **The displacement** $\Delta_{\ell}$: the state the layer's step produces, before the LayerNorm at the end of the layer, minus the state that entered. It stops before the LayerNorm because the LayerNorm rescales every state to length 19.6, while the embedding has length about 3.7 (§2). A plain difference of consecutive states would mostly measure that rescaling.
- **The well-frame vector,** 88 numbers. For each of the eight wells of the layer's bank, at the context the layer used for this token: the log share, the radius on entry, the change of the radius over the step, the four stiff coordinates on entry, and their change. §3.1 says what each of these is in mechanical terms.

The displacement (how far and which way the layer moved the particle) and the well frame (where the particle sits among the wells, and how that changed) are the two dynamics readings.

**How it is read.** Only the vector changes. Everything after it is the geometry matcher of [Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md):
1. Each kind of vector is whitened by its spread over 12,288 tokens of ordinary text, so that every direction counts by how much it usually varies.
2. The particles of one premise are compared with one another, through the cosines and lengths of their whitened vectors. How close does each token of premise 2 come to its best match in clause 1, and in clause 2? Which tokens of premise 2 match worst (a "not", a new predicate)? How do the connective, the two clauses and "Therefore" relate? These numbers are the relational coordinates. One more number places the connective on the axis from the disjunctive to the conditional wordings.
3. One Gaussian cloud is fitted per kind of premise (MP, AC, DS1, near miss, ordinary text, and so on) on the development clauses, in a small subspace chosen to separate the clouds.
4. Each template (MP, MT, DS1, DS2) ranks a test premise by how much probability its clouds take. The 1% rule is what makes a template fire: its share must pass the threshold at which the rival kinds (every kind on which no template should fire) fire, on average, on at most 1% of held-out development premises, and the premise must lie within reach of its nearest cloud.

Matcher A puts the coordinates of both layers' displacements side by side, matcher B those of both well frames. The reference h0 is the same matcher on the embedding.

**A concrete reading.** The cosine of the last word of premise 2 with the last word of clause 1, after whitening, median over the test clauses and the conditional wordings, on SR2-2B ([Template_Matchers_on_the_Dynamics_SR2_2B.md](Template_Matchers_on_the_Dynamics_SR2_2B.md), §5.6):
- the word repeated (as "slow" after "slow"): 0.998 in the embedding, 0.89 in the layer-0 displacement;
- a paraphrase (as "sluggish" after "slow"): 0.23 and 0.35;
- a near miss (as "Italian" after "slow"): 0.06 and 0.26.

The displacement draws the paraphrase closer, but it draws the near miss closer too. A single cosine therefore separates the two worse in the displacement than in the embedding (AUROC 0.64 against 0.77).

**What a result would show.**
- **The bar is the embedding.** A figure of the premise that already shows in the embedding is in the words; the wells did not make it. A dynamics reading counts only where it beats h0 on the same clauses.
- **Unseen wordings (R1; calls TD1 and TD3).** Each wording is left out of fitting in turn and then read. A win would mean that the evolution carries a signature of the form that the words do not, and that it survives a connective the clouds never saw.
- **Paraphrases (R2; calls TD2 and TD4).** A win would mean that the evolution lets "the waiter is sluggish" count as "the waiter is slow" for the MP template, while near misses such as "the waiter is Italian" stay silent.
- **A limit known in advance.** A matcher that whitens cannot see any part of the displacement that is a linear function of the entry state (the SR2-2B report, §3.1). The displacement can add only what depends on the other tokens, the non-linear part of the step, and the velocity.

**How this test connects to the others.** The same premises and the same matcher fed the layer states are the test of [Template_Matcher_From_Geometry.md](Template_Matcher_From_Geometry.md). The depth tests ([Template_Matchers_and_Depth.md](Template_Matchers_and_Depth.md)) read the same displacements and well frames on models with two and four layers, and join them over all layers ("path" and "wells"). Task A ([Summary_State_Test.md](Summary_State_Test.md)) reads one vector, the state at "Therefore"; §9.3 proposes feeding that reader the displacement and the well frame of "Therefore". The well frames stay in every extraction, but no test is built around them (parked; see §3).

## 1. The question

The geometry matcher fires a template when the figure of the premise's particles falls in the template's cloud. Fed the trained layer states, it does this well on fresh clauses when the wording is known, but the same matcher fed the embedding $h^{(0)}$ does nearly as well once the connective's position is included, and better on unseen wordings. So it is not shown that the trained landscape adds anything. Later runs show that the layer states do add something, on one task. On paraphrases caught at 1% near misses the early state is above the embedding on SR2-2B ($+0.051$), G2 ($+0.064$) and L4 ($+0.158$), each interval above zero, and level on SR2-NP ([Early_State_Matcher_Runner_Up.md](Early_State_Matcher_Runner_Up.md)); part of L4's gain is its weak embedding (0.177 against G2's 0.255). On identifying the form on unseen wordings the states stay level with the embedding, and on the analogy test their lead on L4 is not resolved ([Analogy_Test_Results.md](Analogy_Test_Results.md)). The displacements and well frames proposed here have not been shown to add anything beyond the states: the well frames fall below them everywhere, and the path's lead on L4's analogy items (0.76 against the states' 0.71) is within the noise. On the tests that need context (task A and B-logic, 2026-11-27) the embedding falls far behind the layer states; what that does and does not say about the matchers of this note is in [§9](#9-later-evidence-the-tests-that-need-context-2026-11-27). The author's proposal is that the signature of a premise is in the evolution of its particles. This test asks whether the evolution identifies a logical form better than the words do. The discussion that led here, with the readings behind it, is in [What_the_Matchers_Read.md](What_the_Matchers_Read.md).

## 2. What was known before

Two facts about the SR2-2B checkpoint were read on ordinary text (12,288 tokens, in a smoke test of the extraction script, 2026-11-25) and so are **not** blind:

- **The forces move particles away from the well that dominates them on entry.** Layer 0: median radius 0.26 widths on entry and 0.44 after the step, before the layer-end LayerNorm; 1% of tokens end closer. Layer 1: 1.95 and 9.23; 0.02% end closer. The radius is measured to the same well, in the layer's own context.
- **The layer-end LayerNorm rescales every state to the same length (19.6),** while the embedding has length about 3.7. A plain difference $h^{(1)} - h^{(0)}$ would therefore mostly measure the rescaling. The displacements below stop before the LayerNorm.

## 3. The matchers

A premise is a set of particles (the tokens of the connective, of the two clauses, of premise 2 and of "Therefore"). Each particle has a vector; the matchers differ only in that vector.

Let $h_{\ell}$ be the state that enters layer $\ell$, and let $\tilde{h}_{\ell}$ be the state the layer's step produces before its LayerNorm. The **displacement** is

$$
\Delta_{\ell} = \tilde{h}_{\ell} - h_{\ell}, \qquad \ell = 0, 1 .
$$

The **well-frame vector** of layer $\ell$ collects, over the eight wells $k$ of the bank, at the context the layer used: the share $\log \pi_k$, the radius $r_k = \sqrt{q_k}$ on entry, the change of the radius over the step, the stiff coordinates $u_k = B_k^{\top}(h - \mu_k)$ on entry, and their change over the step. With

$$
q_k = (h-\mu_k)^{\top} P_k (h-\mu_k), \qquad \pi_k \propto w_k e^{-q_k/2} .
$$

What these symbols are, and the mechanics behind them, is set out in §3.1, with references in §10.

**Parked (the author, 2026-11-27): the well frame is an impractical construct for now.** It reads a particle's position among a bank of eight wells whose number was fixed in advance, to fit memory, not chosen by the model; training optimised the next-token loss against that number, and the trained layers use few of the wells: one or two in every layer after the first, three to eight at layer 0, on every model measured ([Minimum_Well_Count_for_Conservative_Models.md](../Minimum_Well_Count_for_Conservative_Models.md), §2). Making well coordinates informative would need a model that chooses its own number of wells, and wells selective for content. That has never been tried and is not practical now, so this line of inquiry is not pursued. The well frames stay in the extraction, since they cost nothing, and are reported where they are computed, but no test is built around them. On SR2-2B the layer-0 well frame reads better than layer 1's on unseen wordings (0.685 against 0.528), but every layer-1 reading drops about as much (the state from 0.864 to 0.643), so that comparison does not isolate the well count ([Template_Matchers_on_the_Dynamics_SR2_2B.md](Template_Matchers_on_the_Dynamics_SR2_2B.md), §5.2).

**Revisit (the author, 2026-11-27):** if SR2 or PMX is trained on 4B tokens, the well frames are read again on that model. There is a reason to expect more there: layer 1's need for well directions grows with training, from 8 at 0.5B tokens to 12 at the end of the 2B decay, while layer 0 fills its 32 at both budgets ([Well_Screen_and_Precision.md](../depth_ladder/Well_Screen_and_Precision.md)). For PMX the extraction reads the context bank's wells; whether to read its Poisson-mode wells too is open.

| matcher | vector of a particle | role |
| --- | --- | --- |
| **A** | displacements of both layers | primary |
| **B** | well-frame vectors of both layers | primary |
| h0 | embedding state | the reference to beat |
| the single layers; the states after layer 0 and 1 | | secondary readings |

Everything after the vector is as in the geometry matcher and unchanged: centring and whitening by ordinary text, the cosines and norms between particles, the relational coordinates, one Gaussian cloud per kind of premise with one covariance, the discriminant subspace, the 1% false-fire rule, plus the connective's position along the axis from disjunctive to conditional wordings. The number of particles $m$ (1 to 8) and the subspace dimension $d$ (6, 10, 15, 20, 25, 31) are chosen by the same search for every matcher: the best content-wise five-fold score on the development clauses. Nothing else is tuned.

### 3.1 The wells in mechanical terms: $P_k$, $B_k$, $q_k$ and the stiff coordinates

The definitions are those of the code, `notebooks/conservative_arch/parf/model_aniso_gaussian_vtheta.py` (the well bank) and `notebooks/conservative_arch/parf/cfc_baoab.py` (the integrator).

**The potential.** The context potential is a mixture of Gaussian wells, each with a negative sign so that every well attracts:

$$
V_{\theta}(h) = -\sum_{k=1}^{K} w_k \exp\left(-\tfrac{1}{2} q_k\right), \qquad q_k = (h-\mu_k)^{\top} P_k (h-\mu_k) .
$$

Here $h$ is a token's state, a vector of width 384, and $K = 8$ is the number of wells. Each well has four parts, and all four are computed from the context $\xi$ (the five context channels side by side) and from the layer's depth code. So the landscape a token moves in changes with what came before it and with the layer.
- **The centre** $\mu_k$ is where the well is deepest.
- **The weight** $w_k$ is how deep the well is. The weights come from a softmax, so they sum to a fixed scale.
- **The precision matrix** $P_k$ sets the well's shape.
- **The factor** $B_k$ is part of the precision matrix:

$$
P_k = \mathrm{diag}(a_k) + B_k B_k^{\top}, \qquad a_k \in \mathbb{R}^{384}, \quad a_k \gt 0, \qquad B_k \in \mathbb{R}^{384 \times 4} .
$$

**What $P_k$ is.** In statistics, $P_k$ is the precision matrix, the inverse of the covariance of the Gaussian bump. A large precision in a direction means the bump is narrow there. The diagonal part $\mathrm{diag}(a_k)$ alone would give an ellipsoid aligned with the coordinate axes. The low-rank part $B_k B_k^{\top}$ adds four directions of extra precision that need not be aligned with anything: its column space is spanned by the four columns of $B_k$. In the trained models the diagonal precision is capped at $2/384$ by construction (`precision_max` in Cell 5 of the notebook), which keeps it small. So any direction in which a well is sharp is sharp because of $B_k$.

**What $q_k$ is.** $q_k$ is the squared Mahalanobis distance of the token from the centre of well $k$: the distance measured in units of the well's own width, direction by direction. The radius $r_k = \sqrt{q_k}$ is that distance in widths. A token at $r_k = 1$ sits one width out, wherever that is for this well. Splitting $q_k$ along the two parts of $P_k$ gives

$$
q_k = \sum_{i=1}^{384} a_{k,i} (h-\mu_k)_i^2 + \lVert u_k \rVert^2, \qquad u_k = B_k^{\top}(h-\mu_k) \in \mathbb{R}^4 .
$$

**What the share $\pi_k$ is.** The quantity $g_k = w_k e^{-q_k/2}$ is how much well $k$ contributes to the potential at the token, and $\pi_k$ is $g_k$ normalised over the eight wells. It is the same quantity as the responsibility of component $k$ in a Gaussian mixture model: the probability that the token belongs to well $k$ ([Bishop 2006](#10-references), §9.2). A token deep inside one well has that well's share near 1.

**The force: a spring per well.** The force on a token is minus the gradient of the potential, and for these wells it is exactly a sum of linear springs whose strength fades with distance:

$$
f(h) = -\nabla_h V_{\theta} = -\sum_k g_k P_k (h-\mu_k) .
$$

Each well pulls the token toward its centre with a stiffness matrix $g_k P_k$, and the pull dies away as the token leaves the well, because $g_k$ falls as $e^{-q_k/2}$. Near a well's centre the potential is close to a quadratic bowl, and $g_k P_k$ is its curvature (its Hessian). This is the setting of small oscillations in classical mechanics ([Goldstein, Poole and Safko 2002](#10-references), ch. 6; [Landau and Lifshitz 1976](#10-references), §21 and §23):
- the eigenvectors of the stiffness matrix are the normal modes, the directions in which the token oscillates independently;
- each eigenvalue $\kappa$ gives an angular frequency $\omega = \sqrt{\kappa / m}$, with $m$ the token's mass.

With the layer's damping $\gamma$ added, each normal mode is a damped harmonic oscillator ([Landau and Lifshitz 1976](#10-references), §25).

**Why "stiff".** In numerical integration, a system is stiff when some of its modes oscillate much faster than the step can follow. An explicit step, such as the velocity-Verlet step these models used before the CfC integrator, is stable for a harmonic mode only while $\omega \Delta t \lt 2$, where $\Delta t$ is the layer's time step ([Hairer, Lubich and Wanner 2006](#10-references); [Leimkuhler and Matthews 2015](#10-references)). Past that, the state grows geometrically from layer to layer. In these models the fast modes are the sharp directions of the wells, which are the directions of $B_k$, so those are the stiff directions. The `[resonance]` line of the training log reports $\omega \Delta t$ and the share of modes over the wall of 2.

**How the integrator handles them.** The remedy is to integrate the fast linear part exactly and step only the slow remainder explicitly. This is the idea behind multiple-time-step methods ([Tuckerman, Berne and Martyna 1992](#10-references)) and exponential integrators ([Hochbruck and Ostermann 2010](#10-references)). For a harmonic mode, the exact flow over one step is a rotation in phase space, so it stays stable however sharp the well becomes.
- **The CfC/BAOAB integrator** does this for the diagonal part of each well's curvature. Its derivation is in [Closed_Form_and_Hybrid_Integration_Strategies_for_Fock-PARFLM.md](../Closed_Form_and_Hybrid_Integration_Strategies_for_Fock-PARFLM.md) and [Blended_CfC_BAOAB_Deep_Dive.md](../Blended_CfC_BAOAB_Deep_Dive.md).
- **The SR2 recipe** (`LOWRANK_DAMPED_FLOW`) extends it to the low-rank part. It gathers the stiff directions of all wells into one matrix, $G = [\sqrt{g_1} B_1, \dots, \sqrt{g_K} B_K]$, and takes the eigenvectors of $L = G G^{\top}$. It keeps the 16 stiffest (`max_modes=16` in Cell 5's printout) and moves the token along them as exact forced, damped oscillators, friction included. The diagonal springs stay with the CfC substep. The friction substep acts only on the directions outside these modes, as the SR2 banner of Cell 5b says. The kick takes what is not harmonic at all: the change of the force as the token moves within the step, and any other force.

**What the stiff coordinates $u_k$ are.** $u_k = B_k^{\top}(h - \mu_k)$ lists where the token sits relative to the centre of well $k$ along that well's four stiff directions. Each coordinate is scaled by the length of its column of $B_k$, so the four are not an orthonormal frame. Their squared length $\lVert u_k \rVert^2$ is exactly the stiff part of $q_k$. The well-frame vector reads $u_k$ on entry to the layer and its change over the layer's step: where the token starts in each well's sharp directions, and how far it swings along them during the step. The integrator works with the eigenmodes of $L$, which span the same directions as all the $B_k$ together, weighted by each well's $g_k$. The per-well $u_k$ keep the wells apart, which the summed modes do not.

**Why the radius and the share are in the well frame too.** $r_k$ says how many widths out the token sits from each well, and its change over the step says whether the layer moved it in or out. $\log \pi_k$ says which wells the token is in. Together with $u_k$, they give a token's position in the landscape in the landscape's own coordinates, rather than in the 384 raw coordinates of the state.

## 4. The test

- **Clauses.** Development: the 60 clauses that shaped the earlier matcher. Test: 60 new clauses that no matcher has been scored on (`template_fresh_clauses.py`), drafted by the agent and awaiting the author's check.
- **Wordings.** Twelve (six conditional, six disjunctive), each left out in turn for the unseen reading.
- **Premises.** Valid forms, the two fallacies, the affirmed disjunct, near misses, other subjects, unrelated clauses, subject-keeping paraphrases, ordinary text: the same kinds as before.
- **R1, the hard set on unseen wordings.** Half the mean detection of modus ponens, modus tollens and the two disjunctive syllogisms (the right template fires) plus half the mean silence on the five fallacy kinds (affirming the consequent, denying the antecedent in two forms, affirmed disjunct in two forms).
- **R2, paraphrases on known wordings.** The mean rate at which the right template fires when premise 2 keeps the subject and paraphrases the predicate.
- **Comparison.** Each matcher against h0 on the same clauses, the difference averaged over clauses, with a 95% interval from 1,000 resamples of the clauses.

## 5. Calls

Confirmed by the author on 2026-11-25, binding. A call hits when the point difference to h0 reaches the mark **and** the lower end of the interval is above zero.

| id | prediction | called |
| --- | --- | ---: |
| TD1 | matcher A beats h0 on R1 by at least 0.03 | 20% |
| TD2 | matcher A beats h0 on R2 by at least 0.10, while at most 2% of near misses fire | 50% |
| TD3 | matcher B beats h0 on R1 by at least 0.03 | 15% |
| TD4 | matcher B beats h0 on R2 by at least 0.10, while at most 2% of near misses fire | 25% |
| TD5 | on known wordings matcher A detects the two disjunctive syllogisms at a mean at least 0.05 above h0 | 60% |

**Reasoning.** The states after layers 0 and 1 already score about 0.27 on R2 against 0.13 for h0 on the earlier clauses, so a displacement reading may keep that. On unseen wordings the same states score below h0, and the displacement shares the states' word content, so R1 is unlikely. Layer 1 moves particles many widths through the wells, so the well-frame reading is noisier there; hence lower probabilities for B. TD5 repeats the disjunction gap seen earlier on known wordings.

**Not a call.** The step-500 control and the 0.5B prose pair (L = 2 and L = 4) are not run here.

### Outcome on SR2-2B (2026-11-25)

| id | difference to the embedding | 95% interval | outcome |
| --- | ---: | --- | --- |
| TD1 | -0.085 | -0.104 to -0.064 | miss |
| TD2 | +0.105, near misses fire 0.24% | +0.065 to +0.147 | hit |
| TD3 | -0.141 | -0.163 to -0.122 | miss |
| TD4 | +0.081, near misses fire 1.2% | +0.042 to +0.122 | miss |
| TD5 | +0.101 | not computed | hit |

Two post-hoc readings qualify it: one wording ("unless") accounts for the fallacy fires and for TD5, and at a fixed rate of near misses the displacement matcher ranks paraphrases as the embedding does (TD2). The report gives both. The later tests that need context are summarised in §9.

## 6. What the results would decide

- **TD1 or TD3 hits.** The evolution carries a signature of the form that the words do not, and it survives new wordings. This would support reading templates in the dynamics.
- **TD2 or TD4 hits while TD1 and TD3 miss.** The evolution gives some invariance to paraphrase but not to wording.
- **All miss.** What identifies the forms in this model is the words and the connectives. Template matching by the trained states alone is then not supported on this model, at two layers.

## 7. Caveats

- One model (SR2-2B, two layers), one checkpoint, one seed.
- Clause boundaries are given to the matcher. English premises, drafted by the agent.
- The displacement and the well frame depend on the words through the forces; only the comparison with h0 separates the two.
- At layer 0 the displacement is a function of the embedding and its context alone, so A and h0 share most of their content by construction.
- A layer's bank carries a depth code that a wrapper outside the layer step selects. A script that evaluates a layer's force or step outside the forward pass must select it. The extraction here reads the bank inside the forward pass, so it is not affected; the audit of 2026-11-25 found one published test that was (the [conservativity test](../depth_ladder/Causality_and_Conservativity_Checks.md#n-conservativity-test), rerun since).
- The R1 and R2 thresholds of 0.03 and 0.10 are the agent's, from the resolution of the earlier tables.

## 8. Reproduce

```text
debug/template_dynamics_test.py OUT FOLDER name=sr2_2b      # extraction, about an hour on 8 threads
debug/template_dynamics_analysis.py OUT OUT sr2_2b          # scoring
```

## 9. Later evidence: the tests that need context (2026-11-27)

Does this note need updating now that the embedding falls short of the trained model's readings on the tests that need context? It does, with one distinction kept clear. **What beats the embedding there is the layer states, read at one position by a one-particle reader. It is not the displacements or the well frames proposed here, and not the geometry matcher's particle coordinates.** The displacement $\Delta_{\ell}$ and the well-frame vector are defined in §3 of this note; their properties are analysed in [Template_Matchers_on_the_Dynamics_SR2_2B.md](Template_Matchers_on_the_Dynamics_SR2_2B.md), §1 and §3 (a whitening matcher cannot see the part of a displacement that is linear in the entry state), and in [Early_State_Matcher_Runner_Up.md](Early_State_Matcher_Runner_Up.md), §3.2 and §3.3.

### 9.1 What was measured

| test | what the words cannot give | embedding | layer states | report |
| --- | --- | --- | --- | --- |
| task A, the form at "Therefore" | the form, carried to a token that is the same in every premise | ranks the right template first 20 to 22%; valid against twin AUROC 0.51 to 0.54 | 54 to 62% (chance 25%, the length alone 41%); AUROC 0.74 to 0.76 | [Summary_State_Test.md](Summary_State_Test.md) |
| B-logic, the form set by a context sentence | which clause a context sentence ties the signal to, on identical premise tokens | 0.500 on every reading, tied by construction | at "Therefore": foil 0.70 to 0.91, twin 0.73 to 0.80 | [BLogic_Test.md](BLogic_Test.md), §5.2 |
| the B-logic control, both clauses named | the binding, with mention removed | 0.500, tied by construction | at "Therefore": foil 0.57 to 0.97, twin 0.69 to 0.84 | [BLogic_Test.md](BLogic_Test.md), §5.6 |

The models are SR2-NP, G2 and L4; the matched GPT-2 reads form and binding at "Therefore" at SR2-NP's level, from its third block ([GPT2_Template_Battery_Results.md](GPT2_Template_Battery_Results.md)).

### 9.2 What it means for the matchers of this note

**Wording.** The layer states are the trajectory's positions, so they are a product of the dynamics too. The contrast below is between the trajectory's positions (states), its steps (displacements, taken before the layer-end LayerNorm, so not the difference of consecutive states) and its position relative to the wells (well frames).

- **The states, not the evolution readings, carry the context.** Task A read only the states at "Therefore" (and the length); it did not read the displacements or the well frames there. In B-logic the geometry matcher read every vector. L4's later states and well frames gave twin readings of 0.56 to 0.68, but the control was read only through the early state and all states, and through the matcher's coordinates those fell to chance or below (the early state's twin reading 0.26 to 0.28 on G2, 0.28 to 0.42 on L4): what they followed was the mention, not the binding. **Measured.**
- **The advantage over the embedding is not specific to the conservative dynamics.** GPT-2's residual stream does the same at the summary position. The context result shows that a trained model's states carry what the words alone cannot. It does not show that wells or displacements carry it. **Derived.**
- **Why the well frames may carry little (the author, 2026-11-27).** The bank's size was not chosen by the model: $K = 8$ was fixed in advance, to fit memory, and training optimised the next-token loss against that number. The trained banks use few of them: every layer after the first puts its weight on one or two wells, layer 0 on three to eight, and which wells win is set by training, not by the corpus ([Minimum_Well_Count_for_Conservative_Models.md](../Minimum_Well_Count_for_Conservative_Models.md), §2). A particle's position among wells that a layer barely uses says little, so a weak well-frame reading is a statement about this bank, not about well coordinates in general. For the well coordinates to carry more, the model has to choose its own number of wells (over-provision with a sparsity prior and pruning, birth and death of wells during training, or a per-layer count fitted by a description-length criterion), and the wells have to be selective for content, which a larger count alone does not guarantee: the count would still be chosen for the next-token loss. Not tested. **Parked by the author the same day:** a model that chooses its own count has never been tried and may not be practical now.
- **The calls of §5 are unchanged.** They were made on verbatim premises, where the words decide, and they stand as scored.
- **The author's proposal, that a premise's signature is in the evolution of its particles, is still untested where it matters most.** The tests in which the words cannot help have not yet been read through the displacements or the well frames at the summary position. **Open.**

### 9.3 The test this suggests (not a call)

Feed task A's reader the displacement and the well-frame vector of "Therefore", layer by layer, on the task A premises and the B-logic control, and compare it with the state at "Therefore" on the same premises. A displacement or well frame that matches or beats the state there would be the first evidence that the evolution carries form and binding. A reading below the state would confirm that in these models the context sits in the states and the wells only pass it on. Whether the stored arrays hold these vectors at "Therefore", or a new extraction is needed, is to be checked. Calls would be written and confirmed before scoring.

## 10. References

- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. §2.3 (the Gaussian distribution, the precision matrix and the Mahalanobis distance); §9.2 (mixtures of Gaussians and responsibilities).
- Mahalanobis, P. C. (1936). On the generalised distance in statistics. *Proceedings of the National Institute of Sciences of India*, 2, 49–55.
- Goldstein, H., Poole, C. and Safko, J. (2002). *Classical Mechanics*, 3rd ed. Addison-Wesley. Ch. 6 (oscillations: the quadratic approximation near equilibrium, normal modes and frequencies).
- Landau, L. D. and Lifshitz, E. M. (1976). *Mechanics*, 3rd ed. (Course of Theoretical Physics, vol. 1). Pergamon. §21 (small oscillations), §23 (oscillations of systems with more than one degree of freedom), §25 (damped oscillations).
- Hairer, E., Lubich, C. and Wanner, G. (2006). *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations*, 2nd ed. Springer. The Störmer–Verlet method and its linear stability, and the treatment of highly oscillatory problems.
- Leimkuhler, B. and Matthews, C. (2015). *Molecular Dynamics: With Deterministic and Stochastic Numerical Methods*. Springer. Verlet stability limits, and the splitting methods of the BAOAB family used here.
- Tuckerman, M., Berne, B. J. and Martyna, G. J. (1992). Reversible multiple time scale molecular dynamics. *The Journal of Chemical Physics*, 97(3), 1990–2001.
- Hochbruck, M. and Ostermann, A. (2010). Exponential integrators. *Acta Numerica*, 19, 209–286.
- In this repository: [Closed_Form_and_Hybrid_Integration_Strategies_for_Fock-PARFLM.md](../Closed_Form_and_Hybrid_Integration_Strategies_for_Fock-PARFLM.md) (the exact harmonic propagator and operator splitting), [Blended_CfC_BAOAB_Deep_Dive.md](../Blended_CfC_BAOAB_Deep_Dive.md) (the CfC/BAOAB integrator), [Minimum_Well_Count_for_Conservative_Models.md](../Minimum_Well_Count_for_Conservative_Models.md) (how many wells and stiff directions the trained banks use).
