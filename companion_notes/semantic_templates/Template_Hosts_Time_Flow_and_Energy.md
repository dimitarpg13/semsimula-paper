# Where Semantic Templates Can Live: Time, Smooth Flow and Energy in Transformers and Conservative Models

**What this note is.** A design and analysis note, 2026-12-23. It asks what a host model must offer for semantic templates to be read, to fire and to act, and how a decoder-only transformer and the conservative Lagrangian models compare on each count. It quotes existing measurements; the run of test XD is reported in [Readers_Carried_Across_Depth.md](Readers_Carried_Across_Depth.md). Two tests are set out in §7. **Their calls were confirmed by the author on 2026-12-23, as written, before any extraction or score; they are binding.** Test XD has run (§7.3): XD1 hit, XD2 and XD3 missed; its results are in [Readers_Carried_Across_Depth.md](Readers_Carried_Across_Depth.md). Test WV has run (§7.2): WV1 and WV2 missed, WV3 and WV4 have no reading; its results are in [Template_Well_Against_Steering.md](Template_Well_Against_Steering.md). A third test, WV-b (§7.5), places the well where the conclusion is decided; its calls WB1 to WB4 were confirmed on 2026-12-24, before any score. It has run: all four calls missed; its results are in [Template_Well_At_The_Decision_Position.md](Template_Well_At_The_Decision_Position.md). Figures 2, 3 and 7 are measured; Figure 5 is a textbook model with made-up constants, Figure 4 a schematic, and Figures 1, 6, 8, 9 and 10 are diagrams.

**In brief.**
- **Discrete steps are not the obstacle.** Every firing mechanism of [Template_Firing_Mechanisms.md](Template_Firing_Mechanisms.md) can be written in discrete steps: a rate becomes a chance per step, a dwell becomes a count of steps. A trained conservative model is discrete too.
- **Two other things separate the families: one law at every step, and an energy.** A transformer's blocks are different maps, and it has no energy whose wells stay in place from step to step. Without the first, firing at a rate (F6) has no single process to describe; without both, capture by a well (F7) falls back into a series of separate per-block tests, which is F5.
- **The blocks are not noise.** A small perturbation shrinks through both stacks. What a transformer loses is the ability to forecast its next step from its path: SR2-NP-L8-4B's steps keep their direction (coherence 0.78), the matched GPT-2's do not (0.13).
- **The energy does five jobs in the book's template theory** (§11.10): it is the match score, it makes firing an event that stays fired, it sizes an installed well, it gives the write operation a basin with bounded interference, and it sets firing rates through escape rates.
- **What its absence does not prevent.** A transformer reads templates at the conservative models' level, pushes with standard methods, and is ahead at creating new state.
- **A conservative stack can be trained to stay one model across step counts.** Arm KB, trained on walks of 4, 5 and 14 steps, keeps every walk from 10 to 28 steps within 0.003 nats of its 14-step walk, and its end states within 4 to 6% of that walk's. A standard transformer has no counterpart: it can drop blocks, but there is no smaller step of a block.
- **None of the native route is demonstrated yet.** The trained wells do not capture, and a push is not influence. The hypothesis that the conservative family is the better host is the question of §7: well against steering (WV1 to WV4) and readers carried across depth (XD1 to XD3), calls confirmed 2026-12-23. XD has run: a reader at "Therefore" carried one layer on keeps 0.93 of its margin in SR2-NP-L8 and 0.90 in GPT-2, so reading does not separate the families (XD1 hit, XD2 and XD3 missed). WV, the writing test, has run: neither push writes the conclusion at "Therefore" (WV1 and WV2 missed, WV3 and WV4 not read). The well moves the margin by at most 0.002 nats; the steering vector, a feature of the premise, lowers it. The conclusion is decided several tokens later; WV-b (§7.5, calls confirmed 2026-12-24) fits the well to the states at that token, centres it on the confident third of the valid premises, and compares it with a uniform push in the same host and with the same well kicked into GPT-2. WV-b has run: all four calls missed. The well writes on one form of four, MT (0.37 nats on test premises, at a cost that cannot be told from zero), and there it raises the twins more than the valid premises. GPT-2's basin kick is as cheap and more selective.

---

## Contents

1. [Definitions](#1-definitions)
2. [The question](#2-the-question)
3. [Time: discrete steps are not the obstacle](#3-time-discrete-steps-are-not-the-obstacle)
4. [A flow in a landscape against a chain of unrelated kicks](#4-a-flow-in-a-landscape-against-a-chain-of-unrelated-kicks)
5. [Energy: what it does for templates](#5-energy-what-it-does-for-templates)
6. [Can the stack be trained to be smooth in time](#6-can-the-stack-be-trained-to-be-smooth-in-time)
7. [The hypothesis and the tests](#7-the-hypothesis-and-the-tests)
8. [Caveats](#8-caveats)
9. [References](#9-references)

---

## 1. Definitions

- **Template, premise, reading, firing.** As in [Template_Firing_Mechanisms.md](Template_Firing_Mechanisms.md), §1: a template is one of the four valid forms (MP, MT, DS1, DS2); a reading is the vector that stands for a premise, here the state at "Therefore"; firing is the discrete decision that a template is present. F1 to F8 are that note's mechanisms.
- **Host.** The model whose states are read and in which a template fires and acts.
- **Law.** The map that takes the state from one step to the next. A host has **one law** when every step applies the same map, possibly with a known dependence on time; a stack of blocks with unrelated weights has a different law at every step.
- **Energy.** A scalar function of the state whose descent the dynamics follows, here the potential $V$ of the conservative models plus the kinetic energy. A **well** is a local minimum of $V$. Its **basin** of radius $\rho$ is the region within $\rho$ inflection radii of the centre. The basin of radius $\sqrt{2\ln(1/\Theta)}$ is the region from which a damped particle whose kinetic energy is below the share $\Theta$ of the well's depth cannot leave. "The basin", with no radius named, is the basin of radius 1, the binding region at the natural threshold $\Theta = e^{-1/2}$ (the folder's terminology, [README.md](README.md#terminology-for-wells-and-basins)).
- **Template well.** A well made for one template, not learned with the model's own wells: a Gaussian dip in the potential of one layer, centred where that template's valid premises sit at "Therefore" and shaped by their spread. It has a width only in the few directions that tell the form from its fallacy twin and is flat in the rest. Its force pulls a state toward the centre, and only near it, so it acts on premises of the form and barely touches ordinary text. A template well can be added to a trained model with every other weight frozen (deployment note, I.4), which is what test WV does (§7.2), or trained into the bank (I.3). No trained model has one yet.
- **Kick.** One block's update of the residual stream, $h \leftarrow h + f_b(h)$, with its own weights.
- **Steering.** Adding a fixed vector to the residual stream at one block, $h_b \leftarrow h_b + \alpha v$ ([Deploying_Semantic_Templates.md](Deploying_Semantic_Templates.md), II.2).
- **Walk.** Running a conservative stack for its total time in a chosen number of steps $N$; the **trained walk** uses the count it was trained at.

## 2. The question

The template formalism describes a matched premise as a particle that settles into a template's well and fires there, and describes the template's action as a force on the flow. Three questions follow for a host:

1. Does a host whose evolution comes in discrete steps, with no continuous time, block any of this?
2. Does it matter that a transformer's steps are unrelated kicks rather than steps of one flow?
3. Does the lack of an energy in a transformer block the native route, and is the conservative family the better host?

## 3. Time: discrete steps are not the obstacle

### 3.1 What each mechanism needs from time

- **F1 to F4** read one state; they need no time.
- **F5**, evidence accumulated along a trajectory, needs an ordered list of readings: layers or token positions. It works the same in both families; what limits it is the correlation between readings.
- **F6**, firing at a rate, works with discrete steps. If the chance of firing at step $i$ is $p_i$, the chance of firing within $n$ steps is

$$
P(n) = 1 - \prod_{i=1}^{n} (1 - p_i), \qquad p_i = r \Delta t \quad \Longrightarrow \quad P \longrightarrow 1 - e^{-r \tau}, \qquad \tau = n \Delta t,
$$

  the continuous form of the firing note being the limit of small steps. What F6 needs is that $r$ means the same thing at every step, which holds when every step applies one law.
- **F7**, capture by a well, needs a basin that stays where it is while the state sits in it, and a path sampled finely enough to count a dwell.

```mermaid
flowchart LR
    R["Reading one state<br>F1 to F4, probes"]
    A["Accumulating readings<br>F5"]
    T["Firing at a rate<br>F6"]
    C["Capture by a well<br>F7"]
    W["Installing a well<br>the write operation"]
    N1["needs one state"]
    N2["needs an ordered list of readings"]
    N3["needs one law at every step"]
    N4["needs one law and an energy"]
    B1["both families"]
    B2["both over tokens<br>over layers the conservative family"]
    B3["the conservative family<br>by design, not yet shown"]
    R --> N1
    A --> N2
    T --> N3
    C --> N4
    W --> N4
    N1 --> B1
    N2 --> B1
    N3 --> B2
    N4 --> B3
```

**Figure 1 (diagram).** What each part of the template formalism needs from its host, and which family offers it.

### 3.2 The trained conservative models are discrete too

The book's flow is continuous, but a trained model is read at its trained step, and the trained stack cannot be cut into finer steps. Gate 3 of [Cell 6b-7](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7) runs the same total time in $N$ steps. On SR2-NP-L8, trained at $N = 8$:

| tokens | 8 steps (trained) | 12 steps | 16 steps | 32 steps |
| --- | ---: | ---: | ---: | ---: |
| 0.53B | 47.81 | 63.39 | 91.29 | 375.79 |
| 2.13B | 38.62 | 60.08 | 101.60 | 1129.31 |
| 4.26B | 36.28 | 118.20 | 271.32 | 2004.25 |

![Gate 3: perplexity against the number of steps for the same total time](../figures/template_hosts/th_refine.png)

**Figure 2 (measured).** Validation perplexity when the trained total time is run in $N$ steps, SR2-NP-L8 at three token budgets. The cost of a finer walk grows with training: at 12 steps it is 0.28 nats at 0.53B tokens, 0.44 at 2.13B and 1.18 at 4.26B.

Inside one step the time is real: at 4.26B tokens each step is the path of $V_\theta$ followed by the normalisation, which reproduces every token's step ([Cell 6b-9](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-9) and [Cell 6b-12](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-12)), so the path inside a step can be sampled at any resolution. Across steps it is eight pieces of path. The fast directions are sampled coarsely as well: [Cell 6b-13](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-13) reads a median $\omega \Delta t$ of 2.08 at 4.26B tokens, with 56% of the readings past 2. The propagator integrates those modes exactly, so this is stiffness rather than instability, but such a direction turns about a third of a cycle per step. §6 shows that training on several step counts removes most of this.

## 4. A flow in a landscape against a chain of unrelated kicks

### 4.1 What is measured

- **Direction.** SR2-NP-L8's successive layer displacements have cosines of 0.79 to 0.96; FF14's, the parameter-matched GPT-2 at the same 0.53B tokens, 0.12 to 0.35 ([Depth_Smoothness_GPT2_vs_Conservative.md](../transformer/Depth_Smoothness_GPT2_vs_Conservative.md)). FF14's next block, applied to the same input, differs from the block's own step by 1.16 to 1.60 times the step's length, around the value of 1.41 for unrelated steps of equal length.
- **Forecast from the path.** At 4.26B tokens [Cell 6b-10](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-10) reads a direction coherence of 0.78 for SR2-NP-L8-4B against 0.13 for the matched GPT-2 at 2.13B tokens. Forecasting the next step from the last one leaves an error of 0.67 of the step for the conservative model and 1.38 for GPT-2, which is at the value of 1.41 for unrelated steps.
- **Not noise.** A small random perturbation at the first layer shrinks through both stacks: to 0.27 of its size through FF14 and to 0.70 through SR2-NP-L8. Started at FF14's layer 2 it grows by a factor of 1.9 over six blocks ([Laminar_or_Turbulent_The_Flow_Analogy.md](../transformer/Laminar_or_Turbulent_The_Flow_Analogy.md)). Each block's output is fixed by its weights; what is lost is a law that the path itself reveals.

![Smoothness of the path through the layers](../figures/template_hosts/th_path.png)

**Figure 3 (measured).** (a) The cosine of successive layer displacements, SR2-NP-L8 against FF14, both at 0.53B tokens. (b) The tangential direction coherence and (c) the error of forecasting each step from the previous one, SR2-NP-L8-4B against the matched GPT-2 at 2.13B tokens. The dotted lines mark the values for unrelated steps; the dashed line in (c) the error of forecasting no motion.

![A flow in a landscape against a chain of unrelated maps](../figures/template_hosts/th_flow.png)

**Figure 4 (schematic, made-up landscape and maps).** (a) Damped paths in one landscape: every step obeys the same force, and a path that enters the template well settles there. (b) A chain of eight unrelated maps: a template's region has to be drawn anew for every block (dashed, numbered by block), and "staying in the region" becomes eight separate tests. Test XD found that GPT-2 W2 does not behave like this chain for the reader at "Therefore": its readers carry across its upper blocks almost as well as SR2-NP-L8's (§7.3).

### 4.2 Where the kicks hurt templates

1. **Signatures along a trajectory.** The book defines a template by its signature along a trajectory, and F5's manuscript rule averages a template's density over the path. Under one law a signature belongs to a region of state space, so a reader fitted at one depth should hold at the next. Under unrelated blocks it need not. Test XD (§7.3) measured this at "Therefore". The expectation holds for SR2-NP-L8 (0.93 of the margin kept one layer on), but GPT-2's readers carry almost as well (0.90), so this point does not separate the families for a reader of the state. The residual stream keeps what earlier blocks wrote; the kicks concern the changes, not the state ([Readers_Carried_Across_Depth.md](Readers_Carried_Across_Depth.md)).
2. **Firing as an event of the dynamics.** F6 needs one process and F7 a basin that persists; a chain of unrelated maps offers neither, and F7 falls back into F5 (Figure 4b).
3. **Acting on a fired template.** A force added to one flow passes through the same law at every later step, which is what lets the deployment note bound its interference (I.4). In a transformer the same push behaves differently depending on where it lands, as the perturbation readings above show.
4. **Chaining.** In a landscape, one template's well moves the state and the next template reads the moved state under the same law. In a transformer, chaining is limited to block boundaries that training happened to make cooperate.

### 4.3 Where they have not hurt so far

- **Reading the form at "Therefore" is a tie.** The matched GPT-2 W2 ranks the right template first on 0.65 of the valid premises in unseen wordings, against SR2-NP's 0.62; its best twin reading in the context control is 0.75, against SR2-NP's 0.77. GPT-2 needs three blocks, the conservative models one ([GPT2_Template_Battery_Results.md](GPT2_Template_Battery_Results.md)); at eight layers SR2-NP-L8 is level with both ([SR2_NP_L8_Template_Battery_Results.md](SR2_NP_L8_Template_Battery_Results.md)).
- **Readings of the motion have not beaten the words.** On SR2-2B, matchers fed the displacements or the well frame hit two of five calls and fall below the embedding on unseen wordings ([Template_Matchers_on_the_Dynamics_SR2_2B.md](Template_Matchers_on_the_Dynamics_SR2_2B.md)).

A smooth flow is a precondition for the trajectory-and-firing half of the formalism. It is not yet evidence that this half works.

## 5. Energy: what it does for templates

### 5.1 Five jobs

The book's template theory (§11.10) uses the energy in five places. Each has a weaker transformer counterpart.

**1. The match score is the energy.** For a Gaussian well of depth $m \upsilon^{2}$ and inflection radius $x^{\ast}$, the overlap with the well and the potential are one function,

$$
V(d) = m \upsilon^{2} \left(1 - \mathrm{BC}(d)\right), \qquad \mathrm{BC}(d) = e^{-d^{2} / (2 x^{\ast 2})},
$$

so the overlap is the share of the depth a particle at distance $d$ still has to climb, and a firing threshold $\Theta$ is the kinetic energy of a reference probe, as a share of the depth. In a transformer the similarity is chosen from outside the model (a probe, a cosine); it reads as well, but its threshold is a calibration with no dynamical meaning (F2).

**2. Firing is an event that stays fired.** A probe is held by the well exactly when

$$
\frac{E_{\mathrm{kin}}}{m \upsilon^{2}} \lt \mathrm{BC}(d),
$$

and friction only lowers the energy, so in the damped flow a bound probe stays bound and the template fires once. In a transformer nothing that is conserved or only decreases passes from block to block: being in a template's region at one block says nothing about the next, and the block and the rule must be chosen from outside.

**3. An installed well is sized from first principles.** The width comes from the template's cloud of states, with precision $P = C^{-1}/4$ for a well $-w e^{-q/2}$, and the depth must exceed $E_{\mathrm{kin}}/\Theta$, about $1.65 E_{\mathrm{kin}}$ at the natural threshold, with $E_{\mathrm{kin}}$ set by the velocities at the layer where the well acts. Steering's strength is tuned per block and per model.

**4. The write operation has a basin and bounded interference.** A Gaussian well pulls only near its centre, and less as the state arrives. Adding one to a trained, softmax-mixed bank moves every other well's mixing weight by at most the new well's own,

$$
\left\lvert w^{\mathrm{new}}_{k} - w^{\mathrm{old}}_{k} \right\rvert = w^{\mathrm{old}}_{k} w_{K+1} \le w_{K+1},
$$

and removing it restores the model bit for bit (deployment note, I.4). Steering is the force of a linear potential,

$$
U(h) = -\alpha v^{\top} h ,
$$

a well of infinite width and no curvature: it moves every state the same way, near the template or far from it.

**5. Rates come from the landscape.** With noise, "binding becomes a matter of escape rates" (§11.10), so F6's rate would follow from barrier heights. In a transformer, F6's rate is a sigmoid of a fitted margin, postulated rather than derived.

![A well against a constant push, and the binding condition](../figures/template_hosts/th_well.png)

**Figure 5 (textbook model, made-up constants).** A one-dimensional particle in the well $V(x) = 1 - e^{-x^{2}/2}$ with linear friction. (a) The well's force restores toward the centre and vanishes far from it; a steering push of the same peak size acts everywhere. (b) Total energy against time: the slow particle crosses below the rim and never returns; the fast one leaves above it. (c) The binding plane: the region under the overlap curve is bound, and the slow particle's path enters it and stays.

### 5.2 What the absence of an energy does not prevent

- **Reading:** a probe on GPT-2's residual stream reads form and binding at the conservative models' level today (deployment note, II.1).
- **Pushing:** steering, fine-tuning and editing are standard methods that work today; the conservative family's write operations are designs.
- **Creating state:** a transformer is ahead. Its key-value cache is a working store, and it can emit intermediate tokens.
- **A local energy:** a Hopfield layer whose stored patterns are the templates performs one step down an energy, with a region of attraction around each pattern (Ramsauer and others 2020; deployment note, II.5). It retrieves at one layer; it is not a force on the state at every later step, and the network must be trained to use it.

### 5.3 The state of the native route

All five jobs are properties of the design, and none is demonstrated:

- **The trained wells do not capture.** On SR2-2B the particles move away from the well that dominates them on entry ([What_the_Matchers_Read.md](What_the_Matchers_Read.md)). On the Poisson-mode models the wells stayed broad, and their occupations were 99.8% a function of position (deployment note, I.3).
- **A push is not influence.** The normalisation after each step removes a near-uniform push: two arms that pushed about equally hard cost 0.16% and 5.41% when removed (deployment note, I.4).
- **"Bound stays bound" holds for the damped flow of $V$.** A trained step of SR2-NP-L8 is that flow followed by a normalisation, and the depth code changes $V$ between layers, so the guarantee is expected to hold inside a step and only approximately across steps. This is an inference; it is not measured.

```mermaid
flowchart TB
    S["States at Therefore"]
    RD["Reader<br>clouds per form"]
    CW["Conservative host<br>well installed in the potential"]
    TS["Transformer host<br>steering vector added"]
    CA["Capture fires<br>bound state stays bound"]
    TF["Probe fires<br>at a chosen block"]
    CF["Force with a basin<br>bounded interference, exact removal"]
    TP["Constant push<br>strength tuned per block"]
    S --> RD
    RD --> CW
    RD --> TS
    CW --> CA
    TS --> TF
    CA --> CF
    TF --> TP
```

**Figure 6 (diagram).** The two routes from a reading to an action. The reader is shared; the conservative route keeps the template a part of the dynamics, the transformer route supplies the firing rule and the push from outside the model.

## 6. Can the stack be trained to be smooth in time

Yes, over the step counts that training draws. Arm KB is SR2-NP-L8-LN0, the SR2-NP-L8 model with the projection after layer 0 only and a LayerNorm before the head, trained from step 22,500 to 32,500 with a fine walk of 14 steps teaching coarse walks of 4 and 5 ([The_Depth_Knob_Screen.md](../depth_ladder/The_Depth_Knob_Screen.md); [part 9 of the theory](../depth_ladder/depth_knob_theory/09_The_Check_on_Arm_KB.md)). The relative end-state distance $D$ compares where a walk of $N$ steps ends with where the 14-step walk ends.

| steps | 4 | 5 | 7 | 10 | 14 | 21 | 28 | 56 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plain arm, perplexity | 66.70 | 53.42 | 48.58 | 50.27 | 51.02 | 51.40 | 52.35 | 53.74 |
| arm KB, perplexity | 49.37 | 48.96 | 49.63 | 48.68 | 48.67 | 48.75 | 48.81 | 49.00 |
| plain arm, end-state distance | 0.554 | 0.340 | 0.247 | 0.084 | | 0.082 | 0.128 | 0.201 |
| arm KB, end-state distance | 0.169 | 0.126 | 0.170 | 0.041 | | 0.045 | 0.060 | 0.095 |

![Variable-step training: perplexity and end states across step counts](../figures/template_hosts/th_knob.png)

**Figure 7 (measured).** The plain arm, trained at 7 steps, against arm KB, trained at 4, 5 and 14 steps (squares). (a) Perplexity on Cell 6b-7's batches. (b) The end-state distance from the 14-step walk.

- **Over the trained range the stack is one model.** From 10 to 28 steps arm KB lies within 0.003 nats of its 14-step walk, and its walks end within 4 to 6% of the 14-step walk's end state. The plain arm's walks differ from its 14-step walk by up to 0.03 nats and end 8 to 13% apart over the same counts.
- **Only the counts that training draws.** Seven steps, which neither walk of the objective runs, is a hole: 0.019 nats behind the fine walk and 0.17 of the state apart, and its divergence from the fine walk is eight times what interpolation between the trained counts predicts. A count the host is to serve has to be drawn in training.
- **The fine walk is not yet the limit.** Beyond 14 steps the distance grows slowly (0.095 at 56) and the loss by 0.007 nats. The walks agree closely; they have not converged to one continuous path.
- **The price.** The plain arm is 1.7% above SR2-NP-L8 in perplexity (50.09 against 49.27), and the variable-step branch took 1.7 times as long to train. One seed, 0.53B tokens.

**Transformers.** A standard transformer can be trained to run at fewer blocks for a small loss: LayerDrop (Fan, Grave and Joulin 2020) and LayerSkip (Elhoushi and others 2024). The depth-knob note does not claim the coarse walks as an advantage of the conservative design for that reason. A finer walk has no counterpart: each block is one map with its own weights, and there is no smaller step of it to take. Interpolating between successive residual states gives points, not the path of any law. A weight-tied transformer whose update is scaled by a step size, $h \leftarrow h + f(h)/N$, would be the counterpart: an Euler walk of one autonomous flow. That is a change of architecture, and Sander, Ablin and Peyré (2022) bound when a residual network approaches its neural-ODE limit (the book's §2). For perplexity the finer walks buy nothing. For templates the finer samples are the point: a dwell of one period lasts $2\pi/(\omega \Delta t)$ steps, about 25 at $\omega \Delta t = 0.25$ (§11.10), and a host that stays one model at 28 steps can supply them where eight distinct blocks cannot. This is a capability for path-based readings, inferred from the measurements above; no template has been read on arm KB.

## 7. The hypothesis and the tests

### 7.1 The hypothesis

The conservative family is the better host for the native route: a template installed as a well writes more selectively and at a lower cost than the matched steering vector in a transformer, and a template read at one layer holds along the path. Two tests decide parts of it. Both use models with eight layers or blocks, trained on the same OpenWebText budget of about 0.5B tokens: SR2-NP-L8 at its best checkpoint (step 31,000) and the matched GPT-2 W2 at its best checkpoint (step 32,500), the two models read by the template battery.

### 7.2 Test WV: a template well against a steering vector

**Data.** The depth premises of the battery, built by `debug/template_depth_test.py`: two clauses joined by a connective, a second sentence, then "Therefore", in six conditional and six disjunctive wordings, with 60 development clause triples and 60 test triples. Each valid form is read with its twin, the fallacy that differs from it in one factor.

**The conclusion each form licenses.** A conditional form concludes the other clause with the polarity of the second sentence; a disjunctive form concludes the other clause with the opposite polarity. The same rule applied to the twin gives the fallacy's conclusion. For template $T$ and a premise $x$ of $T$'s frame, $c_T(x)$ is that conclusion and $\bar{c}\_T(x)$ the same clause with the opposite polarity, both built from the clause bank's affirmed and negated strings.

| form | the second sentence | conclusion | its twin | the twin's conclusion |
| --- | --- | --- | --- | --- |
| MP | affirms the antecedent | the consequent | AC | the antecedent |
| MT | denies the consequent | the antecedent, denied | DA | the consequent, denied |
| DS1 | denies the first disjunct | the second disjunct | affirmed first disjunct | the second disjunct, denied |
| DS2 | denies the second disjunct | the first disjunct | affirmed second disjunct | the first disjunct, denied |

**The reading.** The conclusion margin, with each conclusion scored as the continuation ", clause." after "Therefore" and its log probability summed over its tokens,

$$
m_T(x) = \log p\left(c_T(x) \mid x\right) - \log p\left(\bar{c}_T(x) \mid x\right),
$$

and the push's effect on it, the margin with the push minus the margin without, written $\Delta m_T(x)$. A **push** is a force added to a layer's potential or a displacement added to a transformer's residual stream; it acts at every token, and its effect is counted in nats (the folder's terminology, [README.md](README.md#terminology-for-pushes)). The **selectivity** of a push is the mean of $\Delta m_T$ over $T$'s valid premises minus its mean over $T$'s twin premises: a selective push moves the valid conclusion and leaves the fallacy's alone. The **cost** is the relative rise in perplexity on 64 windows of 512 tokens of the ladder's validation file, the same windows for both models.

**The template well (SR2-NP-L8).** One term added to the potential of layer $\ell^{\ast}$,

$$
U_T(h) = -D_T \exp\left(-\tfrac{1}{2} (h - \mu_T)^{\top} P_T (h - \mu_T)\right), \qquad P_T = \tfrac{1}{4} \Pi_T C_T^{-1} \Pi_T^{\top},
$$

where $\mu_T$ is the mean state at "Therefore", at the entry of layer $\ell^{\ast}$, of $T$'s valid development premises; $\Pi_T$ maps the reader's discriminant subspace at that layer back to the state space; and $C_T$ is the covariance of $T$'s valid states in that subspace. Its force is

$$
F_T(h) = -\nabla U_T(h) = -D_T \exp\left(-\tfrac{1}{2} (h - \mu_T)^{\top} P_T (h - \mu_T)\right) P_T (h - \mu_T) ,
$$

zero at the centre, strongest at the inflection radius and fading beyond it. The width follows the book's sizing: the factor of one quarter in $P_T$ puts the inflection radius at two standard deviations of the cloud along each of its axes, the book's inflection radius at twice the width of a type mode. Along directions outside the subspace $P_T$ is zero, so the well neither pulls nor varies there. The depth $D_T$ is the one fitted scalar. The term is added to the potential beside the trained wells and outside their softmax, so the trained wells are untouched, and it enters the integrator as a trained well does: its force in closed form, its quadratic part in the low-rank propagator (the well bank of `parf/model_aniso_gaussian_vtheta.py`). It acts on every token, and only near its centre.

**The steering vector (GPT-2).** At the entry of block $b^{\ast}$, at every position,

$$
h_{b} \leftarrow h_{b} + \alpha_T v_T ,
$$

where $v_T$ is the mean residual state at "Therefore" of $T$'s valid development premises minus that of its twin's. The strength $\alpha_T$ is the one fitted scalar. Both pushes use the same development data and are always on.

**Choices made before any test premise is read.**
- **Layer and block.** $\ell^{\ast}$ and $b^{\ast}$ are the layer and the block whose reader at "Therefore" has the highest twin AUROC on development premises.
- **Strength.** For each form, the common target is a mean effect of half a nat on the valid development premises, or the largest mean effect both methods reach if that is smaller. Each strength is the smallest one on a geometric grid that reaches the target. A form whose common target is below 0.1 nats is dropped from WV3 and WV4 and counts as a miss for the method that could not reach 0.1.
- **Controls.** A well of the same shape centred at a random ordinary-text state of that layer, at the same depth, and a steering vector of random direction with the same norm.

**Gates.**
- **G1.** At zero strength both models reproduce their trained logits (largest difference at most $10^{-5}$). Read in float64 (amendment of 2026-12-24, confirmed by the author before any score). In float32 the zero-strength well moves SR2-NP-L8's logits by $1.9 \times 10^{-5}$, and the untouched model moves them by $1.7 \times 10^{-5}$ when the same sequences are split into other batches: the well's zero columns change the rounding of the mode solve, as a batch split does. In float64 the difference is $6 \times 10^{-12}$. GPT-2's is 0 in both.
- **G2 (amendment of 2026-12-24, agreed with the author before any score).** The installed well's $q$ at the exact development states, valid and twin, equals the same quadratic computed in the reader's own coordinates, within $10^{-10}$ relative. A failed gate stops the test. As first designed, G2 asked the well's Gaussian factor to rank $T$'s valid premises above its twin with an AUROC within 0.03 of the reader's. On SR2-NP-L8 that failed for MP (0.554 against 0.518) and MT (0.437 against 0.479) while the two quadratics agreed to $10^{-13}$: both AUROCs are at chance on these forms (next paragraph), where 0.04 is noise. The AUROCs are reported, not gated.

**The reader's split by form (found 2026-12-24, before any score).** The twin AUROC of about 0.75 at "Therefore" is the average of two different readings. On the test premises, MP against AC and MT against DA stay between 0.46 and 0.53 at every layer of SR2-NP-L8 (GPT-2: 0.35 to 0.61), while DS1 against its twin reaches 0.90 to 0.99 and DS2 against its twin 1.00 (GPT-2: 0.97 to 1.00 from block 3). A disjunctive twin differs from its valid form by the "not" of its second sentence. MP and AC are both affirmative, MT and DA both negated, and telling them apart needs which clause the second sentence repeats. A template well can therefore be selective only on DS1 and DS2; on MP and MT it holds the twins as near its centre as the valid premises. The calls stay as confirmed, over the four forms (agreed with the author), and every reading is also reported per frame, conditional and disjunctive, without a call.

**Implementation (fixed before any score).** The script is `debug/template_well_steering.py`.
- **Premises.** Rebuilt by the extraction's own code with the same 48-token prefix; "unless" is left out, as in the reader. The development set has 360 valid premises per conditional form and 300 per disjunctive form, with half as many twins; the test set has the 60 test clauses in every wording, for the valid forms and the twins.
- **Layer and block.** The reader at each layer's entry is scored by five-fold content-wise cross-validation on the development premises (the twin AUROC per held-out clause), on the XD states. The choice is layer 6 for SR2-NP-L8 (0.739) and block 7 for GPT-2 (0.741).
- **The map.** $\Pi_T$ is the reader's linear map from the raw state: the extraction's whitening, the 64 principal components, the clouds' scaling and their discriminant basis, of dimension 6 at both chosen layers.
- **The well in the integrator.** The bank's closed-form force and its low-rank factor are wrapped while layer $\ell^{\ast}$ steps. The well's columns join the factor and compete for the 16 modes the exact flow keeps, as a bank well's do.
- **Grid.** A unit times $\sqrt{2}^{k}$, with $k$ from $-16$ to 28. Steering's unit is $\alpha = 1$. The well's unit is the book's binding depth at the natural threshold: $e^{1/2}$ times the median kinetic energy at "Therefore" in the span of $\Pi_T$.
- **Search.** A pilot on every fifth valid development premise walks the grid in steps of two: up until it reaches 0.5 nats or makes three steps without a new maximum, down while it reaches. All valid development premises then fix the smallest strength that reaches the target, with the strength one step below failing. This assumes the effect rises between neighbouring grid points.
- **Degenerate forms.** If the common target falls below 0.1 because one method cannot reach it, the other method is read for WV1 or WV2 at its own target.
- **Controls.** One random draw per form, seeded. The random well's centre is the state entering $\ell^{\ast}$ at the last token of a random ordinary-text snippet of the development set.

**Calls (confirmed 2026-12-23).** Intervals are 95% intervals from resampling the 60 test clause triples.

- **WV1 (the well writes).** On test premises, SR2-NP-L8's well raises the valid conclusion's margin by at least 0.25 nats for at least three of the four forms, each interval above zero and above its random well. P = 0.45.
- **WV2 (steering writes).** On test premises, GPT-2's steering raises it by at least 0.25 nats for at least three of the four forms, each interval above zero and above its random vector. P = 0.70.
- **WV3 (the basin is selective).** Averaged over the four forms, the well's selectivity exceeds steering's by at least 0.1 nats, with the interval of the difference above zero. P = 0.50.
- **WV4 (the basin is cheap).** At the operating strengths, the well's perplexity cost on ordinary text is at most half of steering's, averaged over the forms. P = 0.65.

**Reasoning.** WV1 is the risk: the normalisation after each step removes near-uniform pushes, and no trained well of these models has shown influence. WV2 rests on the steering literature (Turner and others 2023). WV3: a constant vector moves a valid premise and its twin alike, while a well pushes harder near its centre; the twin AUROC of about 0.75 at "Therefore" bounds how much the well can gain. WV4: ordinary-text states lie far from a template's centre, so a well barely touches them, while steering pushes every token.

**Outcome (scored 2026-12-24).** WV1 missed and WV2 missed; WV3 and WV4 have no reading. On the development premises neither push's mean effect reached the floor of 0.1 nats on any form, so no form got an operating strength and the test premises were not read with a push. The well's largest change of the margin is 0.0019 nats, at depths up to 64 times its unit. The steering vector lowers the valid margin on every form and at every strength tried, by up to 0.17 nats on the conditional forms and 0.53 on the disjunctive ones. The reasoning above failed on WV2: the mean difference of the premises at "Therefore" carries the premise's surface, on the disjunctive forms the "not" of the second sentence, opposite to the valid conclusion's polarity. Details, readings not called and caveats: [Template_Well_Against_Steering.md](Template_Well_Against_Steering.md).

**Not called.** Steering gated to "Therefore" and the conclusion's positions (an oracle that knows where the premise ends); the well as a member of the softmax bank, where the interference bound of §5.1 applies; other layers; the plain arm SR2-NP-L8-LN0 as a second conservative host, which shows whether the per-step normalisation removes the push.

```mermaid
flowchart TB
    P["Development premises<br>valid forms and twins"]
    S["States at Therefore<br>at the chosen layer or block"]
    WL["Template well<br>centre and width from the cloud, depth fitted"]
    ST["Steering vector<br>mean difference, strength fitted"]
    F["Strengths set for the same effect<br>on development premises"]
    TT["Test premises and ordinary text"]
    M["Effect on valid premises and twins<br>selectivity, perplexity cost"]
    P --> S
    S --> WL
    S --> ST
    WL --> F
    ST --> F
    F --> TT
    TT --> M
```

**Figure 8 (diagram).** Test WV: both pushes are fitted on the same development premises to the same mean effect, then read on the test premises and on ordinary text.

### 7.3 Test XD: a reader carried across depth

**Data.** A fresh extraction of the depth premises with every particle's state kept, `debug/template_vectors_extract.py`, on SR2-NP-L8 and on GPT-2 W2; the files of the battery's extraction no longer exist. Each layer's states are whitened by that layer's ordinary-text statistics, as in the battery, which removes the growth of the residual stream's scale with depth.

**Coordinates (amendment of 2026-12-23, agreed with the author before any score).** The extraction whitens the state $h$ at layer $\ell$ by that layer's ordinary-text mean $\mu$, eigenvectors $U$ (the columns) and eigenvalues $e$, with $\Lambda = \mathrm{diag}(e + 0.1 \bar{e})$, and stores the coordinates $z$:

$$
z = (h - \mu) U \Lambda^{-1/2}, \qquad \tilde{z} = z U^{\top} = (h - \mu) U \Lambda^{-1/2} U^{\top} .
$$

Each layer's $z$ is written in that layer's own eigenvector basis, in its own eigenvalue order and with arbitrary signs, so the coordinates of two layers are unrelated. In the W2 extraction, the median cosine between a particle's $z$ at successive layers is $-0.11$ to $0.04$. Read in these coordinates, a reader carried across would read noise in both models, and XD1 and XD2 would be decided by the coordinates. The calls are therefore scored on $\tilde{z}$, the same whitening with the state's own axes kept (the symmetric whitening). In it the same cosine is $0.78$ to $0.94$ from block 1 on. A rotation of the input leaves the reader's own score unchanged: in W2 the largest difference between the two frames is $9 \times 10^{-5}$, and the fresh extraction reproduces the battery's twin readings within $2 \times 10^{-4}$. The scoring code is `debug/template_depth_transfer.py`.

**The reader.** The reader at "Therefore" of [Summary_State_Test.md](Summary_State_Test.md): 64 principal components fitted on the development premises, one Gaussian cloud per kind in a discriminant subspace, the subspace's dimension chosen by five-fold development score (`debug/template_summary_state.py`). It is fitted at layer $i$ and scored, without refitting, on the test premises' states at layer $j$.

**The reading.** The twin AUROC $A_{i \to j}$, valid form against its twin on known wordings, and the transfer ratio

$$
R_{ij} = \frac{A_{i \to j} - 0.5}{A_{j \to j} - 0.5},
$$

the share of the margin over chance that the reader refitted at layer $j$ has, kept by the reader carried from layer $i$. Only layers whose own twin AUROC is at least 0.60 enter, so that the ratio is not a quotient of two noises; a pair of layers enters when both of its layers do (fixed before the extraction). For GPT-2 the entering layers are expected from block 3 on. The intervals come from resampling the 60 test clause triples, the same triples for both models, with the entering layers fixed at their full-sample values.

**Calls (confirmed 2026-12-23).**

- **XD1 (one law shows in the readings).** In SR2-NP-L8, the mean of $R_{i,i+1}$ over the entering layers is at least 0.7. P = 0.60.
- **XD2 (unrelated blocks do not carry readers).** In GPT-2 W2, the same mean is at most 0.5. P = 0.55.
- **XD3 (the families differ).** The first mean exceeds the second by at least 0.2, with the interval of the difference above zero. P = 0.50.

**Reasoning.** Successive conservative steps keep their direction (cosines 0.79 to 0.96) and apply one potential with a depth code, so the directions a reader uses should drift little from one layer to the next. Successive GPT-2 blocks compute maps about as different as unrelated ones. Against both: per-layer whitening may hide a drift or create one, and readers in high dimension can transfer by chance along shared directions such as the token's identity.

**Not called.** Far transfer ($i$ to $i+2$ and beyond), backward transfer ($i+1$ to $i$), the rank score, transfer with layer $i$'s whitening, and transfer in the stored coordinates $z$.

**Outcome (scored 2026-12-23).** XD1 hit: SR2-NP-L8 keeps 0.934 (0.908 to 0.959). XD2 missed: GPT-2 W2 keeps 0.898 (0.845 to 0.950). XD3 missed: the difference is 0.036 (-0.017 to 0.092). Over the layers both models enter (3 to 8), the means are equal (0.89 and 0.90). Readers carry across successive layers in both families, so the reasoning above held for the conservative model and failed for GPT-2. A reader reads the state, and GPT-2's residual stream keeps the directions that earlier blocks wrote. With layer $i$'s whitening (not called), the conservative model keeps more (0.86 against 0.68). Results, checks, figures and the readings not called are in [Readers_Carried_Across_Depth.md](Readers_Carried_Across_Depth.md).

### 7.4 What the outcomes would mean, and the cost

```mermaid
flowchart TB
    Q1{"Well moves the valid conclusion"}
    Q2{"Well more selective and cheaper than steering"}
    Q3{"Readers carry across depth in ours and not in GPT 2"}
    O1["A push is not influence<br>train the well in, as the deployment note plans"]
    O2["The well pays<br>the native route works at this scale"]
    O3["A push is a push<br>no host advantage for writing"]
    O4["One law shows in the readings too"]
    O5["Smoothness does not reach the readings"]
    Q1 -->|no| O1
    Q1 -->|yes| Q2
    Q2 -->|yes| O2
    Q2 -->|no| O3
    Q3 -->|yes| O4
    Q3 -->|no| O5
```

**Figure 9 (diagram).** How the calls would be read.

**Order and cost.** XD first: one extraction per model, about an hour each on the CPU, then minutes of scoring. Then WV: a new script, then a few hours per model on the CPU for the strength search, the test readings and the perplexity windows. One heavy job at a time. A dwell test of capture (F7) would follow on arm KB, the host that stays one model at fine walks (§6), once a template well is shown to write.

### 7.5 Test WV-b: a template well where the conclusion is decided

**Status: designed 2026-12-24, before any score of WV. The calls WB1 to WB4 were confirmed by the author on 2026-12-24, as written, before the script was built and before any score; they are binding. Scored 2026-12-26: all four missed (Outcome, below).** WV's calls stay as confirmed and are scored as designed.

**Why a second design.** WV places the well at "Therefore" and centres it on the mean of the valid premises. Its development readings show the limits of that placement (§8). The well moves the state at "Therefore" by up to half its norm while the margin moves by less than 0.01 nats, because the margin is decided several tokens later. A well centred where valid premises already sit can only pull a premise toward that place. On the disjunctive forms WV's selectivity is, besides, tied to polarity. WV-b keeps WV's premises, models, grid, search and perplexity windows, and changes four things: where the well is centred, what it pulls toward, what it is compared with, and how selectivity is read. The well is placed analytically, from development states; fitting it by gradient is a later step (not called). The mathematics of these limits and of WV-b's changes, and what the development margins say about WV-b's room, are in [Where_a_Template_Well_Can_Write.md](Where_a_Template_Well_Can_Write.md).

**The decision position.** The two conclusion strings of a premise share their first tokens: ", the road is" in ", the road is closed." against ", the road is not closed.", and ", the company" in ", the company makes a profit." against ", the company does not make a profit.". In the clause bank they share 3 to 5 tokens (development clauses: 3 for 24 of 60, 4 for 36; test clauses: 3 for 12, 4 for 43, 5 for 5). The **decision position** $t^{\ast}$ of a premise is the last shared token. The shared tokens cancel in the margin, so the margin is the log probability of the first token that differs, predicted at $t^{\ast}$ (the predicate, such as " closed", against " not" or " does"), plus that of the tokens after it.

**One conclusion per clause triple.** A valid premise and its twin share their clauses. Both are read on the conclusion that $T$ licenses on the valid premise, $c_T$, against its opposite $\bar{c}\_T$:

$$
m_T(x) = \log p\left(c_T \mid x\right) - \log p\left(\bar{c}_T \mid x\right), \qquad x \text{ the valid premise or its twin.}
$$

The two sequences of a premise then share their context up to $t^{\ast}$, and a valid premise and its twin differ there only in the premise. The polarity of the conclusion read is the same for both, which removes the confound of §8. The twin's own conclusion, the fallacy's, is not read.

**States.** The script captures the state entering every layer (block) at $t^{\ast}$, for every valid and twin development premise followed by "Therefore" and the shared tokens. The ordinary-text states are those of the extraction's development snippets, at their last token. Both are whitened by the layer's ordinary-text statistics, as in the extraction, in the symmetric frame of §7.3.

**The reader and the margin direction at the decision position.** At each layer the summary-state reader is fitted on these states as it is at "Therefore": 64 principal components; one Gaussian cloud per kind (each valid form, each twin, ordinary text); a discriminant subspace whose dimension is chosen by the five-fold content-wise score. For each form $T$, a ridge regression of the valid development premises' margin on their 64 components gives the **margin direction**. Its ridge strength is chosen by five-fold content-wise cross-validation. The well's coordinates $Y_T(h)$ are the reader's discriminant coordinates plus the coordinate along the margin direction, orthogonalised against them in the components. They are linear in the state: $Y_T(h) = h A_T + \mathrm{const}$.

**Layer and block.** $\ell^{\circ}$ and $b^{\circ}$ are the layer and the block whose states at $t^{\ast}$ predict the valid development premises' margin best. "Best" is the highest five-fold content-wise $R^2$ of the margin regression, averaged over the four forms.

**Four arms.** Each host gets two pushes in its own channel, one with a basin and one without: the potential for SR2-NP-L8, the residual stream for GPT-2. The arms with a basin, the template well and the basin kick, are the force of a well and are called the **well arms**; the tilt and steering are the **uniform arms**. The comparison within a host asks what the well buys. The comparison of the two wells asks what the host adds.

| host | with a basin | without a basin |
| --- | --- | --- |
| SR2-NP-L8, at the chosen layer | template well in the layer's potential | tilt: a uniform force in the layer's potential |
| GPT-2 W2, at the chosen block | basin kick: the well's force field applied once to the residual stream | steering along the kick's direction at the form's cloud |

- **Template well.** One term in the potential of layer $\ell^{\circ}$, entering the integrator as in §7.2 (closed-form force, quadratic part in the low-rank propagator), only while that layer steps:

$$
U_T(h) = -D_T \exp\left(-\tfrac{1}{2} q_T(h)\right), \qquad q_T(h) = \tfrac{1}{4} \left(Y_T(h) - y_T\right)^{\top} C_T^{-1} \left(Y_T(h) - y_T\right).
$$

$C_T$ is the covariance of $Y_T$ over all of $T$'s valid development premises, so the inflection radius lies at two standard deviations of the form's cloud, the book's sizing as in §7.2. The centre $y_T$ is the mean of $Y_T$ over the **top third** of those premises by margin: the place where the model states the valid conclusion most confidently. Near its centre the well pulls a state toward that place, along the reader's directions and the margin direction, and it is flat in every other direction. Its Gaussian factor sets how strongly it acts on a state and its gradient where it pulls, so the match and the action are one term ([README.md](README.md#terminology-for-pushes)).
- **Tilt.** A linear term in the same layer's potential, $U(h) = -\alpha u^{\top} h$: a force of constant size along $u$, the unit vector of the well's force at the mean state of $T$'s valid premises. It has no well and no basin: the same channel and the same pull at the cloud's centre, applied to every state.
- **Basin kick.** A template well built by the same rules from GPT-2's own states at block $b^{\circ}$, with its force field applied once as a displacement at the block's entry:

$$
h \leftarrow h + \kappa_T \exp\left(-\tfrac{1}{2} q_T(h)\right) \tfrac{1}{4} A_T C_T^{-1} \left(y_T - Y_T(h)\right).
$$

- **Steering.** $h \leftarrow h + \alpha u$ at the entry of block $b^{\circ}$, with $u$ from GPT-2's states by the tilt's rule.

All four act at every position. The well arms are fitted to the states at $t^{\ast}$ and are felt where a token's state lies near their centre; the uniform arms move every token alike, the conclusion's own tokens included.

**Strength.** WV's grid and search, per arm and form, on the valid development premises. Units:
- the well: the binding depth of §7.2, with the kinetic energy at $t^{\ast}$;
- the tilt: the size of the well's force at the valid mean at that depth;
- steering: the length of the centre's offset from the valid mean;
- the basin kick: the strength at which its displacement at the valid mean has that same length.

**Common target.** Each comparison is made at its own common target: the smaller of 0.5 nats and the largest mean development effect of the two arms compared. An arm that cannot reach 0.1 nats on a form is left out of the comparisons on that form. A comparison left with fewer than two forms is a miss.

**Readings.** On the test premises, all non-"unless" wordings:
- **Write:** the mean $\Delta m$ over $T$'s valid premises.
- **Selectivity:** the write minus the size of the mean change on the twins,

$$
S_T = \overline{\Delta m}_{\mathrm{valid}} - \left| \overline{\Delta m}_{\mathrm{twin}} \right| .
$$

A selective push moves the valid conclusion and leaves the twins' margin alone in either direction. A twin pulled back from beyond the well's centre therefore counts against selectivity, as does a twin pushed forward. A push that only favours one polarity scores zero.
- **Cost:** as in WV, on the same 64 windows.

Intervals come from 4,000 resamples of the 60 test clause triples, the same for every reading, with differences paired by clause. Reported without a call: the reader's twin AUROC at $t^{\ast}$ per form on development premises (the ceiling on selectivity), every reading per frame, and GPT-2's own pair.

**Gates.** G1 and G2 of §7.2, for the well and for the basin kick: at zero strength the logits are reproduced, and the installed $q$ equals the same quadratic in the reader's coordinates. G3: for every premise the two strings share their tokens up to $t^{\ast}$ and differ at the next.

**Calls (confirmed 2026-12-24).** Intervals are 95% intervals from the resamples.

- **WB1 (the well writes where the conclusion is decided).** At its own operating strength (the smallest that reaches the smaller of 0.5 nats and its largest development push), SR2-NP-L8's well raises the valid conclusion's margin on test premises by at least 0.25 nats for at least three of the four forms, each interval above zero and above its random well. P = 0.55.
- **WB2 (the basin is cheap).** At the common target of the well and the tilt, the well's mean perplexity cost over the forms kept is at most half of the tilt's. P = 0.60.
- **WB3 (the basin is selective).** At the same target, the well's selectivity exceeds the tilt's by at least 0.1 nats, averaged over the forms kept, with the interval of the difference above zero. P = 0.35.
- **WB4 (the host adds to the basin).** At the common target of the well and GPT-2's basin kick, the well's mean perplexity cost over the forms kept is at most half of the kick's. P = 0.25.

The control for WB1 is a well of the same shape and depth, centred at the state entering $\ell^{\circ}$ at the last token of a random ordinary-text snippet of the development set, as in WV.

**Reasoning.**
- **WB1.** The well acts on the token whose next-token prediction carries most of the margin, at the layer whose state predicts the margin best, and WV showed that a well moves the state far. Against it:
  - the margin direction is learned from how the margin varies across development clauses, and part of that variation is the clause itself, which the fresh test clauses do not share;
  - the per-step normalisation may remove part of the push;
  - a well cannot raise a premise beyond its centre, so its largest effect is bounded by the gap between the form's premises and its confident third.
- **WB2.** The well acts only near the form's cloud at the decision position, and ordinary-text states that lie away from that cloud in the well's directions are barely touched. The tilt acts on every token. Against it: the well has width in a few directions only, and the decision position is an ordinary-looking token (a noun or "is" after "the"), so some ordinary-text states may come near its centre.
- **WB3.** Selectivity needs the twins far from the well's centre at $t^{\ast}$, where its force is weak.
  - In the disjunctive frame the twins differ by a "not" that the reader separates at "Therefore" (AUROC 0.90 to 1.00).
  - In the conditional frame they differ by which clause the second sentence repeats. The reader at "Therefore" does not separate that, though at $t^{\ast}$ the twin's second sentence has just named the conclusion's subject, a cue the state may carry.
  - The book's width pulls twins within about two standard deviations as well.
  - The tilt's selectivity should be near zero.
- **WB4.** The well and the kick are the same localised force, built by the same rules from each model's own states, and ordinary text lies far from both wells for the same reason. The hosts differ in how the force is applied: integrated with the flow's damping and velocity, against a single displacement. Nothing in the theory predicts a factor of two in cost from that. The call is made because the hypothesis (§7.1) claims a host advantage.

**Outcome (scored 2026-12-26).** WB1, WB2, WB3 and WB4 missed. The development stage decided all four. The well (layer 3 of SR2-NP-L8, chosen by the margin regression's $R^2$) reaches 0.5 nats only on MT; on MP, DS1 and DS2 it lowers the valid margin at every depth tried, by 0.5 to 1.3 nats. Every comparison is therefore left with MT alone, and WB1 needs three forms. On MT's test premises:
- the well raises the valid margin by 0.37 (0.24 to 0.51) nats, above its random well, at a perplexity cost of 0.018%, which cannot be told from zero;
- it raises the DA twins by 0.59 nats, so its selectivity is −0.22;
- the tilt writes 0.71 nats with a selectivity of +0.67, at a cost of 11.2%;
- GPT-2's basin kick (block 6) writes 0.47 nats with a selectivity of +0.31, and changes no window's loss.

On MP, DS1 and DS2, at unit strength, where each well arm and its uniform arm push the valid mean state alike, the well arm lowers the margin more in both hosts. Selectivity followed how deep the twins lie in the well: SR2-NP-L8's DA twins sit almost as deep as the valid premises (median Gaussian factor 0.33 against 0.43), and GPT-2's far from the centre of the kick's well (0.001). The reasoning above held for WB2 on MT; it failed for WB1 on three forms, where a pull toward the confident third lowers the margin instead of raising it. Details, readings not called and caveats: [Template_Well_At_The_Decision_Position.md](Template_Well_At_The_Decision_Position.md); why the well misses: [decision_well_analysis/](decision_well_analysis/README.md).

**What a result would mean.** The realistic aim is WB1 with WB2: a template well, set from development states alone, writes its conclusion and touches little else. WB3 asks for more than the state at $t^{\ast}$ may carry. A miss confined to the conditional frame would put the missing piece in the binding: a template that fires at "Therefore" and leaves something that $t^{\ast}$ can read, which is the particle store's job, not the well's. WB4 separates what the well does from what the host adds.

**Not called.**
- **The gradient fit (WV-c).** The well's centre, a factor of its width and its depth are trained on the development margins with every model weight frozen, with a penalty on the development ordinary-text loss. The tilt and the steering vector are trained the same way. All are then read as here.
- **A firing gate.** The well is switched on only in sequences whose reader at "Therefore" fires, an oracle for what a carried template would supply.
- **Other variants.** WV's steering vector (valid minus twin) at $t^{\ast}$; other layers; the plain arm SR2-NP-L8-LN0; the twin's own conclusion.

```mermaid
flowchart TB
    D["Development premises, valid and twin<br>states at the decision position"]
    R["Reader directions and margin direction<br>centre at the confident third"]
    W["SR2 NP L8<br>template well"]
    TL["SR2 NP L8<br>tilt, no basin"]
    K["GPT 2<br>basin kick"]
    S["GPT 2<br>steering, no basin"]
    C["Strengths set to a common effect<br>for each pair compared"]
    T["Test premises read on one conclusion<br>and ordinary text"]
    D --> R
    R --> W
    R --> TL
    R --> K
    R --> S
    W --> C
    TL --> C
    K --> C
    S --> C
    C --> T
```

**Figure 10 (diagram).** Test WV-b: four arms set from the same development states at the decision position, two per host, with a basin and without.

**Cost.** Capturing the states at $t^{\ast}$ at every layer: about 20 minutes for SR2-NP-L8 and a few for GPT-2. Then, per model, two arms through the search, up to three strengths per arm and form on the test premises, the controls and the perplexity windows. In all, about three times WV's CPU time, most of it SR2-NP-L8 at 0.44 s per sequence. One heavy job at a time, after WV.

## 8. Caveats

- **One seed per model,** 0.53B tokens, eight layers. Differences under a few per cent are not established.
- **The conclusion margin is a preference between two strings,** not a test of reasoning. It moves with the push and with the model's copying of the second sentence alike, which is why the twins are read.
- **Selectivity is tied to polarity by the forms (found 2026-12-24, before any score).** On a disjunctive twin the fallacy's conclusion is the valid conclusion's clause with the other polarity: for DS1 the valid premise is scored on "Q" against "not Q" and its twin on "not Q" against "Q". A push that only favours the affirmative raises the valid margin by some amount and lowers the twin's by the same amount, so it scores twice that as selectivity without reading the premise. On a conditional twin the fallacy's conclusion is the other clause with the same polarity, so the same push scores zero. WV3 therefore cannot tell a selective write from a polarity bias on the disjunctive forms, and no polarity push can be selective on the conditional ones.
- **Where the margin is decided (development premises, 2026-12-24, before any score).** The well at "Therefore" moves SR2-NP-L8's state leaving layer 6 there by 2 to 10 units (the state's norm is 19.6), yet the margin moves by less than 0.01 nats at every depth tried. The token that separates the two conclusions comes several tokens after "Therefore". The well acts there too, but only as far as that token's state comes near its centre, which was not measured; a change at "Therefore" reaches it only through the context channels. A well centred on the valid premises' own mean can, besides, only pull a premise toward where valid premises already are.
- **The well and the steering vector use the same development data,** but not the same object: a centre with a width against a difference of means. A steering vector built from the cloud alone, or a well given the twin's centre as a repeller, would be other designs.
- **The choice of layer and block** is made on development premises per model. The two models reach the form at different depths (one layer against three blocks), so the pushes act at different relative depths.
- **The textbook figure** uses made-up constants and a one-dimensional well; it shows the mechanism, not the trained models.
- **The literature below** is cited from memory where no arXiv number is given, and was not rechecked online on 2026-12-23.

## 9. References

- Elhoushi, M., and others (2024). LayerSkip: enabling early exit inference and self-speculative decoding. ACL 2024. [arXiv:2404.16710](https://arxiv.org/abs/2404.16710).
- Fan, A., Grave, E., and Joulin, A. (2020). Reducing transformer depth on demand with structured dropout. ICLR 2020. [arXiv:1909.11556](https://arxiv.org/abs/1909.11556).
- Ramsauer, H., and others (2020). Hopfield networks is all you need. arXiv:2008.02217.
- Sander, M. E., Ablin, P., and Peyré, G. (2022). Do residual neural networks discretize neural ordinary differential equations? NeurIPS 2022.
- Turner, A. M., and others (2023). Steering language models with activation engineering. arXiv:2308.10248.

**Companion notes.** [Template_Firing_Mechanisms.md](Template_Firing_Mechanisms.md) (F1 to F8), [Deploying_Semantic_Templates.md](Deploying_Semantic_Templates.md) (wells, steering, Hopfield layers), [Summary_State_Test.md](Summary_State_Test.md) (the reader at "Therefore"), [GPT2_Template_Battery_Results.md](GPT2_Template_Battery_Results.md) and [SR2_NP_L8_Template_Battery_Results.md](SR2_NP_L8_Template_Battery_Results.md) (the two hosts read), [What_the_Matchers_Read.md](What_the_Matchers_Read.md) (wells that do not capture), [Depth_Smoothness_GPT2_vs_Conservative.md](../transformer/Depth_Smoothness_GPT2_vs_Conservative.md) and [Laminar_or_Turbulent_The_Flow_Analogy.md](../transformer/Laminar_or_Turbulent_The_Flow_Analogy.md) (the path through the layers), [Transformers_as_Dynamical_Systems.md](../transformer/Transformers_as_Dynamical_Systems.md) (when attention has an energy), [The_Depth_Knob_Screen.md](../depth_ladder/The_Depth_Knob_Screen.md) (arm KB). Figures: [`_make_template_hosts_figs.py`](../figures/_make_template_hosts_figs.py).
