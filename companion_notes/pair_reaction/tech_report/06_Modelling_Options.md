# Part 6. Modelling Options

[Report front page](README.md) · previous: [Part 5. The pair force and attention](05_The_Pair_Force_and_Attention.md) · next: [Part 7. Experimental programme](07_Experimental_Programme.md)

This part is the proposal. It lays out the space of models that parts 1 to 5 define, says for each option what it has, what it costs and what it would teach, and marks which options are built, which are proposed and which are set aside. [Part 7](07_Experimental_Programme.md) turns the proposed options into runs and calls.

## 6.1 The axes

A model of this family is fixed by five choices.

| axis | the choice | options |
| --- | --- | --- |
| force law | which tokens feel the pair force of a pair | none; one-way; two-sided; mutual; truncations of the mutual law |
| pair potential | the class of the kernel | structural as built; its difference-only form; attention-shaped; others of part 3 |
| what else is held | whether the force differentiates the context and the weights | held (every option below unless stated); not held |
| training path | whether the loss gradient reaches held quantities | detached; trained |
| use | what is read from the model | a prediction at every position; the forces and energies of one given configuration |

```mermaid
flowchart TD
    Root["Pair force model"]
    Law["Force law"]
    Pot["Pair potential"]
    Use["Use"]
    N0["No pair force<br>PR NP"]
    OW["One way law<br>PR OW and PR OW D"]
    TS["Two sided law<br>proposed"]
    MU["Mutual law<br>PR MU and PR MU D"]
    TR["Truncated mutual laws<br>revision horizon, late layers<br>conditional"]
    PS["Structural as built"]
    PD["Structural, difference only<br>third law exact"]
    PX["Attention shaped<br>proposed"]
    U1["Prediction at every position<br>every prefix settled apart"]
    U2["Simulation of one configuration<br>forces and energies read out"]
    Root --> Law
    Root --> Pot
    Root --> Use
    Law --> N0
    Law --> OW
    Law --> TS
    Law --> MU
    Law --> TR
    Pot --> PS
    Pot --> PD
    Pot --> PX
    Use --> U1
    Use --> U2
```

## 6.2 The force laws as options

Each entry gives the definition, the properties established in parts 2 to 4, the cost for all the predictions of a sequence of $T$ tokens relative to the one-way law, and the status.

**F0. No pair force.** The baseline of every comparison. Arm PR-NP. *Built.*

**F1. One-way law, sources and context detached.** The small pair-force model as shipped: the causal reduction written with one detach. The harness reproduces it exactly (K1). It is not an arm: the Gen 1 Dyck test found that a cut context path limits the small models ([How_a_Detached_Context_Starves_the_Gen1_SPLM.md](../../expressivity/How_a_Detached_Context_Starves_the_Gen1_SPLM.md)). *Built, reference only.*

**F2. One-way law, sources and context trained.** The same forces as F1, with the loss gradient reaching the sources and the context. The large models train this way. Causal in one pass; states can be kept; no joint energy; no balance of forces. Cost 1. Arms PR-OW and PR-OW-D. *Built.*

**F3. Mutual law, every prefix settled apart.** Definition 10, L3. Causal by construction (Proposition 3); one joint pair energy (Proposition 12); with a difference-only potential, the third law and the accounting of structures (Propositions 8 and 14). No states can be kept. Cost $(T + 1) / 3$: 11 at 32 tokens. Arms PR-MU and PR-MU-D. *Built.*

**F4. Two-sided law, every prefix settled apart.** Definition 10, L2: every token reads every other token of its prefix; nothing reacts. Causal by construction; earlier tokens are revised by later ones; no joint energy and no balance of forces for the structural potential (§4.4). It is the pair-force counterpart of an encoder run on every prefix (Proposition 18). Cost about $2 (T + 1) / 3$ in pairs, each giving one gradient where the mutual law takes two. *Proposed: a small change to the harness, one more mode and its checks.*

What it would teach: if a mutual arm beats its one-way twin, F4 says whether the gain comes from revision, which F4 shares, or from the reaction being the gradient of one energy, which it does not.

**F5. Mutual law with a revision horizon.** A truncation with one integer $w \ge 1$. In the prefix of length $p$ the last $\min(p, w)$ tokens are *live* and the earlier ones are *committed*.

- The live tokens are settled from their embeddings through all layers, under the mutual law among themselves, and feel the actions of the committed tokens.
- A committed token feels nothing more. At every layer it carries the state it had in the last prefix in which it was live.

So each token is revised by the $w - 1$ tokens that follow it and is then fixed. The law is causal. Committed states can be kept, as in a one-way model. With $w = 1$ it is the one-way law, and with $w \ge T$ the mutual law. The third law, where the potential allows it, holds among the live tokens only.

Cost, in pairs per layer for all predictions of a sequence:

$$
N_w = \sum_{p = 1}^{T} \left[ \frac{\lambda_p (\lambda_p - 1)}{2} + \lambda_p (p - \lambda_p) \right] , \qquad \lambda_p = \min(p, w) ,
$$

which for $w$ small against $T$ is about $w$ times the one-way count. At 32 tokens the ratio to the one-way law is 1.9, 3.6, 6.4 and 9.6 for horizons of 2, 4, 8 and 16, against 11 for the full mutual law (the middle lines of the cost figure in [part 2](02_Force_Laws_and_Causality.md)). *Not built. Proposed only if F3 or F4 shows a gain, to find how short a horizon keeps it.*

In the language of state estimation, the one-way law filters, each state using the past only; the mutual law smooths every prefix; and a revision horizon is a fixed-lag smoother. The analogy is offered as an aid to reading, not as a derivation.

**F6. Mutual law in the last layers only.** Layers 1 to $L - k$ run under the one-way law, once for the whole sequence; the last $k$ layers run under the mutual law with every prefix settled apart. By Proposition 5 a single mutual layer at the end changes no prediction, so $k \ge 2$. Cost per sequence $(L - k)$ one-way layers plus $k$ mutual ones. *Not built. Conditional, as F5.*

**F7. Mutual force on the whole sequence in training, one-way law at inference.** Set aside. It is not a causal predictor in training (Proposition 2; a leak of 0.24 on random weights), and it trains one model and runs another. The training script does not offer it: a mutual arm is always trained and scored through the pass that settles every prefix apart. The model class can run the whole-sequence pass, which is how the leak was measured (K7).

**F8. Mutual law on one given configuration.** No prediction is read. One system of $T$ tokens is settled under the mutual law, and its forces, energies and structure forces are read out. Cost as a one-way pass (§2.4). This is the use of §4.6, the particle-level simulation. *Available now through the read-outs of the harness; no trained model of it exists until an arm of F3 is trained.*

## 6.3 The pair potentials as options

**V1. Structural, as built.** The potential of the trained models (Definition 7), 1,042 parameters in the test models. Under the mutual law it has a joint energy and no balance of forces. Arms PR-OW, PR-MU. *Built.*

**V2. Structural, difference-only.** Two blocks of the agreement score held at zero, 914 trainable parameters. The third law holds exactly under the mutual law. Arms PR-OW-D, PR-MU-D. *Built.*

**V3. Attention-shaped.** One head of the exchange field's form (Proposition 16): a softmax over the sources of the match between a query map of the reader and a key map of the source, held by the force, and a bilinear kernel through a value map. Its size is set to that of V1: a query map, a key map and a value map in two factors, each of 64 by 4, and a temperature, 1,025 parameters against 1,042. Widths of 8 would give 2,049, twice V1, and are not proposed, so that a comparison with V1 is a comparison of kernels at equal size. Three laws apply to it:

- one-way: single-head causal attention's write as a force, without the self term;
- two-sided: the softmax runs over every other token of the prefix, the pair-force form of an encoder;
- mutual: the one-way read plus, on each source, the reaction of the read, taken at held weights.

*Proposed. Not built.*

**V4. Others of part 3, not proposed.** A function of the distance alone would give the third law in its strong form with almost no learned structure; it is useful as an analytic reference and is what the toy figures use. The log-sum-exp energy ties the write to the match (Proposition 17) and under the one-way law is a weaker read than V3 by construction.

## 6.4 Holding the context or not

In every option above the context is held (Definition 4). The alternative is to let the force differentiate it: a token then also feels, through the context mean, the gradient of the single-particle potential of every token whose context contains it: its own, and that of each later token of its prefix. Under the mutual law the whole model then has one energy per prefix, and the work of the contexts in Proposition 13 disappears from the balance.

This variant is not proposed now, for two reasons. It is a second reaction, through another channel, and would confound the reading of the first. And it changes the single-particle force that every arm shares. It is recorded because Proposition 6 points at it: the context is the route by which a reaction reaches a prediction at first order, the larger route while the pair force is weak.

## 6.5 The arms

| arm | law | potential | prediction | status |
| --- | --- | --- | --- | --- |
| PR-NP | none | none | one pass | built; name confirmed |
| PR-OW | one-way | structural, as built | one pass | built; name confirmed |
| PR-MU | mutual | structural, as built | every prefix settled apart | built; name confirmed |
| PR-OW-D | one-way | structural, difference-only | one pass | built; name confirmed |
| PR-MU-D | mutual, third law exact | structural, difference-only | every prefix settled apart | built; name confirmed |
| PR-TS | two-sided | structural, as built | every prefix settled apart | proposed |
| PR-OW-X | one-way | attention-shaped | one pass | proposed |
| PR-TS-X | two-sided | attention-shaped | every prefix settled apart | proposed |
| PR-MU-X | mutual | attention-shaped | every prefix settled apart | proposed |

The first five names were confirmed by the author on 2026-12-31. The last four are proposed here and are not confirmed.

Every arm shares one model class, one single-particle potential, trained sources and context, a learned scale on each layer's pair energy, and, within a seed, the same starting weights, sequences and target positions (K11). Two arms of a pair therefore differ in the one thing their names say.

**What each comparison isolates.**

| comparison | what differs | question |
| --- | --- | --- |
| PR-OW against PR-NP | the one-way pair force | is the pair force a useful read in this small model at all |
| PR-MU against PR-OW | the reaction | does the reaction add to prediction |
| PR-TS against PR-OW | later tokens read by earlier ones, no reaction | does revision by later tokens add to prediction |
| PR-MU against PR-TS | reaction against a second read | given revision, does it matter that it is the reaction of one energy |
| PR-MU-D against PR-MU | the two blocks of the agreement score | what the exact third law costs a predictor |
| PR-MU-D against PR-OW-D | the reaction, with the third law exact | the first question again, for the symmetric force of the framework |
| PR-OW-X against PR-OW | the kernel | is it the kernel, not the law, that makes a pair force useful |
| PR-TS-X and PR-MU-X against PR-OW-X | the law, on an attention-shaped kernel | does a reaction, or a two-sided read, add to an attention |

## 6.6 Analyses that need no training of their own

These read models that the arms above produce. None has a call; each is descriptive.

- **Transfer between laws.** Each trained PR-OW model is evaluated under the mutual law, with every prefix settled apart, and each trained PR-MU model under the one-way law. A model that loses little when its law is exchanged did not come to rely on it.
- **The force report.** Already part of every main run: per layer, the mean size of the single-particle force, of the action and of the reaction, and the imbalance of the pair forces. For a one-way arm the reaction reported is the force its sources would have felt, so the report measures what the reduction drops.
- **Structures in Dyck strings.** A bracket string has natural structures: a matched pair of brackets with everything between them. On trained PR-MU-D models, the pair energy between matched brackets against unmatched pairs at the same distance, and the share of the pair force on a bracket that comes from inside its own structure. This asks whether training makes the symmetric force bind what the grammar binds. It needs a short analysis script, not written.
- **The energy books of a trained model.** The balance of Proposition 13, layer by layer, on trained PR-MU and PR-OW models: how much of the change of the pair energy the one-way law leaves unaccounted for.

---

previous: [Part 5. The pair force and attention](05_The_Pair_Force_and_Attention.md) · next: [Part 7. Experimental programme](07_Experimental_Programme.md)
