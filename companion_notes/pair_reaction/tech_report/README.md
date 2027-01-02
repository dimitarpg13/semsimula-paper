# Technical Report. The Pair Force and Its Reaction: Force Laws, Pair Potentials, and a Test Programme

**Status (2026-12-31).** Analysis and proposal. No model has been trained for this report. Every proposition is stated with a proof or a derivation; every number is computed by the figure script on random weights, on the arms of the first stage at their starting weights, or on a toy system, or is quoted from an earlier note that is named where it is used. The script's 31 checks pass. The harness for the first stage of the programme is built and checked (37 checks). The names of its five arms are confirmed; its calls, and the arms and calls of the later stages, are proposed and await the author's confirmation. No run has been started.

## What the report is about

In every trained model of this repository the pair force acts one way: a token feels the earlier tokens, and the earlier tokens feel nothing back. The pair force of the semantic simulation framework is symmetric: both tokens of a pair feel it, equal and opposite. The book calls the first the causal reduction of the second and records what the reduction gives up (§20.4).

The report asks four things about that reduction and its alternatives.

1. **What laws are possible,** and what does each cost a model that must predict the next token at every position?
2. **Which properties does each law keep:** a force that is a gradient, forces that balance, one energy for the sequence, forces between structures that can be accounted for?
3. **How does a mutual pair force relate to attention?**
4. **Which models should be trained to find out what the reaction is worth,** and what should be expected of them?

## The report in brief

**Laws ([part 2](02_Force_Laws_and_Causality.md)).** Four laws are defined: no pair force, the one-way law, the two-sided law, in which every token reads every other with no reaction, and the mutual law, in which all tokens feel the gradient of one joint pair energy.

- Only the one-way law is a causal predictor in one pass, with states that can be kept (Proposition 1). A force from later tokens leaks the targets in one pass (Proposition 2).
- A mutual or two-sided law is causal when every prefix is settled as its own system (Proposition 3). For the mutual law that costs $(T + 1) / 3$ times the pairs of a one-way pass over a sequence of $T$ tokens: 11 times at 32 tokens, 342 times at 1,024. The two-sided law costs twice that (Proposition 4). Settling *one* given system costs no more than a one-way pass: the cost belongs to prediction at every position, not to the law.
- The reaction changes a prediction only from the second layer on, never at the first position, and never from the last layer (Proposition 5). Its effect is of first order in the scale of the pair force through the context, which reads the earlier states, and of second order through the pair force alone (Proposition 6). Those are statements about small scales. On the arms of the first stage the two routes are of one size at the starting scale of 0.049, and above it the route through the pair force itself carries the reaction.

**Potentials ([part 3](03_Kernels_and_the_Third_Law.md)).** The mutual law makes the two forces of a pair the two gradients of one energy; it does not make them opposite.

- Newton's third law holds exactly when the potential depends on the two states through their difference alone (Proposition 8). The structural potential as built does not; a form of it with two weight blocks held at zero does.
- For a symmetric form, the dot-product kernel of attention is a function of the difference of the two states times a "charge" of each, and for a positive semi-definite form that function is a Gaussian (Proposition 10). With a multiple of the identity as the form, on states of equal norm, the kernel is a function of the distance alone.
- Under the mutual law with a difference-only potential the pair forces cannot move the centre of a system before the projection onto the sphere, and so move the context of the predicting token only through that projection (Proposition 11). Measured over one step, the centre's shift is 0.8% of the mean token's shift on the difference-only arm at its starting weights, against 54% for the potential as built.

**Mechanics ([part 4](04_Energy_Momentum_and_Structures.md)).**

- Under the mutual law the pair forces of a system are the gradient of one energy. Under the one-way law they are the gradient of no function, unless the tokens do not interact (Proposition 12).
- The energy balance closes under the mutual law, up to the work of the held contexts. Under the one-way law it fails by exactly the work the missing reactions would have done along the same motion (Proposition 13).
- With the mutual law and a difference-only potential a structure does not push on itself, two structures push each other oppositely, and a structure moves as a body (Proposition 14). Under the one-way law none of this holds, and nothing that comes later can push an earlier structure (Proposition 15).

So one energy needs the mutual law (or a two-sided law with an exchange-symmetric potential, which is the same law by Proposition 7), and balanced forces need the mutual law together with a difference-only potential. The causal reduction serves prediction; the symmetric force serves the simulation of structures, where it is affordable.

**Attention ([part 5](05_The_Pair_Force_and_Attention.md)).** The statement "a useful mutual pair force is equivalent to attention" is right about the form and not about the law.

- Causal attention's write is a one-way pair force with a bilinear kernel and held softmax weights (Proposition 16). The trained models already contain it, as the exchange field: the attention-shaped read that several of them carry beside or in place of the structural pair force.
- A pair energy of the states alone ties what is written to what is matched; a free value map exists only because the weights are held (Proposition 17).
- A mutual pair force is exactly an attention for a symmetric dot-product kernel with tied value: bidirectional and unnormalised, at all states. With the identity as the form, on states of one norm, its force along the sphere pulls the two tokens of a pair toward each other with one strength, and the tokens cluster. The two pulls are not opposite vectors.
- An encoder without a causal mask is the two-sided law, not the mutual law (Proposition 18).

**Proposal ([part 6](06_Modelling_Options.md), [part 7](07_Experimental_Programme.md)).** Nine arms on two short-context tasks, in stages:

- **Stage A, built:** PR-NP, PR-OW, PR-MU, PR-OW-D and PR-MU-D on Dyck-2 and on TinyStories, calls PR1 to PR7.
- **Stage B, proposed:** the two-sided law, arm PR-TS, which separates revision by later tokens from the reaction itself; calls PR8, PR9 and PR14.
- **Stage C, proposed:** an attention-shaped kernel under the three laws, arms PR-OW-X, PR-TS-X and PR-MU-X; calls PR10 to PR13.
- **Stage D:** four analyses of the trained models that need no training of their own.
- **Stage E, conditional:** truncations of the mutual law that keep states (a revision horizon; mutual late layers), a stronger context, a longer context, the projection after the first step only.

## Parts

| part | content |
| --- | --- |
| [1. Setting and definitions](01_Setting_and_Definitions.md) | Definitions 1 to 14: the step, the two potentials, held and trained quantities, action and reaction, prefix systems, the four force laws, classes of pair potential, structures, three scopes of "conservative"; how the test models differ from the Gen 3 models in the single-particle potential, the step, the context, the pair potential, the read-out and the projection, and what the one-way pair force is worth under each Gen 3 step |
| [2. Force laws and causality](02_Force_Laws_and_Causality.md) | Propositions 1 to 7: causality, the cost, where and at what order the reaction enters a prediction, the training path, the two-sided law |
| [3. Kernels and the third law](03_Kernels_and_the_Third_Law.md) | Propositions 8 to 11: the third law, central forces, the potentials of the repository, the dot-product identity, the centre of a system |
| [4. Energy, momentum and structures](04_Energy_Momentum_and_Structures.md) | Propositions 12 to 15: the joint energy, the energy balance, momentum, forces between structures, prediction against simulation |
| [5. The pair force and attention](05_The_Pair_Force_and_Attention.md) | Propositions 16 to 18: attention as a one-way force with held weights, the tied write, the case of exact equivalence, the encoder as the two-sided law |
| [6. Modelling options](06_Modelling_Options.md) | the axes, the laws F0 to F8 and the potentials V1 to V4 as options, the nine arms and what each comparison isolates, analyses without training |
| [7. Experimental programme](07_Experimental_Programme.md) | questions Q1 to Q5, stages 0 and A to E, calls PR1 to PR14, checks to add, scoring, what the analysis predicts, the decision flow, limits, order |

The short design note of the first test, with the harness, the tasks and the method in full, is [01_The_Mutual_Pair_Force_Test.md](../01_The_Mutual_Pair_Force_Test.md). This report supersedes its analysis section and extends its list of arms; its method and its calls PR1 to PR7 stand as written there.

## How the parts depend on one another

```mermaid
flowchart LR
    P1["Part 1<br>definitions"]
    P2["Part 2<br>laws and causality"]
    P3["Part 3<br>kernels and the third law"]
    P4["Part 4<br>energy and structures"]
    P5["Part 5<br>attention"]
    P6["Part 6<br>modelling options"]
    P7["Part 7<br>experimental programme"]
    P1 --> P2
    P1 --> P3
    P2 --> P4
    P3 --> P4
    P3 --> P5
    P2 --> P5
    P4 --> P6
    P5 --> P6
    P6 --> P7
```

A reader who wants the proposal first can read part 1, then parts 6 and 7, and return to parts 2 to 5 for the reasons.

## Figures

All are written by `companion_notes/figures/_make_pair_reaction_figs.py` into `companion_notes/figures/pair_reaction/`. Each says in its title what kind of figure it is.

| figure | kind | used in |
| --- | --- | --- |
| `pr_laws_schematic.png` | schematic | part 2 |
| `pr_cost.png` | exact counts | part 2 |
| `pr_reaction_enters.png` | computed on random weights and on the Dyck arms at their starting weights | part 2 |
| `pr_kernel_fields.png` | computed from the formulas | part 3 |
| `pr_three_tokens_toy.png` | toy simulation | part 3 |
| `pr_energy_books.png` | toy simulation | part 4 |
| `pr_accounting.png` | computed on random weights | part 4 |

## Checks

The figure script verifies the identities listed here before it draws anything. Its 31 CHECK lines cover:

- the pair counts of Proposition 4 against a count by enumeration, and the two ends of the revision horizon;
- Proposition 5: exactly 0 with one layer and at the first position;
- Proposition 6: fitted orders 1.000 with the context read and 1.99 with it cut on a random model, 0.97 and 2.00 on the Dyck arms at their starting weights, where the two routes cross at a scale near 0.05;
- Proposition 10: the dot-product identity on 200 random draws, and the equality of the two forces along a circle;
- Proposition 9: a radial kernel is central, the other two kernels are not;
- Proposition 11, on the toy: the centre is fixed to $5 \times 10^{-15}$ under the mutual law with a difference-only potential and moves under the other two; on the models, one step rebuilt by hand equals the model's own step, and the centre is fixed before the projection and moves after it;
- Proposition 13, on the toy: the balance closes under the mutual law, fails under the one-way law, and closes again with the work of the missing reactions;
- Propositions 8, 12, 14 and 15 on random models: which balances close under which law and potential.

No check of the figure script covers Propositions 7, 16, 17 and 18, which are algebraic and proved in the text. Propositions 1 to 3 are covered by the harness, whose own checks K1 to K12 are in `notebooks/conservative_arch/pair_reaction/checks.py` (K4: the one-way law is causal in one pass; K7: the mutual law on the whole sequence leaks, and does not when every prefix is settled apart); the table is in §7 of the design note.

To reproduce:

```
python3 notebooks/conservative_arch/pair_reaction/checks.py
python3 companion_notes/figures/_make_pair_reaction_figs.py
```

## References

- Ewer, Chae, Zeng, Kim and Lee (2024). ENTP: Encoder-only Next Token Prediction. arXiv:2410.01600.
- Geshkovski, Letrouit, Polyanskiy and Rigollet (2023). A mathematical perspective on Transformers. arXiv:2312.10794.
- The book, *Semantic Simulation*: §6 (the pair force), §7 (the force between structures), §20.4 (the causal reduction).
- [04_Content_Routes_Compared.md](../../pair_force_without_content/04_Content_Routes_Compared.md): the routes to earlier tokens in one form, and the exchange field as attention.
- [Pair_Force_in_the_First_Order_Step.md](../../depth_ladder/Pair_Force_in_the_First_Order_Step.md): the measured value of the one-way pair force in a trained model.
- [VF0_F31_Without_Pair_Force.md](../../depth_ladder/VF0_F31_Without_Pair_Force.md): the value of the one-way pair force under the split step and under the exact flow.
- [The_Plain_Arm_From_Scratch.md](../../layernorm/The_Plain_Arm_From_Scratch.md): the model trained with the projection after the first layer's step only.
