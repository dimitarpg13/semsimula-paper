# Part 4. Energy, Momentum and Structures

[Report front page](README.md) · previous: [Part 3. Kernels and the third law](03_Kernels_and_the_Third_Law.md) · next: [Part 5. The pair force and attention](05_The_Pair_Force_and_Attention.md)

Part 2 treated the laws as predictors. This part treats them as mechanics: which law gives the system an energy, which keeps the energy balance, and which lets a force between structures be accounted for as a force between particles is. These are the properties a simulation of semantic structures needs, whatever they are worth for prediction.

## 4.1 One energy for the system

**Proposition 12 (joint energy).** Let $V$ be twice continuously differentiable, and consider the pair forces of a system of $p$ tokens as one vector field on the space of all its states.

1. Under the mutual law that field is minus the gradient of the joint pair energy $E_p$, for any $V$.
2. Under the one-way law, in a system of at least two tokens, it is the gradient of some function exactly when $V(x, y) = a(x) + b(y)$, a potential in which the two tokens do not interact.
3. Under the two-sided law it is a gradient exactly when $V$ is exchange-symmetric up to a term $a(x) - a(y)$: $V(x, y) = S(x, y) + a(x) - a(y)$ with $S$ symmetric. The field is then the mutual field of the symmetric potential $S(x, y) + a(x) + a(y)$. For an exchange-symmetric $V$ that potential is $V$ itself, and the two laws coincide (Proposition 7).

*Proof.* (1) is the definition of the mutual law. (2) A continuously differentiable field on a Euclidean space is a gradient exactly when its Jacobian is symmetric. Under the one-way law the block of the Jacobian that gives the change of the force on token $t$ with the state of an earlier token $s$ is minus the mixed second derivative $\partial_2 \partial_1 V(h_t, h_s)$. The opposite block, the change of the force on $s$ with the state of $t$, is zero, because the earlier token feels nothing from the later one. The Jacobian is symmetric exactly when the mixed derivative vanishes everywhere, which is the stated form. (3) Under the two-sided law the block that gives the change of the force on token $i$ with the state of another token $j$ is minus the matrix of mixed second derivatives of $V$ at $(h_i, h_j)$, and the opposite block is minus the same matrix at the exchanged states. The Jacobian is symmetric exactly when the first is the transpose of the second, which says that the difference $D(x, y) = V(x, y) - V(y, x)$ has a vanishing mixed derivative. Then $D$ is a sum of a function of $x$ and a function of $y$, and since it changes sign when the two are exchanged, $D(x, y) = 2 a(x) - 2 a(y)$ for some function $a$; the potential $S(x, y) = V(x, y) - a(x) + a(y)$ is then symmetric. Conversely, for such a $V$ the two-sided force on token $i$ is minus the sum over the other tokens of $\partial_1 S(h_i, h_j) + \nabla a(h_i)$, which is the mutual force of $S(x, y) + a(x) + a(y)$. ∎

Statement 2 is the precise sense in which the causal reduction is conservative per token and not per system (Definition 14). Each token moves in a landscape, that of its own potential with the earlier tokens held. The sequence has no landscape: there is no function of all the states whose slope gives all the forces.

**Measured.** For the structural potential on random weights, the antisymmetric share of the Jacobian of the pair-force field, zero for a gradient field, is 0.49 to 0.51 on average over five models under the one-way and the two-sided law, in both forms of the potential (0.33 to 0.71 over the single models), and $2 \times 10^{-16}$ under the mutual law (the last column of the figure in §4.4).

## 4.2 The energy balance

The statements of this section are in continuous time (Definition 2), without the projection. Time is written $\tau$, so that $t$ stays the index of a token.

Let the energy of a system be its kinetic energy plus both potentials,

$$
H = \sum_{t \le p} \frac{m}{2} \lVert \dot{h}_t \rVert^{2} + \sum_{t \le p} V_\theta(\xi_t, h_t) + E_p .
$$

**Proposition 13 (energy balance).** Along the motion,

$$
\frac{dH}{d\tau} = - m \gamma \sum_{t \le p} \lVert \dot{h}_t \rVert^{2} + W_{\xi} \qquad \text{under the mutual law,}
$$

$$
\frac{dH}{d\tau} = - m \gamma \sum_{t \le p} \lVert \dot{h}_t \rVert^{2} + W_{\xi} - \sum_{s \lt p} R_s \cdot \dot{h}_s \qquad \text{under the one-way law.}
$$

Here $W_{\xi}$ is the work the moving contexts do,

$$
W_{\xi} = \sum_{t \le p} \partial_{\xi} V_\theta(\xi_t, h_t) \cdot \dot{\xi}_t ,
$$

and $R_s$ is the total reaction on token $s$, the force the one-way law does not apply:

$$
R_s = \sum_{s \lt t \le p} r_{s \leftarrow t} .
$$

*Proof.* Differentiate $H$ along the motion, one part at a time. Write $F_t$ for the total force on token $t$, $G_t$ for its single-particle force, $P_t$ for the total action on it and $R_t$ for the total reaction on it. The equation of motion gives the kinetic part,

$$
\frac{d}{d\tau} \sum_{t \le p} \frac{m}{2} \lVert \dot{h}_t \rVert^{2} = \sum_{t \le p} \dot{h}_t \cdot \left( F_t - m \gamma \dot{h}_t \right) .
$$

The single-particle potential changes because the states move and because the contexts move,

$$
\frac{d}{d\tau} \sum_{t \le p} V_\theta(\xi_t, h_t) = \sum_{t \le p} \left( \partial_{\xi} V_\theta \cdot \dot{\xi}_t - G_t \cdot \dot{h}_t \right) .
$$

The pair energy depends on every state, and its gradient at token $t$ is minus the action plus the reaction there,

$$
\frac{d E_p}{d\tau} = \sum_{t \le p} \left( - P_t - R_t \right) \cdot \dot{h}_t .
$$

Under the mutual law the total force is the sum of the three, $F_t = G_t + P_t + R_t$, and everything cancels except the damping and the work of the contexts. Under the one-way law $F_t = G_t + P_t$, and the terms with $R_t$ in the third line are left over. ∎

In words: under the mutual law the energy of a system changes only by what the damping removes and by the work of the held contexts. Under the one-way law the books do not close, and the gap is exact: **the energy unaccounted for is the work the missing reactions would have done on the sources,** along the motion that takes place under the one-way law. The sources move for reasons of their own, the pair energy changes as they move, and no kinetic term answers for it.

![Toy simulation: for three tokens under the mutual law the energy plus the heat removed by the damping stays constant; under the one-way law it does not, and adding the work of the missing reactions restores the balance](../../figures/pair_reaction/pr_energy_books.png)

The toy is the three tokens of part 3 with a finer step and a weaker damping (a step of 0.005 and a damping of 0.9, against 0.05 and 2.2 there), and with no single-particle force, so the work of the contexts is absent. Under the mutual law the system loses 7.10 units of energy to the damping.

- **Mutual law.** Energy plus heat stays within 0.008 of its starting value, the error of the discrete step. The energy never rises from one step to the next; with a context doing work it could (Proposition 13).
- **One-way law.** Energy plus heat swings by as much as 0.97 and ends 0.47 away.
- **One-way law, with the work of the missing reactions added.** The sum stays within 0.006: the balance of Proposition 13.

**The same balance, one token at a time.** Under the one-way law give each token the energy $e_t$ of its own motion in its own landscape: its kinetic energy, its single-particle potential and the pair energies in which it is the reader. Then

$$
\frac{d e_t}{d\tau} = - m \gamma \lVert \dot{h}_t \rVert^{2} + \partial_{\xi} V_\theta(\xi_t, h_t) \cdot \dot{\xi}_t + \sum_{s \lt t} \partial_2 V(h_t, h_s) \cdot \dot{h}_s .
$$

A token's own energy falls by the damping, as the book states (§20.4, property ii), and changes further because its landscape moves: by the work of its context and by the work of its moving sources. Summed over the tokens the last term is the gap of Proposition 13.

**What the model's layers add.** Each layer multiplies the pair energy by its own learned scale, so the pair energy of the model is a potential that changes from layer to layer; the balance then gains the term by which the scale changes. The projection is a constraint and does work of its own. Neither depends on the law.

## 4.3 Momentum

In continuous time and with one common mass,

$$
\frac{d}{d\tau} \sum_{t \le p} m \dot{h}_t = \sum_{t \le p} G_t + \sum_{t \le p} F_t^{\text{pair}} - \gamma \sum_{t \le p} m \dot{h}_t .
$$

Under the mutual law with a difference-only potential the middle sum is zero (Proposition 8). Under the one-way law it is the total action. Proposition 11 is the same statement for the discrete step. The book records the loss of this conservation law as the cost of the causal reduction (§20.4).

## 4.4 Forces between structures

**Proposition 14 (structures, mutual law, difference-only potential).** For disjoint structures $A$ and $B$ of one system (Definition 13):

1. the internal force of $A$ is zero: the pair forces among the tokens of $A$ cancel pair by pair;
2. $F_{A \leftarrow B} = - F_{B \leftarrow A}$: the force between two structures is one interaction, felt by both;
3. with one common mass and in continuous time, the centre $c_A$ of the states of $A$ obeys

$$
m \lvert A \rvert \ddot{c}_A = \sum_{B} F_{A \leftarrow B} + \sum_{i \in A} G_i - m \gamma \lvert A \rvert \dot{c}_A ,
$$

where the first sum runs over the other structures of a partition of the system.

*Proof.* By Proposition 8 the force of $j$ on $i$ is minus the force of $i$ on $j$ for every pair. Summing over pairs inside $A$ gives (1); summing over $i \in A$, $j \in B$ gives (2); summing the equation of motion over $i \in A$ and using (1) gives (3). ∎

Statement 3 is the reason the accounting matters. A structure then moves as a body: its centre is driven by the forces from other structures and by the external field, and its internal forces only rearrange it. The structure-level force of the framework is defined as the sum of the pair forces between constituents (book §7); under this law that sum is a well-defined interaction with a single magnitude.

**Proposition 15 (structures, one-way law).** Under the one-way law, for any pair potential:

1. the internal force of $A$ is $\sum a_{t \leftarrow s}$ over the pairs $s \lt t$ inside $A$, with nothing to cancel it: in general a structure pushes on itself;
2. $F_{A \leftarrow B}$ sums the actions of the pairs whose reader is in $A$ and whose source is in $B$, and $F_{B \leftarrow A}$ those whose reader is in $B$ and whose source is in $A$: two sums over different pairs, unrelated in general;
3. if every token of $B$ comes after every token of $A$, then $F_{A \leftarrow B} = 0$ whatever the potential, while $F_{B \leftarrow A}$ is the full sum of the actions: nothing that comes later can push an earlier structure.

*Proof.* Under the one-way law the only pair force is the action on the reader (Definition 10). ∎

**Measured.** A prefix of ten tokens on random weights is split into two interleaved structures of five tokens, and three balances are read under three laws and both forms of the potential. The fourth column is the test of §4.1.

![Computed on random weights: for the one-way, two-sided and mutual laws and both forms of the structural potential, the imbalance of the pair forces of a prefix, of the forces inside a structure and of the forces between two structures, and the antisymmetric share of the force field's Jacobian](../../figures/pair_reaction/pr_accounting.png)

Read by rows:

- **One-way and two-sided, either form of the potential.** No balance closes. The forces inside a structure sum to between 0.6 and 0.85 of their magnitudes on average, and the two structure forces are out of balance by 0.85 to 0.96, where 1 means nothing cancels.
- **Mutual, potential as built.** The forces are the gradient of one energy, so the last column closes. The three force balances do not: the potential is not difference-only (Proposition 8). The size of the imbalance varies widely with the draw of the weights.
- **Mutual, difference-only.** Every balance closes to rounding.

So the two properties are separate, and each has its own condition: **one energy needs the mutual law; balanced forces need the mutual law and a difference-only potential.** The two-sided law has one energy only where it is a mutual law under another name (Proposition 12, statement 3), which neither form of the structural potential allows.

## 4.5 Which law keeps which books

| law and potential | per token: a gradient in the token's own state | per pair: forces equal and opposite | per system: one joint energy | structure forces balance | causal predictor |
| --- | --- | --- | --- | --- | --- |
| one-way, either form | yes | no | no | no | in one pass |
| two-sided, either form | yes | no | no | no | with every prefix settled |
| mutual, as built | yes | no | yes | no | with every prefix settled |
| mutual, difference-only | yes | yes | yes | yes | with every prefix settled |

The last row is the symmetric pair force of the framework (book §6). The first is the causal reduction of every trained model.

## 4.6 Two uses of the pair force

The two ends of that table serve two different uses.

**Prediction.** A language model must predict at every position and, to be trained and run at length, must do so from one pass with states it can keep. Only the one-way law allows that (Propositions 1 to 4). The book calls the reduction the test-particle limit of many-body mechanics: the token being pushed feels a conservative force from frozen sources and exerts none (§20.4, property iii). For that token the force is exact. What is given up concerns the others.

**Simulation.** To follow semantic structures as bodies, and to predict from the dynamics what a given configuration of tokens will do, the forces between structures must be interactions, and the pair forces must be the gradient of one energy, so that the kinetic and pair energy of the configuration changes only by what the damping removes and by the work of the other forces. That is the last row. A quantity that the whole dynamics lowers needs, beyond that, a context that is not held (§6.4). It is affordable: settling one given system under the mutual law costs the same order as a one-way pass (§2.4). The cubic cost of part 2 is the cost of asking the mutual law for a prediction at every position of a sequence, which a simulation of one configuration does not ask.

The harness already exposes what such a simulation reads: the action and the reaction on every token computed apart (`pair_forces`), and the joint pair energy of a prefix (`pair_energy`), in `notebooks/conservative_arch/pair_reaction/model_pair_reaction.py`.

---

previous: [Part 3. Kernels and the third law](03_Kernels_and_the_Third_Law.md) · next: [Part 5. The pair force and attention](05_The_Pair_Force_and_Attention.md)
