# Part 5. The Pair Force and Attention

[Report front page](README.md) · previous: [Part 4. Energy, momentum and structures](04_Energy_Momentum_and_Structures.md) · next: [Part 6. Modelling options](06_Modelling_Options.md)

**The statement examined.** *A properly implemented, useful mutual pair force is equivalent to attention.*

The statement joins two properties: a **form**, that of attention's kernel, and a **law**, mutuality. This part takes them apart with the definitions of part 1. In brief: the form is right, and the trained models already contain it; the law is a separate matter, and attention as language models use it is the one-way law. There is one case in which a mutual pair force and an attention coincide exactly, and it is a known one.

## 5.1 Attention's write is a one-way force with held weights

Causal attention writes to token $t$ a weighted sum of mapped earlier states,

$$
o_t = \sum_{s \lt t} c_{ts} M h_s , \qquad c_{ts} = \frac{e^{\beta \langle Q h_t, K h_s \rangle}}{\sum_{u \lt t} e^{\beta \langle Q h_t, K h_u \rangle}} ,
$$

with query and key maps $Q$ and $K$ and a value map $M$. A standard decoder also lets a token attend to itself; that term is left aside here.

**Proposition 16 (attention as a force).** With the weights $c_{ts}$ held and the sources held (Definition 5), $o_t$ is minus the gradient in $h_t$ of the potential

$$
V_t(h_t) = - \sum_{s \lt t} c_{ts} h_t^{\top} M h_s .
$$

*Proof.* With weights and sources held, $V_t$ is linear in $h_t$, and its gradient is the constant vector $- \sum_s c_{ts} M h_s$. ∎

In the terms of Definition 7 this is a pair term with a softmax weight, the read, and a bilinear kernel, the write. It is the **exchange field** of the trained models: with its routing held, its force is causal multi-head attention without the self term ([04_Content_Routes_Compared.md](../../pair_force_without_content/04_Content_Routes_Compared.md), §2.2). So an attention is already a member of the family of pair forces, under three conditions that part 1 names:

- the **sources are held**: the one-way law;
- the **weights are held**: the routing is computed from the states and then treated as fixed by the force;
- the **kernel is bilinear**, which makes the write independent of the reader's own state.

The measured value of that form is on record. At 0.53B tokens, over moving-average context channels, the exchange field settles at a perplexity of 58.78 against 58.51 for SR2-NP, where the structural pair force on the same kind of base settles at 75.54 ([09_SR2_NP_NC_XF_Results.md](../../pair_force_without_content/09_SR2_NP_NC_XF_Results.md), [06_SR2_NC_Results.md](../../pair_force_without_content/06_SR2_NC_Results.md)).

## 5.2 If the weights are not held, the write is tied to the match

Suppose instead that the pair term is an energy of the states alone, with nothing but the sources held.

**Proposition 17 (tied write).** Let $A = Q^{\top} K$.

1. The pair-additive potential $V(x, y) = - \frac{1}{\beta} e^{\beta x^{\top} A y}$ has the action $e^{\beta h_t^{\top} A h_s} A h_s$. Summed over the sources it is attention's write with weights that are not normalised and with the value map equal to $A$.
2. The potential $V_t = - \frac{1}{\beta} \log \sum_{s \lt t} e^{\beta h_t^{\top} A h_s}$ has minus gradient $\sum_{s \lt t} c_{ts} A h_s$ in $h_t$: attention's write with the softmax weights and, again, the value map equal to $A$.

*Proof.* Differentiate in $h_t$. ∎

The second potential is the log-sum-exp energy of modern Hopfield networks ([00_Context_Channels_Without_the_Content_Term.md](../../pair_force_without_content/00_Context_Channels_Without_the_Content_Term.md), §6). In both cases the force moves the reader in the one direction that raises its match with the sources it already matches. A value map that differs from the match is not available: what such a force writes is fixed by what it matches. **A free value map is possible only because the weights are held.** That is why the exchange field, and not a pair energy of the states alone, reproduces attention.

The two examples are the general case. Let the write to the reader be $\sum_s c_{ts} M h_s$ with the softmax weights of §5.1, and let the force differentiate the weights. The Jacobian of the write in the reader's state is

$$
J = \beta M C A^{\top} , \qquad C = \sum_{s \lt t} c_{ts} (h_s - \bar{h}) (h_s - \bar{h})^{\top} , \qquad \bar{h} = \sum_{s \lt t} c_{ts} h_s ,
$$

the covariance of the sources under the weights, between the value map and the transposed match. A force that is the gradient of an energy has a symmetric Jacobian, and $M C A^{\top}$ is symmetric for every set of sources exactly when $M$ is a multiple of $A$ (for $A$ of rank at least two): for a covariance of rank one along a direction $v$ the condition says that $M v$ is parallel to $A v$, and a linear map that sends every vector parallel to its image under $A$ is a multiple of $A$. With the weights held the write does not depend on the reader's state, its Jacobian is zero, and $M$ is free.

## 5.3 The mutual law for these kernels

### The case of exact equivalence

Take the pair-additive exponential kernel of Proposition 17 with $A$ symmetric, and apply the mutual law, so that every token interacts with every other. The action on a token from a pair in which it reads and the reaction on it from a pair in which it is read then have one form, and the force on token $i$ is

$$
F_i^{\text{pair}} = \sum_{j \ne i} e^{\beta h_i^{\top} A h_j} A h_j ,
$$

unnormalised attention over all the other tokens with the value map equal to $A$. This holds at all states and needs no condition on their norms. It is the system studied by Geshkovski, Letrouit, Polyanskiy and Rigollet (2023): self-attention as interacting particles on a sphere. With the value map tied to $Q^{\top} K$ and $Q^{\top} K$ symmetric, self-attention without the softmax's normalisation is the gradient flow of the pair energy that sums that kernel over all pairs. Softmax self-attention is a gradient flow of the same energy in a metric rescaled token by token. Their main observation is that the tokens cluster.

Proposition 10 says what kind of force it is and why it clusters. For symmetric $A$ the dot-product kernel is a function of the difference of the two states times a charge of each. If $A$ is moreover a positive multiple of the identity and the states have one norm, the charges are constant, the kernel takes the values of a Gaussian of the distance, and its force along the sphere is a pull toward the source. So:

> With a symmetric $A$, the mutual pair force of the exponential dot-product kernel **is** an attention, at all states: bidirectional, unnormalised, with the value tied to the match. If $A$ is a positive multiple of the identity and the states have one norm, its component along the sphere pulls each token of a pair toward the other along the great circle between them, with the same strength; what it does is draw tokens together.

In that case the statement examined is exactly true. The two pulls of a pair lie in different tangent planes and do not cancel as vectors, so this is not the third law of Proposition 8 (§3.3).

### Outside that case, the reaction is not another token's read

For the attention of Proposition 16, the reaction on a source $s$ from a reader $t$ is

$$
r_{s \leftarrow t} = - \nabla_{h_s} \left( - c_{ts} h_t^{\top} M h_s \right) = c_{ts} M^{\top} h_t ,
$$

taken with the weights held. An encoder without a causal mask gives token $s$ something else: its own read of token $t$,

$$
c_{st} M h_t .
$$

The two differ in the weight and in the map. The reaction is weighted by how much $t$ attends to $s$ and uses the transposed value map. The encoder's read is weighted by how much $s$ attends to $t$ and uses the value map itself.

**Proposition 18 (an encoder is the two-sided law).** Attention without a causal mask is the two-sided law of Definition 10 applied to the potential of Proposition 16, with the softmax taken over every other token of the system: every token is the reader of every pair it belongs to, and nothing reacts. It is the mutual law only where the reaction of each read equals the other token's read, which by the comparison above requires $c_{ts} M^{\top} = c_{st} M$ at all states: symmetric weights and a symmetric value map.

*Proof.* Without the mask, the write to token $i$ is the sum of its reads of every other token, each the action of a pair in which $i$ stands in the first slot. That is the two-sided law. ∎

A softmax normalised per reader does not give symmetric weights, and a free value map is not symmetric. So the encoder that ENTP runs on every prefix (Ewer, Chae, Zeng, Kim and Lee, 2024) is the two-sided law, not the mutual law. It revises earlier tokens by later ones, as the mutual law does, and it has no joint energy and no balance of forces ([part 4](04_Energy_Momentum_and_Structures.md)). ENTP reports that on OpenWebText the encoder "slightly outperforms" the decoder: a lowest validation loss of 4.650 against 4.705, one value per model, and that small decoders fail on a counting task the encoder learns.

## 5.4 The three choices at a glance

```mermaid
flowchart TD
    Root["A pair term between a reader and its sources"]
    W1["Weights held by the force"]
    W2["Weights part of the energy"]
    L1["Sources held<br>one way law"]
    L2["Every token reads every other<br>two sided law"]
    L3["Sources not held<br>mutual law"]
    R1["Causal attention with a free value map<br>the exchange field of the trained models"]
    R2["An encoder on every prefix<br>revision without a joint energy"]
    R3["Attention plus the reaction of each read<br>one energy at fixed routing<br>not trained so far"]
    R4["Write tied to the match<br>log sum exp energy"]
    R5["Symmetric kernel and mutual law<br>bidirectional attention as a gradient flow<br>tokens cluster"]
    Root --> W1
    Root --> W2
    W1 --> L1
    W1 --> L2
    W1 --> L3
    L1 --> R1
    L2 --> R2
    L3 --> R3
    W2 --> R4
    W2 --> R5
```

## 5.5 The verdict, clause by clause

| clause of the statement | finding | where |
| --- | --- | --- |
| a pair force with the right kernel is an attention | true: a bilinear kernel with held softmax weights, under the one-way law, is causal attention's write | Proposition 16; the exchange field |
| it has to be mutual to be an attention | false: a decoder's attention moves the reader and not the token attended to; it is the one-way law, the causal reduction | Definition 10 |
| the mutual law gives the attention of an encoder | false in general: an encoder is the two-sided law; the reaction of a read is not the other token's read | Proposition 18 |
| a mutual pair force can be exactly an attention | true for a symmetric dot-product kernel with tied value, at all states; with the identity as the form and states of one norm, the force along the sphere is a mutual attraction and the tokens cluster | Propositions 10 and 17; Geshkovski et al. |
| the usefulness comes with the mutuality | not shown: the measured usefulness comes with the kernel and its held weights, under the one-way law; whether a reaction adds to an attention-shaped read has not been measured here | §5.1; [part 7](07_Experimental_Programme.md) |

**What a pair energy cannot do, and what it can.** A force that is the gradient of an energy of the states writes what it matches (Proposition 17). A force that also obeys the third law is a function of the difference of the two states (Proposition 8), and acts along that difference only if the potential is radial (Proposition 9). Such a force reads only how the two tokens differ, it writes the opposite into the source, and its read and its write are tied by the symmetry of the potential's second derivative. It can bind tokens into clusters or structures and hold them apart. It cannot read a feature of the source alone and place it in the reader, which is what a free value map does. Of the two properties that make attention a good read, the free write is bought by holding the weights, and the competition among the sources by giving up pair-additivity: the log-sum-exp energy of Proposition 17 competes with nothing held but the sources. The framework's symmetric force holds nothing and is pair-additive. The trade is the one of §4.6: the read serves prediction, the balance serves simulation.

**What remains open and testable.** Whether a reaction, or a two-sided read, adds to an attention-shaped kernel at the scale of this test. [Part 6](06_Modelling_Options.md) defines the arms and [part 7](07_Experimental_Programme.md) the calls.

## References

- Ewer, Chae, Zeng, Kim and Lee (2024). ENTP: Encoder-only Next Token Prediction. arXiv:2410.01600.
- Geshkovski, Letrouit, Polyanskiy and Rigollet (2023). A mathematical perspective on Transformers. arXiv:2312.10794.

---

previous: [Part 4. Energy, momentum and structures](04_Energy_Momentum_and_Structures.md) · next: [Part 6. Modelling options](06_Modelling_Options.md)
