# Part 2. Force Laws and Causality

[Report front page](README.md) · previous: [Part 1. Setting and definitions](01_Setting_and_Definitions.md) · next: [Part 3. Kernels and the third law](03_Kernels_and_the_Third_Law.md)

This part asks what each force law of Definition 10 implies for next-token prediction: whether one pass is a causal predictor, what a causal predictor costs when it is not, and by which route a reaction can change a prediction at all. The results are Propositions 1 to 7. Each is proved here and, where a number is quoted, checked on random weights by the harness (`checks.py`, K1 to K12) or by the figure script (the CHECK lines listed on the [front page](README.md)).

![Schematic: under the one-way law every arrow points from an earlier token to a later one; a mutual force on the whole sequence adds arrows from later tokens to earlier ones; with every prefix settled apart each prediction has its own closed system](../../figures/pair_reaction/pr_laws_schematic.png)

## 2.1 The one-way law is causal in one pass

**Proposition 1 (one pass, one-way law).** Under the one-way law, or with no pair force, the state $h_t^{(\ell)}$ of the full system depends on $x_1, \dots, x_t$ only, for every layer. Consequently:

- one pass over the sequence is a causal predictor;
- the states of every prefix system are the states of the full system, $h_{t \mid p}^{(\ell)} = h_t^{(\ell)}$ for all $t \le p$, so a state computed once serves every later prediction.

*Proof.* By induction on the layer. The embeddings depend on the token's own identity and position. Suppose the states after layer $\ell$ satisfy the claim. The context $\xi_t$ is a mean over $s \le t$. The single-particle force reads $\xi_t$ and $h_t$. The one-way pair force on token $t$ reads $h_t$ and the sources $h_s$ with $s \lt t$. The step and the projection act on one token at a time. So $h_t^{(\ell + 1)}$ depends on tokens up to $t$ only. The second consequence follows because a prefix system runs the same recursion on the same inputs. ∎

The harness confirms it to rounding: for the one-way laws, settling each prefix apart returns the logits of the one pass within $7 \times 10^{-15}$ and its loss gradient within $5 \times 10^{-14}$ (K4).

## 2.2 A force from later tokens is not causal in one pass

**Proposition 2 (one pass, mutual or two-sided law).** Under the mutual law or the two-sided law, one pass over the full sequence is not a causal predictor, unless the pair potential exerts no force on a source, or respectively on a reader from a later token.

*Proof.* After the first step, the state of token $t$ contains the term $\kappa r_{t \leftarrow u}$ for every later token $u$ under the mutual law, and $- \kappa \partial_1 V(h_t, h_u)$ under the two-sided law. Each depends on the embedding of $x_u$. The prediction read from $h_t^{(L)}$ therefore depends on tokens after $t$, among them the token it predicts. ∎

On random weights, changing the tokens after a position changes the one-pass logits at and before that position by 0.24 under the mutual law (K7). A model trained this way would learn to read its own targets. A variant that applies the reaction in training and drops it at inference would train one predictor and deploy another; the book notes that variant and sets it aside for this reason (§20.4, property iii).

## 2.3 Settling every prefix apart

**Proposition 3 (every prefix settled apart).** For any force law, the predictor that reads position $p$ from the prefix system of length $p$ is causal. Under the mutual and two-sided laws the states of a token differ from one prefix system to the next: in general $h_{t \mid p}^{(\ell)} \ne h_{t \mid p'}^{(\ell)}$ for $p \ne p'$, $t \lt \min(p, p')$ and $\ell \ge 1$.

*Proof.* The prefix system of length $p$ contains no token after $p$, so nothing it computes can depend on one. The second statement holds because token $t$ receives a force from each later token of its system, and the two systems differ in which later tokens exist. ∎

Changing later tokens changes no per-prefix logit, by exactly 0, in every arm (K7). The price is the second statement: **no state can be kept from one prediction to the next.** A model under these laws has no counterpart of the cache that lets a one-way model add a token at the cost of one row of pairs.

## 2.4 The cost

**Proposition 4 (pair evaluations).** For all the predictions of one sequence of $T$ tokens, one layer evaluates

$$
N_{\text{one-way}} = \frac{T (T - 1)}{2} \qquad \text{and} \qquad N_{\text{mutual}} = \sum_{p = 1}^{T} \frac{p (p - 1)}{2} = \frac{(T - 1) T (T + 1)}{6}
$$

pairs under the one-way law and under the mutual law. The ratio is $(T + 1) / 3$. The second count is the number of triples $s \lt t \le p$: a pair, and a prediction that it serves.

*Proof.* Under the one-way law each pair is evaluated once and serves every prediction (Proposition 1). Under the mutual law the prefix of length $p$ evaluates its $p (p - 1) / 2$ pairs afresh (Proposition 3). The sum is the binomial identity $\sum_{p} \binom{p}{2} = \binom{T + 1}{3}$. ∎

The ratio is 11 at 32 tokens and 342 at 1,024. The two-sided law costs the same order, with twice the pairs per prefix. For generation the comparison is the same: adding token $p$ costs $p - 1$ pairs per layer under the one-way law and $p (p - 1) / 2$ under the mutual law.

![Exact counts: pair evaluations per layer against sequence length for the one-way law, the mutual law with a revision horizon of 4 and of 16 tokens, and the mutual law with every prefix settled](../../figures/pair_reaction/pr_cost.png)

The two middle lines belong to a truncated law defined in [part 6](06_Modelling_Options.md), in which only the last few tokens of a prefix are still revised.

**The cost belongs to prediction, not to the law.** The cubic count comes from asking for a prediction at every position. Settling *one* system of $T$ tokens under the mutual law evaluates $T (T - 1) / 2$ pairs per layer, the same as the one-way pass, each pair giving both of its gradients. A simulation of a given configuration under the mutual law is therefore as cheap as the one-way pass. What is expensive is using the mutual law as an autoregressive language model. [Part 6](06_Modelling_Options.md) returns to this distinction.

## 2.5 Where the reaction enters a prediction

**Proposition 5 (route of the reaction).** In the predictor that settles every prefix apart under the mutual law:

1. the predicting token, the last of its system, feels no reaction at any layer;
2. with one layer, the prediction at every position equals the one-way prediction;
3. at the first position the prediction equals the one-way prediction at every depth;
4. a reaction applied in the last layer changes no prediction.

*Proof.* (1) A reaction on token $i$ comes from a token after $i$, and the system holds none after its last token. (2) At the first step the states are the embeddings under both laws, so the force on the last token, an action plus its single-particle force, is the same, and so is its state after one layer. (3) A system of one token has no pair. (4) A reaction in layer $L$ moves the earlier tokens' states after layer $L$, which nothing reads: the prediction is read from the last token, which by (1) felt none. ∎

So the reaction acts on a prediction only indirectly, and only from the second layer on: it changes what the predicting token finds when it reads the earlier tokens again. The harness gives exactly 0 with one layer and at the first position, and differences from $4 \times 10^{-3}$ upward elsewhere (K8 and the left panel below).

**Proposition 6 (order of the effect).** Let every layer's pair energy carry the same scale $s$, and compare the mutual and the one-way predictions at a fixed position as $s \to 0$.

1. If the single-particle force depends on the context, the two predictions differ at first order in $s$.
2. If it does not, they differ at second order.

*Derivation.* After one step the earlier tokens of the prefix differ between the two laws by $\kappa s R_t$, where $R_t$ is the total reaction on token $t$ at unit scale: a change of first order in $s$. At the second step the predicting token reads the earlier tokens in two ways.

- Through its **context**, a mean of the states of the prefix. The context changes at first order, and the single-particle force changes with it, by the mixed derivative of $V_\theta$ in context and state times the change of the context. This term is of first order in $s$, with a coefficient set by how strongly the single-particle force depends on the context.
- Through its **own pair force**, the actions of the earlier tokens. Each action already carries one factor $s$, and the change of its source carries another. This term is of second order.

Later layers repeat the two routes. ∎

![Computed on random weights: the largest change of a logit between the mutual and the one-way law, by position and depth, and by the scale on the pair energy with the context read and with it cut](../../figures/pair_reaction/pr_reaction_enters.png)

The right panel is the check. With the context read, the difference between the two laws grows in proportion to the scale: fitted slope 1.000 over the four smallest scales. With the context cut, the slope is 1.99. The effect of the one-way pair force itself, against a model with no pair force, has slope 1.000. In this random model the linear regime ends near a scale of $10^{-4}$; beyond it the three curves saturate together.

Three consequences for the design of a test follow.

- **The reaction reaches a prediction mostly through whatever else reads the earlier states.** In the test models that is the context mean. In the large models it would be the content-addressed context channels. A model whose only read of earlier tokens is the pair force gets the reaction at second order only.
- **At the starting weights the two laws are almost the same model.** At the starting weights of the Dyck arms, where the scale is 0.049, the logits of the mutual and the one-way arm differ by at most $1.6 \times 10^{-7}$, against $1.8 \times 10^{-3}$ between the one-way arm and the arm with no pair force. Any difference at the end of training is one that training grew.
- **A model needs at least two layers** for the mutual law to matter, and a mutual law confined to the last layer is the one-way law for prediction (Proposition 5).

## 2.6 The training path is a separate switch

Under the one-way law the sources are held: later tokens exert no force on earlier ones. Whether the *loss gradient* reaches the sources is a different choice (Definition 6). With trained sources, an earlier state is adjusted during training so as to be a better source for the tokens that read it. That is an influence of later tokens on the earlier token's parameters, through the weights, and it is causal: no forward value changes.

The harness separates the three cases of Definition 6 by graph nodes. The step evaluates the potentials on a copy of the states and differentiates in that copy; whatever enters through another node is held by the force and still carries the loss gradient. Opening the trained path changes no logit (K2) and changes the loss gradient by 0.39 for the sources and by $4.8 \times 10^{-4}$ for the context (K3).

The arms of this report train sources and context in every arm, as the large models do. A mutual arm then differs from its one-way twin in the force alone.

## 2.7 The two-sided law

The two-sided law lets later tokens influence earlier ones without any reaction: every token reads every other token of its prefix as a reader. Transformers have been trained this way. ENTP (Ewer, Chae, Zeng, Kim and Lee, 2024) runs an encoder without a causal mask on every prefix, at a cost cubic in the sequence length, as in Proposition 4.

**Proposition 7 (two-sided against mutual).** The two-sided law and the mutual law assign the same forces, for every system and all states, exactly when the pair potential is exchange-symmetric.

*Proof.* Under the mutual law the force on token $i$ from a later token $u$ is $- \partial_2 V(h_u, h_i)$. Under the two-sided law it is $- \partial_1 V(h_i, h_u)$. They agree for all states exactly when $\nabla_x [V(y, x) - V(x, y)] = 0$ for all $x$ and $y$. Then $D(x, y) = V(y, x) - V(x, y)$ does not depend on $x$. But $D$ changes sign when its arguments are exchanged, so a function of $y$ alone must equal minus the same function of $x$ for all $x$ and $y$, which forces it to be zero. Hence $V(x, y) = V(y, x)$. The converse is immediate. ∎

The structural potential is not exchange-symmetric, in either of its forms, so for it the two laws are different laws. The two-sided law is the control that separates two things the mutual law brings together:

- **revision:** the states of earlier tokens depend on later tokens of the prefix;
- **one energy:** that dependence is the reaction of the same pair energy, so that the forces of the system are the gradient of one function ([part 4](04_Energy_Momentum_and_Structures.md)).

The two-sided law has the first without the second.

## 2.8 Summary of the part

| property | no pair force | one-way | two-sided | mutual |
| --- | --- | --- | --- | --- |
| one pass is a causal predictor | yes | yes | no | no |
| states can be kept between predictions | yes | yes | no | no |
| pairs per layer for all predictions of a sequence | none | quadratic in the length | cubic | cubic |
| pairs per layer to settle one given system | none | quadratic | quadratic | quadratic |
| earlier tokens are revised by later ones | no | no | yes | yes |
| first layer at which a prediction can differ from the one-way law | n/a | n/a | second | second |

---

previous: [Part 1. Setting and definitions](01_Setting_and_Definitions.md) · next: [Part 3. Kernels and the third law](03_Kernels_and_the_Third_Law.md)
