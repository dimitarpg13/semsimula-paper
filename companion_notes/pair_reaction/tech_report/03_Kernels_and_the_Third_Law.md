# Part 3. Kernels and the Third Law

[Report front page](README.md) · previous: [Part 2. Force laws and causality](02_Force_Laws_and_Causality.md) · next: [Part 4. Energy, momentum and structures](04_Energy_Momentum_and_Structures.md)

The mutual law makes the two forces of a pair the two gradients of one energy. It does not make them opposite. Whether they are opposite depends on the pair potential alone. This part states the condition, places the potentials of the repository against it, and works out what the condition means for the kernel that attention uses.

## 3.1 The third law is a property of the potential

**Proposition 8 (third law).** For a continuously differentiable pair potential $V$, the following are equivalent.

1. The two forces of a pair are equal and opposite at all states: $a_{t \leftarrow s} + r_{s \leftarrow t} = 0$.
2. $V$ is difference-only.
3. The joint pair energy of every system is unchanged when all its states are shifted by one and the same vector.
4. Under the mutual law, the pair forces of every system sum to zero at all states.

*Proof.* The sum of the two forces of a pair is $- (\partial_1 + \partial_2) V(h_t, h_s)$. For a vector $u$, the derivative of $V(x + \tau u, y + \tau u)$ in $\tau$ is $u \cdot (\partial_1 + \partial_2) V$. So (1) holds exactly when $V$ is constant along every common shift of its arguments, that is, when $V(x, y) = V(x - y, 0)$, which is (2). A difference-only potential gives a shift-invariant energy, and the system of two tokens shows the converse, so (2) and (3) are equivalent. Last, under the mutual law the sum of the pair forces along $u$ is minus the derivative of the joint energy along a common shift by $u$, so (3) and (4) are equivalent. ∎

Statement 3 is the symmetry and statement 4 the conserved quantity: this is Noether's theorem for translations. Two remarks.

- **The law of force is not involved.** Under the one-way law there is one force per pair, so there is nothing to balance, whatever the potential. Under the mutual law the balance holds or fails with the potential.
- **Masses.** With one mass for all tokens, as in the test models, opposite forces give opposite accelerations. With a mass per token, as in the large models, the forces still balance and the conserved quantity is the mass-weighted sum of the velocities.

**Proposition 9 (central forces).** Let $V$ be difference-only, $V(x, y) = v(x - y)$ with $v$ continuously differentiable, in a space of dimension at least two. The force between two tokens lies along the line that joins them, at all states, exactly when $V$ is radial.

*Proof.* The action is $- \nabla v(r)$ at $r = x - y$. It is parallel to $r$ everywhere exactly when $v$ has no derivative along any direction tangent to the sphere through $r$, that is, when $v$ is constant on every sphere about the origin. ∎

Opposite forces that are not along the joining line exert a torque on the pair. The third law in its weak form, Proposition 8, conserves the momentum of the pair forces. Its strong form, Proposition 9, also conserves their angular momentum.

## 3.2 Where the potentials of the repository stand

**The structural potential as built** is not difference-only. Its gate $\Phi$ and its distance read the difference of the two states, but the agreement score $\Theta$ reads the two value vectors separately (Definition 7). Under the mutual law its two forces are the gradients of one energy and are not opposite. On five random models the pair forces of a prefix sum to 0.45 of the sum of their magnitudes on average, with a range from 0.01 to 0.92: the imbalance is large in general and depends on the draw of the weights.

**The difference-only form** holds at zero the two blocks of $\Theta$ that read the value vectors one by one. What remains reads $W_\theta (x - y)$, so the potential is a function of the difference of the states. Under the mutual law the two forces of every pair then cancel to $7 \times 10^{-18}$ and the pair forces of a prefix sum to $5 \times 10^{-17}$ of their magnitudes; the two blocks stay at zero through training steps (K10).

What the restriction removes is stated exactly by Proposition 8: the pair energy can no longer depend on *what the two tokens are*, only on *how they differ*. An agreement score that says "a token of this kind attracts a token of that kind" is not available; "tokens that differ in this way attract" is. The difference-only form is still not radial: its force has a component along the difference of the states, one along the type read and one along the value read.

| pair potential | difference-only | exchange-symmetric | pair-additive | what its action writes into the reader |
| --- | --- | --- | --- | --- |
| a function of the distance | yes | yes | yes | a pull or a push along the line to the source |
| a function of the difference in a learned metric | yes | yes, if even | yes | a pull or a push toward the source, bent by the metric |
| structural, difference-only form | yes | no | yes | the same, with a signed strength read from the difference of the value vectors |
| structural, as built | no | no | yes | the same directions, with a strength that depends on what each token is |
| exponential of a bilinear form (dot-product kernel) | no | only for a symmetric form | yes | one direction set by the source alone, weighted by the match |
| bilinear kernel with held softmax weights (the exchange field) | no | no | no | a learned map of the source, weighted by a softmax: attention's write |
| log-sum-exp of a bilinear form | no | no | no | the softmax-weighted keys: the write is tied to the match |

[Part 5](05_The_Pair_Force_and_Attention.md) takes up the last three rows. The exchange field is the name, in the trained models of the repository, of a force with attention's form; part 5 defines it.

## 3.3 The dot-product kernel is a Gaussian of the difference with charges

**Proposition 10 (dot-product identity).** For a symmetric matrix $A$ and any $\beta$,

$$
e^{\beta x^{\top} A y} = q(x) q(y) e^{- \frac{\beta}{2} (x - y)^{\top} A (x - y)} , \qquad q(x) = e^{\frac{\beta}{2} x^{\top} A x} .
$$

*Proof.* Expand $(x - y)^{\top} A (x - y) = x^{\top} A x + y^{\top} A y - 2 x^{\top} A y$. ∎

So the exponential of a symmetric bilinear form is a function of the difference of the two states multiplied by a "charge" of each state. For a positive semi-definite $A$ and a positive $\beta$ that function is a Gaussian in the metric $A$. The kernel of attention has this form when the product of its query and key maps is symmetric. In general that product also has an antisymmetric part, and then no factorisation of this kind exists: the logarithm of a product $q_1(x) q_2(y) f(x - y)$ has a symmetric matrix of mixed second derivatives in $x$ and $y$, and the logarithm of the kernel has $\beta A$. Three consequences, for a symmetric form.

- **In flat space the charges break the third law.** The gradient of a token's own charge is a force on that token that no force on its partner balances. A system under the mutual law with this kernel pushes itself as a whole.
- **Where all states have the same norm in the metric, the kernel takes the values of a difference-only kernel.** With $A$ the identity and the states on one sphere, which is where the projection puts the states after the first step (Definition 3), the charge is the same constant for every token, and the kernel takes the values of a Gaussian of the distance. This is a statement about values on that set. It does not carry Proposition 8 over to the forces: in flat space the gradient of the kernel still has the part that the charge contributes, along the token's own state, and the two forces of a pair do not sum to zero.
- **On the sphere, attention's write with tied value is a pull toward the source.** The force of the dot-product kernel on the reader is a weight times the source's state. Its component along the sphere equals that of a Gaussian well centred on the source. Under the mutual law the two tokens of a pair are then pulled toward each other along the great circle between them, with equal strength. The two pulls lie in different tangent planes and do not cancel as vectors: their sum is a multiple of $x + y$.

![Computed from the formulas: the force of one source on a probe token for a function of the distance, a function of the difference in a learned metric, and the dot-product kernel; right: with both tokens on one circle the dot-product kernel and a Gaussian of the distance push alike](../../figures/pair_reaction/pr_kernel_fields.png)

The figure script checks the identity on 200 random draws, to a relative gap of $7 \times 10^{-15}$, and the equality of the two forces along the circle to $7 \times 10^{-16}$. The three fields on the left show the classes of §3.2: a force along the line to the source; a force toward the source that is not along the line; and a force with one direction everywhere, which is not a function of the difference at all.

## 3.4 What the projection and the other forces do

The third law is a statement about the pair forces at one evaluation. Three other parts of a layer act on each token by itself, under any law:

- the single-particle force, an external field by design;
- the damping, which removes momentum from each token in proportion to its own;
- the projection, which returns each state to the sphere.

So the total momentum of the states is not a conserved quantity of the model under any law. What the third law guarantees is narrower and exact: **the pair forces contribute nothing to it.**

**Proposition 11 (the centre of a system).** Take a system of $p$ tokens with one common mass, and let $c = \frac{1}{p} \sum_{t} h_t$ be the centre of its states. Before the projection, one step moves the centre by

$$
c^{(\ell + 1)} = c^{(\ell)} + \frac{c^{(\ell)} - c^{(\ell - 1)}}{1 + \gamma \Delta} + \frac{\kappa}{p} \sum_{t \le p} F_t^{(\ell)} .
$$

Under the mutual law with a difference-only potential the pair forces cancel in the last sum, and the centre moves as the single-particle forces alone direct. Under the one-way law the sum keeps the total action $\sum_t \sum_{s \lt t} a_{t \leftarrow s}$.

*Proof.* Average the step of Definition 2 over the tokens; apply Proposition 8. ∎

**A consequence for the context.** The context of the predicting token is the mean of the states of its prefix (Definition 4): it *is* the centre of the prefix system. So under the mutual law with a difference-only potential, the pair forces do not push the predicting token's context before the projection. They rearrange the states around a centre they cannot move. The pair force then reaches the prediction through the predicting token's own actions, through the single-particle forces evaluated at the rearranged states, and through the projection. The projection acts on each token apart, so it lets the pair forces move the centre a little. Measured over one step from projected states, the pair forces move the centre by 0.8% of what they move a token in PR-MU-D at its starting weights, and by 13% in the random model of the checks, whose states are less uniform in norm; in PR-MU, whose potential is not difference-only, by 54%. Under the one-way law the actions do move the centre. This is one concrete way in which the exact third law constrains a model that must also predict, and it bears on the calls that compare the two forms of the potential ([part 7](07_Experimental_Programme.md)).

![Toy simulation: three tokens in a plane under the one-way law, the mutual law with a difference-only potential and the mutual law with a potential that is not difference-only; right: the displacement of the centre of the three tokens against the step](../../figures/pair_reaction/pr_three_tokens_toy.png)

The toy uses the step of Definition 2 without single-particle force and without projection, on three tokens with an attraction between each pair.

- **One-way law.** Token 1 feels nothing and never moves. Token 2 falls onto it, and token 3 onto both. The centre ends 1.24 away from where it started.
- **Mutual law, difference-only potential.** The three tokens fall toward one another and the centre stays where it was, to $5 \times 10^{-15}$.
- **Mutual law, a potential that is not difference-only.** The same attraction multiplied by a bounded charge of each state. The tokens meet and then travel together: the centre is 1.21 away at the end of the run and still moving.

**On the sphere.** After the projection the states live on a sphere, where a common shift is not a symmetry and rotations are. A potential that reads only the distance between two states is unchanged by rotations of the sphere; the structural potential, which reads fixed linear maps of the states, is not. So for the potentials as built no conservation law of the pair forces survives the projection as a statement about displacements. The balance of the forces at each evaluation is what holds, and it is what the checks measure.

---

previous: [Part 2. Force laws and causality](02_Force_Laws_and_Causality.md) · next: [Part 4. Energy, momentum and structures](04_Energy_Momentum_and_Structures.md)
