# Part 1. Setting and Definitions

[Report front page](README.md) · next: [Part 2. Force laws and causality](02_Force_Laws_and_Causality.md)

This part fixes the objects and the words the report uses. Every later part cites these definitions by number. Nothing here is a result.

## 1.1 The system

**Definition 1 (states and layers).** A sequence of tokens $x_1, \dots, x_T$ is carried by states $h_1, \dots, h_T$, vectors of width $d$. The state of token $t$ after layer $\ell$ is $h_t^{(\ell)}$, for $\ell = 0, \dots, L$. The states $h_t^{(0)}$ are the embeddings: the token embedding of $x_t$ plus a learned position vector. The prediction of token $x_{t+1}$ is read from $h_t^{(L)}$ by a linear read-out.

**Definition 2 (the step).** A layer is one step of a damped second-order integrator. With $F_t$ the force on token $t$, $m$ the mass, $\gamma$ the damping and $\Delta$ the step length,

$$
h_t^{(\ell + 1)} = h_t^{(\ell)} + \frac{h_t^{(\ell)} - h_t^{(\ell - 1)}}{1 + \gamma \Delta} + \kappa F_t^{(\ell)} , \qquad \kappa = \frac{\Delta^{2}}{m (1 + \gamma \Delta)} .
$$

At the first layer the middle term is zero: the tokens start at rest. In the test models $m$ and $\gamma$ are single learned positive numbers, the same for every token and layer. The step is a discretisation of the equation of motion

$$
m \ddot{h}_t = F_t - m \gamma \dot{h}_t ,
$$

which the report uses whenever a statement is cleaner in continuous time. Each such statement says so.

This is the step of the test models of part 7. The Gen 3 models, the current generation of trained models of the repository, integrate the same equation with another step; §1.7 sets the two side by side and says which statements of the report depend on the step.

**Definition 3 (the projection).** After the step, each state passes through a LayerNorm without learned gain: its mean over the $d$ coordinates is removed and it is rescaled to unit variance. Every projected state therefore lies in the hyperplane of zero mean, on a sphere of radius $\sqrt{d}$ up to the constant $10^{-5}$ that the LayerNorm adds to the variance before it divides. At the starting weights of the Dyck arms the states after the first step have norms between 0.990 and 0.996 of $\sqrt{d}$, and later ones 1.000. The embeddings, from which the first step starts, are not projected. The projection acts on one token at a time and is not a force of the model. §1.7 lists the places where the report depends on it, and the trained model that applies it after the first step only.

## 1.2 The two potentials

**Definition 4 (context and single-particle force).** The context of token $t$ is the mean of the states up to and including its own,

$$
\xi_t = \frac{1}{t} \sum_{s \le t} h_s .
$$

Every token feels the single-particle force

$$
G_t = - \nabla_{h} V_\theta(\xi_t, h) \Big|_{h = h_t} ,
$$

minus the gradient of a learned scalar $V_\theta$ in the token's own state, taken with the context held (Definition 5). In the test models $V_\theta$ is one small network, shared by all tokens and layers. In the Gen 3 models it is a bank of Gaussian wells (§1.7).

**Definition 5 (held quantity).** A quantity computed from the states is *held* by a force when the force treats it as a constant: the force is a partial gradient in which the held quantity does not move. Three quantities can be held in these models:

- the **context** $\xi_t$ of the single-particle force;
- the **sources** of a pair force, the states of the other tokens of the pairs;
- the **weights** of a pair force, when it has weights that are themselves computed from the states (Definition 7).

Holding is a statement about the forward computation. It decides which force acts.

**Definition 6 (trained path).** A held quantity is *trained* when the loss gradient flows through it during training, and *detached* when it does not. This is a statement about the backward computation only. It changes no forward value.

The two definitions are independent, which gives three cases for any quantity a force could depend on:

| case | does the force differentiate it | does the loss gradient reach it | where it occurs |
| --- | --- | --- | --- |
| held and detached | no | no | the small pair-force model as shipped (sources and context) |
| held and trained | no | yes | the large models; every one-way arm of this report |
| not held | yes | yes | the sources under the mutual law |

**Definition 7 (pair potential).** A pair potential is a scalar function $V(x, y)$ of two states. In a pair of tokens $s \lt t$ the later token stands in the first slot and the earlier token in the second, and the pair has the energy

$$
e_{ts} = V(h_t, h_s) .
$$

The later token is the *reader* of the pair and the earlier token its *source*. More generally a pair term can carry a weight, $e_{ts} = - c_{ts} \phi(h_t, h_s)$, with a weight $c_{ts}$ computed from the states and a kernel $\phi$. The weight is the read: which sources count and how much. The kernel is the write: what a source does to the reader. [04_Content_Routes_Compared.md](../../pair_force_without_content/04_Content_Routes_Compared.md) sets out the routes of the trained models in this form.

**The structural pair potential as built.** The test models carry the structural potential of `notebooks/conservative_arch/parf/model_parf.py`, with all weights equal to one:

$$
V_\phi(x, y) = - \frac{\Theta(W_\theta x, W_\theta y) \Phi(W_l (x - y))}{\sqrt{\lVert x - y \rVert^{2} + \varepsilon^{2}}} .
$$

Its parts:

- $W_l$ maps a state to a type vector of width 8, and $W_\theta$ maps it to a value vector of width 4. Both maps are linear.
- $\Phi$ is a Gaussian gate on the squared distance $u$ between the two type vectors, $\Phi = e^{- \rho(u) u}$, with a positive rate $\rho(u)$ given by a small network of $u$.
- $\Theta$ is a bounded agreement score of the two value vectors $a$ and $b$: the hyperbolic tangent of a network with one hidden layer of width 16, whose first layer is the sum of three linear blocks,

$$
\Theta(a, b) = \tanh \left( \omega^{\top} g \left( W_q a + W_s b + W_d (a - b) + b_1 \right) + b_2 \right) ,
$$

  with $g$ the GELU nonlinearity, $\omega$ the output weights and $b_1$, $b_2$ the two biases.
- The denominator is the distance between the two states, softened by $\varepsilon = 0.01$.

Each layer multiplies its pair energies by a learned positive scale $s_\ell$, started at 0.049, as the large models do. In what follows $V_\phi$ at layer $\ell$ includes that scale.

## 1.3 Action, reaction and force laws

**Definition 8 (action and reaction).** Write $\partial_1 V$ and $\partial_2 V$ for the gradients of $V$ in its first and in its second slot. A pair of tokens $s \lt t$ defines two forces:

$$
a_{t \leftarrow s} = - \partial_1 V(h_t, h_s) , \qquad r_{s \leftarrow t} = - \partial_2 V(h_t, h_s) .
$$

The **action** $a_{t \leftarrow s}$ is the force on the reader due to the source. The **reaction** $r_{s \leftarrow t}$ is the force on the source due to the reader. They are the two partial gradients of one pair energy.

**Definition 9 (prefix system).** The prefix system of length $p$ is the system of the tokens $x_1, \dots, x_p$ alone, carried through all $L$ layers. Its states are written $h_{t \mid p}^{(\ell)}$, the state of token $t$ after layer $\ell$ in the system that ends at token $p$. To *settle* a prefix is to run its system. The joint pair energy of a prefix at given states is

$$
E_p = \sum_{s \lt t \le p} V(h_t, h_s) .
$$

**Definition 10 (force law).** A force law is a rule that assigns to each token of a system the pair force it feels, in addition to its single-particle force. Four laws are considered. In a system of $p$ tokens, for token $i$:

**L0, no pair force.**

$$
F_i = G_i .
$$

**L1, the one-way law.** Each token feels the actions of the pairs in which it is the reader:

$$
F_i = G_i + \sum_{s \lt i} a_{i \leftarrow s} .
$$

The sources are held. This is the *causal reduction* of the book (§20.4), the law of every trained model of the repository.

**L2, the two-sided law.** Each token reads every other token of the system, earlier and later, and nothing reacts:

$$
F_i = G_i - \sum_{s \ne i, s \le p} \partial_1 V(h_i, h_s) .
$$

The sources are held. This is the law of an encoder without a causal mask, written for a pair force.

**L3, the mutual law.** Each token feels minus the gradient of the joint pair energy of the system:

$$
F_i = G_i - \nabla_{h_i} E_p = G_i + \sum_{s \lt i} a_{i \leftarrow s} + \sum_{i \lt t \le p} r_{i \leftarrow t} .
$$

The first sum is the one-way force. The second is the reaction of every later token of the system. The sources are not held. The mutual law has no parameter of its own: the reaction is fixed by the potential.

In all four laws the context is held, as Definition 4 states. Part 6 lists the variant in which it is not.

**Definition 11 (predictor; causal).** A predictor assigns to every position $p$ of a sequence a distribution over the next token. It is *causal* when, for every $p$, that distribution is a function of $x_1, \dots, x_p$ alone. Two ways of reading predictions from a model are used:

- **one pass:** the system of all $T$ tokens is run once, and position $p$ is read from $h_p^{(L)}$;
- **every prefix settled apart:** for each $p$ the prefix system of length $p$ is run, and position $p$ is read from $h_{p \mid p}^{(L)}$.

## 1.4 Classes of pair potential

**Definition 12 (classes).** A pair potential $V(x, y)$ is

- **difference-only** when it depends on its two arguments through their difference alone: $V(x, y) = v(x - y)$ for some function $v$;
- **radial** when it depends on them through their distance alone: $V(x, y) = f(\lVert x - y \rVert)$;
- **exchange-symmetric** when $V(x, y) = V(y, x)$: the energy of a pair does not depend on which token is the reader.

A radial potential is difference-only and exchange-symmetric. A difference-only potential is exchange-symmetric exactly when $v$ is even. A pair term is **pair-additive** when the energy of a system is a sum of terms each depending on two states only; a term whose weights are a softmax over the sources is not, because each weight depends on all the sources at once.

The structural potential as built is none of the three: $\Theta$ reads the two value vectors one by one. Its **difference-only form** holds the blocks $W_q$ and $W_s$ of $\Theta$ at zero, which leaves a function of $W_\theta (x - y)$. That form is difference-only. It is neither radial nor, in general, exchange-symmetric.

## 1.5 Structures

**Definition 13 (structure; structure force).** A structure is a set $A$ of tokens of a system. Write $f_{i \leftarrow j}$ for the pair force that token $j$ exerts on token $i$ under the law in use: an action if $j \lt i$; if $j \gt i$, a reaction under the mutual law, the read $- \partial_1 V(h_i, h_j)$ under the two-sided law, and zero under the one-way law. The force of a structure $B$ on a disjoint structure $A$ is

$$
F_{A \leftarrow B} = \sum_{i \in A} \sum_{j \in B} f_{i \leftarrow j} ,
$$

and the internal force of $A$ is the same sum with $B = A$ and $j \ne i$. The book (§7) defines the force between two semantic structures in exactly this way, as the sum of the pair forces between their constituents, and calls it the structure-level attractive or repulsive force, SARF. The same section splits the pair forces on a constituent into an internal part, which binds its structure, and an external part, which contributes to the SARF.

## 1.6 Three scopes of "conservative"

**Definition 14.** The word is used at three scopes, and the laws differ in which they satisfy.

- **Per token.** The force on a token is the gradient, in that token's own state, of a scalar in which everything else is held. Every law above satisfies this, by construction.
- **Per pair.** The two forces of a pair are equal and opposite, so the pair forces add nothing to the total momentum. This is Newton's third law.
- **Per system.** The pair forces on all the tokens of a system are the gradient of one scalar function of all their states, a joint pair energy. The scope concerns the pair forces: the single-particle force is the gradient of a scalar of one token at a held context, under every law (§6.4 of part 6 takes up a context that is not held).

The classical pair force of the semantic simulation framework (book §6) is symmetric: it satisfies all three. The causal reduction keeps the first and gives up the other two. The book records the loss of the second, the conservation of the total momentum, as the cost of causality (§20.4, property ii); part 4 shows the loss of the third. Parts 3 and 4 work out which law and which class of potential restore which scope.

## 1.7 The test models and the Gen 3 models

The definitions above describe the *test models* of the programme (part 7): small models built for this report on the model class of `notebooks/conservative_arch/parf/model_parf.py`. The *Gen 3 models* are the trained models a result would have to carry to. The two differ in the single-particle potential, in the step, in the context, in the pair potential and the read-out and, for three trained models, in the projection. The measured value of the one-way pair force in the Gen 3 models depends on the step.

### The single-particle potential

In the test models $V_\theta$ is a network: a multilayer perceptron of the context and the state, with two hidden layers of width 256, GELU nonlinearities and one scalar output (`ScalarPotential`). It is the potential of the original SPLM and of the first models with a pair force.

In the Gen 3 models $V_\theta$ is not a network. It is a bank of $K$ Gaussian wells, with $K = 8$ in the models named here:

$$
V_\theta(\xi, h) = - \sum_{k = 1}^{K} w_k \exp \left( - \tfrac{1}{2} (h - \mu_k)^{\top} P_k (h - \mu_k) \right) , \qquad P_k = \mathrm{diag}(a_k) + B_k B_k^{\top} ,
$$

with each $B_k$ of rank 4. The weights $w_k$, the centres $\mu_k$ and the shapes $a_k$ and $B_k$ are computed from the token's context channels, read jointly, and from a learned code of the layer. None of them depends on the token's own state $h$, so $V_\theta$ is an explicit sum of Gaussians in $h$ (`JointContextAnisotropicGaussianVTheta` in `parf/model_aniso_gaussian_vtheta.py`).

In both kinds of model one $V_\theta$ serves all tokens and layers, and the single-particle force is minus its gradient in the token's own state at a held context (Definition 4). No proposition of the report uses more than that. The form matters to the step: a sum of Gaussians in $h$ has a quadratic part of low rank in closed form, which the Gen 3 step integrates exactly, and a network has none.

### The step

**The Gen 3 step.** The Gen 3 models integrate the equation of motion of Definition 2, with a mass per token and a fixed damping $\gamma = 0.1$. Within a layer the context and a quadratic part of the well bank, of rank at most 16, are taken once, at the layer's input. The layer step is then a palindromic splitting: an exact half step of the linear damped motion (drift, friction and that quadratic), a kick by the rest of the force, and a second exact half step ([Near_Flow_Criteria.md](../../depth_ladder/Near_Flow_Criteria.md), §3.1). A pair force belongs to the rest of the force: it enters as the kick, once per layer. Two forms of the linear half step have been trained:

- the **split step**, which rotates each mode of the quadratic exactly and applies the friction apart (F3.1);
- the **exact flow**, which integrates the rotation and the friction of each mode together, in closed form (SR2 and the models built on it).

The step of Definition 2 is neither: it integrates no part of the force exactly.

**What does not depend on the step.** Propositions 7 to 10 and 16 to 18 are statements about potentials and forces, with no step in them. Propositions 1 to 6 use the step through its layered structure alone: a layer computes the force on each token from the states it receives and applies it once. The Gen 3 step has that structure. Propositions 12 to 15 are about the forces and about the equation of motion in continuous time, which the steps share.

**What does.** Proposition 11 averages the step of Definition 2 over tokens of one common mass. In the Gen 3 step the kick of a mutual pair force with a difference-only potential still adds nothing to the total momentum, but the half step after the kick carries each token's velocity through the quadratic of its own state and context, and the masses differ from token to token. The centre of the states is then not fixed by the proposition. The sizes measured for Proposition 6, the scale at which its two routes cross among them, are those of the test models and of Definition 2.

**The value of the one-way pair force depends on the step.** F3.1 and SR2 differ only in the linear half step, and each has a twin trained without the pair force ([VF0_F31_Without_Pair_Force.md](../../depth_ladder/VF0_F31_Without_Pair_Force.md), §7.2). Settled perplexity at two layers and 0.53B tokens of OpenWebText, one run per cell:

| step | with the pair force | without it | value of the pair force |
| --- | ---: | ---: | ---: |
| split step (F3.1, VF0) | 57.76 | 61.06 | 0.056 nats, 5.7% |
| exact flow (SR2, SR2-NP) | 58.32 | 58.51 | 0.003 nats, 0.3% |

Under the split step the one-way pair force earns its place; under the exact flow, the step of every current model, it is nearly idle. The two stand in for each other: the interaction is 0.052 nats, almost all of either one's value. Three more pairs, none on the split step, show no gain from the pair force either: beside 16 Poisson-mode wells it is worth −0.06% in second order and −0.6% in first order, and with tied embeddings it costs 3.2% ([Stage3f_PMX_K16_Without_Pair_Force.md](../../productization/Stage3f_PMX_K16_Without_Pair_Force.md), [Stage3d_SR2_Tied_With_Pair_Force.md](../../productization/Stage3d_SR2_Tied_With_Pair_Force.md)).

Two consequences for this report.

- **The record to be explained is the second row.** The question of part 7, whether the one-way force is worth little because it is redundant or because it is incomplete, is a question about the exact flow. Under the split step the force is not worth little.
- **Where the force is worth most, it acts as a landscape.** In the trained F3.1 a fixed potential of the token's own state, with eight fixed centres and no earlier token in it, recovers 96% of the cost of switching the pair force off, and 94% with one centre ([Probe_A_Field_Pair_Force.md](../../mean_field/Probe_A_Field_Pair_Force.md)). That is a statement about what the trained model routes through the force, not about its value in training. A fixed landscape has no sources, so it has no reaction: the 5.7% is not evidence that a read of earlier tokens pays, and it does not bear on what the reaction would add.

A result of the test models therefore carries to the Gen 3 models only through a run on their step. Whether the step of Definition 2 leaves a pair force work to do is not known in advance; the force report of §7.7 is what shows it.

### The context

The context of the test models is one uniform mean (Definition 4). The Gen 3 models read the earlier tokens through content-addressed context channels, a far stronger read. §7.10 of part 7 lists this among the limits: a gain in the test models would still have to be shown beside those channels.

### The pair potential and the read-out

**The pair potential.** The test models carry the structural potential of Definition 7 between a token and every earlier one, with one head. The Gen 3 models that have a pair force add a router that keeps 16 earlier tokens for each token, more heads and a value-transport term (§7.10 of part 7). The models of the current conservative core have no pair force.

**The read-out.** The test models read the prediction with the transpose of the embedding table: their embeddings are tied. The Gen 3 models named here have a read-out matrix of their own, except SR2-T and SR2-NP-T. In the Gen 3 models the tie changes what the pair force does. Trained with tied embeddings, SR2-T relies on its pair force about sixty times as much as SR2 does (switching the force off costs 0.790 nats against 0.014), and it still settles 3.2% above its twin trained without one ([Stage3d_SR2_Tied_With_Pair_Force.md](../../productization/Stage3d_SR2_Tied_With_Pair_Force.md)). How far a trained test model leans on its pair force may therefore owe something to the tie.

### The projection

The test models project after every step (Definition 3). So do the Gen 3 models, with one exception: SR2-NP-L8-LN0, and the two models continued from its checkpoint, were trained with the projection after the first layer's step only and one LayerNorm before the read-out. SR2-NP-L8-LN0 has eight layers and no pair force. It settles at 50.09 against 49.27 for its twin with the projection at every layer, 1.67% higher, at 0.53B tokens ([The_Plain_Arm_From_Scratch.md](../../layernorm/The_Plain_Arm_From_Scratch.md)). A trained model can thus do without the projection between layers, at a measured cost. The model has no pair force and says nothing about the reaction.

The report depends on the projection in two opposite ways.

- **Statements made without it.** Proposition 11 holds before the projection, and the projection lets a part of the pair forces through to the centre (§3.4). The statements of part 4 leave the projection out, and note that it does work of its own. At a layer that does not project, Proposition 11 holds for the whole step of Definition 2, and the projection's work drops out of the balances of part 4.
- **Statements that need it.** The reading of the dot-product kernel as a function of the distance between two states, and of attention's tied write as a pull toward the source (§3.3, §5.3), asks for states of one norm. The projection supplies them. Without it they hold as far as the norms stay equal: in SR2-NP-L8-LN0 the median norm of the states at a layer lay between 0.78 and 1.82 times $\sqrt{d}$ over training, from step 2,500 on.

The harness of the test models inherits the two switches of that model (`ln_after_step_layers` and `ln_readout` in `model_parf.py`), so a test model that projects after the first step only is a change of settings. Part 7 lists it under stage E.

---

[Report front page](README.md) · next: [Part 2. Force laws and causality](02_Force_Laws_and_Causality.md)
