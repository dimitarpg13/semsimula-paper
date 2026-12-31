# 1. The Problem and the Notation

**What this part holds.** The objects the discussion is about, each defined once: the discrete flow that a stack of layers is, the continuous flow it may or may not sample, a step with a length, the walk at a chosen step count, the penalty, and the senses of "refines". It ends with the claim under examination, cut into the statements that have to be kept apart. Back to the [index](README.md).

## 1.1 States, layers and depth time

- **The state.** A sequence of $n$ tokens has the state $x = (x_{1}, \dots, x_{n})$, with each $x_{t}$ a vector of width $d = 384$ in the models compared here. The fields below act on the whole sequence, because what happens to token $t$ depends on the tokens before it.
- **The layers.** There are $L$ of them, indexed $\ell = 0, \dots, L - 1$. Here $L = 8$.
- **Depth time.** A real variable $s$ that runs from 0 to $T$ over the stack. The ladder's convention is $T = 8$. Layer $\ell$ owns the interval from $\ell \Delta t$ to $(\ell + 1) \Delta t$, with $\Delta t = T / L$, so at eight layers $\Delta t = 1$.

## 1.2 A discrete flow

A stack of layers is a sequence of maps $\Phi_{0}, \dots, \Phi_{L-1}$ applied in turn:

$$x^{(\ell + 1)} = \Phi_{\ell}\big(x^{(\ell)}\big), \qquad x^{(L)} = \Phi_{L-1} \circ \cdots \circ \Phi_{0}\big(x^{(0)}\big).$$

This is a discrete flow, also called a discrete-time dynamical system: the state is defined at the $L + 1$ layer boundaries and nowhere between them. Every trained model in this note is one. $x^{(0)}$ comes from the embedding, and the loss $\mathcal{L}$, in nats per token, is read from $x^{(L)}$ through the output head.

## 1.3 A continuous flow

A field $f(x, s)$ assigns a rate of change to every state at every depth time. Its trajectories solve

$$\frac{dx}{ds} = f(x, s),$$

and the map that carries the state at depth time $s$ to the state at $s'$ is the flow map $\varphi_{s \to s'}$. Flow maps compose:

$$\varphi_{s' \to s''} \circ \varphi_{s \to s'} = \varphi_{s \to s''}.$$

That identity is what refinement tests. It says that going from $s$ to $s''$ in one piece or in two gives the same state. A field that does not depend on $s$ is called autonomous, and its flow maps depend only on the elapsed time.

Two relations between a discrete flow and a continuous one are used below.

- **It samples the flow** when every layer map is a flow map: $\Phi_{\ell}$ equals the flow map from $\ell \Delta t$ to $(\ell + 1) \Delta t$.
- **It discretises the flow** when every layer map is a one-step approximation of that flow map, with an error that vanishes as the step shrinks.

A finite set of states always lies on some smooth curve, so "the model is a flow" has no content until the field is named and the distance is measured.

## 1.4 A step with a length

To walk a stack at a different step count, each layer must come as a family of maps $\Psi_{\ell, \tau}$, one for every step length $\tau$, with two properties:

- **at the trained length it is the layer:** $\Psi_{\ell, \Delta t} = \Phi_{\ell}$;
- **it is consistent with a field:** for small $\tau$,

$$\Psi_{\ell, \tau}(x) = x + \tau f_{\ell}(x) + O(\tau^{2}).$$

The field of the stack is then $f(x, s) = f_{\ell}(x)$ for $s$ in layer $\ell$'s interval: constant in depth time inside a layer, with a jump at each layer boundary.

Training fixes one member of each family, the one at $\tau = \Delta t$. The rest of the family is extra structure. For the conservative model it is part of the definition, since the layer is an integrator step and the step length is one of its arguments (part 3). For a transformer it has to be chosen (part 2). Two families that agree at $\tau = \Delta t$ can disagree at every other length, so a statement about the refinement of a transformer is always a statement about a transformer together with a chosen family.

## 1.5 The walk at $N$ steps

The walk at $N$ steps covers the same depth time $T$ in $N$ steps of length $\tau = T / N$:

$$W_{N} = \Psi_{\ell(N-1), \tau} \circ \cdots \circ \Psi_{\ell(1), \tau} \circ \Psi_{\ell(0), \tau}, \qquad \ell(j) = \min\Big( \Big\lfloor \frac{j L}{N} \Big\rfloor, L - 1 \Big).$$

Step $j$ starts at depth time $j \tau$ and uses the weights of the layer whose interval that start lies in. This is the **hold rule**: a step holds the layer it started in for its whole length. $W_{L}$ is the trained model, exactly.

![From the rule: the layer whose weights each step uses, at 8, 10, 12, 16, 20 and 24 steps over eight layers; hatched where a step runs into the next layer's interval with its own layer's weights](../../figures/whole_stack_refinement/wsr_hold_rule.png)

- **When $N$ is a multiple of $L$,** every layer takes $k = N / L$ steps of length $\Delta t / k$ and acts for exactly its own interval. The walk is then a finer integration of the same field. 16 and 24 are such counts.
- **When it is not,** some steps straddle a layer boundary and the layers act for unequal times. At 12 steps the even layers act for $4/3$ and the odd layers for $2/3$. The walk then reshares depth time between layers as well as cutting it finer.

Both families in this note are walked by this rule, and the conservative arms are trained with it.

## 1.6 The penalty

The penalty at $N$ steps is the loss of the walk at $N$ less the loss of the trained walk:

$$Q_{N} = \mathcal{L}(W_{N}) - \mathcal{L}(W_{L}),$$

in nats per token, which is the logarithm of the ratio of the two perplexities. It is read on fixed validation tokens. Every measured penalty in this note is on the same set: 12 batches of 4 sequences of 512 OpenWebText validation tokens, 24,576 tokens, the batches of the notebook's [Gate 3](../../Refinement_Experiments_and_Variable_Step_Training.md#n-gates).

## 1.7 What "refines" means

The word is used in three senses, and they answer different questions ([Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md), §1).

- **Invariant.** The penalty stays within a stated tolerance over a stated set of step counts. This is the sense of "refines" when the word is used alone.
- **Convergent.** The walks approach a limit as the count grows. The limit need not be the trained walk: a model can sit a fixed distance from the limit of its own finer walks.
- **Gaining.** The finer walk predicts better than the trained one. Invariance does not ask for this.

There are also two things that can be refined, and they have different limits (part 3, §3.5).

- **The whole stack.** The walk of §1.5, in which every step recomputes everything a layer computes. Its penalty is $Q_{N}$.
- **Each layer on its own flow.** Each layer's interval is cut into $k$ substeps, and whatever the layer computes once at its input is held for the whole interval. The penalty of the stack walked this way is written $P_{k}$ ([Near_Flow_Criteria.md](../Near_Flow_Criteria.md), §3.3).

For a transformer block read as in part 2, nothing is computed once per layer, so the two coincide. For the conservative model they do not.

## 1.8 The claim, cut into five statements

The claim examined is that whole-stack refinement is a benefit of the conservative design that a transformer cannot have. It contains five statements of different standing.

| | statement | standing |
| --- | --- | --- |
| S1 | A standard transformer has no step length, so the question cannot be put to it without choosing one. | holds by construction |
| S2 | With the step length of part 2, a transformer trained at eight layers does not refine. A conservative core trained at eight steps does not either, though its penalties are smaller: three to eight times at 0.53B tokens, 1.5 to four times at 2.13B. | measured |
| S3 | A conservative core trained at step counts drawn from 8, 12 and 16 refines inside those counts and a little beyond them, at a small cost at eight. | measured, on one branch of one run |
| S4 | A transformer trained the same way would not refine, or would pay much more for it. | open: no such model has been trained and read |
| S5 | What makes the conservative core refine is that its force is the gradient of a potential, and not the rest of its design. | open: no measurement separates the two |

S1 to S3 are the ground the narrower claim of part 7 stands on. The claim examined needs S4 and S5 as well. Parts 2 to 5 work out what the mathematics says about each, and part 6 what earlier work says about S4.
