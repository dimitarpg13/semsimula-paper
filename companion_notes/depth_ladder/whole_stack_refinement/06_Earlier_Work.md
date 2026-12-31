# 6. Earlier Work

**What this part holds.** The papers read for this note, what each establishes about the question, and how far each was read. The wider literature on transformers as dynamical systems is in [Transformers_as_Dynamical_Systems.md](../../transformer/Transformers_as_Dynamical_Systems.md) and is not repeated. Back to the [index](README.md).

**How the reading was done.** Six papers were read on 2026-12-31 from their arXiv pages, and three searches were made for work that trains a language transformer at several step counts. The extent of each reading is stated with the paper. Theorem and table numbers are given as they were read and have not been checked against a second source. This is a targeted reading, not a survey.

## 6.1 The transformer block as a step of a flow

**Lu, Li, He, Sun, Dong, Qin, Wang and Liu, *Understanding and Improving Transformer From a Multi-Particle Dynamic System Point of View*, 2019, [arXiv:1906.02762](https://arxiv.org/abs/1906.02762).**

- **What it does.** It reads the tokens as particles: attention is the interaction between them, the feed-forward branch acts on each alone, and a block is one step of the Lie–Trotter splitting of the two with explicit Euler steps (their Claim 1). It then replaces that scheme by the Strang–Marchuk splitting, a half feed-forward step on each side of the attention step, which is the "Macaron" layer.
- **What it establishes.** The local error of the Lie–Trotter scheme is of second order in the step and that of the Strang–Marchuk scheme of third order (their Theorem 1). The Macaron layer improves on the standard block in their experiments.
- **What it does not do.** It never changes the step length or the step count of a trained model.
- **Use here.** It is the source of the family of [part 2](02_The_Transformer_as_a_Discrete_Flow.md), §2.2, and of the second-order transformer step named in [part 5](05_What_Conservativity_Could_Add.md), §5.4.

## 6.2 When a residual network is the discretisation of a flow

**Sander, Ablin and Peyré, *Do Residual Neural Networks discretize Neural Ordinary Differential Equations?*, NeurIPS 2022, [arXiv:2205.14612](https://arxiv.org/abs/2205.14612).**

- **What it does.** It studies the recursion in which each of $N$ layers adds its residual function divided by $N$, and asks how far the result is from the equation whose field interpolates the residual functions in depth.
- **What it establishes.** The distance is at most a constant times $1/N$, and the constant is the size of the field's rate of change in depth plus its change along itself (their Proposition 1). The bound is tight, and it does not go to zero unless the residual functions vary smoothly with depth. For linear residual functions, smoothness in depth is preserved by gradient-flow training.
- **What it does not do.** It gives no guarantee for a trained nonlinear network, and it does not treat transformers.
- **Use here.** It names the two terms of [part 2](02_The_Transformer_as_a_Discrete_Flow.md), §2.8, and the condition that training at 12 steps presses toward ([part 4](04_Training_at_Several_Step_Counts.md), §4.2).

**Ott, Katiyar, Hennig and Tiemann, *ResNet After All? Neural ODEs and Their Numerical Solution*, 2020, [arXiv:2007.15386](https://arxiv.org/abs/2007.15386)** (listed as ICLR 2021 in a search result; the page read does not name the venue).

- **What it does.** It trains a single block of convolutions as a flow with a fixed-step solver on image tasks and on a two-spheres task, and then tests the trained weights with smaller and larger steps and with other solvers.
- **What it establishes.** A model trained at a large step loses accuracy when it is tested with a more accurate solver: it had learned to use the solver's error. Below a critical step size the result no longer depends on the solver. The reason given is that the trajectories of a flow cannot cross, while those of a coarse scheme can. The paper proposes an algorithm that adapts one step size during training by testing against a finer solver.
- **What it does not do.** It does not train at several step sizes at once, and it has no transformer.
- **Use here.** It is the clearest earlier statement of [part 2](02_The_Transformer_as_a_Discrete_Flow.md), §2.6 and §2.7: a network trained at one coarse step is a map, and the test is to change the step.

**Queiruga, Erichson, Taylor and Mahoney, *Continuous-in-Depth Neural Networks*, 2020, [arXiv:2008.02389](https://arxiv.org/abs/2008.02389).** Read in part.

- **What it does.** It builds residual networks for images whose weights are piecewise constant functions of depth and whose blocks are steps of a chosen integrator, so that a trained model can be evaluated at another depth or with another integrator without changing its weights. It calls this property manifestation invariance.
- **What it establishes.** Models trained with the explicit Euler step are not invariant; the paper says of the Euler-trained model that it is not meaningfully a continuous model. Models trained with a midpoint or a fourth-order Runge–Kutta step keep their accuracy at other depths.
- **What it does not do.** It does not draw the step count at random during training, and it has no transformer.
- **Use here.** It is evidence that the order of the step decides whether a trained network can be refined, which is layer (B) of [part 5](05_What_Conservativity_Could_Add.md), §5.1, and it is evidence from a family with no potential.

## 6.3 Transformers with a continuous depth

**Tong et al., *Neural ODE Transformers: Analyzing Internal Dynamics and Adaptive Fine-tuning*, ICLR 2025, [arXiv:2503.01329](https://arxiv.org/abs/2503.01329).** Main text read.

- **What it does.** It makes the weights of a transformer functions of a continuous layer index, generated by a small network, and trains language models in which a block is a step of that flow.
- **What it establishes.** On OpenWebText its models and standard baselines of the same size are within five per cent of each other in perplexity, and on WikiText-103 its small model reads 22.84. A variant with the same weights at every depth is much worse on WikiText-103, 36.27 against 22.87 for the standard small model. After pretraining at a fixed 18 steps, the model can be moved to 9, 12, 18 or 24 steps and fine-tuned there.
- **What it does not do.** The main text reports no evaluation at another step count without fine-tuning, and makes no claim of refinement.
- **Use here.** It shows that a language transformer with a step length exists and competes, and that weights shared across depth cost a transformer perplexity. It leaves S4 of [part 1](01_The_Problem_and_the_Notation.md), §1.8, open.

**Jeddi, Ciccone and Taati, *LoopFormer*, 2026, [arXiv:2602.11451](https://arxiv.org/abs/2602.11451).** Read from the arXiv page and a search summary.

- **What it does.** It trains a looped transformer, one set of weights applied repeatedly, with the step size given to the model as an input, on trajectories of varying length, with a loss that asks shorter trajectories to agree with longer ones.
- **What it establishes.** Without fine-tuning the model runs at fewer loops than its trained maximum at a graded cost: OpenWebText perplexities of 21.98, 24.21 and 32.46 at the full, half and quarter loop counts.
- **What it does not do.** It is not evaluated beyond its trained maximum, and its layers share weights.
- **Use here.** It is the nearest work found to a transformer trained at several step counts. It reads the coarse side, as the depth knob does ([The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md)), and not the fine side.

**Also found, read from abstracts or search results only.** Jemley, *Continuous-Depth Transformers with Learned Control Dynamics*, 2026, [arXiv:2601.10007](https://arxiv.org/abs/2601.10007): a small model trained with four explicit steps, whose output changes little when the solver is swapped. Koubbi, Geshkovski and Rigollet, *Homogenized Transformers*, 2026, [arXiv:2604.01978](https://arxiv.org/abs/2604.01978): theory of the limit of many layers with small steps. Neither reports a language transformer trained at several step counts and read at more steps.

## 6.4 Energies behind attention

**Geshkovski, Letrouit, Polyanskiy and Rigollet, *A mathematical perspective on Transformers*, Bull. Amer. Math. Soc. 62 (2025), [arXiv:2312.10794](https://arxiv.org/abs/2312.10794).** It studies attention alone, with tokens on a sphere and LayerNorm as the projection onto it. For a surrogate of the dynamics it finds an interaction energy whose gradient flow the tokens follow, and it shows that the attention dynamics themselves are not a gradient flow in general. Its results are about long times, where tokens cluster. It bears on layer (C) of [part 5](05_What_Conservativity_Could_Add.md): outside special choices of the weights a transformer's field has no known potential, so the readings of §5.2 are not available to it. The details are in [Transformers_as_Dynamical_Systems.md](../../transformer/Transformers_as_Dynamical_Systems.md), §3 and §4.

## 6.5 Background, identified and not read for this note

- **Flows as networks.** Chen et al., *Neural Ordinary Differential Equations*, NeurIPS 2018, [arXiv:1806.07366](https://arxiv.org/abs/1806.07366); Haber and Ruthotto, *Stable Architectures for Deep Neural Networks*, Inverse Problems 34, [arXiv:1705.03341](https://arxiv.org/abs/1705.03341).
- **Weights shared across depth.** Dehghani et al., *Universal Transformers*, ICLR 2019, [arXiv:1807.03819](https://arxiv.org/abs/1807.03819); Bai, Kolter and Koltun, *Deep Equilibrium Models*, NeurIPS 2019, [arXiv:1909.01377](https://arxiv.org/abs/1909.01377).
- **A higher-order transformer block.** Li et al., *ODE Transformer*, ACL 2022, [arXiv:2203.09176](https://arxiv.org/abs/2203.09176).
- **Fewer layers at inference.** Huang et al., *Deep Networks with Stochastic Depth*, 2016, [arXiv:1603.09382](https://arxiv.org/abs/1603.09382); Fan, Grave and Joulin, *Reducing Transformer Depth on Demand with Structured Dropout* (LayerDrop), ICLR 2020, [arXiv:1909.11556](https://arxiv.org/abs/1909.11556).
- **The modified potential of a gradient step.** Barrett and Dherin, *Implicit Gradient Regularization*, ICLR 2021, [arXiv:2009.11162](https://arxiv.org/abs/2009.11162), apply the identity of [part 5](05_What_Conservativity_Could_Add.md), §5.2, to gradient descent on a training loss. The form used here is derived and checked in this note.
- **Splittings and their modified equations.** Hairer, Lubich and Wanner, *Geometric Numerical Integration*, Springer; cited through [Near_Flow_Criteria.md](../Near_Flow_Criteria.md), §4.1.

## 6.6 What the reading comes to

| question | what earlier work shows |
| --- | --- |
| Is a network trained at one coarse step a flow? | No in general: it learns to use the step's error (Ott et al.; Queiruga et al.; Sander et al. for the bound). |
| What makes a residual network keep its accuracy at other step counts? | A higher-order step in training, or a step below a critical size (Queiruga et al.; Ott et al.). These networks have no potential. |
| Can a language transformer have a step length and compete? | Yes (Tong et al.). |
| Can a transformer be trained to run at fewer steps than its maximum? | Yes, with shared weights and a consistency loss (LoopFormer); also by dropping layers (LayerDrop). |
| Has a language transformer with separate layers been trained at several step counts and read at more steps than it trained at, without fine-tuning? | Not found. |

Two points bear on the claim. First, refinement in image networks has been reached without a potential, by the order of the step, which is on the side of layer (B) and against reading the conservative result as an effect of (C). Second, the experiment that S4 needs has not been reported for a language transformer, in either direction.
