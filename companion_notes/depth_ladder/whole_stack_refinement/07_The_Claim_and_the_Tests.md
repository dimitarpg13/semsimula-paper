# 7. The Claim and the Tests

**What this part holds.** The claim as the evidence supports it today, what it cannot yet say, the tests that would widen or narrow it, how their outcomes would be read, and the limits of this note. Back to the [index](README.md).

## 7.1 The claim as it can be stated today

Three sentences, each resting on a measurement.

1. **The conservative core can be trained to refine over the whole stack.** Trained at step counts drawn from 8, 12 and 16, it is invariant to the step count inside that range and close to it one count beyond, for 0.02 to 0.03 nats at the evaluated count ([part 4](04_Training_at_Several_Step_Counts.md), §4.6).
2. **Trained at one step count, it is already much nearer to a flow than the matched transformer.** At equal depth, width and tokens its whole-stack penalties at 12, 16 and 24 steps are three to eight times smaller at 0.53B tokens and 1.5 to four times smaller at 2.13B. The stack of its layers' flows lies 0.20 nats from the trained model at 0.53B and 1.42 nats at 2.13B, where the transformer's lies 5.03 and 4.56 nats away ([part 2](02_The_Transformer_as_a_Discrete_Flow.md), §2.9; [part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.7).
3. **Its step length, its exactly integrated stiff part, its energy and its landscape are in the model by construction.** A transformer has to be given a step length, and has no energy to check a finer walk against ([part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.3 and §3.4; [part 5](05_What_Conservativity_Could_Add.md), §5.2).

The first sentence is a property reached by training, at a measured cost. It is weaker than "the model is a flow by itself" and it is a statement that survives more training, which the fixed-step model's nearness to its flows did not ([part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md), §3.7).

## 7.2 What it cannot say yet

- **"A transformer cannot."** No transformer has been trained at several step counts and read at more steps. The expansions of [part 2](02_The_Transformer_as_a_Discrete_Flow.md) say what it would need and rule nothing out, and image networks without a potential have been made to keep their accuracy across step counts ([part 6](06_Earlier_Work.md), §6.6).
- **"Because it is conservative."** The margin over the transformer rests on the equation-of-motion design and on the order of the step ([part 5](05_What_Conservativity_Could_Add.md), §5.1). No reading isolates the potential.
- **"From the first step, at 2.13B tokens."** The measured result is a branch of 9,500 steps. The whole run is the arm [SR2-NP-L8-2B-VS](../SR2_NP_L8_2B_VS.md).
- **"A flow."** Invariance of the loss at the drawn counts is less than a flow ([part 4](04_Training_at_Several_Step_Counts.md), §4.3 and §4.4). The penalties at 24 and 32 steps were still falling when the probe stopped, and the states were not shown to agree.

## 7.3 The tests

| test | standing | what it decides |
| --- | --- | --- |
| the transformer as trained, walked at 12 to 64 steps | measured: 2.12, 2.73 and 4.37 nats at 12, 16 and 24 steps at 0.53B tokens (2026-12-01); 1.73, 3.12 and 3.97 at 2.13B (2026-12-31) | S2 of part 1, for the transformer |
| [SR2-NP-L8-2B-VS](../../../EXPERIMENTS.md#sr2-np-l8-2b-vs): the conservative core trained at 8, 12 and 16 steps from the first step, 2.13B tokens | running since 2026-12-31; calls VD1 to VD7 confirmed | S3 for a whole run, and its cost at eight steps |
| [FF14-VS](../../../EXPERIMENTS.md#ff14-vs): the matched transformer trained the same way, 0.53B tokens | running since 2027-01-01; calls TV1 to TV4 confirmed | S4, at 0.53B tokens |
| [FF14-2B-VS](../../../EXPERIMENTS.md#ff14-2b-vs): the same at 2.13B tokens | set up; its calls follow FF14-VS | S4, on the tokens of the conservative arm |
| the state readings on both models trained at several counts: each step's distance from its flow, the order of convergence, the turning of the path, the change of the layer map | the tools exist for both families | which of the two routes of part 4, §4.4, each model took |
| the energy residual against the per-token penalty | not built | whether the potential works as a diagnostic, part 5, §5.4 |
| a twin of the conservative core whose force is not a gradient | not built, not scheduled | S5 |
| a transformer with a symmetric second-order step, trained at several counts | not scheduled | how much the order of the step explains, on the transformer's side |

The first row was listed in the design of the transformer arm as a call, TV0, before the earlier measurement was found. It is a known result and is not scored as a call.

## 7.4 Reading the outcomes of the transformer arm

```mermaid
flowchart TD
    T2["Test 1<br>the transformer trained at 8, 12 and 16 steps<br>read at 12 and 16"]
    T3["Test 2<br>read at 24 steps, a count it never trained at"]
    T1["Test 3<br>its cost at eight steps"]
    R0["It does not learn even the counts it trains at<br>the strongest support for the claim"]
    R1["Three fitted maps and no flow behind them<br>the conservative core extrapolates where it does not"]
    R2["A flow at a price in perplexity<br>that the conservative core does not pay"]
    R3["Refinement of the loss belongs to the training scheme<br>what the core adds must be shown on the states and the energy"]

    T2 -->|fails| R0
    T2 -->|passes| T3
    T3 -->|fails| R1
    T3 -->|passes| T1
    T1 -->|large| R2
    T1 -->|small| R3
```

The bars are those of the calls: at most 0.05 nats at 12 and 16 steps, at most 0.20 nats at 24, and a cost within 0.03 nats at eight ([Variable_Step_Transformer_Contrast.md](../Variable_Step_Transformer_Contrast.md), §7). Taking the three calls as independent, which they are not quite, the probabilities given before the run put 0.20 on the first box, 0.44 on the second, 0.22 on the third and 0.14 on the last. The expectation on record is therefore that the transformer learns its drawn counts and does not extrapolate, and the outcome that would leave the conservative result least special is given one chance in seven.

Whatever box the transformer lands in, the state readings of §7.3 are taken on both models. They are what can separate a model that became a flow from a model whose read-out learned to ignore its defects.

## 7.5 Limits of this note

- **One seed** for every model named.
- **The whole-run arms do not share starting weights with their references.** Both notebooks build the model before they seed the random generator, so every run starts from its own random weights. The branch probe's cost of 0.025 nats at eight steps is a paired reading, since the probe continues the trunk's own checkpoint. The costs of SR2-NP-L8-2B-VS and FF14-VS at eight steps will include the spread between two starts, which has not been measured for either family.
- **The transformer's refinement depends on the family chosen for it** ([part 1](01_The_Problem_and_the_Notation.md), §1.4). The family used scales both branches of a block. A different reading of the block could behave differently, and one other, the interpolation of successive blocks, was measured and is worse.
- **Penalties are in nats on 24,576 tokens.** Differences of a few thousandths of a nat are inside what one set of batches resolves only when the two models are read on the same batches, as here.
- **The expansions are outside their range at the trained step,** for both families. They say what each test is a test of. They do not predict sizes.
- **The reading of earlier work was targeted,** six papers and three searches. A paper that reports the missing experiment may exist.
- **The analysis of the conservative step is at the level of the equations of part 3.** It treats the projection by its measured effect and not by a derivation.
