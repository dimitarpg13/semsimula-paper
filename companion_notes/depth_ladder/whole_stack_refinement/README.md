# Whole-Stack Refinement: the Transformer as a Discrete Flow, the Conservative Core as a Continuous One

**Status (2026-12-31).** An analysis, with the discussion behind it recorded as a technical account. No model was trained for it. Every measured number comes from an earlier note, named where it is used. Every expansion in parts 2 to 5 is checked numerically on toy fields by the figure script (the list is at the end of this file). The transformer trained at several step counts, the one measurement the question most needs, is designed and not run ([Variable_Step_Transformer_Contrast.md](../Variable_Step_Transformer_Contrast.md)).

## The question

The eight-layer conservative core, trained at step counts drawn from 8, 12 and 16, can be walked at more and smaller steps over the same depth time at almost no loss ([The_Variable_Step_Branch_Probe.md](../The_Variable_Step_Branch_Probe.md)). The arm [SR2-NP-L8-2B-VS](../SR2_NP_L8_2B_VS.md) trains that way from the first step. The statement examined here is the strong reading of such a result:

> Whole-stack refinement is a benefit of the conservative design, and one that a transformer cannot have.

The note asks what in that statement holds by construction, what is measured, what the mathematics supports, and what is open.

## The answer in brief

- **By construction, a standard transformer has no step length.** Its layers are distinct maps and nothing in its definition says what half a layer is. A step length can be read into it, in the way the literature does: each block as two explicit steps of a flow, attention then feed-forward ([part 2](02_The_Transformer_as_a_Discrete_Flow.md)).
- **Trained at one step count, neither family refines over the whole stack.** With that reading, the matched transformer FF14 pays 2.12, 2.73 and 4.37 nats at 12, 16 and 24 steps. The conservative core SR2-NP-L8, on the same tokens, pays 0.28, 0.65 and 1.47. At 2.13B tokens the pair pays 1.73, 3.12 and 3.97 against 0.44, 0.97 and 2.60. The transformer's readings were taken on 2026-12-01 and 2026-12-31 ([Depth_Smoothness_GPT2_vs_Conservative.md](../../transformer/Depth_Smoothness_GPT2_vs_Conservative.md)).
- **Layer by layer the two families differ in kind, at 0.53B tokens.** The conservative core's layers, each integrated finely with its field held, make a language model 0.20 nats from the trained one. The transformer's blocks, each integrated finely, make none: 5.03 nats and still rising. At 2.13B tokens the conservative core's own distance grows to 1.4 nats, nearly all of it in layer 0, and the transformer's stands at 4.56 ([part 3](03_The_Conservative_Core_as_a_Continuous_Flow.md)).
- **Trained at several step counts, the conservative core refines.** After 9,500 such steps the branch probe reads −0.03, −0.01 and 0.09 nats at 12, 16 and 24 steps, for 0.025 nats at eight ([part 4](04_Training_at_Several_Step_Counts.md)).
- **No transformer has been trained that way and read.** So "cannot have" is not established. Earlier work shows residual networks that keep their accuracy at other step counts when trained with a higher-order scheme or at small steps, and a looped transformer that runs at fewer loops than it was trained at. No work was found that trains a language transformer at several step counts and reads it at more steps than it was trained at ([part 6](06_Earlier_Work.md)).
- **The mathematics names what refinement tests.** One residual step and $k$ smaller steps of the same field differ, at leading order, by a fixed vector built from the field's derivative along itself, scaled by $1 - 1/k$. Training at one step count leaves that vector free. A map fitted at one step can also do what no flow can, such as turn a state around ([part 2](02_The_Transformer_as_a_Discrete_Flow.md)).
- **The conservative step differs from the transformer's in three separable ways.** (A) It is defined as one step of an equation of motion, with an explicit step length and one landscape shared by the layers. (B) It is a symmetric splitting, second order, whose stiff linear part is integrated exactly. (C) Its force is the gradient of a scalar potential. Only (C) is conservativity. The measured margin over the transformer belongs to the three together, and no measurement isolates (C) ([part 5](05_What_Conservativity_Could_Add.md)).
- **What the potential provably adds** is a symmetric curvature, hence real modes with a closed-form solution that is stable at any step length; an energy that falls along each layer's flow, with an exact balance for the work the moving context does; and a coarse step that is, to the next order, the fine flow of another potential. These make refinement checkable and readable. They do not make a model refine: the conservative core trained at one step count does not.
- **The claim that the evidence supports today** is narrower than the one examined, and [part 7](07_The_Claim_and_the_Tests.md) states it, with the tests that would widen or narrow it.

## What is measured, in one figure

![Measured: the loss at 12, 16 and 24 steps less the loss at 8, for the transformer FF14 and for SR2-NP-L8 at 0.53B tokens, the SR2-NP-L8-2B trunk at step 84,500, and its branch probe trained at 8, 12 and 16 steps](../../figures/whole_stack_refinement/wsr_measured.png)

The four models are read on the same 24,576 validation tokens. Three were trained at one step count. The fourth, the branch probe, is the trunk trained for a further 9,500 steps at 8, 12 and 16. The empty place in the figure is a transformer trained at several step counts.

## The argument at a glance

```mermaid
flowchart TD
    Claim["Claim under examination<br>whole stack refinement is a benefit of conservativity<br>that a transformer cannot have"]
    S1["By construction<br>a standard transformer has no step length"]
    S2["Measured<br>trained at one step count, neither family refines"]
    S3["Measured<br>the conservative core trained at several counts refines"]
    S4["Open<br>a transformer trained at several counts"]
    S5["Open<br>which part of the conservative design carries it"]
    Narrow["Supported today<br>the conservative core can be trained to refine<br>at a measured cost"]
    Strong["Needed for the claim<br>the transformer fails where the core passes<br>and the potential is the cause"]

    Claim --> S1
    Claim --> S2
    Claim --> S3
    Claim --> S4
    Claim --> S5
    S2 --> Narrow
    S3 --> Narrow
    S4 --> Strong
    S5 --> Strong
```

## Contents

| part | what it holds |
| --- | --- |
| [1. The problem and the notation](01_The_Problem_and_the_Notation.md) | discrete and continuous flows; a step with a length; the walk at a chosen step count and the rule that assigns layers to steps; the penalty; the senses of "refines"; the claim cut into five statements |
| [2. The transformer as a discrete flow](02_The_Transformer_as_a_Discrete_Flow.md) | the block as two explicit steps; its defect against the flow; one step against several; when the expansion orders the terms; what a map can do and a flow cannot; what training at one count fixes; the change of the field from layer to layer; the measurements |
| [3. The conservative core as a continuous flow](03_The_Conservative_Core_as_a_Continuous_Flow.md) | the model as an equation of motion; the trained step as a composition of exact flows; the exact linear part; the order; the energy and its balance; two refinements with two limits; the projection; the measurements |
| [4. Training at several step counts](04_Training_at_Several_Step_Counts.md) | the objective; what each drawn count asks of the fields; why agreement at the drawn counts is not yet a flow; two ways a penalty can vanish; what the transformer would have to change; the measurements |
| [5. What conservativity could add](05_What_Conservativity_Could_Add.md) | the three layers of structure; what a potential gives, with the derivations; what it does not give; where its value would show |
| [6. Earlier work](06_Earlier_Work.md) | the papers read for this note, what each establishes and how far each was read |
| [7. The claim and the tests](07_The_Claim_and_the_Tests.md) | the claim as it can be stated today; the tests and what each outcome would mean; limits |

**Reading order.** Part 1 for the notation, then parts 2 and 3 side by side, then 4 and 5. Part 7 can be read straight after this file by a reader who wants only the conclusion.

## How this note relates to the earlier ones

It does not repeat them. The measurements are theirs:

- the transformer and the conservative core read the same way at eight layers: [Depth_Smoothness_GPT2_vs_Conservative.md](../../transformer/Depth_Smoothness_GPT2_vs_Conservative.md);
- the two kinds of refinement and what each is for: [Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md);
- why a conservative layer lies near its flow, and how layer defects add up over the stack: [Near_Flow_Criteria.md](../Near_Flow_Criteria.md);
- the gates and variable-step training: [Refinement_Experiments_and_Variable_Step_Training.md](../../Refinement_Experiments_and_Variable_Step_Training.md);
- the step count as a knob, and the decision not to claim it as an advantage of the design: [The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md), §5.5, with its theory in [depth_knob_theory/](../depth_knob_theory/README.md);
- the literature on transformers as dynamical systems: [Transformers_as_Dynamical_Systems.md](../../transformer/Transformers_as_Dynamical_Systems.md).

What this note adds is the two families written in one notation, the expansions that say what a change of step count tests in each, the separation of the conservative design into three layers of structure, and the reading of the papers that bear on the claim.

## Files and checks

- **Figures and checks:** `companion_notes/figures/_make_whole_stack_refinement_figs.py` writes the five figures into `companion_notes/figures/whole_stack_refinement/`. Each figure's title says whether it is measured, closed form, taken from the rule, or computed on a toy. Before drawing, the script verifies each expansion the note states and stops if one fails:

| check | what it verifies | where it is used |
| --- | --- | --- |
| 1 | the block's defect against the flow of its field, to third order | part 2, §2.3 |
| 2, 2b | several steps against one, for the block and for a plain explicit step | part 2, §2.4 |
| 3 | the second-order term is linear in one over the number of steps, the third-order term quadratic | part 4, §4.3 |
| 4, 4b | one explicit step down a potential is the flow of a modified potential to third order; a field that is not a gradient has a modified field that is not one | part 5, §5.2 |
| 5 | without a remainder force the conservative step equals the flow at any step length | part 3, §3.3 |
| 6, 6b | second order with the context held, first order with the context read again; the leading defect of holding the context | part 3, §3.5 |
| 7, 7b | the energy balance of a particle in a moving context; the energy never rises with the context held | part 3, §3.4 |
| 8 | the depth time each layer's weights act for, at six step counts | part 1, §1.5 |
| 9, 9b | at 12 steps the walk differs from the walk at 8 by a third of the difference of successive fields, at first order; at 16 it does not | part 2, §2.8 |
| 10 | the factors of the linear field | part 2, §2.6 |

- **Measured data:** `notebooks/conservative_arch/scaleup/results/depth_smoothness/` (`depth_smoothness_ff14.json` and `depth_smoothness_ff14_2b.json` for the transformer, `sr2np_l8/` for SR2-NP-L8); the trunk's and the probe's readings are printed in [The_Variable_Step_Branch_Probe.md](../The_Variable_Step_Branch_Probe.md), §4.
