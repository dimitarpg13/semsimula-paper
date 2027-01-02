# Part 7. Experimental Programme

[Report front page](README.md) · previous: [Part 6. Modelling options](06_Modelling_Options.md)

**Status 2026-12-31.** Nothing in this part has been run. The harness for stage A is built and checked. The arm names of stage A are confirmed; its calls are proposed and not confirmed. Stages B and C are proposals: arms, names and calls. No run starts before the author has confirmed the calls of its stage.

## 7.1 The questions

| | question | decided by |
| --- | --- | --- |
| Q1 | Does the reaction make the pair force a useful read for prediction? | PR-MU against PR-OW; PR-MU-D against PR-OW-D |
| Q2 | If letting later tokens act on earlier ones helps, is it the revision or the reaction? | PR-TS against PR-OW and against PR-MU |
| Q3 | What does the exact third law cost a model that must also predict? | PR-MU-D against PR-MU |
| Q4 | Is it the kernel, and not the law, that makes a pair force useful? Does a reaction or a two-sided read add to an attention-shaped kernel? | the three arms with the attention-shaped kernel |
| Q5 | What do the trained forces look like at the level of structures? | the analyses of §6.6, descriptive |

Q1 is the question the test was built for. Under the exact flow, the step of the current models, the one-way pair force is worth 0.3% or less in training; under the split step it is worth 5.7%, and there it acts as a landscape in the token's own state (§1.7 of part 1). The record under the exact flow admits two readings: the force is worth little because it is *redundant* beside the content-addressed channels, or because it is *incomplete*, half of a force ([01_The_Mutual_Pair_Force_Test.md](../01_The_Mutual_Pair_Force_Test.md), §1). Q3 and Q5 do not depend on prediction: they bear on the use of the symmetric force for simulation (§4.6).

## 7.2 The stages

| stage | content | arms | status | estimated wall time |
| --- | --- | --- | --- | --- |
| 0 | checks of the harness and of the report's identities | none | done: 37 lines of `checks.py`, 26 CHECK lines of the figure script | done |
| A1 | Dyck-2 at short length | PR-NP, PR-OW, PR-MU, PR-OW-D, PR-MU-D | built; not started | about 8 hours |
| A2 | TinyStories at 32 tokens | the same five | built; not started | about 7 hours |
| B | the two-sided law | PR-TS, on both tasks | proposed; a small change to the harness | about 2 hours more per task |
| C | the attention-shaped kernel under three laws | PR-OW-X, PR-TS-X, PR-MU-X, on both tasks | proposed; a new kernel and its checks | about 5 hours per task |
| D | analyses of the trained models | none of their own | proposed; one script to write | minutes to an hour each |
| E | truncations of the mutual law; a stronger context; a longer context; the projection after the first step only | to be defined | conditional on A to C | not estimated |

The times are estimates from measured step times on one CPU thread, six jobs side by side at low priority: about 0.5 s a step for PR-NP, 1.3 to 1.6 s for the one-way arms and 2.4 to 2.7 s for the mutual arms. The arms of stages B and C have not been timed.

Each task is written up before the next starts.

## 7.3 Stage A: the first test

The design is set out in full in [01_The_Mutual_Pair_Force_Test.md](../01_The_Mutual_Pair_Force_Test.md), §4 to §8. In brief:

- **Arms.** The five built arms of §6.5. Width 64; eight layers on Dyck (102,557 parameters) and four on TinyStories (3,318,617, of which 3,216,448 are the embedding table). The two difference-only arms train 128 fewer: 102,429 and 3,318,489.
- **Dyck-2.** Strings of 8 to 30 brackets over two bracket pairs, depth up to 12. The measure is the top accuracy at memory positions of a deep test set: at a closing bracket that leaves the stack non-empty, the closing bracket the model prefers is the one that closes the top of the stack. The deep test has 18,738 such positions, and a predictor that sees only how many brackets of each kind came before reaches 0.774.
- **TinyStories.** Windows of 32 tokens. The measure is the mean cross-entropy on 2,048 fixed validation windows.
- **Training.** 4,000 steps of AdamW; a step is 64 sequences with 4 sampled target positions each, the same in every arm of a seed. The learning rate of each arm is picked on seed 0 from a grid of three.
- **Seeds.** Three, with the same starting weights in every arm of a seed.

**Calls of stage A.** Proposed on 2026-12-31, before any scored run; they await the author's confirmation. Dyck calls read the top accuracy at memory positions of the deep test; TinyStories calls read the validation loss in nats. Both are means over three seeds.

| call | statement | probability |
| --- | --- | --- |
| PR1 | on Dyck, the one-way pair force helps: PR-OW is at least 0.02 above PR-NP | 50% |
| PR2 | on Dyck, the reaction helps: PR-MU is at least 0.02 above PR-OW | 35% |
| PR3 | on Dyck, the reaction helps with the third law exact: PR-MU-D is at least 0.02 above PR-OW-D | 30% |
| PR4 | on TinyStories, the reaction helps: PR-MU is at least 0.02 nats below PR-OW | 25% |
| PR5 | on TinyStories, the reaction does no harm: PR-MU is at most 0.02 nats above PR-OW | 80% |
| PR6 | on TinyStories, the pair force matters once it is mutual: the gain of PR-MU over PR-NP is at least 0.04 nats and at least twice the gain of PR-OW over PR-NP | 12% |
| PR7 | on TinyStories, the exact third law costs little: PR-MU-D is at most 0.03 nats above PR-MU | 65% |

The reasons are in §8 of the design note. They are unchanged by this report, with one addition for PR3 and PR7 in §7.7.

## 7.4 Stage B: the two-sided law

**What is added.** One force law in the harness: every token of a prefix reads every other token, with the sources held and trained. It is trained and scored with every prefix settled apart, as the mutual arms are.

**Checks to add before any run.**

- The per-prefix pass of the two-sided law is causal: changing later tokens changes no earlier prediction, by exactly 0.
- With one layer the two-sided prediction equals the one-way prediction at every position, and with more layers at the first position only (the argument of Proposition 5 holds for it).
- On a pair potential made exchange-symmetric for the purpose, the two-sided forces equal the mutual forces (Proposition 7); on the structural potential they do not.
- A seed gives the arm the starting weights of the other arms.

**Calls of stage B (proposed, not confirmed).**

| call | statement | probability |
| --- | --- | --- |
| PR8 | on Dyck, revision without reaction helps: PR-TS is at least 0.02 above PR-OW | 35% |
| PR9 | on TinyStories, the two laws that revise earlier tokens are alike for prediction: PR-TS and PR-MU are within 0.02 nats of each other | 70% |
| PR14 | on Dyck, the same: PR-TS and PR-MU are within 0.02 of each other in accuracy | 60% |

**Reasons.** PR8 stands on the same ground as PR2: the task favours any law under which a closing bracket can mark the bracket it closes, and the force is the same restricted one. PR9 and PR14 are judgements of their own, in line with PR2, PR4, PR5 and PR8: the likeliest outcome on either task is that both laws land near the one-way arm, and then near each other. Two arms that are each within the margin of a third can still lie further apart than the margin, and on Dyck either law may gain alone, so PR14 is put lower. PR14 is numbered last because it was added after the calls of stage C; it is scored with stage B.

## 7.5 Stage C: the attention-shaped kernel under three laws

**What is added.** The potential V3 of §6.3 as a second pair potential of the harness, and the three laws applied to it.

**Checks to add before any run.**

- The one-way arm's pair force equals the write of a reference single-head causal attention without the self term, computed apart (Proposition 16).
- The force holds the weights: it equals minus the gradient of the potential with the weights as constants, and the loss gradient still reaches the query and key maps.
- Under the mutual law the pair forces equal minus the gradient of the joint pair energy at held weights, by finite differences.
- The per-prefix passes are causal, by exactly 0; a seed gives all three arms one set of starting weights.

**Calls of stage C (proposed, not confirmed).**

| call | statement | probability |
| --- | --- | --- |
| PR10 | on TinyStories, the kernel matters: PR-OW-X is at least 0.05 nats below PR-OW | 60% |
| PR11 | on TinyStories, the reaction adds to an attention-shaped read: PR-MU-X is at least 0.02 nats below PR-OW-X | 20% |
| PR12 | on TinyStories, a two-sided read adds to an attention-shaped read: PR-TS-X is at least 0.02 nats below PR-OW-X | 35% |
| PR13 | on Dyck, the attention-shaped kernel is the better read: PR-OW-X is at least 0.05 above PR-OW | 55% |

**Reasons.**

- **PR10, PR13.** In the trained models the exchange field is worth 0.25 nats over the structural pair force on the same kind of base (§5.1). Here the budget is some four thousand steps, the head is single and the context is 32 tokens, so a fifth of that gain is asked for, at better than even odds. On Dyck the reader must find the top of the stack and read its type; a free value map can carry the type, but one head must also find the bracket.
- **PR11.** The reaction of an attention read pushes the source along the transposed value map of its reader (§5.3). Nothing suggests that this is a useful write.
- **PR12.** This is the comparison ENTP made, where the encoder was ahead by 0.055 nats in validation loss, with full transformers. At 32 tokens with one head, a gain of 0.02 is the less likely outcome.

## 7.6 Stage D: analyses

The four analyses of §6.6, on the trained models of stages A to C. They are descriptive: no call is attached, and no conclusion of the calls depends on them. They are written into the results notes with their numbers.

## 7.7 What the analysis already says about the outcomes

Parts 2 to 4 constrain what the runs can show. Four points are worth having in mind when they are read.

- **The arms start as nearly one model.** At the starting weights of the Dyck arms the mutual and one-way logits differ by at most $1.6 \times 10^{-7}$ (§2.5). A difference at the end is one that training grew, which needs the pair force to grow first. It can grow through the learned scale of the pair energy or through the weights of the potential: at the starting weights the agreement score has a mean size of $10^{-5}$ in the first layer and $4 \times 10^{-4}$ in the later ones, so the force can grow by orders of magnitude at an unchanged scale. The force report gives the size of the action and of the reaction against the single-particle force, and says whether it did. **A null result with a pair force that stayed near its starting size is a statement about training, not about the law.**
- **The reaction reaches a prediction by two routes, of one size at the start** (Proposition 6 and the right panel of its figure). The first is the context, at first order in the pair scale; the context of the test models is one uniform mean, which dilutes the change of any one earlier token by the length of the prefix. The second is the predicting token's own pair force, at second order. At the scale the Dyck arms start from the two are equal, and the second is the larger as soon as the pair force grows. So the analysis does not settle Q1 in advance: neither route is strong at the start, and which one training uses is for the runs to show. Stage E lists a stronger context because it would enlarge the first route.
- **Under the exact third law the pair forces barely move the predicting token's context.** Before the projection they cannot move the centre of a system at all (Proposition 11). The projection acts on each token apart and lets a little through: at the starting weights of PR-MU-D the pair forces move the centre by 0.8% of what they move a token, against 54% in PR-MU (13% in the random model of the checks, where the states are less uniform in norm). PR-MU-D therefore has almost no direct route to the context, where PR-MU has one. This supports reading PR3 below PR2, as proposed, and it is a reason PR7 could miss that the design note does not give. A variant of PR-MU-D that projects after the first step only would close the route from the second layer on, since Proposition 11 then holds for the whole step; it is a change of settings in the harness (§1.7 of part 1) and a candidate for stage E, without a name or calls so far. It would also lose the states of one norm that the projection supplies.
- **One layer is not enough, and the last layer's reaction is unread** (Proposition 5). Of the four layers of the TinyStories arms, the reaction of three can matter.

## 7.8 Scoring

**A difference.** Two arms of a seed share starting weights, sequences and target positions, so differences are taken seed by seed. A call is scored on the mean of the three paired differences, and the standard error, the standard deviation of the three differences divided by $\sqrt{3}$, is reported beside it. If the mean lies within two standard errors of the call's threshold, the call is reported as unresolved and two more seeds are run.

**Several calls.** Fourteen calls are proposed, seven of them with a probability below one half. They are scored one by one against thresholds fixed here; no call is re-read after the fact with another threshold.

**What was seen before the calls.** Timing runs of 8 to 12 steps per arm with a training loss printed, and an end-to-end run of the queue at 6 steps per job. No outcome is read from them. The numerical work of this report used random weights only.

## 7.9 From outcomes to decisions

```mermaid
flowchart TD
    A["Stage A<br>does a mutual arm beat its one way twin by the margin"]
    B["Did the pair force grow in training"]
    C["Null about training<br>longer runs or a larger starting scale before any conclusion"]
    D["The reaction does not make the structural pair force a useful read<br>the reading redundant stands"]
    E["Stage B<br>does the two sided arm do as well"]
    F["Revision is what helps<br>try a revision horizon and a longer context"]
    G["The reaction itself helps<br>the law with one energy matters for prediction"]
    H["Stage C<br>does the attention shaped kernel beat the structural one"]
    I["The kernel carries the usefulness<br>read PR11 and PR12 for what a second direction adds"]
    J["Neither kernel reads well at this scale<br>the test is too small to rank kernels"]
    A -->|no| B
    B -->|no| C
    B -->|yes| D
    A -->|yes| E
    E -->|yes| F
    E -->|no| G
    D --> H
    F --> H
    G --> H
    H -->|yes| I
    H -->|no| J
```

**For the conservative core.** The conservative core is the line of models of the repository built only from forces that are gradients of an explicit potential; its current members omit the pair force. If Q1 is answered no, with a pair force that training did use, that omission loses its last open objection: the force is not a half-built mechanism whose other half would have mattered. If Q1 is answered yes on language, the next step is the same switch in a small model of the Gen 3 class beside content-addressed channels, then a short-context run on a GPU; no model that keeps its states between tokens can carry the gain, so a truncated law (F5 or F6) would have to carry it.

**For simulation.** Q3 and Q5 say whether one trained model can serve both uses at short context. If the exact third law costs a predictor little (PR7 hits) and the trained symmetric force binds what the grammar binds, then PR-MU-D is a trained model whose forces between structures are true interactions, and the particle-level simulation of §4.6 can be run on it. If the third law costs a predictor much, the two uses want two models: the one-way law for prediction and the symmetric law for simulation, each trained for its purpose. Either way the mutual law keeps its place as the law of simulation; that place rests on Propositions 12 to 14, not on any call.

## 7.10 Limits

- **Small and short.** Width 64, about 32 tokens, 4,000 steps with 256 targets each. A null result does not exclude a gain at long context, which the cost puts out of reach for the mutual law.
- **The step of Definition 2,** not a step of the Gen 3 models. In those models the value of the one-way pair force depends on the step: 5.7% under the split step and 0.3% under the exact flow (§1.7 of part 1). A result here carries to them only through a run on their step.
- **A network for the single-particle potential and a tied read-out,** where the Gen 3 models have a bank of Gaussian wells and a read-out matrix of their own (§1.7 of part 1).
- **A weak context,** one uniform mean. It favours the pair force under any law as a read, and weakens the first of the reaction's two routes (§7.7).
- **Two pair potentials,** the structural form without routing and, if stage C runs, one head of the attention form. The large models add a top-16 router, more heads and a value-transport term.
- **Prefix systems.** The mutual and two-sided arms are trained and scored on prefix systems. No gain measured on them carries to a model that decodes with kept states.
- **Sampled targets.** Every arm trains on four target positions per sequence, about a fifth of the targets on Dyck (a string has 20 on average) and an eighth on TinyStories, so that the mutual arms are affordable.
- **Learning rates are picked on seed 0** from a grid of three.

## 7.11 Order proposed

1. Confirm or amend the calls of stage A.
2. Decide whether PR-TS joins stage A before its launch. It shares the potential, the tasks, the seeds and the selection, and it is the control that makes a win of PR-MU readable. Recommended.
3. Run A1 (Dyck), with PR-TS if adopted; write it up.
4. Run A2 (TinyStories); write it up.
5. Decide on stage C in the light of A. Its arms answer Q4 whatever A shows.
6. Stage D on what has been trained; stage E only if a stage shows a gain.

---

previous: [Part 6. Modelling options](06_Modelling_Options.md) · [Report front page](README.md)
