# SR2-NP-L8-2B-VS: Variable-Step Training from the First Step at 2B Tokens

**What this note is.** The design of one arm: the eight-layer conservative core trained on 2.13B tokens with the number of layer steps drawn anew at every optimizer step, from the first step to the last. It is the variable-step arm of the flow-retention test ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.3). The branch probe trained this way for 9,500 steps of an already trained trunk ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md)); this arm asks what a whole run of it gives.

**Status 2027-01-01.** Running since 2026-12-31; at step 12,000 of 130,000 on 2027-01-01, at 4.65 s per step. Nothing is scored yet. The author confirmed the name SR2-NP-L8-2B-VS and the calls VD1 to VD6 (§5) on 2026-12-31, before the launch, and the call VD7 on 2027-01-01, with the run at step 12,000.

## Contents

1. [The arm](#1-the-arm)
2. [Why this arm](#2-why-this-arm)
3. [What it is read against](#3-what-it-is-read-against)
4. [The readings](#4-the-readings)
5. [The calls](#5-the-calls)
6. [What the outcomes would mean](#6-what-the-outcomes-would-mean)
7. [Card, time and cost](#7-card-time-and-cost)
8. [Checks](#8-checks)
9. [Caveats](#9-caveats)
10. [Files](#10-files)

## 1. The arm

[SR2-NP-L8-2B](../../EXPERIMENTS.md#sr2-np-l8-2b), the trunk, is the conservative core at eight layers trained for 130,000 steps of 32 sequences of 512 tokens: the well bank and its content-addressed context channels, no pair force, no register read, eight layer steps of length 1 over a total time $T = 8$. SR2-NP-L8-2B-VS is that run with one change:

- **The step count is drawn at every optimizer step.** $N$ is drawn uniformly from 8, 12 and 16, and the model walks $N$ steps of length $T/N$ over the same time. Step $j$ uses trained layer $\min(\lfloor 8j/N \rfloor, 7)$: at $N = 16$ each layer is applied twice at half the step, at $N = 12$ the layers alternate between one and two applications. The evaluations run at $N = 8$.

No parameter is added: 76,594,057, the trunk's count. The draw of $N$ has its own random generator, so the arm sees the trunk's batches in the trunk's order and is evaluated on the same batches at the same steps. The two compare by step at $N = 8$ on the same data. They do not start from the same weights: the notebook builds the model before it seeds PyTorch, so every run of the ladder starts from its own random weights (§9).

**The settings.** The trunk's Cell 0 with `VARIABLE_STEP_COUNTS = (8, 12, 16)`, `LAYER_CHECKPOINT = True` (§7) and `RUN_TAG_NOTE = 'fs'`. Settings: [`sr2_np_l8_2b_vs.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_l8_2b_vs.py).

**A folder of its own.** The tag is built from the settings, and these settings are the branch probe's. Without a part of its own the run would carry the probe's tag, land in the probe's checkpoint folder, and resume from the probe's checkpoints instead of starting at step 0. `RUN_TAG_NOTE`, a switch of Cell 0, appends a part to the tag after the step counts; with `'fs'`, for from scratch, the tag reads `…sr2_vs8-12-16_fs_st130000_L8probe…`. With the switch at its default every other tag is unchanged.

## 2. Why this arm

**The trunk left its flow.** At 0.53B tokens the eight layers of SR2-NP-L8 are close to steps of a flow. At 2.13B the trunk settles at 38.90 and is not: on its best checkpoint the per-layer criterion FL1 and the consecutive-layer criterion FL5 miss, and the whole stack on its per-layer flow at eight substeps sits 1.42 nats from the trained model, against 0.20 at 0.53B ([Eight_Layers_at_Two_Billion_Tokens.md](Eight_Layers_at_Two_Billion_Tokens.md)).

**The probe repaired most of it in 9,500 steps.** Trained at 8, 12 and 16 steps from the trunk's step 75,000 to step 84,500, the model refines inside its trained counts and one step beyond them, its whole-stack per-layer flow comes three times closer, and the cost at eight steps is 0.025 nats. FL1 still misses, on one layer's fitted order and on the median gap ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md), §4).

**What a whole run can add.** The probe starts from weights that 75,000 fixed-step steps had already moved off the flow. This arm never trains at one step count alone, so it asks whether the layers stay near their flows when nothing pulls them away, FL1 included, and what the whole run costs at eight steps. On the code corpus the eight-layer model trained this way from the first step refined at every count from 9 to 16 within 0.008 nats and paid 0.020 nats at eight steps ([Code_Depth_Runs.md](Code_Depth_Runs.md), §8).

## 3. What it is read against

| model | what it is | settled perplexity |
| --- | --- | ---: |
| [SR2-NP-L8-2B](../../EXPERIMENTS.md#sr2-np-l8-2b) | the trunk: the same run at eight steps throughout | 38.90 |
| the branch probe | the trunk from step 75,000, trained at 8, 12 and 16 steps to step 84,500 | not settled; paired cost +0.025 nats |
| [FF14-2B](../../EXPERIMENTS.md#ff14-2b) | transformer, 8 layers, width 384, matched parameter count | 37.22 |

The trunk's weight snapshots at steps 6,500 to 130,000 and its readings along training give the paired comparison at every stage of the schedule.

## 4. The readings

The definitions are those of the probe ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md), §2) and of the plan's calls for the trunk ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.3), with the same scripts, options and batches. All but the first are read on the best checkpoint, the one with the lowest validation perplexity at eight steps.

- **The cost at eight steps.** The settled perplexity, the mean of the last three evaluations, against the trunk's 38.90; and the paired gap to the trunk by phase of the schedule.
- **Gate 3's penalty at $N$ steps.** The log of the perplexity of the as-trained walk at $N$ steps over that at 8, on the fixed batches of Cell 6b-7, at $N$ = 12, 16, 24 and 32. The training run logs it every 2,000 steps.
- **The whole-stack per-layer flow, $P_8$.** The loss with every layer on its own flow at eight substeps, less the trained model's.
- **FL1.** Every layer from 1 on has a fitted order of at least 1.5, the median of the trained steps' flow gaps is at most 0.15 and the largest at most 0.40.
- **FL5.** The smallest cosine between successive layers' displacements is at least 0.70 and the median map change of layers 1 to 6 at most 0.45.
- **The best step count.** The perplexity on Gate 3's batches at 8, 12 and 16 steps. The probe is best at 12.

## 5. The calls

VD1 to VD6 were proposed and confirmed by the author on 2026-12-31, before the arm ran; VD7 on 2027-01-01, with the run at step 12,000 (the paragraph after the table's reasons). Each with the probability given when it was proposed.

| call | statement | probability |
| --- | --- | ---: |
| VD1 | the cost at eight steps is small: the arm settles within 0.03 nats of the trunk, at or below 40.08 | 60% |
| VD2 | it refines inside its trained counts: Gate 3's penalty is at most 0.05 nats at both N = 12 and N = 16 | 85% |
| VD3 | it refines beyond them: Gate 3's penalty at N = 24 is at most 0.20 nats | 75% |
| VD4 | its whole-stack per-layer flow stays near: the penalty at eight substeps is at most 0.50 nats, against the trunk's 1.42 | 55% |
| VD5 | FL1 holds | 40% |
| VD6 | FL5 holds | 60% |
| VD7 | it refines at twice its largest trained count: Gate 3's penalty at N = 32 is at most 0.10 nats | 65% |

**Why these numbers.** VD1 carries over the probe's 0.025 nats and the code run's 0.020; a whole run has more steps in which the cost can grow, and a decay phase in which it can shrink. VD2 and VD3 held on the probe after 9,500 steps (−0.027, −0.014 and 0.085) and on the code run. VD4 is the probe's 0.461 with a margin for a whole run; the trunk's penalty was already 1.406 at step 84,500 and changed little after it (1.421 on the best checkpoint), so most of the distance is made before the decay phase, where this arm trains at several step counts throughout. VD5 missed on the probe by one layer's order (1.35 against 1.5) and by the median gap (0.162 against 0.15); a run that never leaves the flow should do better than a repair, but the trunk also missed it at layers the probe did not move much. VD6 held on the probe (0.714 and 0.230).

**The call at 32 steps.** VD7 was set after six of the run's probe lines had been read, and it is a call on the best checkpoint, expected near the end of the run, about 118,000 steps later. The penalty at 32 steps on those lines, at training steps 2,000 to 12,000, was 0.035, 0.042, 0.057, 0.056, 0.045 and 0.048 nats, and at 24 steps 0.030, 0.030, 0.042, 0.030, 0.020 and 0.019. The refinement from 24 to 32 steps cost less than the one from 16 to 24 on every line, by a ratio of 0.45 to 0.82, where a walk converging at first order gives one half. Against the call: 91% of the run is ahead, that ratio rose over the six lines, and the trunk's layers left their flows between 0.53B and 2.13B tokens. The branch probe, which started from the trunk's weights, read 0.476 nats at 32 steps when it stopped, still falling. The call's partner for the transformer is TV4, and the two arms' lines are set side by side in [Variable_Step_Transformer_Contrast.md](Variable_Step_Transformer_Contrast.md), §7.

## 6. What the outcomes would mean

- **VD2 to VD5 hit.** The eight layers are steps of a flow at 2.13B tokens when the model is trained at several step counts, at the cost VD1 measures. The smooth-flow reading of the eight-layer core then holds at 2.13B for a model trained this way.
- **VD2 to VD4 hit, VD5 misses.** The stack refines and its flow is near, but single layers still fall short of second order. The probe's result, now without the excuse of a late start: the miss would belong to the scheme, not to the trunk's history.
- **VD1 misses.** Training at several step counts costs more over a whole run than over 9,500 steps. Running the model at 12 steps may recover it, as on the probe, at 1.5 times the compute of inference.
- **VD2 misses.** A whole run does not keep what the probe repaired; the probe's reading would then be a property of a short branch.

## 7. Card, time and cost

- **Memory.** A step at $N = 16$ holds twice the activations of a step at $N = 8$, about 86 GB at 16 sequences, so the run needs `LAYER_CHECKPOINT = True` on an 80 GB card: each layer's forward is recomputed in the backward pass, with the same arithmetic. The batch stays 16 by 2.
- **Time.** The probe measured 5.69 s per step this way on an A100 80 GB, evaluations and refinement probes included. At that rate 130,000 steps take about 205 hours, eight and a half days. The trunk took 2.4 s per step without the recompute.
- **The series step, not used.** The arm keeps the trunk's layer step, the per-token eigensolve. The series step of [SR2-NP-L8-R3](../../EXPERIMENTS.md#sr2-np-l8-r3) would make it cheaper: on the A100 the whole forward and backward pass takes 0.775 s with it against 0.950 s ([route3_design/06](../productization/route3_design/06_Verification_and_Cost.md)), which would bring the run to about 167 hours if the ratio holds with the recompute and at 12 and 16 steps, a combination that has not been run. It would also change a second thing between this arm and its two references, which both used the eigensolve: at 0.53B tokens the model trained with the series step has layers closer to their flows and refines with less loss, the quantities VD2 to VD6 read, and no model trained with the series step exists at 2.13B tokens to read it against. Decided 2026-12-31.
- **A lever, not used.** The recompute is needed only at $N = 16$. Switching it on for those steps alone would bring the mean step to about 4.3 s and the run to about 155 hours. It needs a switch in the training loop and a check that a step at $N = 12$, about 66 GB, fits beside the rest on the card.

## 8. Checks

- **The tag.** The dry run of Cell 0 with the settings file gives `…xilive_sr2_vs8-12-16_fs_st130000_L8probe…lowrank_lr0p0012_noattn`, and with `RUN_TAG_NOTE` at its default the tags of seven other settings files are unchanged.
- **The switch at eight layers.** [`verify_variable_step_l8.py`](../../notebooks/conservative_arch/scaleup/debug/verify_variable_step_l8.py) checked the walk at 8 to 16 steps against Cell 6b-7's, the gradients at 12 and 16 steps with and without the recompute, and the tag, for the eight-layer code run trained this way from scratch.
- **At launch.** Cell 2 must find no checkpoint. Step 50 reads the trunk's learning rate, 9.23e-06. The first evaluations at eight steps are read against the trunk's at the same steps.

## 9. Caveats

- **One seed,** as the trunk.
- **The starting weights are not the trunk's.** `SEED` fixes the order of the batches and the training draws. The model is built in Cell 5, before Cell 6 seeds PyTorch, and PyTorch seeds its default generator at random in each new process, so the starting weights of every ladder run are a fresh draw. The cost at eight steps (VD1) therefore includes the spread between two starts on the same batches, which has not been measured for this model.
- **The evaluations are at eight steps.** If the arm's best step count is 12, as the probe's, its settled perplexity at eight steps understates it; the reading at 12 steps on Gate 3's batches is reported beside it.
- **The time is one measurement** on another card's session. The first hundred steps replace it.
- **The model keeps its LayerNorm.** The plain eight-layer model without it settles 1.7% above SR2-NP-L8 at 0.53B tokens ([depth_knob_theory](depth_knob_theory/README.md)); this arm is the trunk's architecture, so that it pairs with the trunk and the probe.

## 10. Files

- Settings: [`sr2_np_l8_2b_vs.py`](../../notebooks/conservative_arch/scaleup/run_settings/sr2_np_l8_2b_vs.py)
- The trunk's results: [Eight_Layers_at_Two_Billion_Tokens.md](Eight_Layers_at_Two_Billion_Tokens.md); the branch probe: [The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md); the plan: [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.3
- The criteria: [Near_Flow_Criteria.md](Near_Flow_Criteria.md); the eight-layer code run trained at several step counts: [Code_Depth_Runs.md](Code_Depth_Runs.md), §8
