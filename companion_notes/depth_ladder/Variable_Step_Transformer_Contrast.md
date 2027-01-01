# The Variable-Step Transformer: Is Whole-Stack Refinement Specific to the Conservative Core?

**What this note is.** The design of a contrast. The eight-layer conservative core, trained at step counts drawn from 8, 12 and 16, can be run at more and smaller steps over the same depth time at almost no loss ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md); the whole-run arm is [SR2_NP_L8_2B_VS.md](SR2_NP_L8_2B_VS.md)). This note asks whether that belongs to the conservative core or to the way it was trained: it defines the same refinement for the matched transformer FF14, gives the reading of FF14 as trained, designs a transformer arm trained the same way, and sets its calls. The mathematics of the question, the earlier work and what conservativity could add are in [whole_stack_refinement/](whole_stack_refinement/README.md).

**Status 2027-01-01.** FF14-VS is running: launched on 2027-01-01, at step 6,000 of 32,500 when the last call was set, and nothing is scored yet. The author confirmed the names FF14-VS and FF14-2B-VS and the calls TV0 to TV3 of §7 on 2026-12-31, and the call TV4 on 2027-01-01, during the run. TV0, the reading of FF14 as trained, was proposed before an existing measurement of 2026-12-01 was found; it is reported as a known result (§4) and is not scored as a call.

## Contents

1. [The question](#1-the-question)
2. [Refinement for a transformer](#2-refinement-for-a-transformer)
3. [What is known](#3-what-is-known)
4. [The transformer as trained](#4-the-transformer-as-trained)
5. [The arm FF14-VS](#5-the-arm-ff14-vs)
6. [The readings](#6-the-readings)
7. [The calls](#7-the-calls)
8. [What the outcomes would mean](#8-what-the-outcomes-would-mean)
9. [The partner at 2.13B tokens](#9-the-partner-at-213b-tokens)
10. [Caveats](#10-caveats)
11. [Code and checks](#11-code-and-checks)
12. [Files](#12-files)

## 1. The question

**Whole-stack refinement** is this property: the model, run at $N$ steps of length $T/N$ over the same depth time $T = 8$ instead of the eight steps it is evaluated at, gives nearly the same loss, for $N$ inside and beyond the step counts it was trained at. A model that has it is a discretised flow, and its depth can be traded against compute after training.

Three statements have to be kept apart.

- **A standard transformer has no refinement.** Its layers are distinct maps at a fixed depth and it has no step length. This holds by construction.
- **A conservative model does not refine because it is conservative.** Trained at eight steps, the conservative core does not refine (§3). It refines after training at several step counts.
- **Whether a transformer trained the same way refines as well is not known.** A transformer's layer can be given a step length (§2), and then it can be trained at several step counts as the conservative core is. This note's arm is that test. Trained at eight layers, the transformer does not refine (§4).

The third statement decides how the result on the conservative core should be read. If the transformer refines as well and as cheaply, refinement is a property of the training scheme and of a layer with a step length. If it does not, the conservative structure is what makes the scheme work.

## 2. Refinement for a transformer

FF14 is a GPT-2 with the LayerNorm before each branch. Layer $\ell$ has an attention branch $a_{\ell}$ and a feed-forward branch $m_{\ell}$, each fed the normalised state, and its update is the state plus the attention branch's output, then that plus the feed-forward branch's output.

**The step with a length.** Read a layer as one step of length 1 of a flow whose field on the depth interval from $\ell$ to $\ell + 1$ is the sum of the two branches. A step of length $h$ of the same field, split in the same order, is

$$x \leftarrow x + h \cdot a_{\ell}(\mathrm{LN}_1(x)), \qquad x \leftarrow x + h \cdot m_{\ell}(\mathrm{LN}_2(x)).$$

**The walk at $N$ steps.** $h = 8/N$, and step $j$ ($j = 0, \dots, N-1$) uses layer $\min(\lfloor 8j/N \rfloor, 7)$. This is the hold rule of the conservative model's walk ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md), §2): at $N = 16$ every layer is applied twice at half the length, at $N = 12$ the layers alternate between two applications and one at two thirds of the length. At $N = 8$ the walk is FF14 itself, with no change. The embeddings, the final LayerNorm and the head are untouched, and no parameter is added.

**The penalty at $N$ steps** is the log of the perplexity of the walk at $N$ steps over that at 8, on fixed validation batches. It is the quantity Gate 3 reads for the conservative models.

## 3. What is known

**The conservative core.** Penalties in nats, each model on its own fixed batches:

| model | trained at | at 12 steps | at 16 steps | at 24 steps |
| --- | --- | ---: | ---: | ---: |
| SR2-NP-L8, 0.53B tokens, best checkpoint | 8 steps | 0.28 | 0.65 | 1.47 |
| SR2-NP-L8-2B, step 84,500 | 8 steps | 0.284 | 0.717 | 2.288 |
| SR2-NP-L8-2B, best checkpoint | 8 steps | 0.44 | 0.97 | 2.60 |
| the branch probe, step 84,500 | 8 steps to step 75,000, then 8, 12 and 16 for 9,500 steps | −0.027 | −0.014 | 0.085 |

Trained at eight steps the core does not refine, and 9,500 steps of training at three step counts bring it within 0.03 nats inside those counts and 0.085 nats one count beyond them, at a cost of 0.025 nats at eight steps ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md), §4; the 0.53B row is from [route3_design/06](../productization/route3_design/06_Verification_and_Cost.md)).

**The transformer.** FF14 as trained was read at 12 to 64 steps on 2026-12-01, on the same tokens as SR2-NP-L8: 2.12 nats at 12 steps, 2.73 at 16 and 4.37 at 24 (§4). FF14-2B as trained was read the same way on 2026-12-31, beside the 2.13B trunk: 1.73, 3.12 and 3.97 nats. No transformer trained at several step counts has been read.

**Earlier work.** The papers were read for [whole_stack_refinement/06_Earlier_Work.md](whole_stack_refinement/06_Earlier_Work.md), which says what each establishes and how far each was read. In short:

- [Tong et al., *Neural ODE Transformers* (ICLR 2025)](https://arxiv.org/abs/2503.01329) pretrain a transformer with a continuous layer index at a fixed 18 steps and fine-tune it at 9, 12, 18 or 24. The main text reports no evaluation at another step count without fine-tuning.
- [Ott et al., *ResNet After All?*](https://arxiv.org/abs/2007.15386) and [Queiruga et al., *Continuous-in-Depth Neural Networks*](https://arxiv.org/abs/2008.02389) show, for residual networks on images trained at one step count, that a network trained with a coarse first-order step loses accuracy when the step is changed, and that one trained with a higher-order step, or below a critical step size, does not.
- [LoopFormer](https://arxiv.org/abs/2602.11451) trains a looped transformer, one set of weights, on trajectories of varying length and runs it at fewer loops than its trained maximum, never at more.

No work was found that trains a language transformer with separate layers at several step counts from the first step and reads it at more steps than it trained at.

## 4. The transformer as trained

**What was read.** The penalty of FF14 as it was trained, at eight layers, on its best checkpoint at 0.53B tokens, walked by the rule of §2 at 12 to 64 steps. It was measured on 2026-12-01 by `debug/depth_smoothness.py`, whose walk with each block's weights held is the walk of §2, on the 12 batches of 4 sequences of 512 validation tokens that Gate 3 reads for the conservative models ([Depth_Smoothness_GPT2_vs_Conservative.md](../transformer/Depth_Smoothness_GPT2_vs_Conservative.md), §6.4). FF14's perplexity on these tokens is 42.37.

| steps | 12 | 16 | 24 | 32 | 48 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FF14, penalty in nats | 2.124 | 2.728 | 4.369 | 4.719 | 4.938 | 5.031 |
| SR2-NP-L8, penalty in nats | 0.282 | 0.647 | 1.471 | 2.062 | 2.599 | 2.784 |

The value at 12 steps is the stored loss of that run less the trained loss (`results/depth_smoothness/depth_smoothness_ff14.json`); the earlier note's table starts at 16.

**At 2.13B tokens.** The same walk on [FF14-2B](../../EXPERIMENTS.md#ff14-2b)'s best checkpoint (step 130,000; perplexity 36.17 on these tokens), read on 2026-12-31 with the same script and the same exact checks, beside the best checkpoint of the conservative trunk SR2-NP-L8-2B (step 126,500). No call was set for this reading. A dash marks a point that was not read; the detail is in [Depth_Smoothness_GPT2_vs_Conservative.md](../transformer/Depth_Smoothness_GPT2_vs_Conservative.md#67-ff14-at-213b-tokens), §6.7.

| steps | 12 | 16 | 24 | 32 | 48 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FF14-2B, penalty in nats | 1.729 | 3.116 | 3.973 | 4.346 | 4.492 | 4.555 |
| SR2-NP-L8-2B, penalty in nats | 0.44 | 0.97 | 2.60 | — | — | — |

**What it says.** Trained at one step count, neither family refines, and they do not start from the same place. At 12, 16 and 24 steps the transformer's penalties are three to eight times the conservative core's at 0.53B tokens, and 1.5 to four times at 2.13B. With each layer integrated finely on its own flow, the conservative core's stack lies 0.20 nats from the trained model at 0.53B and 1.42 nats at 2.13B, nearly all of that in layer 0; the transformer's lies 5.03 and 4.56 nats away. Four times the training tokens did not bring the transformer nearer to the flows of its blocks. They did take the conservative core's first layer away from its own, and the branch probe of §3 shows training at several step counts bringing most of that back (1.41 to 0.46 nats).

## 5. The arm FF14-VS

[FF14](../../EXPERIMENTS.md#ff14) is the transformer matched to SR2-NP-L8 in width, depth, embeddings and parameter count: 8 layers, width 384, 6 heads, feed-forward width 5,376, untied embeddings, 76,614,144 parameters; 32,500 steps of 32 sequences of 512 tokens (0.53B tokens); peak rate 1.2e-3 on the ladder's schedule. FF14-VS is that run with one change:

- **The step count is drawn at every optimizer step.** $N$ is drawn uniformly from 8, 12 and 16, and the model walks $N$ steps of length $8/N$ by the rule of §2. The evaluations run at $N = 8$.

The draw of $N$ has its own random generator, seeded as the ladder notebook seeds its own, so the arm is evaluated on FF14's batches and draws the sequence of step counts that the conservative arm draws. The two compare by step at eight steps. Two things are not shared with FF14 (§10): the starting weights, and possibly the training batches. The scheme is the one the conservative arms use: the same three counts, the same uniform draw, the same hold rule, the same evaluation count.

**Time.** FF14 trained at 0.43 s per step on an A100 80 GB. A mean of 12 block applications in place of 8 gives about 0.6 s per step, about 6 hours with the refinement readings along the run. This is an estimate; the first hundred steps replace it. A step at $N = 16$ holds twice the block activations of FF14's, and FF14's training memory was not logged, so the card's peak is read at the launch. Measured at the launch on an A100 40 GB: 0.59 s per step over the first 6,000 steps, evaluations and probes included, and a peak of 29.1 GB allocated for 32 sequences at 16 steps.

## 6. The readings

- **The cost at eight steps.** The settled perplexity, the mean of the last three evaluations, against FF14's 44.07; and the paired gap to FF14 by phase of the schedule.
- **The penalty at $N$ steps** at $N$ = 12, 16, 24 and 32, on the best checkpoint, and every 2,000 steps along the run.
- **The batches.** The penalties are read on the 12 batches of 4 sequences of 512 validation tokens that Gate 3 reads for the conservative models (their generator's seed is 20260920). The settings name the ladder's validation file, so both families are read on the same tokens.
- **The best step count.** The perplexity at 8, 12 and 16 steps. The branch probe is best at 12.

## 7. The calls

TV0 to TV3 were proposed and confirmed by the author on 2026-12-31, before the code was written; TV4 on 2027-01-01, with the run at step 6,000 (the paragraph on the call at 32 steps, below). Each with the probability given when it was proposed. TV0 is kept in the table for the record and is not scored: its reading existed before it was proposed (§4), and both of its conditions hold there, 2.12 nats against 0.28 at 12 steps and 2.73 against 0.65 at 16.

| call | statement | probability |
| --- | --- | ---: |
| TV0 (not scored) | trained at eight layers, the transformer refines worse than the conservative core trained at eight steps: FF14's penalty is above 0.28 nats at 12 steps and above 0.65 nats at 16 steps | 60% |
| TV1 | the cost at eight steps is small: FF14-VS settles within 0.03 nats of FF14, at or below 45.41 | 40% |
| TV2 | it refines inside its trained counts: the penalty is at most 0.05 nats at both 12 and 16 steps | 80% |
| TV3 | it refines beyond them: the penalty at 24 steps is at most 0.20 nats | 45% |
| TV4 | it does not hold at twice its largest trained count: the penalty at 32 steps is above 0.20 nats | 60% |

**Why these numbers.** TV0: a transformer layer's update is not small beside the state it is added to, and halving it and applying it twice changes the order in which attention and feed-forward act; against it, the conservative core trained at eight steps is itself 0.65 nats off at 16. TV1 uses the bar of the conservative arm's call VD1; the conservative models paid 0.020 and 0.025 nats, and a transformer has to make three scalings of every branch serve one set of weights. TV2: the loss at 12 and 16 steps is trained directly, as it is for the conservative arm, where the same call was given 85%. TV3 is the test of a flow: 24 steps is a count the model never saw. The work of §3 on residual networks says small or varied training steps produce a valid flow; the three step lengths here are coarse, 1, two thirds and one half. The conservative arm's call at the same bar, VD3, was given 75%.

**The call at 32 steps.** TV4 was set after three of the run's probe lines had been read, and it is a call on the best checkpoint, expected near the end of the run, 26,500 steps later. Its partner for the conservative arm is VD7: at most 0.10 nats at 32 steps on that arm's best checkpoint ([SR2_NP_L8_2B_VS.md](SR2_NP_L8_2B_VS.md), §5). What had been read when the two were set, penalties in nats on the same probe tokens, each run against its own walk at 8 steps:

| training step | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FF14-VS at 24 steps | 0.028 | 0.016 | 0.019 | | | |
| SR2-NP-L8-2B-VS at 24 steps | 0.030 | 0.030 | 0.042 | 0.030 | 0.020 | 0.019 |
| FF14-VS at 32 steps | 0.072 | 0.086 | 0.134 | | | |
| SR2-NP-L8-2B-VS at 32 steps | 0.035 | 0.042 | 0.057 | 0.056 | 0.045 | 0.048 |

The two runs are on schedules of different lengths (32,500 and 130,000 steps), so equal steps are not equal states of training. Where both read a perplexity of 83 on the probe tokens at 8 steps, FF14-VS at step 6,000 and the conservative arm at step 10,000, the penalties are:

| steps | 12 | 16 | 24 | 32 |
| --- | ---: | ---: | ---: | ---: |
| FF14-VS, step 6,000 | −0.020 | −0.022 | 0.019 | 0.134 |
| SR2-NP-L8-2B-VS, step 10,000 | −0.027 | −0.014 | 0.020 | 0.045 |

At 12, 16 and 24 steps the two families agree. At 32 steps the transformer's penalty rose with training and the conservative arm's did not.

**Why 32 steps is read as a test of convergence.** Write $\Delta_N$ for the penalty at $N$ steps and $h = 8/N$ for the step length. If the walk converges at first order, the loss at step length $h$ is the loss of the limit plus a term proportional to $h$, so the cost of a refinement is proportional to the change of $h$. From 16 to 24 steps $h$ falls by $1/6$, and from 24 to 32 by $1/12$, which gives

$$\rho = \frac{\Delta_{32} - \Delta_{24}}{\Delta_{24} - \Delta_{16}} = \frac{1}{2}.$$

A ratio below 1 says each refinement costs less than the one before; a ratio above 1 says the walk moves away faster the finer it is cut. On the lines above $\rho$ is 0.45, 0.54, 0.59, 0.79, 0.76 and 0.82 for the conservative arm and 1.27, 1.88 and 2.76 for the transformer.

**What limits this.** Three lines for the transformer and six for the conservative arm, one run of each; 24,576 probe tokens, with the step counts compared on the same tokens; early in both runs, 18% of the transformer's and 9% of the conservative arm's; and the conservative arm's $\rho$ rose over its six lines, though it stayed under 1. The probabilities are 60% for TV4 and 65% for VD7 for these reasons.

## 8. What the outcomes would mean

| TV2, inside the trained counts | TV3, beyond them | TV1, cost at eight steps | reading |
| --- | --- | --- | --- |
| hit | hit | hit | A transformer trained at several step counts refines too, and cheaply. Refinement belongs to the training scheme and to a layer with a step length. What the conservative core adds has to be shown by other readings: its explicit potential, and the per-layer flow criteria. |
| hit | hit | miss | The transformer can be made a flow, at a price in perplexity that the conservative core does not pay. |
| hit | miss | either | The transformer learns the three discretisations it was shown and no flow between or beyond them. The conservative core, which extrapolates (0.085 nats at 24 steps on the probe), is then a flow where the transformer is three maps. |
| miss | miss | either | The transformer does not learn even the counts it is trained at. |

The reading of §4 stands beside every row: trained at one step count, the transformer is three to eight times further from its own finer walks than the conservative core at 0.53B tokens, and 1.5 to four times at 2.13B.

**TV4 and VD7 beside the rows.** If both hit, the transformer trained this way refines to 1.5 times its largest trained count and not to twice it, and the conservative core refines at both: the families then differ in how far past the trained counts the walk stays a refinement, not in whether they refine. If TV4 misses, the transformer's refinement reaches as far as it was read. If VD7 misses, the conservative arm's does not hold within 0.10 nats at twice its largest trained count over a whole run.

Any row is a result at 0.53B tokens for one seed, and the comparison with the conservative core at these tokens is indirect (§10). The partner of §9 makes it direct.

## 9. The partner at 2.13B tokens

<a name="n-ff14-2b-vs"></a>
**FF14-2B-VS** would be [FF14-2B](../../EXPERIMENTS.md#ff14-2b) (settled 37.22) with the same change: 130,000 steps, the step count drawn from 8, 12 and 16 from the first step. It is the like-for-like partner of [SR2-NP-L8-2B-VS](../../EXPERIMENTS.md#sr2-np-l8-2b-vs): the same tokens, steps, schedule and draw, each read against its own model trained at eight steps (37.22 and 38.90). FF14-2B took 15.6 hours on an A100 80 GB, so this run would take about 23 hours by that ratio; at FF14-VS's measured 0.59 s per step, 130,000 steps take about 21.5 hours, with the same peak of 29.1 GB.

Its calls are proposed after FF14-VS is read. It is worth running whichever row of §8 FF14-VS lands in, since the comparison at 2.13B tokens is the one that stands beside the conservative arm's result.

## 10. Caveats

- **One seed** for every model.
- **The starting weights are not FF14's.** The transformer notebook builds the model in Cell 4 and seeds PyTorch in Cell 5, and PyTorch seeds its default generator at random in each new process, so every run of that notebook starts from its own random weights, FF14 included. The ladder notebook does the same. The cost at eight steps (TV1) therefore includes the spread between two starts, which has not been measured for either family.
- **The training batches are FF14's only if FF14 read the ladder's pool.** The settings name that pool. FF14 at 0.53B ran before a pool could be named and read one found by a search of the run's storage. Its validation file was the ladder's, since its best checkpoint reproduces its logged loss on that file and on no other ([Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), the paragraph on the 0.53B validation file); its training file was not recorded. FF14-2B read the named pool, so FF14-2B-VS sees FF14-2B's batches step for step.
- **No conservative model has been trained this way from the first step on these tokens at 0.53B.** The conservative numbers at hand are the branch probe's (2.13B tokens, 9,500 steps of such training on an already trained trunk) and the code run's ([Code_Depth_Runs.md](Code_Depth_Runs.md), §8). SR2-NP-L8 trained this way at 0.53B tokens would complete the square at about 51 hours with layer recompute; it is not proposed while §9 gives the direct comparison.
- **Each family keeps its own step.** The transformer's is the first-order split of §2, the reading of a residual layer as a step that the earlier work uses. The conservative core's step integrates its quadratic part exactly. A higher-order step for the transformer would be another arm.
- **The hold rule is uneven at 12 steps,** for both families: half of the layers are integrated over four thirds of their time and half over two thirds.

## 11. Code and checks

**The switch.** Cell 0 of the transformer notebook ([`colab_matched_gpt2_baseline_openwebtext.ipynb`](../../notebooks/conservative_arch/scaleup/colab_matched_gpt2_baseline_openwebtext.ipynb)) has `VARIABLE_STEP_COUNTS`, off by default. With it set:

- **The step.** A block takes the step's length and scales each of its two branches by it (Cell 3). The model's forward pass takes the number of steps and walks them in the order of §2. At eight steps, and with the switch off, the forward pass is the code it was.
- **The draw.** One step count per optimizer step, from a generator of its own with the ladder notebook's seed for it (Cell 5). Both notebooks therefore draw the same sequence of counts. The generator's state is saved in every full checkpoint and restored at a resume.
- **The probe.** Every 2,000 steps the model is read at 8, 12, 16, 24 and 32 steps on the batches of §6, and the penalties are logged. Every 200 steps the training loss is logged by step count.
- **The folder.** The tag gains a part of its own, so the run cannot resume from FF14's checkpoints. The tag of every earlier arm of the notebook is unchanged.
- **Memory.** The batch is sized at 16 steps, the longest walk, and the run stops before training if 32 sequences do not fit.

The settings are [`ff14_vs.py`](../../notebooks/conservative_arch/scaleup/run_settings/ff14_vs.py) and [`ff14_2b_vs.py`](../../notebooks/conservative_arch/scaleup/run_settings/ff14_2b_vs.py).

**The checks.** [`debug/ff14_vs_checks.py`](../../notebooks/conservative_arch/scaleup/debug/ff14_vs_checks.py) runs the notebook's own cells on a CPU, from the working tree and from the commit before the switch, and compares. All 67 checks pass (2026-12-31):

| what is checked | result |
| --- | --- |
| the tag and every setting of ten earlier arms of the notebook, switch off | equal to the notebook before the switch |
| FF14 at full size: the starting weights at one generator seed, and on one batch the loss and all gradients, with the switch off, at eight steps, and through the scaled step at length 1 | equal to the last bit |
| the order of the blocks and the depth time each receives at 10, 12, 16, 20, 24 and 32 steps | the rule of §2; logits equal those of the reader's walk to the last bit |
| the training loop on a small model, switch off: the log, the final weights, the optimizer state and the checkpoint files | equal to the notebook before the switch |
| the same with the switch on: the batch sampler's state, the counts drawn, the count used by the evaluations, the probe's value at eight steps | the sampler ends in the fixed-step run's state, so the same batches were drawn; the counts are the ladder's draw; the evaluations run at eight steps |
| a run resumed at step 4 from a full checkpoint | ends in the weights of the run without a break |
| the notebook's walk on FF14's best checkpoint, on the batches of §6 | reproduces the penalties of §4 at 12, 16, 24 and 32 steps to four decimals |

**The reader.** `debug/depth_smoothness.py` now takes a checkpoint by path (`ckpt=`, `name=`), so the readings of §4 and the per-block flow readings can be made on any checkpoint: FF14-2B's was read this way (§4), and FF14-VS's will be.

## 12. Files

- The conservative arm trained this way at 2.13B tokens: [SR2_NP_L8_2B_VS.md](SR2_NP_L8_2B_VS.md); the branch probe: [The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md)
- The transformer: [FF14_Parameter_Matched_GPT2.md](FF14_Parameter_Matched_GPT2.md), [Matched_GPT2_Baselines.md](Matched_GPT2_Baselines.md)
- The transformer read as a dynamical system: [Ladder_Notebook_Diagnostic_Cells.md](Ladder_Notebook_Diagnostic_Cells.md), Cell 6b-10; the transformer as trained against the conservative core: [Depth_Smoothness_GPT2_vs_Conservative.md](../transformer/Depth_Smoothness_GPT2_vs_Conservative.md)
- The analysis of the question: [whole_stack_refinement/](whole_stack_refinement/README.md)
