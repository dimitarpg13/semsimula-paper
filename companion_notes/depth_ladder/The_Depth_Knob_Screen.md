# The Depth-Knob Screen: Training the Whole-Stack Refinement as a Knob

**Status (2026-12-10).** Design approved by the author on 2026-12-10, as the step after SR2-NP-L8-LN0's readings and its upload. Arm 2, the kinetic-energy penalty, was added at the author's choice to isolate that penalty's benefit. The code is written (§4) and its CPU checks are queued. The baseline reading on SR2-NP-L8-LN0 (§5) is queued with them. The calls (§6) are proposed and wait for those numbers and for the author's confirmation. Nothing runs on the GPU before that.

## Contents

1. [What the screen asks](#1-what-the-screen-asks)
2. [The scheme](#2-the-scheme)
3. [The two arms](#3-the-two-arms)
4. [The code and its checks](#4-the-code-and-its-checks)
5. [The readings](#5-the-readings)
6. [Calls](#6-calls)
7. [Cost](#7-cost)

## 1. What the screen asks

Can the conservative core be trained so that its step count over a fixed depth is a knob? Fewer steps should cost a little perplexity, and more steps should give a little back, with the perplexity falling steadily as the count grows.

None of the models trained so far behaves this way. Refined over the whole stack, every model trained at one step count gets worse at every other count ([Two_Kinds_of_Refinement.md](Two_Kinds_of_Refinement.md)). Variable-step training made SR2-NP-L8-2B insensitive to the count between 8 and 16, but not better at higher counts, and it did not train counts below 8 ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md)). §5 of the first note lists four reasons in its design. The screen removes each.

The base is SR2-NP-L8-LN0, the SR2-NP-L8 model with the projection after layer 0 only and a LayerNorm before the head ([The_Plain_Arm_From_Scratch.md](../layernorm/The_Plain_Arm_From_Scratch.md)). Its layers 1 to 7 have no projection, so a walk over them is the same model at every step count.

## 2. The scheme

**The walk.** Write $L = 8$ for the trained layers and measure depth time in layer units, so layer $l$ covers $[l, l+1]$. Layer 0 takes its one trained step, the embedding's entry onto the sphere, with its projection. The remaining span $[1, 8]$ is then walked in $N$ steps of length $\tau = 7/N$. Step $i$ (from 0) has its midpoint at

$$
t_i = 1 + \left(i + \tfrac{1}{2}\right) \tau .
$$

The step takes its per-layer weights from layer $\min(\lfloor t_i \rfloor, 7)$. In this model the only per-layer weight in a token's dynamics is $V_\theta$'s depth code, the vector added to every context channel before the wells are computed (`model_aniso_gaussian_vtheta.py`, `_shift`). The register gates are also per layer, but nothing reads the registers without the reverse channel.

**The continuous depth code.** The eight codes $c_0, \dots, c_7$ are placed at the layer midpoints $l + \tfrac{1}{2}$ and interpolated linearly in depth time. The step takes the code at its own midpoint, at position $p_i = \min(\max(t_i - \tfrac{1}{2}, 1), 7)$ on the codes' index scale:

$$
c(p) = (1 - w) c_{g} + w c_{g+1}, \qquad g = \lfloor p \rfloor, \quad w = p - g .
$$

At $N = 7$ every midpoint is a layer midpoint, so each step takes its own layer's code and the walk is the trained model, bit for bit. Below 7 the walk skips no layer's code, and above it no layer runs for more or less than its share. The hold mapping's time distortion is gone.

**The two walks per optimizer step.** Each microbatch is walked twice.

1. The **fine walk**, at a count drawn from the fine counts (21 by default, three steps per layer), takes the model's full training loss: the language-model loss plus the terms SR2-NP-L8-LN0 trains with (the $V$ regulariser, the context-channel term, the register repulsion). It defines the model: evaluation runs it.
2. The **coarse walk**, at a count drawn from the coarse counts (4 and 5 by default, below the trained 7), takes the loss below, where $\mathrm{CE}_{\mathrm{c}}$ is the coarse walk's language-model loss. The KL term is the per-token divergence of the coarse walk's next-token distribution from the fine walk's, averaged over tokens. The fine distribution is detached, so no gradient flows into the teacher. Defaults $w = 0.3$, $\beta = 1$.

$$
w \cdot \mathrm{CE}_{\mathrm{c}} + \beta \cdot \mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}})
$$

The fine walk is trained to predict text. The coarse walks are trained to approximate the fine walk, with a smaller pull toward the text so that they do not copy its errors at any cost. A coarse walk's error against the fine one is a discretisation error, which shrinks as the count grows, so the perplexity should fall with the count by design. Variable-step training only summed the losses of walks at different counts, so nothing asked them to agree.

**The kinetic energy (arm 2).** Finlay et al. (ICML 2020) regularise a learned continuous flow by its kinetic energy along the path. The flow is then cheap to integrate, because a path of low kinetic energy for its endpoints is close to straight and at constant speed, and a coarse step follows it well. Here it is measured on the fine walk, over its steps after layer 0:

$$
E_{\mathrm{kin}} = \sum_{i} \frac{\lVert \Delta h_i \rVert^2}{d \tau},
$$

averaged over tokens, where $\Delta h_i$ is the token's move in step $i$ and $d = 384$. Arm 2 adds $\lambda \cdot E_{\mathrm{kin}}$ to the fine walk's loss. For fixed endpoints the sum is smallest on a straight path at constant speed, where it is the squared distance over $7d$. The weight $\lambda$ is set from the reading on the branch point (§5), so that $\lambda E_{\mathrm{kin}}$ starts at 0.02 nats.

## 3. The two arms

Both arms branch from SR2-NP-L8-LN0's full checkpoint at step 22,500 (model, optimizer and batch sampler) and train to step 32,500, 10,000 steps. The learning-rate schedule is a function of the step, so they continue SR2-NP-L8-LN0's decay, which began at step 21,125. The batches are its batches. Every evaluation is paired with SR2-NP-L8-LN0's at the same step, and the comparison carries none of the variance that two runs from different initialisations would.

| arm | objective | Cell 0, added to SR2-NP-L8-LN0's | tag token |
| --- | --- | --- | --- |
| KB | fine walk at 21, coarse walk at 4 or 5 | `KNOB_FINE_COUNTS = (21,)`, `KNOB_BRANCH_STEP = 22_500` | `kb21c45w0p3b1` |
| KB-KE | KB plus the fine walk's kinetic energy | as KB, and `KNOB_KINETIC_WEIGHT` = the calibrated value | `kb21c45w0p3b1ke...` |

Both need `LAYER_CHECKPOINT = True`. SR2-NP-L8-LN0 ran without it at a peak of 44 GB for 8 layer steps, and the fine walk takes 22. Layer checkpointing is not in the tag. The two arms differ only in the kinetic term, so their difference is that term's effect.

## 4. The code and its checks

The code, all of it off unless set, so every existing arm is unchanged:

- `parf/model_aniso_gaussian_vtheta.py`
  - the continuous position (`set_active_position`);
  - the interpolated code, which is exactly code $g$ at an integer position;
  - the routing wrapper, which takes the step's position as a keyword.
- `parf/model_fock_parf_multixi.py`
  - the walk (`depth_walk`) and its plan (`_depth_walk_plan`), which refuses any model but SR2-NP-L8-LN0's kind;
  - the kinetic record (`depth_walk_kinetic`, `pop_kinetic_energy`);
  - the layer checkpoint's closure, which carries the position, so the recompute in backward takes the same code.
- The ladder notebook.
  - Cell 0: the `KNOB_*` options, their checks and the tag token.
  - Cell 1d: the branch staging. It copies SR2-NP-L8-LN0's checkpoint at the branch step into the arm's folder as `_step22500_manual.pt`, which Cell 2 resumes from.
  - Cell 6: the two walks per microbatch (`forward_with_vreg(..., keep_logits=True)`, `knob_coarse_loss`), evaluation at the fine count, the probe (`knob_probe`), the draw's own generator saved in checkpoints, and the log fields `kb_by_nc`.
- `scaleup/debug/refinement_flow_confirmation.py`: the option `knob=<counts>`, Gate 3 on the new walk with the kinetic energy, under `torch.no_grad`.

The checks, run by that script before its reading:

1. the walk at $N = 7$ equals the trained model, bit for bit;
2. the interpolated code at position 3.0 is code 3, bit for bit, and at 3.25 it is $0.75 c_3 + 0.25 c_4$;
3. at $N = 10$, layer checkpointing on and off give the same loss and gradients;
4. Cell 6's own functions, taken from the notebook, give a KL of 0 for a coarse walk at the fine count, a positive KL at $N = 4$, and finite gradients after both backward passes.

Queued after SR2-NP-L8-LN0's CPU readings (done): the checks and the baseline knob readings on its best and step-22,500 checkpoints.

## 5. The readings

**Before the launch, on the CPU,** on SR2-NP-L8-LN0's best checkpoint and its step-22,500 checkpoint: the new walk's Gate 3 on Cell 6b-7's 12 batches at $N = 4, 5, 7, 10, 14, 21, 28$, with the kinetic energy at each count. This is the screen's baseline: what the new mapping costs a model never trained on it. It sets $\lambda$ for arm 2.

**During the run,** from Cell 6's log:

- the evaluation at $N = 21$, paired with SR2-NP-L8-LN0's evaluations at $N = 8$;
- every 2,000 steps, the probe's perplexity and kinetic energy at the seven counts and $N = 7$;
- per log interval, the fine and coarse walks' language-model losses, their KL and the kinetic energy, by coarse count.

**After the run, on the CPU,** the same Gate 3 as before the launch, on each arm's best checkpoint.

## 6. Calls

Proposed; the thresholds are fixed once the baseline (§5) is read, and the author confirms them before the launch. The knob perplexity is read on the CPU on Cell 6b-7's 12 batches, at the best checkpoint.

| call | prediction | probability |
| --- | --- | ---: |
| KB1 | monotone: arm KB's perplexity does not rise from one count to the next over 4, 5, 7, 10, 14, 21 (each change at most 0.005 nats) | 55% |
| KB2 | the fine walk pays: arm KB's settled perplexity, at 21 steps, is below SR2-NP-L8-LN0's 50.09 | 35% |
| KB3 | the trained count is kept: arm KB at 7 steps is within 1% of SR2-NP-L8-LN0 at 7 steps | 60% |
| KB4 | the cheap end: arm KB's perplexity at 4 steps is at most 0.10 nats above its own at 21 steps | 35% |
| KB5 | beyond the fine count: arm KB at 28 steps is within 0.01 nats of its own at 21 steps | 60% |
| KE1 | arm KB-KE's kinetic energy at 21 steps is at least 20% below arm KB's | 70% |
| KE2 | the penalty buys refinement: arm KB-KE's gap between 4 and 21 steps is smaller than arm KB's | 55% |
| KE3 | at little cost: arm KB-KE's settled perplexity is within 0.5% of arm KB's | 60% |

**What each outcome says.**

- **KB1 and KB4 hit.** The step count is a knob, monotone, and its cheap end costs little.
- **KB2 hits as well.** The finer walk is better than the trained model, and the knob gives back as well as saves.
- **KB1 misses.** The consistency objective is not enough to make the walks agree. Arm 2 then shows whether smoothing the flow helps.
- **KB5 hits.** The fine walk is near its limit: one more step per layer changes little.
- **The KE calls** score the kinetic penalty against arm KB alone, since the arms differ in nothing else.

A caveat. With the depth fixed at $T = 7$ after layer 0, the finest walks converge to the flow of the trained field, and that flow need not beat the trained step. More integration time, as in recurrent-depth or equilibrium models, is a different axis, and not tested here.

## 7. Cost

A training step walks 22 layer steps for the fine walk and 5 or 6 for the coarse one, about 3.4 times SR2-NP-L8-LN0's 8. That arm ran at 2.29 s per step on an 80 GB A100 without layer checkpointing. Recomputing each layer in backward adds about a third, so about 3 s per trained-walk step, and about 10 s per step here. The 10,000 steps then take about 29 hours, plus evaluations at 21 steps and the probes, so each arm is two Colab sessions.

Two ways to make each arm one session of about 21 hours:

- a fine count of 14, two steps per layer. The per-layer flow is then 0.04 nats from its limit, against 0.002 at three steps per layer, on SR2-NP-L8-LN0;
- 5,000 steps, to step 27,500, scored against SR2-NP-L8-LN0's evaluations there, in the middle of the decay.

The author chooses. The first steps of Cell 6 time the real cost.
