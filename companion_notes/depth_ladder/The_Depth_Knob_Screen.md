# The Depth-Knob Screen: Training the Whole-Stack Refinement as a Knob

**Status (2026-12-14).** Design approved by the author on 2026-12-10, as the step after SR2-NP-L8-LN0's readings and its upload. Arm 2, the kinetic-energy penalty, was added at the author's choice to isolate that penalty's benefit. The code and its checks (§4), the baseline (§5.1) and the calls (§6) were done before arm KB's launch on 2026-12-11. Arm KB ran on a faulty walk (§4) and was stopped on 2026-12-12 at about step 27,000 (§5.3). The fix is applied. For the relaunch on the corrected walk (§3), the author confirmed the calls KB1 to KB5 on 2026-12-12, before the launch (§6). Arm KB-KE runs on the corrected walk with $\lambda = 0.025$ (§5.2), launched on 2026-12-12 beside the relaunch, on a second GPU; the author confirmed KE1 to KE3 for it the same day, before its first evaluation (§6). The relaunch finished on 2026-12-13 (§5.4), and its calls are scored (§5.5, §6): KB2, KB4 and KB5 hit, KB1 and KB3 miss. One set of weights walks every count from 4 to 28 steps within 0.016 nats of SR2-NP-L8-LN0's trained walk, except 7, the one count the objective does not run, where it is 0.021 nats behind; the finest walks are level with the base model, not better. Arm KB-KE finished on 2026-12-14 (§5.6, §5.7), and its calls are scored (§6): KE1, KE2 and KE3 hit, but the penalty does not sharpen the knob. Its walk is a third straighter at every count, every count but 7 is about 0.003 nats worse than arm KB's, and the knob's shape is unchanged.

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

1. The **fine walk**, at a count drawn from the fine counts (14 in the screen, two steps per layer; §5.2), takes the model's full training loss: the language-model loss plus the terms SR2-NP-L8-LN0 trains with (the $V$ regulariser, the context-channel term, the register repulsion). It defines the model: evaluation runs it.
2. The **coarse walk**, at a count drawn from the coarse counts (4 and 5 by default, below the trained 7), takes the loss below, where $\mathrm{CE}_{\mathrm{c}}$ is the coarse walk's language-model loss. The KL term is the per-token divergence of the coarse walk's next-token distribution from the fine walk's, averaged over tokens. The fine distribution is detached, so no gradient flows into the teacher. Defaults $w = 0.3$, $\beta = 1$. In the screen $\beta$ rises linearly from 0 to 1 over the first 1,000 steps after the branch (`KNOB_KL_RAMP_STEPS`, §5.2).

$$
w \cdot \mathrm{CE}_{\mathrm{c}} + \beta \cdot \mathrm{KL}(p_{\mathrm{f}} \Vert p_{\mathrm{c}})
$$

The fine walk is trained to predict text. The coarse walks are trained to approximate the fine walk, with a smaller pull toward the text so that they do not copy its errors at any cost. A coarse walk's error against the fine one is a discretisation error, which shrinks as the count grows, so the perplexity should fall with the count by design. Variable-step training only summed the losses of walks at different counts, so nothing asked them to agree. [depth_knob_theory/](depth_knob_theory/README.md) makes this precise: a coarse walk is worse than the fine one by exactly its divergence from it when the fine walk is calibrated relative to it, the objective trains that divergence directly, and no term of the objective makes the loss keep falling above the fine count.

**The kinetic energy (arm 2).** Finlay et al. (ICML 2020) regularise a learned continuous flow by its kinetic energy along the path. The flow is then cheap to integrate, because a path of low kinetic energy for its endpoints is close to straight and at constant speed, and a coarse step follows it well. Here it is measured on the fine walk, over its steps after layer 0:

$$
E_{\mathrm{kin}} = \sum_{i} \frac{\lVert \Delta h_i \rVert^2}{d \tau},
$$

averaged over tokens, where $\Delta h_i$ is the token's move in step $i$ and $d = 384$. Arm 2 adds $\lambda \cdot E_{\mathrm{kin}}$ to the fine walk's loss. For fixed endpoints the sum is smallest on a straight path at constant speed, where it is the squared distance over $7d$. The weight $\lambda$ is set from the reading on the branch point (§5), so that $\lambda E_{\mathrm{kin}}$ starts at 0.02 nats.

## 3. The two arms

Both arms branch from SR2-NP-L8-LN0's full checkpoint at step 22,500 (model, optimizer and batch sampler) and train to step 32,500, 10,000 steps. The learning-rate schedule is a function of the step, so they continue SR2-NP-L8-LN0's decay, which began at step 21,125. The batches are its batches. Every evaluation is paired with SR2-NP-L8-LN0's at the same step, and the comparison carries none of the variance that two runs from different initialisations would.

| arm | objective | Cell 0, added to SR2-NP-L8-LN0's | tag token |
| --- | --- | --- | --- |
| KB | fine walk at 14, coarse walk at 4 or 5, the KL weight ramped over 1,000 steps | `KNOB_FINE_COUNTS = (14,)`, `KNOB_BRANCH_STEP = 22_500`, `KNOB_KL_RAMP_STEPS = 1_000` | `kb14c4-5w0p3b1r1000` |
| KB, relaunched | KB on the corrected walk (§4) | as KB; `KNOB_REENCODE_VELOCITY = True`, the default since the fix | `kb14c4-5w0p3b1r1000vr` |
| KB-KE | KB relaunched, plus the fine walk's kinetic energy | as KB relaunched, and `KNOB_KINETIC_WEIGHT = 0.025` | `kb14c4-5w0p3b1r1000ke0p025vr` |

Arm KB's token without `vr` names the run on the faulty walk, stopped at about step 27,000, whose folder is kept. The relaunch has its own folder, so Cell 1d stages SR2-NP-L8-LN0's step-22,500 checkpoint into it afresh, and Cell 2 resumes from that. KB-KE runs on the corrected walk only, so it takes `vr` too. Its $\lambda$ was 0.03 on the faulty walk; on the corrected walk the same rule gives 0.025 (§5.2).

Both need `LAYER_CHECKPOINT = True`. SR2-NP-L8-LN0 ran without it at a peak of 44 GB for 8 layer steps, and the fine walk takes 15. Layer checkpointing is not in the tag. The two arms differ only in the kinetic term, so their difference is that term's effect.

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
  - Cell 0: the `KNOB_*` options, their checks and the tag token. In the token, several counts are joined by `-` (`c4-5`), so that it reads back unambiguously: without the dash, `14` could be one count or two.
  - Cell 1d: the branch staging. It copies SR2-NP-L8-LN0's checkpoint at the branch step into the arm's folder as `_step22500_manual.pt`, which Cell 2 resumes from.
  - Cell 6: the two walks per microbatch (`forward_with_vreg(..., keep_logits=True)`, `knob_coarse_loss`), the KL ramp (`knob_kl_weight`), evaluation at the fine count, the probe (`knob_probe`), the draw's own generator saved in checkpoints, and the log fields `kb_by_nc` and `kb_kl_weight`.
- `scaleup/debug/refinement_flow_confirmation.py`: the option `knob=<counts>`, Gate 3 on the new walk with the kinetic energy, under `torch.no_grad`.
- `scaleup/debug/copy_split.py`, `tag_repl`: the knob token read back into Cell 0's options, so that the CPU scripts rebuild an arm from its folder name.

The checks, run by that script before its reading:

1. the walk at $N = 7$ equals the trained model, bit for bit;
2. the interpolated code at position 3.0 is code 3, bit for bit, and at 3.25 it is $0.75 c_3 + 0.25 c_4$;
3. at $N = 10$, layer checkpointing on and off give the same loss and gradients;
4. Cell 6's own functions, taken from the notebook, give a KL of 0 for a coarse walk at the fine count, a positive KL at $N = 4$, and finite gradients after both backward passes;
5. Cell 6's KL ramp, with the screen's settings, gives the weight 0 at step 22,500, 0.001 at 22,501, 0.5 at 23,000 and 1 from 23,500 on, and 1 at every step when off; the coarse loss applies the weight it is given.

**A fault the checks did not cover (2026-12-12).** The walk hands the velocity from layer 0 to its first step without re-encoding it for the new step length, so that step reads the velocity times $N/7$: twice at the fine count of 14, 0.57 and 0.71 times at the coarse counts 4 and 5. Check 1 cannot see it, since nothing changes at 7 steps. With the velocity re-encoded the walks converge, and on the plain arm the 14-step walk is 0.029 nats from the trained one instead of 0.350 (Cell 6b-7's 12 batches); the baseline of §5.1 and arm KB's training are on the faulty walk. The fault, the evidence, the fix and the options for arm KB are in [The_Velocity_Across_a_Change_of_Step.md](The_Velocity_Across_a_Change_of_Step.md). The fix, applied on 2026-12-12, re-encodes the velocity where the step length changes (`model.reencode_velocity`, on by default; Cell 0's `KNOB_REENCODE_VELOCITY`).

A sixth check, outside that script (`scaleup/debug/knob_tag_roundtrip.py`): Cell 0 with each arm's settings gives a tag that `tag_repl` reads back to the same settings and the same tag.

Checks 1 to 4 pass on both of SR2-NP-L8-LN0's checkpoints read, the best (step 31,000) and step 22,500 (2026-12-10). With the ramp added, checks 1 to 5 pass on step 22,500 (2026-12-11; `-step22500-knob-ramp-checks_output.txt`, peak memory 13.7 GB), and the round trip passes for both arms' tags. The outputs are `refinement_flow_confirmation_sr2-np-l8-ln0-best-knob` and `-step22500-knob` (`.json`, `_output.txt`) in the arm's results folder, `layernorm/`.

## 5. The readings

**Before the launch, on the CPU,** on SR2-NP-L8-LN0's best checkpoint and its step-22,500 checkpoint: the new walk's Gate 3 on Cell 6b-7's 12 batches at $N = 4, 5, 7, 10, 14, 21, 28$, with the kinetic energy at each count. This is the screen's baseline: what the new mapping costs a model never trained on it. It sets $\lambda$ for arm 2.

**During the run,** from Cell 6's log:

- the evaluation at the fine count, $N = 14$, paired with SR2-NP-L8-LN0's evaluations at $N = 8$;
- every 2,000 steps, the probe's perplexity and kinetic energy at the seven counts and $N = 7$;
- per log interval, the fine and coarse walks' language-model losses, their KL and the kinetic energy, by coarse count, and the KL weight in use.

**After the run, on the CPU,** the same Gate 3 as before the launch, on each arm's best checkpoint.

### 5.1 The baseline

Read on 2026-12-10 with `refinement_flow_confirmation.py` (`walks=none knob=4,5,7,10,14,21,28`).

The penalty is the log of the perplexity at $N$ steps over the perplexity at 7, in nats: the same checkpoint's trained walk is the reference. The kinetic energy is $E_{\mathrm{kin}}$ of §2, averaged over the batches' tokens.

| steps | 4 | 5 | 7 | 10 | 14 | 21 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| perplexity, step 22,500 | 84.36 | 64.05 | 58.47 | 62.07 | 83.01 | 299.96 | 622.29 |
| penalty, step 22,500 | 0.367 | 0.091 | 0 | 0.060 | 0.350 | 1.635 | 2.365 |
| penalty, best | 0.448 | 0.135 | 0 | 0.068 | 0.391 | 1.916 | 2.752 |
| kinetic energy, step 22,500 | 0.334 | 0.576 | 0.737 | 0.774 | 0.617 | 0.421 | 0.644 |
| kinetic energy, best | 0.360 | 0.591 | 0.774 | 0.844 | 0.712 | 0.458 | 0.667 |

The best checkpoint's trained walk is at perplexity 48.58 on these batches.

![The depth-knob walk before training on it](../figures/depth_knob/knob_baseline.png)

The penalty and the kinetic energy against the step count, before any training on the new walk. Light blue: step 22,500, the branch point. Dark blue: step 31,000, the best checkpoint. Script: `figures/_make_depth_knob_figs.py`.

- **Near the trained count the new walk costs little.** At the branch point, 5 and 10 steps cost 0.091 and 0.060 nats.
- **From 14 steps on it costs as much as the old one.** At 14 steps, two per layer, the best checkpoint pays 0.391 nats. With layer 0's projection held, the walk refined as trained paid 0.326 at 16 steps, also two per layer ([The_Plain_Arm_Readings.md](../layernorm/The_Plain_Arm_Readings.md), §3). The interpolated depth code and the single step at layer 0 do not remove the cost of taking the context and the quadratic afresh at every step, as the switch reading forecast.
- **The fine walk starts far off.** At 21 steps the branch point's perplexity is 300, against 58 at 7: a penalty of 1.635 nats.
- **The kinetic energy is not monotone in the count.** It is low at 4 steps and again at 21. Walks this far from the trained one take other paths, so their kinetic energy is not that of a path near the trained one.

### 5.2 What the baseline asks of the design

**The teacher starts worse than its students.** At the branch point the coarse walks are at perplexity 84 (4 steps) and 64 (5 steps), and the fine walk they are trained to approximate is at 300. With $\beta = 1$ from the first step, the KL term pulls the coarse walks toward a walk 1.3 to 1.5 nats worse. Through the shared weights it pulls the trained walk with them. The fine walk will recover: the variable-step probe at 2B refined at its trained counts within its first 1,000 steps ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md), §4.2). The KL acts while it does. Two remedies, which can be combined:

- **A ramp on $\beta$,** from 0 to 1 over the branch's first 1,000 steps. Until the fine walk has recovered, the coarse walks learn mostly from the text. This needs one Cell 0 option, off by default, and one check.
- **A fine count of 14.** The fine walk then starts 0.350 nats off instead of 1.635. It is also the cost option of §7 that makes each arm one session. Its price: on SR2-NP-L8-LN0 the per-layer flow at two steps per layer is 0.042 nats from its value at eight (0.111 against 0.069), and at four 0.002; three was not read.

**The kinetic weight.** By the rule of §2, $\lambda E_{\mathrm{kin}}$ starts at 0.02 nats. At 21 steps the branch point's kinetic energy is 0.421, so $\lambda = 0.05$ (0.021 nats). At 14 steps it is 0.617, so $\lambda = 0.03$ (0.019 nats). If the fine walk's kinetic energy rises toward the trained walk's 0.74 as it recovers, the term grows to about 0.037 nats at $\lambda = 0.05$ and 0.022 at $\lambda = 0.03$.

**Decided by the author on 2026-12-11.** Both remedies: a fine count of 14 and the ramp over 1,000 steps. With the fine count of 14, $\lambda = 0.03$. The calls of §6 are written for these settings.

**On the corrected walk.** The 0.617 at 14 steps was read on the faulty walk, whose first step after layer 0 saw twice the velocity. On the corrected walk the branch point's kinetic energy at 14 steps is 0.786 (the trained walk's is unchanged, 0.737), so the same rule gives $\lambda = 0.025$, a term of 0.020 nats. The author chose 0.025 on 2026-12-12. In the arm's first 50 steps the term's gradient was 4 to 5 times the language-model gradient (2.09 against arm KB's 0.44 at step 22,550, the largest group the depth code); by step 22,600 it was back at arm KB's level (0.45 against 0.45). While training lowers the loss plus $\lambda E_{\mathrm{kin}}$, the fine walk's loss can rise above its value at the branch point by at most the term's starting value, 0.020 nats.

### 5.3 Arm KB on the faulty walk

Arm KB ran from step 22,500 to about step 27,000 on the walk as the model ran it before the fix (§4), on an A100 40 GB. Its probe reads Cell 6b-7's 12 batches, the batches of §5.1, so its rows compare directly with the baseline's. The penalty against 7 steps, in nats:

| walk and step | 4 | 5 | 10 | 14 | 21 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| faulty, step 22,500, before training (§5.1) | 0.367 | 0.091 | 0.060 | 0.350 | 1.635 | 2.365 |
| faulty, arm KB at step 24,000 | 0.014 | −0.002 | 0.007 | 0.029 | 0.121 | 0.408 |
| faulty, arm KB at step 26,000 | 0.004 | −0.003 | 0.004 | 0.017 | 0.094 | 0.396 |
| corrected, step 22,500, before training | 0.265 | 0.067 | 0.021 | 0.029 | 0.033 | 0.043 |

The last row is reading 3 of [The_Velocity_Across_a_Change_of_Step.md](The_Velocity_Across_a_Change_of_Step.md), §5. At 7 steps arm KB's perplexity on these batches was 57.39 at step 24,000 and 55.15 at step 26,000.

The evaluation walks the fine count. Against SR2-NP-L8-LN0's evaluation at 7 steps, on the same validation batches at the same steps:

| step | 23,000 | 23,500 | 24,000 | 24,500 | 25,000 | 25,500 | 26,000 | 26,500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| arm KB, 14 steps, perplexity | 59.64 | 63.63 | 61.32 | 59.27 | 58.93 | 57.08 | 56.31 | 56.87 |
| SR2-NP-L8-LN0, 7 steps, perplexity | 58.20 | 60.75 | 58.63 | 56.50 | 56.36 | 54.78 | 54.04 | 54.64 |
| difference in loss, nats | 0.025 | 0.046 | 0.045 | 0.048 | 0.045 | 0.041 | 0.041 | 0.040 |

- **The divergence term pulled the coarse walks in fast.** By step 24,000, 1,500 steps after the branch and 500 after the ramp reached full weight, 4 and 5 steps were within 0.015 nats of 7 steps, from 0.367 and 0.091. The mixed target of [part 2 of the theory](depth_knob_theory/02_The_Coarse_Term_and_the_Mixed_Target.md) does its job on whatever walk it is given.
- **The teacher did not recover.** The 14-step walk stayed 0.017 to 0.029 nats behind the 7-step walk on the probe's batches. On the validation batches, from step 23,500 on, the arm at 14 steps stayed 0.040 to 0.048 nats behind SR2-NP-L8-LN0 at 7, with no trend toward closing. The corrected 14-step walk starts 0.029 nats behind with no training at all.
- **Beyond the fine count the walk still diverged:** 0.094 nats at 21 steps and 0.396 at 28, at step 26,000.
- **On the faulty walk the step count did not become a knob.** From 4 to 10 steps the walks were level, more steps cost, and the fine walk, which defines the model, was worse than the coarse ones.

The run's folder and checkpoints are kept as the faulty walk's record. Read as trained and corrected, they would be its after-run reading (§5).

### 5.4 Arm KB on the corrected walk: the training run

Read from Cell 6's log on the rented A100 80 GB (`L8_SR2-NP-KB-vr_0.5B_OWT_32500steps_output.txt` in the arm's results folder). The run reached step 32,500 on 2026-12-13, after 21.7 hours: 7.8 s per step with the evaluations and probes. No step was skipped, the watchdog stayed silent, the eigensolve needed no retry at any evaluation, and every causality check was clean: the causal probe, the trained leak probe and the leak monitor at steps 25,000, 30,000 and 32,500. The leak monitor's perplexity reads `nan` at step 32,500, as at the end of SR2-NP-L8-LN0's run. The best evaluation is 48.21 at step 31,000, against SR2-NP-L8-LN0's 48.23 at the same step.

The probe reads the 12 batches of §5.1, so its rows compare with the baseline's. Its perplexity:

| step | 4 | 5 | 7 | 10 | 14 | 21 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 57.72 | 56.95 | 57.37 | 56.44 | 56.48 | 56.63 | 56.75 |
| 26,000 | 54.82 | 54.28 | 54.86 | 53.89 | 53.89 | 54.01 | 54.09 |
| 28,000 | 51.71 | 51.29 | 51.87 | 50.95 | 50.93 | 51.00 | 51.06 |
| 30,000 | 49.98 | 49.61 | 50.29 | 49.32 | 49.31 | 49.39 | 49.45 |
| 32,000 | 49.12 | 48.71 | 49.36 | 48.43 | 48.42 | 48.50 | 48.56 |

The gap to the arm's own walk at 14 steps, the fine count, in nats:

| step | 4 | 5 | 7 | 10 | 21 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 0.022 | 0.008 | 0.016 | −0.001 | 0.003 | 0.005 |
| 26,000 | 0.017 | 0.007 | 0.018 | 0.000 | 0.002 | 0.004 |
| 28,000 | 0.015 | 0.007 | 0.018 | 0.000 | 0.001 | 0.003 |
| 30,000 | 0.014 | 0.006 | 0.020 | 0.000 | 0.002 | 0.003 |
| 32,000 | 0.014 | 0.006 | 0.019 | 0.000 | 0.002 | 0.003 |

The kinetic energy at 14 steps was 0.680, 0.674, 0.708, 0.714 and 0.716 at the five probes.

The evaluation walks the fine count. Against SR2-NP-L8-LN0's evaluation at 7 steps, on the same validation batches at the same steps (every second evaluation, and the last):

| step | arm KB, 14 steps | SR2-NP-L8-LN0, 7 steps | difference in loss, nats |
| --- | ---: | ---: | ---: |
| 23,000 | 58.14 | 58.20 | −0.0011 |
| 24,000 | 58.57 | 58.63 | −0.0010 |
| 25,000 | 56.19 | 56.36 | −0.0031 |
| 26,000 | 54.04 | 54.04 | −0.0002 |
| 27,000 | 53.31 | 53.39 | −0.0014 |
| 28,000 | 51.88 | 51.95 | −0.0013 |
| 29,000 | 50.71 | 50.80 | −0.0019 |
| 30,000 | 50.05 | 50.07 | −0.0004 |
| 31,000 | 48.21 | 48.23 | −0.0004 |
| 32,000 | 50.20 | 50.23 | −0.0005 |
| 32,500 | 49.98 | 49.98 | −0.0001 |

- **The fine walk matches the plain arm.** At all twenty evaluations from step 23,000 to 32,500, the arm at 14 steps is level with SR2-NP-L8-LN0 at 7 or just below it: 0.0012 nats lower on average, with a standard deviation of 0.0009, between 0 and 0.0031, never higher. The margin narrowed from 0.002 to 0.003 nats around step 25,000 to 0.0001 at the last evaluation. The training loss on the same batches agrees to 0.0001 nats over the last 1,000 steps. The faulty run stayed 0.040 to 0.048 nats behind (§5.3).
- **From 10 steps up the walk has converged.** At 10, 21 and 28 steps the arm lies within 0.005 nats of its 14-step walk at every probe, and within 0.003 from step 28,000. At the branch point the corrected walk at those counts was 0.021 to 0.043 nats from the trained 7-step walk (§5.3, last row). Refining beyond the fine count costs almost nothing: three and four steps per layer are 0.002 and 0.003 nats above two.
- **The trained coarse counts are close.** At 4 and 5 steps the arm is 0.014 and 0.006 nats behind its 14-step walk, from 0.022 and 0.008 at step 24,000; the gaps stopped closing after step 30,000. In the training log over the last 1,000 steps the coarse walks' losses sit 0.017 nats (4 steps) and 0.004 nats (5 steps) above the fine walk's, and their divergences from it are 0.015 and 0.008 nats.
- **Seven steps, which neither walk trains, are not.** The 7-step walk is 0.019 nats behind the 14-step walk. The gap widened from 0.016 to 0.020 by step 30,000 and then held. It is worse than the 5-step walk by 0.013 nats. The objective steers the error at the counts it trains, 4, 5 and 14, and the walks above 10 steps converge, but nothing steers an untrained coarse count, even the count the base model was trained at.
- **Not comparable with SR2-NP-L8-LN0's lines.** The LayerNorm-norm line hooks every layer step and keeps the last state seen at each layer index; on the 14-step walk that is the state halfway through the layer. The resonance line pools walks with different step sizes.
- **KB2 is scored from this log.** The settled perplexity is the mean of the last three evaluations: 50.02, 50.20 and 49.98, a mean of 50.07, against SR2-NP-L8-LN0's 50.09 (§6). The other four calls are read on the CPU at the best checkpoint (§5.5).

### 5.5 Arm KB on the corrected walk, at its best checkpoint

Read on the CPU on 2026-12-13 with `refinement_flow_confirmation.py` (`walks=none knob=4,5,7,10,14,21,28`, the velocity re-encoded), at the best checkpoint, step 31,000, on the 12 batches of §5.1. The checks of §4 pass; the walk at 7 steps equals the model's own forward bit for bit. The outputs are `refinement_flow_confirmation_sr2-np-l8-ln0-kb-vr-best-knob` (`.json`, `_output.txt`) in the arm's results folder, `depth_knob/`. SR2-NP-L8-LN0's rows are its corrected walk at its own best checkpoint, also step 31,000 ([depth_knob_theory/07_The_Check_on_the_Plain_Arm.md](depth_knob_theory/07_The_Check_on_the_Plain_Arm.md)).

| steps | 4 | 5 | 7 | 10 | 14 | 21 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| arm KB, perplexity | 49.37 | 48.96 | 49.63 | 48.68 | 48.67 | 48.75 | 48.81 |
| SR2-NP-L8-LN0, perplexity | 66.70 | 53.42 | 48.58 | 50.27 | 51.02 | 51.40 | 52.35 |
| arm KB above SR2-NP-L8-LN0's trained walk, nats | 0.016 | 0.008 | 0.021 | 0.002 | 0.002 | 0.003 | 0.005 |
| arm KB, kinetic energy | 0.610 | 0.627 | 0.617 | 0.712 | 0.716 | 0.677 | 0.660 |
| SR2-NP-L8-LN0, kinetic energy | 0.389 | 0.619 | 0.774 | 0.856 | 0.837 | 0.771 | 0.735 |

The third row compares each of the arm's walks with SR2-NP-L8-LN0 at 7 steps, the walk it was trained on (48.58).

- **One set of weights, close to the base model at every count but one.** Every walk of the arm from 4 to 28 steps except 7 lies within 0.016 nats of SR2-NP-L8-LN0's trained walk, and from 10 steps up within 0.005. SR2-NP-L8-LN0's own walks at those counts are 0.034 to 0.317 nats off it. At 4 steps the arm walks five layer steps instead of eight, and pays 1.6% in perplexity.
- **It coarsens gracefully; finer walks gain nothing.** The arm's finest walks are level with the base model: 0.002 nats behind it on these batches, and 0.0004 ahead on the validation batches at the same step (§5.4). Two, three or four steps per layer buy nothing measurable over the trained one. The walk is invariant under refinement in the book's sense, every count from 10 steps up within 0.005 nats of the base model's trained walk, but it gains nothing from it ([Two_Kinds_of_Refinement.md](Two_Kinds_of_Refinement.md), §1). KB2 hits by its letter, by 0.0005 nats.
- **The untrained count is a hole.** At 7 steps the arm is 0.021 nats behind the base model, 2.15% in perplexity, and 0.013 nats worse than at 5 steps. These are the misses of KB1 and KB3. Seven is the count SR2-NP-L8-LN0 was trained at; the arm's own walk at it fell behind its 14-step walk through the run (§5.4), and neither walk of the objective visits it. Over the counts it trains, 4, 5 and 14, and over 10, the perplexity falls with the count: by 0.008 nats from 4 to 5, 0.006 from 5 to 10 and 0.0002 from 10 to 14.
- **The kinetic energy fell without a kinetic term.** At 14 steps it is 0.716, against SR2-NP-L8-LN0's 0.837 at 14 and 0.774 at 7. It is KE1's reference: arm KB-KE's kinetic energy at 14 steps must be at most 0.573, 20% below.
- **What the hole is.** A second reading at 6, 8, 9 and 12 steps shows it narrow: the arm is 0.011 nats behind its 14-step walk at 6 steps, 0.019 at 7, 0.0035 at 8, and within 0.002 from 9 up. At 7 steps the divergence from the fine walk is eight times what the theory's interpolation predicts from the trained coarse counts, and larger than at either of them: the interpolation fails on the trained arm ([depth_knob_theory/09_The_Check_on_Arm_KB.md](depth_knob_theory/09_The_Check_on_Arm_KB.md)). A count the knob is to serve has to be drawn in training. A coarse draw over every count from 4 up to the fine count would visit 6 and 7; it raises the cost of the coarse walk, which now averages 4.5 steps. Not tested.
- **What it costs in training.** A step of the branch walks 15 layer steps for the fine walk and 5 or 6 for the coarse one, against 8: 2.56 times the time of a plain step on the same card and setting (§7). On the 80 GB card, where the knob needs layer checkpointing and the plain arm does not, it took 7.8 s per step against SR2-NP-L8-LN0's 2.29. With the branch over the last 10,000 of 32,500 steps, the whole run took about 36 hours against 20.6, 1.7 times as long. A shorter branch, or a cheaper teacher than 14 steps, might cost less; neither is tested.
- **What it buys at inference, and what it does not.** At most three layer steps in eight are saved, at 4 steps, for 1.6% in perplexity, or two in eight at 5 steps for 0.8%. The embedding and the readout do not shrink, so the saving in time is smaller; it is not measured. At the base model's own budget the arm is behind: 2.15% at 7 steps, and 0.55% with its best mix of 5 and 10 steps at eight layer steps (48.85 against 48.58; [part 9](depth_knob_theory/09_The_Check_on_Arm_KB.md) §9.6). So the knob is cheap walks bought for about half a per cent at the full budget: the model coarsens gracefully, and finer walks gain nothing. The choice of count is per model or per batch; the per-token error estimate that would choose it per token is untested.
- **Not claimed as an advantage of the design (decided 2026-12-13).** Transformers trained to drop layers or to exit early also run at fewer layers for a small loss: LayerDrop (Fan, Grave and Joulin, ICLR 2020, [arXiv:1909.11556](https://arxiv.org/abs/1909.11556)) and LayerSkip (Elhoushi et al., ACL 2024, [arXiv:2404.16710](https://arxiv.org/abs/2404.16710)). A transformer trained with this objective is expected to do about as well. None has been trained here, and the comparison is not scheduled. The knob is a property of the trained walk worth knowing, a test of whether the whole stack can be trained to stay one model across step counts, not a capability the conservative core has and a transformer lacks.

### 5.6 Arm KB-KE: the training run

Read from Cell 6's log (`L8_SR2-NP-KB-KE_0.5B_OWT_32500steps_output.txt` in the arm's results folder). The arm is arm KB on the corrected walk with $\lambda E_{\mathrm{kin}}$ added to the fine walk's loss, $\lambda = 0.025$ (§5.2). It ran in two Colab sessions: on an A100 80 GB from step 22,500 to Colab's 24-hour limit, and on an A100 40 GB from the manual checkpoint at step 31,654 to step 32,500, which it reached on 2026-12-14. The second session restored the optimizer, the batch sampler and the draw of coarse counts; its log lines at steps 31,750 to 31,850 equal the first session's to four decimals, so the run is the run without the break. A step took 9.1 s with the evaluations and probes in the first session and 9.5 s in the second, at a peak of 34.9 GB on both cards; arm KB took 7.8 s on a rented A100 80 GB, a different host. No step was skipped, the watchdog stayed silent, the eigensolve needed no retry at any evaluation, and every causality check was clean: the causal probe and the trained leak probe at step 30,000 and the leak monitor at steps 25,000, 30,000 and 32,500. The best evaluation is 48.37 at step 31,000.

Both arms branch from the same checkpoint with the same batch sampler, so every training and evaluation batch is shared. The evaluation walks the fine count. Against arm KB and against SR2-NP-L8-LN0 at 7 steps, every second evaluation and the last:

| step | arm KB-KE, 14 steps | arm KB, 14 steps | SR2-NP-L8-LN0, 7 steps | KB-KE above KB, nats |
| --- | ---: | ---: | ---: | ---: |
| 23,000 | 58.21 | 58.14 | 58.20 | 0.0013 |
| 24,000 | 58.68 | 58.57 | 58.63 | 0.0019 |
| 25,000 | 56.28 | 56.19 | 56.36 | 0.0017 |
| 26,000 | 54.19 | 54.04 | 54.04 | 0.0029 |
| 27,000 | 53.49 | 53.31 | 53.39 | 0.0032 |
| 28,000 | 52.04 | 51.88 | 51.95 | 0.0032 |
| 29,000 | 50.90 | 50.71 | 50.80 | 0.0037 |
| 30,000 | 50.22 | 50.05 | 50.07 | 0.0034 |
| 31,000 | 48.37 | 48.21 | 48.23 | 0.0033 |
| 32,000 | 50.35 | 50.20 | 50.23 | 0.0029 |
| 32,500 | 50.15 | 49.98 | 49.98 | 0.0035 |

- **Behind arm KB at every evaluation, by a fixed amount.** Over all twenty evaluations from step 23,000 the arm is 0.0028 nats behind arm KB on average, with a standard deviation of 0.0006, between 0.0013 and 0.0037. The margin averages 0.0023 nats up to step 25,500 and 0.0030 from step 26,000, with no trend after that. Against SR2-NP-L8-LN0 at 7 steps it is 0.0016 nats behind on average (standard deviation 0.0012, between −0.0014 and 0.0034).
- **Settled at 50.22,** the mean of 50.16, 50.35 and 50.15: 0.31% above arm KB's 50.07 and 0.26% above SR2-NP-L8-LN0's 50.09. KE3 is scored from this (§6).
- **In training, the same picture.** Over the last 1,000 steps the fine walk's language-model loss is 0.003 nats above arm KB's on the same batches, and the coarse walks' 0.001 to 0.002 above. Their divergences from the fine walk are lower, 0.0126 nats at 4 steps and 0.0062 at 5 against arm KB's 0.0146 and 0.0077, but the teacher they follow is worse by more than the divergence saves.
- **The penalty's value fell as training went on.** The fine walk's kinetic energy in training averaged 0.57 over the first 1,000 steps and 0.45 over the last, so $\lambda E_{\mathrm{kin}}$ fell from about 0.014 nats to 0.011. The fine walk pays 0.003 nats of language-model loss against arm KB for it.

The probe, on the 12 batches of §5.1: the gap of each count to the arm's own 14-step walk, in nats, and the kinetic energy at 14 steps of both arms.

| step | 4 | 5 | 7 | 10 | 21 | 28 | KB-KE, kinetic energy at 14 | arm KB, kinetic energy at 14 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 0.020 | 0.008 | 0.015 | −0.001 | 0.003 | 0.005 | 0.517 | 0.680 |
| 26,000 | 0.016 | 0.006 | 0.016 | 0.000 | 0.002 | 0.004 | 0.479 | 0.674 |
| 28,000 | 0.015 | 0.006 | 0.015 | 0.000 | 0.002 | 0.003 | 0.474 | 0.708 |
| 30,000 | 0.012 | 0.005 | 0.016 | 0.000 | 0.002 | 0.003 | 0.467 | 0.714 |
| 32,000 | 0.013 | 0.005 | 0.016 | 0.000 | 0.002 | 0.003 | 0.461 | 0.716 |

- **The kinetic energy fell early and kept falling.** By step 24,000, 1,500 steps after the branch, it was 24% below arm KB's at 14 steps; by step 32,000, 36% below. Arm KB's rose over the same steps.
- **The knob formed as in arm KB.** The gaps at 4 and 5 steps closed from 0.020 and 0.008 nats to 0.013 and 0.005, 0 to 0.002 below arm KB's at each probe, and from 10 steps up the walks are within 0.005 nats of 14 throughout.
- **Seven steps stayed 0.015 to 0.016 nats behind,** where arm KB's gap widened from 0.016 to 0.019 (§5.4).

### 5.7 Arm KB-KE at its best checkpoint

Read on the CPU on 2026-12-14 as arm KB was (§5.5): `refinement_flow_confirmation.py` with `walks=none knob=4,5,7,10,14,21,28`, then `knob=6,7,8,9,12`, the velocity re-encoded, at the best checkpoint, step 31,000, on the 12 batches of §5.1. The checks of §4 pass; the walk at 7 steps equals the model's own forward bit for bit. The outputs are `refinement_flow_confirmation_sr2-np-l8-ln0-kb-ke-best-knob` and `-knob-band` (`.json`, `_output.txt`) in the arm's results folder, `depth_knob/`.

| steps | 4 | 5 | 7 | 10 | 14 | 21 | 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| arm KB-KE, perplexity | 49.48 | 49.09 | 49.64 | 48.84 | 48.84 | 48.93 | 48.98 |
| arm KB, perplexity | 49.37 | 48.96 | 49.63 | 48.68 | 48.67 | 48.75 | 48.81 |
| arm KB-KE above arm KB, nats | 0.0022 | 0.0026 | 0.0004 | 0.0033 | 0.0034 | 0.0036 | 0.0035 |
| arm KB-KE above SR2-NP-L8-LN0's trained walk, nats | 0.018 | 0.010 | 0.022 | 0.005 | 0.005 | 0.007 | 0.008 |
| arm KB-KE, kinetic energy | 0.441 | 0.452 | 0.425 | 0.468 | 0.463 | 0.439 | 0.432 |
| arm KB, kinetic energy | 0.610 | 0.627 | 0.617 | 0.712 | 0.716 | 0.677 | 0.660 |

The gap to each arm's own 14-step walk around the hole, in nats (arm KB's from §5.5):

| steps | 6 | 7 | 8 | 9 | 10 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm KB-KE | 0.0082 | 0.0164 | 0.0028 | 0.0010 | 0.0001 | 0.0002 |
| arm KB | 0.011 | 0.019 | 0.0035 | 0.0016 | 0.0002 | 0.0003 |

- **The walk is about a third straighter at every count.** The kinetic energy is 0.42 to 0.47 at every count, 28% below arm KB's at 4 and 5 steps and 34 to 35% below from 10 up, and nearly flat in the count. The penalty acts on the fine walk; the coarse walks share its weights and follow.
- **It costs every count but 7 about 0.003 nats.** The arm is 0.002 to 0.004 nats behind arm KB at every count but 7, where the two are level, 49.64 against 49.63. From 10 steps up it is 0.005 to 0.008 nats behind SR2-NP-L8-LN0's trained walk, where arm KB is 0.002 to 0.005.
- **The knob has the same shape.** Against its own 14-step walk the arm is 0.013 nats behind at 4 steps (arm KB 0.014), 0.005 at 5 (0.006) and 0.016 at 7 (0.019), with 10 level and 21 and 28 within 0.003. The gaps are up to 0.003 nats smaller, but they shrank from the top: the fine walk lost more to the penalty than the coarse walks did, and no count is better than arm KB's. The perplexity still rises from 5 to 7 steps, by 0.011 nats (arm KB 0.014), and the hole around 7 is as narrow as arm KB's.
- **The deployment mix is worse.** For eight layer steps per token, 5 steps on three inputs in five and 10 on the other two give 48.99, against 49.64 at 7 steps; arm KB's mix gives 48.85 and SR2-NP-L8-LN0's trained walk 48.58.
- **What the penalty cut, and what it bought** ([part 10 of the theory](depth_knob_theory/10_The_Check_on_Arm_KB-KE.md)). The theory check (60 minutes, outputs `depth_knob_theory_sr2-np-l8-ln0-kb-ke-best-reenc` in `depth_knob/`) splits the kinetic energy into the endpoint term and the excess. At 14 steps the penalty cut the excess by 43% and the endpoint term by 25%: the walk is straighter, and a token's net move over layers 1 to 7 is 13% shorter. The coarse walks came closer to the fine one, their divergence from it 15 to 21% lower, most at 7 steps, where Proposition 8 applies exactly, and the walks converge in the count at a higher order, 0.75 against 0.57. Paired over the 12 batches, the gap to 14 steps narrowed by 0.0012 ± 0.0005 nats at 4 steps, 0.0008 ± 0.0002 at 5 and 0.0031 ± 0.0003 at 7. The fine walk they follow lost 0.0034 ± 0.0004 nats, so every count but 7 is worse than arm KB's. Penalising the excess alone (part 5, §5.4) would aim at the first effect without the endpoint term; it is not tested.

## 6. Calls

**Confirmed by the author on 2026-12-11, before the launch,** for a fine count of 14, with the thresholds set after the baseline (§5.1). The knob perplexity is read on the CPU on Cell 6b-7's 12 batches, at the best checkpoint.

| call | prediction | probability |
| --- | --- | ---: |
| KB1 | monotone: arm KB's perplexity does not rise from one count to the next over 4, 5, 7, 10, 14 (each change at most 0.005 nats) | 55% |
| KB2 | the fine walk pays: arm KB's settled perplexity, at 14 steps, is below SR2-NP-L8-LN0's 50.09 | 35% |
| KB3 | the trained count is kept: arm KB at 7 steps is within 1% of SR2-NP-L8-LN0 at 7 steps | 60% |
| KB4 | the cheap end: arm KB's perplexity at 4 steps is at most 0.10 nats above its own at 14 steps | 35% |
| KB5 | beyond the fine count: arm KB at 21 steps is within 0.05 nats of its own at 14 steps | 45% |
| KE1 | arm KB-KE's kinetic energy at 14 steps is at least 20% below arm KB's | 70% |
| KE2 | the penalty buys refinement: arm KB-KE's gap between 4 and 14 steps is smaller than arm KB's | 55% |
| KE3 | at little cost: arm KB-KE's settled perplexity is within 0.5% of arm KB's | 60% |

KB5 stood at 0.01 nats and 60% before the baseline. The objective trains no count above the fine one, and 21 steps are 1.5 times the fine count. The variable-step probe's penalty beyond its trained counts, also at 1.5 times its finest, was still 0.124 nats when it stopped and still falling ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md), §4.2). The threshold is therefore 0.05 nats and the probability lower.

**For the relaunch on the corrected walk (proposed and confirmed by the author on 2026-12-12, before the launch).** The calls above were confirmed for the faulty walk, and the corrected one starts elsewhere ([The_Velocity_Across_a_Change_of_Step.md](The_Velocity_Across_a_Change_of_Step.md), §5; [depth_knob_theory/07_The_Check_on_the_Plain_Arm.md](depth_knob_theory/07_The_Check_on_the_Plain_Arm.md), §7.10). The calls keep the thresholds and the settings (fine count 14, the ramp, $w = 0.3$, $\beta = 1$), so that the fix is the relaunch's only change, and revises three probabilities:

| call | corrected walk at the branch point, nats | threshold | confirmed, faulty walk | corrected walk |
| --- | ---: | --- | ---: | ---: |
| KB1 | 0.021 | at most 0.005 | 55% | 55%, confirmed |
| KB2 | no branch value | below 50.09 | 35% | 40%, confirmed |
| KB3 | no branch value | within 1% | 60% | 60%, confirmed |
| KB4 | 0.235 | at most 0.10 | 35% | 45%, confirmed |
| KB5 | 0.004 | at most 0.05 | 45% | 65%, confirmed |

- **KB2 up.** The teacher starts 0.029 nats behind the trained walk instead of 0.350. On the faulty walk it never closed its gap, but that teacher carried the fault.
- **KB4 up.** On the faulty walk the divergence term took the coarse gap from 0.367 nats to 0.014 in 1,500 steps (§5.3). The corrected coarse walks start 0.235 nats from a better teacher, which is harder to follow.
- **KB5 up.** At the branch point 21 and 14 steps are level, both off the trained count. Training at 14 steers the error there, and 21 steps, 1.5 times 14, then sit where 10 steps sit for the plain arm, 1.43 times its trained count. There they cost 0.021 nats at step 22,500 and 0.034 at the best checkpoint, under the 0.05 threshold.
- **KB1 and KB3 unchanged.** The corrected curve has its minimum at 7, which neither walk trains. Nothing measured so far says where 7 and 10 settle once the fine walk is trained.
- **KE1 to KE3 unchanged,** confirmed by the author on 2026-12-12 for arm KB-KE on the corrected walk ($\lambda = 0.025$), after its launch and before its first evaluation. "Arm KB" in them is the relaunch.

**Scored on 2026-12-13,** KB2 from the training log (§5.4), the others on the CPU at the best checkpoint (§5.5):

| call | reading | threshold | outcome |
| --- | --- | --- | --- |
| KB1 | rises by 0.013 nats from 5 to 7 steps; falls from 4 to 5 (0.008), from 7 to 10 (0.019) and from 10 to 14 (0.0002) | each rise at most 0.005 | miss |
| KB2 | settled at 50.07 | below 50.09 | hit |
| KB3 | 49.63 at 7 steps, against SR2-NP-L8-LN0's 48.58: 2.15% above | within 1% | miss |
| KB4 | 4 steps 0.014 nats above 14 | at most 0.10 | hit |
| KB5 | 21 steps 0.002 nats above 14 | at most 0.05 | hit |

Both misses are at 7 steps, the one count in the range that neither walk of the objective runs. KB2 hits by 0.0005 nats: the fine walk is level with the base model, not better. The model coarsens gracefully, at 1.6% for five layer steps instead of eight, and finer walks gain nothing: the walk is invariant under refinement from 10 steps up, and more steps give nothing back (§5.5).

**KE1 to KE3 scored on 2026-12-14,** KE3 from the training log (§5.6), KE1 and KE2 on the CPU at the best checkpoint (§5.7):

| call | reading | threshold | outcome |
| --- | --- | --- | --- |
| KE1 | kinetic energy at 14 steps 0.463, against arm KB's 0.716: 35% below | at least 20% below | hit |
| KE2 | 4 steps 0.0130 nats above 14, against arm KB's 0.0143: smaller by 0.0012 ± 0.0005 nats, paired over the 12 batches | smaller than arm KB's | hit |
| KE3 | settled at 50.22, against arm KB's 50.07: 0.31% above | within 0.5% | hit |

All three hit, and the penalty does not sharpen the knob. KE1 hits by a wide margin: the walk is a third straighter, at every count. KE3 hits with room: the penalty costs 0.003 nats at the fine walk. KE2 hits for the reason part 5 of the theory gives, and by little. The penalty cut the fine walk's excess kinetic energy by 43%, and the coarse walks came closer to the fine one: their divergence from it fell 15 to 21% ([part 10](depth_knob_theory/10_The_Check_on_Arm_KB-KE.md), §10.3). But the fine walk lost 0.0034 nats to the penalty, more than the 4-step walk's gap gained, so the 4-step walk itself is 0.0022 nats worse than arm KB's. No count is better than arm KB's, the perplexity still rises from 5 to 7 steps, and the finest walks are still no better than the base model (§5.7).

**What each outcome says.**

- **KB1 and KB4 hit.** The step count is a knob, monotone, and its cheap end costs little.
- **KB2 hits as well.** The finer walk is better than the trained model, and the knob gives back as well as saves.
- **KB1 misses.** The consistency objective is not enough to make the walks agree. Arm 2 then shows whether smoothing the flow helps.
- **KB5 hits.** The fine walk is near its limit: one more step per layer changes little.
- **The KE calls** score the kinetic penalty against arm KB alone, since the arms differ in nothing else.

A caveat. With the depth fixed at $T = 7$ after layer 0, the finest walks converge to the flow of the trained field, and that flow need not beat the trained step. More integration time, as in recurrent-depth or equilibrium models, is a different axis, and not tested here.

## 7. Cost

SR2-NP-L8-LN0 ran at 2.29 s per step on an 80 GB A100 without layer checkpointing. Recomputing each layer in backward adds about a third, so about 3 s per step of 8 layer steps.

- **At the fine count of 14 (decided).** A training step walks 15 layer steps for the fine walk and 5 or 6 for the coarse one, about 2.6 times 8: about 7.7 s per step. The 10,000 steps take about 21 hours, plus the evaluations at 14 steps and the probes, so each arm is one Colab session.
- **At a fine count of 21.** A training step walks 22 layer steps for the fine walk and 5 or 6 for the coarse one, about 3.4 times 8: about 10 s per step. Each arm would take about 29 hours, two sessions.

If the session runs short, the fallback is 5,000 steps, to step 27,500, scored against SR2-NP-L8-LN0's evaluations there, in the middle of the decay. The first steps of Cell 6 time the real cost.

**Measured.** Arm KB on an A100 40 GB with layer checkpointing takes 9.18 s per step, evaluations not included: about 25 hours, so two sessions. SR2-NP-L8 took 3.58 s per step on the same card and setting. The ratio of 2.56 matches the 2.6 in layer steps. The step is limited by compute (the card runs a kernel 94–100% of the time; [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md)), so the cost is the layer steps walked, with no overhead to remove. On an 80 GB card, where the knob still needs layer checkpointing, about 8 s per step.

**At 2B tokens.** A 2B run is 130,000 steps; the decay starts at step 84,500 (warmup 5%, stable 60%). On an 80 GB card, at 2.42 s per plain step (SR2-NP-L8-2B, about 87 hours, four sessions) and about 8 s per knob step:

- **The knob over the whole run:** about 290 hours, twelve to thirteen sessions.
- **A plain run to step 84,500, then the knob through the decay** (the screen's design scaled up): about 57 plus 100 hours, seven sessions.
- **A plain run, with the knob over the last 10,000 steps only:** about 81 plus 22 hours, one session more than the plain run.

The screen's probes, every 2,000 steps, show how many steps the knob takes to form at 0.53B; that decides whether the last option can be enough.

Two cheaper teachers change what is trained:
- **A teacher at the trained count of 7.** It walks 8 plus 5 or 6 layer steps, 1.7 times a plain step, but trains only the coarse half of the knob. It is the choice if KB2 misses, that is, if the fine walk does not beat the trained one.
- **The fine walk on one of the two microbatches only.** It walks about 17 layer steps per microbatch on average, 2.1 times a plain step.

The screen runs on SR2-NP-L8-LN0, which has no 2B trunk. SR2-NP-L8-2B applies the projection after every layer step, and the screen does not test the knob with that.
