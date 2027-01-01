# FO-b at 2B Tokens: the First-Order Twin of SR2-2B

**What this note is.** The plan for FO-b-2B and its result: SR2-2B, the two-layer conservative model with the pair force, trained as a true first-order gradient flow on 2.13B tokens. FO-b-2B was registered with the 2B series on 2026-10-22 as SR2-2B's twin ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §2) and did not run then. This note sets out why it ran, what the 0.53B pair says, the calls, the cost and the checks done before launch (§1 to §7), and then the result and the calls scored (§8 to §10). The same pair at 0.53B tokens is SR2 and FO-b-OWT ([First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §3). The two-layer wells run at the same budget is [PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md).

**Status 2026-12-28: finished.** FO-b-2B settles at 49.84, 2.6% above SR2-2B's 48.59 (0.025 nats), against 4.9% for the same pair at 0.53B tokens. TL6 misses, FD1 hits, FD2 misses, and the SR2 pair's half of TL5 misses (§9). TL3 and TL4 need the flow readings on the snapshots and are not scored. It ran on the rented A100 80 GB from 2026-12-27, 17:22 UTC, in one session of 34.8 hours. The best checkpoint, the nine snapshots, the logs and the code are on the Hub ([model card](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l2-none-norc-sr2-fob-2b)). Its first-order twin with wells, FO-b-PMX-K16-2B, has been running since 2026-12-29 ([FO_b_PMX_K16_at_2B_Two_Layers.md](FO_b_PMX_K16_at_2B_Two_Layers.md)). The registered calls TL3, TL5 and TL6 carried over as written. **The calls FD1 and FD2 (§4) were proposed by the agent and confirmed by the author on 2026-12-25, as written, before launch; they are binding.**

---

## Contents

1. [The arm](#1-the-arm)
2. [Why it runs](#2-why-it-runs)
3. [What the 0.53B pair says](#3-what-the-053b-pair-says)
4. [The calls](#4-the-calls)
5. [Cost and queue](#5-cost-and-queue)
6. [Before launch](#6-before-launch)
7. [How the outcomes read](#7-how-the-outcomes-read)
8. [The result](#8-the-result)
9. [The calls scored](#9-the-calls-scored)
10. [Reading](#10-reading)

---

## 1. The arm

FO-b-2B is SR2-2B with one switch, `FIRST_ORDER_OVERDAMPED = True`, as FO-b-OWT is SR2 with that switch at 0.53B tokens. In a layer step of the first-order model the low-rank stiff modes of $V_{\theta}$ relax exactly, as an exponential decay instead of a damped oscillation; every other force takes the gradient step

$$
h \leftarrow h + \frac{\Delta t^{2}}{2m} f(h) ,
$$

and no velocity exists. The step needs one force evaluation per layer, as the second-order step does; it adds no parameter, and the damping $\gamma$ is unused. The second-order model carries a velocity from one layer step to the next, so each step reads two past states; the first-order step reads one. The definitions and the code are in [Code_Set_First_vs_Second_Order.md](Code_Set_First_vs_Second_Order.md), §1.

Everything else is SR2-2B's:

- two layers, $\Delta t = 4$, the pair force, the five context channels, no attention block; 76,572,110 parameters;
- 130,000 steps of 32 sequences of 512 tokens, 2.13B tokens, from scratch;
- the WSD schedule with a peak learning rate of $1.2 \times 10^{-3}$: warmup to step 6,500, the peak to step 84,500, a cosine decay to step 130,000;
- seed 0, the ladder's 2B-token pool and validation file, a batch of 16 with two accumulation steps, so the two runs see the same batches and are evaluated on the same windows at the same steps;
- the nine snapshots at steps 6,500, 16,500, 32,500, 48,500, 65,000, 84,500, 97,500, 113,500 and 130,000, which the flow calls read.

## 2. Why it runs

**The first-order verdict rests on 0.53B tokens.** On OpenWebText at two layers and 0.53B tokens, the second-order core without wells settles 4.9% below its first-order twin: SR2 at 58.32 against FO-b-OWT at 61.16 (FB2). With Poisson-mode wells the first-order twins are level or slightly ahead, by 0.9% to 1.6%. The series reads this as memory substitution: the second-order advantage is the advantage of a memory, since a second-order step reads two past states and a first-order step one, and where the wells carry at least that memory the advantage disappears ([First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §8). Nothing in the first-order comparison has been measured past 0.53B tokens.

**A 0.53B result did not hold at 2B.** At eight layers the sixteen exact wells settled 0.0147 nats ahead of SR2-NP-L8 at 0.53B tokens. At 2.13B tokens they trailed SR2-NP-L8-2B by 0.0148 nats at the step-25,000 screen, while removing them cost 47% in perplexity ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md), §4). The first-order gap may change with tokens in the same way.

**Three corners of one comparison at 2B.** The comparison crosses the order of the dynamics with the wells. At 0.53B tokens and two layers, with sixteen wells, all four runs exist. At 2.13B tokens SR2-2B and PMX-K16-2B, its twin with wells, have run:

| | second order, no wells | first order, no wells | second order, 16 wells | first order, 16 wells |
| --- | ---: | ---: | ---: | ---: |
| 0.53B tokens | SR2: 58.32 | FO-b-OWT: 61.16 | PMX-K16: 54.24 | FO-b-PM16-PMX16: 53.73 |
| 2.13B tokens | SR2-2B: 48.59 | FO-b-2B: 49.84 | PMX-K16-2B: 43.34 | FO-b-PMX-K16-2B: 45.73 |

FO-b-2B gives the third corner at 2B. The fourth, the first-order wells model at 2B, tests the substitution of the wells for the velocity directly; it ran as FO-b-PMX-K16-2B and settled at 45.73, 5.5% above PMX-K16-2B ([FO_b_PMX_K16_at_2B_Two_Layers.md](FO_b_PMX_K16_at_2B_Two_Layers.md), §8).

**The calls were registered before any 2B run** (2026-10-22), and SR2-2B's half of them waits for this run (§4).

**Why two layers and not eight.** No first-order model has been trained at eight layers at any budget, so an eight-layer first-order run at 2B would have no 0.53B point and no registered calls. It would also cost more than twice as much: about 87 hours at SR2-NP-L8-2B's 2.42 s per step, against about 40 hours here. PMX-K16-2B, read against SR2-2B, will also say whether the eight-layer reversal of the wells is a matter of depth or of tokens. If the wells keep their 0.53B gain at two layers, the reversal belongs to depth, and the first-order question needs an eight-layer answer too.

## 3. What the 0.53B pair says

From the two runs' training logs (the `>>> EVAL` lines), with the same evaluation batches. The difference is FO-b-OWT's validation loss minus SR2's, mean over each window, positive when the first-order model is behind. The 0.53B schedule warms up to step 1,625, holds the peak to step 21,125 and decays to step 32,500.

| steps | phase | first-order minus second-order (nats) |
| --- | --- | ---: |
| 500 to 2,000 | warmup and early peak | −0.022 |
| 2,000 to 4,000 | peak | −0.038 |
| 4,000 to 8,000 | peak | −0.047 |
| 8,000 to 12,000 | peak | −0.008 |
| 12,000 to 16,000 | peak | +0.038 |
| 16,000 to 19,000 | peak | +0.032 |
| 19,000 to 21,000 | end of the peak | +0.029 |
| 21,500 to 25,000 | decay | +0.025 |
| 25,000 to 28,500 | decay | +0.036 |
| 28,500 to 32,500 | decay | +0.048 |

| reading | SR2 | FO-b-OWT |
| --- | ---: | ---: |
| end of the stable phase (mean perplexity, steps 19,000 to 21,000) | 70.73 | 72.80 |
| settled perplexity (mean of the last three evaluations) | 58.32 | 61.16 |
| decay gain (nats) | 0.193 | 0.174 |

- **The first-order model learns faster at first, then falls behind.** It leads to step 8,000, by up to 0.047 nats, and is behind at every evaluation from step 11,000 on.
- **Most of the gap is there before the decay.** At the end of the stable phase the first-order model is 0.029 nats behind (a ratio of 1.029). The decay adds 0.019 nats, because the second-order model gains more in it (0.193 against 0.174), to a settled gap of 0.048 nats (1.049). Against the GPT-2 baselines the conservative models' gap opens entirely in the decay ([Eight_Layers_at_Four_Billion_Tokens.md](Eight_Layers_at_Four_Billion_Tokens.md), §2); here three fifths of it opens before.
- **At 2B tokens SR2-2B's references** are 60.54 at the end of its stable phase (steps 82,500 to 84,500), 48.59 settled, and a decay gain of 0.220 nats.

**The learning-rate caveat.** FO-b-OWT ran with the hyperparameters tuned for the second-order arms. Its stall after step 8,000 reads as an optimisation difficulty, so part of the 0.53B gap may be a mismatch of the learning rate ([First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §5). A run at a learning rate of $8 \times 10^{-4}$ was proposed as a check and has not run. FO-b-2B keeps SR2-2B's learning rate, as the registered calls assume; the check could run beside it at 0.53B tokens, in about 10 hours on a Colab A100. The author has not decided on it.

## 4. The calls

**Registered on 2026-10-22, before any 2B run** ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §2), as written:

| call | prediction | called | what this run scores |
| --- | --- | ---: | --- |
| TL6 | SR2-2B is more than 4.9% better than FO-b-2B at the end | 50% | the whole call |
| TL3 | from step 32,500 to 130,000 the first-order arm's per-layer flow penalty at 16 substeps rises more than its twin's, in both pairs | 55% | the SR2 pair's half |
| TL5 | in both pairs the second-order arm gains more than its first-order twin from step 84,500 to 130,000 | 65% | the SR2 pair's half |
| TL4 | the first-order arms' median direction cosine at layer 0 is at least 0.95 at every snapshot | 70% | FO-b-2B's half |

- **TL6** reads the settled perplexities, the ladder's convention: it hits if FO-b-2B settles above 50.97, which is 1.049 times SR2-2B's 48.59.
- **TL3, TL5 and TL4** were registered for two pairs: SR2-2B with FO-b-2B, and PMX-2B (64 wells) with FO-b-PMX-2B. The second pair is not planned. This run gives the first pair's half of each, reported as such; each call stays open for the second pair. PMX-K16-2B has 16 wells and is not PMX-2B, so it does not stand in for it; the pair with 16 wells has calls of its own ([FO_b_PMX_K16_at_2B_Two_Layers.md](FO_b_PMX_K16_at_2B_Two_Layers.md), §4).
- **TL1 and TL2** take FO-b-2B as one of four arms. TL1 waits for `descent_readout.py` to support SR2; TL2 needs three of the four arms.

**Proposed by the agent and confirmed by the author on 2026-12-25, before launch.** They ask where the gap opens, the question FF14 raised at eight layers. The end of the stable phase is the mean perplexity of the five evaluations at steps 82,500 to 84,500, and the decay gain is the drop in log-perplexity from it to the settled value (the convention of [Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §5).

| call | prediction | called |
| --- | --- | ---: |
| FD1 | FO-b-2B is behind SR2-2B at the end of the stable phase: its mean perplexity over steps 82,500 to 84,500 is above SR2-2B's 60.54 | 75% |
| FD2 | the decay widens the gap: SR2-2B's decay gain, 0.220 nats, exceeds FO-b-2B's | 60% |

FD1 rests on the 0.53B pair, where the first-order model was behind from step 11,000 to the end of the stable phase and the gap held at about 0.03 nats over the second half of the peak. FD2 rests on one difference of 0.019 nats at 0.53B, the size of about two windows' evaluation noise, hence the lower call.

## 5. Cost and queue

- **Speed.** SR2-2B ran at 1.096 s per step with evaluations on an A100 80 GB (from its log's evaluation times, over both sessions). The first-order step needs the same force evaluations; FO-b-OWT ran at 1.055 s per step. So about 1.1 s per step: about 40 hours for 130,000 steps, about USD 63 at the rented card's rate, plus a few hours of flow readings on the snapshots for TL3 and TL4.
- **Queue (the author's decision, 2026-12-25).** On the rented A100 80 GB: PMX-K16-2B, training since 2026-12-25 16:45 UTC and due to end about 2026-12-27; then FO-b-2B, due to end about 2026-12-29; then SR2-mix-L8-2B to its screen at step 25,000.
- **Drive.** The run has its own folder (§6). With the nine snapshots, the 7,500-step grid and a full checkpoint at every new best, as for SR2-2B, about 80 GB.

## 6. Before launch

**Done on 2026-12-25.**

- **Settings.** `scaleup/run_settings/fo_b_2b.py`: SR2's six changes from the notebook's defaults (`REVERSE_CHANNEL = False`, `VPHI_GRAD_PATH = 'live'`, `XI_GRAD_PATH = 'live'`, `LOWRANK_DAMPED_FLOW = True`, `VPHI_ANALYTIC_FORCE = True`, `LAYER_CHECKPOINT = False`), `FIRST_ORDER_OVERDAMPED = True`, SR2-2B's `LADDER_STEPS = 130_000` and nine snapshots, and `EVAL_LAYER_CHECKPOINT = True`, which recomputes the layers during evaluation only and changes no arithmetic.
- **The tag.** The runner's dry run gives `…norc_vplive_xilive_sr2_fob_st130000_L2probe…idt4_lr0p0012_noattn`: FO-b-OWT's tag with `st130000`, a folder of its own, and it matches the settings file's expected tag.
- **The build.** A CPU build through the notebook's Cells 0 to 5b gives 76,572,110 parameters, SR2-2B's count. One training forward and backward pass on two windows of 512 validation tokens is finite: loss 7.5146 and gradient norm 1.067, against 7.5145 and 1.067 for SR2-2B. The built model has `first_order_overdamped = True`; on the same weights, switching it off changes the loss by $5.0 \times 10^{-5}$ nats, so the switch acts, and acts little at initialisation, where the forces are small.

**At launch.**

- The batch must be 16 by 2, as in SR2-2B, or the evaluations are no longer paired: Cell 5 must print `Auto batch: 16 x accum=2`.
- At step 50 the learning rate is $9.23 \times 10^{-6}$, and the training loss is near SR2-2B's 7.6356.
- The first evaluations near SR2-2B's: 850.58, 428.60, 297.13 and 225.66 at steps 500 to 2,000. At 0.53B tokens the first-order model was below SR2 at every evaluation to step 10,500, so values a little below these are expected.
- The settings file must be pushed before the VM's dry run.

## 7. How the outcomes read

The settled ratio of FO-b-2B to SR2-2B against the 0.53B ratio of 1.049:

| outcome | settled ratio at 2.13B tokens | reading |
| --- | --- | --- |
| the gap grows | about 1.06 or more | the velocity is worth more with more tokens; TL6 hits |
| the gap holds | near 1.049 | the 0.53B verdict carries to 2B; TL6 is decided by the noise |
| the gap narrows | about 1.03 | part of the 0.53B gap was early training or the learning rate; TL6 misses |
| the gap closes | below about 1.03 | a tie at one seed: given the tokens, the first-order model does without the velocity |

With one seed, a ratio within about 0.01 of a boundary is read as a tie between the two neighbouring rows. FD1 and FD2 then say whether the gap was made before the decay or in it.

## 8. The result

**The run.** One session of 34.8 hours on the rented A100 80 GB, at 0.964 s per step with the evaluations (a median of 0.94 s over the 50-step intervals that hold none). The batch is 16 by 2, as in SR2-2B; the peak memory is 32.6 GB. The training loss at step 50 is 7.6358, against SR2-2B's 7.6356. No watchdog trigger and no skipped step. The gradient norm before clipping is above the clip of 1.0 at 550 of the 2,600 logged steps (21%, largest 5.62), against 781 (30%, largest 15.01) in SR2-2B. All nine snapshots were saved. The leak monitor is clean at the 25 audits in the log, steps 5,000 to 125,000, and the 13 leak probes on the trained model, one every 10,000 steps, moved no logit at an earlier position. The log read here ends inside the last probe's report at step 130,000, after the final evaluation and snapshot.

**The in-training stiffness monitor recorded nothing,** as on FO-b-OWT: its hook sits on the second-order substep, which the first-order step does not call. The stiffness of the wells is read by the diagnostic cells on the checkpoints instead.

**The settled level.** The conventions are §4's: the end of the stable phase is the mean perplexity of the five evaluations at steps 82,500 to 84,500, the settled value the mean of the last three, and the decay gain the log of their ratio.

| reading | SR2-2B | FO-b-2B | first order minus second (nats) |
| --- | ---: | ---: | ---: |
| end of the stable phase | 60.54 | 62.31 | +0.029 |
| settled perplexity | 48.59 | 49.84 | +0.025 |
| decay gain (nats) | 0.220 | 0.223 | |
| best evaluation, at step 126,500 in both | 47.56 | 48.87 | +0.027 |
| last evaluation | 48.21 | 49.52 | +0.027 |

FO-b-2B's last three evaluations are 49.60, 50.40 and 49.52. Its settled ratio to SR2-2B is 1.026.

**The gap over the run.** The two runs see the same batches and are evaluated on the same windows at the same 260 steps. The difference is FO-b-2B's validation loss minus SR2-2B's, mean over each window, positive when the first-order model is behind:

| steps | phase | first-order minus second-order (nats) |
| --- | --- | ---: |
| 500 to 5,000 | warmup | −0.029 |
| 5,500 to 10,000 | warmup, then peak | −0.054 |
| 10,500 to 20,000 | peak | +0.052 |
| 20,500 to 32,500 | peak | +0.040 |
| 33,000 to 50,000 | peak | +0.035 |
| 50,500 to 65,000 | peak | +0.026 |
| 65,500 to 82,000 | peak | +0.031 |
| 82,500 to 84,500 | end of the peak | +0.029 |
| 85,000 to 95,000 | decay | +0.020 |
| 95,500 to 105,000 | decay | +0.011 |
| 105,500 to 116,000 | decay | +0.017 |
| 116,500 to 130,000 | decay | +0.023 |

By tenths of the decay, from step 84,500 to step 130,000, the gap is 0.023, 0.020, 0.013, 0.009, 0.011, 0.016, 0.019, 0.021, 0.024 and 0.025 nats.

1. **The first-order model again learns faster at first and then falls behind.** It leads at all 18 evaluations to step 9,000, by up to 0.104 nats at step 8,000, and is behind at all 242 evaluations from step 9,500 on. At 0.53B tokens the crossing was at step 11,000.
2. **Before the decay nothing changed with the tokens.** At the end of the stable phase the first-order model is 0.029 nats behind, the same 0.029 as the 0.53B pair at the end of its stable phase.
3. **The decay does not widen the gap.** At 0.53B tokens the decay took the gap from 0.029 to 0.048 nats. Here the gap first falls, to 0.009 nats over the fourth tenth of the decay, and then rises through every later tenth, to 0.025 nats in the last. It settles 0.003 nats below its level at the end of the stable phase.
4. **The settled gap is about half the 0.53B gap:** 0.025 nats against 0.048, a ratio of 1.026 against 1.049.
5. **The training loss says the same.** On the same batches, FO-b-2B's training loss is above SR2-2B's by 0.030 nats over steps 82,500 to 84,500, by 0.010 over steps 95,500 to 105,000 and by 0.025 over the last 4,500 steps. The gap is a difference of fit, not of generalisation.
6. **The gap falls where SR2-2B's gradient is largest.** The median gradient norm before clipping, with the share of the logged steps above the clip:

| steps | SR2-2B | FO-b-2B |
| --- | ---: | ---: |
| 33,000 to 50,000 | 0.45 (2%) | 0.61 (13%) |
| 50,500 to 65,000 | 0.59 (22%) | 0.79 (35%) |
| 65,500 to 84,500 | 1.48 (67%) | 0.90 (40%) |
| 85,000 to 95,000 | 1.80 (71%) | 0.77 (28%) |
| 95,500 to 105,000 | 1.62 (71%) | 0.75 (28%) |
| 105,500 to 116,000 | 1.05 (51%) | 0.71 (20%) |
| 116,500 to 130,000 | 0.53 (14%) | 0.65 (12%) |

Both models grow their gradient at the peak rate, the second-order one more. SR2-2B's steps are clipped most over steps 85,000 to 105,000, where the first-order model closes about two thirds of the gap, and the gap reopens as SR2-2B's gradient falls back. This is one pair of runs and a coincidence in time, not a test.

**The diagnostic cells.** The best checkpoint of each run, step 126,500 in both, read by the ladder notebook's cells ([Ladder_Notebook_Diagnostic_Cells.md](Ladder_Notebook_Diagnostic_Cells.md)). Outputs: [FO-b-2B's](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b-SR2_2B_OWT_diagnostics_output.txt); SR2-2B's cells [6b-7](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/Cell-6b-7_flow_or_maps_L2-SR2-2B_on_OWT_130Ksteps_output.txt) and [6b-13](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/Cell-6b-13_omega_dt_at_endpoint_cross-arm_comp_L2_SR2-2B_on_OWT_output.txt).

| reading | SR2-2B | FO-b-2B |
| --- | ---: | ---: |
| velocity reset between the layers, change in perplexity (cell 6b-7) | +86.9% | 0, it has no velocity |
| the first layer alone, loss above the model's, nats (cell 6b-7) | 2.330 | 3.028 |
| one more layer step than trained, nats (cell 6b-7) | 0.597 | 0.110 |
| the whole stack in 3 steps over the same time, nats (cell 6b-7) | 0.772 | 0.514 |
| the whole stack in 4 steps over the same time, nats (cell 6b-7) | 1.634 | 0.781 |
| stiffness reading at layer 0: median, 95th percentile, largest (cell 6b-13) | 5.00, 6.21, 6.75 | 0.98, 3.42, 7.79 |
| stiffness reading at layer 1: median, 95th percentile, largest (cell 6b-13) | 2.79, 3.99, 6.57 | 0.00, 5.28, 11.59 |

The stiffness of a well's direction is $\omega \Delta t$, the angle a second-order layer step turns along it. **The cell does not read it alike in the two models.** In second order it reads the stiffest direction of each token at each layer, 32,768 readings. In first order it reads every one of the sixteen retained directions of each token, from the relaxation substep, 524,288 readings. So the two medians are not the same quantity.

7. **The stiffness readings do not say that the first-order wells are softer.** The first-order medians, 0.98 and 0.00, are over all sixteen directions; SR2-2B's, 5.00 and 2.79, are over the stiffest. A token's stiffest direction is one sixteenth of the first-order readings. If a token's sixteen readings were independent draws, or if every token's stiffest direction were stiffer than every other reading, the median of the stiffest directions would lie near the 96th or the 97th percentile of all readings: above 3.42 at layer 0 and above 5.28 at layer 1, the 95th percentiles. Read that way the first-order model is softer than its twin at layer 0 and stiffer at layer 1, and its largest reading is larger at both layers. This is an estimate under that assumption, not a measured value: the printed numbers bound the median of the stiffest directions only from below, by the medians of all readings (0.98 and 0.00), and the cell does not print it for a first-order model. At its second layer at least half of the retained directions have no stiffness at all. The series found the same at 0.53B tokens, well by well: the first-order potential is not softer ([Second_Order_Memory_Probes.md](Second_Order_Memory_Probes.md), §6). Its earlier figure of 0.74 against 7.55 set these two unlike readings side by side.
8. **It tolerates a step it was not trained for better than its twin.** One more layer step costs it 0.110 nats against 0.597, and refining the stack into three steps 0.514 against 0.772. Neither model is a flow under refinement: the penalty grows with the number of steps in both. At 0.53B tokens one more layer step cost the first-order model 0.6% in perplexity and three steps over the same time 19.5%; here they cost 11.6% and 67.2%, so with the tokens the first-order model has also moved further from a flow.
9. **Both models at 2.13B tokens need their second layer:** the first layer alone loses 3.03 nats in first order and 2.33 in second.
10. **The pair force is a large part of the first-order step.** The step under $V_\theta$ alone misses the model's step by 0.98 of its length at layer 0 and 0.90 at layer 1; with the pair force added the miss is 0.60 and 0.39, which is the LayerNorm's part (cell 6b-9). SR2-2B has no reading by this cell. The registers are unused, as on every model without the reverse channel (cell 7).

These cells read the best checkpoint only. TL3 and TL4 read the nine snapshots and are not scored by them.

## 9. The calls scored

| call | prediction | measured | outcome |
| --- | --- | --- | --- |
| TL6 | SR2-2B is more than 4.9% better than FO-b-2B at the end: FO-b-2B settles above 50.97 | 49.84, 2.6% above SR2-2B | **MISS** |
| FD1 | FO-b-2B's mean perplexity over steps 82,500 to 84,500 is above SR2-2B's 60.54 | 62.31 | **HIT** |
| FD2 | SR2-2B's decay gain, 0.220 nats, exceeds FO-b-2B's | 0.223 | **MISS** |
| TL5, the SR2 pair's half | the second-order arm gains more than its first-order twin from step 84,500 to 130,000 | 0.220 against 0.223 | **MISS** |
| TL3, the SR2 pair's half | from step 32,500 to 130,000 the first-order arm's per-layer flow penalty at 16 substeps rises more than its twin's | needs the flow reading on FO-b-2B's snapshots | not scored |
| TL4, FO-b-2B's half | the median direction cosine at layer 0 is at least 0.95 at every snapshot | needs the same readings | not scored |

- **TL5's half is inside the noise under every reading, and under none does the second-order arm gain as it did at 0.53B tokens.** By the decay gain of §4, the first-order arm gains 0.003 nats more. From the single evaluation at step 84,500 to the settled value, the reading behind the 0.53B pattern the call names, it gains 0.001 nats more (0.209 against 0.208). Between the single evaluations at steps 84,500 and 130,000 the second-order arm gains 0.0003 nats more (0.2156 against 0.2153). One evaluation of the gap scatters by about 0.003 nats. At 0.53B tokens the second-order arm gained 0.019 nats more. TL5 is a call on both pairs, so with this half missing it cannot hit.
- **FD2 and TL5's half state the same thing** for this pair, and miss together.
- **TL1 and TL2** take this run as one of four arms and need the same snapshot readings.

## 10. Reading

**The outcome sits between two rows of §7.** A settled ratio of 1.026 is within 0.01 of the boundary between "the gap narrows" and "the gap closes", so by §7's rule it is read as either. The first-order model is behind at every evaluation after step 9,000, so within this pair of runs the gap is not noise. Whether 2.6% exceeds the spread between training seeds is not known: no arm of the ladder has been trained on more than one seed.

**The velocity is worth less with more tokens, not more.** TL6's registered sentence was that the core gap grows with training. It halved: 0.048 nats at 0.53B tokens, 0.025 at 2.13B.

**What changed with the tokens is the decay.** The gap at the end of the stable phase is the same at both budgets. At 0.53B tokens the decay added 0.019 nats to it; at 2.13B tokens it took 0.003 away. So at 2.13B tokens all of the settled gap is there before the decay (FD1 hits, FD2 misses). The second-order model's larger gain in the decay, which the series took for a pattern, did not carry to the larger budget.

**Three corners at 2.13B tokens.** Without wells the second-order model leads by 0.025 nats; the sixteen wells lead the second-order model without them by 0.114 nats. The fourth corner, FO-b-PMX-K16-2B, gives the interaction, the order gap without wells minus the order gap with them: 0.057 nats at 0.53B tokens and −0.028 nats at 2.13B tokens, where the first-order model with wells settles 0.054 nats behind its twin ([FO_b_PMX_K16_at_2B_Two_Layers.md](FO_b_PMX_K16_at_2B_Two_Layers.md), §8 and §10). That note also sets this run's early crossing (finding 1 of §8) beside the same kind of episode in the pair with wells, near step 47,000.

**The learning-rate caveat of §3 stands.** Both runs use the learning rate tuned for the second-order arms, and the first-order model's stall repeats here: it sets no new best evaluation from step 8,500 to step 13,500. The check at a lower learning rate has not run.

**Files.** The run's log: [`L2_FO-b_2B_OWT_130Ksteps_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_fob_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_FO-b_2B_OWT_130Ksteps_output.txt); SR2-2B's: [`L2_SR2-2B_OWT_130Ksteps_training_output.txt`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st130000_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/L2_SR2-2B_OWT_130Ksteps_training_output.txt). Every number of §8 and §9 is read from the `>>> EVAL` lines and the step lines of the two logs.
