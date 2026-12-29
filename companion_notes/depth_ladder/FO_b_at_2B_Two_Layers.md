# FO-b at 2B Tokens: the First-Order Twin of SR2-2B

**What this note is.** The plan for FO-b-2B: SR2-2B, the two-layer conservative model with the pair force, trained as a true first-order gradient flow on 2.13B tokens. FO-b-2B was registered with the 2B series on 2026-10-22 as SR2-2B's twin ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §2) and did not run then. This note sets out why it runs now, what the 0.53B pair says, the calls, the cost and the checks done before launch. The same pair at 0.53B tokens is SR2 and FO-b-OWT ([First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §3). The two-layer wells run at the same budget is [PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md).

**Status 2026-12-28: training.** FO-b-2B was launched on the rented A100 80 GB on 2026-12-27, 17:22 UTC, after PMX-K16-2B, and is due to end on 2026-12-29; its calls are scored then. Its first-order twin with wells, FO-b-PMX-K16-2B, is scheduled ([FO_b_PMX_K16_at_2B_Two_Layers.md](FO_b_PMX_K16_at_2B_Two_Layers.md)). The author put FO-b-2B on the card after PMX-K16-2B and before SR2-mix-L8-2B (2026-12-25). The settings file, its dry run and the CPU build are done (§6). The registered calls TL3, TL5 and TL6 carry over as written. **The new calls FD1 and FD2 (§4) were proposed by the agent and confirmed by the author on 2026-12-25, as written, before launch; they are binding.**

---

## Contents

1. [The arm](#1-the-arm)
2. [Why it runs](#2-why-it-runs)
3. [What the 0.53B pair says](#3-what-the-053b-pair-says)
4. [The calls](#4-the-calls)
5. [Cost and queue](#5-cost-and-queue)
6. [Before launch](#6-before-launch)
7. [How the outcomes read](#7-how-the-outcomes-read)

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
| 2.13B tokens | SR2-2B: 48.58 | FO-b-2B: this run | PMX-K16-2B: 43.34 | FO-b-PMX-K16-2B: scheduled |

FO-b-2B gives the third corner at 2B. The fourth, the first-order wells model at 2B, tests the substitution of the wells for the velocity directly; it was scheduled on 2026-12-28 as FO-b-PMX-K16-2B ([FO_b_PMX_K16_at_2B_Two_Layers.md](FO_b_PMX_K16_at_2B_Two_Layers.md)).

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
- **At 2B tokens SR2-2B's references** are 60.54 at the end of its stable phase (steps 82,500 to 84,500), 48.58 settled, and a decay gain of 0.220 nats.

**The learning-rate caveat.** FO-b-OWT ran with the hyperparameters tuned for the second-order arms. Its stall after step 8,000 reads as an optimisation difficulty, so part of the 0.53B gap may be a mismatch of the learning rate ([First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), §5). A run at a learning rate of $8 \times 10^{-4}$ was proposed as a check and has not run. FO-b-2B keeps SR2-2B's learning rate, as the registered calls assume; the check could run beside it at 0.53B tokens, in about 10 hours on a Colab A100. The author has not decided on it.

## 4. The calls

**Registered on 2026-10-22, before any 2B run** ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §2), as written:

| call | prediction | called | what this run scores |
| --- | --- | ---: | --- |
| TL6 | SR2-2B is more than 4.9% better than FO-b-2B at the end | 50% | the whole call |
| TL3 | from step 32,500 to 130,000 the first-order arm's per-layer flow penalty at 16 substeps rises more than its twin's, in both pairs | 55% | the SR2 pair's half |
| TL5 | in both pairs the second-order arm gains more than its first-order twin from step 84,500 to 130,000 | 65% | the SR2 pair's half |
| TL4 | the first-order arms' median direction cosine at layer 0 is at least 0.95 at every snapshot | 70% | FO-b-2B's half |

- **TL6** reads the settled perplexities, the ladder's convention: it hits if FO-b-2B settles above 50.96, which is 1.049 times SR2-2B's 48.58.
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
