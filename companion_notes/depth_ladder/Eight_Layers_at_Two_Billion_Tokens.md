# Eight Layers at Two Billion Tokens: SR2-NP-L8-2B

**What this note is.** The results of SR2-NP-L8-2B, the eight-layer conservative model trained on 2.13B tokens of OpenWebText: its perplexity against the GPT-2 references, its calls, how far its layers stay on their flows, the conservativity and causality checks, and the training incidents. The plan, the calls' reasoning and the decisions are in [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md); this note gathers what the run showed, for the book to cite.

**Status (2026-12-25).** The run ended on 2026-12-08 and was scored on 2026-12-08 and 2026-12-09. CP1, CP2 and CP6 hit; CP14 and CP15 miss on FF14-2B's result (2026-12-23); CP3 and CP5 wait for evaluations not yet made. Of the flow-retention calls FL2 and FL3 hit, and FL1, FL4 and FL5 miss. Of the near-parity calls (plan §4.3) GN1 hits and PA1 misses at this budget. The run was continued to 4.26B tokens: [Eight_Layers_at_Four_Billion_Tokens.md](Eight_Layers_at_Four_Billion_Tokens.md).

**In short.**

- SR2-NP-L8-2B settles at 38.90, 0.911 times G2B, the GPT-2 of the same depth, width and tokens (42.69). G2B has 33.7M parameters against SR2-NP-L8's 76.6M. Against FF14, the GPT-2 that also matches its parameters, it is 1.045 times FF14-2B's 37.22, against 1.118 at 0.53B.
- From 0.53B to 2.13B tokens SR2-NP-L8's log-perplexity fell by 0.236 nats, GPT-2's by 0.125.
- At the end of the stable phase SR2-NP-L8-2B was 23% below G2B; the decay gave G2B 0.368 nats and SR2-NP-L8-2B 0.205.
- Layers 1 to 7, put on their flows together, keep the stack 0.182 nats from the trained model and converge. One at a time they no longer keep the high-order agreement they had at 0.53B, and layer 0 has left its flow: the whole stack on its per-layer flow is 1.42 nats away, against 0.20 at 0.53B.
- All eight layers pass the conservativity test, and the causality checks are clean.

## Contents

- [1. The run](#1-the-run)
- [2. The result](#2-the-result)
- [3. The calls](#3-the-calls)
- [4. Flow retention](#4-flow-retention)
- [5. Conservative and causal](#5-conservative-and-causal)
- [6. Training incidents](#6-training-incidents)
- [7. What is open](#7-what-is-open)
- [8. Files](#8-files)

## 1. The run

**The model.** SR2-NP-L8 ([index](../../EXPERIMENTS.md#sr2-np-l8)): the SR2 recipe without the pair force, at eight layers, with untied embeddings, 76,594,057 parameters. Only the step count changes: `LADDER_STEPS = 130_000`, with the warmup-stable-decay schedule scaled with it, so the decay starts at step 84,500. Full checkpoints were kept at steps 40,000 and 59,500 for the decay branches of plan §4.2 (`BRANCH_CKPT_STEPS`). Tag `…nophi_xilive_sr2_st130000_L8probe…`.

**The tokens.** 2.13B, the budget of SR2-2B and G2B, at the ladder's batch of 16 sequences of 1,024 tokens.

**The sessions.** Five Google Colab sessions, from 2026-12-03 to 2026-12-08: on an A100 80 GB, except the second, on a G4 (RTX PRO 6000, 102 GB). About 2.4 s per step on the A100 without layer checkpointing; 130,000 steps at that rate take about 87 hours. The run resumed exactly at each session's start: the optimizer and the batch sampler were restored, so the batches continue as in one uninterrupted run.

## 2. The result

**The settled perplexity**, the mean of the last three evaluations (steps 129,000 to 130,000: 38.81, 39.36 and 38.53), is 38.90. The best evaluation, 37.91, is at step 126,500.

| model | parameters | 0.53B tokens | 2.13B tokens |
| --- | ---: | ---: | ---: |
| SR2-NP-L8 | 76.6M | 49.27 | 38.90 |
| W2 and G2B, GPT-2 at the same depth and width | 33.7M | 48.37 | 42.69 |
| FF14, GPT-2 matched in depth, width and parameters | 76.6M | 44.07 | 37.22 |
| SR2-NP-L8 over the GPT-2 of the same depth and width | | 1.019 | 0.911 |
| SR2-NP-L8 over FF14 | | 1.118 | 1.045 |

- **Against G2B the order reverses with tokens.** At 0.53B SR2-NP-L8 was 1.9% above W2; at 2.13B it is 8.9% below G2B. Its log-perplexity fell by 0.236 nats between the budgets, GPT-2's by 0.125.
- **The size qualification.** G2B has 33.7M parameters, SR2-NP-L8 76.6M. A model with 2.3 times the parameters is expected to gain more from data whatever its architecture, so the reversal alone does not separate architecture from size. FF14 has SR2-NP-L8's width, depth and parameter count, and separates them: trained at 2.13B it settles at 37.22, and SR2-NP-L8-2B is 1.045 times it. FF14 gained 0.169 nats from the tokens, more than GPT-2 and less than SR2-NP-L8, so part of the reversal against G2B is the size (plan §4.3).
- **The decay.** Before the learning-rate decay, over the five evaluations at steps 82,500 to 84,500, SR2-NP-L8-2B's mean perplexity is 47.75, against 61.69 for G2B over the same steps: 23% below it. The decay gain, that mean's log-perplexity less the settled value ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §5), is 0.205 nats for SR2-NP-L8-2B and 0.368 for G2B. At 0.53B the same pattern held against FF14: SR2-NP-L8 was 7 to 10% below it before the decay, and the decay gave FF14 0.381 nats against SR2-NP-L8's 0.184 ([FF14_Parameter_Matched_GPT2.md](FF14_Parameter_Matched_GPT2.md), §6).
- **Against the two-layer core.** SR2-2B, the two-layer conservative core at the same budget, settled at 48.59. Eight layers take 2.13B tokens to 0.80 times that.

## 3. The calls

All confirmed by the author on 2026-12-04, during the run's second session, after session 1's evaluations had been seen and before any checkpoint was read (plan §6 and §4.3).

| call | prediction | probability | outcome |
| --- | --- | ---: | --- |
| CP1 | settles at most 1.02 times G2B, at most 43.54 | 60% | hit: 38.90 |
| CP2 | settles below G2B, below 42.69 | 40% | hit |
| CP3 | on identical held-out tokens, the interval of the ratio to G2B has its upper end at most 1.02 | 50% | open: the same-token evaluation has not been run |
| CP5 | over four budgets, SR2-NP-L8's fitted rate of gain from data exceeds GPT-2's, its interval above zero | 35% | open: needs the decay branches |
| CP6 | every layer passes the conservativity test | 95% | hit (§5) |
| CP14 | settles at most 1.02 times FF14-2B | 35% | miss: 1.045 times FF14-2B's 37.22 |
| CP15 | settles at or below FF14-2B | 20% | miss |
| FL1 | each layer from 1 on is close to its own flow | 55% | miss (§4) |
| FL2 | with layers 1 to 7 on their flows, the stack converges | 85% | hit |
| FL3 | that stack is within 0.20 nats of the trained model | 55% | hit |
| FL4 | the whole stack's penalty stays below SR2-2B's 0.922 nats | 75% | miss |
| FL5 | successive layers keep their direction, and their maps differ by less than half a step | 55% | miss |

The plan's rule for a 4B run, FL1, FL2 and CP1 all hit, is not met. The author decided on 2026-12-09 to run the 4B arm anyway, with its recipe chosen after the branch probes, and on 2026-12-17 chose the fixed step, continued from this run's full checkpoint at step 82,500 (plan §4.3). It ran: [Eight_Layers_at_Four_Billion_Tokens.md](Eight_Layers_at_Four_Billion_Tokens.md).

## 4. Flow retention

Read on the best checkpoint, step 126,500, with the scripts, options and batches of the 0.53B readings (plan §4.3). The criteria C1 and C2 and their symbols are defined in [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §3.4 and §3.5; $\Lambda$ is the set of layers 1 to 7, and $P_{k}(S)$ the penalty, in nats against the trained model, with the layers in $S$ on their flows at $k$ substeps per layer and the others as trained.

| reading | 0.53B | 2.13B | call |
| --- | --- | --- | --- |
| smallest fitted order of the gap's fall, layers 1 to 7 | 2.0 | 0.92 (layer 2); 1.06 and 1.20 at layers 1 and 4 | FL1 needs 1.5 |
| median gap at one substep, layers 1 to 7 | 0.092 | 0.111 | FL1 needs at most 0.15 |
| largest gap at one substep, layers 1 to 7 | 0.255 | 0.725 (layer 7) | FL1 needs at most 0.40 |
| layers 1 to 7 on their flows, at 4, 6 and 8 substeps | 0.061 at 8 | 0.169, 0.181, 0.182 | FL2 converges; FL3 needs at most 0.20 |
| layer 0 alone on its flow, 8 substeps | 0.131 | 1.277 | reported beside FL3 |
| the whole stack on its flow, 8 substeps | 0.200 | 1.421 | FL4 needs below 0.922 |
| smallest cosine of successive displacements | 0.79 | 0.558 (layers 6 to 7) | FL5 needs 0.70 |
| median map change, layers 1 to 6 | 0.30 | 0.302 | FL5 needs at most 0.45 |

- **As a stack, layers 1 to 7 keep their flows.** Put on their flows together they converge, and they keep the model within 0.182 nats of the trained one, about the 0.15 the 0.53B checkpoints' trend forecast ([Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md)).
- **One at a time they do not keep the agreement they had.** At 0.53B every layer's gap fell with the substeps at order 2 to 3; at 2.13B layers 1, 2 and 4 fall at about first order, and layer 7's gap at one substep has grown to 0.725. The flow-gap bound ([The_Flow_Gap_Bound.md](The_Flow_Gap_Bound.md), §6 and §7) reads why on this checkpoint: layer 7's remainder force stays past the explicit kick's stability limit even at half the step, and the gaps of layers 1, 2 and 4 fall slowly at half the step and fast only at a quarter.
- **Layer 0 has left its flow.** On its own it carries 1.277 of the whole stack's 1.421 nats, against 0.131 of 0.200 at 0.53B.
- **Successive layers turn more.** The smallest cosine fell from 0.79 to 0.56, at the last pair of layers; the map change is unchanged.
- **Training at several step counts repairs most of it, mostly in layer 0.** A 9,500-step branch from step 75,000, trained at 8, 12 and 16 steps, brought the whole stack's penalty from 1.406 to 0.461 nats and let the stack refine at 12, 16 and 24 steps, at most 0.085 nats from 8 steps, at a cost of 0.025 nats at 8 steps. Layer 0's penalty fell from 1.311 to 0.313; layers 1 to 7 moved from 0.109 to 0.088 ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md), VB1 to VB5).

## 5. Conservative and causal

- **Conservativity.** On the best checkpoint every one of the eight layers passes the [conservativity test](Causality_and_Conservativity_Checks.md#n-conservativity-test): the antisymmetric part of the force's Jacobian is at most $5.6 \times 10^{-7}$ and the work around closed loops at most $3.3 \times 10^{-6}$, against force norms of 0.03 to 0.16. CP6 hits.
- **Causality.** The causality check on the best checkpoint is clean, The training log's causal probe and trained leak probe were clean at every reading, and the leak monitor at every reading but one, step 85,000, which was not a leak (§6).

## 6. Training incidents

- **One non-finite gradient, at step 59,034** (session 3). The guard skipped the step and training went on. A CPU replay found the cause in the registers' creation readout: its constant shift lets the prefix softmax underflow, the register state collapses, and the next layer's query normalisation and the clamped prefix sum amplify the gradient past the largest float32. The fix, one shift per register row, has been in the trunk since session 4 ([Creation_Readout_Underflow_and_the_NaN_at_Step_59034.md](../training_instabilities/Creation_Readout_Underflow_and_the_NaN_at_Step_59034.md)).
- **A leak alarm at step 85,000 that was not a leak.** The leak monitor's relocation rule, two-sided at $10^{-3}$, fired on a change of $-1.37 \times 10^{-3}$ nats, of the size TF32 rounding produces. On the next checkpoint, step 88,843, the monitor rerun without TF32 reads clean in float32 and in float64 (largest gap $9.5 \times 10^{-6}$ and $2.0 \times 10^{-14}$); it now turns TF32 off and uses a one-sided rule (results in `scaf_relocation_dtype_step88843/` and `scaf_step90000_tf32_off.json`).
- **Session 3's cell output was lost** with the session; its lines were rebuilt from the training log and are marked as rebuilt in the output file.
- **Evaluation under `no_grad`** from session 4, for arms without the pair force: bit-identical, and faster.

## 7. What is open

- **FF14-2B ran** (2026-12-23): settled 37.22, so the ratio fell from 1.118 to 1.045, between the two ends set before it ran (about 1.00 if FF14 gained what GPT-2 gained, 1.118 if it gained what SR2-NP-L8 gained). GN1 hits; CP14, CP15 and PA1 miss. At 4.26B the ratio is 1.048 ([Eight_Layers_at_Four_Billion_Tokens.md](Eight_Layers_at_Four_Billion_Tokens.md)).
- **CP3,** on identical held-out tokens, and **CP5,** which needs the decay branches at 1.01B and 1.50B.
- **The variable-step arm** of the flow-retention test, from scratch or as a decay branch from the probe's checkpoint; the choice waits for the LayerNorm investigation (plan §4.4).
- **The Poisson-mode wells at 2.13B.** At 0.53B the 16 exact wells are worth 7.35% at two layers and 1.46% at eight ([L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md)), mostly as a head start that depth catches up by step 5,000 ([Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md)). At 2.13B, L8-PMX-K16-NP-2B trailed this run from step 8,000 and stopped at its screen ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md)).
- **The tied run,** SR2-NP-L8-T-2B, and its calls CP7 to CP9, still proposed.
- **The 4B arm** ran at the fixed step and settled at 37.10 ([Eight_Layers_at_Four_Billion_Tokens.md](Eight_Layers_at_Four_Billion_Tokens.md)).

## 8. Files

- Results folder: [`…sr2_st130000_L8probe…/`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/), with the training log, the flow readings (`flow_l8_2b_step126500.json`, `refinement_flow_confirmation_sr2-np-l8-2b-*`), the conservativity and causality outputs, and the flow-gap bound's readings.
- Index entry: [SR2-NP-L8-2B](../../EXPERIMENTS.md#sr2-np-l8-2b).
- Model card: [semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-2b](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-2b).
- Plan and calls: [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.3 and §6.
