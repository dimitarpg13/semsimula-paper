# Eight Layers at Four Billion Tokens: SR2-NP-L8-4B and FF14-4B

**What this note is.** The results of SR2-NP-L8-4B, the eight-layer conservative model trained on 4.26B tokens of OpenWebText, beside FF14-4B, the GPT-2 that matches it in depth, width and parameters, trained on the same budget: the perplexities at the three budgets, the calls, how far the layers stay on their flows, the standard diagnostic cells, the reach of the context channels, and the conservativity and causality checks. The plan, the calls' reasoning and the decisions are in [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md) (§4.3); the 2.13B run is in [Eight_Layers_at_Two_Billion_Tokens.md](Eight_Layers_at_Two_Billion_Tokens.md). This note gathers what the 4.26B runs showed, for the book to cite.

**Status (2026-12-25).** SR2-NP-L8-4B ended on 2026-12-22 and FF14-4B on 2026-12-24. GN2 and PA2 miss; GN3 waits for the decay branches of both models. No call was registered on the 4.26B run's flow; its readings are set against the thresholds of the 2.13B run's calls FL1 to FL5 and fail all five. The near-parity conjecture, scored as first set, is restated as what the three budgets show (§3).

**In short.**

- SR2-NP-L8-4B settles at 37.10, 0.954 times SR2-NP-L8-2B (0.047 nats). FF14-4B settles at 35.41. The ratio of the two is 1.048, against 1.045 at 2.13B and 1.118 at 0.53B: the gap to the parameter-matched transformer narrowed from the first budget to the second and held from the second to the third.
- At the end of the peak learning rate the conservative model is ahead of FF14 at every budget, by 8.2%, 16.2% and 17.1%. The decay reverses the order: FF14 gains 0.197, 0.220 and 0.234 nats more than the conservative model in the decay. The lead and the extra decay gain grew by about the same from 2.13B to 4.26B, and the settled ratio stayed.
- **The near-parity conjecture.** As first set, that the gap to the parameter-matched transformer narrows with the tokens, it holds from 0.53B to 2.13B and not from 2.13B to 4.26B. Restated as what the three budgets show: the lead at the end of the stable phase and FF14's extra decay gain grow together with the tokens, and the settled gap stays near 5% instead of closing ([§3](#the-near-parity-conjecture-as-first-set-and-restated)).
- The conservative model's whole gain over the 2.13B run was in place when its decay began: its decay gain is 0.210 nats, against 0.205 at 2.13B.
- At the fixed step of this run, more training moved the layers further from their flows: layers 1 to 7, put on their flows together, are 0.441 nats from the trained model and no longer converge by eight substeps; layer 0 alone costs 2.086 nats and the whole stack 2.216.
- All eight layers pass the conservativity test, and the causality checks are clean.

## Contents

- [1. The runs](#1-the-runs)
- [2. The result at three budgets](#2-the-result-at-three-budgets)
- [3. The calls](#3-the-calls)
- [4. Flow retention](#4-flow-retention)
- [5. The standard cells](#5-the-standard-cells)
- [6. The reach of the context channels](#6-the-reach-of-the-context-channels)
- [7. Conservative and causal](#7-conservative-and-causal)
- [8. What is open](#8-what-is-open)
- [9. Files](#9-files)

## 1. The runs

**SR2-NP-L8-4B** ([index](../../EXPERIMENTS.md#sr2-np-l8-4b)). SR2-NP-L8-2B's model, untied embeddings and 76,594,057 parameters, continued from the 2.13B trunk's full checkpoint at step 82,500 (model, AdamW state and batch sampler) to step 260,000, at the fixed step of the trunk. The schedule keeps its fractions: warmup to 5%, the peak rate of $1.2 \times 10^{-3}$ to step 169,000 (65%), a cosine decay to $6 \times 10^{-5}$ at step 260,000. One session on a rented A100 80 GB: 113.4 hours for the 177,500 steps, about 2.30 s a step. No skipped step; the global gradient norm exceeded 1.0 on 5 of 1,730 logged stable-phase steps and on 18 of 1,820 decay steps, none after step 225,000.

**FF14-4B** ([index](../../EXPERIMENTS.md#ff14-4b)). FF14-2B continued the same way, from its full checkpoint at step 82,500 to step 260,000 with the same schedule: 21.2 hours on the same kind of card, 0.43 s a step, no error and no skipped step.

**The tokens and the pool.** 4.26B tokens (260,000 steps of 32 sequences of 512 tokens), about 56 per parameter. Both runs drew from the 2B pool to step 82,500 and from a 4B pool after it: the 2B pool followed by 2,000,000,000 tokens of the OpenWebText documents after it in the same stream, with the validation set cut out where it turned up (plan §4.3). Each run reads its pool about 1.06 times, as the 2B runs read theirs. The validation file is the ladder's.

## 2. The result at three budgets

The settled value is the mean perplexity of the last three evaluations. The end of the stable phase is the mean perplexity of the last five evaluations up to the start of the decay (steps 19,000 to 21,000, 82,500 to 84,500 and 167,000 to 169,000), and the decay gain is the drop in log-perplexity from it to the settled value, the convention of [Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), §5. The plan note's window of steps 78,000 to 84,000 gives FF14-2B 0.428 and SR2-NP-L8-2B 0.209 nats instead; the table uses the five-evaluation convention throughout.

| reading | SR2-NP-L8, 0.53B | 2.13B | 4.26B | FF14, 0.53B | 2.13B | 4.26B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| settled perplexity | 49.27 | 38.90 | 37.10 | 44.07 | 37.22 | 35.41 |
| end of the stable phase | 59.21 | 47.75 | 45.77 | 64.52 | 56.96 | 55.22 |
| decay gain, nats | 0.184 | 0.205 | 0.210 | 0.381 | 0.425 | 0.444 |

| reading | 0.53B | 2.13B | 4.26B |
| --- | ---: | ---: | ---: |
| SR2-NP-L8 over FF14, settled | 1.118 | 1.045 | 1.048 |
| SR2-NP-L8 over FF14, end of the stable phase | 0.918 | 0.838 | 0.829 |
| FF14's decay gain less SR2-NP-L8's, nats | 0.197 | 0.220 | 0.234 |

- **The gain from tokens.** From 0.53B to 2.13B tokens SR2-NP-L8's log-perplexity fell by 0.236 nats, FF14's by 0.169 and the GPT-2 of its depth and width by 0.125. From 2.13B to 4.26B SR2-NP-L8's fell by 0.047 and FF14's by 0.050. The additive form of plan §4.3 gave the transformer 0.046 for the second doubling, within 0.004 of what FF14 gained.
- **Where the gap is.** The settled ratio is the ratio at the end of the stable phase times the exponential of the difference of the decay gains. The conservative model's lead at the peak rate grew from 0.086 to 0.176 nats in log-perplexity from the first budget to the second, and to 0.188 at the third; FF14's extra decay gain grew from 0.197 to 0.220 and 0.234. Along the 4.26B runs, SR2-NP-L8-4B is below FF14-4B at every evaluation from step 83,000 to 243,000; the two alternate up to step 254,500, and from step 255,500 on FF14-4B is below at every evaluation (plan §4.3). The levels carry the difference between the two notebooks' evaluation batches; the decay gains do not.
- **The longer decay added nothing to the conservative model.** At equal fractions of the schedule its 4.26B run leads the 2.13B run by 0.046 nats at the end of the peak rate (fractions 0.60 to 0.65), by 0.054 from 0.65 to 0.85, by 0.057 to 0.061 from 0.85 to 0.98 and by 0.052 over the last 2%; one window mean carries about 0.01 nats of evaluation noise.
- **The best evaluation is a low draw.** SR2-NP-L8-4B reads 35.65 at step 254,500; a straight-line fit of the evaluation loss over the last tenth of the schedule ends at 36.85, and the best lies about two residual standard deviations (0.018 nats each) below it. FF14-4B's best, 35.36, is at step 259,500.

## 3. The calls

| call | prediction | probability | outcome |
| --- | --- | ---: | --- |
| GN1 | the ratio at 2.13B is at most 1.098 | 55% | hit: 1.045 |
| GN2 | the ratio at 4.26B is at least 0.02 below the ratio at 2.13B | 45% | miss: 1.048 against 1.045 |
| GN3 | on curves fitted over at least four budgets per model, SR2-NP-L8's data exponent exceeds FF14's | 40% | open: needs the 1.01B and 1.50B branches of both models |
| PA1 | the ratio at 2.13B is at most 1.03 | 40% | miss: 1.045 |
| PA2 | the ratio at 4.26B is at most 1.03 | 30% | miss: 1.048 |

GN1 to GN3 were proposed on 2026-12-09 and confirmed by the author on 2026-12-13, before FF14-2B ran. PA1 and PA2 were confirmed on 2026-12-22, after SR2-NP-L8-4B had settled and before FF14-2B's result. A ratio within 0.03 of 1 is a tie at one seed; neither ratio is.

### The near-parity conjecture, as first set and restated

**As first set.** The conjecture was that the conservative core's gap to a transformer of the same width, depth and parameter count narrows as the token budget grows; GN1 to GN3 are its registered predictions. GN1 holds and GN2 misses, so as first set the conjecture holds from the first budget to the second and not from the second to the third. GN3 is open.

**Restated.** The conjecture is restated as what the three budgets show (decided on 2026-12-25). Against a transformer of the same width, depth and parameter count:

1. the conservative core is ahead at the end of the stable phase, by a margin that grows with the token budget: 0.086, 0.176 and 0.188 nats;
2. the transformer takes that lead back in the learning-rate decay, by a margin that grows about as fast: 0.197, 0.220 and 0.234 nats;
3. so, once the budget is past about 2B tokens, the settled gap stays near 5% instead of closing: 11.8%, 4.5% and 4.8%.

What the restatement rests on:

- **One seed per model.**
- **The lead's growth is mostly the first step.** It grew by 0.090 nats from 0.53B to 2.13B and by 0.012 from 2.13B to 4.26B, and one window mean carries about 0.01 nats of evaluation noise (§2).
- **The gap is not a tie.** A gap near 5% is outside the 3% within which one seed would call the two models level.
- **Two budgets past the first are not a trend.** The next tests are the decay branches at 1.01B and 1.50B of both trunks, which also score GN3, and a budget larger than 4.26B.
- **The cause is not separated.** The decay gain follows the gradient noise stored at the peak learning rate, which is smaller per parameter in a stack whose layers share their parameters; whether the remaining gap belongs to the conservative constraint or to that sharing these runs do not say (§8).

## 4. Flow retention

Read on SR2-NP-L8-4B's best checkpoint, step 254,500, with the commands and batches of the 2.13B readings: `template_depth_test.py flowonly=1 mapchange=1` on 2,048 tokens for the gaps, cosines and map changes, and `refinement_flow_confirmation.py` on [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s 24,576 tokens for the penalties. The criteria and their symbols are defined in [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §3.4 and §3.5; the gap $g(1)$ is the trained step's distance from its 16-substep flow, relative to the flow's displacement.

| reading | 0.53B | 2.13B | 4.26B | threshold of the 2.13B call |
| --- | ---: | ---: | ---: | --- |
| median gap at one substep, layers 1 to 7 | 0.092 | 0.111 | 0.121 | FL1: at most 0.15 |
| largest gap at one substep, layers 1 to 7 | 0.255 | 0.725 | 0.871 (layer 7) | FL1: at most 0.40 |
| smallest fitted order, layers 1 to 7 | 2.0 | 0.92 | 0.97 (layer 2) | FL1: at least 1.5 |
| layers 1 to 7 on their flows, at 4, 6 and 8 substeps, nats | 0.061 at 8 | 0.169, 0.181, 0.182 | 0.349, 0.451, 0.441 | FL2: converges; FL3: at most 0.20 |
| layer 0 alone on its flow, 8 substeps, nats | 0.131 | 1.277 | 2.086 | reported beside FL3 |
| the whole stack on its flows, 8 substeps, nats | 0.200 | 1.421 | 2.216 | FL4: below 0.922 |
| smallest cosine between successive steps | 0.79 | 0.56 | 0.25 (layers 6 to 7) | FL5: at least 0.70 |
| median map change, layers 1 to 6 | 0.30 | 0.30 | 0.27 | FL5: at most 0.45 |

- **Layers 1 to 7 no longer keep their flows as a stack.** At 2.13B the stack of their flows converged and stayed within 0.18 nats of the trained model; at 4.26B it reads 0.349, 0.451 and 0.441 nats at 4, 6 and 8 substeps per layer, changes of 0.102 and $-0.011$. One at a time, layers 1 to 7 cost 0.015 to 0.109 nats each (layer 7 the most); together they cost more than their sum, 0.441 against 0.263.
- **Layer 0 moved further from its flow**: 2.086 nats alone, of the whole stack's 2.216. Its input is the embedding and it starts at rest.
- **Successive steps keep their direction through layer 4** (cosines 0.97 to 0.99) and then turn: 0.91, 0.76 and 0.25 from layer 4 to layer 7. The median map change passes; layer 6's is 1.14.
- **Training at several step counts was not used in this run.** The 9,500-step branch of the 2.13B trunk trained at 8, 12 and 16 steps brought the whole stack from 1.406 to 0.461 nats ([The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md)); the author chose the fixed step for the 4.26B run on 2026-12-17 (plan §4.3), so its ratio to FF14-4B carries no change of recipe.

## 5. The standard cells

On the best checkpoint, beside SR2-NP-L8-2B's best (step 126,500) and SR2-NP-L8's at 0.53B (step 31,000), with the settings in `run_settings/sr2_np_l8_4b_diag.py`. No GPT-2 of its depth and width has been trained on 4.26B tokens, so Cell 6b-10 compares the model with the one trained on 2.13B, as for SR2-NP-L8-2B.

| reading | 4.26B | 2.13B | 0.53B |
| --- | ---: | ---: | ---: |
| velocity reset between layers (Cell 6b-7, Gate 1), nats | 2.226 | 1.728 | 1.071 |
| whole-stack refinement at a fixed integration time, 12 steps (Gate 3), nats | 1.181 | 0.442 | 0.282 |
| whole-stack refinement at a fixed integration time, 16 steps (Gate 3), nats | 2.012 | 0.967 | 0.647 |
| direction coherence of successive steps (Cell 6b-10): model, GPT-2 | 0.778, 0.130 | 0.805, 0.130 | 0.833, 0.195 |
| forecast error of the next step (Cell 6b-10): model, GPT-2 | 0.672, 1.382 | 0.641, 1.382 | 0.572, 1.314 |
| perturbation growth per step, perturbation of size 0.01 (Cell 6b-10): model, GPT-2 | 0.977, 0.972 | 0.972, 0.972 | 0.955, 0.979 |
| median stiffness at the endpoint, all layers (Cell 6b-13) | 2.08 | 1.98 | 1.63 |

- **Inertia matters more again**, and the whole stack refines worse again: the loss grows away from as many steps as layers, as at both smaller budgets.
- **The trajectory readings keep their direction** against the transformer: coherence 0.78 against 0.13, forecast error 0.67 against 1.38 (1.41 is the value for unrelated steps). Perturbation growth is 0.977 against 0.972, slightly above it, where the cell's registered direction is at or below.
- **The stiff modes stiffened further**, most in the top layer. The stiffness is $\omega \Delta t$, a stiff mode's frequency times the step; layer 7's median rose from 1.83 to 2.69. The exact integrator handles them; this is a reading of stiffness, not of instability.

## 6. The reach of the context channels

The reach of a channel, as defined in [Upper_Bounds_for_History_Reads.md](../expressivity/Upper_Bounds_for_History_Reads.md) (§5.3 and §6), is the distance beyond which the total weight the channel can put on earlier positions falls below $2^{-24}$, given its decay and the largest content spread measured on 8 windows of 512 validation tokens (`debug/reach_probe.py`, best checkpoint).

| channel | decay | reach, positions | at 2.13B: decay | at 2.13B: reach |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.99981 | 173,161 | 0.9973 | 16,525 |
| 2 | 0.4483 | 49 | 0.4605 | 54 |
| 3 | 0.8598 | 267 | 0.8634 | 271 |
| 4 | 0.9951 | 13,340 | 0.9950 | 13,568 |
| 5 | 0.9860 | 4,154 | 0.9852 | 4,366 |

The longest channel reaches about ten times as far as at 2.13B; the others are unchanged. The reach is a bound, not a measured use: the probe reads windows of 512 tokens.

## 7. Conservative and causal

- **Conservativity** (`conservativity_test_checkpoint.py`, best checkpoint): every layer passes, per token at fixed context, with a Jacobian asymmetry of at most $8.9 \times 10^{-7}$ and a closed-loop work of at most $9.6 \times 10^{-7}$.
- **Causality** (`causality_check_checkpoint.py`, best checkpoint): the future perturbation at five cut points and the batch dependence are exactly 0, and the prefix-only leak tax is $+2.2 \times 10^{-6}$ nats. The in-training leak audits from step 85,000 to 260,000 are clean.

## 8. What is open

- **GN3,** the two models' data exponents, needs the decay branches at 1.01B and 1.50B of both trunks (plan §4.2).
- **Seeds.** Every number here is one seed per model. A tie would need three seeds of each to settle; neither ratio is a tie, but a difference of 0.003 between the ratios at 2.13B and 4.26B is well inside what one seed can show.
- **The decay.** The gap to FF14 at both larger budgets opens entirely in the learning-rate decay. The decay gain follows the gradient noise the optimizer stores, and in a stack whose layers share their parameters that noise is smaller per parameter than in a transformer ([SR2_L1_and_Decay_Noise.md](SR2_L1_and_Decay_Noise.md)). Whether the gap belongs to the conservative constraint or to the sharing is not separated by these runs: no conservative model with separate parameters per layer has been trained at these budgets.
- **Training at several step counts through a whole run,** the repair the flow readings point to, has not been run at any budget beyond the 9,500-step branch.
- **The other Gen 3 arms at 2.13B.** L8-PMX-K16-NP-2B stopped at its screen ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md)); PMX-K16-2B is training ([PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md)); SR2-mix-L8-2B is planned ([SR2_mix_L8_at_2B_and_4B.md](SR2_mix_L8_at_2B_and_4B.md)).

## 9. Files

- SR2-NP-L8-4B results folder: [`…sr2_st260000_pool4000M_L8probe…/`](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_st260000_pool4000M_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/), with the run log, the standard cells, the flow readings (`flow_l8_4b_step254500.json`, `refinement_flow_confirmation_sr2-np-l8-4b-*`) and the conservativity and causality outputs.
- FF14-4B results folder: [`gpt2_baseline_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st260000_pool4000M/`](../../notebooks/conservative_arch/scaleup/results/gpt2_baseline_d384_L8_h6_untied_ff5376_wsd_lr0p0012_st260000_pool4000M/).
- Model cards: [SR2-NP-L8-4B](https://huggingface.co/dimitarpg13/semsimula-ladder-live-owt-d384-l8-none-norc-nophi-sr2-4b), [FF14-4B](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-gpt2-matched-ff14-4b), [FF14-2B](https://huggingface.co/dimitarpg13/semsimula-ladder-owt-d384-gpt2-matched-ff14-2b); the collection [Semantic Simulation — Gen 3: 4B training tokens](https://huggingface.co/collections/dimitarpg13/semantic-simulation-gen-3-4b-training-tokens).
- Plan and calls: [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md), §4.3.
