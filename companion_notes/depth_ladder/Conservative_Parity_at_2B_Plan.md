# A Conservative Model at Parity with GPT-2 at 2B Tokens: Plan

**Status.** Draft plan, 2026-11-28. On 2026-11-29 the author decided to run SR2-NP-L8 at 2B tokens twice, once with untied embeddings and once with tied embeddings (§4.1), and named FF14, a GPT-2 at eight layers and width 384 whose feed-forward layers are 14 times the width instead of 4, as the transformer the L8 runs are compared against: it matches the untied L8 in width, depth, embeddings and total parameters, and therefore also in the parameters between the embedding and the head (§4.1, Appendix A). FF14 at 0.53B tokens ran on 2026-11-29 and settled at 44.07: SR2-NP-L8 is 1.118 times it, so CP16 misses. Before the learning-rate decay SR2-NP-L8 was 7 to 10% below FF14; the transformer gains twice as much from the decay (0.381 nats against 0.184; [FF14_Parameter_Matched_GPT2.md](FF14_Parameter_Matched_GPT2.md), §6). It replaces W512 (width 512, untied), named earlier the same day and dropped before it ran: the author ruled that the comparison keeps the semantic space at 384. The calls written against W512 (CP11 to CP13) were confirmed and are withdrawn unscored with it; the same predictions against FF14 (CP14 to CP16, §6) were proposed with CP1 to CP10. On 2026-12-04, during SR2-NP-L8-2B's second session, the author confirmed CP1 to CP3, CP5, CP6, CP14 and CP15 and the flow-retention calls FL1 to FL5 (§4.3); CP7 to CP9, for the tied run, remain proposed. The runs reverse the decision of 2026-11-25 (no 2B-token runs in the depth series) for these arms only. That decision was taken for the template readings; this plan is about the language model. On 2026-12-01 the author added the flow-retention test (§4.3): two eight-layer runs at 2.13B tokens, one at a single step count and one at several, to decide whether the eight-layer model keeps its near-flow layers with more training.

**The question.** Is a truly conservative language model, at the same depth and width as the matched GPT-2, at least as good as it after 2B training tokens on OpenWebText, and as good as a GPT-2 of the same width, depth and number of parameters (FF14, §4.1)? And if it overtakes GPT-2 there, does the evidence support that it stays ahead at 4B, 6B or 8B tokens?

## Contents

- [1. Where it starts: SR2-NP-L8 at 0.5B tokens](#1-where-it-starts-sr2-np-l8-at-05b-tokens)
- [2. What 2B tokens could give](#2-what-2b-tokens-could-give)
- [3. What a win at 2B would and would not show](#3-what-a-win-at-2b-would-and-would-not-show)
- [4. The arms](#4-the-arms)
- [5. What the claim needs](#5-what-the-claim-needs)
- [6. Proposed calls](#6-proposed-calls)
- [7. Cost and queue](#7-cost-and-queue)
- [8. Before launch](#8-before-launch)
- [9. The link to the template work](#9-the-link-to-the-template-work)
- [10. Why the conservative core comes this close: the context-mixing hypothesis](#10-why-the-conservative-core-comes-this-close-the-context-mixing-hypothesis)
- [Appendix A. Parameter-matched GPT-2 widths](#appendix-a-parameter-matched-gpt-2-widths)

## 1. Where it starts: SR2-NP-L8 at 0.5B tokens

SR2-NP-L8 is the conservative second-order core SR2 without the pair force, at eight layers: SR2-NP's configuration with only the number of layers changed, so the integration step is 1 instead of 4 and the total integration time is the same. It finished on 2026-11-28 (32,500 steps, 0.53B tokens). **Settled 49.27**, the mean of the last three evals.

| model | layers | parameters | settled at 0.5B | ratio to W2 |
| --- | ---: | ---: | ---: | ---: |
| SR2-NP | 2 | 76.4M | 58.51 | 1.210 |
| SR2-NP-L8 | 8 | 76.6M | 49.27 | 1.019 |
| matched GPT-2, W2 | 8 | 33.7M | 48.37 | 1 |

- **Depth.** Against SR2-NP the ratio is about 0.84 at every eval from step 10,000 to the end. The layers share their weights, so depth adds steps, not parameters.
- **Against GPT-2.** L8 led W2 in the stable phase of the schedule (about 0.87 of W2's perplexity at steps 20,000 to 25,000). W2 gained more in the decay and ends 1.9% ahead. The ladder and W2 are evaluated on different batches, so only the settled numbers are compared, not the curves.
- **The best checkpoint is batch-selected.** The best eval, 47.43 at step 31,000, is an easy eval batch: every ladder run dips about 3% at that step (F3.1-NP, SR2-TE, SR2-NP-CFDP, FO-b-PMX-K16-NP). The settled number is the result.
- **Conservative, as measured.** SR2-NP-L8 passes the [conservativity test](Causality_and_Conservativity_Checks.md#n-conservativity-test) on its trained weights in all eight layers: at fixed context, the antisymmetric part of the force's Jacobian is at most $9.1 \times 10^{-7}$ and the loop work at most $4.6 \times 10^{-7}$, the float32 floor, as for SR2-NP in both of its layers ([conservativity_test_output.txt](../../notebooks/conservative_arch/scaleup/results/cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn/conservativity_test_output.txt)). There is no pair force, no reverse channel and no attention. The [causality check](Causality_and_Conservativity_Checks.md#n-causality-check) is clean too (leak tax $+7.3 \times 10^{-7}$).

## 2. What 2B tokens could give

The 2B-token budget is SR2-2B's: 130,000 steps of 32 sequences of 512 tokens, 2.13B tokens. Two models already have both budgets:

| model | settled at 0.5B | settled at 2B | change |
| --- | ---: | ---: | ---: |
| SR2 (2 layers) | 58.32 | 48.58 | −16.7% |
| GPT-2 (8 layers, width 384) | 48.37 | 42.69 | −11.7% |

Three ways to carry L8 from 0.5B to 2B:

| assumption | L8 at 2B | ratio to GPT-2 at 2B |
| --- | ---: | ---: |
| it gains what GPT-2 gained | 43.5 | 1.019 |
| the gap to GPT-2 shrinks as SR2's did | 43.2 | 1.013 |
| it gains what SR2 gained | 41.0 | 0.961 |

The middle row: SR2's log gap to GPT-2 fell from 0.187 at 0.5B to 0.129 at 2B, a factor of 0.69; the same factor on L8's log gap of 0.018 gives 1.013. Parity or better is likely, and a slight loss is possible.

**The decay gain at 2B.** The decay gain (mean log-perplexity over the last evaluations before the decay minus the settled value, in nats) is the same at both budgets for the pair that has both: SR2 0.193 and GPT-2 0.341 at 0.5B, SR2-2B 0.222 and GPT-2-2B 0.369 at 2B (evaluations from step 78,000 to 84,000 before the decay at 84,500), a gap of 0.148 and 0.147 nats. What closed SR2's gap to GPT-2 between the budgets was the stable phase: SR2-2B's ratio to GPT-2-2B at the peak learning rate falls from 1.103 (steps 10,000 to 20,000) to 1.014 (20,000 to 40,000) and 0.976 to 0.981 (40,000 to 84,000). GPT-2 scores at a context of 512 and SR2 on its own evaluation batches, so the levels carry the batch difference of §1; the decay gains do not. For a conservative model against FF14 this means a settled ratio of about the stable-phase ratio times $e^{0.2}$ (FF14's decay gain 0.381 against SR2-NP-L8's 0.184 at 0.5B), so parity needs a lead of about 18% at the peak learning rate. SR2-NP-L8 has 7 to 10% at 0.5B; at two layers the wells added about 10% in the stable phase, which L8-PMX-K16-NP measures at depth ([L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md)).

**The third row is the main reason for the run.** If L8 gains what SR2 gained, it ends below GPT-2 at 2B: a conservative model ahead of a transformer of the same depth and width at the same tokens. If that held at larger budgets, the conservative model would be the better one at 4B, 6B or 8B tokens. Section 3 sets out what it takes to show that.

## 3. What a win at 2B would and would not show

A win at 2B would not by itself show that the conservative model stays ahead at 4B to 8B. Two reasons, both testable.

**3.1 A faster gain is partly the starting point and partly the size.**

- SR2 gained 16.7% against GPT-2's 11.7%, but it started much further behind (1.206 of GPT-2). A model further from its limit has more left to gain.
- L8 has 76.6M parameters, GPT-2 33.7M (14.2M outside the embedding). By the usual rule of thumb of about 20 training tokens per parameter, GPT-2 is past its token-optimal budget at 2B (about 0.7B) and its returns are flattening; L8's is about 1.5B.
- So at 4B to 8B a 76M model is expected to pull away from a 34M one whatever its architecture. A crossover at 2B followed by a widening gap is what a parameter effect alone would produce. It would not show that the conservative dynamics scale better.

The control that separates the two is a parameter-matched GPT-2 at the same width and depth (arm FF14, §4).

**3.2 Two budgets per model are not a trend.** To argue about 4B to 8B, each model needs a fitted curve,

$$
L(D) = E + B D^{-\beta},
$$

with $L$ the validation loss, $D$ the number of training tokens, $E$ the loss the model would reach with unlimited data, and $B$, $\beta$ the size and the rate of the gain from more data. The question is then whether the two models' curves diverge, through a larger $\beta$ or a lower $E$ for the conservative model, or only sit at an offset. A curve needs at least four budgets per model. The schedule makes this cheap (§4.2).

**3.3 What a win would mean, stated carefully.**

- On its own: a conservative model at the same depth and width reaches the transformer's perplexity at 2B tokens and passes it. That is publishable on its own, with the interpretability that comes with the model.
- With the parameter-matched GPT-2 and the fitted curves: the stronger statement about 4B to 8B tokens, backed by evidence rather than extrapolation.
- In every form: the per-step compute is stated, about eight times GPT-2's (§7). A reader will ask what GPT-2 does with the same GPU hours.

## 4. The arms

### 4.1 The main runs

| arm | what | tokens | status |
| --- | --- | ---: | --- |
| SR2-NP-L8-2B | SR2-NP-L8 at 130,000 steps; untied embeddings, as at 0.5B | 2.13B | done 2026-12-08: settled 38.90 ([Eight_Layers_at_Two_Billion_Tokens.md](Eight_Layers_at_Two_Billion_Tokens.md)) |
| SR2-NP-L8-T-2B | the same with tied input and output embeddings (`TIE_EMBEDDINGS = True`, output bias kept), as SR2-NP-T | 2.13B | to run |
| **FF14-2B** | **the comparison for the untied L8:** GPT-2 at 8 layers and width 384 (6 heads of 64) with feed-forward width 5,376 (14 times the width) and untied embeddings, 76,614,144 parameters (1.0003 times the untied L8); W2's recipe otherwise | 2.13B | done 2026-12-23: settled 37.22 (§4.3) |
| FF14 | the same at 32,500 steps | 0.53B | settled 44.07 (2026-11-29) |
| SR2-mix-L8-2B | SR2-NP-L8-2B with the mixture pair force (`VPHI_FIELD = 'mixrff'`), screened at step 25,000; continued to 4.26B tokens from step 82,500 if it passes | 2.13B | planned, calls ML1 to ML4 confirmed 2026-12-23 ([SR2_mix_L8_at_2B_and_4B.md](SR2_mix_L8_at_2B_and_4B.md)) |
| L8-PMX-K16-NP-2B | SR2-NP-L8-2B with the sixteen exact Poisson-mode wells (1.46% below SR2-NP-L8 at 0.53B), screened at step 25,000 with its own rule; continued to 4.26B tokens from step 82,500 if it passes | 2.13B | stopped at its screen 2026-12-25: screen value −0.0148 nats (the wells trail SR2-NP-L8-2B by about 1.5%), LW5 and LW6 missed, LW7 and LW8 lapse; removing the wells costs +47% at step 25,000 and +73% at step 30,000 ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md), §4) |
| FF14-T-2B | FF14 with tied embeddings, 57,315,456 parameters (1.0004 times the tied L8): the comparison for the tied L8 | 2.13B | proposed; the author decides |
| GPT-2-2B | the matched GPT-2 (8 layers, width 384, peak learning rate 1.2e-3): the same width as L8 | 2.13B | done: settled 42.69 |
| W640-2B | GPT-2 at 8 layers and width 640 (10 heads of 64), matched to L8's non-embedding parameters | 2.13B | superseded by FF14 |
| W640 | the same at 32,500 steps | 0.53B | superseded by FF14 |
| W512, W512-2B | GPT-2 at 8 layers and width 512, untied, matched to the untied L8's total | 0.53B, 2.13B | dropped before running |

**Three GPT-2 references, each matching L8 in one respect.**

| reference | matches the untied L8 in | does not match |
| --- | --- | --- |
| GPT-2-2B (width 384, tied) | depth and width, the semantic space of 384 | parameters: 33.7M against 76.6M |
| **FF14-2B (width 384, feed-forward 5,376, untied)** | width, depth, untied embeddings, total parameters (76.61M against 76.59M), the body (37.82M against 38.00M) | the shape of the feed-forward layers (14 times the width, against GPT-2's usual 4) |
| W640-2B (width 640, tied; superseded) | depth, the body (39.4M against about 38.0M) | width; total parameters (71.9M) |
| W512-2B (width 512, untied; dropped) | depth, untied embeddings, total parameters (77.0M against 76.6M) | width; the body (25.2M against about 38.0M) |

**FF14 is the comparison for both L8 runs.** It keeps GPT-2's width of 384, the semantic space L8 works in, and its depth of 8, and widens only the inner layer of each feed-forward block, from 1,536 to 5,376. At width 384 GPT-2's embedding matrices are exactly as large as L8's, so matching the total also matches the parameters between the embedding and the head: 37.82M against L8's 38.00M (FF14 counts its position embedding there; L8 has none). Untied, FF14 matches the untied L8 to 0.03%; tied, the same model matches the tied L8 to 0.04%. If L8 is ahead of FF14, neither the parameter count nor the width explains it. Width 5,373 would match exactly; 5,376 is 14 times 384.

- **What differs is the shape.** A feed-forward 14 times the width is far from GPT-2's usual 4. At a fixed parameter count the shape of a transformer is generally found to matter much less than its size, but 14 lies outside the range usually studied, so FF14 is a parameter control, not a tuned baseline.
- **Why not W512 or W640.** Both change the width. W512 matched the total and not the body; W640 the body and not the total; no width matches both (Appendix A). The author ruled on 2026-11-29 that the comparison keeps the semantic space at 384, so W512 was dropped before it ran and W640 is superseded by FF14, which matches both.
- **GPT-2-2B stays the reference** at L8's width with GPT-2's own shape and size.

**FF14 at both budgets.** FF14 is trained twice, as separate runs: 32,500 steps (0.53B tokens) and 130,000 steps (2.13B, with the branches of §4.2). The 0.53B run is a separate run with the ladder's warmup, like W2, so it pairs with the existing SR2-NP-L8 (49.27). It takes a few GPU hours and runs before either L8 trunk, as the next GPU run after PMX-K16-NP (decided 2026-11-29; setup and build check in [FF14_Parameter_Matched_GPT2.md](FF14_Parameter_Matched_GPT2.md)): it gives the like-for-like comparison at 0.5B at once (CP16), and its settled number places CP14 and CP15 before the 2B runs land. It ran on 2026-11-29: 44.07, and CP16 misses (§6). FF14-T, the tied form, is the matched partner of the tied L8; whether it runs at 2B is the author's decision.

**The parameter match by width (W640, superseded).** L8's untied input and output embeddings hold $2 \times 50{,}257 \times 384$, about 38.6M, parameters, so its body holds about 38M. A GPT-2 block holds $12 d^2$ parameters, so eight blocks match 38M at $d \approx 629$; width 640 gives 39.3M, and about 72M in total with its tied embedding. Width 640 at eight layers stays within the 8-to-16-layer range of the transformer baselines.

**W640 would have served both L8 runs, as FF14 now does.** Tying changes only the embeddings, so the untied and the tied L8 have the same body, and W640 matches both there. In total parameters it sits between them: its embedding is wider (640 against 384), so it holds about 71.9M, against 76.6M untied and 57.3M tied. A GPT-2 matched to the tied L8 in total parameters would need width about 554, which matches neither body nor total of anything else in the plan; it is not run.

**Both embeddings, untied and tied.** The untied input and output embeddings hold $50{,}257 \times 384 = 19{,}298{,}688$ parameters more than tied ones. Tied, L8 holds 57,295,369 parameters (SR2-NP-L8's 76,594,057 less one embedding matrix; to be confirmed by the CPU build). At two layers, tying cost 1.44% (SR2-NP-T 59.35 against SR2-NP 58.51), so it makes parity harder. Both are run:

- **Untied** continues the 0.5B result (49.27) and is the model most likely to reach parity.
- **Tied** treats the embeddings as GPT-2 does, so the two models differ in what sits between the embedding and the head and in nothing else at the ends. It closes part of the parameter gap: 57.3M against 33.7M in total, instead of 76.6M. It does not close the body gap, about 38M against 14.2M; FF14-T, the tied FF14, closes both.
- **The pair shows what the tie costs at depth and with tokens.** The tie's cost has been measured only at two layers and 0.5B tokens.

No tied L8 exists at 0.5B, so the tied run takes the 0.53B branch (§4.2) as well: without it, the tie's cost at 0.5B and eight layers is unknown.

### 4.2 The decay branches

The schedule is warmup, stable and decay (WSD): with `WSD_WARMUP_FRAC = 0.05` and `WSD_STABLE_FRAC = 0.60`, the 130,000-step run warms up to step 6,500, holds the peak learning rate to step 84,500, and decays to step 130,000. A model in the stable phase can be branched: from a trunk checkpoint at step $b$, decay to a total of $T = b / 0.65$ steps, so the branch's decay is the same 35% of its length as in the main runs.

| branch point | total steps | tokens | decay steps |
| ---: | ---: | ---: | ---: |
| 21,125 | 32,500 | 0.53B | 11,375 |
| 40,000 | 61,538 | 1.01B | 21,538 |
| 59,500 | 91,538 | 1.50B | 32,038 |

Every branch point has to fall before step 84,500, where the trunk's decay begins; that holds for any branch total up to 130,000 steps, so every budget up to 2.13B is available from this trunk. With the main run this gives four budgets per model: 0.53B, 1.01B, 1.50B and 2.13B. The 0.53B branch differs from the separate 0.5B run only in its warmup (6,500 steps against 1,625), so it doubles as a check that the separate 0.5B runs can stand in for it. It is optional for L8, whose 0.5B run exists.

**The branches are planned before the trunk is launched.** Saving the trunk at the branch points costs nothing before the run and cannot be done after it: a trunk that has passed a branch point without a snapshot cannot be branched there.

Each model gets the same branches, with the same decay fraction. For GPT-2-2B, the saved checkpoints (steps 25,000, 75,000, 100,000, 125,000) do not include 40,000 and 59,500, and its warmup has to be checked against these step numbers; if they do not fit, its trunk is rerun with snapshots (about 11 hours).


### 4.3 The flow-retention test (decided 2026-12-01)

**The question.** At 0.53B tokens each layer of SR2-NP-L8 lies close to its own flow, and the stack of those flows is a language model $0.20$ nats above the trained one ([../transformer/Depth_Smoothness_GPT2_vs_Conservative.md](../transformer/Depth_Smoothness_GPT2_vs_Conservative.md), §6). Trained four times longer, the two-layer SR2-2B moved away from its flow: its [per-layer flow](The_Per_Layer_Flow_Test.md#n-per-layer-flow) penalty rose from $0.104$ nats at 0.53B to $0.922$ at 2.13B ([Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md)). Does the eight-layer model keep its near-flow layers with more training, or does a near-flow step belong to early training at every depth?

**The arms.** Two eight-layer runs at 2.13B tokens:

- one trained at a single step count: SR2-NP-L8-2B (§4.1), or the Poisson-mode variant L8-PMX-K16-NP at the same budget;
- one trained at several step counts, the number of steps drawn at every optimiser step from $\lbrace 8, 12, 16 \rbrace$ as in K2-L8-R6-VS-CODE, whose refinement penalties fell during training at the smaller budget (book §9.9, paragraph "Variable-step training at eight layers").

**What keeping the flow means.** At the end of each run, and at snapshots along it, every one of the eight layer steps should behave smoothly and consistently with the layers before and after it:

1. each layer's trained step lies close to its own flow (flow gap $0.02$ to $0.26$ from layer 1 on at 0.53B);
2. the stack of the per-layer flows converges, and its limit stays near the trained model ($0.200$ nats at 0.53B);
3. consecutive layers stay consistent: successive steps keep their direction (cosine $0.79$ to $0.96$ at 0.53B) and each layer's map differs from the next one's by a fraction of a step ($0.20$ to $0.37$ at 0.53B).

**These two runs gate the next book release** (decided 2026-12-01): the book is not released again until they have run and been scored. The calls for the fixed-step arm, FL1 to FL5, close this section; the variable-step arm's are proposed before it launches: VD1 to VD6 of [SR2_NP_L8_2B_VS.md](SR2_NP_L8_2B_VS.md), the arm's design note. Until the test is scored the book prints this qualification in red wherever it states the smooth-flow claim (abstract, Summary of Results, introduction, §2, §9.9, §24, conclusion).

**What decides a 4B run (the author, 2026-12-02).** SR2-NP-L8 at 4B tokens runs only if the 2B trunk both keeps its near-flow layers and settles with a good perplexity, around 43. In terms of the calls (the author, 2026-12-04): the 4B run goes ahead if FL1, FL2 and CP1 all hit, that is, every layer from 1 on is close to its own flow, the stack of those flows converges, and SR2-NP-L8-2B settles at most 1.02 times GPT-2-2B's 42.69, at most 43.54. FL3 to FL5 are reported and do not decide it. At two layers the step from 0.5B to 2B took SR2 from 58.32 to 48.58 (−16.7%); the same relative gain would take SR2-NP-L8 from 49.27 to about 41. A 4B run at 260,000 steps takes about 175 hours on an A100 80 GB (8 sessions) and about 290 on a G4.

**The outcome and the decision (2026-12-09).** On SR2-NP-L8-2B's best checkpoint CP1 and FL2 hit and FL1 misses, so the condition above is not met. FL1 misses on layers 1 to 7: layer 7's gap (0.725 against 0.40) and the fitted orders of layers 1, 2 and 4 (0.9 to 1.2 against 1.5). Layer 0, which carries most of the whole-stack penalty, is outside FL1. The author decided to run the 4B arm anyway, expecting training at several step sizes to bring the layers to their flows. Its training is chosen after the two branch probes are read (§4.4, §4.5). A scheme on layer 0 alone addresses the whole-stack penalty but not FL1; FL1 needs layers 1 to 7 trained at several step sizes too, either by §4.4's variable step counts or by the targeted switch on every layer at $k \in \lbrace 1, 2 \rbrace$ (the draw matched to the criteria, [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.6). The flow-gap bound on this checkpoint ([The_Flow_Gap_Bound.md](The_Flow_Gap_Bound.md), §6 and §7) qualifies the second route. Layer 7's remainder is still past the explicit kick's stability limit at half the step, and the gaps of layers 1, 2 and 4 fall slowly at half the step and fast at a quarter, so those layers need a draw that reaches four substeps, at 7/3 evaluations per step against 3/2.

**The second reason: does the gap to FF14 close? (the author, 2026-12-09).** The author expects SR2-NP-L8 to close its perplexity gap to FF14 as the token budget grows, and the 4B run is to answer whether it does. The closing gap is the evidence for the near-parity conjecture, which the book is to set out. Section 3.1 is why the comparison is FF14 and not GPT-2. Against W2 (33.7M parameters) the ratio of settled perplexities went from 1.019 at 0.53B to 0.911 at 2.13B, but a 76.6M model is expected to pull away from a 33.7M one whatever its architecture. FF14 has L8's width, depth and parameter count, so a ratio that falls against it is not a size effect. Against FF14 only the 0.53B point exists: 1.118 (CP16). FF14 is still to be trained at 2.13B tokens (it also scores CP14 and CP15) and at 4.26B.

- **What the 2B point separates.** Between the two budgets SR2-NP-L8 gained 0.236 nats in log-perplexity (49.27 to 38.90) and GPT-2 0.125 (48.37 to 42.69). A Chinchilla-type fit, $L = E + A N^{-\alpha} + B D^{-\beta}$, gives every model the same gain from data whatever its size $N$; fits in the style of Kaplan et al. give a larger model a larger gain. If FF14 gains about what GPT-2 gained, it settles near 38.9 and the ratio falls to about 1.00: L8's larger gain is not a size effect. If FF14 gains what L8 gained, the ratio stays near 1.118. These are the two ends, not predictions.
- **The 4B point and the recipe.** The 4B arm is to be trained at several step sizes (above), so its gap to FF14-4B mixes the budget with the recipe. The branch probes measure the recipe's cost in nats at equal tokens against the trunk (readings 5 of §4.4 and §4.5), which corrects the 4B ratio to first order. Both the raw and the corrected ratio are reported. The author chose the fixed step for SR2-NP-L8-4B on 2026-12-17, continued from the trunk's step-82,500 checkpoint on a rented A100 80 GB, so its 4B ratio carries no recipe and needs no such correction.
- **Both 4B runs can start in the stable phase.** The L8 run continues the chosen probe's full checkpoint (`_step84500_probe_stop.pt`) at the peak learning rate to step 169,000 (0.65 of 260,000) and decays to 260,000. The trunk's full checkpoint at step 82,500, the continuation point kept for this purpose, serves instead if the 4B arm is to switch recipe there. FF14-4B does the same from FF14-2B's full checkpoint at the same step. Their warmup is then 6,500 steps against a fresh run's 13,000, the difference §4.2 accepts for the 0.53B branch. This saves about a third of the L8 run: about 55 to 57 of its 175 A100 hours, before the multi-step scheme's own cost. **FF14-2B must save a full checkpoint at that step (84,500, and 82,500 if the trunk's point is used),** added to its explicit branch steps (§8) before it launches.
- **A 4B-token pool (decided 2026-12-17).** The OpenWebText pool of every run so far holds 2,000,000,000 training tokens, so a 4B run on it would read it about 2.13 times. Both 4B runs read a pool twice as large instead: the 2B pool followed by 2,000,000,000 tokens of the OpenWebText documents after it in the same stream, with the validation set cut out wherever it turns up (`scaleup/debug/extend_owt_pool.py`; Cell 0 `OWT_TRAIN_TOKENS = 4_000_000_000`, tag part `pool4000M`). Each run then reads its pool about 1.06 times, as the 2B runs read theirs. The windows are drawn uniformly with replacement, so a run reaches about 65% of its pool's distinct tokens: about 2.6B of 4B, against about 1.3B of 2B for the 2B runs. SR2-NP-L8-4B draws from the 2B pool to step 82,500 and from the 4B pool after it; FF14-4B, continued from FF14-2B at the same step, is to do the same, which needs the pool option in `colab_matched_gpt2_baseline_openwebtext.ipynb`.
- **The 4B pool as built (2026-12-18).** `openwebtext_train_4000M.npy` holds 4,000,000,000 tokens (file md5 `23778180a0dd7969b3eef0bf0eac7f95`); its build record, `openwebtext_train_4000M.json`, sits next to it in the shared data folder. The new part comes from documents 1,800,000 to 3,650,000 of the stream. The stream lines up: the last 2,000,000 tokens of documents 1,750,000 to 1,799,999 equal the 2026-11-12 rebuild's validation tokens, so the two parts share no document. The validation set of every run did turn up in the new part, once: it is the last 2,000,000 tokens of the stream at document 3,550,000 (stream tokens 4,008,084,400 to 4,010,084,400). That is where a build of the same stream that stops just past 4,002,000,000 tokens and keeps its last 2,000,000 as validation would put it, so the set is the tail of such a build. Those 2,000,000 tokens and 100,000 on each side were cut out, and a second search of the kept tokens found no copy. Without the cut, the 4B runs would have trained on their own validation set.
- **Order, one GPU at a time (the author, 2026-12-09).** The 2B work is finished first. That means the variable-depth training at 2B (the variable-step probe, run and scored 2026-12-09; the targeted-substep probe; and the GPU runs that follow from them, such as a decay branch from step 84,500 with the chosen scheme, §4.4 and §4.5), then FF14-2B with its branch saves. The 4B runs, SR2-NP-L8-4B and FF14-4B, come after and are not yet scheduled.

**Calls on the closing gap, proposed 2026-12-09, confirmed by the author on 2026-12-13, before FF14-2B has run.** The ratio is SR2-NP-L8's settled perplexity over FF14's at the same budget, each model one seed; 0.02 is the plan's parity tolerance.

| call | prediction | probability |
| --- | --- | --- |
| GN1 | the ratio at 2.13B is at most 1.098, 0.02 below the 0.53B ratio of 1.118 | 55% |
| GN2 | the raw ratio at 4.26B is at least 0.02 below the ratio at 2.13B | 45% |
| GN3 | on the fitted curves of §3.2, with at least four budgets per model (the separate 0.53B runs, the branches of §4.2, 2.13B and 4.26B), SR2-NP-L8's data exponent (the rate of the gain from more data) exceeds FF14's | 40% |

GN3 needs the 1.01B and 1.50B branches of both models; with 0.53B, 2.13B and 4.26B alone a three-parameter curve fits exactly and has no test.

**Parity calls, proposed and confirmed by the author on 2026-12-22, before FF14-2B's result.** GN1 and GN2 ask whether the gap narrows. PA1 and PA2 ask whether it is gone, to within what one seed can show. The ratio is as above. Training seeds have not been measured on the GPU ladder, so a ratio within 0.03 of 1 is a tie at one seed.

| call | prediction | probability |
| --- | --- | --- |
| PA1 | the ratio at 2.13B is at most 1.03: FF14-2B settles at 37.77 or above | 40% |
| PA2 | the raw ratio at 4.26B is at most 1.03: FF14-4B settles at 36.02 or above | 30% |

- **The first guess.** Under the additive form $L = E + A N^{-\alpha} + B D^{-\beta}$, the gain from more tokens does not depend on the model's size, so W2's drop from 0.53B to 2.13B tokens, 0.125 nats (48.37 to 42.69), is a first guess for FF14's. FF14 must drop $\ln(44.07/38.90) = 0.125$ nats to tie, so that guess gives a ratio of 1.00.
- **What pushes the ratio up.** FF14 read 6.9 tokens per parameter at 0.53B, against W2's 15.8, so it is the more data-limited of the two and the likelier to gain more from more tokens. Its decay gain at 0.53B was 0.381 nats, against W2's 0.341. Each 0.025 nats that FF14 drops beyond W2 raises the ratio by about 2.5%.
- **At 4.26B.** The same form with $\beta \approx 0.28$ gives the transformer a further 0.046 nats, against SR2-NP-L8's 0.047, so the ratio at 4.26B follows the one at 2.13B. It rises further if FF14 again gains more than W2.
- **A tie decides nothing.** If a ratio lands between 0.97 and 1.03, settling it takes three seeds of each model at that budget: two more of each, about 2 × 87 A100 hours for SR2-NP-L8 and 2 × 18 for FF14 at 2.13B. Whether to run them is decided when the result is in.
- **The other Gen 3 arms at 2B.** SR2-mix-L8 has its calls (ML1 to ML4) and a screen at step 25,000 that decides whether its 2B run continues: [SR2_mix_L8_at_2B_and_4B.md](SR2_mix_L8_at_2B_and_4B.md). So has L8-PMX-K16-NP-2B, the wells without the pair force (LW5 to LW8): [L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md). A model with both the wells and the mixture is not run: beside the wells, the pair force was worth nothing measurable at two layers. SR2-NP-L8-R3 (the series step) and SR2-mix-R3-L8 get theirs against FF14-2B when they are set up.

**SR2-NP-L8-4B, the result (2026-12-22).** The run reached step 260,000 on the A100 80 GB in 113.4 hours of training, with no error and no logged gradient norm above 1 after step 225,000, its last 35,000 steps. Its settled perplexity, the mean of the last three evaluations as on every rung of the ladder, is **37.10** (36.53, 37.29 and 37.47 at steps 259,000, 259,500 and 260,000).

- **The best evaluation is a low draw.** It reads 35.65 at step 254,500. A straight-line fit of the evaluation loss over the last tenth of the schedule ends at 36.85, with a residual standard deviation of 0.018 nats, and the best lies about two of them below the fit.
- **Against SR2-NP-L8-2B.** The 4B run settles at 0.954 times the 2B run's 38.90, 0.047 nats lower in log-perplexity. From 0.53B to 2.13B tokens the gain was 0.118 nats per doubling.
- **The gain was in place before the decay.** The two runs have the same schedule in fractions of their length (warmup to 5%, peak rate to 65%, decay to the end), so they compare at equal fractions. The 4B run's lead in log-perplexity, from window means of the evaluations, is 0.046 nats at the end of the peak-rate phase (fractions 0.60 to 0.65), 0.054 from 0.65 to 0.85, 0.057 to 0.061 from 0.85 to 0.98, and 0.052 over the last 2%; one window mean carries about 0.01 nats of evaluation noise. The decay gain, from the window at 0.60 to 0.65 to the settled value, is 0.209 nats against the 2B run's 0.208. The twice-as-long decay added nothing over the shorter one: the 4B run's whole gain over the 2B run was there when its decay began.
- **Checks at step 260,000.** The causal probe passes; the trained leak probe is clean (the honest perplexity 20.28 against the standard 21.31 on the same targets); scaf is clean.
- **The resonance monitor.** Its share of $\omega \Delta t$ readings above 2 rose through the decay to 55.6% over the last 2% of the run, against 49.1% over the 2B run's last 2%. Neither the evaluations nor the gradient norms show an effect.

**FF14-4B, the result (2026-12-24).** The run continued FF14-2B's full checkpoint at step 82,500 (model, AdamW state and batch sampler) to step 260,000 on the rented A100 80 GB, in 21.2 hours for all cells (0.43 s a step), with no error and no skipped step, and saved both branch checkpoints (steps 169,000 and 260,000). From step 82,500 on it read the 4B pool, as SR2-NP-L8-4B did. Its settled perplexity is **35.41** (35.45, 35.36 and 35.42 at steps 259,000, 259,500 and 260,000); the best evaluation is 35.36, at step 259,500. SR2-NP-L8-4B's 37.10 is 1.048 times it. The results of both 4.26B runs at the three budgets, with SR2-NP-L8-4B's flow readings, standard cells and checks, are gathered in [Eight_Layers_at_Four_Billion_Tokens.md](Eight_Layers_at_Four_Billion_Tokens.md). Its §3 scores the near-parity conjecture as first set and restates it as what the three budgets show: the lead at the end of the stable phase and FF14's extra decay gain grow together, and the settled gap stays near 5%.

| call | measured | |
| --- | --- | --- |
| GN2 | ratio 1.048 at 4.26B against 1.045 at 2.13B, against at most 1.025 | MISS |
| PA2 | FF14-4B 35.41, against 36.02 or above | MISS |

GN3 waits for the decay branches of §4.2.

- **The ratio holds.** SR2-NP-L8's settled ratio to FF14 is 1.118 at 0.53B, 1.045 at 2.13B and 1.048 at 4.26B. From 2.13B to 4.26B tokens FF14 gained 0.050 nats in log-perplexity (37.22 to 35.41) and SR2-NP-L8 0.047 (38.90 to 37.10). The additive form's first guess above (0.046 against 0.047) was right to within 0.004 nats.
- **Where the gap is.** At the peak learning rate the conservative model's lead grew again. The ratio of SR2-NP-L8-4B to FF14-4B, over windows of evaluations, is 0.843 from step 82,500 to 100,000, 0.828 to 130,000 and 0.825 to 169,000; in the decay it is 0.824 to 200,000, 0.868 to 230,000, 0.966 to 250,000 and 1.038 over the last 10,000 steps. Over steps 120,000 to 168,000, the fractions of the 2B run's 60,000 to 84,000, it is 0.826, a lead of 0.191 nats against 0.171 at 2.13B. From the evaluations of steps 156,000 to 168,000 (the fractions of the 2B run's 78,000 to 84,000) to the settled value, FF14-4B gains 0.445 nats and SR2-NP-L8-4B 0.210, so the transformer's extra decay gain grew from 0.219 to 0.235. The lead and the extra decay gain grew by about the same, and the settled ratio stayed. SR2-NP-L8-4B is below FF14-4B at every evaluation from step 83,000 to 243,000; the two alternate up to step 254,500, and from step 255,500 on FF14-4B is below at every evaluation. As at 2B, the levels carry the difference between the two notebooks' evaluation batches (§1); the decay gains do not.
- **Run health.** The largest rise between evaluations is +0.011 nats (step 171,500, early in the decay). The global gradient norm, logged every 200 steps, exceeds 1.0 on 2 of 433 logged steps at the peak rate (at most 1.71) and on 183 of 455 in the decay (at most 2.91, at step 230,400): on every logged step but two from step 228,400, 0.88 of the run, to the end. FF14-2B did the same from step 116,600, 0.90 of its run (at most 1.31), and the evaluations of both kept falling through it.

**FF14-2B, the result (2026-12-23).** The run reached step 130,000 on the rented A100 80 GB in 15.6 hours for all cells, with no error and no skipped step, and saved all six branch checkpoints (steps 21,125, 40,000, 59,500, 82,500, 84,500 and 130,000). It read the ladder's pool in place. Its settled perplexity is **37.22** (37.24, 37.22 and 37.20 at steps 129,000, 129,500 and 130,000), and its last evaluation is also its best. SR2-NP-L8-2B's 38.90 is 1.045 times it.

| call | measured | |
| --- | --- | --- |
| GN1 | ratio 1.045, against at most 1.098 | HIT |
| PA1 | FF14-2B 37.22, against 37.77 or above | MISS |
| CP14 | SR2-NP-L8-2B 38.90, against at most 37.97 | MISS |
| CP15 | SR2-NP-L8-2B 38.90, against at most 37.22 | MISS |

- **Where the gap is.** At the peak learning rate the conservative model is ahead of FF14, and its lead grows with tokens. The ratio of SR2-NP-L8-2B to FF14-2B, over windows of evaluations, is 0.965 from step 10,000 to 20,000, 0.909 to 40,000, 0.865 to 60,000 and 0.843 to 84,000; at 0.53B it was 0.928. The decay of the learning rate then reverses the order. From the evaluations of steps 78,000 to 84,000 to the settled value, FF14-2B gains 0.428 nats, SR2-NP-L8-2B 0.209 and GPT-2-2B 0.369. At 0.53B the two were 0.381 and 0.184. So from 0.53B to 2.13B the conservative model's lead before the decay grew from 0.075 to 0.171 nats, and the transformer's extra decay gain from 0.197 to 0.219. The levels carry the difference between the two notebooks' evaluation batches (§1); the decay gains do not.
- **The tokens.** From 0.53B to 2.13B tokens FF14 gained 0.169 nats in log-perplexity (44.07 to 37.22), SR2-NP-L8 0.236 and GPT-2 0.125. FF14 gained more than GPT-2, as its low count of tokens per parameter suggested (the parity calls above), and less than SR2-NP-L8, so the ratio fell from 1.118 to 1.045.
- **The 0.53B validation file.** Three different files named `openwebtext_val_2M.npy` exist among the project's run folders (md5 `089e55d1…`, `3601b527…` and the ladder's `a4e8b4af…`). FF14 at 0.53B read a pool found by Cell 2's search, so it may have been scored on any of them. Its best checkpoint (step 32,500), scored on each with the notebook's own evaluation (40 batches of 32 windows of 512 tokens, seed 42; `scaleup/debug/gpt2_valfile_check.py`), reads 3.7802 nats on the ladder's file, its logged value to the fourth decimal, against 3.7416 and 3.7869 on the other two (output: `valfile_check_output.txt` in its results folder). So FF14 at 0.53B was scored on the ladder's file, its 1.118 stands, and GN1 hits. GPT-2-2B's best checkpoint (step 130,000) reads 3.7537 on the ladder's file, also its logged value, against 3.7117 and 3.7644 on the other two (`valfile_check_output.txt` in its results folder), so CP1, CP2 and SR2-NP-L8-2B's ratio of 0.911 to it stand on the same file. The files differ by up to 4% in perplexity, so a run whose file is not recorded can be off by that much.
- **For the screens.** With $S_{\mathrm{FF}} = 37.22$ the gap to the 1.03 tolerance is 0.0145 nats, so the wells' screen asks for a lead of 0.0145 nats and the mixture's for 0.029 ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md), [SR2_mix_L8_at_2B_and_4B.md](SR2_mix_L8_at_2B_and_4B.md)).

**What SR2-NP-L8's own checkpoints predict (2026-12-02; [Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md)).** Read on the 0.5B run's checkpoints at steps 1,500, 3,000, 5,000, 22,500 (1,375 steps into the decay, at 97% of the peak rate) and 31,000 (the best checkpoint). The median flow gap of the trained step over layers 1 to 7 reads 0.018, 0.034, 0.043, 0.046 and 0.092: flat from step 5,000 to 22,500. The whole stack is not: the per-layer flow at eight substeps per layer sits 0.003, 0.010, 0.027, 0.123 and 0.200 nats from the trained model, growing in proportion to the steps at peak learning rate (0.0055 nats per 1,000 steps), while layer 0's gap goes from 0.020 to 0.266 and the top three layers' rise by a third to two thirds. SR2-NP-L8 has no counterpart of SR2-2B's early jump (0.079 to 0.486 between steps 16,500 and 32,500, 0.025 per 1,000 steps), but its rate matches SR2-2B's for the rest of that stable phase. Held to step 84,500 and followed by a decay like either run's, the line gives about 0.55 to 0.6 nats at 2.13B tokens, against SR2-2B's 0.92 and 0.20 at 0.53B. So the per-layer criterion (item 1) is the likelier to hold, the whole-stack criterion (item 2) is unlikely to hold at a bound near 0.20, and the variable-step arm carries more of the question. The two criteria are defined exactly, with the analysis of why they part, in [Near_Flow_Criteria.md](Near_Flow_Criteria.md). Its §4.5 splits the penalty between layers: the parts add to within 4 per cent, layer 0 carries 0.131 of the 0.200 nats at the end and three quarters of the growth from step 5,000, and the stack from layer 1 on, the layers item 1 covers, is 0.061 nats from the trained model (about 0.15 on the same trend at 2.13B tokens). Item 2 read on layers 1 on, with layer 0 reported beside it, is the form that note proposes.

**The calls for the fixed-step arm (confirmed by the author, 2026-12-04).** FL1 to FL5 are read on SR2-NP-L8-2B's best checkpoint, the one with the lowest validation perplexity, as step 31,000 was for SR2-NP-L8 at 0.53B, with the scripts, options and batches of the 0.53B readings: `template_depth_test.py flowonly=1 mapchange=1` for the flow gaps, the cosines and the map changes ([Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md), §3), and `refinement_flow_confirmation.py` on [Cell 6b-7](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s batches for the penalties, with `flowlayers=` for a set of layers ([Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.5). The criteria C1 and C2 and their symbols are defined in Near_Flow_Criteria.md, §3.4 and §3.5. Throughout, $\Lambda = \lbrace 1, \dots, 7 \rbrace$, the layers from 1 on.

- **FL1, C1 on $\Lambda$:** every layer of $\Lambda$ has a fitted order $p_{\ell} \ge 1.5$, and over $\Lambda$ the median of $g_{\ell}(1)$ is at most 0.15 and the largest at most 0.40.
- **FL2, C2's convergence part on $\Lambda$:** $\lvert P_{8}(\Lambda) - P_{6}(\Lambda) \rvert \le 0.01$ and $\lvert P_{6}(\Lambda) - P_{4}(\Lambda) \rvert \le 0.02$ nats.
- **FL3, C2's level on $\Lambda$:** $P_{8}(\Lambda) \le 0.20$ nats. Layer 0's penalty alone, $\pi_{0}$, is reported beside it.
- **FL4, the whole stack:** $P_{8} \lt 0.922$ nats, SR2-2B's penalty at 2.13B tokens.
- **FL5, consecutive layers:** the smallest cosine between successive layers' displacements is at least 0.70, and the median map change of layers 1 to 6 is at most 0.45.

| call | in words | SR2-NP-L8 at 0.53B | probability |
| --- | --- | --- | ---: |
| FL1 | each layer from 1 on is close to its own flow | orders 2.0 to 3.0; median gap 0.092, largest 0.255 | 55% |
| FL2 | with layers 1 to 7 on their flows, the stack converges | the whole stack converged at every checkpoint; layers 1 to 7 read at 8 substeps only | 85% |
| FL3 | that stack is within 0.20 nats of the trained model | 0.061 nats; about 0.15 on the trend to 2.13B | 55% |
| FL4 | the whole stack's penalty stays below SR2-2B's | 0.200 nats; 0.55 to 0.6 on the trend | 75% |
| FL5 | successive layers keep their direction, and their maps differ by less than half a step | smallest cosine 0.79; median map change 0.30 | 55% |

The same readings on the run's snapshots along training are reported, not scored. The calls were confirmed after session 1's evaluations, which the training log prints, had been seen (best 54.00 at step 31,000, at the peak learning rate), and before any checkpoint of the run was read.

### 4.4 The variable-step branch probe (agreed 2026-12-08)

**Why.** SR2-NP-L8-2B's best checkpoint misses FL1 and FL5. From layer 1 on, three layers' gaps fall at fitted orders 0.9 to 1.2, and layer 7's trained step lies 0.73 of its flow's displacement away from that flow. The whole stack's per-layer flow at four substeps per layer sits about 2 nats from the trained model, against 0.20 at 0.53B. At 0.53B that distance grew in proportion to the steps taken at the peak learning rate (§4.3; [Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md)). The variable-step arm of §4.3 asks whether training at several step counts keeps the flow from the start, and costs about 130 A100 hours. This probe asks a cheaper question first: does training at several step counts pull an already-drifted trunk back, and what does it cost at the trained step count? It does not replace the arm.

**What runs.**

- **Start.** The trunk's full checkpoint at step 75,000: weights, AdamW state and batch sampler, from Cell 1's grid of one checkpoint every 7,500 steps. The trunk is then in its stable phase, at the peak learning rate $1.2 \times 10^{-3}$.
- **Training.** Steps 75,000 to 84,500, the end of the stable phase, with Cell 0's `VARIABLE_STEP_COUNTS = (8, 12, 16)`. Every optimizer step draws the step count $N$ from $\lbrace 8, 12, 16 \rbrace$ and walks $N$ steps of $T / N$ over the same time $T = 8$. Step $j$ uses trained layer $\min(\lfloor jL/N \rfloor, L - 1)$ (Cell 6b-7's hold policy). Everything else is the trunk's. `LADDER_STEPS = 130_000` keeps the learning rate at every step equal to the trunk's. The restored batch sampler makes every training and evaluation batch the trunk's, and the draw of $N$ has its own generator. Evaluation runs at $N = 8$, so each evaluation pairs with the trunk's at the same step.
- **Stop.** `PROBE_MAX_STEPS = 84_500` saves a full checkpoint, `_step84500_probe_stop.pt`; `SNAPSHOT_STEPS = [80_000]` adds a weights snapshot. The trunk has a weights snapshot at step 84,500.
- **Memory.** `LAYER_CHECKPOINT = True`; the trunk ran with False. Cell 5's batch probe measures a step at $N = 8$. A step at $N = 16$ holds twice the activations, about 86 GB at the trunk's split of 16 sequences times 2. Layer checkpointing recomputes each layer's forward in the backward pass, with the same arithmetic.
- **Integrator.** The trunk's, with its float64 SVD solve. Route 3 is left out of this run, for two reasons. It changes the gradient: the cosine to the current gradient is 0.969 with the live operator ([Training_Step_Optimization_Roadmap.md](../productization/Training_Step_Optimization_Roadmap.md), §4). And at 2B the stiffest modes reach $\omega \Delta t = 6.55$ ([Cell 6b-13](Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-13), layer 7). The series integrates the half step, so this is $\omega \tau = 3.27$, just past the 3.07 that the bound gives 20 terms. The bound asks for about 22 to 24 terms ([route3_design/03](../productization/route3_design/03_The_Flow_as_a_Series_on_the_Factor_Space.md), §3.6). The independent check already reaches the float32 floor with 20 terms at $\omega \tau = 4$ ([route3_design/06](../productization/route3_design/06_Verification_and_Cost.md), §6.3). The cost of the extra terms is not measured. So the stiffness alone does not rule route 3 out at 2B; the change of gradient is the reason it stays out of this probe.
- **Folder.** The tag gains `vs8-12-16`, so the run writes to its own folder. The trunk's step-75,000 file is copied there under the new prefix before Cell 2 runs; Cell 1d stages only schedule branches.

**Readings.** On the CPU, on the probe's step-84,500 checkpoint and on the trunk's step-84,500 snapshot, with FL's scripts and Cell 6b-7's batches:

1. **Gate 3 as trained** at 8, 12, 16 and 24 steps: the log ratio of the perplexity at $N$ steps to that at 8. Script: `refinement_flow_confirmation.py OUT FOLDER owt ckpt=… micro=1 factors=1,1.5,2,3 walks=trained detach`.
2. **The whole stack's per-layer flow**, $P_{k}$ at $k = 2, 4, 8$ substeps per layer: the same script with `factors=1,2,4,8 walks=flow`.
3. **Per layer:** gaps, fitted orders, successive cosines and map changes (`template_depth_test.py flowonly=1 mapchange=1`), scored as FL1 and FL5 are.
4. **Where the penalty sits:** layer 0 alone and layers 1 to 7 on their flows at 8 substeps, the others as trained (`walks=none sub=8 flowlayers=0/1-7`). On the trunk's best checkpoint layer 0 alone costs 1.277 nats and layers 1 to 7 together 0.182, so this reading tells whether variable steps repair layer 0, the rest, or both.
5. **The paired cost:** over the ten evaluations at steps 80,000 to 84,500, the mean of the log ratio of the probe's perplexity to the trunk's at the same step, with its standard deviation. The first 5,000 steps are the adaptation, reported and not scored.

Cell 6's own refinement probe, Gate 3 on Cell 6b-7's batches at $N = 8, 12, 16, 24, 32$ every 2,000 steps, gives the course over the 9,500 steps. It is reported, not scored.

**Calls, proposed 2026-12-08, not yet confirmed.** For reference, the trunk's best checkpoint has Gate 3 penalties 0.44, 0.97 and 2.60 nats at $N = 12$, 16 and 24.

| call | prediction | probability |
| --- | --- | ---: |
| VB1 | at step 84,500 the probe refines inside its trained counts: Gate 3 penalty at most 0.05 nats at both N = 12 and N = 16 | 70% |
| VB2 | it also refines beyond them: Gate 3 penalty at N = 24 at most 0.20 nats | 45% |
| VB3 | its whole-stack per-layer flow comes closer: P8 at most half the trunk's at step 84,500 | 55% |
| VB4 | the cost at N = 8 is small: paired mean difference over the evaluations at steps 80,000 to 84,500 at most +0.03 nats | 55% |
| VB5 | FL1 holds on the probe's step-84,500 checkpoint | 30% |

**Scored on 2026-12-09; the author confirmed the calls on 2026-12-10, after the scores.** VB1, VB2, VB3 and VB4 hit, VB5 misses. The readings, the per-layer table and what they say are in [The_Variable_Step_Branch_Probe.md](The_Variable_Step_Branch_Probe.md).

- **VB1 hits:** the Gate 3 penalties at $N = 12$ and 16 are −0.027 and −0.014 nats; the trunk at step 84,500 reads 0.284 and 0.717.
- **VB2 hits:** 0.085 nats at $N = 24$, against the trunk's 2.288.
- **VB3 hits:** $P_{8}$ is 0.461 nats against the trunk's 1.406, 0.33 times it. Layer 0's share falls from 1.311 to 0.313 nats, layers 1 to 7's from 0.109 to 0.088.
- **VB4 hits:** +0.0247 nats (sd 0.0036, ten evaluations).
- **VB5 misses:** layer 2's fitted order is 1.35 and the median gap over layers 1 to 7 is 0.162. The largest, layer 7's, is 0.395 and passes. FL5's two parts both hold on the probe (smallest cosine 0.714, median map change 0.230), against a smallest cosine of 0.643 on the trunk at the same step.

Under the rule below the outcome is the first case: the author chooses between a variable-step decay branch from the probe's step 84,500 and the arm of §4.3. The author deferred the choice on 2026-12-10 until the LayerNorm investigation ([../layernorm/README.md](../layernorm/README.md)) reports. Its plain arm takes the projection off layers 1 to 7, the layers where VB5 misses. If that arm holds, the 2B variable-step model is built on it, and only a run from the start can do that: the decay branch would continue a model trained with the projection at every layer.

**What follows.** If VB1 and VB4 hit, variable steps repair the drift cheaply, and a variable-step decay branch from step 84,500 to 130,000 (45,500 steps) gives a 2B variable-step model to score against FL1 to FL5 and CP1, at about half the cost of the arm of §4.3; the author chooses between the two. If VB1 hits and VB4 misses, refinement has a price at this budget; the arm of §4.3 tells whether the price comes from branching late. If VB1 misses, 9,500 steps do not pull the trunk back, and the arm of §4.3 remains the test.

**Cost, estimated.** A mean step count of 12 costs about 1.5 times a step at $N = 8$ (K2-L8-R6-VS-CODE: 5.5 s per step against its parent's 3.65; [Code_Depth_Runs.md](Code_Depth_Runs.md), §8). Layer checkpointing adds roughly a quarter to a third. That gives about 4.5 to 5 s per step against the trunk's 2.4, or 12 to 13 hours with the evaluations: one A100 80 GB session. To be timed at launch.


### 4.5 The targeted-substep branch probe (agreed 2026-12-08; runs after §4.4)

**Why.** On SR2-NP-L8-2B's best checkpoint the whole stack's departure from its per-layer flow sits in layer 0. With one layer on its flow at 8 substeps and the others as trained, layer 0 alone costs 1.277 nats, and layers 1 to 7 cost 0.008 to 0.047 each and 0.182 together. Layer 0 is different by construction: its input is the embedding, inside the LayerNorm sphere, and it starts at rest ([The_Flow_Gap_Bound.md](The_Flow_Gap_Bound.md), §8; [Near_Flow_Criteria.md](Near_Flow_Criteria.md), §4.5). The variable-step probe of §4.4 trains every layer at several step sizes. This probe trains only layer 0 that way, at about a third of the extra cost, and the two together say whether the repair has to be global. The author's order: let §4.4 finish, then run this one and compare the two.

**What runs.**

- **Start, stop, schedule, batches.** As §4.4: the trunk's full checkpoint at step 75,000, steps 75,000 to 84,500 (`PROBE_MAX_STEPS = 84_500`, `SNAPSHOT_STEPS = [80_000]`), `LADDER_STEPS = 130_000`, the restored batch sampler. Every training and evaluation batch is the trunk's and §4.4's, so the three runs pair step by step.
- **Training.** Cell 0's `LAYER_SUBSTEP_LAYERS = (0,)`, `LAYER_SUBSTEP_COUNTS = (1, 2, 4)`. Every optimizer step draws $k$ from $\lbrace 1, 2, 4 \rbrace$, and layer 0 takes its step as its per-layer flow at $k$ substeps of $\Delta t / k$. The context and the low-rank quadratic come from its first substep, the kick is evaluated at every substep, and one projection comes at the end: the model's `substeps_per_layer`, on layer 0 only. Layers 1 to 7 take their one trained step. The draw has its own generator (seed `SEED + 5_000_000`, saved in checkpoints). Evaluation runs at $k = 1$, the trained model.
- **Cell 6's probe** (`LAYER_SUBSTEP_PROBE_EVERY = 2_000`, `LAYER_SUBSTEP_PROBE_K = (2, 4, 8)`). On Cell 6b-7's batches it reads the penalty, the log ratio of the perplexity to the trained model's, with layer 0 at 2, 4 and 8 substeps and with all layers at each. Reported, not scored.
- **Memory.** Layer 0 at $k = 4$ holds four layer steps' activations, so a step holds about 11/8 of the trunk's. Cell 5's batch probe measures it at launch. `LAYER_CHECKPOINT` stays False if the peak fits, True otherwise; the two give bit-identical gradients (check 6 below).
- **Integrator.** The trunk's, as in §4.4.
- **Folder.** The tag gains `ls0k124`. The trunk's step-75,000 file is copied under the new prefix before Cell 2, as for §4.4.
- **A fault fixed before the launch (2026-12-12).** The model's `_flow_layer` handed the velocity on unchanged across the change of step length at the substepped layer's boundaries, so layer 1 would have received $1/k$ of layer 0's velocity. The fix is applied ([The_Velocity_Across_a_Change_of_Step.md](The_Velocity_Across_a_Change_of_Step.md), §6); the probe's check on layer 0 alone against `flowlayers=0` is still to run. `layer_substeps_check.py` compared the substeps on every layer, where the lengths do not change, and not on layer 0 alone against `flowlayers=0`.
- **Code.** The model's runtime switch `layer_substeps` (`parf/model_fock_parf_multixi.py`) and the notebook's Cell 0 and Cell 6 options, both off by default. Before launch, `debug/layer_substeps_check.py` must pass on the trunk's checkpoint on the CPU:
  1. off, it is bit-identical to the current code;
  2. $k = 1$ on every layer reproduces (1);
  3. all layers at $k$ match `substeps_per_layer = k` bit for bit;
  4. training at the largest $k$ gives finite gradients on the same parameters;
  5. checkpointing on and off give bit-identical gradients.

  **All five pass (2026-12-09)** on SR2-NP-L8-2B's best checkpoint (step 126,500), with layer 0 at $k$ = 2 and 4 on one window of 512 tokens (`results/<2B tag>/layer_substeps_check_sr2-np-l8-2b-step126500.json`). Informative readings from the same run: with layer 0 at 2 and 4 substeps the penalty on that window is 3.22 and 2.30 nats (the trained model was never run that way), and one forward and backward pass on the CPU takes 15.8 s at $k = 1$, 21.5 s at 2 and 20.7 s at 4.

**Readings.** On the probe's step-84,500 checkpoint, with §4.4's five readings and the same commands, so the three checkpoints (trunk, variable-step probe, this probe) are read alike. Two more, on all three:

6. **The flow-gap bound per layer** (`debug/flow_gap_bound_check.py`): the gap $g(1)$, its three terms, and the factors $\kappa_{0}$, $\delta_{r}$, $\sigma_{U}$, $\rho$ and $(\omega_{r} \tau)^{2}$ ([The_Flow_Gap_Bound.md](The_Flow_Gap_Bound.md), §4 to §6).
7. **The per-step cost.** Seconds per optimizer step over steps 80,000 to 84,500, for the comparison with §4.4.

**Calls, proposed 2026-12-08, not yet confirmed.** All paired with the trunk's step-84,500 snapshot unless stated.

| call | prediction | probability |
| --- | --- | ---: |
| LS1 | layer 0 alone on its flow at 8 substeps costs at most half the trunk's | 70% |
| LS2 | the cost at the trained step is small: paired mean difference over the evaluations at steps 80,000 to 84,500 at most +0.02 nats | 55% |
| LS3 | the whole stack's per-layer flow comes closer: P8 at most half the trunk's | 45% |
| LS4 | layers 1 to 7 are not made worse: P8 on layers 1 to 7 at most 1.2 times the trunk's | 75% |
| LS5 | against §4.4's probe: P8 at most the variable-step probe's, at a lower cost per step | 40% |

The predictions of the bound note (BG1 to BG4, [The_Flow_Gap_Bound.md](The_Flow_Gap_Bound.md), §7) say how the gap should fall on this probe and on §4.4's. They are registered with these calls if the author confirms them.

**What follows.** If LS1 and LS2 hit and LS3 is near, the repair is local. The 2B recipe would then be the targeted scheme on layer 0 (and on any layer whose penalty grows), and a decay branch from step 84,500 is the candidate to score against FL1 to FL5. If LS1 hits and LS3 misses clearly, layers 1 to 7 carry more of the whole stack than their penalties alone suggest (they reinforce, as on L8-PMX-K16-NP), and §4.4's global scheme is needed. If LS1 misses, training a layer at several step sizes does not pull it back to its flow in 9,500 steps. The embedding-on-the-sphere arm (layer 0's input projected to the sphere before the first step) then tests the structural cause.

**Cost, estimated.** The mean substep count of layer 0 is 7/3, so a step walks 9.33 layer steps against 8: about 1.17 times the trunk's compute, 2.8 s per step at the trunk's 2.4 without layer checkpointing, 3.5 to 3.7 s with it. That is 7.5 to 10 hours with the evaluations and probes: one A100 80 GB session, to be timed at launch.

## 5. What the claim needs

1. **A tolerance written before the run.** "No worse" means settled at most 1.02 times the reference's: at most 43.54 against GPT-2-2B, and at most 1.02 times FF14-2B's settled number once it exists. For the $L = 4$ live arm the book called 1.006 parity within eval noise, and the ladder's eval scatter is about 2%.
2. **All models scored on the same tokens.** After training, each final checkpoint (both L8 runs, GPT-2-2B and FF14-2B, and FF14-T-2B if it runs) is evaluated on one held-out set of identical windows (512 tokens each, from the OpenWebText validation split), and the ratio is reported with an interval from resampling the windows. This removes the eval-batch difference of §1.
3. **The [conservativity test](Causality_and_Conservativity_Checks.md#n-conservativity-test) on the trained checkpoints**, at 0.5B and at 2B: every layer, at fixed context, asymmetry and loop at the float32 floor, as for SR2-NP. "Truly conservative" is then measured, not assumed.
4. **Parameters and compute in the same sentence as the result.** Against GPT-2-2B depth and width are matched and parameters are not (76.6M against 33.7M); against FF14-2B width, depth and parameters are matched and the feed-forward shape is not. The per-step cost is about eight times GPT-2's at width 384.
5. **One seed per arm**, stated.

## 6. Proposed calls

CP1 to CP10 proposed 2026-11-28 and 2026-11-29. **CP1 to CP3, CP5 and CP6 were confirmed by the author on 2026-12-04, with CP14 and CP15**, during SR2-NP-L8-2B's second session: after session 1's evaluations had been seen, before any checkpoint of the run was read. CP7 to CP9, for the tied run, remain proposed. **CP11 to CP13 were proposed and confirmed by the author on 2026-11-29 against W512, and withdrawn unscored the same day when W512 was dropped before it ran.** CP14 to CP16 carry the same predictions over to FF14, proposed 2026-11-29; CP16 was scored the same day without confirmation. CP4 and CP10, against W640, lapse with it.

| id | prediction | proposed |
| --- | --- | ---: |
| CP1 | SR2-NP-L8-2B settles at most 1.02 times GPT-2-2B's settled perplexity (at most 43.54) | 60%; confirmed |
| CP2 | SR2-NP-L8-2B settles below GPT-2-2B (below 42.69) | 40%; confirmed |
| CP3 | on identical held-out tokens, the ratio of SR2-NP-L8-2B to GPT-2-2B has the upper end of its interval at most 1.02 | 50%; confirmed |
| CP4 (lapsed with W640) | SR2-NP-L8-2B settles at or below W640-2B | 15% |
| CP5 | over the four budgets, the fitted rate of gain from data of SR2-NP-L8 is larger than GPT-2's, with the interval of the difference above zero | 35%; confirmed |
| CP6 | the SR2-NP-L8-2B checkpoint passes the [conservativity test](Causality_and_Conservativity_Checks.md#n-conservativity-test) in every layer | 95%; confirmed |
| CP7 | the tie costs less than 2% at 2B: SR2-NP-L8-T-2B settles at most 1.02 times SR2-NP-L8-2B | 65% |
| CP8 | SR2-NP-L8-T-2B settles at most 1.02 times GPT-2-2B's settled perplexity (at most 43.54) | 40% |
| CP9 | the tie costs less at 2B than at 0.53B: the tied-to-untied ratio of the 2B runs is below that of their 0.53B branches | 55% |
| CP10 (lapsed with W640) | SR2-NP-L8-T-2B settles at or below W640-2B | 10% |
| CP11 (withdrawn) | SR2-NP-L8-2B settles at most 1.02 times W512-2B's settled perplexity | 35% |
| CP12 (withdrawn) | SR2-NP-L8-2B settles at or below W512-2B | 20% |
| CP13 (withdrawn) | at 0.53B tokens, SR2-NP-L8 (49.27) is at most 1.02 times W512's settled perplexity | 25% |
| CP14 | SR2-NP-L8-2B settles at most 1.02 times FF14-2B's settled perplexity | 35%; confirmed; **MISS** (1.045; FF14-2B 37.22) |
| CP15 | SR2-NP-L8-2B settles at or below FF14-2B | 20%; confirmed; **MISS** (38.90 against 37.22) |
| CP16 | at 0.53B tokens, SR2-NP-L8 (49.27) is at most 1.02 times FF14's settled perplexity | 25%; **MISS** (1.118; FF14 44.07) |

**Reasoning.** CP1, CP2: the three readings of §2 span 0.961 to 1.019, and the GPT-2-like reading sits at the tolerance. CP3 is CP1 without the batch difference. CP4: W640 has about the same parameters and a transformer's per-parameter efficiency at these budgets; the conservative model is not expected to match it. CP5: four budgets give wide intervals on $\beta$. CP6: SR2-NP passes at two layers, and depth does not change the force's form. CP7: the tie cost 1.44% at two layers and 0.5B tokens. CP8: CP1 less the tie's expected cost. CP10: CP4 less the tie's cost. CP9: with more tokens the shared matrix has more data to serve both the input and the output, but the 0.53B branches warm up longer than the separate 0.5B runs, so the comparison is between branches of the same trunk. CP14 to CP16 keep CP11 to CP13's numbers. FF14 has 2.7 times W2's body and is expected to settle below W2, so it is harder to match than GPT-2-2B (CP1, CP2); how much a feed-forward widened this far gains is not known from any run here, so the numbers are not moved. CP16: SR2-NP-L8 is already 1.019 times W2; the call hits only if FF14 settles at 48.30 or above, at most 0.14% below W2, and a GPT-2 with 2.7 times W2's body is expected to do better than that.

**CP16 scored, 2026-11-29.** FF14 settled at 44.07, so SR2-NP-L8 is 1.118 times it and CP16 misses by a wide margin: the call needed FF14 at 48.30 or above. The order of the two models reverses inside the decay: at the peak learning rate SR2-NP-L8 is 7 to 10% below FF14 (mean ratio 0.928 from step 15,000 to the decay start), and the decay gives FF14 0.381 nats against SR2-NP-L8's 0.184. For CP14 and CP15 this moves the question from the stable-phase level, where the conservative model is ahead, to the size of the decay gain at 2B. The decay branches of §4.2 measure both at the same budgets. CP14 and CP15 are unchanged; the author confirmed them on 2026-12-04.

**How the outcomes read.** Against FF14, the like-for-like comparison: CP14 hit is parity at the same width, depth and parameter count; CP15 hit is a conservative model ahead of a transformer of the same width, depth and size, with the feed-forward shape the remaining difference. In the table below, "parameter-matched transformer" now means FF14 (CP15) where it said W640 (CP4).

| outcome | reading |
| --- | --- |
| CP1 hit, CP2 miss | parity at matched depth and width at 2B; the book's parity statement extends from 0.5B to 2B |
| CP2 hit, CP4 and CP5 miss | ahead at 2B, explained by size; no claim about 4B to 8B |
| CP2 and CP5 hit, CP4 miss | the conservative curve falls faster than the same-size-in-depth transformer's; the 4B-to-8B case rests on the curves, with the parameter confound stated |
| CP2, CP4 and CP5 hit | ahead of a parameter-matched transformer and on a steeper curve: the strong claim |
| CP1 miss | the 0.5B parity does not carry to 2B at this depth |

## 7. Cost and queue

| arm | GPU time | Colab sessions |
| --- | --- | --- |
| SR2-NP-L8-2B, A100 80 GB, layer checkpointing off | about 87 h | 4 |
| SR2-NP-L8-2B, A100 40 GB, layer checkpointing on | about 129 h | 6 |
| L8 branches at 1.01B and 1.50B | about 36 h (80 GB) | 2 |
| SR2-NP-L8-T-2B, A100 80 GB, layer checkpointing off | about 87 h (the output product has the same size tied or untied) | 4 |
| L8-T branches at 0.53B, 1.01B and 1.50B | about 44 h (80 GB) | 2 |
| GPT-2-2B branches, and its trunk if it is rerun | about 11 h plus a few hours | 1 |
| FF14 at 0.5B | 3.9 h (ran 2026-11-29) | 1 |
| L8-PMX-K16-NP at 0.5B, before the trunks (done 2026-12-02: 48.55, LW1 misses) | about 55 h on a G4 and 7 h on an A100 80 GB | 3 |
| FF14-2B with branches | about 18 h for the trunk, and a day in all (estimated) | 1 to 2 |
| FF14-T-2B with branches, if run | about the same as FF14-2B | 1 to 2 |
| SR2-NP-L8-NC at 0.53B, stage 1 of §10's no-content retrain (queued 2026-12-22) | about 22 h on an A100 80 GB (32,500 steps at about 2.4 s; a little less without the content term), about 33 h on a 40 GB card with layer checkpointing on | Colab, beside the rented VM (from 2026-12-23) |
| SR2-NP-L8-NC at 2.13B, stage 2, only if run | about 85 h (80 GB) | rented VM |
| SR2-mix-L8-2B, to its screen at step 25,000 | about 18 h (80 GB) | rented VM |
| SR2-mix-L8-2B, the whole run, if the screen passes | about 94 h (80 GB; about 2.6 s per step) | rented VM |
| SR2-mix-L8-4B, from step 82,500, if the screen passes | about 122 h (80 GB) | rented VM |
| L8-PMX-K16-NP-2B, to its screen at step 25,000 | about 26 h (80 GB) | rented VM |
| L8-PMX-K16-NP-2B, the whole run, if the screen passes | about 134 h (80 GB; about 3.7 s per step) | rented VM |
| L8-PMX-K16-NP-4B, from step 82,500, if the screen passes | about 174 h (80 GB) | rented VM |

**How the main run's hours are derived.**

- **Steps.** 2B tokens is SR2-2B's budget: 130,000 steps of 32 sequences of 512 tokens, 2.13B tokens, four times the 32,500 steps of SR2-NP-L8.
- **Speed, measured on SR2-NP-L8, evals and checkpoint saves included.** Session 2 (A100 80 GB, layer checkpointing off): 9,135 steps in 22,107 s, so 2.42 seconds per step; training alone is 2.26, and each eval and save every 500 steps adds about 75 s. Session 1 (checkpointing on): 23,500 steps in 84,101 s, so 3.58 seconds per step.
- **Totals.** 130,000 steps at 2.42 s is about 87 h; at 3.58 s about 129 h.
- **Colab sessions.** A session is capped at 24 h, of which about 23.5 h train after the autosave and the resume. On 80 GB cards the run takes 4 sessions (three full, one of about 16 h); on 40 GB cards 6. The card is not chosen, so a mix lands in between: 4 to 6 sessions, or 4 to 6 days of GPU time with nothing else running.
- **Against GPT-2.** GPT-2 at width 384 runs 0.30 seconds per step (2B tokens in 10.75 h), so the conservative model costs about eight times as much per step. FF14's times are estimates from its size: per token it does about 1.7 times W2's matrix work (37.8M block and 19.3M output parameters, against 14.2M and 19.3M).

**What is already known at these budgets.** SR2-NP-L8 at 0.5B tokens (49.27) is already close to SR2-2B, two layers at 2.13B tokens (48.58). GPT-2 at 2B settled at 42.69.

**Both L8 trunks with their branches** come to about 254 GPU hours, about 11 days on 80 GB cards with nothing else running; the two trunks alone about 174 hours.

The GPU is serial. These arms queue behind, or between, the arms already queued (the SR2-L8 pair-force twin, SR2-NP-L4, N-live). The order is the author's decision when the plan is started.

**The queue after L8-PMX-K16-NP-2B's screen (2026-12-25).** The screen stopped the wells run; PMX-K16-2B took the card on 2026-12-25, then FO-b-2B, SR2-2B's first-order twin, which the author put before SR2-mix-L8-2B ([FO_b_at_2B_Two_Layers.md](FO_b_at_2B_Two_Layers.md)), then SR2-mix-L8-2B to its screen. On 2026-12-28 two runs were put before SR2-mix-L8-2B: SR2-NC-PFK64 at 0.53B tokens ([../pair_force_without_content/02_Top_K_64_Arm.md](../pair_force_without_content/02_Top_K_64_Arm.md)) and FO-b-PMX-K16-2B, PMX-K16-2B's first-order twin ([FO_b_PMX_K16_at_2B_Two_Layers.md](FO_b_PMX_K16_at_2B_Two_Layers.md)).

**The queue after FF14-2B (decided 2026-12-23).** On the rented A100 80 GB, one run at a time: FF14-4B (ran 2026-12-23 to 2026-12-24); L8-PMX-K16-NP-2B (launched 2026-12-24) to step 25,000, where it stops unless its lead has clearly widened against the 0.53B run (a screen value of at least 0.0165 nats, against the 0.53B run's settled 0.0147; the author's amendment of 2026-12-24, before the screen), with PMX-K16-2B on a Colab A100 beside it if it goes on; PMX-K16-2B, the two-layer wells run against SR2-2B ([PMX_K16_at_2B_Two_Layers.md](PMX_K16_at_2B_Two_Layers.md)); SR2-mix-L8-2B to its screen at step 25,000; then the continuations of the runs that passed, the wells' 4B run first, then SR2-mix-L8 from its step-25,000 checkpoint ([L8_PMX_K16_NP_at_2B_and_4B.md](L8_PMX_K16_NP_at_2B_and_4B.md), §7). Stage 1 of the no-content retrain (§10) runs beside them on a Colab A100.

**Wells at depth before the trunks (proposed 2026-11-29).** L8-PMX-K16-NP, SR2-NP-L8 with the 16 exact wells, asks whether the wells' 7.3% at two layers survives at eight ([L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md), calls LW1 to LW4 confirmed by the author on 2026-11-29). If it does, the trunk recipe is weighed between the two before the trunks take their hours. **Result (2026-12-02):** settled 48.55, 1.46% below SR2-NP-L8, LW1 misses; the trunks stay SR2-NP-L8 without wells.

## 8. Before launch

- **Cell 0 (checked 2026-12-03).** SR2-NP-L8's five changes from the notebook's defaults (`REVERSE_CHANNEL = False`, `XI_GRAD_PATH = 'live'`, `LOWRANK_DAMPED_FLOW = True`, `PAIR_POTENTIAL = 'none'`, `LADDER_L = 8`), SR2-2B's `LADDER_STEPS = 130_000` and nine snapshots (`SNAPSHOT_STEPS = [6_500, 16_500, 32_500, 48_500, 65_000, 84_500, 97_500, 113_500, 130_000]`), and `BRANCH_CKPT_STEPS = [40_000, 59_500]`. SR2-2B's other changes (`VPHI_GRAD_PATH`, `VPHI_ANALYTIC_FORCE`) act on the pair force, which SR2-NP does not have. Layer checkpointing follows the card: `LAYER_CHECKPOINT = False` on an 80 GB card (2.42 seconds per step on SR2-NP-L8), the default `True` on a 40 GB card (3.58 seconds per step). With it off, `EVAL_LAYER_CHECKPOINT = True` turns checkpointing on during evaluation only: without it, SR2-NP-L8's evaluations in session 2 peaked at 76.9 GB of the card's 85.1 GB (14.6 GB in session 1, with checkpointing on), a margin the 2B run would test at about 260 evaluations. The arithmetic is the same and the setting is not in the tag. It is set on every card, so that only `LAYER_CHECKPOINT` changes with the card: on a 40 GB card it has no effect (checkpointing stays on), and on the 102 GB G4 the evaluation would fit without it (L8-PMX-K16-NP, with the wells, peaked there at 55.5 GB in training and 60.0 GB in evaluation with this pair of settings). By speed the cards rank A100 80 GB (2.42 seconds per step, measured), A100 40 GB (3.58, measured) and G4 (about 4.0, estimated from L8-PMX-K16-NP's ratio of 1.6 to 1.7 between the G4 and the A100 80 GB). Executing Cell 0 locally reproduces the folder tags of SR2-NP-L8 and SR2-2B exactly and gives this run's tag, `…nophi_xilive_sr2_st130000_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn`, with warmup to step 6,500 and the stable phase to step 84,500. The parameters are SR2-NP-L8's 76,594,057: the step count does not enter the model.
- **Branch checkpoints (built 2026-12-03).** The notebook already keeps a full checkpoint (model, AdamW state and the batch sampler's state) every 7,500 steps and never deletes one; `SNAPSHOT_STEPS` does not serve, because its snapshots hold the weights only and cannot feed a resume. Cell 0's `BRANCH_CKPT_STEPS` adds steps to that grid (Cell 1), and Cell 6 refuses a step that is not a multiple of the eval interval of 500: an evaluation draws its batches from the training sampler, so an extra one off the grid would shift the run's batches. That excludes the optional 21,125 (§4.2); 40,000 and 59,500 fall on eval steps and need no extra evaluation. With the list empty the grid is the old one, so earlier runs are unchanged. The grid's own 37,500 and 60,000 (0.95B and 1.51B tokens as branch budgets) remain as fallbacks.
- **Drive space.** Every new best also writes a full checkpoint (0.92 GB) that is not deleted later. SR2-2B made 64 of them over its 130,000 steps; with the 19 grid and branch checkpoints and the nine snapshots (0.31 GB each) this run needs about 80 GB on Drive.
- **First-session checks.** Cell 2 finds no checkpoint and starts from scratch, and Cell 1 prints the grid with 40,000 and 59,500 in it; the batch is 16 by 2; at step 50 the learning rate is 9.23e-06, as in SR2-2B, whose warmup is the same; on an 80 GB card about 2.4 seconds per step once the run settles. The loss at step 50 is not comparable with SR2-NP-L8's, whose warmup was four times shorter. Session 1 (2026-12-03, A100 80 GB) passed all of them: 16 by 2, learning rate 9.23e-06 at step 50, a training peak of 44.3 GB, as in SR2-NP-L8's session 2, and 2.42 seconds per step from step 500 to step 2,500, evaluations and checkpoints included (about 87 hours in all). The evaluations peak at 46.6 GB, against 76.9 GB without `EVAL_LAYER_CHECKPOINT`. In training the card runs a kernel 94–100% of the time (`nvidia-smi`, `utilization.gpu`, sampled every 2 seconds for 70 seconds), so the step does not wait on Python or on kernel launches. The card also works hard while busy: power draw 270–423 W, mean 337 W, near the A100's 400 W limit, with the clock at its 1,410 MHz maximum throughout. The step is therefore close to what its arithmetic allows on this card, and a shorter step needs less arithmetic or cheaper arithmetic, not more parallel work. Matrix products already run in TF32. Selective bf16 made a step only 2% faster on the A100 on 2026-10-18 ([Side_Probes_CG8_DP_F0_RF_MT_BF.md §5.26](Side_Probes_CG8_DP_F0_RF_MT_BF.md#526-bf-selective-bf16-training-draft-not-binding)), in an earlier configuration; an operation-level budget of this run's step puts the well generator, which bf16 covers, first at about 30%, the mode solve second at about 23%, and memory-bound elementwise kernels at 45% ([eigensolves_optimization/](../productization/eigensolves_optimization/README.md)). The token axis is already computed in parallel, in causal matrix form, as in a transformer; only the 8 layer steps run in sequence.
- **Every session, on any card.** Sessions may land on different cards, as SR2-NP-L8's and L8-PMX-K16-NP's did; results are not bit-identical across cards, as for any resume, and nothing systematic follows. Each session sets `LAYER_CHECKPOINT` for its card and keeps the rest of Cell 0. The batch must stay 16 by 2: Cell 5's probe extrapolates the memory of a two-window step linearly under a budget of 80% of the card ([02_Micro_Batches_and_Accumulation.md](../deep_dives/layer_step_and_micro_batching/02_Micro_Batches_and_Accumulation.md), §2.2), so on a 40 GB card it can fall back to 8 by 4, which would change the per-microbatch clipping of the embedding and output matrices and the evaluation draws (40 times the batch size, taken from the training sampler), so the run's evaluations would no longer be paired. If Cell 5 prints anything but `Auto batch: 16 x accum=2`, a cell after it sets `BATCH_SIZE, GRAD_ACCUM, EFFECTIVE_BATCH = 16, 2, 32`; with checkpointing on that fits (19.8 GB in SR2-NP-L8's session 1). Cell 2 then resumes from the newest checkpoint, and Cell 6 reports the batch sampler restored.
- **Session 2, before Cell 6: the GPU profile.** After Cell 5b, two scratch cells measure where the step's time goes on the card, about three to four minutes together, with the training state unchanged (both restore every function, hook and instance attribute they touch; `debug/eigensolve_routes.py` must be pushed first): `import sys; sys.path.insert(0, str(CA_DIR / 'scaleup' / 'debug')); import eigensolve_routes as ER`, then `ER.gpu_profile(model)` (each component's forward and backward time) and `ER.gpu_route_timing(model)` (the Gram matrix and SVD alone, and the current solve against the two physics routes that passed on the CPU). What they decide: [eigensolves_optimization/07_The_CPU_Reading.md §7.5](../productization/eigensolves_optimization/07_The_CPU_Reading.md). Session 2 landed on a G4 and ran both: the solve's float64 SVDs take 65% of the forward and backward pass there, and route 3 would save about 1.9 s per step ([08_The_GPU_Reading.md](../productization/eigensolves_optimization/08_The_GPU_Reading.md)); the A100 reading waits for a session on that card. From session 3 on, Cell 6 drains the repulsion terms the resonance check leaves before each evaluation (commit `c3881da`; [Training_Step_Optimization_Roadmap.md](../productization/Training_Step_Optimization_Roadmap.md), §3): the evaluations' peak should fall from 46.6 GB to about 12 GB, with training unchanged.
- **The creation gate's sharpness ceiling.** The registers' creation gate caps each register's sharpness at 100 (`sig_max` in the step line); a register that reaches it stops learning its sharpness ([L8_PMX_K16_NP_Wells_at_Depth.md §4](L8_PMX_K16_NP_Wells_at_Depth.md#4-memory-and-time)). SR2-NP-L8 ended at 91 and rising, so this run, at the peak learning rate four times longer, will likely reach it. It has no reverse channel, so nothing reads the registers: the ceiling freezes a parameter that neither the logits nor the token trajectory depend on, and its only effect is on the register repulsion penalty, below $10^{-4}$. The projection fallback would change nothing the tokens see, and the run keeps the clamp; the step at which a register reaches the ceiling is recorded.
- **Two incidents in session 3, fixed from session 4.** Step 59,034 had a non-finite gradient, the only skipped step to step 89,600. The registers' creation readout underflowed where every score of a prefix was below about $-29$, the register state collapsed there, and the repulsion term's gradient overflowed float32 on one sequence. The readout now picks its shift per row (commit `9189484`), which leaves the logits and the forward pass of the tokens unchanged: session 4 retraced session 3's training losses within 0.0011 nats ([Creation_Readout_Underflow_and_the_NaN_at_Step_59034.md](../training_instabilities/Creation_Readout_Underflow_and_the_NaN_at_Step_59034.md)). The slow watchdog was off from that step to the end of session 3; it no longer takes non-finite norms (commit `e0640e9`). The SCAF audit at step 85,000 returned LEAK on the relocation probe alone, from TF32 rounding. From step 90,000 the audits run with TF32 off and a one-sided relocation verdict (`semsimula-scaf` commit `bda41f4`); the first reads $\tau = -2.38 \times 10^{-7}$, CLEAN ([Relocation_Probe_False_Alarm_from_TF32.md](../causal_auditing/Relocation_Probe_False_Alarm_from_TF32.md)).
- **A branch option** in the notebook: resume a trunk checkpoint at step $b$ with the schedule overridden (stable phase ends at $b$, total $T$). The schedule is now computed from fractions of the total, so this is new code, with a CPU check that the learning rate follows the intended curve.
- **FF14's Cell 0** in `colab_matched_gpt2_baseline_openwebtext.ipynb`: `D_FF = 5376`, `TIE_EMBEDDINGS = False`, with W2's `LR = 1.2e-3` and `LR_SCHEDULE = 'wsd'`, and `TOTAL_STEPS = 130_000` for the 2B run. The notebook's tag now carries the feed-forward width when it is not 4 times the model width (2026-11-29; every existing tag unchanged), so FF14 gets its own folders (`_d384_L8_h6_untied_ff5376_wsd_lr0p0012` at 0.53B). The counts, 76,614,144 untied and 57,315,456 tied, were confirmed by the CPU build of 2026-11-29. The peak learning rate was swept for the usual feed-forward width; whether to check it for FF14 is open.
- **GPT-2 branch checkpoints.** The GPT-2 notebook saves full checkpoints (model and optimizer) every `CKPT_INTERVAL = 25_000` steps, which miss 21,125, 40,000 and 59,500. The branch points are added as explicit steps for FF14 (and FF14-T) and a GPT-2-2B rerun. A branch is then a resume of that checkpoint with `TOTAL_STEPS = SCHEDULE_STEPS` set to the branch's total, if the resume follows the schedule of the new total; to be checked on the CPU. **Built and checked 2026-12-22.** Cell 0's `BRANCH_CKPT_STEPS` makes Cell 5 save, at each listed step, a full checkpoint `gpt2_baseline_step<N>_branch.pt` with the model, the AdamW state, the batch sampler's state and the best perplexity so far. The best checkpoint now carries the sampler's state too. The GPT-2 evaluation draws its windows from its own generator, so unlike the ladder's a save off the 500-step grid leaves the run's batches unchanged, and 21,125 can be saved. FF14-2B saves at 21,125, 40,000, 59,500, 82,500 (FF14-4B's continuation point, as for SR2-NP-L8-4B), 84,500 and 130,000. The final state is listed because the 25,000-step grid does not reach 130,000. A continued run gets the file copied into its own checkpoint folder as `gpt2_baseline_latest.pt`. A CPU run of a tiny model on a synthetic pool confirmed three things:
  - with the saves the run is identical to the same run without them;
  - a resume from a branch file reproduces the uninterrupted run's later steps exactly;
  - a branch from step 65 to a total of 100 steps decays from step 66 to the floor at step 100, the schedule of the new total.

  A branch to 32,500 steps would resolve to FF14 at 0.53B's folder (the same tag), so it needs a tag part of its own before it runs. Cell 0's `OWT_CACHE_DIR` names the pool. FF14-2B reads the ladder's pool (`semsimula_owt_gpt2/data`), the tokens of SR2-NP-L8-2B; the runs before it read whichever pool Cell 2 found first, which their logs do not record. Settings: `scaleup/run_settings/ff14_2b.py`.

  **FF14-2B launched on 2026-12-22**, on the rented A100 80 GB that ran SR2-NP-L8-4B, with the pre-flight as planned (76,614,144 parameters, the token budget matched at 1.000, batch 32, the ladder's pool read in place). The check before it found the GPT-2 notebook's own data folder (`semsimula_matched_gpt2_baseline_owt/data`) empty, so the earlier GPT-2 runs, FF14 at 0.53B and GPT-2-2B among them, read a pool found by Cell 2's search of Drive. The ladder's validation file has md5 `a4e8b4afd25cebe671dbd99dcbf4ad01`. Before GN1 is scored, FF14 at 0.53B must be shown to have been evaluated on that file, or its best checkpoint evaluated again on it. Shown on 2026-12-23 for FF14 at 0.53B and for GPT-2-2B (§4.3).
- **The same-token evaluation script** (§5, item 2), written and checked on W2 and SR2-NP-L8 at 0.5B before any 2B result exists.
- **The calls of §6 confirmed.** Done on 2026-12-04, during the run's second session, with the flow-retention calls FL1 to FL5 (§4.3).

## 9. The link to the template work

The plan is about the language model, but the same checkpoint would serve the template line, and the template line has its own questions about tokens. They are recorded here so that the decision to launch weighs both.

### 9.1 Do more tokens help the template readings?

Not shown so far; the evidence points the other way, and it can be tested on the CPU before any GPU time is spent.

- **At two layers, more tokens did not improve the readings.** SR2 went from 58.32 at 0.5B tokens to 48.58 at 2B, 17% in perplexity, yet the logic figures and the geometry matcher showed SR2-2B no better than SR2. That is the basis of the decision of 2026-11-25.
- **What has helped so far looks like depth, not tokens.** In task B the only hits came from the deeper models at 0.5B tokens: GPT-2 W2 after layer 7 (0.896) and L4 after layer 3 (0.625); the two-layer models stayed at chance ([Task_B_Results.md](../semantic_templates/Task_B_Results.md)).
- **SR2-NP-L8 at 0.5B has not been read yet.** DL1 to DL5 and GA3 ([Depth_and_Architecture_Battery.md](../semantic_templates/Depth_and_Architecture_Battery.md)) say whether depth helps the readings at all on this recipe. If it does not, 2B tokens are unlikely to rescue it.

### 9.2 The well-frame matcher and the token count

The well-frame matcher reads, for each well of a layer's bank, the share, the radius, the stiff coordinates and their change over the step ([Template_Matchers_on_the_Dynamics.md](../semantic_templates/Template_Matchers_on_the_Dynamics.md), §3 and §3.1). The expectation behind it: with enough training tokens, the wells settle where they belong and the coordinates become meaningful.

**What was actually tested.**

- **The token budget.** The dynamics matchers (TD1 to TD5) were scored on SR2-2B, at 2.13B tokens, not on a 0.5B model. The well-frame matcher missed both of its calls there: on unseen wordings it fell 0.141 below the embedding (TD3), and on paraphrases it gained 0.081, short of the 0.10 mark (TD4). So too few tokens do not explain the miss, unless 2B is still too few.
- **The premises.** All five calls used verbatim premises, where the words decide. The embedding sees the words directly, so a dynamics reading can only add noise to them. That is the worst place to look for value in the well frame.

**Where the expectation should show, and has not been tested.** Where the words cannot help: the state at "Therefore" in task A, the B-logic control and task B. On those tests only the layer states have been read; the dynamics note lists the well-frame reading there as open (§9.3 of that note). There is a reason to expect it to do well there: the well centres are not fixed places. The centre of well $k$ at layer $\ell$ is

$$
\mu_k = W_k (\xi + c_{\ell}) + b_k ,
$$

so it moves with the context $\xi$. "The wells in their rightful place" means the place this context puts them, and the stiff coordinates $u_k$ measure the token relative to the context, which is what the binding tests need.

**What argues against more tokens alone fixing it.**

- **The trained banks use few wells.** Every layer after the first puts its weight on one or two of its eight wells; layer 0 on three to eight ([Minimum_Well_Count_for_Conservative_Models.md](../Minimum_Well_Count_for_Conservative_Models.md), §2). A frame dominated by one well carries about one well's coordinates, whatever the training length.
- **Training widens the use a little.** Layer 1 needs 8 well directions at 0.5B tokens and 12 at the end of the 2B decay; layer 0 fills its 32 at both budgets ([Well_Screen_and_Precision.md](Well_Screen_and_Precision.md)). Tokens help, modestly.
- **The objective does not change.** The next-token loss does not reward wells at semantic landmarks. More tokens refine the wells in the direction that loss wants, which need not be semantic.

### 9.3 Two CPU tests, and how they decide

1. **The battery on GPT-2-2B against W2.** The 2B checkpoint is local (`semsimula_matched_gpt2_baseline_owt_2B_tokens`), with exactly W2's architecture (8 layers, width 384, peak learning rate 1.2e-3, batch 32) and only the token count changed. The GPT-2 extraction path exists, so it is a few hours of CPU, and it measures what 4 times the tokens does to the readings of an eight-layer model.
2. **The well frame at "Therefore" on SR2 against SR2-2B.** The same architecture, 4 times the tokens, read on the task A premises, the B-logic control and task B, against the state at "Therefore" on the same premises. The vector extraction keeps only the states, so this needs a re-extraction: a one-line change in `template_vectors_extract.py` to keep the well-frame (and displacement) kinds, then about two runs per model with the existing readers, a few hours of CPU per model, one model at a time.

**How they decide.**

| outcome | reading |
| --- | --- |
| GPT-2-2B reads clearly better than W2, above all on task B and the B-logic twin | more tokens matter at this depth; SR2-NP-L8-2B is worth its GPU time for the templates too |
| GPT-2-2B reads no better than W2 | the 0.5B decision stands for the templates; the GPU time goes to the queued arms, and the run is justified by the parity question alone |
| the well frame improves from 0.5B to 2B and approaches or beats the state | first support for the well-frame expectation; the 4B revisit and SR2-NP-L8-2B become well motivated for it |
| the well frame stays below the state at both budgets | the context sits in the states and the wells only pass it on, as the dynamics note reads now |

**The same checkpoint serves both lines.** SR2-NP-L8-2B gives the parity result and a deep model at 2B tokens for the well-frame reading. The rule for revisiting the well frames names SR2 or PMX at 4B tokens (the dynamics note, §3), so 2B is an early look, not that revisit. Both CPU tests can run on the template line at any time, and test 2 can run while the plan's arms train.

## 10. Why the conservative core comes this close: the context-mixing hypothesis

**The turn.** For most of the programme the conservative models were expected to stay well behind attention, for lack of expressivity: the Conservative Obstruction Theorem (book, Theorem 87) shows that no scalar potential on the tokens alone gives attention's asymmetric, content-decoupled, normalised routing, and the first conservative models settled 4 to 5 times above a parameter-matched GPT-2 on OpenWebText. The SR2-2B run (1.14 times GPT-2 at two layers and 2.13B tokens) and SR2-NP-L8 (1.02 times W2 at eight layers and 0.53B tokens) are the first results that put the conservative core close to the transformer. The book records this turn in §23.13 (p. 379 to 382, built 2026-11-29), with a pointer after Corollary 88 (p. 290).

**Why the theorem does not stand in the way.** Its corollary allows routing through auxiliary state, and every Gen 3 model has it, built into the potential in two layers:

- **The context channels** $\xi$ are a causal softmax read of the earlier states: a learned distance prior plus a query–key content term ($d_{\mathrm{k}} = 48$), with the states as values (family E of the context-mixing taxonomy).
- **The joint well bank** makes every well's centre, weight and stiff directions a function of all five channels at once, so the mixed context sets the shape of the landscape.

The read is asymmetric, decouples coupling from content, and is normalised: the three properties the theorem denies a potential on the tokens alone. The force on a token stays the gradient of $V_\theta(\xi, h)$ in its own state at fixed $\xi$, which is what the [conservativity test](Causality_and_Conservativity_Checks.md#n-conservativity-test) checks.

**The hypothesis (the author's).** The context mixing inside the joint $V_\theta$, attention that sets the context of the potential, is what lets the conservative core come this close to attention.

**Evidence so far, none decisive.**

- Recall runs through the channels: removing the second layer's read of an earlier occurrence costs about 0.4 nats per recalled token on OpenWebText and 0.8 on code; the pair force carries none.
- Constraining how the bank follows the context (twin PB) costs 7.9%.
- The content term alone, added to an early checkpoint, was worth only 2.1%. So the credit, if the hypothesis holds, goes to the context path as a whole, not to content addressing alone.

**The tests.** Two retrains of SR2-NP-L8, each against it at 0.53B tokens:

| retrain | what it removes | what a large loss would mean |
| --- | --- | --- |
| no content term | the query–key term of the channels; the distance prior stays | content addressing carries the gain |
| context-free bank | the bank's dependence on the context channels; the wells stay where training put them | the context-conditioned potential carries the gain |

A large loss in the second and a small one in the first would place the effect in the context-conditioned potential.

**The no-content retrain, queued 2026-12-22.** SR2-NP-L8-NC is SR2-NP-L8 with `XI_CONTENT_ROUTE = False` and nothing else changed: the same joint bank, integrator, depth, schedule and data. Each channel is then a causal moving average with a learned decay, $\xi_{j,t} = \sum_{s \le t} w_j(t,s) h_s$, with weights set by the distance $t - s$ alone (`MultiChannelXi`, [model_multixi.py](../../notebooks/conservative_arch/multixi/model_multixi.py)), and the query and key maps (184,320 parameters) are gone. The book counts a read as attention when its coupling is set by queries and keys, its content is kept apart from that coupling, and its weights sum to one (the properties of the Conservative Obstruction Theorem, book §21.1). The moving averages fail the first property, so the retrain is SR2-NP-L8 without its only attention read. It runs in two stages: stage 1 on a Colab A100, beside the rented A100's queue (decided 2026-12-23), and stage 2 on the rented A100 if it runs:

- **Stage 1, 0.53B tokens** (32,500 steps, about 22 h), against SR2-NP-L8's 49.27. This is the test of the table above.
- **Stage 2, 2.13B tokens** (130,000 steps, about 85 h), against SR2-NP-L8-2B's 38.90 and FF14-2B. This ties the result to PA1. It is decided after stage 1 and PA1 are scored.

The calls were confirmed by the author on 2026-12-22, before either stage was set up.

| call | prediction | probability |
| --- | --- | --- |
| NC1 | stage 1 settles at least 3% above SR2-NP-L8: at 50.75 or above | 65% |
| NC2 | stage 2's ratio to FF14-2B exceeds SR2-NP-L8-2B's ratio by at least 0.03 | 65% |

**Why 65%.** Three readings point to a large loss:

- Adding the content term to an early two-layer checkpoint was worth 2.1%, a floor under that warm start ([Content_Addressed_Context_Routing.md](../joint_vtheta_arm/Content_Addressed_Context_Routing.md)).
- Removing the channels' read of an earlier occurrence costs about 0.4 nats per recalled token.
- The trained models' reliance on the content term grows with training: removing it costs 1.1 to 1.4 nats per token at 0.53B and 3.9 to 4.4 at 2B.

Against them, a loss measured by removal overstates what a model trained without the term loses, since such a model learns to do without it.

| outcome | reading |
| --- | --- |
| NC1 and NC2 hit, PA1 holds | the attention read is what brings the conservative core to parity at 2.13B |
| NC1 misses | the moving averages carry most of SR2-NP-L8's level; the credit goes to the context-conditioned potential, and the context-free-bank retrain is the next test |
| NC2 misses, PA1 holds | parity at 2.13B does not need the attention read: a conservative core with moving-average context reaches it |

**Before launch.**

1. `XI_CONTENT_ROUTE` reaches the variant tag (done 2026-12-28, for the two-layer factorial of [../pair_force_without_content/01_Design_and_Calls.md](../pair_force_without_content/01_Design_and_Calls.md)). With the switch off, Cell 0 adds the part `xinc` and Cell 5b checks it, so the retrain cannot share SR2-NP-L8's Drive folder or resume from its checkpoints; every existing tag is unchanged. SR2-NP-L8's five lines with the switch off give `…cgqk_norc_nophi_xinc_xilive_sr2_L8probe…` (dry run).
2. A run-settings file, `scaleup/run_settings/sr2_np_l8_nc.py`, as for the other arms.
3. The warm-start prefix lists of the training cell name `xi_module.W_q` and `W_k`. With the maps absent they match nothing, which is harmless; to be confirmed in the first session's log.

**Stored gradient noise at eight layers (measured 2026-11-29).** `debug/adam_noise_decay_gain.py` on SR2-NP-L8's step-22,500 and best checkpoints against SR2-NP's step 22,500 (`results/decay_noise/sr2np_l8/adam_noise_decay_gain.txt`):

| reading | SR2-NP-L8 | SR2-NP |
| --- | ---: | ---: |
| predicted decay gain at step 22,500 | 0.250 | 0.254 |
| measured decay gain (last five pre-decay evals to settled) | 0.184 | 0.187 |
| measured over predicted | 0.74 | 0.74 |
| summed square-root second moment outside the vocabulary-sized matrices | 393 | 381 |

At a fixed integration time, depth from two to eight layers adds no stored gradient noise to the shared bank, unlike one layer to two. One candidate reason, untested: each layer's gradient comes through a step a quarter as long.

## Appendix A. Parameter-matched GPT-2 widths

**What is counted.** A GPT-2 of width $d$, 8 layers, vocabulary $V = 50{,}257$ and context 512 holds

$$
N(d) = e V d + 512 d + 8 (12 d^2 + 13 d) + 2 d ,
$$

with $e = 1$ for tied input and output embeddings and $e = 2$ for untied ones. The terms are the token embedding (and, untied, the output matrix, which has no bias in the GPT-2 notebook), the position embedding, eight blocks (attention $4d^2 + 4d$, a feed-forward of width $4d$ with $8d^2 + 5d$, two LayerNorms $4d$), and the final LayerNorm. At $d = 384$, tied, the formula gives 33,691,776, the count in the matched GPT-2's logs (`params_total`).

**The targets.** The untied SR2-NP-L8 holds 76,594,057 parameters (Cell 5). The tied L8 holds 57,295,369 by subtraction of one $50{,}257 \times 384$ matrix (19,298,688), to be confirmed by the CPU build. Both have the same body, about 38.0M parameters between the embedding and the head, the output bias of 50,257 included.

**GPT-2 untied, against the untied L8, by width** (W512 was dropped before running; the width stays 384, and FF14 below matches by the feed-forward width). Setting $N(d)$ with $e = 2$ equal to 76,594,057 gives $d = 510.2$.

| GPT-2 variant (8 layers) | heads of 64 | untied total | ratio to untied L8 | body (eight blocks) |
| --- | ---: | ---: | ---: | ---: |
| W448 | 7 | 64,574,720 | 0.843 | 19.3M |
| **W512** | 8 | **76,945,408** | **1.005** | 25.2M |
| W576 | 9 | 90,102,528 | 1.176 | 31.9M |
| W640 | 10 | 104,046,080 | 1.358 | 39.4M |

**The other matches.**

| reference | matches L8 in | does not match |
| --- | --- | --- |
| W640, tied | the body (39.4M against about 38.0M) | the total (71.9M) |
| W512, untied | the total (77.0M against 76.6M), with both embeddings untied | the body (25.2M against about 38.0M) |
| **FF14 (width 384, feed-forward 5,376), untied or tied** | the width, the total and the body, for both L8 runs | the feed-forward shape |
| GPT-2 untied at width 384 | the width and untied embeddings | the total (53.0M; 53.04M with an output bias like L8's) and the body |

- **No single width matches both the total and the body.** A GPT-2 spends a larger share of its parameters on the embeddings than L8 does, and the embedding grows with the width. Matching the total gives a GPT-2 a smaller body; matching the body gives it a larger total.
- **With the same treatment of the embeddings, the gap to the width-384 GPT-2 is about 23.6M either way:** 57.3M against 33.7M tied, 76.6M against 53.0M untied. It is L8's larger body, mostly the bank's context projections; twin PB, which narrowed them, held 22.2M fewer parameters and settled 7.9% worse.
- **Against the tied L8 (57.3M)**, a tied GPT-2 would match the total at width about 554; the nearest widths with heads of 64 hold 51.2M (512) and 61.2M (576). None of these is run: the tied L8 is compared with GPT-2-2B (the same embedding treatment and width) and, if it runs, FF14-T (width, total and body).
- **W640 untied** would hold about 104.0M, because its embedding is 640 wide; tied it would hold 71.9M; neither is run.
- **Depth instead of width.** The earlier route to a parameter-matched GPT-2, 22 layers at width 384 untied (77.8M, the G1 control of the $L = 4$ live arm), was dropped on 2026-11-27: the transformer baselines stay at 8 to 16 layers. W512 matched the parameters at L8's depth by width instead; FF14 matches them at L8's depth and width.

**The feed-forward width instead of the model width.** A GPT-2 block of width $d$ with feed-forward width $f$ holds $4d^2 + 2df + f + 9d$ parameters (attention $4d^2 + 4d$, feed-forward $2df + f + d$, two LayerNorms $4d$); at $f = 4d$ this is the $12d^2 + 13d$ above. At $d = 384$ the embeddings are exactly L8's, so one value of $f$ matches the untied total, the tied total and the body at once: $f = 5{,}372.7$.

| feed-forward width | times the width | untied total | ratio to untied L8 | tied total | ratio to tied L8 | body (eight blocks) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,536 | 4 | 52,990,464 | 0.692 | 33,691,776 | 0.588 | 14.2M |
| 5,120 | 13.3 | 75,039,232 | 0.980 | 55,740,544 | 0.973 | 36.2M |
| **5,376** | **14** | **76,614,144** | **1.0003** | **57,315,456** | **1.0004** | **37.8M** |
| 5,632 | 14.7 | 78,189,056 | 1.021 | 58,890,368 | 1.028 | 39.4M |

L8's body is 37,996,681 parameters (the untied total less its two embedding matrices; the output bias included). The notebook's own "non-embedding" count for the untied FF14 (57,118,848) includes the output matrix, which this note counts with the embeddings.
