# The Depth Ladder: Index

**What this folder is.** The depth-ladder programme, which trains the conservative language models of the Semantic Simulation framework one mechanism at a time against a matched GPT-2, written as short standalone notes. Each note covers one part of the running log [Depth_Ladder_and_Matched_Baseline_Protocol.md](https://github.com/dimitarpg13/semsimula-paper/blob/0e3e3f22199a5595d86c15c39a27319746b55ae2/companion_notes/Depth_Ladder_and_Matched_Baseline_Protocol.md), with its questions, pre-registered calls, results and verdicts, and links back to the log for the full record. Together the notes cover the whole log. The log itself was removed from the repository on 2026-11-17, once these notes replaced it; its links here point to its last version, at commit `0e3e3f2`. The book and the Hugging Face model cards cite these notes, not the log. (Index written 2026-11-17.)

**How to use it.** Read in the order of the table below to follow the programme as it happened, or start from one of the reading paths at the end. Section numbers (§) are the log's, so a reader holding a citation to the log can find the note that covers it.

---

## The notes, in the order of the log

| protocol | topic | note |
| --- | --- | --- |
| §1–§4, §5.3, §6 | why the programme exists, the fixed configuration, the queue, the token budget, pre-registered bands, run-health rules | [Ladder_Protocol_Overview.md](Ladder_Protocol_Overview.md) |
| §3.1–§3.2, §5.1–§5.2, §5.5–§5.8 | the early arms (Gen 2): L = 2 attention and no-exchange arms, L = 1, the conservative-only control, the V_φ × Fock factorial, the L = 4 arm in brief | [Ladder_Early_Arms_Results.md](Ladder_Early_Arms_Results.md) |
| §3.3 (clipping blocks) | gradient clip thresholds, what clipping costs, the SPLM card audit, the C-series probes | [Clipping_and_the_C_Series.md](Clipping_and_the_C_Series.md) |
| §3.3 (L = 4 blocks), §3b | the L = 4 diagnosis (behind, not overfitting) and the D-series D1–D4 | [L4_Diagnosis_and_D_Series.md](L4_Diagnosis_and_D_Series.md) |
| §5.4, §5.17 | the matched GPT-2 baselines: cosine, W1, W2 and the 2B-token G2B; what is and is not matched | [Matched_GPT2_Baselines.md](Matched_GPT2_Baselines.md) |
| §5.9 | the SR series: exact damped flow (SR2), critical damping (SR3-crit), learned damping, variable-step training (SR4a) | [SR_Series_Settling_and_Refinement.md](SR_Series_Settling_and_Refinement.md) |
| §5.10–§5.11 | the abstract-gating runs G2, G3, G3′ and the CB series | [Abstract_Gating_Runs.md](Abstract_Gating_Runs.md) |
| §5.12, §5.14, §5.16, §5.23, §5.24, §5.26 | the small side programmes: CG8, DP, F0, RF, MT, BF | [Side_Probes_CG8_DP_F0_RF_MT_BF.md](Side_Probes_CG8_DP_F0_RF_MT_BF.md) |
| §5.13 | first against second order on OpenWebText and TinyStories, the memory-substitution calls, the well pairs | [First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md) |
| §5.13 (code) | the code set: SO-CODE against FO-b-CODE, the copy split, the two-well pair | [Code_Set_First_vs_Second_Order.md](Code_Set_First_vs_Second_Order.md) |
| §5.13 (code) | dead wells in the V_θ bank, the screens that keep them alive, their controls | [Code_Dead_Wells_and_Screens.md](Code_Dead_Wells_and_Screens.md) |
| §5.13 (code) | depth on code: L4-CODE, L8-CODE and the two-well eight-layer arms | [Code_Depth_Runs.md](Code_Depth_Runs.md) |
| §5.13 (code) | the per-layer flow on code, refinement attribution (TKF-A), the router-off cost (RO-COST), K2-CODE | [Code_Refinement_and_Router_Probes.md](Code_Refinement_and_Router_Probes.md) |
| §5.13 (code) | V_φ-force checkpointing, the memory switch that let the eight-layer arms train | [VPhi_Force_Checkpointing.md](VPhi_Force_Checkpointing.md) |
| §5.13 (2B) | the 2B-token runs: SR2-2B, the decay gain, well occupancy along training | [Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md) |
| plan | a conservative model at parity with GPT-2 at 2B tokens: SR2-NP-L8 at 2B untied and tied, the parameter-matched GPT-2 FF14 (width 384, feed-forward 14 times the width), decay branches, calls (proposed), parameter-matched widths (Appendix A) | [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md) |
| plan, run | FF14, the GPT-2 with SR2-NP-L8's width, depth and parameter count (feed-forward 14 times the width), at 0.5B tokens: configuration, build check, call CP16; settled 44.07, CP16 misses: the conservative model leads before the decay, the transformer's decay gain is twice as large | [FF14_Parameter_Matched_GPT2.md](FF14_Parameter_Matched_GPT2.md) |
| plan, run | L8-PMX-K16-NP, SR2-NP-L8 with the 16 exact wells: do the wells pay at eight layers? Configuration, build check, memory and time, calls LW1 to LW4 (confirmed), the per-matrix solver fallback, why the wells pay little at depth; settled 48.55, 1.46% below SR2-NP-L8: LW2 hits, LW1, LW3, LW4 miss | [L8_PMX_K16_NP_Wells_at_Depth.md](L8_PMX_K16_NP_Wells_at_Depth.md) |
| run, CPU | the wells of L8-PMX-K16-NP over training, read on its checkpoints at steps 1,500 to 25,500 and SR2-NP-L8's: nothing broken; a head start that eight layers learn by step 3,000; the wells move from every layer to the top two, balanced by hills below as at two layers; below the top layers they act as a drift (the depth explanation) | [Wells_at_Eight_Layers_Over_Training.md](Wells_at_Eight_Layers_Over_Training.md) |
| run | the notebook's diagnostic cells on L8-PMX-K16-NP's best checkpoint against SR2-NP-L8 and PMX-K16-NP: fewer stiff modes past the bound, a velocity seven times the step, further from a smooth flow (as-trained walk 2.96 nats at 32 steps against 2.06; per-layer flow 0.82 nats at eight substeps, not converging, or 0.42 and converging with the wells' quadratic and occupation re-taken at every substep), the wells carrying the top layer's step and acting alike on every token | [L8_PMX_K16_NP_Standard_Cells.md](L8_PMX_K16_NP_Standard_Cells.md) |
| run, CPU | L8-PMX-K16-NP's per-layer flow with the wells live, on both batch sets, by layer and along training, against SR2-NP-L8: converges at 0.42 and 0.40 nats; layer 0 alone 0.169, layers 1 to 7 together 0.175; the layers' departures reinforce (groups sum to 0.71 of the whole); 4 to 8 times nearer its flow than SR2-NP-L8 up to step 5,000, twice as far at the end; in both models the penalty follows the mean kick share | [L8_PMX_K16_NP_Flow_With_the_Wells_Live.md](L8_PMX_K16_NP_Flow_With_the_Wells_Live.md) |
| run, CPU | flow retention along training: SR2-NP-L8's 0.5B checkpoints at steps 1,500 to 31,000 against SR2-2B's trend; the median per-layer gap stays flat at peak learning rate but the whole-stack penalty of the per-layer flow grows in proportion to the steps (0.027 to 0.123 nats), without SR2-2B's early jump; about 0.55 to 0.6 nats extrapolated to 2B; layer 0 carries three quarters of the growth, the stack from layer 1 on reaches 0.061 nats | [Flow_Retention_Along_Training.md](Flow_Retention_Along_Training.md) |
| analysis | the near-flow criteria defined exactly: the per-layer gap and the whole-stack penalty, what each measures (the splitting error comes from the kick alone and scales as the square of the layer's time step; the stack adds step length and sensitivity), why they part during training, the penalty split between layers (additive to 4 per cent; layer 0 two thirds, layers 1 to 4 almost none), and what variable-step training would change | [Near_Flow_Criteria.md](Near_Flow_Criteria.md) |
| method | FLOW-C, the per-layer flow test on Cell 6b-7's batches: what it measures (the stack of per-layer flows against the trained model, the as-trained walk, the kick share), the switches, the model kinds, the exact checks, the options, the pre-registered calls C0–C5 and every reading on those batches | [The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md) |
| method | FLOW-R, the same test on fresh batches: why, the convergence criterion and what it bounds, the batch-set uncertainty, the dip at three steps per layer, the calls R1–R5 and every reading across 23 models and SR2-2B's checkpoints | [The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md) |
| §5.13 | the one-layer model SR2-L1 and the decay gain against the optimizer's noise | [SR2_L1_and_Decay_Noise.md](SR2_L1_and_Decay_Noise.md) |
| §5.13 | the well screen (K4-R6, K2-R6) and whether the wells can share a precision core | [Well_Screen_and_Precision.md](Well_Screen_and_Precision.md) |
| §5.13 | second order as memory: six probes of the mechanism | [Second_Order_Memory_Probes.md](Second_Order_Memory_Probes.md) |
| §5.13 | probe 6 in full: which pathway carries recall (equations, code, results on code and OpenWebText) | [Recall_Pathway_Probe.md](Recall_Pathway_Probe.md) |
| §5.13 | the velocity and the pair force as competing mechanisms: the velocity as a carrier, what each stands in for, the interaction test (book §28) | [Velocity_and_Pair_Force_as_Competing_Mechanisms.md](Velocity_and_Pair_Force_as_Competing_Mechanisms.md) |
| §5.13 | the pair force in the first-order step: why FO-b-PMX-K16 is better trained without it; the step probe (alignment with the landscape force, roughness, sub-kick refinement) at step 500 and at the best checkpoint, against PMX-K16 (2026-11-24) | [Pair_Force_in_the_First_Order_Step.md](Pair_Force_in_the_First_Order_Step.md) |
| book §27 | the well-gap theory of §27 tested on the nine first/second-order twins: anharmonicity, the corpus channels, the twins' matched well gap, and the realized memory measured by replay; calls WG1 to WG8 (2026-12-01, scored: WG1, WG5, WG6, WG7 hit; WG2, WG3, WG4, WG8 miss; the realized damping is the dial's) | [Well_Gap_Tests_on_the_Twins.md](Well_Gap_Tests_on_the_Twins.md) |
| corrections | 2026-11-25: layer 0 read with layer 1's depth code by five scripts; what was affected, corrected numbers, what was audited | [Depth_Code_Correction.md](Depth_Code_Correction.md) |
| §5.13 | CPU inference: cost, the memory switches, the bound without the pair force | [CPU_Inference_Benchmark.md](CPU_Inference_Benchmark.md) |
| §5.15 | Poisson-mode wells: PM1, PM1-cap, PMX | [Poisson_Mode_Wells_PM1_PMX.md](Poisson_Mode_Wells_PM1_PMX.md) |
| §5.18 | what makes a model refinement-ready (RR) | [Refinement_Readiness_RR.md](Refinement_Readiness_RR.md) |
| §5.19 | refinement invariance: the two failure modes, FLOW-R, the scope caveat and RT1–RT3 | [Refinement_Invariance_Tests.md](Refinement_Invariance_Tests.md) |
| §5.20–§5.21 | what each coupling costs when removed (CD), and the trained-without factorial (VF) | [Coupling_Removal_Costs_CD.md](Coupling_Removal_Costs_CD.md) |
| §5.21 | VF0, F3.1 trained without the pair force: configuration, build and switch checks, calls, launch (set up 2026-11-22); **scored 2026-11-26**: settled 61.06, VF-a and VN1 hit, VN2 misses; with SR2 and SR2-NP a two-by-two of the stiff-mode step and the pair force (interaction 0.052 nats); the layer-0 landscape stiffened fourfold | [VF0_F31_Without_Pair_Force.md](VF0_F31_Without_Pair_Force.md) |
| §5.22 | spontaneous synchronization and semantic binding (SY) | [Synchronization_Tests_SY.md](Synchronization_Tests_SY.md) |
| §5.25 | the exchange field against the reverse channel (XR, parts A and B) | [Exchange_Field_Routes_XR.md](Exchange_Field_Routes_XR.md) |
| §7 | the publication audit of 2026-09-27 | [Publication_Audit_2026_09.md](Publication_Audit_2026_09.md) |

§5.13 holds most of the later work, so it is split across eleven notes by topic. A few labels are reused in the log for unrelated things (C1, M1, DP1–DP3); each note says which one it means.

## Reading paths

- **The programme in brief.** [Ladder_Protocol_Overview.md](Ladder_Protocol_Overview.md), then [Ladder_Early_Arms_Results.md](Ladder_Early_Arms_Results.md) and [Matched_GPT2_Baselines.md](Matched_GPT2_Baselines.md).
- **First against second order.** [First_vs_Second_Order_Series.md](First_vs_Second_Order_Series.md), [Code_Set_First_vs_Second_Order.md](Code_Set_First_vs_Second_Order.md), [SR_Series_Settling_and_Refinement.md](SR_Series_Settling_and_Refinement.md), then [Second_Order_Memory_Probes.md](Second_Order_Memory_Probes.md), and [Well_Gap_Tests_on_the_Twins.md](Well_Gap_Tests_on_the_Twins.md).
- **Refinement and the continuous flow.** [Refinement_Invariance_Tests.md](Refinement_Invariance_Tests.md), [The_Per_Layer_Flow_Test.md](The_Per_Layer_Flow_Test.md), [The_Per_Layer_Flow_Test_on_Fresh_Batches.md](The_Per_Layer_Flow_Test_on_Fresh_Batches.md), [Near_Flow_Criteria.md](Near_Flow_Criteria.md), [Refinement_Readiness_RR.md](Refinement_Readiness_RR.md), [Code_Refinement_and_Router_Probes.md](Code_Refinement_and_Router_Probes.md).
- **The wells.** [Poisson_Mode_Wells_PM1_PMX.md](Poisson_Mode_Wells_PM1_PMX.md), [Code_Dead_Wells_and_Screens.md](Code_Dead_Wells_and_Screens.md), [Well_Screen_and_Precision.md](Well_Screen_and_Precision.md).
- **Depth and data.** [L4_Diagnosis_and_D_Series.md](L4_Diagnosis_and_D_Series.md), [Code_Depth_Runs.md](Code_Depth_Runs.md), [SR2_L1_and_Decay_Noise.md](SR2_L1_and_Decay_Noise.md), [Two_Billion_Token_Runs.md](Two_Billion_Token_Runs.md), [Conservative_Parity_at_2B_Plan.md](Conservative_Parity_at_2B_Plan.md).
- **Routing and couplings.** [Abstract_Gating_Runs.md](Abstract_Gating_Runs.md), [Exchange_Field_Routes_XR.md](Exchange_Field_Routes_XR.md), [Coupling_Removal_Costs_CD.md](Coupling_Removal_Costs_CD.md), [Synchronization_Tests_SY.md](Synchronization_Tests_SY.md).
- **Cost.** [CPU_Inference_Benchmark.md](CPU_Inference_Benchmark.md), [VPhi_Force_Checkpointing.md](VPhi_Force_Checkpointing.md).

## Conventions

Every note opens with a "What this note is" paragraph and its date, keeps the log's section numbers and entry anchors next to its headings, reports numbers and verdicts as the log records them, and says plainly when the log records no result. New results go into a note in this folder, one topic per file, not into the log.
