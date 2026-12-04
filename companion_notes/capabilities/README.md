# Capabilities of the Conservative Design

**What this folder is.** Notes on what the conservative design could offer beyond perplexity that a transformer cannot easily offer, built on three properties measured on the Gen 3 models: every force is the gradient of a scalar potential (the step is exactly conservative per token, at fixed context), each layer's step is a coarse sample of a convergent continuous flow (near-flow), and the well bank is local (from layer 1 on, at most four of eight wells carry a token's curvature). Each note states a candidate capability, what it rests on, how it would be built, and the test that decides it. Status 2026-12-04: one test (CG8, whether the trajectory's energy predicts the model's own errors) was scored: no energy or geometry signal adds 0.01 to the softmax entropy on either Gen 3 model, so that capability is unshown; the three candidates below are proposals, none built. Book section 18d ("What the Conservative Design Adds Beyond Perplexity") gives each one paragraph and points here.

## What the properties buy, and what they do not

- **Conservativity.** Each token carries an energy, kinetic plus potential, and the change of its state splits exactly into the work each potential term did. This holds within a layer, where the token's landscape is fixed; between layers the landscape is rebuilt from the new context.
- **Near-flow.** SR2-NP-L8's per-layer flow converges 0.191 nats from the trained model on the FLOW-R batches (0.200 on [Cell 6b-7](../depth_ladder/Ladder_Notebook_Diagnostic_Cells.md#n-cell-6b-7)'s); FF14, the parameter-matched GPT-2, sits 5.03 nats from the flow its blocks would define ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md), §6; [Depth_Smoothness_GPT2_vs_Conservative.md](../transformer/Depth_Smoothness_GPT2_vs_Conservative.md)).
- **Locality.** From layer 1 on, the four strongest of the eight wells carry each token's whole curvature ([05_Route_2_Dominant_Wells.md](../productization/eigensolves_optimization/05_Route_2_Dominant_Wells.md)).
- **The limit.** Every trained model lies closer to its training target than its own flow does: the flow costs 0.10 to 0.75 nats, and running past the trained depth time costs from +35% (SR2) to +956% (PMX). More compute does not make these models better; any capability that spends more compute has to be trained for it.

## Notes

| note | what it proposes | status |
| --- | --- | --- |
| [Energy_Signal_and_Model_Errors.md](Energy_Signal_and_Model_Errors.md) | CG8: whether the energy and geometry of a token's trajectory predict the model's own errors beyond the softmax entropy; what the per-token energy is, what the step does to it, what the registered signal measures | scored 2026-12-04: all four calls hit; no signal adds 0.01 to the entropy, capability unshown |
| [Elastic_Depth_with_an_Error_Estimate.md](Elastic_Depth_with_an_Error_Estimate.md) | choosing the number of steps at inference, per model or per token, with an error law and a per-token error estimate | proposal; needs a training run |
| [Steering_by_Added_Potentials.md](Steering_by_Added_Potentials.md) | adding a user-defined potential at inference: bounded, composable, with an exact report of its effect | proposal; CPU test designed |
| [Local_Edits_by_Inserting_Wells.md](Local_Edits_by_Inserting_Wells.md) | changing what a model completes in one region of state space by inserting a well, with an effect that decays with distance | proposal; after the bank-as-memory test |

CG8's registration and calls are in [Side_Probes_CG8_DP_F0_RF_MT_BF.md](../depth_ladder/Side_Probes_CG8_DP_F0_RF_MT_BF.md) (§5.12); its problem statement and analysis are in [Energy_Signal_and_Model_Errors.md](Energy_Signal_and_Model_Errors.md).
