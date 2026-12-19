# Mean Field: Index

**What this folder is.** The results of the mean-field programme: one note per probe or arm, each with its definitions, method, results and scored calls. The programme itself, its theory and its proposals stay where the book links them, at the top of `companion_notes/` (listed below). (Index written 2026-11-22.)

## The notes

| note | topic |
| --- | --- |
| [Probe_A_Field_Pair_Force.md](Probe_A_Field_Pair_Force.md) | Probe A (CPU, 2026-11-22): can a field stand in for the trained pair force? Seven models. On F3.1 (and PM1) a context-free landscape with one centre recovers 94% (97%) of the [removal cost](../depth_ladder/Coupling_Removal_Costs_CD.md#n-removal-cost) and the causal field adds nothing; the larger the pair force, the more field-like; the wells hypothesis is not supported; SO-CODE 90%, FO-b-PMX-K16 63 to 74%, SR2 about half of a small force. L8-CODE 76% of the loss, but its deep layers' force is not field-like. A1 hit; A2, A3, A4, A5 missed (A4's threshold sat at its ceiling); A2's miss fires the stop gate for the field arm, for the author to rule on |
| [Kernel_Mean_Field_Pair_Force.md](Kernel_Mean_Field_Pair_Force.md) | a proposal with two CPU tests (2026-12-18): replace the routed (top-16) pair force by a separable kernel averaged over every earlier token with weight one over its position, computed as a cumulative mean (time linear in the context, a fixed decoding state, a closed-form force, still conservative); why the routed force has no mean-field limit; SARF from it as the gradient of a dot product of two structure vectors (kernel mean embeddings); test KM-A on F3.1 and FO-b-PMX-K16 (the trained kernel averaged, its fitted separable surrogate, random features at three sizes; a subsampling reading of convergence with the number of particles) and test KM-T (CPU training-step and inference timing); calls KM1–KM6 and KT1–KT3 confirmed and scored 2026-12-18, one of nine hits (KM1): the trained kernel averaged over every earlier token beats the routed force on both models (by 0.048 and 0.041 nats; causality checked end to end); the separable fit, not the feature count, loses about half of the value; the routed force stops converging as sources are added, the fields do not; the field removes 59% of the pair force's CPU step cost |
| [Repairing_the_Kernel_Mean_Field_Surrogate.md](Repairing_the_Kernel_Mean_Field_Surrogate.md) | two CPU tests that follow KM-A (2026-12-19): KM-R repairs the separable surrogate step by step (a per-position scale for the first 16 positions; a fit to the force rather than to the pair values; a mixture of Gaussians over the type distance and the distance, which carries the force of one over the distance that a constant drops; the distance on 32 principal directions so that random features can carry its force) on F3.1 and FO-b-PMX-K16; KT-D times the router-free trained kernel (with a memory-bounded recompute in training) and the mixture in a CPU step; calls KR1–KR6 confirmed 2026-12-19; KT-D a measurement without calls |
| [Pair_Force_By_Layer_L8_CODE.md](Pair_Force_By_Layer_L8_CODE.md) | the pair force layer by layer in the eight-layer code model (CPU, 2026-11-22): calls PL1–PL3 hit on their letter; layer 0 is the costliest single layer, but layers 1 to 7 together carry more (0.034 nats against 0.019), redundantly; the deep layers' pair force is not field-like; its routers avoid the answer token |

## The programme and its background

| note | topic |
| --- | --- |
| [Mean_Field_PARFLM_Programme.md](../Mean_Field_PARFLM_Programme.md) | the pre-registered programme: probes A to E, VF0, the field arm, decision gates |
| [Macroscopic_Limits_of_the_Conservative_Step.md](../Macroscopic_Limits_of_the_Conservative_Step.md) | the proposal: replacing per-token physics by field equations |
| [Mean_Field_Theory_for_Particle_Language_Models.md](../Mean_Field_Theory_for_Particle_Language_Models.md) | a study guide to mean-field theory, and Probe C |
| [Pair_Force_Recall_Split_FO_b_PMX_K16.md](../productization/Pair_Force_Recall_Split_FO_b_PMX_K16.md) | the CPU test that preceded Probe A: the pair force does no addressing |
