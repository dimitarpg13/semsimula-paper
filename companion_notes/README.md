# Companion Notes: Index by Topic

**What this is.** Every note in this folder, grouped by topic, one line each. A note that belongs to two topics is listed under both. The notes stay where they are: the book and the Hugging Face model cards link to them by path. (Index written 2026-11-21.)

**Folders with their own index.**

- [depth_ladder/](depth_ladder/README.md): the depth-ladder programme, the conservative models trained one mechanism at a time against a matched GPT-2; includes the recall pathway probe, the velocity and the pair force as competing mechanisms, and why a first-order model is better trained without the pair force.
- [productization/](productization/README.md): making the conservative core cheap to run, stage by stage.
- [mean_field/](mean_field/README.md): results of the mean-field programme, one note per probe or arm (Probe A, the pair force by layer, and the kernel mean-field pair force).
- [transformer/](transformer/README.md): the attention-based transformer read as a dynamical system (depth as time, layers as steps of a discrete-time flow, tokens as interacting particles): the literature and what it means for the conservative models.
- [semantic_templates/](semantic_templates/README.md): building semantic templates into the models: where and when a template search may start, and the measurements that test it.
- [training_instabilities/](training_instabilities/README.md): the training instabilities of Fock-PARFLM with a structured $V_\theta$, and the CfC+BAOAB integrator with its mitigations.
- [layernorm/](layernorm/README.md): the LayerNorm projection that ends every layer step of the second-order models: what it does, what removing it costs and breaks, what can replace it, and at which layers it is needed (from December 2026).
- [pair_force_without_content/](pair_force_without_content/README.md): the context channels without their content term: what the term buys and costs, and whether the pair force, a wider router, the mixture pair force or the particle registers' routes take over the reading of earlier tokens by content (from December 2026)
- [pair_reaction/](pair_reaction/README.md): the pair force with its reaction: the mutual law against the one-way law of the trained models, tested on short sequences with every prefix settled as its own system, and what each law gives for forces between structures.
- [causal_auditing/](causal_auditing/README.md): auditing the models for causal leaks: what the audits measure, what their verdicts mean, and the cases where a verdict and the model disagreed (from December 2026; the earlier leak notes stay at the top level).
- [deep_dives/](deep_dives/): long-form Word documents (with PDFs): the SPLM model and code, the structured scalar potential, the Poisson-mode registers and semantic templates, and the Jacobi metric; and [layer_step_and_micro_batching/](deep_dives/layer_step_and_micro_batching/README.md), a code-level deep dive into the training step of SR2-NP-L8.
- [figures/](figures/): the figures of the notes and the scripts that make them (`_make_<topic>_figs.py`).

---

## Contents

1. [Framework foundations](#framework-foundations)
2. [Related work and comparisons](#related-work-and-comparisons)
3. [Transformer hidden-state dynamics and the case for conservative models](#transformer-hidden-state-dynamics-and-the-case-for-conservative-models)
4. [SPLM: the scalar-potential language model](#splm-the-scalar-potential-language-model)
5. [The context channels](#the-context-channels)
6. [The context potential and its wells](#the-context-potential-and-its-wells)
7. [The pair potential (PARF, SARF)](#the-pair-potential-parf-sarf)
8. [The Fock mechanism: exchange field, registers, reverse channel](#the-fock-mechanism-exchange-field-registers-reverse-channel)
9. [Doi–Peliti dynamics and the registers](#doipeliti-dynamics-and-the-registers)
10. [Semantic templates, execution and chain-of-thought](#semantic-templates-execution-and-chain-of-thought)
11. [Expressivity and the simulator programme (v0 to v3)](#expressivity-and-the-simulator-programme-v0-to-v3)
12. [Integrators and CfC+BAOAB](#integrators-and-cfcbaoab)
13. [Langevin dynamics](#langevin-dynamics)
14. [Damping and the overdamped limit](#damping-and-the-overdamped-limit)
15. [First order against second order](#first-order-against-second-order)
16. [Jacobi metric and Riemannian geodesics](#jacobi-metric-and-riemannian-geodesics)
17. [Attention](#attention)
18. [Hybrids: SPLM with attention, Helmholtz architectures](#hybrids-splm-with-attention-helmholtz-architectures)
19. [Synchronization, clustering and mean-field limits](#synchronization-clustering-and-mean-field-limits)
20. [Capabilities beyond perplexity](#capabilities-beyond-perplexity)
21. [Causal leaks and auditing](#causal-leaks-and-auditing)
22. [Training: gradients, memory, tuning](#training-gradients-memory-tuning)
23. [The book: planning and audits](#the-book-planning-and-audits)
24. [Writing the notes](#writing-the-notes)

---

## Framework foundations

- [On_the_Interpretation_of_Hidden_State](On_the_Interpretation_of_Hidden_State.md): what a hidden state is in the framework: phase-space coordinates rather than latent features
- [On_the_Interpretation_of_Semantic_Mass](On_the_Interpretation_of_Semantic_Mass.md): per-token semantic mass, read through transformer mechanisms
- [On_The_Existence_of_Acceleration_in_Semantic_Structures](On_The_Existence_of_Acceleration_in_Semantic_Structures.md): evidence for acceleration (deceleration) in hidden-state trajectories, against the first-order STP picture
- [STP_Loss_Is_An_Emergent_Property_Of_The_Energy_Landscape_Defined_By_Gaussian_Well_Potential](STP_Loss_Is_An_Emergent_Property_Of_The_Energy_Landscape_Defined_By_Gaussian_Well_Potential.md): the STP loss as an emergent property of a Gaussian-well energy landscape
- [Single_Particle_Hilbert_Space_in_Semantic_Simulation](Single_Particle_Hilbert_Space_in_Semantic_Simulation.md): from semantic densities to Fock space under the classical (Doi–Peliti) commitment
- [Fisher_Information_in_the_Single_Particle_Hilbert_Space](Fisher_Information_in_the_Single_Particle_Hilbert_Space.md): Fisher information and the Fisher–Rao line element: foundations, identifiability, and the Fisher geometry of the Gaussian modes
- [Overlap_Distance_in_Semantic_Simulation](Overlap_Distance_in_Semantic_Simulation.md): the overlap distance: definition, geometry, and what it means for the Fock-space (v2) formalism
- [Pairwise_vs_Aggregate_Decay_in_Semantic_Space](Pairwise_vs_Aggregate_Decay_in_Semantic_Space.md): why the pair force needs a partner cap and the Gaussian well does not
- [Potential_Wells_Temperature_and_Boltzmann-Gibbs_Theory](Potential_Wells_Temperature_and_Boltzmann-Gibbs_Theory.md): statistical-mechanical foundations of the structured potential: wells, temperature, Boltzmann–Gibbs
- [Hamiltonian_Flow_in_the_Semantic_Simulation_Framework](Hamiltonian_Flow_in_the_Semantic_Simulation_Framework.md): what the Lagrangian commitment buys, where a Hamiltonian flow exists in the code, and where trained models leave it
- [Forced_Lagrangian_Reformulation](Forced_Lagrangian_Reformulation.md): the thesis document: reformulating the framework around the non-conservative forces, after the geodesic reading closed
- [Continuous_Learning_in_Semantic_Simulation-based_models_vs_with_Transformer_models](Continuous_Learning_in_Semantic_Simulation-based_models_vs_with_Transformer_models.md): continuous learning in framework models against transformers (speculative; conjectures pending)


## Related work and comparisons

- [Hidden_States_Semantic_Tube_Geodesics_and_Semantic_Structures](Hidden_States_Semantic_Tube_Geodesics_and_Semantic_Structures.md): Huang et al.'s Semantic Tube Prediction compared with the Semantic Simulation framework
- [The_Impact_of_Brownian_Motion_on_Perplexity_in_Attention-Based_Transformers_and_SPLM](The_Impact_of_Brownian_Motion_on_Perplexity_in_Attention-Based_Transformers_and_SPLM.md): the training ODE and inference SDE behind STP, and what Brownian motion does to perplexity in transformers and SPLM
- [SemSimula_connection_to_Hopfield_networks_and_Restricted_Boltzman_Machines](SemSimula_connection_to_Hopfield_networks_and_Restricted_Boltzman_Machines.md): the framework against Hopfield networks and restricted Boltzmann machines
- [Lessons_from_AlphaFold](Lessons_from_AlphaFold.md): what AlphaFold teaches about forces, the move from Verlet to BAOAB, and potential harvesting
- [Parallels_and_Lessons_from_Liquid_Neural_Networks](Parallels_and_Lessons_from_Liquid_Neural_Networks.md): a comparison with liquid neural networks (the origin of the CfC integrator) and their path to product


## Transformer hidden-state dynamics and the case for conservative models

- [Evidence_for_second_order_ODE_governing_evolution](Evidence_for_second_order_ODE_governing_evolution.md): the case for a second-order ODE behind transformer hidden states, with the overdamped synthesis
- [first_order_ODE_rejection_pre-registered_protocol](first_order_ODE_rejection_pre-registered_protocol.md): pre-registered test: can a first-order ODE be rejected for transformer hidden-state dynamics?
- [The_Failure_of_Conservative_Models_to_explain_hidden_state_trajectories](The_Failure_of_Conservative_Models_to_explain_hidden_state_trajectories.md): why conservative fits fail on pretrained transformer trajectories (the E-init post-mortem)
- [Considered_Non-Autonomous_Conservative_Mechanisms](Considered_Non-Autonomous_Conservative_Mechanisms.md): the candidate governing equations considered for transformer dynamics, up to the non-autonomous conservative class
- [Addendum_Non_Autonomous_Fields_For_Appendix_A](Addendum_Non_Autonomous_Fields_For_Appendix_A.md): reader's guide to the book's Appendix A on non-autonomous conservative fields
- [P-rot-6_transformer_dynamics](P-rot-6_transformer_dynamics.md): a damped equation with a velocity-coupled skew force, tied to the key–value asymmetry of attention
- [transformer/Transformers_as_Dynamical_Systems](transformer/Transformers_as_Dynamical_Systems.md): reading guide to the papers that read a transformer as a dynamical system: Euler and splitting steps, clustering on the sphere, when attention is a gradient flow, rank collapse (2026-11-27)
- [transformer/Depth_Smoothness_GPT2_vs_Conservative](transformer/Depth_Smoothness_GPT2_vs_Conservative.md): does the depth trajectory sample a smooth flow? SR2-NP-L8 against the parameter-matched GPT-2, measured the same way; calls DSM1 to DSM6 (2026-12-01); FF14-2B beside SR2-NP-L8-2B, no calls (2026-12-31)
- [transformer/Laminar_or_Turbulent_The_Flow_Analogy](transformer/Laminar_or_Turbulent_The_Flow_Analogy.md): is a transformer a turbulent flow and a conservative model a laminar one? The smoothness half is measured; the regime and chaos halves are not; a fairer framing (2026-12-13)
- [Conservative_by_Construction_Language_Models](Conservative_by_Construction_Language_Models.md): the design rationale for language models that are conservative by construction (SPLM)
- [The_Overdamped_Limit_and_The_Position_of_The_2nd_Order_Lagrangian_Framework](The_Overdamped_Limit_and_The_Position_of_The_2nd_Order_Lagrangian_Framework.md): where the second-order framework stands given that transformers and SPLM look overdamped


## SPLM: the scalar-potential language model

- [Conservative_by_Construction_Language_Models](Conservative_by_Construction_Language_Models.md): the design rationale for language models that are conservative by construction (SPLM)
- [Training_and_Inference_with_SPLM](Training_and_Inference_with_SPLM.md): how SPLM is trained and run: the loop, the forces through nested autograd, the inference pipeline
- [On_Modeling_Semantic_Energy_Field_into_SPLM](On_Modeling_Semantic_Energy_Field_into_SPLM.md): how SPLM represents the framework's energy field: well, PARF, SARF and semantic mass
- [Next_Model_Experiments_for_SPLM](Next_Model_Experiments_for_SPLM.md): a prioritised catalogue of experiments for SPLM (source of the E1 and E3 programmes)
- [Replacing_The_Conservative_Mechanism_of_SPLM_with_First_Order](Replacing_The_Conservative_Mechanism_of_SPLM_with_First_Order.md): can SPLM's second-order step be replaced by a first-order gradient flow?
- [SPLM-1_ablation_pre-registered_protocol](SPLM-1_ablation_pre-registered_protocol.md): pre-registered protocol: the first-order ablation SPLM-1
- [SPLM_inference_efficiency_pre-registered_protocol](SPLM_inference_efficiency_pre-registered_protocol.md): pre-registered protocol: inference FLOPs and parameters, SPLM against attention
- [SPLM_inference_first_order_pre-registered_protocol](SPLM_inference_first_order_pre-registered_protocol.md): pre-registered protocol: the Markov-order test on SPLM inference
- [SPLM_scaleup_pre-registered_protocol](SPLM_scaleup_pre-registered_protocol.md): pre-registered protocol: the SPLM scale-up de-risking experiment (E9)
- [Energetic_Minima_Alternatives](Energetic_Minima_Alternatives.md): three alternatives to a free $V_\theta$ for keeping energetic minima, retrained after the leak fix
- [Semantic_Attractor_Extraction](Semantic_Attractor_Extraction.md): extracting the attractors (local minima) of a trained $V_\theta$
- [Memorization_Capabilities_of_the_SPLM_Family_of_Models](Memorization_Capabilities_of_the_SPLM_Family_of_Models.md): what the SPLM family can memorise, and through which mechanisms
- [CUDA_Memory_Errors_with_SPLM_Designs](CUDA_Memory_Errors_with_SPLM_Designs.md): a catalogue of the out-of-memory events in the PARF arms of the May 2026 pilot


## The context channels

- [Multi-Channel_vs_Single_Channel_Xi_SPLM_Design](Multi-Channel_vs_Single_Channel_Xi_SPLM_Design.md): why $\xi$ moved from one channel to several: the design analysis
- [SPLM_multichannel_xi_pre-registered_protocol](SPLM_multichannel_xi_pre-registered_protocol.md): pre-registered protocol: the multi-channel $\xi$ scale-up (E11)
- [Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM](Reducing_Information_Bottleneck_In_Multi-Channel_Xi_SPLM.md): information-theoretic case for redesigning the $\xi$ block: K-EMA, HiPPO-LegT and S4D bases
- [Xi_Bottleneck_Diagnosis_Phase5](Xi_Bottleneck_Diagnosis_Phase5.md): diagnosing the plateau of the Gaussian-well Fock-PARFLM v2.1 at PPL ~222 on OpenWebText
- [Context_Mixing_Mechanisms_in_the_Conservative_Framework](Context_Mixing_Mechanisms_in_the_Conservative_Framework.md): the context-mixing mechanism of Fock-PARFLM v2.1 and four conservative alternatives
- [Analytic_Multi_Channel_Integration_in_Structured_Vtheta](Analytic_Multi_Channel_Integration_in_Structured_Vtheta.md): integrating several context channels analytically in one structured $V_\theta$ well
- [pair_force_without_content/00_Context_Channels_Without_the_Content_Term](pair_force_without_content/00_Context_Channels_Without_the_Content_Term.md): overview of the series: terms, the problem, the questions and the arms, moving-average and content-addressed channels defined side by side, what could stand in for the content term, discussion, first readings
- [pair_force_without_content/01_Design_and_Calls](pair_force_without_content/01_Design_and_Calls.md): does the pair force take over the reading by content when the channels are moving averages? SR2-NC and SR2-NP-NC against SR2 and SR2-NP (design; calls confirmed 2026-12-28)
- [pair_force_without_content/02_Top_K_64_Arm](pair_force_without_content/02_Top_K_64_Arm.md): SR2-NC with the router keeping 64 earlier tokens instead of 16: does coverage limit the pair force's read by content? Build check, calls PK1 to PK4 (confirmed 2026-12-28), stop rule at step 15,000, card and time. Stopped by its rule at step 15,000: 2.27% behind SR2-NC, PK4 misses; at step 15,000 PK1 hits at layer 0 and PK2 and PK3 miss: the router selects more, the force makes less of it, no copy
- [pair_force_without_content/03_Conservative_Attention_Arm](pair_force_without_content/03_Conservative_Attention_Arm.md): SR2-NP-NC-XF, a conservative attention (G3′'s exchange field) in the pair slot of a model without the content term: can a conservative force take over the reading by content? Build check, calls XF1 to XF5 (confirmed 2026-12-28), card and time
- [pair_force_without_content/07_Register_Path_Arm](pair_force_without_content/07_Register_Path_Arm.md): SR2-NP-NC-RC, the register path in the content term's place: can a route with a decoding state of fixed size take over the reading by content? Build check, calls RC1 to RC5 (confirmed 2026-12-29), card, time and order
- [pair_force_without_content/10_SR2_NP_NC_RC_Results](pair_force_without_content/10_SR2_NP_NC_RC_Results.md): SR2-NP-NC-RC finished: the register path over moving-average channels settles at 64.06 against SR2-NP's 58.51 (RC3 misses) and 0.086 nats above SR2-NP-NC-XF, the exchange field on the same base; ahead of SR2-NP by up to 0.035 nats early, behind from step 10,500; the read carries the recall (RC4 hits narrowly) but the model hardly copies; the first layer's read is a map of the token's own state, and the read, outside the conservative step, makes the second layer's step
- [pair_force_without_content/09_SR2_NP_NC_XF_Results](pair_force_without_content/09_SR2_NP_NC_XF_Results.md): SR2-NP-NC-XF finished: the exchange field over moving-average channels settles at 58.78 against SR2-NP's 58.51, level within one seed (XF3 misses by 0.46%); ahead by up to 0.152 nats early, caught under the constant learning rate; the field carries the recall (XF4 hits) and the copy, the second layer's step is the field's and the wells stay soft; the three tests of "conservative" on the trained weights
- [pair_force_without_content/08_Conservative_Attention_at_Eight_Layers](pair_force_without_content/08_Conservative_Attention_at_Eight_Layers.md): SR2-NP-NC-XF-L8, the conservative attention arm at eight layers: does the field over moving-average channels hold the level of the content-addressed channels at depth? Read against SR2-NP-L8 and FF14; build check, calls XL1 to XL6 (confirmed 2026-12-29), card and time; results in 13
- [pair_force_without_content/13_SR2_NP_NC_XF_L8_Results](pair_force_without_content/13_SR2_NP_NC_XF_L8_Results.md): SR2-NP-NC-XF-L8 finished and published: the exchange field over moving-average channels at eight layers settles at 55.13 against SR2-NP-L8's 49.27, 0.112 nats apart where the two-layer pair is level (XL1 to XL4 miss, XL5 and XL6 hit; no run at 2B tokens); depth is worth 0.064 nats to it and 0.172 to the content-addressed channels; the best checkpoint read layer by layer: the field acts at every layer and no single layer's field is needed, it carries the recall and copies better than at two layers and than SR2-NP-L8, the wells stay soft; the gap sits at every kind of position, not where a token is recalled; SR2-NP-L8's channels hand its wells the recalled token at layers 2 to 6, the field model's at none
- [pair_force_without_content/11_The_Budget_of_a_Moving_Average_Bank](pair_force_without_content/11_The_Budget_of_a_Moving_Average_Bank.md): moving-average channels against content-addressed ones as mechanisms: the budget identity (five moving averages hold five tokens' worth of the earlier tokens, however the decays are set), a bound with no assumption on the states, what the content term adds, the budget of the trained banks, and a recall test trained on CPU (0.006 against 0.998 of the wanted item among 128)
- [pair_force_without_content/12_Testing_the_Cause_of_the_Eight_Layer_Gap](pair_force_without_content/12_Testing_the_Cause_of_the_Eight_Layer_Gap.md): a plan for deciding why the model with moving-average channels and the exchange field gains almost nothing from depth: four explanations, the readings on the trained models, the arms SR2-NP-XF-L8 and SR2-NP-NC-L8, an arm that hands the field's read to the well bank, and the calls (confirmed 2026-12-31); the readings on the two trained models are in 13
- [pair_force_without_content/04_Content_Routes_Compared](pair_force_without_content/04_Content_Routes_Compared.md): the routes to earlier tokens compared (routed pair force, conservative attention = the exchange field, register path, content-addressed channel): the exchange field is attention at frozen routing and the same class as Alternative A; pair force and attention are not nested; the measured values side by side
- [pair_force_without_content/05_Against_the_Frozen_Tables_Arm](pair_force_without_content/05_Against_the_Frozen_Tables_Arm.md): the deficit of the arm without the content term beside the deficit of the frozen-tables arm: the same size at equal steps (0.20 nats at step 19,500), each worth half the training steps, 0.24% of the trained parameters against 50%; interim
- [pair_force_without_content/06_SR2_NC_Results](pair_force_without_content/06_SR2_NC_Results.md): SR2-NC finished: settled 75.54 against SR2's 58.32 (0.259 nats); the gap over the run; PF3 hits, PF4 and PF5 miss; the copy test, the recall probe, an idle second layer, the ablations (the moving averages carry about three quarters of what the content-addressed channels carry); model card and collection


## The context potential and its wells

- [Structured_VTheta_Design_and_Theory](Structured_VTheta_Design_and_Theory.md): structured, analytically differentiable parameterisations of $V_\theta$: theory and derivation
- [Structured_VTheta_Memory_Anatomy](Structured_VTheta_Memory_Anatomy.md): why fewer $V_\theta$ parameters do not prevent out-of-memory errors
- [Analytic_Multi_Channel_Integration_in_Structured_Vtheta](Analytic_Multi_Channel_Integration_in_Structured_Vtheta.md): integrating several context channels analytically in one structured $V_\theta$ well
- [Dead_Wells_in_the_Joint_V_theta_Bank](Dead_Wells_in_the_Joint_V_theta_Bank.md): XI6-CODE's failure: wells of the joint $V_\theta$ bank that die, and two mitigations
- [Minimum_Well_Count_for_Conservative_Models](Minimum_Well_Count_for_Conservative_Models.md): how many wells a conservative model uses and how many it needs
- [Potential_Wells_Temperature_and_Boltzmann-Gibbs_Theory](Potential_Wells_Temperature_and_Boltzmann-Gibbs_Theory.md): statistical-mechanical foundations of the structured potential: wells, temperature, Boltzmann–Gibbs
- [Structural_Stability_of_Learned_Potentials_in_Semantic_Simulation](Structural_Stability_of_Learned_Potentials_in_Semantic_Simulation.md): is the learned potential landscape structurally stable?
- [Portable_Learned_Potentials_and_Transplant_Map](Portable_Learned_Potentials_and_Transplant_Map.md): when a trained well landscape ($V_\theta$, $V_\phi$) can be reused in another run or model
- [Energetic_Minima_Alternatives](Energetic_Minima_Alternatives.md): three alternatives to a free $V_\theta$ for keeping energetic minima, retrained after the leak fix
- [Semantic_Attractor_Extraction](Semantic_Attractor_Extraction.md): extracting the attractors (local minima) of a trained $V_\theta$
- [Competing_Mechanisms_Families_Dominance_and_Substitution](Competing_Mechanisms_Families_Dominance_and_Substitution.md): which mechanism families dominate or substitute for one another in the conservative core


## The pair potential (PARF, SARF)

- [PARF_Augmented_SPLM_Architecture_v2](PARF_Augmented_SPLM_Architecture_v2.md): the PARF-augmented SPLM (PARFLM): a framework-native routing architecture
- [PARF-SPLM_Path_Forward_and_Experiments](PARF-SPLM_Path_Forward_and_Experiments.md): experiment record of the PARF-SPLM (Q9c) path
- [Structured_VPhi_Design_and_Theory](Structured_VPhi_Design_and_Theory.md): the structured pair potential $V_\phi$: design, theory and analysis
- [On_Training_the_PARF_Force](On_Training_the_PARF_Force.md): how $V_\phi$ is trained, what it costs, the alternatives, and the recommended path
- [On_the_MLP_Layer_modeling_pairwise_potential](On_the_MLP_Layer_modeling_pairwise_potential.md): the unstructured MLP variant of $V_\phi$
- [Gumbel_sparsity_method](Gumbel_sparsity_method.md): the Stage 1.5 Gumbel-softmax sparsity method for the pair potential
- [On_Gumbel_softmax_sparsity_applied_to_V_phi](On_Gumbel_softmax_sparsity_applied_to_V_phi.md): Gumbel-softmax sparsity for $V_\phi$: theory and practice, Stage 1 against Stage 1.5
- [PARF_Stage_1_5b_design](PARF_Stage_1_5b_design.md): design of the gathered top-k $V_\phi$ (Stage 1.5b)
- [On_Modeling_SARF_forces_in_PARF_augmented_SPLM_architectures](On_Modeling_SARF_forces_in_PARF_augmented_SPLM_architectures.md): SARF and its derivation from PARF: why SARF should not be a separate learnable force
- [SARF_Anchor_Placement_From_Converged_Gaussian_Centres](SARF_Anchor_Placement_From_Converged_Gaussian_Centres.md): placing the SARF anchors from the converged centres of learned Gaussian wells
- [Pairwise_vs_Aggregate_Decay_in_Semantic_Space](Pairwise_vs_Aggregate_Decay_in_Semantic_Space.md): why the pair force needs a partner cap and the Gaussian well does not
- [Gradient_Checkpointing_for_PARF](Gradient_Checkpointing_for_PARF.md): per-layer-step gradient checkpointing for the PARF stack
- [Eliminating_the_Autograd_Dependency_in_VPhi](Eliminating_the_Autograd_Dependency_in_VPhi.md): options for removing the autograd dependency of the $V_\phi$ force (design; nothing measured)
- [pair_force_without_content/00_Context_Channels_Without_the_Content_Term](pair_force_without_content/00_Context_Channels_Without_the_Content_Term.md): overview of the series: terms, the problem, the questions and the arms, moving-average and content-addressed channels defined side by side, what could stand in for the content term, discussion, first readings
- [pair_force_without_content/01_Design_and_Calls](pair_force_without_content/01_Design_and_Calls.md): does the pair force take over the reading by content when the channels are moving averages? SR2-NC and SR2-NP-NC against SR2 and SR2-NP (design; calls confirmed 2026-12-28)
- [pair_force_without_content/02_Top_K_64_Arm](pair_force_without_content/02_Top_K_64_Arm.md): SR2-NC with the router keeping 64 earlier tokens instead of 16: does coverage limit the pair force's read by content? Build check, calls PK1 to PK4 (confirmed 2026-12-28), stop rule at step 15,000, card and time. Stopped by its rule at step 15,000: 2.27% behind SR2-NC, PK4 misses; at step 15,000 PK1 hits at layer 0 and PK2 and PK3 miss: the router selects more, the force makes less of it, no copy
- [pair_force_without_content/03_Conservative_Attention_Arm](pair_force_without_content/03_Conservative_Attention_Arm.md): SR2-NP-NC-XF, a conservative attention (G3′'s exchange field) in the pair slot of a model without the content term: can a conservative force take over the reading by content? Build check, calls XF1 to XF5 (confirmed 2026-12-28), card and time
- [pair_force_without_content/07_Register_Path_Arm](pair_force_without_content/07_Register_Path_Arm.md): SR2-NP-NC-RC, the register path in the content term's place: can a route with a decoding state of fixed size take over the reading by content? Build check, calls RC1 to RC5 (confirmed 2026-12-29), card, time and order
- [pair_force_without_content/10_SR2_NP_NC_RC_Results](pair_force_without_content/10_SR2_NP_NC_RC_Results.md): SR2-NP-NC-RC finished: the register path over moving-average channels settles at 64.06 against SR2-NP's 58.51 (RC3 misses) and 0.086 nats above SR2-NP-NC-XF, the exchange field on the same base; ahead of SR2-NP by up to 0.035 nats early, behind from step 10,500; the read carries the recall (RC4 hits narrowly) but the model hardly copies; the first layer's read is a map of the token's own state, and the read, outside the conservative step, makes the second layer's step
- [pair_force_without_content/09_SR2_NP_NC_XF_Results](pair_force_without_content/09_SR2_NP_NC_XF_Results.md): SR2-NP-NC-XF finished: the exchange field over moving-average channels settles at 58.78 against SR2-NP's 58.51, level within one seed (XF3 misses by 0.46%); ahead by up to 0.152 nats early, caught under the constant learning rate; the field carries the recall (XF4 hits) and the copy, the second layer's step is the field's and the wells stay soft; the three tests of "conservative" on the trained weights
- [pair_force_without_content/08_Conservative_Attention_at_Eight_Layers](pair_force_without_content/08_Conservative_Attention_at_Eight_Layers.md): SR2-NP-NC-XF-L8, the conservative attention arm at eight layers: does the field over moving-average channels hold the level of the content-addressed channels at depth? Read against SR2-NP-L8 and FF14; build check, calls XL1 to XL6 (confirmed 2026-12-29), card and time; results in 13
- [pair_force_without_content/13_SR2_NP_NC_XF_L8_Results](pair_force_without_content/13_SR2_NP_NC_XF_L8_Results.md): SR2-NP-NC-XF-L8 finished and published: the exchange field over moving-average channels at eight layers settles at 55.13 against SR2-NP-L8's 49.27, 0.112 nats apart where the two-layer pair is level (XL1 to XL4 miss, XL5 and XL6 hit; no run at 2B tokens); depth is worth 0.064 nats to it and 0.172 to the content-addressed channels; the best checkpoint read layer by layer: the field acts at every layer and no single layer's field is needed, it carries the recall and copies better than at two layers and than SR2-NP-L8, the wells stay soft; the gap sits at every kind of position, not where a token is recalled; SR2-NP-L8's channels hand its wells the recalled token at layers 2 to 6, the field model's at none
- [pair_force_without_content/04_Content_Routes_Compared](pair_force_without_content/04_Content_Routes_Compared.md): the routes to earlier tokens compared (routed pair force, conservative attention = the exchange field, register path, content-addressed channel): the exchange field is attention at frozen routing and the same class as Alternative A; pair force and attention are not nested; the measured values side by side
- [pair_force_without_content/05_Against_the_Frozen_Tables_Arm](pair_force_without_content/05_Against_the_Frozen_Tables_Arm.md): the deficit of the arm without the content term beside the deficit of the frozen-tables arm: the same size at equal steps (0.20 nats at step 19,500), each worth half the training steps, 0.24% of the trained parameters against 50%; interim
- [pair_force_without_content/06_SR2_NC_Results](pair_force_without_content/06_SR2_NC_Results.md): SR2-NC finished: the pair force does not take over the reading by content (PF3 hits, PF4 and PF5 miss); switching it off costs 4.0% against 1.0% in SR2, and the model cannot copy a repeated random sequence
- [pair_reaction/01_The_Mutual_Pair_Force_Test](pair_reaction/01_The_Mutual_Pair_Force_Test.md): does the reaction on earlier tokens matter? The mutual pair force against the one-way reduction, five arms on Dyck-2 and TinyStories at about 32 tokens, Newton's third law and forces between structures (design; arm names confirmed, calls PR1 to PR7 proposed 2026-12-31)
- [pair_reaction/tech_report/](pair_reaction/tech_report/README.md): technical report on the pair force and its reaction, in seven parts: four force laws and what each costs a causal predictor, the third law and the pair potentials that keep it, the joint energy and the energy balance, forces between structures, the pair force against attention, the modelling options and a staged test programme with calls PR1 to PR14 (analysis and proposal; no model trained)


## The Fock mechanism: exchange field, registers, reverse channel

**The mechanism**

- [Fock_Mechanism_v2.1_Principle_of_Operation](Fock_Mechanism_v2.1_Principle_of_Operation.md): the exchange field and the Fock registers with their reverse channel: how they work, their equations, their relation to attention
- [Improving_the_Fock_Mechanism_to_match_Attention](Improving_the_Fock_Mechanism_to_match_Attention.md): Fock attention experiments, register diagnostics, and the routing resolution hierarchy
- [Conservative_Obstruction_and_Virtual_Particle_Necessity](Conservative_Obstruction_and_Virtual_Particle_Necessity.md): why a conservative model needs a virtual-particle exchange to match attention
- [Attention_Optimality_Conjecture](Attention_Optimality_Conjecture.md): which properties make attention optimal, and what an exchange must have to match it
- [Augmenting_PARFLM_to_handle_MCS_Languages](Augmenting_PARFLM_to_handle_MCS_Languages.md): augmenting PARFLM with Fock registers toward mildly context-sensitive languages
- [Fock_Mechanism_Efficiency_Across_Layer_Depth](Fock_Mechanism_Efficiency_Across_Layer_Depth.md): how much of the register mechanism is live at $L = 1$, 2 and 4
- [Fock_Mechanism_Engagement_MLP_vs_Gaussian_VTheta](Fock_Mechanism_Engagement_MLP_vs_Gaussian_VTheta.md): how strongly the Fock mechanism engages with an MLP against a Gaussian $V_\theta$
- [Fock_Mechanism_Ablation_Study_d384_OpenWebText](Fock_Mechanism_Ablation_Study_d384_OpenWebText.md): ablating the Fock mechanism at $d = 384$ (central claim superseded in magnitude, 2026-09-25)
- [Fock_PARFLM_Conservativity_Diagnostic](Fock_PARFLM_Conservativity_Diagnostic.md): a five-arm diagnostic battery showing Fock-PARFLM v2.1 is conservative by construction
- [Context_Mixing_Mechanisms_in_the_Conservative_Framework](Context_Mixing_Mechanisms_in_the_Conservative_Framework.md): the context-mixing mechanism of Fock-PARFLM v2.1 and four conservative alternatives

**The Fock-PARFLM scale-up runs (July–August 2026)**

- [Fock-PARFLM_Scale-Up_Comparative_Experiments](Fock-PARFLM_Scale-Up_Comparative_Experiments.md): code-verified parameter counts at $d = 384$, 768 and 1024 against matched GPT-2
- [Fock-PARFLM_d384_Training_Results_OpenWebText](Fock-PARFLM_d384_Training_Results_OpenWebText.md): $d = 384$ training on OpenWebText (perplexities invalidated by the causal leak)
- [Fock-PARFLM_d768_Training_Results_OpenWebText](Fock-PARFLM_d768_Training_Results_OpenWebText.md): $d = 768$ training on OpenWebText (results compromised by the causal leak)
- [Fock-PARFLM_Scale-Up_Gamma_Sweep_Results_and_Damping_Regime_Analysis](Fock-PARFLM_Scale-Up_Gamma_Sweep_Results_and_Damping_Regime_Analysis.md): $\gamma$ sweeps at $d = 384$, 768 and 1024, and the damping regime they show
- [Fock-PARFLM_vs_GPT-2_on_OpenWebText_Next_Steps](Fock-PARFLM_vs_GPT-2_on_OpenWebText_Next_Steps.md): Multi-Xi Fock-PARFLM v2.1 against GPT-2: predicted and measured gap, and what starves the design
- [MLP_VTheta_Fock-PARFLM_on_OWT_d384](MLP_VTheta_Fock-PARFLM_on_OWT_d384.md): the MLP $V_\theta$ Fock-PARFLM at $d = 384$: context channels, the Verlet fallback, planned experiments
- [Xi_Bottleneck_Diagnosis_Phase5](Xi_Bottleneck_Diagnosis_Phase5.md): diagnosing the plateau of the Gaussian-well Fock-PARFLM v2.1 at PPL ~222 on OpenWebText
- [Fock-PARFLM_Causal_Leak_Audit_Results](Fock-PARFLM_Causal_Leak_Audit_Results.md): the Fock-PARFLM v2.1 leak: root cause, magnitude and fix


## Doi–Peliti dynamics and the registers

- [Single_Particle_Hilbert_Space_in_Semantic_Simulation](Single_Particle_Hilbert_Space_in_Semantic_Simulation.md): from semantic densities to Fock space under the classical (Doi–Peliti) commitment
- [Fisher_Information_in_the_Single_Particle_Hilbert_Space](Fisher_Information_in_the_Single_Particle_Hilbert_Space.md): Fisher information and the Fisher–Rao line element: foundations, identifiability, and the Fisher geometry of the Gaussian modes
- [Overlap_Distance_in_Semantic_Simulation](Overlap_Distance_in_Semantic_Simulation.md): the overlap distance: definition, geometry, and what it means for the Fock-space (v2) formalism
- [Quantum_Formalism_Behind_Doi_Peliti_in_Semantic_Simulation](Quantum_Formalism_Behind_Doi_Peliti_in_Semantic_Simulation.md): a primer on the quantum-mechanical formalism that Doi–Peliti borrows
- [Doi_Peliti_Dynamics_of_Semantic_Particles_and_Registers](Doi_Peliti_Dynamics_of_Semantic_Particles_and_Registers.md): the stochastic process the Fock registers implement, derived from the master equation and measured
- [Poisson_Mode_Registers_PM1](Poisson_Mode_Registers_PM1.md): registers whose occupations are exact Poisson means and whose force is a gradient (PM1)
- [Exact_Integration_of_Poisson_Mode_Wells_PMX](Exact_Integration_of_Poisson_Mode_Wells_PMX.md): integrating the Poisson-mode wells exactly inside the damped flow (PMX)
- [Semantic_Templates_as_Doi_Peliti_Reactions](Semantic_Templates_as_Doi_Peliti_Reactions.md): semantic templates as the reaction rules of the Doi–Peliti dynamics, and the repair the join needs


## Semantic templates, execution and chain-of-thought

- [Implementing_Semantic_Templates_A_Path](Implementing_Semantic_Templates_A_Path.md): a staged path to implementing semantic templates
- [Semantic_Templates_as_Doi_Peliti_Reactions](Semantic_Templates_as_Doi_Peliti_Reactions.md): semantic templates as the reaction rules of the Doi–Peliti dynamics, and the repair the join needs
- [The_Particle_Store_Making_Allocation_Real](The_Particle_Store_Making_Allocation_Real.md): the particle store (Stage 0″): design and first results
- [semantic_templates/Admissible_Regions_for_Template_Search](semantic_templates/Admissible_Regions_for_Template_Search.md): where in semantic space and when in training a template search may start: the well frame, context spread, training drift, the admissibility criterion; SR2-NP's settling map
- [semantic_templates/Well_Settling_Map_SR2_NP](semantic_templates/Well_Settling_Map_SR2_NP.md): technical report of the first settling map (CPU, 2026-11-24): the live well keeps its tokens through the decay, but their order inside it is only half kept; no admissible region over that window
- [semantic_templates/Logical_Forms_as_Geometric_Figures](semantic_templates/Logical_Forms_as_Geometric_Figures.md): logical argument forms frozen as small figures: they transfer between models, and record the frame, the restatements and negation rather than validity
- [semantic_templates/Template_Matcher_From_Geometry](semantic_templates/Template_Matcher_From_Geometry.md): report of the first template matcher: a cloud per logical form in a small subspace, fired from the geometry of the premise alone
- [semantic_templates/What_the_Matchers_Read](semantic_templates/What_the_Matchers_Read.md): what the embedding, the layer states and the wells are to a template matcher; why the embedding scores well; particles move away from the wells; what would test the evolution
- [semantic_templates/Template_Matchers_on_the_Dynamics](semantic_templates/Template_Matchers_on_the_Dynamics.md): pre-registration of template matchers that read the layers' displacements and the well frame, against the embedding
- [semantic_templates/Template_Matchers_on_the_Dynamics_SR2_2B](semantic_templates/Template_Matchers_on_the_Dynamics_SR2_2B.md): report of their first run, on SR2-2B: TD2 and TD5 hit, the other three miss; one wording ("unless") drives most of the differences
- [semantic_templates/Template_Matchers_and_Depth](semantic_templates/Template_Matchers_and_Depth.md): pre-registration of the depth arms of the template matchers
- [semantic_templates/Template_Matchers_and_Depth_G2](semantic_templates/Template_Matchers_and_Depth_G2.md): report of the two-layer depth arm (G2)
- [semantic_templates/Template_Matchers_and_Depth_L4](semantic_templates/Template_Matchers_and_Depth_L4.md): report of the four-layer depth arm (L4) and the scoring of TL1 to TL6
- [semantic_templates/Connectives_With_a_Hidden_Negation](semantic_templates/Connectives_With_a_Hidden_Negation.md): the "unless" problem: a connective whose truth function its words do not show, and why the template matchers cannot read it
- [semantic_templates/The_Embedding_Template_Matcher](semantic_templates/The_Embedding_Template_Matcher.md): the embedding-based template matcher step by step, on one premise and its rivals
- [semantic_templates/Hybrid_Template_Matchers](semantic_templates/Hybrid_Template_Matchers.md): theory and proposal: matchers that use the embedding and the layer states together; a logical form as four factors, the residual separation, eight designs with pros and cons, a staged plan (not run)
- [semantic_templates/Hybrid_Step0_Complementarity](semantic_templates/Hybrid_Step0_Complementarity.md): report of step 0 of the hybrid matchers: the readings partly complement each other, two thirds of paraphrases are caught by neither; its separations and "the ceiling is the fit" are corrected by step 1a
- [semantic_templates/Hybrid_Step1a_Fitted_Gate](semantic_templates/Hybrid_Step1a_Fitted_Gate.md): report of step 1a of the hybrid matchers: a fitted paraphrase gate raises the AUROC but gains little at 1% near misses; step 0's separations were overstated 1.8 to 3.9 times; the gate needs the form decision in front of it
- [semantic_templates/Hybrid_Step1b_Null_Check](semantic_templates/Hybrid_Step1b_Null_Check.md): report of step 1b of the hybrid matchers: the null check; the layer states' added separation is real but small for paraphrases, large for the frame
- [semantic_templates/Early_State_Matcher_Runner_Up](semantic_templates/Early_State_Matcher_Runner_Up.md): synthesis: the runner-up matcher (the embedding matcher on the state after the first layer) and why it holds up where the dynamics and joined readings fail; each claim marked measured, derived or hypothesis; not shown to beat a complete hybrid
- [semantic_templates/Lexical_Baseline](semantic_templates/Lexical_Baseline.md): report: the template matcher with token identity instead of vectors scores 0.906 on unseen wordings against the embedding's 0.95 to 0.98; it misses only the 15 inflected clauses, and reads a new wording's frame by the string rule "contains or"
- [semantic_templates/Analogy_and_Context_Test_Set](semantic_templates/Analogy_and_Context_Test_Set.md): design (not run) of a test set where the words do not carry the form: analogy levels L0 to L6 and in-context levels C1 to C4, matched-overlap foils that put string identity at chance, toy figures of why the embedding loses its advantage, threshold-free scoring
- [semantic_templates/Analogy_Test_Calls](semantic_templates/Analogy_Test_Calls.md): the calls for test 2 on the reviewed analogy items, confirmed by the author: readings, gates, and the calls on the embedding and on the layer states.
- [semantic_templates/Analogy_Test_Results](semantic_templates/Analogy_Test_Results.md): test 2 results: the embedding is not displaced by analogy items (word similarity still decides), the layer states add nothing on the two-layer models on these items, no reading binds a name from context through the particle coordinates; C4 is a lead for the states (on the tests that need context the states do beat the embedding: Summary_State_Test, BLogic_Test).
- [semantic_templates/Summary_State_Test](semantic_templates/Summary_State_Test.md): task A, the logical form read from the state at "Therefore" alone (the embedding carries only the position there); calls confirmed and scored: the states at "Therefore" carry the form and which clause was restated (rank 54–62%, twin AUROC 0.75), the embedding does not.
- [semantic_templates/Template_Programme_Status_and_Plan](semantic_templates/Template_Programme_Status_and_Plan.md): the template programme's status and plan (2026-11-27): what is established, what is open, the next experiments.
- [semantic_templates/Depth_and_Architecture_Battery](semantic_templates/Depth_and_Architecture_Battery.md): calls for SR2-NP-L8 and the matched GPT-2 on the template battery (confirmed 2026-11-27).
- [semantic_templates/GPT2_Template_Battery_Results](semantic_templates/GPT2_Template_Battery_Results.md): the matched GPT-2 read by every template test: GA1, GA2, GA4 hit; level with SR2-NP, but three blocks to get there (2026-11-27).
- [semantic_templates/SR2_NP_L8_Template_Battery_Results](semantic_templates/SR2_NP_L8_Template_Battery_Results.md): SR2-NP-L8 read by every template test: DL4 and GA3 hit, the other depth calls miss; eight layers read no more than two, and level with GPT-2 (2026-11-29).
- [semantic_templates/Why_the_Well_Frame_Does_Not_Read_Meaning](semantic_templates/Why_the_Well_Frame_Does_Not_Read_Meaning.md): why the well-frame matcher reads at chance: one chart per token and centres that follow the particle; what could read meaning instead (2026-11-29).
- [semantic_templates/Deploying_Semantic_Templates](semantic_templates/Deploying_Semantic_Templates.md): how a template could be deployed, in our conservative models (readers, wells, the particle store, induction) and in attention-based transformers (probes, steering, editing, inserted tokens, emitted text); pros, cons and challenges of each
- [semantic_templates/Template_Firing_Mechanisms](semantic_templates/Template_Firing_Mechanisms.md): how a template matcher could fire: the present rule, the operating-point bound, eight mechanisms read from a frozen model or built into it, compared, and proposed tests
- [semantic_templates/Template_Hosts_Time_Flow_and_Energy](semantic_templates/Template_Hosts_Time_Flow_and_Energy.md): what a host must offer for templates, transformer against conservative models: one law and an energy matter, discrete steps do not; a stack trained on several step counts stays one model; two tests with calls confirmed 2026-12-23, well against steering (WV) and readers across depth (XD); a third, WV-b, the well where the conclusion is decided (calls confirmed 2026-12-24; scored 2026-12-26, all four missed).
- [semantic_templates/Readers_Carried_Across_Depth](semantic_templates/Readers_Carried_Across_Depth.md): test XD, a reader at "Therefore" carried one layer on keeps 0.93 of its margin in SR2-NP-L8 and 0.90 in GPT-2 W2 (XD1 hit, XD2 and XD3 missed); reading does not separate the families. Appendices A and B explain what the reader is, how it reads and how a twin AUROC is counted, with worked examples.
- [semantic_templates/Template_Well_Against_Steering](semantic_templates/Template_Well_Against_Steering.md): test WV, a template well in SR2-NP-L8 against a steering vector in GPT-2 W2 at "Therefore": neither writes the conclusion (WV1 and WV2 missed, WV3 and WV4 not read); the well moves the margin by at most 0.002 nats, the steering vector lowers it.
- [semantic_templates/Where_a_Template_Well_Can_Write](semantic_templates/Where_a_Template_Well_Can_Write.md): why WV's well could not write (pushed several tokens before the margin is decided, centred on the cloud's own mean) and what WV-b changes; the largest write of a well centred on the confident third is alignment times R squared times the top-third gap; most of the margin's variance lies between clauses.
- [semantic_templates/Template_Well_At_The_Decision_Position](semantic_templates/Template_Well_At_The_Decision_Position.md): test WV-b, the well at the decision position: all four calls missed; it writes only on MT (0.37 nats, no measurable cost) and raises the twins more there; GPT-2's basin kick is as cheap and selective; at equal push a basin does worse than a uniform push on three forms in both hosts.
- [semantic_templates/decision_well_analysis](semantic_templates/decision_well_analysis/README.md): why test WV-b misses, in six parts: the margin coordinate is a clause direction; the well's push lands on the reader's narrow directions (0.1% to 4.7% on the margin coordinate) and pulls each premise along its own deviation; the response follows the conclusion's polarity; most of the miss lies in the well's construction, shared by both hosts.
- [semantic_templates/match_carry_act](semantic_templates/match_carry_act/README.md): design note (2026-12-27, no run, nothing called): what a template for the logical forms must compute and a design; order 1 cannot tell a conditional form from its twin (Proposition 1), one order-2 term suffices (Proposition 2), a push that reads one state is capped by it (Proposition 3); match of order 2, carrier, gated action of order 1 at the decision position; readings A0 to A4 proposed
- [semantic_templates/Task_B_Meaning_Set_by_Context](semantic_templates/Task_B_Meaning_Set_by_Context.md): task B on its own: a word sense or a pronoun's referent set only by a context sentence, on identical premise strings; items, gate and calls (confirmed 2026-11-28)
- [semantic_templates/Task_B_Results](semantic_templates/Task_B_Results.md): task B scored (2026-11-28): TB1 hits, every twin call misses; who was named reaches "Therefore", what a phrase means does not; lead: the word sense in GPT-2's and L4's particle states
- [semantic_templates/analogy_items](semantic_templates/analogy_items/README.md): draft items of that test set for the author's review, 20 frames per level, with the matched-overlap check
- [Renormalization_Group_Readings_of_Template_Matching_A_Proposal](Renormalization_Group_Readings_of_Template_Matching_A_Proposal.md): reading template matching through renormalisation-group ideas (proposal)
- [Community_of_Semantic_Templates_for_Native_CoT](Community_of_Semantic_Templates_for_Native_CoT.md): a community of templates as the source of native chain-of-thought
- [Chain_of_Thought_Substrate_in_Lagrangian_Models](Chain_of_Thought_Substrate_in_Lagrangian_Models.md): can chain-of-thought be built from the mechanisms the models have today?
- [The_Roadmap_to_Native_Implementation_of_CoT](The_Roadmap_to_Native_Implementation_of_CoT.md): a roadmap to native chain-of-thought
- [The_Execution_Problem](The_Execution_Problem.md): the execution of semantic structures, deferred in the book
- [Realizing_Execution_Gauge_vs_Causal_Ordering](Realizing_Execution_Gauge_vs_Causal_Ordering.md): two routes to an architecture that executes: a gauge channel or causal ordering
- [Expressivity_Benchmark_Foundations](Expressivity_Benchmark_Foundations.md): foundations of a benchmark for the claim that templates lift the model up the expressivity ladder


## Expressivity and the simulator programme (v0 to v3)

- [Semantic_Simulator_RL_Calibration_Programme](Semantic_Simulator_RL_Calibration_Programme.md): programme memo: a particle simulator in semantic space with force fields calibrated by reinforcement learning
- [Semantic_Simulator_EOM](Semantic_Simulator_EOM.md): the v0 equations of motion of the simulator, with every parameter classified
- [Semantic_Simulator_v15_EOM](Semantic_Simulator_v15_EOM.md): v1.5 (salient decay) equations of motion (forthcoming)
- [Semantic_Simulator_v2_EOM](Semantic_Simulator_v2_EOM.md): v2 (structure creation, Fock space) equations of motion (forthcoming)
- [Semantic_Simulator_v3_EOM](Semantic_Simulator_v3_EOM.md): v3 (structure execution, non-abelian gauge theory) equations of motion (forthcoming)
- [Expressivity_Bounds_For_v0_Simulator](Expressivity_Bounds_For_v0_Simulator.md): the v0 simulator is at most a finite automaton; the predicted Dyck collapse depth
- [MCS_Reduction_For_v3_Composite](MCS_Reduction_For_v3_Composite.md): the v0+v1.5+v2+v3 composite reduces to linear context-free rewriting systems (mildly context-sensitive)
- [Advancing_The_Dynamic_Simulation_Model](Advancing_The_Dynamic_Simulation_Model.md): the mathematical apparatus behind the v1.5, v2 and v3 extensions
- [Augmenting_PARFLM_to_handle_MCS_Languages](Augmenting_PARFLM_to_handle_MCS_Languages.md): augmenting PARFLM with Fock registers toward mildly context-sensitive languages
- [Expressivity_Benchmark_Foundations](Expressivity_Benchmark_Foundations.md): foundations of a benchmark for the claim that templates lift the model up the expressivity ladder
- [expressivity/History_Reads_and_the_v0_Class_Investigation_Plan](expressivity/History_Reads_and_the_v0_Class_Investigation_Plan.md): plan: does a read over the whole history (top-k pair force, Gen 3 content-addressed channels) take a model out of the v0 class? (2026-12-01)
- [expressivity/The_v0_Class_Test](expressivity/The_v0_Class_Test.md): does trained SR2-NP-L8 read through a fixed-size summary? The v0 twin and windowed reads against the model, and a copy test; scored on SR2-NP-L8 and SR2-NP-L8-2B: neither is a v0 simulator in effect (2026-12-15)
- [expressivity/Upper_Bounds_for_History_Reads](expressivity/Upper_Bounds_for_History_Reads.md): T3 of the plan: the content-addressed channels and the top-k pair force meet the assumptions of the transformer bound (uniform $\mathrm{TC}^0$ at log precision); the channels' decay limits their reach (measured: about 10,400 and 16,500 positions per layer step); the v0 bound and the history-read bound are not nested, nor are the higher classes of the staging v0 to v3 and the history-read bound (2026-12-18)
- [expressivity/Formalising_the_Computation_Claims_in_Lean_4](expressivity/Formalising_the_Computation_Claims_in_Lean_4.md): plan for checking the claims about automata, languages and circuits in Lean 4: inventory FC1–FC36 by kind and effort, faults found on a careful reading, stages and next steps
- [expressivity/What_Forces_a_Growing_State_and_a_Quadratic_Read](expressivity/What_Forces_a_Growing_State_and_a_Quadratic_Read.md): are a decoding state that grows with the context and a quadratic read the price of reaching TC0? A counting bound on the state (proved): recall forces it, the circuit class does not; quadratic time only for matching by similarity, under the Strong Exponential Time Hypothesis; where the transformer and the NC arms sit
- [expressivity/The_Dyck_Test_of_the_Gen1_SPLM](expressivity/The_Dyck_Test_of_the_Gen1_SPLM.md): can the Gen 1 SPLM (a fixed-size context recursion) learn Dyck-2 to depth 12, against a transformer and an LSTM? The original SPLM's exact counts-only ceiling; a uniform mean can hold the stack, but the detached context never trains it; scored 2026-12-16: 9 of 11 calls hit; the as-built R6 cells copy the top by recency (R6.e 0.909), and with the context trained R6.h.1 reaches 0.979
- [expressivity/How_a_Detached_Context_Starves_the_Gen1_SPLM](expressivity/How_a_Detached_Context_Starves_the_Gen1_SPLM.md): the Gen 1 SPLM passes state forward but cannot learn what to pass. The detached context keeps the gradient that teaches reading and drops the one that teaches writing; measured exactly on one Dyck string, with figures; the same cut in Gen 3.
- [expressivity/The_Transformer_Cut_Test](expressivity/The_Transformer_Cut_Test.md): does a transformer starve when its keys and values are computed from detached states? Dyck-2 against induction, with the cut arm identical in its forward pass; calls TX1 to TX4. On Dyck-2 the cut costs 0.016 (2026-12-16); induction not yet run.
- [expressivity/The_Writing_Gradient_Tests](expressivity/The_Writing_Gradient_Tests.md): four tests of the detached context on the trained Dyck models: the size of the dropped writing gradient, its reach by kind of context, what the context holds, and switching the writing on mid-training. All four tests done 2026-12-16 (5 of 11 calls hit): the dropped gradient is usable from where as-built training ended.
- [expressivity/Where_the_v0_Models_Fail_on_Dyck](expressivity/Where_the_v0_Models_Fail_on_Dyck.md): where the Gen 1 models with the context trained fail on Dyck-2: position against depth, extrapolation to depth 32, and the damping swapped between the single-channel SARF-faithful SPLM and R6.h.1; the measured failure depth against the analytical estimate (about 4.6 divided by the damping); calls WF1 to WF6, confirmed 2026-12-16. Stage A done: beyond the trained depth every model fails, the transformer included. Stage B done: the damping decides how deep the single-channel SARF-faithful SPLM holds the stack but not R6.h.1, and inside the trained depth the estimate is refuted wherever it can be tested. Stage C1 done: trained to depth 32, R6.h.1 fails at depth 7 against an estimate of 14.8, and only when a deep stack is held over a long distance; F1's first prediction holds at width 64. Stage C2 done: see the next entry.
- [expressivity/The_Width_Sweep_on_Dyck](expressivity/The_Width_Sweep_on_Dyck.md): stage C2 of the where-fail test, the width sweep (8, 16, 32; 64 is C1) scored by distance back to the top; WC7, WC8, WC9 hit, WC6, WC10 miss. R6.h.1's failure does not follow its memory (widths 64 and 32 agree, width 8 loses up to 0.08 at long distances, width 16 is best); the LSTM with the same memory gains steadily with width; the transformer holds wherever R6.h.1 fails.
- [expressivity/Native_Chain_of_Thought_Read_Again](expressivity/Native_Chain_of_Thought_Read_Again.md): the book's native chain-of-thought read again: a design no trained model implements; the match with chain-of-thought's dynamic programs holds where each subresult is used once; MCS is a trade-off
- [Modified_BAOAB_with_STP_identity_Detailed_Analysis](Modified_BAOAB_with_STP_identity_Detailed_Analysis.md): the STP-BAOAB integrator as the backbone of the dynamical-system simulator


## Integrators and CfC+BAOAB

- [Symplectic_Integration_for_SPLM](Symplectic_Integration_for_SPLM.md): velocity-Verlet and Strang splitting for SPLM, and what was measured
- [Multi_Timescale_Hierarchical_Integration_for_SPLM](Multi_Timescale_Hierarchical_Integration_for_SPLM.md): a proposed nested, multi-timescale integrator in place of the flat Verlet pipeline
- [Closed_Form_and_Hybrid_Integration_Strategies_for_Fock-PARFLM](Closed_Form_and_Hybrid_Integration_Strategies_for_Fock-PARFLM.md): closed-form and hybrid strategies for integrating the layer dynamics
- [Blended_CfC_BAOAB_Deep_Dive](Blended_CfC_BAOAB_Deep_Dive.md): the blended integrator: an analytical CfC surrogate for the $V_\theta$ force inside the BAOAB splitting
- [PyTorch_Implementation_of_CfC_BAOAB_in_Fock-PARFLM](PyTorch_Implementation_of_CfC_BAOAB_in_Fock-PARFLM.md): how the CfC+BAOAB integrator is written in PyTorch
- [Markov_Generators_and_the_Langevin_Splitting](Markov_Generators_and_the_Langevin_Splitting.md): why BAOAB has its shape: Markov generators and splittings from the semigroup up
- [Modified_BAOAB_with_STP_identity_Detailed_Analysis](Modified_BAOAB_with_STP_identity_Detailed_Analysis.md): the STP-BAOAB integrator as the backbone of the dynamical-system simulator
- [Efficient_Numerical_Algorithm_on_GPU_for_Dynamical_System_based_Models](Efficient_Numerical_Algorithm_on_GPU_for_Dynamical_System_based_Models.md): integrators on GPUs for semantic particle dynamics: Langevin, BAOAB, the STP identity
- [Exact_Integration_of_Poisson_Mode_Wells_PMX](Exact_Integration_of_Poisson_Mode_Wells_PMX.md): integrating the Poisson-mode wells exactly inside the damped flow (PMX)
- [Composing_Single_Layer_Inferences_Flow_or_Maps](Composing_Single_Layer_Inferences_Flow_or_Maps.md): is the layer stack one flow or a sequence of maps? (verdict: maps)
- [Tech_Report_Position_Dependent_Damping_CfC_BAOAB](Tech_Report_Position_Dependent_Damping_CfC_BAOAB.md): position-dependent damping under CfC+BAOAB: theory, implementation and the four OpenWebText arms
- [Post_100K_CfC_BAOAB_Analysis_Checklist](Post_100K_CfC_BAOAB_Analysis_Checklist.md): working checklist after the 100,000-step CfC+BAOAB $d = 384$ run
- [joint_vtheta_arm/](joint_vtheta_arm/README.md): the $d = 384$ run with a joint $V_\theta$ bank and QK-norm (September 2026), in five self-contained studies: bank geometry and stiffness, the anneal probes, integration refinement, the matched GPT-2 comparison, content-addressed context routing
- [layernorm/](layernorm/README.md): the per-step LayerNorm projection of SR2: its side effects when removed, the eigensolve failure off the sphere and its fix, the from-scratch arm with the projection at layer 0 only, and the earlier effective-damping reading split into friction, the forces and the projection
- [Parallels_and_Lessons_from_Liquid_Neural_Networks](Parallels_and_Lessons_from_Liquid_Neural_Networks.md): a comparison with liquid neural networks (the origin of the CfC integrator) and their path to product


## Langevin dynamics

- [Langevin_dynamics_reformulation_of_classical_damped_Lagrangian_flow](Langevin_dynamics_reformulation_of_classical_damped_Lagrangian_flow.md): the damped Lagrangian flow as the noise-free skeleton of an underdamped Langevin system
- [Markov_Generators_and_the_Langevin_Splitting](Markov_Generators_and_the_Langevin_Splitting.md): why BAOAB has its shape: Markov generators and splittings from the semigroup up
- [Hamiltonian_Flow_in_the_Semantic_Simulation_Framework](Hamiltonian_Flow_in_the_Semantic_Simulation_Framework.md): what the Lagrangian commitment buys, where a Hamiltonian flow exists in the code, and where trained models leave it
- [Efficient_Numerical_Algorithm_on_GPU_for_Dynamical_System_based_Models](Efficient_Numerical_Algorithm_on_GPU_for_Dynamical_System_based_Models.md): integrators on GPUs for semantic particle dynamics: Langevin, BAOAB, the STP identity
- [The_Impact_of_Brownian_Motion_on_Perplexity_in_Attention-Based_Transformers_and_SPLM](The_Impact_of_Brownian_Motion_on_Perplexity_in_Attention-Based_Transformers_and_SPLM.md): the training ODE and inference SDE behind STP, and what Brownian motion does to perplexity in transformers and SPLM


## Damping and the overdamped limit

- [Determining_optimal_gamma_for_SPLM](Determining_optimal_gamma_for_SPLM.md): predicting the optimal damping $\gamma^\ast$ for SPLM, across the leak-correction boundary
- [Determining_optimal_gamma_for_Fock-PARFLM](Determining_optimal_gamma_for_Fock-PARFLM.md): predicting the optimal damping $\gamma^\ast$ for PARFLM and Fock-PARFLM (living document)
- [E4_damping_sweep_pre-registered_protocol](E4_damping_sweep_pre-registered_protocol.md): pre-registered protocol: the SPLM damping sweep E4
- [E4_sweep_results_and_discussion](E4_sweep_results_and_discussion.md): results of the E4 damping sweep
- [Gamma_transfer_pre-registered_protocol](Gamma_transfer_pre-registered_protocol.md): pre-registered protocol: the $\gamma$-transfer re-tuning experiment (E10)
- [Fock-PARFLM_Scale-Up_Gamma_Sweep_Results_and_Damping_Regime_Analysis](Fock-PARFLM_Scale-Up_Gamma_Sweep_Results_and_Damping_Regime_Analysis.md): $\gamma$ sweeps at $d = 384$, 768 and 1024, and the damping regime they show
- [Implicit_vs_Explicit_Damping_and_the_First_vs_Second_Order_Dynamics_Hypothesis](Implicit_vs_Explicit_Damping_and_the_First_vs_Second_Order_Dynamics_Hypothesis.md): implicit against explicit damping, and the first- versus second-order hypothesis
- [The_Overdamped_Limit_and_The_Position_of_The_2nd_Order_Lagrangian_Framework](The_Overdamped_Limit_and_The_Position_of_The_2nd_Order_Lagrangian_Framework.md): where the second-order framework stands given that transformers and SPLM look overdamped
- [Position_Dependent_Damping_and_Reinforcement_Field](Position_Dependent_Damping_and_Reinforcement_Field.md): promoting $\gamma$ to a function $\gamma(h)$, and its link to the reinforcement field
- [Tech_Report_Position_Dependent_Damping_CfC_BAOAB](Tech_Report_Position_Dependent_Damping_CfC_BAOAB.md): position-dependent damping under CfC+BAOAB: theory, implementation and the four OpenWebText arms


## First order against second order

- [First_Order_vs_Second_Order_Dynamical_Systems](First_Order_vs_Second_Order_Dynamical_Systems.md): dynamical order and state-space extension are independent design choices
- [Replacing_The_Conservative_Mechanism_of_SPLM_with_First_Order](Replacing_The_Conservative_Mechanism_of_SPLM_with_First_Order.md): can SPLM's second-order step be replaced by a first-order gradient flow?
- [Implicit_vs_Explicit_Damping_and_the_First_vs_Second_Order_Dynamics_Hypothesis](Implicit_vs_Explicit_Damping_and_the_First_vs_Second_Order_Dynamics_Hypothesis.md): implicit against explicit damping, and the first- versus second-order hypothesis
- [Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap](Corpus_Statistics_and_the_First_vs_Second_Order_Well_Gap.md): which corpus statistics decide the gap between first- and second-order models with Gaussian wells
- [depth_ladder/Well_Gap_Tests_on_the_Twins](depth_ladder/Well_Gap_Tests_on_the_Twins.md): that theory tested on the nine first/second-order twins, with the realized memory measured by replay (2026-12-01; corpus channels not seen, realized damping = the dial)
- [Future_of_Semantic_Simulation_When_Second_Order_Earns_Its_Keep](Future_of_Semantic_Simulation_When_Second_Order_Earns_Its_Keep.md): when second order earns its keep, after the FO-b-OWT and SR3-crit results


## Jacobi metric and Riemannian geodesics

- [Jacobi_Metric_from_the_Euler_Lagrange_Equations](Jacobi_Metric_from_the_Euler_Lagrange_Equations.md): why trajectories in a potential are geodesics of the Jacobi metric, and what friction changes
- [Damped_Riemannian_Geodesics_in_the_SPLM_family-Comparative_Analysis](Damped_Riemannian_Geodesics_in_the_SPLM_family-Comparative_Analysis.md): damped Riemannian geodesics across the SPLM family (Verlet era; measured on CfC+BAOAB 2026-09-25)
- [Exploiting_the_Riemannian_geometry_of_conservative_language_models](Exploiting_the_Riemannian_geometry_of_conservative_language_models.md): using the Riemannian geometry of conservative models, with the diagnostic battery
- [riemannian/](riemannian/README.md): notes that test the Riemannian reading; [The_Diagnostic_Battery_Read_Again](riemannian/The_Diagnostic_Battery_Read_Again.md): the June battery read from its code, with Arms 2 and 5 rerun in layer time and out of sample
- [Geodesic_Preservation_Experiment](Geodesic_Preservation_Experiment.md): do trajectories stay geodesic? Experiment design and analysis pipeline for Fock-PARFLM
- [Composing_Single_Layer_Inferences_Flow_or_Maps](Composing_Single_Layer_Inferences_Flow_or_Maps.md): is the layer stack one flow or a sequence of maps? (verdict: maps)
- [Geodesic_Experiments_with_CfC_BAOAB](Geodesic_Experiments_with_CfC_BAOAB.md): master document of the geodesic programme on CfC+BAOAB: E1, E3, E5
- [Forced_Lagrangian_Reformulation](Forced_Lagrangian_Reformulation.md): the thesis document: reformulating the framework around the non-conservative forces, after the geodesic reading closed
- [Hidden_States_Semantic_Tube_Geodesics_and_Semantic_Structures](Hidden_States_Semantic_Tube_Geodesics_and_Semantic_Structures.md): Huang et al.'s Semantic Tube Prediction compared with the Semantic Simulation framework
- [Geometric_Distance_Metrics_for_SCAF](Geometric_Distance_Metrics_for_SCAF.md): a proposed extension of SCAF with geometric distance metrics


## Attention

- [Multi-Head_Attention_in_Transformer_Block](Multi-Head_Attention_in_Transformer_Block.md): a deep dive into multi-head attention in one transformer block
- [On_The_Smoothness_of_Scaled_Dot_Product_Attention](On_The_Smoothness_of_Scaled_Dot_Product_Attention.md): the smoothness of scaled dot-product attention
- [Attention_Optimality_Conjecture](Attention_Optimality_Conjecture.md): which properties make attention optimal, and what an exchange must have to match it
- [Improving_the_Fock_Mechanism_to_match_Attention](Improving_the_Fock_Mechanism_to_match_Attention.md): Fock attention experiments, register diagnostics, and the routing resolution hierarchy
- [Conservative_Obstruction_and_Virtual_Particle_Necessity](Conservative_Obstruction_and_Virtual_Particle_Necessity.md): why a conservative model needs a virtual-particle exchange to match attention
- [P-rot-6_transformer_dynamics](P-rot-6_transformer_dynamics.md): a damped equation with a velocity-coupled skew force, tied to the key–value asymmetry of attention
- [Two_Clustering_Mechanisms_Saturation_and_Synchronization](Two_Clustering_Mechanisms_Saturation_and_Synchronization.md): how tokens cluster in attention dynamics and in the framework: saturation and synchronization
- [transformer/Transformers_as_Dynamical_Systems](transformer/Transformers_as_Dynamical_Systems.md): reading guide to the papers that read a transformer as a dynamical system (2026-11-27)
- [transformer/Depth_Smoothness_GPT2_vs_Conservative](transformer/Depth_Smoothness_GPT2_vs_Conservative.md): SR2-NP-L8's layers sample a smooth flow, the matched GPT-2's blocks do not (2026-12-01)
- [The_Impact_of_Brownian_Motion_on_Perplexity_in_Attention-Based_Transformers_and_SPLM](The_Impact_of_Brownian_Motion_on_Perplexity_in_Attention-Based_Transformers_and_SPLM.md): the training ODE and inference SDE behind STP, and what Brownian motion does to perplexity in transformers and SPLM


## Hybrids: SPLM with attention, Helmholtz architectures

- [Scalar_Potential_based_Helmholtz_Architecture](Scalar_Potential_based_Helmholtz_Architecture.md): SPLM + attention as an explicit Helmholtz (phase-space) decomposition
- [Scalar_Potential_based_Helmholtz_Architecture_v2](Scalar_Potential_based_Helmholtz_Architecture_v2.md): the attention-free Helmholtz realization, first version
- [Scalar_Potential_based_Helmholtz_Architecture_v3](Scalar_Potential_based_Helmholtz_Architecture_v3.md): the attention-free Helmholtz realization, revised
- [HSPLM_Path_Forward_and_Experiments](HSPLM_Path_Forward_and_Experiments.md): experiment record of the hybrid SPLM + attention (HSPLM)
- [Helmholtz-HSPLM_Path_Forward_and_Experiments](Helmholtz-HSPLM_Path_Forward_and_Experiments.md): experiment record of the layer-type Helmholtz hybrid (Q9d)
- [SP_HSPLM_Stage_0_Literature_Check](SP_HSPLM_Stage_0_Literature_Check.md): literature check for the solenoidal-pair hybrid (SP-HSPLM, Maxwell-PARFLM)
- [SP_HSPLM_Stage_1_pre-registered_protocol](SP_HSPLM_Stage_1_pre-registered_protocol.md): pre-registered protocol: SP-HSPLM Stage 1
- [SP_HSPLM_Stage_2_pre-registered_protocol](SP_HSPLM_Stage_2_pre-registered_protocol.md): pre-registered protocol: SP-HSPLM Stage 2, the pair-skew cell ladder
- [SP_HSPLM_Stage_2_q9e_n_verdict_and_structural_reexamination](SP_HSPLM_Stage_2_q9e_n_verdict_and_structural_reexamination.md): SP-HSPLM Stage 2: the q9e_n verdict and a structural re-examination


## Synchronization, clustering and mean-field limits

- [Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme](Spontaneous_Synchronization_and_Semantic_Binding_Test_Programme.md): is spontaneous synchronization at the root of semantic inference? Design and measurements
- [Two_Clustering_Mechanisms_Saturation_and_Synchronization](Two_Clustering_Mechanisms_Saturation_and_Synchronization.md): how tokens cluster in attention dynamics and in the framework: saturation and synchronization
- [Macroscopic_Limits_of_the_Conservative_Step](Macroscopic_Limits_of_the_Conservative_Step.md): replacing per-token physics by field equations: a proposal
- [Mean_Field_Theory_for_Particle_Language_Models](Mean_Field_Theory_for_Particle_Language_Models.md): a study guide to mean-field theory, from its simplest model to machine learning
- [Mean_Field_PARFLM_Programme](Mean_Field_PARFLM_Programme.md): pre-registered programme for a mean-field approximation of PARFLM
- [mean_field/Probe_A_Field_Pair_Force](mean_field/Probe_A_Field_Pair_Force.md): Probe A, scored: a field, and even a context-free landscape, stands in for most of the trained pair force
- [mean_field/Pair_Force_By_Layer_L8_CODE](mean_field/Pair_Force_By_Layer_L8_CODE.md): the pair force layer by layer at eight layers: shared redundantly across depth, not field-like there
- [mean_field/Kernel_Mean_Field_Pair_Force](mean_field/Kernel_Mean_Field_Pair_Force.md): a linear-time pair force: a separable kernel averaged over every earlier token with weight 1/t (a cumulative mean, a fixed decoding state, a closed-form force); SARF from it as a dot product of two structure vectors; tests KM-A (does it stand in for the trained routed force?) and KM-T (CPU timing), scored 2026-12-18: one of nine calls hits; the router-free trained kernel beats the routed force on both models, the separable surrogate recovers about half
- [mean_field/Repairing_the_Kernel_Mean_Field_Surrogate](mean_field/Repairing_the_Kernel_Mean_Field_Surrogate.md): tests KM-R and KT-D (2026-12-19): the separable surrogate of the kernel mean-field force repaired step by step (per-position scale, fit to the force, a mixture of Gaussians carrying the force of 1/r, a distance projection for the random features), and the CPU step time of the router-free trained kernel with a memory-bounded recompute; calls KR1–KR6 scored 2026-12-19, 3 of 6 hit (the force fit repairs the surrogate; its random features fail on F3.1; the router-free kernel costs 2.25 routed steps on the CPU)
- [mean_field/Random_Features_for_the_Kernel_Mean_Field_Mixture](mean_field/Random_Features_for_the_Kernel_Mean_Field_Mixture.md): test KM-R2 (2026-12-19): why the mixture surrogate's random features fail on F3.1, and whether a cap on the narrowness of its terms, a fit through one fixed draw, orthogonal features or more features let them carry the kernel's value; calls KF1–KF8 scored 2026-12-19, four of eight hit: a cap or a fit through one fixed draw of 256 features per term carries the value on both models
- [mean_field/The_Mixture_Pair_Force_Arm](mean_field/The_Mixture_Pair_Force_Arm.md): the GPU arm KM-R2 chose (2026-12-19): the mixture pair force over every earlier token in linear time, one fixed draw of 256 random features per term, its checks, and the GPU probe (Cell 6b-18) that sets its distance projection and starting values
- [mean_field/Why_the_Mixture_Earns_Nothing_on_Code](mean_field/Why_the_Mixture_Earns_Nothing_on_Code.md): why the mixture earns the routed force's value on F3.1's recipe and none of it on code: a reading, and tests SG (where the routed force's gain over the twin lies on the code tokens) and KM-C (the kernel ladder on the frozen code model), scored 2026-12-20: the routed gain on code lies in choosing particular earlier tokens, mostly not the target's carriers, and no dense kernel stands in on the frozen model
- [depth_ladder/Depth_Code_Correction](depth_ladder/Depth_Code_Correction.md): correction record (2026-11-25): five scripts read layer 0 with layer 1's depth code; what was affected and the corrected numbers
- [depth_ladder/Pair_Force_in_the_First_Order_Step](depth_ladder/Pair_Force_in_the_First_Order_Step.md): why FO-b-PMX-K16 is better trained without the pair force: in first order the pair force grows into a push along the landscape and crowds out the wells and the layer-1 landscape


## Capabilities beyond perplexity

- [capabilities/README](capabilities/README.md): what conservativity, near-flow and the local well bank could offer that a transformer cannot easily offer; status of each candidate
- [capabilities/Energy_Signal_and_Model_Errors](capabilities/Energy_Signal_and_Model_Errors.md): CG8, the energy signal: the per-token energy at fixed context, the step's energy balance, what the registered anomaly measures on Gen 3, and the test against the softmax entropy; result: no signal adds 0.01 to the entropy on either model
- [capabilities/Energy_Signal_Sensitivity_Checks](capabilities/Energy_Signal_Sensitivity_Checks.md): how sensitive CG8 was: statistical power, four variations of the score, and the room the event leaves for a reading from outside the model's output; the conditions of the null
- [capabilities/Hallucination_at_the_Scale_of_Semantic_Structures](capabilities/Hallucination_at_the_Scale_of_Semantic_Structures.md): plan for testing the energy as a hallucination detector at the scale of semantic structures: identify, search, detect, measure
- [capabilities/Capturing_Hallucinations_in_the_Models](capabilities/Capturing_Hallucinations_in_the_Models.md): whether the Gen 3 models hallucinate in a form we can catch: context-determined slots, what the models write into them (faithful, a wrong stated value, an invented value, no value), against FF14
- [capabilities/Semantic_Structure_Identification](capabilities/Semantic_Structure_Identification.md): which particles form one semantic structure, the smallest subspace a structure occupies, its shape, and its alignment with the model's own subspaces
- [capabilities/Semantic_Structure_Identification_Results](capabilities/Semantic_Structure_Identification_Results.md): the results at eight layers: distance over the whole state barely groups structures, a few learned directions do (partly word class), no shape beyond random spans, noun-chunk directions near the read-out and coreference directions in the wells' stiff span
- [capabilities/Elastic_Depth_with_an_Error_Estimate](capabilities/Elastic_Depth_with_an_Error_Estimate.md): choosing the number of steps at inference, with an error law and a per-token error estimate; needs weights continuous in depth and training at coarse step counts
- [capabilities/Steering_by_Added_Potentials](capabilities/Steering_by_Added_Potentials.md): steering by an added potential, bounded and composable, against activation steering on GPT-2 W2
- [capabilities/Local_Edits_by_Inserting_Wells](capabilities/Local_Edits_by_Inserting_Wells.md): edits by an inserted well whose effect decays with distance; after the bank-as-memory test


## Causal leaks and auditing

- [Causal_Leak_in_SPLM_Integrate_Bug_and_Fix](Causal_Leak_in_SPLM_Integrate_Bug_and_Fix.md): the anti-causal autograd path in SPLM integrate(): bug, mechanism, fix and regression test
- [Causal_Leak_Empirical_Comparison_Report](Causal_Leak_Empirical_Comparison_Report.md): every SPLM checkpoint re-evaluated without the leak
- [Fock-PARFLM_Causal_Leak_Audit_Results](Fock-PARFLM_Causal_Leak_Audit_Results.md): the Fock-PARFLM v2.1 leak: root cause, magnitude and fix
- [Framework_for_Causal_Analysis_SemSimula_Models](Framework_for_Causal_Analysis_SemSimula_Models.md): SCAF, a reusable framework and library that audits any model of the family for causal leaks
- [Geometric_Distance_Metrics_for_SCAF](Geometric_Distance_Metrics_for_SCAF.md): a proposed extension of SCAF with geometric distance metrics
- [causal_auditing/Relocation_Probe_False_Alarm_from_TF32](causal_auditing/Relocation_Probe_False_Alarm_from_TF32.md): the LEAK verdict of the SR2-NP-L8-2B trunk's audit at step 85,000 was TF32 rounding in the relocation probe (float32 and float64 reruns: the gap scales with the unit roundoff); SCAF now audits with TF32 off and a one-sided relocation verdict, and the first such audit reads one float32 step (2026-12-07)


## Training: gradients, memory, tuning

- [route3_design/](productization/route3_design/README.md): the design of route 3, the layer step's low-rank flow as a series on the 32-dimensional factor space instead of a per-token SVD: definitions, proofs, scheme, gradient, code, checks, and the splitting-error test (at the trained step neither layer step is closer to the frozen flow; the current step is first-order in the force–friction coupling)
- [Training_Step_Optimization_Roadmap](productization/Training_Step_Optimization_Roadmap.md): making the eight-layer training step cheaper in time and memory: the levers in order, the evaluation-memory drain (checked bit-identical) and route 3 in the model
- [Evaluation_Without_the_Graph](productization/Evaluation_Without_the_Graph.md): the evaluation of the arms without a pair force under `torch.no_grad` instead of a weight-inert backward pass per batch: the same losses bit for bit, 3.7 times faster per batch on the CPU
- [The_Decoding_Cache_of_the_Gen3_Models](productization/The_Decoding_Cache_of_the_Gen3_Models.md): what the Gen 3 models keep per token when decoding (0.81 of the matched GPT-2's cache at eight layers), why the parameter count does not set it, the cache at a few hundred billion parameters against published transformers, and four ways to bound it
- [analytic_tables/](productization/analytic_tables/README.md): closed-form input and output tables from next-token counts, read on existing checkpoints with no training: the construction (a factorisation of the smoothed bigram model's logits), its loss with no layer (75% of the bigram model at width 384), how well it predicts the trained rows, what replacing or narrowing the trained tables costs an untouched model, and the setup of the arm that trains with the tables frozen, SR2-NP-AT (calls confirmed 2026-12-26, not run).
- [training_instabilities/Creation_Readout_Underflow_and_the_NaN_at_Step_59034](training_instabilities/Creation_Readout_Underflow_and_the_NaN_at_Step_59034.md): the one non-finite gradient of the SR2-NP-L8-2B trunk, step 59,034: the registers' creation readout underflowed, the register state collapsed, and the repulsion term's gradient overflowed float32; fixed by one shift per register row (exact, causal, bit-identical where the old readout was right) and a watchdog that skips non-finite norms (2026-12-07)
- [Gradient_Spikes_as_Routing_Conjunctions](Gradient_Spikes_as_Routing_Conjunctions.md): gradient spikes are coincidences of a microbatch and a routing draw, not structural defects
- [Resonance_Hypothesis_for_Gradient_Spikes_in_the_LowRank_Kick](Resonance_Hypothesis_for_Gradient_Spikes_in_the_LowRank_Kick.md): a resonance hypothesis for gradient spikes (falsified 2026-09-13)
- [Gradient_Starvation_Investigation](Gradient_Starvation_Investigation.md): gradient starvation across the ladder: the investigation and the gradient paths it opened
- [Hyperparameter_Tuning_Checklist](Hyperparameter_Tuning_Checklist.md): every tunable knob of the ladder, with the evidence on whether it binds
- [Measuring_the_Price_of_Conservativity](Measuring_the_Price_of_Conservativity.md): a $\lambda$-gated relaxation protocol to measure what conservativity costs (proposed)
- [depth_ladder/Eight_Layers_at_Two_Billion_Tokens](depth_ladder/Eight_Layers_at_Two_Billion_Tokens.md): results: SR2-NP-L8-2B, the eight-layer conservative model at 2.13B tokens, settled 38.90 (0.911 times the GPT-2 of the same depth and width); calls, flow retention, conservativity and training incidents.
- [depth_ladder/Eight_Layers_at_Four_Billion_Tokens](depth_ladder/Eight_Layers_at_Four_Billion_Tokens.md): results: SR2-NP-L8-4B and FF14-4B at 4.26B tokens, settled 37.10 and 35.41; the ratio to the parameter-matched GPT-2 at three budgets (1.118, 1.045, 1.048); flow retention at the fixed step, standard cells, reach, conservativity and causality.
- [depth_ladder/Conservative_Parity_at_2B_Plan](depth_ladder/Conservative_Parity_at_2B_Plan.md): plan: SR2-NP-L8 at 2B tokens, untied and tied, against GPT-2 of the same depth and width and against FF14, the GPT-2 of the same width, depth and parameter count; decay branches for token curves, calls (proposed), cost, parameter-matched widths; the template questions about tokens and the well frame
- [depth_ladder/SR2_mix_L8_at_2B_and_4B](depth_ladder/SR2_mix_L8_at_2B_and_4B.md): plan: SR2-mix-L8, the eight-layer conservative model with the mixture pair force, at 2.13B tokens and continued to 4.26B; a screen at step 25,000 against SR2-NP-L8-2B decides whether the 2B run continues; calls ML1–ML4 (confirmed), cost and queue.
- [depth_ladder/L8_PMX_K16_NP_at_2B_and_4B](depth_ladder/L8_PMX_K16_NP_at_2B_and_4B.md): plan: L8-PMX-K16-NP, the eight-layer model with the sixteen exact wells and no pair force, at 2.13B tokens and continued to 4.26B; its own screen at step 25,000, since the wells kept their lead through the decay at 0.53B; calls LW5–LW8 (confirmed); the queue of the two screens.
- [depth_ladder/FO_b_at_2B_Two_Layers](depth_ladder/FO_b_at_2B_Two_Layers.md): plan and result: FO-b-2B, the first-order twin of SR2-2B at 2.13B tokens, settles at 49.84, 2.6% above SR2-2B, against 4.9% at 0.53B tokens; the gap before the decay is unchanged and the decay no longer widens it; TL6 misses, FD1 hits, FD2 misses.
- [depth_ladder/FO_b_PMX_K16_at_2B_Two_Layers](depth_ladder/FO_b_PMX_K16_at_2B_Two_Layers.md): plan and result: FO-b-PMX-K16-2B, the first-order twin of PMX-K16-2B at 2.13B tokens and the fourth corner of order by wells at that budget, settles at 45.73, 5.5% above PMX-K16-2B; FK1–FK5 miss, FK6 hits; the deficit opens in one episode at the peak rate, steps 45,500 to 49,500.
- [depth_ladder/PMX_K16_at_2B_Two_Layers](depth_ladder/PMX_K16_at_2B_Two_Layers.md): plan: PMX-K16 at 2.13B tokens, SR2-2B with the sixteen exact wells; whether the wells' gain at two layers survives four times the tokens, which separates the substitution by depth from one by training; calls WT1–WT4 (confirmed 2026-12-24).
- [depth_ladder/Content_Selective_Poisson_Wells_Proposal](depth_ladder/Content_Selective_Poisson_Wells_Proposal.md): proposal: Poisson wells whose occupations carry content at eight layers; the trained wells carry position only (content swap +0.10%); narrow detectors decide creation, broad per-layer wells pull; one 0.53B arm, L8-PMX-DC-K16-NP, calls DC1–DC4 confirmed 2026-12-24.
- [depth_ladder/FF14_Parameter_Matched_GPT2](depth_ladder/FF14_Parameter_Matched_GPT2.md): FF14 at 0.5B tokens, the GPT-2 with SR2-NP-L8's width, depth and parameter count (feed-forward 14 times the width): configuration, build check, call CP16; settled 44.07, CP16 misses: SR2-NP-L8 leads before the learning-rate decay, the transformer's decay gain is twice as large (2026-11-29)
- [depth_ladder/L8_PMX_K16_NP_Wells_at_Depth](depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md): L8-PMX-K16-NP, SR2-NP-L8 with the 16 exact wells: do the wells pay at eight layers; configuration, build check, memory and time, calls LW1 to LW4 (confirmed), the per-matrix solver fallback; settled 48.55, 1.46% below SR2-NP-L8: LW2 hits, LW1, LW3, LW4 miss (2026-12-02)
- [depth_ladder/Wells_at_Eight_Layers_Over_Training](depth_ladder/Wells_at_Eight_Layers_Over_Training.md): the wells of L8-PMX-K16-NP read on its checkpoints from step 1,500 to 25,500 against SR2-NP-L8's; nothing broken, a head start that depth learns by step 3,000, the wells moved to the top layers and balanced by hills below as at two layers; the depth explanation (2026-12-02)
- [depth_ladder/L8_PMX_K16_NP_Standard_Cells](depth_ladder/L8_PMX_K16_NP_Standard_Cells.md): the diagnostic cells on L8-PMX-K16-NP's best checkpoint against SR2-NP-L8 and PMX-K16-NP: stiffness, inertia, flow or maps, the wells' share of each layer's step, the trajectory against GPT-2, the wells' tuning (2026-12-02)
- [depth_ladder/L8_PMX_K16_NP_Flow_With_the_Wells_Live](depth_ladder/L8_PMX_K16_NP_Flow_With_the_Wells_Live.md): L8-PMX-K16-NP's per-layer flow with the wells live, on both batch sets, by layer and along training, against SR2-NP-L8: it converges, twice as far as SR2-NP-L8; the layers' departures reinforce; nearer its flow early in training, the excess forming after step 5,000 as its kick share grows (2026-12-03)
- [depth_ladder/Flow_Retention_Along_Training](depth_ladder/Flow_Retention_Along_Training.md): does SR2-NP-L8 keep its near-flow layers with training? Read on its 0.5B checkpoints: the median per-layer gap stays flat at peak learning rate, the whole-stack penalty grows in proportion to the steps, without SR2-2B's early jump; about 0.55 to 0.6 nats extrapolated to 2B; layer 0 carries three quarters of the growth, and the stack from layer 1 on is 0.061 nats from the trained model at the end (2026-12-02)
- [depth_ladder/Near_Flow_Criteria](depth_ladder/Near_Flow_Criteria.md): the per-layer and whole-stack near-flow criteria defined exactly, with notation, derivations (the splitting error, the stack as a sum of propagated defects), SR2-NP-L8's checkpoints and two transformers on both, the penalty split between layers (layer 0 two thirds, layers 1 to 4 almost none, additive to 4 per cent), and variable-step training against the criteria (2026-12-02)
- [depth_ladder/The_Flow_Gap_Bound](depth_ladder/The_Flow_Gap_Bound.md): the flow gap of a layer step as an exact identity of three terms, checked against the code; a bound in measured factors (kick share, the kick force's change along the step, its stiff share, a placement factor); the stiff remainder behind the leading-order formula's miss; what training at several step sizes must change (2026-12-08)
- [depth_ladder/Convergence_Orders_With_the_Wells_Live](depth_ladder/Convergence_Orders_With_the_Wells_Live.md): the trained per-layer flow's convergence orders with the wells live and without a reference: second order about 1.5 to 2, first order none up to 128 substeps per layer; why the earlier reading found about 1 against 0.5.
- [depth_ladder/The_Variable_Step_Branch_Probe](depth_ladder/The_Variable_Step_Branch_Probe.md): SR2-NP-L8-2B trained from step 75,000 to 84,500 at step counts drawn from 8, 12 and 16: refinement repaired and the per-layer flow three times closer, almost all in layer 0, at 0.025 nats at eight steps; FL1 still misses; calls VB1 to VB5 scored (2026-12-09)
- [depth_ladder/SR2_NP_L8_2B_VS](depth_ladder/SR2_NP_L8_2B_VS.md): the design of the eight-layer core trained at step counts drawn from 8, 12 and 16 from the first step, on 2.13B tokens: the arm, its readings against the trunk and the branch probe, the calls VD1 to VD6 (confirmed 2026-12-31) and VD7 (2027-01-01), time and checks
- [depth_ladder/Variable_Step_Transformer_Contrast](depth_ladder/Variable_Step_Transformer_Contrast.md): a design for testing whether whole-stack refinement is specific to the conservative core: refinement defined for the matched transformer FF14, FF14 as trained read at 12 to 64 steps, the arm FF14-VS trained at step counts drawn from 8, 12 and 16, its partner at 2.13B tokens, the calls TV1 to TV3 (confirmed 2026-12-31) and TV4 at 32 steps (2027-01-01), and the first probe lines of both arms side by side
- [depth_ladder/whole_stack_refinement/](depth_ladder/whole_stack_refinement/README.md): whole-stack refinement analysed for both families in one notation: the transformer as a discrete flow, the conservative core as a continuous one, what training at several step counts tests, which part of the conservative design is conservativity and what it could add, the papers that bear on it, and the claim as the evidence supports it
- [depth_ladder/Two_Kinds_of_Refinement](depth_ladder/Two_Kinds_of_Refinement.md): the two refinements of the trained walk, inside each layer and over the whole stack; what each shows on SR2-NP-L8-LN0, what each is for, how each is trained, and where the book stands.
- [depth_ladder/The_Depth_Knob_Screen](depth_ladder/The_Depth_Knob_Screen.md): training the whole-stack refinement as a knob on SR2-NP-L8-LN0: interpolated depth code, a fine walk teaching coarse ones, and a kinetic-energy arm; design, code, baseline, calls (confirmed), arm KB on the faulty walk, the relaunch on the corrected walk scored (KB2, KB4, KB5 hit; KB1, KB3 miss at the untrained count of 7), arm KB-KE with the kinetic penalty scored (KE1 to KE3 hit; the walk a third straighter, every count but 7 about 0.003 nats worse, the knob unchanged), cost.
- [depth_ladder/depth_knob_theory/](depth_ladder/depth_knob_theory/README.md): the theory of the depth knob: the mixed target, the coarse-fine gap as a divergence plus a calibration term, monotonicity in the count and the slope that decides it, the kinetic energy's endpoint term and excess, Pareto optimality and efficiency, what cannot be proved; every identity checked on SR2-NP-L8-LN0 (2026-12-12) and on arm KB after training, where the interpolation between trained counts fails at 7 steps (2026-12-13); on arm KB-KE, where the penalty cuts the excess and brings the coarse walks closer to a worse fine walk (2026-12-14)
- [depth_ladder/The_Velocity_Across_a_Change_of_Step](depth_ladder/The_Velocity_Across_a_Change_of_Step.md): a fault in the depth-knob walk and the targeted substeps: the velocity is not re-encoded where the step length changes, so the knob walk's first step reads it times N/7; confirmed on SR2-NP-L8-LN0, re-encoded the walks converge; affects arm KB, KB-KE and the targeted-substep probe; fixed on 2026-12-12, arm KB stopped for a relaunch
- [depth_ladder/The_Per_Layer_Flow_Test](depth_ladder/The_Per_Layer_Flow_Test.md): method note for FLOW-C, the per-layer flow test on Cell 6b-7's batches: definitions, the problem, the analysis (what the as-trained walk refines, why the switches act together, convergence order, the kick share, step counts that are not refinements), the experiment's format, checks and options, the calls C0–C5 and every reading (2026-12-02)
- [depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches](depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md): method note for FLOW-R, the same test on fresh batches: the convergence criterion and what it bounds, the batch-set uncertainty of the gap, the dip at three steps per layer, the calls R1–R5, and every reading across 23 models and SR2-2B's checkpoints (2026-12-02)
- [depth_ladder/Ladder_Notebook_Diagnostic_Cells](depth_ladder/Ladder_Notebook_Diagnostic_Cells.md): reference for the diagnostic cells of the ladder notebook, one entry per cell (what it measures, how, its output, the experiment and note that read it) (2026-12-03)
- [depth_ladder/Causality_and_Conservativity_Checks](depth_ladder/Causality_and_Conservativity_Checks.md): method note for the two final-weights checks, the causality check and the conservativity test, with their thresholds (2026-12-03)
- [Refinement_Experiments_and_Variable_Step_Training](Refinement_Experiments_and_Variable_Step_Training.md): the refinement experiments of the depth ladder and the variable-step arm SR4a-CODE
- [CUDA_Memory_Errors_with_SPLM_Designs](CUDA_Memory_Errors_with_SPLM_Designs.md): a catalogue of the out-of-memory events in the PARF arms of the May 2026 pilot
- [Structured_VTheta_Memory_Anatomy](Structured_VTheta_Memory_Anatomy.md): why fewer $V_\theta$ parameters do not prevent out-of-memory errors
- [Gradient_Checkpointing_for_PARF](Gradient_Checkpointing_for_PARF.md): per-layer-step gradient checkpointing for the PARF stack
- [deep_dives/layer_step_and_micro_batching/README](deep_dives/layer_step_and_micro_batching/README.md): how SR2-NP-L8 trains, at the level of the code: one optimizer step, micro-batches and gradient accumulation, per-group and per-micro-batch clipping, what autograd saves, layer checkpointing and precision, the stack walk and the layer step, with PyTorch's internals and measured memory and time; the register path's cost and the 35 GB held during evaluations


## The book: planning and audits

- [Paper_v5_Restructure_Plan](Paper_v5_Restructure_Plan.md): triage of paper v5 around the forced-Lagrangian thesis
- [Paper_v6_Section_Audit](Paper_v6_Section_Audit.md): section-by-section audit of paper v6


## Writing the notes

- [GitHub_Markdown_LaTeX_Rendering_Cheatsheet](GitHub_Markdown_LaTeX_Rendering_Cheatsheet.md): how to write KaTeX math and Mermaid diagrams that render on GitHub
