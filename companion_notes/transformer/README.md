# Transformer: Index

**What this folder is.** Notes on the attention-based transformer read as a dynamical system: depth as time, each layer as a step of a discrete-time flow, the tokens as interacting particles. They hold the literature and what it implies for the comparison with the conservative models of the Semantic Simulation framework. Started 2026-11-27, during the comparison of SR2-NP-L8 with the matched GPT-2. Figures: `figures/transformer/`, made by [`_make_transformer_dynamics_figs.py`](../figures/_make_transformer_dynamics_figs.py) and [`_make_depth_smoothness_figs.py`](../figures/_make_depth_smoothness_figs.py).

| note | what it holds |
| --- | --- |
| [Transformers_as_Dynamical_Systems.md](Transformers_as_Dynamical_Systems.md) | a reading guide: the residual step as an Euler step, a layer as a split integrator step (Lu et al.), tokens clustering on the sphere (Geshkovski, Letrouit, Polyanskiy, Rigollet), when attention is a gradient flow (Sinkformers, Hopfield), rank collapse, what the theorems assume, and the comparison with the conservative step |
| [Depth_Smoothness_GPT2_vs_Conservative.md](Depth_Smoothness_GPT2_vs_Conservative.md) | whether the depth trajectory samples a smooth flow, measured the same way on SR2-NP-L8 and the parameter-matched GPT-2 (FF14): the turn of successive steps, each trained step's distance from its own flow, the change of the layer maps along depth, and whole-stack refinement; calls DSM1 to DSM6 (five hits; SR2-NP-L8's [per-layer flows](../depth_ladder/The_Per_Layer_Flow_Test.md#n-per-layer-flow) define a language model 0.20 nats above the trained one, FF14's block flows do not); FF14-2B read the same way without calls on 2026-12-31 (§6.7) |
| [Laminar_or_Turbulent_The_Flow_Analogy.md](Laminar_or_Turbulent_The_Flow_Analogy.md) | whether a transformer against a conservative model is a turbulent against a laminar flow: the smoothness half is measured, the regime and chaos halves are not or point the other way; a fairer framing and the test that would decide |

**Related notes elsewhere.**

- [Two_Clustering_Mechanisms_Saturation_and_Synchronization.md](../Two_Clustering_Mechanisms_Saturation_and_Synchronization.md): the clustering theorems in depth, the causal mask, and synchronisation.
- [P-rot-6_transformer_dynamics.md](../P-rot-6_transformer_dynamics.md): a damped equation with a velocity-coupled skew force, tied to the key–value asymmetry of attention.
- [Evidence_for_second_order_ODE_governing_evolution.md](../Evidence_for_second_order_ODE_governing_evolution.md): fitting equations of motion to the hidden states of trained transformers.
- [semantic_templates/Depth_and_Architecture_Battery.md](../semantic_templates/Depth_and_Architecture_Battery.md): the template tests run on the matched GPT-2 and SR2-NP-L8 at equal depth.
- [semantic_templates/Deploying_Semantic_Templates.md](../semantic_templates/Deploying_Semantic_Templates.md): deploying templates in a transformer (Part II there): probes, steering, editing, a template module, inserted tokens, emitted text, and why a trained transformer has no landscape to hold a well.
