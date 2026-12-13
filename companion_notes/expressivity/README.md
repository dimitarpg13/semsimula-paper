# Expressivity: Index

**What this folder is.** Notes on what the trained models and their architectures can compute: the v0 class and its ceiling, and where the trained models sit relative to it and to attention. The earlier expressivity notes (the v0 bound, the MCS reduction, the benchmark foundations) stay at the top level of `companion_notes/` until the planned reorganisation; they are listed under "Related notes".

| note | what it holds |
| --- | --- |
| [History_Reads_and_the_v0_Class_Investigation_Plan.md](History_Reads_and_the_v0_Class_Investigation_Plan.md) | plan: does a read over the whole history (the top-k pair force, the Gen 3 content-addressed context channels) take a model out of the v0 class, whose ceiling assumes a fixed context width? Theory (upper and lower bounds), measurements of the trained models' effective context width, synthetic length-generalisation tests |
| [Native_Chain_of_Thought_Read_Again.md](Native_Chain_of_Thought_Read_Again.md) | the book's native chain-of-thought (§11.9.5) read again: a property of the unbuilt composite; its match with the dynamic programs of chain-of-thought holds only where each subresult is used once (a derivation tree re-derives shared ones, exponentially for edit distance); holding the class at MCS is a trade-off, not an advantage |

**Related notes.**

- [../Expressivity_Bounds_For_v0_Simulator.md](../Expressivity_Bounds_For_v0_Simulator.md): the v0 simulator is at most a finite automaton; the predicted Dyck collapse depth.
- [../MCS_Reduction_For_v3_Composite.md](../MCS_Reduction_For_v3_Composite.md): the v0+v1.5+v2+v3 composite reduces to linear context-free rewriting systems.
- [../Expressivity_Benchmark_Foundations.md](../Expressivity_Benchmark_Foundations.md): foundations of a benchmark for the claim that templates lift the model up the expressivity ladder.
