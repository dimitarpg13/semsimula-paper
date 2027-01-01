# The Pair Force With Its Reaction

The trained models apply the pair force one way: a token feels the earlier tokens, and they feel nothing back. The pair force of the semantic simulation framework is mutual. These notes test what the reaction is worth for prediction, on short sequences where every prefix can be settled as its own particle system, and what the mutual law gives at the level of structures.

| note | what it holds |
| --- | --- |
| [01_The_Mutual_Pair_Force_Test.md](01_The_Mutual_Pair_Force_Test.md) | the design: the one-way and the mutual law defined, why a mutual force must be read from one system per prefix and what that costs, when Newton's third law holds exactly, forces between structures under each law, how a mutual pair force relates to attention, five arms on Dyck-2 and TinyStories at about 32 tokens, the harness and its 37 checks, the calls PR1 to PR7 (arm names confirmed 2026-12-31; calls proposed, not yet confirmed) |
| [tech_report/](tech_report/README.md) | the technical report, in seven parts: definitions; the four force laws (none, one-way, two-sided, mutual), their causality and cost, and where the reaction enters a prediction; pair potentials and the third law; the joint energy, the energy balance and forces between structures; the pair force and attention; the modelling options; the experimental programme in stages, with the calls PR1 to PR13 (PR8 to PR13 and their arms proposed, not yet confirmed). Analysis and proposal only: no model trained |

Code: `notebooks/conservative_arch/pair_reaction/`. Figures of the report: `companion_notes/figures/_make_pair_reaction_figs.py`.
