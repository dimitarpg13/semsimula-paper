# Causal Auditing: Index

**What this folder is.** Notes on auditing the models for causal leaks: what the audits measure, what their verdicts mean, and the cases where a verdict and the model disagreed. One topic per note. The folder starts in December 2026; the earlier notes on causal leaks stay where they are, at the top level of `companion_notes/`, because the book and the model cards link to them by path. (Index written 2026-12-07.)

## Notes in this folder

| note | what it covers |
| --- | --- |
| [Relocation_Probe_False_Alarm_from_TF32.md](Relocation_Probe_False_Alarm_from_TF32.md) | the LEAK verdict of the SR2-NP-L8-2B trunk's audit at step 85,000: TF32 rounding in the relocation probe, shown by a float32 and float64 rerun; the remedy in SCAF (TF32 off during the audit, a one-sided verdict) and its first audit on the GPU (2026-12-07) |

## Earlier notes, kept in place

- [Framework_for_Causal_Analysis_SemSimula_Models.md](../Framework_for_Causal_Analysis_SemSimula_Models.md): SCAF, the framework and library that audits any model of the family for causal leaks
- [Geometric_Distance_Metrics_for_SCAF.md](../Geometric_Distance_Metrics_for_SCAF.md): a proposed extension of SCAF with geometric distance metrics
- [Fock-PARFLM_Causal_Leak_Audit_Results.md](../Fock-PARFLM_Causal_Leak_Audit_Results.md): the Fock-PARFLM v2.1 leak: root cause, magnitude and fix
- [Causal_Leak_in_SPLM_Integrate_Bug_and_Fix.md](../Causal_Leak_in_SPLM_Integrate_Bug_and_Fix.md): the anti-causal autograd path in SPLM's `integrate()`: bug, mechanism, fix and regression test
- [Causal_Leak_Empirical_Comparison_Report.md](../Causal_Leak_Empirical_Comparison_Report.md): every SPLM checkpoint re-evaluated without the leak
- [depth_ladder/Causality_and_Conservativity_Checks.md](../depth_ladder/Causality_and_Conservativity_Checks.md): the final-weights causality check and conservativity test of the depth ladder, with their thresholds

## Where the code is

The audit library is `semsimula-scaf` (branch `causal_probe_add_in`, which Cell 6 of the ladder notebook clones each session): the probes in `src/scaf/probes/`, the in-training monitor in `src/scaf/monitor.py`, the matrix-product precision of the audit in `src/scaf/core/precision.py`. The reruns of an audit on the CPU are in `notebooks/conservative_arch/scaleup/debug/`.
